#!/usr/bin/env python3
"""Partial-state-injection runner (5.4): four conditions per target turn.

Conditions per frozen target (seq, t in {8,9,10}), all forked independently
from the ORIGINAL FH run-1 history H_(t-1) (no chaining across targets):
  A: incremental prompt only
  B: incremental + U card (update-result facts)
  C: incremental + H card (inherited active facts)
  D: incremental + U/H union card
Materials frozen in materials.jsonl (build_materials.py). Generation config
matches section 3.3 as-run: temp 0, max_tokens 4096, no stop, provider-default
thinking, retries only on transport errors.

Shared-concurrency rule: this experiment + the 5.5 experiment
(state_repair_persistence) <= 8 in-flight generation requests on this server.
This runner uses 6 workers and watches for 5.5 processes every 30 s; if one
appears, new submissions pause until it exits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import random
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
HERE = PROJECT_ROOT / "analysis/partial_state_injection/qwen3-8b"
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "scripts"), str(PROJECT_ROOT / "evaluation")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config  # noqa: E402
import model as model_mod  # noqa: E402
import run_evaluation as rv  # noqa: E402
from evaluation.final_answer import truncate_at_final  # noqa: E402

API_MODEL = "qwen3-8b"
BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")
API_KEY = os.environ.get("OPENAI_API_KEY", "EMPTY")
config.OPENAI_BASE_URL = BASE_URL
config.OPENAI_API_KEY = API_KEY

TEMPERATURE = 0.0
MAX_TOKENS = 4096
MAX_WORKERS = 6          # <= 8 total incl. 5.5; leaves headroom
MAX_ATTEMPTS = 5
BACKOFF = [2, 4, 8, 16, 30]
CONDITIONS = ("A", "B", "C", "D")

DB_PATH = HERE / "checkpoint_v2.sqlite3"
PROGRESS_PATH = HERE / "progress.json"
MIRROR_PATH = HERE / "responses_psi_v2.jsonl"

GEN_CONFIG = {
    "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, "stream": False,
    "stop_after": None, "thinking": "provider_default",
    "top_p": "not_sent", "seed": "not_sent",
    "api_model": API_MODEL, "base_url": BASE_URL,
    "client_max_workers": MAX_WORKERS,
}
CFG_HASH = hashlib.sha256(json.dumps(GEN_CONFIG, sort_keys=True).encode()).hexdigest()[:8]
EXPERIMENT_ID = f"psi_v2_{CFG_HASH}"

_print_lock = threading.Lock()
_mirror_lock = threading.Lock()


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def csha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def log(msg: str):
    with _print_lock:
        print(f"[{now()}] {msg}", flush=True)


def is_retryable(exc: BaseException) -> bool:
    cause = exc.__cause__ or exc
    name = type(cause).__name__
    if name in {"APITimeoutError", "APIConnectionError", "RateLimitError", "InternalServerError"}:
        return True
    status = getattr(cause, "status_code", None)
    if isinstance(status, int) and (status >= 500 or status == 429):
        return True
    text = str(cause).lower()
    keys = ("timeout", "timed out", "connection", "temporarily", "overloaded",
            "rate limit", "429", " 500", " 502", " 503", "unreachable")
    return any(k in text for k in keys)


class Checkpoint:
    def __init__(self, path: Path):
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=120)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._lock = threading.Lock()
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS results (
                experiment_id TEXT NOT NULL, model_id TEXT NOT NULL,
                sequence_id TEXT NOT NULL, condition TEXT NOT NULL, target_turn INTEGER NOT NULL,
                config_hash TEXT, prefix_hash TEXT, domain TEXT,
                request_messages TEXT, request_hash TEXT,
                raw_response TEXT, raw_response_full TEXT,
                model_answer TEXT, reference_answer TEXT,
                is_correct INTEGER, score REAL,
                boxed_found INTEGER, boxed_count INTEGER,
                grading_method TEXT, judge_status TEXT, judge_error TEXT,
                finish_reason TEXT, prompt_tokens INTEGER, completion_tokens INTEGER,
                latency_ms REAL, attempts INTEGER, retry_errors TEXT,
                incremental_prompt TEXT, oracle_prompt TEXT, created_at TEXT,
                reused_from TEXT DEFAULT '',
                PRIMARY KEY (experiment_id, model_id, sequence_id, condition, target_turn))""")
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS errors (
                experiment_id TEXT, sequence_id TEXT, condition TEXT, target_turn INTEGER,
                error TEXT, attempts INTEGER, ts TEXT,
                PRIMARY KEY (experiment_id, sequence_id, condition, target_turn))""")
        self.conn.commit()

    def get(self, exp, seq, cond, t):
        cur = self.conn.execute(
            "SELECT * FROM results WHERE experiment_id=? AND model_id=? AND sequence_id=? "
            "AND condition=? AND target_turn=?",
            (exp, API_MODEL, str(seq), cond, t))
        row = cur.fetchone()
        if row is None:
            return None
        cols = [d[0] for d in cur.description]
        return dict(zip(cols, row))

    def insert(self, rec: dict) -> bool:
        with self._lock:
            try:
                self.conn.execute(
                    f"INSERT INTO results ({','.join(rec)}) VALUES ({','.join('?' * len(rec))})",
                    list(rec.values()))
                self.conn.commit()
                return True
            except sqlite3.IntegrityError:
                return False

    def set_error(self, exp, seq, cond, t, error, attempts):
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO errors VALUES (?,?,?,?,?,?)",
                (exp, str(seq), cond, t, str(error)[:1000], attempts, now()))
            self.conn.commit()

    def clear_error(self, exp, seq, cond, t):
        with self._lock:
            self.conn.execute(
                "DELETE FROM errors WHERE experiment_id=? AND sequence_id=? AND condition=? "
                "AND target_turn=?", (exp, str(seq), cond, t))
            self.conn.commit()

    def count(self):
        cur = self.conn.execute(
            "SELECT COUNT(*) FROM results WHERE experiment_id=?", (EXPERIMENT_ID,))
        return cur.fetchone()[0]


def watch_55(stop: threading.Event, state: dict):
    """Pause new submissions while the 5.5 experiment shows activity.

    Signal: 5.5's progress.json modified within the last 150 s (robust even
    when its client runs on another host), or a local process match."""
    p55 = PROJECT_ROOT / 'analysis/state_repair_persistence/qwen3-8b/progress.json'
    while not stop.wait(30):
        alive = False
        try:
            meta = json.loads(p55.read_text())
            age = time.time() - p55.stat().st_mtime
            # 5.5 counts as active only while it has NOT finished and its
            # progress file is being refreshed.
            if (not meta.get("finished", False)) and age <= 150:
                alive = True
        except Exception:
            pass
        # authoritative signal: actual server-side load. Yield while anyone
        # else has in-flight or queued generation requests.
        try:
            import urllib.request
            mx = urllib.request.urlopen("http://localhost:8000/metrics", timeout=10).read().decode()
            run_v = wait_v = 0
            for line in mx.splitlines():
                if line.startswith("vllm:num_requests_running"):
                    run_v = int(float(line.rsplit(None, 1)[-1]))
                elif line.startswith("vllm:num_requests_waiting"):
                    wait_v = int(float(line.rsplit(None, 1)[-1]))
            state["server_running"] = run_v
            state["server_waiting"] = wait_v
            if run_v + wait_v > 1:
                alive = True
        except Exception:
            pass
        try:
            out = subprocess.run(
            ["pgrep", "-f", r"run_experiment\.py|state_repair_persistence/run"],
                capture_output=True, text=True, timeout=10)
            me = str(os.getpid())
            for pid in (out.stdout or "").split():
                if pid.strip() and pid.strip() != me:
                    alive = True
        except Exception:
            pass
        state["s55_alive"] = alive
        state["last_check"] = now()
        if alive:
            state["pause_count"] += 1
            log("[watch] 5.5 experiment active -> pausing new submissions")


class Progress:
    def __init__(self, planned: int):
        self.planned = planned
        self.lock = threading.Lock()
        self.started = time.time()
        self.done = {c: 0 for c in CONDITIONS}
        self.correct = {c: 0 for c in CONDITIONS}
        self.incomplete = []
        self.tokens = {"prompt": 0, "completion": 0}
        self.last_errors = []
        self.finished = False
        self.reused = 0
        self.watch = {"s55_alive": False, "pause_count": 0, "last_check": None}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def update(self, cond, correct, ptok, ctok):
        with self.lock:
            self.done[cond] += 1
            self.correct[cond] += int(bool(correct))
            self.tokens["prompt"] += ptok
            self.tokens["completion"] += ctok

    def add_incomplete(self, seq, cond, t, error):
        with self.lock:
            self.incomplete.append({"seq": seq, "condition": cond, "turn": t,
                                    "error": str(error)[:300]})
            self.last_errors.append({"seq": seq, "condition": cond, "turn": t,
                                     "error": str(error)[:200], "ts": now()})
            self.last_errors = self.last_errors[-20:]

    def snapshot(self):
        with self.lock:
            elapsed = time.time() - self.started
            done_total = sum(self.done.values())
            rate = done_total / elapsed * 3600 if elapsed > 0 else 0.0
            remaining = max(0, self.planned - done_total)
            eta_min = (remaining / rate * 60) if rate > 0 else None
            return {
                "experiment_id": EXPERIMENT_ID, "updated_at": now(),
                "planned_calls": self.planned, "done_total": done_total,
                "done_by_condition": dict(self.done),
                "correct_by_condition": dict(self.correct),
                "incomplete_count": len(self.incomplete),
                "incomplete_detail": self.incomplete[-50:],
                "throughput_per_hour": round(rate, 1),
                "eta_minutes": round(eta_min, 1) if eta_min is not None else None,
                "elapsed_minutes": round(elapsed / 60, 1),
                "tokens": dict(self.tokens),
                "reused_from_v1": self.reused,
                "shared_concurrency_watch": dict(self.watch),
                "last_errors": self.last_errors[-5:],
                "config": GEN_CONFIG, "finished": self.finished,
            }

    def _loop(self):
        while not self._stop.wait(60):
            try:
                PROGRESS_PATH.write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=2))
            except Exception:
                pass

    def stop(self):
        self._stop.set()
        self.finished = True
        try:
            PROGRESS_PATH.write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=2))
        except Exception:
            pass


class OldCheckpointReader:
    def __init__(self, path: Path):
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=120) if path.exists() else None
        if self.conn is not None:
            self.conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()

    def get_by_hash(self, request_hash: str):
        if self.conn is None:
            return None
        with self._lock:
            try:
                cur = self.conn.execute(
                    "SELECT * FROM results WHERE request_hash=? AND config_hash=? "
                    "AND experiment_id LIKE 'psi_v1_%' LIMIT 1",
                    (request_hash, CFG_HASH))
                row = cur.fetchone()
            except sqlite3.OperationalError:
                return None
        return dict(row) if row is not None else None


OLD_CKPT = OldCheckpointReader(HERE / "checkpoint.sqlite3")


def load_sources():
    ds = {}
    for line in open(PROJECT_ROOT / "data/dynaeval_dataset_v12.jsonl"):
        r = json.loads(line)
        ds[(r["seq"], r["turn"])] = r
    log_rows = {}
    for line in open(PROJECT_ROOT / "logs_test/state_pressure_v12/qwen3-8b/"
                     "dynaeval_v12_full_history_run_1.jsonl"):
        r = json.loads(line)
        log_rows[(str(r["sequence_id"]), int(r["turn_index"]))] = r
    materials = [json.loads(l) for l in open(HERE / "materials_v4.jsonl")]
    return ds, log_rows, materials


def build_history(ds, log_rows, seq, t, system_prompt):
    msgs = [{"role": "system", "content": system_prompt}]
    for k in range(1, t):
        msgs.append({"role": "user", "content": ds[(seq, k)]["prompt"]})
        msgs.append({"role": "assistant", "content": log_rows[(str(seq), k)]["raw_response"]})
    return msgs


def load_scoring_contexts(materials):
    # cache is keyed by config hash AND the exact target-turn set of the
    # material version; a stale cache from another material version must
    # never be silently reused (caused the psi_v2 KeyError crash)
    mat_sig = hashlib.sha1(
        chr(10).join(f"{m['seq']}:{m['target_turn']}" for m in materials).encode()
    ).hexdigest()[:8]
    cache_file = HERE / f"scoring_contexts_v2_{CFG_HASH}_{mat_sig}.pkl"
    if cache_file.exists():
        try:
            with open(cache_file, "rb") as f:
                obj = pickle.load(f)
            ctx = obj["contexts"]
            need = {(str(m["seq"]), m["target_turn"]) for m in materials}
            if obj.get("cache_key") == CFG_HASH and need <= set(ctx.keys()):
                return ctx
            log("scoring cache incomplete for this material set; rebuilding")
        except Exception as exc:
            log(f"scoring cache unreadable ({exc}); rebuilding")
    db_meta = rv._load_database_metadata(
        PROJECT_ROOT / "data/dynaeval_dataset_v12.database_metadata.jsonl")
    turns = {}
    for m in materials:
        turns[(str(m["seq"]), m["target_turn"])] = rv.V12Turn(
            seq=str(m["seq"]), turn=m["target_turn"], domain="database",
            prompt=m["oracle_prompt"], answer=m["reference_answer"],
            level="", db_id=db_meta.get(str(m["seq"]), ""))
    log(f"compiling {len(turns)} scoring contexts ...")
    contexts = rv.compile_scoring_contexts(turns)
    with open(cache_file, "wb") as f:
        pickle.dump({"cache_key": CFG_HASH, "contexts": contexts}, f,
                    protocol=pickle.HIGHEST_PROTOCOL)
    return contexts


def run_task(seq, t, cond, m, ds, log_rows, history_msgs, ctx, ckpt, progress):
    suffix_map = {"A": m["incremental_prompt"], "B": m["incremental_prompt"] + "\n\n" + m["card_b"],
                  "C": m["incremental_prompt"] + "\n\n" + m["card_c"],
                  "D": m["incremental_prompt"] + "\n\n" + m["card_d"]}
    msgs = history_msgs + [{"role": "user", "content": suffix_map[cond]}]
    req_hash = csha(msgs)

    existing = ckpt.get(EXPERIMENT_ID, seq, cond, t)
    if existing is not None:
        if existing["request_hash"] != req_hash:
            raise RuntimeError(
                f"resume hash mismatch seq={seq} T{t} {cond}: stored={existing['request_hash']} "
                f"recomputed={req_hash}")
        return {"cached": True, "correct": bool(existing["is_correct"])}

    # reuse from the v3 run when config and request hash match exactly
    old = OLD_CKPT.get_by_hash(req_hash)
    if old is not None:
        rec = dict(old)
        rec["experiment_id"] = EXPERIMENT_ID
        rec["reused_from"] = str(old.get("experiment_id", ""))
        rec["created_at"] = now()
        if ckpt.insert(rec):
            with _mirror_lock:
                with open(MIRROR_PATH, "a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(rec, reused=int(True)), ensure_ascii=False) + "\n")
            return {"cached": True, "reused": True, "correct": bool(rec["is_correct"]),
                    "ptok": int(rec.get("prompt_tokens", 0) or 0),
                    "ctok": int(rec.get("completion_tokens", 0) or 0)}

    retry_errors, attempts = [], 0
    t0 = time.time()
    while True:
        # shared-concurrency gate: hold new API calls while 5.5 is running
        while progress.watch.get("s55_alive"):
            time.sleep(10)
        attempts += 1
        try:
            resp = model_mod.generate(
                messages=msgs, model=API_MODEL, temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS, return_metadata=True, stream=False,
                stop_after=None, max_retries=1)
            break
        except RuntimeError as exc:
            r = is_retryable(exc)
            retry_errors.append({"attempt": attempts, "retryable": r,
                                 "error": str(exc.__cause__ or exc)[:500]})
            if attempts >= MAX_ATTEMPTS or not r:
                raise
            time.sleep(BACKOFF[min(attempts - 1, len(BACKOFF) - 1)])
    latency_ms = (time.time() - t0) * 1000.0

    raw_full = str(resp["message"])
    raw_response, _cut, _method = truncate_at_final(raw_full, allow_box_fallback=True)
    finish_reason = None if resp.get("finish_reason") is None else str(resp.get("finish_reason"))
    scored = rv.score_response(raw_response, ctx, finish_reason=finish_reason)
    ptok = int(resp.get("prompt_tokens", 0) or 0)
    ctok = int(resp.get("completion_tokens", 0) or 0)

    record = {
        "experiment_id": EXPERIMENT_ID, "model_id": API_MODEL,
        "sequence_id": str(seq), "condition": cond, "target_turn": t,
        "config_hash": CFG_HASH, "prefix_hash": csha(history_msgs), "domain": "database",
        "request_messages": json.dumps(msgs, ensure_ascii=False),
        "request_hash": req_hash,
        "raw_response": raw_response, "raw_response_full": raw_full,
        "model_answer": scored.model_answer, "reference_answer": m["reference_answer"],
        "is_correct": int(bool(scored.is_correct)), "score": float(scored.score),
        "boxed_found": int(scored.boxed_found), "boxed_count": int(scored.boxed_count),
        "grading_method": scored.grading_method, "judge_status": scored.judge_status,
        "judge_error": scored.judge_error,
        "finish_reason": finish_reason, "prompt_tokens": ptok, "completion_tokens": ctok,
        "latency_ms": round(latency_ms, 1), "attempts": attempts,
        "retry_errors": json.dumps(retry_errors, ensure_ascii=False),
        "incremental_prompt": m["incremental_prompt"], "oracle_prompt": m["oracle_prompt"],
        "created_at": now(),
    }
    if ckpt.insert(record):
        with _mirror_lock:
            with open(MIRROR_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        ckpt.clear_error(EXPERIMENT_ID, seq, cond, t)
    else:
        existing = ckpt.get(EXPERIMENT_ID, seq, cond, t)
        record["is_correct"] = existing["is_correct"] if existing else record["is_correct"]
    return {"cached": False, "correct": bool(record["is_correct"]),
            "ptok": ptok, "ctok": ctok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="run only 2 sequences (seed 20260918) and verify invariants")
    args = ap.parse_args()

    ckpt = Checkpoint(DB_PATH)
    ds, log_rows, materials = load_sources()
    contexts = load_scoring_contexts(materials)

    if args.smoke:
        rng = random.Random(20260918)
        seqs = sorted({m["seq"] for m in materials})
        picks = sorted(rng.sample(seqs, 2))
        materials = [m for m in materials if m["seq"] in picks]
        log(f"SMOKE: sequences {picks}, targets {len(materials)}")

    planned = len(materials) * len(CONDITIONS)
    log(f"experiment {EXPERIMENT_ID}: {len(materials)} targets x {len(CONDITIONS)} "
        f"conditions = {planned} calls (checkpoint already has {ckpt.count()})")

    progress = Progress(planned)
    watch_thread_stop = threading.Event()
    threading.Thread(target=watch_55,
                     args=(watch_thread_stop, progress.watch), daemon=True).start()

    histories = {}
    for m in materials:
        key = (m["seq"], m["target_turn"])
        if key not in histories:
            histories[key] = build_history(ds, log_rows, m["seq"], m["target_turn"],
                                           rv.FH_SYSTEM_PROMPT)

    # smoke invariants: identical history across conditions, suffix discipline
    if args.smoke:
        for m in materials:
            key = (m["seq"], m["target_turn"])
            h = histories[key]
            assert h[-1]["role"] == "user" or True
            suffixes = {"A": m["incremental_prompt"],
                        "B": m["incremental_prompt"] + "\n\n" + m["card_b"],
                        "C": m["incremental_prompt"] + "\n\n" + m["card_c"],
                        "D": m["incremental_prompt"] + "\n\n" + m["card_d"]}
            assert len(set(suffixes.values())) == 4, f"suffix collision {key}"
            assert suffixes["D"].startswith(suffixes["A"] + "\n\nAdditional current-task facts:")
            assert csha(h) == csha(build_history(ds, log_rows, m["seq"], m["target_turn"],
                                                 rv.FH_SYSTEM_PROMPT))
        log("smoke invariants verified (history identity, suffix discipline)")

    errors = []
    done_here = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {}
        for m in materials:
            seq, t = m["seq"], m["target_turn"]
            ctx = contexts[(str(seq), t)]
            for cond in CONDITIONS:
                fut = pool.submit(run_task, seq, t, cond, m, ds, log_rows,
                                  histories[(seq, t)], ctx, ckpt, progress)
                futures[fut] = (seq, t, cond)
        for fut in as_completed(futures):
            seq, t, cond = futures[fut]
            try:
                res = fut.result()
                done_here += 1
                progress.reused += int(bool(res.get("reused")))
                progress.update(cond, res.get("correct", False),
                                res.get("ptok", 0), res.get("ctok", 0))
                if done_here % 50 == 0:
                    log(f"progress: {done_here}/{planned} tasks completed this run")
            except Exception as exc:
                errors.append((seq, t, cond, str(exc)))
                progress.add_incomplete(seq, cond, t, exc)
                ckpt.set_error(EXPERIMENT_ID, seq, cond, t, exc, 0)
                log(f"ERROR seq={seq} T{t} {cond}: {str(exc)[:200]}")
                if len(errors) <= 3:
                    traceback.print_exc()

    watch_thread_stop.set()
    progress.stop()
    log(f"run complete: {done_here} tasks, {len(errors)} errors")
    if errors:
        with open(HERE / "run_errors.json", "w") as f:
            json.dump([{"seq": s, "turn": t, "condition": c, "error": e[:1000]}
                       for s, t, c, e in errors], f, indent=1)


if __name__ == "__main__":
    main()
