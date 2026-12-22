#!/usr/bin/env python3
"""State-repair persistence runner: three branches, turns 6-11, Qwen3-8B.

Design (frozen in analysis_plan.md):
  A  FH continuation        : incremental prompts at turns 6..11
  B  one-time injection     : oracle prompt at turn 6, incremental 7..11
  C  repeated injection     : oracle prompts at every turn 6..11

Reuses the project machinery verbatim:
  model.generate            -> API call (temperature/max_tokens/thinking per plan)
  run_evaluation as rv      -> FH_SYSTEM_PROMPT, score_response,
                               compile_scoring_contexts (oracle-turn grading)
  truncate_at_final         -> canonical response boundary

Checkpointing: SQLite, PK (experiment_id, model_id, sequence_id, branch, turn).
Global concurrency: 8 worker threads (server --max-num-seqs 8); turns are
serial within a (sequence, branch) chain; chains run in parallel.
"""
from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
import os
import pickle
import signal
import sqlite3
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

try:  # non-destructive stack dumps for stuck-run diagnosis: kill -USR1 <pid>
    faulthandler.register(signal.SIGUSR1)
except Exception:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent.resolve()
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

# CRITICAL: config.OPENAI_BASE_URL defaults to the OPENAI_BASE_URL env var
# (None in non-interactive shells) -> the OpenAI SDK would silently target
# api.openai.com, which is unreachable here and hangs in TCP connect.  Set it
# explicitly, exactly like scripts/run_v12_state_injection.py does.
config.OPENAI_BASE_URL = BASE_URL
config.OPENAI_API_KEY = API_KEY
TEMPERATURE = 0.0
MAX_TOKENS = 4096
MAX_WORKERS = 8
MAX_ATTEMPTS = 5
BACKOFF = [2, 4, 8, 16, 30]
TARGET_TURNS = list(range(6, 12))
BRANCHES = ("A", "B", "C")

DB_PATH = HERE / "checkpoint.sqlite3"
PROGRESS_PATH = HERE / "progress.json"

_mirror_lock = threading.Lock()
_print_lock = threading.Lock()


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def csha(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class ChainError(Exception):
    def __init__(self, message: str, retryable: bool, attempts: int, turn: int):
        super().__init__(message)
        self.retryable = retryable
        self.attempts = attempts
        self.turn = turn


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


# ---------------------------------------------------------------------------
# Checkpoint database
# ---------------------------------------------------------------------------

class Checkpoint:
    def __init__(self, path: Path):
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=120)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._lock = threading.Lock()
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS results (
                experiment_id TEXT NOT NULL, model_id TEXT NOT NULL,
                sequence_id TEXT NOT NULL, branch TEXT NOT NULL, turn INTEGER NOT NULL,
                config_hash TEXT, prefix_hash TEXT, domain TEXT, injected INTEGER,
                request_messages TEXT, request_hash TEXT,
                raw_response TEXT, raw_response_full TEXT,
                model_answer TEXT, reference_answer TEXT,
                is_correct INTEGER, score REAL,
                boxed_found INTEGER, boxed_count INTEGER,
                grading_method TEXT, judge_status TEXT, judge_error TEXT,
                finish_reason TEXT, prompt_tokens INTEGER, completion_tokens INTEGER,
                latency_ms REAL, attempts INTEGER, retry_errors TEXT,
                incremental_prompt TEXT, oracle_prompt TEXT, created_at TEXT,
                PRIMARY KEY (experiment_id, model_id, sequence_id, branch, turn))"""
        )
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS chain_errors (
                experiment_id TEXT, sequence_id TEXT, branch TEXT, turn INTEGER,
                error TEXT, attempts INTEGER, retryable INTEGER, ts TEXT,
                PRIMARY KEY (experiment_id, sequence_id, branch, turn))"""
        )
        self.conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        self.conn.commit()

    def get(self, exp: str, seq: str, branch: str, turn: int):
        with self._lock:
            cur = self.conn.execute(
                "SELECT * FROM results WHERE experiment_id=? AND sequence_id=? AND branch=? AND turn=?",
                (exp, seq, branch, turn),
            )
            cols = [d[0] for d in cur.description]
            row = cur.fetchone()
        return dict(zip(cols, row)) if row else None

    def insert(self, rec: dict) -> bool:
        try:
            with self._lock:
                self.conn.execute(
                    "INSERT INTO results (" + ",".join(rec.keys()) + ") VALUES ("
                    + ",".join("?" for _ in rec) + ")",
                    list(rec.values()),
                )
                self.conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False  # duplicate-submission guard

    def record_error(self, exp, seq, branch, turn, error, attempts, retryable):
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO chain_errors VALUES (?,?,?,?,?,?,?,?)",
                (exp, seq, branch, int(turn), str(error)[:4000], attempts, int(retryable), now()),
            )
            self.conn.commit()

    def clear_error(self, exp, seq, branch, turn):
        with self._lock:
            self.conn.execute(
                "DELETE FROM chain_errors WHERE experiment_id=? AND sequence_id=? AND branch=? AND turn=?",
                (exp, seq, branch, int(turn)),
            )
            self.conn.commit()

    def set_meta(self, key: str, value: str):
        with self._lock:
            self.conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, str(value)))
            self.conn.commit()

    def all_results(self, exp: str):
        with self._lock:
            cur = self.conn.execute("SELECT * FROM results WHERE experiment_id=?", (exp,))
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        return [dict(zip(cols, r)) for r in rows]

    def all_errors(self, exp: str):
        with self._lock:
            cur = self.conn.execute("SELECT * FROM chain_errors WHERE experiment_id=?", (exp,))
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        return [dict(zip(cols, r)) for r in rows]


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def load_cohort() -> list:
    return [json.loads(l) for l in open(HERE / "cohort.jsonl", encoding="utf-8") if l.strip()]


def build_scoring_contexts(cohort: list, cache_key: str):
    """Oracle-turn grading contexts for (seq, t in 6..11), shared by A/B/C."""
    cache_file = HERE / f"scoring_contexts_{cache_key[:8]}.pkl"
    if cache_file.exists():
        try:
            with open(cache_file, "rb") as f:
                obj = pickle.load(f)
            if obj.get("cache_key") == cache_key:
                print(f"[runner] scoring contexts loaded from cache ({len(obj['contexts'])} keys)")
                return obj["contexts"]
        except Exception as exc:
            print(f"[runner] scoring context cache unreadable ({exc}); rebuilding")
    db_metadata = rv._load_database_metadata(
        PROJECT_ROOT / "data/dynaeval_dataset_v12.database_metadata.jsonl")
    hardness_path = PROJECT_ROOT / "data/spider_v12_generation/database_generated_hardness.jsonl"
    db_hardness = rv._load_database_hardness(hardness_path) if hardness_path.exists() else {}
    turns_by_key = {}
    for rec in cohort:
        for t in TARGET_TURNS:
            td = rec["turns"][str(t)]
            turns_by_key[(rec["seq"], t)] = rv.V12Turn(
                seq=rec["seq"], turn=t, domain=td["domain"], prompt=td["oracle_prompt"],
                answer=td["answer"],
                level=db_hardness.get((rec["seq"], t), td.get("level_t6", ""))
                if td["domain"] == "database" else td.get("level_t6", ""),
                db_id=db_metadata.get(rec["seq"], ""),
            )
    print(f"[runner] compiling {len(turns_by_key)} scoring contexts ...")
    contexts = rv.compile_scoring_contexts(turns_by_key)
    with open(cache_file, "wb") as f:
        pickle.dump({"cache_key": cache_key, "contexts": contexts}, f,
                    protocol=pickle.HIGHEST_PROTOCOL)
    return contexts


class Progress:
    def __init__(self, exp: str, planned: int, cfg: dict):
        self.exp = exp
        self.planned = planned
        self.cfg = cfg
        self.lock = threading.Lock()
        self.started = time.time()
        self.done = {b: 0 for b in BRANCHES}
        self.correct = {b: 0 for b in BRANCHES}
        self.incomplete = []
        self.tokens = {"prompt": 0, "completion": 0}
        self.last_errors = []
        self.b6_c6_hash_mismatch = 0
        self.finished = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def update(self, branch: str, correct: bool, ptok: int, ctok: int):
        with self.lock:
            self.done[branch] += 1
            self.correct[branch] += int(correct)
            self.tokens["prompt"] += ptok
            self.tokens["completion"] += ctok

    def add_incomplete(self, seq: str, branch: str, turn: int, error: str):
        with self.lock:
            self.incomplete.append({"seq": seq, "branch": branch, "turn": turn,
                                    "error": str(error)[:300]})
            self.last_errors.append({"seq": seq, "branch": branch, "turn": turn,
                                     "error": str(error)[:200], "ts": now()})
            self.last_errors = self.last_errors[-20:]

    def snapshot(self) -> dict:
        with self.lock:
            elapsed = time.time() - self.started
            done_total = sum(self.done.values())
            rate = done_total / elapsed * 3600 if elapsed > 0 else 0.0
            remaining = max(0, self.planned - done_total)
            eta_min = (remaining / rate * 60) if rate > 0 else None
            return {
                "experiment_id": self.exp, "updated_at": now(),
                "planned_calls": self.planned,
                "done_total": done_total,
                "done_by_branch": dict(self.done),
                "correct_by_branch": dict(self.correct),
                "incomplete_chains": len(self.incomplete),
                "incomplete_detail": self.incomplete[-50:],
                "throughput_per_hour": round(rate, 1),
                "eta_minutes": round(eta_min, 1) if eta_min is not None else None,
                "elapsed_minutes": round(elapsed / 60, 1),
                "tokens": dict(self.tokens),
                "b6_c6_request_hash_mismatch": self.b6_c6_hash_mismatch,
                "last_errors": self.last_errors[-5:],
                "config": self.cfg,
                "finished": self.finished,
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


# ---------------------------------------------------------------------------
# Chain execution
# ---------------------------------------------------------------------------

def build_h5(rec: dict) -> list:
    msgs = [{"role": "system", "content": rv.FH_SYSTEM_PROMPT}]
    for u, a in zip(rec["h5_user_prompts"], rec["h5_assistant_responses"]):
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    return msgs


def run_chain(seq: str, branch: str, rec: dict, ctx_by_turn: dict, ckpt: Checkpoint,
              exp: str, cfg_hash: str, prefix_hash: str, progress: Progress,
              mirror_path: Path):
    h5 = build_h5(rec)
    if csha([m for m in h5 if m["role"] != "system"]) != rec["h5_pair_sha256"]:
        raise RuntimeError(f"H5 pair hash mismatch for seq={seq}; cohort desync")
    history = list(h5)
    for t in TARGET_TURNS:
        td = rec["turns"][str(t)]
        injected = (branch == "C") or (branch == "B" and t == 6)
        user_prompt = td["oracle_prompt"] if injected else td["incremental_prompt"]
        msgs = history + [{"role": "user", "content": user_prompt}]
        req_hash = csha(msgs)

        existing = ckpt.get(exp, seq, branch, t)
        if existing is not None:
            if existing["request_hash"] != req_hash:
                raise RuntimeError(
                    f"resume hash mismatch seq={seq} branch={branch} T{t}: "
                    f"stored={existing['request_hash']} recomputed={req_hash}")
            history = msgs + [{"role": "assistant", "content": str(existing["raw_response"])}]
            continue

        retry_errors = []
        attempts = 0
        t0 = time.time()
        while True:
            attempts += 1
            try:
                resp = model_mod.generate(
                    messages=msgs, model=API_MODEL, temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS, return_metadata=True, stream=False,
                    stop_after=None, max_retries=1,
                )
                break
            except RuntimeError as exc:
                r = is_retryable(exc)
                retry_errors.append({"attempt": attempts, "retryable": r,
                                     "error": str(exc.__cause__ or exc)[:500]})
                if attempts >= MAX_ATTEMPTS or not r:
                    raise ChainError(str(exc.__cause__ or exc)[:1500], r, attempts, t) from exc
                time.sleep(BACKOFF[min(attempts - 1, len(BACKOFF) - 1)])
        latency_ms = (time.time() - t0) * 1000.0

        raw_full = str(resp["message"])
        raw_response, _cut, _method = truncate_at_final(raw_full, allow_box_fallback=True)
        finish_reason = (None if resp.get("finish_reason") is None
                         else str(resp.get("finish_reason")))
        scored = rv.score_response(raw_response, ctx_by_turn[t], finish_reason=finish_reason)
        ptok = int(resp.get("prompt_tokens", 0) or 0)
        ctok = int(resp.get("completion_tokens", 0) or 0)

        record = {
            "experiment_id": exp, "model_id": API_MODEL,
            "sequence_id": seq, "branch": branch, "turn": t,
            "config_hash": cfg_hash, "prefix_hash": prefix_hash,
            "domain": rec["domain"], "injected": int(injected),
            "request_messages": json.dumps(msgs, ensure_ascii=False),
            "request_hash": req_hash,
            "raw_response": raw_response, "raw_response_full": raw_full,
            "model_answer": scored.model_answer, "reference_answer": td["answer"],
            "is_correct": int(bool(scored.is_correct)), "score": float(scored.score),
            "boxed_found": int(scored.boxed_found), "boxed_count": int(scored.boxed_count),
            "grading_method": scored.grading_method, "judge_status": scored.judge_status,
            "judge_error": scored.judge_error,
            "finish_reason": finish_reason, "prompt_tokens": ptok, "completion_tokens": ctok,
            "latency_ms": round(latency_ms, 1), "attempts": attempts,
            "retry_errors": json.dumps(retry_errors, ensure_ascii=False),
            "incremental_prompt": td["incremental_prompt"],
            "oracle_prompt": td["oracle_prompt"],
            "created_at": now(),
        }
        if ckpt.insert(record):
            assistant_content = raw_response
            with _mirror_lock:
                with open(mirror_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            ckpt.clear_error(exp, seq, branch, t)
        else:
            with _print_lock:
                print(f"[runner] duplicate submit ignored seq={seq} branch={branch} T{t}")
            existing = ckpt.get(exp, seq, branch, t)
            assistant_content = str(existing["raw_response"]) if existing else raw_response
        history = msgs + [{"role": "assistant", "content": assistant_content}]
        progress.update(branch, bool(record["is_correct"]), ptok, ctok)


def chain_worker(rec, branch, ctx_by_turn, ckpt, exp, cfg_hash, prefix_hash,
                 progress, mirror_path):
    seq = rec["seq"]
    try:
        run_chain(seq, branch, rec, ctx_by_turn, ckpt, exp, cfg_hash, prefix_hash,
                  progress, mirror_path)
        return ("ok", seq, branch, None)
    except ChainError as exc:
        ckpt.record_error(exp, seq, branch, exc.turn, exc, exc.attempts, exc.retryable)
        progress.add_incomplete(seq, branch, exc.turn, exc)
        return ("error", seq, branch, str(exc))
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        ckpt.record_error(exp, seq, branch, -1, err, 0, False)
        progress.add_incomplete(seq, branch, -1, err)
        if "hash mismatch" in str(exc):
            with _print_lock:
                print(f"[runner] FATAL hash mismatch: {err}")
                traceback.print_exc()
            os._exit(2)
        return ("error", seq, branch, err)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="only the 6 frozen smoke sequences")
    ap.add_argument("--seqs", default="",
                    help="comma list to restrict sequences (resume/debug)")
    ap.add_argument("--max-workers", type=int, default=MAX_WORKERS)
    args = ap.parse_args()
    workers = max(1, args.max_workers)

    manifest = json.load(open(HERE / "manifest.json", encoding="utf-8"))
    cohort = load_cohort()
    cohort_sha = manifest["cohort_sha256"]

    system_prompt_sha = csha(rv.FH_SYSTEM_PROMPT)
    cfg = dict(manifest["generation_config"])
    cfg["api_model"] = API_MODEL
    cfg["base_url"] = BASE_URL
    cfg["system_prompt_sha256_16"] = system_prompt_sha[:16]
    cfg["cohort_sha256_16"] = cohort_sha[:16]
    cfg_hash = csha(cfg)
    experiment_id = f"srp_v1_{cfg_hash[:8]}"

    if args.seqs:
        keep = {s.strip() for s in args.seqs.split(",") if s.strip()}
        cohort = [r for r in cohort if r["seq"] in keep]
    if args.smoke:
        smoke = set(manifest["smoke"]["seqs"])
        cohort = [r for r in cohort if r["seq"] in smoke]

    planned = len(cohort) * len(BRANCHES) * len(TARGET_TURNS)
    print(f"[runner] experiment_id={experiment_id} config_hash={cfg_hash[:12]} "
          f"seqs={len(cohort)} planned_calls={planned} workers={workers}")
    print(f"[runner] model={API_MODEL} @ {BASE_URL} temperature={TEMPERATURE} "
          f"max_tokens={MAX_TOKENS} thinking=provider_default", flush=True)

    ctx_map = build_scoring_contexts(
        cohort, cache_key=csha((cfg_hash, sorted(r["seq"] for r in cohort))))

    ckpt = Checkpoint(DB_PATH)
    ckpt.set_meta("experiment_id", experiment_id)
    ckpt.set_meta("config_hash", cfg_hash)
    ckpt.set_meta("cohort_sha256", cohort_sha)
    ckpt.set_meta("api_model", API_MODEL)
    ckpt.set_meta("base_url", BASE_URL)
    ckpt.set_meta("fh_system_prompt_sha256", system_prompt_sha)

    mirror_path = HERE / f"results_{experiment_id}.jsonl"

    progress = Progress(experiment_id, planned, cfg)
    chains = [(rec, b) for rec in cohort for b in BRANCHES]
    print(f"[runner] {len(chains)} chains; completed turns are skipped on resume", flush=True)

    status_counter = {"ok": 0, "error": 0}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for rec, b in chains:
            seq = rec["seq"]
            ctx_by_turn = {t: ctx_map[(seq, t)] for t in TARGET_TURNS}
            prefix_hash = csha(build_h5(rec))
            futures[pool.submit(chain_worker, rec, b, ctx_by_turn, ckpt, experiment_id,
                                cfg_hash, prefix_hash, progress, mirror_path)] = (seq, b)
        try:
            n = 0
            for fut in as_completed(futures):
                status, seq, b, err = fut.result()
                status_counter[status] += 1
                n += 1
                if n % 100 == 0 or n == len(futures):
                    print(f"[runner] chains settled {n}/{len(futures)} "
                          f"ok={status_counter['ok']} err={status_counter['error']} "
                          f"records={sum(progress.done.values())}", flush=True)
        except KeyboardInterrupt:
            print("[runner] interrupted; partial results kept; rerun to resume")
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    # ---- B6 vs C6 request-hash identity check (must be zero mismatches) ----
    rows = ckpt.all_results(experiment_id)
    b6 = {r["sequence_id"]: r["request_hash"] for r in rows
          if r["branch"] == "B" and r["turn"] == 6}
    c6 = {r["sequence_id"]: r["request_hash"] for r in rows
          if r["branch"] == "C" and r["turn"] == 6}
    mismatch = sorted(s for s in b6 if s in c6 and b6[s] != c6[s])
    progress.b6_c6_hash_mismatch = len(mismatch)

    errors = ckpt.all_errors(experiment_id)
    progress.stop()
    final = progress.snapshot()
    final["b6_c6_request_hash_mismatch_seqs"] = mismatch[:20]
    final["chain_errors"] = errors
    PROGRESS_PATH.write_text(json.dumps(final, ensure_ascii=False, indent=2))
    ckpt.set_meta("finished_at", now())
    ckpt.set_meta("done_records", str(sum(progress.done.values())))

    print(json.dumps({
        "experiment_id": experiment_id,
        "done_by_branch": final["done_by_branch"],
        "incomplete_chains": final["incomplete_chains"],
        "b6_c6_hash_mismatch": len(mismatch),
        "chain_errors": len(errors),
    }, ensure_ascii=False, indent=2))
    if errors or mismatch:
        print("[runner] INCOMPLETE: rerun the same command to resume failed chains")
        return 2
    (HERE / f"_COMPLETE_{experiment_id}").write_text(now())
    print("[runner] COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
