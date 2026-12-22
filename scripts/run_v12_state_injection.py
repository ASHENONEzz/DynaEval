#!/usr/bin/env python3
"""State-injection attribution experiment for DynaEval v12.

Hypothesis under test
---------------------
Model performance drops in dynamic multi-turn conversations mainly because
the model fails to track and reconstruct the evolving task state.

Experiment
----------
For each injection turn t (default 2..10), we replay the FH (full-history)
conversation for turns 1..t-1: user prompts come from the FH dataset and
assistant responses are taken verbatim from the existing FH run logs
(paired design -- identical prefixes across conditions).  At turn t the FH
user prompt is replaced by the self-contained ORACLE prompt for the same
(seq, turn), i.e. the complete correct state is injected.  We then measure
turn-t accuracy.

If injected accuracy recovers significantly toward the oracle upper bound
(and away from the FH baseline at the same turns), the multi-turn decline
is attributable to state tracking / reconstruction failures rather than to
the intrinsic difficulty of later turns.

All grading (scoring contexts, extraction, truncation) reuses the exact
machinery of scripts/run_evaluation.py so results are directly comparable.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_SCRIPTS_DIR = Path(__file__).parent.resolve()
_PROJECT_ROOT = _SCRIPTS_DIR.parent
for _p in (str(_PROJECT_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config
from tqdm import tqdm

from model import generate
from utils import date_str, load_jsonl, sanitize_model_name

_SCRIPTS_DIR = Path(__file__).parent.resolve()
_PROJECT_ROOT = _SCRIPTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import run_evaluation as rv  # noqa: E402  (reuses FH_SYSTEM_PROMPT, scoring, helpers)

from evaluation.final_answer import truncate_at_final  # noqa: E402
from evaluation.v12_scoring import build_scoring_context  # noqa: E402

CONDITION = "state_injection"
LOG_NAME = "dynaeval_v12_state_injection_run_{run}.jsonl"
RESULTS_NAME = "eval_results_state_injection_run_{run}.jsonl"
METRICS_NAME = "metrics_state_injection.json"

DEFAULT_INJECT_TURNS = "2-10"


def parse_turn_range(spec: str) -> List[int]:
    spec = spec.strip()
    if "-" in spec:
        lo, hi = spec.split("-", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(t) for t in spec.split(",") if t.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ministral-3-8b")
    parser.add_argument("--api-model", default=None,
                        help="Provider-facing model ID if different from --model")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--inject-turns", default=DEFAULT_INJECT_TURNS,
                        help="e.g. '2-10' or '2,5,9'")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-concurrent-seqs", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=config.TEMPERATURE_EVAL)
    parser.add_argument("--limit-seqs", type=int, default=None,
                        help="Smoke test: only evaluate the first N sequences")
    parser.add_argument("--fh-dataset", default=str(_PROJECT_ROOT / "data/dynaeval_dataset_v12.jsonl"))
    parser.add_argument("--oracle-dataset", default=str(_PROJECT_ROOT / "data/dynaeval_dataset_v12_oracle.jsonl"))
    parser.add_argument("--log-root", default=str(_PROJECT_ROOT / "logs_test/state_pressure_v12"))
    parser.add_argument("--results-root", default=str(_PROJECT_ROOT / "results_test/state_pressure_v12"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "dummy"))
    parser.add_argument("--request-retries", type=int, default=config.MAX_RETRIES)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def load_fh_history(
    log_root: Path,
    model_safe: str,
    runs: List[int],
) -> Dict[Tuple[int, str, int], Dict[str, Any]]:
    """Load (run, seq, turn) -> fh log record with raw_response."""
    history: Dict[Tuple[int, str, int], Dict[str, Any]] = {}
    for run in runs:
        # IMPORTANT: always load the FH (full_history) log as the prefix
        # source. Never fall back to this experiment's own injection log,
        # otherwise re-runs would replay injected answers as history.
        log_path = log_root / model_safe / f"dynaeval_v12_full_history_run_{run}.jsonl"
        if not log_path.exists():
            raise FileNotFoundError(
                f"FH log not found for run {run}: {log_path} "
                f"(fh/oracle baselines must exist for the paired design)"
            )
        records = load_jsonl(log_path)
        n = 0
        for rec in records:
            key = (run, str(rec.get("sequence_id")), int(rec.get("turn_index", -1)))
            history[key] = rec
            n += 1
        print(f"[inject] FH history run_{run}: {n} records from {log_path.name}")
    return history


def build_injection_messages(
    fh_turns: Dict[int, "rv.V12Turn"],
    oracle_turn: "rv.V12Turn",
    fh_history: Dict[int, str],
    system_prompt: str,
) -> List[Dict[str, str]]:
    """FH system prompt + FH prefix (turns 1..t-1) + ORACLE prompt at turn t."""
    messages = [{"role": "system", "content": system_prompt}]
    target = oracle_turn.turn
    for turn_index in sorted(fh_turns):
        if turn_index >= target:
            break
        messages.append({"role": "user", "content": fh_turns[turn_index].prompt})
        previous = fh_history.get(turn_index)
        if previous:
            messages.append({"role": "assistant", "content": previous})
    messages.append({"role": "user", "content": oracle_turn.prompt})
    return messages


def exact_binomial_p(b: int, n: int) -> float:
    """Two-sided exact binomial test p-value for b successes out of n (p=0.5)."""
    from math import comb
    if n == 0:
        return 1.0
    k = min(b, n - b)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def mcnemar_paired(
    injection: Dict[Tuple[str, int], bool],
    fh: Dict[Tuple[str, int], bool],
) -> Dict[str, Any]:
    """Paired McNemar test between injection and FH on identical (seq) keys.

    b = FH wrong -> injection right (injection rescues)
    c = FH right -> injection wrong (injection harms)
    """
    keys = sorted(set(injection) & set(fh))
    b = sum(1 for k in keys if not fh[k] and injection[k])
    c = sum(1 for k in keys if fh[k] and not injection[k])
    n = b + c
    p = exact_binomial_p(min(b, c), n) if n > 0 else 1.0
    return {
        "paired_sequences": len(keys),
        "fh_wrong_injection_right": b,
        "fh_right_injection_wrong": c,
        "mcnemar_chi2": ((abs(b - c) - 1) ** 2 / (b + c)) if n > 0 else 0.0,
        "p_value": p,
    }


def main() -> None:
    args = parse_args()
    model = args.model
    api_model = args.api_model or model
    model_safe = sanitize_model_name(model)
    inject_turns = parse_turn_range(args.inject_turns)
    runs = list(range(1, args.runs + 1))

    config.OPENAI_BASE_URL = args.base_url
    config.OPENAI_API_KEY = args.api_key or "dummy"

    print("[inject] DynaEval v12 State-Injection Attribution Experiment")
    print(f"[inject] Date: {date_str()}")
    print(f"[inject] Model: {model} (api: {api_model})")
    print(f"[inject] Endpoint: {config.OPENAI_BASE_URL}")
    print(f"[inject] Inject turns: {inject_turns}  Runs: {runs}")
    print(f"[inject] Workers: {args.max_concurrent_seqs}  Max tokens: {args.max_tokens}")

    database_metadata = rv._load_database_metadata(
        _PROJECT_ROOT / "data/dynaeval_dataset_v12.database_metadata.jsonl"
    )
    hardness_path = _PROJECT_ROOT / "data/spider_v12_generation/database_generated_hardness.jsonl"
    database_hardness = (
        rv._load_database_hardness(hardness_path) if hardness_path.exists() else {}
    )

    fh_sequences = rv._load_v12_sequences(
        Path(args.fh_dataset), database_metadata, database_hardness
    )
    oracle_sequences = rv._load_v12_sequences(
        Path(args.oracle_dataset), database_metadata, database_hardness
    )
    seqs = sorted(oracle_sequences, key=rv._seq_sort_key)
    if args.limit_seqs:
        seqs = seqs[: args.limit_seqs]
    print(f"[inject] Sequences: {len(seqs)}")

    fh_history = load_fh_history(Path(args.log_root), model_safe, runs)

    # ------------------------------------------------------------------
    # Build task list and preflight missing prefix histories
    # ------------------------------------------------------------------
    tasks: List[Tuple[int, str, int]] = []  # (run, seq, inject_turn)
    missing_prefix = 0
    for run in runs:
        for seq in seqs:
            fh_turns = fh_sequences.get(seq, [])
            fh_turn_map = {t.turn: t for t in fh_turns}
            for t in inject_turns:
                oracle_turn = next((x for x in oracle_sequences[seq] if x.turn == t), None)
                if oracle_turn is None:
                    continue
                prefix_ok = all(
                    (run, seq, i) in fh_history for i in range(1, t)
                )
                if not prefix_ok:
                    missing_prefix += 1
                    continue
                tasks.append((run, seq, t))
    if missing_prefix:
        print(f"[inject] WARNING: {missing_prefix} tasks skipped due to missing FH prefix history")
    print(f"[inject] Total injection tasks: {len(tasks)}")
    if not tasks:
        print("[inject] Nothing to do.")
        return

    # ------------------------------------------------------------------
    # Compile scoring contexts once (oracle turn per (seq, t))
    # ------------------------------------------------------------------
    scoring_keys = {(seq, t) for (_run, seq, t) in tasks}
    scoring_turns_by_key = {}
    for seq, t in scoring_keys:
        oracle_turn = next(x for x in oracle_sequences[seq] if x.turn == t)
        scoring_turns_by_key[(seq, t)] = oracle_turn
    print(f"[inject] Compiling {len(scoring_turns_by_key)} scoring contexts ...")
    scoring_contexts = rv.compile_scoring_contexts(scoring_turns_by_key)

    log_dir = Path(args.log_root) / model_safe
    results_dir = Path(args.results_root) / model_safe
    log_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    log_lock = threading.Lock()
    counters_lock = threading.Lock()
    counters = {"done": 0, "correct": 0}

    # ------------------------------------------------------------------
    # Worker
    # ------------------------------------------------------------------
    def run_task(run: int, seq: str, t: int) -> None:
        log_path = log_dir / LOG_NAME.format(run=run)
        fh_turn_map = {x.turn: x for x in fh_sequences.get(seq, [])}
        oracle_turn = next(x for x in oracle_sequences[seq] if x.turn == t)
        history = {
            i: str(fh_history[(run, seq, i)]["raw_response"])
            for i in range(1, t)
        }
        messages = build_injection_messages(
            fh_turn_map, oracle_turn, history, rv.FH_SYSTEM_PROMPT
        )
        response_obj = generate(
            messages=messages,
            model=api_model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            return_metadata=True,
            stream=False,
            stop_after=None,
            max_retries=args.request_retries,
        )
        raw_response_full = str(response_obj["message"])
        raw_response, _cutoff, _cut_method = truncate_at_final(
            raw_response_full, allow_box_fallback=True
        )
        scoring_context = scoring_contexts[(seq, t)]
        scored = rv.score_response(
            raw_response,
            scoring_context,
            finish_reason=(
                None
                if response_obj.get("finish_reason") is None
                else str(response_obj.get("finish_reason"))
            ),
        )
        result = rv.V12Result(
            sequence_id=seq,
            turn_index=t,
            condition=CONDITION,
            domain=oracle_turn.domain,
            level=oracle_turn.level,
            prompt=oracle_turn.prompt,
            model_answer=scored.model_answer,
            reference_answer=oracle_turn.answer,
            is_correct=scored.is_correct,
            score=scored.score,
            raw_response=raw_response,
            boxed_found=scored.boxed_found,
            boxed_count=scored.boxed_count,
            grading_method=scored.grading_method,
            judge_status=scored.judge_status,
            judge_error=scored.judge_error,
            prompt_tokens=int(response_obj.get("prompt_tokens", 0) or 0),
            completion_tokens=int(response_obj.get("completion_tokens", 0) or 0),
            finish_reason=response_obj.get("finish_reason"),
            cost_usd=float(response_obj.get("total_usd", 0.0)),
            logged_at=date_str(),
            run_index=run,
            raw_response_full=raw_response_full,
            protocol_version=rv.CURRENT_PROTOCOL_VERSION,
            database_scoring_version=(
                rv.DATABASE_SCORING_VERSION if oracle_turn.domain == "database" else None
            ),
            received_usage=response_obj.get("received_usage"),
            billed_usage=response_obj.get("billed_usage"),
        )
        # NOTE: _append_jsonl_many acquires `log_lock` internally; do NOT
        # wrap it in another `with log_lock:` (threading.Lock is not
        # reentrant -> deadlock).
        rv._append_jsonl_many(log_path, [result.to_dict()], log_lock)
        with counters_lock:
            counters["done"] += 1
            counters["correct"] += int(scored.is_correct)

        if args.verbose:
            status = "OK" if scored.is_correct else "NO"
            tqdm.write(
                f"[inject] run={run} seq={seq} t={t} {oracle_turn.domain} {status}"
            )

    # ------------------------------------------------------------------
    # Resume support: skip already-logged tasks
    # ------------------------------------------------------------------
    pending: List[Tuple[int, str, int]] = []
    for (run, seq, t) in tasks:
        log_path = log_dir / LOG_NAME.format(run=run)
        if log_path.exists():
            with open(log_path, "r", encoding="utf-8") as stream:
                pass
    # efficient resume via cached index
    done_keys = set()
    for run in runs:
        log_path = log_dir / LOG_NAME.format(run=run)
        if log_path.exists():
            for rec in load_jsonl(log_path):
                done_keys.add((int(rec.get("run_index", run)), str(rec.get("sequence_id")), int(rec.get("turn_index"))))
    pending = [k for k in tasks if k not in done_keys]
    print(f"[inject] Already done: {len(tasks) - len(pending)}  Pending: {len(pending)}")

    progress = tqdm(total=len(pending), desc="state-injection", unit="req")
    workers = max(1, args.max_concurrent_seqs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_task, run, seq, t): (run, seq, t) for (run, seq, t) in pending}
        try:
            for future in as_completed(futures):
                future.result()
                progress.update(1)
        except KeyboardInterrupt:
            print("\n[inject] Interrupted -- partial results kept, rerun to resume.")
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            progress.close()

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    all_records: List[dict] = []
    for run in runs:
        log_path = log_dir / LOG_NAME.format(run=run)
        if log_path.exists():
            all_records.extend(load_jsonl(log_path))
    # keep only the requested inject turns / seqs
    all_records = [
        r for r in all_records
        if int(r.get("turn_index", -1)) in set(inject_turns)
        and str(r.get("sequence_id")) in set(seqs)
    ]

    metrics: Dict[str, Any] = {
        "model": model,
        "mode": "state_injection",
        "condition": CONDITION,
        "inject_turns": inject_turns,
        "requested_runs": args.runs,
        "endpoint": config.OPENAI_BASE_URL,
        "generated_at": date_str(),
    }
    runs_metrics: Dict[str, Any] = {}
    for run in runs:
        recs = [r for r in all_records if int(r.get("run_index", -1)) == run]
        if not recs:
            continue
        runs_metrics[f"run_{run}"] = rv.compute_v12_metrics(recs)
    metrics["runs"] = runs_metrics
    if runs_metrics:
        metrics["summary"] = rv.summarize_runs(runs_metrics)

    # ------------------------------------------------------------------
    # Paired comparison against FH baseline per injection turn
    # ------------------------------------------------------------------
    fh_results: Dict[Tuple[int, str, int], bool] = {}
    for run in runs:
        fh_res_path = results_dir / f"eval_results_fh_run_{run}.jsonl"
        if not fh_res_path.exists():
            continue
        for rec in load_jsonl(fh_res_path):
            fh_results[(int(rec.get("run_index", run)), str(rec.get("sequence_id")), int(rec.get("turn_index")))] = bool(rec.get("is_correct"))

    by_inject_turn: Dict[str, Any] = {}
    for t in inject_turns:
        inj_correct = {
            (str(r["sequence_id"]), int(r.get("run_index", -1))): bool(r.get("is_correct"))
            for r in all_records if int(r.get("turn_index", -1)) == t
        }
        fh_correct = {
            (seq_id, run): correct
            for (run, seq_id, turn), correct in fh_results.items()
            if turn == t and (seq_id, run) in inj_correct
        }
        inj_acc = sum(inj_correct.values()) / len(inj_correct) if inj_correct else None
        fh_acc = sum(fh_correct.values()) / len(fh_correct) if fh_correct else None
        entry: Dict[str, Any] = {
            "n": len(inj_correct),
            "injection_accuracy": inj_acc,
            "fh_paired_accuracy": fh_acc,
            "delta": (inj_acc - fh_acc) if (inj_acc is not None and fh_acc is not None) else None,
        }
        if fh_correct:
            entry["mcnemar"] = mcnemar_paired(inj_correct, fh_correct)
        by_inject_turn[str(t)] = entry
    metrics["paired_vs_fh_by_turn"] = by_inject_turn

    # oracle reference accuracies per turn (from existing metrics file if present)
    oracle_metrics_path = results_dir / "metrics_oracle.json"
    fh_metrics_path = results_dir / "metrics_fh.json"
    for label, mpath in (("oracle_by_turn_mean", oracle_metrics_path), ("fh_by_turn_mean", fh_metrics_path)):
        if mpath.exists():
            try:
                mm = json.loads(mpath.read_text(encoding="utf-8"))
                summary = next(iter(mm.values())).get("summary", {})
                metrics[label] = summary.get("accuracy_by_turn", {}).get("mean", {})
            except Exception:
                pass

    metrics_path = results_dir / METRICS_NAME
    rv._save_json_atomic(metrics, metrics_path)
    print(f"[inject] Metrics written to {metrics_path}")
    print(json.dumps(by_inject_turn, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
