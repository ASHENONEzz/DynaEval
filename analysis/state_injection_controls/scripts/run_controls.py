#!/usr/bin/env python3
"""Run the three state-injection control conditions for DynaEval v12.

Reuses run_evaluation.py infrastructure (FH system prompt, v12 sequences,
scoring contexts, deterministic scoring) and the frozen materials produced by
build_materials.py. Each condition appends its block after the verbatim FH
target prompt; the history prefix is byte-identical across conditions and
identical to the original FH run-1 construction.

Checkpointing: every finished generation is appended immediately; reruns skip
already-logged (condition, seq, turn) keys and never overwrite successes.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPTS_DIR.parent
PROJECT_ROOT = OUT_DIR.parent.parent
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_evaluation as rv  # noqa: E402
import config  # noqa: E402
from tqdm import tqdm  # noqa: E402

from evaluation.final_answer import truncate_at_final  # noqa: E402
from model import generate  # noqa: E402
from utils import date_str, load_jsonl  # noqa: E402

CONDITIONS = ("review_reminder", "historical_recap", "effective_state", "simultaneous_fh")
LOG_NAME = "controls_{condition}_run_1.jsonl"
PILOT_LOG_NAME = "pilot_{condition}.jsonl"


def parse_args():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--instances", default=None, help="instances jsonl; default = main cohort")
    ap.add_argument("--pilot", action="store_true", help="use pilot instances & log names")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--api-model", default=None)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default="dummy")
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--temperature", type=float, default=config.TEMPERATURE_EVAL)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--request-retries", type=int, default=config.MAX_RETRIES)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--log-subdir", default=None, help="subdirectory under logs/ keyed by model (multi-model extension)")
    return ap.parse_args()


def log_path_for(out: Path, condition: str, pilot: bool, subdir: str = "") -> Path:
    name = (PILOT_LOG_NAME if pilot else LOG_NAME).format(condition=condition)
    base = out / "logs" / subdir if subdir else out / "logs"
    return base / name


def done_keys(path: Path):
    keys = set()
    if path.exists():
        for rec in load_jsonl(path):
            keys.add((str(rec["sequence_id"]), int(rec["turn_index"])))
    return keys


def main() -> int:
    args = parse_args()
    api_model = args.api_model or args.model

    # Frozen generation behaviour (see controls_spec.md section 3)
    config.QWEN_THINKING = "disabled"
    config.OPENAI_BASE_URL = args.base_url
    config.OPENAI_API_KEY = args.api_key or "dummy"

    instances_path = Path(args.instances) if args.instances else (
        OUT_DIR / "materials" / ("instances_pilot.jsonl" if args.pilot else "instances_main.jsonl")
    )
    instances = [json.loads(l) for l in open(instances_path, encoding="utf-8")]
    print(f"[controls] instances: {len(instances)} from {instances_path.name}")
    print(f"[controls] endpoint: {config.OPENAI_BASE_URL}  model: {api_model}")
    print(f"[controls] temperature={args.temperature} max_tokens={args.max_tokens} workers={args.workers} thinking=disabled")

    # Scoring contexts from the FH turns (same rules as the FH baseline scores)
    database_metadata = rv._load_database_metadata(
        PROJECT_ROOT / "data/dynaeval_dataset_v12.database_metadata.jsonl"
    )
    hardness_path = PROJECT_ROOT / "data/spider_v12_generation/database_generated_hardness.jsonl"
    database_hardness = rv._load_database_hardness(hardness_path) if hardness_path.exists() else {}
    fh_sequences = rv._load_v12_sequences(
        PROJECT_ROOT / "data/dynaeval_dataset_v12.jsonl", database_metadata, database_hardness
    )
    fh_turn_by_key = {}
    for seq, turns in fh_sequences.items():
        for t in turns:
            fh_turn_by_key[(seq, t.turn)] = t
    scoring_turns = {}
    for inst in instances:
        key = (str(inst["seq"]), int(inst["turn"]))
        scoring_turns[key] = fh_turn_by_key[key]
    print(f"[controls] compiling {len(scoring_turns)} scoring contexts ...")
    scoring_contexts = rv.compile_scoring_contexts(scoring_turns)

    log_lock = threading.Lock()
    counters = {"done": 0, "correct": 0, "errors": 0, "no_final": 0, "failed": 0}
    counters_lock = threading.Lock()

    def run_task(inst: dict, condition: str):
        seq, turn = str(inst["seq"]), int(inst["turn"])
        block = inst["appended"].get(condition, "")
        final_user = inst["target_prompt"] + ("\n\n" + block if block else "")
        messages = (
            [{"role": "system", "content": rv.FH_SYSTEM_PROMPT}]
            + list(inst["history"])
            + [{"role": "user", "content": final_user}]
        )
        try:
            response_obj = generate(
                messages=messages,
                model=api_model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                return_metadata=True,
                stream=True,
                stop_after="</FINAL>",
                max_retries=args.request_retries,
            )
        except Exception as exc:
            # Failed generation: no row is written, so the key stays pending and
            # a later resume retries it. The run itself continues.
            with counters_lock:
                counters["failed"] += 1
            print(f"[controls] task failed after retries: {condition} {seq} T{turn}: {type(exc).__name__}: {str(exc)[:140]}", flush=True)
            return
        raw_full = str(response_obj["message"])
        raw, _cutoff, _cut_method = truncate_at_final(raw_full, allow_box_fallback=True)
        scored = rv.score_response(
            raw,
            scoring_contexts[(seq, turn)],
            finish_reason=(None if response_obj.get("finish_reason") is None else str(response_obj.get("finish_reason"))),
        )
        result = rv.V12Result(
            sequence_id=seq,
            turn_index=turn,
            condition=condition,
            domain=inst["domain"],
            level=inst.get("level", ""),
            prompt=inst["target_prompt"],
            model_answer=scored.model_answer,
            reference_answer=inst["reference_answer"],
            is_correct=scored.is_correct,
            score=scored.score,
            raw_response=raw,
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
            run_index=1,
            raw_response_full=raw_full,
            protocol_version=rv.CURRENT_PROTOCOL_VERSION,
            database_scoring_version=(rv.DATABASE_SCORING_VERSION if inst["domain"] == "database" else None),
            received_usage=response_obj.get("received_usage"),
            billed_usage=response_obj.get("billed_usage"),
        ).to_dict()
        result["appended_sha256"] = inst["appended_sha256"].get(condition, "")
        result["messages_sha256"] = inst["messages_sha256"].get(condition, "")
        result["api_model"] = api_model
        result["api_base_url"] = config.OPENAI_BASE_URL
        result["thinking_mode"] = "disabled"
        result["cohort"] = inst.get("cohort", "main")
        path = log_path_for(OUT_DIR, condition, args.pilot, args.log_subdir or "")
        path.parent.mkdir(parents=True, exist_ok=True)
        rv._append_jsonl_many(path, [result], log_lock)
        with counters_lock:
            counters["done"] += 1
            counters["correct"] += int(scored.is_correct)
            counters["no_final"] += int(not scored.boxed_found)
            if scored.grading_method.startswith("problem_item"):
                counters["errors"] += 1

    # Task list with resume
    tasks = []
    skipped = 0
    for cond in args.conditions:
        dk = done_keys(log_path_for(OUT_DIR, cond, args.pilot, args.log_subdir or ""))
        for inst in instances:
            key = (str(inst["seq"]), int(inst["turn"]))
            if key in dk:
                skipped += 1
            else:
                tasks.append((inst, cond))
    print(f"[controls] already done: {skipped}  pending: {len(tasks)}")
    if not tasks:
        print("[controls] nothing to do")
        return 0

    progress = tqdm(total=len(tasks), desc="controls", unit="req")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_task, inst, cond): (inst, cond) for inst, cond in tasks}
        try:
            for fut in as_completed(futures):
                fut.result()
                progress.update(1)
        except KeyboardInterrupt:
            print("\n[controls] interrupted -- partial results kept; rerun to resume")
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            progress.close()

    print("[controls] counters:", json.dumps(counters))
    return 0


if __name__ == "__main__":
    sys.exit(main())
