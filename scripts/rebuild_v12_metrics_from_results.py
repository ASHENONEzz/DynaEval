#!/usr/bin/env python3
"""Rebuild aggregate v12 metrics from existing result JSONL files.

This is intended for offline regrading workflows: model responses remain
unchanged, result rows are rescored in place, and the metrics JSON files are
then regenerated without invoking the model or consulting the current prompts.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.v12_scoring import DATABASE_SCORING_VERSION
from scripts.run_evaluation import (
    MODE_CONFIG,
    build_aggregate_metrics,
    compute_v12_metrics,
    _save_json_atomic,
)
from utils import load_jsonl, sanitize_model_name


ROOT_DIR = Path(__file__).resolve().parents[1]


def _load_existing_runs(path: Path, model: str) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    model_payload = payload.get(model, {})
    runs = model_payload.get("runs", {}) if isinstance(model_payload, dict) else {}
    return runs if isinstance(runs, dict) else {}


def _validate_records(records: list[dict], path: Path, run_index: int) -> None:
    seen: set[tuple[str, int]] = set()
    for row_number, record in enumerate(records, start=1):
        key = (str(record.get("sequence_id", "")), int(record.get("turn_index", 0)))
        if not key[0] or key[1] <= 0:
            raise ValueError(f"{path}:{row_number}: invalid sequence/turn key {key!r}")
        if key in seen:
            raise ValueError(f"{path}:{row_number}: duplicate sequence/turn key {key!r}")
        seen.add(key)
        stored_run = int(record.get("run_index", run_index))
        if stored_run != run_index:
            raise ValueError(
                f"{path}:{row_number}: run_index={stored_run}, expected {run_index}"
            )


def _protocol_summary(records: list[dict]) -> str:
    versions = {
        str(record.get("protocol_version", "legacy-boxed-v12"))
        for record in records
    }
    return next(iter(versions)) if len(versions) == 1 else "mixed:" + ",".join(sorted(versions))


def rebuild_mode(
    *,
    model: str,
    mode: str,
    runs: int,
    model_dir: Path,
) -> Path:
    config = MODE_CONFIG[mode]
    metrics_path = model_dir / str(config["default_metrics_name"])
    existing_runs = _load_existing_runs(metrics_path, model)
    run_metrics: Dict[str, Dict[str, Any]] = {}

    result_stem = Path(str(config["default_results_name"])).stem
    result_suffix = Path(str(config["default_results_name"])).suffix
    for run_index in range(1, runs + 1):
        result_path = model_dir / f"{result_stem}_run_{run_index}{result_suffix}"
        if not result_path.exists():
            raise FileNotFoundError(result_path)
        records = load_jsonl(result_path)
        _validate_records(records, result_path, run_index)

        metrics = compute_v12_metrics(records)
        old = existing_runs.get(f"run_{run_index}", {})
        for field in ("context_estimate_before_inference", "endpoint"):
            if field in old:
                metrics[field] = old[field]
        metrics.update(
            {
                "model": model,
                "mode": mode,
                "condition": str(config["condition"]),
                "run_index": run_index,
                "protocol_version": _protocol_summary(records),
                "database_scoring_version": DATABASE_SCORING_VERSION,
                "metrics_rebuilt_offline": True,
            }
        )
        run_metrics[f"run_{run_index}"] = metrics

    aggregate = build_aggregate_metrics(
        model=model,
        mode=mode,
        condition=str(config["condition"]),
        requested_runs=runs,
        run_metrics=run_metrics,
    )
    aggregate[model]["database_scoring_version"] = DATABASE_SCORING_VERSION
    aggregate[model]["metrics_rebuilt_at_utc"] = datetime.now(timezone.utc).isoformat()
    if metrics_path.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = metrics_path.with_name(
            metrics_path.name + f".before_database_regrade_{stamp}.bak"
        )
        shutil.copy2(metrics_path, backup)
    _save_json_atomic(aggregate, metrics_path)
    return metrics_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild v12 metrics from existing per-run result JSONL files"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--runs", type=int, required=True)
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=tuple(MODE_CONFIG),
        default=list(MODE_CONFIG),
    )
    parser.add_argument(
        "--results-dir",
        default=str(ROOT_DIR / "results_test" / "state_pressure_v12"),
        help="Directory containing the sanitized model subdirectory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs <= 0:
        raise ValueError("--runs must be positive")
    model_dir = Path(args.results_dir) / sanitize_model_name(args.model)
    for mode in args.mode:
        path = rebuild_mode(
            model=args.model,
            mode=mode,
            runs=args.runs,
            model_dir=model_dir,
        )
        print(f"[metrics] rebuilt {path}")


if __name__ == "__main__":
    main()
