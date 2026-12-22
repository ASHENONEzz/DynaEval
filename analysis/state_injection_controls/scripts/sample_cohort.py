#!/usr/bin/env python3
"""Frozen cohort sampling for the state-injection controls experiment.

Pool = conversations in FH run 1 with complete T1-T10 and non-empty raw_response.
The script never reads `is_correct` (no outcome-based selection is possible).

Seed 20260916. Main cohort: 30 per domain. Backup: 15 per domain, drawn from
the remainder. Outputs under <out>/sampling/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent.parent.parent  # analysis/state_injection_controls/scripts -> dynaeval
for _p in (str(PROJECT_ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SEED = 20260916
DOMAINS = ("math", "code", "database")
MAIN_N = 30
BACKUP_N = 15


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fh-run1-log", default=str(PROJECT_ROOT / "logs_test/state_pressure_v12/qwen3-8b/dynaeval_v12_full_history_run_1.jsonl"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "analysis/state_injection_controls"))
    args = ap.parse_args()

    log_path = Path(args.fh_run1_log)
    out_dir = Path(args.out)
    sampling_dir = out_dir / "sampling"
    sampling_dir.mkdir(parents=True, exist_ok=True)

    pool = defaultdict(list)
    domain_of = {}
    turns_by_seq = defaultdict(set)
    bad_resp = set()
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            seq = str(rec["sequence_id"])
            turn = int(rec["turn_index"])
            domain_of[seq] = rec["domain"]
            turns_by_seq[seq].add(turn)
            if 1 <= turn <= 10 and not str(rec.get("raw_response") or "").strip():
                bad_resp.add(seq)

    for seq, domain in domain_of.items():
        if domain in DOMAINS and set(range(1, 11)).issubset(turns_by_seq[seq]) and seq not in bad_resp:
            pool[domain].append(seq)

    rng = random.Random(SEED)
    main_cohort, backup_cohort = {}, {}
    for domain in DOMAINS:
        ids = sorted(pool[domain], key=lambda s: (int(s) if s.isdigit() else 10**12, s))
        chosen = rng.sample(ids, MAIN_N)
        rest = [s for s in ids if s not in set(chosen)]
        backup = rng.sample(rest, min(BACKUP_N, len(rest)))
        main_cohort[domain] = chosen
        backup_cohort[domain] = backup

    meta = {
        "seed": SEED,
        "created_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "pool_sizes": {d: len(pool[d]) for d in DOMAINS},
        "main_sizes": {d: len(main_cohort[d]) for d in DOMAINS},
        "backup_sizes": {d: len(backup_cohort[d]) for d in DOMAINS},
        "inputs": {
            str(log_path): sha256_file(log_path),
        },
        "selection_rule": "sorted numeric seq ids; random.Random(20260916).sample; main first, backup from remainder; domains processed in order math, code, database",
        "note": "is_correct was never read; selection uses T1-T10 completeness and non-empty raw_response only",
    }
    (sampling_dir / "main_cohort.json").write_text(json.dumps(main_cohort, indent=2) + "\n")
    (sampling_dir / "backup_cohort.json").write_text(json.dumps(backup_cohort, indent=2) + "\n")
    (sampling_dir / "sampling_log.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    print("main:", main_cohort)
    return 0


if __name__ == "__main__":
    sys.exit(main())
