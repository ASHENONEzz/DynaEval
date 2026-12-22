#!/usr/bin/env python3
"""Shared IO, hashing and typed-atom utilities for the state heatmap extraction.

Scope: Qwen3-8B / full_history run 1 only. Read-only on raw logs and scores.
GT truth order: the user prompt chain actually received by the model is primary;
the dataset reference answer and the oracle prompt are cross-checks that are
never allowed to silently overwrite FH-derived facts.
"""
from __future__ import annotations

import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG_FH = ROOT / 'logs_test/state_pressure_v12/qwen3-8b/dynaeval_v12_full_history_run_1.jsonl'
LOG_ORACLE = ROOT / 'logs_test/state_pressure_v12/qwen3-8b/dynaeval_v12_oracle_run_1.jsonl'
EVAL_FH = ROOT / 'results_test/state_pressure_v12/qwen3-8b/eval_results_fh_run_1.jsonl'
DATASET = ROOT / 'data/dynaeval_dataset_v12.jsonl'
DATASET_ORACLE = ROOT / 'data/dynaeval_dataset_v12_oracle.jsonl'
# Kept for compatibility with the material builder; sqlglot is installed
# from requirements.txt in this standalone release.
LOCAL_DEPS = ROOT / 'analysis/fh_state_attribution/local_deps'
VERSION = 'hsh-full-v1'
TURNS = list(range(1, 12))


def digest_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def digest_file(path: Path) -> str:
    return digest_text(path.read_text())


def canonical_key(seq, turn) -> tuple:
    return (str(seq), int(turn))


def load_jsonl_keyed(path: Path, seq_field: str, turn_field: str) -> dict:
    """Load a jsonl keyed by (seq:str, turn:int); duplicate keys must agree."""
    rows: dict[tuple, dict] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        k = canonical_key(row[seq_field], row[turn_field])
        if k in rows and rows[k] != row:
            raise ValueError(f'conflicting duplicate key {k} in {path}')
        rows[k] = row
    return rows


def load_fh_log() -> dict:
    return load_jsonl_keyed(LOG_FH, 'sequence_id', 'turn_index')


def load_oracle_log() -> dict:
    return load_jsonl_keyed(LOG_ORACLE, 'sequence_id', 'turn_index')


def load_eval() -> dict:
    return load_jsonl_keyed(EVAL_FH, 'sequence_id', 'turn_index')


def seq_ids(log: dict) -> list:
    ids = sorted({s for s, _ in log}, key=lambda x: int(x))
    return ids


def seq_domain(log: dict, seq: str) -> str:
    return log[(seq, 1)]['domain']


def load_sqlglot():
    """Import the pinned SQL parser used by the analysis."""
    import sqlglot
    return sqlglot


def norm_number(tok: str):
    """Normalize a numeric literal to int or exact Fraction string."""
    t = tok.strip().replace(',', '')
    neg = t.startswith('-')
    t = t.lstrip('-')
    try:
        v = Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None
    if neg:
        v = -v
    return int(v) if v.denominator == 1 else str(v)


def typed_scalar(raw: str):
    """String -> typed value: int, str (quote-stripped) or None."""
    raw = raw.strip()
    m = re.fullmatch(r"'([^']*)'|\"([^\"]*)\"", raw)
    if m:
        return m.group(1) or m.group(2)
    n = norm_number(raw)
    if n is not None:
        return n
    return raw


def scalar_str(v) -> str:
    """Canonical string for a typed scalar (stable atom keys)."""
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, (int, Fraction)):
        f = Fraction(v)
        return str(int(f)) if f.denominator == 1 else str(f)
    if isinstance(v, str) and re.fullmatch(r'-?\d+(/\d+)?', v):
        return str(v)
    return str(v)


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + '\n')


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + '\n')
