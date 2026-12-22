"""Offline integrity checks for the two paired benchmark views and scoring files."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    fh = read_jsonl(DATA / "dynaeval_dataset_v12.jsonl")
    oracle = read_jsonl(DATA / "dynaeval_dataset_v12_oracle.jsonl")
    assert len(fh) == len(oracle) == 5973, "Unexpected dataset row count"

    def index(rows: list[dict]) -> dict[tuple[str, int], dict]:
        out = {}
        for row in rows:
            key = (str(row["seq"]), int(row["turn"]))
            assert key not in out, f"Duplicate turn: {key}"
            out[key] = row
        return out

    a, b = index(fh), index(oracle)
    assert a.keys() == b.keys(), "FH and Oracle turn keys differ"
    seq_turns: dict[str, set[int]] = defaultdict(set)
    domain_by_seq = {}
    for (seq, turn), row in a.items():
        paired = b[(seq, turn)]
        assert all(row[k] == paired[k] for k in ("domain", "answer", "level")), (
            f"Paired target mismatch: {(seq, turn)}"
        )
        seq_turns[seq].add(turn)
        domain_by_seq.setdefault(seq, row["domain"])
        assert domain_by_seq[seq] == row["domain"]
    assert len(seq_turns) == 543
    assert all(turns == set(range(1, 12)) for turns in seq_turns.values())
    assert Counter(domain_by_seq.values()) == {"math": 193, "code": 150, "database": 200}

    metadata = read_jsonl(DATA / "dynaeval_dataset_v12.database_metadata.jsonl")
    mapping = {str(row["seq"]): row["db_id"] for row in metadata}
    assert len(mapping) == len(metadata) == 200
    assert set(mapping) == {s for s, domain in domain_by_seq.items() if domain == "database"}
    db_root = DATA / "raw/spider/spider_data/database"
    for db_id in set(mapping.values()):
        path = db_root / db_id / f"{db_id}.sqlite"
        assert path.is_file(), f"Missing SQLite scoring fixture: {path}"
        with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as conn:
            conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()

    hardness = read_jsonl(DATA / "spider_v12_generation/database_generated_hardness.jsonl")
    assert len(hardness) == 2200, "Unexpected database hardness row count"
    assert len(set(mapping.values())) == 127
    assert {(str(r["seq"]), int(r["turn"])) for r in hardness} == {
        (seq, turn) for seq in mapping for turn in range(1, 12)
    }, "Missing or duplicated SQL difficulty labels"
    assert all(mapping[str(r["seq"])] == r["db_id"] for r in hardness)
    print(
        f"OK: two aligned datasets, {len(seq_turns)} sequences, {len(fh)} turns each, "
        f"{len(set(mapping.values()))} SQLite scoring fixtures"
    )


if __name__ == "__main__":
    main()
