# DynaEval v12 dataset card

DynaEval measures whether a language model can apply successive revisions to the same task. Each sequence starts with a task and continues through ten updates. Treat this as an evaluation set. Keep whole sequences together when sampling or resampling, since later turns depend on earlier ones.

| Domain | Sequences | Turns per view | Target |
| --- | ---: | ---: | --- |
| Mathematics | 193 | 2,123 | Mathematical answer |
| Code | 150 | 1,650 | Python implementation or requested value |
| Database | 200 | 2,200 | SQLite query |
| Total | 543 | 5,973 | |

## Files and schema

[Import the supplement](../README.md#load-the-benchmark) to populate these local paths.

- Incremental prompts (`dynaeval_dataset_v12.jsonl`) supply FH. Complete tasks (`dynaeval_dataset_v12_oracle.jsonl`) supply Oracle and OST.
- Each UTF-8 JSON line has integer sequence ID `seq`, integer `turn` (1–11), `domain` (math, code, database), model input `prompt`, difficulty label `level` and reference string `answer`.
- Join on `(seq, turn)`. The two views share targets. Counting both as independent examples would double the evaluation set. Keep answers out of model inputs.
- Database metadata (`dynaeval_dataset_v12.database_metadata.jsonl`) maps each database sequence to its Spider ID and source record. The scorer reads `raw/spider/spider_data/database/<db_id>/<db_id>.sqlite`. Generated SQL difficulty (`spider_v12_generation/database_generated_hardness.jsonl`) supplies turn-specific strata for database analysis.

## Inspect a pair

From the repository root, run

```python
import json
from pathlib import Path

for suffix in ("", "_oracle"):
    path = Path(f"data/dynaeval_dataset_v12{suffix}.jsonl")
    with path.open(encoding="utf-8") as rows:
        row = next(r for r in map(json.loads, rows) if (r["seq"], r["turn"]) == (298, 4))
    print(row["prompt"], "=>", row["answer"])
```

The incremental prompt changes the multiplier and offset. The complete prompt also specifies the logarithm base and argument. Both answers are 12.

## Scope

These constructed trajectories test explicit state updates in three domains. Scores can reflect task-solving ability, instruction following and output formatting as well as state tracking. The benchmark does not measure the prevalence of these updates in natural conversations. See the [paper](https://openreview.net/forum?id=FBehQjLVYZ) for construction and review, and [source notes](../THIRD_PARTY.md) for provenance.
