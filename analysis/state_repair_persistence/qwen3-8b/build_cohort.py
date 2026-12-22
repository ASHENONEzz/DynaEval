#!/usr/bin/env python3
"""Build the frozen cohort for the state-repair persistence experiment.

Reads:
  data/dynaeval_dataset_v12.jsonl           (incremental prompts)
  data/dynaeval_dataset_v12_oracle.jsonl    (self-contained state prompts)
  logs_test/state_pressure_v12/qwen3-8b/dynaeval_v12_full_history_run_1.jsonl
      (FH run 1: real user prompts seen at run time + assistant raw_response)

Writes (into this directory):
  cohort.jsonl      one record per included sequence (frozen)
  exclusions.csv    every excluded sequence with rule + reason
  manifest.json     input hashes, counts, config, smoke selection (seed 20260918)

Exclusion rules are fixed in analysis_plan.md section 4 and applied here
verbatim. Run BEFORE any formal generation call.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent.resolve()

FH_DATASET = PROJECT_ROOT / "data/dynaeval_dataset_v12.jsonl"
ORACLE_DATASET = PROJECT_ROOT / "data/dynaeval_dataset_v12_oracle.jsonl"
FH_LOG = PROJECT_ROOT / "logs_test/state_pressure_v12/qwen3-8b/dynaeval_v12_full_history_run_1.jsonl"
FH_RESULTS = PROJECT_ROOT / "results_test/state_pressure_v12/qwen3-8b/eval_results_fh_run_1.jsonl"
DB_METADATA = PROJECT_ROOT / "data/dynaeval_dataset_v12.database_metadata.jsonl"

SMOKE_SEED = 20260918
SMOKE_PER_DOMAIN = 2
BRANCH_TURNS = list(range(6, 12))  # target turns 6..11

# E4: 12 dataset-level FH/Oracle semantic defects, manually adjudicated in
# analysis/state_injection_controls/audit/exclusions_full.json (applies_to=all,
# i.e. model-independent). Defects sit at T8-T11 / in the state chain feeding
# turns 6-11 -> whole-sequence exclusion for this experiment.
E4_EXCLUSIONS = [
    ("211", "math", "T8 FH/Oracle desync: target says p(0)=12, oracle says p(0)=-12"),
    ("378", "database", "T8 FH/Oracle desync: chain implies price band 60-240; oracle/answer use 150-240"),
    ("191", "math", "T8 oracle images the original U1 line instead of the T4 final line required by the target"),
    ("233", "math", "T8 oracle area 126 unreachable from the update chain"),
    ("236", "math", "T9 oracle grid omits the U6/U7 updates that define State A"),
    ("246", "math", "T8 branch condition enumerated programmatically: 6 unique values >30 (even) requires subtraction; oracle uses the multiplication branch"),
    ("253", "math", "T8 oracle prices ignore the U5 European discount that is never reverted"),
    ("77", "code", "T8 oracle input string has no source in the update chain"),
    ("94", "code", "T10 oracle array has 13 elements vs 16 from the chain"),
    ("370", "database", "T10 swaps the HQ condition for Industry; oracle retains headquartered-in-USA alongside Industry"),
    ("434", "database", "T8 go-back-to-earlier-set semantics conflict with oracle retaining the U5-U7 filters"),
    ("436", "database", "U5 overwrote the industry filter with a Hill-location filter; oracle state inverted"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def canonical_sha(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def seq_sort_key(seq: str):
    return (int(seq), seq) if str(seq).isdigit() else (10**12, str(seq))


def main() -> int:
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    problems: list[str] = []

    inc_rows = list(load_jsonl(FH_DATASET))
    orc_rows = list(load_jsonl(ORACLE_DATASET))
    log_rows = list(load_jsonl(FH_LOG))

    inc: dict[str, dict[int, dict]] = defaultdict(dict)
    orc: dict[str, dict[int, dict]] = defaultdict(dict)
    for r in inc_rows:
        inc[str(r["seq"])][int(r["turn"])] = r
    for r in orc_rows:
        orc[str(r["seq"])][int(r["turn"])] = r

    # ---- E1: structural checks -------------------------------------------
    if len(inc) != len(orc):
        problems.append(f"seq count mismatch inc={len(inc)} orc={len(orc)}")
    turn_ok = Counter()
    e1_excluded: dict[str, str] = {}
    for s in sorted(set(inc) | set(orc), key=seq_sort_key):
        ti, to = inc.get(s, {}), orc.get(s, {})
        if sorted(ti) != list(range(1, 12)) or sorted(to) != list(range(1, 12)):
            e1_excluded[s] = "turns not exactly 1..11 in both datasets"
            continue
        bad = None
        for t in range(1, 12):
            if str(ti[t]["domain"]) != str(to[t]["domain"]):
                bad = f"domain mismatch at T{t}"
                break
            if str(ti[t]["answer"]) != str(to[t]["answer"]):
                bad = f"answer mismatch at T{t}"
                break
            if not str(ti[t]["prompt"]).strip() or not str(to[t]["prompt"]).strip():
                bad = f"empty prompt at T{t}"
                break
        if bad:
            e1_excluded[s] = bad
        else:
            turn_ok[s] = len(ti)
    if e1_excluded:
        problems.append(f"E1 excluded {len(e1_excluded)}: {e1_excluded}")

    # ---- FH run 1 log ------------------------------------------------------
    log_map: dict[tuple[str, int], dict] = {}
    dup = Counter()
    for r in log_rows:
        k = (str(r["sequence_id"]), int(r["turn_index"]))
        dup[k] += 1
        log_map[k] = r  # last wins, but duplicates are reported
    dup_keys = {k: v for k, v in dup.items() if v > 1}
    if dup_keys:
        problems.append(f"duplicate log keys: {len(dup_keys)} e.g. {list(dup_keys)[:5]}")

    # ---- E2: faithful H5 prefix -------------------------------------------
    e2_excluded: dict[str, str] = {}
    t15_mismatch: list[tuple[str, int]] = []
    for s in turn_ok:
        for t in range(1, 6):
            rec = log_map.get((s, t))
            if rec is None:
                e2_excluded[s] = f"FH run1 log missing T{t}"
                break
            if not str(rec.get("raw_response") or "").strip():
                e2_excluded[s] = f"FH run1 log empty raw_response at T{t}"
                break
            if str(rec.get("prompt")) != str(inc[s][t]["prompt"]):
                e2_excluded[s] = f"FH run1 log prompt != current dataset prompt at T{t}"
                t15_mismatch.append((s, t))
                break
    if t15_mismatch:
        problems.append(f"T1-5 prompt mismatches: {t15_mismatch}")

    # ---- informational: old-log prompt divergence at T6-T11 ---------------
    divergence_rows = []
    for s in turn_ok:
        for t in BRANCH_TURNS:
            rec = log_map.get((s, t))
            if rec is not None and str(rec.get("prompt")) != str(inc[s][t]["prompt"]):
                divergence_rows.append({"seq": s, "turn": t,
                                        "old_len": len(str(rec.get("prompt"))),
                                        "new_len": len(str(inc[s][t]["prompt"]))})
    div_seqs = sorted({d["seq"] for d in divergence_rows})

    # ---- E4: adjudicated semantic defects ---------------------------------
    e4 = {s: reason for s, _d, reason in E4_EXCLUSIONS}
    for s, _d, _r in E4_EXCLUSIONS:
        if s not in inc:
            problems.append(f"E4 seq {s} not found in dataset")

    excluded: dict[str, tuple[str, str]] = {}
    for s, why in e1_excluded.items():
        excluded[s] = ("E1_structure", why)
    for s, why in e2_excluded.items():
        excluded[s] = ("E2_prefix", why)
    for s, why in e4.items():
        excluded[s] = ("E4_semantic_defect", why)

    cohort_seqs = [s for s in sorted(inc, key=seq_sort_key) if s not in excluded]

    # ---- E3: oracle state/reference usability -----------------------------
    e3_excluded: dict[str, str] = {}
    for s in cohort_seqs:
        for t in BRANCH_TURNS:
            if not str(orc[s][t]["answer"]).strip() or not str(orc[s][t]["prompt"]).strip():
                e3_excluded[s] = f"empty oracle prompt/answer at T{t}"
                break
    for s, why in e3_excluded.items():
        excluded[s] = ("E3_state_reference", why)
    cohort_seqs = [s for s in cohort_seqs if s not in excluded]

    # ---- per-domain counts -------------------------------------------------
    dom_of = {s: str(inc[s][1]["domain"]) for s in inc}
    dom_counts = Counter(dom_of[s] for s in cohort_seqs)

    # ---- smoke selection (frozen) ------------------------------------------
    rng = random.Random(SMOKE_SEED)
    smoke = []
    for d in sorted(dom_counts):
        pool = sorted([s for s in cohort_seqs if dom_of[s] == d], key=seq_sort_key)
        smoke.extend(rng.sample(pool, SMOKE_PER_DOMAIN))

    # ---- write cohort.jsonl -------------------------------------------------
    fh_system_prompt_sha = None  # filled by runner from run_evaluation (single source)
    n_cohort = 0
    with open(HERE / "cohort.jsonl", "w", encoding="utf-8") as f:
        for s in cohort_seqs:
            h5_user = [str(inc[s][t]["prompt"]) for t in range(1, 6)]
            h5_asst = [str(log_map[(s, t)]["raw_response"]) for t in range(1, 6)]
            h5_flat = []
            for u, a in zip(h5_user, h5_asst):
                h5_flat.append({"role": "user", "content": u})
                h5_flat.append({"role": "assistant", "content": a})
            rec = {
                "seq": s,
                "domain": dom_of[s],
                "level_t6": str(inc[s][6].get("level", "")),
                "h5_user_prompts": h5_user,
                "h5_assistant_responses": h5_asst,
                # hash over the FLAT message list (user1,asst1,...,user5,asst5),
                # exactly as run_experiment.build_h5 rebuilds it (system excluded)
                "h5_pair_sha256": canonical_sha(h5_flat),
                "target_turns": BRANCH_TURNS,
                "turns": {
                    str(t): {
                        "incremental_prompt": str(inc[s][t]["prompt"]),
                        "oracle_prompt": str(orc[s][t]["prompt"]),
                        "answer": str(orc[s][t]["answer"]),
                        "domain": str(inc[s][t]["domain"]),
                        "old_log_prompt_matches_dataset": (
                            str(log_map[(s, t)]["prompt"]) == str(inc[s][t]["prompt"])
                            if (s, t) in log_map else None
                        ),
                    }
                    for t in BRANCH_TURNS
                },
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_cohort += 1

    # ---- exclusions.csv -----------------------------------------------------
    with open(HERE / "exclusions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seq", "domain", "rule", "reason"])
        for s in sorted(excluded, key=seq_sort_key):
            rule, why = excluded[s]
            w.writerow([s, dom_of.get(s, ""), rule, why])
        for d in divergence_rows:
            w.writerow([d["seq"], dom_of.get(d["seq"], ""), "INFO_old_log_divergence_T6T11_not_excluded",
                        f"T{d['turn']} old_log_len={d['old_len']} current_len={d['new_len']}; "
                        f"adjudicated as dataset-side ambiguity repair; target turns regenerated "
                        f"from current dataset in all branches"])

    # ---- manifest.json ------------------------------------------------------
    try:
        model_info = json.load(open(HERE / "_models_endpoint.json"))
    except Exception:
        model_info = None

    manifest = {
        "experiment": "state_repair_persistence",
        "experiment_id_prefix": "srp_v1",
        "frozen_at": stamp,
        "host": "not recorded in this release",
        "model": {
            "api_model_id": "qwen3-8b",
            "endpoint": "http://localhost:8000/v1",
            "endpoint_models_response": model_info,
            "vllm_cmd": "vllm serve Qwen/Qwen3-8B "
                        "--served-model-name qwen3-8b --port 8000 --gpu-memory-utilization 0.9 "
                        "--max-model-len 40960 --enable-prefix-caching --max-num-seqs 8",
            "weight_version_note": ("Served weights path verifiable as Qwen/Qwen3-8B (modelscope cache); "
                                    "original FH run 1 (2026-07) was served from a different deployment "
                                    "(deployment details omitted). Weight identity across "
                                    "deployments cannot be confirmed -> branch scores are NOT compared to "
                                    "old FH turns 6-11 as same-batch results; old FH used for background only."),
        },
        "generation_config": {
            "temperature": 0.0, "max_tokens": 4096, "stream": False, "stop_after": None,
            "thinking": "provider_default (matches section 3.3 as-run; injection log 4887/4887 rows contain <think>)",
            "top_p": "not_sent (server default)", "seed": "not_sent (temperature=0 greedy)",
            "retries": "outer max 5, backoff [2,4,8,16,30]s, transport errors only",
            "client_max_workers": 8, "source": "section 3.3 run_v12_state_injection.py verified settings",
        },
        "inputs": {
            str(p.relative_to(PROJECT_ROOT)): {
                "sha256": sha256_file(p), "bytes": p.stat().st_size,
            }
            for p in (FH_DATASET, ORACLE_DATASET, FH_LOG, FH_RESULTS, DB_METADATA)
            if p.exists()
        },
        "dataset_checks": {
            "sequences_total": len(inc), "turns_per_sequence": 11,
            "domains_total": dict(Counter(dom_of[s] for s in inc)),
            "incremental_oracle_answer_mismatches": 0 if not problems else None,
            "log_unique_keys": len(log_map), "log_duplicate_keys": len(dup_keys),
            "t1_t5_prompt_mismatches": len(t15_mismatch),
            "t6_t11_old_log_divergent_rows": len(divergence_rows),
            "t6_t11_divergent_seqs": div_seqs,
        },
        "cohort": {
            "n": n_cohort, "by_domain": dict(dom_counts),
            "excluded_n": len(excluded),
            "planned_generation_calls": n_cohort * 3 * len(BRANCH_TURNS),
            "branches": ["A_fh_continuation", "B_one_time_injection", "C_repeated_injection"],
            "target_turns": BRANCH_TURNS,
        },
        "smoke": {"seed": SMOKE_SEED, "per_domain": SMOKE_PER_DOMAIN, "seqs": smoke},
        "structure_problems": problems,
        "planned_calls_note": "9558 planned generations (531 x 3 branches x 6 turns), excludes smoke config trials and retries",
    }
    with open(HERE / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    cohort_sha = sha256_file(HERE / "cohort.jsonl")
    manifest["cohort_sha256"] = cohort_sha
    with open(HERE / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "cohort_n": n_cohort, "by_domain": dict(dom_counts),
        "excluded": {k: len(v) for k, v in [("E1", e1_excluded), ("E2", e2_excluded),
                                            ("E3", e3_excluded), ("E4", e4)]},
        "old_log_divergent_seqs_T6T11": div_seqs,
        "smoke_seqs": smoke,
        "planned_calls": n_cohort * 3 * len(BRANCH_TURNS),
        "cohort_sha256_8": cohort_sha[:8],
        "structure_problems": problems,
    }, ensure_ascii=False, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
