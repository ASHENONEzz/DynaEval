#!/usr/bin/env python3
"""Multi-model statistics for the state-injection controls extension.

Per model, reports domain-equal-weighted paired gains over each model's own
baseline, with stratified cluster bootstrap CIs (5,000 reps, seed 20260916):

  qwen3-8b          : baseline = original FH run-1 responses re-scored with the
                      current pipeline (deployment verified identical to run 1);
                      grading harmonisation rule applied (invalid FH-prompt
                      contract -> oracle-turn context), as in v2.
  claude-haiku-4-5  : baseline = *simultaneous* FH (same frozen prefix history,
                      current API snapshot, no appended block), because the
                      router's Claude version cannot be pinned to the July run.

Each model's cohort is derived from ITS OWN run-1 log (T1-T10 complete prefix)
plus the pre-registered exclusions in audit/exclusions_full.json, honouring the
per-exclusion `applies_to` scope (log-vs-dataset divergence exclusions apply
only to the model whose log diverges; semantic FH/Oracle exclusions apply to
all models). The three appended conditions are byte-identical frozen materials
per model; the assistant history turns come from each model's own run-1 log.

Models are never averaged with each other.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPTS_DIR.parent
PROJECT_ROOT = OUT_DIR.parent.parent
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import run_evaluation as rv  # noqa: E402
from evaluation.final_answer import truncate_at_final  # noqa: E402

NEW_CONDITIONS = ("review_reminder", "historical_recap", "effective_state")
DOMAINS = ("math", "code", "database")
TARGET_TURNS = (8, 9, 10)
SEED = 20260916
N_BOOT = 5000

RUN1_LOGS = {
    "qwen3-8b": PROJECT_ROOT / "logs_test/state_pressure_v12/qwen3-8b/dynaeval_v12_full_history_run_1.jsonl",
    "claude-haiku-4-5": PROJECT_ROOT / "logs_test/state_pressure_v12/claude-haiku-4-5/dynaeval_v12_full_history_run_1.jsonl",
}


def load_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_exclusions():
    path = OUT_DIR / "audit/exclusions_full.json"
    return json.loads(path.read_text()).get("excluded_dialogs", [])


def derive_cohort(run1_path: Path, model_tag: str, exclusions):
    """Cohort = complete T1-T10 prefix in the model's own run-1 log, minus
    exclusions whose scope includes this model."""
    seq_domain = {}
    turns_by_seq = defaultdict(set)
    for r in load_jsonl(run1_path):
        s = str(r["sequence_id"])
        seq_domain[s] = r["domain"]
        turns_by_seq[s].add(int(r["turn_index"]))
    excluded_applied = sorted(
        (x["seq"] for x in exclusions if x.get("applies_to", "all") in ("all", model_tag) and x["seq"] in seq_domain),
        key=int,
    )
    excluded = set(excluded_applied)
    cohort_seqs = sorted(
        (s for s, d in seq_domain.items()
         if d in DOMAINS and set(range(1, 11)).issubset(turns_by_seq[s]) and s not in excluded),
        key=lambda x: int(x),
    )
    return cohort_seqs, seq_domain, excluded_applied


def build_scoring_contexts(all_keys):
    """FH-turn contexts; code instances whose contract is invalid fall back to
    the paired oracle turn (protocol of run_v12_state_injection.py)."""
    database_metadata = rv._load_database_metadata(
        PROJECT_ROOT / "data/dynaeval_dataset_v12.database_metadata.jsonl"
    )
    hardness_path = PROJECT_ROOT / "data/spider_v12_generation/database_generated_hardness.jsonl"
    database_hardness = rv._load_database_hardness(hardness_path) if hardness_path.exists() else {}
    fh_sequences = rv._load_v12_sequences(
        PROJECT_ROOT / "data/dynaeval_dataset_v12.jsonl", database_metadata, database_hardness
    )
    oracle_sequences = rv._load_v12_sequences(
        PROJECT_ROOT / "data/dynaeval_dataset_v12_oracle.jsonl", database_metadata, database_hardness
    )
    fh_by_key, orc_by_key = {}, {}
    for seq, turns in fh_sequences.items():
        for t in turns:
            fh_by_key[(seq, t.turn)] = t
    for seq, turns in oracle_sequences.items():
        for t in turns:
            orc_by_key[(seq, t.turn)] = t
    contexts = rv.compile_scoring_contexts({k: fh_by_key[k] for k in sorted(all_keys)})
    fallback = [k for k, c in contexts.items() if c.problem_code]
    if fallback:
        print(f"[stats] harmonisation: {len(fallback)} invalid FH-prompt contracts -> oracle-turn contexts")
        fb_contexts = rv.compile_scoring_contexts({k: orc_by_key[k] for k in fallback})
        contexts.update(fb_contexts)
    return contexts, set(fallback)


def rescore(raw_full, key, contexts, finish_reason):
    raw, _c, _m = truncate_at_final(str(raw_full or ""), allow_box_fallback=True)
    return rv.score_response(raw, contexts[key], finish_reason=finish_reason)


def collect_condition(path, valid_keys, contexts):
    out = {}
    for r in load_jsonl(path):
        key = (str(r["sequence_id"]), int(r["turn_index"]))
        if key not in valid_keys:
            continue
        raw_full = r.get("raw_response_full") or r.get("raw_response")
        scored = rescore(raw_full, key, contexts, r.get("finish_reason"))
        out[key] = {
            "correct": bool(scored.is_correct),
            "finish_reason": r.get("finish_reason"),
            "no_final": not scored.boxed_found,
            "problem": False,  # harmonised pipeline: oracle-turn contexts always valid
        }
    return out


def stratified_bootstrap(metrics, seqs_by_domain):
    """Domain-stratified, conversation-clustered bootstrap of domain-equal-
    weighted means. metrics: metric name -> seq -> list of per-turn deltas."""
    rng = np.random.default_rng(SEED)
    boots = {m: np.zeros(N_BOOT) for m in metrics}
    for b in range(N_BOOT):
        acc = {m: [] for m in metrics}
        for d in DOMAINS:
            seqs = seqs_by_domain[d]
            pick = [seqs[i] for i in rng.integers(0, len(seqs), size=len(seqs))]
            for m in metrics:
                pool = metrics[m]
                ds = [np.mean(pool[s]) for s in pick if s in pool]
                acc[m].append(float(np.mean(ds)) if ds else float("nan"))
        for m in metrics:
            boots[m][b] = float(np.mean(acc[m]))
    return boots


def per_model_stats(mdata, cohort_seqs, seq_domain, valid_keys):
    fh = mdata["fh"]
    conds = mdata["conditions"]
    paired = sorted(k for k in valid_keys if k in fh and all(k in conds[c] for c in NEW_CONDITIONS))
    stats = {"n_planned": len(valid_keys), "n_paired": len(paired), "paired": len(paired) == len(valid_keys)}

    abs_acc = {}
    for dom in DOMAINS:
        dom_keys = [k for k in paired if seq_domain[k[0]] == dom]
        abs_acc[dom] = {
            "fh": float(np.mean([fh[k]["correct"] for k in dom_keys])) if dom_keys else None,
            **{c: float(np.mean([conds[c][k]["correct"] for k in dom_keys])) if dom_keys else None for c in NEW_CONDITIONS},
        }
    stats["abs_accuracy_paired"] = abs_acc

    seqs_by_domain = {d: sorted([s for s in cohort_seqs if seq_domain[s] == d], key=int) for d in DOMAINS}
    metrics = {}
    for c in NEW_CONDITIONS:
        dd = {}
        for s in cohort_seqs:
            vals = [conds[c][(s, t)]["correct"] - fh[(s, t)]["correct"]
                    for t in TARGET_TURNS if (s, t) in paired]
            if vals:
                dd[s] = vals
        metrics[c + "_vs_fh"] = dd
    dd = {}
    for s in cohort_seqs:
        vals = []
        for t in TARGET_TURNS:
            k = (s, t)
            if k in paired:
                vals.append(conds["effective_state"][k]["correct"] - conds["historical_recap"][k]["correct"])
        if vals:
            dd[s] = vals
    metrics["effective_state_minus_historical_recap"] = dd
    dd = {}
    for s in cohort_seqs:
        vals = []
        for t in TARGET_TURNS:
            k = (s, t)
            if k in paired:
                vals.append(conds["historical_recap"][k]["correct"] - conds["review_reminder"][k]["correct"])
        if vals:
            dd[s] = vals
    metrics["historical_recap_minus_review_reminder"] = dd

    boots = stratified_bootstrap(metrics, seqs_by_domain)
    ew = {}
    for m, dd in metrics.items():
        point = float(np.mean([
            np.mean([np.mean(dd[s]) for s in seqs_by_domain[d]]) for d in DOMAINS
        ]))
        lo, hi = np.percentile(boots[m], [2.5, 97.5])
        ew[m] = {"mean": point, "ci95": [float(lo), float(hi)]}
    stats["domain_equal_weighted"] = ew

    flips = {}
    for c in NEW_CONDITIONS:
        f = sum(1 for k in paired if conds[c][k]["correct"] and not fh[k]["correct"])
        a = sum(1 for k in paired if fh[k]["correct"] and not conds[c][k]["correct"])
        flips[c] = {"fh_wrong_to_cond_right": f, "fh_right_to_cond_wrong": a}
    stats["flips"] = flips

    failure = {}
    for name, src in [("fh", fh)] + [(c, conds[c]) for c in NEW_CONDITIONS]:
        failure[name] = {
            "missing": sum(1 for k in valid_keys if k not in src),
            "truncated": sum(1 for k in paired if src[k].get("finish_reason") == "length"),
            "no_final": sum(1 for k in paired if src[k].get("no_final")),
        }
    stats["failure_summary"] = failure
    mdata["stats"] = stats

    # paired score CSV per model
    with open(OUT_DIR / f"stats/paired_scores_{mdata.get('_tag', 'model')}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seq", "turn", "domain", "fh_correct"] + [c + "_correct" for c in NEW_CONDITIONS])
        for k in paired:
            w.writerow([k[0], k[1], seq_domain[k[0]], fh[k]["correct"]] + [conds[c][k]["correct"] for c in NEW_CONDITIONS])


def main() -> int:
    (OUT_DIR / "stats").mkdir(parents=True, exist_ok=True)
    exclusions = load_exclusions()

    # ---------------- cohorts per model ----------------
    qwen_cohort, qwen_dom, qwen_excl = derive_cohort(RUN1_LOGS["qwen3-8b"], "qwen3-8b", exclusions)
    haiku_cohort, haiku_dom, haiku_excl = derive_cohort(RUN1_LOGS["claude-haiku-4-5"], "claude-haiku-4-5", exclusions)
    print(f"[stats] qwen3-8b cohort: {len(qwen_cohort)} dialogs (excluded {len(qwen_excl)}: {qwen_excl})")
    print(f"[stats] claude-haiku-4-5 cohort: {len(haiku_cohort)} dialogs (excluded {len(haiku_excl)}: {haiku_excl})")

    qwen_keys = {(s, t) for s in qwen_cohort for t in TARGET_TURNS}
    haiku_keys = {(s, t) for s in haiku_cohort for t in TARGET_TURNS}
    contexts, harmonised = build_scoring_contexts(qwen_keys | haiku_keys)

    results = {
        "seed": SEED, "n_boot": N_BOOT, "turns": list(TARGET_TURNS),
        "scoring": "current pipeline; FH-prompt contract invalid -> paired oracle-turn context (harmonisation)",
        "models": {},
    }

    # ---------------- qwen3-8b ----------------
    qwen_fh = {}
    for r in load_jsonl(RUN1_LOGS["qwen3-8b"]):
        key = (str(r["sequence_id"]), int(r["turn_index"]))
        if key in qwen_keys:
            scored = rescore(r.get("raw_response_full") or r.get("raw_response"), key, contexts, r.get("finish_reason"))
            qwen_fh[key] = {"correct": bool(scored.is_correct), "finish_reason": r.get("finish_reason"),
                            "no_final": not scored.boxed_found, "problem": False}
    qwen_store_path = PROJECT_ROOT / "results_test/state_pressure_v12/qwen3-8b/eval_results_fh_run_1.jsonl"
    stored = {(str(r["sequence_id"]), int(r["turn_index"])): bool(r["is_correct"]) for r in load_jsonl(qwen_store_path)
              if (str(r["sequence_id"]), int(r["turn_index"])) in qwen_keys}
    agree = sum(int(qwen_fh[k]["correct"] == v) for k, v in stored.items())
    qwen_conditions = {}
    for c in NEW_CONDITIONS:
        qwen_conditions[c] = collect_condition(
            OUT_DIR / f"logs/qwen3-8b/controls_{c}_run_1.jsonl", qwen_keys, contexts)
    results["models"]["qwen3-8b"] = {
        "_tag": "qwen3-8b",
        "baseline": "original FH run-1 responses re-scored with the current pipeline (deployment identical to run 1)",
        "cohort": {"n_dialogs": len(qwen_cohort), "exclusions_applied": qwen_excl},
        "rescoring_agreement_with_stored": agree / len(stored) if stored else None,
        "harmonised_instances": len(harmonised),
        "fh": qwen_fh, "conditions": qwen_conditions,
    }

    # ---------------- claude-haiku-4-5 ----------------
    haiku_base_path = OUT_DIR / "logs/claude-haiku-4-5/controls_simultaneous_fh_run_1.jsonl"
    if haiku_base_path.exists():
        haiku_fh = collect_condition(haiku_base_path, haiku_keys, contexts)
        haiku_conditions = {}
        for c in NEW_CONDITIONS:
            haiku_conditions[c] = collect_condition(
                OUT_DIR / f"logs/claude-haiku-4-5/controls_{c}_run_1.jsonl", haiku_keys, contexts)
        results["models"]["claude-haiku-4-5"] = {
            "_tag": "claude-haiku-4-5",
            "baseline": "simultaneous FH: same frozen prefix history, current API snapshot, no appended block",
            "cohort": {"n_dialogs": len(haiku_cohort), "exclusions_applied": haiku_excl},
            "fh": haiku_fh, "conditions": haiku_conditions,
        }
    else:
        print("[stats] haiku logs not present yet; qwen-only statistics written")

    # ---------------- statistics per model ----------------
    for model, mdata in results["models"].items():
        if model == "qwen3-8b":
            cohort, dom = qwen_cohort, qwen_dom
            keys = qwen_keys
        else:
            cohort, dom = haiku_cohort, haiku_dom
            keys = haiku_keys
        per_model_stats(mdata, cohort, dom, keys)
        # drop the heavy per-instance dicts before writing the summary json
        mdata.pop("fh")
        mdata.pop("conditions")

    (OUT_DIR / "stats/gains_multi.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")

    # console summary
    for model, mdata in results["models"].items():
        st = mdata["stats"]
        print(f"== {model}: paired {st['n_paired']}/{st['n_planned']} ==")
        for m, v in st["domain_equal_weighted"].items():
            print(f"  {m}: {100*v['mean']:.2f} pp  CI95 [{100*v['ci95'][0]:.2f}, {100*v['ci95'][1]:.2f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
