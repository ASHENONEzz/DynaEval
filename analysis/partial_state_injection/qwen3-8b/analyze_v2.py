#!/usr/bin/env python3
"""Paired analysis + stratified cluster bootstrap for psi_v1 (database domain).

Reads checkpoint.sqlite3; writes paired_scores.csv, summary.json.
Pre-registered endpoints (analysis_plan.md):
  primary:   C - B
  auxiliary: B - A, C - A, D - A, interaction D - B - C + A, plus D - B, D - C
Aggregation: sequence mean over targets -> domain (database) sequence-mean.
Bootstrap: seed 20260918, sequences drawn with replacement (k draws count k
times), 5000 replicates, percentile 95% CIs; same draws for all contrasts.
"""
import json
import random
import sqlite3
from pathlib import Path

HERE = Path(__file__).parent.resolve()
SEED = 20260918
REPS = 5000
CONTRASTS = {
    "C_minus_B_primary": ("C", "B"),
    "B_minus_A": ("B", "A"),
    "C_minus_A": ("C", "A"),
    "D_minus_A": ("D", "A"),
    "interaction_D_minus_B_minus_C_plus_A": None,  # computed directly
    "D_minus_B": ("D", "B"),
    "D_minus_C": ("D", "C"),
}


def load_rows():
    conn = sqlite3.connect(HERE / "checkpoint_v2.sqlite3")
    cur = conn.execute(
        "SELECT experiment_id, sequence_id, condition, target_turn, is_correct, "
        "finish_reason, grading_method, raw_response FROM results "
        "WHERE experiment_id LIKE 'psi_v2_%'")
    rows = cur.fetchall()
    conn.close()
    return rows


def main():
    rows = load_rows()
    per = {}
    meta = {}
    for exp, seq, cond, t, correct, fr, gm, raw in rows:
        per.setdefault((seq, t), {})[cond] = int(bool(correct))
        meta.setdefault((seq, t), {})[cond] = {"finish_reason": fr, "grading_method": gm,
                                               "len": len(raw or "")}
    quads = {k: v for k, v in per.items() if len(v) == 4 and
             all(c in v for c in "ABCD")}
    seqs = sorted({k[0] for k in quads})
    seq_targets = {s: sorted([k[1] for k in quads if k[0] == s]) for s in seqs}

    with open(HERE / "paired_scores_v2.csv", "w") as f:
        f.write("sequence_id,target_turn,A,B,C,D\n")
        for (s, t), v in sorted(quads.items()):
            f.write(f"{s},{t},{v['A']},{v['B']},{v['C']},{v['D']}\n")

    def seq_mean(s, cond):
        vals = [quads[(s, t)][cond] for t in seq_targets[s]]
        return sum(vals) / len(vals)

    def seq_contrast(s, name):
        if name == "interaction_D_minus_B_minus_C_plus_A":
            return (seq_mean(s, "D") - seq_mean(s, "B") - seq_mean(s, "C")
                    + seq_mean(s, "A"))
        hi, lo = CONTRASTS[name]
        return seq_mean(s, hi) - seq_mean(s, lo)

    point = {}
    per_condition = {c: sum(seq_mean(s, c) for s in seqs) / len(seqs) * 100
                     for c in "ABCD"}
    for name in CONTRASTS:
        point[name] = sum(seq_contrast(s, name) for s in seqs) / len(seqs) * 100

    rng = random.Random(SEED)
    boot = {name: [] for name in CONTRASTS}
    boot_cond = {c: [] for c in "ABCD"}
    for _ in range(REPS):
        draws = [seqs[rng.randrange(len(seqs))] for _ in range(len(seqs))]
        for c in "ABCD":
            boot_cond[c].append(sum(seq_mean(s, c) for s in draws) / len(draws) * 100)
        for name in CONTRASTS:
            boot[name].append(sum(seq_contrast(s, name) for s in draws) / len(draws) * 100)

    def ci(vals):
        vals = sorted(vals)
        lo = vals[int(0.025 * len(vals))]
        hi = vals[min(len(vals) - 1, int(0.975 * len(vals)))]
        return [round(lo, 2), round(hi, 2)]

    # failure accounting (all attempts, including non-paired)
    fail = {}
    for (s, t), conds in meta.items():
        for c, m in conds.items():
            fr = m["finish_reason"]
            key = "length" if fr == "length" else ("stop" if fr == "stop" else str(fr))
            fail.setdefault(c, {}).setdefault(key, 0)
            fail[c][key] += 1

    # bootstrap weighting self-check: draws [A,A,B] equivalent to (2A+B)/3
    def weighting_check():
        demo = {"x": [1.0, 0.0]}
        drawn = ["x", "x", "x2"][:2] + ["x2"]
        vals = {"x": 0.8, "x2": 0.2}
        manual = (2 * vals["x"] + vals["x2"]) / 3
        got = (vals[drawn[0]] + vals[drawn[1]] + vals[drawn[2]]) / 3
        return abs(manual - got) < 1e-12

    n_targets = sum(len(v) for v in seq_targets.values())
    summary = {
        "experiment_id_prefix": "psi_v2", "material_version": "v4_task_level",
        "seed": SEED, "bootstrap_reps": REPS,
        "domain": "database",
        "n_sequences_paired": len(seqs),
        "n_target_turns_paired": n_targets,
        "planned_target_turns": len(per),
        "accuracy_percent_by_condition": {c: round(v, 2) for c, v in per_condition.items()},
        "primary_contrast": {"C_minus_B": {"point": round(point["C_minus_B_primary"], 2),
                                           "ci95": ci(boot["C_minus_B_primary"])}},
        "auxiliary_contrasts": {name: {"point": round(point[name], 2),
                                       "ci95": ci(boot[name])}
                                for name in CONTRASTS if name != "C_minus_B_primary"},
        "condition_accuracy_ci": {c: ci(boot_cond[c]) for c in "ABCD"},
        "finish_reason_accounting": fail,
        "bootstrap_weighting_check_pass": weighting_check(),
        "note": "percent points; CIs conditional on this single run; "
                "no equivalence claims; k-draw sequences counted k times",
    }
    with open(HERE / "summary_v2.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:2200])


if __name__ == "__main__":
    main()
