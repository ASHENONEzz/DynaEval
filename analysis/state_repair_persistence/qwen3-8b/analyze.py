#!/usr/bin/env python3
"""Pre-registered analysis for the state-repair persistence experiment.

Primary endpoint (only): future_gain_s = mean_{t=7..11}(correct_B - correct_A) x 100,
aggregated domain-macro (equal weight per sequence within a domain, equal weight
per domain).  Auxiliary endpoints: turn-6 instant recovery (B6-A6) and
persistence gain of repeated injection mean_{t=7..11}(C-B).

Uncertainty: seed 20260918, domain-stratified cluster bootstrap over whole
sequences, 5000 replicates with multiplicity weighting (a sequence drawn k
times contributes k times).  All contrasts reuse the same replicate indices.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent.resolve()
DOMAINS = ["math", "code", "database"]
BOOT_SEED = 20260918
BOOT_REPS = 5000
MAIN_TURNS = list(range(7, 12))   # turns 7..11
ALL_TURNS = list(range(6, 12))

DB_PATH = HERE / "checkpoint.sqlite3"


# ---------------------------------------------------------------------------
# aggregation helpers (unit-tested by verify.py)
# ---------------------------------------------------------------------------

def counts_from_idx(idx, n: int) -> np.ndarray:
    return np.bincount(np.asarray(idx, dtype=int), minlength=n).astype(float)


def weighted_mean(values: np.ndarray, counts: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    counts = np.asarray(counts, dtype=float)
    return float(np.sum(counts * values) / np.sum(counts))


def macro_from_domain_means(domain_means: list) -> float:
    return float(np.mean(domain_means))


def bootstrap_indices(n_by_domain: dict, reps: int, seed: int):
    """Yield per-replicate {domain: idx array}; domain order fixed."""
    rng = np.random.default_rng(seed)
    domain_order = DOMAINS
    for _ in range(reps):
        idx = {d: rng.integers(0, n_by_domain[d], size=n_by_domain[d]) for d in domain_order}
        yield idx


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def load_results(exp_prefix: str):
    conn = sqlite3.connect(DB_PATH, timeout=60)
    conn.row_factory = sqlite3.Row
    exp_ids = [r["experiment_id"] for r in conn.execute(
        "SELECT DISTINCT experiment_id FROM results")]
    exp_id = next((e for e in exp_ids if e.startswith(exp_prefix)), None)
    if exp_id is None:
        raise SystemExit(f"no results for experiment prefix {exp_prefix}; found {exp_ids}")
    rows = [dict(r) for r in conn.execute(
        "SELECT sequence_id, branch, turn, is_correct, domain, finish_reason, "
        "completion_tokens, prompt_tokens, injected FROM results WHERE experiment_id=?",
        (exp_id,))]
    errs = [dict(r) for r in conn.execute(
        "SELECT sequence_id, branch, turn, error FROM chain_errors WHERE experiment_id=?",
        (exp_id,))]
    return exp_id, rows, errs


def main() -> int:
    exp_prefix = sys.argv[1] if len(sys.argv) > 1 else "srp_v1"
    manifest = json.load(open(HERE / "manifest.json", encoding="utf-8"))
    exp_id, rows, chain_errors = load_results(exp_prefix)
    print(f"[analyze] experiment_id={exp_id} records={len(rows)} chain_errors={len(chain_errors)}")

    cohort = [json.loads(l) for l in open(HERE / "cohort.jsonl", encoding="utf-8") if l.strip()]
    cohort_seqs = [r["seq"] for r in cohort]
    domain_of = {r["seq"]: r["domain"] for r in cohort}

    correct = {}
    finish = Counter()
    for r in rows:
        correct[(r["sequence_id"], r["branch"], int(r["turn"]))] = int(r["is_correct"])
        finish[(r["branch"], str(r["finish_reason"]))] += 1

    def has_all(seq: str) -> bool:
        return all((seq, b, t) in correct for b in "ABC" for t in ALL_TURNS)

    complete_seqs = [s for s in cohort_seqs if has_all(s)]
    incomplete_seqs = [s for s in cohort_seqs if not has_all(s)]
    if incomplete_seqs:
        print(f"[analyze] WARNING: {len(incomplete_seqs)} sequences incomplete -> "
              f"paired stats restricted to complete sequences; flagged as incomplete experiment")

    # ---- per-sequence endpoint arrays --------------------------------------
    seq_stat = {}
    ordered = {"math": [], "code": [], "database": []}
    for s in complete_seqs:
        ordered[domain_of[s]].append(s)
        a = {t: correct[(s, "A", t)] for t in ALL_TURNS}
        b = {t: correct[(s, "B", t)] for t in ALL_TURNS}
        c = {t: correct[(s, "C", t)] for t in ALL_TURNS}
        seq_stat[s] = {
            "future_gain": float(np.mean([b[t] - a[t] for t in MAIN_TURNS]) * 100),
            "turn6_gain": float((b[6] - a[6]) * 100),
            "persist_gain": float(np.mean([c[t] - b[t] for t in MAIN_TURNS]) * 100),
        }

    # CRITICAL: all per-sequence arrays are built in DOMAIN-GROUPED order so
    # that domain_slices below align with contiguous per-domain blocks
    # (required by the stratified cluster bootstrap).
    ordered_seqs = [s for d in DOMAINS for s in ordered[d]]
    pos_of = {s: i for i, s in enumerate(ordered_seqs)}
    A = {t: [correct[(s, "A", t)] for s in ordered_seqs] for t in ALL_TURNS}
    B = {t: [correct[(s, "B", t)] for s in ordered_seqs] for t in ALL_TURNS}
    C = {t: [correct[(s, "C", t)] for s in ordered_seqs] for t in ALL_TURNS}

    n_by_domain = {d: len(ordered[d]) for d in DOMAINS}
    print(f"[analyze] complete sequences: {len(complete_seqs)} {n_by_domain}")

    # point estimates (macro over 3 domains)
    def macro_point(stat_key: str) -> tuple:
        dom_means = [float(np.mean([seq_stat[s][stat_key] for s in ordered[d]]))
                     for d in DOMAINS if ordered[d]]
        return macro_from_domain_means(dom_means), {d: m for d, m in zip(DOMAINS, dom_means) if ordered[d]}

    points = {}
    for key, label in (("future_gain", "primary_future_gain_B_minus_A_t7_11"),
                       ("turn6_gain", "aux1_turn6_instant_recovery_B_minus_A"),
                       ("persist_gain", "aux2_repeated_vs_one_shot_C_minus_B_t7_11")):
        pt, per_dom = macro_point(key)
        points[key] = {"label": label, "point_macro": pt, "point_per_domain": per_dom}

    # per-turn accuracy (macro) per branch
    def turn_acc(turn_arr_by_branch, t: int) -> float:
        dom_means = []
        for d in DOMAINS:
            vals = [turn_arr_by_branch[t][pos_of[s]] for s in ordered[d]]
            dom_means.append(float(np.mean(vals)) if vals else float("nan"))
        return macro_from_domain_means(dom_means)

    acc_by_turn = {b: {t: turn_acc(arr, t) for t in ALL_TURNS}
                   for b, arr in (("A", A), ("B", B), ("C", C))}

    # per-turn paired B-A (descriptive)
    ba_by_turn = {}
    for t in ALL_TURNS:
        dom_means = []
        for d in DOMAINS:
            vals = [B[t][pos_of[s]] - A[t][pos_of[s]] for s in ordered[d]]
            dom_means.append(float(np.mean(vals)) if vals else float("nan"))
        ba_by_turn[t] = macro_from_domain_means(dom_means) * 100

    # ---- bootstrap (multiplicity-weighted; same indices for all contrasts) --
    arrays = {
        "future_gain": np.array([seq_stat[s]["future_gain"] for s in ordered_seqs]),
        "turn6_gain": np.array([seq_stat[s]["turn6_gain"] for s in ordered_seqs]),
        "persist_gain": np.array([seq_stat[s]["persist_gain"] for s in ordered_seqs]),
    }
    for t in ALL_TURNS:
        arrays[f"A{t}"] = np.array(A[t], dtype=float)
        arrays[f"B{t}"] = np.array(B[t], dtype=float)
        arrays[f"C{t}"] = np.array(C[t], dtype=float)

    domain_slices = {}
    pos0 = 0
    for d in DOMAINS:
        n = n_by_domain[d]
        domain_slices[d] = slice(pos0, pos0 + n)
        pos0 += n

    _stat_keys = (["future_gain", "turn6_gain", "persist_gain"]
                  + [f"{b}{t}" for b in "ABC" for t in ALL_TURNS])
    boot = {k: [] for k in _stat_keys}
    boot_ba = {t: [] for t in ALL_TURNS}
    for idx in bootstrap_indices(n_by_domain, BOOT_REPS, BOOT_SEED):
        macro_vals = {k: [] for k in boot}
        macro_ba = {t: [] for t in ALL_TURNS}
        for d in DOMAINS:
            sl = domain_slices[d]
            counts = counts_from_idx(idx[d], n_by_domain[d])
            for k in boot:
                macro_vals[k].append(weighted_mean(arrays[k][sl], counts))
            for t in ALL_TURNS:
                macro_ba[t].append(weighted_mean(arrays[f"B{t}"][sl] - arrays[f"A{t}"][sl], counts))
        for k in boot:
            boot[k].append(macro_from_domain_means(macro_vals[k]))
        for t in ALL_TURNS:
            boot_ba[t].append(macro_from_domain_means(macro_ba[t]))

    def ci(vals):
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), 3), round(float(hi), 3)]

    # ---- figure --------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    turns = ALL_TURNS
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    colors = {"A": "#4C72B0", "B": "#DD8452", "C": "#55A868"}
    labels = {"A": "A: FH continuation", "B": "B: one-time injection (T6)",
              "C": "C: repeated injection (T6-11)"}
    for b in "ABC":
        acc = [acc_by_turn[b][t] * 100 for t in turns]
        lo = [ci(boot[f"{b}{t}"])[0] * 100 for t in turns]
        hi = [ci(boot[f"{b}{t}"])[1] * 100 for t in turns]
        ax.plot(turns, acc, marker="o", color=colors[b], label=labels[b], lw=2)
        ax.fill_between(turns, lo, hi, color=colors[b], alpha=0.15, lw=0)
    ax.axvline(6, color="gray", ls="--", lw=1)
    ax.annotate("state injection\n(B/C at T6)", xy=(6, ax.get_ylim()[0]), xytext=(6.05, ax.get_ylim()[0] + 1),
                fontsize=8, color="gray")
    ax.set_xticks(turns)
    ax.set_xticklabels([f"T{t}\n(+{t-6})" for t in turns])
    ax.set_xlabel("Conversation turn (secondary: turns since injection at T6)")
    ax.set_ylabel("Domain-macro accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Qwen3-8B: persistence of state-injection benefits (T6-T11)")
    ax.legend(fontsize=8, loc="lower left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "figure_persistence.pdf")
    fig.savefig(HERE / "figure_persistence.png")
    plt.close(fig)

    # ---- paired_scores.csv ----------------------------------------------------
    with open(HERE / "paired_scores.csv", "w", encoding="utf-8") as f:
        f.write("seq,domain,complete," +
                ",".join(f"{b}_{t}" for b in "ABC" for t in ALL_TURNS) +
                ",future_gain,turn6_gain,persist_gain\n")
        for s in cohort_seqs:
            d = domain_of[s]
            comp = has_all(s)
            cells = [str(correct.get((s, b, t), "")) for b in "ABC" for t in ALL_TURNS]
            st = seq_stat.get(s, {})
            f.write(f"{s},{d},{int(comp)}," + ",".join(cells) + "," +
                    f"{st.get('future_gain','')},{st.get('turn6_gain','')},{st.get('persist_gain','')}\n")

    # ---- summary.json ----------------------------------------------------------
    trunc = {b: finish.get((b, "length"), 0) for b in "ABC"}
    summary = {
        "experiment_id": exp_id,
        "model": manifest["model"]["api_model_id"],
        "generated_at": manifest.get("frozen_at"),
        "analysis_seed": BOOT_SEED, "bootstrap_reps": BOOT_REPS,
        "aggregation": "domain-macro (equal weight per sequence, equal weight per domain); "
                       "NOT comparable to micro-averaged numbers elsewhere in the paper",
        "cohort": {"planned_sequences": len(cohort_seqs),
                   "complete_sequences": len(complete_seqs),
                   "incomplete_sequences": incomplete_seqs,
                   "by_domain_complete": n_by_domain},
        "calls": {"planned": manifest["cohort"]["planned_generation_calls"],
                  "completed_records": len(rows)},
        "accuracy_by_turn_macro": {b: {str(t): round(acc_by_turn[b][t] * 100, 2) for t in ALL_TURNS}
                                   for b in "ABC"},
        "accuracy_by_turn_macro_ci95": {b: {str(t): ci([v * 100 for v in boot[f"{b}{t}"]]) for t in ALL_TURNS}
                                        for b in "ABC"},
        "per_turn_B_minus_A_macro_descriptive": {str(t): round(ba_by_turn[t], 2) for t in ALL_TURNS},
        "endpoints": {},
        "truncation_finish_reason_length_by_branch": trunc,
        "chain_errors": chain_errors,
        "caveats": [
            "Single run, single trajectory per (sequence, branch); CIs are conditional on this run.",
            "Auxiliary intervals are per-item; no multiplicity correction claimed.",
            "One-time injection changes both the current-turn information and the subsequent answer "
            "history; the estimate is the total downstream benefit of the intervention.",
            "Branch C is repeated state injection, not the paper's oracle condition.",
        ],
    }
    for key, label in (("future_gain", "primary_future_gain_B_minus_A_t7_11"),
                       ("turn6_gain", "aux1_turn6_instant_recovery_B_minus_A"),
                       ("persist_gain", "aux2_repeated_vs_one_shot_C_minus_B_t7_11")):
        summary["endpoints"][label] = {
            "point_macro": round(points[key]["point_macro"], 3),
            "ci95_macro": ci(boot[key]),
            "per_domain_point": {d: round(v, 3) for d, v in points[key]["point_per_domain"].items()},
        }
    # per-domain CIs: second bootstrap pass storing domain-level replicates.
    dom_reps = {k: {d: [] for d in DOMAINS} for k in
                ("future_gain", "turn6_gain", "persist_gain")}
    for idx in bootstrap_indices(n_by_domain, BOOT_REPS, BOOT_SEED):
        for d in DOMAINS:
            sl = domain_slices[d]
            counts = counts_from_idx(idx[d], n_by_domain[d])
            for k in dom_reps:
                dom_reps[k][d].append(weighted_mean(arrays[k][sl], counts))
    for key, label in (("future_gain", "primary_future_gain_B_minus_A_t7_11"),
                       ("turn6_gain", "aux1_turn6_instant_recovery_B_minus_A"),
                       ("persist_gain", "aux2_repeated_vs_one_shot_C_minus_B_t7_11")):
        summary["endpoints"][label]["per_domain_ci95"] = {
            d: ci(dom_reps[key][d]) for d in DOMAINS}

    with open(HERE / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps({label: {"point": v["point_macro"], "ci": v["ci95_macro"]}
                      for label, v in summary["endpoints"].items()}, indent=2))
    print(f"[analyze] wrote paired_scores.csv, summary.json, figure_persistence.pdf/png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
