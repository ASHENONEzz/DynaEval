#!/usr/bin/env python3
"""Targeted verification for the state-repair persistence experiment.

Checks (see analysis_plan.md section 9):
  V1  bootstrap multiplicity weighting: fixed sample [A,A,B] -> (2A+B)/3
  V2  domain-macro aggregation on a known example
  V3  three-branch key alignment (A/B/C x turns 6..11 identical key sets)
  V4  trajectory continuity: every stored request rebuilds byte-identically
      from cohort + this branch's own stored responses (no cross-branch
      contamination, no history truncation, injection flags correct)
  V5  B/C turn-6 request hashes identical for every sequence
  V6  prefix hash identical across branches for every sequence
  V7  duplicate-write guard: inserting an existing record is rejected
  V8  scorer reproducibility on a random sample of stored responses
  V9  B/C injection flags: B injects only at T6, C at every turn;
      A never injects
"""
from __future__ import annotations

import json
import pickle
import random
import sqlite3
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent.resolve()
PROJECT_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "scripts"), str(PROJECT_ROOT / "evaluation")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

sys.path.insert(0, str(HERE))
import analyze as az  # noqa: E402
import run_evaluation as rv  # noqa: E402
from evaluation.final_answer import truncate_at_final  # noqa: E402

DB_PATH = HERE / "checkpoint.sqlite3"
ALL_TURNS = list(range(6, 12))
RESULTS = {"pass": [], "fail": []}


def check(name: str, ok: bool, detail: str = ""):
    (RESULTS["pass"] if ok else RESULTS["fail"]).append(f"{name}: {detail}")
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def main() -> int:
    conn = sqlite3.connect(DB_PATH, timeout=60)
    conn.row_factory = sqlite3.Row
    exp_ids = [r["experiment_id"] for r in conn.execute("SELECT DISTINCT experiment_id FROM results")]
    exp_id = next((e for e in exp_ids if e.startswith("srp_v1")), None)
    if exp_id is None:
        raise SystemExit("no results yet")
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM results WHERE experiment_id=?", (exp_id,))]
    by_key = {(r["sequence_id"], r["branch"], int(r["turn"])): r for r in rows}
    print(f"[verify] experiment_id={exp_id} records={len(rows)}")

    # V1 multiplicity weighting ------------------------------------------------
    vals = np.array([10.0, 40.0])
    got = az.weighted_mean(vals, az.counts_from_idx([0, 0, 1], 2))
    check("V1_multiplicity_weighting", abs(got - (2 * 10 + 40) / 3) < 1e-9,
          f"idx=[0,0,1] over [10,40] -> {got}, expected 20.0")
    # exact bootstrap determinism: same seed reproduces identical indices
    g1 = [next(az.bootstrap_indices({"math": 3, "code": 2, "database": 2}, 2, 20260918))]
    g2 = [next(az.bootstrap_indices({"math": 3, "code": 2, "database": 2}, 2, 20260918))]
    same = all((g1[0][d] == g2[0][d]).all() for d in g1[0])
    check("V1b_bootstrap_seed_determinism", same, "same seed -> identical replicate indices")

    # V2 macro aggregation -------------------------------------------------------
    macro = az.macro_from_domain_means([0.2, 0.4, 0.6])
    check("V2_macro_aggregation", abs(macro - 0.4) < 1e-12, f"mean(0.2,0.4,0.6)={macro}")

    # V3 key alignment ------------------------------------------------------------
    cohort = [json.loads(l) for l in open(HERE / "cohort.jsonl", encoding="utf-8") if l.strip()]
    seqs = {r["seq"] for r in cohort}
    have = {}
    for (s, b, t) in by_key:
        have.setdefault(s, {}).setdefault(b, set()).add(t)
    err_keys = {(e["sequence_id"], e["branch"], int(e["turn"]))
                for e in conn.execute("SELECT sequence_id, branch, turn FROM chain_errors").fetchall()}
    documented_err_seqs = {s for (s, b, t) in err_keys if (s, b) in
                           {(k[1], k[2]) for k in by_key} or True}
    documented_err_seqs = {s for (s, _b, _t) in err_keys}
    misaligned_undocumented = [s for s in have
                               if not all(have[s].get(b, set()) == set(ALL_TURNS) for b in "ABC")
                               and s not in documented_err_seqs]
    incomplete_documented = sorted(s for s in have
                                   if not all(have[s].get(b, set()) == set(ALL_TURNS) for b in "ABC")
                                   and s in documented_err_seqs)
    check("V3_key_alignment", not misaligned_undocumented,
          f"{len(have)} sequences present; undocumented misaligned: {misaligned_undocumented[:5]}; "
          f"documented incomplete (chain_errors): {incomplete_documented}")
    unknown = [k for k in by_key if k[0] not in seqs]
    check("V3b_no_unknown_sequences", not unknown, f"unknown: {unknown[:5]}")

    # V4/V5/V6/V9 full-population structural checks --------------------------------
    import run_experiment as rx  # build_h5 + csha
    bad_request = []
    bad_flag = []
    b6_c6_mismatch = []
    seq_map = {r["seq"]: r for r in cohort}
    for (s, b, t), r in sorted(by_key.items()):
        rec = seq_map[s]
        h5 = rx.build_h5(rec)
        injected = (b == "C") or (b == "B" and t == 6)
        expected_flag = int(injected)
        if int(r["injected"]) != expected_flag:
            bad_flag.append((s, b, t, r["injected"], expected_flag))
            continue
        # rebuild request exactly as the runner did
        history = list(h5)
        ok_chain = True
        for tt in ALL_TURNS:
            if tt > t:
                break
            td = rec["turns"][str(tt)]
            inj = (b == "C") or (b == "B" and tt == 6)
            user_prompt = td["oracle_prompt"] if inj else td["incremental_prompt"]
            if tt < t:
                prev = by_key.get((s, b, tt))
                if prev is None:
                    ok_chain = False
                    break
                history = history + [{"role": "user", "content": user_prompt},
                                     {"role": "assistant", "content": str(prev["raw_response"])}]
            else:
                msgs = history + [{"role": "user", "content": user_prompt}]
                recomputed = rx.csha(msgs)
                if recomputed != r["request_hash"]:
                    bad_request.append((s, b, t, "hash"))
                if json.loads(r["request_messages"]) != msgs:
                    bad_request.append((s, b, t, "content"))
        if not ok_chain:
            bad_request.append((s, b, t, "missing_predecessor"))
    # prefix equality across branches
    from collections import defaultdict
    ph = defaultdict(set)
    for (s, b, t), r in by_key.items():
        ph[s].add(r["prefix_hash"])
    bad_prefix = sorted(s for s, v in ph.items() if len(v) != 1)
    check("V6_prefix_hash_equal_across_branches", not bad_prefix,
          f"{len(ph)} sequences; mismatched: {bad_prefix[:5]}")
    check("V4_request_rebuild", not bad_request,
          f"{len(by_key)} requests rebuilt; failures: {bad_request[:5]}")
    check("V9_injection_flags", not bad_flag, f"flag errors: {bad_flag[:5]}")

    b6 = {s: r["request_hash"] for (s, b, t), r in by_key.items() if b == "B" and t == 6}
    c6 = {s: r["request_hash"] for (s, b, t), r in by_key.items() if b == "C" and t == 6}
    common = set(b6) & set(c6)
    mism = sorted(s for s in common if b6[s] != c6[s])
    check("V5_B6_C6_request_hash_identical", not mism,
          f"{len(common)} sequences compared; mismatches: {mism[:5]}")

    # V7 duplicate-write guard -------------------------------------------------------
    ck = rx.Checkpoint(DB_PATH)
    victim = by_key[next(iter(by_key))]
    dup_rec = {k: victim[k] for k in victim if k != "is_correct"}
    dup_rec["is_correct"] = 1 - int(victim["is_correct"])
    accepted = ck.insert(dup_rec)
    check("V7_duplicate_write_guard", not accepted,
          "re-inserting an existing (experiment, model, seq, branch, turn) must be rejected")

    # V8 scorer reproducibility --------------------------------------------------------
    cache_files = sorted(HERE.glob("scoring_contexts_*.pkl"))
    ctx_map = None
    if cache_files:
        import pickle as _pkl
        # pick the cache that covers the sampled keys
        sample_probe = rows[:5]
        for cf in cache_files:
            try:
                with open(cf, "rb") as f:
                    obj = _pkl.load(f)
                cand = obj["contexts"]
                if all((r["sequence_id"], int(r["turn"])) in cand for r in sample_probe):
                    ctx_map = cand
                    break
            except Exception:
                continue
    if ctx_map is not None:
        rng = random.Random(20260918)
        sample = rng.sample(rows, min(150, len(rows)))
        bad_rescore = []
        for r in sample:
            ctx = ctx_map[(r["sequence_id"], int(r["turn"]))]
            scored = rv.score_response(str(r["raw_response"]), ctx,
                                       finish_reason=r["finish_reason"])
            if bool(scored.is_correct) != bool(r["is_correct"]) or \
               abs(float(scored.score) - float(r["score"])) > 1e-9:
                bad_rescore.append((r["sequence_id"], r["branch"], r["turn"]))
        check("V8_scorer_reproducible", not bad_rescore,
              f"rescored {len(sample)}; mismatches: {bad_rescore[:5]}")
    else:
        check("V8_scorer_reproducible", False, "no suitable scoring context cache found")

    n_fail = len(RESULTS["fail"])
    report = {"experiment_id": exp_id, "n_pass": len(RESULTS["pass"]),
              "n_fail": n_fail, "pass": RESULTS["pass"], "fail": RESULTS["fail"]}
    (HERE / "verification_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[verify] {len(RESULTS['pass'])} passed, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
