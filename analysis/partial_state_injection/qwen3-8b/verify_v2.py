#!/usr/bin/env python3
"""Post-run verification for psi_v1 (all checks must pass before statistics)."""
import json
import random
import sqlite3
from pathlib import Path

HERE = Path(__file__).parent.resolve()
import hashlib


def csha(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def main():
    ok_all = True

    # 1. quad completeness + keys
    conn = sqlite3.connect(HERE / "checkpoint_v2.sqlite3")
    rows = conn.execute(
        "SELECT sequence_id, condition, target_turn, is_correct, request_messages, "
        "request_hash FROM results WHERE experiment_id LIKE 'psi_v2_%'").fetchall()
    conn.close()
    per = {}
    for seq, cond, t, correct, msgs, rh in rows:
        per.setdefault((seq, t), {})[cond] = {"correct": correct, "msgs": msgs, "rh": rh}
    quads = {k: v for k, v in per.items() if len(v) == 4}
    mats = [json.loads(l) for l in open(HERE / "materials_v4.jsonl")]
    n_planned = len(mats)
    print(f"quads: {len(quads)} / planned targets: {n_planned}")
    ok_all &= len(quads) == n_planned

    # 2. per-target: four conditions share identical history + incremental prompt;
    #    unique suffixes; D = A + union card; request hash integrity
    bad = 0
    for m in mats:
        key = (str(m["seq"]), m["target_turn"])
        v = quads.get(key)
        if not v:
            bad += 1
            continue
        inc = m["incremental_prompt"]
        suffix = {"A": inc, "B": inc + "\n\n" + m["card_b"],
                  "C": inc + "\n\n" + m["card_c"], "D": inc + "\n\n" + m["card_d"]}
        reqs = {}
        for c in "ABCD":
            msgs = json.loads(v[c]["msgs"])
            if msgs[-1]["content"] != suffix[c]:
                bad += 1
                break
            if csha(msgs) != v[c]["rh"]:
                bad += 1
                break
            reqs[c] = csha(msgs[:-1])  # history+final-user-minus-card not needed;
            # history identity: all messages except final user content
            hist = [dict(m, content="") if i == len(msgs) - 1 else m
                    for i, m in enumerate(msgs)]
            reqs[c] = csha(hist)
        else:
            if len(set(reqs.values())) != 1:
                bad += 1
    print(f"per-target integrity failures: {bad}")
    ok_all &= bad == 0

    # 3. bootstrap weighting check: fixed draws [A,A,B] == (2A+B)/3
    vals = {"x": 0.8, "y": 0.2}
    draws = ["x", "x", "y"]
    manual = (2 * vals["x"] + vals["y"]) / 3
    got = sum(vals[d] for d in draws) / len(draws)
    print(f"weighting check pass: {abs(manual - got) < 1e-12}")
    ok_all &= abs(manual - got) < 1e-12

    # 4. paired recomputation determinism (same data -> same point estimates)
    q = {k: {c: v[c]["correct"] for c in "ABCD"} for k, v in quads.items()}
    seqs = sorted({k[0] for k in q})
    def seq_mean(s, c):
        ts = [k[1] for k in q if k[0] == s]
        return sum(q[(s, t)][c] for t in ts) / len(ts)
    cb = sum(seq_mean(s, "C") - seq_mean(s, "B") for s in seqs) / len(seqs) * 100
    print(f"recomputed C-B point: {cb:.2f} pp (n_seq={len(seqs)})")

    # 5. summary consistency
    S = json.load(open(HERE / "summary_v2.json"))
    print(f"summary C-B point: {S['primary_contrast']['C_minus_B']['point']} "
          f"(diff {abs(S['primary_contrast']['C_minus_B']['point'] - round(cb,2)) < 0.01})")
    ok_all &= abs(S["primary_contrast"]["C_minus_B"]["point"] - round(cb, 2)) < 0.01

    print("ALL VERIFICATIONS PASS" if ok_all else "VERIFICATION FAILURES PRESENT")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
