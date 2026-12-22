#!/usr/bin/env python3
"""Build frozen appended materials for the three control conditions and run
the structural audit. No model output is read anywhere in this script.

Conditions (appended after the verbatim FH target prompt, separated by \n\n):
  review_reminder  : fixed generic reminder (instance-independent)
  historical_recap : FULL user-side history T1..T(t-1), verbatim, turn-labelled
  effective_state  : verbatim paired oracle prompt (current effective task)

Outputs (under <out>/):
  materials/review_reminder.txt
  materials/instances_main.jsonl   (270 target instances)
  materials/instances_pilot.jsonl  (18 pilot instances from backup cohort)
  audit/structural_report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPTS_DIR.parent
PROJECT_ROOT = OUT_DIR.parent.parent
for _p in (str(PROJECT_ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DOMAINS = ("math", "code", "database")
TARGET_TURNS = (8, 9, 10)
PILOT_PER_DOMAIN = 2

REVIEW_REMINDER = """Before answering, re-examine the entire conversation history. Keep in mind that:
- conditions stated in earlier turns may have been modified, overridden, superseded, or explicitly removed by later turns;
- some earlier conditions may have been reverted or cancelled, so an earlier value or rule may no longer apply;
- if the current request refers back to an earlier turn, follow that reference exactly as it was stated at that turn;
- your answer must reflect the requirements that are currently in effect at the latest turn.
Answer the current request as stated above. Do not repeat or restate this reminder."""

RECAP_HEADER = "## Prior user requests in this conversation (Turns {lo}..{hi})"
RECAP_NOTE = (
    "The current request above is the latest update in this conversation; "
    "the earlier requests are listed for reference in chronological order."
)
STATE_HEADER = "## Current effective task (complete, self-contained)"
STATE_NOTE = (
    "The block below restates the complete, currently effective task specification "
    "after all updates so far. Use it together with the current request above."
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def load_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_recap(fh_turns: dict, target_turn: int) -> str:
    parts = [RECAP_HEADER.format(lo=1, hi=target_turn - 1), "", RECAP_NOTE, ""]
    for t in range(1, target_turn):
        parts.append(f"[Turn {t}] {fh_turns[t]['prompt']}")
    return "\n".join(parts).rstrip()


def build_state(oracle_prompt: str) -> str:
    return "\n".join([STATE_HEADER, "", STATE_NOTE, "", oracle_prompt.rstrip()])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--mode", choices=("cohort", "full"), default="cohort",
                    help="cohort: main_cohort(_final).json; full: every conversation with a complete T1-T10 FH run-1 prefix, minus excluded dialogs (for the multi-model extension)")
    ap.add_argument("--run1-log",
                    default=str(PROJECT_ROOT / "logs_test/state_pressure_v12/qwen3-8b/dynaeval_v12_full_history_run_1.jsonl"),
                    help="which model's original FH run-1 log supplies the assistant history turns")
    ap.add_argument("--model-tag", default="qwen3-8b",
                    help="model tag used to filter exclusions with an applies_to scope")
    ap.add_argument("--suffix", default="",
                    help="filename suffix for outputs, e.g. _haiku -> instances_full_haiku.jsonl")
    args = ap.parse_args()
    out = Path(args.out)

    fh_rows = {}
    for r in load_jsonl(PROJECT_ROOT / "data/dynaeval_dataset_v12.jsonl"):
        fh_rows[(str(r["seq"]), int(r["turn"]))] = r
    orc_rows = {}
    for r in load_jsonl(PROJECT_ROOT / "data/dynaeval_dataset_v12_oracle.jsonl"):
        orc_rows[(str(r["seq"]), int(r["turn"]))] = r

    run1 = {}
    for r in load_jsonl(Path(args.run1_log)):
        run1[(str(r["sequence_id"]), int(r["turn_index"]))] = r

    main_path = out / "sampling/main_cohort_final.json"
    if not main_path.exists():
        main_path = out / "sampling/main_cohort.json"

    if args.mode == "full":
        # Full extension cohort: every conversation with a complete, non-empty
        # T1-T10 prefix in FH run 1, minus pre-registered exclusions.
        run1_path = Path(args.run1_log)
        turns_by_seq = {}
        dom_of = {}
        for r in load_jsonl(run1_path):
            seq = str(r["sequence_id"])
            t = int(r["turn_index"])
            dom_of[seq] = r["domain"]
            turns_by_seq.setdefault(seq, set()).add(t)
        excluded = set()
        excl_file = out / "audit/exclusions_full.json"
        if excl_file.exists():
            for x in json.loads(excl_file.read_text()).get("excluded_dialogs", []):
                if x.get("applies_to", "all") in ("all", args.model_tag):
                    excluded.add(x["seq"])
        pool = {d: [] for d in DOMAINS}
        for seq, dom in dom_of.items():
            if dom in DOMAINS and set(range(1, 11)).issubset(turns_by_seq[seq]) and seq not in excluded:
                pool[dom].append(seq)
        full_cohort = {d: sorted(pool[d], key=lambda s: int(s)) for d in DOMAINS}
        main_cohort = full_cohort
        tag = "full"
    else:
        main_cohort = json.loads(main_path.read_text())
        tag = "main"

    pilot_cohort_path = out / "sampling/main_cohort.json"
    pilot_cohort = json.loads(pilot_cohort_path.read_text())
    backup_cohort = json.loads((out / "sampling/backup_cohort.json").read_text())

    mat_dir = out / "materials"
    audit_dir = out / "audit"
    mat_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    (mat_dir / "review_reminder.txt").write_text(REVIEW_REMINDER + "\n")

    def build_instances(cohort: dict, tag: str):
        records = []
        issues = []
        for domain in DOMAINS:
            for seq in cohort[domain]:
                fh_t = {t: fh_rows[(seq, t)] for t in range(1, 11)}
                for turn in TARGET_TURNS:
                    target = fh_t[turn]
                    history = []
                    for t in range(1, turn):
                        history.append({"role": "user", "content": fh_t[t]["prompt"]})
                        resp = run1.get((seq, t), {}).get("raw_response")
                        history.append({"role": "assistant", "content": str(resp)})
                    recap = build_recap(fh_t, turn)
                    state = build_state(orc_rows[(seq, turn)]["prompt"])
                    appended = {
                        "review_reminder": REVIEW_REMINDER,
                        "historical_recap": recap,
                        "effective_state": state,
                    }
                    target_prompt = target["prompt"]
                    messages = {}
                    for cond, block in appended.items():
                        user_final = target_prompt + "\n\n" + block
                        msgs = [{"role": "system", "content": "FH_SYSTEM_PROMPT"}]
                        msgs.extend(history)
                        msgs.append({"role": "user", "content": user_final})
                        messages[cond] = msgs
                    rec = {
                        "seq": seq,
                        "turn": turn,
                        "domain": domain,
                        "level": target.get("level", ""),
                        "db_id": "",
                        "target_prompt": target_prompt,
                        "history": history,
                        "appended": appended,
                        "reference_answer": target["answer"],
                        "oracle_prompt": orc_rows[(seq, turn)]["prompt"],
                        "appended_sha256": {k: sha(v) for k, v in appended.items()},
                        "target_prompt_sha256": sha(target_prompt),
                        "messages_sha256": {k: sha(json.dumps(v, ensure_ascii=False)) for k, v in messages.items()},
                        "cohort": tag,
                    }
                    records.append(rec)
        return records

    main_inst = build_instances(main_cohort, tag)
    pilot_inst = build_instances(
        {d: pilot_cohort[d][:PILOT_PER_DOMAIN] for d in DOMAINS}, "pilot"
    )

    # ------------------------------------------------------------------
    # Structural audit
    # ------------------------------------------------------------------
    report = {"checked": 0, "failures": [], "checks": {}}
    fails = report["failures"]

    ref_leak_hits = []
    task_example_hits = []

    def leak_scan(rec):
        """Leakage = material hands over the to-be-solved result.

        Exemptions (each recorded transparently):
        - short literal references (<=12 chars, e.g. True/False) -- not discriminative;
        - reference text already inside the earlier *user* prompts (user's own words);
        - reference text inside the *oracle prompt itself* (docstring/doctest examples
          that are part of the task statement; the existing Oracle condition uses the
          same prompt, so this is task definition, not an injected solution).
        For code, the implementation-body check (beyond the signature) still applies.
        """
        hits = []
        ref_raw = str(rec["reference_answer"])
        ref = norm(ref_raw)
        prior_user = norm(" ".join(m["content"] for m in rec["history"] if m["role"] == "user"))
        oracle_body = norm(rec["oracle_prompt"])
        body_lines = [
            norm(ln)
            for ln in ref_raw.splitlines()
            if norm(ln) and not norm(ln).startswith("def ")
        ]
        for cond, block in rec["appended"].items():
            if cond == "review_reminder":
                continue
            b = norm(block)
            if not ref:
                continue
            if len(ref) <= 12:
                pass
            elif ref in oracle_body:
                task_example_hits.append((rec["seq"], rec["turn"], cond, "task_statement_example"))
            elif ref in prior_user:
                pass
            elif ref in b:
                hits.append((rec["seq"], rec["turn"], cond, "reference_substring"))
            if len(body_lines) >= 2 and all(ln in b for ln in body_lines):
                hits.append((rec["seq"], rec["turn"], cond, "code_body"))
            for marker in ("\\boxed{", "<FINAL>", "</FINAL>"):
                if marker in block:
                    hits.append((rec["seq"], rec["turn"], cond, f"marker:{marker}"))
        return hits

    sizes = {"review_reminder": [], "historical_recap": [], "effective_state": []}
    mismatch_log_vs_dataset = []

    for rec in main_inst + pilot_inst:
        report["checked"] += 1
        seq, turn = rec["seq"], rec["turn"]
        # 1 history structure
        if len(rec["history"]) != 2 * (turn - 1):
            fails.append({"seq": seq, "turn": turn, "check": "history_len"})
        for idx, msg in enumerate(rec["history"]):
            want_role = "user" if idx % 2 == 0 else "assistant"
            if msg["role"] != want_role:
                fails.append({"seq": seq, "turn": turn, "check": "role_order"})
                break
        # 2 assistant verbatim vs run1 log; user verbatim vs dataset & log prompt
        for t in range(1, turn):
            u = rec["history"][2 * (t - 1)]["content"]
            a = rec["history"][2 * (t - 1) + 1]["content"]
            if u != fh_rows[(seq, t)]["prompt"]:
                fails.append({"seq": seq, "turn": turn, "check": "user_vs_dataset", "t": t})
            log_prompt = run1.get((seq, t), {}).get("prompt")
            if log_prompt is not None and u != log_prompt:
                mismatch_log_vs_dataset.append((seq, t, turn))
            log_resp = run1.get((seq, t), {}).get("raw_response")
            if a != str(log_resp):
                fails.append({"seq": seq, "turn": turn, "check": "assistant_vs_run1", "t": t})
        # 3 recap completeness
        want = [f"[Turn {t}] {fh_rows[(seq, t)]['prompt']}" for t in range(1, turn)]
        got = rec["appended"]["historical_recap"]
        if not all(w in got for w in want):
            fails.append({"seq": seq, "turn": turn, "check": "recap_completeness"})
        # 4 effective_state == oracle prompt (with header)
        if norm(rec["appended"]["effective_state"]).find(norm(rec["oracle_prompt"])) < 0:
            fails.append({"seq": seq, "turn": turn, "check": "state_vs_oracle"})
        # 5 oracle/FH answer parity
        if norm(orc_rows[(seq, turn)]["answer"]) != norm(fh_rows[(seq, turn)]["answer"]):
            fails.append({"seq": seq, "turn": turn, "check": "answer_parity"})
        # 6 reminder frozen & instance-independent
        if rec["appended"]["review_reminder"] != REVIEW_REMINDER:
            fails.append({"seq": seq, "turn": turn, "check": "reminder_frozen"})
        # 7 leakage scan
        for hit in leak_scan(rec):
            ref_leak_hits.append(hit)
        # 8 size bookkeeping
        for cond in sizes:
            sizes[cond].append(len(rec["appended"][cond]))

    report["checks"] = {
        "structural_failures": len(fails),
        "leak_hits": ref_leak_hits,
        "task_statement_examples_exempted": task_example_hits,
        "user_prompt_log_vs_dataset_mismatch_rows": len(mismatch_log_vs_dataset),
        "appended_block_chars": {
            k: {
                "mean": sum(v) / len(v),
                "min": min(v),
                "max": max(v),
            }
            for k, v in sizes.items()
        },
        "reminder_sha256": sha(REVIEW_REMINDER),
    }
    report["known_dataset_repairs"] = [
        {
            "case": "seq 373 (main cohort) T11 FH prompt differs from July run-1 log row; T8-T10 and prefix T1-T7 verified identical; T11 not used by this experiment",
            "action": "kept",
        },
        {
            "case": "seq 415 (main cohort) T10 oracle prompt: current dataset adds the 1975 cutoff matching the current FH history; July oracle log row was pre-repair",
            "action": "current dataset version used; semantic parity with FH history verified",
        },
        {
            "case": "seqs 384/429/525 have pre-repair log rows at T6-T11 but are outside main and backup cohorts",
            "action": "not applicable",
        },
    ]
    report["model_tag"] = args.model_tag
    report["run1_log"] = str(args.run1_log)
    (audit_dir / f"structural_report{args.suffix}.json").write_text(json.dumps(report, indent=2) + "\n")
    (audit_dir / f"exclusions{args.suffix}.json").write_text(
        json.dumps({"excluded": [], "policy": "pre-registered quality failures only; none triggered at build time"}, indent=2) + "\n"
    )

    out_name = f"instances_{tag}{args.suffix}.jsonl"
    with open(mat_dir / out_name, "w", encoding="utf-8") as f:
        for rec in main_inst:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(mat_dir / f"instances_pilot{args.suffix}.jsonl", "w", encoding="utf-8") as f:
        for rec in pilot_inst:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(json.dumps({k: v for k, v in report.items() if k != "known_dataset_repairs"}, indent=2, ensure_ascii=False)[:2000])
    print("instances_%s:" % tag, len(main_inst), "instances_pilot:", len(pilot_inst))
    if args.mode == "full":
        (out / f"sampling/full_cohort_sizes{args.suffix}.json").write_text(json.dumps({d: len(main_cohort[d]) for d in DOMAINS}, indent=2) + "\n")
    return 0 if not fails and not ref_leak_hits else 1


if __name__ == "__main__":
    sys.exit(main())
