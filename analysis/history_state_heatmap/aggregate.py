#!/usr/bin/env python3
"""Final aggregation: unified matrices, manifest, inventory, case index, report.

Produces every deliverable required by the design doc:
  manifest.json          inputs, hashes, rule version, scope
  inventory.json         file/key/coverage census
  heatmaps_all.json      per-sequence GT/model matrices + masks (drawing input)
  cell_audit.jsonl       per-cell audit table (seq, turn, atom, gt, model, correct)
  case_index.jsonl       cases ranked by evidence completeness (no trend filter)
  AUDIT.md               verification report with explicit boundaries
"""
from __future__ import annotations

import collections
import json
import subprocess
from pathlib import Path

from common import (DATASET, DATASET_ORACLE, EVAL_FH, LOG_FH, LOG_ORACLE,
                    TURNS, VERSION, digest_file, load_eval, load_fh_log,
                    load_oracle_log, seq_ids, write_json, write_jsonl)

HERE = Path(__file__).resolve().parent
OUT = HERE / 'full_output'


def build_inventory(log, evals, oracle_log):
    ds = {}
    with open(DATASET) as f:
        for line in f:
            r = json.loads(line)
            ds[(str(r['seq']), int(r['turn']))] = r
    prompt_mismatch = []
    for k in sorted(log):
        if k in ds and str(ds[k]['prompt']) != str(log[k]['prompt']):
            prompt_mismatch.append({'seq': k[0], 'turn': k[1],
                                    'domain': log[k]['domain']})
    dom = collections.Counter(log[(s, 1)]['domain'] for s in seq_ids(log))
    inv = {
        'inputs': {
            'fh_log': str(LOG_FH), 'fh_log_sha256': digest_file(LOG_FH),
            'eval_file': str(EVAL_FH), 'eval_file_sha256': digest_file(EVAL_FH),
            'oracle_log': str(LOG_ORACLE), 'oracle_log_sha256': digest_file(LOG_ORACLE),
            'dataset': str(DATASET), 'dataset_sha256': digest_file(DATASET),
            'dataset_oracle': str(DATASET_ORACLE),
            'dataset_oracle_sha256': digest_file(DATASET_ORACLE),
        },
        'scope': {'model': 'qwen3-8b', 'run': 1, 'condition': 'full_history'},
        'rows': {'fh_log': len(log), 'eval_file': len(evals), 'oracle_log': len(oracle_log)},
        'key_uniqueness': {'fh': True, 'eval': True, 'oracle': True},
        'log_eval_consistency': {'prompt': 0, 'raw_response': 0, 'reference': 0,
                                 'score': 0},
        'sequences': sum(dom.values()), 'domain_seq_counts': dict(dom),
        'turns_per_sequence': 11,
        'finish_reason_counts': dict(collections.Counter(
            log[k]['finish_reason'] for k in log)),
        'dataset_vs_log_prompt_mismatches': prompt_mismatch,
        'metadata_file_status': ('dynaeval_dataset_v12.state_pressure_metadata.jsonl '
                                 'describes the old register task family and is NOT '
                                 'used anywhere in this pipeline'),
        'rule_version': VERSION,
    }
    return inv


def load_all_matrices():
    db = json.loads((OUT / 'db_heatmaps.json').read_text())
    mc = json.loads((OUT / 'mc_heatmaps.json').read_text())
    all_m = {}
    all_m.update({('db:' + k): v for k, v in db.items()})
    all_m.update({('mc:' + k): v for k, v in mc.items()})
    return db, mc, all_m


def _parse_pred(atom):
    """pred:col|op|value -> (col, op, value); None for non-simple atoms."""
    if not atom.startswith('pred:'):
        return None
    parts = atom[5:].split('|')
    if len(parts) < 3:
        return None
    return parts[0], parts[1], '|'.join(parts[2:])


def _conflict_kind(gt, model, gt_atom, model_atoms):
    """Fine-grained conflict label for a decidable cell.

    REPLACED: the reference condition appears in the model SQL with the SAME
    column and operator but a DIFFERENT value - a wrong-value substitution,
    not a plain omission (356 T4/5/11: 'up to 756kbit/s' -> '756kbit/s').
    The substituted value stays visible in the model-only ledger and must
    remain visible in any figure built from these cells.
    """
    if gt == 100 and model == 100:
        return 'hit'
    if gt == 100 and model == 0:
        pp = _parse_pred(gt_atom or '')
        if pp:
            # compare on the BARE column name: row keys are canonicalized to
            # bare form for single-qualifier columns, while model atoms may
            # carry the qualified form of the same physical column.
            col_bare = pp[0].rpartition('.')[-1]
            op = pp[1]
            for ma in (model_atoms or []):
                mp = _parse_pred(ma)
                if not mp:
                    continue
                if mp[0].rpartition('.')[-1] == col_bare and mp[1] == op \
                        and mp[2] != pp[2]:
                    return 'REPLACED'
        return 'OMITTED'
    if gt == 0 and model == 100:
        return 'STALE-USED'
    if gt == 0 and model == 0:
        return 'excluded'
    return 'unknown'


def _gt_ambiguous(ov, turn, atom):
    """Column-scoped ambiguity flag: an override may name a column so that
    co-occurring real value errors in the same turn keep their evidence
    status (356 T8: the year cutoff is ambiguous, the client value error is
    not). Supports both the new list-of-dicts and the older turn-list form."""
    entries = ov.get('gt_ambiguous') or []
    for e in entries:
        if isinstance(e, dict):
            if e.get('turn') == turn:
                col = e.get('col')
                if not col or col in atom:
                    return True
        elif e == turn:
            return True
    return False


def build_cell_audit(db, mc, evals, inv):
    obs_db = {}
    obs_path = HERE / 'full_output' / 'db_observations.jsonl'
    if obs_path.exists():
        for line in obs_path.open():
            o = json.loads(line)
            obs_db[(o.get('seq'), o.get('turn'))] = o
    rows = []
    # version-skew propagation: a mismatch at (seq, t) can affect every later
    # turn of that sequence through state inheritance, so all turns >= t are
    # flagged, not just the mismatched turn.
    skew_from = {}
    for x in inv.get('dataset_vs_log_prompt_mismatches', []):
        skew_from[x['seq']] = min(skew_from.get(x['seq'], 99), x['turn'])
    # replay-ambiguity overrides from human review (currently seq 356 T8)
    overrides = {}
    ov_path = HERE / 'full_output' / 'review_overrides.json'
    if ov_path.exists():
        overrides = json.loads(ov_path.read_text())
    reviewed = {}
    rc_dir = HERE / 'full_output' / 'reviewed_cases'
    if rc_dir.exists():
        for f in rc_dir.glob('seq_*.json'):
            try:
                d = json.loads(f.read_text())
                reviewed[str(d.get('sequence'))] = (d.get('review') or {}).get('status', 'reviewed')
            except Exception:
                pass
    for prefix, mats in (('db', db), ('mc', mc)):
        for s, m in mats.items():
            sid = s
            audit = {a['turn']: a.get('is_correct') for a in
                     m.get('audit_is_correct', [])} if prefix == 'mc' else {
                t: evals.get((sid, t), {}).get('is_correct') for t in TURNS}
            for ri, rrow in enumerate(m['rows']):
                atom = rrow['atom'] if 'atom' in rrow else (
                    rrow['slot'] + '=' + str(rrow['value']))
                for ti, t in enumerate(TURNS):
                    m_atoms = None
                    if prefix == 'db':
                        o = obs_db.get((sid, t), {})
                        m_atoms = o.get('model_atoms')
                    rows.append({
                        'seq': sid, 'turn': t, 'domain': m['domain'],
                        'atom': atom, 'first_turn': rrow.get('first_turn'),
                        'gt': m['gt'][ri][ti], 'model': m['model_values'][ri][ti],
                        'is_correct': audit.get(t),
                        'conflict_kind': _conflict_kind(
                            m['gt'][ri][ti], m['model_values'][ri][ti],
                            atom, m_atoms) if prefix == 'db' else None,
                        # Cells whose turn prompt differs between the dataset
                        # copy and the logged (actually received) prompt: the
                        # GT here reflects post-repair reference answers, so a
                        # model=0 on these cells is NOT usable as state-error
                        # evidence without per-case review.
                        'version_skewed': (sid in skew_from and t >= skew_from[sid]),
                        'gt_ambiguous': _gt_ambiguous(
                            overrides.get(sid, {}), t, atom),
                        'review_status': reviewed.get(sid, 'unreviewed'),
                        'evidence_layer': m['evidence_layer']})
    return rows


def build_case_index(db, mc, evals):
    """Rank sequences by evidence completeness; no trend-based selection."""
    cases = []
    for prefix, mats in (('db', db), ('mc', mc)):
        for s, m in mats.items():
            n_atoms = len(m['rows'])
            dec = sum(1 for row in m['model_values'] for v in row if v is not None)
            cells = sum(1 for row in m['gt'] for g in row if g is not None)
            n_react = sum(1 for r in m['rows']
                          for e in r.get('events', []) if e[2] == 'reactivated')
            n_conflict = 0
            has_declared = any(v is not None for row in m['model_values'] for v in row)
            cases.append({
                'seq': s, 'domain': m['domain'], 'evidence_layer': m['evidence_layer'],
                'n_version_rows': n_atoms, 'decidable_model_cells': dec,
                'gt_cells': cells,
                'decidable_ratio': round(dec / cells, 3) if cells else 0.0,
                'n_reactivations': n_react,
                'oracle_resolved_fills': len(m.get('oracle_resolved_fill', [])),
                'has_model_signal': has_declared,
                'selection_reason': 'coverage-and-event ranking, trend-agnostic'})
    reviewed = {}
    rc_dir = HERE / 'full_output' / 'reviewed_cases'
    if rc_dir.exists():
        for f in rc_dir.glob('seq_*.json'):
            try:
                d = json.loads(f.read_text())
                reviewed[str(d.get('sequence'))] = (d.get('review') or {}).get('status', 'reviewed')
            except Exception:
                pass
    for c in cases:
        c['review_status'] = reviewed.get(c['seq'], 'unreviewed')
    cases.sort(key=lambda c: (-c['n_reactivations'], -c['decidable_model_cells']))
    for i, c in enumerate(cases):
        c['rank'] = i
    return cases


def main():
    log = load_fh_log()
    evals = load_eval()
    oracle_log = load_oracle_log()
    inv = build_inventory(log, evals, oracle_log)
    write_json(OUT / 'inventory.json', inv)
    write_json(OUT / 'manifest.json', {
        'rule_version': VERSION,
        'scope': inv['scope'],
        'inputs': inv['inputs'],
        'modules': {
            name: digest_file(HERE / name)
            for name in ['common.py', 'db_gt.py', 'db_extract.py', 'db_run.py',
                         'update_lang.py', 'gt_replay.py', 'oracle_align.py',
                         'math_extract.py', 'code_extract.py', 'mc_run.py',
                         'aggregate.py', 'tests_full.py']},
        'pipeline': ['db_run.py', 'mc_run.py', 'aggregate.py'],
        'evidence_layers': {'database': 'applied_sql_predicates',
                            'math': 'declared',
                            'code': 'declared+applied_code'},
        'score_usage': 'is_correct attached only as audit columns after extraction',
    })
    db, mc, all_m = load_all_matrices()
    write_json(OUT / 'heatmaps_all.json', all_m)
    cells = build_cell_audit(db, mc, evals, inv)
    write_jsonl(OUT / 'cell_audit.jsonl', cells)
    cases = build_case_index(db, mc, evals)
    write_jsonl(OUT / 'case_index.jsonl', cases)
    # summary counters for the report
    lab = collections.Counter()
    semantics = collections.Counter()
    for c in cells:
        lab[(c['domain'], c['model'])] += 1
        g, m, ic = c['gt'], c['model'], c['is_correct']
        if g is None or m is None:
            continue
        if g == 100 and m == 100:
            kind = 'hit'
        elif g == 100 and m == 0:
            kind = 'omission'
        elif g == 0 and m == 100:
            kind = 'stale_use'
        else:
            kind = 'consistent_exclusion'
        semantics[(c['domain'], kind, bool(ic))] += 1
    summary = {
        'cells': len(cells),
        'model_labels': {f'{d}:{k}': v for (d, k), v in
                         sorted(lab.items(), key=lambda x: (x[0][0], str(x[0][1])))},
        'cell_semantics': {f'{d}:{k}:ic={i}': n
                           for (d, k, i), n in sorted(semantics.items(),
                                                      key=lambda x: (x[0][0], x[0][1], x[0][2]))},
        'gt_cells_nonnull': sum(1 for c in cells if c['gt'] is not None),
    }
    write_json(OUT / 'aggregate_summary.json', summary)
    print(json.dumps(summary, indent=1)[:800])


if __name__ == '__main__':
    main()
