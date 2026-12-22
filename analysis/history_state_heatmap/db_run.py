#!/usr/bin/env python3
"""Database-domain driver: GT timeline x response atoms -> labels, matrices.

Score attachment happens only here, after all extraction, as an audit signal.
is_correct never enters any state judgment.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

from common import (TURNS, load_eval, load_fh_log, seq_ids, write_json,
                    write_jsonl)
from db_extract import extract_db_responses
from db_gt import _alias_closure, run_db_gt

HERE = Path(__file__).resolve().parent


def label_cell(gt_atoms: set, gt_opaque: set, m_simple: set, m_opaque,
               m_status: str, gt_status: str):
    """Return (labels dict, unmatched list). 100/0/null per design."""
    labels, unmatched = {}, []
    if gt_status != 'ok':
        return None, unmatched  # GT unknown for the whole turn
    for a in sorted(gt_atoms):
        if m_status in ('ok', 'ok_unfenced') and m_simple is not None:
            labels[a] = 100 if a in m_simple else 0
        else:
            labels[a] = None
    for a in sorted(gt_opaque):
        if m_opaque is not None:
            labels[a] = 100 if a in m_opaque else None  # fail closed
        else:
            labels[a] = None
    if m_simple is not None and gt_atoms is not None:
        extra = m_simple - gt_atoms
        unmatched = sorted(extra)
    if m_opaque is not None and gt_opaque is not None:
        extra_o = m_opaque - gt_opaque
        unmatched += ['opaque:' + a for a in sorted(extra_o)]
    return labels, unmatched


def build_db_observations(log, timelines, responses, evals):
    obs_rows, unmatched_rows, matrices = [], [], {}
    for s in seq_ids(log):
        if log[(s, 1)]['domain'] != 'database':
            continue
        tl = timelines[s]['parsed']
        seq_tables = timelines[s].get('seq_tables', {})
        table_for = {c: t for c, t in seq_tables.items()}
        rows = timelines[s]['rows']
        atom_list = [r['atom'] for r in rows]
        first = {r['atom']: r['first_turn'] for r in rows}
        gt_matrix, model_matrix, n_obs, future = [], [], [], []
        for row in rows:
            g, m, n, f = [], [], [], []
            for t in TURNS:
                info = tl.get(t, {})
                gstat = info.get('status')
                gclosure = set(info.get('closure') or info.get('simple') or [])
                active = row['atom'] in gclosure or \
                    row['atom'] in set(info.get('opaque', []))
                eligible = t >= row['first_turn']
                g.append((100 if active else 0) if eligible and gstat == 'ok' else None)
                f.append(not eligible)
                resp = responses[(s, t)]
                if not eligible:
                    m.append(None)
                    n.append(0)
                elif resp['simple'] is not None and gstat == 'ok':
                    mclosure = _alias_closure(set(resp['simple']), {}, table_for)
                    hit = row['atom'] in mclosure or \
                        (row['atom'].startswith('predx:') and
                         row['atom'][6:] in set(resp['opaque'] or []))
                    m.append(100 if hit else 0)
                    n.append(1)
                else:
                    m.append(None)
                    n.append(0)
            gt_matrix.append(g)
            model_matrix.append(m)
            n_obs.append(n)
            future.append(f)
        # per-observation detail rows
        for t in TURNS:
            resp = responses[(s, t)]
            info = tl.get(t, {})
            gclosure = set(info.get('closure') or []) if info.get('status') == 'ok' else set()
            mclosure = (_alias_closure(set(resp['simple']), {}, table_for)
                        if resp['simple'] is not None else None)
            labels, unmatched = label_cell(
                gclosure,
                set(info.get('opaque', [])) if info.get('status') == 'ok' else set(),
                mclosure,
                set(resp['opaque']) if resp['opaque'] is not None else None,
                resp['status'], info.get('status'))
            ev = evals.get((s, t), {})
            rec = {'seq': s, 'turn': t, 'domain': 'database',
                   'evidence_layer': 'applied_sql_predicates',
                   'model_sql_status': resp['status'], 'model_sql_detail': resp['detail'],
                   'gt_status': info.get('status'),
                   'gt_atoms': info.get('simple'), 'gt_opaque_atoms': info.get('opaque'),
                   'model_atoms': resp['simple'], 'model_opaque_atoms': resp['opaque'],
                   'structures': (resp.get('structures') or []) + (info.get('structures') or []),
                   'branches': {'gt': info.get('branches'), 'model': resp.get('branches')},
                   'labels': labels, 'unmatched': unmatched,
                   'is_correct': ev.get('is_correct')}
            obs_rows.append(rec)
            for a in unmatched:
                unmatched_rows.append({'seq': s, 'turn': t, 'atom': a,
                                       'kind': 'model_only_predicate',
                                       'sql_status': resp['status'],
                                       'is_correct': ev.get('is_correct')})
        matrices[s] = {'sequence': s, 'domain': 'database',
                       'evidence_layer': 'applied_sql_predicates',
                       'rows': rows, 'turns': TURNS,
                       'gt': gt_matrix, 'model_values': model_matrix,
                       'n_observed': n_obs, 'n_expected': 1,
                       'future_mask': future,
                       'note': 'Single-run 0/100/null. Rows are predicate-version atoms; '
                               'opaque (subquery/CASE) atoms are never judged absent.'}
    return obs_rows, unmatched_rows, matrices


def main():
    out_dir = HERE / 'full_output'
    log = load_fh_log()
    evals = load_eval()
    timelines, failures = run_db_gt(log)
    responses = extract_db_responses(log)
    obs_rows, unmatched_rows, matrices = build_db_observations(
        log, timelines, responses, evals)
    write_jsonl(out_dir / 'db_observations.jsonl', obs_rows)
    write_jsonl(out_dir / 'db_unmatched.jsonl', unmatched_rows)
    write_json(out_dir / 'db_heatmaps.json', matrices)
    write_json(out_dir / 'db_gt_failures.json', failures)
    n_rec = len(obs_rows)
    lab = collections.Counter()
    dis = collections.Counter()
    for rec in obs_rows:
        if rec['labels'] is None:
            lab['gt_unknown'] += 1
            continue
        for a, v in rec['labels'].items():
            lab[v] += 1
            if v == 0 and rec['is_correct'] is True:
                dis['correct_but_missing_atom'] += 1
            if v == 100:
                lab['hit100'] = lab.get('hit100', 0)
    tot_atoms = sum(v for k, v in lab.items() if k != 'gt_unknown')
    print('observation rows:', n_rec, '| label counts:', dict(lab))
    print('audit (is_correct=True but atom judged 0):', dis)
    print('sequences:', len(matrices), '| unmatched rows:', len(unmatched_rows))


if __name__ == '__main__':
    main()
