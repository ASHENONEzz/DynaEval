#!/usr/bin/env python3
"""Aggregated parameter-source matrices for the math domain (v2 accounting).

Per the agreed normalization (every sequence contributes equal weight; within
a sequence the mass of a turn is split evenly over the task parameters K_{i,t}):

    g_{i,t,s} = (1/|K_{i,t}|) * sum_k 1[source^GT_{i,t,k} = s]
    m_{i,t,s} = (1/|K_{i,t}|) * sum_k 1[source^M_{i,t,k} = s]
    G_{s,t}   = sum_i g_{i,t,s} / N      M_{s,t} = sum_i m_{i,t,s} / N

v2 measurement rules (external audit):
  - FIXED SAMPLE: N is the number of math sequences (193) for EVERY turn.
    A turn is never dropped for having no recoverable slots; its weight goes
    to the gt_unrecoverable ledger instead.
  - T1 is measured like any other turn with the same per-slot detector.
    There is NO boxed-answer shortcut: a boxed answer is not state evidence.
  - DUAL LEDGERS, per slot with unit weight 1/K:
      GT side:   gt_identified (source definable) + gt_ambiguous (value
                 recurs across versions) + gt_unrecoverable (no version row)
                 = 1 per (i, t).
      Model side: model_identified (applied with a source) +
                 model_unmatched + model_ambiguous + model_unknown (GT-known
                 but evidence insufficient) + gt_unrecoverable (slots whose
                 GT target is undefined cannot be model-measured) = 1.
    Unknown mass is NEVER renormalized into the matrices.
  - K_{i,t} counts the slots the GT replay exposes; sequences whose replay
    hit update-parsing gaps at or before turn t are counted separately in
    seqs_with_replay_gaps (their K may undercount the true task parameters).
  - s > t is structurally masked.
"""
from __future__ import annotations

import collections
import re
from pathlib import Path

from common import TURNS, load_fh_log, write_json, write_jsonl
from math_source import build_math_sources

HERE = Path(__file__).resolve().parent
OUT = HERE / 'full_output' / 'agg_math'

LEDGER_KEYS = ('gt_identified', 'gt_ambiguous', 'gt_unrecoverable',
               'model_identified', 'model_unmatched', 'model_ambiguous',
               'model_unknown')


def aggregate(res: dict):
    n_seqs = len(res)
    G = [[0.0] * 11 for _ in range(11)]
    M = [[0.0] * 11 for _ in range(11)]
    ledgers = {k: [0.0] * 12 for k in LEDGER_KEYS}
    gap_seqs = [0] * 12
    slot_records = []
    per_seq_turn = {}

    for s, d in res.items():
        # gap contamination: a replay gap at turn u makes every turn >= u
        # potentially undercount K
        gap_turns = set()
        for gtxt in (d.get('gaps') or []):
            m = re.match(r't(\d+):', str(gtxt))
            if m:
                u = int(m.group(1))
                gap_turns.update(range(u, 12))

        for t in TURNS:
            info = d['turns'][t]
            K = info['K']
            g = collections.defaultdict(float)
            m = collections.defaultdict(float)
            gt_amb = gt_unrec = m_unm = m_amb = m_unk = 0.0
            if t in gap_turns:
                gap_seqs[t] += 1

            if K == 0:
                # nothing recoverable this turn: whole unit GT-unrecoverable,
                # but the sequence STAYS in the fixed denominator
                gt_unrec = 1.0
            else:
                for k in info['slots']:
                    gsrc = info['gt'][k]
                    rec = info['resp']['slots'][k]
                    # ---- GT side
                    if gsrc['ambiguous']:
                        gt_amb += 1 / K
                    elif gsrc['source'] is None:
                        gt_unrec += 1 / K
                    else:
                        g[gsrc['source']] += 1 / K
                    # ---- model side (only where the GT target is defined)
                    if gsrc['ambiguous'] or gsrc['source'] is not None:
                        if rec['status'] in ('applied', 'applied_other'):
                            if rec['ambiguous']:
                                m_amb += 1 / K
                            elif rec['source'] is None:
                                m_unm += 1 / K
                            else:
                                m[rec['source']] += 1 / K
                        else:
                            # declared-only / unknown / incomplete: not
                            # adoption evidence
                            m_unk += 1 / K
                    slot_records.append({
                        'seq': s, 'turn': t, 'slot': k, 'K': K,
                        'value': rec['value'],
                        'gt_source': gsrc['source'],
                        'gt_ambiguous': gsrc['ambiguous'],
                        'gt_unrecoverable': (gsrc['source'] is None
                                             and not gsrc['ambiguous']),
                        'model_status': rec['status'],
                        'model_source': rec['source'],
                        'model_ambiguous': rec['ambiguous'],
                        'model_equivalent': bool(rec.get('equivalent')),
                        'model_derived': bool(rec.get('derived')),
                        'evidence': rec.get('evidence'),
                        'is_correct': info['is_correct']})

            per_seq_turn[(s, t)] = {
                'K': K, 'g': dict(g), 'm': dict(m),
                'gt_ambiguous': gt_amb, 'gt_unrecoverable': gt_unrec,
                'model_unmatched': m_unm, 'model_ambiguous': m_amb,
                'model_unknown': m_unk}

    # fixed-denominator averaging: N = n_seqs for every turn
    for t in TURNS:
        for (s, tt), pt in per_seq_turn.items():
            if tt != t:
                continue
            for ss, w in pt['g'].items():
                G[ss - 1][t - 1] += w / n_seqs
            for ss, w in pt['m'].items():
                M[ss - 1][t - 1] += w / n_seqs
        for (s, tt), pt in per_seq_turn.items():
            if tt != t:
                continue
            for key in ('gt_ambiguous', 'gt_unrecoverable', 'model_unmatched',
                        'model_ambiguous', 'model_unknown'):
                ledgers[key][t] += pt[key] / n_seqs
        ledgers['gt_identified'][t] = sum(
            G[ss - 1][t - 1] for ss in range(1, 12))
        ledgers['model_identified'][t] = sum(
            M[ss - 1][t - 1] for ss in range(1, 12))

    # structural mask s > t
    mask = [[True if ss > t else False for t in range(11)] for ss in range(11)]
    G_masked = [[None if mask[i][j] else G[i][j] for j in range(11)]
                for i in range(11)]
    M_masked = [[None if mask[i][j] else M[i][j] for j in range(11)]
                for i in range(11)]
    return {'G': G_masked, 'M': M_masked, 'N': n_seqs,
            'N_t': [n_seqs] * 11, 'mask': mask,
            'ledgers': {k: v[1:] for k, v in ledgers.items()},
            'seqs_with_replay_gaps': gap_seqs[1:],
            'slot_records': slot_records,
            'per_seq_turn': {f'{s}|{t}': v for (s, t), v in per_seq_turn.items()}}


def main():
    log = load_fh_log()
    res = build_math_sources(log)
    agg = aggregate(res)
    OUT.mkdir(parents=True, exist_ok=True)

    write_json(OUT / 'matrices.json', {
        'figure': 'figure5_math_history_distribution',
        'status': 'DEVELOPMENT FIGURE - measurement v2; the color difference '
                  'between panels still conflates state-source differences '
                  'with detector-unidentified mass',
        'evidence_layer': 'response-applied substitution-use evidence '
                          '(binding-required: parameter reference and value '
                          'together in a computation context)',
        'aggregation': 'equal weight per sequence (N fixed = %d for every '
                       'turn); within a turn the mass is split evenly over '
                       'the task parameters K_{i,t}; G/M = sum over '
                       'sequences / N; unknown mass never renormalized; '
                       's>t masked; t=1 measured with the same per-slot '
                       'detector (no boxed shortcut)' % agg['N'],
        'turns': TURNS, 'source_turns': TURNS,
        'G': agg['G'], 'M': agg['M'], 'N_t': agg['N_t'],
        'mask': agg['mask'], 'ledgers': agg['ledgers'],
        'seqs_with_replay_gaps': agg['seqs_with_replay_gaps']})

    write_json(OUT / 'audit.json', {
        'accounting': 'per-turn mean over the FIXED sample of %d sequences; '
                      'GT side: gt_identified + gt_ambiguous + '
                      'gt_unrecoverable = 1; model side: model_identified + '
                      'model_unmatched + model_ambiguous + model_unknown + '
                      'gt_unrecoverable = 1 (slots whose GT target is '
                      'undefined cannot be model-measured)' % agg['N'],
        'N': agg['N'], 'N_t': agg['N_t'],
        'ledgers': agg['ledgers'],
        'seqs_with_replay_gaps': agg['seqs_with_replay_gaps'],
        'gap_note': 'K_{i,t} counts slots the GT replay exposes; sequences '
                    'with replay gaps at or before turn t may undercount K',
        't1_note': 'T1 measured with the same per-slot binding-required '
                   'detector; no boxed-answer shortcut'})
    write_jsonl(OUT / 'slots.jsonl', agg['slot_records'])

    print('slot ledger rows:', len(agg['slot_records']))
    print('N (fixed):', agg['N'], '| N_t:', agg['N_t'])
    print('seqs_with_replay_gaps:', agg['seqs_with_replay_gaps'])
    for key in LEDGER_KEYS:
        print(f'  {key:18s} t1..t11:',
              [round(x, 3) for x in agg['ledgers'][key]])
    # conservation checks
    for t in range(11):
        gtot = sum(agg['ledgers'][k][t]
                   for k in ('gt_identified', 'gt_ambiguous',
                             'gt_unrecoverable'))
        mtot = sum(agg['ledgers'][k][t]
                   for k in ('model_identified', 'model_unmatched',
                             'model_ambiguous', 'model_unknown',
                             'gt_unrecoverable'))
        assert abs(gtot - 1) < 1e-6, ('GT ledger not conserved', t, gtot)
        assert abs(mtot - 1) < 1e-6, ('M ledger not conserved', t, mtot)
    print('ledger conservation OK (GT and model sides both sum to 1 '
          'per turn)')
    print('G col sums t=1..11:',
          [round(sum(agg['G'][i][t] for i in range(11)
                     if agg['G'][i][t] is not None), 2) for t in range(11)])
    print('M col sums t=1..11:',
          [round(sum(agg['M'][i][t] for i in range(11)
                     if agg['M'][i][t] is not None), 2) for t in range(11)])


if __name__ == '__main__':
    main()
