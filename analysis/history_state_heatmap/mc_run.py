#!/usr/bin/env python3
"""Math+code driver: replay GT, oracle cross-check/fill, response labels.

Label contract (single run):
  GT[t]    = 100  the version is the currently correct state at t
           = 0    the version is not current at t
           = null turn out of scope (future), slot invalid (replay gap),
                  or initial-task turn (no explicit slot versions)
  Model[t] = 100  declared/applied evidence confirms this version adopted
           = 0    evidence confirms a different value for this slot, or
                  (applied/code) the value is provably absent
           = null undecidable
Scores (is_correct) are attached last as audit columns only.
"""
from __future__ import annotations

import collections
import re
from pathlib import Path

from common import (TURNS, load_eval, load_fh_log, load_oracle_log, seq_ids,
                    write_json, write_jsonl)
from code_extract import extract_code_declarations
from gt_replay import build_rows, find_state_key, replay_sequence
from math_extract import extract_math_declarations
from oracle_align import collect_gap_turns, oracle_crosscheck
from update_lang import slot_key_for_clause

HERE = Path(__file__).resolve().parent


def apply_gapfill(replay, gapfill, gap_turn_texts):
    """Restore unknown slots from oracle statements (recorded provenance)."""
    filled = []
    for t, fills in gapfill.items():
        if t == 1:
            continue
        snap = replay['snapshots'][t]
        state, valid = snap['state'], snap['valid']
        clause_texts = gap_turn_texts.get(t, [])
        mention_keys = []
        for c in clause_texts:
            mention_keys += slot_key_for_clause({'text': c, 'slots': []})
        for mk in mention_keys:
            if mk in valid:
                continue
            best, score = None, 0.0
            mkw = set(mk.split('_'))
            for fk in fills:
                fw = set(fk.split('_'))
                if not fw or not mkw:
                    continue
                iou = len(mkw & fw) / len(mkw | fw)
                if iou > score:
                    best, score = fk, iou
            if best and score >= 0.34:
                state[mk] = fills[best]
                valid.add(mk)
                filled.append({'turn': t, 'slot': mk, 'value': str(fills[best]),
                               'oracle_slot': best})
    return filled


def label_sequence(seq, domain, rows, replay, responses, slot_keys):
    """Per-turn labels for one sequence."""
    snaps = replay['snapshots']
    gt_m, model_m, n_obs, future = [], [], [], []
    row_meta = []
    for row in rows:
        key, val = row['slot'], row['value']
        g, m, n, f = [], [], [], []
        for t in TURNS:
            snap = snaps[t]
            state, valid = snap['state'], snap['valid']
            eligible = t >= row['first_turn'] and t != 1
            current = key in valid and state.get(key) == val
            g.append((100 if current else 0) if eligible else None)
            f.append(not eligible)
            resp = responses[(seq, t)]
            model_val = None
            if eligible and resp['status'] in ('ok', 'multiple_final_answers'):
                if domain == 'math':
                    decls = [d for d in resp['declarations'] if d['role'] == 'declared']
                    pk = set(row.get('param_keys') or [])
                    hit = False
                    other = False
                    for d in decls:
                        v = d['value']
                        matched = False
                        param_matched = False
                        if d.get('param') and pk:
                            dnorm = re.sub(r'[^a-z0-9=]', '', d['param'])
                            for k in pk:
                                if dnorm == k or (
                                        len(dnorm) >= 5 and len(k) >= 5 and
                                        (dnorm in k or k in dnorm)):
                                    matched = True
                                    param_matched = True
                                    break
                        if d['slot'] == key:
                            matched = True
                        if matched and (v == val or _num_eq(v, val)):
                            hit = True
                        elif param_matched:
                            # param-level evidence of a different value: justified 0
                            other = True
                    if hit:
                        model_val = 100
                    elif other:
                        model_val = 0
                else:
                    # Code: literal PRESENCE is positive adoption evidence (100).
                    # Absence is NOT judged 0: the literal may be recomputed,
                    # aliased, or reformulated by an equivalent implementation,
                    # and bare value occurrence carries no slot binding for the
                    # negative direction. 0s for the code domain are therefore
                    # not emitted at all; observations keep the full literal
                    # ledger for per-case review.
                    dvals = [d['value'] for d in resp['declarations']
                             if d['slot'] == key and d['role'] == 'declared']
                    alits = resp.get('code_literals') or []
                    lit_hit = any(_lit_eq(v, val) for v in alits)
                    def_hit = (val[0] == 'num' and
                               any(str(val[1]) == str(d)
                                   for d in (resp.get('code_defaults') or [])))
                    if lit_hit or def_hit or any(v == val or _num_eq(v, val)
                                                 for v in dvals):
                        model_val = 100
                    else:
                        model_val = None
            m.append(model_val)
            n.append(1 if model_val is not None else 0)
        gt_m.append(g)
        model_m.append(m)
        n_obs.append(n)
        future.append(f)
        row_meta.append(row)
    return gt_m, model_m, n_obs, future, row_meta


def _num_eq(a, b):
    from fractions import Fraction
    if isinstance(a, tuple) and a[0] == 'num' and isinstance(b, tuple) and b[0] == 'num':
        try:
            return Fraction(str(a[1])) == Fraction(str(b[1]))
        except (ValueError, ZeroDivisionError):
            return False
    return False


def _lit_eq(lit, val):
    if isinstance(val, tuple) and val[0] == 'num' and lit[0] == 'num':
        try:
            from fractions import Fraction
            return Fraction(str(lit[1])) == Fraction(str(val[1]))
        except (ValueError, ZeroDivisionError):
            return False
    if isinstance(val, tuple) and val[0] == 'str' and lit[0] == 'str':
        return str(lit[1]) == str(val[1])
    if isinstance(val, tuple) and val[0] == 'bool' and lit[0] == 'bool':
        return bool(lit[1]) == bool(val[1])
    if isinstance(val, tuple) and val[0] == 'list' and lit[0] == 'list':
        return re.sub(r'\s+', '', str(lit[1])) == re.sub(r'\s+', '', str(val[1]))
    return False


def _literal_type_match(val):
    return isinstance(val, tuple) and val[0] in ('num', 'str', 'bool', 'list')


def main():
    log = load_fh_log()
    oracle_log = load_oracle_log()
    evals = load_eval()
    seqs = [s for s in seq_ids(log) if log[(s, 1)]['domain'] in ('math', 'code')]
    obs_rows, matrices, conflicts_all, gapfill_all, cross_all = [], {}, [], [], []
    stat = collections.Counter()
    for s in seqs:
        domain = log[(s, 1)]['domain']
        prompts = {t: log[(s, t)]['prompt'] for t in TURNS}
        oracle_prompts = {t: oracle_log[(s, t)]['prompt'] for t in TURNS}
        replay = replay_sequence(prompts)
        gap_turns = collect_gap_turns(replay)
        cross, gapfill, conflicts = oracle_crosscheck(replay, oracle_prompts, gap_turns)
        gap_texts = {}
        for t in sorted(gap_turns):
            gap_texts[t] = [c['text'] for c in replay['plans'][t]['clauses']
                            if c['kind'] == 'update' and c.get('op') in
                            ('unsupported', 'conditional')]
        filled = apply_gapfill(replay, gapfill, gap_texts)
        for fdoc in filled:
            fdoc['seq'] = s
        gapfill_all += filled
        for cdoc in conflicts:
            cdoc['seq'] = s
        conflicts_all += conflicts
        rows = build_rows(replay, prompts)
        slot_keys = [r['slot'] for r in rows]
        responses = {}
        for t in TURNS:
            raw = log[(s, t)]['raw_response']
            fr = log[(s, t)].get('finish_reason')
            if domain == 'math':
                r = extract_math_declarations(raw, fr, slot_keys)
            else:
                r = extract_code_declarations(raw, fr, slot_keys)
            r['seq'] = s
            r['turn'] = t
            responses[(s, t)] = r
            for d in r['declarations']:
                ev = {'seq': s, 'turn': t, 'domain': domain, 'role': d['role'],
                      'slot': d['slot'], 'value': str(d['value']),
                      'text': d['text'], 'start': d['start'], 'end': d['end']}
                obs_rows.append(ev)
        gt_m, model_m, n_obs, future, row_meta = label_sequence(
            s, domain, rows, replay, responses, slot_keys)
        matrices[s] = {
            'sequence': s, 'domain': domain,
            'evidence_layer': 'declared' if domain == 'math' else 'declared+applied_code',
            'rows': row_meta, 'turns': TURNS,
            'gt': gt_m, 'model_values': model_m,
            'n_observed': n_obs, 'n_expected': 1, 'future_mask': future,
            'oracle_resolved_fill': [f for f in filled],
            'note': 'Single-run 0/100/null. Math rows are (slot,value) versions from '
                    'FH update replay; oracle fills carry source=oracle_resolved. '
                    'Code rows combine declared text and AST literal evidence; '
                    'rule-style slots may be null when absence is unprovable.'}
        for t in TURNS:
            stat[(domain, 'obs')] += 1
        stat[(domain, 'gap_turns')] += len(gap_turns)
    # attach is_correct audit per sequence/turn to matrices (after labeling)
    for s, mat in matrices.items():
        audit = []
        for t in TURNS:
            ev = evals.get((s, t), {})
            audit.append({'turn': t, 'is_correct': ev.get('is_correct')})
        mat['audit_is_correct'] = audit
    write_jsonl(HERE / 'full_output/mc_observations.jsonl', obs_rows)
    write_jsonl(HERE / 'full_output/mc_oracle_conflicts.jsonl', conflicts_all)
    write_jsonl(HERE / 'full_output/mc_oracle_gapfill.jsonl', gapfill_all)
    write_json(HERE / 'full_output/mc_heatmaps.json', matrices)
    print('sequences:', len(matrices), '| declaration rows:', len(obs_rows))
    print('gap turns:', dict((k[0] + ':' + k[1], v) for k, v in stat.items()))
    print('oracle conflicts:', len(conflicts_all), '| gapfill applied:', len(gapfill_all))
    lab = collections.Counter()
    for mat in matrices.values():
        for row_m, row_g, row_n in zip(mat['model_values'], mat['gt'], mat['n_observed']):
            for mv in row_m:
                lab[mv] += 1
    print('model label counts:', dict(lab))


if __name__ == '__main__':
    main()
