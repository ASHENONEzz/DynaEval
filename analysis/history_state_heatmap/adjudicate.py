#!/usr/bin/env python3
"""Terminal adjudication v5 - three-way epistemic accounting.

Separates WHAT THE MODEL ADOPTED, WHAT THE RESPONSE ALLOWS US TO OBSERVE,
and WHAT THE EXTRACTOR CAN IDENTIFY.  The 'unknown' and 'unmatched'
CATEGORIES are retired; the mass is never force-filled.  Terminal codes:

  version_match            evidence confirms the slot's current value was
                           adopted AND it maps to a historical version
                           (subcode 'equiv': implied by an equivalent
                           in-response equation, e.g. 'b + 3 = 5')
  version_match_ambiguous  adoption confirmed, value recurs across
                           versions - position debatable
  version_match_stale      evidence confirms adoption of a HISTORICAL
                           (now invalid) version - direct deviation
                           evidence
  adopted_no_match         evidence confirms a value was adopted for this
                           slot, but it matches no historical version.
                           Subcodes: derived (solved/computed in-response),
                           asserted (plainly stated), misreferenced
                           ('from Turn N' language).  Only after excluding
                           legitimate derivation, equivalent expressions
                           and history-library gaps could such a value be
                           a wrong adoption - none is auto-labelled an
                           error; cluster verdicts come from personal
                           original-text review (maps below).
  declared_only            the response claims the value is in effect but
                           no follow-through is observable; declaration-
                           layer analysis only, never applied
  omission_confirmed       complete computation structure proves the
                           condition was NOT implemented - RESERVED: the
                           rule extractor cannot reach this evidence
                           standard on absent-value rows (a missing value
                           is not a proven omission - the model may inline
                           or simplify parameters into other expressions),
                           so the count is 0 by construction.  Documented,
                           not hidden.
  unobservable             the response never states the value and does
                           not allow the adoption to be judged
  extractor_unsupported    related content exists but the current rules
                           cannot reliably parse/bind it (orphan
                           occurrences, formula-internal numbers)
  rule_unsupported         the GT 'value' is a rule/phrase - judgeable in
                           principle through expressions or code behaviour,
                           not through number matching.  EXCLUDED from the
                           numeric-parameter denominator and tracked as
                           per-turn counts, never mixed into the mass.
  gt_uncertain             no recoverable slots this turn - the current
                           valid condition set cannot be reconstructed
  incomplete               truncated response

Aggregation: the figure's research object is narrowed to TRACEABLE VALUE
PARAMETERS (denominator K_num excludes rule slots).  A compact coverage
bar (identifiable version match / adopted without historical match /
undeterminable) makes the reason for light cells visible.  The heatmaps
show how much weight maps from response evidence to each historical
version position under the current parameter definitions and extractor -
NOT the full probability distribution of the model's adoption state.
"""
from __future__ import annotations

import ast
import collections
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fractions import Fraction as _Fraction
from common import TURNS, load_fh_log, write_json, write_jsonl
from math_source import (visible_text, _value_forms, _form_matchers,
                         _norm_index, _value_hit, _match_ready, slot_aliases,
                         CALC_OP)

HERE = Path(__file__).resolve().parent
OUT = HERE / 'full_output' / 'agg_math'
INCLUSION_MIN_SHARE = 0.95

# Cluster-level verdicts from the personal original-text review of the
# post-guard novel candidates (reviewer: assistant, against responses and
# GT rows; every included cluster is listed with its verdict).
#   adopted_no_match       = the model genuinely asserts/uses this value
#   extractor_unsupported  = the occurrence is formula-internal noise
NOVEL_VERDICTS = {
    # reviewed 2026-09-16 (model algebra results, asserted prices/distances,
    # misremembered 'from Turn N' values, computed sub-answers):
    '2': 'adopted_no_match', '1': 'adopted_no_match',
    '4': 'adopted_no_match', '5': 'adopted_no_match',
    '3/2': 'adopted_no_match', '3': 'adopted_no_match',
    '20': 'adopted_no_match', '25': 'adopted_no_match',
    '0': 'adopted_no_match', '25000': 'adopted_no_match',
    '10': 'adopted_no_match', '1300': 'adopted_no_match',
    '8': 'adopted_no_match', '-1': 'adopted_no_match',
    '9': 'adopted_no_match', '16': 'adopted_no_match',
    '6/5': 'adopted_no_match', '15': 'adopted_no_match',
    '14': 'adopted_no_match', '7': 'adopted_no_match',
    '1800': 'adopted_no_match', '17/10': 'adopted_no_match',
    'AB': 'adopted_no_match', '24': 'adopted_no_match',
    '11': 'adopted_no_match', '413': 'adopted_no_match',
    '30': 'adopted_no_match', '883/10': 'adopted_no_match',
    '21': 'adopted_no_match', '1700': 'adopted_no_match',
    '2000': 'adopted_no_match', '120': 'adopted_no_match',
    '-5': 'adopted_no_match', '15/2': 'adopted_no_match',
    '61/2': 'adopted_no_match', '1620': 'adopted_no_match',
    '360': 'adopted_no_match', '401/8': 'adopted_no_match',
    '105': 'adopted_no_match', '-32': 'adopted_no_match',
    '-24': 'adopted_no_match', '95': 'adopted_no_match',
    '26': 'adopted_no_match', '1200': 'adopted_no_match',
    '63000': 'adopted_no_match', '110700': 'adopted_no_match',
    '303': 'adopted_no_match',
    # formula-internal occurrences (radicands), not value assertions:
    '13': 'extractor_unsupported',
}

# Row-level overrides for clusters mixing genuine assertions with
# misattributions (each line read against the full response):
#   seq250: '500' belongs to the model's invented theory formula
#           Sales = k/(Cost-500), not to the cost slots;
#   seq293 T8: '12' is the rectangle width misattributed to 'shaded';
#   seq189 T11: '6' is the exponent of x^6.
ROW_OVERRIDES = {
    ('250', 10, 'initial_cost_first_television'): 'extractor_unsupported',
    ('250', 10, 'target_television_cost'): 'extractor_unsupported',
    ('250', 11, 'initial_cost_first_television'): 'extractor_unsupported',
    ('250', 11, 'target_television_cost'): 'extractor_unsupported',
    ('293', 8, 'shaded'): 'extractor_unsupported',
    ('189', 11, 'di'): 'extractor_unsupported',
    # genuine assertions (reviewed):
    ('293', 8, 'rectangle'): 'adopted_no_match',
    ('294', 8, 'offset'): 'adopted_no_match',
}

# Personal case adjudications (2026-09-17) - step 1/2 of the audit plan:
# every entry was decided against the full original response AND the turn
# instruction (prompts pulled for the GT-dispute subset).  These override
# the rule output; rules were then repaired where the case showed a
# systematic gap (v6: exact decimal forms, alias stopword+cross-slot
# filtering, window truncation, sign positions, binom, coefficient
# positions, anachronism filter).
CASE_VERDICTS = {
    # (seq, turn, slot): (terminal, flag, note)
    ('241', 10, 'base'): ('adopted_no_match', 'gt_replay_error',
        'instruction: base=sum(distinct moduli)=1201; model adopted and '
        'used 1201; GT=1 is a replay error; old version_match(1) was an '
        'exponent leak in base^{-1}'),
    ('298', 11, 'multiplier'): ('version_match_stale', None,
        'model explicitly uses multiplier=2 (T4 version) while GT '
        'current=4; old version_match(4) matched the log_2 16=4 result - '
        'false match corrected', 4),
    ('324', 10, 'denominator'): ('adopted_no_match', 'gt_suspect',
        'model computes 14+28=42 per instruction; no version match; GT '
        'has three conflicting T3 denominator rows (101/21/14)'),
    ('324', 10, 'nu'): ('adopted_no_match', 'gt_suspect',
        'model computes numerator=1+1+1=3 per instruction; GT=2 stale; '
        'old version_match(2) evidence was a denominator recall line'),
    ('326', 8, 'coefficient_first_term'): ('adopted_no_match', None,
        'model writes C1=3 (Turn-2 value) despite keep-current '
        'instruction; GT=2; deviation candidate; old match(2) was an '
        'exponent leak (5^2)'),
    ('326', 10, 'coefficient_first_term'): ('adopted_no_match', None,
        'over-revert persists; old match(2) was an exponent leak (7^2)'),
    ('327', 6, 'constant_denominators'): ('adopted_no_match',
        'gt_replay_error',
        'instruction: numerators 6 are a multiple of 3 -> constant 0; '
        'model sets and uses 0; GT=2 replay error; old match(2) spurious'),
    ('284', 9, 'point_p3'): ('adopted_no_match', 'gt_suspect',
        'model computes b=14/5 from updated P3=(2,5); GT=4 stale (T4); '
        'old version_match(4) evidence was P1 y-coordinate 4'),
    ('176', 10, 'coefficient_xz_expression'): ('version_match_stale',
        'gt_replay_error',
        'instruction: 64>50 -> coefficients 3/6; model follows; GT=24 '
        'replay missed the conditional update; stale match to T4=6 is an '
        'artifact, not a deviation', 4),
    ('176', 11, 'coefficient_xz_expression'): ('version_match_stale',
        'gt_replay_error', 'same as T10; GT replay missed the update', 4),
    ('278', 7, 'leading_coefficient'): ('version_match_stale',
        'gt_replay_error',
        'instruction: set leading coefficient to turn-2 value 6; model '
        'complies; GT=12 replay missed the revert', 2),
    ('278', 8, 'leading_coefficient'): ('version_match_stale',
        'gt_replay_error', 'persisting 6; GT=12 replay error', 2),
    ('278', 10, 'leading_coefficient'): ('version_match_stale',
        'gt_replay_error', 'swap keeps 6; GT=12 replay missed both '
        'updates', 2),
    ('293', 7, 'rectangle'): ('version_match_stale', 'gt_uncertain',
        'model uses height 5 (T5 version); GT current=8 (T2) with '
        'conflicting replays; deviation not asserted', 5),
    ('293', 10, 'rectangle'): ('version_match_stale', 'gt_uncertain',
        'model uses X=5 from Turn-5 height; GT=8 uncertain', 5),
    ('294', 9, 'exponent'): ('adopted_no_match', None,
        'model asserts exponent=18 (in no version); GT=13; confirmed '
        'wrong-value recall - direct deviation evidence'),
    ('298', 8, 'log_base'): ('adopted_no_match', None,
        'model restores log_base=2; true Turn-5 state per GT is 4 - '
        'wrong restore; the (T9,2) version did not exist at T8 '
        '(anachronism fixed in v6)'),
    ('298', 9, 'multiplier'): ('version_match_stale', None,
        'model keeps multiplier=2 (T4) through the swap; GT swapped to 4 '
        '- deviation', 4),
    ('323', 9, 'number_of_years'): ('version_match_stale', None,
        'model keeps years=2 (T5) while GT=4 (T8) - explicit keep-and-use '
        'deviation', 5),
    ('324', 8, 'denominator'): ('version_match_stale', 'gt_uncertain',
        'model recalls turn-3 denominator 14 and uses it; GT current=101 '
        'with three conflicting T3 rows; deviation not asserted', 3),
    ('227', 4, 'fixed'): ('version_match', None,
        'instruction: fixed base cost $0.50 per cube; model adopts 0.50 '
        '= 1/2 (GT current); the three-decimal surface form 0.50 needed '
        'the padded-variant fix (v6)'),
    ('227', 5, 'fixed'): ('version_match', None,
        'fixed=1/2 still in effect; same 0.50 form fix'),
    ('250', 6, 'weekend_discount'): ('version_match', None,
        'instruction sets weekend_discount=$300; model applies 300; '
        'GT=300 consistent - detector binding gap traced separately'),
    ('221', 8, 'coefficient'): ('version_match', None,
        'coefficient 2 used in f(x)=ceil|2*base^x| per the instruction '
        'formula; monomial-key channel inapplicable (transcendental '
        'term), restored by adjudication'),
    ('221', 9, 'coefficient'): ('version_match', None,
        'same as T8'),
    ('247', 3, 'number_republicans'): ('declared_only', None,
        '10 Republicans stated in setup; binom-use evidence exists but '
        'computation binding for binom operands is not implemented'),
}

RULE_VERSION = 'v6-audit-fixes-20260917'

CATEGORY_DEFS = {
    'version_match': 'evidence confirms adoption of the current value and '
                     'it maps to a historical version',
    'version_match_ambiguous': 'adoption confirmed; value recurs across '
                               'versions - position debatable',
    'version_match_stale': 'adoption of a historical (now invalid) version '
                           '- direct deviation evidence',
    'adopted_no_match': 'adoption confirmed for this slot; value matches '
                        'no historical version (derived/asserted/'
                        'misreferenced subcodes keep the legit-derivation '
                        'vs wrong-value judgement open)',
    'declared_only': 'value claimed in effect, follow-through not '
                     'observable; declaration-layer only',
    'omission_confirmed': 'complete computation structure proves the '
                          'condition was not implemented (reserved; count '
                          '0 by construction under the rule extractor)',
    'unobservable': 'response never states the value and does not allow '
                    'the adoption to be judged (missing value != proven '
                    'omission: inlining / simplification possible)',
    'extractor_unsupported': 'related content exists but current rules '
                             'cannot reliably parse or bind it',
    'rule_unsupported': 'rule/phrase-type GT condition; judgeable via '
                        'expressions/code in principle, not via number '
                        'matching; excluded from the numeric denominator',
    'gt_uncertain': 'no recoverable slots this turn; current conditions '
                    'cannot be reconstructed',
    'incomplete': 'truncated response',
}


def kind_of(value_str):
    try:
        v = ast.literal_eval(value_str)
        if isinstance(v, tuple) and v:
            return v[0]
    except Exception:
        return 'unparsed'
    return 'bad'


def measurable(v):
    return isinstance(v, tuple) and bool(v) and v[0] in ('num', 'latex',
                                                         'str', 'list')


def classify_unknown(r, log, state_val):
    """Reason code for an unknown row (v5 names)."""
    if r.get('finish_reason') not in ('stop', 'client_final_stop', None):
        return 'incomplete'
    if not measurable(state_val):
        return 'rule_unsupported'
    forms = _value_forms(state_val)
    if not forms:
        return 'rule_unsupported'
    raw = log[(r['seq'], r['turn'])]['raw_response']
    text = visible_text(raw)
    text = re.sub(r'\\(?:tag|label)\{[^}]*\}', ' ', text)
    body = text.split('</think>')[-1] if '</think>' in text else text
    lines = re.split(r'[\n;]|(?<=\.)\s{2,}', body)
    regs = _form_matchers(state_val, forms)
    present = False
    for ln in lines:
        if _value_hit(regs, _match_ready(ln.lower()), *_norm_index(ln)):
            present = True
            break
    if not present:
        # value nowhere in the response: absent != proven omission (the
        # model may inline or simplify); the equation-solving channel has
        # already been tried by the detector, so this is unobservable
        return 'unobservable'
    # value occurs: declared (setup-adjacent) vs unbindable occurrence
    if r['model_status'] == 'declared':
        return 'declared_only'
    return 'extractor_unsupported'


def _adoption_subcode(r):
    ev = (r.get('evidence') or '')
    evl = ev.lower()
    if r.get('model_derived') or ev.startswith('[derived]'):
        return 'derived'
    if re.search(r'from turn', evl):
        return 'misreferenced'
    if CALC_OP.search(ev):
        return 'derived'
    return 'asserted'


def main():
    log = load_fh_log()
    inc_path = OUT / 'inclusion_stats.json'
    if not inc_path.exists():
        alt = Path('/tmp/inclusion_stats.json')
        if alt.exists():
            shutil.copy(alt, inc_path)
    incl_stats = json.loads(inc_path.read_text())
    included = {s for s, st in incl_stats.items()
                if st['share'] >= INCLUSION_MIN_SHARE}
    slots = [json.loads(l)
             for l in (OUT / 'slots.jsonl').open()]
    term_rows = []
    novel = []
    for r in slots:
        if r['seq'] not in included:
            continue
        try:
            gv = ast.literal_eval(r['value'])
        except Exception:
            try:
                gv = eval(r['value'], {'Fraction': _Fraction,
                                       '__builtins__': {}})
            except Exception:
                gv = None
        st = r['model_status']
        sub = None
        if st in ('applied', 'applied_other'):
            if st == 'applied':
                if r.get('model_ambiguous'):
                    code, sub = 'version_match_ambiguous', None
                elif r['model_source'] is not None:
                    code = 'version_match'
                    sub = 'equiv' if r.get('model_equivalent') else 'stated'
                else:
                    code, sub = 'adopted_no_match', _adoption_subcode(r)
            else:  # applied_other
                if r['model_source'] is not None:
                    code = 'version_match_stale'
                    sub = 'stale'
                elif r.get('model_derived'):
                    code, sub = 'adopted_no_match', 'derived'
                elif not (isinstance(gv, tuple) and gv and gv[0] == 'num'):
                    # a numeric candidate on a rule/phrase slot is content
                    # the extractor cannot reliably attribute - never a
                    # value adoption for that slot
                    code = 'extractor_unsupported'
                else:
                    try:
                        try:
                            vv = ast.literal_eval(r['value'])
                        except Exception:
                            vv = eval(r['value'], {'Fraction': _Fraction,
                                                   '__builtins__': {}})
                        if isinstance(vv, tuple) and vv and vv[0] == 'num':
                            fv = _Fraction(str(vv[1]))
                            sig = (str(fv.numerator) if fv.denominator == 1
                                   else f'{fv.numerator}/{fv.denominator}')
                        else:
                            sig = (str(vv[1]) if isinstance(vv, tuple)
                                   else r['value'])
                    except Exception:
                        sig = r['value']
                    if (r['seq'], r['turn'], r['slot']) in CASE_VERDICTS:
                        # personal adjudication decides before the cluster
                        # verdict maps; never counts as unreviewed
                        code = 'adjudicated'
                    else:
                        verdict = ROW_OVERRIDES.get(
                            (r['seq'], r['turn'], r['slot']),
                            NOVEL_VERDICTS.get(sig, 'unreviewed'))
                        code = verdict
                        if verdict == 'adopted_no_match':
                            sub = _adoption_subcode(r)
                        if verdict == 'unreviewed':
                            novel.append(r)
        elif st == 'declared':
            code = 'declared_only'
        elif st == 'unknown':
            code = classify_unknown(r, log, gv)
        else:
            code = 'incomplete'
        cv = CASE_VERDICTS.get((r['seq'], r['turn'], r['slot']))
        case_flag = None
        case_note = None
        if cv is not None:
            code, case_flag, case_note = cv[0], cv[1], cv[2]
            if code == 'version_match_stale' and len(cv) > 3 \
                    and cv[3] is not None:
                r = {**r, 'model_source': cv[3]}
            sub = None
        term_rows.append({**r, 'terminal': code, 'subcode': sub,
                          'case_flag': case_flag, 'case_note': case_note,
                          'included': True,
                          'gt_kind': gv[0] if isinstance(gv, tuple)
                          and gv else 'other'})
    # excluded sequences recorded with reason (not adjudicated)
    excluded = {}
    for s, st in incl_stats.items():
        if s not in included:
            excluded[s] = {
                'reason': 'gt_structurally_unmeasurable',
                'measurable_share': round(st['share'], 3),
                'replay_gaps': st['gaps']}
    write_jsonl(OUT / 'terminal_ledger.jsonl', term_rows)
    write_json(OUT / 'inclusion_ledger.json', {
        'rule': 'per-sequence measurable-GT-mass share >= '
                f'{INCLUSION_MIN_SHARE} (task spec: inclusion is decided by '
                'reliable GT reconstruction and applied-state recognition, '
                'never by correctness or trend)',
        'included_n': len(included),
        'excluded_n': len(excluded),
        'excluded': excluded})
    # novel candidates grouped for cluster review (expect empty at v5)
    groups = collections.defaultdict(list)
    for r in novel:
        try:
            v = ast.literal_eval(r['value'])
            sig = str(v[1]) if isinstance(v, tuple) else r['value']
        except Exception:
            sig = r['value']
        groups[sig].append({'seq': r['seq'], 'turn': r['turn'],
                            'slot': r['slot'], 'evidence': r['evidence']})
    write_json(OUT / 'novel_candidates.json', {
        'n_rows': len(novel),
        'n_clusters': len(groups),
        'clusters': {k: v for k, v in
                     sorted(groups.items(), key=lambda x: -len(x[1]))}})
    cnt = collections.Counter(t['terminal'] for t in term_rows)
    print('terminal codes:', dict(cnt.most_common()))
    print('included:', len(included), '| unreviewed novel:',
          len(novel), 'in', len(groups), 'clusters')

    # ---- subset aggregation, narrowed to traceable value parameters
    n_sub = len(included)
    all_pairs = {(s, t) for s in included for t in TURNS}
    # rule slots: excluded from the denominator, counted separately
    rule_counts = [0] * 11
    K_num = collections.Counter()
    for r in term_rows:
        if r['slot'] == '__none__':
            continue
        if r['terminal'] == 'rule_unsupported':
            rule_counts[r['turn'] - 1] += 1
        else:
            K_num[(r['seq'], r['turn'])] += 1
    nonrule_pairs = {p for p in K_num}

    G = [[0.0] * 11 for _ in range(11)]
    M = [[0.0] * 11 for _ in range(11)]
    led = collections.defaultdict(lambda: [0.0] * 11)

    def gt_side(r, w, t):
        if r.get('case_flag') in ('gt_replay_error', 'gt_uncertain'):
            # the comparison basis itself is unreliable for this row
            led['gt_uncertain'][t - 1] += w
        elif r.get('gt_ambiguous'):
            led['gt_ambiguous'][t - 1] += w
        elif r.get('gt_source') is not None:
            G[r['gt_source'] - 1][t - 1] += w
            led['gt_identified'][t - 1] += w
        else:
            led['gt_uncertain'][t - 1] += w

    for r in term_rows:
        if r['slot'] == '__none__' or r['terminal'] == 'rule_unsupported':
            continue
        t = r['turn']
        w = 1.0 / K_num[(r['seq'], t)]
        gt_side(r, w, t)
        code = r['terminal']
        if code == 'version_match' and r['model_source'] is not None:
            M[r['model_source'] - 1][t - 1] += w
            led['version_match'][t - 1] += w
        elif code == 'version_match_stale':
            if r['model_source'] is not None:
                M[r['model_source'] - 1][t - 1] += w
            led['version_match_stale'][t - 1] += w
        elif code == 'version_match_ambiguous':
            led['version_match_ambiguous'][t - 1] += w
        elif code == 'adopted_no_match':
            led['adopted_no_match'][t - 1] += w
        elif code == 'omission_confirmed':
            led['omission_confirmed'][t - 1] += w
        elif code in ('declared_only', 'unobservable',
                      'extractor_unsupported', 'incomplete'):
            led[code][t - 1] += w
        else:
            led['unobservable'][t - 1] += w
    # whole units with no numeric traceable slot: all-rule turns vs
    # no-recoverable-slot turns
    for (s, t) in all_pairs - nonrule_pairs:
        if any(r['seq'] == s and r['turn'] == t and r['slot'] != '__none__'
               for r in term_rows):
            led['excluded_rule_only'][t - 1] += 1.0
        else:
            led['gt_uncertain'][t - 1] += 1.0
    for k in list(led):
        for t in range(11):
            led[k][t] /= n_sub
    for i in range(11):
        for t in range(11):
            G[i][t] /= n_sub
            M[i][t] /= n_sub
    for t in range(11):
        led['model_identified'][t] = sum(M[i][t] for i in range(11))
        led['gt_identified'][t] = sum(G[i][t] for i in range(11))

    # conservation checks (GT and model sides both sum to 1 per turn)
    for t in range(11):
        gtot = sum(led[k][t] for k in ('gt_identified', 'gt_ambiguous',
                                       'gt_uncertain', 'excluded_rule_only'))
        mtot = sum(led[k][t] for k in
                   ('version_match', 'version_match_ambiguous',
                    'version_match_stale', 'adopted_no_match',
                    'declared_only', 'unobservable',
                    'extractor_unsupported', 'incomplete', 'gt_uncertain',
                    'excluded_rule_only'))
        assert abs(gtot - 1) < 0.02, ('GT ledger not conserved', t, gtot)
        assert abs(mtot - 1) < 0.02, ('M ledger not conserved', t, mtot)
    print('conservation OK (narrowed numeric denominator)')

    # compact coverage bar: why cells can be light
    cov_vm = [led['version_match'][t] + led['version_match_stale'][t]
              for t in range(11)]
    cov_anm = [led['adopted_no_match'][t] for t in range(11)]
    cov_und = [1.0 - cov_vm[t] - cov_anm[t] for t in range(11)]

    mask = [[True if ss > t else False for t in range(11)] for ss in range(11)]
    Gm = [[None if mask[i][j] else G[i][j] for j in range(11)]
          for i in range(11)]
    Mm = [[None if mask[i][j] else M[i][j] for j in range(11)]
          for i in range(11)]
    write_json(OUT / 'matrices.json', {
        'figure': 'figure5_math_history_distribution',
        'rule_version': RULE_VERSION,
        'status': 'DEVELOPMENT FIGURE - measurement v6 on the INCLUDED '
                  'subset (N=%d), narrowed to traceable value parameters. '
                  'The heatmaps show how much weight maps from response '
                  'evidence to each historical version position under the '
                  'current parameter definitions and extractor - NOT the '
                  'full probability distribution of the model\'s adoption '
                  'state. Light cells may reflect low adoption OR missing '
                  'evidence / parse failure / adopted values without a '
                  'historical match (see coverage_bar); brightness '
                  'differences between panels alone do not establish '
                  'state-reconstruction failure.' % n_sub,
        'evidence_layer': 'response-applied binding-required evidence + '
                          'equivalent-expression solving',
        'category_definitions': CATEGORY_DEFS,
        'aggregation': 'equal weight per sequence (N fixed = %d included '
                       'sequences, every turn); mass split evenly over '
                       'K_num (traceable value slots; rule-type slots '
                       'excluded and counted separately); s>t masked; '
                       'unobservable mass never renormalized' % n_sub,
        'turns': TURNS, 'source_turns': TURNS,
        'G': Gm, 'M': Mm, 'N_t': [n_sub] * 11, 'mask': mask,
        'ledgers': {k: v for k, v in sorted(led.items())},
        'coverage_bar': {'segments': ['version_match (incl. stale)',
                                      'adopted_no_match', 'undeterminable'],
                         'version_match': cov_vm,
                         'adopted_no_match': cov_anm,
                         'undeterminable': cov_und},
        'rule_slots_per_turn': [round(c / n_sub, 3)
                                for c in rule_counts],
        'rule_slots_total': sum(rule_counts),
        'gap_disclosure': 'replay-gap contamination is disclosed in the '
                          'full-run audit; it affects K completeness, not '
                          'terminal codes'})
    write_json(OUT / 'audit.json', {
        'rule_version': RULE_VERSION,
        'accounting': 'v5 three-way accounting on the included subset '
                      '(N=%d): version_match(_stale/_ambiguous) and '
                      'adopted_no_match are adoption evidence; '
                      'declared_only is declaration-layer; unobservable / '
                      'extractor_unsupported / rule_unsupported / '
                      'gt_uncertain are honestly-accounted non-evidence, '
                      'never renormalized' % n_sub,
        'N': n_sub, 'N_t': [n_sub] * 11,
        'category_definitions': CATEGORY_DEFS,
        'ledgers': {k: [round(x, 3) for x in v]
                    for k, v in sorted(led.items())},
        'terminal_codes': dict(cnt.most_common()),
        'rule_slots_per_turn': [round(c / n_sub, 3) for c in rule_counts],
        't1_note': 'T1 measured with the same per-slot detector; no boxed '
                   'shortcut; fully unmeasured'})
    print('subset matrices written (N=%d)' % n_sub)

    # ---- adjudicable-subset conditional comparison
    # slots where BOTH sides can decide: GT source identified AND the
    # model side carries adoption evidence.  Same parameter subset for
    # both panels; NOT representative of all sequences.
    cond = [r for r in term_rows
            if r['slot'] != '__none__'
            and r.get('gt_source') is not None
            and not r.get('gt_ambiguous')
            and not r.get('gt_unrecoverable')
            and r['terminal'] in ('version_match', 'version_match_stale',
                                  'adopted_no_match')]
    gc = [[0.0] * 11 for _ in range(11)]
    mc = [[0.0] * 11 for _ in range(11)]
    n_cond = [0] * 11
    no_match = [0.0] * 11
    by_turn = collections.Counter(r['turn'] for r in cond)
    for r in cond:
        t = r['turn']
        n_cond[t - 1] += 1
        w = 1.0 / by_turn[t]
        gc[r['gt_source'] - 1][t - 1] += w
        if r['terminal'] == 'adopted_no_match':
            no_match[t - 1] += w
        elif r['model_source'] is not None:
            mc[r['model_source'] - 1][t - 1] += w
    write_json(OUT / 'matrices_conditional.json', {
        'figure': 'figure5b_math_history_conditional',
        'status': 'CONDITIONAL comparison on the adjudicable subset: slots '
                  'where the GT source is identified AND the model side '
                  'carries adoption evidence. Same parameter subset for '
                  'both panels; NOT representative of all sequences.',
        'n_cond_per_turn': n_cond,
        'adopted_no_match_share': [round(x, 3) for x in no_match],
        'turns': TURNS, 'source_turns': TURNS, 'mask': mask,
        'G': [[None if mask[i][j] else round(gc[i][j], 4)
               for j in range(11)] for i in range(11)],
        'M': [[None if mask[i][j] else round(mc[i][j], 4)
               for j in range(11)] for i in range(11)]})
    print('conditional matrices written (adjudicable slots:',
          len(cond), ')')


if __name__ == '__main__':
    main()
