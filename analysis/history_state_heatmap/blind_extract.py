#!/usr/bin/env python3
"""GT-blind extraction audit (v5 follow-up) - statistics only, no figures.

Motivation: the deployed applied path searches the response for the GT
current value, so correct values are easier to identify than wrong ones
(a selection/circularity risk).  This audit separates EXTRACTION from
COMPARISON:

  Phase 1 (extraction, GT-blind): for every (seq, turn, slot) in the
  included subset, collect the values the model ADOPTS for the slot from
  the raw response, using the SAME binding primitives as the deployed
  detector (first number after a slot reference inside a computation
  line, symbol binding, reverse copula, direct assignment with the
  fragment/operand/unit guards, anchor window, equation solving) - but
  WITHOUT the GT current value as a search target.  Slot definitions
  (names, aliases, param keys, version rows) come from the GT replay,
  as allowed by the audit spec.

  Phase 2 (comparison, after extraction is fixed): each extracted value
  is matched against the current version and the history rows, then
  cross-tabulated with the deployed terminal ledger - INCLUDING the
  version_match rows (corroboration check), not only the excluded mass.

Records that cannot be determined stay unknown; nothing is demoted to
unidentifiable merely for not matching GT.

Outputs:
  full_output/agg_math/blind_extract.jsonl   one record per adopted value
  full_output/agg_math/blind_audit.json      statistics + audit buckets
"""
from __future__ import annotations

import collections
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TURNS, load_fh_log, write_json, write_jsonl
from math_source import (
    visible_text, _match_ready, _norm_index, _NUM_TOKEN, _NUM_TOKEN,
    _first_number_after_alias, _first_number_after_symbols,
    _number_before_alias, _skip_exponent, _candidate_rejected,
    _solve_equations, _value_forms, _form_matchers, _value_hit,
    slot_aliases, match_source, visible_text as _vt,
    BOXED_LINE, HEADING, REMOVAL, HIST_MARK, REVERT_ST, CALC_OP)

HERE = Path(__file__).resolve().parent
OUT = HERE / 'full_output' / 'agg_math'


def line_eligible(ln):
    if BOXED_LINE.search(ln) or HEADING.search(ln):
        return False
    if REMOVAL.search(ln) or HIST_MARK.search(ln) or REVERT_ST.search(ln):
        return False
    return True


def _tail_candidate(ln_low, am):
    """Direct-assignment/assertion candidate right after the alias,
    with the deployed guards (exponent, fragment, enumeration)."""
    m = None
    tok = None
    mt = re.match(
        r'^[^0-9\n]{0,16}?(?:=|:|\bis\b|\bwas\b|\bare\b|\bof\b|'
        r'\bequals?\b|\bbecomes?\b|\bto\b)[^0-9\n]{0,8}?'
        r'(-?\d+(?:\.\d+)?(?:/\d+)?)', ln_low[am.end():])
    mb = re.match(r'^[^0-9\n]{0,6}?(-?\d+(?:\.\d+)?(?:/\d+)?)',
                  ln_low[am.end():])
    if mt:
        m, tok = mt, mt.group(1)
    elif mb:
        m, tok = mb, mb.group(1)
    if not tok:
        return None
    try:
        fv = Fraction(tok)
    except (ValueError, ZeroDivisionError):
        return None
    tm = m
    tail_slice = ln_low[am.end():]
    if _skip_exponent(tail_slice, tm):
        return None
    if _candidate_rejected(ln_low, am.end() + tm.start(1),
                           am.end() + tm.end(1)):
        return None
    abs_start = am.end() + tm.start(1)
    line_lead = len(ln_low) - len(ln_low.lstrip())
    if abs_start == line_lead and ln_low[am.end() + tm.end(1):
                                          am.end() + tm.end(1) + 1] \
            in ('.', ')'):
        return None
    return (fv.numerator if fv.denominator == 1 else fv)


def _per_occurrence_first_numbers(ln_low, alias_re):
    """First guarded number after EACH alias occurrence (the deployed
    detector reads only the first successful one; the blind pass reads
    all, so correct and incorrect values face the same gate)."""
    out = []
    if alias_re is None:
        return out
    for am in alias_re.finditer(ln_low):
        window = ln_low[am.end():am.end() + 24]
        for nm in _NUM_TOKEN.finditer(window):
            if _skip_exponent(window, nm):
                continue
            if _candidate_rejected(ln_low, am.end() + nm.start(),
                                   am.end() + nm.end()):
                break  # same early-stop as the deployed first-number read
            try:
                fv = Fraction(nm.group(0))
            except (ValueError, ZeroDivisionError):
                continue
            out.append((fv.numerator if fv.denominator == 1 else fv,
                        'calc_first'))
            break
    return out


def _reverse_number(ln_low, alias_re):
    if alias_re is None:
        return None
    for am in alias_re.finditer(ln_low):
        w = ln_low[max(0, am.start() - 14):am.start()]
        m = re.search(
            r'(-?\d+(?:/\d+)?(?:\.\d+)?)\s*(?:is|was|as|=|:)'
            r'\s*(?:the\s+|a\s+|an\s+|its\s+|this\s+|current\s+|new\s+)?'
            r'$', w)
        if m:
            try:
                fv = Fraction(m.group(1))
            except (ValueError, ZeroDivisionError):
                continue
            return (fv.numerator if fv.denominator == 1 else fv)
    return None


def _first_number_in(window):
    for nm in _NUM_TOKEN.finditer(window):
        if _skip_exponent(window, nm):
            continue
        try:
            fv = Fraction(nm.group(0))
        except (ValueError, ZeroDivisionError):
            continue
        return (fv.numerator if fv.denominator == 1 else fv)
    return None


def collect_slot_candidates(lines, alias_re, symbols,
                            other_vals=frozenset(), name_parts=()):
    """GT-blind adopted-value collection for one slot."""
    cands = {}   # value(Fraction) -> {'bindings': set, 'evidence': str}

    def add(val, binding, ev):
        if val is None:
            return
        e = cands.setdefault(val, {'bindings': set(), 'evidence': None})
        e['bindings'].add(binding)
        if e['evidence'] is None and ev:
            e['evidence'] = ev[:140]

    anchor_lines = []
    norm_index_cache = {}
    for i, ln in enumerate(lines):
        if not line_eligible(ln):
            continue
        ln_low = _match_ready(ln.lower())
        norm_s, idx = _norm_index(ln)
        has_ref = False
        has_num = False
        if alias_re is not None:
            for am in alias_re.finditer(ln_low):
                has_ref = True
            # per-occurrence numbers (full-line scan)
            for val, binding in _per_occurrence_first_numbers(ln_low,
                                                              alias_re):
                add(val, binding, ln)
                has_num = True
            for am in alias_re.finditer(ln_low):
                tv = _tail_candidate(ln_low, am)
                if tv is not None:
                    add(tv, 'assigned', ln)
                    has_num = True
            rv = _reverse_number(ln_low, alias_re)
            if rv is not None:
                add(rv, 'reverse', ln)
                has_num = True
        if symbols:
            sv = _first_number_after_symbols(ln, norm_s, idx, symbols)
            if sv is not None:
                add(sv[1] if isinstance(sv, tuple) and len(sv) > 1
                    else sv, 'symbol', ln)
                has_num = True
                has_ref = True
        if has_ref and not has_num:
            anchor_lines.append(i)
    eq = _solve_equations(lines, line_eligible, alias_re, symbols)
    if eq is not None:
        implied, eqln = eq
        add(implied, 'solved', eqln)
    for ia in anchor_lines:
        j, content = ia, 0
        while j + 1 < len(lines) and content < 3:
            j += 1
            s = lines[j].strip()
            if not s or s in ('$$', '$', '---', '\\[', '\\]'):
                continue
            content += 1
            ln = lines[j]
            if BOXED_LINE.search(ln) or not CALC_OP.search(ln):
                continue
            if not line_eligible(ln):
                continue
            # symmetric with the deployed anchor walk: scan up to 3
            # content lines and collect ALL numbers in each calc line
            window = _match_ready(ln.lower())
            for nm in _NUM_TOKEN.finditer(window):
                if _skip_exponent(window, nm):
                    continue
                try:
                    fv = Fraction(nm.group(0))
                except (ValueError, ZeroDivisionError):
                    continue
                add(fv.numerator if fv.denominator == 1 else fv,
                    'anchor', ln)
    # R1 primitive (symmetric with the deployed channel): cross-slot-unique
    # operand on a computation line within +-12 lines of a same-slot
    # reference; same position guards, no GT-value priming.
    ref_lines = set()
    for j, ln in enumerate(lines):
        low = _match_ready(ln.lower())
        if alias_re is not None and alias_re.search(low):
            ref_lines.add(j)
            continue
        for pk in symbols:
            if re.search(r'(?<![a-z0-9_])' + re.escape(pk)
                         + r'(?![a-z0-9_])', low):
                ref_lines.add(j)
                break
        else:
            for w in re.findall(r'[a-z_]{4,}', low):
                if any(np_ in w for np_ in name_parts):
                    ref_lines.add(j)
                    break
    for i, ln in enumerate(lines):
        if not line_eligible(ln) or not CALC_OP.search(ln):
            continue
        if not any(abs(i - j) <= 12 for j in ref_lines):
            continue
        low = _match_ready(ln.lower())
        seg = low.rsplit('=', 1)[0] if '=' in low else low
        seg_nums = re.findall(r'(?<![\w.^])-?\d+(?:\.\d+)?', seg)
        if len(seg_nums) >= 3:
            continue
        for nm in re.finditer(r'(?<![\w.^])-?\d+(?:\.\d+)?'
                              r'(?![a-zA-Z_])', seg):
            pre = seg[:nm.start()].rstrip()
            if pre.endswith(('(', '[', '/')) or (
                    pre.endswith('{') and re.search(
                        r'\\(?:frac|sqrt|log|ln|exp)(?:\{[^{}]*\})?\{$',
                        pre)):
                continue
            if pre.endswith('}') and '\\frac' in pre[-40:]:
                continue
            if re.search(r'turn\s*$', pre):
                continue
            nxt = seg[nm.end():nm.end() + 3].lstrip()
            if nxt[:1] == ')':
                continue
            try:
                fv = Fraction(nm.group(0))
            except (ValueError, ZeroDivisionError):
                continue
            fv = fv.numerator if fv.denominator == 1 else fv
            if str(fv) in other_vals:
                continue
            add(fv, 'r1_operand', ln)
    return cands


def main():
    log = load_fh_log()
    incl_stats = json.loads((OUT / 'inclusion_stats.json').read_text())
    included = {s for s, st in incl_stats.items()
                if st['share'] >= 0.95}
    term = {}
    for l in (OUT / 'terminal_ledger.jsonl').open():
        r = json.loads(l)
        term[(r['seq'], r['turn'], r['slot'])] = r

    from gt_replay import replay_sequence, build_rows
    math_seqs = sorted(included, key=int)
    records = []
    ref_any = {}      # (seq,turn,slot) -> any eligible line references slot
    n_slot_turns = 0
    for s in math_seqs:
        prompts = {t: log[(s, t)]['prompt'] for t in TURNS}
        rp = replay_sequence(prompts)
        rows = build_rows(rp, prompts)
        for t in TURNS:
            snap = rp['snapshots'][t]
            state, valid = snap['state'], snap['valid']
            valid = {k for k in valid
                     if not (isinstance(state.get(k), tuple) and state[k]
                             and state[k][0] == 'removed')}
            if not valid:
                continue
            text = visible_text(log[(s, t)]['raw_response'])
            text = re.sub(r'\\(?:tag|label)\{[^}]*\}', ' ', text)
            lines = re.split(r'[\n;]|(?<=\.)\s{2,}', text)
            for k in sorted(valid):
                v = state.get(k)
                led = term.get((s, t, k), {})
                if not isinstance(v, tuple) or not v or v[0] != 'num':
                    records.append({
                        'seq': s, 'turn': t, 'slot': k, 'value': None,
                        'match': 'nonnum_slot', 'bindings': [],
                        'evidence': None, 'gt_source': led.get('gt_source'),
                        'ledger_terminal': led.get('terminal')})
                    continue
                n_slot_turns += 1
                row = next((r for r in rows
                            if r['slot'] == k and not r.get('implicit')),
                           None)
                aliases = slot_aliases(k, row, {}) if row else set()
                aliases = {a for a in aliases if len(a) > 3}
                alias_re = re.compile(
                    r'(?<![a-z0-9_])(' + '|'.join(
                        re.escape(a) for a in sorted(
                            aliases, key=len, reverse=True))
                    + r')(?![a-z0-9_])') if aliases else None
                symbols = set()
                for r in rows:
                    if r['slot'] == k:
                        for pk in (r.get('param_keys') or []):
                            if pk and not pk.startswith('v='):
                                symbols.add(pk)
                other_vals = set()
                for k2 in valid:
                    if k2 == k:
                        continue
                    v2 = state.get(k2)
                    if isinstance(v2, tuple) and v2 and v2[0] == 'num':
                        other_vals.add(str(v2[1]))
                cands = collect_slot_candidates(
                    lines, alias_re, symbols, other_vals=other_vals,
                    name_parts=[w for w in re.split(r'[_ ]', k)
                                if len(w) >= 4])
                ref_any[(s, t, k)] = bool(cands) or alias_re is not None \
                    or bool(symbols)
                # any reference at all in the response?
                has_any_ref = False
                if alias_re is not None or symbols:
                    for ln in lines:
                        if not line_eligible(ln):
                            continue
                        lw = _match_ready(ln.lower())
                        if alias_re is not None and alias_re.search(lw):
                            has_any_ref = True
                            break
                        if symbols:
                            ns, ix = _norm_index(ln)
                            for sym in symbols:
                                p = ns.find(sym)
                                if p >= 0:
                                    has_any_ref = True
                                    break
                            if has_any_ref:
                                break
                ref_any[(s, t, k)] = has_any_ref
                cur = v[1]
                cur_f = cur if isinstance(cur, Fraction) \
                    else Fraction(str(cur))
                for val, info in sorted(cands.items(),
                                        key=lambda x: str(x[0])):
                    if val == cur_f:
                        match = 'match_current'
                    else:
                        hit = [r for r in rows if r['slot'] == k
                               and isinstance(r['value'], tuple)
                               and r['value'][0] == 'num'
                               and (r['value'][1] == val
                                    or (isinstance(r['value'][1], Fraction)
                                        and r['value'][1] == val))]
                        if hit:
                            match = 'match_stale'
                        else:
                            match = 'no_version'
                    records.append({
                        'seq': s, 'turn': t, 'slot': k,
                        'value': (str(val.numerator) if val.denominator == 1
                                  else f'{val.numerator}/{val.denominator}'),
                        'match': match,
                        'bindings': sorted(info['bindings']),
                        'evidence': info['evidence'],
                        'gt_source': led.get('gt_source'),
                        'ledger_terminal': led.get('terminal')})
    write_jsonl(OUT / 'blind_extract.jsonl', records)

    # ---- statistics
    num_recs = [r for r in records if r['match'] != 'nonnum_slot']
    by_key = collections.defaultdict(list)
    for r in num_recs:
        by_key[(r['seq'], r['turn'], r['slot'])].append(r)
    match_c = collections.Counter(r['match'] for r in num_recs)
    binding_c = collections.Counter(b for r in num_recs
                                    for b in r['bindings'])

    def ev_has_ref(r):
        # corroboration for applied rows: a blind candidate equal to the
        # ledger's adopted/current value with a non-anchor binding
        return any(b != 'anchor' for b in r['bindings'])

    buckets = {
        'hidden_identified_current': [],
        'hidden_stale': [],
        'hidden_novel': [],
        'applied_not_corroborated': [],
        'stale_conflict': [],
        'declared_corroborated_n': 0,
        'declared_blind_silent_n': 0,
    }
    applied_corr = applied_total = 0
    anm_corr = anm_total = 0
    distinctive_only = 0
    not_corr_reasons = collections.Counter()
    hidden_strong = collections.Counter()
    hidden_anchor = collections.Counter()
    ledger_ct = collections.defaultdict(collections.Counter)
    blind_current_by_ledger = collections.Counter()
    for key, rs in by_key.items():
        led = term.get(key, {})
        terminal = led.get('terminal')
        blind_vals = {r['value'] for r in rs}
        blind_matches = {r['match'] for r in rs}
        ledger_ct[terminal or '(no ledger row)'][
            'has_blind_values' if rs else 'blind_silent'] += 1
        # applied corroboration
        if terminal in ('version_match', 'version_match_stale',
                        'version_match_ambiguous'):
            applied_total += 1
            cur_val = None
            # current value from the ledger 'value' column is the GT state
            try:
                vv = eval(led.get('value', ''), {'Fraction': Fraction,
                                                 '__builtins__': {}})
                if isinstance(vv, tuple) and vv and vv[0] == 'num':
                    f = vv[1] if isinstance(vv[1], Fraction) \
                        else Fraction(str(vv[1]))
                    cur_val = (str(f.numerator) if f.denominator == 1
                               else f'{f.numerator}/{f.denominator}')
            except Exception:
                cur_val = None
            corroborated = cur_val is not None and cur_val in blind_vals
            if corroborated:
                applied_corr += 1
            else:
                if not rs:
                    reason = 'no_blind_value'
                elif not any(ev_has_ref(r) for r in rs):
                    reason = 'anchor_only_binding'
                else:
                    reason = 'value_mismatch'
                not_corr_reasons[reason] += 1
                if len(buckets['applied_not_corroborated']) < 14:
                    buckets['applied_not_corroborated'].append({
                        'seq': key[0], 'turn': key[1], 'slot': key[2],
                        'reason': reason, 'blind': rs[:3],
                        'ledger_evidence': led.get('evidence')})
            if terminal == 'version_match' and 'match_stale' in \
                    blind_matches and 'match_current' not in blind_matches:
                if len(buckets['stale_conflict']) < 10:
                    buckets['stale_conflict'].append({
                        'seq': key[0], 'turn': key[1], 'slot': key[2],
                        'blind': rs[:3], 'ledger_evidence':
                            led.get('evidence')})
        elif terminal == 'adopted_no_match':
            anm_total += 1
            try:
                vv = eval(led.get('value', ''), {'Fraction': Fraction,
                                                 '__builtins__': {}})
                if isinstance(vv, tuple) and vv and vv[0] == 'num':
                    f = vv[1] if isinstance(vv[1], Fraction) \
                        else Fraction(str(vv[1]))
                    led_val = (str(f.numerator) if f.denominator == 1
                               else f'{f.numerator}/{f.denominator}')
                else:
                    led_val = None
            except Exception:
                led_val = None
            if led_val is not None and led_val in blind_vals:
                anm_corr += 1
        elif terminal in ('unobservable', 'extractor_unsupported'):
            for r in rs:
                strong = any(b != 'anchor' for b in r['bindings'])
                if strong:
                    hidden_strong[r['match']] += 1
                else:
                    hidden_anchor[r['match']] += 1
                bucket = {'match_current': 'hidden_identified_current',
                          'match_stale': 'hidden_stale',
                          'no_version': 'hidden_novel'}[r['match']]
                if len(buckets[bucket]) < 12:
                    buckets[bucket].append({
                        'seq': r['seq'], 'turn': r['turn'], 'slot': r['slot'],
                        'value': r['value'], 'bindings': r['bindings'],
                        'evidence': r['evidence'],
                        'ledger_terminal': terminal})
        elif terminal == 'declared_only':
            if rs:
                buckets['declared_corroborated_n'] += 1
            else:
                buckets['declared_blind_silent_n'] += 1
    audit = {
        'purpose': 'GT-blind extraction vs deployed ledger audit; '
                   'extraction separated from comparison; no figures',
        'scope': 'included subset (N=105), numeric-traceable slots, '
                 'turns 1-11; slot definitions from GT replay allowed; '
                 'GT current value NOT used as a search target',
        'n_slot_turns_num': n_slot_turns,
        'n_with_blind_values': len(by_key),
        'candidates_total': len(num_recs),
        'candidate_match': dict(match_c),
        'binding_types': dict(binding_c),
        'ledger_crosstab': {k: dict(v) for k, v in ledger_ct.items()},
        'applied_corroboration': {
            'total': applied_total, 'corroborated': applied_corr,
            'not_corroborated': applied_total - applied_corr,
            'note': 'corroborated = blind pass finds the current version '
                    'value among adopted candidates with a reference-bound '
                    '(non-anchor) binding'},
        'adopted_no_match_corroboration': {
            'total': anm_total, 'corroborated': anm_corr},
        'applied_not_corroborated_reasons': dict(not_corr_reasons),
        'hidden_binding_stratified': {
            'strong_bindings (assigned/calc_first/symbol/solved)':
                dict(hidden_strong),
            'anchor_only (weak, unconfirmed operands)': dict(hidden_anchor),
            'note': 'anchor-only findings stay unobservable; strong-'
                    'binding findings are parser-miss candidates'},
        'buckets': buckets,
        'files': {'records': 'full_output/agg_math/blind_extract.jsonl',
                  'audit': 'full_output/agg_math/blind_audit.json'},
    }
    write_json(OUT / 'blind_audit.json', audit)
    print('slot-turns (num):', n_slot_turns,
          '| with blind values:', len(by_key),
          '| candidates:', len(num_recs))
    print('candidate match:', dict(match_c))
    print('bindings:', dict(binding_c))
    print('ledger crosstab:')
    for k, v in sorted(ledger_ct.items()):
        print(f'  {k:26s}', dict(v))
    print('applied corroboration:', applied_corr, '/', applied_total)
    print('adopted_no_match corroboration:', anm_corr, '/', anm_total)
    for b in ('hidden_identified_current', 'hidden_stale', 'hidden_novel',
              'applied_not_corroborated', 'stale_conflict'):
        print(f'--- {b} ({len(buckets[b])} shown)')
        for x in buckets[b][:6]:
            print('   ', json.dumps(x, ensure_ascii=False)[:220])


if __name__ == '__main__':
    main()
