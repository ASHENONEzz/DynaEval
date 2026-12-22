#!/usr/bin/env python3
"""Oracle-grounded GT provenance for math sequences (v7 GT layer).

Semantics (user-specified 2026-09-17): GT is derived from the problem data,
not from model responses.  The ORACLE prompt chain restates the true current
state at every turn; diffing consecutive states yields which parameter
changed; the provenance of a component's current value is the turn where
that value content was established (a revert restores the ORIGINAL source
turn).  Every turn's mass is fully placed; T1 is measured (all source 1).

Families handled:
  'expr'  - polynomial-in-k building tasks (restated sums, conditional and
            meta-reference instructions resolved and verified against the
            oracle answer);
  'var'   - variation problems (relationship + initial_x/initial_y/target_y
            restated; verified by recomputing the reference answer);
  'assign'- generic name=value restatements (partial; flagged).
Unparseable sequences are flagged and listed (fallback = old replay GT).
"""
import json, re, sys, collections
from fractions import Fraction
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])
ORA = ROOT + '/data/dynaeval_dataset_v12_oracle.jsonl'
OUT = ROOT + '/analysis/history_state_heatmap/full_output/agg_math'
TURN_N = 11

# ---------------- term / expression parsing ----------------
_TERM_K = re.compile(r'^([+-]?\d*\.?\d*)\*?k((?:[+-]\d+\.?\d*)?)$')
_TERM_K_SECOND = re.compile(r'^([+-]?\d+\.?\d*)([+-]?\d*\.?\d*)\*?k$')

def parse_term(tok):
    tok = tok.strip()
    if tok.startswith('(') and tok.endswith(')'):
        tok = tok[1:-1].strip()
    m = _TERM_K.match(tok)
    if m:
        c = m.group(1)
        if c in ('', '+'):
            coef = Fraction(1)
        elif c == '-':
            coef = Fraction(-1)
        else:
            coef = Fraction(c)
        cst = Fraction(m.group(2)) if m.group(2) else Fraction(0)
        return (coef, cst)
    # constant-first form: '-2 + 3k' / '7+3k'
    m = _TERM_K_SECOND.match(tok)
    if m:
        cst = Fraction(m.group(1))
        c = m.group(2)
        if c in ('', '+'):
            coef = Fraction(1)
        elif c == '-':
            coef = Fraction(-1)
        else:
            coef = Fraction(c)
        return (coef, cst)
    if re.match(r'^[+-]?\d+\.?\d*$', tok):
        return (Fraction(0), Fraction(tok))
    return None

def split_top(expr):
    expr = expr.replace('\\left', '').replace('\\right', '')
    expr = re.sub(r'\s+', '', expr).rstrip('.')
    parts, buf, depth = [], '', 0
    for ch in expr:
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        if ch == '+' and depth == 0:
            parts.append(buf)
            buf = ''
        else:
            buf += ch
    parts.append(buf)
    return [p for p in parts if p]

def parse_expr_sum(expr):
    terms = []
    for tok in split_top(expr):
        t = parse_term(tok)
        if t is None:
            return None
        terms.append(t)
    return terms or None

def terms_total(terms):
    coef = sum(t[0] for t in terms)
    cst = sum(t[1] for t in terms)
    return (coef, cst)

def fmt_total(total):
    c, k = total
    out = ''
    if c:
        out += str(c) + 'k'
    if k:
        out += ('+' if (k > 0 and out) else '') + str(k)
    return out or '0'

# ---------------- oracle state extraction ----------------
def norm_rel(rel):
    s = re.sub(r'[\s${}]+', '', rel.lower())
    if 'cubicroot' in s:
        return 'inv_cbrt'
    if 'sqrt' in s:
        return 'inv_sqrt'
    if 'inversely' in s:
        return 'inv'
    if 'directly' in s:
        return 'direct'
    return s

def extract_state(prompt):
    """Return {'family', ...} describing the restated state, or {}."""
    # variation family
    m = re.search(r'varies\s+(inversely|directly)\s+as\s+(.+?)\s+and\s+'
                  r'when\s+\$x=(-?\d+)\$,\s*\$y=(-?\d+)\$', prompt)
    if m:
        st = {'family': 'var', 'rel': norm_rel(m.group(1) + ' as ' + m.group(2))}
        st['named'] = {'initial_x': Fraction(m.group(3)),
                       'initial_y': Fraction(m.group(4))}
        m2 = re.search(r'when\s+\$y=(-?\d+)\$\?', prompt)
        if m2:
            st['named']['target_y'] = Fraction(m2.group(1))
        return st
    # expression family: try latex chunks as k-term sums.  A meaningful
    # state restatement has >= 2 top-level terms ('9k + 20', '(5k+4)+(7+3k)');
    # a bare variable chunk ('k') would misparse equation-style prompts.
    for chunk in re.findall(r'\$([^$]+)\$', prompt):
        terms = parse_expr_sum(chunk)
        if terms and len(terms) >= 2 and any(c != 0 for c, _ in terms):
            return {'family': 'expr', 'terms': terms, 'pre': True}
    # numbered term list (pre-state + instruction form)
    m = re.search(r'1\.\s*(.+?)\s+2\.\s*(.+?)\s+3\.\s*(.+?)(?:\s+First,|$)',
                  prompt, re.S)
    if m:
        terms = [parse_term(re.sub(r'\s+', '', x))
                 for x in (m.group(1), m.group(2), m.group(3))]
        if all(t is not None for t in terms):
            return {'family': 'expr', 'terms': terms, 'pre': True}
    # 'Set k = 3 in the expression 9k + 20 and evaluate'
    m = re.search(r'in the expression\s+(.+?)\s+and evaluate', prompt)
    if m:
        terms = parse_expr_sum(m.group(1))
        if terms:
            st = {'family': 'expr', 'terms': terms, 'pre': False}
            mk = re.search(r'Set\s+\$?k\$?\s*=\s*(-?\d+)', prompt)
            if mk:
                st['named'] = {'k': Fraction(mk.group(1))}
            return st
    # generic assignments
    named = {}
    for am in re.finditer(r'([A-Za-z_]\w*)\s*=\s*(-?\d+)', prompt):
        named[am.group(1)] = Fraction(am.group(2))
    if named:
        return {'family': 'assign', 'named': named}
    return {}

# ---------------- instruction resolution (expr family) ----------------
def resolve_expr_turn(pre_terms, prompt, expected, answers):
    """Apply the instruction part of an oracle prompt to the restated
    (pre-update) state; verify against THIS turn's oracle answer.
    Returns (post_terms, method) or (None, reason)."""
    low = prompt.lower()
    n = len(pre_terms)

    def term_ref(word):
        for i, name in ((0, 'first'), (1, 'second'), (2, 'third')):
            if name in word:
                return i
        return None

    def ok(post):
        return expected is None or terms_total(post) == expected

    # evaluation turn: 'Set k = 3 in the expression ... and evaluate' -
    # components carry; the variable assignment lands in named
    if 'and evaluate' in low:
        return (list(pre_terms), 'eval_carry')
    # revert: 'revert the first term to exactly what it was in the original prompt'
    m = re.search(r'revert the (\w+) term to', low)
    if m:
        i = term_ref(m.group(1))
        if i is not None and 'orig_terms' in answers:
            orig = answers['orig_terms']
            if i < len(orig):
                post = list(pre_terms)
                post[i] = orig[i]
                return (post, 'revert') if ok(post) else (None, 'verify_fail')
    # conditional multiply: 'if the constant part of the second term is odd,
    # multiply it by 2'
    m = re.search(r'if the constant part of the (\w+) term is (odd|even), '
                  r'multiply it by (\d+)', low)
    if m:
        i = term_ref(m.group(1))
        if i is not None and i < n:
            c, k = pre_terms[i]
            cond = (k.numerator % 2 == 1) if m.group(2) == 'odd' \
                else (k.numerator % 2 == 0)
            post = list(pre_terms)
            if cond:
                post[i] = (c, k * int(m.group(3)))
            return (post, 'cond_multiply') if ok(post) else (None, 'verify_fail')
    # conditional add/subtract on a term: 'modify the third term by
    # subtracting 4k' with a leading 'if ... positive' condition.  When the
    # prompt carries an 'otherwise' branch, enumerate BOTH deltas and let
    # the oracle answer pick (a greedy match would read the wrong branch).
    m = re.search(r'(positive|negative)[\s\S]*?(?:modify|apply a change by) '
                  r'the (\w+) term by (subtracting|adding) (\d+)k', low)
    if m:
        i = term_ref(m.group(2))
        if i is not None and i < n:
            total = terms_total(pre_terms)
            cond = (total[0] > 0) if m.group(1) == 'positive' \
                else (total[0] < 0)
            d0 = Fraction(m.group(4)) * (-1 if m.group(3) == 'subtracting'
                                         else 1)
            deltas = [d0]
            if 'otherwise' in low:
                deltas.append(-d0)
            for d in deltas:
                post = list(pre_terms)
                if cond:
                    c, k = post[i]
                    post[i] = (c + d, k)
                if ok(post):
                    return (post, 'cond_term_delta')
            return (None, 'verify_fail')
    # meta-reference replace: 'replace the third term entirely with a new
    # term (m*k + n), where m is ... and n is ...'
    if 'replace the third term' in low and 'm*k + n' in low.replace(' ', ''):
        mref = re.search(r'where m is the coefficient of k from the simplified '
                         r'answer in the turn (?:where|when) (.+?), and n is '
                         r'the constant from (?:the simplified answer in )?'
                         r'the turn (?:where|when) (.+?)\. simplify', low, re.S)
        if mref:
            tm = find_ref_turn(mref.group(1), answers)
            tn = find_ref_turn(mref.group(2), answers)
            if tm and tn and tm in answers.get('ans_terms_by_turn', {}) \
                    and tn in answers['ans_terms_by_turn']:
                mc = answers['ans_terms_by_turn'][tm][0]
                nc = answers['ans_terms_by_turn'][tn][1]
                post = list(pre_terms)
                post[2] = (mc, nc)
                return (post, 'meta_replace') if ok(post) else (None, 'verify_fail')
        return (None, 'meta_unresolved')
    # plain 'simplify' -> the restated state IS the post state
    if re.search(r'simplify( the new expression| the expression| the sum'
                 r' of all three terms)?[.\s]*$', low.strip()) \
            or low.strip().startswith('simplify'):
        return (list(pre_terms), 'restated') if ok(pre_terms) \
            else (None, 'verify_fail')
    return (None, 'no_rule')

def find_ref_turn(desc, answers):
    """Locate the turn referenced by a meta-description like 'you first
    added the third term' / 'you changed the coefficient of k in the
    first term to 5' using the recorded per-turn instruction chain."""
    for t, instr in answers.get('instr_by_turn', {}).items():
        d = re.sub(r'\s+', ' ', desc).strip()
        i = re.sub(r'\s+', ' ', instr.lower())
        if d.endswith('to 5') and 'coefficient' in d and 'first term' in d:
            if 'coefficient of k in the first term to 5' in i:
                return t
        elif 'first added the third term' in d:
            if ('add a third term' in i) or ('third term' in i and 'add' in i):
                return t
    return None

# ---------------- variation verification ----------------
def var_answer(st):
    """Expected reference answer for a variation state, or None."""
    rel = st.get('rel')
    nm = st.get('named', {})
    if 'initial_x' not in nm or 'initial_y' not in nm or 'target_y' not in nm:
        return None
    x0, y0, tgt = nm['initial_x'], nm['initial_y'], nm['target_y']
    if rel == 'direct':
        return tgt * x0 / y0
    if rel == 'inv':
        return y0 * x0 / tgt
    if rel == 'inv_sqrt':
        return y0 * y0 * x0 / (tgt * tgt)
    if rel == 'inv_cbrt':
        return y0 * y0 * y0 * x0 / (tgt * tgt * tgt)
    return None

def parse_answer_num(ans):
    try:
        return Fraction(str(ans).strip())
    except Exception:
        return None

def parse_answer_terms(ans):
    return parse_expr_sum(str(ans))

# ---------------- provenance walk ----------------
def walk(vals):
    """vals[t-1] = value at turn t (None = not restated -> carry).
    Returns prov[t-1] = source turn of the value content held at t."""
    prov, seen = [], {}
    cur, cur_src = object(), None
    for t, v in enumerate(vals, 1):
        if v is None:
            prov.append(cur_src)
            continue
        if cur_src is None:
            src = t
        elif v == cur:
            src = cur_src
        elif v in seen:
            src = seen[v]
        else:
            src = t
        prov.append(src)
        seen.setdefault(v, src)
        cur, cur_src = v, src
    return prov

def toy_test():
    """User's six-turn scenario: initial a,b,c; T2 change a; T3 change b;
    T4 change a; T5 change c; T6 revert to turn-3 state + new parameter d.
    Expected provenance sets: {1};{1,2};{1,2,3};{1,3,4};{3,4,5};{1,2,3,6}.
    (The user's message listed T5 as {1,3,4,5}, but only three parameters
    are active at T5 - a:T4, b:T3, c:T5 - and c's change releases the
    turn-1 source; {1,3,4,5} is internally inconsistent with the T4/T6
    entries, so the walk asserts the consistent set.)"""
    a = ['a1', 'a2', 'a2', 'a3', 'a3', 'a2']
    b = ['b1', 'b1', 'b2', 'b2', 'b2', 'b2']
    c = ['c1', 'c1', 'c1', 'c1', 'c2', 'c1']
    d = [None, None, None, None, None, 'd1']
    pa, pb, pc, pd = walk(a), walk(b), walk(c), walk(d)
    sets = []
    for t in range(6):
        s = {pa[t], pb[t], pc[t]}
        if pd[t] is not None:
            s.add(pd[t])
        sets.append(sorted(s))
    expect = [[1], [1, 2], [1, 2, 3], [1, 3, 4], [3, 4, 5], [1, 2, 3, 6]]
    assert sets == expect, (sets, expect)
    print('toy provenance test OK:', sets)

# ---------------- main ----------------
def main():
    toy_test()
    seqs = {}
    for l in open(ORA):
        r = json.loads(l)
        if r.get('domain') == 'math':
            seqs.setdefault(str(r['seq']), {})[r['turn']] = r

    results, fam_ct, unresolved = {}, collections.Counter(), {}
    for s, turns in sorted(seqs.items(), key=lambda x: int(x[0])):
        instr = {t: turns[t]['prompt'] for t in turns}
        answers = {'ans_terms_by_turn': {}, 'instr_by_turn': instr}
        states, comps, flags = {}, {}, []
        # pre-scan answers
        for t in range(1, TURN_N + 1):
            at = parse_answer_terms(turns[t]['answer'])
            if at:
                answers['ans_terms_by_turn'][t] = terms_total(at)
        answers['ans_terms'] = answers['ans_terms_by_turn'].get(1)
        orig = extract_state(turns[1]['prompt'])
        if orig.get('family') == 'expr':
            answers['orig_terms'] = orig['terms']
        fam0 = None
        for t in range(1, TURN_N + 1):
            st = extract_state(turns[t]['prompt'])
            if t == 1 and not st:
                fam_ct['unparsed'] += 1
                unresolved[s] = 'T1 unparseable'
                break
            fam = st.get('family')
            if fam0 is None:
                fam0 = fam
            if fam == 'expr':
                pre = st.get('terms')
                prev = states.get(t - 1, {})
                expected = answers['ans_terms_by_turn'].get(t)
                # a single-term restatement whose total equals the previous
                # state's total is the SIMPLIFIED total, not a decomposition
                if prev.get('terms') and len(pre) == 1 \
                        and len(prev['terms']) > 1 \
                        and terms_total(pre) == terms_total(prev['terms']):
                    states[t] = {**prev, 'named': {**(prev.get('named') or {}),
                                                   **(st.get('named') or {})}}
                    continue
                if terms_total(pre) == expected:
                    post, method = pre, 'restated'
                else:
                    post, method = resolve_expr_turn(pre, turns[t]['prompt'],
                                                     expected, answers)
                    if post is None:
                        flags.append(f'T{t}:{method}')
                        post = pre
                if method == 'eval_carry':
                    states[t] = {**prev,
                                 'named': {**(prev.get('named') or {}),
                                           **(st.get('named') or {})}}
                else:
                    states[t] = {'terms': post, 'named': st.get('named', {})}
                continue
            elif fam == 'var':
                exp = var_answer(st)
                got = parse_answer_num(turns[t]['answer'])
                if exp is not None and got is not None and exp != got:
                    flags.append(f'T{t}:var_verify({exp}!={got})')
                states[t] = st
            elif fam == 'assign':
                states[t] = st
            else:
                states[t] = states.get(t - 1, {})
        else:
            # provenance walk per component
            comps = {}
            last = None
            for t in range(1, TURN_N + 1):
                st = states.get(t, {})
                cur = {}
                if st.get('family') == 'expr' or 'terms' in st:
                    for i, (c, k) in enumerate(st['terms'], 1):
                        cur[f'term{i}_coef'] = c
                        cur[f'term{i}_const'] = k
                for name, v in (st.get('named') or {}).items():
                    cur[name] = v
                if st.get('rel'):
                    cur['relationship'] = st['rel']
                if t == 1:
                    last = dict(cur)
                else:
                    merged = dict(last)
                    merged.update({k: v for k, v in cur.items()})
                    last = merged
                comps[t] = dict(last)
            # value sequences per component
            prov = {}
            all_keys = set()
            for t in range(1, TURN_N + 1):
                all_keys |= set(comps.get(t, {}))
            for key in all_keys:
                vals = [comps.get(t, {}).get(key) for t in range(1, TURN_N + 1)]
                if all(v is None for v in vals):
                    continue
                prov[key] = walk(vals)
            results[s] = {'family': fam0, 'flags': flags,
                          'components': {str(t): {k: str(v) for k, v in
                                                  comps[t].items()}
                                         for t in comps},
                          'provenance': {k: v for k, v in prov.items()}}
            fam_ct[fam0 or 'unparsed'] += 1
            if flags:
                unresolved[s] = ';'.join(flags)

    json.dump(results, open(OUT + '/gt_provenance.json', 'w'), indent=1)
    print('family counts:', dict(fam_ct))
    print('parsed seqs:', len(results), '/', len(seqs))
    nflags = sum(1 for v in results.values() if v['flags'])
    print('seqs with unresolved turns:', nflags)
    for s, f in list(unresolved.items())[:12]:
        print(f'  seq {s}: {f}')
    # spot check seq283 + seq179 provenance
    for s in ('283', '179'):
        if s in results:
            print(f'--- seq {s} provenance ---')
            for k, pv in results[s]['provenance'].items():
                print(f'  {k:22s}', pv)

    # ================= tier-2: replay + oracle confirmation =================
    sys.path.insert(0, ROOT + '/analysis/history_state_heatmap')
    from common import load_fh_log, TURNS as CT
    from gt_replay import replay_sequence, build_rows
    from math_source import (_value_forms, _form_matchers, _value_hit,
                             _norm_index, _match_ready)
    log = load_fh_log()
    math_seqs = sorted({s for (s, t) in log if log[(s, t)]['domain'] == 'math'},
                       key=int)

    def rowmap(r):
        return {'seq': str(r['seq']), 'turn': int(r['turn']),
                'slot': str(r['slot']), 'value': str(r['value']),
                'source': r['source'], 'confirmed': r['confirmed'],
                'tier': r['tier']}

    v7_rows = []
    # tier-1 rows
    for s, res in results.items():
        turns_d = seqs[s]
        for t in range(1, TURN_N + 1):
            K = 0
            act = []
            for k, pv in res['provenance'].items():
                if pv[t - 1] is not None:
                    act.append((k, pv[t - 1],
                                res['components'].get(str(t), {}).get(k)))
            K = len(act)
            if K == 0:
                continue
            for k, src, val in act:
                v7_rows.append({'seq': s, 'turn': t, 'slot': k,
                                'value': val, 'source': src,
                                'confirmed': True, 'tier': res['family']})
    # tier-2 rows
    mism = []
    conf_ct = collections.Counter()
    for s in math_seqs:
        if s in results:
            continue
        prompts = {t: log[(s, t)]['prompt'] for t in CT}
        rp = replay_sequence(prompts)
        rows = build_rows(rp, prompts)
        by_slot = collections.defaultdict(list)
        for r in rows:
            by_slot[r['slot']].append(r)
        # value-content provenance per slot: the initial version's source is
        # T1 when its value hits the T1 problem statement; a later row
        # re-establishing an earlier value content keeps the ORIGINAL source
        slot_src0 = {}
        for k, rws in by_slot.items():
            first = min(rws, key=lambda r: r['first_turn'])
            fv = first['value']
            p1 = prompts.get(1, '')
            regs = None
            if isinstance(fv, tuple) and fv and fv[0] == 'num':
                regs = _form_matchers(fv, _value_forms(fv))
            hit1 = False
            if regs is not None:
                o1 = _norm_index(p1)
                hit1 = bool(_value_hit(regs, _match_ready(p1.lower()), *o1))
            slot_src0[k] = 1 if hit1 else first['first_turn']

        def src_of(k, v, t):
            rws = by_slot.get(k, [])
            first = min(rws, key=lambda r: r['first_turn'])
            cands = [r for r in rws
                     if r.get('first_turn') is not None and r['first_turn'] <= t
                     and isinstance(r['value'], tuple) and r['value'] == v]
            if not cands:
                return None
            if v == first['value']:
                return slot_src0[k]
            return min(r['first_turn'] for r in cands)

        for t in CT:
            snap = rp['snapshots'][t]
            state, valid = snap['state'], snap['valid']
            valid = {k for k in valid
                     if not (isinstance(state.get(k), tuple) and state[k]
                             and state[k][0] == 'removed')}
            optext = seqs.get(s, {}).get(t, {}).get('prompt', '')
            olow = _match_ready(optext.lower())
            om = _norm_index(optext)
            for k in sorted(valid):
                v = state.get(k)
                if not isinstance(v, tuple) or not v:
                    continue
                confirmed = None
                if v[0] == 'num':
                    regs = _form_matchers(v, _value_forms(v))
                    confirmed = bool(_value_hit(regs, olow, *om))
                    if not confirmed:
                        # spaced-minus form: '5x - 2010' states -2010
                        sval = str(v[1])
                        try:
                            confirmed = bool(re.search(
                                r'(?<![\w.])-\s?' + re.escape(sval) +
                                r'(?![\w.])', optext.lower()))
                        except Exception:
                            pass
                    conf_ct[confirmed] += 1
                src = src_of(k, v, t)
                v7_rows.append({'seq': s, 'turn': t, 'slot': k,
                                'value': str(v), 'source': src,
                                'confirmed': confirmed, 'tier': 'replay'})
                if confirmed is False:
                    mism.append({'seq': s, 'turn': t, 'slot': k,
                                 'value': str(v)})
        # T1 synthesis: every slot whose INITIAL value hits the T1 problem
        # statement is active at T1 with source 1 (user semantics: at T1 all
        # mass comes from the initial problem)
        p1 = prompts.get(1, '')
        o1 = _norm_index(p1)
        l1 = _match_ready(p1.lower())
        for k, rws in by_slot.items():
            first = min(rws, key=lambda r: r['first_turn'])
            fv = first['value']
            if not (isinstance(fv, tuple) and fv and fv[0] == 'num'):
                continue
            regs = _form_matchers(fv, _value_forms(fv))
            if _value_hit(regs, l1, *o1):
                v7_rows.append({'seq': s, 'turn': 1, 'slot': k,
                                'value': str(fv), 'source': 1,
                                'confirmed': True, 'tier': 'replay'})
                conf_ct[True] += 1
    # ================= v7 GT panel =================
    # classify confirm-fail rows: a value that WAS restated before and
    # stops being restated signals an update the replay missed - the true
    # current value changes at the first failing turn (source inferred from
    # the oracle chain, not from the response); values that never restate
    # anywhere stay 'unverified' on their replay source.
    by_group = collections.defaultdict(list)
    for r in v7_rows:
        if r['tier'] == 'replay' and r['confirmed'] is not None:
            by_group[(r['seq'], r['slot'], r['value'])].append(r)
    for (s, k, v), grp in by_group.items():
        grp.sort(key=lambda r: r['turn'])
        seen_conf = False
        first_fail = None
        for r in grp:
            if r['confirmed']:
                seen_conf = True
            elif seen_conf and first_fail is None:
                first_fail = r['turn']
        for r in grp:
            if r['confirmed'] is False:
                if seen_conf and first_fail is not None \
                        and r['turn'] >= first_fail:
                    r['status'] = 'changed_inferred'
                    r['source'] = first_fail
                else:
                    r['status'] = 'unverified'
            else:
                r['status'] = 'confirmed'

    G = [[0.0] * TURN_N for _ in range(TURN_N)]
    N_t = [0] * TURN_N
    status_mass = {st: [0.0] * TURN_N
                   for st in ('confirmed', 'changed_inferred', 'unverified')}
    tot_mass = [0.0] * TURN_N
    for s in math_seqs:
        srows = [r for r in v7_rows if r['seq'] == s]
        by_t = collections.defaultdict(list)
        for r in srows:
            by_t[r['turn']].append(r)
        for t in range(1, TURN_N + 1):
            rs = by_t.get(t, [])
            K = len(rs)
            if K == 0:
                continue
            N_t[t - 1] += 1
            for r in rs:
                st = r.get('status', 'confirmed')
                if r['source'] is None or r['source'] < 1 or r['source'] > 11:
                    continue
                G[r['source'] - 1][t - 1] += 1.0 / K
                tot_mass[t - 1] += 1.0 / K
                status_mass[st][t - 1] += 1.0 / K
    write = OUT + '/gt_panel_v7.json'
    json.dump({
        'G': [[round(x, 4) for x in row] for row in G],
        'N_t': N_t,
        'column_mass': [round(tot_mass[t], 3) for t in range(TURN_N)],
        'status_mass_share': {st: [round(status_mass[st][t] / tot_mass[t], 3)
                                   if tot_mass[t] else None
                                   for t in range(TURN_N)]
                              for st in status_mass},
        'tier_counts': {'parsed': len(results),
                        'replay': len(math_seqs) - len(results)},
        'numeric_confirmations': dict(conf_ct),
        'mismatch_queue_size': len(mism),
        'mismatch_queue_head': mism[:60],
    }, open(write, 'w'), indent=1)
    print('v7 GT panel written:', write)
    print('column mass per turn (each seq contributes 1.0):',
          [round(tot_mass[t], 1) for t in range(TURN_N)])
    print('numeric confirmation:', dict(conf_ct))
    print('mismatch queue:', len(mism))
    print('status mass share per turn:')
    for st in status_mass:
        print(f'  {st:18s}',
              [round(status_mass[st][t] / tot_mass[t], 3) if tot_mass[t]
               else None for t in range(TURN_N)])
    json.dump(v7_rows, open(OUT + '/gt_v7_rows.json', 'w'))

if __name__ == '__main__':
    main()
