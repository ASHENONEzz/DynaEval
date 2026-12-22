#!/usr/bin/env python3
"""Math-domain history-source extraction for the aggregated figure.

Version-source definitions (identical for GT and model sides):
  - a version's source turn is the turn that established it;
  - a value that stays current keeps its original source;
  - a revert that restores an old version keeps that old source, with the
    revert recorded as an event;
  - implicit initial values established by the Turn-1 task belong to T1 and
    are marked implicit_initial (value may be unknown);
  - a value recurring across independent versions keeps source ambiguity;
  - model outputs with no matching historical version go to unmatched;
  - history-answer references are tracked separately from task parameters.

Response-side applied detection (v2, binding-required):
  Setup evidence itself is binding-aware for numeric values: the value must
  be the FIRST number after a slot reference in the line (the alias points
  at THIS value, not at a different number in the same line), or the value
  must be distinctive on its own.  A slot's current value counts as APPLIED
  only when such a setup line ALSO carries a real arithmetic operation
  where the same local binding holds:
    (a) numeric values: the value is the FIRST number after a slot
        reference in that computation line (locally bound pair), or
    (b) LaTeX values: the expression (distinctive: normalized length>=4)
        occurs with raw-token boundaries in the computation line - the
        expression itself is the operand, or
    (c) short latex / string values: the value and a slot reference occur
        together in the computation line.
  Without binding evidence a co-occurrence is 'declared' only; recurring
  numbers that cannot be bound to the parameter stay unknown.

  Matching is boundary-aware everywhere:
    - numbers: '2' never matches '20', '1.2' or 'T2' (raw-line regex);
    - latex: normalized-form occurrence verified against RAW token
      boundaries via an index map ('a1' never matches inside 'a13', while
      '256^3 = 16777216' still matches because the raw neighbours of the
      expression are separators);
    - strings: word boundaries on lowercase text.
  Historical-mention lines (previously / remember / earlier / originally /
  used to / back in turn / old value ...), removal statements, revert
  statements, headings/step numbers and boxed-answer lines are excluded
  from all GT-value evidence.  A real arithmetic operation requires an
  operand digit next to the operator: plain prose, 'kbit/s'-style units
  and a bare '=' are not computations.
  No final-answer inversion is used anywhere.
"""
from __future__ import annotations

import re
from fractions import Fraction

from common import TURNS, load_fh_log, seq_ids
from gt_replay import build_rows, replay_sequence
from update_lang import extract_values

THINK = re.compile(r'<think>.*?</think>', re.S)
BOXED = re.compile(r'\\boxed\{')

# A real arithmetic operation or function application: a LaTeX math
# command (operator or math function), an operator with a digit on at
# least one side, or symbolic variable arithmetic ('b + 3 = 5':
# letter-op-digit, digit-op-letter for non-minus ops so '6-pack' cannot
# match).  Bare '=', prose letters, plain-word function names
# ('logarithm') and letter/letter units ('kbit/s') do NOT count.
CALC_OP = re.compile(
    r'(?:\\(?:times|cdot|div|frac|sqrt|pm|binom)'
    r'|\\(?:log|ln|exp|sin|cos|tan|sec|csc|cot)(?![a-z])'
    r'|\d\s*[+*/^×÷-]\s*[\d.(]'
    r'|[\d.)]\s*[+*/^×÷-]\s*\d'
    r'|[a-z]\s*[-+*/^×÷]\s*[\d.(]'
    r'|[\d.)]\s*[+*/^×÷]\s*[a-z])')

REMOVAL = re.compile(
    r'\b(remov\w*|drop\w*|cancel\w*|no restriction|without|'
    r'no longer|eliminat\w*)\b', re.I)
HIST_MARK = re.compile(
    r'\b(previously|remember\w*|earlier|originally|used to|back in turn|'
    r'old (?:value|version|multiplier|parameter|offset|base|argument)|'
    r'from the (?:instructions|prompt|original|previous))\b', re.I)
REVERT_ST = re.compile(
    r'\b(revert\w*|restor\w*|back to|original value)\b', re.I)
HEADING = re.compile(r'^\s*#{2,}|\bStep\s+\d+\s*:')
TURN_N = re.compile(r'\b[Tt]urn\s+\d+')
BOXED_LINE = re.compile(r'\\boxed')

_NUM_TOKEN = re.compile(r'-?\d+(?:/\d+)?(?:\.\d+)?')


def visible_text(raw: str) -> str:
    return THINK.sub(lambda m: ' ' * len(m.group(0)), raw)


def _norm(s: str) -> str:
    return re.sub(r'[^a-z0-9]', '', str(s).lower())


def _norm_index(s: str):
    """(normalized lowercase alnum string, raw index per norm char)."""
    chars, idx = [], []
    for i, ch in enumerate(s.lower()):
        if ch.isascii() and ch.isalnum():
            chars.append(ch)
            idx.append(i)
    return ''.join(chars), idx


def _scrub_numbers(ln: str) -> str:
    """Remove turn-index tokens so 'Turn 3' does not leak the number 3."""
    return TURN_N.sub(' ', ln)


def _value_forms(v):
    """Searchable surface forms of a typed value."""
    if not isinstance(v, tuple) or not v:
        return []
    kind = v[0]
    if kind == 'num':
        f = v[1]
        if isinstance(f, Fraction):
            forms = [str(f.numerator) + '/' + str(f.denominator)]
            if f.denominator == 1:
                forms.append(str(f.numerator))
                forms.append(f'{f.numerator}.0')
            else:
                # canonical exact decimal form when the fraction terminates
                # (denominator 2^a * 5^b); no approximate expansion
                d = f.denominator
                while d % 2 == 0:
                    d //= 2
                while d % 5 == 0:
                    d //= 5
                if d == 1:
                    dec = f.numerator / f.denominator
                    txt = f'{dec:.10f}'.rstrip('0').rstrip('.')
                    forms.append(txt)
                    # exact zero-padded variants ('0.50' for 0.5): only
                    # when the padded text round-trips to the same value
                    for nd in (2, 3):
                        padded = f'{dec:.{nd}f}'
                        try:
                            if Fraction(padded) == f:
                                forms.append(padded)
                        except (ValueError, ZeroDivisionError):
                            pass
            return forms
        forms = [str(v[1])]
        if isinstance(v[1], int):
            forms.append(f'{v[1]}.0')
        return forms
    if kind == 'latex':
        return [_norm(v[1])] if len(_norm(v[1])) >= 2 else []
    if kind == 'str':
        s = str(v[1]).lower()
        return [s] if len(s) >= 2 else []
    if kind == 'list':
        return [re.sub(r'[^0-9,]', '', str(v[1]))] if len(str(v[1])) > 4 else []
    return []


def _form_matchers(v, forms):
    """(matcher, target) pairs; target 'low' = regex on the raw lowercase
    line, 'latexnorm' = normalized form verified on raw token boundaries."""
    out = []
    for f in forms:
        esc = re.escape(f)
        if v[0] in ('num', 'list'):
            # right boundary blocks digit continuation ('2' in '20') and
            # decimal continuation ('2' in '2.5') but allows sentence
            # punctuation ('is 2.')
            out.append((re.compile(r'(?<![\w.])' + esc + r'(?!\w|\.\d)'), 'low'))
        elif v[0] == 'str':
            out.append((re.compile(r'(?<![a-z0-9_])' + esc + r'(?![a-z0-9_])'),
                        'low'))
        else:
            out.append((f, 'latexnorm'))
    return out


def _latex_hit(form, raw_line, norm_s, idx):
    """True iff `form` occurs in the normalized string at a position whose
    RAW neighbours are token boundaries (non-alnum or line edge)."""
    start = 0
    while True:
        p = norm_s.find(form, start)
        if p < 0:
            return False
        rs = idx[p]
        rend = idx[p + len(form) - 1] + 1
        before_ok = rs == 0 or not raw_line[rs - 1].isalnum()
        after_ok = rend >= len(raw_line) or not raw_line[rend].isalnum()
        if before_ok and after_ok:
            return True
        start = p + 1


def _value_hit(matchers, ln_low, norm_s, idx):
    for m, target in matchers:
        if target == 'low':
            if m.search(ln_low):
                return True
        else:
            if _latex_hit(m, ln_low, norm_s, idx):
                return True
    return False


def slot_aliases(slot: str, row, prompts) -> set:
    """Reference words that can point at this slot in a response."""
    aliases = set()
    full = slot.lower()
    if len(full) > 3:
        # the slot's own full name (both underscored and spaced forms) -
        # name PARTS fail their own boundaries inside the compound token
        aliases.add(full)
        spaced = full.replace('_', ' ')
        if spaced != full:
            aliases.add(spaced)
    for w in re.split(r'[_ ]', slot):
        if len(w) > 2 and w not in ('the', 'and', 'for'):
            aliases.add(w.lower())
    for pk in (row.get('param_keys') or []):
        if pk.startswith('v='):
            continue
        for w in re.split(r'[^a-z0-9]+', pk.lower()):
            if len(w) > 2:
                aliases.add(w)
    clause = row.get('introduce_clause') or ''
    for m in re.finditer(r'[a-z_]{4,}', clause.lower()):
        w = m.group(0)
        if w not in _CLAUSE_STOP:
            aliases.add(w)
    return aliases


_CLAUSE_STOP = frozenset((
    'change', 'set', 'sets', 'setting', 'modify', 'update', 'updated',
    'replace', 'replaced', 'value', 'values', 'instead', 'current',
    'currently', 'given', 'then', 'also', 'with', 'when', 'from',
    'greater', 'less', 'than', 'more', 'before', 'after', 'apply',
    'applied', 'applies', 'minimize', 'maximum', 'minimum', 'otherwise',
    'therefore', 'using', 'used', 'calculate', 'computed', 'compute',
    'find', 'next', 'now', 'have', 'has', 'had', 'that', 'this', 'were',
    'was', 'are', 'into', 'onto'))


def filter_aliases(slot, aliases, rows):
    """Drop aliases claimed by ANOTHER slot's name (cross-slot pollution:
    the divisor slot's clause mentions 'multiplier', the sequence_start
    clause mentions 'sequence_end').  An alias survives when it is part of
    THIS slot's own name, or no other slot claims it."""
    own_parts = set(re.split(r'[_ ]', slot.lower()))
    other_parts = set()
    for r in rows:
        s2 = r.get('slot')
        if s2 and s2 != slot:
            other_parts.update(re.split(r'[_ ]', s2.lower()))
    return {a for a in aliases if a in own_parts or a not in other_parts}


def _implicit_initial_rows(rows, plans, prompts):
    """T1 implicit-initial versions: from-A patterns give a known T1 value;
    other first-set slots of a task parameter get an unknown-value T1 row
    marked implicit_initial (source=T1 by default semantics)."""
    implicit = []
    first_set = {}
    for r in rows:
        if r['first_turn'] > 1:
            slot = r['slot']
            if slot not in first_set or r['first_turn'] < first_set[slot][0]:
                first_set[slot] = (r['first_turn'], r)
    for slot, (ft, r) in first_set.items():
        clause = r.get('introduce_clause') or ''
        m = re.search(r'\bfrom\s+([^,.]{1,60}?)\s+to\b', clause, re.I)
        known = None
        if m:
            vals = extract_values(m.group(1))
            if vals:
                known = vals[0]['value']
        if known is not None:
            implicit.append({'slot': slot, 'value': known, 'source': 1,
                             'kind': 'implicit_initial_known',
                             'evidence': clause[:120]})
        elif ft == 2:
            implicit.append({'slot': slot, 'value': None, 'source': 1,
                             'kind': 'implicit_initial_unknown',
                             'evidence': clause[:120]})
    return implicit


def _implicit_as_row(r):
    """Implicit-initial record in version-row shape (source = T1 = 1)."""
    return {'slot': r['slot'], 'value': r['value'], 'first_turn': 1,
            'active_turns': [], 'param_keys': [],
            'introduce_clause': r.get('evidence'),
            'events': ['implicit_initial'], 'implicit': True}


def match_source(slot: str, value, rows):
    """Match (slot, value) against version rows -> (source, ambiguous?)."""
    matches = [r for r in rows if r['slot'] == slot and r['value'] == value]
    if not matches:
        # try value-equality on canonical scalars
        for r in rows:
            if r['slot'] != slot:
                continue
            if _values_equal(r['value'], value):
                matches.append(r)
    if not matches:
        return None, False
    srcs = sorted({m['first_turn'] for m in matches})
    if len(srcs) > 1:
        return None, True  # source ambiguity preserved, never resolved
    return srcs[0], False


def _values_equal(a, b):
    if a == b:
        return True
    if isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0] == 'num':
        try:
            fa = Fraction(str(a[1])) if not isinstance(a[1], int) else Fraction(a[1])
            fb = Fraction(str(b[1])) if not isinstance(b[1], int) else Fraction(b[1])
            return fa == fb
        except (ValueError, ZeroDivisionError):
            return False
    return False


def _num_str(cand):
    """Canonical surface string of a ('num', x) candidate."""
    f = cand[1]
    if isinstance(f, Fraction):
        if f.denominator == 1:
            return str(f.numerator)
        return f'{f.numerator}/{f.denominator}'
    return str(f)


def _skip_exponent(window, m):
    """True when the token at m sits in exponent/subscript position: the
    non-space characters before it end with '^' or '_' (optionally with a
    '{' between, as in x^{2})."""
    tail = window[:m.start()].rstrip()
    if tail.endswith(('^', '_')):
        return True
    if tail.endswith('{') and tail[:-1].rstrip().endswith(('^', '_')):
        return True
    return False


def _candidate_rejected(ln_low, start, end):
    """Reject a numeric candidate that is an expression fragment rather
    than a stated value:
      - directly followed by a letter (coefficient '3z');
      - followed (after spaces) by an arithmetic operator, a closing
        paren, or a LaTeX command ('2 \\times 3', '2 - 3', eq-ref '(7)');
      - preceded by '(' (function argument 'P(1)'), by '[' (interval
        endpoint '[0, 4]'), by '/' or a \\frac second brace group
        (denominator '{\\pi}/{4}')."""
    nxt = ln_low[end] if end < len(ln_low) else ''
    if nxt and nxt.isalpha():
        return True
    after = ln_low[end:end + 12].lstrip()
    if after[:1] in ('+', '*', '/', '^', '×', '÷', ')', '(', '}'):
        return True
    if after.startswith('\\'):
        return True
    if after.startswith('-') and after[1:2].isdigit():
        return True
    before = ln_low[:start].rstrip()
    if before.endswith(('(', '[', '/', '+', '-')):
        # a SIGN after an equation marker ('= +10', ': -4') is part of the
        # value, not an operand position
        head = before[:-1].rstrip() if before[-1] in '+-' else ''
        if head and head[-1] in ('=', ':', '('):
            pass
        else:
            # an operand position ('multiplier + 5', 'cost - 500') - a
            # number here is an addend/subtrahend, never the value
            return True
    if before.endswith('{') and re.search(
            r'(?:\\frac(?:\{[^{}]*\})?|\\(?:sqrt|log|ln|exp)|/)\{$',
            before):
        # a fraction component, radicand, or log argument - never a
        # stated parameter value
        return True
    return False


def _first_number_after_alias(ln_low, alias_re):
    """The first numeric token after any alias occurrence (within 24 chars)
    as a canonical ('num', x), or None.  This is the local binding test:
    'multiplier 2: 24 * 2 = 48' binds 2; '3 * 2 = 6, using multiplier 3'
    binds 3 - not 2."""
    if alias_re is None:
        return None
    for am in alias_re.finditer(ln_low):
        window = ln_low[am.end():am.end() + 24]
        # a number truncated by the window edge ('10' read as '1') must be
        # completed before matching
        if window and window[-1].isdigit() \
                and am.end() + 24 < len(ln_low) \
                and ln_low[am.end() + 24].isdigit():
            window = ln_low[am.end():am.end() + 28]
        for nm in _NUM_TOKEN.finditer(window):
            if _skip_exponent(window, nm):
                continue  # an exponent/subscript is not a stated value
            if _candidate_rejected(ln_low, am.end() + nm.start(),
                                   am.end() + nm.end()):
                # an expression fragment ('radius} = 2 \\times 3') cannot
                # be read as the stated value either - adjacency fails
                return None
            try:
                fv = Fraction(nm.group(0))
            except (ValueError, ZeroDivisionError):
                continue
            return ('num', fv.numerator if fv.denominator == 1 else fv)
    return None


def _first_number_after_symbols(ln, norm_s, idx, symbols):
    """Symbol-binding channel: parameter keys are normalized math symbols
    ('$P(0)$' -> 'p0', '$a_1$' -> 'a1').  Find a symbol occurrence in the
    normalized line (raw token boundary checked), then read the first
    number AFTER the symbol's raw end: '$ P(0) = 7 $' binds 7.  The symbol
    is matched where the RAW character before it is not alnum, so 'a1'
    cannot bind inside 'xa13'."""
    if not symbols:
        return None
    for sym in sorted(symbols, key=len, reverse=True):
        start = 0
        while True:
            p = norm_s.find(sym, start)
            if p < 0:
                break
            rs = idx[p]
            raw_end = idx[p + len(sym) - 1] + 1
            if rs == 0 or not ln[rs - 1].isalnum():
                window = ln[raw_end:raw_end + 24]
                for nm in _NUM_TOKEN.finditer(window):
                    if _skip_exponent(window, nm):
                        continue
                    try:
                        fv = Fraction(nm.group(0))
                    except (ValueError, ZeroDivisionError):
                        continue
                    return ('num', fv.numerator if fv.denominator == 1
                            else fv)
            start = p + 1
    return None


def _number_before_alias(ln_low, alias_re, v):
    """Reverse adjacency: '3 is the multiplier' / '= 3, the multiplier'.
    Requires a copula ('is|was|as|=|:') between the number and the alias
    (articles allowed in between) so 'the 3rd multiplier' cannot bind 3."""
    if alias_re is None:
        return False
    for am in alias_re.finditer(ln_low):
        window = ln_low[max(0, am.start() - 14):am.start()]
        m = re.search(
            r'(-?\d+(?:/\d+)?(?:\.\d+)?)\s*(?:is|was|as|=|:)'
            r'\s*(?:the\s+|a\s+|an\s+|its\s+|this\s+|current\s+|new\s+)?'
            r'$', window)
        if m:
            try:
                fv = Fraction(m.group(1))
            except (ValueError, ZeroDivisionError):
                continue
            cand = ('num', fv.numerator if fv.denominator == 1 else fv)
            if _values_equal(cand, v):
                return True
    return False


def _match_ready(ln_low):
    """Numeric-matching normalization: unicode minus -> '-', and commas
    between digits removed ('1,000' -> '1000').  Only for the 'low'
    (raw-lowercase) matching target; latex matching uses its own path."""
    if '\u2212' in ln_low or '\u2013' in ln_low:
        ln_low = ln_low.replace('\u2212', '-').replace('\u2013', '-')
    if re.search(r'(?<=\d),(?=\d)', ln_low):
        ln_low = re.sub(r'(?<=\d),(?=\d)', '', ln_low)
    return ln_low


# ---- equivalent-expression solving -------------------------------------
# A value absent from the response may still be IN EFFECT: the model can
# inline it into an equation ('b + 3 = 5' with b = 2).  A single linear
# equation over the slot reference yields the implied value; equality with
# the current version is equivalent-expression adoption evidence, a
# different implied value is derived-adoption evidence.

_SOLV_WORDS = frozenset((
    'the', 'a', 'an', 'its', 'this', 'these', 'those', 'current', 'new',
    'value', 'is', 'was', 'are', 'were', 'of', 'then', 'now',
    # algebraic lead-ins that do not change the equation's meaning
    'so', 'thus', 'hence', 'and', 'we', 'our', 'get', 'gets', 'gives',
    'since', 'as', 'because', 'it', 'that', 'use', 'using', 'used',
    'have', 'has', 'had', 'know', 'given', 'here', 'to', 'for', 'from',
    'by', 'with', 'into', 'will', 'can', 'also'))
# NOTE: quantity modifiers ('half', 'twice', 'double', 'multiply') are
# deliberately NOT whitelisted - they change the algebra and must reject.


def _side_const(seg):
    """Constant side of an equation: one number or a two-term arithmetic
    expression of numbers (trailing prose allowed after a boundary).
    Returns a Fraction or None."""
    seg = seg.replace('$', ' ').strip()
    if 'xcmd' in seg:
        return None  # risky latex (\frac/\sqrt/\pm) - semantics unsafe
    m = re.match(r'^(-?\d+(?:\.\d+)?)(?:\s*([+\-*/×÷])\s*(\d+(?:\.\d+)?))?'
                 r'(?:[.,;:)\s]|$)', seg)
    if not m:
        return None
    rest = seg[m.end():]
    if rest[:1].isdigit():
        return None  # juxtaposed numbers (flattened '\times') - unsafe
    a = Fraction(m.group(1))
    if m.group(2):
        b = Fraction(m.group(3))
        op = m.group(2)
        if op == '+':
            return a + b
        if op == '-':
            return a - b
        if op in ('*', '×'):
            return a * b
        if b == 0:
            return None
        return a / b
    return a


def _clean_ref_side(seg):
    """Strip '$' and whitelisted filler words; None when non-whitelisted
    words remain (the reference must sit in a clean algebraic position)."""
    toks = seg.replace('$', ' ').split()
    out = []
    for w in toks:
        if w.strip('.,;:') in _SOLV_WORDS:
            continue
        out.append(w)
    return ' '.join(out) if True else ''


def _ref_params(pre, post, allow_implicit_coeff):
    """Interpret the text around the slot reference inside its equation
    side.  Returns (coeff, const, recip) with
    side == coeff * value + const, or side == recip / value when recip is
    set; None when the surroundings are not a clean linear form.
    A bare number directly before the reference is a coefficient only for
    SYMBOL references ('2b = 10'); for word aliases that position is a
    unit context ('24 edges', '1500 lire') and is rejected."""
    pre = _clean_ref_side(pre)
    post = _clean_ref_side(post)
    if pre is None or post is None:
        return None
    coeff, const, recip = Fraction(1), Fraction(0), None
    if pre:
        # anchor the algebraic form at the END of pre; anything farther
        # left is prose lead-in ('we use', 'so') and does not block
        m = re.search(r'(-?\d+(?:\.\d+)?)\s*(?:([+\-*/×÷])\s*)?$', pre)
        if not m:
            return None
        c = Fraction(m.group(1))
        op = m.group(2)
        if op is None:
            if not allow_implicit_coeff:
                return None  # '24 edges' - a unit, not a coefficient
            coeff = c
        elif op in ('*', '×'):
            coeff = c
        elif op in ('/', '÷'):
            recip = c
        elif op == '+':
            const = c
        else:  # '-'
            coeff, const = Fraction(-1), c
    if post:
        if recip is not None:
            return None
        m = re.match(r'^([+\-*/×÷])\s*(-?\d+(?:\.\d+)?)$', post)
        if not m:
            return None
        op, c = m.group(1), Fraction(m.group(2))
        if op == '+':
            const += c
        elif op == '-':
            const -= c
        elif op in ('*', '×'):
            coeff = coeff * c
        else:
            if c == 0:
                return None
            coeff = coeff / c
    return (coeff, const, recip)


_LATEX_SAFE = re.compile(
    r'\\(?:left|right|times|cdot|div|text|mathrm|mathbf|mathit|mathcal|'
    r'operatorname|displaystyle|quad|qquad|[,;:!])|\\[\[\]()]')


def _work_line(ln, symbols):
    r"""Solver work line: lowercase raw line with (a) param symbols replaced
    by their keys at their raw positions ('$P(0)$' -> ' p0 ', swallowing
    the closing delimiters the key normalization leaves behind), (b) SAFE
    latex commands flattened to separators ('\times' removed so
    '2 \times b' reads as coefficient 2), (c) braces removed, (d) every
    OTHER latex command replaced by the marker 'xcmd' - any line
    containing 'xcmd' (\frac, \sqrt, \pm, ...) is skipped by the solver,
    because flattening would change the equation's semantics."""
    low = ln.lower()
    if symbols:
        norm_s, idx = _norm_index(ln)
        spans = []
        for sym in sorted(symbols, key=len, reverse=True):
            start = 0
            while True:
                p = norm_s.find(sym, start)
                if p < 0:
                    break
                rs = idx[p]
                re_ = idx[p + len(sym) - 1] + 1
                while re_ < len(ln) and ln[re_] in ')]}':
                    re_ += 1  # swallow closers left by '$P(0)$' -> 'p0'
                nxt = ln[re_] if re_ < len(ln) else ''
                if (rs == 0 or not ln[rs - 1].isalnum()) \
                        and not nxt.isalnum():
                    spans.append((rs, re_, sym))
                start = p + 1
        spans.sort()
        kept, last = [], -1
        for rs, re_, sym in spans:
            if rs >= last:
                kept.append((rs, re_, sym))
                last = re_
        for rs, re_, sym in reversed(kept):
            low = low[:rs] + ' ' + sym + ' ' + low[re_:]
    low = _LATEX_SAFE.sub(' ', low)
    low = low.replace('\\', ' xcmd ').replace('{', ' ').replace('}', ' ')
    return _match_ready(low)


def _solve_equations(lines, line_eligible, alias_re, symbols):
    """Equation-solving channel: scan eligible lines for one with exactly
    one '=' and exactly one reference (word alias or param symbol) of this
    slot; interpret it as a linear equation over the reference and return
    (implied Fraction, line) for the first solvable one, else None.
    Reads values the model left implicit - equivalent expression or
    derivation evidence per the measurement spec."""
    sym_re = None
    if symbols:
        sym_re = re.compile(
            r'(?<![a-z0-9_])(' + '|'.join(re.escape(s) for s in
            sorted(symbols, key=len, reverse=True)) + r')(?![a-z0-9_])')
    for ln in lines:
        if not line_eligible(ln) or not CALC_OP.search(ln):
            continue
        work = _work_line(ln, symbols)
        if 'xcmd' in work:
            continue
        if work.count('=') != 1:
            continue
        left, right = work.split('=')
        hit = None
        for rx, implicit_ok in ((alias_re, False), (sym_re, True)):
            if rx is None:
                continue
            lms = list(rx.finditer(left))
            rms = list(rx.finditer(right))
            if len(lms) + len(rms) == 1:
                hit = ((lms[0] if lms else rms[0]), 'L' if lms else 'R',
                       implicit_ok)
                break
        if hit is None:
            continue
        m, side, implicit_ok = hit
        if side == 'L':
            pre, post, const_seg = left[:m.start()], left[m.end():], right
        else:
            pre, post, const_seg = right[:m.start()], right[m.end():], left
        params = _ref_params(pre, post, implicit_ok)
        if params is None:
            continue
        side_val = _side_const(const_seg)
        if side_val is None:
            continue
        coeff, const, recip = params
        try:
            if recip is not None:
                if side_val == 0:
                    continue
                implied = recip / side_val
            else:
                if coeff == 0:
                    continue
                implied = (side_val - const) / coeff
        except ZeroDivisionError:
            continue
        return (implied, ln)
    return None


def detect_applied(raw: str, finish_reason: str, state: dict, valid: set,
                   rows, plans, turn=None):
    """Per-slot applied/declared/unmatched/unknown detection for one turn.
    `turn` enables the anachronism filter: version rows introduced AFTER
    this turn cannot serve as stale matches."""
    out = {'slots': {}, 'status': 'ok', 'reason': None}
    if finish_reason not in ('stop', 'client_final_stop'):
        out['status'] = 'incomplete'
        out['reason'] = f'finish_reason={finish_reason}'
    if raw.count('<think>') != raw.count('</think>'):
        out['status'] = 'incomplete'
        out['reason'] = 'unclosed_think'
    text = visible_text(raw)
    # strip LaTeX equation metadata so '\tag{7}' cannot leak the number 7
    text = re.sub(r'\\(?:tag|label)\{[^}]*\}', ' ', text)
    lines = re.split(r'[\n;]|(?<=\.)\s{2,}', text)

    def line_eligible(ln):
        """A line that may carry parameter-value evidence at all."""
        if BOXED_LINE.search(ln) or HEADING.search(ln):
            return False
        if REMOVAL.search(ln) or HIST_MARK.search(ln) or REVERT_ST.search(ln):
            return False
        return True

    for k in sorted(valid):
        v = state.get(k)
        rec = {'slot': k, 'value': str(v), 'status': 'unknown',
               'source': None, 'ambiguous': False, 'evidence': None}
        if not isinstance(v, tuple) or not v:
            out['slots'][k] = rec
            continue
        forms = _value_forms(v)
        matchers = _form_matchers(v, forms)
        row = None
        for r in rows:
            if r['slot'] == k and not r.get('implicit'):
                row = r
                break
        aliases = slot_aliases(k, row, {}) if row else set()
        aliases = {a for a in aliases if len(a) > 3}
        aliases = filter_aliases(k, aliases, rows)
        alias_re = re.compile(
            r'(?<![a-z0-9_])(' + '|'.join(re.escape(a) for a in sorted(
                aliases, key=len, reverse=True)) + r')(?![a-z0-9_])'
        ) if aliases else None
        # symbolic parameter references ('$P(0)$' -> 'p0', '$b$' -> 'b'),
        # from ALL version rows of this slot; single-letter symbols are
        # safe because the raw left-boundary check rejects word-internal
        # and coefficient-adjacent matches ('2x', 'absorbs')
        symbols = set()
        monomials = []
        for r in rows:
            if r['slot'] == k:
                for pk in (r.get('param_keys') or []):
                    if pk and not pk.startswith('v='):
                        symbols.add(pk)
                        if pk.isalpha():
                            monomials.append(pk)
        # coefficient-semantics slots: the value legitimately sits in
        # coefficient position of its own monomial ('6xz' for a slot
        # tracking the coefficient of xz)
        coeff_slot = 'coefficient' in k.lower() and bool(monomials)
        _coeff_res = []
        if coeff_slot:
            for mmk in sorted(monomials, key=len, reverse=True):
                _coeff_res.append(re.compile(
                    r'(?<![0-9.])(-?\d+(?:\.\d+)?)\s*\*?\s*'
                    + re.escape(mmk) + r'(?![a-zA-Z])'))

        def coeff_bind(ln_low):
            if not coeff_slot:
                return False
            for crx in _coeff_res:
                m2 = crx.search(ln_low)
                if m2:
                    try:
                        fv = Fraction(m2.group(1))
                    except (ValueError, ZeroDivisionError):
                        continue
                    if _values_equal(('num', fv), v):
                        return True
            return False

        def alias_hit(ln_low):
            if alias_re is not None and alias_re.search(ln_low):
                return True
            # stem match: a 4+ char shared prefix with any alias word
            for w in re.findall(r'[a-z_]{4,}', ln_low):
                for a in aliases:
                    if len(a) >= 4 and a[:4] == w[:4]:
                        return True
            return False

        # distinctive values may serve as setup evidence without an alias
        distinctive = (
            (v[0] == 'latex' and any(len(f) >= 4 for f in forms)) or
            (v[0] == 'num' and isinstance(v[1], int) and abs(v[1]) >= 100))

        def num_bound(ln, ln_low_m, norm_s, idx):
            """Local binding checks for a numeric value: the value is the
            FIRST number after a slot reference (word alias, or symbolic
            reference like $P(0)$), it directly precedes the alias across
            a copula ('3 is the multiplier'), or - for coefficient slots -
            it sits in coefficient position of the slot's own monomial."""
            first = _first_number_after_alias(ln_low_m, alias_re)
            if first is not None and _values_equal(first, v):
                return True
            first = _first_number_after_symbols(ln, norm_s, idx, symbols)
            if first is not None and _values_equal(first, v):
                return True
            if coeff_bind(ln_low_m):
                return True
            return _number_before_alias(ln_low_m, alias_re, v)

        def calc_binds(ln, ln_low, norm_s, idx):
            """Parameter-operand binding inside a computation line."""
            if not CALC_OP.search(ln):
                return False
            if v[0] == 'num':
                return num_bound(ln, _match_ready(ln.lower()), norm_s, idx)
            if not _value_hit(matchers, ln_low, norm_s, idx):
                return False
            if v[0] == 'latex':
                return distinctive or alias_hit(ln_low)
            return alias_hit(ln_low)  # str / list values

        # ---- setup lines: eligible + value + local binding
        # num values: the value must be locally bound to a slot reference
        # (word alias, math symbol, or reverse copula), or distinctive on
        # its own; latex/str values: alias co-occurrence or
        # distinctiveness.
        setup = []
        for i, ln in enumerate(lines):
            if not line_eligible(ln):
                continue
            ln_low_m = _match_ready(ln.lower())
            norm_s, idx = _norm_index(ln)
            if not _value_hit(matchers, ln_low_m, norm_s, idx) \
                    and not coeff_bind(ln_low_m):
                continue
            if v[0] == 'num':
                if num_bound(ln, ln_low_m, norm_s, idx) or distinctive:
                    setup.append((i, ln, ln_low_m, norm_s, idx))
            elif distinctive or alias_hit(ln_low_m):
                setup.append((i, ln, ln_low_m, norm_s, idx))

        applied = False
        evidence = None
        for i, ln, ln_low, norm_s, idx in setup:
            if calc_binds(ln, ln_low, norm_s, idx):
                applied, evidence = True, ln[:150]
                break
        if not applied and v[0] == 'num':
            # multi-line application binding: an eligible line that
            # references the parameter either with NO number after it
            # ('now, we apply the multiplier:') or with THIS value as its
            # locally-bound number (word alias, math symbol, or reverse
            # copula) — the anchor — followed within 3 lines by a
            # computation line that contains the value as an operand.  An
            # anchor whose adjacent value differs (e.g. 'Now multiplier = 3'
            # when the GT value is 2) can never anchor that other value.
            anchors = []
            for j, ln in enumerate(lines):
                if not line_eligible(ln):
                    continue
                ln_low = _match_ready(ln.lower())
                norm_s, idx = _norm_index(ln)
                refs = []       # numbers locally attached to the reference
                pure = True     # reference with no number attached at all
                has_ref = False
                if alias_re is not None:
                    am0 = alias_re.search(ln_low)
                    if am0 is not None:
                        has_ref = True
                        fa = _first_number_after_alias(ln_low, alias_re)
                        w = ln_low[max(0, am0.start() - 14):am0.start()]
                        mrev = re.search(
                            r'(-?\d+(?:/\d+)?(?:\.\d+)?)'
                            r'\s*(?:is|was|as|=|:)'
                            r'\s*(?:the\s+|a\s+|an\s+|its\s+|this\s+'
                            r'|current\s+|new\s+)?$', w)
                        if mrev:
                            try:
                                fv = Fraction(mrev.group(1))
                                refs.append(('num', fv.numerator
                                             if fv.denominator == 1 else fv))
                                pure = False
                            except (ValueError, ZeroDivisionError):
                                pass
                        elif fa is not None:
                            refs.append(fa)
                            pure = False
                        elif re.search(r'\d', w):
                            # a number glued before the alias without a
                            # copula ('the 3rd multiplier') is NOT a pure
                            # reference
                            pure = False
                sym_first = _first_number_after_symbols(ln, norm_s, idx,
                                                        symbols)
                if sym_first is not None:
                    has_ref = True
                    refs.append(sym_first)
                    pure = False
                if not has_ref:
                    continue
                if any(_values_equal(f, v) for f in refs) or \
                        (not refs and pure):
                    anchors.append(j)
            for ia in anchors:
                # walk forward over COSMETIC lines ('$$', blanks, rules) —
                # display-math delimiters must not consume the window —
                # and accept a computation line among the next 3 CONTENT
                # lines
                j = ia
                content = 0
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
                    norm_s, idx = _norm_index(ln)
                    if _value_hit(matchers, _match_ready(ln.lower()),
                                  norm_s, idx):
                        applied, evidence = True, ln[:150]
                        break
                if applied:
                    break
            if not applied:
                # R1: cross-slot-unique operand.  A computation line carries
                # the current value as an operand BEFORE the line's last
                # '=', the value belongs to no OTHER active slot, and no
                # other active slot's alias sits on the line.  Guards:
                # exponent-position numbers are skipped; a line whose own
                # slot reference carries a DIFFERENT number can never bind;
                # window reference lines must be eligible, and a window
                # reference with a different attached value blocks R1 for
                # this slot (anchor-with-different-value precedent).
                other_vals = set()
                for k2 in valid:
                    if k2 == k:
                        continue
                    v2 = state.get(k2)
                    if isinstance(v2, tuple) and v2 and v2[0] == 'num':
                        other_vals.add(str(v2[1]))
                if str(v[1]) not in other_vals:
                    name_parts = [w for w in re.split(r'[_ ]', k)
                                  if len(w) >= 4]
                    ref_lines = set()
                    blocked = False
                    for j, ln in enumerate(lines):
                        low = _match_ready(ln.lower())
                        ref = False
                        attached_diff = False
                        if alias_re is not None and alias_re.search(low):
                            ref = True
                            fa = _first_number_after_alias(low, alias_re)
                            if fa is not None and not _values_equal(fa, v):
                                # a strong signal: the reference's own
                                # attached number is a different value
                                attached_diff = True
                            else:
                                am0 = alias_re.search(low)
                                pre = low[max(0, am0.start() - 4):am0.start()]
                                if re.search(r'\d[a-z]{0,2}\s{0,1}$', pre):
                                    # glued ordinal ('the 3rd multiplier'):
                                    # the adjacent number is not the value
                                    attached_diff = True
                        else:
                            for pk in symbols:
                                if re.search(r'(?<![a-z0-9_])'
                                             + re.escape(pk)
                                             + r'(?![a-z0-9_])', low):
                                    ref = True
                                    sf = _first_number_after_symbols(
                                        ln, _norm_index(ln)[0],
                                        _norm_index(ln)[1], symbols)
                                    if sf is not None \
                                            and not _values_equal(sf, v):
                                        attached_diff = True
                                    break
                        if not ref:
                            for w in re.findall(r'[a-z_]{4,}', low):
                                if any(np_ in w for np_ in name_parts):
                                    ref = True
                                    break
                        if ref and not line_eligible(ln):
                            ref = False
                        if ref and attached_diff:
                            blocked = True
                        if ref:
                            ref_lines.add(j)
                    for i, ln in enumerate(lines):
                        if blocked or not line_eligible(ln) \
                                or not CALC_OP.search(ln):
                            continue
                        ln_low = _match_ready(ln.lower())
                        seg = ln_low.rsplit('=', 1)[0] if '=' in ln_low \
                            else ln_low
                        hit = False
                        seg_nums = re.findall(
                            r'(?<![\w.^])-?\d+(?:\.\d+)?', seg)
                        if len(seg_nums) >= 3:
                            continue  # enumeration/listing line
                        for nm in re.finditer(
                                r'(?<![\w.^])-?\d+(?:\.\d+)?'
                                r'(?![a-zA-Z_])', seg):
                            pre = seg[:nm.start()].rstrip()
                            if pre.endswith(('(', '[', '/')) or \
                                    (pre.endswith('{') and re.search(
                                        r'\\(?:frac|sqrt|log|ln|exp)'
                                        r'(?:\{[^{}]*\})?\{$', pre)):
                                # argument/endpoint/fraction-part position
                                continue
                            if pre.endswith('}') and \
                                    '\\frac' in pre[-40:]:
                                # nested-\frac denominator ('\sqrt{43}}{2')
                                continue
                            if re.search(r'turn\s*$', pre):
                                # turn references ('from **Turn 4**') are
                                # never parameter values
                                continue
                            nxt = seg[nm.end():nm.end() + 3].lstrip()
                            if nxt[:1] == ')':
                                continue
                            try:
                                fv = Fraction(nm.group(0))
                            except (ValueError, ZeroDivisionError):
                                continue
                            fv = fv.numerator if fv.denominator == 1 else fv
                            if _values_equal(('num', fv), v):
                                hit = True
                                break
                        if not hit:
                            continue
                        # the line's own slot reference with a different
                        # attached number disqualifies the line
                        if alias_re is not None and alias_re.search(ln_low):
                            fa = _first_number_after_alias(ln_low, alias_re)
                            if fa is not None and not _values_equal(fa, v):
                                continue
                            nb_ = _number_before_alias(ln_low, alias_re, v)
                            if nb_ is False:
                                am0 = alias_re.search(ln_low)
                                w_ = ln_low[max(0, am0.start() - 14):
                                            am0.start()]
                                if re.search(r'\d', w_):
                                    continue
                        clash = False
                        for k2 in valid:
                            if k2 == k:
                                continue
                            row2 = next((r for r in rows if r['slot'] == k2
                                         and not r.get('implicit')), None)
                            al2 = slot_aliases(k2, row2, {}) if row2 else set()
                            for a in al2:
                                if len(a) > 3 and re.search(
                                        r'(?<![a-z0-9_])' + re.escape(a)
                                        + r'(?![a-z0-9_])', ln_low):
                                    clash = True
                                    break
                            if clash:
                                break
                        if clash:
                            continue
                        near = any(abs(i - j) <= 12 for j in ref_lines)
                        if near or distinctive:
                            applied = True
                            evidence = '[r1] ' + ln[:144]
                            break
        if applied:
            src, amb = match_source(k, v, rows)
            rec.update(status='applied', source=src, ambiguous=amb,
                       evidence=evidence)
        elif setup:
            rec.update(status='declared', evidence=setup[0][1][:150])
        else:
            # no evidence for the GT current value: first try the
            # equivalent-expression channel (a linear equation over the
            # slot reference implying a value), then look for OTHER values
            # the model adopted for this slot (stale / unmatched)
            eq = None
            if v[0] == 'num':
                eq = _solve_equations(lines, line_eligible, alias_re,
                                      symbols)
            if eq is not None:
                implied, eqln = eq
                if _values_equal(('num', implied), v):
                    # the equation implies exactly the current version's
                    # value ('b + 3 = 5' with b = 2): equivalent-expression
                    # adoption, sourced at the current version
                    src, amb = match_source(k, v, rows)
                    rec.update(status='applied', source=src, ambiguous=amb,
                               evidence='[equiv] ' + eqln[:144],
                               equivalent=True)
                else:
                    other_vals = [r['value'] for r in rows
                                  if r['slot'] != k
                                  and isinstance(r['value'], tuple)
                                  and r['value'][0] == 'num']
                    if not any(_values_equal(('num', implied), ov)
                               for ov in other_vals):
                        # a derived value differing from the current
                        # version: adoption evidence without a historical
                        # match (never auto-labelled an error)
                        num_repr = (implied.numerator
                                    if implied.denominator == 1 else implied)
                        rec.update(status='applied_other',
                                   value=str(('num', num_repr)),
                                   source=None, ambiguous=False,
                                   evidence='[derived] ' + eqln[:144],
                                   derived=True)
            if rec['status'] == 'unknown':
                if alias_re is not None and row is not None:
                    cand = _other_adopted_value(lines, k, alias_re, rows, v,
                                            turn=turn)
                    if cand is not None:
                        cval, csrc, camb, cev = cand
                        rec.update(status='applied_other', value=str(cval),
                                   source=csrc, ambiguous=camb, evidence=cev)
        out['slots'][k] = rec
    return out


_TAIL_NUM = re.compile(
    r'^[^0-9\n]{0,16}?(?:=|:|\bis\b|\bwas\b|\bare\b|\bof\b|\bequals?\b|'
    r'\bbecomes?\b|\bto\b)[^0-9\n]{0,8}?(-?\d+(?:\.\d+)?(?:/\d+)?)')
_TAIL_BARE = re.compile(r'^[^0-9\n]{0,6}?(-?\d+(?:\.\d+)?(?:/\d+)?)')


def _other_adopted_value(lines, slot, alias_re, rows, gt_value, turn=None):
    """Find a value the model adopted for this slot that differs from the GT
    current value.  `turn` filters anachronisms: version rows introduced
    after this turn are not historical versions yet.

    Candidates require an EXPLICIT slot reference followed within a few
    characters by a number ('multiplier = 20', 'the old multiplier 2'),
    on an eligible line (no headings, boxed answers or removal statements).
    Two passes:
      pass 1 STALE - the candidate matches a historical version row of this
        slot AND has computation binding: a calc line where the candidate
        is the FIRST number after the slot reference.  A stale mention
        without computation evidence stays unknown, never 'applied_other'.
      pass 2 UNMATCHED - the candidate matches no version row (the model
        asserted a value the history never contained).
    Returns (value, source, ambiguous, evidence) or None.
    """
    slot_rows = [r for r in rows if r['slot'] == slot]
    if not slot_rows or alias_re is None:
        return None

    def gt_eq(cand):
        return (isinstance(gt_value, tuple) and gt_value
                and gt_value[0] == 'num' and _values_equal(cand, gt_value))

    def row_match(cand):
        # stale matching must be chronological: a version introduced after
        # this turn is not a historical version yet
        return [r for r in slot_rows
                if (turn is None or r.get('first_turn') is None
                    or r['first_turn'] <= turn)
                and isinstance(r['value'], tuple)
                and r['value'][0] == 'num'
                and _values_equal(r['value'], cand)]

    cands = []  # (typed_num, line) in document order
    for ln in lines:
        if BOXED_LINE.search(ln) or HEADING.search(ln) or REMOVAL.search(ln):
            continue
        if REVERT_ST.search(ln):
            continue  # revert targets are semantically ambiguous (356 T8
            # precedent); history-word lines stay eligible - the stale
            # pass still requires computation binding, so a mere
            # 'previously x = 2' mention cannot become applied_other
        ln_low = _match_ready(ln.lower())
        # coefficient-position candidates for coefficient slots ('6xz')
        if 'coefficient' in slot.lower():
            for r0 in slot_rows:
                for pk in (r0.get('param_keys') or []):
                    if not (pk and pk.isalpha()):
                        continue
                    for cm in re.finditer(
                            r'(?<![0-9.])(-?\d+(?:\.\d+)?)\s*\*?\s*'
                            + re.escape(pk) + r'(?![a-zA-Z])', ln_low):
                        try:
                            fv = Fraction(cm.group(1))
                        except (ValueError, ZeroDivisionError):
                            continue
                        cands.append((
                            ('num', fv.numerator if fv.denominator == 1
                             else fv), ln))
        for am in alias_re.finditer(ln_low):
            tok = None
            m = _TAIL_NUM.match(ln_low[am.end():])
            if m:
                tok = m.group(1)
            else:
                mb = _TAIL_BARE.match(ln_low[am.end():])
                if mb:
                    tok = mb.group(1)
            if tok:
                try:
                    fv = Fraction(tok)
                except (ValueError, ZeroDivisionError):
                    continue
                # locate the token to apply the fragment guards
                tm = m if m is not None else mb
                frag = False
                if tm is not None:
                    tail_slice = ln_low[am.end():]
                    if _skip_exponent(tail_slice, tm):
                        frag = True  # 'x^6' - the 6 is an exponent
                    else:
                        frag = _candidate_rejected(ln_low,
                                                   am.end() + tm.start(1),
                                                   am.end() + tm.end(1))
                    # line-leading enumeration numbers ('1. **First move**')
                    abs_start = am.end() + tm.start(1)
                    line_lead = len(ln_low) - len(ln_low.lstrip())
                    if abs_start == line_lead and ln_low[
                            am.end() + tm.end(1):
                            am.end() + tm.end(1) + 1] in ('.', ')'):
                        frag = True
                if not frag:
                    cands.append((('num', fv.numerator if fv.denominator == 1
                                   else fv), ln))
            break  # first alias occurrence per line is enough

    if not cands:
        return None

    # pass 1: stale adoption requires computation binding
    for cand, ln in cands:
        if gt_eq(cand) or not row_match(cand):
            continue
        bound = False
        for l2 in lines:
            if BOXED_LINE.search(l2) or not CALC_OP.search(l2) \
                    or REMOVAL.search(l2):
                continue
            first = _first_number_after_alias(_match_ready(l2.lower()),
                                              alias_re)
            if first is not None and _values_equal(first, cand):
                bound = True
                break
        if bound:
            srcs = sorted({r['first_turn'] for r in row_match(cand)})
            return (cand, srcs[0] if len(srcs) == 1 else None,
                    len(srcs) > 1, ln[:150])
    # pass 2: unmatched assertion (value no version row ever contained);
    # before reporting, demote to unknown when the candidate value matches
    # a version row of a DIFFERENT slot of this sequence - that is an
    # attribution risk, not evidence this slot adopted the value
    other_rows = [r for r in rows if r['slot'] != slot
                  and isinstance(r['value'], tuple)
                  and r['value'][0] == 'num']
    for cand, ln in cands:
        if gt_eq(cand) or row_match(cand):
            continue
        if any(_values_equal(r['value'], cand) for r in other_rows):
            return None
        return (cand, None, False, ln[:150])
    return None


def build_math_sources(log: dict, math_seqs=None):
    """Full math extraction: per (seq, turn) slot-level source records."""
    if math_seqs is None:
        math_seqs = [s for s in seq_ids(log)
                     if log[(s, 1)]['domain'] == 'math']
    result = {}
    for s in math_seqs:
        prompts = {t: log[(s, t)]['prompt'] for t in TURNS}
        rp = replay_sequence(prompts)
        rows = build_rows(rp, prompts)
        implicit = _implicit_initial_rows(rows, rp['plans'], prompts)
        # merge known implicit-initial rows into the matching set so that
        # reverts to pre-history values keep their T1 source
        match_rows = rows + [_implicit_as_row(r) for r in implicit
                             if r['value'] is not None]
        per_turn = {}
        for t in TURNS:
            snap = rp['snapshots'][t]
            state, valid = snap['state'], snap['valid']
            valid = {k for k in valid
                     if not (isinstance(state.get(k), tuple)
                             and state[k] and state[k][0] == 'removed')}
            det = detect_applied(log[(s, t)]['raw_response'],
                                 log[(s, t)].get('finish_reason'),
                                 state, valid, match_rows, rp['plans'],
                                 turn=t)
            # GT source per valid slot: match current (slot, value) to rows
            gt = {}
            for k in valid:
                v = state.get(k)
                src, amb = match_source(k, v, match_rows)
                gt[k] = {'value': str(v), 'source': src, 'ambiguous': amb}
            per_turn[t] = {'K': len(valid), 'slots': sorted(valid),
                           'gt': gt, 'resp': det,
                           'finish_reason': log[(s, t)].get('finish_reason'),
                           'is_correct': log[(s, t)]['is_correct']}
        result[s] = {'rows': rows, 'implicit': implicit,
                     'turns': per_turn, 'gaps': rp['gaps']}
    return result


if __name__ == '__main__':
    log = load_fh_log()
    res = build_math_sources(log)
    import collections
    st = collections.Counter()
    srcs = collections.Counter()
    for s, d in res.items():
        for t, info in d['turns'].items():
            for k, rec in info['resp']['slots'].items():
                st[rec['status']] += 1
                if rec['status'] in ('applied', 'applied_other'):
                    srcs[rec['source'] if rec['source'] is not None
                         else 'ambiguous/unmatched'] += 1
    print('slot statuses:', dict(st.most_common()))
    print('applied sources:', dict(srcs.most_common()))
