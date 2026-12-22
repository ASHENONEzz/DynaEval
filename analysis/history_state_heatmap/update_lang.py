#!/usr/bin/env python3
"""Finite update-instruction language for math/code GT replay (fail closed).

Parses the natural-language update clauses emitted by the dataset generator
into a small operation vocabulary: set / add / remove / revert_slot /
revert_state / swap / conditional / keep. LaTeX math environments are treated
as atomic value tokens so that expressions like $P(0)$ never leak fragment
digits. Conditionals are evaluated only on a whitelisted numeric predicate
grammar (greater/less, at least/at most, equal, odd/even, positive/negative);
anything else fails closed. Query clauses ('How many...', 'Output...') are
recognized as non-updates, not silently parsed as operations.
"""
from __future__ import annotations

import re
from fractions import Fraction

SLOT_RE = re.compile(r'`([a-z_][a-z_0-9]*)`')

QUERY_HEAD = re.compile(
    r'^(?:what|how|which|who|where|why|now evaluate|evaluate|output|give|return|compute|'
    r'find|list|show|simplify|please|sort|order|group by|calculate|determine|identify|'
    r'print|provide|state|tell)\b|^[A-Z][a-z]+ (?:the )?(?:updated|resulting|new)\b', re.I)
QUERY_TAIL = re.compile(
    r'(?:what is the (?:output|result|answer|value)|what (?:does|do)|how (?:many|much)|'
    r'true or false|give me the (?:sql|answer)|return (?:the|true)|output the|'
    r'what is|for the updated|for that|for the (?:revised|new|current|final))', re.I)

VERBS_SET = re.compile(
    r'\b(?:change|modify|set|update|overwrite|switch|correct|make|assign|use|'
    r'rename|redefine|raise|lower|increase|decrease|shift|cap|fix|adjust|alter)\b', re.I)
VERBS_REPLACE = re.compile(r'\breplace\b', re.I)
VERBS_ADD = re.compile(
    r'\b(?:add|apply|introduce|include|require|append|insert|extend)\b', re.I)
VERBS_REMOVE = re.compile(
    r'\b(?:remove|delete|drop|eliminate|discard|cancel)\b', re.I)
VERBS_REVERT_SLOT = re.compile(
    r'\b(?:revert|restore|bring back|switch back|set back|change back|correct|reset|'
    r'use the version|go back to)\b', re.I)
REVERT_TURN_RE = re.compile(r'\bturn\s*(\d+)\b', re.I)
REVERT_STATE = re.compile(
    r'\b(?:go back|backtrack|revert|return|restore|roll(?:ing)? back)\b[^.?!]*\b'
    r'(?:the )?(?:state|everything|the version|the setup|the configuration|all(?: of)? '
    r'(?:the )?(?:previous|prior|earlier)|checkpoint|exactly as it was)\b', re.I)
SWAP_RE = re.compile(
    r'\b(?:swap|switch|exchange|reverse|flip)\b[^.?!]*\b(?:values?|places|the two|them|'
    r'point|roles|order|sides)\b', re.I)
COND_RE = re.compile(r'\bif\b|\botherwise\b|\bunless\b|\bwhenever\b', re.I)
KEEP_RE = re.compile(r'\b(?:keep|maintain|stay|retain|still|carry|preserve|unchanged)\b', re.I)

# ---- value tokens -----------------------------------------------------------
NUM = r'(?:[-+]?\d+(?:\.\d+)?(?:/\d+)?)'
LATEX_RE = re.compile(r'\$[^$]+\$')
STRING_RE = re.compile(r"'([^']*)'|\"([^\"]*)\"")
LIST_RE = re.compile(r'(\[[^\]]*\])')
NUM_RE = re.compile(r'(?<![\w$.])([-+]?\d+(?:\.\d+)?(?:/\d+)?)(?![\w$\]^(.]*?\^)', re.I)
POWER_RE = re.compile(r'(?<![\w$.])(\d+)\s*\^\s*\{?(\d+)\}?')
BOOL_RE = re.compile(r'\b(true|false)\b', re.I)


def extract_values(clause: str):
    """Typed value tokens with offsets; LaTeX environments are atomic."""
    out = []
    taken = []

    def overlap(a, b):
        return not (a[1] <= b[0] or b[1] <= a[0])

    for m in LATEX_RE.finditer(clause):
        inner = m.group(0)[1:-1].strip()
        if re.fullmatch(NUM, inner):
            v = ('num', _num_val(inner))
        elif re.fullmatch(r'-?\\[a-z]+|\\[a-z]+', inner):
            v = ('latex_sym', inner)
        else:
            v = ('latex', re.sub(r'\s+', '', inner))
        out.append({'value': v, 'start': m.start(), 'end': m.end()})
        taken.append((m.start(), m.end()))
    def free(span):
        return not any(overlap(span, t) for t in taken)
    for m in STRING_RE.finditer(clause):
        if not free((m.start(), m.end())):
            continue
        s = m.group(1) if m.group(1) is not None else m.group(2)
        out.append({'value': ('str', s), 'start': m.start(), 'end': m.end()})
        taken.append((m.start(), m.end()))
    for m in LIST_RE.finditer(clause):
        if not free((m.start(), m.end())):
            continue
        out.append({'value': ('list', re.sub(r'\s+', '', m.group(1))),
                    'start': m.start(), 'end': m.end()})
        taken.append((m.start(), m.end()))
    for m in POWER_RE.finditer(clause):
        if not free((m.start(), m.end())):
            continue
        out.append({'value': ('power', int(m.group(1)), int(m.group(2))),
                    'start': m.start(), 'end': m.end()})
        taken.append((m.start(), m.end()))
    for m in BOOL_RE.finditer(clause):
        if not free((m.start(), m.end())):
            continue
        out.append({'value': ('bool', m.group(1).lower() == 'true'),
                    'start': m.start(), 'end': m.end()})
        taken.append((m.start(), m.end()))
    for m in NUM_RE.finditer(clause):
        if not free((m.start(), m.end())):
            continue
        out.append({'value': ('num', _num_val(m.group(1))),
                    'start': m.start(), 'end': m.end()})
        taken.append((m.start(), m.end()))
    out.sort(key=lambda x: x['start'])
    # drop bare numbers that are clause references like 'Turn 2'
    out = [o for o in out if not (
        o['value'][0] == 'num' and
        re.search(r'\b(?:turn|step)\s*$', clause[:o['start']], re.I))]
    return out


def _num_val(tok: str):
    t = tok.strip()
    if '/' in t:
        try:
            f = Fraction(t)
            return int(f) if f.denominator == 1 else f
        except ZeroDivisionError:
            return t
    if '.' in t:
        return Fraction(t)
    return int(t)


# ---- slot mention extraction ------------------------------------------------
NP_STOP = {'the', 'a', 'an', 'of', 'to', 'for', 'from', 'is', 'be', 'its', 'this', 'that',
           'current', 'so', 'it', 'from', 'in', 'on', 'and', 'as', 'with', 'by',
           'was', 'are', 'back', 'again', 'instead', 'new', 'old', 'your', 'our'}


def norm_slot_phrase(text: str) -> str:
    t = text.lower()
    t = re.sub(r'\$[^$]*\$', lambda m: re.sub(r'[^a-z0-9]', '', m.group(0)) or 'x', t)
    t = re.sub(r'[^a-z0-9_ ]', ' ', t)
    words = [w for w in t.split() if w not in NP_STOP and len(w) > 1]
    return '_'.join(words[:5]) or 'slot'


def slot_key_for_clause(rec, state_keys=None) -> list:
    """Slot keys mentioned by an update clause (backticked names first)."""
    if rec.get('slots'):
        return list(dict.fromkeys(rec['slots']))
    text = rec['text']
    keys = []
    for m in re.finditer(
            r'\b(?:the|this|that|its|a|an)?\s*(?:current|new|old|original|previous|prior|'
            r'existing|given|target|updated|revised|same)?\s*'
            r'([a-z][a-z_-]{2,30}(?:\s+(?:of|for)\s+\$[^$]+\$)?)', text):
        k = norm_slot_phrase(m.group(1))
        if k and k not in ('slot',) and len(k) > 2:
            keys.append(k)
    return list(dict.fromkeys(keys))[:3]


_FROM_TO_PAT = re.compile(
    r'(?:change|set|modify|update|switch|correct|adjust)\s+(?:the\s+)?'
    r'(?P<slot>[a-z][a-z0-9_ -]{1,40}?)\s+from\s+[^,.]{1,60}?\s+to\s+(?P<val>.+)', re.I)
_SET_PAT = re.compile(
    r'(?:change|set|modify|update|overwrite|switch|correct|make|assign|redefine|'
    r'raise|lower|increase|decrease|adjust|fix|cap)\s+(?:the\s+|a\s+|an\s+)?'
    r'(?P<slot>`[^`]{1,40}`(?:\s+of\s+(?!\s*[-+]?\d)[^,;`]{0,40})?|[a-z][a-z0-9_ \-$\\{}^() -]{1,46}?)'
    r'\s*(?:\([^)]*\))?\s*(?:value|number|count|result)?\s*'
    r'(?:\bto\b|\bat\b|\bas\b|=|:)\s*(?P<val>.+)', re.I)
_REPLACE_SLOT_PAT = re.compile(
    r'replace\s+(?:the\s+)?(?P<slot>`?[a-z][a-z0-9_ -]{1,40}?`?)\s+with\s+(?P<val>.+)', re.I)
_REPLACE_OLD_PAT = re.compile(
    r'replace\s+(?:the\s+)?(?P<old>[^,]{2,60}?)\s+with\s+(?P<val>.+?)\s+(?:in|of|for|as)\s+'
    r'(?:the\s+)?(?P<slot>`?[a-z][a-z0-9_ -]{1,40}?(?:\([^)]*\))?`?)', re.I)
_ADD_PAT = re.compile(
    r'add\s+(?:a\s+|an\s+|the\s+)?(?:new\s+)?'
    r'(?P<slot>`[^`]{1,40}`(?:\s+of\s+(?!\s*[-+]?\d)[^,;`]{0,40})?|[a-z][a-z0-9_ -]{1,40}?)'
    r'\s*(?:of|:|=|to be|as|at|\bto\b)\s*(?P<val>.+)', re.I)
_ADD_VAL_PAT = re.compile(
    r'add\s+(?P<val>[^,.]{1,60}?)\s+to\s+(?:the\s+)?(?P<slot>`?[a-z][a-z0-9_ -]{1,40}?`?)', re.I)


def _clean_slot(s: str) -> str:
    s = s.strip().strip('`').replace('`', '').strip()
    if re.fullmatch(r'[a-z_][a-z_0-9]*', s):
        return s
    return norm_slot_phrase(s)


def _first_value(text: str):
    vals = extract_values(text)
    if not vals:
        return None
    v = vals[0]
    if v['value'][0] == 'num' and re.search(r'[a-df-hj-z]', text):
        norm = re.sub(r'\s+', '', text[:60])
        words = re.sub(r'[^a-z]', ' ', text[:80].lower()).split()
        stop = {'to', 'the', 'and', 'of', 'for', 'with', 'result', 'final', 'current',
                'instead', 'value', 'from', 'then', 'that', 'this', 'each', 'number',
                'be', 'is', 'are', 'was', 'set', 'equal', 'than', 'at', 'by'}
        if not (set(words) & stop) and re.search(r'\d[a-z]|[a-z]\d|[a-z][+\-*/^]', norm):
            return {'value': ('latex', norm), 'start': vals[0]['start'],
                    'end': vals[0]['start'] + len(norm)}
    if v['value'][0] == 'num':
        tail = text[v['end']:]
        if re.match(r'\s*(?:to|into|onto|from|at|in|on|of)\b', tail, re.I):
            return v
        words = [w for w in re.sub(r'[^A-Za-z0-9 ]', ' ', tail).split() if len(w) > 1]
        if len(words) >= 3:
            norm = re.sub(r'\s+', ' ', text[vals[0]['start']:][:70].strip().lower())
            return {'value': ('phrase', norm), 'start': vals[0]['start'],
                    'end': vals[0]['start'] + len(norm)}
    return v


def parse_values(clause: str):
    return extract_values(clause)


def parse_clause(clause: str, state_keys=None):
    c = clause.strip()
    rec = {'text': c, 'slots': SLOT_RE.findall(c), 'values': extract_values(c)}
    if REVERT_STATE.search(c):
        rec['op'] = 'revert_state'
        tm = REVERT_TURN_RE.search(c)
        rec['turn'] = int(tm.group(1)) if tm else None
        rec['extra_ops'] = _tail_ops(c)
        return rec
    if VERBS_REVERT_SLOT.search(c) and REVERT_TURN_RE.search(c):
        rec['op'] = 'revert_slot'
        rec['turn'] = int(REVERT_TURN_RE.search(c).group(1))
        rec['extra_ops'] = _tail_ops(c)
        return rec
    mrev = re.search(
        r'\b(?:revert|restore|reset|bring back|switch back|change back)\b'
        r'\s+(?:the\s+)?(?P<slot>[a-z][a-z0-9_ -]{1,40}?)\s+(?:back\s+)?to\s+'
        r'(?P<val>[^,;.]{1,80})', c, re.I)
    if mrev and not REVERT_TURN_RE.search(c):
        v = _first_value(mrev.group('val'))
        if v is not None:
            rec['op'] = 'set'
            rec['op_slot'] = _clean_slot(mrev.group('slot'))
            rec['op_value'] = v['value']
            return rec
    if SWAP_RE.search(c):
        rec['op'] = 'swap'
        return rec
    if COND_RE.search(c):
        rec['op'] = 'conditional'
        return rec
    if VERBS_REMOVE.search(c):
        rec['op'] = 'remove'
        rec['_keys'] = slot_key_for_clause(rec, state_keys)
        return rec
    mref = re.search(
        r'(?:set|change|make)\s+(?:the\s+)?`?(?P<slot>[a-z_0-9]+)`?'
        r'[^.]{0,60}?\bequal to the current\s+`?(?P<src>[a-z_0-9]+)`?', c, re.I)
    if mref:
        rec['op'] = 'reference'
        rec['op_slot'] = _clean_slot(mref.group('slot'))
        rec['ref_slot'] = _clean_slot(mref.group('src'))
        return rec
    multi = []
    for pat, tag in ((_SET_PAT, 'set'), (_ADD_PAT, 'add')):
        for m in pat.finditer(c):
            gd = m.groupdict()
            slot = gd.get('slot')
            val_text = gd.get('val')
            if not slot or not val_text:
                continue
            # restrict the value text to the segment before the next set-verb
            nxt = re.search(
                r'\b(?:and\s+(?:the\s+)?(?:change|set|modify|update|replace|'
                r'overwrite|switch|correct|adjust)\b|\.\s*$)', val_text, re.I)
            seg = val_text[:nxt.start()] if nxt else val_text
            v = _first_value(seg)
            if v is not None:
                multi.append({'slot': _clean_slot(slot), 'value': v['value'],
                              'op': tag, 'text': c})
    for pat in (_REPLACE_SLOT_PAT,):
        for m in pat.finditer(c):
            gd = m.groupdict()
            v = _first_value(gd.get('val') or '')
            if gd.get('slot') and v is not None:
                multi.append({'slot': _clean_slot(gd['slot']), 'value': v['value'],
                              'op': 'set', 'text': c})
    if len(multi) >= 1:
        rec['op'] = 'multi'
        rec['multi_ops'] = multi
        return rec
    for pat, tag in ((_REPLACE_OLD_PAT, 'set'), (_REPLACE_SLOT_PAT, 'set'),
                     (_FROM_TO_PAT, 'set'), (_ADD_VAL_PAT, 'add')):
        m = pat.search(c)
        if m:
            gd = m.groupdict()
            slot = gd.get('slot')
            val_text = gd.get('val') or gd.get('old')
            v = _first_value(val_text) if val_text else None
            if slot and v is not None:
                rec['op'] = tag
                rec['op_slot'] = _clean_slot(slot)
                rec['op_value'] = v['value']
                rec['op_span'] = (m.start(), m.end())
                return rec
    if VERBS_SET.search(c):
        keys = slot_key_for_clause(rec, state_keys)
        vals = rec['values']
        if len(keys) == 1 and len(vals) == 1:
            rec['op'] = 'set'
            rec['op_slot'] = keys[0]
            rec['op_value'] = vals[0]['value']
            return rec
        if not rec.get('slots') and len(keys) >= 1 and len(vals) == 1:
            rec['op'] = 'set'
            rec['op_slot'] = keys[0]
            rec['op_value'] = vals[0]['value']
            return rec
    if VERBS_ADD.search(c):
        keys = slot_key_for_clause(rec, state_keys)
        vals = rec['values']
        if len(keys) == 1 and len(vals) == 1:
            rec['op'] = 'add'
            rec['op_slot'] = keys[0]
            rec['op_value'] = vals[0]['value']
            return rec
    if KEEP_RE.search(c):
        rec['op'] = 'keep'
        return rec
    rec['op'] = 'unsupported'
    return rec


def split_clauses(prompt: str):
    # robust scan: accumulate text, break on sentence enders not inside
    # abbreviations (e.g./i.e.) or decimal numbers
    parts = []
    buf = ''
    start = 0
    i = 0
    n = len(prompt)
    enders = set('.?!')
    while i < n:
        ch = prompt[i]
        buf += ch
        if ch in enders:
            prev1 = prompt[i - 1] if i else ''
            nxt = prompt[i + 1] if i + 1 < n else ' '
            abbrev = re.search(r'(?:^|\s)(?:e|i|etc|vs|cf|approx|fig|no|Dr|Mr|Mrs|Ms|St)\.$', buf.strip())
            decimal = prev1.isdigit() and nxt.isdigit()
            if not abbrev and not decimal and nxt in (' ', '\n', '', '"', "'", ')'):
                text = buf.strip()
                if text:
                    parts.append({'text': text, 'start': start, 'end': i + 1})
                buf = ''
                start = i + 1
        i += 1
    if buf.strip():
        parts.append({'text': buf.strip(), 'start': start, 'end': n})
    out = []
    for p in parts:
        is_query = bool(QUERY_HEAD.match(p['text']) or
                        (QUERY_TAIL.search(p['text']) and not VERBS_SET.search(p['text'])))
        out.append({**p, 'is_query': is_query})
    return out



def _tail_ops(c: str):
    """Ops appended to a revert clause after 'but/and/then' (e.g. revert + modify)."""
    m = re.search(r'(?:,?\s*(?:\bbut\b|\band\b|\bthen\b)\s+)(.+)$', c, re.I)
    if not m:
        return []
    sub = parse_clause(m.group(1))
    ops = []
    if sub.get('op') in ('set', 'add') and sub.get('op_slot') and sub.get('op_value') is not None:
        ops.append({'slot': sub['op_slot'], 'value': sub['op_value'],
                    'op': sub['op'], 'text': sub['text']})
    elif sub.get('op') == 'multi' and sub.get('multi_ops'):
        ops = [{'slot': o['slot'], 'value': o['value'], 'op': o.get('op', 'set'),
                'text': sub['text']} for o in sub['multi_ops']]
    elif sub.get('op') == 'remove' and sub.get('_keys'):
        ops = [{'slot': k, 'value': ('removed', True), 'op': 'remove',
                'text': sub['text']} for k in sub['_keys']]
    return ops

def parse_prompt(prompt: str, state_keys=None):
    plan = {'clauses': [], 'unsupported': [], 'has_conditional': False}
    for cl in split_clauses(prompt):
        if cl['is_query']:
            plan['clauses'].append({'kind': 'query', 'text': cl['text'],
                                    'start': cl['start'], 'end': cl['end']})
            continue
        rec = parse_clause(cl['text'], state_keys)
        rec.update({'kind': 'update', 'start': cl['start'], 'end': cl['end']})
        plan['clauses'].append(rec)
        if rec['op'] == 'conditional':
            plan['has_conditional'] = True
        if rec['op'] == 'unsupported':
            plan['unsupported'].append(rec['text'])
    return plan
