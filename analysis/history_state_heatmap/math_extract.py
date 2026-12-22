#!/usr/bin/env python3
"""Math-domain response-side extraction (declared evidence layer).

General math tasks do not admit forward-verified applied states, so the
primary evidence here is *declared*: parameter values the response explicitly
states. Mentions inside historical context (previously/removed/old) are kept
with role='historical' and never merged into declared. Bare final answers are
never used to reconstruct parameters. Scores are not read.
"""
from __future__ import annotations

import re

from update_lang import extract_values

THINK = re.compile(r'<think>.*?</think>', re.S)
HIST_CTXT = re.compile(
    r'\b(previously|formerly|used to|old value|the old|was|were|remove[d]?|'
    r'revert(ed)?|no longer|instead of|earlier|originally)\b', re.I)
ASSIGN = re.compile(
    r'(?P<phrase>(?:`[a-z_][a-z_0-9]*`)|(?:[A-Za-z][A-Za-z0-9 _\-\$\\{}()^,.*]{1,50}?))\s*'
    r'(?:=|\\=|\\triangleq|:=|is now|becomes)\s*(?P<val>[^,.;\n]{1,60})')
SETFORM = re.compile(
    r'\b(?:change|set|modify|update|replace|overwrite|switch|correct|adjust)\s+'
    r'(?:the\s+)?(?P<phrase>`[^`]{1,40}`|[a-z][^,.;\n=]{1,46}?)\s+'
    r'(?:to|with)\s+(?P<val>[^,.;\n]{1,50})', re.I)
BOXED = re.compile(r'\\boxed\{([^{}]{1,80})\}')


def strip_think(raw: str) -> str:
    return THINK.sub(lambda m: ' ' * len(m.group(0)), raw)


def extract_math_declarations(raw: str, finish_reason: str, slot_keys):
    """Return declarations list + status + final answer token.

    slot_keys: slot keys from the sequence's GT rows (alignment targets).
    """
    out = {'declarations': [], 'status': 'ok', 'reason': None, 'final_answer': None}
    if finish_reason not in ('stop', 'client_final_stop'):
        out['status'] = 'incomplete'
        out['reason'] = f'finish_reason={finish_reason}'
    if raw.count('<think>') != raw.count('</think>'):
        out['status'] = 'incomplete'
        out['reason'] = 'unclosed_think'
    text = strip_think(raw)
    decls = []
    for m in ASSIGN.finditer(text):
        phrase = m.group('phrase').strip()
        val_tokens = extract_values(m.group('val'))
        if not val_tokens:
            continue
        v = val_tokens[0]['value']
        ctx = text[max(0, m.start() - 250):m.end()]
        role = 'historical' if HIST_CTXT.search(ctx) else 'declared'
        aligned = align_slot(phrase, slot_keys)
        import re as _re
        param = None
        pm = _re.search(r'\$?([A-Za-z])\\?\((\d+)\)\$?', phrase)
        if pm:
            param = (pm.group(1) + '(' + pm.group(2) + ')').lower().replace(' ', '')
        else:
            lm = _re.search(r'\$([^$]{1,30})\$', phrase)
            if lm:
                param = _re.sub(r'[^a-z0-9]', '', lm.group(1).lower())
        decls.append({'phrase': phrase[:60], 'slot': aligned, 'value': v,
                      'param': param, 'role': role, 'start': m.start(),
                      'end': m.end(), 'text': m.group(0)[:120]})
    # Set-form restatements: the model often repeats the update instruction
    # ('we change `n` to 3'), which is declared evidence too.
    from update_lang import _first_value
    for m in SETFORM.finditer(text):
        v = _first_value(m.group('val'))
        if v is None:
            continue
        phrase = m.group('phrase').strip()
        ctx = text[max(0, m.start() - 250):m.end()]
        role = 'historical' if HIST_CTXT.search(ctx) else 'declared'
        import re as _re2
        pm = _re2.search(r'\$?([A-Za-z])\\?\((\d+)\)\$?', phrase)
        param = None
        if pm:
            param = (pm.group(1) + '(' + pm.group(2) + ')').lower().replace(' ', '')
        else:
            lm = _re2.search(r'\$([^$]{1,30})\$', phrase)
            if lm:
                param = _re2.sub(r'[^a-z0-9]', '', lm.group(1).lower())
        decls.append({'phrase': phrase[:60], 'slot': align_slot(phrase, slot_keys),
                      'value': v['value'], 'param': param, 'role': role,
                      'start': m.start(), 'end': m.end(),
                      'text': m.group(0)[:120]})
    # deduplicate identical (slot, value, role) keeping first
    seen = set()
    for d in decls:
        k = (d['slot'], str(d['value']), d['role'])
        if k in seen:
            continue
        seen.add(k)
        out['declarations'].append(d)
    boxes = [b for b in BOXED.findall(text)]
    uniq_boxes = list(dict.fromkeys(b.strip() for b in boxes))
    if len(uniq_boxes) == 1:
        out['final_answer'] = uniq_boxes[0]
    elif len(uniq_boxes) > 1:
        if out['status'] == 'ok':
            out['status'] = 'multiple_final_answers'
            out['reason'] = f'{len(uniq_boxes)} distinct boxed values'
    return out


def align_slot(phrase: str, slot_keys):
    """Best slot-key alignment for a declared phrase (word-set overlap)."""
    if phrase.startswith('`'):
        name = phrase.strip('`')
        return name if name in slot_keys else None
    if re.fullmatch(r'[a-zA-Z]', phrase.strip()):
        nm = phrase.strip().lower()
        return nm if nm in (str(k).lower() for k in (slot_keys or [])) else None
    from update_lang import norm_slot_phrase
    p = norm_slot_phrase(phrase)
    pw = set(p.split('_'))
    best, best_score = None, 0.0
    for k in slot_keys or []:
        kw = set(str(k).split('_'))
        if not kw or not pw:
            continue
        inter = len(pw & kw)
        score = inter / min(len(pw), len(kw))
        if score > best_score:
            best, best_score = k, score
    return best if best_score >= 0.6 else None
