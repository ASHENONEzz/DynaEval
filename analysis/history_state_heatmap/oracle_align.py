#!/usr/bin/env python3
"""Oracle-prompt alignment: cross-check replayed GT and fill replay gaps.

The oracle prompt is the standalone statement of the current task state that
oracle-condition models actually received. It is used two ways, both explicit
in provenance:
  1. cross-check: values extracted from the oracle text are compared against
     the FH-replay state; disagreements are recorded, never silently applied.
  2. gap fill: for turns whose FH update clause could not be replayed, an
     oracle-resolved value can restore the slot; such rows carry
     source='oracle_resolved' so downstream users can treat them separately.
No model calls; the oracle prompts are part of the existing dataset files.
"""
from __future__ import annotations

import re

from common import TURNS, load_oracle_log
from update_lang import extract_values, norm_slot_phrase, slot_key_for_clause, SLOT_RE

ASSIGN_RE = re.compile(
    r'(?P<phrase>[A-Za-z][A-Za-z0-9 _\-\$\\{}()^,.*]{1,60}?)\s*(?:=|is|was|becomes)\s*'
    r'(?P<val>[^,.;\n]{1,60})', re.I)


def oracle_state_statements(prompt: str):
    """Extract (slot_phrase, value_token) statements from an oracle prompt."""
    out = []
    # LaTeX assignments first: $P(0) = 7$
    for m in re.finditer(r'\$([^$]{1,60}?)\s*=\s*([^$]{1,60}?)\$', prompt):
        slot = norm_slot_phrase(m.group(1))
        val = extract_values('=' + m.group(2).strip() + '$')
        # value tokens inside the replacement string
        vs = extract_values(m.group(0))
        v = vs[0]['value'] if vs else ('latex', re.sub(r'\s+', '', m.group(2)))
        out.append({'slot': slot, 'value': v, 'start': m.start(), 'end': m.end(),
                    'text': m.group(0)})
    for m in ASSIGN_RE.finditer(prompt):
        phrase = m.group('phrase').strip()
        if len(phrase.split()) > 8 or len(phrase) < 3:
            continue
        if re.search(r'\b(?:turn|question|task|step|rule)\b', phrase, re.I):
            continue
        tail = re.search(r'(\w+)$', phrase)
        if tail and re.fullmatch(
                r'(?:by|with|from|than|sums|amounts|counts|adds|equals|means|'
                r'multiplied|divided|added|subtracted|values|number|numbers)', tail.group(1), re.I):
            continue
        if re.match(r'^\s*(?:multiply|divide|add|subtract|times)\b', m.group('val').strip(), re.I):
            continue
        vs = extract_values(m.group('val'))
        if not vs:
            continue
        v = vs[0]['value']
        out.append({'slot': norm_slot_phrase(phrase), 'value': v,
                    'start': m.start(), 'end': m.end(), 'text': m.group(0)})
    return out


def _val_eq(a, b) -> bool:
    if isinstance(a, tuple) and isinstance(b, tuple):
        if a[0] == 'num' and b[0] == 'num':
            from fractions import Fraction
            try:
                return Fraction(str(a[1])) == Fraction(str(b[1]))
            except (ValueError, ZeroDivisionError):
                return False
        if a[0] == b[0]:
            return re.sub(r'\s+', '', str(a[1:])) == re.sub(r'\s+', '', str(b[1:]))
    return False


def oracle_crosscheck(replay: dict, oracle_prompts: dict[int, str], gap_turns: set):
    """Returns (crosscheck_rows, gapfill_updates, conflicts).

    gapfill_updates: {turn: {slot_key: value}} values from the oracle text that
    resolve slots the FH replay left unknown, keyed by the slot mention found
    in the failing clause text.
    """
    statements = {t: oracle_state_statements(oracle_prompts[t]) for t in TURNS}
    cross, conflicts, gapfill = [], [], {}
    snaps = replay['snapshots']
    for t in TURNS:
        snap = snaps[t]
        state, valid = snap['state'], snap['valid']
        st = statements[t]
        for key in sorted(valid):
            val = state[key]
            hit = any(_val_eq(s['value'], val) for s in st)
            cross.append({'turn': t, 'slot': key, 'value': str(val),
                          'oracle_value_found': hit})
        if t in gap_turns:
            fills = {}
            for s in st:
                fills.setdefault(s['slot'], s['value'])
            if fills:
                gapfill[t] = fills
    # conflicts: replay value vs oracle statement on same slot with different value
    for t in TURNS:
        snap = snaps[t]
        state, valid = snap['state'], snap['valid']
        for s in statements[t]:
            key = s['slot']
            cands = [k for k in valid if k == key or
                     set(k.split('_')) & set(key.split('_'))]
            for k in cands:
                if state.get(k) is not None and not _val_eq(state[k], s['value']):
                    # same slot mention, different value -> candidate conflict
                    conflicts.append({'turn': t, 'slot': k, 'replay_value': str(state[k]),
                                      'oracle_value': str(s['value']),
                                      'oracle_text': s['text'][:120]})
    return cross, gapfill, conflicts


def collect_gap_turns(replay: dict):
    turns = set()
    for g in replay['gaps']:
        m = re.match(r't(\d+):', g)
        if m:
            turns.add(int(m.group(1)))
    return turns
