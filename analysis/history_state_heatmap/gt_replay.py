#!/usr/bin/env python3
"""GT replay for math/code sequences: update plans -> per-turn state versions.

Fail-closed replay: an unsupported update clause invalidates the affected
state until later explicit updates re-establish it. Reverts re-activate old
version rows; a value that stays current never duplicates rows.
"""
from __future__ import annotations

import re
from fractions import Fraction

from common import TURNS
from update_lang import (SLOT_RE, extract_values, norm_slot_phrase, parse_prompt)

ODD_EVEN = re.compile(r'\b(odd|even)\b', re.I)
SIGN = re.compile(r'\b(positive|negative)\b', re.I)
CMP = re.compile(
    r'\b(greater than or equal to|less than or equal to|at least|at most|'
    r'greater than|larger than|less than|smaller than|fewer than|equal to|exactly)\s*'
    r'(-?\d+(?:\.\d+)?)', re.I)


def _f(x):
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    return None


def find_state_key(mention: str, state_keys, clause_text='', min_score=0.34):
    """Align a natural-language mention with an existing state key."""
    keys = list(state_keys)
    if not keys:
        return None
    m = norm_slot_phrase(mention)
    best, best_score = None, 0.0
    mw = set(m.split('_'))
    for k in keys:
        kw = set(k.split('_'))
        if not kw or not mw:
            continue
        iou = len(mw & kw) / len(mw | kw)
        if k == m:
            iou = 1.0
        if iou > best_score:
            best, best_score = k, iou
    return best if best_score >= min_score else None


def eval_condition(cond_text: str, state: dict, valid: set):
    """Whitelisted numeric predicate evaluation. Returns (ok, bool) or None."""
    keys = [k for k in valid]
    key = None
    bt = SLOT_RE.search(cond_text)
    if bt:
        key = bt.group(1) if bt.group(1) in valid else find_state_key(bt.group(1), keys)
    if key is None:
        key = find_state_key(cond_text, keys)
    if key is None:
        return None
    val = state.get(key)
    if not isinstance(val, tuple) or not val:
        return None
    if val[0] != 'num':
        return None
    x = _f(val[1])
    if x is None:
        return None
    m = CMP.search(cond_text)
    if m:
        op, n = m.group(1).lower(), Fraction(m.group(2))
        if op in ('greater than', 'larger than'):
            return (True, x > n)
        if op in ('less than', 'smaller than', 'fewer than'):
            return (True, x < n)
        if op in ('at least', 'greater than or equal to'):
            return (True, x >= n)
        if op in ('at most', 'less than or equal to'):
            return (True, x <= n)
        if op in ('equal to', 'exactly'):
            return (True, x == n)
    m = ODD_EVEN.search(cond_text)
    if m and x.denominator == 1:
        return (True, (x.numerator % 2 == 1) if m.group(1).lower() == 'odd'
                else (x.numerator % 2 == 0))
    m = SIGN.search(cond_text)
    if m:
        return (True, x > 0 if m.group(1).lower() == 'positive' else x < 0)
    return None


def _branch_set_ops(text: str):
    """Extract set ops from a conditional branch clause."""
    from update_lang import parse_clause
    rec = parse_clause(text)
    if rec.get('op') in ('set', 'add') and rec.get('op_slot') and rec.get('op_value'):
        return [{'slot': rec['op_slot'], 'value': rec['op_value'], 'op': rec['op'],
                 'text': rec['text']}]
    if rec.get('op') == 'multi' and rec.get('multi_ops'):
        return [{'slot': o['slot'], 'value': o['value'], 'op': o.get('op', 'set'),
                 'text': rec['text']} for o in rec['multi_ops']]
    if rec.get('op') == 'remove' and rec.get('_keys'):
        return [{'slot': k, 'value': ('removed', True), 'op': 'remove',
                 'text': rec['text']} for k in rec['_keys']]
    return []


MATH_TOKEN = None


def math_param_keys(text: str, value=None):
    """Extract normalized math-symbol parameter keys from an update clause."""
    import re as _re
    keys = set()
    for m in _re.finditer(r'\$([^$]{1,40})\$', text):
        inner = _re.sub(r'\s+', '', m.group(1))
        if inner and not _re.fullmatch(r'[-+]?\d+(?:\.\d+)?', inner):
            keys.add(_re.sub(r'[^a-z0-9]', '', inner.lower()))
    if value is not None:
        if isinstance(value, tuple) and value and value[0] == 'latex':
            keys.add(_re.sub(r'[^a-z0-9]', '', str(value[1]).lower()))
        if isinstance(value, tuple) and value and value[0] == 'num':
            keys.add('v=' + str(value[1]))
    return {k for k in keys if len(k) >= 2}


class Replayer:
    def __init__(self):
        self.state: dict[str, object] = {}
        self.valid: set[str] = set()
        self.snapshots: dict[int, dict] = {}
        self.gaps: list[str] = []
        self.clause_trace: dict[str, list] = {}  # slot -> [(turn, clause_text)]

    def snapshot(self) -> dict:
        return {'state': dict(self.state), 'valid': set(self.valid)}

    def set_slot(self, key, value, turn, event='set', clause_text=''):
        if key not in self.valid and key not in self.state:
            aligned = find_state_key(key, list(self.valid), min_score=0.6)
            if aligned:
                key = aligned
        old = self.state.get(key)
        self.state[key] = value
        self.valid.add(key)
        self.clause_trace.setdefault(key, []).append((turn, clause_text))
        return (key, old, value, event)

    def _revalidate(self, key):
        self.valid.add(key)

    def apply_plan(self, turn: int, plan: dict) -> list:
        events = []
        clauses = [c for c in plan['clauses'] if c['kind'] == 'update']
        # Conditional blocks: If-clause + Otherwise-clause pairing within prompt
        i = 0
        while i < len(clauses):
            rec = clauses[i]
            op = rec['op']
            if op == 'conditional':
                cond_text = rec['text']
                branch_else = None
                j = i + 1
                while j < len(clauses):
                    if re.search(r'\botherwise\b|\belse\b', clauses[j]['text'], re.I):
                        branch_else = clauses[j]
                        clauses.pop(j)
                        break
                    j += 1
                i += 1
                verdict = eval_condition(cond_text, self.state, self.valid)
                if verdict is None:
                    self.gaps.append(f't{turn}: conditional not evaluable: {cond_text[:90]}')
                    continue
                _, truth = verdict
                branch = rec if truth else branch_else
                if branch is None:
                    continue  # false branch with no otherwise clause: no-op
                if branch is branch_else:
                    branch_text = re.sub(r'^[^,:]*otherwise[,:]*\s*', '', branch['text'], flags=re.I)
                else:
                    branch_text = re.sub(r'^.*?\bif\b[,:]*\s*', '', branch['text'], flags=re.I)
                ops = _branch_set_ops(branch_text)
                # pronoun fallback: reuse the other branch's slot
                if not ops:
                    other = branch_else if truth else rec
                    ob = other
                    ob_ops = _branch_set_ops(ob['text']) if ob else []
                    if ob_ops:
                        m = re.search(r'(?:set|change|to)\s+(?:it|the value)\b', branch_text, re.I)
                        if m:
                            ops = [{'slot': ob_ops[0]['slot'], 'value': ob_ops[0]['value'],
                                    'op': 'set', 'text': branch_text}]
                if not ops:
                    self.gaps.append(f't{turn}: conditional branch unparseable: {branch_text[:90]}')
                    continue
                for o in ops:
                    key = o['slot']
                    clause_text = o.get('text', '')
                    if key not in self.state or find_state_key(key, list(self.valid)) and key not in self.valid:
                        aligned = find_state_key(key, list(self.valid))
                        if aligned and key not in self.valid:
                            key = aligned
                    if o['op'] == 'remove':
                        self.state[key] = ('removed', True)
                        self.valid.discard(key)
                        events.append((key, None, ('removed', True), 'removed_conditional'))
                    else:
                        events.append(self.set_slot(key, o['value'], turn,
                                                    'set_conditional_' + str(truth),
                                                    clause_text))
                continue
            if op == 'keep':
                i += 1
                continue
            if op == 'reference':
                src = rec.get('ref_slot')
                src_key = src if src in self.valid else find_state_key(src or '', list(self.valid))
                if src_key and src_key in self.valid:
                    events.append(self.set_slot(rec['op_slot'], self.state[src_key],
                                                turn, 'set_reference', rec['text']))
                else:
                    self.gaps.append(f't{turn}: reference source invalid: {rec["text"][:80]}')
                i += 1
                continue
            if op == 'multi':
                for o in rec.get('multi_ops', []):
                    events.append(self.set_slot(o['slot'], o['value'], turn,
                                                'set_multi', rec['text']))
                i += 1
                continue
            if op in ('set', 'add'):
                if rec.get('op_slot') and rec.get('op_value') is not None:
                    events.append(self.set_slot(rec['op_slot'], rec['op_value'], turn,
                                                'added' if op == 'add' else 'set',
                                                rec['text']))
                else:
                    self.gaps.append(f't{turn}: set/add unpaired: {rec["text"][:90]}')
                i += 1
                continue
            if op == 'remove':
                keys = rec.get('_keys') or []
                if not keys:
                    self.gaps.append(f't{turn}: remove without slot: {rec["text"][:90]}')
                for key in keys:
                    old = self.state.get(key)
                    self.state[key] = ('removed', True)
                    self.valid.discard(key)
                    events.append((key, old, ('removed', True), 'removed'))
                i += 1
                continue
            if op == 'revert_slot':
                target = rec.get('turn')
                snap = self.snapshots.get(target)
                keys = rec.get('_keys') or slot_keys_of(rec)
                aligned = []
                for k in keys:
                    if k in self.snapshots.get(target, {'valid': set()})['valid']:
                        aligned.append(k)
                    else:
                        a = find_state_key(k, list(self.snapshots.get(target, {'valid': set()})['valid']))
                        if a:
                            aligned.append(a)
                if not aligned or snap is None:
                    self.gaps.append(f't{turn}: revert_slot unresolvable: {rec["text"][:90]}')
                    i += 1
                    continue
                for key in aligned:
                    old = self.state.get(key)
                    self.state[key] = snap['state'][key]
                    self.valid.add(key)
                    self.clause_trace.setdefault(key, []).append((turn, rec['text']))
                    events.append((key, old, snap['state'][key], f'reverted_to_t{target}'))
                for o in rec.get('extra_ops') or []:
                    if o['op'] == 'remove':
                        self.state[o['slot']] = ('removed', True)
                        self.valid.discard(o['slot'])
                        events.append((o['slot'], None, ('removed', True), 'removed_extra'))
                    else:
                        events.append(self.set_slot(o['slot'], o['value'], turn,
                                                    'set_extra', rec['text']))
                i += 1
                continue
            if op == 'revert_state':
                target = rec.get('turn')
                snap = self.snapshots.get(target)
                if snap is None:
                    self.gaps.append(f't{turn}: revert_state target missing: {rec["text"][:90]}')
                    i += 1
                    continue
                self.state = dict(snap['state'])
                self.valid = set(snap['valid'])
                for key in self.valid:
                    self.clause_trace.setdefault(key, []).append((turn, rec['text']))
                events.append(('__state__', None, target, f'reverted_to_t{target}'))
                for o in rec.get('extra_ops') or []:
                    if o['op'] == 'remove':
                        self.state[o['slot']] = ('removed', True)
                        self.valid.discard(o['slot'])
                        events.append((o['slot'], None, ('removed', True), 'removed_extra'))
                    else:
                        events.append(self.set_slot(o['slot'], o['value'], turn,
                                                    'set_extra', rec['text']))
                i += 1
                continue
            if op == 'swap':
                keys = slot_keys_of(rec)
                if len(keys) >= 2:
                    a = keys[0] if keys[0] in self.valid else find_state_key(rec['text'].split(' and ')[0], list(self.valid))
                    b = keys[1] if keys[1] in self.valid else find_state_key(rec['text'].split(' and ')[-1], list(self.valid))
                    if a and b and a in self.valid and b in self.valid:
                        self.state[a], self.state[b] = self.state[b], self.state[a]
                        events.append((a, None, self.state[a], 'swapped'))
                        events.append((b, None, self.state[b], 'swapped'))
                    else:
                        self.gaps.append(f't{turn}: swap targets invalid: {keys[:2]}')
                else:
                    self.gaps.append(f't{turn}: swap needs two slots: {rec["text"][:90]}')
                i += 1
                continue
            self.gaps.append(f't{turn}: unsupported op: {rec["text"][:90]}')
            i += 1
        self.snapshots[turn] = self.snapshot()
        return events


def slot_keys_of(rec) -> list:
    if rec.get('slots'):
        return list(dict.fromkeys(rec['slots']))
    from update_lang import slot_key_for_clause
    return slot_key_for_clause(rec)


def replay_sequence(prompts: dict[int, str]) -> dict:
    r = Replayer()
    all_events = {}
    plans = {}
    for t in TURNS:
        prompt = prompts[t]
        plan = parse_prompt(prompt, set(r.valid))
        plans[t] = plan
        if t == 1:
            r.snapshots[1] = r.snapshot()  # implicit initial task; no explicit slots
            all_events[1] = []
            continue
        ev = r.apply_plan(t, plan)
        all_events[t] = ev
    return {'snapshots': r.snapshots, 'events': all_events,
            'gaps': r.gaps, 'plans': plans, 'clause_trace': r.clause_trace}


def build_rows(replay: dict, prompts: dict[int, str]):
    snaps = replay['snapshots']
    trace = replay.get('clause_trace', {})
    rows: dict[tuple, dict] = {}
    active: dict[str, tuple] = {}
    for t in TURNS:
        snap = snaps[t]
        state, valid = snap['state'], snap['valid']
        cur = {}
        for key, val in state.items():
            if key in valid and val is not None and not (
                    isinstance(val, tuple) and val and val[0] == 'removed'):
                cur[key] = val
        for key in list(active):
            if key not in cur or cur[key] != active[key]:
                old = rows.get((key, active[key]))
                if old is not None:
                    old['events'].append([t, False, 'changed'])
                active.pop(key)
        for key, val in cur.items():
            k = (key, val)
            if key not in active:
                if k not in rows:
                    intro_texts = [txt for (tt, txt) in trace.get(key, []) if tt <= t][-1:]                         if trace.get(key) else []
                    rows[k] = {'slot': key, 'value': val, 'first_turn': t,
                               'events': [], 'active_turns': [],
                               'param_keys': sorted(math_param_keys(
                                   intro_texts[0] if intro_texts else '', val)),
                               'introduce_clause': intro_texts[0] if intro_texts else None}
                    ev = 'introduced'
                else:
                    ev = 'reactivated'
                rows[k]['events'].append([t, True, ev])
                rows[k]['active_turns'].append(t)
                active[key] = val
            else:
                rows[k]['active_turns'].append(t)
    return sorted(rows.values(), key=lambda r: (r['first_turn'], r['slot']))
