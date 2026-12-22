#!/usr/bin/env python3
"""Database-domain response-side extraction: final SQL -> predicate atom set.

The model's raw_response is parsed for its final executable SELECT/WITH query.
Atoms are normalized with the exact same rules as the GT side (db_gt), so that
applied labels are predicate-set comparisons rather than text similarity.
Multiple distinct candidate queries, missing queries and parse failures are
recorded as unknown reasons, never as silent zeros.
"""
from __future__ import annotations

import re

from common import digest_text
from db_gt import extract_where_atoms, load_sqlglot

_FENCE_RE = re.compile(r'```(?:sql|SQL|sqlite)?[ \t]*\r?\n(.*?)```', re.S)
_HEAD_RE = re.compile(r'(?is)(?<![A-Za-z_`"\'])(SELECT|WITH)[\s(]')


def _strip_think(raw: str) -> str:
    return re.sub(r'<think>.*?</think>', lambda m: ' ' * len(m.group(0)), raw, flags=re.S)


def _norm_text(b: str) -> str:
    return re.sub(r'\s+', ' ', b.strip().rstrip(';')).lower()


def extract_final_sql(raw: str, finish_reason: str):
    """Return (sql_text or None, status, detail)."""
    text = _strip_think(raw)
    if finish_reason not in ('stop', 'client_final_stop'):
        return None, 'incomplete', f'finish_reason={finish_reason}'
    blocks = [b for b in _FENCE_RE.findall(text) if b.strip()]
    sel_blocks = [b for b in blocks if _HEAD_RE.search(b)]
    if sel_blocks:
        uniq = {_norm_text(b) for b in sel_blocks}
        if len(uniq) > 1:
            return None, 'multiple_distinct_sql_blocks', f'{len(uniq)} distinct fenced queries'
        return sel_blocks[-1].strip(), 'ok', None
    if blocks:
        return None, 'no_select_in_fenced_block', None
    # Unfenced: take the last SELECT/WITH statement in the visible answer.
    candidates = []
    for m in _HEAD_RE.finditer(text):
        start = m.start()
        seg = text[start:]
        semi = seg.find(';')
        candidates.append(seg[:semi] if semi >= 0 else seg)
    if not candidates:
        return None, 'no_sql_found', None
    last = max(candidates, key=len).strip()
    # Trim trailing prose: cut at the first blank line followed by a non-SQL sentence.
    m2 = re.search(r'\n\s*\n\s*(?![ \t]*(?:SELECT|WITH|--|\)))(?![^a-zA-Z]*$)', last)
    if m2:
        last = last[:m2.start()]
    return last.strip(), 'ok_unfenced', None


def model_atoms(sqlglot, sql: str):
    """Normalized atom set for a model SQL; opaque atoms kept verbatim."""
    from db_gt import parse_sql
    tree, dialect = parse_sql(sqlglot, sql)
    if tree is None:
        return None, 'parse_failed'
    simple, opaque, agg_equiv, structures, branches, col_tables, _ = \
        extract_where_atoms(sqlglot, tree)
    return {'simple': set(simple), 'opaque': set(opaque),
            'agg_equiv': set(agg_equiv), 'structures': structures,
            'branches': branches, 'col_tables': col_tables}, 'ok'


def extract_db_responses(log: dict):
    """Per (seq, turn): SQL extraction + atom set + status. No scores read."""
    sqlglot = load_sqlglot()
    out = {}
    for (s, t), row in log.items():
        if row['domain'] != 'database':
            continue
        raw = row['raw_response']
        sql, status, detail = extract_final_sql(raw, row.get('finish_reason'))
        rec = {'seq': s, 'turn': t, 'status': status, 'detail': detail,
               'sql': sql if sql else None,
               'simple': None, 'opaque': None, 'agg_equiv': None,
               'structures': None, 'branches': None}
        if sql:
            atoms, astatus = model_atoms(sqlglot, sql)
            if atoms is None:
                rec['status'] = 'sql_parse_failed'
                rec['detail'] = astatus
            else:
                rec['simple'] = sorted(atoms['simple'])
                rec['opaque'] = sorted(atoms['opaque'])
                rec['agg_equiv'] = sorted(atoms['agg_equiv'])
                rec['structures'] = atoms['structures']
                rec['branches'] = atoms['branches']
        out[(s, t)] = rec
    return out


if __name__ == '__main__':
    from common import load_fh_log
    import collections, json
    log = load_fh_log()
    res = extract_db_responses(log)
    stat = collections.Counter(r['status'] for r in res.values())
    print('db extraction status:', dict(stat.most_common()))
    for k, st in stat.most_common():
        pass
    show = [k for k, r in res.items() if r['status'] not in ('ok', 'ok_unfenced')][:8]
    for k in show:
        r = res[k]
        print(k, r['status'], r['detail'], '|', str(log[k]['raw_response'])[:100].replace('\n', ' '))
