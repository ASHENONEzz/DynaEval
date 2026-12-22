#!/usr/bin/env python3
"""Materials v4: task-level rendering (no SQL fragments in any card).

Fixes the partial-solution leakage found in the v3 materials review:
verbatim SQL conditions (EXISTS/subqueries/joins/aliases) and SQL-syntax
projections (aggregates, COALESCE, AS aliases) are re-rendered as task-level
natural-language conditions via a bounded deterministic translator. Anything
outside the grammar fails CLOSED: the target is excluded (R7), never rendered
verbatim. U/H attribution logic is UNCHANGED from v3 (same frozen sample and
contrast design; cohort may only shrink via R7).

Outputs: materials_v4.jsonl, cohort_v4.jsonl, exclusions_v4.csv, manifest_v4.json
"""
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / 'analysis/partial_state_injection/qwen3-8b'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'analysis/history_state_heatmap'))
sys.path.insert(0, str(ROOT / 'analysis/fh_state_attribution/local_deps'))
sys.path.insert(0, str(ROOT / 'scripts'))

import build_materials as V3  # noqa: E402  (recorder, keys, shared helpers)
from build_materials import (  # noqa: E402
    norm_ws, csha, norm_sql, KIND_RANK, TARGETS, EXCL_ALL, EXCL_QWEN, KNOWN_EXCL,
    parse_atom_key, _KEY2DICT)
from common import load_fh_log, TURNS  # noqa: E402
import db_gt as dbgt  # noqa: E402
import sqlglot  # noqa: E402
import sqlglot.expressions as ex  # noqa: E402

DIALECT = 'sqlite'

# ---------------------------------------------------------------- expression grammar

def bare(name):
    return str(name).split('.')[-1].strip()

def expr_text(node, amap, depth=0):
    """Translate a scalar expression to task-level text, or None if unsupported."""
    if depth > 9:
        return None
    node = dbgt._unwrap_parens(node)
    if node is None:
        return 'matching rows'
    if isinstance(node, ex.Column):
        return bare(node.name)
    if isinstance(node, ex.Literal):
        v = node.this
        return f"'{v}'" if node.is_string else str(v)
    if isinstance(node, (ex.Star,)):
        return 'matching rows'
    if isinstance(node, ex.Count):
        args = ([node.this] if node.this is not None else []) + \
            list(node.expressions or [])
        if node.args.get('is_distinct'):
            inner = expr_text(args[0], amap, depth + 1) if args else None
            return None if inner is None else f'the number of distinct {inner} entries'
        if not args or isinstance(dbgt._unwrap_parens(args[0]), ex.Star):
            return 'the number of matching rows'
        inner = expr_text(args[0], amap, depth + 1)
        return None if inner is None else f'the number of {inner} entries'
    if isinstance(node, ex.Sum) and isinstance(dbgt._unwrap_parens(node.this), ex.Case):
        case = dbgt._unwrap_parens(node.this)
        ifs = case.args.get('ifs') or []
        default = case.args.get('default')
        if len(ifs) == 1:
            ifobj = ifs[0]
            c = cond_text(ifobj.this, amap, depth + 1)
            then_v = expr_text(ifobj.args.get('true'), amap, depth + 1)
            dv = expr_text(default, amap, depth + 1) if default is not None else '0'
            if c is not None and then_v is not None and dv == '0':
                return f'the total of {then_v} over the records where {c} (0 otherwise)'
        return None
    if isinstance(node, (ex.Sum, ex.Avg, ex.Min, ex.Max)):
        inner = expr_text(node.this, amap, depth + 1)
        if inner is None:
            return None
        word = {ex.Sum: 'the total of', ex.Avg: 'the average of',
                ex.Min: 'the lowest', ex.Max: 'the highest'}[type(node)]
        return f'{word} {inner}'
    if isinstance(node, ex.Coalesce):
        args = [node.this] + list(node.expressions)
        if len(args) != 2:
            return None
        main = expr_text(args[0], amap, depth + 1)
        fb = expr_text(args[1], amap, depth + 1)
        if main is None or fb is None:
            return None
        return f'{main} (using {fb} when absent)'
    if isinstance(node, ex.Cast):
        return expr_text(node.this, amap, depth + 1)
    if isinstance(node, ex.Case):
        # SUM(CASE WHEN cond THEN 1 [ELSE 0] END) -> count of rows where cond
        ifs = node.args.get('ifs') or []
        default = node.args.get('default')
        if len(ifs) == 1:
            ifobj = ifs[0]
            cond = ifobj.this
            then = ifobj.args.get('true')
            then_v = expr_text(then, amap, depth + 1)
            dv = expr_text(default, amap, depth + 1) if default is not None else '0'
            if then_v == '1' and dv in ('0', None):
                c = cond_text(cond, amap, depth + 1)
                if c is not None:
                    return f'the number of records where {c}'
        # generic flag-style CASE: '<then> if <cond> otherwise <default>'
        if len(ifs) == 1:
            ifobj = ifs[0]
            c = cond_text(ifobj.this, amap, depth + 1)
            then_v = expr_text(ifobj.args.get('true'), amap, depth + 1)
            dv = expr_text(default, amap, depth + 1) if default is not None else None
            if c is not None and then_v is not None and dv is not None:
                return f'{then_v} if {c} otherwise {dv}'
        return None
    if isinstance(node, ex.Paren):
        return expr_text(node.this, amap, depth + 1)
    if isinstance(node, (ex.Add, ex.Sub)):
        def _side(e):
            e2 = dbgt._unwrap_parens(e)
            tbl = None
            if isinstance(e2, ex.Column) and e2.table:
                tbl = amap.get(e2.table)
            return (expr_text(e2, amap, depth + 1),
                    f'(in the {tbl} records)' if tbl else '')
        a, ta = _side(node.this)
        b, tb = _side(node.expression)
        if a is None or b is None:
            return None
        if a == b and ta:
            a, b = f'{a} {ta}'.strip(), f'{b} {tb}'.strip()
        if isinstance(node, ex.Add):
            return f'the sum of {a} and {b}'
        return f'the difference between {a} and {b}'
    if isinstance(node, ex.Mod):
        a = expr_text(node.this, amap, depth + 1)
        b = expr_text(node.expression, amap, depth + 1)
        if a is None or b is None:
            return None
        return f'the remainder of {a} divided by {b}'
    if isinstance(node, ex.Distinct):
        inner = expr_text(node.this, amap, depth + 1)
        return None if inner is None else f'distinct {inner}'
    return None

SIMPLE_PHRASE = {'eq': 'must be exactly', 'neq': 'must NOT be',
                 'gt': 'must be strictly greater than', 'gte': 'must be at least',
                 'lt': 'must be strictly less than', 'lte': 'must be at most'}

def cond_text(node, amap, depth=0):
    """Translate one condition (no top-level AND) to task-level text or None."""
    if depth > 9:
        return None
    node = dbgt._unwrap_parens(node)
    if node is None:
        return None
    if isinstance(node, ex.Or):
        # small DNF flatten
        branches = _flatten_or(node)
        if branches is None or len(branches) > 4:
            return None
        parts = []
        for br in branches:
            conds = [cond_text(c, amap, depth + 1) for c in br]
            if any(c is None for c in conds):
                return None
            parts.append('; '.join(conds))
        body = ' | '.join(f'({p})' for p in parts)
        return f'one of the following combinations holds: {body}'
    if isinstance(node, ex.And):
        a = cond_text(node.this, amap, depth + 1)
        b = cond_text(node.expression, amap, depth + 1)
        return None if (a is None or b is None) else f'{a} and {b}'
    if isinstance(node, ex.Not):
        inner = dbgt._unwrap_parens(node.this)
        if isinstance(inner, ex.Exists):
            t = _exists_text(inner, amap, depth + 1, negate=True)
            return t
        eq_inner = inner if isinstance(inner, ex.EQ) else None
        if eq_inner is not None:
            return _cmp_text(eq_inner, amap, depth + 1, force_kind='neq')
        if isinstance(inner, ex.In):
            t = _in_text(inner, amap, depth + 1)
            if t is not None:
                return t.replace(' must be among ', ' must NOT be among ', 1) \
                    .replace(' must be one of: ', ' must NOT be one of: ', 1)
        return None
    if isinstance(node, ex.Exists):
        return _exists_text(node, amap, depth + 1, negate=False)
    if isinstance(node, ex.In):
        return _in_text(node, amap, depth + 1)
    if isinstance(node, (ex.EQ, ex.NEQ, ex.GT, ex.GTE, ex.LT, ex.LTE)):
        return _cmp_text(node, amap, depth + 1)
    if isinstance(node, ex.Between):
        lo = expr_text(node.args.get('low'), amap, depth + 1)
        hi = expr_text(node.args.get('high'), amap, depth + 1)
        this = expr_text(node.this, amap, depth + 1)
        if None in (lo, hi, this):
            return None
        return f'{this} must lie between {lo} and {hi}'
    if isinstance(node, (ex.Like, ex.ILike)):
        this = expr_text(node.this, amap, depth + 1)
        pat = expr_text(node.expression, amap, depth + 1)
        if None in (this, pat):
            return None
        return f'{this} must match the pattern {pat}'
    if isinstance(node, ex.Is):
        this = expr_text(node.this, amap, depth + 1)
        if this is None:
            return None
        neg = isinstance(node.args.get('expression'), ex.Null) is False
        return f'{this} must NOT be NULL' if neg else f'{this} must be NULL'
    return None

def _flatten_or(node):
    """Return list of branches, each a list of non-Or conditions; None if too deep."""
    node = dbgt._unwrap_parens(node)
    if isinstance(node, ex.Or):
        left = _flatten_or(node.this)
        right = _flatten_or(node.expression)
        if left is None or right is None:
            return None
        return left + right
    if isinstance(node, ex.And):
        a = _flatten_or(node.this)
        b = _flatten_or(node.expression)
        if a is None or b is None or len(a) * len(b) > 4:
            return None
        return [x + y for x in a for y in b]
    if node is None:
        return None
    return [[node]]

def _cmp_text(node, amap, depth=0, force_kind=None):
    kind = force_kind or {ex.EQ: 'eq', ex.NEQ: 'neq', ex.GT: 'gt', ex.GTE: 'gte',
                          ex.LT: 'lt', ex.LTE: 'lte'}[type(node)]
    left = node.this
    right = node.expression
    # scalar subquery on the right?
    right_sel = None
    r_un = _unwrap_subquery(right)
    if isinstance(r_un, ex.Select):
        right_sel = r_un
    l_text = expr_text(left, amap, depth + 1)
    if l_text is None:
        return None
    phrase = SIMPLE_PHRASE[kind]
    if right_sel is not None:
        agg = _scalar_agg_text(right_sel, amap, depth + 1)
        if agg is None:
            return None
        return f'{l_text} {phrase} {agg}'
    r_text = expr_text(right, amap, depth + 1)
    if r_text is None:
        return None
    return f'{l_text} {phrase} {r_text}'

def _scalar_agg_text(sel, amap, depth=0):
    """(SELECT AGG(x) FROM T [WHERE ...]) -> 'the «agg» «x» across ... records'."""
    proj = sel.expressions
    if len(proj) != 1:
        return None
    item = expr_text(proj[0], amap, depth + 1)
    if item is None:
        return None
    frm = _get_from(sel)
    tables = []
    if frm is not None:
        tname = _table_name(frm.this)
        if tname:
            tables.append(tname)
    is_cte = False
    with_node = sel.args.get('with')
    if tables and tables[0] in {c.alias or c.name for c in
                                (with_node.expressions if with_node else [])}:
        is_cte = True
    conds = []
    w = sel.args.get('where')
    if w is not None:
        stack = [dbgt._unwrap_parens(w.this)]
        while stack:
            cur = stack.pop()
            if isinstance(cur, ex.And):
                stack.append(dbgt._unwrap_parens(cur.this))
                stack.append(dbgt._unwrap_parens(cur.expression))
                continue
            if cur is None:
                continue
            if isinstance(cur, (ex.EQ, ex.NEQ, ex.GT, ex.GTE, ex.LT, ex.LTE)):
                l, r = cur.this, cur.expression
                # drop col-col linkage inside subquery
                if isinstance(dbgt._unwrap_parens(l), ex.Column) and \
                   isinstance(dbgt._unwrap_parens(r), ex.Column):
                    continue
            c = cond_text(cur, amap, depth + 1)
            if c is not None and NOT_LIKE_RE.search(cur.sql(dialect=DIALECT)):
                c = _invert_like_phrase(c)
            if c is None:
                return None
            conds.append(c)
    scope = 'the relevant records' if (is_cte or not tables) else \
        f'all {tables[0]} records'
    text = f'{item} across {scope}'
    if conds:
        text += ' where ' + ' and '.join(conds)
    return text

def _get_from(sel):
    v = sel.args.get('from_')
    if v is None:
        v = sel.args.get('from')
    return v

def _unwrap_subquery(n):
    while isinstance(n, (ex.Subquery, ex.Paren)):
        n = n.this
    return n

def _as_column(e):
    e = dbgt._unwrap_parens(e)
    if isinstance(e, ex.Cast):
        e = dbgt._unwrap_parens(e.this)
    return e if isinstance(e, ex.Column) else None

def _table_name(t):
    if isinstance(t, ex.Alias):
        t = t.this
    if isinstance(t, ex.Table):
        return t.name
    return getattr(t, 'name', None) if t is not None else None

def _exists_text(node, amap, depth=0, negate=False):
    sel = _unwrap_subquery(node.this)
    if not isinstance(sel, ex.Select):
        return None
    if sel.args.get('group') or sel.args.get('having') or sel.args.get('limit'):
        return None
    tables = []
    frm = _get_from(sel)
    if frm is not None:
        tn = _table_name(frm.this)
        if tn:
            tables.append(tn)
    for j in sel.args.get('joins') or []:
        tn = _table_name(j.this)
        if tn:
            tables.append(tn)
    if not tables or len(tables) > 2:
        return None
    conds = []
    w = sel.args.get('where')
    if w is not None:
        stack = [dbgt._unwrap_parens(w.this)]
        while stack:
            cur = stack.pop()
            if isinstance(cur, ex.And):
                stack.append(dbgt._unwrap_parens(cur.this))
                stack.append(dbgt._unwrap_parens(cur.expression))
                continue
            if cur is None:
                continue
            if isinstance(cur, (ex.EQ, ex.NEQ, ex.GT, ex.GTE, ex.LT, ex.LTE)):
                l, r = _as_column(cur.this), _as_column(cur.expression)
                if l is not None and r is not None:
                    continue  # linkage / join key: solution detail, omitted
            c = cond_text(cur, amap, depth + 1)
            if c is not None and NOT_LIKE_RE.search(cur.sql(dialect=DIALECT)):
                c = _invert_like_phrase(c)
            if c is None:
                return None
            conds.append(c)
    tnames = tables[0] if len(tables) == 1 else f'{tables[0]} and {tables[1]}'
    if negate:
        text = f'there must be no matching {tnames} record'
    else:
        text = f'there must be at least one matching {tnames} record'
    if conds:
        text += ' where ' + ' and '.join(conds)
    return text

def _in_text(node, amap, depth=0):
    left = expr_text(node.this, amap, depth + 1)
    if left is None:
        return None
    q = node.args.get('query')
    if q is not None:
        sel = _unwrap_subquery(q)
        if not isinstance(sel, ex.Select):
            return None
        grp = sel.args.get('group')
        hav = sel.args.get('having')
        if hav is not None and grp is None:
            return None
        frm = _get_from(sel)
        tname = _table_name(frm.this) if frm is not None else None
        if tname is None:
            return None
        conds = []
        w = sel.args.get('where')
        if w is not None:
            stack = [dbgt._unwrap_parens(w.this)]
            while stack:
                cur = stack.pop()
                if isinstance(cur, ex.And):
                    stack.append(dbgt._unwrap_parens(cur.this))
                    stack.append(dbgt._unwrap_parens(cur.expression))
                    continue
                if cur is None:
                    continue
                if isinstance(cur, (ex.EQ, ex.NEQ, ex.GT, ex.GTE, ex.LT, ex.LTE)):
                    l, r = dbgt._unwrap_parens(cur.this), dbgt._unwrap_parens(cur.expression)
                    if isinstance(l, ex.Column) and isinstance(r, ex.Column):
                        continue
                c = cond_text(cur, amap, depth + 1)
                if c is not None and NOT_LIKE_RE.search(cur.sql(dialect=DIALECT)):
                    c = _invert_like_phrase(c)
                if c is None:
                    return None
                conds.append(c)
        text = f'{left} must be among the values recorded in {tname}'
        if conds:
            text += ' where ' + ' and '.join(conds)
        if grp is not None and hav is not None:
            gcols = [bare(g.name) if isinstance(dbgt._unwrap_parens(g), ex.Column)
                     else None for g in grp.expressions]
            if any(g is None for g in gcols) or len(gcols) != 1:
                return None
            hcmp = dbgt._unwrap_parens(hav.this)
            if not isinstance(hcmp, (ex.GTE, ex.GT, ex.LTE, ex.LT)):
                return None
            agg_l = expr_text(hcmp.this, {}, depth + 1)
            thr = expr_text(hcmp.expression, {}, depth + 1)
            if agg_l is None or thr is None:
                return None
            phrase = {'gte': 'at least', 'gt': 'more than', 'lte': 'at most',
                      'lt': 'fewer than'}[type(hcmp).__name__.lower()]
            text += (f', restricted to the {gcols[0]} values that occur '
                     f'{phrase} {thr} times by the count of matching records')
        return text
    items = node.args.get('expressions')
    if items:
        vals = [expr_text(i, amap, depth + 1) for i in items]
        if any(v is None for v in vals):
            return None
        return f'{left} must be one of: {", ".join(vals)}'
    return None

NOT_LIKE_RE = re.compile(r'\bNOT\s+LIKE\b', re.I)

def _invert_like_phrase(t):
    if t and 'must match the pattern' in t:
        return t.replace('must match the pattern', 'must NOT match the pattern', 1)
    return None

# ---------------------------------------------------------------- card rendering (v4)

def render_pred_v4(d):
    """Render a predicate dict with task-level column phrases."""
    kind = d['kind']
    col_raw = str(d['col'])
    col = col_raw
    if '(' in col:  # aggregate / CASE expression used as HAVING operand
        try:
            node = sqlglot.parse_one(col, read=DIALECT)
        except Exception:
            return None
        col = expr_text(node, {}, 0)
        if col is None:
            return None
    else:
        col = bare(col)
    if kind == 'between':
        lo = V3.scalar_render(d['lo']) if d.get('lo') is not None else '-inf'
        hi = V3.scalar_render(d['hi']) if d.get('hi') is not None else '+inf'
        lob = '[' if d['lo_closed'] else '('
        hib = ']' if d['hi_closed'] else ')'
        return f'{col} must lie in the range {lob}{lo}, {hi}{hib}'
    if kind == 'in':
        vals = ', '.join(V3.scalar_render(v) for v in d['values'])
        return f'{col} must be one of: {vals}'
    if kind == 'isnull':
        return f'{col} must be NULL' if not d['neg'] else f'{col} must NOT be NULL'
    if kind == 'like':
        return f"{col} must match the pattern '{d['value'][1]}'"
    op = SIMPLE_PHRASE.get(kind, kind)
    return f'{col} {op} {V3.scalar_render(d["value"])}'

def render_drop_v4(d):
    t = render_pred_v4(d)
    if t is None:
        return None
    return f'The requirement that {t} no longer applies'

def _struct_item_text(sqlglot, e, amap):
    e = dbgt._unwrap_parens(e)
    if isinstance(e, ex.Alias):
        return expr_text(e.this, amap, 0)  # AS alias dropped
    return expr_text(e, amap, 0)

def struct_facts_v4(sql):
    """(facts dict, ok flag). Same attribution semantics as v3; task-level text."""
    node, dia = None, None
    for d in ('sqlite', 'mysql'):
        try:
            node = sqlglot.parse_one(sql, read=d)
            dia = d
            break
        except Exception:
            continue
    if node is None:
        return None
    sel = node
    while sel is not None and not isinstance(sel, ex.Select):
        sel = getattr(sel, 'this', None)
    if sel is None:
        return None
    amap = dbgt._scope_alias_map(sel)
    proj = [_struct_item_text(sqlglot, e, amap) for e in sel.expressions]
    if any(p is None for p in proj):
        return None
    # disambiguate duplicate bare projection names with their source table
    names = [p.strip().lower() for p in proj]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        proj2 = []
        for e, ptxt in zip(sel.expressions, proj):
            ptxt_s = ptxt.strip().lower()
            if ptxt_s in dup:
                tbl = None
                col = dbgt._unwrap_parens(e)
                if isinstance(col, ex.Alias):
                    col = col.this
                col = dbgt._unwrap_parens(col)
                if isinstance(col, ex.Column) and col.table:
                    tbl = amap.get(col.table)
            else:
                tbl = None
            proj2.append(f'{ptxt} (in the {tbl} records)' if (ptxt_s in dup and tbl)
                         else ptxt)
        proj = proj2
    # remaining duplicate rendered items are ambiguous -> fail closed
    if len(set(proj)) < len(proj):
        return None
    lim = sel.args.get('limit')
    limit_v = lim.expression.sql(dialect=dia) if lim else None
    ob = sel.args.get('order')
    orderby = None
    if ob:
        orderby = []
        for o in ob.expressions:
            t = _struct_item_text(sqlglot, o.this, amap)
            if t is None:
                c = cond_text(o.this, amap, 0)
                if c is None:
                    return None
                t = f'whether {c}'
            orderby.append((t, bool(o.args.get('desc'))))
    gb = sel.args.get('group')
    groupby = None
    if gb:
        groupby = [bare(g.name) if isinstance(dbgt._unwrap_parens(g), ex.Column)
                   else _struct_item_text(sqlglot, g, amap) for g in gb.expressions]
        if any(g is None for g in groupby):
            return None
    return {'select': '|'.join(proj), 'limit': limit_v,
            'orderby': orderby, 'groupby': groupby}

def render_struct_v4(field, cur):
    if field == 'select':
        items = [i for i in cur.split('|') if i]
        return f'The query must return: {", ".join(items)}'
    if field == 'orderby':
        parts = [f'{e} ({"descending" if d else "ascending"})' for e, d in cur]
        return 'Results must be ordered by ' + ', then '.join(parts)
    if field == 'groupby':
        return 'Results must be grouped by ' + ', '.join(cur)
    if field == 'limit':
        return f'Return at most {cur} row(s)'
    raise ValueError(field)

# ---------------------------------------------------------------- supplemental v4

def supplemental_keys_v4(sqlglot, sql):
    """Returns (keys{texts}, nested_keys, untranslatable_flag, neglike_atom_keys)."""
    node, dia = None, None
    for d in ('sqlite', 'mysql'):
        try:
            node = sqlglot.parse_one(sql, read=d)
            dia = d
            break
        except Exception:
            continue
    if node is None:
        return None, None, True, set()
    texts, nested, neglike = {}, set(), set()

    def collect_nested(sel):
        conds = [w.this for w in sel.find_all(ex.Where)] + \
                [h.this for h in sel.find_all(ex.Having)]
        for cond in conds:
            amap = dbgt._scope_alias_map(dbgt._own_select(cond))
            stack = [dbgt._unwrap_parens(cond)]
            while stack:
                cur = stack.pop()
                if isinstance(cur, ex.And):
                    stack.append(dbgt._unwrap_parens(cur.this))
                    stack.append(dbgt._unwrap_parens(cur.expression))
                    continue
                if cur is None:
                    continue
                try:
                    p = dbgt._single_predicate(sqlglot, cur, amap)
                except Exception:
                    p = None
                if p is not None:
                    nested.add(dbgt.atom_key(p))
                for sub in cur.find_all(ex.Select):
                    collect_nested(sub)

    top_conds = []
    roots = []
    if isinstance(node, (ex.Union, ex.Except, ex.Intersect)):
        roots = [node.this, node.expression]
    elif isinstance(node, ex.Select):
        roots = [node]
    else:
        roots = [s for s in [node.this] if s is not None] or [node]
    for r in roots:
        if isinstance(r, ex.Select):
            w = r.args.get('where')
            h = r.args.get('having')
            if w is not None:
                top_conds.append(w.this)
            if h is not None:
                top_conds.append(h.this)
    for cond in top_conds:
        amap = dbgt._scope_alias_map(dbgt._own_select(cond))
        stack = [dbgt._unwrap_parens(cond)]
        while stack:
            cur = stack.pop()
            if isinstance(cur, ex.And):
                stack.append(dbgt._unwrap_parens(cur.this))
                stack.append(dbgt._unwrap_parens(cur.expression))
                continue
            if cur is None:
                continue
            has_sub = any(True for _ in cur.find_all(ex.Select))
            try:
                p = dbgt._single_predicate(sqlglot, cur, amap)
            except Exception:
                p = None
            cur_sql = cur.sql(dialect=dia)
            if NOT_LIKE_RE.search(cur_sql):
                # sqlglot 30.18 drops the negation of NOT LIKE in the AST;
                # translate the positive AST and invert the phrase
                t = cond_text(cur, amap, 0)
                t = _invert_like_phrase(t)
                if t is None:
                    return None, None, True
                key = 'supx:' + re.sub(r'\s+', ' ', cur_sql).strip()
                texts[key] = t
                if p is not None and p.get('kind') == 'like':
                    neglike.add((str(p['col']).split('.')[-1].lower(),
                                 str(p['value'][1])))
                for sub in cur.find_all(ex.Select):
                    collect_nested(sub)
                continue
            if has_sub or p is None:
                t = cond_text(cur, amap, 0)
                if t is None:
                    return None, None, True, set()
                key = 'supx:' + re.sub(r'\s+', ' ', cur_sql).strip()
                texts[key] = t
                for sub in cur.find_all(ex.Select):
                    collect_nested(sub)
    return texts, nested, False, neglike

# ---------------------------------------------------------------- main build

def render_drop_old_fact(key, text_map):
    t = text_map.get(key)
    if t is None:
        return None
    return f'The requirement that {t} no longer applies'

def _derived_rowset_violation(node):
    """True if any CTE definition or FROM/JOIN-derived subquery aggregates or
    deduplicates rows (row-identity-changing): its semantics are invisible to
    the atom/opaque/structure card and the target must fail closed."""
    def bad_select(sel):
        if sel.args.get('group') or sel.args.get('having') or sel.args.get('distinct') \
                or sel.args.get('limit'):
            return True
        for e in sel.expressions:
            for f in e.find_all(ex.Func):
                if isinstance(f, (ex.Count, ex.Sum, ex.Avg, ex.Min, ex.Max)):
                    return True
        return False

    with_node = node.args.get('with_') or node.args.get('with')
    if with_node:
        for c in with_node.expressions:
            inner = _unwrap_subquery(c.this)
            if isinstance(inner, ex.Select) and bad_select(inner):
                return True
    roots = []
    if isinstance(node, (ex.Union, ex.Except, ex.Intersect)):
        roots = [node.this, node.expression]
    elif isinstance(node, ex.Select):
        roots = [node]
    for r in roots:
        if not isinstance(r, ex.Select):
            continue
        frms = []
        f = _get_from(r)
        if f is not None:
            frms.append(f.this)
        for j in r.args.get('joins') or []:
            frms.append(j.this)
        for ft in frms:
            sq = ft
            while isinstance(sq, (ex.Alias, ex.Paren)):
                sq = sq.this
            sq = _unwrap_subquery(sq)
            if isinstance(sq, ex.Select) and bad_select(sq):
                return True
    return False

def main():
    t0 = time.time()
    ds, dom = {}, {}
    for line in open(ROOT / 'data/dynaeval_dataset_v12.jsonl'):
        r = json.loads(line)
        ds[(r['seq'], r['turn'])] = r
        dom[r['seq']] = r['domain']
    orc = {}
    for line in open(ROOT / 'data/dynaeval_dataset_v12_oracle.jsonl'):
        r = json.loads(line)
        orc[(r['seq'], r['turn'])] = r
    log = load_fh_log()
    timelines, failures = dbgt.run_db_gt(log)

    db_seqs = sorted([s for s in dom if dom[s] == 'database'], key=int)
    cohort_rows, material_rows, excl_rows = [], [], []

    for seq in db_seqs:
        skey = str(seq)
        tl = timelines.get(skey)
        seq_excl = []
        if seq in KNOWN_EXCL:
            seq_excl = [(t, 'R1_known_defect') for t in TARGETS]
        elif tl is None:
            seq_excl = [(t, 'R3_refsql_unparseable') for t in TARGETS]
        else:
            sf, sup, nested, neglike, bad_turn, bad_kind = {}, {}, {}, {}, None, None
            for t in TURNS:
                pr = tl['parsed'].get(t)
                if pr is None or pr.get('status') != 'ok':
                    bad_turn, bad_kind = t, 'R3_refsql_unparseable'
                    break
                ref = str(log[(skey, t)].get('reference_answer')
                          or ds[(seq, t)]['answer']).strip()
                try:
                    parsed_root = sqlglot.parse_one(ref, read=DIALECT)
                except Exception:
                    parsed_root = None
                f = struct_facts_v4(ref)
                sk, nk, untrans, nlk = supplemental_keys_v4(sqlglot, ref)
                if parsed_root is not None and _derived_rowset_violation(parsed_root):
                    bad_turn, bad_kind = t, 'R8_derived_rowset'
                    break
                if f is None:
                    bad_turn, bad_kind = t, 'R3_refsql_unparseable'
                    break
                if sk is None or untrans:
                    bad_turn, bad_kind = t, 'R7_condition_untranslatable'
                    break
                sf[t] = f
                sup[t] = sk
                nested[t] = nk or set()
                neglike[t] = nlk or set()
            if bad_turn is not None:
                seq_excl = [(t, bad_kind) for t in TARGETS if t >= bad_turn]
            neglike_union = set()
            for t in TURNS:
                neglike_union |= neglike.get(t, set())
            prefix_bad = {}
            for t in TARGETS:
                if any(x[0] == t for x in seq_excl):
                    continue
                for k in range(1, t):
                    lg = log.get((skey, k))
                    if lg is None or not (lg.get('raw_response') or '').strip():
                        prefix_bad[t] = 'R2_missing_history'
                        break
                    if norm_ws(lg.get('prompt', '')) != norm_ws(ds[(seq, k)]['prompt']):
                        prefix_bad[t] = 'R2_prefix_version_conflict'
                        break
            rows = tl['rows']

            def atoms_event_at(t):
                return [(r, [e for e in r['events'] if e[0] == t]) for r in rows
                        if any(e[0] == t for e in r['events'])]

            def atoms_active_inherited(t):
                return [r for r in rows
                        if not r['atom'].startswith('predx:')
                        and t in r['active_turns']
                        and not any(e[0] == t for e in r['events'])]

            stouch = {}
            for t in range(1, (max(sf) + 1) if sf else 1):
                for fld in ('select', 'orderby', 'groupby', 'limit'):
                    cur = sf[t][fld]
                    prev = sf[t - 1][fld] if t > 1 else None
                    key = (fld, norm_sql(cur))
                    info = stouch.setdefault(key, {'field': fld, 'value': cur,
                                                   'change_turns': [], 'first': t})
                    info['first'] = min(info['first'], t)
                    if t == 1 or norm_sql(cur) != norm_sql(prev):
                        info['change_turns'].append(t)

            for t in TARGETS:
                if any(x[0] == t for x in seq_excl):
                    continue
                if t in prefix_bad:
                    seq_excl.append((t, prefix_bad[t]))
                    continue
                if (seq, t) not in orc or (seq, t) not in ds:
                    seq_excl.append((t, 'R5_missing_oracle'))
                    continue
                if orc[(seq, t)]['answer'] != ds[(seq, t)]['answer']:
                    seq_excl.append((t, 'R5_answer_mismatch'))
                    continue
                if t not in sf:
                    seq_excl.append((t, 'R7_condition_untranslatable'))
                    continue

                u_facts, h_facts = [], []
                seen = set()
                pr_t = tl['parsed'][t]
                or_sigs_t = {s['sig']: s for s in (pr_t.get('structures') or [])
                             if s.get('kind') == 'OR'}
                or_sigs_prev = set()
                if t > 1:
                    pr_prev = tl['parsed'][t - 1]
                    or_sigs_prev = {s['sig'] for s in (pr_prev.get('structures') or [])
                                    if s.get('kind') == 'OR'}
                or_atom_keys = set()
                branch_triples = []
                for s in or_sigs_t.values():
                    for br in s.get('branches', []):
                        or_atom_keys.update(br)
                        bset = set()
                        for ak in br:
                            t3 = _norm_triple_v4(V3._fact_dict(ak))
                            if t3:
                                bset.add(t3)
                        if bset:
                            branch_triples.append(bset)
                if branch_triples:
                    common3 = set.intersection(*branch_triples)
                    some3 = set.union(*branch_triples)
                    branch_suppress = some3 - common3
                else:
                    branch_suppress = set()

                def topo_text(sig_rec):
                    n = sig_rec['n_branches']
                    groups = []
                    for i, br in enumerate(sig_rec.get('branches', []), 1):
                        parts = []
                        for ak in br:
                            d = V3._fact_dict(ak)
                            if d is None:
                                parts.append(ak)
                            elif d.get('kind') == 'complex':
                                parts.append('a matching-record linkage condition')
                            else:
                                rt = render_pred_v4(d)
                                if rt is None:
                                    return None
                                parts.append(rt)
                        groups.append(f'Group {i}: ' + ' and '.join(parts))
                    if None in groups:
                        return None
                    return (f'The filter conditions form {n} alternative groups; a row '
                            f'qualifies if it matches ANY ONE of the groups. '
                            + ' '.join(groups))

                topo_ok = True
                for sig, rec in or_sigs_t.items():
                    tt = topo_text(rec)
                    if tt is None:
                        topo_ok = False
                        break
                    if sig in or_sigs_prev:
                        h_facts.append({'kind': 'struct', 'key': f'struct:{sig[:24]}',
                                        'text': tt, 'event': 'inherited',
                                        'source_turn': -1})
                    else:
                        u_facts.append({'kind': 'struct', 'key': f'struct:{sig[:24]}',
                                        'text': tt, 'event': 'changed',
                                        'source_turn': t})
                if not topo_ok:
                    seq_excl.append((t, 'R7_condition_untranslatable'))
                    continue
                if not or_sigs_t and or_sigs_prev:
                    u_facts.append({'kind': 'struct', 'key': 'struct:topology',
                                    'text': ('The filter conditions no longer form '
                                             'alternative groups; all conditions must '
                                             'hold together'),
                                    'event': 'changed', 'source_turn': t})

                for r, evs in atoms_event_at(t):
                    key = r['atom']
                    if key in seen:
                        continue
                    seen.add(key)
                    d = V3._fact_dict(key)
                    ev_types = '+'.join(sorted({e[2] for e in evs}))
                    active_now = t in r['active_turns']
                    if key.startswith('predx:'):
                        if active_now and d is not None:
                            # col-col comparison rendered as a task condition
                            try:
                                node = sqlglot.parse_one(d.get('text', ''), read=DIALECT)
                                ttxt = cond_text(node, {}, 0)
                            except Exception:
                                ttxt = None
                            if ttxt is None:
                                seq_excl.append((t, 'R7_condition_untranslatable'))
                                break
                            u_facts.append({'kind': 'opaque', 'key': key,
                                            'text': f'The following condition must hold: {ttxt}',
                                            'event': ev_types, 'source_turn': t})
                    elif d is not None:
                        neg = (d.get('kind') == 'like' and
                               (str(d.get('col', '')).split('.')[-1].lower(),
                                str(d.get('value', ('', ''))[1])) in neglike_union)
                        rt = render_pred_v4(d)
                        if rt is None:
                            seq_excl.append((t, 'R7_condition_untranslatable'))
                            break
                        if neg:
                            rt = _invert_like_phrase(rt)
                            if rt is None:
                                seq_excl.append((t, 'R7_condition_untranslatable'))
                                break
                        if active_now:
                            u_facts.append({'kind': 'pred', 'key': key, 'text': rt,
                                            'event': ev_types, 'source_turn': t})
                        else:
                            dt = render_drop_v4(d)
                            if dt is None:
                                seq_excl.append((t, 'R7_condition_untranslatable'))
                                break
                            if neg:
                                dt = _invert_like_phrase(
                                    dt.replace('The requirement that ', '', 1))
                                if dt is None:
                                    seq_excl.append((t, 'R7_condition_untranslatable'))
                                    break
                                dt = 'The requirement that ' + dt
                            u_facts.append({'kind': 'pred_drop', 'key': key, 'text': dt,
                                            'event': ev_types, 'source_turn': t})
                if any(x[0] == t and x[1] == 'R7_condition_untranslatable' for x in seq_excl):
                    continue

                for r in atoms_active_inherited(t):
                    key = r['atom']
                    if key in seen or key.startswith('predx:'):
                        continue
                    if key in or_atom_keys:
                        continue
                    seen.add(key)
                    d = V3._fact_dict(key)
                    if d is None:
                        continue
                    rt = render_pred_v4(d)
                    neg = (d.get('kind') == 'like' and
                           (str(d.get('col', '')).split('.')[-1].lower(),
                            str(d.get('value', ('', ''))[1])) in neglike_union)
                    if rt is not None and neg:
                        rt = _invert_like_phrase(rt)
                    if rt is None:
                        seq_excl.append((t, 'R7_condition_untranslatable'))
                        break
                    last_t = max([e[0] for e in r['events'] if e[1]] or [r['first_turn']])
                    h_facts.append({'kind': 'pred', 'key': key, 'text': rt,
                                    'event': 'inherited', 'source_turn': last_t})
                if any(x[0] == t and x[1] == 'R7_condition_untranslatable' for x in seq_excl):
                    continue

                for fld in ('select', 'orderby', 'groupby', 'limit'):
                    cur = sf[t][fld]
                    prev = sf[t - 1][fld] if t > 1 else None
                    if norm_sql(cur) != norm_sql(prev):
                        if cur is None or cur == []:
                            txt = {'orderby': 'The results no longer need to be ordered',
                                   'groupby': 'The results no longer need to be grouped',
                                   'limit': 'The row-limit requirement no longer applies'}.get(fld)
                            if txt:
                                u_facts.append({'kind': 'struct', 'key': f'struct:{fld}',
                                                'text': txt, 'event': 'changed',
                                                'source_turn': t})
                        else:
                            u_facts.append({'kind': 'struct', 'key': f'struct:{fld}',
                                            'text': render_struct_v4(fld, cur),
                                            'event': 'changed' if t > 1 else 'initial',
                                            'source_turn': t})
                    else:
                        if cur is None or cur == []:
                            continue
                        info = stouch.get((fld, norm_sql(cur)))
                        last_touch = max([x for x in info['change_turns'] if x < t],
                                         default=info['first']) if info else 1
                        h_facts.append({'kind': 'struct', 'key': f'struct:{fld}',
                                        'text': render_struct_v4(fld, cur),
                                        'event': 'inherited', 'source_turn': last_touch})

                sup_t = V3.contain_filter_local(sup[t]) if hasattr(V3, 'contain_filter_local') \
                    else _contain_filter(sup[t])
                sup_prev = _contain_filter(sup[t - 1]) if t > 1 else set()
                first_sup = {}
                for k in range(1, t + 1):
                    for key in sup[k]:
                        first_sup.setdefault(key, k)
                for key in sorted(set(sup_t) - set(sup_prev)):
                    u_facts.append({'kind': 'opaque', 'key': key,
                                    'text': f'The following condition must hold: {sup_t[key]}',
                                    'event': 'introduced', 'source_turn': first_sup[key]})
                for key in sorted(set(sup_prev) - set(sup_t)):
                    dt = render_drop_old_fact(key, sup_prev)
                    if dt is None:
                        seq_excl.append((t, 'R7_condition_untranslatable'))
                        break
                    u_facts.append({'kind': 'opaque', 'key': key, 'text': dt,
                                    'event': 'dropped', 'source_turn': t})
                for key in sorted(set(sup_t) & set(sup_prev)):
                    if first_sup[key] > 1:
                        h_facts.append({'kind': 'opaque', 'key': key,
                                        'text': f'The following condition must hold: {sup_t[key]}',
                                        'event': 'inherited', 'source_turn': first_sup[key]})
                sup_text_all = ' '.join(sup_t.get(k, '') for k in sup_t)

                def _not_misplaced(f):
                    if f['kind'] != 'pred':
                        return True
                    if f['key'] in nested.get(t, set()) or f['key'] in or_atom_keys:
                        return False
                    d = V3._fact_dict(f['key'])
                    t3 = _norm_triple_v4(d)
                    if t3 is not None and t3 in branch_suppress:
                        return False
                    return True

                u_facts = [f for f in u_facts if _not_misplaced(f)]
                h_facts = [f for f in h_facts if _not_misplaced(f)]

                # reconcile canonical-form drift: a condition dropped and
                # re-introduced with the SAME task-level meaning at the same
                # turn is an UNCHANGED inherited fact, not U + contradiction
                defs = {}
                for f in u_facts:
                    if f['kind'] in ('pred', 'pred_drop'):
                        d = V3._fact_dict(f['key'])
                        t3 = _norm_triple_v4(d)
                        if t3:
                            defs.setdefault(t3, []).append(f)
                cancels = set()
                for t3, fs in defs.items():
                    kinds = {f['kind'] for f in fs}
                    if kinds == {'pred', 'pred_drop'} and len(fs) == 2:
                        cancels.add(t3)
                if cancels:
                    for t3 in cancels:
                        pair = defs[t3]
                        keep = [f for f in pair if f['kind'] == 'pred'][0]
                        d = V3._fact_dict(keep['key'])
                        h_facts.append({'kind': 'pred', 'key': keep['key'],
                                        'text': render_pred_v4(d),
                                        'event': 'reconciled_unchanged',
                                        'source_turn': -1})
                    u_facts = [f for f in u_facts
                               if not (f['kind'] in ('pred', 'pred_drop')
                                       and _norm_triple_v4(V3._fact_dict(f['key'])) in cancels)]

                if not u_facts:
                    seq_excl.append((t, 'R4_u_empty'))
                    continue
                if not h_facts:
                    seq_excl.append((t, 'R4_h_empty'))
                    continue

                u_sorted = sorted(u_facts, key=lambda f: (KIND_RANK[f['kind']], f['key']))
                h_sorted = sorted(h_facts, key=lambda f: (KIND_RANK[f['kind']], f['key']))
                inc_prompt = ds[(seq, t)]['prompt']

                def card(facts):
                    if not facts:
                        return None
                    return 'Additional current-task facts:\n' + \
                        '\n'.join('- ' + f['text'] for f in facts)

                card_u, card_h = card(u_sorted), card(h_sorted)
                union = u_sorted + h_sorted
                card_d = card(union)
                prefix_msgs = [{'role': 'system', 'content': 'FH_SYSTEM_PROMPT_PLACEHOLDER'}]
                for k in range(1, t):
                    prefix_msgs.append({'role': 'user', 'content': ds[(seq, k)]['prompt']})
                    prefix_msgs.append({'role': 'assistant',
                                        'content': log[(skey, k)]['raw_response']})
                suffix = {'A': inc_prompt,
                          'B': inc_prompt + '\n\n' + card_u,
                          'C': inc_prompt + '\n\n' + card_h,
                          'D': inc_prompt + '\n\n' + card_d}
                suffix_hash = {c: hashlib.sha256(v.encode('utf-8')).hexdigest()
                               for c, v in suffix.items()}
                material_rows.append({
                    'seq': seq, 'target_turn': t, 'domain': 'database',
                    'material_version': 'v4_task_level',
                    'incremental_prompt': inc_prompt,
                    'u_facts': u_sorted, 'h_facts': h_sorted,
                    'card_b': card_u, 'card_c': card_h, 'card_d': card_d,
                    'u_chars': len(card_u or ''), 'h_chars': len(card_h or ''),
                    'd_chars': len(card_d or ''),
                    'prefix_hash': csha(prefix_msgs),
                    'suffix_hash': suffix_hash,
                    'material_hash': csha({'seq': seq, 't': t, 'inc': inc_prompt,
                                           'B': card_u, 'C': card_h, 'D': card_d}),
                    'oracle_prompt': orc[(seq, t)]['prompt'],
                    'reference_answer': orc[(seq, t)]['answer'],
                    'evidence': [{'kind': f['kind'], 'key': f['key'], 'event': f['event'],
                                  'source_turn': f['source_turn']} for f in union],
                    'built_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                })

        for t, reason in seq_excl:
            excl_rows.append({'seq': seq, 'target_turn': t, 'domain': 'database',
                              'reason': reason})
        qualified = sorted([t for t in TARGETS
                            if not any(x[0] == t for x in seq_excl)])
        if qualified:
            cohort_rows.append({'seq': seq, 'domain': 'database',
                                'qualified_targets': qualified})

    with open(HERE / 'cohort_v4.jsonl', 'w') as f:
        for r in cohort_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(HERE / 'materials_v4.jsonl', 'w') as f:
        for r in material_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(HERE / 'exclusions_v4.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['seq', 'target_turn', 'domain', 'reason'])
        w.writeheader()
        for r in excl_rows:
            w.writerow(r)

    def fsha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    reason_counts = {}
    for r in excl_rows:
        reason_counts[r['reason']] = reason_counts.get(r['reason'], 0) + 1
    manifest = {
        'experiment_id_prefix': 'psi_v2',
        'material_version': 'v4_task_level',
        'built_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'inputs_sha256': {
            'dataset_v12': fsha(ROOT / 'data/dynaeval_dataset_v12.jsonl'),
            'dataset_v12_oracle': fsha(ROOT / 'data/dynaeval_dataset_v12_oracle.jsonl'),
            'fh_run1_log': fsha(ROOT / 'logs_test/state_pressure_v12/qwen3-8b/dynaeval_v12_full_history_run_1.jsonl'),
            'analysis_plan': fsha(HERE / 'analysis_plan.md'),
        },
        'counts': {
            'db_sequences_total': len(db_seqs),
            'sequences_with_qualified_targets': len(cohort_rows),
            'qualified_target_turns': len(material_rows),
            'excluded_targets': len(excl_rows),
            'exclusion_reasons': reason_counts,
            'planned_generations': len(material_rows) * 4,
        },
        'generation_config': {
            'temperature': 0.0, 'max_tokens': 4096, 'stream': False,
            'stop_after': None, 'thinking': 'provider_default',
            'top_p': 'not_sent', 'seed': 'not_sent', 'client_max_workers': 6,
        },
    }
    with open(HERE / 'manifest_v4.json', 'w') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps(manifest['counts'], ensure_ascii=False, indent=2))
    print(f'built in {time.time()-t0:.1f}s')

def _contain_filter(d):
    out = {}
    for k, v in d.items():
        body = k[5:]
        if any(k != o and body in o[5:] for o in d):
            continue
        out[k] = v
    return out

def _norm_triple_v4(d):
    if d is None or d.get('kind') == 'complex':
        return None
    col_raw = str(d.get('col', ''))
    txt = render_pred_v4(d)
    if txt is None:
        return None
    low = re.sub(r'\s+', '', txt.lower())
    col = col_raw.lower()
    if '.' in col:
        col = col.split('.')[-1]
    lowcol = re.sub(r'\s+', '', col)
    if low.startswith(lowcol):
        return (col, low[len(lowcol):])
    return (col, low)

if __name__ == '__main__':
    main()
