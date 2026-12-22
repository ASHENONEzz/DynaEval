#!/usr/bin/env python3
"""Database-domain GT construction from the dataset reference SQL.  (v2)

v2 fixes three semantic-loss bugs found in audit (all reproduced):
  1. AND/OR topology was flattened away: `x=1 AND y=2` and `x=1 OR y=2`
     produced identical atom sets. Multi-branch queries now additionally emit
     a structure atom (`struct:OR|Nbranches|~hash`, content-stable), so the
     boolean structure of the state is captured WITHOUT tagging predicates
     with branch indexes - a predicate that re-appears under a different
     branch structure still tracks as the same state version row.
  2. Aggregate arguments were dropped: `AVG(a)>10` and `AVG(b)>10` collided.
     Aggregates now keep their normalized argument list; an argument-free
     signature (`agg:AVG|>|45`) is exported separately for equivalence-risk
     annotation instead of silently merging the two atoms.
  3. Table qualifiers were lost: `a.x=1` and `b.x=1` collided. Columns now
     resolve through a per-scope alias map (FROM/JOIN aliases and CTE names
     -> table name); unqualified columns stay as-is. Both GT and model sides
     use the identical rules.

Opaque atoms (subqueries / CASE / non-whitelisted fragments) are kept
verbatim and are NEVER judged absent. The reference SQL defines the correct
per-turn predicate state; it is model-independent.
"""
from __future__ import annotations

import collections
import hashlib
import re
from fractions import Fraction

from common import (TURNS, load_fh_log, load_sqlglot, norm_number, scalar_str)

SIMPLE_OPS = {'eq': '=', 'neq': '!=', 'gt': '>', 'gte': '>=', 'lt': '<', 'lte': '<='}


def parse_sql(sqlglot, sql: str):
    for dialect in ('sqlite', 'mysql'):
        try:
            return sqlglot.parse_one(sql, read=dialect), dialect
        except Exception:
            continue
    return None, None


def _unwrap_parens(e):
    import sqlglot.expressions as ex
    while isinstance(e, ex.Paren):
        e = e.this
    return e


def _scope_alias_map(select_node) -> dict:
    """alias -> canonical table name for one SELECT scope (incl. CTE names)."""
    import sqlglot.expressions as ex
    amap: dict[str, str] = {}
    if select_node is None:
        return amap
    scope = select_node
    with_node = scope.args.get('with')
    if with_node is not None:
        for cte in with_node.expressions:
            amap[str(cte.alias)] = str(cte.alias)
    src = scope.args.get('from_') or scope.args.get('from')
    if src is None:
        return amap
    f = _unwrap_parens(src.this)
    if isinstance(f, ex.Table):
        amap.setdefault(str(f.name), str(f.name))
        if f.alias:
            amap[str(f.alias)] = str(f.name)
    elif isinstance(f, ex.Subquery):
        if f.alias:
            amap[str(f.alias)] = str(f.alias)
    for join in scope.args.get('joins', []) or []:
        jt = _unwrap_parens(join.this)
        if isinstance(jt, ex.Table):
            amap.setdefault(str(jt.name), str(jt.name))
            if jt.alias:
                amap[str(jt.alias)] = str(jt.name)
        elif isinstance(jt, ex.Subquery):
            if jt.alias:
                amap[str(jt.alias)] = str(jt.alias)
    return amap


def _own_select(node):
    """Nearest ancestor Select of a Where/Having condition node."""
    import sqlglot.expressions as ex
    cur = node
    while cur is not None:
        if isinstance(cur, ex.Select):
            return cur
        cur = cur.parent
    return None


def _col_name(e, amap) -> str:
    """Qualified, alias-resolved column reference (display/raw form)."""
    import sqlglot.expressions as ex
    e = _unwrap_parens(e)
    if isinstance(e, ex.Column):
        tbl = e.table or ''
        col = e.name
        if tbl:
            return f'{amap.get(tbl, tbl)}.{col}'
        return col
    if isinstance(e, ex.Cast):
        return _col_name(e.this, amap)
    if isinstance(e, (ex.Count, ex.Sum, ex.Avg, ex.Min, ex.Max)):
        args = []
        this = e.args.get('this')
        if this is None:
            args = ['*']
        elif isinstance(this, ex.Distinct):
            inner = this.expressions or []
            args = ['DISTINCT ' + ', '.join(_col_name(x, amap) for x in inner)]
        else:
            args = [_col_name(this, amap)]
        return f'{type(e).__name__.upper()}({", ".join(args)})'
    return e.sql(dialect='sqlite') if e is not None else ''


def _pred_raw_col(e, amap):
    """(table_or_empty, col_lower) identity of a column-ish expression.
    Aggregates keep their argument list; identifiers are casefolded because
    SQL identifiers are case-insensitive (provable equivalence)."""
    import sqlglot.expressions as ex
    e = _unwrap_parens(e)
    if isinstance(e, ex.Column):
        tbl = amap.get(e.table or '', e.table or '')
        return (tbl.lower(), e.name.lower())
    if isinstance(e, ex.Cast):
        return _pred_raw_col(e.this, amap)
    if isinstance(e, (ex.Count, ex.Sum, ex.Avg, ex.Min, ex.Max)):
        args = []
        this = e.args.get('this')
        if this is None:
            args = ['*']
        elif isinstance(this, ex.Distinct):
            inner = this.expressions or []
            args = ['distinct ' + ', '.join(_pred_raw_col(x, amap)[1] for x in inner)]
        else:
            rc = _pred_raw_col(this, amap)
            args.append(rc[1] if not rc[0] else f'{rc[0]}.{rc[1]}')
        return ('', f'{type(e).__name__.lower()}({", ".join(args)})')
    return ('', (e.sql(dialect='sqlite') if e is not None else '').lower())


def _lit_value(e):
    import sqlglot.expressions as ex
    e = _unwrap_parens(e)
    if isinstance(e, ex.Literal):
        s = e.this
        if e.is_string:
            return ('str', str(s))
        return ('num', norm_number(str(s)))
    if isinstance(e, ex.Boolean):
        return ('bool', bool(e.this))
    if isinstance(e, ex.Null):
        return ('null', None)
    if isinstance(e, ex.Neg):
        v = _lit_value(e.this)
        if v and v[0] == 'num' and v[1] is not None:
            f = Fraction(str(v[1])) if not isinstance(v[1], int) else v[1]
            return ('num', -f)
    return None


def _is_iso_date(s) -> bool:
    return bool(re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(s)))


def _interval_merge(conjs):
    """Merge >=/> with <=/< on the same column into between atoms.

    Numeric bounds merge exactly; ISO-date string bounds merge as dates.
    """
    ranges: dict[str, dict] = {}
    out = []
    for p in conjs:
        if p['kind'] in ('gt', 'gte', 'lt', 'lte'):
            col = p['col']
            v = p['value']
            ok_val = v is not None and v[0] == 'num' and v[1] is not None
            if not ok_val and v is not None and v[0] == 'str' and _is_iso_date(v[1]):
                ok_val = True
            if ok_val:
                r = ranges.setdefault(col, {})
                side = 'lo' if p['kind'] in ('gt', 'gte') else 'hi'
                if side in r:
                    out.append(p)
                    continue
                r[side] = v[1]
                r[side + '_closed'] = p['kind'] in ('gte', 'lte')
                continue
        out.append(p)
    for col, r in ranges.items():
        if 'lo' in r or 'hi' in r:
            out.append({'kind': 'between', 'col': col, 'lo': r.get('lo'),
                        'hi': r.get('hi'),
                        'lo_closed': r.get('lo_closed', False),
                        'hi_closed': r.get('hi_closed', False)})
    return out


def atom_key(p: dict, colkey=None) -> str:
    if p['kind'] == 'complex':
        return 'predx:' + p['text']
    col = colkey or p['col']
    if p['kind'] == 'between':
        lo = scalar_str(p['lo']) if p['lo'] is not None else '-inf'
        hi = scalar_str(p['hi']) if p['hi'] is not None else 'inf'
        return (f"pred:{col}|between|{'[' if p['lo_closed'] else '('}{lo},{hi}"
                f"{']' if p['hi_closed'] else ')'}")
    if p['kind'] == 'in':
        vals = ','.join(scalar_str(v) for v in p['values'])
        return f"pred:{col}|in|{{{vals}}}"
    if p['kind'] == 'isnull':
        return f"pred:{col}|is{'' if p['neg'] else ' not'} null"
    if p['kind'] == 'like':
        return f"pred:{col}|like|{p['value'][1]}"
    return f"pred:{col}|{SIMPLE_OPS[p['kind']]}|{scalar_str(p['value'][1])}"


def _conjunction_predicates(sqlglot, e, amap):
    import sqlglot.expressions as ex
    out = []
    stack = [e]
    while stack:
        cur = _unwrap_parens(stack.pop())
        if isinstance(cur, ex.And):
            stack.append(cur.this)
            stack.append(cur.expression)
            continue
        p = _single_predicate(sqlglot, cur, amap)
        if p is not None:
            out.append(p)
    return out


def _single_predicate(sqlglot, e, amap):
    import sqlglot.expressions as ex
    e = _unwrap_parens(e)
    p = None
    if isinstance(e, ex.EQ):
        p = _binop('eq', e, amap)
    elif isinstance(e, ex.NEQ):
        p = _binop('neq', e, amap)
    elif isinstance(e, ex.GT):
        p = _binop('gt', e, amap)
    elif isinstance(e, ex.GTE):
        p = _binop('gte', e, amap)
    elif isinstance(e, ex.LT):
        p = _binop('lt', e, amap)
    elif isinstance(e, ex.LTE):
        p = _binop('lte', e, amap)
    elif isinstance(e, ex.Between):
        p = _between_pred(e, amap)
    elif isinstance(e, ex.In):
        p = _in_pred(e, amap)
    elif isinstance(e, ex.Is):
        p = _is_pred(e, amap)
    elif isinstance(e, (ex.Like, ex.ILike)):
        p = _like_pred(e, amap)
    elif isinstance(e, ex.Not):
        inner = _single_predicate(sqlglot, e.this, amap)
        if inner and inner['kind'] in ('eq',):
            p = {'kind': 'neq', 'col': inner['col'], 'value': inner['value'],
                 'raw': inner.get('raw')}
    if p is None:
        return None
    if 'raw' not in p:
        rexpr = _raw_col_expr(e)
        if rexpr is not None:
            p['raw'] = _pred_raw_col(rexpr, amap)
    return p


def _raw_col_expr(e):
    import sqlglot.expressions as ex
    if isinstance(e, ex.Between):
        return e.this
    if isinstance(e, ex.In):
        return e.this
    if isinstance(e, ex.Is):
        return e.this
    if isinstance(e, (ex.Like, ex.ILike)):
        return e.this
    return None


def _between_pred(e, amap):
    import sqlglot.expressions as ex
    col = _col_name(e.this, amap)
    lo = _lit_value(e.args.get('low'))
    hi = _lit_value(e.args.get('high'))
    if col and lo and hi and lo[0] == 'num' and hi[0] == 'num':
        return {'kind': 'between', 'col': col, 'lo': lo[1], 'hi': hi[1],
                'lo_closed': True, 'hi_closed': True, 'raw': _pred_raw_col(e.this, amap)}
    return None


def _in_pred(e, amap):
    import sqlglot.expressions as ex
    col = _col_name(e.this, amap)
    vals = [_lit_value(x) for x in e.args.get('expressions', [])]
    if col and vals and all(v is not None for v in vals):
        return {'kind': 'in', 'col': col, 'values': [v for v in vals],
                'raw': _pred_raw_col(e.this, amap)}
    return None


def _is_pred(e, amap):
    import sqlglot.expressions as ex
    col = _col_name(e.this, amap)
    neg = isinstance(e.expression, ex.Not)
    return {'kind': 'isnull', 'col': col, 'neg': neg,
            'raw': _pred_raw_col(e.this, amap)}


def _like_pred(e, amap):
    import sqlglot.expressions as ex
    col = _col_name(e.this, amap)
    v = _lit_value(e.expression)
    if col and v:
        return {'kind': 'like', 'col': col, 'value': v,
                'raw': _pred_raw_col(e.this, amap)}
    return None


def _single_predicate_old(sqlglot, e, amap):
    import sqlglot.expressions as ex
    e = _unwrap_parens(e)
    if isinstance(e, ex.EQ):
        return _binop('eq', e, amap)
    if isinstance(e, ex.NEQ):
        return _binop('neq', e, amap)
    if isinstance(e, ex.GT):
        return _binop('gt', e, amap)
    if isinstance(e, ex.GTE):
        return _binop('gte', e, amap)
    if isinstance(e, ex.LT):
        return _binop('lt', e, amap)
    if isinstance(e, ex.LTE):
        return _binop('lte', e, amap)
    if isinstance(e, ex.Between):
        col = _col_name(e.this, amap)
        lo = _lit_value(e.args.get('low'))
        hi = _lit_value(e.args.get('high'))
        if col and lo and hi and lo[0] == 'num' and hi[0] == 'num':
            return {'kind': 'between', 'col': col, 'lo': lo[1], 'hi': hi[1],
                    'lo_closed': True, 'hi_closed': True}
        return None
    if isinstance(e, ex.In):
        col = _col_name(e.this, amap)
        vals = [_lit_value(x) for x in e.args.get('expressions', [])]
        if col and vals and all(v is not None for v in vals):
            return {'kind': 'in', 'col': col, 'values': [v for v in vals]}
        return None
    if isinstance(e, ex.Is):
        col = _col_name(e.this, amap)
        neg = isinstance(e.expression, ex.Not)
        return {'kind': 'isnull', 'col': col, 'neg': neg}
    if isinstance(e, (ex.Like, ex.ILike)):
        col = _col_name(e.this, amap)
        v = _lit_value(e.expression)
        if col and v:
            return {'kind': 'like', 'col': col, 'value': v}
        return None
    if isinstance(e, ex.Not):
        inner = _single_predicate(sqlglot, e.this, amap)
        if inner and inner['kind'] in ('eq',):
            return {'kind': 'neq', 'col': inner['col'], 'value': inner['value']}
        return None
    return None


def _binop(kind, e, amap):
    import re as _re
    left, right = e.this, e.expression
    lv, rv = _lit_value(left), _lit_value(right)
    col_expr = left if rv is not None else right
    val = rv if rv is not None else lv
    col_text = col_expr.sql(dialect='sqlite') if col_expr is not None else ''
    m = _re.match(r"strftime\('%Y',\s*([A-Za-z_][\w.]*)\)", col_text, _re.IGNORECASE)
    if m and val and (val[0] == 'num' or (val[0] == 'str' and str(val[1]).isdigit())):
        yr = int(str(val[1]))
        raw = m.group(1)
        tbl, _, colname = raw.rpartition('.')
        if tbl:
            base_col = f'{amap.get(tbl, tbl)}.{colname}'
        else:
            base_col = colname
        return {'kind': 'between', 'col': base_col, 'lo': f'{yr}-01-01',
                'hi': f'{yr + 1}-01-01', 'lo_closed': True, 'hi_closed': False,
                'raw': ('', base_col.lower())}
    if rv is not None and lv is None:
        col = _col_name(left, amap)
        if col:
            return {'kind': kind, 'col': col, 'value': rv,
                    'raw': _pred_raw_col(left, amap)}
    if lv is not None and rv is None:
        col = _col_name(right, amap)
        if col:
            flipped = {'eq': 'eq', 'neq': 'neq', 'gt': 'lt', 'gte': 'lte',
                       'lt': 'gt', 'lte': 'gte'}[kind]
            return {'kind': flipped, 'col': col, 'value': lv,
                    'raw': _pred_raw_col(right, amap)}
    return None


def _dnf_branches(sqlglot, node, amap):
    """Top-level OR -> list of branches; each branch is a list of atom dicts.

    Nested OR under AND falls through to an opaque atom (fail closed).
    """
    import sqlglot.expressions as ex
    node = _unwrap_parens(node)
    if isinstance(node, ex.Or):
        return (_dnf_branches(sqlglot, node.this, amap) +
                _dnf_branches(sqlglot, node.expression, amap))
    if isinstance(node, ex.And):
        return [_interval_merge(_conjunction_predicates(sqlglot, node, amap))]
    p = _single_predicate(sqlglot, node, amap)
    if p is not None:
        return [_interval_merge([p])]
    return [[{'kind': 'complex',
              'text': node.sql(dialect='sqlite') if node is not None else ''}]]


def _normalize_branches(branches):
    """Content-stable branch ordering (GT and model sides agree regardless of
    the textual order of OR branches). Predicates themselves are NOT tagged:
    the boolean topology is carried by a separate structure atom instead, so
    a predicate that re-appears under a different branch structure still
    tracks as the same state version."""
    def br_key(br):
        return tuple(sorted(atom_key(p) for p in br))
    return sorted(branches, key=br_key)


def extract_where_atoms(sqlglot, tree) -> tuple:
    """Collect predicates from every WHERE/HAVING with per-scope alias maps.

    Column-identity rule (per condition node, before keys are built):
      - identifiers are casefolded (SQL identifiers are case-insensitive);
      - a column name is written qualified (`table.col`) only when that name
        appears under two or more DIFFERENT table qualifiers in the same
        condition; otherwise the bare column name is the key. This keeps a
        bare column and its newly-qualified form (after a JOIN appears) in
        the SAME version row while still separating a.x from b.x.

    Structures (multi-branch OR, UNION) are recorded separately and are NOT
    part of the state matching set: an unequal structure hash alone never
    counts as a state failure.

    Returns (simple_atoms, opaque_atoms, agg_equiv, structures, branches, ok).
    """
    import sqlglot.expressions as ex
    simple, opaque, agg_equiv, structures = set(), set(), set(), []
    all_branches = []
    col_tables: dict[str, set] = {}
    nodes = [w.this for w in tree.find_all(ex.Where)] + \
            [h.this for h in tree.find_all(ex.Having)]
    for node in nodes:
        amap = _scope_alias_map(_own_select(node))
        branches = _normalize_branches(_dnf_branches(sqlglot, node, amap))
        # ---- column-identity decision for this condition
        # Ambiguity = the same column name appears under TWO OR MORE distinct
        # NON-EMPTY table qualifiers within this condition. The final bare/
        # qualified choice is made at SEQUENCE level (see parse_ref_sqls);
        # here we only record raw identities.
        # keys keep the qualified form for qualified columns and the bare form
        # for bare columns; bare<->qualified equivalence is applied at sequence
        # level (parse_ref_sqls builds the closure with _alias_closure).
        colkeys: dict[tuple, str] = {}
        for br in branches:
            for p in br:
                if p.get('raw') is not None:
                    tbl, col = p['raw']
                    colkeys[p['raw']] = f'{tbl}.{col}' if tbl else col
        # ---- branch structure records
        if len(branches) > 1:
            br_keys = [sorted(atom_key(p, colkeys.get(p.get('raw'))
                                        if p['kind'] != 'complex' else None,
                                        ) if p['kind'] != 'complex'
                              else atom_key(p)
                              for p in br) for br in branches]
            struct_sig = ';'.join(','.join(k) for k in br_keys)
            h = hashlib.md5(struct_sig.encode()).hexdigest()[:8]
            structures.append({'kind': 'OR', 'n_branches': len(branches),
                               'sig': f'struct:OR|{len(branches)}branches|~{h}',
                               'branches': br_keys})
        all_branches.append([[atom_key(p, colkeys.get(p.get('raw'))
                                        if p['kind'] != 'complex' else None)
                              if p['kind'] != 'complex' else atom_key(p)
                              for p in br] for br in branches])
        for br in branches:
            for p in br:
                if p['kind'] == 'complex':
                    opaque.add(atom_key(p))
                else:
                    ck = colkeys.get(p.get('raw'), p['col'])
                    simple.add(atom_key(p, ck))
                    if p.get('raw') and p['raw'][0]:
                        col_tables.setdefault(p['raw'][1], set()).add(p['raw'][0])
                    m = re.match(r'(count|sum|avg|min|max)\(', ck)
                    if m:
                        sig = m.group(1).upper()
                        if p['kind'] == 'between':
                            lo = scalar_str(p['lo']) if p['lo'] is not None else '-inf'
                            hi = scalar_str(p['hi']) if p['hi'] is not None else 'inf'
                            val = (f"{'[' if p['lo_closed'] else '('}{lo},{hi}"
                                   f"{']' if p['hi_closed'] else ')'}")
                            agg_equiv.add(f'agg:{sig}|between|{val}')
                        elif p['kind'] in SIMPLE_OPS:
                            agg_equiv.add(f'agg:{sig}|{SIMPLE_OPS[p["kind"]]}|'
                                          f'{scalar_str(p["value"][1])}')
    # ---- UNION structure: a UNION with >=2 leaf SELECTs is a parallel
    # branch combination; record it (never used for matching).
    unions = list(tree.find_all(ex.Union))
    if unions:
        def count_leaves(u):
            import sqlglot.expressions as ex2
            if isinstance(u, ex2.Union):
                return count_leaves(u.this) + count_leaves(u.expression)
            return 1
        for u in unions:
            n = count_leaves(u)
            branches_u = [sorted(a for br in b for a in br)
                          for b in all_branches]
            struct_sig = ';'.join(','.join(k) for k in branches_u)
            h = hashlib.md5(struct_sig.encode()).hexdigest()[:8]
            structures.append({'kind': 'UNION', 'n_branches': n,
                               'sig': f'struct:UNION|{n}branches|~{h}',
                               'branches': branches_u})
    return simple, opaque, agg_equiv, structures, all_branches, col_tables, True


def _alias_closure(atoms: set, col_tables: dict, table_for: dict) -> set:
    """Bare<->qualified equivalence closure.

    For a column whose SEQUENCE-level qualifier set contains exactly one
    table, the bare key and that single qualified key denote the same column
    (356: a bare `connection` and `b.connection` after a JOIN appear).  For a
    column with two or more qualifiers (a.x vs b.x) the qualified keys stay
    distinct and never alias to the bare key.  `table_for` maps the bare
    column name to its set of qualifying tables at sequence level.
    """
    out = set(atoms)
    for a in atoms:
        if not a.startswith('pred:'):
            continue
        body = a[5:]
        parts = body.split('|', 1)
        col, rest = parts[0], parts[1] if len(parts) > 1 else ''
        if '.' in col:
            tbl, _, bare = col.partition('.')
            tbls = table_for.get(bare, set())
            if tbls == {tbl}:
                out.add(f'pred:{bare}|{rest}')
        else:
            tbls = table_for.get(col, set())
            if len(tbls) == 1:
                t = next(iter(tbls))
                out.add(f'pred:{t}.{col}|{rest}')
    return out


def _canonical_atoms(closure: set, table_for: dict) -> set:
    """Canonical row keys: a single-qualifier column is written BARE (so a
    bare/qualified turn-to-turn change stays one version row); a column with
    two or more qualifiers keeps its qualified keys, and an ambiguous bare
    key in such a column is dropped only if it is an alias artifact (the
    closure keeps it; simple never contains a bare key for a multi-table
    column unless the raw SQL really used one - such raw bare uses are kept
    verbatim as their own row)."""
    out = set()
    for a in closure:
        if not a.startswith('pred:'):
            out.add(a)
            continue
        body = a[5:]
        parts = body.split('|', 1)
        if len(parts) < 2:
            out.add(a)
            continue
        col, rest = parts
        if '.' in col:
            tbl, _, bare = col.partition('.')
            if table_for.get(bare, set()) == {tbl}:
                continue  # bare twin is the canonical row key
            out.add(a)
        else:
            out.add(a)
    return out


def parse_ref_sqls(log: dict, seq: str):
    """Two passes: parse every turn, collect the sequence-level column->tables
    map, then attach the bare<->qualified closure per turn. Rows built later
    match atoms against the closure so a bare column and its single-table
    qualified form stay one version row (356) while multi-qualified columns
    stay distinct (a.x vs b.x)."""
    sqlglot = load_sqlglot()
    seq_tables: dict[str, set] = {}
    drafts = {}
    for t in TURNS:
        row = log[(seq, t)]
        ref = str(row['reference_answer']).strip()
        tree, dialect = parse_sql(sqlglot, ref)
        if tree is None:
            drafts[t] = {'status': 'parse_failed', 'ref': ref}
            continue
        try:
            simple, opaque, agg_equiv, structures, branches, col_tables, ok = \
                extract_where_atoms(sqlglot, tree)
        except Exception as exc:
            drafts[t] = {'status': 'extract_error', 'error': str(exc)[:200],
                         'ref': ref}
            continue
        for col, tbls in col_tables.items():
            seq_tables.setdefault(col, set()).update(tbls)
        drafts[t] = {'status': 'ok', 'simple': set(simple), 'opaque': set(opaque),
                     'agg_equiv': set(agg_equiv), 'structures': structures,
                     'branches': branches, 'dialect': dialect}
    out = {}
    for t in TURNS:
        d = drafts[t]
        if d['status'] != 'ok':
            out[t] = d
            continue
        closure = _alias_closure(d['simple'], {}, seq_tables)
        out[t] = {'status': 'ok', 'simple': sorted(d['simple']),
                  'closure': sorted(closure), 'opaque': sorted(d['opaque']),
                  'agg_equiv': sorted(d['agg_equiv']),
                  'structures': d['structures'], 'branches': d['branches'],
                  'seq_tables': seq_tables, 'dialect': d['dialect']}
    return out, seq_tables


def build_db_timeline(log: dict, seq: str, parsed):
    first_seen: dict[str, int] = {}
    active = {}
    rows = {}
    seq_tables = {}
    for t in TURNS:
        if isinstance(parsed.get(t), dict) and parsed[t].get('seq_tables'):
            seq_tables = parsed[t]['seq_tables']
            break
    table_for = dict(seq_tables)
    for t in TURNS:
        info = parsed.get(t, {})
        atoms = (_canonical_atoms(
            set(info.get('closure') or info.get('simple') or []), table_for)
            if info.get('status') == 'ok' else set())
        for a in sorted(atoms):
            if a not in first_seen:
                first_seen[a] = t
                rows[a] = {'atom': a, 'first_turn': t, 'events': [],
                           'active_turns': []}
            if not active.get(a):
                if rows[a]['events'] and rows[a]['events'][-1][1] is False:
                    rows[a]['events'].append([t, True, 'reactivated'])
                else:
                    rows[a]['events'].append([t, True, 'introduced'])
            rows[a]['active_turns'].append(t)
            active[a] = True
        for a in list(active):
            if active[a] and a not in atoms:
                active[a] = False
                rows[a]['events'].append([t, False, 'dropped'])
    ordered = [rows[a] for a in sorted(rows, key=lambda a: (rows[a]['first_turn'], a))]
    return ordered, first_seen


def locate_sources(log: dict, seq: str, ordered_rows):
    prompts = {t: log[(seq, t)]['prompt'] for t in TURNS}
    for row in ordered_rows:
        atom = row['atom'].split('@')[0]
        if atom.startswith('predx:'):
            row['source'] = {'turn': row['first_turn'], 'mode': 'opaque_atom'}
            continue
        body = atom[len('pred:'):] if atom.startswith('pred:') else atom
        parts = body.split('|')
        col = parts[0] if parts else ''
        val = parts[-1].strip('{}[]()')
        hits = []
        for t in [row['first_turn']]:
            p = prompts[t]
            idx = p.find(val) if val and not val.startswith('-') else -1
            if idx >= 0:
                start = p.rfind('\n', 0, idx) + 1
                end = p.find('\n', idx)
                end = len(p) if end < 0 else end
                sent_start = max([p.rfind('.', 0, idx), p.rfind(';', 0, idx),
                                  p.rfind('?', 0, idx), start]) + 1
                sent_end = min([x for x in (p.find('.', idx), p.find(';', idx),
                                            p.find('\n', idx)) if x > 0] or [len(p)])
                hits.append({'turn': t, 'start': sent_start, 'end': sent_end,
                             'text': p[sent_start:sent_end]})
                break
        if hits:
            row['source'] = {'turn': hits[0]['turn'], 'mode': 'located',
                             'text': hits[0]['text']}
        else:
            row['source'] = {'turn': row['first_turn'], 'mode': 'implicit_or_rewritten'}
    return ordered_rows


def run_db_gt(log: dict):
    seqs = sorted({s for s, _ in log}, key=lambda x: int(x))
    db_seqs = [s for s in seqs if log[(s, 1)]['domain'] == 'database']
    timelines, failures = {}, {}
    for s in db_seqs:
        parsed, seq_tables = parse_ref_sqls(log, s)
        bad = {t: info for t, info in parsed.items() if info['status'] != 'ok'}
        if bad:
            failures[s] = {str(t): {'status': i['status'],
                                    'error': i.get('error', '')} for t, i in bad.items()}
        ordered, _ = build_db_timeline(log, s, parsed)
        ordered = locate_sources(log, s, ordered)
        timelines[s] = {'rows': ordered, 'parsed': parsed,
                        'seq_tables': seq_tables}
    return timelines, failures


if __name__ == '__main__':
    log = load_fh_log()
    timelines, failures = run_db_gt(log)
    import collections
    stats = collections.Counter()
    for s, tl in timelines.items():
        for t, info in tl['parsed'].items():
            stats[(info['status'],)] += 1
    print('parse status counts:', dict(stats))
    print('sequences with failures:', len(failures))
    for s in list(failures)[:10]:
        print(' ', s, failures[s])
    ex = timelines['348']
    for row in ex['rows']:
        print(row['atom'], '| first', row['first_turn'], '| events',
              [(e[0], e[2]) for e in row['events']])
