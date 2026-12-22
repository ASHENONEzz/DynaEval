#!/usr/bin/env python3
"""Materials builder for the partial-state-injection experiment (5.4, database domain).

Offline, deterministic, read-only on sources. Produces:
  cohort.jsonl      one row per sequence with qualified target turns
  materials.jsonl   one row per qualified (seq, target_turn): U/H facts, cards, hashes
  exclusions.csv    one row per excluded (seq, target_turn) with reason
  manifest.json     input hashes, tool hashes, config, counts

U/H partition (pre-registered in analysis_plan.md):
  E_t = predicate atoms + query-structure facts parsed from the turn-t reference SQL.
  U   = facts with a defining event at turn t (introduced/dropped/reactivated/changed);
        deletions phrased as "no longer applies".
  H   = facts active at t whose last-touching turn < t.
  Common background (schema, opaque join plumbing, current request) is shared context
  and never a card fact. Same fact text is verbatim-identical across B/C/D.
"""
import ast as _ast
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / 'analysis/partial_state_injection/qwen3-8b'
HH = ROOT / 'analysis/history_state_heatmap'
sys.path.insert(0, str(HH))
sys.path.insert(0, str(ROOT / 'analysis/fh_state_attribution/local_deps'))
sys.path.insert(0, str(ROOT / 'scripts'))

from common import load_fh_log, TURNS, LOCAL_DEPS  # noqa: E402
sys.path.insert(0, str(LOCAL_DEPS))
import db_gt as dbgt  # noqa: E402
import sqlglot  # noqa: E402
import sqlglot.expressions as ex  # noqa: E402

TARGETS = (8, 9, 10)
EXCL_ALL = {211, 378, 191, 233, 236, 246, 253, 77, 94, 370, 434, 436}
EXCL_QWEN = {384, 525}
KNOWN_EXCL = EXCL_ALL | EXCL_QWEN

# ------------------------------------------------ atom-key -> predicate dict recorder
_ORIG_ATOM_KEY = dbgt.atom_key
_KEY2DICT = {}

def _recording_atom_key(p, colkey=None):
    k = _ORIG_ATOM_KEY(p, colkey)
    if k not in _KEY2DICT:
        _KEY2DICT[k] = p
    return k

dbgt.atom_key = _recording_atom_key

def norm_ws(s):
    return re.sub(r'\s+', ' ', s or '').strip()

def csha(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()

def norm_sql(x):
    """Normalization for CHANGE COMPARISON only (kills reserialization noise)."""
    def n(v):
        if v is None:
            return None
        if isinstance(v, list):
            return json.dumps([n(i) for i in v], ensure_ascii=False)
        if isinstance(v, tuple):
            return (v[0], n(v[1]))
        return re.sub(r'[\s"\';]+', '', str(v).lower())
    if isinstance(x, list):
        out = []
        for item in x:
            if isinstance(item, tuple) and len(item) == 2:
                out.append([n(item[0]), bool(item[1])])
            else:
                out.append(n(item))
        return json.dumps(out, ensure_ascii=False)
    return n(x)

# ------------------------------------------------ fact rendering
OP_PHRASE = {
    'eq': 'must be exactly',
    'neq': 'must NOT be',
    'gt': 'must be strictly greater than',
    'gte': 'must be at least',
    'lt': 'must be strictly less than',
    'lte': 'must be at most',
}
KIND_RANK = {'pred': 0, 'pred_drop': 1, 'struct': 2, 'opaque': 3}

_NUM_RE = re.compile(r'^-?\d+(\.\d+)?$')
_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}')
_KEY_OPS = ('between', 'in', 'like', '>=', '<=', '!=', '=', '>', '<')

def _render_val(s):
    s = s.strip()
    if _NUM_RE.match(s) or _DATE_RE.match(s):
        return s
    return "'" + s + "'"

def parse_atom_key(key):
    """Deterministic fallback: parse an atom key back into a predicate dict.

    Needed because alias-closure variants are derived by string manipulation
    and never pass through atom_key (no recorded dict).
    """
    if not key.startswith('pred:'):
        return None
    body = key[5:]
    if body.endswith('|is not null'):
        return {'kind': 'isnull', 'col': body[:-12], 'neg': True}
    if body.endswith('|is null'):
        return {'kind': 'isnull', 'col': body[:-8], 'neg': False}
    if '|' not in body:
        return None
    col, rest = body.split('|', 1)
    for op in _KEY_OPS:
        if rest == op or rest.startswith(op + '|'):
            val = '' if rest == op else rest[len(op) + 1:]
            if op == 'between':
                lo_c, hi_c = val[0], val[-1]
                mid = val[1:-1]
                lo, hi = mid.split(',', 1) if ',' in mid else (mid, '')
                return {'kind': 'between', 'col': col,
                        'lo': ('num', lo.strip() or None), 'hi': ('num', hi.strip() or None),
                        'lo_closed': lo_c == '[', 'hi_closed': hi_c == ']'}
            if op == 'in':
                try:
                    items = sorted(_ast.literal_eval(val.strip()))
                except Exception:
                    return None
                return {'kind': 'in', 'col': col, 'values': list(items)}
            if op == 'like':
                return {'kind': 'like', 'col': col, 'value': ('str', val)}
            return {'kind': {'=': 'eq', '!=': 'neq', '>': 'gt', '>=': 'gte',
                             '<': 'lt', '<=': 'lte'}[op], 'col': col,
                    'value': ('auto', val)}
    return None

UNRENDERED = []

def _norm_triple(d):
    """Normalized (column, predicate-render) triple for branch matching."""
    if d is None or d.get('kind') == 'complex':
        return None
    raw_col = str(d.get('col', ''))
    txt = render_pred(d)
    if txt.startswith(raw_col):
        pred = txt[len(raw_col):]
    else:
        pred = txt
    pred = re.sub(r'\s+', '', pred.lower())
    col = raw_col.lower()
    if '.' in col:
        col = col.split('.')[-1]
    return (col, pred)

def _fact_dict(key):
    """Dict lookup with deterministic key-parser fallback."""
    d = _KEY2DICT.get(key)
    if d is not None:
        return d
    d = parse_atom_key(key)
    if d is None:
        UNRENDERED.append(key)
    return d

def scalar_render(v):
    if isinstance(v, tuple):
        kind, val = v[0], v[1]
        if kind == 'str':
            return "'" + str(val) + "'"
        if kind == 'auto':
            return _render_val(str(val))
        return str(val)
    return str(v)

def render_pred(p):
    kind = p['kind']
    col = str(p['col'])
    if kind == 'between':
        lo = scalar_render(p['lo']) if p['lo'] is not None else '-inf'
        hi = scalar_render(p['hi']) if p['hi'] is not None else '+inf'
        lob = '[' if p['lo_closed'] else '('
        hib = ']' if p['hi_closed'] else ')'
        return f"{col} must lie in the range {lob}{lo}, {hi}{hib}"
    if kind == 'in':
        vals = ', '.join(scalar_render(v) for v in p['values'])
        return f"{col} must be one of: {vals}"
    if kind == 'isnull':
        return f"{col} must be NULL" if not p['neg'] else f"{col} must NOT be NULL"
    if kind == 'like':
        return f"{col} must match the pattern '{p['value'][1]}'"
    op = OP_PHRASE.get(kind, kind)
    return f"{col} {op} {scalar_render(p['value'])}"

def render_drop(p):
    kind = p['kind']
    col = str(p['col'])
    if kind == 'between':
        return f"The range condition on {col} no longer applies"
    if kind == 'in':
        return f"The restricted-value condition on {col} no longer applies"
    if kind == 'isnull':
        return f"The null-check condition on {col} no longer applies"
    if kind == 'like':
        return f"The pattern condition on {col} no longer applies"
    return (f"The condition on {col} ({OP_PHRASE.get(kind, kind)} "
            f"{scalar_render(p['value'])}) no longer applies")

STRUCT_LABEL = {'select': 'output columns', 'orderby': 'row ordering',
                'groupby': 'grouping', 'limit': 'row limit'}

def render_struct(field, cur):
    if field == 'select':
        items = [i for i in cur.split('|') if i]
        return f"The query must return: {', '.join(items)}"
    if field == 'orderby':
        parts = [f"{e} ({'descending' if d else 'ascending'})" for e, d in cur]
        return "Results must be ordered by " + ', then '.join(parts)
    if field == 'groupby':
        return "Results must be grouped by " + ', '.join(cur)
    if field == 'limit':
        return f"Return at most {cur} row(s)"
    raise ValueError(field)

# ------------------------------------------------ structure facts from reference SQL

def struct_facts(sql):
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
    proj = [e.sql(dialect=dia) for e in sel.expressions]
    lim = sel.args.get('limit')
    limit_v = lim.expression.sql(dialect=dia) if lim else None
    ob = sel.args.get('order')
    orderby = [(o.this.sql(dialect=dia), bool(o.args.get('desc'))) for o in ob.expressions] if ob else None
    gb = sel.args.get('group')
    groupby = [g.sql(dialect=dia) for g in gb.expressions] if gb else None
    return {'select': '|'.join(proj), 'limit': limit_v,
            'orderby': orderby, 'groupby': groupby}

# ------------------------------------------------ supplemental opaque extraction
#
# db_gt's _conjunction_predicates silently drops top-level conjuncts that
# _single_predicate cannot parse (EXISTS(...), nested OR, arithmetic
# comparisons). Those are real filter conditions (e.g. "has at least one
# recorded member" as EXISTS). We collect them verbatim as supplemental
# opaque facts so E_t stays complete (fail-closed coverage).

def supplemental_keys(sqlglot, sql):
    """Returns (supplemental_keys, nested_atom_keys).

    - supplemental_keys: top-level conjuncts that are unparseable OR contain
      subqueries -> verbatim condition facts (EXISTS / IN-subquery / nested OR).
    - nested_atom_keys: atom keys produced INSIDE subquery scopes; they must
      never appear as standalone card facts (their enclosing verbatim fact
      carries them; a standalone rendering would misstate row-level scope).
    """
    node, dia = None, None
    for d in ('sqlite', 'mysql'):
        try:
            node = sqlglot.parse_one(sql, read=d)
            dia = d
            break
        except Exception:
            continue
    if node is None:
        return None, None
    keys, nested = set(), set()

    def collect_nested(sel):
        """Atoms inside a subquery scope (recursively)."""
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

    # top-level condition nodes: WHERE/HAVING of the outermost statement,
    # plus each union branch; CTE-scoped selects are NOT top-level.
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
            if has_sub:
                keys.add('supx:' + re.sub(r'\s+', ' ', cur.sql(dialect=dia)).strip())
                for sub in cur.find_all(ex.Select):
                    collect_nested(sub)
            elif p is None:
                keys.add('supx:' + re.sub(r'\s+', ' ', cur.sql(dialect=dia)).strip())
    return keys, nested

# ------------------------------------------------ main build

def main():
    HERE.mkdir(parents=True, exist_ok=True)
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
            # reference SQL + structure facts + supplemental opaque across all turns
            sf, sup, nested, bad_turn = {}, {}, {}, None
            for t in TURNS:
                pr = tl['parsed'].get(t)
                if pr is None or pr.get('status') != 'ok':
                    bad_turn = t
                    break
                ref = log[(skey, t)].get('reference') or ds[(seq, t)]['answer']
                f = struct_facts(ref)
                if f is None:
                    bad_turn = t
                    break
                sf[t] = f
                sk, nk = supplemental_keys(sqlglot, ref)
                if sk is None:
                    bad_turn = t
                    break
                sup[t] = sk
                nested[t] = nk or set()

            if bad_turn is not None:
                seq_excl = [(t, 'R3_refsql_unparseable') for t in TARGETS if t >= bad_turn]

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
                out = []
                for r in rows:
                    evs = [e for e in r['events'] if e[0] == t]
                    if evs:
                        out.append((r, evs))
                return out

            def atoms_active_inherited(t):
                out = []
                for r in rows:
                    if r['atom'].startswith('predx:'):
                        continue
                    if t in r['active_turns'] and not any(e[0] == t for e in r['events']):
                        out.append(r)
                return out

            # structure version table: (field, norm_value) -> change turns
            stouch = {}
            for t in range(1, max(sf) + 1):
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

                u_facts, h_facts = [], []
                seen = set()
                pr_t = tl['parsed'][t]
                # OR-topology: from structures records (kind='OR'), not from
                # len(branches) which counts condition NODES, not DNF branches.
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
                            t3 = _norm_triple(_fact_dict(ak))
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
                        d = _KEY2DICT.get(ak)
                        if d is None:
                            parts.append(ak)
                        elif d.get('kind') == 'complex':
                            parts.append(f"condition (verbatim): {d.get('text', '')}")
                        else:
                            parts.append(render_pred(d))
                        groups.append(f"Group {i}: " + ' and '.join(parts))
                    return (f"The filter conditions form {n} alternative groups; a row "
                            f"qualifies if it matches ANY ONE of the groups. "
                            + ' '.join(groups))

                for sig, rec in or_sigs_t.items():
                    if sig in or_sigs_prev:
                        h_facts.append({'kind': 'struct', 'key': f'struct:{sig[:24]}',
                                        'text': topo_text(rec), 'event': 'inherited',
                                        'source_turn': -1})
                    else:
                        u_facts.append({'kind': 'struct', 'key': f'struct:{sig[:24]}',
                                        'text': topo_text(rec), 'event': 'changed',
                                        'source_turn': t})
                if not or_sigs_t and or_sigs_prev:
                    u_facts.append({'kind': 'struct', 'key': 'struct:topology',
                                    'text': ("The filter conditions no longer form "
                                             "alternative groups; all conditions must "
                                             "hold together"),
                                    'event': 'changed', 'source_turn': t})

                for r, evs in atoms_event_at(t):
                    key = r['atom']
                    if key in seen:
                        continue
                    seen.add(key)
                    d = _fact_dict(key)
                    ev_types = '+'.join(sorted({e[2] for e in evs}))
                    active_now = t in r['active_turns']
                    if key.startswith('predx:'):
                        if active_now and d is not None:
                            u_facts.append({'kind': 'opaque', 'key': key,
                                            'text': f"The query must include the condition (verbatim): {d.get('text', '')}",
                                            'event': ev_types, 'source_turn': t})
                        # dropped opaque plumbing: standing-query change, no card fact
                    elif active_now and d is not None:
                        u_facts.append({'kind': 'pred', 'key': key,
                                        'text': render_pred(d),
                                        'event': ev_types, 'source_turn': t})
                    elif d is not None:
                        u_facts.append({'kind': 'pred_drop', 'key': key,
                                        'text': render_drop(d),
                                        'event': ev_types, 'source_turn': t})

                for r in atoms_active_inherited(t):
                    key = r['atom']
                    if key in seen or key.startswith('predx:'):
                        continue
                    if key in or_atom_keys:
                        continue  # already fully described by the topology fact
                    seen.add(key)
                    d = _fact_dict(key)
                    if d is None:
                        continue
                    last_t = max([e[0] for e in r['events'] if e[1]] or [r['first_turn']])
                    h_facts.append({'kind': 'pred', 'key': key,
                                    'text': render_pred(d),
                                    'event': 'inherited', 'source_turn': last_t})

                # structure facts at t
                for fld in ('select', 'orderby', 'groupby', 'limit'):
                    cur = sf[t][fld]
                    prev = sf[t - 1][fld] if t > 1 else None
                    if norm_sql(cur) != norm_sql(prev):
                        if cur is None or cur == []:
                            txt = {('orderby'): "The results no longer need to be ordered",
                                   ('groupby'): "The results no longer need to be grouped",
                                   ('limit'): "The row-limit requirement no longer applies"}.get(fld)
                            if txt:
                                u_facts.append({'kind': 'struct', 'key': f'struct:{fld}',
                                                'text': txt, 'event': 'changed',
                                                'source_turn': t})
                        else:
                            u_facts.append({'kind': 'struct', 'key': f'struct:{fld}',
                                            'text': render_struct(fld, cur),
                                            'event': 'changed' if t > 1 else 'initial',
                                            'source_turn': t})
                    else:
                        if cur is None or cur == []:
                            continue
                        info = stouch.get((fld, norm_sql(cur)))
                        last_touch = max([x for x in info['change_turns'] if x < t],
                                         default=info['first']) if info else 1
                        h_facts.append({'kind': 'struct', 'key': f'struct:{fld}',
                                        'text': render_struct(fld, cur),
                                        'event': 'inherited', 'source_turn': last_touch})

                # supplemental opaque facts (EXISTS / nested-OR / unparsed conjuncts)
                def contain_filter(keys):
                    """Drop keys whose verbatim text is contained in another key."""
                    out = set()
                    for k in keys:
                        if any(k != o and k[5:] in o[5:] for o in keys):
                            continue
                        out.add(k)
                    return out

                sup_t = contain_filter(sup[t])
                sup_prev = contain_filter(sup[t - 1]) if t > 1 else set()
                first_sup = {}
                for k in range(1, t + 1):
                    for key in sup[k]:
                        first_sup.setdefault(key, k)
                sup_introduced = sorted(sup_t - sup_prev) if t > 1 else []
                sup_dropped = sorted(sup_prev - sup_t) if t > 1 else []
                for key in sup_introduced:
                    u_facts.append({'kind': 'opaque', 'key': key,
                                    'text': f"The query must include the condition (verbatim): {key[5:]}",
                                    'event': 'introduced', 'source_turn': first_sup[key]})
                for key in sup_dropped:
                    u_facts.append({'kind': 'opaque', 'key': key,
                                    'text': f"The condition (verbatim) {key[5:]} no longer applies",
                                    'event': 'dropped', 'source_turn': t})
                for key in sorted(sup_t & sup_prev):
                    if first_sup[key] > 1:
                        h_facts.append({'kind': 'opaque', 'key': key,
                                        'text': f"The query must include the condition (verbatim): {key[5:]}",
                                        'event': 'inherited', 'source_turn': first_sup[key]})
                    # standing context when first_sup == 1 (original query plumbing)
                # suppress predx fragments nested inside supplemental verbatim facts
                sup_text_all = ' '.join(sup_t)

                def nested_in_sup(key):
                    d = _KEY2DICT.get(key)
                    return bool(d and d.get('text') and d['text'] in sup_text_all)

                u_facts = [f for f in u_facts
                           if not (f['kind'] == 'opaque'
                                   and f['key'].startswith('predx:')
                                   and nested_in_sup(f['key']))]
                # suppress subquery-scope atoms: their enclosing verbatim fact
                # carries them; standalone rendering would misstate the scope
                nested_t = nested.get(t, set())
                def _not_misplaced(f):
                    if f['kind'] != 'pred':
                        return True
                    if f['key'] in nested_t or f['key'] in or_atom_keys:
                        return False
                    d = _fact_dict(f['key'])
                    t3 = _norm_triple(d)
                    if t3 is not None and t3 in branch_suppress:
                        return False  # branch-scoped: topology fact describes it
                    return True
                u_facts = [f for f in u_facts if _not_misplaced(f)]
                h_facts = [f for f in h_facts if _not_misplaced(f)]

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
                prefix_hash = csha(prefix_msgs)
                suffix = {'A': inc_prompt,
                          'B': inc_prompt + '\n\n' + card_u,
                          'C': inc_prompt + '\n\n' + card_h,
                          'D': inc_prompt + '\n\n' + card_d}
                suffix_hash = {c: hashlib.sha256(v.encode('utf-8')).hexdigest()
                               for c, v in suffix.items()}
                material_rows.append({
                    'seq': seq, 'target_turn': t, 'domain': 'database',
                    'incremental_prompt': inc_prompt,
                    'u_facts': u_sorted, 'h_facts': h_sorted,
                    'card_b': card_u, 'card_c': card_h, 'card_d': card_d,
                    'u_chars': len(card_u or ''), 'h_chars': len(card_h or ''),
                    'd_chars': len(card_d or ''),
                    'prefix_hash': prefix_hash,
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

    with open(HERE / 'cohort.jsonl', 'w') as f:
        for r in cohort_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(HERE / 'materials.jsonl', 'w') as f:
        for r in material_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(HERE / 'exclusions.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['seq', 'target_turn', 'domain', 'reason'])
        w.writeheader()
        for r in excl_rows:
            w.writerow(r)

    def fsha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    inputs = {
        'dataset_v12': fsha(ROOT / 'data/dynaeval_dataset_v12.jsonl'),
        'dataset_v12_oracle': fsha(ROOT / 'data/dynaeval_dataset_v12_oracle.jsonl'),
        'fh_run1_log': fsha(ROOT / 'logs_test/state_pressure_v12/qwen3-8b/dynaeval_v12_full_history_run_1.jsonl'),
        'eval_results_fh_run1': fsha(ROOT / 'results_test/state_pressure_v12/qwen3-8b/eval_results_fh_run_1.jsonl'),
        'analysis_plan': fsha(HERE / 'analysis_plan.md'),
        'tools': {n: fsha(HH / n) for n in ('gt_replay.py', 'update_lang.py', 'db_gt.py', 'common.py')},
    }
    reason_counts = {}
    for r in excl_rows:
        reason_counts[r['reason']] = reason_counts.get(r['reason'], 0) + 1
    manifest = {
        'experiment_id_prefix': 'psi_v1',
        'built_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'inputs_sha256': inputs,
        'counts': {
            'db_sequences_total': len(db_seqs),
            'sequences_with_qualified_targets': len(cohort_rows),
            'qualified_target_turns': len(material_rows),
            'excluded_targets': len(excl_rows),
            'exclusion_reasons': reason_counts,
            'planned_generations': len(material_rows) * 4,
        },
        'api_model': 'qwen3-8b',
        'base_url': 'http://localhost:8000/v1',
        'generation_config': {
            'temperature': 0.0, 'max_tokens': 4096, 'stream': False,
            'stop_after': None, 'thinking': 'provider_default',
            'top_p': 'not_sent', 'seed': 'not_sent',
            'client_max_workers': 6,
        },
    }
    with open(HERE / 'manifest.json', 'w') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps(manifest['counts'], ensure_ascii=False, indent=2))
    if UNRENDERED:
        print('WARNING unrendered atom keys:', sorted(set(UNRENDERED))[:10])
    print(f'built in {time.time()-t0:.1f}s')

if __name__ == '__main__':
    main()
