#!/usr/bin/env python3
"""RAS panel v7: model-side observed provenance on the v7 GT basis.

Evidence layers
  tier-1 (expr family): expression decomposition of the model's own stated
    k-term sums.  The model total (sum-coef, sum-const) is compared with the
    GT totals: equality of the coef class places all coefficient components
    at their GT provenance sources (version_match); inequality places them
    at adopted_no_match; same for the constant class.  A total equal to an
    EARLIER turn's GT total is stale-state evidence.
  tier-2: the v6 terminal ledger's binding evidence (version_match / stale /
    adopted_no_match / declared / undeterminable), with matched-version
    sources recomputed under the v7 rules (T1 origin via the problem
    statement, min-establishing turn for re-established values).

Output: ras_panel_v7.json (M matrix on the included-seq subset, coverage
bar, deviation metrics vs the subset G) + the dual-panel figure.
"""
import json, sys, re, collections
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = str(Path(__file__).resolve().parents[2])
AGG = ROOT + '/analysis/history_state_heatmap/full_output/agg_math'
TURN_N = 11

from common import load_fh_log, TURNS
from gt_replay import replay_sequence, build_rows
from math_source import visible_text
from gt_provenance import parse_expr_sum, terms_total

TURN_N = 11
log = load_fh_log()
math_seqs = sorted({s for (s, t) in log if log[(s, t)]['domain'] == 'math'},
                   key=int)

gp = json.load(open(AGG + '/gt_provenance.json'))
v7rows = json.load(open(AGG + '/gt_v7_rows.json'))
term = {}
for l in open(AGG + '/terminal_ledger.jsonl'):
    r = json.loads(l)
    term[(r['seq'], r['turn'], r['slot'])] = r

# ---------------- tier-2 arbitrary-value source lookup ----------------
src_lookup = {}
for s in math_seqs:
    if s in gp and gp[s]['family'] == 'expr':
        continue
    prompts = {t: log[(s, t)]['prompt'] for t in TURNS}
    rp = replay_sequence(prompts)
    rows = build_rows(rp, prompts)
    by_slot = collections.defaultdict(list)
    for r in rows:
        by_slot[r['slot']].append(r)
    lookup = {}
    for k, rws in by_slot.items():
        first = min(rws, key=lambda r: r['first_turn'])
        fv = first['value']
        vals = {}
        for r in rws:
            if isinstance(r['value'], tuple):
                vals.setdefault(r['value'], []).append(r['first_turn'])
        lookup[k] = {'first_value': fv, 'by_value': vals}
    src_lookup[s] = lookup

def tier2_source(s, slot, value, t):
    lk = src_lookup.get(s, {}).get(slot)
    if lk is None:
        return None
    v = value
    if isinstance(v, str):
        try:
            v = eval(v, {'Fraction': Fraction, '__builtins__': {}})
        except Exception:
            return None
    if not (isinstance(v, tuple) and v and v[0] == 'num'):
        return None
    turns = lk['by_value'].get(v, [])
    cands = [tt for tt in turns if tt <= t]
    if not cands:
        return None
    if v == lk['first_value']:
        # initial value content: source = T1 when it hits the T1 statement
        p1 = log[(s, 1)]['prompt']
        sval = str(v[1])
        if re.search(r'(?<![\w.])' + re.escape(sval) + r'(?![\w.])',
                     p1.lower()) or re.search(
                r'(?<![\w.])-\s?' + re.escape(sval) + r'(?![\w.])',
                p1.lower()):
            return 1
        return min(cands)
    return min(cands)

# ---------------- tier-1 expression decomposition ----------------
SLOT_MAP = {
    'coefficient_first_term': 'term1_coef',
    'constant_first_term': 'term1_const',
    'coefficient_second_term': 'term2_coef',
    'constant_second_term': 'term2_const',
    'coefficient_third_term': 'term3_coef',
    'constant_third_term': 'term3_const',
}

def comps_at(s, t):
    """GT component values at turn t for a tier-1 seq."""
    c = gp[s]['components'].get(str(t), {})
    out = {}
    for k, v in c.items():
        try:
            out[k] = Fraction(v)
        except Exception:
            pass
    return out

def prov_at(s, t):
    return {k: pv[t - 1] for k, pv in gp[s]['provenance'].items()}

def model_sums(raw):
    """k-term sums stated in the response (k-expressions, not equations)."""
    vis = raw.split('</think>')[-1] if '</think>' in raw else raw
    sums = []
    for chunk in re.findall(r'\$([^$]+)\$', vis):
        terms = parse_expr_sum(chunk)
        if terms and len(terms) >= 2 and any(c != 0 for c, _ in terms):
            sums.append(terms)
    # plain-text totals like '9k + 18' outside latex; reject matches that
    # start an equation ('6k = 6' is an equation, not a stated total)
    for m in re.finditer(r'(?<![\w.])(-?\d+)\s*\*?\s*k\s*'
                         r'(?:([+-])\s*(\d+))?', vis):
        tail = vis[m.end():m.end() + 4]
        if tail.lstrip().startswith('='):
            continue
        coef = Fraction(m.group(1)) if m.group(1) not in ('', '+', '-') else \
            (Fraction(1) if m.group(1) != '-' else Fraction(-1))
        cst = Fraction(0)
        if m.group(2):
            cst = Fraction(m.group(3)) * (1 if m.group(2) == '+' else -1)
        sums.append([(coef, cst)])
    return sums

M = [[0.0] * TURN_N for _ in range(TURN_N)]
bar = {st: [0.0] * TURN_N for st in
       ('version_matched', 'no_match', 'declared', 'undeterminable')}
decomp_log = []
K_t_mass = [0.0] * TURN_N

# ---- tier-1 seqs: decomposition channel (expr family only)
t1_seqs = [s for s in gp if gp[s]['family'] == 'expr']
for s in t1_seqs:
    turns_d = gp[s]['provenance']
    keys = sorted(turns_d.keys())
    gt_totals = {}
    for t in range(1, TURN_N + 1):
        c = comps_at(s, t)
        if not c:
            continue
        coef = sum(v for k, v in c.items() if k.endswith('_coef'))
        cst = sum(v for k, v in c.items() if k.endswith('_const'))
        gt_totals[t] = (coef, cst)
    raw_by_t = {t: log[(s, t)]['raw_response'] for t in TURNS}
    for t in range(1, TURN_N + 1):
        comps = comps_at(s, t)
        if not comps:
            continue
        K = len(comps)
        w = 1.0 / K
        sums = model_sums(raw_by_t[t])
        total = None
        if sums:
            total = terms_total(sums[-1])
        placed = False
        if total is not None and t in gt_totals:
            gc, gk = gt_totals[t]
            mc, mk = total
            prov = prov_at(s, t)
            if (mc, mk) == (gc, gk):
                for k in comps:
                    src = prov.get(k)
                    if src:
                        M[src - 1][t - 1] += w
                bar['version_matched'][t - 1] += 1.0
                placed = True
            else:
                stale_t = [tt for tt, g in gt_totals.items()
                           if tt < t and g == (mc, mk)]
                if stale_t:
                    # whole-state staleness: place at the earlier sources
                    st = stale_t[-1]
                    prov_s = prov_at(s, st)
                    for k in comps:
                        src = prov_s.get(k)
                        if src:
                            M[src - 1][t - 1] += w
                    bar['version_matched'][t - 1] += 1.0
                    decomp_log.append({'seq': s, 'turn': t,
                                       'kind': 'stale_state',
                                       'stale_of': st,
                                       'model_total': str((mc, mk))})
                    placed = True
                else:
                    # class-wise attribution
                    for k in comps:
                        cls_ok = (mc == gc) if k.endswith('_coef') \
                            else (mk == gk)
                        if cls_ok:
                            src = prov.get(k)
                            if src:
                                M[src - 1][t - 1] += w
                        # no_match: mass to the no_match bar, not the matrix
                    ncoef = sum(1 for k in comps if k.endswith('_coef'))
                    nconst = K - ncoef
                    if mc != gc:
                        bar['no_match'][t - 1] += w * ncoef / K
                    if mk != gk:
                        bar['no_match'][t - 1] += w * nconst / K
                    if mc == gc:
                        bar['version_matched'][t - 1] += w * ncoef / K
                    if mk == gk:
                        bar['version_matched'][t - 1] += w * nconst / K
                    decomp_log.append({'seq': s, 'turn': t,
                                       'kind': 'class_split',
                                       'model_total': str((mc, mk)),
                                       'gt_total': str((gc, gk))})
                    placed = True
        if not placed:
            bar['undeterminable'][t - 1] += 1.0
        K_t_mass[t - 1] += 1.0

# ---- tier-2 seqs: v6 evidence remapped to v7 sources
v6_seqs = sorted({r['seq'] for r in term.values()})
for s in v6_seqs:
    if s in gp and gp[s]['family'] == 'expr':
        continue
    by_t = collections.defaultdict(list)
    for (ss, t, k), r in term.items():
        if ss == s:
            by_t[t].append(r)
    for t in range(1, TURN_N + 1):
        rs = by_t.get(t, [])
        rs = [r for r in rs if r['slot'] != '__none__']
        if not rs:
            continue
        K = rs[0].get('K') or len(rs)
        if K <= 0:
            continue
        w = 1.0 / K
        for r in rs:
            code = r['terminal']
            if code in ('version_match', 'version_match_stale',
                        'version_match_ambiguous'):
                src = tier2_source(s, r['slot'], r.get('value'), t)
                if src:
                    M[src - 1][t - 1] += w
                bar['version_matched'][t - 1] += w
            elif code == 'adopted_no_match':
                bar['no_match'][t - 1] += w
            elif code == 'declared_only':
                bar['declared'][t - 1] += w
            else:
                bar['undeterminable'][t - 1] += w
        K_t_mass[t - 1] += 1.0

# ---------------- subset GT panel (same seq universe) ----------------
evid_seqs = set(t1_seqs) | set(v6_seqs)
G = [[0.0] * TURN_N for _ in range(TURN_N)]
Nsub = [0] * TURN_N
for s in evid_seqs:
    srows = [r for r in v7rows if r['seq'] == s]
    by_t = collections.defaultdict(list)
    for r in srows:
        by_t[r['turn']].append(r)
    for t in range(1, TURN_N + 1):
        rs = by_t.get(t, [])
        if not rs:
            continue
        # tier-1 seqs: use canonical components as the slot universe
        if s in gp:
            comps = comps_at(s, t)
            prov = prov_at(s, t)
            K = len(comps)
            if K == 0:
                continue
            Nsub[t - 1] += 1
            for k, v in comps.items():
                src = prov.get(k)
                if src:
                    G[src - 1][t - 1] += 1.0 / K
            continue
        K = len(rs)
        Nsub[t - 1] += 1
        for r in rs:
            if r['source']:
                G[r['source'] - 1][t - 1] += 1.0 / K

# ---------------- deviation metrics ----------------
def col(m, t):
    tot = sum(m[i][t] for i in range(TURN_N))
    if tot <= 0:
        return None
    return [m[i][t] / tot for i in range(TURN_N)]

dev = []
for t in range(1, TURN_N + 1):
    pg, pm = col(G, t - 1), col(M, t - 1)
    if pg is None or pm is None:
        dev.append(None)
        continue
    l1 = sum(abs(a - b) for a, b in zip(pg, pm))
    dev.append(round(l1, 3))

out = {
    'G_subset': [[round(x, 4) for x in row] for row in G],
    'M': [[round(x, 4) for x in row] for row in M],
    'N_sub_per_turn': Nsub,
    'coverage_bar_share': {st: [round(bar[st][t] / K_t_mass[t], 3)
                                if K_t_mass[t] else None
                                for t in range(TURN_N)]
                           for st in bar},
    'L1_deviation_per_turn': dev,
    'decomposition_log': decomp_log[:40],
    'evidence_seqs': len(evid_seqs),
}
json.dump(out, open(AGG + '/ras_panel_v7.json', 'w'), indent=1)
print('evidence seqs:', len(evid_seqs), '(tier1:', len(t1_seqs),
      '| tier2:', len(v6_seqs) - sum(1 for s in v6_seqs if s in gp), ')')
print('L1 deviation per turn:', dev)
print('coverage bar (share of seq-turns):')
for st in bar:
    print(f'  {st:16s}', [round(bar[st][t] / K_t_mass[t], 3)
                          if K_t_mass[t] else None for t in range(TURN_N)])
print('M col sums:', [round(sum(M[i][t] for i in range(TURN_N)), 2)
                      for t in range(TURN_N)])
print('G col sums:', [round(sum(G[i][t] for i in range(TURN_N)), 2)
                      for t in range(TURN_N)])
print('decomposition events:', len(decomp_log))
for d in decomp_log[:8]:
    print('  ', d)
