#!/usr/bin/env python3
"""Code-domain response-side extraction: declared text + AST literal evidence.

applied_code labels come from parsing the final code block with Python's ast:
literal constants (numbers/strings/lists), default parameter values and
comparisons. Only literal presence in functional positions is used; comments
and docstrings never contribute. A GT value absent from parsed code is judged
0 only when a code block parsed cleanly and the answer is complete; failures
stay null. Equivalent-implementation risk is disclosed and audited against
is_correct downstream. Scores are not read here.
"""
from __future__ import annotations

import ast
import re

from math_extract import strip_think, align_slot, ASSIGN
from update_lang import extract_values

FENCE = re.compile(r'```(?:python|py)?[ \t]*\r?\n(.*?)```', re.S)
HIST_CTXT = re.compile(
    r'\b(previously|formerly|used to|old value|the old|was|were|remove[d]?|'
    r'revert(ed)?|no longer|instead of|earlier|originally)\b', re.I)


def extract_code_block(raw: str):
    text = strip_think(raw)
    blocks = [b for b in FENCE.findall(text) if b.strip()]
    code_blocks = []
    for b in blocks:
        if re.search(r'\b(?:def |class |import |return\b|[a-zA-Z_]+\s*=\s*\[)', b):
            code_blocks.append(b)
    return code_blocks, text


def collect_ast_literals(code: str):
    """Literals in functional positions + function defaults; None if unparsable."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    lits = []

    def walk(node, in_docstring_check=True):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Expr) and isinstance(child.value, ast.Constant) \
                    and isinstance(child.value.value, str):
                continue  # docstring
            if isinstance(child, ast.Constant):
                v = child.value
                if isinstance(v, bool):
                    lits.append(('bool', v))
                elif isinstance(v, int):
                    lits.append(('num', v))
                elif isinstance(v, float):
                    lits.append(('num', v))
                elif isinstance(v, str):
                    lits.append(('str', v))
            elif isinstance(child, ast.List):
                try:
                    vals = ast.literal_eval(child)
                    lits.append(('list', str(vals).replace(' ', '')))
                except (ValueError, SyntaxError):
                    pass
            walk(child)

    walk(tree)
    defaults = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
                if isinstance(d, ast.Constant):
                    defaults.append(d.value)
                elif isinstance(d, ast.List):
                    try:
                        defaults.append(str(ast.literal_eval(d)).replace(' ', ''))
                    except (ValueError, SyntaxError):
                        pass
    return {'literals': lits, 'defaults': defaults}


def extract_code_declarations(raw: str, finish_reason: str, slot_keys):
    """Declared text evidence + AST applied evidence for one code response."""
    out = {'declarations': [], 'status': 'ok', 'reason': None,
           'code_literals': None, 'code_defaults': None, 'n_code_blocks': 0}
    if finish_reason not in ('stop', 'client_final_stop'):
        out['status'] = 'incomplete'
        out['reason'] = f'finish_reason={finish_reason}'
    if raw.count('<think>') != raw.count('</think>'):
        out['status'] = 'incomplete'
        out['reason'] = 'unclosed_think'
    text = strip_think(raw)
    for m in ASSIGN.finditer(text):
        phrase = m.group('phrase').strip()
        if phrase.startswith('def') or phrase.startswith('```'):
            continue
        vals = extract_values(m.group('val'))
        if not vals:
            continue
        ctx = text[max(0, m.start() - 90):m.end()]
        role = 'historical' if HIST_CTXT.search(ctx) else 'declared'
        out['declarations'].append({'phrase': phrase[:60],
                                    'slot': align_slot(phrase, slot_keys),
                                    'value': vals[0]['value'], 'role': role,
                                    'start': m.start(), 'end': m.end(),
                                    'text': m.group(0)[:120]})
    code_blocks, _ = extract_code_block(raw)
    out['n_code_blocks'] = len(code_blocks)
    if code_blocks:
        info = collect_ast_literals(code_blocks[-1])
        if info is None:
            if out['status'] == 'ok':
                out['status'] = 'code_parse_failed'
                out['reason'] = 'final code block did not parse'
        else:
            out['code_literals'] = info['literals']
            out['code_defaults'] = [str(d) for d in info['defaults']]
    return out
