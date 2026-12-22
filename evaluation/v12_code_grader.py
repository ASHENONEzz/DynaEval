"""Task-contract routing and deterministic Python OJ for DynaEval v12.

Only the current v12 prompt(s) and reference are used.  No external tests and
no LLM judge are involved.  A reference implementation must execute on at
least ``MIN_VALID_TESTS`` distinct generated inputs before an item is accepted
as OJ-valid.
"""

from __future__ import annotations

import ast
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import threading
import warnings
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Optional


MIN_VALID_TESTS = 10
MAX_GENERATED_TESTS = 320
MAX_VALID_TESTS = 80
MAX_SOURCE_BYTES = 200_000
MAX_AST_NODES = 20_000
MAX_PROCESS_OUTPUT_BYTES = 1024 * 1024


@dataclass(frozen=True)
class StaticConstraints:
    banned_calls: tuple[str, ...] = ()
    required_helpers: tuple[str, ...] = ()
    require_loop: bool = False
    forbid_loop: bool = False
    require_recursion: bool = False
    forbid_recursion: bool = False
    forbid_len_empty_check: bool = False


@dataclass(frozen=True)
class CodeTaskContract:
    kind: str
    source: str
    required_function: Optional[str]
    constraints: StaticConstraints
    valid: bool
    problem: str = ""
    wrapper_signature: str = ""
    assignment_name: str = ""


@dataclass(frozen=True)
class ReferencePlan:
    valid: bool
    method: str
    detail: str
    function_name: Optional[str]
    reference_code: str
    tests: tuple[dict[str, Any], ...]
    expected: tuple[dict[str, Any], ...]
    constraints: StaticConstraints
    kind: str = "implementation"
    wrapper_signature: str = ""


@dataclass(frozen=True)
class OJGrade:
    correct: bool
    method: str
    detail: str


_IMPLEMENTATION_RE = re.compile(
    r"\b(?:write|implement|define|create|provide|modify|update|replace|refactor|rename)\b"
    r"[\s\S]{0,100}?\b(?:python\s+)?(?:function|method|implementation|code)\b"
    r"|\bcomplete\s+(?:python\s+)?code\b"
    r"|\boutput\s+the\s+complete\s+`?[A-Za-z_]\w*`?\s+function\b"
    r"|\b(?:implement|write|define|provide)\s+`?[A-Za-z_]\w*`?\s*\("
    r"|\b(?:i|we)\s+need\s+(?:a\s+)?(?:python\s+)?function\b"
    r"|\bfunction\s+signature\s*:\s*(?:from\s+typing[^\n]{0,120})?\s*def\s+[A-Za-z_]\w*\s*\("
    r"|(?:^|\n)\s*(?:async\s+)?def\s+[A-Za-z_]\w*\s*\("
    r"|\b(?:python\s+)?function\s+`?[A-Za-z_]\w*`?\s*\(",
    flags=re.IGNORECASE | re.MULTILINE,
)
_IMPLEMENTATION_DIRECTIVE_RE = re.compile(
    r"\b(?:write|implement|define|create|provide|modify|update|replace|refactor|rename)\b"
    r"[\s\S]{0,100}?\b(?:python\s+)?(?:function|method|implementation|code)\b"
    r"|\bcomplete\s+(?:python\s+)?code\b"
    r"|\boutput\s+the\s+complete\s+`?[A-Za-z_]\w*`?\s+function\b"
    r"|\b(?:implement|write|define|provide)\s+`?[A-Za-z_]\w*`?\s*\("
    r"|\b(?:i|we)\s+need\s+(?:a\s+)?(?:python\s+)?function\b"
    r"|\bfunction\s+signature\s*:\s*(?:from\s+typing[^\n]{0,120})?\s*def\s+[A-Za-z_]\w*\s*\(",
    flags=re.IGNORECASE,
)
_DIRECT_IMPLEMENTATION_RE = re.compile(
    r"^\s*(?:please\s+|kindly\s+)?(?:write|implement|define|create|provide|modify|update|replace|refactor|rename)\b"
    r"[\s\S]{0,180}?\b(?:python\s+)?(?:function|method|implementation|code)\b"
    r"|^\s*(?:i|we)\s+(?:want|need|would\s+like)\s+to\s+"
    r"(?:write|implement|define|create|modify|update|replace|refactor)\b"
    r"[\s\S]{0,180}?\b(?:python\s+)?(?:function|method|implementation|code)\b",
    flags=re.IGNORECASE,
)
_BODY_RE = re.compile(
    r"\b(?:write|provide|supply|return)\s+(?:only\s+|just\s+)?(?:the\s+)?function\s+body\b"
    r"|\bwrite\s+the\s+body\s+of\s+(?:a\s+)?(?:python\s+)?function\b"
    r"|\bcode\s+that\s+goes\s+inside\s+(?:this|the)\s+function\b"
    r"|\bwrite\s+just\s+the\s+code\s+that\s+goes\s+inside\b"
    r"|\bdo\s+not\s+include\s+(?:the\s+)?`?def`?\s+(?:line|statement)\b"
    r"|\bcode\s+snippet\b[\s\S]{0,160}\balready\s+defined\s+in\s+the\s+local\s+scope\b",
    flags=re.IGNORECASE,
)
_ASSIGNMENT_RE = re.compile(
    r"\bdefines?\s+(?:a\s+)?single\s+variable\s+`?([A-Za-z_]\w*)`?"
    r"|\bprovide\s+only\s+(?:the\s+)?`?([A-Za-z_]\w*)`?\s+variable\s+assignment\b",
    flags=re.IGNORECASE,
)
_CONCRETE_EXECUTION_RE = re.compile(
    r"\bfor\s+(?:the\s+)?(?:concrete|specific)\s+input\b"
    r"|\bfor\s+this\s+test\s+case\b"
    r"|\btest\s+it\s+(?:on|with)\b|\bplease\s+test\s+with\b"
    r"|\blet'?s\s+(?:test|use|set|analy[sz]e)\b"
    r"|\blet'?s\s+start\s+with\s+(?:the\s+)?(?:example|initial|input)\b"
    r"|\bsuppose\s+we\s+have\s+(?:the\s+)?(?:initial\s+)?input\b"
    r"|\binitial\s+(?:configuration|scenario|input)\b[\s\S]{0,180}\b(?:input|set\s+to|is\s+['\"\[({0-9-])"
    r"|\bcurrently\b[\s\S]{0,220}\b(?:evaluate|input|input_string|set\s+to)\b"
    r"|\busing\s+the\s+function\s+defined\s+below\s*,?\s*compute\s+the\s+output\b"
    r"|\bcompute\s+the\s+output\s+for\s+the\s+input\b"
    r"|#\s*target\s+execution\s*:"
    r"|\binput_[A-Za-z_]\w*\s+(?:is\s+)?set\s+to\b",
    flags=re.IGNORECASE,
)
_FORCE_EVALUATION_RE = re.compile(
    r"\btest\s+it\s+(?:on|with)\b|\bplease\s+test\s+with\b"
    r"|\blet'?s\s+(?:test|set|analy[sz]e|evaluate|calculate|compute|solve|find)\b"
    r"|\blet'?s\s+use\s+`?[A-Za-z_]\w*`?\s*="
    r"|\bfor\s+this\s+test\s+case\b"
    r"|\bcurrently\b[\s\S]{0,160}\bevaluate\b"
    r"|\bevaluate\s+the\s+following\s+function\s+for\s+the\s+input\b"
    r"|\bcompute\s+the\s+output\s+for\s+the\s+input\b"
    r"|\busing\s+the\s+function\s+defined\s+below\s*,?\s*compute\s+the\s+output\b"
    r"|\bplease\s+(?:evaluate|calculate|compute|solve)\b"
    r"|\bplease\s+solve\b[\s\S]{0,180}\bfor\s+the\s+input\b"
    r"|\bfor\s+(?:the\s+)?(?:this\s+|current\s+|initial\s+)?scenario\b[\s\S]{0,260}\b(?:input|string|list|value|parameter|configuration|evaluate)\b"
    r"|\bfor\s+this\s+initial\s+version\b[\s\S]{0,220}\b(?:use|return|compute|evaluate)\b"
    r"|\bfor\s+example\s*,?\s+can\s+we\b"
    r"|\bcan\s+we\s+(?:sort|evaluate|compute|determine|check|find)\b"
    r"|\bplease\s+use\s+(?:these|the)\s+initial\s+parameters\b"
    r"|\blet'?s\s+start\s+with\s+(?:the\s+)?example\b"
    r"|\blet'?s\s+use\s+(?:the\s+)?input\b[\s\S]{0,260}\b(?:compute|calculate|compare|determine|evaluate|find|return)\b"
    r"|\bevaluate\s+(?:this|the)\s+(?:specific\s+)?input\b"
    r"|\bevaluate\s+(?:this|the|your)\s+function\s+(?:for|on|with)\b"
    r"|\btest\s+(?:this|the)\s+function\s+(?:on|with)\b"
    r"|\bcompute\s+the\s+(?:exact\s+)?output\b"
    r"|\bevaluate\s+and\s+return\s+(?:only\s+)?(?:the\s+)?output\b"
    r"|\bapply\s+this\s+function\b[\s\S]{0,220}\breturn\s+only\b"
    r"|\bapply\s+(?:these|the|this)\s+(?:rules|logic|function)\b[\s\S]{0,300}\breturn\b"
    r"|\bwhat\s+would\b[\s\S]{0,220}\b(?:output|return|result)\b"
    r"|\bwhat\s+should\b[\s\S]{0,220}\breturn\b"
    r"|\bhow\s+many\b[\s\S]{0,260}\binput\b"
    r"|\bfor\s+this\s+(?:task|version)\b[\s\S]{0,280}\buse\b[\s\S]{0,220}\breturn\b"
    r"|\buse\s+`?[A-Za-z_]\w*`?\s*=\s*[-+0-9\[({'\"][\s\S]{0,220}\breturn\b"
    r"|\breturn\s+(?:only\s+)?(?:the\s+)?(?:final\s+|resulting\s+)?(?:result|output|list|tuple|string|count|value)\b[\s\S]{0,180}\bfor\s+(?:the\s+)?input\b"
    r"|\blet'?s\s+define\b[\s\S]{0,260}\bwant\s+to\s+compute\b"
    r"|\bplease\s+use\s+(?:these|the)\s+parameters\b"
    r"|\bvariables?\s*:\s*@?[A-Za-z_]\w*\s*=\s*[-+0-9\[({'\"]"
    r"|#\s*evaluate\s+the\s+following\s+call\b"
    r"|\bfind\b[^.!?\n]{0,180}\bfor\s+`?[A-Za-z_]\w*`?\s*=\s*[-+0-9\[({'\"]"
    r"|#\s*target\s+execution\s*:",
    flags=re.IGNORECASE,
)
_UNANSWERED_DOCTEST_RE = re.compile(
    r">>>\s*[A-Za-z_]\w*\s*\([^\n]{0,400}\)\s*(?:\"\"\"|'''|```)?\s*$",
    flags=re.IGNORECASE,
)
_EXPLICIT_VALUE_OUTPUT_RE = re.compile(
    r"#\s*target\s+execution\s*:"
    r"|#\s*evaluate\s+the\s+following\s+call\b[\s\S]{0,220}\breturn\s+only\b"
    r"|\bwhat\s+(?:would|should|does|will|is|are)\b[\s\S]{0,240}\b(?:output|return|result|value)\b"
    r"|\bhow\s+many\b[^?\n]{0,420}\?"
    r"|\bcompute\s+the\s+(?:exact\s+)?output\b"
    r"|\blet'?s\s+(?:calculate|compute)\s+(?:only\s+)?(?:the\s+)?(?:final\s+)?result\b"
    r"|\bevaluate\s+and\s+return\s+(?:only\s+)?(?:the\s+)?output\b"
    r"|\breturn\s+only\s+(?:the\s+)?(?:boolean\s+result|final\s+result|result|output|value|answer)\b"
    r"|\bapply\s+(?:these|the|this)\s+(?:rules|logic|function)\b[\s\S]{0,120}\bto\s+(?:the\s+)?(?:input|following)\b[\s\S]{0,240}\breturn\s+(?:the\s+)?(?:final\s+|resulting\s+)?(?:result|output|list|tuple|string|count|value)\b"
    r"|\breturn\s+(?:the\s+)?(?:final\s+|resulting\s+)?(?:result|output|list|tuple|string|count|value)\s+for\s+(?:the\s+)?input\b"
    r"|\bfor\s+this\s+(?:task|version)\b[\s\S]{0,300}\buse\b[\s\S]{0,240}\breturn\b"
    r"|\bcan\s+we\s+(?:sort|evaluate|compute|determine|check|find)\b",
    flags=re.IGNORECASE,
)
_VALUE_QUERY_RE = re.compile(
    r"\bwhat\s+(?:does|will|is|are)\b[\s\S]{0,180}?\b(?:return|evaluate|output|result|value|resulting\s+(?:list|tuple|string|number|boolean))\b"
    r"|\bwhat\s+is\s+(?:the\s+)?(?:exact\s+)?(?:output|result|value|answer|sum|count|list|tuple|string|boolean)\b"
    r"|\bwhat\s+is\b[^?\n]{1,240}\?"
    r"|\bdoes\s+(?:it|the\s+function)\s+return\b"
    r"|(?:^|[.!?]\s+|\n\s*)(?:for\s+this\s+(?:version|task|case)\s*,?\s*)?"
    r"(?:compute|calculate|evaluate|determine)\b[^.!?\n]{0,220}?"
    r"(?:\bat\s+(?:the\s+)?target\b|\bfor\s+(?:the\s+)?(?:specific|given|current|initial)\b|\bup\s+to\s+(?:index\s+)?(?:[A-Za-z_]+\s*=\s*)?[-+]?\d|\b[A-Za-z_]\w*\s*=\s*[-+\[({'\"0-9])"
    r"|\bprovide\s+(?:only\s+)?(?:the\s+)?(?:resulting|exact|expected)\s+(?:result|output|value|tuple|list|boolean|number|string)\b"
    r"|\breturn\s+(?:the\s+)?(?:two|three|four|five|following)\b[^.!?\n]{0,100}?\b(?:results?|outputs?|values?)\b"
    r"|\bevaluate\s+`?[A-Za-z_]\w*\s*\([^\n)]{0,180}\)"
    r"|\bfor\s+`?[A-Za-z_]\w*`?\s*=\s*[-+\[({'\"0-9][^.!?\n]{0,260}?\b(?:find|calculate|evaluate|determine|return)\b"
    r"|\bwhat\s+does\s+`?[A-Za-z_]\w*\s*\([^\n]{0,160}\)\s+return\b"
    ,
    flags=re.IGNORECASE | re.MULTILINE,
)
_WEAK_VALUE_CONTEXT_RE = re.compile(
    r"\b(?:test|evaluate)\s+(?:it|the\s+function)\s+(?:on|with)\b"
    r"|\blet'?s\s+(?:test|use)\b[^.!?\n]{0,200}?\b(?:input|call|with|on|lst|list)\b"
    r"|\b(?:for\s+this\s+test\s+case|suppose\s+we\s+have|with\s+the\s+(?:initial|given|specific)\s+inputs?)\b"
    r"|\b(?:input|target)_[A-Za-z_]\w*\s+(?:is\s+)?set\s+to\b"
    r"|\bfor\s+the\s+input\s+(?:list|string|value)\b"
    r"|\bfor\s+`?[A-Za-z_]\w*`?\s*=\s*[-+\[({'\"0-9]"
    r"|\b(?:given|using|use|with)\s+(?:the\s+)?(?:following\s+)?(?:input|inputs|parameters|values|list|string)\b"
    r"|\b(?:initial|specific|current)\s+(?:input|inputs|parameters|values|list|string)\b"
    r"|\bapply\b[^.!?\n]{0,140}?\b(?:to|on)\s+(?:the\s+)?(?:input|array|list|string)\b"
    r"|\bexpected\s+output\b"
    r"|\blet'?s\s+(?:analy[sz]e|evaluate|compute|calculate)\b[\s\S]{0,180}\b(?:input|case|behavior|result)\b"
    r"|\blet'?s\s+use\s+`?[A-Za-z_]\w*`?\s*="
    r"|\bcurrently\b[\s\S]{0,220}\b(?:input|evaluate|calculate|compute|set\s+to|is\s+['\"\[({0-9-])\b"
    r"|\bfor\s+example\b[\s\S]{0,220}\b(?:can\s+we|what\s+is|what\s+does)\b",
    flags=re.IGNORECASE,
)


def _parse_ast(source: str, *, mode: str = "exec") -> ast.AST:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source, mode=mode)


def _strip_code_fence(text: str) -> str:
    candidate = str(text).strip()
    match = re.fullmatch(r"```(?:python|py|[A-Za-z0-9_+.-]+)?\s*\n?(.*?)\n?```", candidate, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else candidate


def python_function_names(code: str) -> list[str]:
    try:
        tree = _parse_ast(_strip_code_fence(code))
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return []
    return [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def is_python_implementation(text: str) -> bool:
    return bool(python_function_names(text))


def _tail(text: str, limit: int = 700) -> str:
    source = str(text).strip()
    return source[-limit:]


def _explicit_function_mentions(text: str) -> list[tuple[int, str]]:
    source = str(text)
    patterns = (
        r"\bfunction\s+(?:named|called)\s+`?([A-Za-z_]\w*)`?",
        r"\b(?:implement|write|define|modify|update|replace|refactor)\s+(?:the\s+)?(?:python\s+)?function\s+`?([A-Za-z_]\w*)`?\s*\(",
        r"\brename\s+(?:the\s+)?(?:function\s+)?(?:`?[A-Za-z_]\w*`?\s+)?to\s+`?([A-Za-z_]\w*)`?",
        r"\bdef\s+([A-Za-z_]\w*)\s*\(",
    )
    out: list[tuple[int, str]] = []
    for pattern in patterns:
        out.extend((match.start(), match.group(1)) for match in re.finditer(pattern, source, flags=re.IGNORECASE))
    return sorted(out)


def _rename_function_mentions(text: str) -> list[tuple[int, str]]:
    return [
        (match.start(), match.group(1))
        for match in re.finditer(
            r"\brename\s+(?:the\s+)?(?:function\s+)?(?:`?[A-Za-z_]\w*`?\s+)?to\s+`?([A-Za-z_]\w*)`?",
            str(text),
            flags=re.IGNORECASE,
        )
    ]


def _assignment_target(code: str) -> Optional[str]:
    try:
        tree = _parse_ast(_strip_code_fence(code))
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    meaningful = [
        node
        for node in tree.body
        if not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
    ]
    if len(meaningful) != 1:
        return None
    node = meaningful[0]
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
        return node.target.id
    return None


def _literal_assignment_contract(code: str, target_name: str) -> bool:
    try:
        tree = _parse_ast(_strip_code_fence(code))
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return False
    node = tree.body[0] if len(tree.body) == 1 else None
    value: Optional[ast.expr] = None
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == target_name:
        value = node.value
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == target_name:
        value = node.value
    if value is None:
        return False
    try:
        ast.literal_eval(value)
        return True
    except (ValueError, TypeError, MemoryError, RecursionError):
        return False


def _wrap_body(body: str, signature: str) -> Optional[str]:
    candidate = _strip_code_fence(body).strip()
    if not candidate or not signature:
        return None
    source = f"def {signature}:\n" + "\n".join(
        "    " + line for line in candidate.splitlines()
    )
    try:
        _parse_ast(source)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    return source


def _is_function_body(text: str) -> bool:
    wrapped = _wrap_body(text, "dynaeval_body(*args, **kwargs)")
    if wrapped is None:
        return False
    tree = _parse_ast(wrapped)
    function = tree.body[0]
    return isinstance(function, ast.FunctionDef) and any(
        isinstance(node, (ast.Return, ast.Assign, ast.AnnAssign, ast.If, ast.For, ast.While))
        for node in ast.walk(function)
    )


def _free_body_names(body: str) -> list[str]:
    wrapped = _wrap_body(body, "dynaeval_body()")
    if wrapped is None:
        return []
    function = _parse_ast(wrapped).body[0]
    stored = {
        node.id
        for node in ast.walk(function)
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
    }
    loaded: list[str] = []
    ignored = {
        "True", "False", "None", "abs", "all", "any", "bool", "dict", "enumerate",
        "filter", "float", "int", "len", "list", "map", "max", "min", "pow", "range",
        "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
    }
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id not in stored
            and node.id not in ignored
            and node.id not in loaded
        ):
            loaded.append(node.id)
    return loaded


def _body_signature(prompt: str, prompt_history: str, reference: str) -> tuple[str, str]:
    source = str(prompt)
    labelled_signatures = list(re.finditer(
        r"\b(?:python\s+)?function\s+`(?:def\s+)?([A-Za-z_]\w*)\s*\((.*?)\)"
        r"(?:\s*->\s*[^`]+)?`",
        source,
        flags=re.IGNORECASE | re.DOTALL,
    ))
    if labelled_signatures:
        match = labelled_signatures[-1]
        signature = f"{match.group(1)}({match.group(2).strip()})"
        # Return the declared contract even when it is invalid Python.  The
        # caller must then flag the dataset item instead of silently inventing
        # a different wrapper signature.
        return match.group(1), signature

    matches = list(re.finditer(
        r"\bdef\s+([A-Za-z_]\w*)\s*\(([^\n)]*)\)\s*(?:->\s*[^:\n`]+)?\s*:",
        source,
        flags=re.IGNORECASE,
    ))
    if matches:
        match = matches[-1]
        signature = f"{match.group(1)}({match.group(2).strip()})"
        return match.group(1), signature

    call_matches = list(re.finditer(
        r"\b(?:python\s+)?function\s+`?([A-Za-z_]\w*)`?\s*\(([^\n)]*)\)",
        source,
        flags=re.IGNORECASE,
    ))
    for match in reversed(call_matches):
        name = match.group(1)
        parameters = match.group(2).strip()
        if name.lower() not in {"if", "for", "while", "return", "len", "range"}:
            candidate = f"{name}({parameters})"
            if _wrap_body("pass", candidate) is not None:
                return name, candidate

    free_names = _free_body_names(reference)
    if free_names:
        combined = f"{prompt_history}\n{prompt}"
        def mention_position(name: str) -> int:
            match = re.search(rf"\b{re.escape(name)}\b", combined, re.IGNORECASE)
            return match.start() if match else 10**9
        free_names.sort(
            key=lambda name: (
                mention_position(name),
                name,
            )
        )
        signature = f"dynaeval_body({', '.join(free_names)})"
        return "dynaeval_body", signature
    return "", ""


def _extract_static_constraints(text: str, function_name: Optional[str]) -> StaticConstraints:
    source = str(text)
    banned: set[str] = set()
    for clause in re.finditer(
        r"\b(?:do\s+not|don't|must\s+not|may\s+not|not\s+allowed\s+to|without)\s+"
        r"(?:use|using|call|calling)\b(?P<body>[^.!?\n]{0,160})",
        source,
        flags=re.IGNORECASE,
    ):
        body = clause.group("body")
        identifiers = re.findall(r"`([A-Za-z_]\w*)`", body)
        known_calls = {
            "abs", "all", "any", "bin", "bool", "dict", "enumerate", "filter",
            "float", "int", "len", "list", "map", "max", "min", "pow", "range",
            "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
        }
        identifiers.extend(
            token
            for token in re.findall(r"\b[A-Za-z_]\w*\b", body)
            if token.lower() in known_calls
        )
        if re.search(r"\bto\s+check\b[^.!?\n]{0,60}\bempty\b", body, re.IGNORECASE):
            identifiers = [name for name in identifiers if name.lower() != "len"]
        banned.update(identifiers)

    helpers: set[str] = set()
    for match in re.finditer(
        r"\b(?:helper|auxiliary)\s+function\s+(?:named|called)\s+`?([A-Za-z_]\w*)`?",
        source,
        flags=re.IGNORECASE,
    ):
        helpers.add(match.group(1))

    require_loop = bool(re.search(r"\b(?:must|required\s+to)\s+use\s+(?:a\s+)?(?:for|while)?\s*loop\b|\busing\s+(?:a\s+)?(?:for|while)\s+loop\b", source, re.IGNORECASE))
    forbid_loop = bool(re.search(r"\b(?:do\s+not|don't|must\s+not|without)\s+(?:use|using)?\s*(?:a\s+)?(?:for|while)?\s*loops?\b", source, re.IGNORECASE))
    require_recursion = bool(re.search(r"\b(?:must|required\s+to)\s+use\s+recursion\b|\busing\s+recursion\b", source, re.IGNORECASE))
    forbid_recursion = bool(re.search(r"\b(?:do\s+not|don't|must\s+not|without)\s+(?:use|using)?\s*recursion\b|\bnon[- ]recursive\b", source, re.IGNORECASE))
    forbid_len_empty_check = bool(re.search(
        r"\b(?:do\s+not|don't|must\s+not|not\s+allowed\s+to)\b[^.!?\n]{0,80}\blen\s*\([^)]*\)[^.!?\n]{0,80}\b(?:check|determine|test)\b[^.!?\n]{0,40}\bempty\b"
        r"|\b(?:do\s+not|don't|must\s+not|not\s+allowed\s+to)\b[^.!?\n]{0,80}\blen\b[^.!?\n]{0,80}\bempty\b",
        source,
        re.IGNORECASE,
    ))
    if function_name and function_name in banned:
        banned.remove(function_name)
    return StaticConstraints(
        banned_calls=tuple(sorted(banned)),
        required_helpers=tuple(sorted(helpers)),
        require_loop=require_loop,
        forbid_loop=forbid_loop,
        require_recursion=require_recursion,
        forbid_recursion=forbid_recursion,
        forbid_len_empty_check=forbid_len_empty_check,
    )


def classify_code_task(
    *,
    prompt: str,
    reference: str,
    prompt_history: str = "",
    oracle_prompt: str = "",
    previous_kind: Optional[str] = None,
) -> CodeTaskContract:
    """Determine task semantics from the prompt, then validate the reference.

    The reference is never used to choose between a concrete-output request
    and an implementation request.  It is used only to validate/normalize the
    representation of an already prompt-routed implementation contract (for
    example, a benchmark reference that contains only a requested function
    body).
    """
    semantic_text = "\n".join(part for part in (prompt_history, prompt, oracle_prompt) if part)
    current_contract_text = oracle_prompt or prompt
    decisive_text = _tail(current_contract_text)
    ref_names = python_function_names(reference)
    reference_is_body = not ref_names and _is_function_body(reference)
    assignment_match = _ASSIGNMENT_RE.search(current_contract_text)
    explicit_body = bool(_BODY_RE.search(current_contract_text))
    concrete_execution = bool(_CONCRETE_EXECUTION_RE.search(current_contract_text))
    force_evaluation = bool(
        _FORCE_EVALUATION_RE.search(current_contract_text)
        or _UNANSWERED_DOCTEST_RE.search(current_contract_text)
    )
    direct_implementation = bool(_DIRECT_IMPLEMENTATION_RE.search(current_contract_text))
    explicit_value_output = bool(_EXPLICIT_VALUE_OUTPUT_RE.search(current_contract_text))
    implementation_directive = bool(_IMPLEMENTATION_DIRECTIVE_RE.search(current_contract_text))
    tail_value = bool(_VALUE_QUERY_RE.search(decisive_text) or _VALUE_QUERY_RE.search(current_contract_text))
    tail_impl = bool(_IMPLEMENTATION_RE.search(decisive_text))
    weak_value_context = bool(_WEAK_VALUE_CONTEXT_RE.search(current_contract_text))
    all_impl = bool(_IMPLEMENTATION_RE.search(current_contract_text))
    python_template = bool(re.search(r"\b(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(", current_contract_text))

    if assignment_match:
        kind, source = "assignment", "explicit_assignment_query"
    elif explicit_body:
        kind, source = "function_body", "explicit_function_body_query"
    elif tail_value or explicit_value_output:
        kind, source = "value", "explicit_value_query"
    elif direct_implementation:
        kind, source = "implementation", "explicit_implementation_query"
    elif force_evaluation:
        kind, source = "value", "explicit_value_query"
    elif implementation_directive:
        kind, source = "implementation", "explicit_implementation_query"
    elif tail_impl or all_impl or python_template:
        kind, source = "implementation", "explicit_implementation_query"
    elif concrete_execution or weak_value_context:
        kind, source = "value", "concrete_input_prompt"
    elif not oracle_prompt and previous_kind in {"value", "implementation", "function_body", "assignment"}:
        kind, source = str(previous_kind), "inherited_sequence_contract"
    else:
        kind, source = "value", "prompt_value_default"

    naming_text = oracle_prompt or semantic_text
    mentions = _explicit_function_mentions(naming_text)
    renames = _rename_function_mentions(naming_text)
    wrapper_signature = ""
    assignment_name = ""

    # A body-shaped reference is a representation detail of an implementation
    # request, not evidence for changing a concrete-output prompt into code.
    if kind == "implementation" and reference_is_body:
        kind = "function_body"
        source += ":reference_body_contract"

    if kind == "assignment":
        assignment_name = next(
            (group for group in assignment_match.groups() if group),
            "",
        ) if assignment_match else ""
        reference_target = _assignment_target(reference)
        valid = bool(
            assignment_name
            and reference_target == assignment_name
            and _literal_assignment_contract(reference, assignment_name)
        )
        return CodeTaskContract(
            kind=kind,
            source=source,
            required_function=None,
            constraints=StaticConstraints(),
            valid=valid,
            problem="" if valid else "assignment_prompt_reference_contract_conflict",
            assignment_name=assignment_name,
        )

    if kind == "function_body":
        required_function, wrapper_signature = _body_signature(
            current_contract_text,
            prompt_history,
            reference,
        )
        wrapped_reference = _wrap_body(reference, wrapper_signature)
        constraints = _extract_static_constraints(current_contract_text, required_function)
        return CodeTaskContract(
            kind=kind,
            source=source,
            required_function=required_function or None,
            constraints=constraints,
            valid=wrapped_reference is not None,
            problem="" if wrapped_reference is not None else "invalid_function_body_reference_or_signature",
            wrapper_signature=wrapper_signature,
        )

    if renames:
        required_function = renames[-1][1]
    elif kind == "implementation" and ref_names:
        mentioned_reference_names = [name for _pos, name in mentions if name in ref_names]
        required_function = mentioned_reference_names[-1] if mentioned_reference_names else ref_names[0]
    elif mentions:
        required_function = mentions[-1][1]
    else:
        required_function = ref_names[0] if kind == "implementation" and ref_names else None
    constraints = _extract_static_constraints(oracle_prompt or semantic_text, required_function)

    reference_is_impl = bool(ref_names)
    if kind == "implementation" and not reference_is_impl:
        return CodeTaskContract(
            kind=kind,
            source=source,
            required_function=required_function,
            constraints=constraints,
            valid=False,
            problem="implementation_request_has_nonimplementation_reference",
        )
    if kind == "value" and reference_is_impl:
        return CodeTaskContract(
            kind=kind,
            source=source,
            required_function=required_function,
            constraints=constraints,
            valid=False,
            problem="value_request_has_implementation_reference",
        )
    return CodeTaskContract(
        kind=kind,
        source=source,
        required_function=required_function,
        constraints=constraints,
        valid=True,
        wrapper_signature=wrapper_signature,
        assignment_name=assignment_name,
    )


def _function_node(code: str, name: str) -> Optional[ast.FunctionDef | ast.AsyncFunctionDef]:
    try:
        tree = _parse_ast(_strip_code_fence(code))
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def _annotation_text(arg: ast.arg) -> str:
    if arg.annotation is None:
        return ""
    try:
        return ast.unparse(arg.annotation).lower()
    except Exception:
        return ""


def _literal_constants(text: str) -> tuple[list[str], list[int | float], list[Any]]:
    strings = re.findall(r"(?<![A-Za-z0-9_])(['\"])(.*?)\1", str(text), flags=re.DOTALL)
    string_values = [value for _quote, value in strings if len(value) <= 100]
    numbers: list[int | float] = []
    for token in re.findall(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?", str(text)):
        try:
            numbers.append(float(token) if "." in token else int(token))
        except ValueError:
            pass
    containers: list[Any] = []
    for match in re.finditer(r"(?:\[[^\n\[\]]{0,200}\]|\([^\n()]{0,200}\)|\{[^\n{}]{0,200}\})", str(text)):
        try:
            value = ast.literal_eval(match.group(0))
        except Exception:
            continue
        if isinstance(value, (list, tuple, dict)):
            containers.append(value)
    return string_values, numbers, containers


def _arg_usage_kind(node: ast.FunctionDef | ast.AsyncFunctionDef, arg_name: str) -> Optional[str]:
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name) and child.func.id == arg_name:
            return "callable"
        if isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name) and child.value.id == arg_name:
            if child.attr in {"lower", "upper", "split", "strip", "startswith", "endswith", "isalpha", "isdigit", "replace", "join"}:
                return "str"
            if child.attr in {"append", "extend", "sort", "reverse", "pop", "remove"}:
                return "list"
        if isinstance(child, ast.BinOp):
            names = {n.id for n in ast.walk(child) if isinstance(n, ast.Name)}
            if arg_name in names and isinstance(child.op, (ast.Sub, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)):
                return "int"
    return None


def _infer_arg_kind(
    arg: ast.arg,
    function_node: ast.FunctionDef | ast.AsyncFunctionDef,
    prompt: str,
) -> str:
    annotation = _annotation_text(arg)
    name = arg.arg.lower()
    if "callable" in annotation or name in {"callback", "predicate", "validator"}:
        return "callable"
    if "bool" in annotation or name in {"flag", "reverse", "descending", "strict", "allow_unclosed"} or name.startswith("is_"):
        return "bool"
    if name in {"case_sensitive", "case_insensitive", "inclusive", "unique_only", "ignore_spaces"}:
        return "bool"
    if "bound" in name or name in {"bounds", "limits"}:
        return "tuple"
    if name in {"separator", "delimiter", "prefix", "suffix", "substring", "exclude_char", "char", "c"} or name.endswith(("_char", "_separator", "_delimiter")):
        return "str"
    if name in {"strings", "texts", "excluded_strings", "words"} or name.endswith(("_strings", "_texts", "_words")):
        return "list_str"
    if name in {"x", "y", "a", "b"} and re.search(
        rf"\b(?:integers?|numbers?|numeric\s+inputs?)\b[\s\S]{{0,100}}\b{re.escape(name)}\b"
        rf"|\b{re.escape(name)}\b[\s\S]{{0,100}}\b(?:integers?|numbers?)\b",
        prompt,
        re.IGNORECASE,
    ):
        return "int"
    if any(word in annotation for word in ("list", "sequence", "iterable", "set")):
        if "str" in annotation:
            return "list_str"
        if "float" in annotation:
            return "list_float"
        if "int" in annotation:
            return "list_int"
        return "list"
    if "tuple" in annotation:
        return "tuple"
    if "dict" in annotation or "mapping" in annotation:
        return "dict"
    if "str" in annotation:
        return "str"
    if "float" in annotation:
        return "float"
    if "int" in annotation:
        return "int"
    if name in {"l", "l1", "l2", "lst", "lst1", "lst2", "list1", "list2", "arr", "array", "nums", "numbers", "values", "items", "q", "grades", "strings", "texts"} or name.endswith(("_list", "_array", "_values")):
        if re.search(r"\b(?:list|array|sequence)\s+of\s+(?:strings?|words?|characters?)\b", prompt, re.IGNORECASE):
            return "list_str"
        if name in {"strings", "texts"}:
            return "list_str"
        if name == "grades" or re.search(r"\b(?:list|array|sequence)\s+of\s+(?:floats?|numbers?|integers?)\b", prompt, re.IGNORECASE):
            return "list_float" if "float" in prompt.lower() or name == "grades" else "list_int"
        return "list"
    if name in {"s", "string", "text", "word", "message", "file_name", "planet1", "planet2", "paren_string"} or any(part in name for part in ("string", "text", "word", "name", "message")):
        return "str"
    if name in {"n", "m", "k", "i", "j", "idx", "index", "num", "number", "threshold", "step", "target"} or name.endswith(("_n", "_idx", "_index")):
        return "int"
    usage = _arg_usage_kind(function_node, arg.arg)
    if usage:
        return usage
    list_of = re.search(
        rf"(?:\b{re.escape(arg.arg)}\b[\s\S]{{0,100}}?|\b)(?:list|array|sequence)\s+of\s+(strings?|words?|characters?|integers?|numbers?|floats?)\b",
        prompt,
        re.IGNORECASE,
    )
    if list_of:
        element = list_of.group(1).lower()
        if element.startswith(("string", "word", "character")):
            return "list_str"
        if element.startswith("float"):
            return "list_float"
        return "list_int"
    vicinity = re.search(rf"\b{re.escape(arg.arg)}\b[\s\S]{{0,60}}?\b(list|array|string|integer|number|boolean|tuple)\b", prompt, re.IGNORECASE)
    if vicinity:
        return {
            "array": "list",
            "string": "str",
            "integer": "int",
            "number": "int",
            "boolean": "bool",
        }.get(vicinity.group(1).lower(), vicinity.group(1).lower())
    return "mixed"


def _pool_for_kind(kind: str, prompt: str, arg_name: str = "") -> list[Any]:
    strings, numbers, containers = _literal_constants(prompt)
    ints = [value for value in numbers if isinstance(value, int) and not isinstance(value, bool) and abs(value) <= 100]
    floats = [float(value) for value in numbers if abs(float(value)) <= 100]
    string_pool = [
        *strings,
        "",
        "a",
        "ab",
        "abc",
        "abcd",
        "hello",
        "world",
        "test",
        "message",
        "python",
        "racecar",
        "level",
        "xyzXYZ",
        "Hello World! 123",
        "aabbcd",
        "()",
        "(())",
        "(()()) ((()))",
        "Mercury",
        "Venus",
        "Earth",
        "Jupiter",
        "Neptune",
    ]
    int_pool: list[Any] = [*ints, -10, -3, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 17, 20, 31, 50, 97]
    if arg_name.lower() in {"m", "mod", "modulo", "modulus"}:
        int_pool = [1, 2, 3, 5, 7, 10, 97, 1009, 1000000007]
    numeric_lists = [
        [],
        [0],
        [1],
        [-1],
        [1, 2],
        [1, 2, 3],
        [3, 1, 2],
        [2, 1, 3],
        [1, 1, 2],
        [0, 1, 0],
        [-3, -1, 0],
        [-1, 0, 2],
        [5, 4, 3, 2, 1],
        [1, 3, 5, 7],
        [2, 4, 6, 8],
        [4.0, 3.8, 3.4],
        [3.0, 2.8, 2.4],
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [5, 3, -5, 2, -3, 3, 9, 0, 123, 1, -10],
    ]
    string_lists = [
        [],
        ["a"],
        ["ab"],
        ["a", "b", "c"],
        ["abc", "de", "fghi"],
        ["one", "three", "five"],
        ["hi", "admin"],
        ["hello", "world"],
        ["apple", "banana", "cherry"],
        ["1", "2", "3"],
        ["123", "456", "789"],
        ["0"],
        ["7"],
        ["12", "34"],
        ["135", "246"],
        ["000", "999"],
        ["1234567"],
        ["101", "202", "303"],
        ["314159", "265358"],
        ["5", "55", "555"],
        ["", "a", "ab"],
    ]
    list_pool = [value for value in containers if isinstance(value, list)] + numeric_lists + string_lists
    pools = {
        "bool": [True, False],
        "int": int_pool,
        "float": [*floats, -2.5, -1.0, 0.0, 0.5, 1.0, 2.5, 10.0],
        "str": string_pool,
        "list": list_pool,
        "list_int": numeric_lists,
        "list_float": numeric_lists,
        "list_str": string_lists,
        "tuple": [tuple(value) for value in list_pool],
        "dict": [{}, {"a": 1}, {"x": 0, "y": 2}],
        "callable": [
            {"__dynaeval_callable__": "always_true"},
            {"__dynaeval_callable__": "always_false"},
            {"__dynaeval_callable__": "nonempty"},
            {"__dynaeval_callable__": "even_length"},
            {"__dynaeval_callable__": "starts_a"},
            {"__dynaeval_callable__": "is_string"},
            {"__dynaeval_callable__": "positive"},
        ],
        "mixed": [*int_pool[:8], *string_pool[:8], *list_pool[:8], True, False],
    }
    named_values: dict[str, list[Any]] = {
        "strings": [[], ["a"], ["abc", "bacd", "cde", "array"], ["Alpha", "beta", "ALPHA", ""]],
        "texts": [[], ["a"], ["hello", "world"]],
        "substring": ["", "a", "A", "x"],
        "separator": ["", ",", "-", "::"],
        "delimiter": ["", ",", "-", " "],
        "case_sensitive": [True, False],
        "exclude_char": ["", "a", "b", "x"],
        "excluded_strings": [[], ["existing"]],
        "length_bounds": [(0, 100), (0, 10), (1, 3), (2, 5)],
        "bounds": [(0, 100), (0, 10), (1, 3), (2, 5)],
    }
    values = [*named_values.get(arg_name.lower(), []), *pools[kind]]
    out: list[Any] = []
    seen: set[str] = set()
    for value in values:
        try:
            key = json.dumps(value, sort_keys=True, ensure_ascii=False)
        except (TypeError, ValueError):
            continue
        if key not in seen:
            out.append(value)
            seen.add(key)
    return out


def _extract_literal_calls(text: str, function_name: str) -> list[dict[str, Any]]:
    source = str(text)
    tests: list[dict[str, Any]] = []
    pattern = re.compile(rf"\b{re.escape(function_name)}\s*\(")
    for match in pattern.finditer(source):
        start = match.end() - 1
        depth = 0
        quote: Optional[str] = None
        escaped = False
        end = None
        for pos in range(start, min(len(source), start + 600)):
            ch = source[pos]
            if quote:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
                continue
            if ch in {"'", '"'}:
                quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end = pos + 1
                    break
        if end is None:
            continue
        expression = source[match.start():end]
        try:
            parsed = _parse_ast(expression, mode="eval").body
        except SyntaxError:
            continue
        if not isinstance(parsed, ast.Call):
            continue
        try:
            args = [ast.literal_eval(arg) for arg in parsed.args]
            kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in parsed.keywords if kw.arg}
        except Exception:
            continue
        tests.append({"args": args, "kwargs": kwargs})
    return tests


def _signature_parts(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[list[ast.arg], int, list[Any]]:
    positional = [*node.args.posonlyargs, *node.args.args]
    required_count = len(positional) - len(node.args.defaults)
    defaults: list[Any] = [None] * required_count
    for default in node.args.defaults:
        try:
            defaults.append(ast.literal_eval(default))
        except Exception:
            defaults.append(None)
    return positional, required_count, defaults


def build_candidate_tests(reference_code: str, function_name: str, prompt: str) -> list[dict[str, Any]]:
    node = _function_node(reference_code, function_name)
    if node is None:
        return []
    positional, required_count, _defaults = _signature_parts(node)
    tests = _extract_literal_calls(prompt, function_name)
    pools = [_pool_for_kind(_infer_arg_kind(arg, node, prompt), prompt, arg.arg) for arg in positional]

    arities = [required_count]
    if len(positional) != required_count:
        arities.append(len(positional))
    for arity in arities:
        selected_pools = pools[:arity]
        if not selected_pools:
            tests.append({"args": [], "kwargs": {}})
            continue
        # Diagonal coverage changes every argument early, then product coverage
        # fills out interactions deterministically.
        diagonal_count = min(40, max(len(pool) for pool in selected_pools))
        for index in range(diagonal_count):
            tests.append({"args": [pool[index % len(pool)] for pool in selected_pools], "kwargs": {}})
        baseline = [pool[0] for pool in selected_pools]
        for position, pool in enumerate(selected_pools):
            for value in pool[:12]:
                args = list(baseline)
                args[position] = value
                tests.append({"args": args, "kwargs": {}})
        if len(selected_pools) <= 3:
            product = itertools.product(*(pool[:10] for pool in selected_pools))
            for args in itertools.islice(product, MAX_GENERATED_TESTS):
                tests.append({"args": list(args), "kwargs": {}})
        else:
            # A truncated Cartesian product never changes early arguments for
            # high-arity functions.  Coprime strides exercise every position
            # throughout the bounded candidate budget instead.
            strides = (1, 3, 5, 7, 11, 13, 17, 19)
            for index in range(MAX_GENERATED_TESTS):
                args = [
                    pool[(index * strides[position % len(strides)] + position) % len(pool)]
                    for position, pool in enumerate(selected_pools)
                ]
                tests.append({"args": args, "kwargs": {}})

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for test in tests:
        try:
            key = json.dumps(test, sort_keys=True, ensure_ascii=False)
        except (TypeError, ValueError):
            continue
        if key not in seen:
            deduped.append(test)
            seen.add(key)
        if len(deduped) >= MAX_GENERATED_TESTS:
            break
    return deduped


def _encode_tagged(value: Any) -> dict[str, Any]:
    if (
        isinstance(value, dict)
        and set(value) == {"__dynaeval_callable__"}
        and value["__dynaeval_callable__"] in {
            "always_true", "always_false", "nonempty", "even_length",
            "starts_a", "is_string", "positive",
        }
    ):
        return {"type": "callable", "mode": value["__dynaeval_callable__"]}
    if value is None:
        return {"type": "none"}
    if isinstance(value, bool):
        return {"type": "bool", "value": value}
    if isinstance(value, int):
        return {"type": "int", "value": str(value)}
    if isinstance(value, float):
        return {"type": "float", "value": repr(value)}
    if isinstance(value, str):
        return {"type": "str", "value": value}
    if isinstance(value, list):
        return {"type": "list", "items": [_encode_tagged(item) for item in value]}
    if isinstance(value, tuple):
        return {"type": "tuple", "items": [_encode_tagged(item) for item in value]}
    if isinstance(value, (set, frozenset)):
        items = sorted((_encode_tagged(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True))
        return {"type": "set", "items": items}
    if isinstance(value, dict):
        return {"type": "dict", "items": [[_encode_tagged(key), _encode_tagged(item)] for key, item in value.items()]}
    raise TypeError(f"unsupported tagged value: {type(value).__name__}")


def _decode_tagged(value: dict[str, Any]) -> Any:
    kind = value.get("type")
    if kind == "none":
        return None
    if kind == "bool":
        return bool(value.get("value"))
    if kind == "int":
        return int(value.get("value"))
    if kind == "float":
        return float(value.get("value"))
    if kind == "str":
        return str(value.get("value", ""))
    if kind == "list":
        return [_decode_tagged(item) for item in value.get("items", [])]
    if kind == "tuple":
        return tuple(_decode_tagged(item) for item in value.get("items", []))
    if kind == "set":
        return set(_decode_tagged(item) for item in value.get("items", []))
    if kind == "dict":
        return {_decode_tagged(key): _decode_tagged(item) for key, item in value.get("items", [])}
    raise ValueError(f"unsupported tagged type: {kind!r}")


_ALLOWED_IMPORT_ROOTS = frozenset({
    "bisect", "collections", "decimal", "fractions", "functools", "hashlib", "heapq",
    "itertools", "math", "operator", "re", "statistics", "string", "typing",
})
_BLOCKED_NAMES = frozenset({
    "__import__", "breakpoint", "builtins", "compile", "ctypes", "delattr", "eval",
    "exec", "exit", "getattr", "globals", "help", "importlib", "input", "io", "locals",
    "marshal", "multiprocessing", "open", "os", "pathlib", "pickle", "quit", "resource",
    "setattr", "signal", "socket", "subprocess", "sys", "threading", "vars",
})
_BLOCKED_ATTRIBUTES = frozenset({
    "builtins", "chdir", "chmod", "chown", "connect", "connect_ex", "create_connection",
    "execv", "execve", "execvp", "execvpe", "fileno", "fork", "forkpty", "f_globals",
    "gi_frame", "kill", "killpg", "listdir", "makedirs", "mkdir", "modules", "open",
    "os", "popen", "read", "read_bytes", "read_text", "readline", "readlines", "recv",
    "recvfrom", "request", "resource", "rmdir", "scandir", "send", "sendall",
    "sendto", "socket", "spawn", "stderr", "stdin", "stdout", "subprocess", "sys", "system",
    "tb_frame", "threading", "truncate", "unlink", "urlopen", "walk", "write", "write_bytes",
    "write_text", "writelines",
})
_BLOCKED_AST_NODES = (
    ast.AsyncFor,
    ast.AsyncFunctionDef,
    ast.AsyncWith,
    ast.Await,
    ast.ClassDef,
    ast.Global,
    ast.Nonlocal,
    ast.Yield,
    ast.YieldFrom,
)
_SAFE_DEFAULT_NAMES = frozenset({"bool", "bytes", "dict", "float", "frozenset", "int", "list", "set", "str", "tuple"})


_PYTHON_OJ_HARNESS = r"""
from __future__ import annotations
import builtins
import contextlib
import json
import resource
import signal
import sys

for limit, value in (
    (resource.RLIMIT_CPU, 20),
    (resource.RLIMIT_AS, 768 * 1024 * 1024),
    (resource.RLIMIT_NPROC, 1),
    (resource.RLIMIT_NOFILE, 32),
    (resource.RLIMIT_FSIZE, 1024 * 1024),
    (resource.RLIMIT_CORE, 0),
):
    resource.setrlimit(limit, (value, value))

ALLOWED_IMPORTS = frozenset({
    "bisect", "collections", "decimal", "fractions", "functools", "hashlib", "heapq",
    "itertools", "math", "operator", "re", "statistics", "string", "typing",
})
BLOCKED_BUILTINS = {
    "breakpoint", "compile", "delattr", "eval", "exec", "exit", "getattr", "globals",
    "help", "input", "locals", "open", "quit", "setattr", "vars",
}
real_import = builtins.__import__
def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "__future__" and not level:
        return real_import(name, globals, locals, fromlist, level)
    parts = name.split(".")
    if level or not parts or parts[0] not in ALLOWED_IMPORTS or any(part.startswith("_") for part in parts):
        raise ImportError(f"import is not allowed: {name!r}")
    return real_import(name, globals, locals, fromlist, level)
safe_builtins = {
    name: value
    for name, value in builtins.__dict__.items()
    if name not in BLOCKED_BUILTINS and not name.startswith("__")
}
safe_builtins["__import__"] = guarded_import

class OutputLimitExceeded(RuntimeError):
    pass
class BoundedSink:
    def __init__(self, limit):
        self.remaining = limit
    def write(self, text):
        text = str(text)
        size = len(text.encode("utf-8", "surrogatepass"))
        if size > self.remaining:
            self.remaining = 0
            raise OutputLimitExceeded("submission stdout/stderr limit exceeded")
        self.remaining -= size
        return len(text)
    def flush(self):
        return None

def alarm_handler(_signum, _frame):
    raise TimeoutError("per-test timeout")
signal.signal(signal.SIGALRM, alarm_handler)

payload = json.loads(sys.stdin.read())
namespace = {"__builtins__": safe_builtins, "__name__": "__dynaeval_submission__"}
sink = BoundedSink(64 * 1024)
result_budget = {"nodes": 20000, "text": 200000, "repr": 200000}
def decode(value):
    kind = value.get("type")
    if kind == "none": return None
    if kind == "bool": return bool(value.get("value"))
    if kind == "int": return int(value.get("value"))
    if kind == "float": return float(value.get("value"))
    if kind == "str": return str(value.get("value", ""))
    if kind == "list": return [decode(item) for item in value.get("items", [])]
    if kind == "tuple": return tuple(decode(item) for item in value.get("items", []))
    if kind == "set": return set(decode(item) for item in value.get("items", []))
    if kind == "dict": return {decode(key): decode(item) for key, item in value.get("items", [])}
    if kind == "callable":
        mode = value.get("mode")
        if mode == "always_true": return lambda _value: True
        if mode == "always_false": return lambda _value: False
        if mode == "nonempty": return lambda item: bool(item)
        if mode == "even_length": return lambda item: hasattr(item, "__len__") and len(item) % 2 == 0
        if mode == "starts_a": return lambda item: isinstance(item, str) and item.startswith("a")
        if mode == "is_string": return lambda item: isinstance(item, str)
        if mode == "positive": return lambda item: isinstance(item, (int, float)) and not isinstance(item, bool) and item > 0
        raise ValueError(f"unsupported callable mode: {mode!r}")
    raise ValueError(f"unsupported tagged type: {kind!r}")
def encode(value, depth=0):
    if depth > 40:
        raise ValueError("result nesting exceeds 40 levels")
    result_budget["nodes"] -= 1
    if result_budget["nodes"] < 0:
        raise ValueError("result item budget exceeded")
    if value is None: return {"type": "none"}
    if isinstance(value, bool): return {"type": "bool", "value": value}
    if isinstance(value, int): return {"type": "int", "value": str(value)}
    if isinstance(value, float): return {"type": "float", "value": repr(value)}
    if isinstance(value, str):
        result_budget["text"] -= len(value.encode("utf-8", "surrogatepass"))
        if result_budget["text"] < 0:
            raise ValueError("result text budget exceeded")
        return {"type": "str", "value": value}
    if isinstance(value, list): return {"type": "list", "items": [encode(item, depth + 1) for item in value]}
    if isinstance(value, tuple): return {"type": "tuple", "items": [encode(item, depth + 1) for item in value]}
    if isinstance(value, (set, frozenset)):
        items = sorted((encode(item, depth + 1) for item in value), key=lambda item: json.dumps(item, sort_keys=True))
        return {"type": "set", "items": items}
    if isinstance(value, dict):
        return {"type": "dict", "items": [[encode(key, depth + 1), encode(item, depth + 1)] for key, item in value.items()]}
    raise TypeError(f"unsupported return type: {type(value).__name__}")
try:
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        exec("from __future__ import annotations\n" + payload["code"], namespace, namespace)
    func = namespace.get(payload["function_name"])
    if not callable(func):
        raise TypeError(f"{payload['function_name']} is not callable")
    results = []
    for test in payload["tests"]:
        try:
            signal.setitimer(signal.ITIMER_REAL, float(payload.get("per_test_timeout", 0.1)))
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                args = [decode(item) for item in test.get("args", [])]
                kwargs = {key: decode(item) for key, item in test.get("kwargs", {}).items()}
                value = func(*args, **kwargs)
            tagged = encode(value)
            rendered = repr(value)
            result_budget["repr"] -= len(rendered)
            if len(rendered) > 8000 or result_budget["repr"] < 0:
                raise ValueError("result repr limit exceeded")
        except BaseException as exc:
            results.append({"status": "error", "type": type(exc).__name__, "message": str(exc)[:300]})
        else:
            results.append({"status": "ok", "repr": rendered, "value": tagged})
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    sys.__stdout__.write(json.dumps({"status": "ok", "results": results}))
except BaseException as exc:
    sys.__stdout__.write(json.dumps({"status": "setup_error", "type": type(exc).__name__, "message": str(exc)[:500]}))
"""


def _unsafe_identifier(name: str) -> bool:
    return name in _BLOCKED_NAMES or name.startswith("__") or name.endswith("__")


def _safe_default(node: ast.expr) -> bool:
    try:
        ast.literal_eval(node)
        return True
    except (ValueError, TypeError, MemoryError, RecursionError):
        pass
    if isinstance(node, ast.Name):
        return node.id in _SAFE_DEFAULT_NAMES
    if isinstance(node, ast.Call):
        return (
            isinstance(node.func, ast.Name)
            and node.func.id in _SAFE_DEFAULT_NAMES
            and not node.keywords
            and all(_safe_default(arg) for arg in node.args)
        )
    if isinstance(node, (ast.List, ast.Set, ast.Tuple)):
        return all(_safe_default(item) for item in node.elts)
    if isinstance(node, ast.Dict):
        return all(key is not None and _safe_default(key) and _safe_default(value) for key, value in zip(node.keys, node.values))
    return False


def _safe_decorator(node: ast.expr) -> bool:
    target = node.func if isinstance(node, ast.Call) else node
    safe_target = (
        isinstance(target, ast.Name) and target.id in {"cache", "lru_cache"}
    ) or (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "functools"
        and target.attr in {"cache", "lru_cache"}
    )
    if not safe_target:
        return False
    if not isinstance(node, ast.Call):
        return True
    return (
        all(_safe_default(arg) for arg in node.args)
        and all(keyword.arg in {"maxsize", "typed"} and _safe_default(keyword.value) for keyword in node.keywords)
    )


def _validate_submission_ast(tree: ast.Module) -> str:
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        return "ast_node_limit_exceeded"
    for node in nodes:
        if isinstance(node, _BLOCKED_AST_NODES):
            return f"unsafe_syntax:{type(node).__name__}"
        if isinstance(node, ast.comprehension) and node.is_async:
            return "unsafe_syntax:async_comprehension"
        if isinstance(node, ast.Name) and _unsafe_identifier(node.id):
            return f"unsafe_name:{node.id}"
        if isinstance(node, ast.arg) and _unsafe_identifier(node.arg):
            return f"unsafe_name:{node.arg}"
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _BLOCKED_ATTRIBUTES:
                return f"unsafe_attribute:{node.attr}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "type":
            if len(node.args) != 1 or node.keywords:
                return "unsafe_call:type"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _unsafe_identifier(node.name):
                return f"unsafe_name:{node.name}"
            if any(not _safe_decorator(decorator) for decorator in node.decorator_list):
                return "unsafe_decorator"
            defaults = [*node.args.defaults, *(item for item in node.args.kw_defaults if item is not None)]
            if any(not _safe_default(default) for default in defaults):
                return "unsafe_default"
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] not in _ALLOWED_IMPORT_ROOTS or any(part.startswith("_") for part in parts):
                    return "unsafe_import"
                if alias.asname and _unsafe_identifier(alias.asname):
                    return "unsafe_import_alias"
        if isinstance(node, ast.ImportFrom):
            parts = (node.module or "").split(".")
            if node.level or not node.module or parts[0] not in _ALLOWED_IMPORT_ROOTS or any(part.startswith("_") for part in parts):
                return "unsafe_import"
            for alias in node.names:
                bound_name = alias.asname or alias.name
                if alias.name == "*" or alias.name.startswith("_") or _unsafe_identifier(bound_name) or alias.name in _BLOCKED_NAMES:
                    return "unsafe_import_member"
    return ""


def _safe_top_level_assignment(node: ast.Assign | ast.AnnAssign) -> bool:
    if isinstance(node, ast.Assign):
        targets = node.targets
        value = node.value
    else:
        targets = [node.target]
        value = node.value
    return (
        all(isinstance(target, ast.Name) and not _unsafe_identifier(target.id) for target in targets)
        and (value is None or _safe_default(value))
    )


def _sanitize_module(code: str) -> tuple[Optional[str], str]:
    candidate = _strip_code_fence(code)
    if len(candidate.encode("utf-8", "surrogatepass")) > MAX_SOURCE_BYTES:
        return None, "source_size_limit_exceeded"
    try:
        tree = _parse_ast(candidate)
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        return None, f"syntax_error:{type(exc).__name__}:{exc}"
    error = _validate_submission_ast(tree)
    if error:
        return None, error
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
        or isinstance(node, (ast.Assign, ast.AnnAssign)) and _safe_top_level_assignment(node)
    ]
    ast.fix_missing_locations(tree)
    try:
        return ast.unparse(tree), "ok"
    except Exception as exc:
        return None, f"unparse_error:{type(exc).__name__}:{exc}"


_SANDBOX_PREFLIGHT_LOCK = threading.Lock()
_SANDBOX_PREFLIGHT_RESULT: Optional[str] = None


def _sandbox_command(script: str) -> list[str]:
    bwrap = shutil.which("bwrap")
    python_executable = os.path.realpath(sys.executable)
    runtime_prefix = os.path.realpath(sys.prefix)
    runtime_lib = os.path.join(runtime_prefix, "lib")
    multiarch = str(sysconfig.get_config_var("MULTIARCH") or "")
    system_lib = os.path.join("/usr/lib", multiarch) if multiarch else ""
    required = [python_executable, runtime_lib, system_lib, "/usr/lib64"]
    if not bwrap:
        raise RuntimeError("bwrap_not_found")
    missing = [path for path in required if not path or not os.path.exists(path)]
    if missing:
        raise RuntimeError("sandbox_runtime_missing:" + ",".join(missing))

    directory_targets: set[str] = {"/usr", "/usr/lib"}
    for target in (os.path.dirname(python_executable), runtime_prefix):
        current = Path(target)
        directory_targets.update(str(parent) for parent in (current, *current.parents) if str(parent) != "/")
    command = [
        bwrap,
        "--die-with-parent",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--tmpfs", "/",
        "--proc", "/proc",
        "--dev", "/dev",
        "--dir", "/work",
        "--tmpfs", "/tmp",
    ]
    for target in sorted(directory_targets, key=lambda value: (value.count("/"), value)):
        command.extend(("--dir", target))
    command.extend((
        "--ro-bind", python_executable, python_executable,
        "--ro-bind", runtime_lib, runtime_lib,
        "--ro-bind", system_lib, system_lib,
        "--ro-bind", "/usr/lib64", "/usr/lib64",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--clearenv",
        "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "PYTHONHASHSEED", "0",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "--setenv", "LANG", "C.UTF-8",
        "--setenv", "LC_ALL", "C.UTF-8",
        "--setenv", "HOME", "/nonexistent",
        "--setenv", "TMPDIR", "/tmp",
        "--chdir", "/work",
        python_executable, "-I", "-S", "-B", "-c", script,
    ))
    return command


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=2.0)
    except (subprocess.TimeoutExpired, ProcessLookupError):
        proc.kill()
        proc.wait()


def _run_capped_process(
    command: list[str],
    input_bytes: bytes,
    timeout: float,
) -> tuple[Optional[int], bytes, bytes, str]:
    clean_host_env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
    with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
        try:
            proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=stdout_file,
                stderr=stderr_file,
                start_new_session=True,
                close_fds=True,
                env=clean_host_env,
            )
        except OSError as exc:
            return None, b"", b"", f"process_error:{type(exc).__name__}:{exc}"
        try:
            proc.communicate(input=input_bytes, timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_process_group(proc)
            return None, b"", b"", "process_timeout"
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read(MAX_PROCESS_OUTPUT_BYTES + 1)
        stderr = stderr_file.read(MAX_PROCESS_OUTPUT_BYTES + 1)
    if len(stdout) > MAX_PROCESS_OUTPUT_BYTES or len(stderr) > MAX_PROCESS_OUTPUT_BYTES:
        return proc.returncode, stdout[:MAX_PROCESS_OUTPUT_BYTES], stderr[:MAX_PROCESS_OUTPUT_BYTES], "process_output_limit"
    return proc.returncode, stdout, stderr, "ok"


def _sandbox_preflight() -> str:
    global _SANDBOX_PREFLIGHT_RESULT
    if _SANDBOX_PREFLIGHT_RESULT is not None:
        return _SANDBOX_PREFLIGHT_RESULT
    with _SANDBOX_PREFLIGHT_LOCK:
        if _SANDBOX_PREFLIGHT_RESULT is not None:
            return _SANDBOX_PREFLIGHT_RESULT
        marker = "dynaeval-bwrap-ready"
        sentinel = os.path.abspath(__file__)
        script = (
            "import os\n"
            "expected={'HOME','LANG','LC_ALL','PATH','PWD','PYTHONDONTWRITEBYTECODE','PYTHONHASHSEED','TMPDIR'}\n"
            "assert os.getcwd() == '/work' and not os.listdir('/work') and not os.listdir('/tmp')\n"
            "assert set(os.environ) == expected and os.getpid() <= 2\n"
            f"assert not os.path.exists({sentinel!r})\n"
            f"print({marker!r})\n"
        )
        try:
            command = _sandbox_command(script)
        except (OSError, RuntimeError) as exc:
            _SANDBOX_PREFLIGHT_RESULT = f"sandbox_preflight_failed:{exc}"
            return _SANDBOX_PREFLIGHT_RESULT
        returncode, stdout, stderr, status = _run_capped_process(command, b"", 5.0)
        if status != "ok":
            result = f"sandbox_preflight_failed:{status}"
        elif returncode != 0 or stdout.decode("utf-8", "replace").strip() != marker:
            detail = stderr.decode("utf-8", "replace")[-300:]
            result = f"sandbox_preflight_failed:exit={returncode}:{detail}"
        else:
            result = "ok"
        _SANDBOX_PREFLIGHT_RESULT = result
        return result


def _run_python_function(
    code: str,
    function_name: str,
    tests: Iterable[dict[str, Any]],
    *,
    timeout: float = 22.0,
) -> tuple[Optional[list[dict[str, Any]]], str]:
    sanitized, status = _sanitize_module(code)
    if sanitized is None:
        return None, status
    preflight = _sandbox_preflight()
    if preflight != "ok":
        return None, preflight
    tests_list = list(tests)
    payload = json.dumps(
        {
            "code": sanitized,
            "function_name": function_name,
            "tests": [
                {
                    "args": [_encode_tagged(value) for value in test.get("args", [])],
                    "kwargs": {key: _encode_tagged(value) for key, value in test.get("kwargs", {}).items()},
                }
                for test in tests_list
            ],
            "per_test_timeout": 0.1,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    try:
        command = _sandbox_command(_PYTHON_OJ_HARNESS)
    except (OSError, RuntimeError) as exc:
        return None, f"sandbox_error:{exc}"
    returncode, stdout, stderr, status = _run_capped_process(command, payload, timeout)
    if status != "ok":
        return None, status
    if returncode != 0:
        detail = stderr.decode("utf-8", "replace")[-300:]
        return None, f"sandbox_exit:{returncode}:{detail}"
    stdout_text = stdout.decode("utf-8", "replace")
    try:
        decoded = json.loads(stdout_text.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        detail = stderr.decode("utf-8", "replace")[-300:]
        return None, f"invalid_harness_output:{detail}"
    if decoded.get("status") != "ok":
        return None, f"setup_error:{decoded.get('type')}:{decoded.get('message')}"
    results = decoded.get("results")
    if not isinstance(results, list) or len(results) != len(tests_list):
        return None, "invalid_result_count"
    return results, "ok"


def _is_len_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "len"
        and len(node.args) == 1
        and not node.keywords
    )


def _numeric_constant(node: ast.AST) -> Optional[int | float]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    return None


def _len_empty_comparison(node: ast.Compare) -> bool:
    operands = [node.left, *node.comparators]
    for left, operator, right in zip(operands, node.ops, operands[1:]):
        if _is_len_call(left):
            constant = _numeric_constant(right)
            if constant == 0 and isinstance(operator, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot, ast.LtE, ast.Gt)):
                return True
            if constant == 1 and isinstance(operator, (ast.Lt, ast.GtE)):
                return True
        if _is_len_call(right):
            constant = _numeric_constant(left)
            if constant == 0 and isinstance(operator, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot, ast.GtE, ast.Lt)):
                return True
            if constant == 1 and isinstance(operator, (ast.Gt, ast.LtE)):
                return True
    return False


def _uses_len_empty_check(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and _len_empty_comparison(node):
            return True
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) and _is_len_call(node.operand):
            return True
        if isinstance(node, ast.BoolOp) and any(_is_len_call(value) for value in node.values):
            return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "bool"
            and len(node.args) == 1
            and _is_len_call(node.args[0])
        ):
            return True
        if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert)) and _is_len_call(node.test):
            return True
    return False


def _static_constraint_error(code: str, function_name: str, constraints: StaticConstraints) -> str:
    sanitized, status = _sanitize_module(code)
    if sanitized is None:
        return status
    try:
        tree = _parse_ast(sanitized)
    except SyntaxError as exc:
        return f"syntax_error:{exc}"
    defined = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    if function_name not in defined:
        return f"required_function_missing:{function_name}"
    missing_helpers = set(constraints.required_helpers) - defined
    if missing_helpers:
        return "required_helpers_missing:" + ",".join(sorted(missing_helpers))
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    forbidden = set(constraints.banned_calls) & called
    if forbidden:
        return "banned_calls_used:" + ",".join(sorted(forbidden))
    has_loop = any(isinstance(node, (ast.For, ast.AsyncFor, ast.While)) for node in ast.walk(tree))
    if constraints.require_loop and not has_loop:
        return "required_loop_missing"
    if constraints.forbid_loop and has_loop:
        return "forbidden_loop_used"
    recursive = function_name in called
    if constraints.require_recursion and not recursive:
        return "required_recursion_missing"
    if constraints.forbid_recursion and recursive:
        return "forbidden_recursion_used"
    if constraints.forbid_len_empty_check and _uses_len_empty_check(tree):
        return "forbidden_len_empty_check_used"
    return ""


def _coverage_profile(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return f"bool:{value}"
    if isinstance(value, (int, float)):
        if value < 0:
            return "number:negative"
        if value == 0:
            return "number:zero"
        return "number:positive"
    if isinstance(value, str):
        return "str:empty" if not value else ("str:short" if len(value) <= 3 else "str:long")
    if isinstance(value, (list, tuple, set, frozenset, dict)):
        return f"{type(value).__name__}:empty" if not value else f"{type(value).__name__}:nonempty"
    return type(value).__name__


def _effective_pair_selection(
    valid_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Choose deterministic tests with output, argument and boundary diversity."""
    selected_indices: list[int] = []
    selected_set: set[int] = set()

    def add(index: int) -> None:
        if 0 <= index < len(valid_pairs) and index not in selected_set and len(selected_indices) < MAX_VALID_TESTS:
            selected_indices.append(index)
            selected_set.add(index)

    # First preserve every distinct observable reference result (up to a
    # bounded number); this prevents an initial run of trivial []/False cases
    # from consuming the whole plan.
    seen_outputs: set[str] = set()
    for index, (_test, result) in enumerate(valid_pairs):
        try:
            key = json.dumps(result.get("value"), sort_keys=True, ensure_ascii=False)
        except (TypeError, ValueError):
            key = str(result.get("repr", ""))
        if key not in seen_outputs:
            seen_outputs.add(key)
            add(index)
        if len(seen_outputs) >= 24:
            break

    # Cover empty/normal/boundary-like classes independently for each
    # positional argument whenever the reference accepts them.
    max_arity = max((len(test.get("args", [])) for test, _result in valid_pairs), default=0)
    for position in range(max_arity):
        seen_profiles: set[str] = set()
        seen_values: set[str] = set()
        for index, (test, _result) in enumerate(valid_pairs):
            args = test.get("args", [])
            if position >= len(args):
                continue
            value = args[position]
            profile = _coverage_profile(value)
            try:
                value_key = json.dumps(value, sort_keys=True, ensure_ascii=False)
            except (TypeError, ValueError):
                value_key = repr(value)
            if profile not in seen_profiles or len(seen_values) < 6 and value_key not in seen_values:
                seen_profiles.add(profile)
                seen_values.add(value_key)
                add(index)
            if len(seen_values) >= 8 and len(seen_profiles) >= 3:
                break

    # Even spacing reaches later cross-argument combinations before filling
    # any remaining slots in stable source order.
    if valid_pairs:
        slots = min(32, len(valid_pairs))
        for offset in range(slots):
            add(round(offset * (len(valid_pairs) - 1) / max(1, slots - 1)))
    for index in range(len(valid_pairs)):
        add(index)
        if len(selected_indices) >= MAX_VALID_TESTS:
            break
    return [valid_pairs[index] for index in selected_indices]


def _plan_coverage_detail(selected: list[tuple[dict[str, Any], dict[str, Any]]]) -> str:
    output_keys: set[str] = set()
    profiles: set[str] = set()
    empty_tests = 0
    for test, result in selected:
        output_keys.add(json.dumps(result.get("value"), sort_keys=True, ensure_ascii=False))
        args = test.get("args", [])
        arg_profiles = {_coverage_profile(value) for value in args}
        profiles.update(arg_profiles)
        if any(profile.endswith(":empty") for profile in arg_profiles):
            empty_tests += 1
    return f"outputs={len(output_keys)} profiles={len(profiles)} empty_tests={empty_tests}"


def build_reference_plan(prompt: str, reference: str, contract: CodeTaskContract) -> ReferencePlan:
    if not contract.valid:
        return ReferencePlan(False, "code_oj_contract_invalid", contract.problem, contract.required_function, reference, (), (), contract.constraints)
    if contract.kind not in {"implementation", "function_body"}:
        return ReferencePlan(False, "code_oj_not_implementation", "", contract.required_function, reference, (), (), contract.constraints)
    function_name = contract.required_function
    if not function_name:
        return ReferencePlan(False, "code_oj_missing_required_function", "", None, reference, (), (), contract.constraints)
    reference_code = reference
    if contract.kind == "function_body":
        wrapped = _wrap_body(reference, contract.wrapper_signature)
        if wrapped is None:
            return ReferencePlan(
                False,
                "code_oj_invalid_function_body_reference",
                contract.wrapper_signature,
                function_name,
                reference,
                (),
                (),
                contract.constraints,
                kind=contract.kind,
                wrapper_signature=contract.wrapper_signature,
            )
        reference_code = wrapped
    ref_names = python_function_names(reference_code)
    if function_name not in ref_names:
        return ReferencePlan(False, "code_oj_reference_function_mismatch", f"required={function_name} defined={ref_names}", function_name, reference, (), (), contract.constraints)
    constraint_error = _static_constraint_error(reference_code, function_name, contract.constraints)
    if constraint_error:
        return ReferencePlan(False, "code_oj_reference_constraint_error", constraint_error, function_name, reference, (), (), contract.constraints)
    candidate_tests = build_candidate_tests(reference_code, function_name, prompt)
    if not candidate_tests:
        return ReferencePlan(False, "code_oj_no_candidate_tests", "", function_name, reference, (), (), contract.constraints)
    results, status = _run_python_function(reference_code, function_name, candidate_tests)
    if results is None:
        return ReferencePlan(False, "code_oj_reference_error", status, function_name, reference, (), (), contract.constraints)
    valid_pairs = [
        (test, result)
        for test, result in zip(candidate_tests, results)
        if result.get("status") == "ok"
    ]
    if len(valid_pairs) < MIN_VALID_TESTS:
        return ReferencePlan(
            False,
            "code_oj_insufficient_valid_tests",
            f"valid={len(valid_pairs)} required={MIN_VALID_TESTS} candidates={len(candidate_tests)}",
            function_name,
            reference,
            tuple(test for test, _result in valid_pairs),
            tuple(result for _test, result in valid_pairs),
            contract.constraints,
        )
    selected = _effective_pair_selection(valid_pairs)
    repeat_results, repeat_status = _run_python_function(
        reference_code,
        function_name,
        [test for test, _result in selected],
    )
    if repeat_results is None or len(repeat_results) != len(selected):
        return ReferencePlan(
            False,
            "code_oj_reference_nondeterministic",
            f"repeat_status={repeat_status}",
            function_name,
            reference_code,
            tuple(test for test, _result in selected),
            tuple(result for _test, result in selected),
            contract.constraints,
            kind=contract.kind,
            wrapper_signature=contract.wrapper_signature,
        )
    for index, ((test, expected), repeated) in enumerate(zip(selected, repeat_results)):
        if repeated.get("status") != "ok" or not _result_equal(repeated, expected):
            return ReferencePlan(
                False,
                "code_oj_reference_nondeterministic",
                f"index={index} test={test} first={expected} repeat={repeated}",
                function_name,
                reference_code,
                tuple(item for item, _result in selected),
                tuple(result for _item, result in selected),
                contract.constraints,
                kind=contract.kind,
                wrapper_signature=contract.wrapper_signature,
            )
    return ReferencePlan(
        True,
        "code_oj_reference_valid",
        f"valid={len(valid_pairs)} selected={len(selected)} candidates={len(candidate_tests)} "
        + _plan_coverage_detail(selected),
        function_name,
        reference_code,
        tuple(test for test, _result in selected),
        tuple(result for _test, result in selected),
        contract.constraints,
        kind=contract.kind,
        wrapper_signature=contract.wrapper_signature,
    )


def _values_equal(left: Any, right: Any, tolerance: float = 1e-6) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float, Decimal)) and isinstance(right, (int, float, Decimal)):
        try:
            return abs(Decimal(str(left)) - Decimal(str(right))) <= Decimal(str(tolerance))
        except InvalidOperation:
            return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_values_equal(a, b, tolerance) for a, b in zip(left, right))
    if isinstance(left, dict):
        return set(left) == set(right) and all(_values_equal(left[key], right[key], tolerance) for key in left)
    if isinstance(left, (set, frozenset)):
        if len(left) != len(right):
            return False
        unmatched = list(right)
        for item in left:
            index = next((i for i, candidate in enumerate(unmatched) if _values_equal(item, candidate, tolerance)), None)
            if index is None:
                return False
            unmatched.pop(index)
        return True
    return left == right


def _repr_equal(predicted: str, expected: str) -> bool:
    try:
        left = ast.literal_eval(predicted)
        right = ast.literal_eval(expected)
    except Exception:
        return str(predicted).strip() == str(expected).strip()
    return _values_equal(left, right)


def _result_equal(predicted: dict[str, Any], expected: dict[str, Any]) -> bool:
    try:
        return _values_equal(
            _decode_tagged(predicted["value"]),
            _decode_tagged(expected["value"]),
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return _repr_equal(str(predicted.get("repr", "")), str(expected.get("repr", "")))


def _signature_fingerprint(code: str, function_name: str) -> Optional[tuple[Any, ...]]:
    node = _function_node(code, function_name)
    if node is None:
        return None
    def rendered(value: Optional[ast.expr]) -> Optional[str]:
        if value is None:
            return None
        try:
            return ast.dump(value, include_attributes=False)
        except Exception:
            return None
    return (
        tuple((arg.arg, rendered(arg.annotation)) for arg in node.args.posonlyargs),
        tuple((arg.arg, rendered(arg.annotation)) for arg in node.args.args),
        tuple(rendered(default) for default in node.args.defaults),
        (
            (node.args.vararg.arg, rendered(node.args.vararg.annotation))
            if node.args.vararg
            else None
        ),
        tuple((arg.arg, rendered(arg.annotation)) for arg in node.args.kwonlyargs),
        tuple(rendered(default) for default in node.args.kw_defaults),
        (
            (node.args.kwarg.arg, rendered(node.args.kwarg.annotation))
            if node.args.kwarg
            else None
        ),
        rendered(node.returns),
    )


def grade_implementation(predicted_code: str, plan: ReferencePlan) -> OJGrade:
    if not plan.valid or not plan.function_name:
        return OJGrade(False, plan.method, plan.detail)
    function_name = plan.function_name
    candidate_code = predicted_code
    if plan.kind == "function_body":
        wrapped = _wrap_body(predicted_code, plan.wrapper_signature)
        if wrapped is None:
            return OJGrade(False, "code_oj_incomplete_function_body", "")
        candidate_code = wrapped
    names = python_function_names(candidate_code)
    if function_name not in names:
        return OJGrade(False, "code_oj_required_function_mismatch", f"required={function_name} defined={names}")
    expected_signature = _signature_fingerprint(plan.reference_code, function_name)
    actual_signature = _signature_fingerprint(candidate_code, function_name)
    if expected_signature is None or actual_signature != expected_signature:
        return OJGrade(
            False,
            "code_oj_signature_mismatch",
            f"required={expected_signature} got={actual_signature}",
        )
    constraint_error = _static_constraint_error(candidate_code, function_name, plan.constraints)
    if constraint_error:
        return OJGrade(False, "code_oj_static_constraint_failure", constraint_error)
    results, status = _run_python_function(candidate_code, function_name, plan.tests)
    if results is None:
        return OJGrade(False, "code_oj_model_error", status)
    for index, (test, expected, actual) in enumerate(zip(plan.tests, plan.expected, results)):
        if actual.get("status") != "ok":
            return OJGrade(False, "code_oj_runtime_error", f"index={index} test={test} error={actual}")
        if not _result_equal(actual, expected):
            return OJGrade(
                False,
                "code_oj_wrong_answer",
                f"index={index} test={test} expected={expected.get('repr')} got={actual.get('repr')}",
            )
    return OJGrade(True, "code_oj_behavior_and_contract", f"passed={len(plan.tests)}")


def _literal_assignment_value(code: str, target_name: str) -> tuple[bool, Any, str]:
    candidate = _strip_code_fence(code)
    try:
        tree = _parse_ast(candidate)
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        return False, None, f"syntax_error:{type(exc).__name__}:{exc}"
    meaningful = [
        node
        for node in tree.body
        if not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
    ]
    if len(meaningful) != 1:
        return False, None, "assignment_must_be_the_only_statement"
    node = meaningful[0]
    value_node: Optional[ast.expr] = None
    actual_target = ""
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        actual_target = node.targets[0].id
        value_node = node.value
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
        actual_target = node.target.id
        value_node = node.value
    if actual_target != target_name or value_node is None:
        return False, None, f"required_assignment={target_name} got={actual_target or 'none'}"
    try:
        return True, ast.literal_eval(value_node), ""
    except (ValueError, TypeError, MemoryError, RecursionError) as exc:
        return False, None, f"assignment_rhs_not_literal:{type(exc).__name__}:{exc}"


def grade_assignment(
    *,
    predicted: str,
    prompt: str,
    reference: str,
    contract: CodeTaskContract,
) -> OJGrade:
    del prompt
    target = contract.assignment_name
    if not contract.valid or contract.kind != "assignment" or not target:
        return OJGrade(False, "code_assignment_contract_invalid", contract.problem)
    ref_ok, expected, ref_error = _literal_assignment_value(reference, target)
    if not ref_ok:
        return OJGrade(False, "code_assignment_reference_invalid", ref_error)
    pred_ok, actual, pred_error = _literal_assignment_value(predicted, target)
    if not pred_ok:
        return OJGrade(False, "code_assignment_model_invalid", pred_error)
    correct = _values_equal(actual, expected)
    return OJGrade(
        correct,
        "code_assignment_typed_value" if correct else "code_assignment_wrong_value",
        "" if correct else f"expected={expected!r} got={actual!r}",
    )


def grade_body(
    *,
    predicted: str,
    prompt: str,
    reference: str,
    contract: CodeTaskContract,
) -> OJGrade:
    plan = build_reference_plan(prompt, reference, contract)
    return grade_implementation(predicted, plan)
