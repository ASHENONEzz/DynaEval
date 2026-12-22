"""
evaluation/answer_checker.py — Domain-aware answer correctness checking.

Each domain uses a different comparison strategy:
  math:      numeric / symbolic equivalence (via sympy or string normalization)
  code:      exact string match on normalised output (or test-based if available)
  database:  read-only SQLite execution equivalence when a Spider db_id exists
  planning:  normalised string match with synonym expansion
"""

from __future__ import annotations

import ast
import json
import re
import signal
import sqlite3
import subprocess
import sys
import os
import time
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class AnswerCheckResult:
    correct: bool
    score: float
    method: str
    judge_status: str = "not_needed"
    judge_error: str = ""


@dataclass(frozen=True)
class JudgeDecision:
    correct: bool
    status: str
    error: str = ""


@dataclass(frozen=True)
class DatabaseExecutionResult:
    ok: bool
    rows: tuple[tuple[Any, ...], ...] = ()
    column_count: int = 0
    error: str = ""


class DatabaseScoringInfrastructureError(RuntimeError):
    """Raised when SQLite/reference infrastructure cannot support grading."""


class _SympyTimeout(Exception):
    """Raised by SIGALRM when sympy takes too long."""


def _sympy_alarm(signum, frame):  # noqa: ANN001
    raise _SympyTimeout


def check_answer(
    predicted: str,
    reference: str,
    domain: str,
    tolerance: float = 1e-6,
    judge_model: Optional[str] = None,
    raw_response: Optional[str] = None,
) -> Tuple[bool, float]:
    """
    Compare predicted and reference answers.

    Rule-based checks run first.  For non-code domains, if they all fail and
    judge_model is given, an LLM judge is called as a final fallback.  Code
    answers do not use the LLM judge; implementation answers are checked by
    deterministic subprocess execution when possible.

    Returns (is_correct, score) where score is 0.0 or 1.0.
    """
    result = check_answer_detailed(
        predicted=predicted,
        reference=reference,
        domain=domain,
        tolerance=tolerance,
        judge_model=judge_model,
        raw_response=raw_response,
    )
    return result.correct, result.score


def check_answer_detailed(
    predicted: str,
    reference: str,
    domain: str,
    tolerance: float = 1e-6,
    judge_model: Optional[str] = None,
    raw_response: Optional[str] = None,
    question: str = "",
    environment: Optional[Dict[str, Any]] = None,
    source_id: str = "",
) -> AnswerCheckResult:
    """Compare answers and expose how the decision was reached."""
    predicted = str(predicted).strip()
    reference = str(reference).strip()
    raw_response = str(raw_response or "").strip()

    if not predicted:
        return AnswerCheckResult(False, 0.0, "empty_prediction")

    method = "rule_mismatch"
    if domain == "math":
        correct = _math_check(predicted, reference, tolerance)
        method = "math_equivalence" if correct else method
    elif domain == "code" and _looks_like_source_code(reference):
        required_names = _required_code_identifiers(question, environment or {})
        correct, method = _code_check_with_method(
            predicted,
            reference,
            required_names,
            question=question,
            environment=environment or {},
            tolerance=tolerance,
        )
    elif domain == "code":
        correct = _value_check(predicted, reference, tolerance)
        method = "typed_value" if correct else "typed_value_mismatch"
        if not correct and raw_response:
            correct = _raw_final_value_check(raw_response, reference, tolerance)
            if correct:
                method = "raw_final_value"
        if not correct:
            correct, exec_method = _code_value_execution_check(
                raw_response or predicted,
                reference,
                tolerance,
                question=question,
                environment=environment or {},
            )
            if correct:
                method = exec_method
    elif domain == "database":
        db_id = _database_id(source_id, environment or {})
        if db_id:
            correct, method = _spider_execution_check(predicted, reference, db_id=db_id)
        else:
            # Preserve the legacy checker for older database tasks that never
            # carried a Spider database id. Current v12 database evaluation
            # preflights db_id/database/reference availability and therefore
            # never reaches this fallback.
            correct = _sql_check(predicted, reference)
            method = "sql_equivalence" if correct else method
    elif domain == "planning":
        correct = _planning_check(predicted, reference, tolerance)
        method = "planning_equivalence" if correct else method
    else:
        correct = _string_check(predicted, reference)
        method = "string_equivalence" if correct else method

    if correct:
        return AnswerCheckResult(True, 1.0, method)

    if domain == "code":
        return AnswerCheckResult(False, 0.0, method, judge_status="disabled_for_code")

    if not judge_model:
        status = "disabled" if domain == "code" and _looks_like_source_code(reference) else "not_needed"
        return AnswerCheckResult(False, 0.0, method, judge_status=status)

    environment_text = json.dumps(environment or {}, ensure_ascii=False, sort_keys=True)
    decision = _llm_judge(
        predicted,
        reference,
        domain,
        judge_model,
        raw_response,
        str(question or ""),
        environment_text,
    )
    return AnswerCheckResult(
        decision.correct,
        1.0 if decision.correct else 0.0,
        "llm_judge" if decision.status == "ok" else method,
        judge_status=decision.status,
        judge_error=decision.error,
    )


# ---------------------------------------------------------------------------
# LLM-as-judge fallback
# ---------------------------------------------------------------------------

_JUDGE_PROMPT_WITH_CONTEXT = """\
You are a judge for a benchmark evaluation.
Determine whether the model's full response is correct given the reference answer.

Domain: {domain}
Current question: {question}
Current environment constraints: {environment}
Reference answer: {reference}
Model's full response:
{raw_response}

Judgement rules:
- Find the FINAL answer in the model's response (ignore intermediate steps).
- A numeric answer is correct even when it includes units (e.g. "36 seconds" matches "36").
- Mathematically equivalent representations are correct (e.g. "4/34" matches "2/17"; "90π" matches "90*pi").
- For code: equivalent expression or logic is correct.
- For code: function names and local variable names may differ unless the question explicitly fixes them.
- For code: judge behavior and required constraints, not textual similarity.
- Equivalent SQL queries with minor formatting differences are correct.
- Do NOT accept clearly wrong values.

Reply with ONLY the single word YES or NO."""

_JUDGE_PROMPT = """\
You are an answer equivalence judge for a math/code/database/planning benchmark.
Determine whether the student's answer is correct given the reference answer.

Domain: {domain}
Reference answer: {reference}
Student's answer: {predicted}

Judgement rules:
- A numeric answer is correct even when the student includes units
  (e.g. "36 seconds" matches reference "36").
- Different but mathematically equivalent representations are correct
  (e.g. "4/34" matches "2/17"; "\\(90\\pi\\)" matches "90π").
- Equivalent SQL queries with minor formatting differences are correct.
- If the student answer contains a full calculation chain, the final
  value is what matters.
- Do NOT accept clearly wrong numeric values.

Reply with ONLY the single word YES or NO."""



def _llm_judge(
    predicted: str,
    reference: str,
    domain: str,
    model: str,
    raw_response: str = "",
    question: str = "",
    environment: str = "{}",
) -> JudgeDecision:
    """Call an LLM to decide if predicted is equivalent to reference.

    When raw_response is provided, the judge sees the model's full output for
    better accuracy (avoids errors caused by imperfect regex extraction).
    Results are cached to avoid redundant calls.
    Returns an explicit status so infrastructure failures are not hidden as
    model-answer failures.
    """
    import model as model_module  # dynaeval root model.py

    if raw_response:
        prompt = _JUDGE_PROMPT_WITH_CONTEXT.format(
            domain=domain,
            question=question or "(not provided)",
            environment=environment,
            reference=reference,
            raw_response=raw_response[:6000],
        )
    else:
        prompt = _JUDGE_PROMPT.format(
            domain=domain,
            reference=reference,
            predicted=predicted,
        )

    last_error = ""
    for attempt in range(3):
        try:
            client = model_module._get_judge_client()
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=4,
            )
            response = (resp.choices[0].message.content or "").strip().upper()
            if response.startswith("YES"):
                return JudgeDecision(True, "ok")
            if response.startswith("NO"):
                return JudgeDecision(False, "ok")
            return JudgeDecision(False, "invalid_response", response[:160])
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"[:500]
            if attempt < 2:
                time.sleep(0.5 * (2**attempt))
    return JudgeDecision(False, "error", last_error)


# ---------------------------------------------------------------------------
# Domain-specific checkers
# ---------------------------------------------------------------------------

def _math_check(pred: str, ref: str, tolerance: float) -> bool:
    """Try numeric comparison first, then symbolic, then string."""
    if _math_check_single(pred, ref, tolerance):
        return True

    # If pred is a calculation chain (e.g. "$|w| = ... = \frac{5}{13}$"),
    # extract the last value after the final "=" and compare against ref.
    pred_tail = _extract_chain_tail(pred)
    if pred_tail is not None and pred_tail != pred:
        if _math_check_single(pred_tail, ref, tolerance):
            return True

    # If ref is a calculation chain (e.g. "4/34 = 2/17"),
    # compare pred against the last canonical value in the chain.
    ref_tail = _extract_chain_tail(ref)
    if ref_tail is not None and ref_tail != ref:
        if _math_check_single(pred, ref_tail, tolerance):
            return True
        # Also try pred_tail vs ref_tail (both sides are chains)
        if pred_tail is not None and pred_tail != pred:
            if _math_check_single(pred_tail, ref_tail, tolerance):
                return True

    return False


def _extract_chain_tail(s: str) -> Optional[str]:
    """Extract the last value from a '=' chain expression.

    E.g. "$A = B = C = 5/13$" → "5/13"
    Returns None if the string has no '=' or the tail is empty.
    """
    if "=" not in s:
        return None
    # Strip outer LaTeX delimiters first
    stripped = re.sub(r"\\\(|\\\)|\\\[|\\\]|\$+", "", s).strip()
    parts = stripped.split("=")
    if len(parts) < 2:
        return None
    tail = parts[-1].strip()
    return tail if tail else None


def _math_check_single(pred: str, ref: str, tolerance: float) -> bool:
    """Core single-value math comparison: numeric → multi-value → sympy → string."""
    pred_val = _parse_number(pred)
    ref_val = _parse_number(ref)

    if pred_val is not None and ref_val is not None:
        return abs(pred_val - ref_val) <= tolerance

    # Handle comma-separated multi-value answers (e.g. "-3, 1" or "-2, 1")
    if _is_multi_value(ref):
        return _multi_value_check(pred, ref, tolerance)

    # Symbolic comparison via sympy — guard against long/complex strings
    # that cause sympy to hang (e.g. full sentences extracted by mistake).
    # A 2-second SIGALRM hard-kills runaway computations (Linux/macOS only).
    if len(pred) <= 100 and len(ref) <= 100:
        old_handler = None
        try:
            import sympy
            old_handler = signal.signal(signal.SIGALRM, _sympy_alarm)
            signal.alarm(2)  # 2-second timeout
            pred_expr = sympy.sympify(_normalize_math_sympy(pred))
            ref_expr = sympy.sympify(_normalize_math_sympy(ref))
            diff = sympy.simplify(pred_expr - ref_expr)
            result = (diff == 0)
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
            return result
        except Exception:
            if old_handler is not None:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)

    # Fallback: normalised string
    return _normalize_str(pred) == _normalize_str(ref)


def _code_check(pred: str, ref: str) -> bool:
    """Compare implementations by text first, then canonical Python AST."""
    return _code_check_with_method(pred, ref)[0]


def _code_check_with_method(
    pred: str,
    ref: str,
    required_names: Optional[set[str]] = None,
    question: str = "",
    environment: Optional[Dict[str, Any]] = None,
    tolerance: float = 1e-6,
) -> Tuple[bool, str]:
    if _normalize_code(pred) == _normalize_code(ref):
        return True, "code_exact"
    if _code_snippet_contained_in_prediction(pred, ref):
        return True, "code_snippet_contains"
    pred_ast = _canonical_python_ast(pred)
    ref_ast = _canonical_python_ast(ref)
    if pred_ast is not None and pred_ast == ref_ast:
        return True, "code_ast_equivalent"
    if _python_code_behavior_check(
        pred,
        ref,
        required_names=required_names or set(),
        question=question,
        environment=environment or {},
        tolerance=tolerance,
    ):
        return True, "code_subprocess_behavior"
    if required_names and not _defines_required_code_identifiers(pred, required_names):
        return False, "code_required_identifier_mismatch"
    return False, "code_subprocess_mismatch"


_PYTHON_CALL_HARNESS = r"""
import json
import sys

payload = json.loads(sys.stdin.read())
namespace = {"__name__": "__dynaeval_submission__"}
try:
    exec(payload["code"], namespace, namespace)
    func = namespace.get(payload["function_name"])
    if not callable(func):
        raise TypeError(f"{payload['function_name']} is not callable")
    results = []
    for args in payload["tests"]:
        try:
            value = func(*args)
        except BaseException as exc:
            results.append({
                "status": "error",
                "type": type(exc).__name__,
                "message": str(exc)[:200],
            })
        else:
            results.append({"status": "ok", "repr": repr(value)})
    print(json.dumps({"status": "ok", "results": results}))
except BaseException as exc:
    print(json.dumps({
        "status": "setup_error",
        "type": type(exc).__name__,
        "message": str(exc)[:500],
    }))
"""


def _python_function_names(code: str) -> list[str]:
    try:
        tree = ast.parse(_strip_outer_code_fence(code))
    except (SyntaxError, ValueError):
        return []
    return [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def _select_python_function(code: str, required_names: set[str]) -> Optional[str]:
    names = _python_function_names(code)
    if not names:
        return None
    for name in sorted(required_names):
        if name in names:
            return name
    return names[0]


def _python_function_arg_names(code: str, function_name: str) -> list[str]:
    try:
        tree = ast.parse(_strip_outer_code_fence(code))
    except (SyntaxError, ValueError):
        return []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            return [arg.arg for arg in [*node.args.posonlyargs, *node.args.args]]
    return []


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


def _env_value_for_arg(arg_name: str, environment: Dict[str, Any]) -> tuple[bool, Any]:
    aliases = [
        arg_name,
        f"target_{arg_name}",
        f"{arg_name}_value",
        f"input_{arg_name}",
    ]
    lowered = arg_name.lower()
    if lowered in {"l1", "lst1", "list1", "arr1", "array1", "xs1"}:
        aliases.extend(["list1", "input_list1", "first_list", "left_list"])
    if lowered in {"l2", "lst2", "list2", "arr2", "array2", "xs2"}:
        aliases.extend(["list2", "input_list2", "second_list", "right_list"])
    if lowered in {"n", "num", "number", "index", "idx", "k"}:
        aliases.extend(["target_n", "current_n", "n", "num", "number", "target_index"])
    if lowered in {"lst", "list", "arr", "array", "nums", "numbers", "input_list"}:
        aliases.extend(["input_list", "numbers", "nums", "lst", "array", "values"])
    if lowered in {"s", "string", "text", "paren_string"}:
        aliases.extend(["input_string", "string", "text", "paren_string"])
    if lowered in {"a", "x"}:
        aliases.extend(["input_a", "side_a", "a", "x"])
    if lowered in {"b", "y"}:
        aliases.extend(["input_b", "side_b", "b", "y"])
    if lowered in {"c", "z"}:
        aliases.extend(["input_c", "side_c", "c", "z"])

    for key in aliases:
        if key in environment:
            return True, _jsonable(environment[key])
    return False, None


def _environment_tests_for_function(
    code: str,
    function_name: str,
    environment: Dict[str, Any],
) -> list[list[Any]]:
    arg_names = _python_function_arg_names(code, function_name)
    if not arg_names:
        return [[]]
    args: list[Any] = []
    for arg_name in arg_names:
        found, value = _env_value_for_arg(arg_name, environment)
        if not found:
            return []
        args.append(value)
    return [args]


def _generic_values_for_arg(arg_name: str) -> list[Any]:
    lowered = arg_name.lower()
    if lowered in {"s", "string", "text", "paren_string"} or "str" in lowered:
        return ["", "abc", "(()())", "(()()) (())"]
    list_like_names = {
        "lst",
        "list",
        "arr",
        "array",
        "nums",
        "numbers",
        "input_list",
        "values",
        "items",
        "elements",
        "sequence",
        "data",
        "grades",
        "q",
    }
    if lowered in list_like_names or lowered.endswith(("_list", "_array", "_values")):
        values: list[Any] = [[], [1], [1, 2, 3], [3, 1, 2], [-1, 0, 2]]
        if lowered == "grades":
            values.extend([[4.0, 3.8, 3.4], [3.0, 2.8, 2.4], [2.0, 1.5, 0.0]])
        return values
    if lowered in {"x", "y", "z", "a", "b", "c", "n", "num", "number", "k", "i"}:
        return [0, 1, 2, 3, 5, 10]
    return [0, 1, 2, 3]


def _generic_tests_for_function(
    code: str,
    function_name: str,
    environment: Dict[str, Any],
    limit: int = 32,
) -> list[list[Any]]:
    import itertools

    env_tests = _environment_tests_for_function(code, function_name, environment)
    arg_names = _python_function_arg_names(code, function_name)
    if not arg_names:
        return env_tests or [[]]
    value_sets = [_generic_values_for_arg(name) for name in arg_names]
    tests = [list(args) for args in itertools.product(*value_sets)]
    combined = []
    seen = set()
    for test in [*env_tests, *tests]:
        key = json.dumps(test, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            combined.append(test)
            seen.add(key)
        if len(combined) >= limit:
            break
    return combined


def _run_python_function(
    code: str,
    function_name: str,
    tests: list[list[Any]],
    timeout: float = 3.0,
) -> Optional[list[dict]]:
    payload = json.dumps({
        "code": _strip_outer_code_fence(code),
        "function_name": function_name,
        "tests": tests,
    })
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _PYTHON_CALL_HARNESS],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    try:
        decoded = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return None
    if decoded.get("status") != "ok":
        return None
    results = decoded.get("results")
    return results if isinstance(results, list) else None


def _python_code_behavior_check(
    pred: str,
    ref: str,
    required_names: set[str],
    question: str,
    environment: Dict[str, Any],
    tolerance: float,
) -> bool:
    del question  # Reserved for future prompt-derived test generation.
    pred_func = _select_python_function(pred, required_names)
    ref_func = _select_python_function(ref, required_names)
    if pred_func is None or ref_func is None:
        return False

    env_tests = _environment_tests_for_function(ref, ref_func, environment)
    tests = env_tests or _generic_tests_for_function(ref, ref_func, environment)
    if not tests:
        return False

    ref_results = _run_python_function(ref, ref_func, tests)
    pred_results = _run_python_function(pred, pred_func, tests)
    if ref_results is None or pred_results is None or len(ref_results) != len(pred_results):
        return False

    compared = 0
    for ref_result, pred_result in zip(ref_results, pred_results):
        if ref_result.get("status") != "ok":
            continue
        compared += 1
        if pred_result.get("status") != "ok":
            return False
        if not _value_check(str(pred_result.get("repr", "")), str(ref_result.get("repr", "")), tolerance):
            return False
    return compared > 0


def _code_value_execution_check(
    response: str,
    reference: str,
    tolerance: float,
    question: str,
    environment: Dict[str, Any],
) -> Tuple[bool, str]:
    del question
    code = _extract_code_candidate(str(response))
    if not _looks_like_source_code(code):
        return False, "code_value_execution_not_applicable"

    required_names = _required_code_identifiers("", environment)
    function_name = _select_python_function(code, required_names)
    if function_name is None:
        return False, "code_value_execution_no_function"

    tests = _environment_tests_for_function(code, function_name, environment)
    if not tests:
        return False, "code_value_execution_no_environment_call"
    results = _run_python_function(code, function_name, tests[:1])
    if not results or results[0].get("status") != "ok":
        return False, "code_value_execution_error"
    if _value_check(str(results[0].get("repr", "")), reference, tolerance):
        return True, "code_subprocess_value"
    return False, "code_subprocess_value_mismatch"


def _required_code_identifiers(question: str, environment: Dict[str, Any]) -> set[str]:
    required = set()
    configured_name = environment.get("function_name")
    if isinstance(configured_name, str) and re.fullmatch(r"[A-Za-z_]\w*", configured_name.strip()):
        required.add(configured_name.strip())
    patterns = (
        r"\bfunction\s+named\s+`?([A-Za-z_]\w*)`?",
        r"\bimplement\s+(?:the\s+)?(?:python\s+)?function\s+`?([A-Za-z_]\w*)\s*\(",
    )
    for pattern in patterns:
        required.update(re.findall(pattern, str(question), flags=re.IGNORECASE))
    return required


def _defines_required_code_identifiers(code: str, required_names: set[str]) -> bool:
    try:
        tree = ast.parse(_strip_outer_code_fence(code))
    except (SyntaxError, ValueError):
        return False
    defined = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    return required_names <= defined


def _looks_like_source_code(text: str) -> bool:
    candidate = _strip_outer_code_fence(str(text))
    try:
        tree = ast.parse(candidate)
    except (SyntaxError, ValueError):
        tree = None
    if tree is not None:
        if any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))
            for node in tree.body
        ):
            return True
        if any(isinstance(node, ast.Lambda) for node in ast.walk(tree)):
            return True
    return re.search(
        r"^\s*(?:function|fn|func)\s+[A-Za-z_]\w*\s*\("
        r"|^\s*(?:public|private|protected|static|final|export)\b.{0,80}\([^\n]*\)\s*\{"
        r"|^\s*#include\s*[<\"]"
        r"|^\s*(?:package|using\s+namespace)\b"
        r"|^\s*(?:return|yield|raise)\b",
        candidate,
        flags=re.IGNORECASE | re.MULTILINE,
    ) is not None


def _code_snippet_contained_in_prediction(pred: str, ref: str) -> bool:
    ref_candidate = _strip_outer_code_fence(ref)
    if not re.match(r"^\s*(?:return|yield|raise)\b", ref_candidate):
        return False
    ref_norm = _normalize_code(ref_candidate)
    pred_norm = _normalize_code(_extract_code_candidate(pred))
    return bool(ref_norm and ref_norm in pred_norm)


def _canonical_python_ast(code: str) -> Optional[str]:
    """Canonicalize harmless Python identifier and annotation differences."""
    candidate = _strip_outer_code_fence(code)
    try:
        tree = ast.parse(candidate)
    except (SyntaxError, ValueError):
        return None

    definitions = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    if not definitions:
        return None

    mapping: Dict[str, str] = {}
    counter = 0

    def canonical_name(name: str, prefix: str = "local") -> str:
        nonlocal counter
        if name not in mapping:
            mapping[name] = f"{prefix}_{counter}"
            counter += 1
        return mapping[name]

    class Canonicalizer(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef):  # noqa: N802
            original_name = node.name
            mapping[original_name] = "function"
            node.name = "function"
            node.decorator_list = []
            node.returns = None
            positional_args = [*node.args.posonlyargs, *node.args.args]
            for index, arg in enumerate(positional_args):
                mapping[arg.arg] = f"arg_{index}"
                arg.arg = f"arg_{index}"
                arg.annotation = None
            for index, arg in enumerate(node.args.kwonlyargs):
                mapping[arg.arg] = f"kwarg_{index}"
                arg.arg = f"kwarg_{index}"
                arg.annotation = None
            if node.args.vararg is not None:
                mapping[node.args.vararg.arg] = "vararg"
                node.args.vararg.arg = "vararg"
                node.args.vararg.annotation = None
            if node.args.kwarg is not None:
                mapping[node.args.kwarg.arg] = "kwargs"
                node.args.kwarg.arg = "kwargs"
                node.args.kwarg.annotation = None
            return self.generic_visit(node)

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_ClassDef(self, node: ast.ClassDef):  # noqa: N802
            mapping[node.name] = "class"
            node.name = "class"
            node.decorator_list = []
            return self.generic_visit(node)

        def visit_arg(self, node: ast.arg):  # noqa: N802
            node.annotation = None
            return node

        def visit_Name(self, node: ast.Name):  # noqa: N802
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                node.id = canonical_name(node.id)
            elif node.id in mapping:
                node.id = mapping[node.id]
            return node

    Canonicalizer().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.dump(tree, include_attributes=False)


def _database_id(source_id: str, environment: Dict[str, Any]) -> str:
    """Return the Spider db_id when available."""
    for key in ("db_id", "database_id", "source_id"):
        value = environment.get(key)
        if value:
            return str(value)
    return str(source_id or "")


def _spider_database_path(db_id: str) -> Optional[Path]:
    """Locate a Spider/test-suite-sql-eval SQLite database for db_id."""
    db_id = str(db_id or "").strip()
    if not db_id:
        return None

    roots = []
    configured = os.environ.get("DYNAEVAL_SPIDER_DATABASE_DIR")
    if configured:
        roots.append(Path(configured))

    repo_root = Path(__file__).resolve().parents[1]
    roots.extend([
        repo_root / "data" / "raw" / "spider" / "spider_data" / "database",
        repo_root / "data" / "raw" / "spider" / "database",
        repo_root / "data" / "raw" / "database",
    ])

    candidates = []
    for root in roots:
        candidates.extend([
            root / db_id / f"{db_id}.sqlite",
            root / db_id / f"{db_id}.db",
            root / f"{db_id}.sqlite",
            root / f"{db_id}.db",
        ])

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _normalize_database_sql(sql: str) -> str:
    """Return one unfenced read-only SQLite SELECT/WITH statement."""
    candidate = str(sql).strip()
    fenced = re.fullmatch(
        r"```(?:sql)?\s*\n?(.*?)\n?```",
        candidate,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced:
        candidate = fenced.group(1).strip()
    candidate = _normalize_latex_sql(candidate)
    if candidate.endswith(";"):
        candidate = candidate[:-1].rstrip()
    if not candidate:
        raise ValueError("empty SQL")
    sql_code = _mask_sql_literals_and_comments(candidate)
    if ";" in sql_code:
        raise ValueError("multiple SQL statements are forbidden")
    if not re.match(r"^(?:SELECT|WITH)\b", candidate, flags=re.IGNORECASE):
        raise ValueError("SQL must begin with SELECT or WITH")
    main_verb = _database_sql_main_verb(sql_code)
    if main_verb != "SELECT":
        detail = main_verb or "missing SELECT"
        raise ValueError(f"read-only SELECT required after WITH: {detail}")
    return candidate


def _mask_sql_literals_and_comments(sql: str) -> str:
    """Mask quoted values/identifiers and comments while preserving offsets."""
    source = str(sql)
    masked = list(source)
    index = 0
    state = "code"
    quote_end = ""
    while index < len(source):
        char = source[index]
        next_char = source[index + 1] if index + 1 < len(source) else ""
        if state == "code":
            if char == "-" and next_char == "-":
                masked[index] = masked[index + 1] = " "
                index += 2
                state = "line_comment"
                continue
            if char == "/" and next_char == "*":
                masked[index] = masked[index + 1] = " "
                index += 2
                state = "block_comment"
                continue
            if char in {"'", '"', "`", "["}:
                quote_end = "]" if char == "[" else char
                masked[index] = " "
                index += 1
                state = "quoted"
                continue
            index += 1
            continue
        masked[index] = " "
        if state == "line_comment":
            if char in {"\n", "\r"}:
                state = "code"
            index += 1
            continue
        if state == "block_comment":
            if char == "*" and next_char == "/":
                masked[index + 1] = " "
                index += 2
                state = "code"
                continue
            index += 1
            continue
        if char == quote_end:
            # SQL escapes a quote/identifier delimiter by doubling it.
            if next_char == quote_end and quote_end != "]":
                masked[index + 1] = " "
                index += 2
                continue
            state = "code"
        index += 1
    return "".join(masked)


def _database_sql_main_verb(sql_code: str) -> str:
    """Return the outer statement verb from already-masked SQL code."""
    top_level_words: list[str] = []
    depth = 0
    for match in re.finditer(r"[A-Za-z_]\w*|[()]", sql_code):
        token = match.group(0)
        if token == "(":
            depth += 1
        elif token == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            top_level_words.append(token.upper())
    if not top_level_words:
        return ""
    if top_level_words[0] == "SELECT":
        return "SELECT"
    if top_level_words[0] != "WITH":
        return top_level_words[0]
    statement_verbs = {"SELECT", "INSERT", "UPDATE", "DELETE", "REPLACE"}
    for word in top_level_words[1:]:
        if word in statement_verbs:
            return word
    return ""


def _normalize_latex_sql(sql: str) -> str:
    """Remove common presentation-only LaTeX from an SQL answer.

    The transformation is deterministic and reference-blind. It is activated
    only for an outer LaTeX wrapper or SQL whose whitespace is visibly escaped,
    so legitimate backslashes inside ordinary SQL string literals are left
    untouched.
    """
    candidate = str(sql).strip()
    latex_like = False
    for _ in range(3):
        match = re.fullmatch(
            r"\\(?:text|boxed|mathrm|operatorname)\{([\s\S]*)\}",
            candidate,
        )
        if not match:
            break
        candidate = match.group(1).strip()
        latex_like = True
    if re.match(r"^(?:SELECT|WITH)\\\s", candidate, flags=re.IGNORECASE):
        latex_like = True
    if not latex_like:
        return candidate

    candidate = re.sub(
        r"\\text\{('(?:[^'\\]|\\.)*')\}",
        r"\1",
        candidate,
    )
    replacements = (
        (r"\ ", " "),
        (r"\_", "_"),
        (r"\'", "'"),
        (r"\%", "%"),
        (r"\(", "("),
        (r"\)", ")"),
        (r"\,", ","),
        (r"\;", ";"),
    )
    for old, new in replacements:
        candidate = candidate.replace(old, new)
    return candidate.strip()


def prepare_database_prediction(
    extracted_answer: str,
    raw_response: str,
    *,
    extraction_method: str = "",
) -> tuple[str, str]:
    """Choose one executable database candidate without seeing the reference.

    A valid explicit FINAL candidate always wins, including when executing it
    will later fail or disagree with the reference. Only an invalid/missing
    FINAL may fall back to a single distinct read-only candidate found in the
    whole bare response (or the response prefix before FINAL) or an SQL fence.
    Candidate selection is deterministic and never consults the reference.
    """
    extracted = str(extracted_answer or "").strip()
    method = str(extraction_method or "")
    explicit_final = method in {"final_tag", "final_tag_box"} or not method
    normalized_extracted = ""
    if extracted:
        try:
            normalized_extracted = _normalize_database_sql(extracted)
        except ValueError:
            pass
        else:
            if explicit_final:
                selected_method = (
                    "database_sql_normalized"
                    if normalized_extracted != extracted
                    else "database_sql_final"
                )
                return normalized_extracted, selected_method

    raw = str(raw_response or "")
    final_open = re.search(r"<FINAL>", raw, flags=re.IGNORECASE)
    visible = raw[:final_open.start()] if final_open else raw
    candidates: dict[str, str] = {}

    def add_candidate(value: str, candidate_method: str) -> None:
        try:
            normalized = _normalize_database_sql(value)
        except ValueError:
            return
        candidates.setdefault(normalized, candidate_method)

    fenced = re.findall(
        r"```sql\s*\n?([\s\S]*?)\n?```",
        visible,
        flags=re.IGNORECASE,
    )
    for candidate in fenced:
        add_candidate(candidate, "database_sql_fence_fallback")
    add_candidate(
        visible.strip(),
        "database_sql_prefix_fallback" if final_open else "database_sql_raw_fallback",
    )
    if normalized_extracted and not explicit_final:
        add_candidate(normalized_extracted, "database_sql_extracted_fallback")

    if len(candidates) == 1:
        normalized, selected_method = next(iter(candidates.items()))
        return normalized, selected_method
    return extracted, ""


_SQLITE_READONLY_DENIED_ACTIONS = frozenset(
    value
    for name in (
        "SQLITE_INSERT",
        "SQLITE_UPDATE",
        "SQLITE_DELETE",
        "SQLITE_CREATE_INDEX",
        "SQLITE_CREATE_TABLE",
        "SQLITE_CREATE_TEMP_INDEX",
        "SQLITE_CREATE_TEMP_TABLE",
        "SQLITE_CREATE_TEMP_TRIGGER",
        "SQLITE_CREATE_TEMP_VIEW",
        "SQLITE_CREATE_TRIGGER",
        "SQLITE_CREATE_VIEW",
        "SQLITE_DROP_INDEX",
        "SQLITE_DROP_TABLE",
        "SQLITE_DROP_TEMP_INDEX",
        "SQLITE_DROP_TEMP_TABLE",
        "SQLITE_DROP_TEMP_TRIGGER",
        "SQLITE_DROP_TEMP_VIEW",
        "SQLITE_DROP_TRIGGER",
        "SQLITE_DROP_VIEW",
        "SQLITE_ALTER_TABLE",
        "SQLITE_REINDEX",
        "SQLITE_ANALYZE",
        "SQLITE_ATTACH",
        "SQLITE_DETACH",
        "SQLITE_TRANSACTION",
        "SQLITE_SAVEPOINT",
        "SQLITE_PRAGMA",
    )
    if (value := getattr(sqlite3, name, None)) is not None
)


def _sqlite_readonly_authorizer(action: int, _arg1: str, _arg2: str, _db: str, _source: str) -> int:
    return (
        sqlite3.SQLITE_DENY
        if action in _SQLITE_READONLY_DENIED_ACTIONS
        else sqlite3.SQLITE_OK
    )


def _execute_sql_on_sqlite(
    db_path: Path,
    sql: str,
    *,
    timeout_sec: float = 10.0,
) -> DatabaseExecutionResult:
    """Execute one SELECT/WITH statement on a read-only SQLite connection."""
    try:
        sql = _normalize_database_sql(sql)
    except ValueError as exc:
        return DatabaseExecutionResult(False, error=f"invalid_sql:{exc}")

    deadline = time.monotonic() + timeout_sec
    uri = db_path.resolve().as_uri() + "?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=1.0)
    except sqlite3.Error as exc:
        return DatabaseExecutionResult(False, error=f"connection_error:{exc}")
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(_sqlite_readonly_authorizer)

        def progress_handler() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(progress_handler, 10000)
        cursor = conn.execute(sql)
        rows = tuple(
            tuple(_normalize_sql_value(value) for value in row)
            for row in cursor.fetchall()
        )
        return DatabaseExecutionResult(
            True,
            rows=rows,
            column_count=len(cursor.description or ()),
        )
    except sqlite3.Error as exc:
        return DatabaseExecutionResult(False, error=f"execution_error:{exc}")
    finally:
        conn.close()


def _normalize_sql_value(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 8)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _rows_equal(
    pred_rows: tuple[tuple[Any, ...], ...],
    ref_rows: tuple[tuple[Any, ...], ...],
) -> bool:
    """Compare unordered row multisets while preserving duplicates/column order."""
    return Counter(pred_rows) == Counter(ref_rows)


def preflight_database_reference(reference: str, db_id: str) -> None:
    """Fail before inference when database grading infrastructure is invalid."""
    db_id = str(db_id or "").strip()
    if not db_id:
        raise ValueError("database item is missing db_id metadata")
    db_path = _spider_database_path(db_id)
    if db_path is None:
        raise FileNotFoundError(f"Spider SQLite database not found for db_id={db_id}")
    result = _execute_sql_on_sqlite(db_path, reference)
    if not result.ok:
        raise ValueError(
            f"reference SQL failed for db_id={db_id}: {result.error}"
        )
    if not result.rows:
        raise ValueError(f"reference SQL returned an empty result for db_id={db_id}")


def _spider_execution_check(pred: str, ref: str, db_id: str) -> tuple[bool, str]:
    """Compare SQL by executing pred/ref on the Spider SQLite DB when present.

    This follows Spider's execution-evaluation principle: two SQL statements
    are equivalent when they produce the same result on the official database.
    Infrastructure/reference failures are distinct from model SQL failures.
    The evaluation entry point preflights the former before model inference.
    """
    db_path = _spider_database_path(db_id)
    if db_path is None:
        raise DatabaseScoringInfrastructureError(
            f"Spider SQLite database not found for db_id={db_id}"
        )

    ref_result = _execute_sql_on_sqlite(db_path, ref)
    if not ref_result.ok:
        raise DatabaseScoringInfrastructureError(
            f"reference SQL failed for db_id={db_id}: {ref_result.error}"
        )
    if not ref_result.rows:
        raise DatabaseScoringInfrastructureError(
            f"reference SQL returned an empty result for db_id={db_id}"
        )

    pred_result = _execute_sql_on_sqlite(db_path, pred)
    if not pred_result.ok:
        return False, "spider_model_sql_error"

    correct = (
        pred_result.column_count == ref_result.column_count
        and _rows_equal(pred_result.rows, ref_result.rows)
    )
    return correct, "spider_execution" if correct else "spider_execution_mismatch"


def _sql_check(pred: str, ref: str) -> bool:
    """SQL comparison: exact token match OR token F1 ≥ 0.85.

    The F1 threshold tolerates minor formatting differences (alias names,
    whitespace, capitalisation) while rejecting clearly wrong queries.
    """
    def tokenize(s: str) -> list:
        s = re.sub(r"\s+", " ", s.strip().upper())
        s = s.rstrip(";").strip()  # remove trailing semicolon
        return s.split()

    pred_toks = tokenize(pred)
    ref_toks = tokenize(ref)

    if pred_toks == ref_toks:
        return True

    pred_set = set(pred_toks)
    ref_set = set(ref_toks)
    if not ref_set or not pred_set:
        return False

    common = pred_set & ref_set
    precision = len(common) / len(pred_set)
    recall = len(common) / len(ref_set)
    if precision + recall == 0:
        return False
    f1 = 2 * precision * recall / (precision + recall)
    return f1 >= 0.85


def _string_check(pred: str, ref: str) -> bool:
    """Case-insensitive normalised string comparison."""
    return _normalize_str(pred) == _normalize_str(ref)


def _planning_check(pred: str, ref: str, tolerance: float) -> bool:
    """Planning answers are often structured values wrapped in prose.

    Keep this conservative: exact normalised match first, then common
    structured-answer cases that are otherwise left entirely to the LLM judge.
    """
    if _string_check(pred, ref):
        return True

    if _value_check(pred, ref, tolerance):
        return True

    # Numeric references are frequently returned as a sentence
    # ("The answer is 740."). Compare the final numeric value.
    ref_num = _parse_number(ref)
    if ref_num is not None:
        pred_nums = _extract_numbers(pred)
        if pred_nums and abs(pred_nums[-1] - ref_num) <= tolerance:
            return True

    # If the reference is a bracketed list, accept an equivalent bracketed list
    # or a prose answer whose tail contains the same item sequence.
    if _looks_like_bracketed(ref):
        if _canonical_listish(pred) == _canonical_listish(ref):
            return True
        ref_items = _canonical_list_items(ref)
        pred_items = _canonical_list_items(pred)
        if ref_items and pred_items == ref_items:
            return True
        if ref_items and _contains_item_sequence(pred, ref_items):
            return True

    # API/tool-call planning answers commonly differ only in whitespace or
    # quote style. Do not rename parameters here; that can change semantics.
    if _looks_like_call(ref) and _canonical_call(pred) == _canonical_call(ref):
        return True

    return False


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

_LITERAL_PARSE_FAILED = object()


def _strip_outer_code_fence(s: str) -> str:
    s = str(s).strip()
    fenced = re.fullmatch(r"```(?:[A-Za-z0-9_+.-]+)?\s*\n?(.*?)\n?```", s, re.DOTALL)
    return fenced.group(1).strip() if fenced else s


def _extract_code_candidate(s: str) -> str:
    """Return the last fenced code block when prose surrounds the code."""
    text = str(s).strip()
    fenced = re.findall(
        r"```(?:[A-Za-z0-9_+.-]+)?\s*\n([\s\S]*?)\n?```",
        text,
    )
    if fenced:
        return fenced[-1].strip()
    return _strip_outer_code_fence(text)


def _parse_typed_value(s: str) -> Any:
    candidate = _strip_outer_code_fence(str(s)).strip().strip("`")
    lowered = candidate.lower().rstrip(".")
    aliases = {
        "yes": True,
        "true": True,
        "no": False,
        "false": False,
        "none": None,
        "null": None,
    }
    if lowered in aliases:
        return aliases[lowered]
    try:
        return ast.literal_eval(candidate)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        pass
    try:
        return json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        pass
    number = _parse_number(candidate)
    if number is not None:
        return number
    if re.fullmatch(r"[A-Za-z0-9_+./:-]+", candidate):
        return candidate
    return _LITERAL_PARSE_FAILED


def _typed_values_equal(left: Any, right: Any, tolerance: float) -> bool:
    if left is _LITERAL_PARSE_FAILED or right is _LITERAL_PARSE_FAILED:
        return False
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if isinstance(left, int) and isinstance(right, int):
            return left == right
        try:
            return abs(Decimal(str(left)) - Decimal(str(right))) <= Decimal(str(tolerance))
        except InvalidOperation:
            return left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return False
        return all(_typed_values_equal(left[key], right[key], tolerance) for key in left)
    # Python value tasks are type-sensitive: list/tuple/set are different
    # contracts, and ordered containers must preserve element order.
    if type(left) is not type(right):
        return False
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _typed_values_equal(a, b, tolerance) for a, b in zip(left, right)
        )
    if isinstance(left, (set, frozenset)):
        return _sequence_values_equal_orderless(list(left), list(right), tolerance)
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    return left == right


def _value_check(pred: str, ref: str, tolerance: float) -> bool:
    try:
        pred_value = _parse_typed_value(pred)
        ref_value = _parse_typed_value(ref)
    except Exception:
        return pred.strip() == ref.strip()
    if pred_value is not _LITERAL_PARSE_FAILED and ref_value is not _LITERAL_PARSE_FAILED:
        return _typed_values_equal(pred_value, ref_value, tolerance)
    return pred.strip() == ref.strip()


def check_typed_value(predicted: str, reference: str, tolerance: float = 1e-6) -> AnswerCheckResult:
    """Compare one already-extracted concrete value without raw-response search.

    Unlike the legacy ``domain='code'`` path, this function never scans or
    executes surrounding model prose.  It is therefore suitable for v12's
    reference-blind single-candidate extraction pipeline.
    """
    predicted = str(predicted).strip()
    reference = str(reference).strip()
    if not predicted:
        return AnswerCheckResult(False, 0.0, "empty_prediction")
    correct = _value_check(predicted, reference, tolerance)
    return AnswerCheckResult(
        correct,
        1.0 if correct else 0.0,
        "typed_value" if correct else "typed_value_mismatch",
    )


def _sequence_values_equal_orderless(left: list[Any], right: list[Any], tolerance: float) -> bool:
    """Compare sequence-like answers as multisets, preserving duplicate counts."""
    if len(left) != len(right):
        return False
    used: set[int] = set()
    for left_item in left:
        match_index = None
        for idx, right_item in enumerate(right):
            if idx in used:
                continue
            if _typed_values_equal(left_item, right_item, tolerance):
                match_index = idx
                break
        if match_index is None:
            return False
        used.add(match_index)
    return True


def _raw_final_value_candidates(raw_response: str) -> list[str]:
    """Return only final-position candidates, never arbitrary intermediate values."""
    raw = _strip_outer_code_fence(raw_response).strip()
    candidates = [raw]
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if lines:
        candidates.append(lines[-1])
    inline = re.findall(r"`([^`\n]+)`", raw)
    if inline and raw.rstrip().endswith(f"`{inline[-1]}`"):
        candidates.append(inline[-1])
    markers = re.findall(
        r"(?:final answer|final result|the answer is|the result is|return value is)\s*:?\s*([^\n]+)",
        raw,
        flags=re.IGNORECASE,
    )
    if markers:
        candidates.append(markers[-1].strip())
    if "=" in raw:
        tail = raw.rsplit("=", 1)[-1].strip()
        if tail:
            candidates.append(tail)
    unique = []
    seen = set()
    for candidate in candidates:
        if candidate and candidate not in seen:
            unique.append(candidate)
            seen.add(candidate)
    return unique


def _raw_final_value_check(raw_response: str, ref: str, tolerance: float) -> bool:
    return any(_value_check(candidate, ref, tolerance) for candidate in _raw_final_value_candidates(raw_response))

def _parse_number(s: str) -> Optional[float]:
    """Try to parse s as a float (handling commas and simple fractions)."""
    s = s.replace(",", "").strip()
    # Handle LaTeX fractions \frac{a}{b}
    frac_match = re.search(r"\\frac\{([^}]+)\}\{([^}]+)\}", s)
    if frac_match:
        try:
            return float(frac_match.group(1)) / float(frac_match.group(2))
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
    # Simple fraction a/b
    slash = re.match(r"^(-?\d+(?:\.\d*)?)\s*/\s*(-?\d+(?:\.\d*)?)$", s)
    if slash:
        try:
            return float(slash.group(1)) / float(slash.group(2))
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
    try:
        return float(s)
    except ValueError:
        return None


def _extract_numbers(s: str) -> list[float]:
    """Extract plain numeric values from a string, preserving order."""
    values: list[float] = []
    for match in re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", str(s)):
        parsed = _parse_number(match)
        if parsed is not None:
            values.append(parsed)
    return values


def _looks_like_bracketed(s: str) -> bool:
    return "[" in str(s) and "]" in str(s)


def _canonical_atom(s: str) -> str:
    s = str(s).strip().lower()
    s = s.replace("**", "^")
    s = re.sub(r"\^1\b", "", s)
    s = re.sub(r"\s+", "", s)
    s = s.strip("'\"`")
    return s


def _last_bracket_content(s: str) -> Optional[str]:
    matches = re.findall(r"\[([^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*)\]", str(s))
    return matches[-1] if matches else None


def _canonical_list_items(s: str) -> list[str]:
    content = _last_bracket_content(s)
    if content is None:
        return []
    if "[" in content or "]" in content:
        return []
    return [
        _canonical_atom(part)
        for part in content.split(",")
        if _canonical_atom(part)
    ]


def _canonical_listish(s: str) -> str:
    items = _canonical_list_items(s)
    if items:
        return ",".join(items)
    return _canonical_atom(re.sub(r"^[^=\n]*=", "", str(s)))


def _contains_item_sequence(pred: str, ref_items: list[str]) -> bool:
    pred_norm = _canonical_atom(pred)
    cursor = 0
    for item in ref_items:
        pos = pred_norm.find(item, cursor)
        if pos < 0:
            return False
        cursor = pos + len(item)
    return True


def _looks_like_call(s: str) -> bool:
    return re.search(r"\w+\s*\(", str(s)) is not None


def _canonical_call(s: str) -> str:
    s = str(s).strip()
    # Convert a simple JSON tool-call object into a call-like signature.
    if s.startswith("{") and s.endswith("}"):
        try:
            import json
            obj = json.loads(s)
            if isinstance(obj, dict) and "function_name" in obj:
                name = str(obj.pop("function_name"))
                args = ",".join(
                    f"{_canonical_atom(k)}={_canonical_atom(v)}"
                    for k, v in sorted(obj.items())
                )
                return f"{_canonical_atom(name)}({args})"
        except Exception:
            pass
    match = re.search(r"(\w+)\s*\((.*)\)\s*$", s, re.DOTALL)
    if not match:
        return _canonical_atom(s)
    name, args = match.group(1), match.group(2)
    args = re.sub(r"\s+", "", args)
    args = args.replace("'", "\"")
    return f"{_canonical_atom(name)}({args.lower()})"


def _normalize_math(s: str) -> str:
    """Strip LaTeX wrappers from math strings."""
    s = s.strip()
    s = re.sub(r"\\boxed\{([^}]+)\}", r"\1", s)
    s = re.sub(r"\$+", "", s)
    s = s.replace("\\", "").replace("{", "").replace("}", "")
    return s.strip()


def _normalize_math_sympy(s: str) -> str:
    """
    Convert a math string into a form sympy can parse.

    Handles:
    - LaTeX wrappers (\\boxed, \\frac, \\sqrt, etc.)
    - LaTeX inline/display math delimiters \\(...\\) and \\[...\\]
    - Unicode √ → sqrt(...), π → pi
    - Lowercase imaginary unit i → I (sympy uses uppercase I)
    - Expressions like "7pi" → "7*pi"
    """
    s = s.strip()
    # Strip LaTeX inline/display math delimiters \( \) \[ \]
    s = re.sub(r"\\[\(\)\[\]]", "", s)
    # Remove LaTeX boxed
    s = re.sub(r"\\boxed\{([^}]+)\}", r"\1", s)
    s = re.sub(r"\$+", "", s)
    # Unicode pi → sympy pi
    s = s.replace("\u03c0", "pi")
    # Convert \frac{a}{b} → (a)/(b)
    s = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"(\1)/(\2)", s)
    # Convert \sqrt{x} → sqrt(x)
    s = re.sub(r"\\sqrt\{([^}]+)\}", r"sqrt(\1)", s)
    # Convert \sqrt x (no braces) → sqrt(x)
    s = re.sub(r"\\sqrt\s+(\w+)", r"sqrt(\1)", s)
    # Convert unicode √x → sqrt(x)  (may or may not have explicit arg)
    s = re.sub(r"√(\d+)", r"sqrt(\1)", s)
    s = s.replace("√", "sqrt")
    # Strip remaining backslashes and LaTeX braces
    s = s.replace("\\", "").replace("{", "(").replace("}", ")")
    # Replace imaginary unit i with sympy I (only standalone 'i', not part of a word)
    s = re.sub(r"(?<![a-zA-Z])i(?![a-zA-Z])", "I", s)
    # Insert * between digit and letter to help sympy (e.g. "7pi" → "7*pi")
    s = re.sub(r"(\d)([a-zA-Z])", r"\1*\2", s)
    return s.strip()


def _is_multi_value(s: str) -> bool:
    """Return True if s looks like a comma-separated list of values (e.g. '-3, 1')."""
    parts = [p.strip() for p in s.split(",")]
    return len(parts) >= 2 and all(_parse_number(p) is not None for p in parts)


def _multi_value_check(pred: str, ref: str, tolerance: float) -> bool:
    """Compare two comma-separated lists of numbers (order-insensitive)."""
    def parse_list(s: str):
        vals = []
        for p in s.split(","):
            v = _parse_number(p.strip())
            if v is None:
                return None
            vals.append(v)
        return sorted(vals)

    pred_vals = parse_list(pred)
    ref_vals = parse_list(ref)
    if pred_vals is None or ref_vals is None or len(pred_vals) != len(ref_vals):
        return False
    return all(abs(a - b) <= tolerance for a, b in zip(pred_vals, ref_vals))


def _normalize_code(s: str) -> str:
    """Remove outer Markdown fences, comments, and normalise whitespace."""
    s = _strip_outer_code_fence(s)
    lines = s.split("\n")
    lines = [re.sub(r"#.*", "", ln) for ln in lines]  # strip inline comments
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def _normalize_str(s: str) -> str:
    """Lowercase, normalize Unicode math operators, strip punctuation, collapse whitespace."""
    s = s.lower()
    # Normalize Unicode math / typographic symbols to ASCII equivalents
    s = s.replace("\u00d7", "*")   # × multiplication sign
    s = s.replace("\u00f7", "/")   # ÷ division sign
    s = s.replace("\u221a", "sqrt") # √ square root
    s = s.replace("\u2212", "-")   # − minus sign
    s = s.replace("\u2264", "<=")  # ≤
    s = s.replace("\u2265", ">=")  # ≥
    s = s.replace("\u2260", "!=")  # ≠
    s = s.replace("\u03c0", "pi")  # π → pi
    # Remove trivial exponent-of-1 (e.g. "2^1" → "2", "3^1" → "3")
    s = re.sub(r"\^1\b", "", s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
