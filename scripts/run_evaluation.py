#!/usr/bin/env python3
"""Run DynaEval v12 flat-turn evaluation.

v12 is a flat JSONL benchmark: each row is one turn with fields
seq/turn/domain/prompt/answer/level. Each seq is normally evaluated as an
independent multi-turn conversation. The ost mode instead evaluates every
oracle turn as a fresh single-turn conversation. Different seqs run
concurrently.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tqdm import tqdm

import config
from evaluation.answer_checker import check_answer_detailed, preflight_database_reference
from evaluation.final_answer import extract_final_answer, truncate_at_final
from evaluation.v12_scoring import (
    DATABASE_SCORING_VERSION,
    V12ScoringContext,
    build_scoring_context,
    score_response,
)
from model import generate
from utils import date_str, load_jsonl, sanitize_model_name, save_jsonl


FH_SYSTEM_PROMPT = r"""You are a helpful assistant. Answer each user request normally and provide any explanation or reasoning that you consider appropriate.

At the very end of every response, emit exactly one final-answer block in this exact form:
`<FINAL>\boxed{...}</FINAL>`

The content inside `\boxed{...}` is the answer that will be evaluated. It must be complete and self-contained. End the response immediately after `</FINAL>`.

For programming tasks, place the complete final code inside `\boxed{...}` as plain code, without Markdown code fences.

For database tasks, place exactly one complete read-only SQLite query inside `\boxed{...}` as plain SQL, without Markdown code fences or any additional SQL statement. The query must begin with `SELECT` or `WITH`; this final block is the sole database answer that will be evaluated.

For mathematical tasks, place the final number, expression, equation, formula, set, or other mathematical answer inside `\boxed{...}`.

For other tasks, place the concise final answer that should be evaluated inside `\boxed{...}`.

Do not use `<FINAL>`, `</FINAL>`, or `\boxed{...}` anywhere except for the single final-answer block at the end of the response."""

ORACLE_SYSTEM_PROMPT = r"""You are a helpful assistant. Each user request in this conversation is an independent, self-contained problem.

Ignore all previous user requests and assistant responses when solving the current request. Use only the current user request as the problem statement.

Answer the current user request normally and provide any explanation or reasoning that you consider appropriate.

At the very end of every response, emit exactly one final-answer block in this exact form:
`<FINAL>\boxed{...}</FINAL>`

The content inside `\boxed{...}` is the answer that will be evaluated. It must be complete and self-contained. End the response immediately after `</FINAL>`.

For programming tasks, place the complete final code inside `\boxed{...}` as plain code, without Markdown code fences.

For database tasks, place exactly one complete read-only SQLite query inside `\boxed{...}` as plain SQL, without Markdown code fences or any additional SQL statement. The query must begin with `SELECT` or `WITH`; this final block is the sole database answer that will be evaluated.

For mathematical tasks, place the final number, expression, equation, formula, set, or other mathematical answer inside `\boxed{...}`.

For other tasks, place the concise final answer that should be evaluated inside `\boxed{...}`.

Do not use `<FINAL>`, `</FINAL>`, or `\boxed{...}` anywhere except for the single final-answer block at the end of the response."""


CONDITION = "full_history"
LOG_NAME = "dynaeval_v12_full_history.jsonl"
MODE_CONFIG = {
    "fh": {
        "condition": "full_history",
        "log_name": "dynaeval_v12_full_history.jsonl",
        "legacy_results_name": "eval_results.jsonl",
        "legacy_metrics_name": "metrics.json",
        "system_prompt": FH_SYSTEM_PROMPT,
        "default_dataset": "data/dynaeval_dataset_v12.jsonl",
        "value_grounded_dataset": "data/dynaeval_dataset_v12_value_grounded.jsonl",
        "include_history": True,
        "default_results_name": "eval_results_fh.jsonl",
        "default_metrics_name": "metrics_fh.json",
    },
    "oracle": {
        "condition": "oracle",
        "log_name": "dynaeval_v12_oracle.jsonl",
        "legacy_results_name": "eval_results_oracle.jsonl",
        "legacy_metrics_name": "metrics_oracle.json",
        "system_prompt": ORACLE_SYSTEM_PROMPT,
        "default_dataset": "data/dynaeval_dataset_v12_oracle.jsonl",
        "value_grounded_dataset": "data/dynaeval_dataset_v12_oracle_value_grounded.jsonl",
        "include_history": True,
        "default_results_name": "eval_results_oracle.jsonl",
        "default_metrics_name": "metrics_oracle.json",
    },
    "ost": {
        "condition": "ost",
        "log_name": "dynaeval_v12_ost.jsonl",
        "legacy_results_name": "eval_results_ost.jsonl",
        "legacy_metrics_name": "metrics_ost.json",
        "system_prompt": ORACLE_SYSTEM_PROMPT,
        "default_dataset": "data/dynaeval_dataset_v12_oracle.jsonl",
        "value_grounded_dataset": "data/dynaeval_dataset_v12_oracle_value_grounded.jsonl",
        "include_history": False,
        "default_results_name": "eval_results_ost.jsonl",
        "default_metrics_name": "metrics_ost.json",
    },
}

DEFAULT_DATABASE_METADATA = Path("data/dynaeval_dataset_v12.database_metadata.jsonl")
DEFAULT_DATABASE_HARDNESS = Path(
    "data/spider_v12_generation/database_generated_hardness.jsonl"
)
CURRENT_PROTOCOL_VERSION = "final-v2-database-sql"


@dataclass(frozen=True)
class V12Turn:
    seq: str
    turn: int
    domain: str
    prompt: str
    answer: str
    level: str = ""
    db_id: str = ""


@dataclass
class V12Result:
    sequence_id: str
    turn_index: int
    condition: str
    domain: str
    level: str
    prompt: str
    model_answer: str
    reference_answer: str
    is_correct: bool
    score: float
    raw_response: str
    boxed_found: bool
    boxed_count: int
    grading_method: str
    judge_status: str
    judge_error: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: Optional[str] = None
    cost_usd: float = 0.0
    logged_at: str = ""
    run_index: int = 1
    raw_response_full: Optional[str] = None
    protocol_version: str = CURRENT_PROTOCOL_VERSION
    database_scoring_version: Optional[str] = None
    received_usage: Optional[Dict[str, Any]] = None
    billed_usage: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run v12 flat-turn DynaEval evaluation",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Dataset path. Defaults to the mode-specific v12 dataset.",
    )
    parser.add_argument(
        "--dataset-variant",
        choices=("canonical", "value-grounded"),
        default="canonical",
        help=(
            "Use canonical repaired prompts or the exact-value-grounded Spider "
            "variant. Multi-mode evaluation selects the matching FH/Oracle files."
        ),
    )
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=sorted(MODE_CONFIG),
        default=["fh"],
        help=(
            "One or more modes, executed in the given order within each run: "
            "fh, oracle, ost."
        ),
    )
    parser.add_argument("--model", default=config.EVAL_MODEL)
    parser.add_argument(
        "--api-model",
        default=None,
        help=(
            "Provider-facing model ID. Defaults to --model. Use this when an API "
            "renames an otherwise identical model while local logs, result paths, "
            "and metrics must remain keyed by the original --model name."
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Single-mode result path; defaults under results_test/state_pressure_v12.",
    )
    parser.add_argument(
        "--metrics-output",
        default=None,
        help="Single-mode metrics path; defaults under results_test/state_pressure_v12.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Single-mode log root; defaults to logs_test/state_pressure_v12.",
    )
    parser.add_argument("--domain", choices=["math", "code", "database"], default=None)
    parser.add_argument(
        "--database-metadata",
        default=str(DEFAULT_DATABASE_METADATA),
        help=(
            "JSONL sidecar mapping v12 sequence ids to Spider db_id values. "
            "Missing files are allowed when the selected data has no database rows."
        ),
    )
    parser.add_argument(
        "--database-hardness",
        default=str(DEFAULT_DATABASE_HARDNESS),
        help=(
            "Optional generated-SQL hardness sidecar. When present, its per-turn "
            "labels replace the stale original Spider level for metrics only."
        ),
    )
    parser.add_argument("--include-planning", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--max-sequences", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--models-base-url", dest="base_url", default=None)
    parser.add_argument("--base-url", dest="base_url_alias", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--temperature", type=float, default=config.TEMPERATURE_EVAL)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--request-retries",
        type=int,
        default=config.MAX_RETRIES,
        help="Application-level attempts per model request (SDK retries are disabled).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Target total number of evaluation runs; completed runs are resumed.",
    )
    parser.add_argument("--ese-backend", default="rule", help=argparse.SUPPRESS)
    parser.add_argument("--rerun-manifest", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--rerun-tag", default="", help=argparse.SUPPRESS)
    parser.add_argument("--allow-rule-only-code", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--max-concurrent-seqs",
        type=int,
        default=None,
        help="Alias for --workers; default is 4 for vLLM --max-num-seqs=4.",
    )
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument(
        "--allow-unboxed-fallback",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--stream-output",
        dest="stream_output",
        action="store_true",
        default=True,
        help="Stream completions and stop immediately after the first </FINAL> (default).",
    )
    parser.add_argument(
        "--nonstream-output",
        dest="stream_output",
        action="store_false",
        help="Request a complete response, retain it in raw_response_full, then canonicalize raw_response.",
    )
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Only estimate prompt/context token budgets; do not call the model.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a tiny validation subset: equivalent to --max-sequences 1 if no limit is set.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def _effective_workers(args: argparse.Namespace) -> int:
    if args.max_concurrent_seqs is not None:
        return max(1, int(args.max_concurrent_seqs))
    if args.workers is not None:
        return max(1, int(args.workers))
    return 4


def _configure_api(args: argparse.Namespace) -> None:
    base_url = args.base_url_alias or args.base_url or config.OPENAI_BASE_URL or "http://localhost:8000/v1"
    config.OPENAI_BASE_URL = base_url
    if args.api_key is not None:
        config.OPENAI_API_KEY = args.api_key
    elif not config.OPENAI_API_KEY:
        config.OPENAI_API_KEY = "dummy"


def _load_database_metadata(path: Optional[Path]) -> Dict[str, str]:
    if path is None or not path.exists():
        return {}
    mapping: Dict[str, str] = {}
    for record in load_jsonl(path):
        if "seq" not in record or "db_id" not in record:
            raise ValueError(f"{path}: each record must contain seq and db_id")
        seq = str(record["seq"])
        db_id = str(record["db_id"]).strip()
        if not db_id:
            raise ValueError(f"{path}: empty db_id for seq={seq}")
        if seq in mapping and mapping[seq] != db_id:
            raise ValueError(f"{path}: conflicting db_id values for seq={seq}")
        mapping[seq] = db_id
    return mapping


def _load_database_hardness(path: Optional[Path]) -> Dict[Tuple[str, int], str]:
    if path is None or not path.exists():
        return {}
    mapping: Dict[Tuple[str, int], str] = {}
    for record in load_jsonl(path):
        missing = {"seq", "turn", "generated_hardness"} - set(record)
        if missing:
            raise ValueError(f"{path}: missing hardness field(s) {sorted(missing)}")
        key = (str(record["seq"]), int(record["turn"]))
        label = str(record["generated_hardness"]).strip()
        if key[1] <= 0 or not label:
            raise ValueError(f"{path}: invalid generated hardness for key={key}")
        if key in mapping and mapping[key] != label:
            raise ValueError(f"{path}: conflicting generated hardness for key={key}")
        mapping[key] = label
    return mapping


def _load_v12_sequences(
    path: Path,
    database_metadata: Optional[Dict[str, str]] = None,
    database_hardness: Optional[Dict[Tuple[str, int], str]] = None,
) -> Dict[str, List[V12Turn]]:
    rows = load_jsonl(path)
    database_metadata = database_metadata or {}
    database_hardness = database_hardness or {}
    sequences: Dict[str, List[V12Turn]] = defaultdict(list)
    for rec in rows:
        missing = {"seq", "turn", "domain", "prompt", "answer"} - set(rec)
        if missing:
            raise ValueError(f"{path}: missing v12 field(s) {sorted(missing)} in record {rec}")
        seq = str(rec["seq"])
        turn_index = int(rec["turn"])
        domain = str(rec["domain"])
        turn = V12Turn(
            seq=seq,
            turn=turn_index,
            domain=domain,
            prompt=str(rec["prompt"]),
            answer=str(rec["answer"]),
            level=(
                database_hardness.get((seq, turn_index), str(rec.get("level", "")))
                if domain == "database"
                else str(rec.get("level", ""))
            ),
            db_id=database_metadata.get(seq, ""),
        )
        sequences[turn.seq].append(turn)
    for seq_turns in sequences.values():
        seq_turns.sort(key=lambda t: t.turn)
    return dict(sorted(sequences.items(), key=lambda item: _seq_sort_key(item[0])))


def _seq_sort_key(seq: str) -> Tuple[int, str]:
    return (int(seq), seq) if str(seq).isdigit() else (10**12, str(seq))


def _filter_sequences(
    sequences: Dict[str, List[V12Turn]],
    *,
    domain: Optional[str],
    max_sequences: Optional[int],
    max_turns: Optional[int],
) -> Dict[str, List[V12Turn]]:
    filtered: Dict[str, List[V12Turn]] = {}
    for seq, turns in sequences.items():
        selected = [t for t in turns if domain is None or t.domain == domain]
        if max_turns is not None:
            selected = selected[:max_turns]
        if selected:
            filtered[seq] = selected
    if max_sequences is not None:
        filtered = dict(list(filtered.items())[:max_sequences])
    return filtered


def _build_messages(
    turns: List[V12Turn],
    current_index: int,
    assistant_history: Dict[int, str],
    system_prompt: str,
    *,
    include_history: bool = True,
) -> List[Dict[str, str]]:
    messages = [{"role": "system", "content": system_prompt}]
    if not include_history:
        current_turn = next((turn for turn in turns if turn.turn == current_index), None)
        if current_turn is None:
            raise ValueError(f"Turn {current_index} not found in sequence")
        messages.append({"role": "user", "content": current_turn.prompt})
        return messages

    for turn in turns:
        if turn.turn > current_index:
            break
        messages.append({"role": "user", "content": turn.prompt})
        if turn.turn == current_index:
            break
        previous = assistant_history.get(turn.turn)
        if previous:
            messages.append({"role": "assistant", "content": previous})
    return messages


def _extract_boxed(text: str) -> Tuple[str, bool, int]:
    spans: List[Tuple[int, int]] = []
    marker = r"\boxed{"
    start = 0
    while True:
        idx = text.find(marker, start)
        if idx < 0:
            break
        content_start = idx + len(marker)
        depth = 1
        pos = content_start
        escaped = False
        while pos < len(text):
            ch = text[pos]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    spans.append((content_start, pos))
                    break
            pos += 1
        start = idx + len(marker)
    if not spans:
        return "", False, 0
    left, right = spans[-1]
    return text[left:right].strip(), True, len(spans)


def _strip_markdown_code_fence(text: str) -> str:
    candidate = str(text).strip()
    fenced = re.fullmatch(r"```(?:[A-Za-z0-9_+.-]+)?\s*\n?(.*?)\n?```", candidate, re.DOTALL)
    return fenced.group(1).strip() if fenced else candidate


def _looks_like_python_definition(text: str) -> bool:
    try:
        tree = ast.parse(_strip_markdown_code_fence(text))
    except (SyntaxError, ValueError):
        return False
    return any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for node in tree.body)


def _python_function_names(code: str) -> List[str]:
    try:
        tree = ast.parse(_strip_markdown_code_fence(code))
    except (SyntaxError, ValueError):
        return []
    return [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def _function_signature_spec(code: str, function_name: str) -> Optional[Dict[str, Any]]:
    try:
        tree = ast.parse(_strip_markdown_code_fence(code))
    except (SyntaxError, ValueError):
        return None
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name != function_name:
            continue
        positional = [arg.arg for arg in [*node.args.posonlyargs, *node.args.args]]
        defaults = [None] * (len(positional) - len(node.args.defaults)) + [
            _safe_literal(default) for default in node.args.defaults
        ]
        kwonly = [arg.arg for arg in node.args.kwonlyargs]
        kw_defaults = [_safe_literal(default) for default in node.args.kw_defaults]
        return {
            "name": function_name,
            "positional": positional,
            "defaults": defaults,
            "vararg": node.args.vararg.arg if node.args.vararg else None,
            "kwonly": kwonly,
            "kw_defaults": kw_defaults,
        }
    return None


def _safe_literal(node: Optional[ast.AST]) -> Any:
    if node is None:
        return inspect._empty
    try:
        return ast.literal_eval(node)
    except Exception:
        return inspect._empty


def _extract_code_candidate(answer: str) -> str:
    answer = str(answer).strip()
    fenced = re.findall(r"```(?:[A-Za-z0-9_+.-]+)?\s*\n([\s\S]*?)\n?```", answer)
    if fenced:
        return fenced[-1].strip()
    # If the boxed answer contains leading prose despite the instruction, keep
    # the first top-level Python definition through the end of the parseable file.
    lines = answer.splitlines()
    for start, line in enumerate(lines):
        if re.match(r"^\s*(?:from\s+\S+\s+import|import\s+\S+|def\s+|class\s+|async\s+def\s+)", line):
            candidate = "\n".join(lines[start:]).strip()
            for end in range(len(candidate.splitlines()), 0, -1):
                partial = "\n".join(candidate.splitlines()[:end]).strip()
                try:
                    tree = ast.parse(partial)
                except (SyntaxError, ValueError):
                    continue
                if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in tree.body):
                    return partial
            return candidate
    return answer


def _select_pred_function(pred_code: str, ref_function: str) -> Optional[str]:
    names = _python_function_names(pred_code)
    if not names:
        return None
    if ref_function in names:
        return ref_function
    return names[0] if len(names) == 1 else None


def _values_for_arg(name: str) -> List[Any]:
    lowered = name.lower()
    if lowered in {"find_max", "flag", "reverse", "descending"} or lowered.startswith("is_"):
        return [True, False]
    if "threshold" in lowered:
        return [-2, -1, 0, 1, 2, 10]
    if lowered in {"m", "mod", "modulo"} or "modulo" in lowered:
        return [1, 2, 7, 10, 1000000007]
    if lowered in {"step", "stride"}:
        return [1, 2, 3]
    if lowered in {"s", "string", "text", "paren_string"} or "string" in lowered:
        return [
            "",
            "()",
            "(())",
            "(()()) ((())) () ((())()())",
            "(((()))) (()()) (((((()))))) ((())())",
        ]
    if lowered in {"l", "lst", "list", "arr", "array", "nums", "numbers", "values"} or lowered.endswith(("_list", "_array")):
        return [
            [],
            [1],
            [1, 2, 3],
            [3, 1, 2],
            [-3, -1, 0],
            [5, 3, -5, 2, -3, 3, 9, 0, 123, 1, -10],
        ]
    if lowered in {"n", "k", "i", "idx", "index", "target_n", "num", "number"} or lowered.endswith("_n"):
        return [-1, 0, 1, 2, 3, 4, 5, 8, 10, 12]
    return [0, 1, 2, 3, 5]


def _sample_product(value_sets: List[List[Any]], limit: int) -> List[List[Any]]:
    if not value_sets:
        return [[]]
    out: List[List[Any]] = []

    def rec(prefix: List[Any], idx: int) -> None:
        if len(out) >= limit:
            return
        if idx == len(value_sets):
            out.append(list(prefix))
            return
        for value in value_sets[idx]:
            prefix.append(value)
            rec(prefix, idx + 1)
            prefix.pop()
            if len(out) >= limit:
                return

    rec([], 0)
    return out


def _build_python_tests(spec: Dict[str, Any], limit: int = 80) -> List[Dict[str, Any]]:
    positional = list(spec["positional"])
    defaults = list(spec["defaults"])
    required_count = sum(1 for default in defaults if default is inspect._empty)
    tests: List[Dict[str, Any]] = []

    required_sets = [_values_for_arg(name) for name in positional[:required_count]]
    for args in _sample_product(required_sets, max(8, limit // 4)):
        tests.append({"args": args, "kwargs": {}})

    full_sets = [_values_for_arg(name)[:4] for name in positional]
    for args in _sample_product(full_sets, max(8, limit // 4)):
        tests.append({"args": args, "kwargs": {}})

    if spec.get("vararg"):
        var_values = _values_for_arg(spec["vararg"])
        tests.extend([
            {"args": [], "kwargs": {}},
            {"args": [var_values[0]], "kwargs": {}},
            {"args": [var_values[1], var_values[2]], "kwargs": {}},
            {"args": [[], [1, 2, 3], [-1, 0, 2]], "kwargs": {}},
        ])

    for kw_name, default in zip(spec["kwonly"], spec["kw_defaults"]):
        for test in list(tests[:12]):
            for value in _values_for_arg(kw_name)[:4]:
                updated = {"args": list(test["args"]), "kwargs": dict(test["kwargs"])}
                updated["kwargs"][kw_name] = value
                tests.append(updated)
        if default is inspect._empty and not tests:
            tests.append({"args": [], "kwargs": {kw_name: _values_for_arg(kw_name)[0]}})

    deduped: List[Dict[str, Any]] = []
    seen = set()
    for test in tests:
        key = json.dumps(test, sort_keys=True, ensure_ascii=False, default=repr)
        if key not in seen:
            deduped.append(test)
            seen.add(key)
        if len(deduped) >= limit:
            break
    return deduped or [{"args": [], "kwargs": {}}]


_PYTHON_OJ_HARNESS = r"""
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
    for test in payload["tests"]:
        try:
            value = func(*test.get("args", []), **test.get("kwargs", {}))
        except BaseException as exc:
            results.append({
                "status": "error",
                "type": type(exc).__name__,
                "message": str(exc)[:300],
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


def _run_python_function(code: str, function_name: str, tests: List[Dict[str, Any]], timeout: float = 5.0) -> Optional[List[dict]]:
    payload = json.dumps({
        "code": _strip_markdown_code_fence(code),
        "function_name": function_name,
        "tests": tests,
    }, ensure_ascii=False, default=repr)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _PYTHON_OJ_HARNESS],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    try:
        decoded = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return None
    if decoded.get("status") != "ok":
        return None
    results = decoded.get("results")
    return results if isinstance(results, list) else None


def _typed_value_equal(left_repr: str, right_repr: str, tolerance: float = 1e-6) -> bool:
    return _value_check(left_repr, right_repr, tolerance)


def _run_code_oj(predicted: str, reference: str, question: str) -> Tuple[bool, str, str]:
    del question
    ref_code = _strip_markdown_code_fence(reference)
    pred_code = _extract_code_candidate(predicted)
    ref_names = _python_function_names(ref_code)
    if not ref_names:
        return False, "code_oj_no_reference_function", ""
    ref_function = ref_names[0]
    pred_function = _select_pred_function(pred_code, ref_function)
    if pred_function is None:
        return False, "code_oj_no_model_function", ""
    spec = _function_signature_spec(ref_code, ref_function)
    if spec is None:
        return False, "code_oj_bad_reference_signature", ""

    tests = _build_python_tests(spec)
    ref_results = _run_python_function(ref_code, ref_function, tests)
    pred_results = _run_python_function(pred_code, pred_function, tests)
    if ref_results is None:
        return False, "code_oj_reference_error", ""
    if pred_results is None:
        return False, "code_oj_model_error", ""

    compared = 0
    for idx, (ref_result, pred_result) in enumerate(zip(ref_results, pred_results)):
        if ref_result.get("status") != "ok":
            continue
        compared += 1
        if pred_result.get("status") != "ok":
            return False, "code_oj_runtime_error", f"test={tests[idx]} error={pred_result}"
        if not _typed_value_equal(str(pred_result.get("repr", "")), str(ref_result.get("repr", ""))):
            detail = f"test={tests[idx]} expected={ref_result.get('repr')} got={pred_result.get('repr')}"
            return False, "code_oj_wrong_answer", detail
    if compared == 0:
        return False, "code_oj_no_valid_reference_tests", ""
    method = "code_oj_behavior"
    if pred_function != ref_function:
        method += "_renamed_function"
    return True, method, f"passed={compared}"


def _parse_number(text: str) -> Optional[Decimal]:
    s = str(text).strip()
    s = re.sub(r"\\left|\\right", "", s)
    s = re.sub(r"\\\(|\\\)|\\\[|\\\]|\$+", "", s)
    s = s.replace(",", "").strip()
    frac = re.fullmatch(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
    if frac:
        try:
            return Decimal(frac.group(1).strip()) / Decimal(frac.group(2).strip())
        except (InvalidOperation, ZeroDivisionError):
            return None
    simple_frac = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)", s)
    if simple_frac:
        try:
            return Decimal(simple_frac.group(1)) / Decimal(simple_frac.group(2))
        except (InvalidOperation, ZeroDivisionError):
            return None
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


class _SympyTimeout(Exception):
    pass


def _sympy_alarm(signum: int, frame: Any) -> None:
    raise _SympyTimeout


def _normalize_math_for_sympy(text: str) -> str:
    s = str(text).strip()
    s = re.sub(r"\\left|\\right", "", s)
    s = re.sub(r"\\\(|\\\)|\\\[|\\\]|\$+", "", s)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = s.replace("^", "**").replace("\\pi", "pi")
    s = re.sub(r"(?<=\d)\s*pi\b", "*pi", s)
    return s


def _value_check(predicted: str, reference: str, tolerance: float = 1e-6) -> bool:
    check = check_answer_detailed(
        predicted=predicted,
        reference=reference,
        domain="math",
        tolerance=tolerance,
        judge_model=None,
    )
    if check.correct:
        return True

    pred_num = _parse_number(predicted)
    ref_num = _parse_number(reference)
    if pred_num is not None and ref_num is not None:
        return abs(pred_num - ref_num) <= Decimal(str(tolerance))

    try:
        left = ast.literal_eval(str(predicted).strip())
        right = ast.literal_eval(str(reference).strip())
    except Exception:
        left = right = None
    if left is not None or right is not None:
        return _python_values_equal(left, right, tolerance)

    if len(str(predicted)) <= 200 and len(str(reference)) <= 200:
        old_handler = None
        try:
            import sympy

            old_handler = signal.signal(signal.SIGALRM, _sympy_alarm)
            signal.alarm(2)
            pred_expr = sympy.sympify(_normalize_math_for_sympy(predicted))
            ref_expr = sympy.sympify(_normalize_math_for_sympy(reference))
            ok = sympy.simplify(pred_expr - ref_expr) == 0
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
            return bool(ok)
        except Exception:
            if old_handler is not None:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
    return _normalize_text(predicted) == _normalize_text(reference)


def _python_values_equal(left: Any, right: Any, tolerance: float) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(Decimal(str(left)) - Decimal(str(right))) <= Decimal(str(tolerance))
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_python_values_equal(a, b, tolerance) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(_python_values_equal(left[k], right[k], tolerance) for k in left)
    return left == right


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", str(text).strip().lower())


def grade_answer(turn: V12Turn, extracted_answer: str, raw_response: str, boxed_found: bool) -> Tuple[bool, float, str, str, str]:
    if not boxed_found or not extracted_answer.strip():
        return False, 0.0, "missing_boxed_answer", "not_needed", ""

    if turn.domain == "code" and _looks_like_python_definition(turn.answer):
        correct, method, detail = _run_code_oj(extracted_answer, turn.answer, turn.prompt)
        return correct, 1.0 if correct else 0.0, method, "not_needed", detail

    check = check_answer_detailed(
        predicted=extracted_answer,
        reference=turn.answer,
        domain=turn.domain,
        judge_model=None,
        raw_response=raw_response,
        question=turn.prompt,
        environment={},
    )
    return check.correct, check.score, check.method, check.judge_status, check.judge_error


def _load_cached(log_path: Path) -> Dict[Tuple[str, int], dict]:
    if not log_path.exists():
        return {}
    cache: Dict[Tuple[str, int], dict] = {}
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cache[(str(rec.get("sequence_id")), int(rec.get("turn_index", -1)))] = rec
    return cache


def _append_jsonl_many(path: Path, records: List[dict], lock: threading.Lock) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        # A hard interruption can leave the final JSON object without its
        # terminating newline.  Always separate the next checkpoint so one
        # damaged tail record cannot swallow a later valid record.
        needs_separator = False
        if path.exists() and path.stat().st_size:
            with open(path, "rb") as existing:
                existing.seek(-1, 2)
                needs_separator = existing.read(1) != b"\n"
        with open(path, "a", encoding="utf-8") as f:
            if needs_separator:
                f.write("\n")
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _evaluate_sequence(
    seq: str,
    turns: List[V12Turn],
    *,
    model: str,
    condition: str,
    system_prompt: str,
    include_history: bool,
    run_index: int,
    max_tokens: int,
    temperature: float,
    stream_output: bool,
    cached: Dict[Tuple[str, int], dict],
    resume: bool,
    allow_unboxed_fallback: bool,
    log_path: Path,
    log_lock: threading.Lock,
    verbose: bool,
    scoring_contexts: Dict[Tuple[str, int], V12ScoringContext],
    request_retries: int = config.MAX_RETRIES,
) -> List[V12Result]:
    del allow_unboxed_fallback  # deterministic shared extraction owns fallback policy
    assistant_history: Dict[int, str] = {}
    results: List[V12Result] = []

    for turn in turns:
        key = (seq, turn.turn)
        if resume and key in cached:
            rec = cached[key]
            assistant_history[turn.turn] = str(rec["raw_response"])
            try:
                results.append(V12Result(**{k: rec[k] for k in V12Result.__dataclass_fields__ if k in rec}))
            except Exception:
                pass
            continue

        messages = _build_messages(
            turns,
            turn.turn,
            assistant_history,
            system_prompt,
            include_history=include_history,
        )
        response_obj = generate(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            return_metadata=True,
            stream=stream_output,
            # A client-side delimiter is meaningful only while streaming.  In
            # non-stream mode the provider must be allowed to return the full
            # completion so raw_response_full remains an actual audit cache;
            # truncate_at_final below derives the canonical response from it.
            stop_after="</FINAL>" if stream_output else None,
            max_retries=request_retries,
        )
        raw_response_full = str(response_obj["message"])
        raw_response, _cutoff, _cut_method = truncate_at_final(
            raw_response_full,
            allow_box_fallback=True,
        )
        scoring_context = scoring_contexts.get(key)
        if scoring_context is None:
            raise RuntimeError(f"missing precompiled scoring context for seq={seq} turn={turn.turn}")
        scored = score_response(
            raw_response,
            scoring_context,
            finish_reason=(
                None
                if response_obj.get("finish_reason") is None
                else str(response_obj.get("finish_reason"))
            ),
        )
        result = V12Result(
            sequence_id=seq,
            turn_index=turn.turn,
            condition=condition,
            domain=turn.domain,
            level=turn.level,
            prompt=turn.prompt,
            model_answer=scored.model_answer,
            reference_answer=turn.answer,
            is_correct=scored.is_correct,
            score=scored.score,
            raw_response=raw_response,
            boxed_found=scored.boxed_found,
            boxed_count=scored.boxed_count,
            grading_method=scored.grading_method,
            judge_status=scored.judge_status,
            judge_error=scored.judge_error,
            prompt_tokens=int(response_obj.get("prompt_tokens", 0) or 0),
            completion_tokens=int(response_obj.get("completion_tokens", 0) or 0),
            finish_reason=response_obj.get("finish_reason"),
            cost_usd=float(response_obj.get("total_usd", 0.0)),
            logged_at=date_str(),
            run_index=run_index,
            raw_response_full=raw_response_full,
            protocol_version=CURRENT_PROTOCOL_VERSION,
            database_scoring_version=(
                DATABASE_SCORING_VERSION if turn.domain == "database" else None
            ),
            received_usage=response_obj.get("received_usage"),
            billed_usage=response_obj.get("billed_usage"),
        )
        # Checkpoint each successful turn before it becomes part of the live
        # conversation state.  If a later turn times out, --resume continues
        # from the first missing turn instead of repeating the whole sequence.
        _append_jsonl_many(log_path, [result.to_dict()], log_lock)
        results.append(result)
        assistant_history[turn.turn] = raw_response

        if verbose:
            status = "OK" if scored.is_correct else "NO"
            tqdm.write(
                f"[eval] seq={seq} turn={turn.turn} {turn.domain} "
                f"{status} method={scored.grading_method}"
            )

    return results


def _dedupe_sort_records(records: Iterable[dict]) -> List[dict]:
    by_key: Dict[Tuple[str, int], dict] = {}
    for rec in records:
        by_key[(str(rec.get("sequence_id")), int(rec.get("turn_index", -1)))] = rec
    return [
        by_key[key]
        for key in sorted(by_key, key=lambda item: (_seq_sort_key(item[0]), item[1]))
    ]


def _with_run_suffix(filename: str, run_index: int) -> str:
    path = Path(filename)
    return f"{path.stem}_run_{run_index}{path.suffix}"


def _linear_percentile(values: List[float], quantile: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered[lower_index]
    weight = position - lower_index
    return ordered[lower_index] * (1.0 - weight) + ordered[upper_index] * weight


def _accuracy_summary(values: Iterable[float]) -> Dict[str, Any]:
    numeric = [float(value) for value in values]
    return {
        "count": len(numeric),
        "values": numeric,
        "mean": mean(numeric) if numeric else None,
        "min": min(numeric) if numeric else None,
        "max": max(numeric) if numeric else None,
        "p10": _linear_percentile(numeric, 0.10),
        "p90": _linear_percentile(numeric, 0.90),
    }


def summarize_runs(run_metrics: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    ordered_run_ids = sorted(
        run_metrics,
        key=lambda run_id: int(run_id.removeprefix("run_")),
    )
    ordered_metrics = [run_metrics[run_id] for run_id in ordered_run_ids]

    def summarize_mapping(field: str) -> Dict[str, Dict[str, Any]]:
        keys = sorted(
            {
                str(key)
                for metrics in ordered_metrics
                for key in metrics.get(field, {})
            },
            key=lambda key: (int(key), key) if key.isdigit() else (10**12, key),
        )
        return {
            key: _accuracy_summary(
                metrics[field][key]
                for metrics in ordered_metrics
                if key in metrics.get(field, {}) and metrics[field][key] is not None
            )
            for key in keys
        }

    return {
        "completed_runs": len(ordered_run_ids),
        "run_ids": ordered_run_ids,
        "accuracy": _accuracy_summary(
            metrics["accuracy"]
            for metrics in ordered_metrics
            if metrics.get("accuracy") is not None
        ),
        "accuracy_by_turn": summarize_mapping("accuracy_by_turn"),
        "accuracy_by_domain": summarize_mapping("accuracy_by_domain"),
        "accuracy_by_level": summarize_mapping("accuracy_by_level"),
    }


def compute_v12_metrics(records: List[dict]) -> Dict[str, Any]:
    total = len(records)
    correct = sum(1 for r in records if r.get("is_correct"))
    by_domain: Dict[str, List[dict]] = defaultdict(list)
    by_turn: Dict[int, List[dict]] = defaultdict(list)
    by_level: Dict[str, List[dict]] = defaultdict(list)
    by_method = Counter(str(r.get("grading_method", "")) for r in records)
    for rec in records:
        by_domain[str(rec.get("domain", ""))].append(rec)
        by_turn[int(rec.get("turn_index", -1))].append(rec)
        by_level[str(rec.get("level", ""))].append(rec)

    def acc(rows: List[dict]) -> Optional[float]:
        if not rows:
            return None
        return sum(1 for r in rows if r.get("is_correct")) / len(rows)

    return {
        "total": total,
        "correct": correct,
        "accuracy": acc(records),
        "accuracy_by_domain": {k: acc(v) for k, v in sorted(by_domain.items())},
        "accuracy_by_turn": {str(k): acc(v) for k, v in sorted(by_turn.items())},
        "accuracy_by_level": {k: acc(v) for k, v in sorted(by_level.items())},
        "grading_method_counts": dict(by_method),
        "boxed_missing": sum(1 for r in records if not r.get("boxed_found")),
        "boxed_multiple": sum(1 for r in records if int(r.get("boxed_count", 0)) > 1),
        "token_usage": summarize_token_usage(records),
    }


def summarize_token_usage(records: List[dict]) -> Dict[str, Any]:
    prompt_tokens = [int(r.get("prompt_tokens", 0) or 0) for r in records if int(r.get("prompt_tokens", 0) or 0) > 0]
    completion_tokens = [int(r.get("completion_tokens", 0) or 0) for r in records if int(r.get("completion_tokens", 0) or 0) > 0]
    by_seq: Dict[str, List[dict]] = defaultdict(list)
    for rec in records:
        by_seq[str(rec.get("sequence_id"))].append(rec)
    seq_completion_totals = [
        sum(int(r.get("completion_tokens", 0) or 0) for r in rows)
        for rows in by_seq.values()
    ]

    return {
        "prompt_tokens": _num_summary(prompt_tokens),
        "completion_tokens": _num_summary(completion_tokens),
        "completion_tokens_per_11_turn_sequence": _num_summary(seq_completion_totals),
        "max_observed_context_plus_completion": (
            max(prompt_tokens or [0]) + max(completion_tokens or [0])
        ),
    }


def build_aggregate_metrics(
    *,
    model: str,
    mode: str,
    condition: str,
    requested_runs: int,
    run_metrics: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        model: {
            "model": model,
            "mode": mode,
            "condition": condition,
            "requested_runs": requested_runs,
            "runs": run_metrics,
            "summary": summarize_runs(run_metrics),
        }
    }


def _save_json_atomic(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.tmp")
    with open(temp_path, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    os.replace(temp_path, path)


def _normalize_run_jsonl(path: Path, run_index: int) -> None:
    if not path.exists():
        return
    records = load_jsonl(path)
    changed = False
    for record in records:
        if record.get("run_index") != run_index:
            record["run_index"] = run_index
            changed = True
    if not changed:
        return
    temp_path = path.with_name(f"{path.name}.tmp")
    save_jsonl(records, temp_path)
    os.replace(temp_path, path)


def migrate_legacy_artifacts(
    *,
    model: str,
    mode: str,
    legacy_log_path: Path,
    run1_log_path: Path,
    legacy_results_path: Path,
    run1_results_path: Path,
    legacy_metrics_path: Path,
    metrics_path: Path,
) -> None:
    mode_config = MODE_CONFIG[mode]

    for legacy_path, run1_path in (
        (legacy_log_path, run1_log_path),
        (legacy_results_path, run1_results_path),
    ):
        if legacy_path != run1_path and legacy_path.exists():
            if run1_path.exists():
                raise FileExistsError(
                    f"Cannot migrate {legacy_path}: target already exists: {run1_path}"
                )
            run1_path.parent.mkdir(parents=True, exist_ok=True)
            legacy_path.replace(run1_path)
        _normalize_run_jsonl(run1_path, 1)

    if legacy_metrics_path != metrics_path and legacy_metrics_path.exists():
        if metrics_path.exists():
            raise FileExistsError(
                f"Cannot migrate {legacy_metrics_path}: target already exists: {metrics_path}"
            )
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_metrics_path.replace(metrics_path)

    if not metrics_path.exists():
        return
    with open(metrics_path, "r", encoding="utf-8") as stream:
        payload = json.load(stream)
    model_metrics = payload.get(model)
    if not isinstance(model_metrics, dict):
        raise ValueError(f"{metrics_path}: missing metrics for model {model!r}")

    if isinstance(model_metrics.get("runs"), dict):
        run_metrics = dict(model_metrics["runs"])
        requested_runs = int(model_metrics.get("requested_runs", len(run_metrics)))
    else:
        run_metrics = {"run_1": model_metrics}
        requested_runs = 1
    for run_id, metrics in run_metrics.items():
        metrics["run_index"] = int(run_id.removeprefix("run_"))

    aggregate = build_aggregate_metrics(
        model=model,
        mode=mode,
        condition=str(mode_config["condition"]),
        requested_runs=requested_runs,
        run_metrics=run_metrics,
    )
    _save_json_atomic(aggregate, metrics_path)


def _num_summary(values: List[int]) -> Dict[str, Optional[float]]:
    if not values:
        return {"count": 0, "min": None, "mean": None, "p95": None, "max": None}
    ordered = sorted(values)
    p95_idx = min(len(ordered) - 1, math.ceil(len(ordered) * 0.95) - 1)
    return {
        "count": len(values),
        "min": ordered[0],
        "mean": mean(values),
        "p95": ordered[p95_idx],
        "max": ordered[-1],
    }


def _estimate_tokens_text(text: str) -> int:
    # Conservative-ish fallback when the model tokenizer is unavailable.
    # English/code/math commonly lands near 3-4 chars/token; use 3.5.
    return max(1, math.ceil(len(text) / 3.5))


def _estimate_messages_tokens(messages: List[Dict[str, str]]) -> int:
    return sum(_estimate_tokens_text(m["content"]) + 4 for m in messages) + 3


def estimate_context_budget(
    sequences: Dict[str, List[V12Turn]],
    system_prompt: str,
    *,
    include_history: bool = True,
) -> Dict[str, Any]:
    prompt_estimates: List[int] = []
    per_seq_final_prompt: List[int] = []
    for _seq, turns in sequences.items():
        assistant_history: Dict[int, str] = {}
        for turn in turns:
            messages = _build_messages(
                turns,
                turn.turn,
                assistant_history,
                system_prompt,
                include_history=include_history,
            )
            estimate = _estimate_messages_tokens(messages)
            prompt_estimates.append(estimate)
            if turn.turn == turns[-1].turn:
                per_seq_final_prompt.append(estimate)
            # Reference answers are a lower-bound proxy for previous assistant
            # messages before real model completions are available.
            assistant_history[turn.turn] = turn.answer
    max_prompt = max(prompt_estimates or [0])
    p95_prompt = _num_summary(prompt_estimates).get("p95") or 0
    estimate_method = "approx_chars_div_3.5_plus_chat_overhead"
    if include_history:
        estimate_method += "_using_reference_answers_as_history"
    else:
        estimate_method += "_single_turn_system_plus_current_prompt"
    return {
        "method": estimate_method,
        "prompt_tokens_estimated": _num_summary(prompt_estimates),
        "turn11_prompt_tokens_estimated": _num_summary(per_seq_final_prompt),
        "recommended_max_model_len_for_max_tokens_1024": int(max_prompt + 1024),
        "recommended_max_model_len_for_max_tokens_2048": int(max_prompt + 2048),
        "recommended_max_model_len_for_max_tokens_4096": int(max_prompt + 4096),
        "p95_max_model_len_for_max_tokens_4096": int(p95_prompt + 4096),
    }


def _select_scoring_turns(
    contexts: List[Dict[str, Any]],
    *,
    oracle_path: Path,
    database_metadata: Dict[str, str],
) -> Dict[Tuple[str, int], V12Turn]:
    """Select oracle grading prompts without dropping database metadata."""
    selected: Dict[Tuple[str, int], V12Turn] = {}
    for context in contexts:
        for seq, turns in context["sequences"].items():
            for turn in turns:
                selected.setdefault((str(seq), int(turn.turn)), turn)
    if not oracle_path.exists():
        return selected

    oracle_sequences = _load_v12_sequences(oracle_path, database_metadata)
    oracle_turns = {
        (str(seq), int(turn.turn)): turn
        for seq, turns in oracle_sequences.items()
        for turn in turns
    }
    for key in list(selected):
        if key in oracle_turns:
            selected[key] = oracle_turns[key]
    return selected


def print_metrics(metrics: Dict[str, Any]) -> None:
    acc = metrics.get("accuracy")
    acc_text = f"{acc * 100:.1f}%" if isinstance(acc, (int, float)) else "N/A"
    print("\n" + "=" * 60)
    print("DynaEval v12 Metrics")
    print("=" * 60)
    print(f"Total: {metrics.get('total', 0)}")
    print(f"Correct: {metrics.get('correct', 0)}")
    print(f"Accuracy: {acc_text}")
    print("\n[Accuracy by Domain]")
    for domain, value in metrics.get("accuracy_by_domain", {}).items():
        pct = f"{value * 100:.1f}%" if value is not None else "N/A"
        print(f"  {domain:<8} {pct}")
    print("\n[Token Usage]")
    token_usage = metrics.get("token_usage", {})
    print(f"  prompt_tokens: {token_usage.get('prompt_tokens')}")
    print(f"  completion_tokens: {token_usage.get('completion_tokens')}")
    print(f"  per_seq_completion_total: {token_usage.get('completion_tokens_per_11_turn_sequence')}")


def compile_scoring_contexts(
    turns_by_key: Dict[Tuple[str, int], V12Turn],
) -> Dict[Tuple[str, int], V12ScoringContext]:
    """Preflight every current-v12 grader once before model inference starts."""
    compiled: Dict[Tuple[str, int], V12ScoringContext] = {}
    code_plans = 0
    database_references = 0
    for index, key in enumerate(
        sorted(turns_by_key, key=lambda item: (_seq_sort_key(item[0]), item[1])),
        start=1,
    ):
        turn = turns_by_key[key]
        if turn.domain == "database":
            try:
                preflight_database_reference(turn.answer, turn.db_id)
            except Exception as exc:
                raise RuntimeError(
                    f"Database scoring preflight failed for seq={turn.seq} "
                    f"turn={turn.turn} db_id={turn.db_id!r}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            database_references += 1
        try:
            context = build_scoring_context(
                domain=turn.domain,
                prompt=turn.prompt,
                reference=turn.answer,
                source_id=turn.db_id,
            )
        except Exception as exc:
            context = V12ScoringContext(
                domain=turn.domain,
                prompt=turn.prompt,
                reference=turn.answer,
                task_kind="value",
                required_function=None,
                problem_code="scoring_context_setup_error",
                problem_detail=f"{type(exc).__name__}: {exc}",
            )
        compiled[key] = context
        if context.reference_plan is not None:
            code_plans += 1
            if code_plans % 50 == 0:
                print(f"[eval] Reference OJ plans preflighted: {code_plans}")
        if index % 1000 == 0:
            print(f"[eval] Scoring contexts compiled: {index}/{len(turns_by_key)}")
    problem_count = sum(bool(context.problem_code) for context in compiled.values())
    print(
        f"[eval] Scoring preflight complete: contexts={len(compiled)} "
        f"OJ_plans={code_plans} database_references={database_references} "
        f"problem_items={problem_count}"
    )
    return compiled


def _prepare_resume_state(
    cached: Dict[Tuple[str, int], dict],
    sequences: Dict[str, List[V12Turn]],
) -> Tuple[Dict[Tuple[str, int], dict], Dict[str, List[V12Turn]]]:
    """Validate protocol boundaries and return only sequences needing work.

    A complete historical sequence can be reused as one immutable unit even
    when its protocol predates the current final-v2 Database SQL contract. A
    partial historical sequence cannot be continued under a different
    protocol. Only partial sequences already using the current protocol remain
    resumable turn by turn.
    """
    expected_by_seq = {
        str(seq): {(str(seq), int(turn.turn)) for turn in turns}
        for seq, turns in sequences.items()
    }
    turns_by_key = {
        (str(seq), int(turn.turn)): turn
        for seq, turns in sequences.items()
        for turn in turns
    }
    expected_keys = set().union(*expected_by_seq.values()) if expected_by_seq else set()
    selected_cache = {key: record for key, record in cached.items() if key in expected_keys}
    pending: Dict[str, List[V12Turn]] = {}

    # A raw response is reusable only for the exact input/reference pair that
    # produced it.  This is especially important for repaired Database prompts:
    # silently attaching an old completion to a newly self-contained question
    # would make incremental resume look complete while evaluating a model on
    # an input it never saw.  Historical records already carry all three fields,
    # so this check remains compatible with the original 343-sequence logs.
    stale: List[str] = []
    for key, record in selected_cache.items():
        turn = turns_by_key[key]
        mismatches = []
        if str(record.get("domain", "")) != turn.domain:
            mismatches.append("domain")
        if str(record.get("prompt", "")) != turn.prompt:
            mismatches.append("prompt")
        if str(record.get("reference_answer", "")) != turn.answer:
            mismatches.append("reference_answer")
        if mismatches:
            stale.append(
                f"seq={key[0]} turn={key[1]} fields={','.join(mismatches)}"
            )
        else:
            # Difficulty labels are analysis metadata rather than model input,
            # so they may be refreshed after generated-SQL hardness is rebuilt.
            record["level"] = turn.level
    if stale:
        preview = "; ".join(stale[:10])
        suffix = "" if len(stale) <= 10 else f"; ... and {len(stale) - 10} more"
        raise RuntimeError(
            "Refusing to reuse cached responses for a changed dataset item: "
            + preview
            + suffix
        )

    for seq, turns in sequences.items():
        seq = str(seq)
        expected = expected_by_seq[seq]
        present = {key for key in selected_cache if key[0] == seq}
        records = [selected_cache[key] for key in present]
        protocols = {
            str(record.get("protocol_version") or "legacy-boxed-v12")
            for record in records
        }
        legacy_protocols = protocols - {CURRENT_PROTOCOL_VERSION}
        if legacy_protocols:
            if len(protocols) != 1:
                raise RuntimeError(
                    f"Refusing mixed protocols inside seq={seq}: {sorted(protocols)}"
                )
            if present != expected:
                missing = sorted(turn for _sid, turn in expected - present)
                raise RuntimeError(
                    f"Refusing to extend partial legacy-protocol seq={seq}; "
                    f"missing_turns={missing} protocol={next(iter(protocols))}"
                )
            continue
        if present != expected:
            ordered_keys = [(seq, int(turn.turn)) for turn in turns]
            expected_prefix = set(ordered_keys[: len(present)])
            if present != expected_prefix:
                cached_turns = sorted(turn for _sid, turn in present)
                raise RuntimeError(
                    f"Refusing non-contiguous partial cache for seq={seq}: "
                    f"cached_turns={cached_turns}"
                )
            missing_raw = sorted(
                turn
                for key_seq, turn in present
                if not isinstance(selected_cache[(key_seq, turn)].get("raw_response"), str)
            )
            if missing_raw:
                raise RuntimeError(
                    f"Refusing partial cache without raw_response for seq={seq}: "
                    f"turns={missing_raw}"
                )
            pending[seq] = turns

    return selected_cache, pending


def run_model(
    *,
    model: str,
    mode: str,
    sequences: Dict[str, List[V12Turn]],
    args: argparse.Namespace,
    workers: int,
    run_index: int,
    scoring_contexts: Dict[Tuple[str, int], V12ScoringContext],
    api_model: Optional[str] = None,
) -> List[dict]:
    mode_config = MODE_CONFIG[mode]
    request_model = api_model or model
    model_safe = sanitize_model_name(model)
    log_name = _with_run_suffix(str(mode_config["log_name"]), run_index)
    log_path = Path(args.log_dir) / model_safe / log_name
    if not args.resume and log_path.exists():
        log_path.unlink()
    cached = _load_cached(log_path) if args.resume else {}
    cached = {
        key: {**record, "run_index": run_index}
        for key, record in cached.items()
    }
    cached, pending_sequences = _prepare_resume_state(cached, sequences)
    pending_turns = sum(len(turns) for turns in pending_sequences.values())
    print(
        f"[eval] Resume state mode={mode} run_{run_index}: "
        f"cached_turns={len(cached)} pending_sequences={len(pending_sequences)} "
        f"pending_turns={pending_turns}"
    )
    log_lock = threading.Lock()
    results_by_seq: Dict[str, List[V12Result]] = {}

    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(pending_sequences)))) as executor:
        futures = {
            executor.submit(
                _evaluate_sequence,
                seq,
                turns,
                model=request_model,
                condition=str(mode_config["condition"]),
                system_prompt=str(mode_config["system_prompt"]),
                include_history=bool(mode_config["include_history"]),
                run_index=run_index,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                stream_output=args.stream_output,
                cached=cached,
                resume=args.resume,
                allow_unboxed_fallback=args.allow_unboxed_fallback,
                log_path=log_path,
                log_lock=log_lock,
                verbose=args.verbose,
                scoring_contexts=scoring_contexts,
                request_retries=getattr(args, "request_retries", config.MAX_RETRIES),
            ): seq
            for seq, turns in pending_sequences.items()
        }
        bar = tqdm(
            total=len(futures),
            desc=f"{model}/{mode}/run_{run_index}",
            unit="seq",
            dynamic_ncols=True,
        )
        for future in as_completed(futures):
            seq = futures[future]
            try:
                results_by_seq[seq] = future.result()
            except Exception as exc:
                bar.close()
                raise RuntimeError(
                    f"{model}/{mode}/run_{run_index}/seq={seq} failed: {exc}"
                ) from exc
            done_records = [r for rows in results_by_seq.values() for r in rows]
            acc = sum(1 for r in done_records if r.is_correct) / len(done_records) if done_records else 0.0
            bar.update(1)
            bar.set_postfix(acc=f"{acc:.1%}", turns=len(done_records), workers=workers)
        bar.close()

    output_records: List[dict] = []
    for seq in sorted(results_by_seq, key=_seq_sort_key):
        output_records.extend(result.to_dict() for result in sorted(results_by_seq[seq], key=lambda r: r.turn_index))

    # Merge with prior log/results so resume produces a clean, unique file.
    merged = _dedupe_sort_records([*cached.values(), *output_records])
    return merged


def _resolve_output_name(path_text: str, mode: str, kind: str) -> str:
    path = Path(path_text)
    mode_config = MODE_CONFIG[mode]
    default_name = "eval_results.jsonl" if kind == "results" else "metrics.json"
    configured_default = str(
        mode_config["default_results_name" if kind == "results" else "default_metrics_name"]
    )
    if path.name == default_name:
        return configured_default
    return path.name


def main() -> None:
    args = parse_args()
    if args.runs < 1:
        raise SystemExit("--runs must be at least 1")
    if args.request_retries < 1:
        raise SystemExit("--request-retries must be at least 1")
    modes = list(args.mode)
    if len(set(modes)) != len(modes):
        raise SystemExit("--mode values must not contain duplicates")

    multi_mode = len(modes) > 1
    explicit_path_args = [
        flag
        for flag, value in (
            ("--dataset", args.dataset),
            ("--output", args.output),
            ("--metrics-output", args.metrics_output),
            ("--log-dir", args.log_dir),
        )
        if value is not None
    ]
    if multi_mode and explicit_path_args:
        raise SystemExit(
            "Multi-mode evaluation uses mode-specific default paths; remove: "
            + ", ".join(explicit_path_args)
        )
    if args.dataset is not None and args.dataset_variant != "canonical":
        raise SystemExit("--dataset and --dataset-variant cannot be combined")

    default_output_requested = args.output is None
    default_metrics_requested = args.metrics_output is None
    args.output = args.output or "results_test/state_pressure_v12/eval_results.jsonl"
    args.metrics_output = (
        args.metrics_output or "results_test/state_pressure_v12/metrics.json"
    )
    args.log_dir = args.log_dir or "logs_test/state_pressure_v12"

    if args.smoke and args.max_sequences is None:
        args.max_sequences = 1
    _configure_api(args)
    workers = _effective_workers(args)
    model = str(args.model)
    api_model = str(args.api_model or model)

    contexts: List[Dict[str, Any]] = []
    for mode in modes:
        mode_config = MODE_CONFIG[mode]
        if not multi_mode and args.dataset is not None:
            dataset_path = Path(args.dataset)
        else:
            dataset_key = (
                "value_grounded_dataset"
                if args.dataset_variant == "value-grounded"
                else "default_dataset"
            )
            dataset_path = Path(str(mode_config[dataset_key]))
        if not dataset_path.exists():
            raise SystemExit(f"Dataset not found for mode={mode}: {dataset_path}")

        database_metadata_path = (
            Path(args.database_metadata) if args.database_metadata else None
        )
        database_metadata = _load_database_metadata(database_metadata_path)
        database_hardness_path = (
            Path(args.database_hardness) if args.database_hardness else None
        )
        database_hardness = _load_database_hardness(database_hardness_path)
        sequences = _filter_sequences(
            _load_v12_sequences(
                dataset_path,
                database_metadata,
                database_hardness,
            ),
            domain=args.domain,
            max_sequences=args.max_sequences,
            max_turns=args.max_turns,
        )
        if not sequences:
            raise SystemExit(f"No sequences selected for mode={mode}")

        system_prompt = str(mode_config["system_prompt"])
        include_history = bool(mode_config["include_history"])
        contexts.append(
            {
                "mode": mode,
                "config": mode_config,
                "condition": str(mode_config["condition"]),
                "dataset_path": dataset_path,
                "sequences": sequences,
                "total_turns": sum(len(turns) for turns in sequences.values()),
                "estimate": estimate_context_budget(
                    sequences,
                    system_prompt,
                    include_history=include_history,
                ),
            }
        )

    print("[eval] DynaEval v12 Evaluation")
    print(f"[eval] Date: {date_str()}")
    print(f"[eval] Model: {model}")
    if api_model != model:
        print(f"[eval] API model: {api_model}")
    print(f"[eval] Modes: {' -> '.join(modes)}")
    print(f"[eval] Dataset variant: {args.dataset_variant}")
    print(f"[eval] Endpoint: {config.OPENAI_BASE_URL}")
    print(f"[eval] Runs: {args.runs}  Workers per run: {workers}")
    print(f"[eval] Max tokens: {args.max_tokens}\n")
    for context in contexts:
        print(
            f"[eval] {context['mode']}: dataset={context['dataset_path']} "
            f"sequences={len(context['sequences'])} turns={context['total_turns']}"
        )
        print(
            "[eval] Context estimate: "
            + json.dumps(context["estimate"], ensure_ascii=False)
        )
    if args.estimate_only:
        return

    oracle_path = Path(str(MODE_CONFIG["oracle"]["default_dataset"]))
    selected_turns = _select_scoring_turns(
        contexts,
        oracle_path=oracle_path,
        database_metadata=database_metadata,
    )
    scoring_contexts = compile_scoring_contexts(selected_turns)

    results_base = Path(args.output).parent
    metrics_base = Path(args.metrics_output).parent
    model_safe = sanitize_model_name(model)
    results_model_dir = results_base / model_safe
    metrics_model_dir = metrics_base / model_safe
    results_model_dir.mkdir(parents=True, exist_ok=True)
    metrics_model_dir.mkdir(parents=True, exist_ok=True)

    for context in contexts:
        mode = str(context["mode"])
        mode_config = context["config"]
        results_name = _resolve_output_name(args.output, mode, "results")
        metrics_name = _resolve_output_name(args.metrics_output, mode, "metrics")
        metrics_path = metrics_model_dir / metrics_name
        legacy_results_name = (
            str(mode_config["legacy_results_name"])
            if default_output_requested
            else Path(args.output).name
        )
        legacy_metrics_name = (
            str(mode_config["legacy_metrics_name"])
            if default_metrics_requested
            else metrics_name
        )
        model_log_dir = Path(args.log_dir) / model_safe
        migrate_legacy_artifacts(
            model=model,
            mode=mode,
            legacy_log_path=model_log_dir / str(mode_config["log_name"]),
            run1_log_path=model_log_dir
            / _with_run_suffix(str(mode_config["log_name"]), 1),
            legacy_results_path=results_model_dir / legacy_results_name,
            run1_results_path=results_model_dir
            / _with_run_suffix(results_name, 1),
            legacy_metrics_path=metrics_model_dir / legacy_metrics_name,
            metrics_path=metrics_path,
        )

        run_metrics: Dict[str, Dict[str, Any]] = {}
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as stream:
                existing_payload = json.load(stream)
            existing_model_metrics = existing_payload.get(model, {})
            if isinstance(existing_model_metrics.get("runs"), dict):
                run_metrics.update(existing_model_metrics["runs"])
        context["results_name"] = results_name
        context["metrics_path"] = metrics_path
        context["run_metrics"] = run_metrics

    for run_index in range(1, args.runs + 1):
        print(f"\n[eval] ===== run_{run_index}/{args.runs} =====")
        for context in contexts:
            mode = str(context["mode"])
            condition = str(context["condition"])
            print(f"\n[eval] Starting {model!r} mode={mode} run_{run_index}")
            records = run_model(
                model=model,
                mode=mode,
                sequences=context["sequences"],
                args=args,
                workers=workers,
                run_index=run_index,
                scoring_contexts=scoring_contexts,
                api_model=api_model,
            )

            output_path = results_model_dir / _with_run_suffix(
                str(context["results_name"]), run_index
            )
            save_jsonl(records, output_path)
            print(f"[eval] Raw results saved to {output_path}")

            metrics = compute_v12_metrics(records)
            metrics["context_estimate_before_inference"] = context["estimate"]
            metrics["model"] = model
            metrics["api_model"] = api_model
            metrics["endpoint"] = config.OPENAI_BASE_URL
            metrics["mode"] = mode
            metrics["condition"] = condition
            metrics["run_index"] = run_index
            protocol_versions = {
                str(record.get("protocol_version", "legacy-boxed-v12"))
                for record in records
            }
            metrics["protocol_version"] = (
                next(iter(protocol_versions))
                if len(protocol_versions) == 1
                else "mixed:" + ",".join(sorted(protocol_versions))
            )
            run_metrics = context["run_metrics"]
            run_metrics[f"run_{run_index}"] = metrics
            print_metrics(metrics)

            aggregate = build_aggregate_metrics(
                model=model,
                mode=mode,
                condition=condition,
                requested_runs=args.runs,
                run_metrics=run_metrics,
            )
            metrics_path = context["metrics_path"]
            _save_json_atomic(aggregate, metrics_path)
            print(f"[eval] Aggregate metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
