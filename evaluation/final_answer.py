"""Deterministic, reference-blind final-answer extraction for DynaEval v12.

The extractor deliberately never receives a reference answer.  It accepts the
new explicit ``<FINAL>...</FINAL>`` protocol, common balanced box variants,
and conservative unboxed fallbacks.  Programming implementation tasks are
handled separately so a complete function in the visible response is not lost
merely because the model put an example value in its final box.
"""

from __future__ import annotations

import ast
import re
import warnings
from dataclasses import dataclass
from typing import Iterable, Optional


FINAL_OPEN = "<FINAL>"
FINAL_CLOSE = "</FINAL>"


@dataclass(frozen=True)
class BalancedSpan:
    command: str
    marker_start: int
    content_start: int
    content_end: int
    marker_end: int

    @property
    def content_slice(self) -> slice:
        return slice(self.content_start, self.content_end)


@dataclass(frozen=True)
class ExtractionResult:
    answer: str
    found: bool
    method: str
    ambiguous: bool
    boxed_count: int
    cutoff: Optional[int] = None


_BOX_MARKER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?P<command>\\boxed|\\box|boxed|box|\\fbox)\s*(?P<open>[{[(])",
    flags=re.IGNORECASE,
)
_FENCE_RE = re.compile(
    r"```(?:python|py|[A-Za-z0-9_+.-]+)?\s*\n([\s\S]*?)\n?```",
    flags=re.IGNORECASE,
)
_ANSWER_CUE_RE = re.compile(
    r"(?:"
    r"final\s+(?:answer|result|output)"
    r"|(?:the\s+)?(?:answer|result|output|return\s+value)"
    r")\s*(?:is|=|:)\s*(?P<answer>[^\n]+)",
    flags=re.IGNORECASE,
)


def _parse_ast(source: str, *, mode: str = "exec") -> ast.AST:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source, mode=mode)


def balanced_box_spans(text: str) -> list[BalancedSpan]:
    """Return every complete balanced box span, including common malformations."""
    source = str(text)
    spans: list[BalancedSpan] = []
    for match in _BOX_MARKER_RE.finditer(source):
        content_start = match.end()
        opener = match.group("open")
        closer = {"{": "}", "[": "]", "(": ")"}[opener]
        stack = [opener]
        pos = content_start
        escaped = False
        quote: Optional[str] = None
        triple = False
        while pos < len(source):
            ch = source[pos]
            if quote is not None:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif triple and source.startswith(quote * 3, pos):
                    pos += 2
                    quote = None
                    triple = False
                elif not triple and ch == quote:
                    quote = None
                pos += 1
                continue
            if ch in {"'", '"'}:
                if source.startswith(ch * 3, pos):
                    quote = ch
                    triple = True
                    pos += 3
                    continue
                quote = ch
                triple = False
                pos += 1
                continue
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch in "{[(":
                stack.append(ch)
            elif ch in "}])":
                expected = {"{": "}", "[": "]", "(": ")"}.get(stack[-1])
                if ch != expected:
                    # A non-container bracket may be ordinary LaTeX/text.  It
                    # cannot close the outer marker, so leave the stack alone.
                    pos += 1
                    continue
                stack.pop()
                if not stack:
                    spans.append(
                        BalancedSpan(
                            command=match.group("command"),
                            marker_start=match.start(),
                            content_start=content_start,
                            content_end=pos,
                            marker_end=pos + 1,
                        )
                    )
                    break
            pos += 1
    return spans


def unmatched_final_marker(text: str) -> bool:
    lowered = str(text).lower()
    return lowered.rfind(FINAL_OPEN.lower()) > lowered.rfind(FINAL_CLOSE.lower())


def unmatched_box_marker(text: str) -> bool:
    source = str(text)
    all_markers = list(_BOX_MARKER_RE.finditer(source))
    complete_starts = {span.marker_start for span in balanced_box_spans(source)}
    return any(match.start() not in complete_starts for match in all_markers)


def _final_tag_spans(text: str) -> list[tuple[int, int, int, int]]:
    source = str(text)
    lowered = source.lower()
    open_marker = FINAL_OPEN.lower()
    close_marker = FINAL_CLOSE.lower()
    spans: list[tuple[int, int, int, int]] = []
    pos = 0
    while True:
        start = lowered.find(open_marker, pos)
        if start < 0:
            break
        content_start = start + len(FINAL_OPEN)
        close = lowered.find(close_marker, content_start)
        if close < 0:
            break
        spans.append((start, content_start, close, close + len(FINAL_CLOSE)))
        pos = close + len(FINAL_CLOSE)
    return spans


def truncate_at_final(text: str, *, allow_box_fallback: bool = False) -> tuple[str, Optional[int], str]:
    """Cut response text after a complete final marker.

    Streaming inference should use only the explicit final tag.  The optional
    box fallback is intended for non-streaming compatibility and audits.
    """
    source = str(text)
    final_spans = _final_tag_spans(source)
    if final_spans:
        # The streaming client stops at the first complete protocol block, so
        # non-streaming canonicalization must use that same boundary.
        cutoff = final_spans[0][3]
        return source[:cutoff], cutoff, "final_tag"
    if allow_box_fallback:
        boxes = balanced_box_spans(source)
        if boxes:
            cutoff = boxes[0].marker_end
            return source[:cutoff], cutoff, "balanced_box"
    return source, None, "none"


def _strip_wrappers(value: str) -> str:
    candidate = str(value).strip()
    candidate = re.sub(r"^(?:[-*]\s+|#+\s*)", "", candidate).strip()
    candidate = candidate.rstrip(".;").strip()
    pairs = (("$", "$"), ("\\(", "\\)"), ("\\[", "\\]"))
    changed = True
    while changed:
        changed = False
        for left, right in pairs:
            if candidate.startswith(left) and candidate.endswith(right) and len(candidate) > len(left) + len(right):
                candidate = candidate[len(left):-len(right)].strip()
                changed = True
    return candidate


def _candidate_key(value: str) -> str:
    normalized = _strip_wrappers(value)
    normalized = normalized.replace("\\left", "").replace("\\right", "")
    return re.sub(r"\s+", "", normalized).lower()


_IGNORABLE_AFTER_FINAL_RE = re.compile(
    r"^(?:\s|[.,;:!?`'\"*_#-]|\$|\\[\])]|</?(?:final|answer)>)*$",
    flags=re.IGNORECASE,
)


def _terminal_span(source: str, span: BalancedSpan) -> bool:
    return bool(_IGNORABLE_AFTER_FINAL_RE.fullmatch(source[span.marker_end:]))


def _recover_unclosed_box(text: str, domain: str) -> Optional[str]:
    """Recover only a final marker whose payload is independently complete.

    This does not synthesize missing Python/code delimiters.  It is limited to
    a natural-stop value/math response where only the marker's outer closure
    is absent.
    """
    source = str(text)
    markers = list(_BOX_MARKER_RE.finditer(source))
    complete_starts = {span.marker_start for span in balanced_box_spans(source)}
    incomplete = [match for match in markers if match.start() not in complete_starts]
    if not incomplete:
        return None
    match = incomplete[-1]
    if match.group("open") != "{":
        return None
    payload = source[match.end():].strip()
    if not payload or len(payload) > 1000:
        return None
    # The payload itself must be a complete standalone typed/math value.  A
    # trailing unmatched Python/LaTeX container therefore remains missing.
    if _is_standalone_value(payload, domain):
        return _strip_wrappers(payload)
    return None


def _dedupe(values: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        candidate = _strip_wrappers(value)
        key = _candidate_key(candidate)
        if candidate and key and key not in seen:
            out.append(candidate)
            seen.add(key)
    return out


def _is_standalone_value(text: str, domain: str) -> bool:
    candidate = _strip_wrappers(text).strip("`").strip()
    if not candidate or len(candidate) > 500:
        return False
    lowered = candidate.lower()
    if lowered in {"true", "false", "none", "null", "yes", "no"}:
        return True
    try:
        ast.literal_eval(candidate)
        return True
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        pass
    if re.fullmatch(r"[-+]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*[-+]?\d+(?:\.\d+)?)?", candidate):
        return True
    if domain == "math" and re.fullmatch(
        r"[A-Za-z0-9_+\-*/^=.,(){}\[\]\\\s|:]+",
        candidate,
    ):
        return bool(re.search(r"\d|\\(?:frac|sqrt|pi)|[=^]", candidate))
    return False


def _unboxed_candidates(text: str, domain: str) -> tuple[list[str], str]:
    source = str(text).strip()
    cue_matches = list(_ANSWER_CUE_RE.finditer(source))
    if cue_matches:
        # An explicit final-answer cue dominates earlier reasoning.  The last
        # cue is deterministic and reference-blind.
        return [_strip_wrappers(cue_matches[-1].group("answer"))], "answer_cue"

    display_math: list[str] = []
    display_math.extend(re.findall(r"\$\$([\s\S]*?)\$\$", source))
    display_math.extend(re.findall(r"\\\[([\s\S]*?)\\\]", source))
    if display_math:
        last = _strip_wrappers(display_math[-1])
        if _is_standalone_value(last, domain):
            return [last], "final_display_math"

    lines = [line.strip() for line in source.splitlines() if line.strip()]
    if lines:
        last = _strip_wrappers(lines[-1])
        if _is_standalone_value(last, domain):
            return [last], "final_line"

    standalone = _dedupe(
        _strip_wrappers(line)
        for line in lines
        if _is_standalone_value(line, domain)
    )
    if len(standalone) == 1:
        return standalone, "unique_standalone_value"
    if len(standalone) > 1:
        return standalone, "ambiguous_standalone_values"
    return [], "no_candidate"


def _parseable_python_module(code: str, required_function: Optional[str]) -> bool:
    try:
        tree = _parse_ast(str(code).strip())
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return False
    names = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    return bool(names) and (not required_function or required_function in names)


def _python_candidates(text: str, required_function: Optional[str]) -> list[tuple[int, str]]:
    source = str(text)
    candidates: list[tuple[int, str]] = []
    for match in _FENCE_RE.finditer(source):
        code = match.group(1).strip()
        if _parseable_python_module(code, required_function):
            candidates.append((match.start(), code))

    # Boxes and FINAL blocks sometimes contain plain code rather than fences.
    for span in balanced_box_spans(source):
        code = source[span.content_slice].strip()
        if _parseable_python_module(code, required_function):
            candidates.append((span.marker_start, code))
    for start, content_start, content_end, _end in _final_tag_spans(source):
        code = source[content_start:content_end].strip()
        inner_boxes = balanced_box_spans(code)
        if inner_boxes:
            code = code[inner_boxes[-1].content_slice].strip()
        if _parseable_python_module(code, required_function):
            candidates.append((start, code))

    # Last-resort recovery for unfenced source surrounded by prose.  Retain
    # imports and top-level state by walking candidate starts backwards.
    lines = source.splitlines()
    starts = [
        index
        for index, line in enumerate(lines)
        if re.match(
            r"^\s*(?:from\s+\S+\s+import|import\s+\S+|@|(?:async\s+)?def\s+|class\s+|[A-Za-z_]\w*\s*=)",
            line,
        )
    ]
    for start_line in starts:
        char_pos = sum(len(line) + 1 for line in lines[:start_line])
        # Never salvage a syntactically valid prefix from an unclosed Markdown
        # fence: the omitted tail may contain a required branch or statement.
        if source[:char_pos].count("```") % 2:
            continue
        for end_line in range(len(lines), start_line, -1):
            code = "\n".join(lines[start_line:end_line]).strip()
            if _parseable_python_module(code, required_function):
                candidates.append((char_pos, code))
                break
    deduped: dict[str, tuple[int, str]] = {}
    for position, code in candidates:
        deduped[code] = max(deduped.get(code, (-1, code)), (position, code))
    return sorted(deduped.values(), key=lambda item: item[0])


def _valid_source_snippet(code: str, task_kind: str) -> bool:
    candidate = str(code).strip()
    if not candidate:
        return False
    try:
        if task_kind == "function_body":
            wrapped = "def __dynaeval_body__(*args, **kwargs):\n" + "\n".join(
                "    " + line for line in candidate.splitlines()
            )
            _parse_ast(wrapped)
            return True
        tree = _parse_ast(candidate)
        if task_kind == "assignment":
            meaningful = [
                node
                for node in tree.body
                if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str))
            ]
            return len(meaningful) == 1 and isinstance(meaningful[0], (ast.Assign, ast.AnnAssign))
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return False
    return False


def _fenced_snippet_candidates(text: str, task_kind: str) -> list[tuple[int, str]]:
    candidates: list[tuple[int, str]] = []
    for match in _FENCE_RE.finditer(str(text)):
        code = match.group(1).strip()
        if _valid_source_snippet(code, task_kind):
            candidates.append((match.start(), code))
    return candidates


def extract_final_answer(
    text: str,
    *,
    domain: str,
    task_kind: str = "value",
    required_function: Optional[str] = None,
    finish_reason: Optional[str] = None,
) -> ExtractionResult:
    """Extract one final answer without consulting the reference answer."""
    source = str(text)
    boxes = balanced_box_spans(source)

    if task_kind == "implementation":
        code_candidates = _python_candidates(source, required_function)
        if code_candidates:
            _position, code = code_candidates[-1]
            return ExtractionResult(
                answer=code,
                found=True,
                method="python_implementation",
                ambiguous=False,
                boxed_count=len(boxes),
            )
        # A scalar/value marker cannot satisfy an implementation contract.
        # In particular, never let a trailing example value rescue truncated
        # or syntactically incomplete source code.
        return ExtractionResult(
            answer="",
            found=False,
            method="missing_complete_python_implementation",
            ambiguous=False,
            boxed_count=len(boxes),
        )

    if task_kind in {"function_body", "assignment"}:
        snippet_candidates = _fenced_snippet_candidates(source, task_kind)
        if snippet_candidates:
            _position, snippet = snippet_candidates[-1]
            return ExtractionResult(
                answer=snippet,
                found=True,
                method=f"python_{task_kind}",
                ambiguous=False,
                boxed_count=len(boxes),
            )

    final_spans = _final_tag_spans(source)
    if final_spans:
        _start, content_start, content_end, cutoff = final_spans[0]
        content = source[content_start:content_end].strip()
        inner = balanced_box_spans(content)
        if inner:
            inner_values = [content[span.content_slice].strip() for span in inner]
            distinct = _dedupe(inner_values)
            if len(distinct) > 1:
                return ExtractionResult(
                    answer="",
                    found=False,
                    method="ambiguous_final_tag_boxes",
                    ambiguous=True,
                    boxed_count=len(boxes),
                    cutoff=cutoff,
                )
            answer = inner_values[0] if distinct else ""
        else:
            answer = content
        return ExtractionResult(
            answer=answer,
            found=bool(answer),
            method="final_tag_box" if inner else "final_tag",
            ambiguous=False,
            boxed_count=len(boxes),
            cutoff=cutoff,
        )

    if boxes:
        values = [source[span.content_slice].strip() for span in boxes]
        distinct = _dedupe(values)
        if len(distinct) == 1:
            span = boxes[0]
            method_suffix = "repeated_recovered" if len(boxes) > 1 else "unique"
        elif len(distinct) > 1:
            return ExtractionResult(
                answer="",
                found=False,
                method="ambiguous_multiple_boxed_answers",
                ambiguous=True,
                boxed_count=len(boxes),
            )
        else:
            span = boxes[-1]
            method_suffix = "empty"
        answer = source[span.content_slice].strip()
        command = span.command.lower().lstrip("\\")
        return ExtractionResult(
            answer=answer,
            found=bool(answer),
            method=f"balanced_{command}_{method_suffix}",
            ambiguous=False,
            boxed_count=len(boxes),
            cutoff=span.marker_end,
        )

    if str(finish_reason or "").lower() == "stop" and task_kind != "implementation":
        recovered = _recover_unclosed_box(source, domain)
        if recovered is not None:
            return ExtractionResult(
                answer=recovered,
                found=True,
                method="unclosed_outer_box_recovered",
                ambiguous=False,
                boxed_count=0,
            )

    candidates, method = _unboxed_candidates(source, domain)
    unique = _dedupe(candidates)
    if len(unique) == 1:
        return ExtractionResult(
            answer=unique[0],
            found=True,
            method=method,
            ambiguous=False,
            boxed_count=0,
        )
    return ExtractionResult(
        answer="",
        found=False,
        method=method,
        ambiguous=len(unique) > 1,
        boxed_count=0,
    )


def has_repeated_suffix(text: str) -> bool:
    """Detect obvious repeated-output loops without model- or reference-specific logic."""
    source = str(text)
    tokens = re.findall(
        r"\\[A-Za-z]+|[A-Za-z_]+|[-+]?\d+(?:\.\d+)?|[^\w\s]",
        source.lower(),
    )
    if len(tokens) < 40:
        return False

    # Detect an arbitrary exact periodic suffix.  Requiring at least 2.5
    # complete repeated periods is intentionally conservative: two ordinary
    # similar paragraphs are not enough, while a generation loop that fills
    # the output window normally contains many cycles.
    anchor_width = 8
    for trim in range(0, 1):
        end = len(tokens) - trim
        anchor = tokens[end - anchor_width:end]
        search_start = max(0, end - 2400)
        best_matched = 0
        best_period = 1
        for start in range(end - anchor_width - 1, search_start - 1, -1):
            if tokens[start:start + anchor_width] != anchor:
                continue
            period = end - anchor_width - start
            if period < 4 or period > 800:
                continue
            matched = 0
            lower = max(period, end - min(2400, period * 3))
            for index in range(end - 1, lower - 1, -1):
                if tokens[index] != tokens[index - period]:
                    break
                matched += 1
            if matched > best_matched:
                best_matched = matched
                best_period = period
        required = max(40, int(best_period * 2.5 + 0.999999))
        if best_matched >= required:
            return True
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", source) if p.strip()]
    return len(paragraphs) >= 2 and len(paragraphs[-1]) >= 40 and paragraphs[-1] == paragraphs[-2]
