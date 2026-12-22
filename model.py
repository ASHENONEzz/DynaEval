"""
model.py — Thin wrapper around OpenAI-compatible APIs.

Mirrors the interface used in lost_in_conversation/model_openai.py but is
self-contained so dynaeval has no import dependency on the sibling project.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import httpx
from openai import AzureOpenAI, OpenAI

import config

# Cache client per (base_url, api_key) to avoid rebuilding on every call.
_client_cache: dict = {}


def _make_http_client(base_url: str | None, timeout: httpx.Timeout) -> httpx.Client:
    """Return an httpx client that bypasses the system proxy for localhost URLs."""
    is_local = base_url and any(h in base_url for h in ("localhost", "127.0.0.1", "::1"))
    if is_local:
        return httpx.Client(timeout=timeout, trust_env=False)
    return httpx.Client(timeout=timeout)


def _get_client() -> OpenAI:
    timeout = httpx.Timeout(
        connect=15.0,
        read=float(config.REQUEST_TIMEOUT),
        write=30.0,
        pool=15.0,
    )
    if config.AZURE_API_KEY and config.AZURE_ENDPOINT:
        key = ("azure", config.AZURE_ENDPOINT, config.REQUEST_TIMEOUT)
        if key not in _client_cache:
            _client_cache[key] = AzureOpenAI(
                api_key=config.AZURE_API_KEY,
                azure_endpoint=config.AZURE_ENDPOINT,
                api_version="2024-10-01-preview",
                timeout=timeout,
                max_retries=0,
            )
        return _client_cache[key]
    key = (config.OPENAI_BASE_URL, config.OPENAI_API_KEY, config.REQUEST_TIMEOUT)
    if key not in _client_cache:
        _client_cache[key] = OpenAI(
            api_key=config.OPENAI_API_KEY or "dummy",
            base_url=config.OPENAI_BASE_URL,
            timeout=timeout,
            max_retries=0,
            http_client=_make_http_client(config.OPENAI_BASE_URL, timeout),
        )
    return _client_cache[key]


def _get_judge_client() -> OpenAI:
    """Return a client configured for the LLM judge.

    Uses DYNAEVAL_JUDGE_BASE_URL / DYNAEVAL_JUDGE_API_KEY when set;
    otherwise falls back to the main evaluation client.
    """
    timeout = httpx.Timeout(
        connect=15.0,
        read=float(config.REQUEST_TIMEOUT),
        write=30.0,
        pool=15.0,
    )
    key = ("judge", config.JUDGE_BASE_URL, config.JUDGE_API_KEY, config.REQUEST_TIMEOUT)
    if key not in _client_cache:
        _client_cache[key] = OpenAI(
            api_key=config.JUDGE_API_KEY or "dummy",
            base_url=config.JUDGE_BASE_URL,
            timeout=timeout,
            max_retries=0,
            http_client=_make_http_client(config.JUDGE_BASE_URL, timeout),
        )
    return _client_cache[key]


def _get_field(value: Any, name: str, default: Any = None) -> Any:
    """Read a field from either an SDK object or a dict-like test double."""
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _delta_content_text(content: Any) -> str:
    """Normalize streamed delta.content without exposing reasoning fields."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
                continue
            text = _get_field(part, "text")
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    return str(content)


def _close_stream_safely(stream_response: Any) -> None:
    close = getattr(stream_response, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            # The response is already complete from the caller's perspective;
            # a transport-specific close failure must not trigger a full retry.
            pass


def _consume_stream(
    stream_response: Any,
    *,
    stop_after: Optional[str],
) -> tuple[str, Any, Optional[str], Dict[str, int]]:
    """Aggregate visible delta.content and optionally stop at a delimiter."""
    content = ""
    usage = None
    finish_reason: Optional[str] = None
    received_chunks = 0
    received_chars = 0

    for chunk in stream_response:
        received_chunks += 1
        chunk_usage = _get_field(chunk, "usage")
        if chunk_usage is not None:
            usage = chunk_usage

        choices = _get_field(chunk, "choices", []) or []
        if not choices:
            continue
        choice = choices[0]
        provider_finish = _get_field(choice, "finish_reason")
        if provider_finish is not None:
            finish_reason = str(provider_finish)

        delta = _get_field(choice, "delta")
        delta_text = _delta_content_text(_get_field(delta, "content"))
        if not delta_text:
            continue
        received_chars += len(delta_text)
        content += delta_text

        if stop_after is not None:
            stop_index = content.find(stop_after)
            if stop_index >= 0:
                content = content[: stop_index + len(stop_after)]
                finish_reason = "client_final_stop"
                _close_stream_safely(stream_response)
                break

    return (
        content,
        usage,
        finish_reason,
        {
            "chunks": received_chunks,
            "chars": received_chars,
            "returned_chars": len(content),
        },
    )


def _stream_options_unsupported(exc: Exception) -> bool:
    text = str(exc).lower()
    return "stream_options" in text or "include_usage" in text


def _usage_value(usage: Any, name: str, default: Any = None) -> Any:
    return _get_field(usage, name, default)


def _usage_to_dict(usage: Any) -> Dict[str, Any]:
    """Return API-reported billed usage as a JSON-serializable mapping."""
    if isinstance(usage, dict):
        return dict(usage)
    model_dump = getattr(usage, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(exclude_none=True)
        if isinstance(dumped, dict):
            return dumped

    result: Dict[str, Any] = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, name, None)
        if value is not None:
            result[name] = value
    return result


def generate(
    messages: List[Dict[str, str]],
    model: str = "gpt-4o-mini",
    temperature: float = 1.0,
    max_tokens: Optional[int] = None,
    is_json: bool = False,
    return_metadata: bool = False,
    variables: Dict[str, str] | None = None,
    max_retries: int = config.MAX_RETRIES,
    timeout: int = config.REQUEST_TIMEOUT,  # kept for backward compat, now controls httpx read timeout
    stream: bool = False,
    stop_after: Optional[str] = None,
) -> str | Dict[str, Any]:
    """
    Call an OpenAI-compatible chat-completion endpoint.

    Parameters
    ----------
    messages:        Standard OpenAI messages list.
    model:           Model identifier.
    temperature:     Sampling temperature.
    max_tokens:      Maximum completion tokens (None → model default).
    is_json:         Request JSON mode (response_format=json_object).
    return_metadata: If True, return dict with keys `message`, `total_usd`,
                     `prompt_tokens`, `completion_tokens`. Streaming responses
                     also expose `received_usage` and `billed_usage`; flat token
                     keys are omitted if the API never reports billed usage.
    variables:       [[KEY]] substitutions applied to the last user message.
    stream:          Consume a streaming chat completion. Defaults to False so
                     existing calls keep their exact request/response behavior.
    stop_after:      Stop a streaming response immediately after the first
                     complete occurrence of this string. Supplying it implies
                     stream=True. The delimiter is retained in `message`.
    """
    if stop_after is not None:
        if not isinstance(stop_after, str):
            raise TypeError("stop_after must be a string or None")
        if not stop_after:
            raise ValueError("stop_after must not be empty")
    use_stream = bool(stream or stop_after is not None)

    # Apply variable substitutions
    if variables:
        messages = _apply_variables(messages, variables)

    client = _get_client()
    kwargs: Dict[str, Any] = {}
    if is_json:
        kwargs["response_format"] = {"type": "json_object"}
    if max_tokens is not None:
        if _is_mimo_model(model):
            # MiMo's official OpenAI-compatible examples use
            # max_completion_tokens rather than max_tokens.
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens
    if _is_mimo_model(model) and config.MIMO_THINKING:
        thinking = config.MIMO_THINKING.strip().lower()
        if thinking in {"enabled", "disabled"}:
            _merge_extra_body(kwargs, {"thinking": {"type": thinking}})
    if _is_qwen3_model(model) and config.QWEN_THINKING:
        thinking = config.QWEN_THINKING.strip().lower()
        if thinking in {"enabled", "true", "1", "yes"}:
            _merge_extra_body(kwargs, {"chat_template_kwargs": {"enable_thinking": True}})
        elif thinking in {"disabled", "false", "0", "no"}:
            _merge_extra_body(kwargs, {"chat_template_kwargs": {"enable_thinking": False}})

    last_exc: Exception | None = None
    # Whether the endpoint supports response_format=json_object (auto-detected)
    _json_mode_supported = _JSON_MODE_SUPPORTED.get(config.OPENAI_BASE_URL, True)

    for attempt in range(max_retries):
        try:
            call_kwargs = dict(kwargs)
            if is_json and _json_mode_supported:
                call_kwargs["response_format"] = {"type": "json_object"}

            if use_stream:
                call_kwargs["stream"] = True
                # OpenAI sends usage on a final, choices-less chunk when this is
                # supported. A client-side stop normally happens before that
                # chunk, so absence of usage must remain "unknown", not zero.
                call_kwargs["stream_options"] = {"include_usage": True}
                try:
                    resp = client.chat.completions.create(
                        model=model,
                        messages=messages,  # type: ignore[arg-type]
                        temperature=temperature,
                        **call_kwargs,
                    )
                except Exception as stream_options_exc:
                    if not _stream_options_unsupported(stream_options_exc):
                        raise
                    # Some OpenAI-compatible servers stream correctly but reject
                    # stream_options. Retry this attempt without that optional
                    # request field; usage will still be recorded if supplied.
                    call_kwargs.pop("stream_options", None)
                    resp = client.chat.completions.create(
                        model=model,
                        messages=messages,  # type: ignore[arg-type]
                        temperature=temperature,
                        **call_kwargs,
                    )
                content, usage, finish_reason, received_usage = _consume_stream(
                    resp,
                    stop_after=stop_after,
                )
            else:
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=temperature,
                    **call_kwargs,
                )
                choice = resp.choices[0]
                content = choice.message.content or ""
                # Do not fall back to provider-specific reasoning_content here:
                # evaluation must score only the visible answer content.

                usage = resp.usage
                finish_reason = getattr(choice, "finish_reason", None)

            if is_json:
                # Parse JSON; fall back to raw string on failure
                try:
                    content = json.loads(content)
                except json.JSONDecodeError:
                    # Try to extract JSON block from markdown fence
                    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
                    if match:
                        try:
                            content = json.loads(match.group(1))
                        except json.JSONDecodeError:
                            pass

            if return_metadata:
                if use_stream:
                    billed_usage = _usage_to_dict(usage) if usage is not None else None
                    result: Dict[str, Any] = {
                        "message": content,
                        "finish_reason": finish_reason,
                        "received_usage": received_usage,
                        "billed_usage": billed_usage,
                    }
                    # Preserve the established flat usage fields when the API
                    # actually reports them. Do not invent billed token counts
                    # when an early client close prevents the final usage chunk.
                    if usage is not None:
                        prompt_tokens = _usage_value(usage, "prompt_tokens")
                        completion_tokens = _usage_value(usage, "completion_tokens")
                        if prompt_tokens is not None:
                            result["prompt_tokens"] = prompt_tokens
                        if completion_tokens is not None:
                            result["completion_tokens"] = completion_tokens
                        if prompt_tokens is not None and completion_tokens is not None:
                            result["total_usd"] = _cost(model, usage)
                    return result

                cost = _cost(model, usage)
                return {
                    "message": content,
                    "total_usd": cost,
                    "prompt_tokens": usage.prompt_tokens if usage else 0,
                    "completion_tokens": usage.completion_tokens if usage else 0,
                    "finish_reason": finish_reason,
                }
            return content

        except Exception as exc:
            exc_str = str(exc)
            # If json_object mode is not supported, disable it and retry immediately
            if is_json and _json_mode_supported and (
                "response_format" in exc_str or
                "json_object" in exc_str or
                "unsupported" in exc_str.lower() or
                "400" in exc_str
            ):
                print(f"[model] json_object mode not supported by this endpoint — disabling.")
                _JSON_MODE_SUPPORTED[config.OPENAI_BASE_URL] = False
                _json_mode_supported = False
                continue  # retry without json_object, no sleep

            last_exc = exc
            wait = min(2 ** attempt, 30)
            if attempt + 1 < max_retries:
                print(f"[model] Attempt {attempt + 1}/{max_retries} failed ({type(exc).__name__}: {exc_str[:120]}); retrying in {wait}s …")
                time.sleep(wait)
            else:
                print(
                    f"[model] Attempt {attempt + 1}/{max_retries} failed "
                    f"({type(exc).__name__}: {exc_str[:120]})"
                )

    raise RuntimeError(f"[model] All {max_retries} attempts failed") from last_exc


# Tracks per-base_url whether json_object response_format is supported.
_JSON_MODE_SUPPORTED: dict = {}


def _is_mimo_model(model: str) -> bool:
    return "mimo" in str(model).lower()


def _is_qwen3_model(model: str) -> bool:
    model_l = str(model).lower()
    return "qwen3" in model_l or "qwen-3" in model_l


def _merge_extra_body(kwargs: Dict[str, Any], extra: Dict[str, Any]) -> None:
    current = kwargs.setdefault("extra_body", {})
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(current.get(key), dict):
            current[key].update(value)
        else:
            current[key] = value


def generate_json(
    messages: List[Dict[str, str]],
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    return_metadata: bool = False,
    variables: Dict[str, str] | None = None,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any] | Dict[str, Any]:
    """Convenience wrapper that always requests JSON output."""
    result = generate(
        messages=messages,
        model=model,
        temperature=temperature,
        is_json=True,
        return_metadata=return_metadata,
        variables=variables,
        max_tokens=max_tokens,
    )
    # Ensure we always return a dict, never a raw string
    if isinstance(result, str):
        # Last-resort: try to extract JSON from the string
        try:
            parsed = json.loads(result)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass
        match = re.search(r"\{[^{}]*\}", result, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                if isinstance(parsed, dict):
                    return parsed
            except (json.JSONDecodeError, ValueError):
                pass
        print(f"[model] WARNING: could not parse JSON from response: {result[:120]!r}")
        return {}
    return result  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _apply_variables(messages: List[Dict[str, str]], variables: Dict[str, str]) -> List[Dict[str, str]]:
    messages = [dict(m) for m in messages]
    last_user = next((m for m in reversed(messages) if m["role"] == "user"), None)
    if last_user is None:
        return messages
    for key, val in variables.items():
        placeholder = f"[[{key}]]"
        if placeholder not in last_user["content"]:
            print(f"[model] Variable {key!r} not found in prompt")
        last_user["content"] = last_user["content"].replace(placeholder, str(val))
    return messages


def _cost(model: str, usage: Any) -> float:
    """Estimate USD cost from token usage."""
    if usage is None:
        return 0.0
    prompt_tokens = _usage_value(usage, "prompt_tokens", 0) or 0
    completion_tokens = _usage_value(usage, "completion_tokens", 0) or 0
    cached = 0
    prompt_details = _usage_value(usage, "prompt_tokens_details")
    if prompt_details:
        cached = _usage_value(prompt_details, "cached_tokens", 0) or 0

    non_cached = prompt_tokens - cached

    # Per-1000-token pricing (input / output)
    price_map = {
        "gpt-4o": (0.0025, 0.01),
        "gpt-4o-mini": (0.00015, 0.0006),
        "gpt-4.5-preview": (0.075, 0.150),
        "o1": (0.015, 0.06),
        "o3-mini": (0.0011, 0.0044),
        "o3": (0.01, 0.04),
    }
    inp_p, out_p = next(
        (v for k, v in price_map.items() if model.startswith(k)),
        (0.0, 0.0),
    )
    cache_discount = 0.5
    total = ((non_cached + cached * cache_discount) / 1000) * inp_p + (completion_tokens / 1000) * out_p
    return total
