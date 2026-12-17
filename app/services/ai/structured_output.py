"""Provider-agnostic, robust structured output generation for LLM calls.

Parsing engine relocated verbatim from app/services/parser/llm_json_parser.py.
Extended with a tool-calling based generation orchestrator that works
consistently across providers and models, per the design locked in the
"Structured Output Reliability" brainstorming session (backend-sre).
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

from openai.lib._pydantic import to_strict_json_schema
from pydantic import BaseModel, ValidationError

try:
    from json_repair import repair_json
except ImportError:  # pragma: no cover - optional dependency
    repair_json = None


T = TypeVar("T")
LOGGER = logging.getLogger(__name__)


# ============================================================================
# SECTION 1 - Parsing engine (relocated verbatim, logic unchanged)
# ============================================================================

@dataclass(frozen=True)
class JSONParseConfig:
    expected_type: Literal["object", "array", "any"] = "object"
    allow_repair: bool = True
    ensure_ascii: bool = False
    max_excerpt: int = 500
    context: str = ""


@dataclass
class ParseResult(Generic[T]):
    data: T | dict | list | None = None
    success: bool = False
    stage_used: int = -1
    stage_path: list[str] = field(default_factory=list)
    repair_log: list[dict] = field(default_factory=list)
    was_truncated: bool = False
    cleaned_text: str = ""
    raw_excerpt: str = ""
    errors: list[str] = field(default_factory=list)
    should_retry: bool = False


def _strip_thinking_blocks(text: str) -> str:
    return re.sub(
        r"<(?:thinking|think|reasoning)>.*?</(?:thinking|think|reasoning)>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )


def _normalize_unicode(text: str) -> str:
    text = text.replace("﻿", "")
    text = re.sub(r"[​-‍]", "", text)
    # Do not convert typographic quotation marks.  They are valid content
    # inside JSON strings and occur frequently in verbatim evidence snippets.
    # Converting them globally to ASCII quotes can turn valid evidence such as
    # ``... mengatakan bahwa “ada beberapa faktor...”`` into invalid JSON by
    # introducing an unescaped structural ``"`` inside the string.
    return unicodedata.normalize("NFC", text)


def _scan_balance(text: str) -> tuple[int, int, bool]:
    stack: list[str] = []
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if not stack or (char == "}" and stack[-1] != "{") or (char == "]" and stack[-1] != "["):
                return 0, 0, False
            stack.pop()
    return stack.count("{"), stack.count("["), bool(stack)


def _detect_truncation_by_imbalance(text: str) -> bool:
    _, _, imbalanced = _scan_balance(text)
    return imbalanced


def _stage_exact(text: str) -> tuple[Any | None, str | None]:
    try:
        return json.loads(text), None
    except (TypeError, json.JSONDecodeError) as exc:
        return None, str(exc)


def _stage_fence_extract(text: str) -> str | None:
    blocks = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    for block in blocks:
        if "{" in block or "[" in block:
            return block.strip()
    return None


def _stage_balanced_scan(text: str, expected_type: str) -> str | None:
    openers = ["{"] if expected_type == "object" else ["["] if expected_type == "array" else ["{", "["]
    for start, opener in enumerate(text):
        if opener not in openers:
            continue
        stack: list[str] = []
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char in "{[":
                stack.append(char)
            elif char in "}]":
                if not stack or (char == "}" and stack[-1] != "{") or (char == "]" and stack[-1] != "["):
                    break
                stack.pop()
                if not stack:
                    return text[start : index + 1]
    return None


def _local_json_repair_candidate(text: str) -> str:
    """Apply only conservative repairs that preserve JSON string content.

    This fallback is used when the optional ``json_repair`` package is absent.
    It does not invent missing brackets or commas. It only escapes a quote that
    occurs inside a JSON string and removes trailing commas before a closing
    object or array delimiter.
    """
    repaired: list[str] = []
    in_string = False
    escaped = False
    for index, char in enumerate(str(text or "")):
        if not in_string:
            repaired.append(char)
            if char == '"':
                in_string = True
            continue

        if escaped:
            repaired.append(char)
            escaped = False
            continue
        if char == "\\":
            repaired.append(char)
            escaped = True
            continue
        if char != '"':
            repaired.append(char)
            continue

        next_non_space = ""
        for next_char in str(text or "")[index + 1 :]:
            if not next_char.isspace():
                next_non_space = next_char
                break
        if next_non_space in {"", ",", ":", "}", "]"}:
            repaired.append(char)
            in_string = False
        else:
            repaired.extend(("\\", '"'))

    candidate = "".join(repaired)
    return re.sub(r",\s*([}\]])", r"\1", candidate)


def _stage_repair(candidate: str, config: JSONParseConfig) -> tuple[Any | None, list[dict], str | None]:
    if repair_json is None:
        local_candidate = _local_json_repair_candidate(candidate)
        if local_candidate != candidate:
            repaired_data, repair_error = _stage_exact(local_candidate)
            if repair_error is None:
                return repaired_data, [{"strategy": "local_conservative_json_repair"}], None
        return None, [], "json_repair is not installed; local conservative repair did not recover JSON"
    try:
        repaired = repair_json(
            candidate,
            ensure_ascii=config.ensure_ascii,
            return_objects=True,
            logging=True,
        )
        if isinstance(repaired, tuple):
            data, logs = repaired
            return data, list(logs or []), None
        return repaired, [], None
    except Exception as exc:  # json_repair has provider-specific failure modes
        return None, [], str(exc)


def _coerce_for_schema(data: Any, expected_type: str) -> Any:
    if expected_type == "object" and isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        return data[0]
    if expected_type == "array" and isinstance(data, dict):
        return [data]
    return data


def _expected_type_error(data: Any, expected_type: str) -> str | None:
    if expected_type == "object" and not isinstance(data, dict):
        return f"expected object, got {type(data).__name__}"
    if expected_type == "array" and not isinstance(data, list):
        return f"expected array, got {type(data).__name__}"
    return None


def _schema_validate(data: Any, schema: type[BaseModel]) -> tuple[Any | None, str | None]:
    try:
        return schema.model_validate(data), None
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors())
        return None, details


def parse_llm_json_object(
    raw_text: str | None,
    *,
    schema: type[BaseModel] | None = None,
    config: JSONParseConfig | None = None,
) -> ParseResult[Any]:
    config = config or JSONParseConfig()
    raw = raw_text or ""
    result = ParseResult(raw_excerpt=raw[: config.max_excerpt])
    if not raw.strip():
        result.errors.append(f"{config.context}: empty response" if config.context else "empty response")
        result.should_retry = True
        return result

    cleaned = _normalize_unicode(_strip_thinking_blocks(raw)).strip()
    result.cleaned_text = cleaned
    result.was_truncated = _detect_truncation_by_imbalance(cleaned)
    candidates: list[tuple[int, str, Any]] = []

    result.stage_path.append("stage_0_preflight")
    exact, error = _stage_exact(cleaned)
    if error is None:
        candidates.append((1, cleaned, exact))
        result.stage_path.append("stage_1_exact")
    else:
        result.errors.append(f"stage_1_exact: {error}")

    if not candidates:
        fenced = _stage_fence_extract(cleaned)
        if fenced:
            fenced_data, fence_error = _stage_exact(fenced)
            result.stage_path.append("stage_2_fence")
            if fence_error is None:
                candidates.append((2, fenced, fenced_data))
            else:
                result.errors.append(f"stage_2_fence: {fence_error}")

    if not candidates:
        scanned = _stage_balanced_scan(cleaned, config.expected_type)
        result.stage_path.append("stage_3_balanced_scan")
        if scanned:
            scanned_data, scan_error = _stage_exact(scanned)
            if scan_error is None:
                candidates.append((3, scanned, scanned_data))
            else:
                result.errors.append(f"stage_3_balanced_scan: {scan_error}")

    if not candidates and config.allow_repair:
        candidate = _stage_balanced_scan(cleaned, config.expected_type) or cleaned
        repaired, repair_log, repair_error = _stage_repair(candidate, config)
        result.stage_path.append("stage_4_repair")
        result.repair_log = repair_log
        if repair_error is None and repaired not in (None, ""):
            candidates.append((4, candidate, repaired))
        elif repair_error:
            result.errors.append(f"stage_4_repair: {repair_error}")

    if not candidates:
        result.stage_used = -1
        result.should_retry = True
        return result

    stage, candidate, data = candidates[0]
    data = _coerce_for_schema(data, config.expected_type)
    type_error = _expected_type_error(data, config.expected_type)
    if type_error:
        result.errors.append(f"stage_5_schema: {type_error}")
        result.stage_used = stage
        result.should_retry = True
        return result

    result.stage_path.append("stage_5_schema")
    if schema is not None:
        validated, validation_error = _schema_validate(data, schema)
        if validation_error:
            result.errors.append(f"stage_5_schema: {validation_error}")
            result.stage_used = stage
            result.should_retry = True
            return result
        data = validated

    result.data = data
    result.success = True
    result.stage_used = stage
    result.cleaned_text = candidate
    return result


def parse_llm_json(raw_text: str | None, *, schema: type[BaseModel] | None = None, **config_kwargs: Any) -> ParseResult[Any]:
    return parse_llm_json_object(raw_text, schema=schema, config=JSONParseConfig(**config_kwargs))


def build_correction_feedback(result: ParseResult[Any]) -> str:
    if result.success:
        return ""
    errors = "; ".join(result.errors) or "unknown validation error"
    excerpt = result.raw_excerpt[:300]
    return (
        "Previous attempt failed validation.\n"
        f"Errors: {errors}\n"
        f"Problematic output excerpt: {excerpt}\n"
        "Return ONLY one valid JSON object that matches the required schema exactly.\n"
        "Do not wrap it in markdown fences. Do not add any prose before or after."
    )


# ============================================================================
# SECTION 2 - Shared error type
# (relocated here from llm_extractor.py, which now imports it from this
# module instead of defining its own copy - single source of truth)
# ============================================================================

class StructuredLLMJSONParseError(ValueError):
    """Structured parse error for wrapped LLM JSON responses."""

    def __init__(
        self,
        error_type: str,
        message: str,
        *,
        raw_excerpt: str = "",
        cleaned_excerpt: str = "",
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.raw_excerpt = raw_excerpt
        self.cleaned_excerpt = cleaned_excerpt


# ============================================================================
# SECTION 3 - Tool-calling based structured generation (NEW)
# ============================================================================

@dataclass
class StructuredCallResult(Generic[T]):
    """Wrap validated output with accumulated usage and the successful model name."""

    data: T
    token_in: int
    token_out: int
    attempts: int
    model_llm: str | None = None


def _response_model_name(response: Any) -> str | None:
    """Return the provider-reported model name when the response includes it."""
    model_name = getattr(response, "model", None)
    if model_name is None and isinstance(response, dict):
        model_name = response.get("model")
    value = str(model_name or "").strip()
    return value or None


def _tool_definition(*, tool_name: str, tool_description: str, schema: type[BaseModel]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": tool_description,
            "parameters": to_strict_json_schema(schema),
            "strict": True,
        },
    }


def _forced_tool_choice(tool_name: str) -> dict[str, Any]:
    return {"type": "function", "function": {"name": tool_name}}


def _extract_tool_call_arguments(response: Any, *, tool_name: str) -> str:
    """Extract the raw JSON arguments string from a forced tool-call response.

    Deliberately separate from extract_response_text() in ai_gateway.py: that
    function is a general-purpose "read any sensible text" utility used by
    many unrelated callers, and mixing tool-call awareness into it would risk
    those callers and blur two genuinely different failure modes together.
    Here we know exactly what shape to expect (tool_choice was forced), so
    "the model did not call the tool at all" and "the tool arguments do not
    parse/validate" must stay distinguishable in logs and errors.
    """
    message = response.choices[0].message
    tool_calls = getattr(message, "tool_calls", None) or []
    if not tool_calls:
        raise StructuredLLMJSONParseError(
            "model_ignored_tool_choice",
            f"Model did not call the required tool '{tool_name}' despite forced tool_choice.",
        )
    return tool_calls[0].function.arguments


def _tool_call_message(response: Any) -> dict[str, Any]:
    """Reconstruct the assistant tool_call message for conversation continuity
    when a correction round is needed."""
    message = response.choices[0].message
    tool_call = message.tool_calls[0]
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                },
            }
        ],
    }


def _tool_result_message(*, tool_call_id: str, feedback: str) -> dict[str, Any]:
    """Synthetic 'tool' role response reporting the validation failure back to
    the model, following the standard tool-call conversation protocol - a
    tool call must always be followed by a role="tool" message before the
    conversation continues. A bare user message here risks providers treating
    the message history as incomplete or invalid."""
    return {"role": "tool", "tool_call_id": tool_call_id, "content": feedback}


def _extract_usage(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    token_in = int(getattr(usage, "prompt_tokens", 0) or 0)
    token_out = int(getattr(usage, "completion_tokens", 0) or 0)
    return token_in, token_out


def _structured_response_debug_fields(response: Any) -> tuple[str, str, str]:
    """Return model, finish reason, and tool-call id without assuming SDK type."""
    model = str(getattr(response, "model", "") or "")
    choices = getattr(response, "choices", None) or []
    choice = choices[0] if choices else None
    finish_reason = ""
    if choice is not None:
        finish_reason = str(getattr(choice, "finish_reason", "") or "")
    tool_call_id = ""
    message = getattr(choice, "message", None) if choice is not None else None
    tool_calls = getattr(message, "tool_calls", None) or []
    if tool_calls:
        tool_call_id = str(getattr(tool_calls[0], "id", "") or "")
    return model, finish_reason, tool_call_id


def _log_structured_attempt(
    *,
    response: Any,
    call_kwargs: dict[str, Any],
    task_name: str,
    tool_name: str,
    attempt: int,
    token_in: int,
    token_out: int,
    raw_arguments: str = "",
    parse_result: ParseResult[Any] | None = None,
    extraction_error: Exception | None = None,
) -> None:
    """Log enough response metadata to diagnose structured-output failures.

    The tail is intentionally logged only for failed parses. It exposes the
    malformed boundary without logging the full prompt or full source bundle.
    """
    model, finish_reason, tool_call_id = _structured_response_debug_fields(response)
    fields = {
        "task": task_name,
        "tool": tool_name,
        "attempt": attempt,
        "model": model,
        "finish_reason": finish_reason,
        "max_tokens": call_kwargs.get("max_tokens")
        or call_kwargs.get("max_completion_tokens"),
        "prompt_tokens": token_in,
        "completion_tokens": token_out,
        "raw_chars": len(raw_arguments),
        "tool_call_id": tool_call_id,
    }
    if extraction_error is not None:
        LOGGER.warning("structured_output.extract_failed %s error=%r", fields, extraction_error)
        return
    if parse_result is not None and not parse_result.success:
        fields["stage_path"] = parse_result.stage_path
        fields["errors"] = parse_result.errors
        fields["raw_tail"] = repr(raw_arguments[-1000:])
        # JSONDecodeError reports the exact zero-based character position, but
        # the tail alone is often too far away to identify the malformed quote
        # or delimiter.  Include a small bounded window around that position.
        for parse_error in parse_result.errors:
            match = re.search(r"char (\d+)", parse_error)
            if match is None:
                continue
            error_char = int(match.group(1))
            window_start = max(0, error_char - 180)
            window_end = min(len(raw_arguments), error_char + 180)
            fields["error_char"] = error_char
            fields["raw_error_window"] = repr(raw_arguments[window_start:window_end])
            break
        LOGGER.warning("structured_output.parse_failed %s", fields)
        return
    LOGGER.info("structured_output.parse_succeeded %s", fields)


def generate_structured_response(
    client: Any,
    *,
    messages: list[dict[str, Any]],
    task_name: str,
    schema: type[BaseModel],
    tool_name: str,
    tool_description: str,
    max_attempts: int = 3,
    **extra_kwargs: Any,
) -> StructuredCallResult[BaseModel]:
    """Sync entry point. For callers using the client-adapter convention
    (client.chat.completions.create(task_name=..., ...)), e.g. ingestion.py.

    Always uses forced tool-calling as the generation mechanism (proven most
    reliable across the diverse models/providers this system may face -
    production OpenAI GPT-5 family, development tukeria random Claude/Kimi).
    Retries up to max_attempts times, injecting corrective feedback via the
    standard tool-call conversation protocol (assistant.tool_calls + a
    role="tool" error message + a new user turn) on each failed attempt.
    token_in/token_out in the returned StructuredCallResult are accumulated
    across every attempt, since each attempt is a real, billable LLM call.
    extra_kwargs (e.g. timeout, max_tokens, model) are forwarded verbatim to
    client.chat.completions.create() on every attempt, overriding the
    defaults below when provided by the caller.
    Raises StructuredLLMJSONParseError if every attempt fails - callers decide
    how to treat that failure (e.g. status="failed").
    """
    tool = _tool_definition(tool_name=tool_name, tool_description=tool_description, schema=schema)
    tool_choice = _forced_tool_choice(tool_name)
    current_messages = list(messages)
    last_error: StructuredLLMJSONParseError | None = None
    total_token_in = 0
    total_token_out = 0

    for attempt in range(max_attempts):
        call_kwargs: dict[str, Any] = {
            "messages": current_messages,
            "tools": [tool],
            "tool_choice": tool_choice,
            "task_name": task_name,
            "temperature": 0.0 if attempt == 0 else 0.2,
            "timeout": 60.0,
        }
        call_kwargs.update(extra_kwargs)
        response = client.chat.completions.create(**call_kwargs)
        token_in, token_out = _extract_usage(response)
        total_token_in += token_in
        total_token_out += token_out

        try:
            raw_arguments = _extract_tool_call_arguments(response, tool_name=tool_name)
        except StructuredLLMJSONParseError as exc:
            _log_structured_attempt(
                response=response,
                call_kwargs=call_kwargs,
                task_name=task_name,
                tool_name=tool_name,
                attempt=attempt + 1,
                token_in=token_in,
                token_out=token_out,
                extraction_error=exc,
            )
            last_error = exc
            continue

        parse_result = parse_llm_json_object(
            raw_arguments,
            schema=schema,
            config=JSONParseConfig(expected_type="object", context=task_name),
        )
        _log_structured_attempt(
            response=response,
            call_kwargs=call_kwargs,
            task_name=task_name,
            tool_name=tool_name,
            attempt=attempt + 1,
            token_in=token_in,
            token_out=token_out,
            raw_arguments=raw_arguments,
            parse_result=parse_result,
        )
        if parse_result.success:
            return StructuredCallResult(
                data=parse_result.data,
                token_in=total_token_in,
                token_out=total_token_out,
                attempts=attempt + 1,
                model_llm=_response_model_name(response),
            )

        feedback = build_correction_feedback(parse_result)
        last_error = StructuredLLMJSONParseError(
            "schema_validation_failed",
            feedback,
            raw_excerpt=parse_result.raw_excerpt,
            cleaned_excerpt=parse_result.cleaned_text[:200],
        )
        tool_call_message = _tool_call_message(response)
        tool_call_id = tool_call_message["tool_calls"][0]["id"]
        current_messages = [
            *current_messages,
            tool_call_message,
            _tool_result_message(tool_call_id=tool_call_id, feedback=feedback),
            {"role": "user", "content": "Please call the tool again with corrected arguments."},
        ]

    raise last_error or StructuredLLMJSONParseError(
        "exhausted_attempts", f"All {max_attempts} attempts failed for task '{task_name}'."
    )


async def agenerate_structured_response(
    gateway: Any,
    *,
    messages: list[dict[str, Any]],
    task_name: str,
    schema: type[BaseModel],
    tool_name: str,
    tool_description: str,
    max_attempts: int = 3,
    **extra_kwargs: Any,
) -> StructuredCallResult[BaseModel]:
    """Async entry point. For callers using AIGateway.agenerate_llm_response()
    directly (e.g. comparative_service.py), mirroring generate_structured_response()
    exactly - same logic, only the call site is awaited instead of sync. This
    mirrors the existing sync/async duality already established in
    ai_gateway.py (generate_task_llm_response / agenerate_llm_response), and
    the same pattern used by the official OpenAI SDK (OpenAI / AsyncOpenAI).
    extra_kwargs (e.g. timeout, max_tokens, model) are forwarded verbatim to
    gateway.agenerate_llm_response() on every attempt, overriding the
    defaults below when provided by the caller.
    """
    tool = _tool_definition(tool_name=tool_name, tool_description=tool_description, schema=schema)
    tool_choice = _forced_tool_choice(tool_name)
    current_messages = list(messages)
    last_error: StructuredLLMJSONParseError | None = None
    total_token_in = 0
    total_token_out = 0

    for attempt in range(max_attempts):
        call_kwargs: dict[str, Any] = {
            "messages": current_messages,
            "task_name": task_name,
            "tools": [tool],
            "tool_choice": tool_choice,
            "temperature": 0.0 if attempt == 0 else 0.2,
            "timeout": 60.0,
        }
        call_kwargs.update(extra_kwargs)
        response = await gateway.agenerate_llm_response(**call_kwargs)
        token_in, token_out = _extract_usage(response)
        total_token_in += token_in
        total_token_out += token_out

        try:
            raw_arguments = _extract_tool_call_arguments(response, tool_name=tool_name)
        except StructuredLLMJSONParseError as exc:
            _log_structured_attempt(
                response=response,
                call_kwargs=call_kwargs,
                task_name=task_name,
                tool_name=tool_name,
                attempt=attempt + 1,
                token_in=token_in,
                token_out=token_out,
                extraction_error=exc,
            )
            last_error = exc
            continue

        parse_result = parse_llm_json_object(
            raw_arguments,
            schema=schema,
            config=JSONParseConfig(expected_type="object", context=task_name),
        )
        _log_structured_attempt(
            response=response,
            call_kwargs=call_kwargs,
            task_name=task_name,
            tool_name=tool_name,
            attempt=attempt + 1,
            token_in=token_in,
            token_out=token_out,
            raw_arguments=raw_arguments,
            parse_result=parse_result,
        )
        if parse_result.success:
            return StructuredCallResult(
                data=parse_result.data,
                token_in=total_token_in,
                token_out=total_token_out,
                attempts=attempt + 1,
                model_llm=_response_model_name(response),
            )

        feedback = build_correction_feedback(parse_result)
        last_error = StructuredLLMJSONParseError(
            "schema_validation_failed",
            feedback,
            raw_excerpt=parse_result.raw_excerpt,
            cleaned_excerpt=parse_result.cleaned_text[:200],
        )
        tool_call_message = _tool_call_message(response)
        tool_call_id = tool_call_message["tool_calls"][0]["id"]
        current_messages = [
            *current_messages,
            tool_call_message,
            _tool_result_message(tool_call_id=tool_call_id, feedback=feedback),
            {"role": "user", "content": "Please call the tool again with corrected arguments."},
        ]

    raise last_error or StructuredLLMJSONParseError(
        "exhausted_attempts", f"All {max_attempts} attempts failed for task '{task_name}'."
    )
