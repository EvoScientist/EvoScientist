"""ErrorNormalizationMiddleware — catch provider-SDK exceptions at the
model boundary and re-raise as a normalized non-dataclass wrapper.

Some provider SDKs (openrouter.errors.* today) decorate their exception
classes with ``@dataclass``. When langgraph_api emits an SSE error
frame via ``serde.json_dumpb``, its JSON encoder's dataclass fast-path
enumerates the fields directly and skips the ``default=`` hook that
builds our envelope. The wire payload comes out as
``{"message": …, "status_code": …, "body": …, "headers": null,
"raw_response": null, "data": {…}}`` with no ``error`` / ``class`` /
``provider`` envelope and no way for the WebUI to distinguish quota /
auth / rate-limit / model-not-found.

This middleware sits at the model-call boundary. It catches
``BaseException`` from ``handler()``, and if ``request.model`` is a
recognized provider SDK client, wraps the exception in a
:class:`~EvoScientist.llm.errors.ProviderStreamError` (a plain
``Exception`` subclass, not a dataclass). The wrapper carries the SSE
envelope pre-baked on its instance attributes.

Contract: apart from the pass-through exceptions below, the wrap decision
is based on the **model**, not the exception. Exceptions raised inside a
call to a recognized provider model get wrapped — SDK exceptions, httpx errors,
langchain-wrapper failures, and even builtins like ``RuntimeError``.
At the middleware boundary we can tell which provider was in use, but
not the exception's precise origin; a uniform envelope is more useful
to the WebUI than gambling on the exception class. If the model isn't
from a recognized provider, or the request carries no ``.model``, the
exception re-raises unchanged and upstream's whitelist / catch-all
behavior takes over. LangGraph handles its own signals, deepagents'
summarization middleware handles context overflow, and its task tool turns
sync subagent refusals into notices for the parent model. Other refusals
are normalized so the WebUI can display their message.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import replace
from typing import TYPE_CHECKING
from uuid import uuid4

from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
)
from langchain_core.exceptions import ModelAuthenticationError
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.tool import tool_call
from langchain_core.utils.json import parse_partial_json

from .tool_history_repair import _is_blank_tool_call_id

if TYPE_CHECKING:
    from ..llm.errors import ProviderStreamError


class ModelOutputTruncatedError(RuntimeError):
    """The provider exhausted its output budget before producing an answer or a
    whole tool call."""


# Some servers send the reason twice, and merged chunks join the two ("lengthlength").
_TRUNCATED_FINISH_REASON = re.compile(
    "(length|max_tokens|max_output_tokens|max_completion_tokens"
    "|model_context_window_exceeded|incomplete)+"
)
# Some servers leave a half call out; then this answers the whole one before it.
_CUT_OFF_RESULT = (
    "Not run: your reply reached the output limit, which may have cut this call "
    "short. Make it again in a shorter reply: fewer calls at once, and long "
    "content in parts."
)


def _has_answer_content(content: object) -> bool:
    """Return whether message content contains something beyond reasoning."""
    if isinstance(content, str):
        return bool(content.strip())
    if not isinstance(content, list):
        return content is not None

    reasoning_types = {
        "thinking",
        "redacted_thinking",
        "reasoning",
        "reasoning_content",
    }
    text_types = {"text", "output_text"}
    for block in content:
        if isinstance(block, str):
            if block.strip():
                return True
            continue
        if not isinstance(block, dict):
            return True
        block_type = str(block.get("type", "")).lower()
        if block_type in reasoning_types:
            continue
        if block_type in text_types:
            text = block.get("text")
            if isinstance(text, str):
                if text.strip():
                    return True
            elif text:
                return True
            continue
        # Any non-reasoning block is meaningful output (text, image, refusal,
        # server tool result, etc.), even when its provider-specific payload
        # does not use a ``text`` key.
        return True
    return False


def _error_finished_message(response: ModelResponse):
    """Return the last AI message when the provider ended it with ``finish_reason == "error"``."""
    messages = getattr(response, "result", None) or []
    message = next(
        (item for item in reversed(messages) if isinstance(item, AIMessage)), None
    )
    if message is None:
        return None
    metadata = message.response_metadata or {}
    reason = str(metadata.get("finish_reason", "")).strip().lower()
    return message if reason == "error" else None


def _ends_in_half_call(message: AIMessage) -> bool:
    """Whether the last unparsed call of *message* is JSON that never closes."""
    if not message.invalid_tool_calls:
        return False
    args = (message.invalid_tool_calls[-1]["args"] or "").strip()
    try:
        json.JSONDecoder(strict=False).raw_decode(args)
    except ValueError:
        with suppress(ValueError):
            return isinstance(parse_partial_json(args), dict)
    return False


def _truncated_message(response: ModelResponse):
    """Return the AI message that ends *response*, if the provider cut it off."""
    messages = getattr(response, "result", None) or [None]
    message = messages[-1]
    # With a fallback chain this runs twice: by then the call's answer is last.
    if not isinstance(message, AIMessage):
        return None

    # Some servers call a reply finished that ends inside a tool call.
    if _ends_in_half_call(message):
        return message
    metadata = message.response_metadata or {}
    # OpenRouter does so for most models; the native reason then names the limit.
    reasons = {
        str(metadata.get(key, "")).strip().lower()
        for key in (
            "finish_reason",
            "native_finish_reason",
            "stop_reason",
            "done_reason",
            "status",
        )
    }
    incomplete_details = metadata.get("incomplete_details")
    if isinstance(incomplete_details, dict):
        reasons.add(str(incomplete_details.get("reason", "")).strip().lower())
    return message if any(map(_TRUNCATED_FINISH_REASON.fullmatch, reasons)) else None


def _answer_cut_off_call(
    request: ModelRequest, response: ModelResponse, message: AIMessage
) -> ModelResponse:
    """Answer the last tool call of the truncated *message* instead of running it
    on half its arguments. The complete calls before it still run."""
    whole, unparsed = message.tool_calls, message.invalid_tool_calls
    if _ends_in_half_call(message) or not whole:
        *unparsed, last = unparsed
        # Among the calls again: a reply without any ends the turn.
        cut_off = tool_call(name=last["name"], args={}, id=last["id"])
    else:
        # Merged chunks complete a half call, which then looks whole.
        *whole, cut_off = whole
    if _is_blank_tool_call_id(cut_off["id"]):
        # One result answers every call with the same id.
        cut_off = {**cut_off, "id": str(uuid4())}

    # Each try costs a whole output budget, and nothing else ends the loop. The
    # request's own messages may be summarized or hold results added for it.
    messages = request.state["messages"]
    earlier = [m.content for m in messages if not isinstance(m, AIMessage)]
    if not whole and earlier[-2:] == [_CUT_OFF_RESULT] * 2:
        raise ModelOutputTruncatedError(
            "The model reached its output limit inside a tool call three times in a "
            "row, so the call never ran. Ask for smaller steps, lower "
            "reasoning_effort, or increase the provider output-token limit."
        )

    reply = message.model_copy(
        update={"tool_calls": [*whole, cut_off], "invalid_tool_calls": unparsed}
    )
    answer = ToolMessage(
        _CUT_OFF_RESULT,
        name=cut_off["name"],
        tool_call_id=cut_off["id"],
        status="error",
    )
    return replace(response, result=[*response.result[:-1], reply, answer])


def _check_truncated_output(
    request: ModelRequest, response: ModelResponse
) -> ModelResponse:
    """Raise a visible error instead of silently accepting an empty answer, and
    answer a tool call that was cut off instead of running it."""
    from ..llm.errors import ModelErrorFinishError

    # Checked first and regardless of content or tool calls: the error finish
    # is a failure even when the provider sent half an answer with it.
    errored = _error_finished_message(response)
    if errored is not None:
        raise ModelErrorFinishError(errored)
    message = _truncated_message(response)
    if message is None:
        return response
    if message.tool_calls or message.invalid_tool_calls:
        return _answer_cut_off_call(request, response, message)
    if _has_answer_content(message.content):
        return response
    metadata = message.response_metadata or {}
    reason = (
        metadata.get("finish_reason")
        or metadata.get("stop_reason")
        or metadata.get("status")
        or "output limit"
    )
    raise ModelOutputTruncatedError(
        "The model exhausted its output budget during reasoning and returned "
        f"no answer (finish reason: {reason}). Lower reasoning_effort, disable "
        "reasoning with none when supported, or increase the provider "
        "output-token limit."
    )


def _check_refusal_output(response: ModelResponse) -> ModelResponse:
    """Catch response-level refusals missing from v3's assembled content blocks."""
    from langchain_core.exceptions import ModelRefusalError

    for message in getattr(response, "result", None) or []:
        if not isinstance(message, AIMessage):
            continue
        if message.response_metadata.get("stop_reason") != "refusal":
            continue
        # v3 marks the assembled list as v1, bypassing the Anthropic
        # translator that normally derives this block from stop_details.
        # (langchain-ai/langchain#42026)
        details = message.response_metadata.get("stop_details")
        if not isinstance(details, dict):
            details = {}
        refusal = {"type": "refusal", "refusal": details.get("explanation") or ""}
        if category := details.get("category"):
            refusal["extras"] = {"category": category}
        content = [*message.content_blocks, refusal]
        message = message.model_copy(update={"content": content})
        raise ModelRefusalError.from_refusal(refusal, raw_message=message)
    return response


class ModelRefusalDetectionMiddleware(AgentMiddleware):
    """Raise ModelRefusalError for refusals recorded only in response metadata.

    List it after ModelCallBoundaryMiddleware: each fallback attempt is checked,
    and a refused attempt's streamed output is dropped like a failed one's.
    """

    name = "model_refusal_detection"

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return _check_refusal_output(handler(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return _check_refusal_output(await handler(request))


def _should_pass_through(exc: BaseException) -> bool:
    """True if *exc* is a LangGraph-level signal that must propagate
    untouched — either a control-flow signal or a structural error
    that isn't a provider failure.

    Covers everything in ``langgraph.errors.*``:

    - **Control flow** (breaking these would corrupt the interrupt /
      resume protocol): ``GraphBubbleUp`` and its subclasses
      ``GraphInterrupt``, ``NodeInterrupt``, ``ParentCommand``,
      ``GraphDrained``.
    - **Structural** (wrapping would mis-attribute a graph-level
      issue as a provider failure): ``InvalidUpdateError``,
      ``EmptyInputError``, ``EmptyChannelError``, ``TaskNotFound``,
      ``GraphRecursionError``, ``NodeCancelledError``,
      ``NodeTimeoutError``.

    Symmetric with upstream ``langgraph_api.serde.default``'s
    whitelist, which also exposes these classes' ``str(exc)`` untouched
    rather than swallowing them behind a provider envelope.

    ``KeyboardInterrupt``, ``SystemExit``, and ``asyncio.CancelledError``
    are handled implicitly by catching ``Exception`` — they inherit
    from ``BaseException``.
    """
    return (type(exc).__module__ or "").startswith("langgraph.errors")


# Module prefixes for provider SDK exceptions. Consumed by
# ``_is_provider_error`` to decide whether an exception raised inside
# a model call should surface as a provider incident or gracefully
# degrade (used by ``_ConditionalToolSelectorMiddleware``).
#
# Related sibling: ``_HOST_TO_PROVIDER`` in ``llm/errors.py`` — the
# host-side allow-list. Adding a whole new provider SDK means updating
# both; adding a new routed provider (new base_url through an existing
# SDK) only touches ``_HOST_TO_PROVIDER``.
_PROVIDER_EXC_MODULE_PREFIXES: tuple[str, ...] = (
    "openai",
    "anthropic",
    "google.genai",
    "google.api_core",
    "openrouter",
    "langchain_openai",
    "langchain_deepseek",
    "langchain_anthropic",
    "langchain_google_genai",
    "langchain_openrouter",
    "httpx",
)


def _is_provider_error(exc: BaseException) -> bool:
    """True if *exc* looks like it originated inside a provider SDK
    (openai, anthropic, google.genai, openrouter, httpx, or their
    langchain wrappers), as opposed to a shape / config error (structured
    output not supported, malformed schema, missing tool, …).

    Used by callers that need to decide whether an exception from the
    model call is worth surfacing to the user (provider errors) or
    can be silently degraded around (shape errors). Cheap alternative
    to inspecting ``status_code`` / ``request`` because some provider
    errors — connection errors, timeouts — don't carry those attributes.
    """
    module = type(exc).__module__ or ""
    return any(module.startswith(p) for p in _PROVIDER_EXC_MODULE_PREFIXES)


def _normalize(
    request: ModelRequest | None,
    exc: BaseException,
    *,
    pass_through_refusals: bool = False,
) -> ProviderStreamError | None:
    """Return a :class:`ProviderStreamError` wrapping *exc* if the model
    on *request* comes from a recognized provider SDK, or ``None`` if
    the caller should re-raise *exc* unchanged.

    Provider is read from ``request.model`` — the definitive config
    the exception was raised under, not inferred from the exception
    class / URL. Status / code / redaction still come from the raised
    exception because those fields are populated by the SDK at raise
    time.

    Returns ``None`` (caller re-raises unchanged) for:

    - Already-normalized wrappers (would double-attribute).
    - LangGraph control-flow / structural errors — see
      ``_should_pass_through``. This gate lives here so every caller
      of ``_normalize`` (not just the wrap sites of this middleware)
      gets the protection automatically. Notably
      ``ModelFallbackMiddleware`` also calls ``_normalize`` at the
      raise point of its fallback chain.
    - ``ContextOverflowError`` — a cross-layer control signal that
      deepagents' ``SummarizationMiddleware`` catches by type from
      **outside** the user middleware stack to compress history and
      retry. Wrapping it here would change the type and break that
      self-healing fallback.
    - ``ModelResolutionError`` and ``UnknownModelError`` — raised before a
      per-run model override is built, so ``request.model`` is still the
      compile-time model and wrapping would attribute the error to the wrong
      provider.
    - ``ModelRefusalError`` when ``pass_through_refusals`` is set — sync
      subagents preserve its type for deepagents' task tool, which reports
      the refusal to the parent model.
    - Models we don't recognize as a provider SDK.
    """
    from langchain_core.exceptions import ContextOverflowError, ModelRefusalError

    from ..llm.errors import (
        ProviderStreamError,
        _extract_error_type,
        _extract_provider_code,
        _extract_status_code,
        _provider_from_model,
        _redact_api_keys,
    )
    from ..llm.registry import UnknownModelError
    from .configurable_model import ModelResolutionError

    # Already normalized (e.g. by ModelFallbackMiddleware wrapping against
    # the actual failing model rather than the original request's model).
    # Pass through — re-wrapping would double-attribute.
    if isinstance(exc, ProviderStreamError):
        return None

    # LangGraph control-flow / structural signals must propagate
    # untouched, regardless of which caller invoked us.
    if _should_pass_through(exc):
        return None

    # SummarizationMiddleware sits outside our stack and catches this
    # by exact type to trigger reactive history compression + retry.
    if isinstance(exc, ContextOverflowError):
        return None
    # Raised before a per-run model override is built: request.model is still
    # the compile-time model, so wrapping would tag the wrong provider.
    if isinstance(exc, ModelResolutionError | UnknownModelError):
        return None
    if pass_through_refusals and isinstance(exc, ModelRefusalError):
        return None

    provider = _provider_from_model(getattr(request, "model", None))
    if provider is None:
        return None
    cls = type(exc)
    mod = cls.__module__ or ""
    class_qualname = f"{mod}.{cls.__qualname__}" if mod else cls.__qualname__

    request_id_attr = getattr(exc, "request_id", None)
    request_id = (
        request_id_attr
        if isinstance(request_id_attr, str) and request_id_attr
        else None
    )

    return ProviderStreamError(
        provider=provider,
        class_qualname=class_qualname,
        message=_redact_api_keys(str(exc)),
        status_code=_extract_status_code(exc),
        code=_extract_provider_code(exc),
        err_type=_extract_error_type(exc),
        request_id=request_id,
    )


class MissingApiKeyError(ModelAuthenticationError, ValueError):
    """The chat model has no API key, so the request cannot authenticate."""


class ErrorNormalizationMiddleware(AgentMiddleware):
    """Wrap the model call in try/except and normalize provider SDK
    exceptions into a non-dataclass envelope wrapper.

    Place this middleware right inside the retry layer, ahead of everything
    else in the list, so it catches exceptions raised by inner middlewares
    as well as the model handler itself.

    Sync subagents set ``pass_through_refusals`` so deepagents' task tool
    can return a refusal notice to the parent model.
    """

    name = "error_normalization"

    def __init__(self, *, pass_through_refusals: bool = False) -> None:
        super().__init__()
        self._pass_through_refusals = pass_through_refusals

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        try:
            return _check_truncated_output(request, handler(request))
        except Exception as exc:
            normalized = _normalize(
                request, exc, pass_through_refusals=self._pass_through_refusals
            )
            if normalized is None:
                raise
            raise normalized from exc

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        try:
            return _check_truncated_output(request, await handler(request))
        except Exception as exc:
            normalized = _normalize(
                request, exc, pass_through_refusals=self._pass_through_refusals
            )
            if normalized is None:
                raise
            raise normalized from exc
