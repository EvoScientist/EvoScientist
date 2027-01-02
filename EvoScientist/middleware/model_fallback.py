"""Middleware that implements model fallback on LLM call failures.

Uses LangChain's AgentMiddleware to intercept model calls.  When the primary
model raises an exception, the middleware walks the configured fallback chain,
trying each alternative model in order.  Every fallback attempt and its
outcome is reported to the injected event sink as fallback narration, and the
frontend sink renders it.

Errors that indicate a client-side bug (malformed request / HTTP 400) or a
context-length breach are not eligible for fallback and are re-raised
immediately so the correct handler (user or ContextOverflowMapperMiddleware)
can deal with them.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
)

if TYPE_CHECKING:
    from .events import MiddlewareEventSink

logger = logging.getLogger(__name__)

_fallback_chain_lock = threading.Lock()
_fallback_chain: list[tuple[str, str]] = []
"""Ordered list of ``(model_name, provider)`` fallback entries."""
_chain_initialized = False
"""Whether ``_fallback_chain`` has been seeded yet.

The chain is seeded by ``_get_default_middleware`` — the factory every graph
(main, sync/async subagent) is built through — via first-touch
``seed_fallback_chain(cfg)`` (see ``_ensure_chain_initialized``). Once
seeded, later graph builds never re-seed, so in-process edits via
``/model-fallback`` survive every rebuild; an unconditional build-time LOAD
would clobber them (last-build-wins) — that is why seeding is first-touch
only, never an overwrite.
"""


def _parse_fallback_chain(raw: str) -> list[tuple[str, str]]:
    """Parse a serialized ``"model:provider"`` chain into tuples.

    Empty or whitespace-only segments are silently skipped.
    """
    chain: list[tuple[str, str]] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            model, provider = part.rsplit(":", 1)
            chain.append((model.strip(), provider.strip()))
    return chain


def _ensure_chain_initialized(config: Any = None) -> None:
    """Seed the fallback chain from config on first access. Lock must be held.

    Runs at most once per process: after the first touch, later config
    reads (including graph rebuilds) never overwrite the chain, so
    in-process edits via ``/model-fallback`` survive every rebuild.
    When ``config`` is supplied (create_cli_agent's already-resolved
    config), it is used as-is so callers that pass their own config get
    its chain without any disk read; without one, config is read from
    disk via ``get_effective_config()``.
    """
    global _fallback_chain, _chain_initialized
    if _chain_initialized:
        return
    if config is None:
        from ..config.settings import get_effective_config

        config = get_effective_config()
    raw = getattr(config, "model_fallbacks", "")
    _fallback_chain = _parse_fallback_chain(raw) if isinstance(raw, str) else []
    _chain_initialized = True


def _reset_chain_initialization() -> None:
    """Reset the lazy-init state so the next access re-seeds from config."""
    global _fallback_chain, _chain_initialized
    with _fallback_chain_lock:
        _fallback_chain = []
        _chain_initialized = False


_CONTEXT_LIMIT_PATTERNS: list[str] = [
    "context_length_exceeded",
    "context length exceeded",
    "too many tokens",
    "maximum context length",
    "output too large",
    "context_window_exceeded",
    "string_too_long",
    "max_tokens_exceeded",
]
"""Substrings that identify a context-length error in provider messages."""

_MALFORMED_REQUEST_PATTERNS: list[str] = [
    "invalid_request_error",
    "invalid request",
    "malformed",
]
"""Substrings that identify a malformed request (client-side bug)."""

_AUTH_ERROR_PATTERNS: list[str] = [
    "invalid_api_key",
    "authentication",
    "permission",
]
"""Substrings that identify auth/permission errors.

These are intentionally *not* treated as non-fallbackable because a different
provider in the chain may have valid credentials."""


def get_fallback_chain() -> list[tuple[str, str]]:
    """Return a snapshot of the current fallback chain.

    Returns:
        List of ``(model_name, provider)`` tuples in priority order.
    """
    with _fallback_chain_lock:
        _ensure_chain_initialized()
        return list(_fallback_chain)


def seed_fallback_chain(config: Any = None) -> None:
    """Seed the fallback chain from ``config`` now (idempotent per process).

    ``get_effective_config()`` reloads config from disk on every call, and
    the langgraph dev server's run loop raises ``BlockingError`` (blockbuster)
    on sync file IO — so the seeding must happen in a sync context, not lazily
    inside a run. Called from ``_get_default_middleware`` with the
    factory-resolved config (a pure in-memory first touch — no disk read),
    which covers every graph load path (main agent, sync/async subagents,
    agent construction); the first per-run chain read is then a pure
    in-memory list read.
    """
    with _fallback_chain_lock:
        _ensure_chain_initialized(config)


def reseed_fallback_chain(config: Any) -> None:
    """Replace the chain with the one ``config`` sets.

    Unlike :func:`seed_fallback_chain`, this also replaces a chain already
    seeded: the server calls it when ``model_fallbacks`` changes in
    ``config.yaml``. Pure in memory, like the first seeding.
    """
    raw = getattr(config, "model_fallbacks", "")
    set_fallback_chain(_parse_fallback_chain(raw) if isinstance(raw, str) else [])


def set_fallback_chain(chain: list[tuple[str, str]]) -> None:
    """Replace the entire fallback chain.

    Args:
        chain: New list of ``(model_name, provider)`` tuples.
    """
    global _fallback_chain, _chain_initialized
    with _fallback_chain_lock:
        _fallback_chain = list(chain)
        _chain_initialized = True


def add_fallback(model: str, provider: str) -> bool:
    """Append a model to the end of the fallback chain.

    Args:
        model: Short model name (e.g. ``"gpt-5.5"``).
        provider: Provider identifier (e.g. ``"openai"``).

    Returns:
        ``True`` if added, ``False`` if the entry was already present.
    """
    entry = (model, provider)
    with _fallback_chain_lock:
        _ensure_chain_initialized()
        if entry in _fallback_chain:
            return False
        _fallback_chain.append(entry)
        return True


def remove_fallback(model: str) -> bool:
    """Remove all entries matching *model* regardless of provider.

    Args:
        model: Short model name to remove.

    Returns:
        ``True`` if at least one entry was removed.
    """
    global _fallback_chain
    with _fallback_chain_lock:
        _ensure_chain_initialized()
        before = len(_fallback_chain)
        _fallback_chain = [(m, p) for m, p in _fallback_chain if m != model]
        return len(_fallback_chain) < before


def remove_fallback_at(index: int) -> tuple[str, str] | None:
    """Remove the entry at a 0-based index.

    Args:
        index: Position in the chain (0-based).

    Returns:
        The removed ``(model, provider)`` tuple, or ``None`` if out of range.
    """
    with _fallback_chain_lock:
        _ensure_chain_initialized()
        if 0 <= index < len(_fallback_chain):
            return _fallback_chain.pop(index)
        return None


def clear_fallbacks() -> None:
    """Remove every entry from the fallback chain."""
    global _fallback_chain, _chain_initialized
    with _fallback_chain_lock:
        _fallback_chain = []
        _chain_initialized = True


def serialize_fallback_chain() -> str:
    """Serialize the chain to a config-friendly string.

    Returns:
        Comma-separated ``"model:provider,model:provider"`` string.
    """
    with _fallback_chain_lock:
        _ensure_chain_initialized()
        return ",".join(f"{m}:{p}" for m, p in _fallback_chain)


_CONTEXT_OVERFLOW = "context length exceeded"


def _is_non_fallbackable(exc: Exception) -> str | None:
    """Determine whether an exception should bypass the fallback chain.

    Args:
        exc: The exception raised by a model call.

    Returns:
        A human-readable reason string if the error must *not* trigger
        fallback, or ``None`` if fallback should proceed.
    """
    from langchain_core.exceptions import ContextOverflowError

    if isinstance(exc, ContextOverflowError):
        return _CONTEXT_OVERFLOW

    err_msg = str(exc).lower()
    is_400 = "400" in err_msg or "bad request" in err_msg

    if is_400 and any(p in err_msg for p in _CONTEXT_LIMIT_PATTERNS):
        return _CONTEXT_OVERFLOW

    if is_400 and any(p in err_msg for p in _MALFORMED_REQUEST_PATTERNS):
        return "malformed request (client-side error)"

    return None


async def _try_fallbacks(
    request: ModelRequest,
    invoke: Callable[[ModelRequest], Awaitable[ModelResponse]],
    primary_exc: Exception,
    events: MiddlewareEventSink,
) -> ModelResponse:
    """Walk the fallback chain, trying each model until one succeeds.

    Shared implementation for both sync and async middleware entry points.
    The *invoke* callable is an async function that calls the handler with
    a given request — the sync path wraps the synchronous handler in a
    trivial coroutine so both paths converge here.

    Args:
        request: The original model request.
        invoke: Async callable that invokes the handler on a request.
        primary_exc: The exception raised by the primary model.
        events: Injected event sink for fallback narration.

    Returns:
        The ``ModelResponse`` from the first successful fallback.

    Raises:
        Exception: Re-raises the last exception if all fallbacks fail.
    """
    from ..llm.models import get_chat_model

    events.emit_fallback_notice(
        f"Primary model failed: {type(primary_exc).__name__}: {primary_exc}",
        "yellow",
    )
    logger.warning(
        "Primary model failed: %s: %s", type(primary_exc).__name__, primary_exc
    )

    # Track the request whose model actually raised ``last_exc`` so we
    # can attribute the exception to the failing model, not the
    # original ``request.model``. Without this, a fallback chain
    # ``deepseek → moonshot`` where moonshot exhausts its quota would
    # surface as ``provider: deepseek`` — the model the user never
    # actually saw fail.
    last_exc = primary_exc
    last_failing_request = request
    failures = [(request, primary_exc)]

    for model_name, provider in get_fallback_chain():
        events.emit_fallback_notice(
            f"  -> Falling back to {model_name} ({provider}) due to: "
            f"{type(last_exc).__name__}: {last_exc}",
            "yellow",
        )
        # No request until the entry's model exists: a failure to build it is
        # the entry's own, not the previous model's.
        fb_request = None
        try:
            fallback_model = get_chat_model(model=model_name, provider=provider)
            fb_request = request.override(model=fallback_model)
            result = await invoke(fb_request)
            events.emit_fallback_notice(
                f"  Fallback to {model_name} ({provider}) succeeded",
                "green",
            )
            logger.info("Fallback to %s (%s) succeeded", model_name, provider)
            return result
        except Exception as fb_exc:
            reason = _is_non_fallbackable(fb_exc)
            if reason is not None:
                events.emit_fallback_notice(
                    f"  {model_name} hit non-fallbackable error ({reason}) "
                    f"-- aborting fallback chain",
                    "red",
                )
                # An overflow goes straight to the summarization outside, which
                # compacts; any other stop keeps the earlier failures for a retry.
                if reason != _CONTEXT_OVERFLOW:
                    failures.append((fb_request, fb_exc))
                    _raise_normalized(fb_request, fb_exc, failures)
                _raise_normalized(fb_request, fb_exc)
            last_exc = fb_exc
            last_failing_request = fb_request
            failures.append((fb_request, fb_exc))
            events.emit_fallback_notice(
                f"  x {model_name} also failed: {type(fb_exc).__name__}: {fb_exc}",
                "red",
            )
            logger.warning(
                "Fallback %s (provider=%s) failed: %s: %s",
                model_name,
                provider,
                type(fb_exc).__name__,
                fb_exc,
            )

    events.emit_fallback_notice(
        "  All fallbacks exhausted -- re-raising last error", "red"
    )
    _raise_normalized(last_failing_request, last_exc, failures)


def _try_fallbacks_sync(
    request: ModelRequest,
    invoke: Callable[[ModelRequest], ModelResponse],
    primary_exc: Exception,
    events: MiddlewareEventSink,
) -> ModelResponse:
    """Synchronous counterpart to :func:`_try_fallbacks`.

    The synchronous middleware path calls a synchronous model handler. Keeping
    that traversal synchronous avoids manufacturing an event loop solely to
    share the async implementation.
    """
    from ..llm.models import get_chat_model

    events.emit_fallback_notice(
        f"Primary model failed: {type(primary_exc).__name__}: {primary_exc}",
        "yellow",
    )
    logger.warning(
        "Primary model failed: %s: %s", type(primary_exc).__name__, primary_exc
    )

    last_exc = primary_exc
    last_failing_request = request
    failures = [(request, primary_exc)]

    for model_name, provider in get_fallback_chain():
        events.emit_fallback_notice(
            f"  -> Falling back to {model_name} ({provider}) due to: "
            f"{type(last_exc).__name__}: {last_exc}",
            "yellow",
        )
        # No request until the entry's model exists: a failure to build it is
        # the entry's own, not the previous model's.
        fb_request = None
        try:
            fallback_model = get_chat_model(model=model_name, provider=provider)
            fb_request = request.override(model=fallback_model)
            result = invoke(fb_request)
            events.emit_fallback_notice(
                f"  Fallback to {model_name} ({provider}) succeeded",
                "green",
            )
            logger.info("Fallback to %s (%s) succeeded", model_name, provider)
            return result
        except Exception as fb_exc:
            reason = _is_non_fallbackable(fb_exc)
            if reason is not None:
                events.emit_fallback_notice(
                    f"  {model_name} hit non-fallbackable error ({reason}) "
                    f"-- aborting fallback chain",
                    "red",
                )
                # An overflow goes straight to the summarization outside, which
                # compacts; any other stop keeps the earlier failures for a retry.
                if reason != _CONTEXT_OVERFLOW:
                    failures.append((fb_request, fb_exc))
                    _raise_normalized(fb_request, fb_exc, failures)
                _raise_normalized(fb_request, fb_exc)
            last_exc = fb_exc
            last_failing_request = fb_request
            failures.append((fb_request, fb_exc))
            events.emit_fallback_notice(
                f"  x {model_name} also failed: {type(fb_exc).__name__}: {fb_exc}",
                "red",
            )
            logger.warning(
                "Fallback %s (provider=%s) failed: %s: %s",
                model_name,
                provider,
                type(fb_exc).__name__,
                fb_exc,
            )

    events.emit_fallback_notice(
        "  All fallbacks exhausted -- re-raising last error", "red"
    )
    _raise_normalized(last_failing_request, last_exc, failures)


def _attributed(request: ModelRequest | None, exc: Exception) -> Exception:
    """*exc* as the outer layers see a failure: normalized against the model that raised it."""
    from .error_normalization import _normalize

    normalized = _normalize(request, exc)
    if normalized is None:
        return exc
    normalized.__cause__ = exc
    return normalized


def chain_failures(exc: BaseException) -> tuple[BaseException, ...]:
    """Every model's failure when *exc* ended a fallback chain, primary first; else empty.

    The list rides on the error the chain raised, which an outer layer may have wrapped.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        failures = getattr(current, "chain_failures", None)
        if failures:
            return failures
        seen.add(id(current))
        current = current.__cause__
    return ()


def _raise_normalized(
    request: ModelRequest | None,
    exc: Exception,
    failures: list[tuple[ModelRequest | None, Exception]] | None = None,
) -> None:
    """Wrap *exc* in a ``ProviderStreamError`` attributed to
    ``request.model`` and raise, so the outer chain sees the failure
    tagged with the model that actually raised.

    Falls back to a plain ``raise`` when the model isn't from a
    recognized provider (``_normalize`` returns None) or the entry had no
    model at all — nothing useful to add. *failures* (each model the chain
    tried) travel on the raised error for the retry layer, which judges each
    model on its own.
    """
    from .error_normalization import _normalize

    normalized = _normalize(request, exc)
    raised = normalized if normalized is not None else exc
    if failures:
        raised.chain_failures = tuple(_attributed(r, e) for r, e in failures)
    if normalized is not None:
        raise normalized from exc
    raise exc


def _guard_and_fallback(
    primary_exc: Exception,
    request: ModelRequest,
    invoke: Callable[[ModelRequest], Awaitable[ModelResponse]],
    events: MiddlewareEventSink,
) -> Awaitable[ModelResponse]:
    """Check non-fallbackable conditions, then delegate to ``_try_fallbacks``.

    Args:
        primary_exc: The exception raised by the primary model.
        request: The original model request.
        invoke: Async callable that invokes the handler on a request.
        events: Injected event sink for fallback narration.

    Returns:
        Coroutine that resolves to the fallback ``ModelResponse``.

    Raises:
        Exception: Re-raises immediately for non-fallbackable errors.
    """
    reason = _is_non_fallbackable(primary_exc)
    if reason is not None:
        events.emit_fallback_notice(
            f"Model error ({reason}) -- not eligible for fallback, re-raising",
            "red",
        )
        _raise_normalized(request, primary_exc)
    return _try_fallbacks(request, invoke, primary_exc, events)


def _guard_and_fallback_sync(
    primary_exc: Exception,
    request: ModelRequest,
    invoke: Callable[[ModelRequest], ModelResponse],
    events: MiddlewareEventSink,
) -> ModelResponse:
    """Validate and run the native synchronous fallback traversal."""
    reason = _is_non_fallbackable(primary_exc)
    if reason is not None:
        events.emit_fallback_notice(
            f"Model error ({reason}) -- not eligible for fallback, re-raising",
            "red",
        )
        _raise_normalized(request, primary_exc)
    return _try_fallbacks_sync(request, invoke, primary_exc, events)


class ModelFallbackMiddleware(AgentMiddleware):
    """LangChain AgentMiddleware that retries failed model calls on fallbacks.

    On each invocation the middleware reads the module-level chain, so
    ``/model-fallback add`` takes effect immediately for *this* process
    without rebuilding the agent. The chain is seeded from config once per
    process - explicitly at graph registration (langgraph dev) and agent
    construction (CLI), lazily on the first read anywhere else. A langgraph
    dev server therefore serves the chain as of its own startup: edits made
    in a CLI session persist to config and land on the server after a
    restart (restart-to-apply).

    Attributes:
        name: Middleware identifier used by the framework.
    """

    name = "model_fallback"

    def __init__(self, events: MiddlewareEventSink | None = None) -> None:
        super().__init__()
        from .events import NO_OP_SINK

        self._events = events or NO_OP_SINK

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        if not get_fallback_chain():
            return handler(request)

        from .error_normalization import _check_truncated_output

        def invoke(current_request: ModelRequest) -> ModelResponse:
            return _check_truncated_output(current_request, handler(current_request))

        try:
            return invoke(request)
        except Exception as exc:
            return _guard_and_fallback_sync(exc, request, invoke, self._events)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        if not get_fallback_chain():
            return await handler(request)

        from .error_normalization import _check_truncated_output

        async def invoke(current_request: ModelRequest) -> ModelResponse:
            return _check_truncated_output(
                current_request, await handler(current_request)
            )

        try:
            return await invoke(request)
        except Exception as exc:
            return await _guard_and_fallback(exc, request, invoke, self._events)
