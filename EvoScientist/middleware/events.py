"""Typed middleware → frontend event sink.

This module lives deliberately inside ``middleware/`` so the dependency
direction is always **frontends → middleware**, never the reverse. Middleware
reports facts about what happened during a model call; a frontend supplies a
sink implementation that owns its own display state and renders (or ignores)
those facts.

The one event today is the **model fallback** notice: the fallback middleware
narrates failed primary calls and fallback attempts. A notice is pre-formatted
narration plus a style, because the middleware owns the wording and the sink
only decides where to display it.

Threading / blocking contract
-----------------------------
Sink methods may be called **from any thread**: synchronous middleware hooks
run on LangChain worker threads, async hooks on whichever loop runs the graph.
A sink implementation therefore MUST be:

* **thread-safe** — any state it mutates is touched under its own lock, and
* **non-blocking** — it marshals to its UI itself (Textual:
  ``call_from_thread`` / ``post_message``; Rich: the console's internal lock)
  and returns promptly.

A sink that blocks stalls the model call that emitted the event — the emitting
worker thread is held until the sink returns. Nothing in the framework isolates
a slow sink from the run.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .. import paths

MIDDLEWARE_EVENT_TAG = "evoscientist"
"""Wire tag for middleware events carried on the LangGraph ``custom`` channel.

Payloads are ``{MIDDLEWARE_EVENT_TAG: {"kind": ..., ...}}`` so consumers can
distinguish middleware events from any other custom-channel traffic without
inspecting payload internals."""


@dataclass(frozen=True)
class FallbackNotice:
    """A fallback notice, (de)serializable for the ``custom`` channel.

    ``StreamBroadcastSink`` writes it server-side; ``LangGraphServerGateway``
    reads it back and hands it to its own sink.
    """

    text: str
    style: str = "yellow"

    def to_wire(self) -> dict[str, Any]:
        return {"kind": "fallback_notice", "text": self.text, "style": self.style}

    @classmethod
    def from_wire(cls, payload: Mapping[str, Any]) -> FallbackNotice | None:
        """The notice in *payload*; ``None`` for another kind of event, such as
        one that only an older server sends."""
        if payload.get("kind") != "fallback_notice":
            return None
        return cls(
            text=str(payload.get("text", "")),
            style=str(payload.get("style", "yellow")),
        )


@runtime_checkable
class MiddlewareEventSink(Protocol):
    """Structured display events emitted by middleware hooks.

    Implementations are supplied by frontends/sessions and injected at the
    agent composition root (see ``EvoScientist.EvoScientist``). Main agents
    built without an explicit sink use :class:`RunScopedEventSink`; subagent
    stacks use :class:`NoOpSink`.

    All methods must honour the module-level threading/blocking contract:
    callable from any thread, thread-safe, and non-blocking.
    """

    def emit_fallback_notice(self, text: str, style: str = "yellow") -> None:
        """Render a pre-formatted fallback lifecycle line."""
        ...


@runtime_checkable
class SessionEvents(MiddlewareEventSink, Protocol):
    """Gateway-carried session sink."""

    def emit_notice(self, text: str, style: str = "yellow") -> None:
        """Render one line the gateway itself has to tell the user about a turn."""
        ...


class NoOpSink:
    """Default sink: drops every event.

    Used for headless / gateway / deploy paths and for every subagent stack,
    where there is no frontend to render middleware events. Trivially
    thread-safe and non-blocking.
    """

    __slots__ = ()

    def emit_fallback_notice(self, text: str, style: str = "yellow") -> None:
        pass

    def emit_notice(self, text: str, style: str = "yellow") -> None:
        pass


NO_OP_SINK = NoOpSink()


_current_run_event_sink: ContextVar[MiddlewareEventSink | None] = ContextVar(
    "evoscientist_current_run_event_sink", default=None
)


def bind_run_event_sink(
    events: MiddlewareEventSink,
) -> Token[MiddlewareEventSink | None]:
    """Bind middleware events to the sink for the current streamed run."""
    return _current_run_event_sink.set(events)


def reset_run_event_sink(token: Token[MiddlewareEventSink | None]) -> None:
    """Restore the previous run-scoped event sink binding."""
    _current_run_event_sink.reset(token)


class RunScopedEventSink:
    """Proxy sink for default main agents.

    A main agent can be constructed before the frontend or local gateway exists.
    This proxy lets that agent report middleware events to whichever sink the
    active ``stream_agent_events`` call bound for the current run. If the agent
    is invoked outside that streaming path, events are dropped.
    """

    __slots__ = ()

    def _sink(self) -> MiddlewareEventSink:
        return _current_run_event_sink.get() or NO_OP_SINK

    def emit_fallback_notice(self, text: str, style: str = "yellow") -> None:
        self._sink().emit_fallback_notice(text, style)


class StreamBroadcastSink:
    """Mirror sink writes onto the run's LangGraph ``custom`` stream channel.

    Installed on main-agent stacks inside the langgraph dev subprocess, where
    no frontend sink can exist: the wrapped :class:`RunScopedEventSink` has no
    binder there, so its writes are silent, and the custom stream event —
    delivered to the client on the ``custom`` channel and mapped by
    ``LangGraphServerGateway`` onto its ``events`` sink — is the actual
    delivery channel. Every write still forwards to the wrapped sink first,
    preserving local in-process consumers if a binder ever exists.

    Delivery is single-rendered per backend by construction, with no
    suppression flag: the local CLI process is never the server
    (``paths.SERVER_PROCESS``), so local stacks never broadcast and render
    once via the injected frontend sink; server stacks broadcast, and their
    silent wrapped sink renders nothing.

    The stream write is best-effort and must never break a model call:
    ``get_stream_writer()`` raises ``RuntimeError`` outside a runnable
    context (e.g. background in-process invocations) — such writes are
    skipped, and any other writer failure is swallowed after logging. Honours
    the module threading/blocking contract.
    """

    __slots__ = ("_sink",)

    def __init__(self, sink: MiddlewareEventSink) -> None:
        self._sink = sink

    def _emit(self, event: FallbackNotice) -> None:
        try:
            from langgraph.config import get_stream_writer

            get_stream_writer()({MIDDLEWARE_EVENT_TAG: event.to_wire()})
        except RuntimeError:
            # Outside a runnable context — nothing subscribes anyway. Log
            # anyway at DEBUG: a write we did not expect to skip (e.g. a
            # runnable-context regression) would otherwise be silent.
            import logging

            logging.getLogger(__name__).debug(
                "custom-channel mirror skipped (outside a runnable context) for %r",
                event,
            )
        except Exception:
            import logging

            logging.getLogger(__name__).debug(
                "custom-channel mirror failed for %r", event, exc_info=True
            )

    def emit_fallback_notice(self, text: str, style: str = "yellow") -> None:
        self._sink.emit_fallback_notice(text, style)
        self._emit(FallbackNotice(text=text, style=style))


def resolve_middleware_event_sink(
    events: MiddlewareEventSink | None,
    *,
    for_async_subagent: bool,
) -> MiddlewareEventSink:
    """Select the middleware event sink for a middleware stack.

    Policy (single home for the decision):

    * subagent stacks always use :class:`NoOpSink` — they never drive the
      main-agent frontend widgets, and their results reach the client via
      thread state, not live custom events;
    * main stacks without an explicit sink use :class:`RunScopedEventSink`;
    * main stacks inside the langgraph dev server (``paths.SERVER_PROCESS``:
      the process serves graphs over HTTP, where no frontend sink can exist)
      are additionally wrapped in :class:`StreamBroadcastSink` so middleware
      events reach the client over the ``custom`` channel. The local CLI
      process is never the server, so local stacks never broadcast (single
      render via the injected sink).
    """
    if for_async_subagent:
        return NO_OP_SINK
    sink = events if events is not None else RunScopedEventSink()
    if paths.SERVER_PROCESS:
        return StreamBroadcastSink(sink)
    return sink
