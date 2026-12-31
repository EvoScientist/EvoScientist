"""Tests for the middleware event sink selection policy and custom-channel bridge.

``resolve_middleware_event_sink`` owns the sink decision for every middleware
stack; ``StreamBroadcastSink`` mirrors sink writes onto the run's LangGraph
``custom`` stream channel so server-side middleware events (fallback
narration) reach the client — the server process has no frontend sink to
render them.
"""

from __future__ import annotations

from unittest.mock import patch

from EvoScientist import paths
from EvoScientist.middleware.events import (
    MIDDLEWARE_EVENT_TAG,
    NO_OP_SINK,
    FallbackNotice,
    MiddlewareEventSink,
    NoOpSink,
    RunScopedEventSink,
    StreamBroadcastSink,
    resolve_middleware_event_sink,
)


class _RecordingWriter:
    def __init__(self) -> None:
        self.payloads: list[dict] = []

    def __call__(self, payload: dict) -> None:
        self.payloads.append(payload)


class _RecordingSink:
    """Minimal MiddlewareEventSink double that records every write."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def emit_fallback_notice(self, text: str, style: str = "yellow") -> None:
        self.calls.append((text, style))


class TestResolveMiddlewareEventSink:
    def test_subagent_stacks_always_get_noop(self, monkeypatch):
        monkeypatch.setattr(paths, "SERVER_PROCESS", True)
        sink = resolve_middleware_event_sink(_RecordingSink(), for_async_subagent=True)
        assert sink is NO_OP_SINK

    def test_local_main_stack_keeps_caller_sink_unwrapped(self, monkeypatch):
        monkeypatch.setattr(paths, "SERVER_PROCESS", False)
        caller = _RecordingSink()
        sink = resolve_middleware_event_sink(caller, for_async_subagent=False)
        assert sink is caller

    def test_local_main_stack_defaults_to_run_scoped(self, monkeypatch):
        monkeypatch.setattr(paths, "SERVER_PROCESS", False)
        sink = resolve_middleware_event_sink(None, for_async_subagent=False)
        assert isinstance(sink, RunScopedEventSink)

    def test_server_subprocess_wraps_in_broadcast(self, monkeypatch):
        monkeypatch.setattr(paths, "SERVER_PROCESS", True)
        sink = resolve_middleware_event_sink(None, for_async_subagent=False)
        assert isinstance(sink, StreamBroadcastSink)
        assert isinstance(sink._sink, RunScopedEventSink)

    def test_server_subprocess_wraps_caller_sink(self, monkeypatch):
        monkeypatch.setattr(paths, "SERVER_PROCESS", True)
        caller = _RecordingSink()
        sink = resolve_middleware_event_sink(caller, for_async_subagent=False)
        assert isinstance(sink, StreamBroadcastSink)
        assert sink._sink is caller


class TestStreamBroadcastSink:
    def test_wrapped_sink_still_receives_every_write(self):
        writer = _RecordingWriter()
        inner = _RecordingSink()
        broadcast = StreamBroadcastSink(inner)
        with patch("langgraph.config.get_stream_writer", return_value=writer):
            broadcast.emit_fallback_notice("x")
        assert inner.calls == [("x", "yellow")]

    def test_runtime_error_outside_runnable_context_is_swallowed(self, caplog):
        import logging

        def _raising_writer_factory():
            raise RuntimeError("Called get_config outside of a runnable context")

        inner = _RecordingSink()
        broadcast = StreamBroadcastSink(inner)
        with (
            caplog.at_level(logging.DEBUG, logger="EvoScientist.middleware.events"),
            patch("langgraph.config.get_stream_writer", _raising_writer_factory),
        ):
            # Must not raise — the bridge can never break a model call.
            broadcast.emit_fallback_notice("x")
        assert inner.calls == [("x", "yellow")]
        # ...but the skip is visible at DEBUG, so an unexpected skip (e.g. a
        # runnable-context regression) is not silent.
        assert "custom-channel mirror skipped" in caplog.text


class TestNoOpSinkContract:
    def test_noop_sink_is_default_constructible_and_silent(self):
        sink = NoOpSink()
        assert isinstance(sink, MiddlewareEventSink)
        sink.emit_fallback_notice("ignored")


def test_a_notice_survives_the_wire_and_other_kinds_are_none():
    notice = FallbackNotice(text="fb", style="red")
    assert FallbackNotice.from_wire(notice.to_wire()) == notice
    assert FallbackNotice.from_wire({"kind": "someone_elses_event"}) is None
    assert FallbackNotice.from_wire({}) is None


async def test_custom_channel_end_to_end_through_state_graph():
    """A node writing through StreamBroadcastSink lands on the run's custom
    stream channel — the real ``get_stream_writer`` path, no patching."""
    from langgraph.graph import END, START, MessagesState, StateGraph

    sink = StreamBroadcastSink(_RecordingSink())

    def _emit_events(state):
        sink.emit_fallback_notice("fb", "red")

    builder = StateGraph(MessagesState)
    builder.add_node("emit", _emit_events)
    builder.add_edge(START, "emit")
    builder.add_edge("emit", END)
    graph = builder.compile()

    payloads = [
        chunk
        async for chunk in graph.astream(
            {"messages": [("user", "hi")]}, stream_mode="custom"
        )
    ]

    assert payloads == [
        {
            MIDDLEWARE_EVENT_TAG: {
                "kind": "fallback_notice",
                "text": "fb",
                "style": "red",
            }
        },
    ]
