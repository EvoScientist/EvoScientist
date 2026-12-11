"""Tests for sub-agent text fallback (fix/subagent-summarize).

Covers:
    1. StreamEventEmitter.subagent_text — event construction
    2. stream_agent_events — subagent_text emission for sub-agent text chunks
    3. InboundConsumer — subagent_text buffer & fallback priority chain
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from EvoScientist.channels.bus.events import InboundMessage as BusInbound
from EvoScientist.channels.bus.message_bus import MessageBus
from EvoScientist.channels.channel_manager import ChannelManager
from EvoScientist.channels.consumer import InboundConsumer, _join_subagent_text
from EvoScientist.paths import Workspace
from EvoScientist.stream.emitter import StreamEventEmitter
from tests.fakes.common import FakeGraphGateway
from tests.fakes.common import StubChannel as _StubChannel
from tests.fakes.stream_v3 import (
    FakeSubagent,
    FakeV3Agent,
    collect_events,
    message_delta,
)

# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════
# 1. StreamEventEmitter.subagent_text
# ═══════════════════════════════════════════════════════════════════


class TestSubagentTextEmitter:
    def test_empty_content(self):
        ev = StreamEventEmitter.subagent_text("agent", "", "task:agent")
        assert ev.data["content"] == ""


# ═══════════════════════════════════════════════════════════════════
# 2. stream_agent_events — subagent_text emission
# ═══════════════════════════════════════════════════════════════════


class TestStreamAgentEventsSubagentText:
    """Verify sub-agent text chunks yield subagent_text events."""

    async def test_subagent_text_not_emitted_for_main_agent(self):
        """Main agent text should produce 'text' events, not 'subagent_text'."""
        agent = FakeV3Agent([message_delta("Main agent reply.")])
        events = await collect_events(agent)
        sa_text = [e for e in events if e.get("type") == "subagent_text"]
        text_events = [e for e in events if e.get("type") == "text"]
        assert len(sa_text) == 0
        assert len(text_events) == 1

    async def test_parallel_same_name_agents_get_distinct_instance_ids(self):
        """Two sub-agents with the same display name but different namespaces
        produce subagent_text events with different instance_id values.

        This is the core of the interleaving fix: the consumer can tell
        the two instances apart even though their 'subagent' field is
        identical.
        """
        # Two different v3 namespaces, same projected subagent display name.
        ns1 = ("ns", "task", "id1", "agent")
        ns2 = ("ns", "task", "id2", "agent")
        agent = FakeV3Agent(
            [
                message_delta("Instance-1 text.", namespace=ns1),
                message_delta("Instance-2 text.", namespace=ns2),
                message_delta(" More from 1.", namespace=ns1),
            ],
            subagents=[
                FakeSubagent(ns1, "research-agent"),
                FakeSubagent(ns2, "research-agent"),
            ],
        )
        events = await collect_events(agent)
        sa_text = [e for e in events if e.get("type") == "subagent_text"]
        assert len(sa_text) == 3

        # All events have the same subagent display name
        assert all(e["subagent"] == "research-agent" for e in sa_text)

        # But instance_ids differ between the two namespaces
        id1_events = [
            e
            for e in sa_text
            if "Instance-1" in e["content"] or "More from 1" in e["content"]
        ]
        id2_events = [e for e in sa_text if "Instance-2" in e["content"]]
        assert len(id1_events) == 2
        assert len(id2_events) == 1

        # Same namespace → same instance_id
        assert id1_events[0]["instance_id"] == id1_events[1]["instance_id"]
        # Different namespace → different instance_id
        assert id1_events[0]["instance_id"] != id2_events[0]["instance_id"]


# ═══════════════════════════════════════════════════════════════════
# 3. InboundConsumer — subagent_text buffer & fallback priority
# ═══════════════════════════════════════════════════════════════════


def _make_consumer(stream_events: list[dict], *, media_dir, **kw):
    """Create an InboundConsumer whose agent streams the given event dicts.

    ``stream_events`` is a flat list of event data dicts (as produced by
    ``StreamEventEmitter.xxx().data``).
    """
    bus = MessageBus()
    mgr = ChannelManager(bus, media_dir=media_dir)
    mgr.register(_StubChannel())

    agent = MagicMock()
    consumer = InboundConsumer(
        bus=bus,
        manager=mgr,
        agent=agent,
        thread_id="",
        workspace=Workspace("/tmp/channel-project"),
        graph_gateway=FakeGraphGateway(events=stream_events),
        max_concurrent=2,
        max_pending=10,
        inference_timeout=5.0,
        drain_timeout=1.0,
        **kw,
    )
    return consumer, bus


class TestConsumerSubagentTextFallback:
    """InboundConsumer should use sub-agent text as fallback when main agent is silent."""

    async def test_subagent_text_used_when_no_final_content(self, tmp_path):
        """When the main agent produces no text, sub-agent text becomes the response."""
        events = [
            {
                "type": "subagent_text",
                "subagent": "research",
                "instance_id": "task:research",
                "content": "Found 3 relevant papers.",
            },
            {
                "type": "subagent_text",
                "subagent": "research",
                "instance_id": "task:research",
                "content": " Key insight: X is Y.",
            },
            {"type": "done", "content": ""},
        ]
        consumer, bus = _make_consumer(events, media_dir=tmp_path)

        msg = BusInbound(
            channel="stub",
            sender_id="u1",
            chat_id="c1",
            content="analyze papers",
        )
        await bus.publish_inbound(msg)

        task = asyncio.create_task(consumer.run())
        outbound = await asyncio.wait_for(bus.consume_outbound(), timeout=5.0)

        assert outbound.content == "Found 3 relevant papers. Key insight: X is Y."
        assert outbound.channel == "stub"

        await consumer.stop()
        await task

    async def test_final_content_takes_priority_over_subagent_text(self, tmp_path):
        """When the main agent produces text, sub-agent text is ignored."""
        events = [
            {
                "type": "subagent_text",
                "subagent": "research",
                "instance_id": "task:research",
                "content": "Sub-agent detail.",
            },
            {"type": "text", "content": "Here is my summary."},
            {"type": "done", "content": ""},
        ]
        consumer, bus = _make_consumer(events, media_dir=tmp_path)

        msg = BusInbound(
            channel="stub",
            sender_id="u1",
            chat_id="c1",
            content="test",
        )
        await bus.publish_inbound(msg)

        task = asyncio.create_task(consumer.run())
        outbound = await asyncio.wait_for(bus.consume_outbound(), timeout=5.0)

        assert outbound.content == "Here is my summary."

        await consumer.stop()
        await task

    async def test_duplicate_thinking_not_relayed_across_resume_rounds(self, tmp_path):
        """Repeated thinking from resumed rounds should only be sent once."""
        bus = MessageBus()
        mgr = ChannelManager(bus, media_dir=tmp_path)
        mgr.register(_StubChannel())

        channel = mgr.get_channel("stub")
        assert channel is not None
        channel.send_thinking_message = AsyncMock()

        thinking = "Initial plan. " * 20
        stream_calls = 0

        async def _fake_stream(_request):
            nonlocal stream_calls
            stream_calls += 1
            if stream_calls == 1:
                yield {"type": "thinking", "content": thinking}
                yield {
                    "type": "ask_user",
                    "interrupt_id": "ask-1",
                    "tool_call_id": "tc-1",
                    "questions": [{"question": "Continue?"}],
                }
                return

            yield {"type": "thinking", "content": thinking}
            yield {"type": "text", "content": "final answer"}
            yield {"type": "done", "content": "final answer"}

        consumer = InboundConsumer(
            bus=bus,
            manager=mgr,
            agent=MagicMock(),
            thread_id="",
            workspace=Workspace("/tmp/channel-project"),
            graph_gateway=FakeGraphGateway(stream=_fake_stream),
            max_concurrent=2,
            max_pending=10,
            inference_timeout=5.0,
            drain_timeout=1.0,
            send_thinking=True,
        )
        consumer._resolve_ask_user = AsyncMock(  # type: ignore[method-assign]
            return_value={"answers": ["yes"], "status": "answered"}
        )

        await bus.publish_inbound(
            BusInbound(
                channel="stub",
                sender_id="u1",
                chat_id="c1",
                content="analyze papers",
            )
        )

        task = asyncio.create_task(consumer.run())
        outbound = await asyncio.wait_for(bus.consume_outbound(), timeout=5.0)

        assert outbound.content == "final answer"
        assert channel.send_thinking_message.await_count == 1
        call = channel.send_thinking_message.await_args_list[0]
        assert call.args[1] == thinking.rstrip()

        await consumer.stop()
        await task

    async def test_new_thinking_relayed_after_resume(self, tmp_path):
        """Genuinely different thinking in round 2 should be sent."""
        bus = MessageBus()
        mgr = ChannelManager(bus, media_dir=tmp_path)
        mgr.register(_StubChannel())

        channel = mgr.get_channel("stub")
        assert channel is not None
        channel.send_thinking_message = AsyncMock()

        thinking_r1 = "Initial plan. " * 20
        thinking_r2 = "Revised plan. " * 20
        stream_calls = 0

        async def _fake_stream(_request):
            nonlocal stream_calls
            stream_calls += 1
            if stream_calls == 1:
                yield {"type": "thinking", "content": thinking_r1}
                yield {
                    "type": "ask_user",
                    "interrupt_id": "ask-1",
                    "tool_call_id": "tc-1",
                    "questions": [{"question": "Continue?"}],
                }
                return

            yield {"type": "thinking", "content": thinking_r2}
            yield {"type": "text", "content": "final answer"}
            yield {"type": "done", "content": "final answer"}

        consumer = InboundConsumer(
            bus=bus,
            manager=mgr,
            agent=MagicMock(),
            thread_id="",
            workspace=Workspace("/tmp/channel-project"),
            graph_gateway=FakeGraphGateway(stream=_fake_stream),
            max_concurrent=2,
            max_pending=10,
            inference_timeout=5.0,
            drain_timeout=1.0,
            send_thinking=True,
        )
        consumer._resolve_ask_user = AsyncMock(  # type: ignore[method-assign]
            return_value={"answers": ["yes"], "status": "answered"}
        )

        await bus.publish_inbound(
            BusInbound(
                channel="stub",
                sender_id="u1",
                chat_id="c1",
                content="analyze papers",
            )
        )

        task = asyncio.create_task(consumer.run())
        outbound = await asyncio.wait_for(bus.consume_outbound(), timeout=5.0)

        assert outbound.content == "final answer"
        assert channel.send_thinking_message.await_count == 2
        call1 = channel.send_thinking_message.await_args_list[0]
        call2 = channel.send_thinking_message.await_args_list[1]
        assert call1.args[1] == thinking_r1.rstrip()
        assert call2.args[1] == thinking_r2.rstrip()

        await consumer.stop()
        await task

    async def test_no_response_fallback_when_both_empty(self, tmp_path):
        """When both final_content and subagent_text are empty, 'No response' is used."""
        events = [
            {"type": "done", "content": ""},
        ]
        consumer, bus = _make_consumer(events, media_dir=tmp_path)

        msg = BusInbound(
            channel="stub",
            sender_id="u1",
            chat_id="c1",
            content="test",
        )
        await bus.publish_inbound(msg)

        task = asyncio.create_task(consumer.run())
        outbound = await asyncio.wait_for(bus.consume_outbound(), timeout=5.0)

        assert outbound.content == "No response"

        await consumer.stop()
        await task

    async def test_done_content_overrides_subagent_text(self, tmp_path):
        """Done event with content takes priority over sub-agent text buffer."""
        events = [
            {
                "type": "subagent_text",
                "subagent": "research",
                "instance_id": "task:research",
                "content": "Sub-agent work.",
            },
            {"type": "done", "content": "Final summary from done event."},
        ]
        consumer, bus = _make_consumer(events, media_dir=tmp_path)

        msg = BusInbound(
            channel="stub",
            sender_id="u1",
            chat_id="c1",
            content="test",
        )
        await bus.publish_inbound(msg)

        task = asyncio.create_task(consumer.run())
        outbound = await asyncio.wait_for(bus.consume_outbound(), timeout=5.0)

        assert outbound.content == "Final summary from done event."

        await consumer.stop()
        await task


# ═══════════════════════════════════════════════════════════════════
# 3b. _join_subagent_text helper
# ═══════════════════════════════════════════════════════════════════


class TestJoinSubagentText:
    """Unit tests for the _join_subagent_text helper."""

    def test_multiple_agents_with_prefix(self):
        """Multiple sub-agents: each section gets [name]: prefix."""
        buffers = {
            "research": ("research", ["Paper A is relevant."]),
            "analysis": ("analysis", ["Metric X is high."]),
        }
        result = _join_subagent_text(buffers)
        assert "[research]: Paper A is relevant." in result
        assert "[analysis]: Metric X is high." in result
        assert "\n\n" in result

    def test_single_agent_empty_chunks(self):
        """Single agent with empty chunks returns empty string."""
        buffers = {"agent": ("agent", [""])}
        assert _join_subagent_text(buffers) == ""

    def test_multiple_agents_preserves_order(self):
        """Agent sections appear in insertion order."""
        buffers = {
            "beta-key": ("beta", ["B"]),
            "alpha-key": ("alpha", ["A"]),
            "gamma-key": ("gamma", ["G"]),
        }
        result = _join_subagent_text(buffers)
        beta_pos = result.index("[beta]")
        alpha_pos = result.index("[alpha]")
        gamma_pos = result.index("[gamma]")
        assert beta_pos < alpha_pos < gamma_pos


# ═══════════════════════════════════════════════════════════════════
# 3c. InboundConsumer — parallel sub-agent grouping
# ═══════════════════════════════════════════════════════════════════


class TestConsumerParallelSubagentFallback:
    """Consumer should group parallel sub-agent text by agent name."""

    async def test_parallel_agents_grouped_with_attribution(self, tmp_path):
        """Multiple sub-agents produce grouped, attributed output."""
        events = [
            {
                "type": "subagent_text",
                "subagent": "research",
                "instance_id": "task:research",
                "content": "Found papers.",
            },
            {
                "type": "subagent_text",
                "subagent": "analysis",
                "instance_id": "task:analysis",
                "content": "Metric is high.",
            },
            {
                "type": "subagent_text",
                "subagent": "research",
                "instance_id": "task:research",
                "content": " Key insight.",
            },
            {"type": "done", "content": ""},
        ]
        consumer, bus = _make_consumer(events, media_dir=tmp_path)

        msg = BusInbound(
            channel="stub",
            sender_id="u1",
            chat_id="c1",
            content="test",
        )
        await bus.publish_inbound(msg)

        task = asyncio.create_task(consumer.run())
        outbound = await asyncio.wait_for(bus.consume_outbound(), timeout=5.0)

        assert "[research]: Found papers. Key insight." in outbound.content
        assert "[analysis]: Metric is high." in outbound.content

        await consumer.stop()
        await task


class TestConsumerSameNameInterleaved:
    """Two instances of the same agent type with interleaved chunks."""

    async def test_same_name_interleaved_chunks_separated_by_instance_id(
        self, tmp_path
    ):
        """Two research-agent instances with different instance_ids are properly separated.

        With the instance_id fix, chunks are keyed by instance_id so
        each instance's text is buffered independently and labelled
        with numbered suffixes.
        """
        events = [
            {
                "type": "subagent_text",
                "subagent": "research-agent",
                "instance_id": "inst-1",
                "content": "Instance-1 sentence A.",
            },
            {
                "type": "subagent_text",
                "subagent": "research-agent",
                "instance_id": "inst-2",
                "content": "Instance-2 sentence X.",
            },
            {
                "type": "subagent_text",
                "subagent": "research-agent",
                "instance_id": "inst-1",
                "content": " Instance-1 sentence B.",
            },
            {
                "type": "subagent_text",
                "subagent": "research-agent",
                "instance_id": "inst-2",
                "content": " Instance-2 sentence Y.",
            },
            {"type": "done", "content": ""},
        ]
        consumer, bus = _make_consumer(events, media_dir=tmp_path)

        msg = BusInbound(
            channel="stub",
            sender_id="u1",
            chat_id="c1",
            content="test",
        )
        await bus.publish_inbound(msg)

        task = asyncio.create_task(consumer.run())
        outbound = await asyncio.wait_for(bus.consume_outbound(), timeout=5.0)

        # Fixed: instances are now properly separated with numbered labels
        assert (
            "[research-agent #1]: Instance-1 sentence A. Instance-1 sentence B."
            in outbound.content
        )
        assert (
            "[research-agent #2]: Instance-2 sentence X. Instance-2 sentence Y."
            in outbound.content
        )

        await consumer.stop()
        await task
