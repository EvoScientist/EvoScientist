"""Tests for bus-mode queue bridge (_bus_inbound_consumer).

The consumer no longer calls the agent directly.  Instead it enqueues a
``ChannelMessage`` on a thread-safe queue and waits for the main CLI
thread to set a response via ``_set_channel_response()``.
"""

import asyncio
from contextlib import asynccontextmanager, suppress

import pytest

from EvoScientist.channels.base import RawIncoming
from EvoScientist.channels.bus.events import InboundMessage
from EvoScientist.channels.bus.message_bus import MessageBus
from EvoScientist.channels.capabilities import ChannelCapabilities
from EvoScientist.channels.channel_manager import ChannelManager
from EvoScientist.channels.consumer import (
    BUSY_THREAD_GAVE_UP_NOTICE,
    BUSY_THREAD_WAIT_NOTICE,
    READY_QUEUE_FULL_NOTICE,
    RESUME_WAIT_NOTICE,
)
from EvoScientist.channels.interaction import APPROVED_FEEDBACK
from tests.fakes.common import (
    FakeGraphGateway,
    StubChannel,
    interrupt_event,
    no_config_rule,
    stub_consumer,
)
from tests.fakes.common import QueueFakeChannel as FakeChannel


def _drain_queue(q):
    """Drain a queue.Queue before a test to avoid cross-test leaks."""
    while not q.empty():
        try:
            q.get_nowait()
        except Exception:
            break


@pytest.fixture(autouse=True)
def clean_channel_state():
    """Reset shared channel bridge state before and after each test."""
    from EvoScientist.cli import channel as channel_mod
    from EvoScientist.cli.channel import _message_queue

    def _reset() -> None:
        _drain_queue(_message_queue)
        with channel_mod._response_lock:
            channel_mod._pending_responses.clear()
        with channel_mod._channel_request_lock:
            channel_mod._channel_requests.clear()
            channel_mod._session_requests.clear()
            channel_mod._cancelled_channel_messages.clear()
        channel_mod._reply_registry.clear()
        channel_mod._approval_policy.clear_sessions()

    _reset()
    yield
    _reset()


class GroupChannel(StubChannel):
    capabilities = ChannelCapabilities(groups=True, mentions=True)
    _mention_pattern = r"@bot"

    async def incoming(self, text, chat="c1"):
        mentioned = text.startswith("@bot")
        return await self._build_inbound_async(
            RawIncoming(
                sender_id="u1" if mentioned else "u2",
                chat_id=chat,
                text=text,
                is_group=True,
                was_mentioned=mentioned,
            )
        )


@pytest.mark.parametrize("reply", ["1", "/stop"])
async def test_group_history_survives_prompt_reply(workspace, monkeypatch, reply):
    no_config_rule(monkeypatch)

    async def stream(request):
        if len(gateway.requests) == 1:
            yield interrupt_event(1)
        else:
            yield {"type": "done", "content": "ok"}

    gateway = FakeGraphGateway(stream=stream)
    consumer = stub_consumer(workspace, gateway, max_concurrent=2)
    ch = GroupChannel()
    ch.set_bus(consumer.bus)
    ch.initial_debounce = 0

    async def receive():
        return (
            await asyncio.wait_for(consumer.bus.consume_outbound(), timeout=5)
        ).content

    task = asyncio.create_task(consumer.run())
    try:
        assert await ch.incoming("@bot") is None
        await ch.queue_message(await ch.incoming("@bot run"))
        assert "Approval Required" in await receive()
        assert await ch.incoming("lunch?") is None
        mention = await ch.incoming("@bot")
        duplicate = await ch.incoming("@bot")
        assert mention is not None
        assert duplicate is not None
        assert mention.content == ""

        # A bare mention waits for its own turn. Only the typed reply
        # should reach the approval prompt that currently holds the chat.
        await consumer.bus.publish_inbound(mention)
        await ch.queue_message(await ch.incoming(f"@bot {reply}"))
        if reply == "1":
            assert await receive() == APPROVED_FEEDBACK
            assert await receive() == "ok"
            assert gateway.requests[1].message.resume["i1"]["decisions"] == [
                {"type": "approve"}
            ]
        assert await receive() == "ok"
        prompt = gateway.requests[-1].message
        assert prompt.startswith("[from: u1] [Chat messages since your last reply")
        assert "[from: u2] lunch?" in prompt

        # The first mention has already claimed the duplicate's history.
        turns = len(gateway.requests)
        await consumer.bus.publish_inbound(duplicate)
        await ch.queue_message(await ch.incoming("@bot next"))
        assert await receive() == "ok"
        assert [r.message for r in gateway.requests[turns:]] == ["[from: u1] next"]
    finally:
        await consumer.stop()
        await task


async def test_full_ready_queue_gives_other_chat_a_turn(workspace):
    started = asyncio.Event()
    ready = asyncio.Event()

    async def stream(request):
        if request.message == "first":
            started.set()
            await ready.wait()
        yield {"type": "done", "content": request.message}

    def received(msg):
        if msg.chat_id == "b":
            ready.set()

    consumer = stub_consumer(
        workspace,
        FakeGraphGateway(stream=stream),
        max_concurrent=1,
        max_pending=1,
        on_message_received=received,
    )
    bus = consumer.bus
    task = asyncio.create_task(consumer.run())
    try:
        async with asyncio.timeout(5):
            for chat, text in [("a", "first"), ("a", "follow-up"), ("b", "other")]:
                await bus.publish_inbound(
                    InboundMessage(
                        channel="stub", sender_id="u", chat_id=chat, content=text
                    )
                )
                if text == "first":
                    await started.wait()
            replies = [(await bus.consume_outbound()).content for _ in range(3)]
            assert replies == ["first", "other", "follow-up"]
    finally:
        ready.set()
        await consumer.stop()
        await task


@asynccontextmanager
async def _chats(consumer):
    async def send(text, chat="first"):
        await consumer.bus.publish_inbound(
            InboundMessage(channel="stub", sender_id="u", chat_id=chat, content=text)
        )

    async def receive():
        return (await consumer.bus.consume_outbound()).content

    task = asyncio.create_task(consumer.run())
    try:
        async with asyncio.timeout(5):
            yield send, receive
    finally:
        await consumer.stop()
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.parametrize("phase", ["feedback", "status", "notice"])
async def test_stop_before_sending_the_resume(workspace, monkeypatch, phase):
    no_config_rule(monkeypatch)
    waiting = asyncio.Event()

    async def stream(request):
        yield interrupt_event(1)

    async def read_status(target, thread_id, *, timeout):
        waiting.set()
        await asyncio.Event().wait()

    gateway = FakeGraphGateway(stream=stream)
    gateway.idle = False
    consumer = stub_consumer(workspace, gateway)
    if phase == "status":
        monkeypatch.setattr(gateway, "wait_until_idle", read_status)
    else:
        publish = consumer.bus.publish_outbound
        blocked = APPROVED_FEEDBACK if phase == "feedback" else RESUME_WAIT_NOTICE

        async def send_notice(msg):
            if msg.content == blocked:
                waiting.set()
                await asyncio.Event().wait()
            await publish(msg)

        monkeypatch.setattr(consumer.bus, "publish_outbound", send_notice)

    async with _chats(consumer) as (send, receive):
        await send("start")
        assert "Approval Required" in await receive()
        await send("1")
        await waiting.wait()
        await send("/stop")
        if phase != "feedback":
            assert await receive() == APPROVED_FEEDBACK
        assert await receive() == "Stop requested."
        assert gateway.cancelled == [gateway.requests[0].thread_id]
        assert len(gateway.requests) == 1


@pytest.mark.parametrize("reply", ["1", "blue"])
async def test_stop_right_behind_a_reply(workspace, monkeypatch, reply):
    no_config_rule(monkeypatch)

    async def stream(request):
        if reply == "blue":
            yield {
                "type": "ask_user",
                "interrupt_id": "q1",
                "questions": [{"question": "Which color?"}],
            }
        else:
            yield interrupt_event(1)

    gateway = FakeGraphGateway(stream=stream)
    consumer = stub_consumer(workspace, gateway)
    async with _chats(consumer) as (send, receive):
        await send("start")
        await receive()
        await send(reply)
        await send("/stop")
        while await receive() != "Stop requested.":
            pass
        assert gateway.cancelled == [gateway.requests[0].thread_id]
        gateway.idle = False
        await send("again")
        await receive()
        await send(reply)
        while await receive() != RESUME_WAIT_NOTICE:
            pass
        texts = [r.message for r in gateway.requests if isinstance(r.message, str)]
        assert texts == ["start", "again"]


async def test_early_stop_stays_an_ordinary_follow_up(workspace, monkeypatch):
    no_config_rule(monkeypatch)
    received = asyncio.Event()

    async def stream(request):
        if request.message == "start":
            await received.wait()
            yield interrupt_event(1)
        else:
            yield {
                "type": "done",
                "content": "/stop" if request.message == "/stop" else "resumed",
            }

    gateway = FakeGraphGateway(stream=stream)
    gateway.idle = False
    consumer = stub_consumer(
        workspace,
        gateway,
        on_message_received=lambda msg: (
            received.set() if msg.content == "/stop" else None
        ),
    )
    async with _chats(consumer) as (send, receive):
        await send("start")
        await send("/stop")
        assert "Approval Required" in await receive()
        await send("1")
        assert await receive() == APPROVED_FEEDBACK
        assert await receive() == RESUME_WAIT_NOTICE
        assert await receive() == "resumed"
        assert await receive() == "/stop"
        assert not gateway.cancelled


@pytest.mark.parametrize("busy_retry", [False, True], ids=["resume", "busy-retry"])
async def test_wait_shares_the_only_slot_and_reacquires_it(
    workspace, monkeypatch, busy_retry
):
    from EvoScientist.gateway import ThreadBusyError

    no_config_rule(monkeypatch)
    other_running = asyncio.Event()
    ready = asyncio.Event()
    release = asyncio.Event()

    async def stream(request):
        if request.message == "other":
            other_running.set()
            await release.wait()
            yield {"type": "done", "content": "other"}
        elif len(gateway.requests) == 1:
            if busy_retry:
                raise ThreadBusyError("busy")
            yield interrupt_event(1)
        else:
            await other_running.wait()
            ready.set()
            yield {"type": "done", "content": "resumed"}

    async def status(target, thread_id, *, timeout):
        if not busy_retry:
            return False
        await other_running.wait()
        ready.set()
        return True

    gateway = FakeGraphGateway(stream=stream)
    monkeypatch.setattr(gateway, "wait_until_idle", status)
    consumer = stub_consumer(workspace, gateway, max_concurrent=1)
    async with _chats(consumer) as (send, receive):
        await send("start")
        if busy_retry:
            assert await receive() == BUSY_THREAD_WAIT_NOTICE
        else:
            assert "Approval Required" in await receive()
            await send("1")
            assert await receive() == APPROVED_FEEDBACK
            assert await receive() == RESUME_WAIT_NOTICE
        await send("other", "second")
        await ready.wait()
        # The answer is ready but the second chat still owns the only slot.
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(receive(), 0.1)
        release.set()
        assert await receive() == "other"
        assert await receive() == "resumed"


@pytest.fixture
def queued_answer(monkeypatch):
    no_config_rule(monkeypatch)
    started = asyncio.Event()
    closed = asyncio.Event()

    async def stream(request):
        if request.message == "start":
            yield interrupt_event(1)
        elif not isinstance(request.message, str):
            try:
                started.set()
                await asyncio.Event().wait()
            finally:
                closed.set()
        else:
            yield {"type": "done", "content": request.message}

    gateway = FakeGraphGateway(stream=stream)
    gateway.idle = False
    return gateway, started, closed


async def _approve(send, receive, started):
    await send("start")
    assert "Approval Required" in await receive()
    await send("1")
    assert await receive() == APPROVED_FEEDBACK
    await started.wait()


@pytest.mark.parametrize("confirmed", [True, False])
async def test_stop_while_queued_preserves_follow_ups(
    workspace, monkeypatch, queued_answer, confirmed
):
    from EvoScientist.backends import STOP_UNCONFIRMED

    gateway, started, closed = queued_answer
    gateway.stop_confirmed = confirmed
    cancel, cancelling, release = gateway.cancel, asyncio.Event(), asyncio.Event()

    async def slow_cancel(target, thread_id):
        cancelling.set()
        await release.wait()
        return await cancel(target, thread_id)

    monkeypatch.setattr(gateway, "cancel", slow_cancel)
    consumer = stub_consumer(workspace, gateway, max_concurrent=1, max_pending=2)
    async with _chats(consumer) as (send, receive):
        await _approve(send, receive, started)
        assert await receive() == RESUME_WAIT_NOTICE
        await send("one")
        assert await receive() == BUSY_THREAD_WAIT_NOTICE
        await send("two")
        assert await receive() == BUSY_THREAD_WAIT_NOTICE
        await send("other", "second")
        assert await receive() == "other"
        await send("/stop")
        await cancelling.wait()
        await send("/stop")
        await send("overflow")
        assert await receive() == BUSY_THREAD_GAVE_UP_NOTICE
        release.set()
        assert await receive() == ("Stop requested." if confirmed else STOP_UNCONFIRMED)
        assert closed.is_set()
        assert gateway.cancelled == [gateway.requests[0].thread_id]
        assert [await receive(), await receive()] == ["one", "two"]
        assert [r.message for r in gateway.requests[2:]] == ["other", "one", "two"]
        await send("/stop")
        assert await receive() == "/stop"


@pytest.mark.parametrize("limit", ["full", "held", "backlog"])
async def test_stop_reaches_queued_answer_while_notices_are_blocked(
    workspace, queued_answer, limit
):
    gateway, started, closed = queued_answer
    consumer = stub_consumer(workspace, gateway, max_concurrent=1, max_pending=1)
    consumer.bus.outbound = asyncio.Queue(maxsize=1)
    async with _chats(consumer) as (send, receive):
        await _approve(send, receive, started)
        # Leave the wait notice in the only outbound slot until /stop closes the stream.
        if limit == "full":
            await send("other", "second")
            for chat in ("third", "fourth", "fifth"):
                await send("overflow", chat)
            notices = [READY_QUEUE_FULL_NOTICE] * 3
        else:
            await send("one")
            notices = [BUSY_THREAD_WAIT_NOTICE]
            if limit == "backlog":
                await send("overflow")
                await send("overflow again")
                notices.extend([BUSY_THREAD_GAVE_UP_NOTICE] * 2)
        await send("/stop")
        await closed.wait()
        assert await receive() == RESUME_WAIT_NOTICE
        replies = [await receive() for _ in range(len(notices) + 2)]
        for notice in notices:
            replies.remove(notice)
        if limit == "full":
            assert sorted(replies) == ["Stop requested.", "other"]
            await send("retry", "third")
            assert await receive() == "retry"
        else:
            assert replies == ["Stop requested.", "one"]


async def test_group_history_debounce_includes_chatter_between_mentions():
    bus = MessageBus()
    ch = GroupChannel()
    ch.set_bus(bus)
    assert await ch.incoming("before") is None
    await ch.queue_message(await ch.incoming("@bot a"))
    assert await ch.incoming("between") is None
    await ch.queue_message(await ch.incoming("@bot b"))
    await ch.stop()

    assert bus.inbound_size == 1
    prompt = (await bus.consume_inbound()).agent_content
    assert "[from: u2] before" in prompt
    assert "[from: u2] between" in prompt
    assert prompt.endswith("\na\nb")


async def test_group_history_bare_mention_does_not_absorb_another_chat():
    bus = MessageBus()
    ch = GroupChannel()
    ch.set_bus(bus)
    await ch.incoming("first group")
    await ch.queue_message(await ch.incoming("@bot"))
    await ch.queue_message(await ch.incoming("@bot separate", chat="c2"))
    # Roll the live buffer over before the queued mention reaches the agent.
    for i in range(50):
        await ch.incoming(f"later {i}")
    await ch.stop()

    assert bus.inbound_size == 2
    first, second = await bus.consume_inbound(), await bus.consume_inbound()
    assert first.chat_id == "c1"
    assert first.content == ""
    assert "[from: u2] first group" in first.agent_content
    assert (second.chat_id, second.agent_content) == ("c2", "separate")


async def test_group_history_only_reaches_the_next_prompt(tmp_path):
    from EvoScientist.cli import channel

    bus = MessageBus()
    manager = ChannelManager(bus, media_dir=tmp_path)
    ch = GroupChannel()
    manager.register(ch)
    ch.initial_debounce = 0
    task = asyncio.create_task(channel._bus_inbound_consumer(bus, manager))

    async def dispatch(message):
        await ch.queue_message(message)
        queued = await asyncio.to_thread(channel._message_queue.get, True, 2)
        channel._set_channel_response(queued.msg_id, "ok")
        await asyncio.wait_for(bus.consume_outbound(), timeout=2)
        return queued.content

    try:
        assert await ch.incoming("other group", chat="c2") is None
        assert await ch.incoming("before") is None
        assert await dispatch(await ch.incoming("@bot /new")) == "/new"
        pending = channel._reply_registry.register("stub:c1")
        prompt = await ch.incoming("@bot")
        duplicate = await ch.incoming("@bot")
        assert prompt is not None
        assert duplicate is not None
        assert await ch.incoming("after") is None
        first = await dispatch(prompt)
        assert not pending.done()
        await ch.queue_message(await ch.incoming("@bot 1"))
        assert (await asyncio.wait_for(pending, timeout=2)).content == "1"
        assert "[from: u2] before" in first
        assert "after" not in first
        assert "other group" not in first
        await bus.publish_inbound(duplicate)
        second = await dispatch(await ch.incoming("@bot continue"))
        assert "[from: u2] after" in second
        assert "before" not in second
        assert await dispatch(await ch.incoming("@bot done")) == "done"
    finally:
        task.cancel()
        await task


class TestBusInboundConsumer:
    """Test the _bus_inbound_consumer queue bridge."""

    async def test_already_sent_sentinel_suppresses_reply(self, tmp_path):
        """A command whose output already reached the channel must not get a
        second "Command executed" style reply from the consumer."""
        from EvoScientist.cli.channel import (
            COMMAND_OUTPUT_ALREADY_SENT,
            _bus_inbound_consumer,
            _message_queue,
            _set_channel_response,
        )

        _drain_queue(_message_queue)

        bus = MessageBus()
        manager = ChannelManager(bus, media_dir=tmp_path)
        ch = FakeChannel()
        manager.register(ch)

        consumer = asyncio.create_task(_bus_inbound_consumer(bus, manager))

        await bus.publish_inbound(
            InboundMessage(
                channel="fake",
                sender_id="user1",
                chat_id="chat1",
                content="/help",
            )
        )

        for _ in range(20):
            if not _message_queue.empty():
                break
            await asyncio.sleep(0.05)

        msg = _message_queue.get_nowait()
        _set_channel_response(msg.msg_id, COMMAND_OUTPUT_ALREADY_SENT)

        # Nothing must be published for this message.
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(bus.consume_outbound(), timeout=0.5)
        assert manager.get_stats()["message_counts"]["fake"]["sent"] == 1

        consumer.cancel()
        try:
            await consumer
        except asyncio.CancelledError:
            pass

    async def test_no_response_fallback(self, tmp_path):
        """Empty response is replaced with 'No response' fallback."""
        from EvoScientist.cli.channel import (
            _bus_inbound_consumer,
            _message_queue,
            _set_channel_response,
        )

        _drain_queue(_message_queue)

        bus = MessageBus()
        manager = ChannelManager(bus, media_dir=tmp_path)
        ch = FakeChannel()
        manager.register(ch)

        consumer = asyncio.create_task(_bus_inbound_consumer(bus, manager))

        await bus.publish_inbound(
            InboundMessage(
                channel="fake",
                sender_id="user1",
                chat_id="chat1",
                content="test",
            )
        )

        for _ in range(20):
            if not _message_queue.empty():
                break
            await asyncio.sleep(0.05)

        msg = _message_queue.get_nowait()
        # Set empty response — falsy, so consumer falls back to "No response"
        _set_channel_response(msg.msg_id, "")

        outbound = await asyncio.wait_for(
            bus.consume_outbound(),
            timeout=2.0,
        )
        assert outbound.content == "No response"

        consumer.cancel()
        try:
            await consumer
        except asyncio.CancelledError:
            pass

    async def test_late_response_after_timeout_still_publishes(
        self, monkeypatch, tmp_path
    ):
        """A response that arrives after the bridge timeout is still forwarded."""
        from EvoScientist.cli import channel as channel_mod
        from EvoScientist.cli.channel import (
            _bus_inbound_consumer,
            _message_queue,
            _set_channel_response,
        )

        monkeypatch.setattr(channel_mod, "_RESPONSE_TIMEOUT", 0.05)
        monkeypatch.setattr(channel_mod, "_LATE_RESPONSE_TIMEOUT", 1.0)

        _drain_queue(_message_queue)

        bus = MessageBus()
        manager = ChannelManager(bus, media_dir=tmp_path)
        ch = FakeChannel()
        manager.register(ch)

        consumer = asyncio.create_task(_bus_inbound_consumer(bus, manager))

        await bus.publish_inbound(
            InboundMessage(
                channel="fake",
                sender_id="user1",
                chat_id="chat1",
                content="slow request",
                message_id="msg-123",
            )
        )

        for _ in range(20):
            if not _message_queue.empty():
                break
            await asyncio.sleep(0.05)

        msg = _message_queue.get_nowait()

        notice = await asyncio.wait_for(
            bus.consume_outbound(),
            timeout=1.0,
        )
        assert "Still working on it" in notice.content
        assert notice.reply_to == "msg-123"

        _set_channel_response(msg.msg_id, "final answer")

        outbound = await asyncio.wait_for(
            bus.consume_outbound(),
            timeout=1.0,
        )
        assert outbound.content == "final answer"
        assert outbound.reply_to == "msg-123"

        consumer.cancel()
        try:
            await consumer
        except asyncio.CancelledError:
            pass

    async def test_late_timeout_keeps_active_request_cancellable(
        self, monkeypatch, tmp_path
    ):
        """Late timeout must not discard an active request's cancel scope."""
        from EvoScientist.cli import channel as channel_mod
        from EvoScientist.cli.channel import (
            _channel_message_cancel_scope,
            _channel_request_state,
            _claim_channel_request,
            _handle_bus_message,
            _message_queue,
        )
        from EvoScientist.stream import display as display_mod

        monkeypatch.setattr(channel_mod, "_RESPONSE_TIMEOUT", 0.05)
        monkeypatch.setattr(channel_mod, "_LATE_RESPONSE_TIMEOUT", 0.05)

        bus = MessageBus()
        manager = ChannelManager(bus, media_dir=tmp_path)
        ch = FakeChannel()
        manager.register(ch)

        task = asyncio.create_task(
            _handle_bus_message(
                bus,
                manager,
                InboundMessage(
                    channel="fake",
                    sender_id="user1",
                    chat_id="chat1",
                    content="still running",
                    message_id="msg-active",
                ),
            )
        )

        queued = None
        for _ in range(20):
            with _message_queue.mutex:
                queued = _message_queue.queue[0] if _message_queue.queue else None
            if queued is not None:
                break
            await asyncio.sleep(0.05)

        assert queued is not None
        assert _claim_channel_request(queued) is True

        notice = await asyncio.wait_for(bus.consume_outbound(), timeout=1.0)
        assert "Still working on it" in notice.content

        await task

        assert _channel_request_state(queued.msg_id) == "active"
        cancel_scope = _channel_message_cancel_scope(queued)
        assert not display_mod.is_stream_cancel_requested(cancel_scope)

        await _handle_bus_message(
            bus,
            manager,
            InboundMessage(
                channel="fake",
                sender_id="user1",
                chat_id="chat1",
                content="/stop",
                message_id="msg-stop-active",
            ),
        )

        ack = await asyncio.wait_for(bus.consume_outbound(), timeout=1.0)
        assert ack.content == "Stop requested."
        assert ack.reply_to == "msg-stop-active"
        assert display_mod.is_stream_cancel_requested(cancel_scope)

    async def test_cancelled_wait_cleans_pending_response(self, tmp_path):
        """Cancelling a pending bus message should not leak its response slot."""
        from EvoScientist.cli import channel as channel_mod
        from EvoScientist.cli.channel import _handle_bus_message, _message_queue

        bus = MessageBus()
        manager = ChannelManager(bus, media_dir=tmp_path)
        ch = FakeChannel()
        manager.register(ch)

        task = asyncio.create_task(
            _handle_bus_message(
                bus,
                manager,
                InboundMessage(
                    channel="fake",
                    sender_id="user1",
                    chat_id="chat1",
                    content="cancel me",
                    is_group=True,
                ),
            )
        )

        for _ in range(20):
            if not _message_queue.empty():
                break
            await asyncio.sleep(0.05)

        queued = _message_queue.get_nowait()
        assert queued.is_group
        with channel_mod._response_lock:
            assert queued.msg_id in channel_mod._pending_responses

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        with channel_mod._response_lock:
            assert queued.msg_id not in channel_mod._pending_responses

    async def test_consumer_shutdown_cleans_pending_response(self, tmp_path):
        """Stopping the consumer should cancel late waits and clear state."""
        from EvoScientist.cli import channel as channel_mod
        from EvoScientist.cli.channel import _bus_inbound_consumer, _message_queue

        bus = MessageBus()
        manager = ChannelManager(bus, media_dir=tmp_path)
        ch = FakeChannel()
        manager.register(ch)

        consumer = asyncio.create_task(_bus_inbound_consumer(bus, manager))

        await bus.publish_inbound(
            InboundMessage(
                channel="fake",
                sender_id="user1",
                chat_id="chat1",
                content="slow shutdown",
            )
        )

        for _ in range(20):
            if not _message_queue.empty():
                break
            await asyncio.sleep(0.05)

        queued = _message_queue.get_nowait()
        with channel_mod._response_lock:
            assert queued.msg_id in channel_mod._pending_responses

        consumer.cancel()
        await consumer

        with channel_mod._response_lock:
            assert queued.msg_id not in channel_mod._pending_responses

    async def test_stop_during_hitl_wait_releases_wait_and_acks(self, tmp_path):
        """`/stop` should wake a pending interaction wait and publish an ack.

        The bus consumer delivers ``/stop`` into the reply registry (so the
        blocking engine unwinds) AND acks with "Stopped." — the registry
        interception sits ahead of normal enqueue, so the message never
        becomes a fresh agent turn.
        """
        from EvoScientist.cli import channel as channel_mod
        from EvoScientist.cli.channel import _bus_inbound_consumer, _message_queue

        bus = MessageBus()
        manager = ChannelManager(bus, media_dir=tmp_path)
        ch = FakeChannel()
        manager.register(ch)

        # Simulate a HITL/ask_user prompt waiting for this chat's reply.
        reply_fut = asyncio.ensure_future(
            channel_mod._reply_registry.wait_event("fake:chat1", timeout=5.0)
        )
        await asyncio.sleep(0.01)  # let the wait register

        consumer = asyncio.create_task(_bus_inbound_consumer(bus, manager))

        await bus.publish_inbound(
            InboundMessage(
                channel="fake",
                sender_id="user1",
                chat_id="chat1",
                content="/stop",
                message_id="m-stop-1",
            )
        )

        # The pending wait receives "/stop" (engine will treat it as cancel).
        released = await asyncio.wait_for(reply_fut, timeout=2.0)
        assert released.content == "/stop"

        outbound = await asyncio.wait_for(bus.consume_outbound(), timeout=2.0)
        assert outbound.content == "Stopped."
        assert outbound.reply_to == "m-stop-1"
        assert _message_queue.empty()

        consumer.cancel()
        try:
            await consumer
        except asyncio.CancelledError:
            pass

    async def test_stop_cancels_queued_request_before_main_thread_processes_it(
        self, tmp_path
    ):
        """`/stop` should cancel a queued request instead of only acking."""
        from EvoScientist.cli import channel as channel_mod
        from EvoScientist.cli.channel import (
            _claim_or_complete_channel_request,
            _handle_bus_message,
            _message_queue,
        )

        bus = MessageBus()
        manager = ChannelManager(bus, media_dir=tmp_path)
        ch = FakeChannel()
        manager.register(ch)

        task = asyncio.create_task(
            _handle_bus_message(
                bus,
                manager,
                InboundMessage(
                    channel="fake",
                    sender_id="user1",
                    chat_id="chat1",
                    content="please work",
                    message_id="m-work-1",
                ),
            )
        )

        queued = None
        for _ in range(20):
            with _message_queue.mutex:
                queued = _message_queue.queue[0] if _message_queue.queue else None
            if queued is not None:
                break
            await asyncio.sleep(0.05)

        assert queued is not None
        with channel_mod._response_lock:
            assert queued.msg_id in channel_mod._pending_responses

        await _handle_bus_message(
            bus,
            manager,
            InboundMessage(
                channel="fake",
                sender_id="user1",
                chat_id="chat1",
                content="/stop",
                message_id="m-stop-2",
            ),
        )

        with pytest.raises(asyncio.CancelledError):
            await task

        skipped = _message_queue.get_nowait()
        assert skipped.msg_id == queued.msg_id
        assert _claim_or_complete_channel_request(skipped) is False

        with channel_mod._response_lock:
            assert queued.msg_id not in channel_mod._pending_responses
        with channel_mod._channel_request_lock:
            assert queued.msg_id not in channel_mod._channel_requests
            assert queued.msg_id not in channel_mod._cancelled_channel_messages
            assert "fake:chat1" not in channel_mod._session_requests

        outbound = await asyncio.wait_for(bus.consume_outbound(), timeout=2.0)
        assert outbound.content == "Stopped."
        assert outbound.reply_to == "m-stop-2"
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(bus.consume_outbound(), timeout=0.2)

    async def test_stop_leaves_resolved_response_available_for_delivery(self):
        """`/stop` must not steal a response whose waiter already resolved."""
        from EvoScientist.cli import channel as channel_mod
        from EvoScientist.cli.channel import (
            ChannelMessage,
            _cancel_channel_session,
            _claim_channel_request,
            _complete_channel_request,
            _enqueue_channel_message,
            _pop_channel_response,
            _set_channel_response,
        )

        msg = ChannelMessage(
            msg_id="msg-resolved",
            content="already answered",
            sender="user1",
            channel_type="fake",
            metadata={},
            channel_ref=None,
            bus_ref=None,
            chat_id="chat1",
            message_id="m-resolved",
        )

        waiter = _enqueue_channel_message(msg)
        assert _claim_channel_request(msg) is True

        _set_channel_response(msg.msg_id, "final answer")
        assert await asyncio.wait_for(asyncio.shield(waiter), timeout=1.0) == (
            "final answer"
        )

        cancelled_count, active_count = _cancel_channel_session("fake", "chat1")
        assert cancelled_count == 0
        assert active_count == 0

        with channel_mod._response_lock:
            assert msg.msg_id in channel_mod._pending_responses
        with channel_mod._channel_request_lock:
            assert msg.msg_id not in channel_mod._cancelled_channel_messages

        assert _pop_channel_response(msg.msg_id) == "final answer"
        _complete_channel_request(msg.msg_id)

    async def test_channel_message_carries_metadata(self, tmp_path):
        """InboundMessage -> queue -> response -> OutboundMessage round trip
        keeps sender, chat, metadata and message id, and counts both ends."""
        from EvoScientist.cli.channel import (
            _bus_inbound_consumer,
            _message_queue,
            _set_channel_response,
        )

        _drain_queue(_message_queue)

        bus = MessageBus()
        manager = ChannelManager(bus, media_dir=tmp_path)
        ch = FakeChannel()
        manager.register(ch)

        consumer = asyncio.create_task(_bus_inbound_consumer(bus, manager))

        await bus.publish_inbound(
            InboundMessage(
                channel="fake",
                sender_id="user1",
                chat_id="chat1",
                content="with metadata",
                metadata={"key": "value"},
                message_id="msg-123",
            )
        )

        for _ in range(20):
            if not _message_queue.empty():
                break
            await asyncio.sleep(0.05)

        msg = _message_queue.get_nowait()
        assert msg.content == "with metadata"
        assert msg.sender == "user1"
        assert msg.channel_type == "fake"
        assert msg.metadata == {"key": "value"}
        assert msg.chat_id == "chat1"
        assert msg.message_id == "msg-123"
        assert msg.channel_ref is ch

        _set_channel_response(msg.msg_id, "Reply: done")

        outbound = await asyncio.wait_for(
            bus.consume_outbound(),
            timeout=2.0,
        )
        assert outbound.reply_to == "msg-123"
        assert outbound.channel == "fake"
        assert outbound.chat_id == "chat1"
        assert "Reply: done" in outbound.content
        assert manager.get_stats()["message_counts"]["fake"] == {
            "received": 1,
            "sent": 1,
        }

        consumer.cancel()
        try:
            await consumer
        except asyncio.CancelledError:
            pass
