"""Tests for the CLI channel bridge.

The bridge runs the shared interaction engine on the bus loop via
``run_coroutine_threadsafe`` while the calling thread blocks. Covered here:

* **Ordering** — the reply-interception point sits *ahead* of normal
  enqueue, so a reply to a pending prompt is delivered into the engine's
  wait and never becomes a fresh agent turn.
* **Bridge round-trip** — ``channel_hitl_prompt`` drives ``resolve_approval``
  end-to-end over a real bus loop and returns today's decision payloads.
"""

import asyncio
import threading

import pytest

from EvoScientist.channels import interaction as interaction_mod
from EvoScientist.channels.bus.events import InboundMessage
from EvoScientist.channels.bus.message_bus import MessageBus
from EvoScientist.channels.channel_manager import ChannelManager
from EvoScientist.cli import channel as channel_mod
from EvoScientist.cli.channel import ChannelMessage
from tests.fakes.common import QueueFakeChannel


def _reset_channel_state():
    channel_mod._reply_registry.clear()
    channel_mod._approval_policy.clear_sessions()
    while not channel_mod._message_queue.empty():
        channel_mod._message_queue.get_nowait()
    with channel_mod._response_lock:
        channel_mod._pending_responses.clear()
    with channel_mod._channel_request_lock:
        channel_mod._channel_requests.clear()
        channel_mod._session_requests.clear()
        channel_mod._cancelled_channel_messages.clear()


@pytest.fixture(autouse=True)
def _clean_bridge_state():
    _reset_channel_state()
    yield
    _reset_channel_state()


# ═══════════════════════════════════════════════════════════════════════
# Reply interception sits ahead of normal enqueue
# ═══════════════════════════════════════════════════════════════════════


class TestReplyInterceptionOrdering:
    async def test_pending_reply_intercepted_not_enqueued(self, tmp_path):
        """A reply to a pending prompt resolves the wait and is NOT enqueued."""
        from EvoScientist.cli.channel import _bus_inbound_consumer, _message_queue

        bus = MessageBus()
        manager = ChannelManager(bus, media_dir=tmp_path)
        manager.register(QueueFakeChannel())

        # A prompt is waiting on fake:chat1 (as the engine's wait_reply would).
        reply_fut = asyncio.ensure_future(
            channel_mod._reply_registry.wait_event("fake:chat1", timeout=5.0)
        )
        await asyncio.sleep(0.01)

        consumer = asyncio.create_task(_bus_inbound_consumer(bus, manager))
        await bus.publish_inbound(
            InboundMessage(
                channel="fake",
                sender_id="user1",
                chat_id="chat1",
                content="1",
                message_id="m-reply",
            )
        )

        # The reply is delivered into the pending wait...
        got = await asyncio.wait_for(reply_fut, timeout=2.0)
        assert got.content == "1"
        # ...and did NOT become a queued agent turn.
        await asyncio.sleep(0.05)
        assert _message_queue.empty()

        consumer.cancel()
        try:
            await consumer
        except asyncio.CancelledError:
            pass

    async def test_message_without_pending_wait_is_enqueued(self, tmp_path):
        """With no pending prompt, a normal message flows to enqueue as before."""
        from EvoScientist.cli.channel import _bus_inbound_consumer, _message_queue

        bus = MessageBus()
        manager = ChannelManager(bus, media_dir=tmp_path)
        manager.register(QueueFakeChannel())

        consumer = asyncio.create_task(_bus_inbound_consumer(bus, manager))
        await bus.publish_inbound(
            InboundMessage(
                channel="fake",
                sender_id="user1",
                chat_id="chat1",
                content="hello there",
                message_id="m-normal",
            )
        )

        queued = None
        for _ in range(40):
            with _message_queue.mutex:
                queued = _message_queue.queue[0] if _message_queue.queue else None
            if queued is not None:
                break
            await asyncio.sleep(0.02)
        assert queued is not None
        assert queued.content == "hello there"

        consumer.cancel()
        try:
            await consumer
        except asyncio.CancelledError:
            pass
        # Drain the pending waiter created by _handle_bus_message.
        channel_mod._pop_channel_response(queued.msg_id, cancel_pending=True)


# ═══════════════════════════════════════════════════════════════════════
# Bridge timeout budgeting and cancellation
# ═══════════════════════════════════════════════════════════════════════


@pytest.fixture
def outer_timeout(monkeypatch):
    """The outer timeout a prompt gives the engine, captured instead of run."""
    seen = {}

    def _run(engine, *, result_timeout, on_error):
        engine.close()
        seen["timeout"] = result_timeout
        return on_error()

    monkeypatch.setattr(channel_mod, "_run_engine_on_bus", _run)
    monkeypatch.setattr(channel_mod, "_bus_loop", object())
    return seen


def _bridge_msg():
    return ChannelMessage(
        msg_id="m1",
        content="",
        sender="u1",
        channel_type="fake",
        chat_id="chat1",
        bus_ref=object(),
    )


class TestBridgeTimeouts:
    def test_ask_user_outer_timeout_covers_the_waits_and_sends_of_every_question(
        self, outer_timeout
    ):
        questions = [{"question": f"Q{i}?", "type": "text"} for i in range(3)]

        channel_mod.channel_ask_user_prompt({"questions": questions}, _bridge_msg())

        # An "Other" answer waits for two replies and sends up to three messages.
        per_question = (
            2 * channel_mod.ASK_USER_TIMEOUT + 3 * channel_mod._BRIDGE_SEND_TIMEOUT
        )
        assert outer_timeout["timeout"] > len(questions) * per_question

    def test_hitl_outer_timeout_covers_the_wait_and_sends(
        self, outer_timeout, monkeypatch
    ):
        monkeypatch.setattr(
            interaction_mod, "config_policy_snapshot", lambda reqs: (None, {})
        )

        channel_mod.channel_hitl_prompt([{"name": "execute"}], _bridge_msg())

        # The approval prompt and the feedback after the reply are both sent.
        floor = channel_mod.HITL_APPROVAL_TIMEOUT + 2 * channel_mod._BRIDGE_SEND_TIMEOUT
        assert outer_timeout["timeout"] > floor

    def test_outer_timeout_cancels_engine_and_releases_reply_slot(self, monkeypatch):
        session_key = "fake:timeout"
        registered = threading.Event()
        cancelled = threading.Event()

        async def _wait_forever():
            channel_mod._reply_registry.register(session_key)
            registered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            finally:
                channel_mod._reply_registry.discard(session_key)

        with _BusLoopThread() as loop:
            monkeypatch.setattr(channel_mod, "_bus_loop", loop)
            result = channel_mod._run_engine_on_bus(
                _wait_forever(),
                result_timeout=0.2,
                on_error=lambda: "cancelled",
            )

        assert result == "cancelled"
        assert registered.wait(timeout=1.0)
        assert cancelled.wait(timeout=1.0)
        assert channel_mod._reply_registry.try_resolve(session_key, "late") is False


# ═══════════════════════════════════════════════════════════════════════
# Bridge round-trip: channel_hitl_prompt over a real bus loop
# ═══════════════════════════════════════════════════════════════════════


class _BusLoopThread:
    """A dedicated event loop running in a background thread (like the bus)."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self.loop

    def __exit__(self, *exc):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=2)
        self.loop.close()


def _feed_reply_when_ready(loop, session_key, reply, *, tries=200):
    """Schedule a coroutine on *loop* that resolves the pending wait."""

    async def _feeder():
        for _ in range(tries):
            if session_key in channel_mod._reply_registry:
                channel_mod._reply_registry.try_resolve(session_key, reply)
                return
            await asyncio.sleep(0.01)

    asyncio.run_coroutine_threadsafe(_feeder(), loop)


class TestHitlPromptBridge:
    @pytest.mark.parametrize("prompt", ["approval", "question"])
    @pytest.mark.parametrize("when", ["before", "while sending", "before the answer"])
    def test_a_stopped_prompt_leaves_no_wait(self, monkeypatch, prompt, when):
        monkeypatch.setattr(
            interaction_mod, "config_policy_snapshot", lambda reqs: (None, {})
        )
        sent = []

        class _Bus:
            async def publish_outbound(self, message):
                sent.append(message.content)
                if when == "while sending":
                    channel_mod.stop_channel_interaction(msg, stop)
                    await asyncio.sleep(0.05)

        msg = ChannelMessage(
            msg_id="m1",
            content="",
            sender="u1",
            channel_type="fake",
            chat_id="chat1",
            bus_ref=_Bus(),
        )
        stop = threading.Event()
        with _BusLoopThread() as loop:
            monkeypatch.setattr(channel_mod, "_bus_loop", loop)
            if when == "before":
                channel_mod.stop_channel_interaction(msg, stop)
            elif when == "before the answer":

                async def _answer_after_the_stop():
                    while "fake:chat1" not in channel_mod._reply_registry:
                        await asyncio.sleep(0.01)
                    stop.set()
                    channel_mod._reply_registry.try_resolve("fake:chat1", "a")

                asyncio.run_coroutine_threadsafe(_answer_after_the_stop(), loop)
            if prompt == "approval":
                outcome = channel_mod.channel_hitl_prompt(
                    [{"name": "execute"}], msg, stop=stop
                )
                assert outcome.decisions is None
            else:
                answer = channel_mod.channel_ask_user_prompt(
                    {"questions": [{"question": "?"}]}, msg, stop=stop
                )
                assert answer == {"status": "cancelled"}
        assert len(sent) == (0 if when == "before" else 1)
        assert "fake:chat1" not in channel_mod._reply_registry
        assert not channel_mod._approval_policy.is_session_granted("fake:chat1")

    def test_no_bus_loop_rejects(self, monkeypatch):
        monkeypatch.setattr(
            interaction_mod, "config_policy_snapshot", lambda reqs: (None, {})
        )
        monkeypatch.setattr(channel_mod, "_bus_loop", None)
        msg = ChannelMessage(
            msg_id="m1",
            content="",
            sender="u1",
            channel_type="fake",
            chat_id="chat1",
            bus_ref=object(),
        )
        outcome = channel_mod.channel_hitl_prompt([{"name": "execute"}], msg)
        assert outcome.decisions is None
        assert outcome.rejected is False  # nobody could be asked

    def test_an_engine_that_fails_is_not_a_rejection(self, monkeypatch):
        """Nobody refused when the prompt itself broke."""
        monkeypatch.setattr(
            interaction_mod, "config_policy_snapshot", lambda reqs: (None, {})
        )

        async def _broken(*_args, **_kwargs):
            raise RuntimeError("send failed")

        monkeypatch.setattr(channel_mod, "resolve_approval", _broken)
        msg = ChannelMessage(
            msg_id="m1",
            content="",
            sender="u1",
            channel_type="fake",
            chat_id="chat1",
            bus_ref=object(),
        )
        with _BusLoopThread() as loop:
            monkeypatch.setattr(channel_mod, "_bus_loop", loop)
            outcome = channel_mod.channel_hitl_prompt([{"name": "execute"}], msg)
        assert outcome.decisions is None
        assert outcome.rejected is False

    def test_session_grant_approves_when_bus_loop_down(self, monkeypatch):
        monkeypatch.setattr(
            interaction_mod, "config_policy_snapshot", lambda reqs: (None, {})
        )
        monkeypatch.setattr(channel_mod, "_bus_loop", None)
        msg = ChannelMessage(
            msg_id="m1",
            content="",
            sender="u1",
            channel_type="fake",
            chat_id="chat1",
            bus_ref=object(),
        )

        channel_mod._approval_policy.grant_session("fake:chat1")

        outcome = channel_mod.channel_hitl_prompt([{"name": "execute"}], msg)
        assert outcome.decisions == [{"type": "approve"}]
        assert outcome.session_granted is True
        assert outcome.grant_in_force is True

    def test_config_auto_answer_is_not_reported_as_a_grant(self, monkeypatch):
        monkeypatch.setattr(
            interaction_mod,
            "config_policy_snapshot",
            lambda reqs: ([{"type": "approve"}], {}),
        )
        monkeypatch.setattr(channel_mod, "_bus_loop", None)
        msg = ChannelMessage(
            msg_id="m1",
            content="",
            sender="u1",
            channel_type="fake",
            chat_id="chat1",
            bus_ref=object(),
        )
        outcome = channel_mod.channel_hitl_prompt([{"name": "execute"}], msg)
        assert outcome.decisions == [{"type": "approve"}]
        assert outcome.session_granted is False
        assert outcome.grant_in_force is False

    def test_channel_session_granted_is_per_chat(self):
        def _msg(chat_id):
            return ChannelMessage(
                msg_id="m1",
                content="",
                sender="u1",
                channel_type="fake",
                chat_id=chat_id,
                bus_ref=object(),
            )

        assert channel_mod.channel_session_granted(_msg("chat1")) is False
        channel_mod._approval_policy.grant_session("fake:chat1")
        assert channel_mod.channel_session_granted(_msg("chat1")) is True
        assert channel_mod.channel_session_granted(_msg("chat2")) is False

    def test_reject_round_trip(self, monkeypatch):
        monkeypatch.setattr(
            interaction_mod, "config_policy_snapshot", lambda reqs: (None, {})
        )
        with _BusLoopThread() as loop:
            monkeypatch.setattr(channel_mod, "_bus_loop", loop)
            monkeypatch.setattr(channel_mod, "_manager", None)
            bus = MessageBus()
            msg = ChannelMessage(
                msg_id="m1",
                content="",
                sender="u1",
                channel_type="fake",
                chat_id="chat1",
                bus_ref=bus,
                metadata={},
            )
            _feed_reply_when_ready(loop, "fake:chat1", "2")
            result = channel_mod.channel_hitl_prompt(
                [{"name": "execute", "args": {"command": "ls"}}], msg
            )
        assert result.decisions is None

    def test_unrecognized_reply_declines_without_refeed(self, monkeypatch):
        """CLI-bridge policy: unparseable reply → explicit notice, NO refeed.

        The reply is consumed by the interception registry, never enqueued
        as a new turn, and the user gets the unrecognized-reply notice. Only
        the serve-mode consumer refeeds; see
        TestConsumerUnrecognizedRefeed in tests/test_interaction_engine.py.
        """
        monkeypatch.setattr(
            interaction_mod, "config_policy_snapshot", lambda reqs: (None, {})
        )
        with _BusLoopThread() as loop:
            monkeypatch.setattr(channel_mod, "_bus_loop", loop)
            monkeypatch.setattr(channel_mod, "_manager", None)
            bus = MessageBus()
            msg = ChannelMessage(
                msg_id="m1",
                content="",
                sender="u1",
                channel_type="fake",
                chat_id="chat1",
                bus_ref=bus,
                metadata={},
            )
            _feed_reply_when_ready(loop, "fake:chat1", "do something else instead")
            result = channel_mod.channel_hitl_prompt(
                [{"name": "execute", "args": {"command": "ls"}}], msg
            )
            assert result.decisions is None
            assert result.rejected is True  # the user replied, not with a yes

            # Outbound: prompt, then the exact old unrecognized notice.
            async def _drain():
                out = []
                while True:
                    try:
                        m = await asyncio.wait_for(bus.consume_outbound(), timeout=0.2)
                    except TimeoutError:
                        return out
                    out.append(m.content)

            contents = asyncio.run_coroutine_threadsafe(_drain(), loop).result(
                timeout=5
            )
        assert contents[-1] == interaction_mod.UNRECOGNIZED_FEEDBACK
        # No refeed: nothing was enqueued for the main thread.
        assert channel_mod._message_queue.empty()

    def test_approve_all_grants_channel_session(self, monkeypatch):
        monkeypatch.setattr(
            interaction_mod, "config_policy_snapshot", lambda reqs: (None, {})
        )
        with _BusLoopThread() as loop:
            monkeypatch.setattr(channel_mod, "_bus_loop", loop)
            monkeypatch.setattr(channel_mod, "_manager", None)
            bus = MessageBus()
            msg = ChannelMessage(
                msg_id="m1",
                content="",
                sender="u1",
                channel_type="fake",
                chat_id="chat1",
                bus_ref=bus,
                metadata={},
            )
            _feed_reply_when_ready(loop, "fake:chat1", "3")
            result = channel_mod.channel_hitl_prompt(
                [{"name": "execute", "args": {"command": "ls"}}], msg
            )
            assert result.decisions == [{"type": "approve"}]
            # "Approve all" grant persists: a second prompt auto-approves with
            # no reply fed at all.
            result2 = channel_mod.channel_hitl_prompt(
                [{"name": "execute", "args": {"command": "rm"}}], msg
            )
        assert result2.decisions == [{"type": "approve"}]


class TestAskUserPromptBridge:
    def test_no_msg_cancels(self):
        assert channel_mod.channel_ask_user_prompt(
            {"questions": [{"question": "Q?", "type": "text"}]}, None
        ) == {"status": "cancelled"}

    def test_empty_questions_answered(self):
        assert channel_mod.channel_ask_user_prompt({"questions": []}, None) == {
            "answers": [],
            "status": "answered",
        }

    def test_text_answer_round_trip(self, monkeypatch):
        with _BusLoopThread() as loop:
            monkeypatch.setattr(channel_mod, "_bus_loop", loop)
            bus = MessageBus()
            msg = ChannelMessage(
                msg_id="m1",
                content="",
                sender="u1",
                channel_type="fake",
                chat_id="chat1",
                bus_ref=bus,
                metadata={},
            )
            _feed_reply_when_ready(loop, "fake:chat1", "CIFAR-10")
            result = channel_mod.channel_ask_user_prompt(
                {"questions": [{"question": "Which dataset?", "type": "text"}]}, msg
            )
        assert result == {"answers": ["CIFAR-10"], "status": "answered"}


class TestBridgeClosesUnscheduledCoroutine:
    def test_no_bus_loop_closes_coro(self, monkeypatch):
        """The bridge must close an engine coroutine it never scheduled —
        otherwise GC emits a "was never awaited" RuntimeWarning. (cr_frame
        is not a reliable observable for close() on unstarted coroutines.)"""
        import gc
        import warnings

        monkeypatch.setattr(channel_mod, "_bus_loop", None)

        async def _engine():
            return "never"

        coro = _engine()
        result = channel_mod._run_engine_on_bus(
            coro, result_timeout=1.0, on_error=lambda: "fallback"
        )
        assert result == "fallback"

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            del coro
            gc.collect()
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
