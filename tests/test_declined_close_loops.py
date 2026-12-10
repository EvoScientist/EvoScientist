"""A turn that ends at a declined or unanswered approval closes the parked checkpoint (Rich loop, consumer)."""

from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage

from EvoScientist.backends import PAUSE_CLOSE_WAIT_SECONDS
from EvoScientist.channels.interaction import ApprovalOutcome
from EvoScientist.paths import Workspace
from EvoScientist.runtime import AsyncRuntime
from EvoScientist.stream import display as display_mod
from tests.fakes.common import (
    FakeCheckpointAgent,
    FakeGraphGateway,
    attended_config,
    close_result,
    interrupt_event,
)

BEFORE_TOOLS = ("HumanInTheLoopMiddleware.after_model",)
# What the close wrote for the one call the user was asked about.
REJECTED = ("asked", "rejected", True)
UNANSWERED = ("asked", "unanswered", True)
ROUND_LIMIT = ("asked", "round_limit", True)


_REQUESTS = {"action_requests": [{"name": "execute", "args": {"command": "ls"}}]}


def _parked_agent(**kwargs) -> FakeCheckpointAgent:
    call = {
        "name": "execute",
        "args": {"command": "echo 1"},
        "id": "call-1",
        "type": "tool_call",
    }
    return FakeCheckpointAgent(
        next=BEFORE_TOOLS,
        values={"messages": [AIMessage(content="", tool_calls=[call])]},
        **kwargs,
    )


def _one_approval_then_done():
    calls = 0

    async def _fake_stream(_request):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {"type": "text", "content": "partial"}
            yield interrupt_event(1)
            return
        yield {"type": "text", "content": "must not run"}
        yield {"type": "done", "content": "must not run"}

    return _fake_stream


def _written(agent: FakeCheckpointAgent) -> list[str]:
    return [
        message.content
        for values, _node in agent.updates
        if isinstance(values, dict)
        for message in values["messages"]
    ]


def _closed(agent: FakeCheckpointAgent) -> list[tuple[str, str, bool]]:
    """What the close wrote, per call, as facts (``close_result``)."""
    return [close_result(text) for text in _written(agent)]


class TestRichLoopClosesAtADecline:
    @staticmethod
    def _run(gateway, **kwargs):
        return display_mod._run_streaming(
            agent=MagicMock(),
            message="hello",
            thread_id="t1",
            show_thinking=False,
            interactive=True,
            gateway=gateway,
            _state=display_mod.StreamState(),
            **kwargs,
        )

    @pytest.fixture(autouse=True)
    def _attended(self, monkeypatch):
        monkeypatch.setattr(display_mod, "_session_auto_approve", False)
        monkeypatch.setattr(display_mod.console, "print", lambda *_a, **_k: None)
        attended_config(monkeypatch)

    def test_a_reject_at_the_prompt_closes_as_rejected(self):
        agent = _parked_agent()
        gateway = FakeGraphGateway(stream=_one_approval_then_done(), checkpoint=agent)
        result = self._run(gateway, hitl_prompt_fn=lambda _requests: None)
        assert result == "partial"
        assert len(gateway.requests) == 1
        assert _closed(agent) == [REJECTED]
        assert agent.next == ()
        assert [timeout for _tid, timeout in gateway.idle_waits] == [
            PAUSE_CLOSE_WAIT_SECONDS
        ]

    def test_a_reject_on_the_channel_closes_as_rejected_without_a_limit_notice(self):
        from EvoScientist.channels.hitl_budget import HITL_BUDGET_STOP_NOTICE

        agent = _parked_agent()
        gateway = FakeGraphGateway(stream=_one_approval_then_done(), checkpoint=agent)
        result = self._run(
            gateway,
            hitl_outcome_fn=lambda _reqs, _exhausted: ApprovalOutcome(
                prompted=True, rejected=True
            ),
        )
        assert result == "partial"
        assert HITL_BUDGET_STOP_NOTICE not in result
        assert _closed(agent) == [REJECTED]

    def test_an_approval_nobody_answered_closes_as_unanswered(self):
        """A channel timeout or a prompt that could not be sent."""
        agent = _parked_agent()
        gateway = FakeGraphGateway(stream=_one_approval_then_done(), checkpoint=agent)
        result = self._run(
            gateway,
            hitl_outcome_fn=lambda _reqs, _exhausted: ApprovalOutcome(prompted=True),
        )
        assert result == "partial"
        assert len(gateway.requests) == 1
        assert _closed(agent) == [UNANSWERED]

    def _stopped_run(self, agent, stream=None, **kwargs):
        """A turn on its own cancel scope; the callbacks may request the stop."""
        gateway = FakeGraphGateway(
            stream=stream or _one_approval_then_done(), checkpoint=agent
        )
        try:
            self._run(gateway, cancel_scope="scope-stop", **kwargs)
        finally:
            display_mod.discard_stream_cancel("scope-stop")
        return gateway

    def _assert_closed_as_rejected(self, agent, gateway):
        assert len(gateway.requests) == 1
        assert _closed(agent) == [REJECTED]
        assert agent.next == ()

    def test_a_stop_requested_at_the_prompt_closes_as_rejected(self):
        """A stop while an approval is open is a refusal, as Ctrl+C on it is."""
        agent = _parked_agent()

        def _stop_then_decline(_requests):
            display_mod.request_stream_cancel("scope-stop")
            return None

        gateway = self._stopped_run(agent, hitl_prompt_fn=_stop_then_decline)
        self._assert_closed_as_rejected(agent, gateway)

    def test_a_stop_at_the_prompt_does_not_wait_for_a_busy_run(self, caplog):
        """The Rich CLI gives a stopped turn a few seconds to unwind; a pause
        its run still holds is left to the next message that finds it idle."""
        agent = _parked_agent()
        gateway = FakeGraphGateway(stream=_one_approval_then_done(), checkpoint=agent)
        gateway.idle = False

        def _stop_then_decline(_requests):
            display_mod.request_stream_cancel("scope-stop")
            return None

        try:
            with caplog.at_level(logging.WARNING):
                self._run(
                    gateway,
                    cancel_scope="scope-stop",
                    hitl_prompt_fn=_stop_then_decline,
                )
        finally:
            display_mod.discard_stream_cancel("scope-stop")
        assert [timeout for _tid, timeout in gateway.idle_waits] == [0]
        assert _written(agent) == []
        assert caplog.records == []

    @pytest.mark.parametrize(
        "stop_at_prompt", [False, True], ids=["declined", "stopped"]
    )
    def test_stop_interrupts_a_stalled_checkpoint_close(
        self, monkeypatch, stop_at_prompt
    ):
        cancel_scope = "scope:stalled-close"
        close_started = threading.Event()
        close_cancelled = threading.Event()
        agent = _parked_agent()
        gateway = FakeGraphGateway(stream=_one_approval_then_done(), checkpoint=agent)

        async def _stalled_read(_config):
            close_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                close_cancelled.set()
                raise

        def _decline(_requests):
            if stop_at_prompt:
                display_mod.request_stream_cancel(cancel_scope)
            return None

        monkeypatch.setattr(agent, "aget_state", _stalled_read)
        with ThreadPoolExecutor(max_workers=1) as executor, AsyncRuntime() as runtime:
            worker = executor.submit(
                self._run,
                gateway,
                runtime=runtime,
                cancel_scope=cancel_scope,
                hitl_prompt_fn=_decline,
            )
            assert close_started.wait(2)
            display_mod.request_stream_cancel(cancel_scope)
            assert worker.result(timeout=2) == "partial\n[Stopped.]"
            assert close_cancelled.is_set()
        assert cancel_scope not in display_mod._stream_cancel_handles

    @pytest.mark.parametrize(
        "outcome",
        [
            ApprovalOutcome(prompted=True, rejected=True),
            ApprovalOutcome(prompted=True),
            ApprovalOutcome(decisions=[{"type": "approve"}], prompted=True),
        ],
        ids=["a stop reply", "an unanswered prompt", "an approval that came too late"],
    )
    def test_a_stop_while_the_channel_is_asked_closes_as_rejected(self, outcome):
        """Whatever the bridge brings back, a stopped turn does not resume: the
        approval it leaves is closed, not parked."""
        agent = _parked_agent()

        def _stopped(_requests, _exhausted):
            display_mod.request_stream_cancel("scope-stop")
            return outcome

        gateway = self._stopped_run(agent, hitl_outcome_fn=_stopped)
        self._assert_closed_as_rejected(agent, gateway)

    def test_a_stop_that_cuts_the_terminal_prompt_closes_as_rejected(self, monkeypatch):
        agent = _parked_agent()

        def _cut(*_args, **_kwargs):
            display_mod.request_stream_cancel("scope-stop")
            raise display_mod._StreamPromptCancelled

        monkeypatch.setattr(display_mod, "_resolve_hitl_approval", _cut)
        gateway = self._stopped_run(agent)
        self._assert_closed_as_rejected(agent, gateway)

    def test_a_stop_before_the_approval_is_shown_closes_as_rejected(self):
        agent = _parked_agent()

        async def _stream(_request):
            yield interrupt_event(1)
            display_mod.request_stream_cancel("scope-stop")

        def _never_asked(_requests):
            raise AssertionError("a stopped turn must not prompt")

        gateway = self._stopped_run(agent, _stream, hitl_prompt_fn=_never_asked)
        self._assert_closed_as_rejected(agent, gateway)

    def test_a_stop_after_the_approval_at_the_round_limit_closes_as_round_limit(
        self, monkeypatch
    ):
        """The stop that ended the turn must not cancel the close it leads to."""
        from EvoScientist.channels import hitl_budget

        monkeypatch.setattr(hitl_budget, "MAX_HITL_TOTAL_ROUNDS", 1)
        agent = _parked_agent()

        async def _stream(_request):
            yield {"type": "text", "content": "partial"}
            yield interrupt_event(1)
            display_mod.request_stream_cancel("scope-stop")

        self._stopped_run(agent, _stream)
        assert _closed(agent) == [ROUND_LIMIT]
        assert agent.next == ()

    def test_a_stop_at_an_open_question_closes_nothing(self):
        """Only an approval is refused by a stop; a question keeps its pause."""
        question = {"name": "ask_user", "args": {}, "id": "q-1", "type": "tool_call"}
        agent = FakeCheckpointAgent(
            next=("tools",),
            values={"messages": [AIMessage(content="", tool_calls=[question])]},
        )

        async def _stream(_request):
            yield {"type": "ask_user", "interrupt_id": "q-1", "questions": ["?"]}
            display_mod.request_stream_cancel("scope-stop")

        self._stopped_run(agent, _stream)
        assert agent.updates == []

    def test_a_close_that_fails_ends_the_turn_with_one_short_log_line(self, caplog):
        agent = _parked_agent(
            update_error=RuntimeError("409 conflict\nrun kwargs:\n" + "x" * 5000)
        )
        gateway = FakeGraphGateway(stream=_one_approval_then_done(), checkpoint=agent)
        with caplog.at_level(logging.DEBUG, logger="EvoScientist"):
            result = self._run(gateway, hitl_prompt_fn=lambda _requests: None)
        assert result == "partial"
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1
        assert "Could not close the parked checkpoint" in warnings[0].getMessage()
        assert len(warnings[0].getMessage()) < 400
        assert "\n" not in warnings[0].getMessage()
        assert warnings[0].exc_info is None


class TestRichResolverSaysWhoDeclined:
    """``rejected`` separates a refusal from an approval nobody answered."""

    @pytest.fixture(autouse=True)
    def _attended(self, monkeypatch):
        import EvoScientist.channels.interaction as interaction_mod

        monkeypatch.setattr(display_mod, "_session_auto_approve", False)
        monkeypatch.setattr(display_mod.console, "print", lambda *_a, **_k: None)
        monkeypatch.setattr(
            interaction_mod, "config_policy_snapshot", lambda reqs: (None, {})
        )
        # The runner answers; building the real prompt needs a console.
        monkeypatch.setattr("questionary.select", lambda *_a, **_k: object())

    def _resolve(self, **kwargs):
        return display_mod._resolve_hitl_approval(_REQUESTS, **kwargs)

    def test_picking_reject_is_a_rejection(self):
        resolution = self._resolve(question_runner=lambda _question: "Reject")
        assert (resolution.decisions, resolution.rejected) == (None, True)

    def test_ctrl_c_at_the_prompt_is_a_rejection(self):
        resolution = self._resolve(question_runner=lambda _question: None)
        assert (resolution.decisions, resolution.rejected) == (None, True)

    def test_ctrl_c_raised_by_the_prompt_is_a_rejection(self):
        def _interrupted(_question):
            raise KeyboardInterrupt

        resolution = self._resolve(question_runner=_interrupted)
        assert (resolution.decisions, resolution.rejected) == (None, True)

    def test_no_terminal_to_read_from_is_not_a_rejection(self, monkeypatch):
        def _eof(_question):
            raise EOFError

        printed: list[str] = []
        monkeypatch.setattr(
            display_mod.console, "print", lambda *a, **_k: printed.extend(map(str, a))
        )
        resolution = self._resolve(question_runner=_eof)
        assert (resolution.decisions, resolution.rejected) == (None, False)
        assert resolution.human_prompted is True
        assert any("Left unanswered." in line for line in printed)
        assert not any("Rejected." in line for line in printed)

    def test_a_custom_prompt_that_returns_nothing_is_a_rejection(self):
        resolution = self._resolve(prompt_fn=lambda _requests: None)
        assert (resolution.decisions, resolution.rejected) == (None, True)

    def test_an_approval_is_not_a_rejection(self):
        resolution = self._resolve(
            prompt_fn=lambda reqs: [{"type": "approve"} for _ in reqs]
        )
        assert resolution.rejected is False

    @pytest.mark.parametrize("rejected", [True, False])
    def test_the_bridge_reports_it(self, rejected):
        resolution = self._resolve(
            outcome_fn=lambda _reqs, _exhausted: ApprovalOutcome(
                prompted=True, rejected=rejected
            )
        )
        assert (resolution.decisions, resolution.rejected) == (None, rejected)


class TestConsumerClosesAtADecline:
    """The standalone consumer: reject, timeout, stop and an unrecognized reply."""

    @staticmethod
    def _consumer(stream, media_dir, agent):
        from EvoScientist.channels.bus.message_bus import MessageBus
        from EvoScientist.channels.channel_manager import ChannelManager
        from EvoScientist.channels.consumer import InboundConsumer
        from tests.fakes.common import StubChannel

        bus = MessageBus()
        manager = ChannelManager(bus, media_dir=media_dir)
        manager.register(StubChannel())
        gateway = FakeGraphGateway(stream=stream, checkpoint=agent)
        consumer = InboundConsumer(
            bus=bus,
            manager=manager,
            agent=agent,
            thread_id="",
            workspace=Workspace("/tmp/channel-project"),
            graph_gateway=gateway,
            max_concurrent=2,
            max_pending=10,
            inference_timeout=5.0,
            drain_timeout=10.0,
        )
        return consumer, bus, gateway

    @staticmethod
    async def _send(bus, content="go"):
        from EvoScientist.channels.bus.events import InboundMessage

        await bus.publish_inbound(
            InboundMessage(
                channel="stub", sender_id="u1", chat_id="c1", content=content
            )
        )

    @staticmethod
    async def _stop(consumer, task):
        await consumer.stop()
        # The run loop only checks for a stop once a second.
        task.cancel()
        await task

    @pytest.fixture(autouse=True)
    def _no_config_rule(self, monkeypatch):
        import EvoScientist.channels.interaction as interaction_mod

        monkeypatch.setattr(
            interaction_mod, "config_policy_snapshot", lambda reqs: (None, {})
        )

    async def _decline(self, tmp_path, agent, reply, *, stream=None):
        """Park one approval, send ``reply`` (``None`` = say nothing), return what was sent back."""
        import asyncio

        consumer, bus, gateway = self._consumer(
            stream or _one_approval_then_done(), tmp_path, agent
        )
        await self._send(bus)
        task = asyncio.create_task(consumer.run())
        sent = [(await asyncio.wait_for(bus.consume_outbound(), timeout=10.0)).content]
        assert "Approval Required" in sent[0]
        if reply is not None:
            await self._send(bus, content=reply)
            # A worker must hold the reply before stop() ends the run loop.
            async with asyncio.timeout(10.0):
                while consumer.metrics["total_processed"] < 2:
                    await asyncio.sleep(0.01)
        # Each worker finishes its turn before it takes stop()'s sentinel.
        await self._stop(consumer, task)
        while bus.outbound_size:
            sent.append((await bus.consume_outbound()).content)
        return sent, gateway

    async def test_a_reject_reply_closes_as_rejected(self, tmp_path):
        agent = _parked_agent()
        sent, gateway = await self._decline(tmp_path, agent, "2")
        assert sent[-1] == "❌ Rejected"
        assert len(gateway.requests) == 1
        assert _closed(agent) == [REJECTED]
        assert agent.next == ()

    async def test_the_round_limit_exit_records_the_limit(self, tmp_path, monkeypatch):
        import asyncio

        import EvoScientist.channels.consumer as consumer_mod

        async def _budget_spent(*_args, **_kwargs):
            return ApprovalOutcome(budget_exhausted=True)

        monkeypatch.setattr(consumer_mod, "resolve_approval", _budget_spent)
        agent = _parked_agent()
        consumer, bus, gateway = self._consumer(
            _one_approval_then_done(), tmp_path, agent
        )
        await self._send(bus)
        task = asyncio.create_task(consumer.run())
        sent = [
            (await asyncio.wait_for(bus.consume_outbound(), timeout=10.0)).content
            for _ in range(2)
        ]
        await self._stop(consumer, task)
        assert sent == ["partial", "Approval round limit reached; stopping this turn."]
        assert len(gateway.requests) == 1
        assert _closed(agent) == [ROUND_LIMIT]

    async def test_a_timeout_closes_as_unanswered(self, tmp_path, monkeypatch):
        import EvoScientist.channels.consumer as consumer_mod

        monkeypatch.setattr(consumer_mod, "HITL_APPROVAL_TIMEOUT", 0.05)
        agent = _parked_agent()
        _sent, gateway = await self._decline(tmp_path, agent, None)
        assert len(gateway.requests) == 1
        assert _closed(agent) == [UNANSWERED]

    async def test_a_stop_reply_closes_as_rejected(self, tmp_path):
        agent = _parked_agent()
        _sent, gateway = await self._decline(tmp_path, agent, "/stop")
        assert len(gateway.requests) == 1
        assert _closed(agent) == [REJECTED]

    async def test_an_unrecognized_reply_closes_before_it_starts_the_next_turn(
        self, tmp_path
    ):
        agent = _parked_agent()
        closed_at_call: list[bool] = []

        async def _fake_stream(_request):
            closed_at_call.append(bool(_written(agent)))
            if len(closed_at_call) == 1:
                yield interrupt_event(1)
                return
            yield {"type": "text", "content": "finished"}
            yield {"type": "done", "content": "finished"}

        sent, gateway = await self._decline(
            tmp_path, agent, "do something else instead", stream=_fake_stream
        )
        assert sent[-1] == "finished"
        assert len(gateway.requests) == 2
        assert closed_at_call == [False, True]
        assert _closed(agent) == [REJECTED]

    async def test_an_unrecognized_reply_resumes_the_approved_sibling_first(
        self, tmp_path
    ):
        """#629: of two pauses the first is approved and the second gets an
        unrecognized reply. The approved one alone is resumed and that run is
        read to its end; the pause left is closed, then the reply starts the
        next turn."""
        import asyncio

        agent = _parked_agent()
        first = {**interrupt_event(1), "interrupt_id": "1" * 32}
        second = {**interrupt_event(2), "interrupt_id": "2" * 32}
        closed_at_call: list[bool] = []

        async def _fake_stream(_request):
            closed_at_call.append(bool(_written(agent)))
            if len(closed_at_call) == 1:
                yield first
                yield second
                return
            if len(closed_at_call) == 2:
                yield second  # still parked
                return
            yield {"type": "text", "content": "finished"}
            yield {"type": "done", "content": "finished"}

        consumer, bus, gateway = self._consumer(_fake_stream, tmp_path, agent)
        await self._send(bus)
        task = asyncio.create_task(consumer.run())
        replies = iter(["1", "do something else instead"])
        sent: list[str] = []
        while not sent or sent[-1] != "finished":
            out = await asyncio.wait_for(bus.consume_outbound(), timeout=10.0)
            sent.append(out.content)
            if "Approval Required" in out.content:
                await self._send(bus, content=next(replies))
        await self._stop(consumer, task)

        assert [text for text in sent if "Approval Required" in text] == [
            sent[0],
            sent[2],
        ]
        assert "echo step-1" in sent[0]
        assert "echo step-2" in sent[2]
        assert sent[3] == "❌ Rejected"
        assert len(gateway.requests) == 3
        assert list(gateway.requests[1].message.resume) == [first["interrupt_id"]]
        assert gateway.requests[2].message == "do something else instead"
        assert closed_at_call == [False, False, True]
        assert _closed(agent) == [REJECTED]

    async def test_a_decline_still_sends_what_the_approved_sibling_said(self, tmp_path):
        """#629: A approved, B rejected. A's resumed work ends at B's pause;
        what A said is sent after the rejection, before the turn ends."""
        import asyncio

        agent = _parked_agent()
        first = {**interrupt_event(1), "interrupt_id": "1" * 32}
        second = {**interrupt_event(2), "interrupt_id": "2" * 32}
        calls = 0

        async def _fake_stream(_request):
            nonlocal calls
            calls += 1
            if calls == 2:
                yield {
                    "type": "subagent_text",
                    "subagent": "general-purpose",
                    "instance_id": "a",
                    "content": "A finished",
                }
            else:
                yield first
            yield second

        consumer, bus, gateway = self._consumer(_fake_stream, tmp_path, agent)
        await self._send(bus)
        task = asyncio.create_task(consumer.run())
        replies = iter(["1", "2"])
        sent: list[str] = []
        while not sent or sent[-1] != "A finished":
            out = await asyncio.wait_for(bus.consume_outbound(), timeout=10.0)
            sent.append(out.content)
            if "Approval Required" in out.content:
                await self._send(bus, content=next(replies))
        await self._stop(consumer, task)

        assert sent[-2:] == ["❌ Rejected", "A finished"]
        assert "No response" not in sent
        assert len(gateway.requests) == 2
        assert _closed(agent) == [REJECTED]

    @pytest.mark.parametrize(
        ("failure", "notice"),
        [
            ("error", "Sorry, something went wrong"),
            ("timeout", "Sorry, the response timed out"),
        ],
        ids=["error", "timeout"],
    )
    async def test_a_reply_kept_for_a_new_turn_is_reported_when_the_resume_fails(
        self, tmp_path, failure, notice
    ):
        """#629: A approved, B answered with a new instruction. The resume of
        A fails, so the instruction is not started; the user is told."""
        import asyncio

        from EvoScientist.channels.consumer import REFEED_NOT_SENT_NOTICE

        agent = _parked_agent()
        first = {**interrupt_event(1), "interrupt_id": "1" * 32}
        second = {**interrupt_event(2), "interrupt_id": "2" * 32}
        calls = 0

        async def _fake_stream(_request):
            nonlocal calls
            calls += 1
            if calls == 2:
                if failure == "error":
                    raise RuntimeError("resume refused")
                await asyncio.Event().wait()
            yield first
            yield second

        consumer, bus, gateway = self._consumer(_fake_stream, tmp_path, agent)
        if failure == "timeout":
            consumer._inference_timeout = 0.2
        await self._send(bus)
        task = asyncio.create_task(consumer.run())
        replies = iter(["1", "do something else instead"])
        sent: list[str] = []
        while not sent or sent[-1] != REFEED_NOT_SENT_NOTICE:
            out = await asyncio.wait_for(bus.consume_outbound(), timeout=10.0)
            sent.append(out.content)
            if "Approval Required" in out.content:
                await self._send(bus, content=next(replies))
        await self._stop(consumer, task)

        assert notice in sent[-2]
        assert len(gateway.requests) == 2

    async def test_a_decline_at_the_first_pause_asks_nothing_more(self, tmp_path):
        """#629: of two pauses the first is rejected; the second is not asked
        and nothing is resumed."""
        agent = _parked_agent()

        async def _fake_stream(_request):
            yield {**interrupt_event(1), "interrupt_id": "1" * 32}
            yield {**interrupt_event(2), "interrupt_id": "2" * 32}

        sent, gateway = await self._decline(tmp_path, agent, "2", stream=_fake_stream)
        assert len([text for text in sent if "Approval Required" in text]) == 1
        assert len(gateway.requests) == 1
        assert _closed(agent) == [REJECTED]

    async def test_a_spent_budget_at_the_first_pause_asks_nothing_more(
        self, tmp_path, monkeypatch
    ):
        """#629: the budget refuses the first of two pauses; the second is not
        asked and nothing is resumed."""
        import asyncio

        import EvoScientist.channels.consumer as consumer_mod

        resolved = 0

        async def _resolve(*_args, **_kwargs):
            nonlocal resolved
            resolved += 1
            return ApprovalOutcome(budget_exhausted=True)

        monkeypatch.setattr(consumer_mod, "resolve_approval", _resolve)
        agent = _parked_agent()

        async def _fake_stream(_request):
            yield {**interrupt_event(1), "interrupt_id": "1" * 32}
            yield {**interrupt_event(2), "interrupt_id": "2" * 32}

        consumer, bus, gateway = self._consumer(_fake_stream, tmp_path, agent)
        await self._send(bus)
        task = asyncio.create_task(consumer.run())
        sent = (await asyncio.wait_for(bus.consume_outbound(), timeout=10.0)).content
        await self._stop(consumer, task)

        assert sent == "Approval round limit reached; stopping this turn."
        assert resolved == 1
        assert len(gateway.requests) == 1
        assert _closed(agent) == [ROUND_LIMIT]

    async def test_a_spent_budget_still_resumes_the_approvals_it_holds(
        self, tmp_path, monkeypatch
    ):
        """#629: the budget refuses the second approval of the run; the first,
        already approved, is resumed alone, and what it said is sent before
        the turn ends at the limit."""
        import asyncio

        import EvoScientist.channels.consumer as consumer_mod

        outcomes = iter(
            [
                ApprovalOutcome(decisions=[{"type": "approve"}], prompted=True),
                ApprovalOutcome(budget_exhausted=True),
            ]
        )

        async def _resolve(*_args, **_kwargs):
            return next(outcomes)

        monkeypatch.setattr(consumer_mod, "resolve_approval", _resolve)
        agent = _parked_agent()
        first = {**interrupt_event(1), "interrupt_id": "1" * 32}
        second = {**interrupt_event(2), "interrupt_id": "2" * 32}
        calls = 0

        async def _fake_stream(_request):
            nonlocal calls
            calls += 1
            if calls == 1:
                yield first
            else:
                yield {
                    "type": "subagent_text",
                    "subagent": "general-purpose",
                    "instance_id": "a",
                    "content": "A finished",
                }
            yield second

        consumer, bus, gateway = self._consumer(_fake_stream, tmp_path, agent)
        await self._send(bus)
        task = asyncio.create_task(consumer.run())
        sent = [
            (await asyncio.wait_for(bus.consume_outbound(), timeout=10.0)).content
            for _ in range(2)
        ]
        await self._stop(consumer, task)

        assert sent == [
            "A finished",
            "Approval round limit reached; stopping this turn.",
        ]
        assert len(gateway.requests) == 2
        assert gateway.requests[1].message.resume == {
            first["interrupt_id"]: {"decisions": [{"type": "approve"}]}
        }
        assert _closed(agent) == [ROUND_LIMIT]

    async def test_a_question_and_an_approval_share_one_resume(
        self, tmp_path, monkeypatch
    ):
        import asyncio

        import EvoScientist.channels.consumer as consumer_mod

        async def _approve(*_args, **_kwargs):
            return ApprovalOutcome(decisions=[{"type": "approve"}], prompted=True)

        monkeypatch.setattr(consumer_mod, "resolve_approval", _approve)
        answer = {"answers": ["yes"], "status": "answered"}
        question = {
            "type": "ask_user",
            "interrupt_id": "3" * 32,
            "questions": [{"question": "Continue?"}],
        }
        approval = {**interrupt_event(1), "interrupt_id": "1" * 32}
        calls = 0

        async def _fake_stream(_request):
            nonlocal calls
            calls += 1
            if calls == 1:
                yield question
                yield approval
                return
            yield {"type": "text", "content": "finished"}
            yield {"type": "done", "content": "finished"}

        agent = _parked_agent()
        consumer, bus, gateway = self._consumer(_fake_stream, tmp_path, agent)
        consumer._resolve_ask_user = AsyncMock(return_value=answer)
        await self._send(bus)
        task = asyncio.create_task(consumer.run())
        sent = (await asyncio.wait_for(bus.consume_outbound(), timeout=10.0)).content
        await self._stop(consumer, task)

        assert sent == "finished"
        assert [request.message.resume for request in gateway.requests[1:]] == [
            {"3" * 32: answer, "1" * 32: {"decisions": [{"type": "approve"}]}}
        ]

    async def test_a_stop_reply_resumes_no_approval_it_holds(self, tmp_path):
        """#629: of two pauses the first is approved and the second answered
        with /stop. Nothing is resumed, the approved one included."""
        import asyncio

        agent = _parked_agent()
        first = {**interrupt_event(1), "interrupt_id": "1" * 32}
        second = {**interrupt_event(2), "interrupt_id": "2" * 32}

        async def _fake_stream(_request):
            yield first
            yield second

        consumer, bus, gateway = self._consumer(_fake_stream, tmp_path, agent)
        await self._send(bus)
        task = asyncio.create_task(consumer.run())
        replies = iter(["1", "/stop"])
        prompts = 0
        while prompts < 2:
            out = await asyncio.wait_for(bus.consume_outbound(), timeout=10.0)
            if "Approval Required" in out.content:
                prompts += 1
                await self._send(bus, content=next(replies))
        async with asyncio.timeout(10.0):
            while not _written(agent):
                await asyncio.sleep(0.01)
        await self._stop(consumer, task)

        assert len(gateway.requests) == 1
        assert _closed(agent) == [REJECTED]

    @pytest.mark.parametrize(
        ("reply", "resumed"),
        [("/stop", False), ("cancel", True)],
    )
    async def test_a_stop_reply_to_a_question_resumes_no_approval_it_holds(
        self, tmp_path, reply, resumed
    ):
        """#629: an approval, then a question answered with /stop: nothing is
        resumed. ``cancel`` is an answer to the question and resumes both."""
        import asyncio

        agent = _parked_agent()
        approval = {**interrupt_event(1), "interrupt_id": "1" * 32}
        question = {
            "type": "ask_user",
            "interrupt_id": "3" * 32,
            "questions": [{"question": "Continue?"}],
        }
        calls = 0

        async def _fake_stream(_request):
            nonlocal calls
            calls += 1
            if calls == 1:
                yield approval
                yield question
                return
            yield {"type": "text", "content": "finished"}
            yield {"type": "done", "content": "finished"}

        consumer, bus, gateway = self._consumer(_fake_stream, tmp_path, agent)
        await self._send(bus)
        task = asyncio.create_task(consumer.run())
        replies = iter(["1", reply])
        asked = 0
        while asked < 2:
            out = await asyncio.wait_for(bus.consume_outbound(), timeout=10.0)
            if "Approval Required" in out.content or "Continue?" in out.content:
                asked += 1
                await self._send(bus, content=next(replies))
        async with asyncio.timeout(10.0):
            while not (len(gateway.requests) == 2 if resumed else _written(agent)):
                await asyncio.sleep(0.01)
        await self._stop(consumer, task)

        if resumed:
            assert gateway.requests[1].message.resume == {
                "1" * 32: {"decisions": [{"type": "approve"}]},
                "3" * 32: {"status": "cancelled"},
            }
            assert _closed(agent) == []
        else:
            assert len(gateway.requests) == 1
            assert _closed(agent) == [REJECTED]

    @pytest.mark.parametrize(
        ("granted", "carries"),
        [((True, True), True), ((False, True), False), ((True, False), False)],
        ids=[
            "every answer from the grant",
            "the first answer from a human",
            "the second answer from a human",
        ],
    )
    async def test_the_grant_goes_with_the_resume_only_if_every_answer_carries_it(
        self, tmp_path, monkeypatch, granted, carries
    ):
        import asyncio

        import EvoScientist.channels.consumer as consumer_mod
        from EvoScientist.backends import HITL_APPROVE_ALL_KEY

        outcomes = iter(
            ApprovalOutcome(decisions=[{"type": "approve"}], session_granted=g)
            for g in granted
        )

        async def _resolve(*_args, **_kwargs):
            return next(outcomes)

        monkeypatch.setattr(consumer_mod, "resolve_approval", _resolve)
        calls = 0

        async def _fake_stream(_request):
            nonlocal calls
            calls += 1
            if calls == 1:
                yield {**interrupt_event(1), "interrupt_id": "1" * 32}
                yield {**interrupt_event(2), "interrupt_id": "2" * 32}
                return
            yield {"type": "text", "content": "finished"}
            yield {"type": "done", "content": "finished"}

        agent = _parked_agent()
        consumer, bus, gateway = self._consumer(_fake_stream, tmp_path, agent)
        await self._send(bus)
        task = asyncio.create_task(consumer.run())
        sent = (await asyncio.wait_for(bus.consume_outbound(), timeout=10.0)).content
        await self._stop(consumer, task)

        assert sent == "finished"
        assert len(gateway.requests) == 2
        extra = gateway.requests[1].configurable_extra or {}
        assert bool(extra.get(HITL_APPROVE_ALL_KEY)) is carries

    async def test_a_close_that_fails_ends_the_turn_with_one_short_log_line(
        self, tmp_path, caplog
    ):
        agent = _parked_agent(
            update_error=RuntimeError("409 conflict\nrun kwargs:\n" + "x" * 5000)
        )
        with caplog.at_level(logging.DEBUG, logger="EvoScientist"):
            sent, gateway = await self._decline(tmp_path, agent, "2")
        assert sent[-1] == "❌ Rejected"
        assert len(gateway.requests) == 1
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1
        assert "Could not close the parked checkpoint" in warnings[0].getMessage()
        assert "\n" not in warnings[0].getMessage()
        assert warnings[0].exc_info is None
