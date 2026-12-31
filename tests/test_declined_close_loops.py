"""A turn that ends at a declined or unanswered approval closes the parked checkpoint (Rich loop, consumer)."""

from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from EvoScientist.backends import (
    QUEUED_CLOSE_NOTICE,
    REJECT_WAIT_NOTICE,
    REJECT_WAIT_NOTICE_GRACE_SECONDS,
)
from EvoScientist.channels.consumer import RESUME_WAIT_NOTICE
from EvoScientist.channels.hitl_budget import HITL_BUDGET_STOP_NOTICE
from EvoScientist.channels.interaction import REJECTED_FEEDBACK, ApprovalOutcome
from EvoScientist.paths import Workspace
from EvoScientist.runtime import AsyncRuntime
from EvoScientist.stream import display as display_mod
from tests.fakes.common import (
    FakeCheckpointAgent,
    FakeGraphGateway,
    attended_config,
    close_result,
    interrupt_event,
    no_config_rule,
)

BEFORE_TOOLS = ("HumanInTheLoopMiddleware.after_model",)
# What the close wrote for the one call the user was asked about.
REJECTED = ("asked", "rejected", True)
UNANSWERED = ("asked", "unanswered", True)
ROUND_LIMIT = ("asked", "round_limit", True)
WITHDRAWN = ("asked", "stopped", True)


_REQUESTS = {"action_requests": [{"name": "execute", "args": {"command": "ls"}}]}


def _parked_agent(
    *, name: str = "execute", next: tuple = BEFORE_TOOLS, **kwargs
) -> FakeCheckpointAgent:
    call = {
        "name": name,
        "args": {"command": "echo 1"},
        "id": "call-1",
        "type": "tool_call",
    }
    return FakeCheckpointAgent(
        next=next,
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


def _with_detached_writer(*, success: bool | None) -> FakeCheckpointAgent:
    """Parked at an approval beside a ``task`` whose sub-agent goes on; its
    stored result (*success*), if any, is in the thread."""
    calls = [
        {"name": "execute", "args": {"command": "echo 1"}, "id": "call-1"},
        {
            "name": "task",
            "args": {"subagent_type": "writer", "description": "work"},
            "id": "call-2",
        },
    ]
    messages: list = [AIMessage(content="", tool_calls=calls)]
    if success is not None:
        messages.append(
            ToolMessage(
                content="writer done",
                name="task",
                tool_call_id="call-2",
                status="success" if success else "error",
            )
        )
    return FakeCheckpointAgent(next=("tools",), values={"messages": messages})


def _approval_beside_a_detached_writer():
    async def _fake_stream(_request):
        yield {"type": "text", "content": "partial"}
        yield {
            "type": "tool_call",
            "name": "task",
            "args": {"subagent_type": "writer", "description": "work"},
            "id": "call-2",
        }
        yield {
            "type": "subagent_start",
            "name": "writer",
            "description": "work",
            "instance_id": "tools:task-2",
            "tool_call_id": "call-2",
        }
        yield {
            "type": "subagent_end",
            "name": "writer",
            "instance_id": "tools:task-2",
            "tool_call_id": "call-2",
            "detached": True,
        }
        yield interrupt_event(1)

    return _fake_stream


def _writer_line(printed: list[str]) -> list[str]:
    return [line for line in printed if "Cooking with writer" in line]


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

    @pytest.fixture
    def printed(self, monkeypatch) -> list[str]:
        lines: list[str] = []
        monkeypatch.setattr(
            display_mod.console, "print", lambda *a, **_k: lines.extend(map(str, a))
        )
        return lines

    @pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
    def test_a_reject_at_the_prompt_waits_for_its_queued_close(self, printed, busy):
        agent = _parked_agent()
        gateway = FakeGraphGateway(stream=_one_approval_then_done(), checkpoint=agent)
        gateway.idle = not busy
        result = self._run(gateway, hitl_prompt_fn=lambda _requests: None)
        assert result == "partial"
        assert len(gateway.requests) == 1
        assert gateway.queued_closes == [("t1", "rejected", None)]
        assert gateway.joined_runs == ["close-1"]
        # The server holds the close behind the paused run: no poll past
        # the notice's grace.
        assert [timeout for _tid, timeout in gateway.idle_waits] == [
            REJECT_WAIT_NOTICE_GRACE_SECONDS
        ]
        assert sum(REJECT_WAIT_NOTICE in line for line in printed) == busy
        assert gateway.cancelled == []
        assert _closed(agent) == [REJECTED]
        assert agent.next == ()

    @pytest.mark.parametrize(
        ("success", "shown"),
        [(True, "\u2713 Cooking with writer"), (False, "(did not finish)")],
        ids=["succeeded", "failed"],
    )
    def test_a_sub_agent_left_running_shows_its_result_after_the_close(
        self, printed, success, shown
    ):
        gateway = FakeGraphGateway(
            stream=_approval_beside_a_detached_writer(),
            checkpoint=_with_detached_writer(success=success),
        )
        self._run(gateway, hitl_prompt_fn=lambda _requests: None)
        assert gateway.joined_runs == ["close-1"]
        (line,) = _writer_line(printed)
        assert shown in line

    @pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
    def test_a_reject_on_the_channel_leaves_the_close_to_the_server(
        self, monkeypatch, busy
    ):
        published: list[tuple[str, str]] = []
        monkeypatch.setattr(
            "EvoScientist.cli.channel.publish_to_channel_origin",
            lambda tid, text: published.append((tid, text)) or True,
        )
        agent = _parked_agent()
        gateway = FakeGraphGateway(stream=_one_approval_then_done(), checkpoint=agent)
        gateway.idle = not busy
        result = self._run(
            gateway,
            hitl_outcome_fn=lambda _reqs, _exhausted: ApprovalOutcome(
                prompted=True, rejected=True
            ),
        )
        # The loop serves every chat one message at a time: the turn ends at once.
        assert gateway.queued_closes == [("t1", "rejected", None)]
        assert gateway.joined_runs == []
        # The chat hears why its next message waits, only while tasks still run.
        assert published == [("t1", QUEUED_CLOSE_NOTICE)] * busy
        assert result == "partial"
        assert _closed(agent) == [REJECTED]

    def test_a_single_shot_reject_waits_for_its_queued_close(self, printed):
        """A script running ``EvoSci -p ... && next`` gets a settled thread."""
        gateway = FakeGraphGateway(
            stream=_approval_beside_a_detached_writer(),
            checkpoint=_with_detached_writer(success=True),
        )
        display_mod._run_streaming(
            agent=MagicMock(),
            message="hello",
            thread_id="t1",
            show_thinking=False,
            interactive=False,
            gateway=gateway,
            _state=display_mod.StreamState(),
            hitl_prompt_fn=lambda _requests: None,
        )
        assert gateway.queued_closes == [("t1", "rejected", None)]
        assert gateway.joined_runs == ["close-1"]
        (line,) = _writer_line(printed)
        assert "\u2713 Cooking with writer" in line

    @pytest.mark.parametrize("channel", [False, True], ids=["terminal", "channel"])
    def test_a_close_leaves_a_pause_the_thread_moved_on_to(self, channel):
        """Another client answered first and the run paused anew."""

        async def _stream(_request):
            yield {**interrupt_event(1), "interrupt_id": "a" * 32}

        agent = _parked_agent()
        agent.interrupts = (SimpleNamespace(id="b" * 32),)
        gateway = FakeGraphGateway(stream=_stream, checkpoint=agent)
        if channel:
            self._run(
                gateway,
                hitl_outcome_fn=lambda _reqs, _exhausted: ApprovalOutcome(
                    prompted=True, rejected=True
                ),
            )
        else:
            self._run(gateway, hitl_prompt_fn=lambda _requests: None)
        assert [ids for _tid, _r, ids in gateway.queued_closes] == [["a" * 32]]
        assert _written(agent) == []

    @pytest.mark.parametrize(
        ("prompt", "pause", "parked", "closed"),
        [
            ("select", interrupt_event(1), {}, REJECTED),
            (
                "text",
                {
                    "type": "ask_user",
                    "interrupt_id": "q-1",
                    "questions": [{"question": "?"}],
                },
                {"name": "ask_user", "next": ("tools",)},
                ("did not finish", "stopped", False),
            ),
        ],
        ids=["approval", "question"],
    )
    def test_ctrl_c_at_the_terminal_prompt_stops_the_turn(
        self, monkeypatch, prompt, pause, parked, closed
    ):
        """questionary turns Ctrl+C into ``None``: a stop, not a decline."""

        class _CtrlC:
            async def ask_async(self):
                return None

        async def _stream(_request):
            yield {"type": "text", "content": "partial"}
            yield pause

        no_config_rule(monkeypatch)
        monkeypatch.setattr(f"questionary.{prompt}", lambda *_a, **_k: _CtrlC())
        agent = _parked_agent(**parked)
        gateway = FakeGraphGateway(stream=_stream, checkpoint=agent)
        with AsyncRuntime() as runtime:
            result = self._run(gateway, runtime=runtime)
        assert result == "partial\n[Stopped.]"
        assert len(gateway.requests) == 1
        assert _closed(agent) == [closed]
        # Not the decline's wait: a stop's close does not wait.
        assert [timeout for _tid, timeout in gateway.idle_waits] == [0]

    @pytest.mark.parametrize(
        ("closed", "stops_the_thread"),
        [
            pytest.param(False, True, id="close-pending"),
            # The thread may already run another client's turn.
            pytest.param(True, False, id="reading-results"),
        ],
    )
    def test_a_stop_during_the_reject_wait_cancels_the_runs_only_before_the_close(
        self, printed, closed, stops_the_thread
    ):
        cancel_scope = "scope:reject-wait"
        waiting = threading.Event()

        class _Held(FakeGraphGateway):
            async def join_run(self, target, thread_id, run_id):
                if not closed:
                    waiting.set()
                return await super().join_run(target, thread_id, run_id)

            async def get_state_values(self, target, thread_id):
                waiting.set()
                await asyncio.Event().wait()

        agent = _with_detached_writer(success=None)
        gateway = _Held(stream=_approval_beside_a_detached_writer(), checkpoint=agent)
        gateway.stop_confirmed = False
        if not closed:
            gateway.hold_close = asyncio.Event()
        with ThreadPoolExecutor(max_workers=1) as executor, AsyncRuntime() as runtime:
            worker = executor.submit(
                self._run,
                gateway,
                runtime=runtime,
                cancel_scope=cancel_scope,
                hitl_prompt_fn=lambda _requests: None,
            )
            assert waiting.wait(2)
            display_mod.request_stream_cancel(cancel_scope)
            assert worker.result(timeout=2) == "partial\n[Stopped.]"
        display_mod.discard_stream_cancel(cancel_scope)
        assert gateway.cancelled == ["t1"] * stops_the_thread
        assert (
            any("may still be running" in line for line in printed) == stops_the_thread
        )
        assert gateway.joined_runs == ["close-1"]
        if stops_the_thread:
            # The stop cut the sub-agent left running: it no longer reads as
            # going on.
            (line,) = _writer_line(printed)
            assert "(did not finish)" in line
        else:
            assert _writer_line(printed) == []

    def test_a_stop_while_a_channel_turn_waits_for_its_close_cancels_the_runs(self):
        cancel_scope = "scope:channel-close"
        waiting = threading.Event()

        class _Held(FakeGraphGateway):
            async def wait_until_idle(self, target, thread_id, *, timeout):
                waiting.set()
                await asyncio.Event().wait()

        gateway = _Held(stream=_one_approval_then_done(), checkpoint=_parked_agent())
        gateway.hold_close = asyncio.Event()
        with ThreadPoolExecutor(max_workers=1) as executor, AsyncRuntime() as runtime:
            worker = executor.submit(
                self._run,
                gateway,
                runtime=runtime,
                cancel_scope=cancel_scope,
                hitl_outcome_fn=lambda _reqs, _exhausted: ApprovalOutcome(
                    prompted=True, rejected=True
                ),
            )
            assert waiting.wait(2)
            display_mod.request_stream_cancel(cancel_scope)
            assert worker.result(timeout=2) == "partial\n[Stopped.]"
        display_mod.discard_stream_cancel(cancel_scope)
        assert gateway.cancelled == ["t1"]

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
        assert gateway.queued_closes == [("t1", "unanswered", None)]
        assert _closed(agent) == [UNANSWERED]

    def _stopped_run(self, agent, stream=None, *, idle=True, confirmed=True, **kwargs):
        """A turn on its own cancel scope; the callbacks may request the stop."""
        gateway = FakeGraphGateway(
            stream=stream or _one_approval_then_done(), checkpoint=agent
        )
        gateway.idle = idle
        gateway.stop_confirmed = confirmed
        try:
            self._run(gateway, cancel_scope="scope-stop", **kwargs)
        finally:
            display_mod.discard_stream_cancel("scope-stop")
        return gateway

    def _assert_closed_as_rejected(self, agent, gateway):
        assert len(gateway.requests) == 1
        assert _closed(agent) == [REJECTED]
        assert agent.next == ()

    @pytest.mark.parametrize(
        ("idle", "confirmed"),
        [(True, True), (False, True), (False, False)],
        ids=["idle", "busy", "unconfirmed"],
    )
    def test_a_stop_at_the_prompt_cancels_only_a_busy_thread(
        self, printed, caplog, idle, confirmed
    ):
        """A stop does not wait for a paused run: an idle thread is closed as
        rejected, a busy one has its runs cancelled (which closes the pause)."""
        agent = _parked_agent()

        def _stop_then_decline(_requests):
            display_mod.request_stream_cancel("scope-stop")
            return None

        with caplog.at_level(logging.WARNING):
            gateway = self._stopped_run(
                agent,
                idle=idle,
                confirmed=confirmed,
                hitl_prompt_fn=_stop_then_decline,
            )
        assert [timeout for _tid, timeout in gateway.idle_waits] == [0]
        assert caplog.records == []
        notices = [line for line in printed if "may still be running" in line]
        assert len(notices) == (not confirmed)
        if idle:
            self._assert_closed_as_rejected(agent, gateway)
            assert gateway.cancelled == []
        else:
            assert _written(agent) == []
            assert gateway.cancelled == ["t1"]

    @pytest.mark.parametrize(
        "stop_at_prompt", [False, True], ids=["declined", "stopped"]
    )
    def test_stop_interrupts_a_stalled_checkpoint_close(
        self, monkeypatch, stop_at_prompt
    ):
        printed = []
        monkeypatch.setattr(
            display_mod.console, "print", lambda text, **kw: printed.append(str(text))
        )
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
        assert sum("may still be running" in line for line in printed) == int(
            stop_at_prompt
        )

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

    @pytest.mark.parametrize("idle", [True, False], ids=["idle", "busy"])
    @pytest.mark.parametrize(
        ("stop", "approval_open"),
        [
            ("streaming", False),
            ("with the answer", False),
            ("cutting the prompt", False),
            ("streaming", True),
        ],
        ids=[
            "streaming",
            "with-the-answer",
            "cutting-the-prompt",
            "beside-an-approval",
        ],
    )
    def test_a_stop_at_an_open_question_withdraws_it(
        self, monkeypatch, idle, stop, approval_open
    ):
        """The next message must not find the question open: an idle thread is
        closed as stopped, a busy one has its runs cancelled. An approval not
        yet shown is withdrawn with it, not refused."""
        calls = [
            {"name": "execute", "args": {}, "id": "call-1", "type": "tool_call"},
            {"name": "ask_user", "args": {}, "id": "q-1", "type": "tool_call"},
        ][0 if approval_open else 1 :]
        agent = FakeCheckpointAgent(
            next=("tools",),
            values={"messages": [AIMessage(content="", tool_calls=calls)]},
        )

        async def _stream(_request):
            if approval_open:
                yield interrupt_event(1)
            yield {"type": "ask_user", "interrupt_id": "q-1", "questions": ["?"]}
            if stop == "streaming":
                display_mod.request_stream_cancel("scope-stop")

        def _stop_then_answer(_pending):
            display_mod.request_stream_cancel("scope-stop")
            return {"answers": ["yes"], "status": "answered"}

        def _cut(*_args, **_kwargs):
            display_mod.request_stream_cancel("scope-stop")
            raise display_mod._StreamPromptCancelled

        kwargs = {}
        if stop == "cutting the prompt":
            monkeypatch.setattr(display_mod, "_resolve_ask_user_prompt", _cut)
        else:
            kwargs["ask_user_prompt_fn"] = _stop_then_answer
        gateway = self._stopped_run(agent, _stream, idle=idle, **kwargs)
        assert len(gateway.requests) == 1
        if idle:
            assert [
                message.tool_call_id
                for values, _node in agent.updates
                if isinstance(values, dict)
                for message in values["messages"]
            ] == [call["id"] for call in calls]
            assert {reason for _what, reason, _ban in _closed(agent)} == {"stopped"}
            assert gateway.cancelled == []
        else:
            assert _written(agent) == []
            assert gateway.cancelled == ["t1"]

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

        monkeypatch.setattr(display_mod, "_session_auto_approve", False)
        monkeypatch.setattr(display_mod.console, "print", lambda *_a, **_k: None)
        no_config_rule(monkeypatch)
        # The runner answers; building the real prompt needs a console.
        monkeypatch.setattr("questionary.select", lambda *_a, **_k: object())

    def _resolve(self, **kwargs):
        return display_mod._resolve_hitl_approval(_REQUESTS, **kwargs)

    def test_picking_reject_is_a_rejection(self):
        resolution = self._resolve(question_runner=lambda _question: "Reject")
        assert (resolution.decisions, resolution.rejected) == (None, True)

    def test_ctrl_c_raised_by_the_prompt_is_a_stop(self):
        def _interrupted(_question):
            raise KeyboardInterrupt

        with pytest.raises(display_mod._StreamPromptCancelled):
            self._resolve(question_runner=_interrupted)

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
    def _consumer(stream, media_dir, agent, *, inference_timeout=5.0):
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
            inference_timeout=inference_timeout,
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
        no_config_rule(monkeypatch)

    async def _decline(
        self,
        tmp_path,
        agent,
        reply,
        *,
        stream=None,
        busy=False,
        idle=True,
        confirmed=True,
    ):
        """Park one approval, send ``reply`` (``None`` = say nothing), return what was sent back."""
        import asyncio

        consumer, bus, gateway = self._consumer(
            stream or _one_approval_then_done(), tmp_path, agent
        )
        gateway.busy_until_waited = busy
        gateway.idle = idle
        gateway.stop_confirmed = confirmed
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

    @pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
    async def test_a_reject_reply_leaves_the_close_to_the_server(self, tmp_path, busy):
        """The turn ends at once: the server closes once the other tasks of the
        step finish, and the thread's next message waits while it is busy."""
        agent = _parked_agent()
        sent, gateway = await self._decline(tmp_path, agent, "2", idle=not busy)
        # The chat hears why its next message waits, only while tasks still run.
        assert sent[-1 - busy :] == [REJECTED_FEEDBACK, QUEUED_CLOSE_NOTICE][: 1 + busy]
        assert len(gateway.requests) == 1
        assert len(gateway.queued_closes) == 1
        assert gateway.queued_closes[0][1] == "rejected"
        assert gateway.joined_runs == []
        assert _closed(agent) == [REJECTED]

    @pytest.mark.parametrize(
        ("declined", "guarded"),
        [
            pytest.param("a" * 32, ["a" * 32], id="interrupt-id"),
            # No LangGraph id to match: no guard.
            pytest.param("default", None, id="pseudo-id"),
        ],
    )
    async def test_a_declined_close_names_only_the_declined_pause(
        self, tmp_path, declined, guarded
    ):
        """The server leaves a pause the close does not name."""

        async def _stream(_request):
            yield {**interrupt_event(1), "interrupt_id": declined}

        _sent, gateway = await self._decline(
            tmp_path, _parked_agent(), "2", stream=_stream
        )
        assert [ids for _tid, _reason, ids in gateway.queued_closes] == [guarded]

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

    @pytest.mark.parametrize(
        ("busy", "confirmed"), [(False, True), (True, True), (True, False)]
    )
    async def test_a_stop_reply_cancels_only_a_busy_thread(
        self, tmp_path, busy, confirmed
    ):
        agent = _parked_agent()
        sent, gateway = await self._decline(
            tmp_path, agent, "/stop", busy=busy, confirmed=confirmed
        )
        assert sum("may still be running" in line for line in sent) == int(
            not confirmed
        )
        assert len(gateway.requests) == 1
        # A stop is not a decline: it does not wait for the other tasks.
        assert gateway.queued_closes == []
        assert [timeout for _tid, timeout in gateway.idle_waits] == [0]
        if busy:
            assert _written(agent) == []
            assert gateway.cancelled == [gateway.idle_waits[0][0]]
        else:
            assert _closed(agent) == [REJECTED]
            assert gateway.cancelled == []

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

    @pytest.mark.parametrize(
        ("pause", "busy", "then"),
        [
            ("approval", False, None),
            ("approval", True, None),
            ("approval", True, "stalls"),
            ("approval", True, "idle"),
            ("approval", True, "idle before first event"),
            ("question", True, None),
            ("question", True, "events late"),
            ("cancelled question", True, None),
        ],
        ids=[
            "idle",
            "busy",
            "busy, then stalls after its first event",
            "busy, then idle at the next answer",
            "idle without a first event",
            "busy at a question's answer",
            "idle before the answer's events",
            "busy at a cancelled question",
        ],
    )
    async def test_an_answer_queued_behind_the_steps_other_tasks_is_not_timed_out(
        self, tmp_path, pause, busy, then, monkeypatch
    ):
        """An answer sent while the step's other tasks run gets no event until
        they end. Once idle, allow one interval for a finished run's events.
        A person who answered is told once. A session grant's answer and a
        cancelled question get no notice, and an answer sent to an idle thread
        keeps the idle timeout."""
        agent = _parked_agent()
        idle_timeout = 0.1
        # An approval's reply grants the session, so the run's second approval
        # is answered without a prompt; a question's answer ends the run.
        last_call = 3 if pause == "approval" else 2
        idle_seen = asyncio.Event()

        async def _fake_stream(_request):
            call = len(gateway.requests)
            if call > 1 and then == "events late":
                await idle_seen.wait()
                await asyncio.sleep(0)  # A finished run's events come later.
            elif call > 1:
                if then == "idle before first event":
                    gateway.busy_until_waited = False
                    await asyncio.Event().wait()
                # The resume's run starts after the idle timeout has passed.
                await asyncio.sleep(idle_timeout * 3)
                if then == "idle":
                    gateway.busy_until_waited = False
            if call < last_call:
                if pause != "approval":
                    yield {
                        "type": "ask_user",
                        "interrupt_id": "q-1",
                        "questions": [{"question": "?"}],
                    }
                else:
                    yield interrupt_event(call)
                return
            yield {"type": "text", "content": "finished"}
            if then == "stalls":
                await asyncio.sleep(idle_timeout * 3)
            yield {"type": "done", "content": "finished"}

        consumer, bus, gateway = self._consumer(
            _fake_stream, tmp_path, agent, inference_timeout=idle_timeout
        )
        gateway.busy_until_waited = busy
        if then == "events late":

            async def check_status(*args, **kwargs):
                if len(gateway.requests) == 1:
                    return False
                idle_seen.set()
                return True

            monkeypatch.setattr(gateway, "wait_until_idle", check_status)
        await self._send(bus)
        task = asyncio.create_task(consumer.run())
        sent = [(await asyncio.wait_for(bus.consume_outbound(), timeout=10.0)).content]
        cancelled = pause == "cancelled question"
        await self._send(bus, content="cancel" if cancelled else "auto")
        delivered = busy and then in (None, "events late")
        last = "finished" if delivered else "Sorry, the response timed out"
        async with asyncio.timeout(10.0):
            while not sent[-1].startswith(
                ("finished", "Sorry, the response timed out")
            ):
                sent.append((await bus.consume_outbound()).content)
        await self._stop(consumer, task)

        assert sent[-1].startswith(last)
        told = busy and not cancelled
        assert sent.count(RESUME_WAIT_NOTICE) == (1 if told else 0)
        reached_next = busy and then != "idle before first event"
        assert len(gateway.requests) == (last_call if reached_next else 2)

    async def test_one_failed_status_read_does_not_end_a_queued_answer(self, tmp_path):
        from EvoScientist.gateway import (
            LangGraphServerGateway,
            LangGraphServerThreadStore,
        )

        rechecked = asyncio.Event()
        statuses = ["busy", None, "busy", "idle", "busy"]

        async def get(thread_id):
            status = statuses.pop(0)
            if status is None:
                raise ConnectionError("one missed read")
            if not statuses:
                rechecked.set()
            return {"status": status}

        async def stream(request):
            if isinstance(request.message, str):
                yield interrupt_event(1)
            else:
                await rechecked.wait()
                yield {"type": "done", "content": "resumed"}

        consumer, bus, gateway = self._consumer(
            stream, tmp_path, _parked_agent(), inference_timeout=0.05
        )
        client = SimpleNamespace(threads=SimpleNamespace(get=get))
        gateway.wait_until_idle = LangGraphServerGateway(
            LangGraphServerThreadStore(client=client)
        ).wait_until_idle
        task = asyncio.create_task(consumer.run())
        try:
            async with asyncio.timeout(5):
                await self._send(bus)
                assert "Approval Required" in (await bus.consume_outbound()).content
                await self._send(bus, content="1")
                await bus.consume_outbound()
                assert (await bus.consume_outbound()).content == RESUME_WAIT_NOTICE
                assert (await bus.consume_outbound()).content == "resumed"
        finally:
            await self._stop(consumer, task)

    async def test_an_unrecognized_reply_resumes_the_approved_sibling_first(
        self, tmp_path
    ):
        """#629: of two pauses the first is approved and the second gets an
        unrecognized reply. The approved one alone is resumed and that run is
        read to its end; the pause left is closed, then the reply starts the
        next turn."""
        import asyncio

        agent = _parked_agent()
        agent.interrupts = (SimpleNamespace(id="1" * 32), SimpleNamespace(id="2" * 32))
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
        assert sent[3] == REJECTED_FEEDBACK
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
        agent.interrupts = (SimpleNamespace(id="1" * 32), SimpleNamespace(id="2" * 32))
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

        assert sent[-2:] == [REJECTED_FEEDBACK, "A finished"]
        assert "No response" not in sent
        assert len(gateway.requests) == 2
        assert _closed(agent) == [REJECTED]

    @pytest.mark.parametrize(
        ("failure", "notice"),
        [
            ("error", "Sorry, something went wrong"),
            ("timeout", "Sorry, the response timed out"),
            ("stop", "Stop requested."),
        ],
        ids=["error", "timeout", "stop"],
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
        if failure == "stop":
            gateway.idle = False
        await self._send(bus)
        task = asyncio.create_task(consumer.run())
        replies = iter(["1", "do something else instead"])
        sent: list[str] = []
        while not sent or sent[-1] != REFEED_NOT_SENT_NOTICE:
            out = await asyncio.wait_for(bus.consume_outbound(), timeout=10.0)
            sent.append(out.content)
            if "Approval Required" in out.content:
                await self._send(bus, content=next(replies))
            elif out.content == RESUME_WAIT_NOTICE:
                await self._send(bus, content="/stop")
        await self._stop(consumer, task)

        assert notice in sent[-2]
        assert len(gateway.requests) == 2

    async def test_a_decline_at_the_first_pause_asks_nothing_more(self, tmp_path):
        """#629: of two pauses the first is rejected; the second is not asked
        and nothing is resumed."""
        agent = _parked_agent()
        agent.interrupts = (SimpleNamespace(id="1" * 32), SimpleNamespace(id="2" * 32))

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

        assert sent == HITL_BUDGET_STOP_NOTICE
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
            HITL_BUDGET_STOP_NOTICE,
        ]
        assert len(gateway.requests) == 2
        assert gateway.requests[1].message.resume == {
            first["interrupt_id"]: {"decisions": [{"type": "approve"}]}
        }
        assert _closed(agent) == [ROUND_LIMIT]

    @pytest.mark.parametrize(
        ("second", "reply", "closed"),
        [
            ("approval", "/stop", REJECTED),
            ("question", "/stop", WITHDRAWN),
            ("question", "cancel", None),
        ],
        ids=["stop-at-approval", "stop-at-question", "cancel-at-question"],
    )
    async def test_a_stop_reply_resumes_no_answer_it_holds(
        self, tmp_path, second, reply, closed
    ):
        """#629: of two pauses the first is approved and the second answered.
        A /stop resumes nothing, the approved one included: at an approval it
        refuses, at a question it withdraws. ``cancel`` is an answer to a
        question and goes out with the approval in one resume."""
        import asyncio

        agent = _parked_agent()
        approval = {**interrupt_event(1), "interrupt_id": "1" * 32}
        if second == "approval":
            pause = {**interrupt_event(2), "interrupt_id": "2" * 32}
        else:
            pause = {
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
                yield pause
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
            while not (
                len(gateway.requests) == 2 if closed is None else _written(agent)
            ):
                await asyncio.sleep(0.01)
        await self._stop(consumer, task)

        if closed is None:
            assert gateway.requests[1].message.resume == {
                "1" * 32: {"decisions": [{"type": "approve"}]},
                "3" * 32: {"status": "cancelled"},
            }
            assert _closed(agent) == []
        else:
            assert len(gateway.requests) == 1
            assert _closed(agent) == [closed]
            assert [timeout for _tid, timeout in gateway.idle_waits] == [0]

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
