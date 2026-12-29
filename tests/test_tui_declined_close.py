"""The TUI closes the parked checkpoint when a turn ends at a declined or unanswered approval."""

from __future__ import annotations

import asyncio
import logging
import threading
import traceback
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("textual")

from langchain_core.messages import AIMessage
from textual.events import Key, Paste

import EvoScientist.cli.tui_interactive as tui_mod
from EvoScientist.backends import (
    QUEUED_CLOSE_NOTICE,
    REJECT_WAIT_NOTICE,
    REJECT_WAIT_NOTICE_GRACE_SECONDS,
    STOP_UNCONFIRMED,
)
from EvoScientist.channels.hitl_budget import HITL_BUDGET_STOP_NOTICE
from EvoScientist.channels.interaction import ApprovalOutcome
from EvoScientist.cli.widgets.approval_widget import ApprovalWidget
from EvoScientist.cli.widgets.ask_user_widget import AskUserWidget
from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget
from EvoScientist.cli.widgets.usage_widget import UsageWidget
from EvoScientist.gateway import RuntimeGateways
from EvoScientist.stream import display as display_mod
from tests.fakes.common import (
    FakeCheckpointAgent,
    FakeGraphGateway,
    close_result,
    no_config_rule,
)
from tests.fakes.tui import (
    APPROVE,
    APPROVING_ONCE,
    ASK,
    BEFORE_TOOLS,
    DONE,
    FINISHED,
    GRANTING,
    REJECTING,
    TAIL,
    approval_interrupt,
    assistant_texts,
    capture_app,
    choices_interrupt,
    ctrl_c_turn,
    parked_agent,
    scripted_stream,
    widget_answers,
)

# What the close wrote for the one call the user was asked about.
REJECTED = ("asked", "rejected", True)
UNANSWERED = ("asked", "unanswered", True)
ROUND_LIMIT = ("asked", "round_limit", True)


def _written(agent: FakeCheckpointAgent) -> list[str]:
    return [
        message.content
        for values, _node in agent.updates
        if isinstance(values, dict)
        for message in values["messages"]
    ]


def _close_waits(gateway) -> list[float]:
    """How long each close waited for the paused run to go idle."""
    return [timeout for _thread_id, timeout in gateway.idle_waits]


def _closed_ids(agent: FakeCheckpointAgent) -> list[str]:
    """The calls the close wrote a result for, in order."""
    return [
        message.tool_call_id
        for values, _node in agent.updates
        if isinstance(values, dict)
        for message in values["messages"]
    ]


def _closed(agent: FakeCheckpointAgent) -> list[tuple[str, str, bool]]:
    """What the close wrote, per call, as facts (``close_result``)."""
    return [close_result(text) for text in _written(agent)]


async def _turn(
    monkeypatch, workspace, script, agent, *, prepare=None, stream=None, **kwargs
):
    """Run one turn through the real TUI loop (*stream* replaces *script*)."""
    app = await capture_app(monkeypatch, workspace)
    gateway = FakeGraphGateway(
        stream=stream or scripted_stream(script), checkpoint=agent
    )
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app._runtime_gateways = RuntimeGateways(
            thread_store=gateway.thread_store, graph_gateway=gateway
        )
        monkeypatch.setattr(
            app, "_await_agent_ready", AsyncMock(return_value=MagicMock())
        )
        if prepare is not None:
            prepare(app)
        response = await app._stream_with_widgets("hello", **kwargs)
        tools = {
            widget._tool_id: (widget._status, bool(widget.display))
            for widget in app.query(ToolCallWidget)
        }
        texts = assistant_texts(app)
        usage_lines = len(app.query(UsageWidget))
    return SimpleNamespace(
        gateway=gateway,
        response=response,
        tools=tools,
        texts=texts,
        usage_lines=usage_lines,
    )


def _rejecting_and_recording(monkeypatch, shown: list[str]):
    def _prepare(app):
        widget_answers(monkeypatch, app, REJECTING)
        monkeypatch.setattr(
            app, "_append_system", lambda text, **_k: shown.append(text)
        )

    return _prepare


@pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
async def test_a_reject_on_the_widget_waits_for_its_queued_close(
    monkeypatch, workspace, busy
):
    no_config_rule(monkeypatch)
    agent = parked_agent()
    shown: list[str] = []
    rejecting = _rejecting_and_recording(monkeypatch, shown)

    def _prepare(app):
        rejecting(app)
        app._runtime_gateways.graph_gateway.idle = not busy

    turn = await _turn(
        monkeypatch,
        workspace,
        [[approval_interrupt(1), DONE], FINISHED],
        agent,
        prepare=_prepare,
    )
    assert len(turn.gateway.requests) == 1
    assert [reason for _tid, reason, _ids in turn.gateway.queued_closes] == ["rejected"]
    assert turn.gateway.joined_runs == ["close-1"]
    # The server holds the close behind the paused run: no poll past the
    # notice's grace.
    assert _close_waits(turn.gateway) == [REJECT_WAIT_NOTICE_GRACE_SECONDS]
    assert shown.count(REJECT_WAIT_NOTICE) == busy
    assert turn.gateway.cancelled == []
    assert _closed(agent) == [REJECTED]
    assert agent.next == ()


@pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
async def test_a_channel_reject_leaves_the_close_to_the_server(
    monkeypatch, workspace, busy
):
    """A channel turn holds the app: it ends at once, and the server closes
    once the other tasks of the step finish."""
    no_config_rule(monkeypatch)
    agent = parked_agent()
    published: list[str] = []
    monkeypatch.setattr(
        tui_mod._ch_mod,
        "publish_to_channel_origin",
        lambda _tid, text: published.append(text) or True,
    )

    shown: list[str] = []

    def _busy(app):
        app._runtime_gateways.graph_gateway.idle = not busy
        monkeypatch.setattr(
            app, "_append_system", lambda text, **_k: shown.append(text)
        )

    turn = await _turn(
        monkeypatch,
        workspace,
        [[approval_interrupt(1), DONE], FINISHED],
        agent,
        channel_hitl_fn=lambda _reqs, human_budget_exhausted=False: ApprovalOutcome(
            prompted=True, rejected=True
        ),
        prepare=_busy,
    )
    assert _closed(agent) == [REJECTED]
    assert len(turn.gateway.queued_closes) == 1
    assert turn.gateway.joined_runs == []
    # The chat hears why its next message waits, only while tasks still run.
    assert published == [QUEUED_CLOSE_NOTICE] * busy
    assert REJECT_WAIT_NOTICE not in shown


@pytest.mark.parametrize("channel", [False, True], ids=["widget", "channel"])
async def test_a_close_leaves_a_pause_the_thread_moved_on_to(
    monkeypatch, workspace, channel
):
    """Another client answered first and the run paused anew."""
    no_config_rule(monkeypatch)
    monkeypatch.setattr(tui_mod._ch_mod, "publish_to_channel_origin", lambda *_a: True)
    agent = parked_agent()
    agent.interrupts = (SimpleNamespace(id="b" * 32),)
    kwargs = (
        {
            "channel_hitl_fn": lambda _reqs, human_budget_exhausted=False: (
                ApprovalOutcome(prompted=True, rejected=True)
            )
        }
        if channel
        else {"prepare": lambda app: widget_answers(monkeypatch, app, REJECTING)}
    )

    turn = await _turn(
        monkeypatch,
        workspace,
        [[{**approval_interrupt(1), "interrupt_id": "a" * 32}, DONE], FINISHED],
        agent,
        **kwargs,
    )
    assert [ids for _tid, _r, ids in turn.gateway.queued_closes] == [["a" * 32]]
    assert _written(agent) == []


@pytest.mark.parametrize(
    ("press", "cancelled"),
    [
        pytest.param(True, 1, id="ctrl-c"),
        # Only a user's stop cancels the other tasks; on quit the pause stays.
        pytest.param(False, 0, id="quit"),
    ],
)
async def test_a_stop_during_the_reject_wait_cancels_the_runs(
    monkeypatch, workspace, press, cancelled
):
    no_config_rule(monkeypatch)
    waiting = asyncio.Event()

    async def _held(self, target, thread_id, run_id):
        waiting.set()
        await asyncio.Event().wait()

    def _reached(app) -> bool:
        if not waiting.is_set():
            return False
        if not press:
            app._run_task.cancel()
        return True

    monkeypatch.setattr(FakeGraphGateway, "join_run", _held)
    agent = parked_agent()

    def _prepare(app):
        widget_answers(monkeypatch, app, REJECTING)
        # The close is queued behind the busy run: it has not run.
        app._runtime_gateways.graph_gateway.hold_close = asyncio.Event()

    turn = await ctrl_c_turn(
        monkeypatch,
        workspace,
        [[approval_interrupt(1), DONE], FINISHED],
        agent,
        hold=None,
        when=_reached,
        prepare=_prepare,
        press=press,
    )
    assert len(turn.gateway.cancelled) == cancelled
    assert _written(agent) == []


async def test_a_widget_nobody_answered_closes_as_unanswered(monkeypatch, workspace):
    """The real widget wait runs out: nobody refused."""
    no_config_rule(monkeypatch)
    monkeypatch.setattr(tui_mod, "_APPROVAL_WIDGET_TIMEOUT", 0.05)
    agent = parked_agent()
    shown: list[str] = []

    def _record(app):
        monkeypatch.setattr(
            app, "_append_system", lambda text, **_k: shown.append(text)
        )

    turn = await _turn(
        monkeypatch,
        workspace,
        [[approval_interrupt(1), DONE], FINISHED],
        agent,
        prepare=_record,
    )
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [UNANSWERED]
    assert turn.gateway.joined_runs == ["close-1"]
    assert "Approval left unanswered." in shown
    assert "Tool execution rejected." not in shown


@pytest.mark.parametrize(
    ("rejected", "expected", "line"),
    [
        (True, REJECTED, "Tool execution rejected by channel user."),
        (False, UNANSWERED, "Channel approval left unanswered."),
    ],
)
async def test_a_decline_on_the_channel_closes_with_its_reason(
    monkeypatch, workspace, rejected, expected, line
):
    no_config_rule(monkeypatch)
    agent = parked_agent()
    shown: list[str] = []

    def _record(app):
        monkeypatch.setattr(
            app, "_append_system", lambda text, **_k: shown.append(text)
        )

    turn = await _turn(
        monkeypatch,
        workspace,
        [[approval_interrupt(1), DONE], FINISHED],
        agent,
        channel_hitl_fn=lambda _reqs, human_budget_exhausted=False: ApprovalOutcome(
            prompted=True, rejected=rejected
        ),
        prepare=_record,
    )
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [expected]
    assert line in shown
    # The round-limit notice belongs to a spent budget only.
    assert HITL_BUDGET_STOP_NOTICE not in (turn.response or "")


async def test_the_round_limit_exit_records_the_limit_and_sends_its_notice(
    monkeypatch, workspace
):
    no_config_rule(monkeypatch)
    agent = parked_agent()
    turn = await _turn(
        monkeypatch,
        workspace,
        [[approval_interrupt(1), DONE], FINISHED],
        agent,
        channel_hitl_fn=lambda _reqs, human_budget_exhausted=False: ApprovalOutcome(
            budget_exhausted=True
        ),
    )
    assert _closed(agent) == [ROUND_LIMIT]
    assert HITL_BUDGET_STOP_NOTICE in turn.response


async def test_a_close_that_fails_ends_the_turn_with_one_short_log_line(
    monkeypatch, workspace, caplog
):
    no_config_rule(monkeypatch)
    agent = parked_agent(
        update_error=RuntimeError("409 conflict\nrun kwargs:\n" + "x" * 5000)
    )
    with caplog.at_level(logging.DEBUG, logger="EvoScientist"):
        turn = await _turn(
            monkeypatch,
            workspace,
            [[approval_interrupt(1), DONE], FINISHED],
            agent,
            prepare=lambda app: widget_answers(monkeypatch, app, REJECTING),
        )
    assert len(turn.gateway.requests) == 1
    failures = [
        r
        for r in caplog.records
        if r.levelno >= logging.WARNING and "checkpoint" in r.getMessage().lower()
    ]
    assert len(failures) == 1
    assert len(failures[0].getMessage()) < 400
    assert "\n" not in failures[0].getMessage()
    assert failures[0].exc_info is None


@pytest.mark.parametrize("idle", [True, False], ids=["idle", "busy"])
@pytest.mark.parametrize(
    ("surface", "before"),
    [("widget", None), ("channel", None), ("widget", "approval"), ("widget", "box")],
    ids=["widget", "channel", "widget-after-an-approval", "widget-in-a-sub-agent"],
)
async def test_a_stop_at_an_open_question_withdraws_it(
    monkeypatch, workspace, idle, surface, before
):
    """Ctrl+C on the widget or a chat's /stop: the next message must not find
    the question open. An idle thread is closed as stopped, a busy one has its
    runs cancelled. An approval answered before it is withdrawn too, and what
    still ran, in a paused sub-agent's box too, reads interrupted, not rejected."""
    approved_first = before == "approval"
    no_config_rule(monkeypatch)
    calls = [
        {"name": "execute", "args": {}, "id": "call-0", "type": "tool_call"},
        {"name": "ask_user", "args": {}, "id": "call-1", "type": "tool_call"},
    ][0 if approved_first else 1 :]
    agent = FakeCheckpointAgent(
        next=("tools",),
        values={"messages": [AIMessage(content="", tool_calls=calls)]},
    )
    sibling = {"type": "tool_call", "id": "sib", "name": "read_file", "args": {}}
    # Real interrupt ids, so both answers can be held for one resume.
    pauses = [
        *(
            [{**approval_interrupt(1), "interrupt_id": "1" * 32}]
            if approved_first
            else []
        ),
        {**ASK, "interrupt_id": "2" * 32},
    ]
    box = [
        {
            "type": "subagent_start",
            "name": "research",
            "instance_id": "a",
            "tool_call_id": "task-1",
        },
        {
            "type": "subagent_tool_call",
            "instance_id": "a",
            "id": "in-box",
            "name": "read_file",
            "args": {},
        },
        {"type": "subagent_end", "instance_id": "a", "paused": True},
    ]
    script = [[*(box if before == "box" else []), sibling, *pauses], FINISHED]

    def _prepare(app):
        app._runtime_gateways.graph_gateway.idle = idle
        if approved_first:
            widget_answers(monkeypatch, app, APPROVING_ONCE)

    if surface == "widget":
        turn = await ctrl_c_turn(
            monkeypatch,
            workspace,
            script,
            agent,
            hold=asyncio.Event(),
            when=lambda app: app._ask_user_future is not None,
            prepare=_prepare,
        )
    else:

        def _stop(_event):
            display_mod.request_stream_cancel("tui-stop-question")
            return None

        try:
            turn = await _turn(
                monkeypatch,
                workspace,
                script,
                agent,
                prepare=_prepare,
                channel_ask_user_fn=_stop,
                cancel_scope="tui-stop-question",
            )
        finally:
            display_mod.discard_stream_cancel("tui-stop-question")
    assert len(turn.gateway.requests) == 1
    assert _close_waits(turn.gateway) == [0]
    assert turn.tools["sib"][0] == "interrupted"
    if before == "box":
        assert turn.tools["in-box"][0] == "interrupted"
    if idle:
        assert _closed_ids(agent) == [call["id"] for call in calls]
        assert {reason for _what, reason, _ban in _closed(agent)} == {"stopped"}
        assert turn.gateway.cancelled == []
    else:
        assert _written(agent) == []
        assert len(turn.gateway.cancelled) == 1


async def test_an_unresolved_pause_is_not_called_a_round_limit(monkeypatch, workspace):
    """A question without questions cannot be answered; no limit was hit."""
    agent = parked_agent(name="ask_user", next=("tools",))
    await _turn(
        monkeypatch,
        workspace,
        [
            [{"type": "ask_user", "interrupt_id": "q-1", "questions": []}, DONE],
            FINISHED,
        ],
        agent,
    )
    assert _closed(agent) == [("did not finish", "unanswered", False)]


def _tool(tool_id: str, name: str = "read_file") -> list[dict]:
    return [
        {"type": "tool_call", "id": tool_id, "name": name, "args": {"file_path": "/a"}},
        {
            "type": "tool_result",
            "id": tool_id,
            "name": name,
            "content": "ok",
            "success": True,
        },
    ]


# More finished tools than the transcript keeps open, so the older ones collapse.
FIVE_FINISHED_TOOLS = [event for n in range(5) for event in _tool(f"done-{n}")]


@pytest.mark.parametrize("surface", ["widget", "channel"])
async def test_after_a_decline_the_rest_of_the_stream_is_read_to_its_end(
    monkeypatch, workspace, surface
):
    """Sibling work that is still running when the user declines finishes: its
    result is shown as it is, the answer that follows is kept, and only the
    declined call ends up rejected."""
    no_config_rule(monkeypatch)
    agent = parked_agent()
    script = [
        [
            *FIVE_FINISHED_TOOLS,
            {"type": "tool_call", "id": "late", "name": "write_file", "args": {}},
            {"type": "tool_call", "id": "call-1", "name": "execute", "args": {}},
            approval_interrupt(1),
            {
                "type": "tool_result",
                "id": "late",
                "name": "write_file",
                "content": "ok",
                "success": True,
            },
            {"type": "text", "content": "sibling finished"},
            {"type": "done", "response": "sibling finished"},
        ],
        FINISHED,
    ]
    if surface == "widget":
        turn = await _turn(
            monkeypatch,
            workspace,
            script,
            agent,
            prepare=lambda app: widget_answers(monkeypatch, app, REJECTING),
        )
    else:
        turn = await _turn(
            monkeypatch,
            workspace,
            script,
            agent,
            channel_hitl_fn=lambda _reqs, human_budget_exhausted=False: ApprovalOutcome(
                prompted=True, rejected=True
            ),
        )
    assert turn.response == "sibling finished"
    assert len(turn.gateway.requests) == 1
    assert turn.tools["late"][0] == "success"
    assert turn.tools["call-1"][0] == "rejected"
    # Every tool is shown again once the turn has ended (none left collapsed).
    assert len(turn.tools) == 7
    assert all(shown for _status, shown in turn.tools.values())
    assert _closed(agent) == [REJECTED]


async def test_a_stream_that_fails_after_a_decline_is_still_closed(
    monkeypatch, workspace
):
    """Sibling work that breaks after the decline: the decline is recorded and
    the tools collapsed during the turn are shown again."""
    no_config_rule(monkeypatch)
    agent = parked_agent()

    async def _fails_after_the_pause(_request):
        for event in (
            *FIVE_FINISHED_TOOLS,
            {"type": "tool_call", "id": "call-1", "name": "execute", "args": {}},
            approval_interrupt(1),
        ):
            yield event
        raise RuntimeError("sibling failed")

    app = await capture_app(monkeypatch, workspace)
    gateway = FakeGraphGateway(stream=_fails_after_the_pause, checkpoint=agent)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app._runtime_gateways = RuntimeGateways(
            thread_store=gateway.thread_store, graph_gateway=gateway
        )
        monkeypatch.setattr(
            app, "_await_agent_ready", AsyncMock(return_value=MagicMock())
        )
        widget_answers(monkeypatch, app, REJECTING)
        response = await app._stream_with_widgets("hello")
        tools = {
            widget._tool_id: (widget._status, bool(widget.display))
            for widget in app.query(ToolCallWidget)
        }
    assert response == "Error: sibling failed"
    assert len(gateway.requests) == 1
    assert _closed(agent) == [REJECTED]
    assert tools["call-1"][0] == "rejected"
    assert len(tools) == 6
    assert all(shown for _status, shown in tools.values())


async def test_after_a_decline_a_later_allow_listed_command_does_not_resume(
    monkeypatch, workspace
):
    """A sibling's command that config rules approve arrives after the user
    declined: it must not restart the turn (and bring the declined prompt back)."""
    import EvoScientist.channels.interaction as interaction_mod

    snapshots = iter([(None, {}), (list(APPROVE), {})])
    monkeypatch.setattr(
        interaction_mod,
        "config_policy_snapshot",
        lambda _reqs, _settings=None: next(snapshots),
    )
    agent = parked_agent()
    waits: list[int] = []

    def _prepare(app):
        async def _reject(_widget):
            waits.append(1)
            return REJECTING

        monkeypatch.setattr(app, "_wait_for_approval", _reject)

    turn = await _turn(
        monkeypatch,
        workspace,
        [[approval_interrupt(1), approval_interrupt(2), *TAIL], FINISHED],
        agent,
        prepare=_prepare,
    )
    assert len(turn.gateway.requests) == 1
    assert waits == [1]
    # The stream was read past the later approval, not left at it.
    assert turn.response == "tail"
    assert _closed(agent) == [REJECTED]


async def test_after_a_decline_a_session_grant_does_not_resume(monkeypatch, workspace):
    no_config_rule(monkeypatch)
    agent = parked_agent()

    def _prepare(app):
        async def _reject_then_grant(_widget):
            app._hitl_auto_approve = True  # e.g. granted from another turn's widget
            return REJECTING

        monkeypatch.setattr(app, "_wait_for_approval", _reject_then_grant)

    turn = await _turn(
        monkeypatch,
        workspace,
        [[approval_interrupt(1), approval_interrupt(2), *TAIL], FINISHED],
        agent,
        prepare=_prepare,
    )
    assert len(turn.gateway.requests) == 1
    assert turn.response == "tail"
    assert _closed(agent) == [REJECTED]


async def test_after_a_decline_the_channel_is_not_asked_again(monkeypatch, workspace):
    no_config_rule(monkeypatch)
    agent = parked_agent()
    asked: list[int] = []

    def _bridge(_reqs, human_budget_exhausted=False):
        asked.append(1)
        if len(asked) == 1:
            return ApprovalOutcome(prompted=True, rejected=True)
        return ApprovalOutcome(decisions=list(APPROVE), session_granted=True)

    questions: list[dict] = []

    def _question(event):
        # Answering would resume the turn; an exception here is swallowed by
        # the loop, so the call is recorded instead.
        questions.append(event)
        return {"answers": ["yes"], "status": "answered"}

    turn = await _turn(
        monkeypatch,
        workspace,
        [[approval_interrupt(1), approval_interrupt(2), ASK, DONE], FINISHED],
        agent,
        channel_hitl_fn=_bridge,
        channel_ask_user_fn=_question,
    )
    assert questions == []
    assert len(turn.gateway.requests) == 1
    assert asked == [1]
    assert _closed(agent) == [REJECTED]


async def test_a_stop_flag_set_after_a_decline_still_closes(monkeypatch, workspace):
    """A stop requested through the flag only (a channel's stop command)."""
    no_config_rule(monkeypatch)
    agent = parked_agent()

    def _prepare(app):
        async def _reject_then_stop(_widget):
            display_mod.request_stream_cancel("tui-stop")
            return REJECTING

        monkeypatch.setattr(app, "_wait_for_approval", _reject_then_stop)

    try:
        turn = await _turn(
            monkeypatch,
            workspace,
            [[approval_interrupt(1), DONE], FINISHED],
            agent,
            prepare=_prepare,
            cancel_scope="tui-stop",
        )
    finally:
        display_mod.discard_stream_cancel("tui-stop")
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [REJECTED]
    assert _close_waits(turn.gateway) == [0]


@pytest.mark.parametrize(
    "outcome",
    [
        ApprovalOutcome(prompted=True, rejected=True),
        ApprovalOutcome(prompted=True),
        ApprovalOutcome(decisions=APPROVE, prompted=True),
    ],
    ids=["a stop reply", "an unanswered prompt", "an approval that came too late"],
)
async def test_a_stop_while_the_channel_is_asked_closes_as_rejected(
    monkeypatch, workspace, outcome
):
    """A stop while an approval is open is a refusal: whatever the bridge
    brings back, the stopped turn does not resume and leaves nothing parked."""
    no_config_rule(monkeypatch)
    agent = parked_agent()

    def _stopped(_reqs, human_budget_exhausted=False):
        display_mod.request_stream_cancel("tui-stop-2")
        return outcome

    try:
        turn = await _turn(
            monkeypatch,
            workspace,
            [[approval_interrupt(1), DONE], FINISHED],
            agent,
            channel_hitl_fn=_stopped,
            cancel_scope="tui-stop-2",
        )
    finally:
        display_mod.discard_stream_cancel("tui-stop-2")
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [REJECTED]
    assert agent.next == ()
    assert _close_waits(turn.gateway) == [0]


async def test_chat_stop_reaches_a_silent_stream_and_warns_both_places(
    monkeypatch, workspace
):
    scope = "tui-silent"
    shown = []
    publish = MagicMock()
    monkeypatch.setattr("EvoScientist.cli.channel.publish_to_channel_origin", publish)

    def prepare(app):
        monkeypatch.setattr(
            app, "_append_system", lambda text, **kw: shown.append(text)
        )

    async def silent(request):
        owner = asyncio.current_task()
        try:
            await asyncio.to_thread(display_mod.request_stream_cancel, scope)
            await asyncio.Event().wait()
            yield {}
        finally:
            assert asyncio.current_task() is owner
            request.on_stop_unconfirmed()

    async with asyncio.timeout(5):
        turn = await _turn(
            monkeypatch,
            workspace,
            [],
            parked_agent(),
            stream=silent,
            prepare=prepare,
            thread_id_override="chat",
            channel_hitl_fn=MagicMock(),
            cancel_scope=scope,
        )
    assert "[Stopped.]" in turn.response
    assert shown.count(STOP_UNCONFIRMED) == 1
    publish.assert_called_once_with("chat", STOP_UNCONFIRMED)


@pytest.mark.parametrize("stage", ["wait_until_idle", "cancel"])
async def test_interrupting_a_stopped_close_warns_once(monkeypatch, workspace, stage):
    no_config_rule(monkeypatch)
    shown = []

    def prepare(app):
        gateway = app._runtime_gateways.graph_gateway
        gateway.idle = False
        monkeypatch.setattr(
            gateway, stage, AsyncMock(side_effect=asyncio.CancelledError)
        )
        monkeypatch.setattr(
            app, "_append_system", lambda text, **kw: shown.append(text)
        )

    def stop(*args, **kwargs):
        display_mod.request_stream_cancel("interrupted-close")
        return ApprovalOutcome(prompted=True, rejected=True)

    with pytest.raises(asyncio.CancelledError):
        await _turn(
            monkeypatch,
            workspace,
            [[approval_interrupt(1), DONE]],
            parked_agent(),
            channel_hitl_fn=stop,
            cancel_scope="interrupted-close",
            prepare=prepare,
        )
    assert shown.count(STOP_UNCONFIRMED) == 1


@pytest.mark.parametrize("confirmed", [True, False])
async def test_a_stop_while_the_channel_is_asked_cancels_a_busy_thread(
    monkeypatch, workspace, confirmed
):
    """The chat's /stop lands while the approval is asked: it cancels the
    runs rather than leaving the pause behind."""
    no_config_rule(monkeypatch)
    agent = parked_agent()

    async def _busy(self, target, thread_id, *, timeout):
        self.idle_waits.append((thread_id, timeout))
        return False

    def _stopped(_reqs, human_budget_exhausted=False):
        display_mod.request_stream_cancel("tui-stop-busy")
        return ApprovalOutcome(prompted=True, rejected=True)

    shown: list[str] = []

    def _record(app):
        app._runtime_gateways.graph_gateway.stop_confirmed = confirmed
        monkeypatch.setattr(
            app, "_append_system", lambda text, **_k: shown.append(text)
        )

    monkeypatch.setattr(FakeGraphGateway, "wait_until_idle", _busy)
    try:
        turn = await _turn(
            monkeypatch,
            workspace,
            [[approval_interrupt(1), DONE], FINISHED],
            agent,
            channel_hitl_fn=_stopped,
            cancel_scope="tui-stop-busy",
            prepare=_record,
        )
    finally:
        display_mod.discard_stream_cancel("tui-stop-busy")
    assert any("may still be running" in line for line in shown) is not confirmed
    assert _written(agent) == []
    assert len(turn.gateway.cancelled) == 1


async def test_a_stop_right_after_a_channel_decline_cancels_a_busy_thread(
    monkeypatch, workspace
):
    """The chat's /stop lands while the queued close waits: it cancels the
    runs, and the chat is not told to wait for them."""
    no_config_rule(monkeypatch)
    agent = parked_agent()
    published: list[str] = []
    monkeypatch.setattr(
        tui_mod._ch_mod,
        "publish_to_channel_origin",
        lambda _tid, notice: published.append(notice),
    )

    async def _stop_then_busy(self, target, thread_id, *, timeout):
        display_mod.request_stream_cancel("tui-stop-late")
        return False

    def _hold_close(app):
        app._runtime_gateways.graph_gateway.hold_close = asyncio.Event()

    monkeypatch.setattr(FakeGraphGateway, "wait_until_idle", _stop_then_busy)
    try:
        turn = await _turn(
            monkeypatch,
            workspace,
            [[approval_interrupt(1), DONE], FINISHED],
            agent,
            channel_hitl_fn=lambda _reqs, human_budget_exhausted=False: ApprovalOutcome(
                prompted=True, rejected=True
            ),
            cancel_scope="tui-stop-late",
            prepare=_hold_close,
        )
    finally:
        display_mod.discard_stream_cancel("tui-stop-late")
    assert _written(agent) == []
    assert len(turn.gateway.cancelled) == 1
    assert published == []


# -- Ctrl+C, through the real action (it cancels the turn's task) ------------------------------


@pytest.mark.parametrize(
    ("press", "cancelled"),
    [
        pytest.param(True, 1, id="ctrl-c"),
        # Quit is no stop: the pause is left for the next message.
        pytest.param(False, 0, id="quit"),
    ],
)
async def test_a_stop_on_the_open_widget_of_a_busy_thread_cancels_only_on_ctrl_c(
    monkeypatch, workspace, press, cancelled
):
    """Ctrl+C refuses the approval and cancels a busy thread's runs; quitting
    cancels nothing."""
    no_config_rule(monkeypatch)
    agent = parked_agent()

    def _busy(app):
        app._runtime_gateways.graph_gateway.idle = False

    def _reached(app) -> bool:
        if app._approval_future is None:
            return False
        if not press:
            app._run_task.cancel()
        return True

    turn = await ctrl_c_turn(
        monkeypatch,
        workspace,
        [[approval_interrupt(1), DONE], FINISHED],
        agent,
        hold=None,
        when=_reached,
        prepare=_busy,
        press=press,
    )
    assert len(turn.gateway.requests) == 1
    assert _close_waits(turn.gateway) == [0]
    assert len(turn.gateway.cancelled) == cancelled
    assert _written(agent) == []


async def test_ctrl_c_on_the_open_widget_does_not_cancel_the_turn(
    monkeypatch, workspace
):
    """Ctrl+C answers the open approval; the turn's task is not cancelled, so
    the close runs in a task whose cancellation still means what it says."""
    import EvoScientist.backends as backends_mod

    no_config_rule(monkeypatch)
    agent = parked_agent()
    cancelling: list[int] = []
    close = backends_mod.close_parked_checkpoint

    async def _watched(*args, **kwargs):
        cancelling.append(asyncio.current_task().cancelling())
        return await close(*args, **kwargs)

    def _press(app):
        if app._approval_future is None:
            return False
        app.post_message(Key("ctrl+c", None))
        app.post_message(Key("x", "x"))  # typed before the turn has run again
        return True

    monkeypatch.setattr(backends_mod, "close_parked_checkpoint", _watched)
    turn = await ctrl_c_turn(
        monkeypatch,
        workspace,
        [[approval_interrupt(1)], FINISHED],
        agent,
        hold=asyncio.Event(),  # never set: Ctrl+C alone has to end the turn
        when=_press,
        prepare=lambda app: app.query_one("#prompt").insert("a draft"),
        press=False,
    )
    assert cancelling == [0]
    assert turn.cancelled is False
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [REJECTED]
    # Ctrl+C is a stop, so the close does not wait for the paused run.
    assert _close_waits(turn.gateway) == [0]
    # An idle thread has no run to stop.
    assert turn.gateway.cancelled == []


@pytest.mark.parametrize(
    ("how", "expected"), [("refused", REJECTED), ("unanswered", UNANSWERED)]
)
async def test_ctrl_c_while_the_declined_widget_is_removed_still_closes(
    monkeypatch, workspace, how, expected
):
    """The decline is on record, with its own reason, before anything else is
    awaited: a Ctrl+C that lands while the widget is removed finds it, and
    the input the widget had switched off comes back."""
    from EvoScientist.cli.widgets.approval_widget import ApprovalWidget

    no_config_rule(monkeypatch)
    agent = parked_agent()
    removing: list[int] = []
    remove = ApprovalWidget.remove

    async def _slow_remove(self):
        remove(self)  # the removal itself is under way
        removing.append(1)
        await asyncio.Event().wait()

    monkeypatch.setattr(ApprovalWidget, "remove", _slow_remove)
    prepare = None
    if how == "refused":

        def prepare(app):
            widget_answers(monkeypatch, app, REJECTING)

    else:
        monkeypatch.setattr(tui_mod, "_APPROVAL_WIDGET_TIMEOUT", 0.05)
    turn = await ctrl_c_turn(
        monkeypatch,
        workspace,
        [[approval_interrupt(1), DONE], FINISHED],
        agent,
        hold=None,
        when=lambda _app: bool(removing),
        prepare=prepare,
    )
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [expected]
    assert turn.input_off is False


async def test_two_ctrl_c_at_once_on_the_widget_leave_no_widget_behind(
    monkeypatch, workspace
):
    """Both keys are handled before the turn runs again: the first refused
    the approval and the second finds it answered, so it cancels nothing."""
    no_config_rule(monkeypatch)
    agent = parked_agent()
    turn = await ctrl_c_turn(
        monkeypatch,
        workspace,
        [[approval_interrupt(1), DONE], FINISHED],
        agent,
        hold=None,
        when=lambda app: app._approval_future is not None,
        again_when=lambda: True,
    )
    assert _closed(agent) == [REJECTED]
    assert turn.cancel_requests == 0
    assert turn.dialogs_left == 0
    assert turn.input_off is False


async def test_approve_all_then_ctrl_c_at_once_grants_nothing(monkeypatch, workspace):
    """The choice and the key are handled before the turn runs again. The
    stop refuses the approval, so the session grant chosen with it is not kept."""
    no_config_rule(monkeypatch)
    agent = parked_agent()

    def _choose_then_press(app):
        if app._approval_future is None:
            return False
        app._approval_future.set_result(GRANTING)
        app.action_request_quit()
        return True

    turn = await ctrl_c_turn(
        monkeypatch,
        workspace,
        [[approval_interrupt(1), DONE], FINISHED],
        agent,
        hold=None,
        when=_choose_then_press,
        press=False,
    )
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [REJECTED]
    assert turn.session_grant is False


# The pause, the call it is parked at, and how a Ctrl+C closes it.
_APPROVAL = (approval_interrupt(1), {}, REJECTED)
_QUESTION = (
    choices_interrupt(["yes"]),
    {"name": "ask_user", "next": ("tools",)},
    ("did not finish", "stopped", False),
)


@pytest.mark.parametrize(
    ("widget", "pause", "call", "expected"),
    [(ApprovalWidget, *_APPROVAL), (AskUserWidget, *_QUESTION)],
    ids=["approval", "question"],
)
async def test_ctrl_c_while_a_dialog_mounts_leaves_no_widget_behind(
    monkeypatch, workspace, widget, pause, call, expected
):
    """The key lands before the wait for an answer has started, so it cancels
    the turn. The widget that was being mounted must not stay on screen."""
    no_config_rule(monkeypatch)
    agent = parked_agent(**call)
    pressed: list[int] = []
    compose = widget.compose

    def _pressed_at_mount(self):
        pressed.append(1)
        self.app.action_request_quit()
        return compose(self)

    monkeypatch.setattr(widget, "compose", _pressed_at_mount)
    turn = await ctrl_c_turn(
        monkeypatch,
        workspace,
        [[pause, DONE], FINISHED],
        agent,
        hold=None,
        when=lambda _app: bool(pressed),
        press=False,
    )
    assert turn.cancel_requests == 1
    assert _closed(agent) == [expected]
    assert turn.dialogs_left == 0
    assert turn.input_off is False


@pytest.mark.parametrize("was_open", [False, True], ids=["new", "was open"])
@pytest.mark.parametrize(
    ("pause", "call", "expected"), [_APPROVAL, _QUESTION], ids=["approval", "question"]
)
async def test_ctrl_c_while_a_dialog_waits_for_the_typing_to_stop(
    monkeypatch, workspace, pause, call, expected, was_open
):
    no_config_rule(monkeypatch)
    agent = parked_agent(**call)

    def _paste(app):
        monkeypatch.setattr(tui_mod, "TYPING_PAUSE", 60)
        app.post_message(Paste("next"))

    def _waits(app):
        return app.query_one("#input-row").border_title

    def _paste_and_press(app):
        if not (app._approval_future or app._ask_user_future):
            return False
        _paste(app)
        app.post_message(Key("ctrl+c", None))  # before the turn has run again
        return True

    turn = await ctrl_c_turn(
        monkeypatch,
        workspace,
        [[pause, DONE], FINISHED],
        agent,
        hold=None,
        when=_paste_and_press if was_open else _waits,
        prepare=None if was_open else _paste,
        press=not was_open,
    )
    assert turn.cancel_requests == 1
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [expected]
    assert not turn.input_title
    assert turn.dialogs_left == 0


async def test_a_second_ctrl_c_while_the_stream_shuts_down_still_closes(
    monkeypatch, workspace
):
    """Ctrl+C on the widget ends the turn; the stream is slow to close and a
    second Ctrl+C lands there. The rows are settled and the decline is closed."""
    no_config_rule(monkeypatch)
    agent = parked_agent()
    closing: list[int] = []

    async def _slow_to_close(_request):
        try:
            yield {"type": "tool_call", "id": "call-1", "name": "execute", "args": {}}
            yield approval_interrupt(1)
            yield DONE
        finally:
            closing.append(1)
            await asyncio.Event().wait()

    turn = await ctrl_c_turn(
        monkeypatch,
        workspace,
        [],
        agent,
        hold=None,
        when=lambda app: app._approval_future is not None,
        again_when=lambda: bool(closing),
        stream=_slow_to_close,
    )
    assert _closed(agent) == [REJECTED]
    assert agent.next == ()
    assert turn.tools["call-1"][0] == "rejected"


async def test_ctrl_c_after_an_approval_while_the_stream_shuts_down_still_closes(
    monkeypatch, workspace
):
    """Approved on the widget, then Ctrl+C before the resume is sent: the
    command never ran and the approval the stop leaves is closed."""
    no_config_rule(monkeypatch)
    agent = parked_agent()
    closing: list[int] = []

    async def _slow_to_close(_request):
        try:
            yield approval_interrupt(1)
            yield DONE
        finally:
            closing.append(1)
            await asyncio.Event().wait()

    turn = await ctrl_c_turn(
        monkeypatch,
        workspace,
        [],
        agent,
        hold=None,
        when=lambda _app: bool(closing),
        prepare=lambda app: widget_answers(monkeypatch, app, APPROVING_ONCE),
        stream=_slow_to_close,
    )
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [REJECTED]
    assert agent.next == ()


async def test_ctrl_c_while_a_channel_turns_stream_shuts_down_still_closes(
    monkeypatch, workspace
):
    """A cancellation that comes without the stop flag (the turn has its own
    stop scope; the app itself never cancels a channel turn). The channel had
    approved, the resume was not sent yet and the stream is slow to close:
    the approval the cancellation leaves is closed."""
    no_config_rule(monkeypatch)
    agent = parked_agent()
    closing: list[int] = []

    async def _slow_to_close(_request):
        try:
            yield approval_interrupt(1)
            yield DONE
        finally:
            closing.append(1)
            await asyncio.Event().wait()

    def _prepare(app):
        run = app._stream_with_widgets

        def _as_a_channel_turn(text):
            return run(
                text,
                cancel_scope="tui-channel-turn",
                channel_hitl_fn=lambda _reqs, human_budget_exhausted=False: (
                    ApprovalOutcome(decisions=APPROVE, prompted=True)
                ),
            )

        monkeypatch.setattr(app, "_stream_with_widgets", _as_a_channel_turn)

    try:
        turn = await ctrl_c_turn(
            monkeypatch,
            workspace,
            [],
            agent,
            hold=None,
            when=lambda _app: bool(closing),
            prepare=_prepare,
            stream=_slow_to_close,
        )
    finally:
        display_mod.discard_stream_cancel("tui-channel-turn")
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [REJECTED]


async def test_ctrl_c_while_the_answer_is_finalized_still_closes(
    monkeypatch, workspace
):
    """The stream has ended after a decline; Ctrl+C lands in the last wait of
    the cleanup, after the rows were settled."""
    from EvoScientist.cli.widgets.assistant_message import AssistantMessage

    no_config_rule(monkeypatch)
    agent = parked_agent()
    finalizing: list[str] = []

    async def _slow_stop(_self):
        # Where the cleanup is when the answer's stream is stopped.
        finalizing.extend(
            frame.name
            for frame in traceback.extract_stack()
            if frame.name == "_preserve_active_narration"
        )
        finalizing.append("stop")
        await asyncio.Event().wait()

    monkeypatch.setattr(AssistantMessage, "stop_stream", _slow_stop)
    await ctrl_c_turn(
        monkeypatch,
        workspace,
        [
            # Text after the decline, and the stream ends without a final
            # event: the answer is still streaming when the cleanup starts.
            [approval_interrupt(1), {"type": "text", "content": "tail"}],
            FINISHED,
        ],
        agent,
        hold=None,
        when=lambda _app: bool(finalizing),
        prepare=lambda app: widget_answers(monkeypatch, app, REJECTING),
    )
    # The wait that was cut is the answer's own, not an earlier one.
    assert finalizing == ["stop"]
    assert _closed(agent) == [REJECTED]


@pytest.mark.parametrize(
    ("pause", "parked", "closed"),
    [_APPROVAL, _QUESTION],
    ids=["approval", "question"],
)
async def test_ctrl_c_while_the_answer_is_finalized_closes_the_pause(
    monkeypatch, workspace, pause, parked, closed
):
    """Answered, but Ctrl+C lands in the cleanup's last wait before the resume is
    sent: the stop refuses an approval and withdraws a question."""
    from EvoScientist.cli.widgets.assistant_message import AssistantMessage

    no_config_rule(monkeypatch)
    agent = parked_agent(**parked)
    finalizing: list[int] = []

    async def _slow_stop(_self):
        finalizing.append(1)
        await asyncio.Event().wait()

    def _prepare(app):
        widget_answers(monkeypatch, app, APPROVING_ONCE)
        answer = {"status": "answered", "answers": ["yes"]}
        monkeypatch.setattr(app, "_wait_for_ask_user", AsyncMock(return_value=answer))

    monkeypatch.setattr(AssistantMessage, "stop_stream", _slow_stop)
    turn = await ctrl_c_turn(
        monkeypatch,
        workspace,
        [[{"type": "text", "content": "head"}, pause, DONE], FINISHED],
        agent,
        hold=None,
        when=lambda _app: bool(finalizing),
        prepare=_prepare,
    )
    assert len(turn.gateway.requests) == 1
    assert _close_waits(turn.gateway) == [0]
    assert _closed(agent) == [closed]


async def test_ctrl_c_at_a_chats_approval_refuses_it(monkeypatch, workspace):
    """Ctrl+C in the terminal while the chat is asked to approve: a refusal, also
    when the chat has answered a question before it in the same stream."""
    no_config_rule(monkeypatch)
    agent = parked_agent()
    asked, replied = threading.Event(), threading.Event()

    def _unanswered(_reqs, human_budget_exhausted=False):
        asked.set()
        replied.wait(10)
        return ApprovalOutcome(prompted=True)

    def _prepare(app):
        run = app._stream_with_widgets

        def _as_a_channel_turn(text):
            return run(
                text,
                cancel_scope="tui-channel-turn",
                channel_ask_user_fn=lambda _event: {
                    "status": "answered",
                    "answers": ["yes"],
                },
                channel_hitl_fn=_unanswered,
            )

        app._channel_cancel_scope = "tui-channel-turn"
        monkeypatch.setattr(app, "_stream_with_widgets", _as_a_channel_turn)

    try:
        turn = await ctrl_c_turn(
            monkeypatch,
            workspace,
            [
                [
                    # Real interrupt ids, so the answer is held for one resume.
                    {**ASK, "interrupt_id": "1" * 32},
                    {**approval_interrupt(1), "interrupt_id": "2" * 32},
                ],
                FINISHED,
            ],
            agent,
            hold=None,
            when=lambda _app: asked.is_set(),
            prepare=_prepare,
        )
    finally:
        replied.set()
        display_mod.discard_stream_cancel("tui-channel-turn")
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [REJECTED]


async def test_a_cancellation_in_the_last_step_after_a_channel_approval_closes(
    monkeypatch, workspace
):
    """A channel turn has its own stop scope, so only the cancellation itself
    says the turn was stopped while the approved resume was still unsent."""
    from EvoScientist.cli.widgets.assistant_message import AssistantMessage

    no_config_rule(monkeypatch)
    agent = parked_agent()
    finalizing: list[int] = []

    async def _slow_stop(_self):
        finalizing.append(1)
        await asyncio.Event().wait()

    monkeypatch.setattr(AssistantMessage, "stop_stream", _slow_stop)

    def _prepare(app):
        run = app._stream_with_widgets

        def _as_a_channel_turn(text):
            return run(
                text,
                cancel_scope="tui-channel-turn",
                channel_hitl_fn=lambda _reqs, human_budget_exhausted=False: (
                    ApprovalOutcome(decisions=APPROVE, prompted=True)
                ),
            )

        monkeypatch.setattr(app, "_stream_with_widgets", _as_a_channel_turn)

    try:
        turn = await ctrl_c_turn(
            monkeypatch,
            workspace,
            [
                [{"type": "text", "content": "head"}, approval_interrupt(1), DONE],
                FINISHED,
            ],
            agent,
            hold=None,
            when=lambda _app: bool(finalizing),
            prepare=_prepare,
        )
    finally:
        display_mod.discard_stream_cancel("tui-channel-turn")
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [REJECTED]


async def test_a_stream_that_fails_to_shut_down_after_a_decline_is_still_closed(
    monkeypatch, workspace
):
    """Not a cancellation: the stream's own shutdown raises. The error goes
    on its way, and the decline is closed before it does."""
    no_config_rule(monkeypatch)
    agent = parked_agent()

    async def _breaks_on_close(_request):
        try:
            yield {"type": "tool_call", "id": "call-1", "name": "execute", "args": {}}
            yield approval_interrupt(1)
            yield DONE
        finally:
            raise RuntimeError("stream shutdown failed")

    with pytest.raises(RuntimeError, match="stream shutdown failed"):
        await ctrl_c_turn(
            monkeypatch,
            workspace,
            [],
            agent,
            hold=None,
            when=lambda app: app._approval_future is not None,
            stream=_breaks_on_close,
        )
    assert _closed(agent) == [REJECTED]
    assert agent.next == ()


async def test_an_answer_that_fails_to_finalize_after_a_decline_is_still_closed(
    monkeypatch, workspace
):
    from EvoScientist.cli.widgets.assistant_message import AssistantMessage

    no_config_rule(monkeypatch)
    agent = parked_agent()

    async def _fails(_self):
        raise RuntimeError("cannot finalize")

    monkeypatch.setattr(AssistantMessage, "stop_stream", _fails)
    with pytest.raises(RuntimeError, match="cannot finalize"):
        await _turn(
            monkeypatch,
            workspace,
            [[approval_interrupt(1), {"type": "text", "content": "tail"}], FINISHED],
            agent,
            prepare=lambda app: widget_answers(monkeypatch, app, REJECTING),
        )
    assert _closed(agent) == [REJECTED]


async def test_ctrl_c_after_a_decline_while_sibling_work_runs_still_closes(
    monkeypatch, workspace
):
    """The user declines, sibling work keeps the stream open, then Ctrl+C cancels
    the turn's task: the decline is still recorded."""
    no_config_rule(monkeypatch)
    agent = parked_agent()
    declined: list[int] = []

    def _prepare(app):
        async def _reject(_widget):
            declined.append(1)
            return REJECTING

        monkeypatch.setattr(app, "_wait_for_approval", _reject)

    turn = await ctrl_c_turn(
        monkeypatch,
        workspace,
        [
            [
                *FIVE_FINISHED_TOOLS,
                {"type": "tool_call", "id": "call-1", "name": "execute", "args": {}},
                approval_interrupt(1),
            ],
            FINISHED,
        ],
        agent,
        hold=asyncio.Event(),  # never set: the sibling is still working
        when=lambda _app: bool(declined),
        prepare=_prepare,
    )
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [REJECTED]
    assert agent.next == ()
    assert turn.tools["call-1"][0] == "rejected"
    assert len(turn.tools) == 6
    assert all(shown for _status, shown in turn.tools.values())


async def test_ctrl_c_without_a_decline_closes_nothing(monkeypatch, workspace):
    """A plain stop of a running turn writes nothing to the thread."""
    agent = parked_agent()
    turn = await ctrl_c_turn(
        monkeypatch,
        workspace,
        [
            [{"type": "tool_call", "id": "call-1", "name": "execute", "args": {}}],
            FINISHED,
        ],
        agent,
        hold=asyncio.Event(),
        when=lambda app: bool(app.query(ToolCallWidget)),
    )
    assert len(turn.gateway.requests) == 1
    assert agent.updates == []
    assert turn.tools["call-1"][0] == "interrupted"


class _NeverFinishesClosing(FakeCheckpointAgent):
    """The first write lands, then the close hangs (a slow store)."""

    closing = False

    async def aupdate_state(self, _config, values, as_node=None):
        await super().aupdate_state(_config, values, as_node)
        self.closing = True
        await asyncio.Event().wait()


async def test_a_second_ctrl_c_during_the_close_still_marks_the_declined_call(
    monkeypatch, workspace, caplog
):
    """Ctrl+C after a decline starts the close; a second one cancels it. The
    declined call does not keep spinning and the cut close is reported once."""
    no_config_rule(monkeypatch)
    call = {"name": "execute", "args": {}, "id": "call-1", "type": "tool_call"}
    agent = _NeverFinishesClosing(
        next=BEFORE_TOOLS,
        values={"messages": [AIMessage(content="", tool_calls=[call])]},
    )
    declined: list[int] = []

    def _prepare(app):
        async def _reject(_widget):
            declined.append(1)
            return REJECTING

        monkeypatch.setattr(app, "_wait_for_approval", _reject)

    with caplog.at_level(logging.WARNING, logger="EvoScientist"):
        turn = await ctrl_c_turn(
            monkeypatch,
            workspace,
            [
                [
                    {
                        "type": "tool_call",
                        "id": "call-1",
                        "name": "execute",
                        "args": {},
                    },
                    approval_interrupt(1),
                ],
                FINISHED,
            ],
            agent,
            hold=asyncio.Event(),
            when=lambda _app: bool(declined),
            prepare=_prepare,
            again_when=lambda: agent.closing,
        )
    assert turn.tools["call-1"][0] == "rejected"
    assert len(agent.updates) == 1  # the close was cut after its first write
    cut = [
        r
        for r in caplog.records
        if r.levelno >= logging.WARNING and "checkpoint" in r.getMessage().lower()
    ]
    assert len(cut) == 1
    assert "cancelled" in cut[0].getMessage()


async def test_ctrl_c_during_the_close_after_the_stream_still_marks_the_declined_call(
    monkeypatch, workspace, caplog
):
    """The stream ends by itself after the decline; one Ctrl+C lands while the
    close is writing."""
    no_config_rule(monkeypatch)
    call = {"name": "execute", "args": {}, "id": "call-1", "type": "tool_call"}
    agent = _NeverFinishesClosing(
        next=BEFORE_TOOLS,
        values={"messages": [AIMessage(content="", tool_calls=[call])]},
    )
    with caplog.at_level(logging.WARNING, logger="EvoScientist"):
        turn = await ctrl_c_turn(
            monkeypatch,
            workspace,
            [
                [
                    {
                        "type": "tool_call",
                        "id": "call-1",
                        "name": "execute",
                        "args": {},
                    },
                    approval_interrupt(1),
                    DONE,
                ],
                FINISHED,
            ],
            agent,
            hold=None,
            when=lambda _app: agent.closing,
            prepare=lambda app: widget_answers(monkeypatch, app, REJECTING),
        )
    assert turn.tools["call-1"][0] == "rejected"
    assert len(agent.updates) == 1
    cut = [
        r
        for r in caplog.records
        if r.levelno >= logging.WARNING and "checkpoint" in r.getMessage().lower()
    ]
    assert len(cut) == 1
    assert "cancelled" in cut[0].getMessage()


async def _mounted_approval(app) -> ApprovalWidget:
    widget = ApprovalWidget([{"name": "execute", "args": {}}])
    await app.query_one("#chat").mount(widget)
    return widget


async def _open_wait(app, widget):
    """A wait for an approval, started as the app's turn task."""
    wait = asyncio.ensure_future(app._wait_for_approval(widget))
    for _ in range(200):
        await asyncio.sleep(0.01)
        if app._approval_future is not None:
            break
    app._run_task = wait
    app._busy = True
    return wait


async def test_an_approval_takes_no_focus_before_it_opens(monkeypatch, workspace):
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        widget = await _mounted_approval(app)
        await pilot.press("shift+tab")
        assert not widget.has_focus


async def test_the_timeout_mark_does_not_leak_into_the_next_wait(
    monkeypatch, workspace
):
    """A wait that ran out, then a wait that Ctrl+C ends: the second is not a timeout."""
    app = await capture_app(monkeypatch, workspace)
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            widget = await _mounted_approval(app)
            monkeypatch.setattr(tui_mod, "_APPROVAL_WIDGET_TIMEOUT", 0.05)
            assert await app._wait_for_approval(widget) is None
            assert app._approval_timed_out is True

            monkeypatch.setattr(tui_mod, "_APPROVAL_WIDGET_TIMEOUT", 30.0)
            wait = await _open_wait(app, widget)
            app.action_request_quit()
            assert await wait is None
            assert app._approval_timed_out is False
            assert wait.cancelled() is False
    finally:
        display_mod.discard_stream_cancel()


async def test_a_cancelled_wait_is_a_cancellation_not_an_answer(monkeypatch, workspace):
    """Only Ctrl+C answers the open approval; cancelling the task still cancels it."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        wait = await _open_wait(app, await _mounted_approval(app))
        wait.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wait
        assert app._approval_future is None
        app._run_task = None
        app._busy = False


# -- #629: answers held until the run stops ------------------------------------------


def _pause(n: int) -> dict:
    """An approval keyed by a real interrupt id, so answers share one resume."""
    return {**approval_interrupt(n), "interrupt_id": str(n) * 32}


async def test_a_stream_that_fails_after_an_answer_resumes_nothing(
    monkeypatch, workspace
):
    """The held answer goes with the failed stream; its pause is closed."""
    no_config_rule(monkeypatch)
    agent = parked_agent()
    agent.interrupts = (SimpleNamespace(id="1" * 32),)

    async def _failing(_request):
        yield _pause(1)
        raise RuntimeError("stream broke")

    turn = await _turn(
        monkeypatch,
        workspace,
        None,
        agent,
        stream=_failing,
        prepare=lambda app: widget_answers(monkeypatch, app, APPROVING_ONCE),
    )
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [UNANSWERED]


async def test_a_run_stopped_at_answered_pauses_shows_no_answer_of_its_own(
    monkeypatch, workspace
):
    """The ``done`` of a run that stopped at answered pauses is not the turn's
    end: the answer comes once, with the resumed run's."""
    no_config_rule(monkeypatch)
    agent = parked_agent()
    turn = await _turn(
        monkeypatch,
        workspace,
        [
            [
                {"type": "text", "content": "before the pause"},
                {"type": "usage_stats", "input_tokens": 10, "output_tokens": 5},
                _pause(1),
                {"type": "done", "response": "before the pause"},
            ],
            TAIL,
        ],
        agent,
        prepare=lambda app: widget_answers(monkeypatch, app, APPROVING_ONCE),
    )
    assert len(turn.gateway.requests) == 2
    assert turn.texts == ["before the pause\n\ntail"]
    assert turn.usage_lines == 1


async def test_a_spent_budget_still_resumes_the_answers_it_holds(
    monkeypatch, workspace
):
    """The budget refuses the second approval of the run: the first, already
    approved, is resumed alone, and the pause left is closed at the limit."""
    no_config_rule(monkeypatch)
    agent = parked_agent()
    outcomes = iter(
        [
            ApprovalOutcome(decisions=list(APPROVE), prompted=True),
            ApprovalOutcome(budget_exhausted=True),
            ApprovalOutcome(budget_exhausted=True),
        ]
    )
    turn = await _turn(
        monkeypatch,
        workspace,
        [[_pause(1), _pause(2), DONE], [_pause(2), DONE], FINISHED],
        agent,
        channel_hitl_fn=lambda _reqs, human_budget_exhausted=False: next(outcomes),
    )
    assert len(turn.gateway.requests) == 2
    assert turn.gateway.requests[1].message.resume == {"1" * 32: {"decisions": APPROVE}}
    pause = turn.gateway.requests[0].turn_pause
    assert pause is not None
    assert turn.gateway.requests[1].turn_pause is pause
    assert _closed(agent) == [ROUND_LIMIT]
    assert HITL_BUDGET_STOP_NOTICE in turn.response


async def test_a_question_and_an_approval_share_one_resume(monkeypatch, workspace):
    no_config_rule(monkeypatch)
    agent = parked_agent()
    answer = {"answers": ["yes"], "status": "answered"}
    question = {**ASK, "interrupt_id": "3" * 32}
    turn = await _turn(
        monkeypatch,
        workspace,
        [[question, _pause(1), DONE], TAIL],
        agent,
        prepare=lambda app: widget_answers(monkeypatch, app, APPROVING_ONCE),
        channel_ask_user_fn=lambda _event: answer,
    )
    assert [request.message.resume for request in turn.gateway.requests[1:]] == [
        {"3" * 32: answer, "1" * 32: {"decisions": APPROVE}}
    ]
    assert _closed(agent) == []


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
    monkeypatch, workspace, granted, carries
):
    from EvoScientist.backends import HITL_APPROVE_ALL_KEY

    no_config_rule(monkeypatch)
    agent = parked_agent()
    outcomes = iter(
        ApprovalOutcome(decisions=list(APPROVE), session_granted=g) for g in granted
    )
    turn = await _turn(
        monkeypatch,
        workspace,
        [[_pause(1), _pause(2), DONE], TAIL],
        agent,
        channel_hitl_fn=lambda _reqs, human_budget_exhausted=False: next(outcomes),
    )
    assert len(turn.gateway.requests) == 2
    extra = turn.gateway.requests[1].configurable_extra or {}
    assert bool(extra.get(HITL_APPROVE_ALL_KEY)) is carries


async def test_after_a_spent_budget_a_config_rule_approval_is_not_held(
    monkeypatch, workspace
):
    """The budget refuses a human prompt; a later approval that config rules
    would answer is not held either, so nothing is resumed."""
    import EvoScientist.channels.interaction as interaction_mod

    snapshots = iter([(None, {}), (list(APPROVE), {})])
    monkeypatch.setattr(
        interaction_mod,
        "config_policy_snapshot",
        lambda _reqs, _settings=None: next(snapshots),
    )
    # Only a human prompt is over the budget.
    monkeypatch.setattr(
        tui_mod, "hitl_budget_stop", lambda *, needs_human, **_k: needs_human
    )
    agent = parked_agent()
    turn = await _turn(
        monkeypatch,
        workspace,
        [[_pause(1), _pause(2), DONE], FINISHED],
        agent,
    )
    assert len(turn.gateway.requests) == 1
    assert _closed(agent) == [ROUND_LIMIT]


@pytest.mark.parametrize("before", ["", "A line.\n\n" * 40], ids=["short", "full"])
@pytest.mark.parametrize("question", [False, True], ids=["approval", "question"])
async def test_a_long_dialog_keeps_its_options_on_screen(
    monkeypatch, tmp_path, question, before
):
    """The dialog, or text of the same turn, is what makes the chat scroll.
    A smaller terminal must not hide the options either."""
    from textual.events import Resize
    from textual.geometry import Size

    no_config_rule(monkeypatch)
    brief = "\n".join(f"Step {n}" for n in range(45))
    args = {"subagent_type": "writing-agent", "description": brief}
    call = {"id": "call-1", "name": "start_async_task", "args": args}
    pause = {
        "type": "interrupt",
        "interrupt_id": "approval-1",
        "action_requests": [{"name": call["name"], "args": args}],
    }
    if question:
        pause = choices_interrupt(["PDF"])
        pause["questions"][0]["question"] = brief

    chats = []

    async def stream(_request):
        if before:
            yield {"type": "text", "content": before}
            while not chats[0].max_scroll_y:
                await asyncio.sleep(0.01)
        for event in ({"type": "tool_call", **call}, pause, DONE):
            yield event

    def options_shown(app):
        chat = app.query_one("#chat").region
        options = [o for o in app.query(".approval-option, .ask-choice") if o.display]
        return bool(options) and all(
            option.region.height and chat.contains_region(option.region)
            for option in options
        )

    def shown_at_both_sizes(app):
        if not options_shown(app):
            return False
        if app.size.height == 30:
            return app.query_one("#chat").region.height < 30
        app._driver._size = smaller = Size(120, 30)
        app.post_message(Resize(smaller, smaller))
        return False

    await ctrl_c_turn(
        monkeypatch,
        tmp_path,
        None,
        None,
        hold=None,
        when=shown_at_both_sizes,
        prepare=lambda app: chats.append(app.query_one("#chat")),
        stream=stream,
        size=(120, 45),
    )
