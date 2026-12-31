"""Tests for async sub-agent auto-notification."""

import asyncio
import json
import queue
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from EvoScientist.cli import async_notifier
from EvoScientist.cli.async_notifier import (
    dedup_notifications,
    drain_notifications,
    format_batch_message,
    format_notification_lines,
)
from EvoScientist.gateway import GraphTarget, LocalGraphGateway
from tests.fakes.common import FakeGraphGateway, plain


async def test_read_async_tasks_from_gateway_reads_state_values():
    gateway = FakeGraphGateway(
        state_values={
            "async_tasks": {
                "task-1": {"status": "success"},
            }
        }
    )

    tasks = await async_notifier.read_async_tasks_from_gateway(
        gateway,
        GraphTarget(local_graph=MagicMock()),
        "tid",
    )

    assert tasks == {"task-1": {"status": "success"}}


async def test_a_turn_reports_the_runs_it_announces_or_first_sees_finished():
    def task(run_id, status="success", updated="2026-01-01T00:00:05Z"):
        return {"run_id": run_id, "status": status, "last_updated_at": updated}

    gateway = FakeGraphGateway(
        state_values={
            "async_tasks": {
                "announced": task("a", "running"),
                "checked": task("b"),
                "earlier": task("c", updated="2026-01-01T00:00:03Z"),
                "still-running": task("d", "running"),
                "failed": task("e", "error"),
                "told-before": task("f"),
                "revised": task("h", "running"),
            },
            "notified_async_runs": {
                "a": "announced",
                "f": "told-before",
                "g": "revised",
            },
        }
    )

    async def reported():
        return await async_notifier.runs_reported_by_turn(
            gateway,
            GraphTarget(),
            "tid",
            since="2026-01-01T00:00:04Z",
            announced={"a": "announced", "g": "revised"},
        )

    assert await reported() == {"announced": "a", "checked": "b"}

    gateway.get_state_values = AsyncMock(side_effect=TimeoutError)
    assert await reported() == {"announced": "a", "revised": "g"}


# ============================================================================
# Tests for drain_notifications, dedup_notifications, format_batch_message
# ============================================================================


def test_format_notification_lines_returns_decorated_block():
    """Output is: divider with 'Agent' inset, body lines, plain bottom divider."""
    notifs = [
        async_notifier.AsyncTaskNotification("t1", "writing-agent", "success", "", ""),
        async_notifier.AsyncTaskNotification("t2", "data-agent", "error", "", ""),
        async_notifier.AsyncTaskNotification("t3", "code-agent", "cancelled", "", ""),
    ]
    lines = format_notification_lines(notifs)
    # top divider (with title) + 3 body lines + bottom divider = 5
    assert len(lines) == 5
    # Top divider — open-right frame with ornaments: "╭── ✦ Agent ✦ ─────"
    top_text, top_style = lines[0]
    assert "Agent" in top_text
    assert "✦" in top_text
    assert top_text.startswith("╭")
    assert top_text.endswith("─")  # open right side
    assert top_style == "dim"
    # Body lines (indented, "-agent" suffix stripped)
    text1, style1 = lines[1]
    text2, style2 = lines[2]
    text3, style3 = lines[3]
    assert text1.startswith("     ")
    assert "writing" in text1
    assert "writing-agent" not in text1
    assert "success" in text1
    assert "✔" in text1
    assert style1.startswith("#")
    assert " data " in text2
    assert "data-agent" not in text2
    assert "error" in text2
    assert "✗" in text2
    assert style2 == "red"
    assert " code " in text3
    assert "code-agent" not in text3
    assert "cancelled" in text3
    assert "⚠" in text3
    assert style3 == "yellow"
    # Bottom divider — open-right frame, same width as top
    bot_text, bot_style = lines[4]
    assert "Agent" not in bot_text
    assert bot_text.startswith("╰")
    assert bot_text.endswith("─")
    assert len(bot_text) == len(top_text)
    assert bot_style == "dim"


def test_format_notification_lines_empty_returns_empty():
    """format_notification_lines returns an empty list for no notifications."""
    lines = format_notification_lines([])
    assert lines == []


def test_format_notification_lines_renders_prompt_when_provided():
    """When prompt is set, the body line shows `Task: <prompt preview>`."""
    notifs = [
        async_notifier.AsyncTaskNotification(
            task_id="019dfe2f-aaaa",
            agent_name="writing-agent",
            status="success",
            received_at="",
            prompt="请用中文写一段关于量子叠加的简短介绍",
        ),
    ]
    lines = format_notification_lines(notifs)
    # top divider (with title) + 1 body + bottom divider = 3
    assert len(lines) == 3
    body_text, _style = lines[1]
    assert "Task:" in body_text
    assert "量子叠加" in body_text
    assert "writing" in body_text
    assert "writing-agent" not in body_text
    assert "success" in body_text


def test_format_notification_lines_truncates_long_prompt():
    """Prompts longer than 60 chars get truncated with an ellipsis."""
    long_prompt = "x" * 200
    notifs = [
        async_notifier.AsyncTaskNotification(
            task_id="t1",
            agent_name="agent",
            status="success",
            received_at="",
            prompt=long_prompt,
        ),
    ]
    # Body line is at index 1: [top divider with title, body, bottom divider]
    body_text = format_notification_lines(notifs)[1][0]
    assert "…" in body_text
    assert "x" * 200 not in body_text


def test_format_notification_lines_collapses_newlines_in_prompt():
    """Multi-line prompts collapse to single line for the visual."""
    notifs = [
        async_notifier.AsyncTaskNotification(
            task_id="t1",
            agent_name="agent",
            status="success",
            received_at="",
            prompt="line one\nline two\nline three",
        ),
    ]
    body_text = format_notification_lines(notifs)[1][0]
    assert "\n" not in body_text
    assert "line one line two" in body_text


def test_format_notification_lines_falls_back_to_task_id_when_no_prompt():
    """Without a prompt, fall back to the short task_id."""
    notifs = [
        async_notifier.AsyncTaskNotification(
            "019dfe2f-821a-7d43-ac5b-6bb8781be5cf",
            "writing-agent",
            "success",
            "",
            "",  # no prompt
        ),
    ]
    body_text = format_notification_lines(notifs)[1][0]
    assert "019dfe2f" in body_text
    assert "e5cf" in body_text
    assert "Task:" not in body_text


def test_format_notification_lines_timeout_uses_warning_icon():
    """Timeout and interrupted statuses get the warning icon and yellow style."""
    for status in ("timeout", "interrupted"):
        notifs = [
            async_notifier.AsyncTaskNotification("t", "some-agent", status, "", "")
        ]
        lines = format_notification_lines(notifs)
        # top divider with title + 1 body + bottom divider = 3
        assert len(lines) == 3
        body_text, body_style = lines[1]
        assert "⚠" in body_text
        assert body_style == "yellow"
        assert status in body_text


def test_format_notification_lines_untracked_process_uses_warning_icon():
    notifs = [
        async_notifier.AsyncTaskNotification(
            "proc-1", "demo", "untracked", "", "sleep 5", kind="bg-process", pid=4242
        )
    ]
    [top, (body_text, body_style), _] = format_notification_lines(notifs)
    assert "Background" in top[0]
    assert "⚠" in body_text
    assert body_style == "yellow"
    assert "sleep 5" in body_text
    assert "untracked" in body_text


def test_drain_returns_all_pending_and_empties_queue():
    """drain_notifications pulls every pending notification and empties queue."""
    # Add three notifications
    for tid in ("a", "b", "c"):
        async_notifier._notification_queue.put(
            async_notifier.AsyncTaskNotification(tid, "x", "success", "", "")
        )

    drained = drain_notifications()
    assert [n.task_id for n in drained] == ["a", "b", "c"]
    assert async_notifier._notification_queue.empty()


def test_dedup_skips_tasks_already_checked_after_terminal():
    """dedup_notifications skips tasks with terminal status and last_checked_at >= last_updated_at."""
    async_tasks: async_notifier.AsyncTasksState = {
        "a": {
            "status": "success",
            "last_checked_at": "2026-05-06T12:01:00Z",
            "last_updated_at": "2026-05-06T12:00:00Z",
        },  # already known → skip
        "b": {
            "status": "success",
            "last_checked_at": "2026-05-06T12:00:00Z",
            "last_updated_at": "2026-05-06T12:00:30Z",
        },  # checked stale → keep
        "c": {
            "status": "running",
            "last_checked_at": "",
            "last_updated_at": "",
        },  # not terminal → keep
    }
    notifs = [
        async_notifier.AsyncTaskNotification("a", "x", "success", "", ""),
        async_notifier.AsyncTaskNotification("b", "x", "success", "", ""),
        async_notifier.AsyncTaskNotification(
            "d", "x", "success", "", ""
        ),  # not in map → keep
    ]
    survivors = dedup_notifications(notifs, async_tasks)
    assert [n.task_id for n in survivors] == ["b", "d"]


def test_format_batch_message_multiple():
    """format_batch_message handles multiple notifications as separate JSON lines."""
    notifs = [
        async_notifier.AsyncTaskNotification(
            task_id="t1",
            agent_name="writing-agent",
            status="success",
            received_at="2026-05-07T12:00:00Z",
            prompt="A",
        ),
        async_notifier.AsyncTaskNotification(
            task_id="t2",
            agent_name="data-analysis-agent",
            status="error",
            received_at="2026-05-07T12:00:01Z",
            prompt="B",
        ),
    ]
    msg = format_batch_message(notifs)
    lines = msg.splitlines()
    assert lines[0] == "[Async tasks update]"
    obj1 = json.loads(lines[1])
    obj2 = json.loads(lines[2])
    assert obj1 == {
        "agent": "writing-agent",
        "kind": "agent",
        "status": "success",
        "task_id": "t1",
    }
    assert obj2 == {
        "agent": "data-analysis-agent",
        "kind": "agent",
        "status": "error",
        "task_id": "t2",
    }
    assert "check_async_task" in msg.lower()  # hint to LLM
    assert async_notifier.UNTRACKED_HINT not in msg


def _untracked(task_id="proc-1", pid=4242):
    return async_notifier.AsyncTaskNotification(
        task_id=task_id,
        agent_name="demo",
        status="untracked",
        received_at="2026-11-03T12:00:00Z",
        prompt="sleep 5",
        kind="bg-process",
        pid=pid,
        started_at="2026-11-03T11:00:00Z",
    )


def test_format_batch_message_untracked_process_gets_pid_and_its_own_hint():
    # check_process no longer knows the process, so the message gives what the
    # hint asks the agent to check (pid, command, start time) and the log path
    # instead of offering a fetch.
    msg = format_batch_message([_untracked()])
    lines = msg.splitlines()
    assert json.loads(lines[1]) == {
        "agent": "demo",
        "kind": "bg-process",
        "status": "untracked",
        "task_id": "proc-1",
        "pid": 4242,
        "command": "sleep 5",
        "started_at": "2026-11-03T11:00:00Z",
    }
    assert lines[2:] == [async_notifier.UNTRACKED_HINT]
    # The log path the hint names is where ``background.launch`` writes it.
    assert ".bg_processes/<task_id>.log" in msg
    assert "fetch full result" not in msg


def test_format_batch_message_untracked_without_a_start_time_omits_it():
    notice = async_notifier.AsyncTaskNotification(
        "proc-1", "demo", "untracked", "", "sleep 5", kind="bg-process", pid=1
    )
    entry = json.loads(format_batch_message([notice]).splitlines()[1])
    assert entry["command"] == "sleep 5"
    assert "started_at" not in entry


def test_format_batch_message_mixed_batch_keeps_the_fetch_hint():
    exited = async_notifier.AsyncTaskNotification(
        task_id="proc-2",
        agent_name="other",
        status="success",
        received_at="2026-11-03T12:00:00Z",
        kind="bg-process",
    )
    lines = format_batch_message([_untracked(), exited]).splitlines()
    assert "check_process (background processes)" in lines[3]
    assert lines[4] == async_notifier.UNTRACKED_HINT
    assert "pid" not in json.loads(lines[2])


def test_format_batch_message_untracked_process_offers_no_check_process():
    # The fetch hint lists only what can be fetched: a finished sub-agent next
    # to an untracked process offers check_async_task, not check_process.
    finished = async_notifier.AsyncTaskNotification(
        task_id="t1",
        agent_name="writing-agent",
        status="success",
        received_at="2026-11-03T12:00:00Z",
    )
    lines = format_batch_message([_untracked(), finished]).splitlines()
    assert "check_async_task (sub-agents)" in lines[3]
    assert "check_process" not in lines[3]
    assert lines[4] == async_notifier.UNTRACKED_HINT


def test_format_batch_message_unknown_kind_uses_fallback_hint():
    """A batch with only unrecognized kinds must not emit an empty hint join."""
    notifs = [
        async_notifier.AsyncTaskNotification(
            task_id="t1",
            agent_name="x",
            status="success",
            received_at="2026-05-07T12:00:00Z",
            prompt="A",
            kind="weird",
        )
    ]
    msg = format_batch_message(notifs)
    assert "the appropriate status tool" in msg
    assert "via  " not in msg  # no empty " or ".join(hints)


# ============================================================================
# Tests for consume_notifications (integration path)
# ============================================================================


async def test_consume_notifications_calls_runner_with_batched_message():
    """When notifications arrive and agent is idle, consume_notifications fires
    the supplied async runner once with the formatted batch message and notifs list."""
    from EvoScientist.cli import async_notifier as an

    # Set up two pending notifications, no dedup match
    an._notification_queue.put(an.AsyncTaskNotification("t1", "wA", "success", "", ""))
    an._notification_queue.put(an.AsyncTaskNotification("t2", "wB", "success", "", ""))

    captured: dict = {}

    async def fake_runner(text: str, notifs: list, **_) -> None:
        captured["text"] = text
        captured["notifs"] = notifs

    async def fake_state_reader() -> dict:
        return {}  # no dedup info

    await an.consume_notifications(fake_runner, fake_state_reader)
    assert "wA" in captured["text"]
    assert "wB" in captured["text"]
    assert len(captured["notifs"]) == 2


async def test_consume_notifications_no_op_when_queue_empty():
    from EvoScientist.cli import async_notifier as an

    called = False

    async def fake_runner(text: str, notifs: list, **_):
        nonlocal called
        called = True

    async def fake_state_reader():
        return {}

    await an.consume_notifications(fake_runner, fake_state_reader)
    assert called is False


def _queue_exits(tid: str, *, with_agent: bool) -> None:
    async_notifier.enqueue_bg_process_notification(
        task_id="p1", agent_name="demo", status="success", origin_cli_thread_id=tid
    )
    if with_agent:
        # The original task finished while queued, then was revised and finished again.
        for run_id in ("original", "revision"):
            async_notifier.enqueue_task_notification(
                async_notifier.AsyncTaskNotification(
                    "child",
                    "writer",
                    "success",
                    "",
                    origin_cli_thread_id=tid,
                    run_id=run_id,
                )
            )


def _notification_state(status):
    return {
        "bg_processes": {"p1": {"status": status}},
        "async_tasks": {"child": {"run_id": "revision", "status": "running"}},
    }


def _assert_only_revision_delivered(request):
    assert request.notified_async_runs == {"revision": "child"}
    assert request.message.count('"task_id": "child"') == 1


@pytest.mark.parametrize(
    "status", ["success", "error", "interrupted", "running", "untracked"]
)
def test_serve_drops_or_marks_a_queued_exit(monkeypatch, status):
    """A recorded exit drops the queued notice; any other record is marked."""
    from EvoScientist.cli.commands import _serve_drain_notifications
    from EvoScientist.gateway import RuntimeGateways
    from EvoScientist.runtime import AsyncRuntime
    from tests.fakes.serve import runtime_state

    gateway = FakeGraphGateway(state_values=_notification_state(status))
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    _queue_exits("tid", with_agent=status == "running")
    with AsyncRuntime(thread_name="test-notifier-dedup") as runtime:
        state = runtime_state(
            runtime_gateways=RuntimeGateways(
                thread_store=gateway.thread_store, graph_gateway=gateway
            ),
            async_runtime=runtime,
        )
        state.agent = None  # The server executes this thread's graph.
        _serve_drain_notifications(runtime_state=state, model=None, show_thinking=False)

    if status in {"running", "untracked"}:
        assert gateway.requests[0].bg_processes == {"p1": {"status": "success"}}
        if status == "running":
            _assert_only_revision_delivered(gateway.requests[0])
    else:
        assert gateway.requests == []
    assert gateway.updated_states == []


def _serve_drain(gateway) -> None:
    from EvoScientist.cli.commands import _serve_drain_notifications
    from EvoScientist.gateway import RuntimeGateways
    from EvoScientist.runtime import AsyncRuntime
    from tests.fakes.serve import runtime_state

    with AsyncRuntime(thread_name="test-notifier-busy") as runtime:
        state = runtime_state(
            runtime_gateways=RuntimeGateways(
                thread_store=gateway.thread_store, graph_gateway=gateway
            ),
            async_runtime=runtime,
        )
        state.agent = None
        _serve_drain_notifications(runtime_state=state, model=None, show_thinking=False)


@pytest.mark.parametrize("refused", [False, True], ids=["busy", "refused"])
def test_serve_keeps_notifications_while_the_thread_is_busy(monkeypatch, refused):
    """A busy thread would refuse the turn: skipped up front, or refused
    between the check and the run's start."""
    from EvoScientist.gateway import ThreadBusyError

    def refuse(request):
        async def events():
            raise ThreadBusyError("busy")
            yield  # pragma: no cover

        return events()

    gateway = FakeGraphGateway(
        stream=refuse if refused else None,
        state_values={"bg_processes": {"p1": {"status": "running"}}},
    )
    gateway.idle = refused
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    _queue_exits("tid", with_agent=False)

    _serve_drain(gateway)

    assert len(gateway.requests) == (1 if refused else 0)
    assert async_notifier.has_pending_notifications("tid")
    drain_notifications()


_CHAINED_AGENT = {
    "type": "interrupt",
    "interrupt_id": "i1",
    "action_requests": [
        {
            "name": "start_async_task",
            "args": {"subagent_type": "writing-agent", "description": "Write it"},
        }
    ],
}
_QUESTION = {
    "type": "ask_user",
    "interrupt_id": "i1",
    "tool_call_id": "c1",
    "questions": [{"question": "Which format?", "type": "text"}],
}


@pytest.fixture
def slack_chat(monkeypatch):
    """Thread ``tid`` belongs to a Slack chat. Yields what the chat is sent;
    ``reply`` answers its first prompt."""
    from EvoScientist.channels.bus.events import InboundMessage
    from EvoScientist.channels.bus.message_bus import MessageBus
    from EvoScientist.cli import channel as channel_mod
    from EvoScientist.stream import display
    from tests.fakes.common import BusLoopThread, StubChannel, no_config_rule

    chat = SimpleNamespace(sent=[], reply="1", registry=channel_mod._reply_registry)

    class Bus(MessageBus):
        async def publish_outbound(self, message):
            chat.sent.append(message)

            async def reply():
                while "slack:c1" not in channel_mod._reply_registry:
                    await asyncio.sleep(0.01)
                await self.publish_inbound(
                    InboundMessage("slack", "u1", "c1", chat.reply)
                )

            if chat.reply and len(chat.sent) == 1:
                self.reply = asyncio.create_task(reply())

    channel = StubChannel()
    channel._running = True
    manager = SimpleNamespace(
        bus=Bus(),
        get_channel=lambda name: channel,
        record_message=lambda *a: None,
        is_running=True,
        running_channels=lambda: ["slack"],
    )
    no_config_rule(monkeypatch)
    monkeypatch.setattr(display, "_session_auto_approve", False)
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    monkeypatch.setattr(channel_mod, "_manager", manager)
    channel_mod.restore_channel_origin(
        "tid",
        channel_type="slack",
        chat_id="c1",
        sender="u1",
        metadata={"thread_ts": "1.1"},
    )
    try:
        with BusLoopThread() as loop:
            monkeypatch.setattr(channel_mod, "_bus_loop", loop)
            consumer = loop.create_task(
                channel_mod._bus_inbound_consumer(manager.bus, manager)
            )
            yield chat

            async def stop_consumer():
                consumer.cancel()
                await consumer

            asyncio.run_coroutine_threadsafe(stop_consumer(), loop).result(timeout=5)
    finally:
        channel_mod.forget_channel_origin("tid")


def _follow_up_turn(
    surface, monkeypatch, workspace, gateway, during=None, ended=lambda: False
) -> None:
    """The turn that a finished background task starts on thread ``tid``."""
    _queue_exits("tid", with_agent=False)
    if surface == "serve":
        _serve_drain(gateway)
        return
    if surface == "cli":

        async def prompt(*args, **kwargs):
            for _ in range(250):
                if len(gateway.requests) == 2 or ended():
                    break
                await asyncio.sleep(0.02)
            raise EOFError

        _rich_session(monkeypatch, workspace, gateway, prompt)
        return

    from tests.fakes.tui import capture_app, prepare_app

    async def tui():
        app = await capture_app(monkeypatch, workspace)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            prepare_app(app, workspace, gateway)
            app._conversation_tid = "tid"
            await app._consume_notifications_tui()
            turn = app._run_task
            if during is not None:
                await during(app)
            await asyncio.wait_for(turn, timeout=10)

    asyncio.run(tui())


@pytest.mark.parametrize("surface", ["serve", "cli", "tui"])
@pytest.mark.parametrize(
    ("pause", "said", "answer"),
    [
        (
            _CHAINED_AGENT,
            "writing-agent: Write it",
            {"decisions": [{"type": "approve"}]},
        ),
        (_QUESTION, "Which format?", {"answers": ["1"], "status": "answered"}),
    ],
    ids=["approval", "question"],
)
def test_a_follow_up_turn_asks_the_threads_chat(
    monkeypatch, workspace, slack_chat, surface, pause, said, answer
):
    """Nobody may be at the terminal when a finished task starts the next."""
    from tests.fakes.tui import scripted_stream

    gateway = FakeGraphGateway(
        stream=scripted_stream([[pause], [{"type": "done", "content": "started"}]]),
        state_values={"bg_processes": {"p1": {"status": "running"}}},
        generated_thread_ids=["tid"],
    )

    _follow_up_turn(surface, monkeypatch, workspace, gateway)

    prompt = slack_chat.sent[0]
    assert (prompt.channel, prompt.chat_id) == ("slack", "c1")
    assert prompt.metadata["thread_ts"] == "1.1"
    assert said in prompt.content
    assert gateway.requests[1].message.resume == {"i1": answer}


def test_serve_logs_whom_a_follow_up_turn_answered(
    monkeypatch, workspace, slack_chat, capsys
):
    from EvoScientist.cli import channel as channel_mod
    from tests.fakes.tui import scripted_stream

    slack_chat.reply = ""
    message = channel_mod.ChannelMessage("m", "hi", "u1 [/s]", "slack", chat_id="c1")
    channel_mod.remember_channel_origin("tid", message)
    gateway = FakeGraphGateway(
        stream=scripted_stream([[{"type": "text", "content": "ok"}]]),
        state_values={"bg_processes": {"p1": {"status": "running"}}},
        generated_thread_ids=["tid"],
    )

    _follow_up_turn("serve", monkeypatch, workspace, gateway)

    assert "[slack] Replied to u1 [/s]" in plain(capsys.readouterr().out)


@pytest.mark.parametrize("surface", ["cli", "tui"])
@pytest.mark.parametrize("last", ["terminal", "chat"])
def test_a_follow_up_turn_asks_where_the_user_last_wrote(
    monkeypatch, workspace, slack_chat, surface, last
):
    from EvoScientist.cli import channel as channel_mod
    from EvoScientist.stream import display
    from tests.fakes.tui import (
        capture_app,
        finish_turns,
        prepare_app,
        scripted_stream,
        submit,
    )

    done = {"type": "done", "content": "ok"}
    gateway = FakeGraphGateway(
        stream=scripted_stream(
            [[done], [_CHAINED_AGENT], [{"type": "text", "content": "started"}, done]]
        ),
        state_values={"bg_processes": {"p1": {"status": "running"}}},
        generated_thread_ids=["tid"],
    )

    def after_the_typed_turn():
        if last == "chat":
            message = channel_mod.ChannelMessage("m", "hi", "u1", "slack", chat_id="c1")
            channel_mod.remember_channel_origin("tid", message)
        _queue_exits("tid", with_agent=False)

    async def cli_prompt(*args, **kwargs):
        if not gateway.requests:
            return "hello"
        after_the_typed_turn()
        for _ in range(250):
            if any(message.content == "started" for message in slack_chat.sent):
                break
            await asyncio.sleep(0.02)
        raise EOFError

    async def tui():
        app = await capture_app(monkeypatch, workspace)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            prepare_app(app, workspace, gateway)
            app._conversation_tid = "tid"
            await submit(app, "hello")
            await finish_turns(app, pilot)
            after_the_typed_turn()
            await app._consume_notifications_tui()
            while app._run_task is not None and app._approval_future is None:
                await pilot.pause(0.01)
            if app._approval_future is not None:
                await pilot.press("y")
            await finish_turns(app, pilot)

    if surface == "tui":
        asyncio.run(asyncio.wait_for(tui(), timeout=20))
    else:
        # Building the real prompt needs a console, which CI on Windows lacks.
        monkeypatch.setattr("questionary.select", lambda *a, **kw: None)
        monkeypatch.setattr(
            display, "_run_owned_questionary_prompt", lambda *a, **kw: "Approve"
        )
        _rich_session(monkeypatch, workspace, gateway, cli_prompt)

    assert gateway.requests[2].message.resume == {
        "i1": {"decisions": [{"type": "approve"}]}
    }
    sent = [message.content for message in slack_chat.sent]
    assert any("Approval Required" in text for text in sent) is (last == "chat")
    # The chat gets the final text either way.
    assert sent[-1] == "started"


@pytest.mark.parametrize("surface", ["serve", "cli", "tui"])
def test_a_follow_up_turn_keeps_the_chats_approve_all(
    monkeypatch, workspace, slack_chat, surface
):
    """The grant reaches the run, so its sub-agents do not ask either."""
    from EvoScientist.backends import HITL_APPROVE_ALL_KEY
    from EvoScientist.channels.interaction import ApprovalPolicy
    from EvoScientist.cli import channel as channel_mod
    from tests.fakes.tui import scripted_stream

    policy = ApprovalPolicy()
    policy.grant_session("slack:c1")
    monkeypatch.setattr(channel_mod, "_approval_policy", policy)
    gateway = FakeGraphGateway(
        stream=scripted_stream([[_CHAINED_AGENT], [{"type": "done", "content": "ok"}]]),
        state_values={"bg_processes": {"p1": {"status": "running"}}},
        generated_thread_ids=["tid"],
    )

    _follow_up_turn(surface, monkeypatch, workspace, gateway)

    assert gateway.requests[0].configurable_extra[HITL_APPROVE_ALL_KEY] is True
    assert not any("Approval Required" in m.content for m in slack_chat.sent)


@pytest.mark.parametrize("surface", ["serve", "cli", "tui"])
def test_a_chats_stop_ends_a_follow_up_turn(
    monkeypatch, workspace, slack_chat, surface
):
    """The agent went on after the chat was told "Stop requested."."""
    from EvoScientist.cli import channel as channel_mod
    from tests.fakes.tui import scripted_stream

    slack_chat.reply = "/stop"
    gateway = FakeGraphGateway(
        stream=scripted_stream([[_QUESTION], [{"type": "done", "content": "went on"}]]),
        state_values={"bg_processes": {"p1": {"status": "running"}}},
        generated_thread_ids=["tid"],
    )

    _follow_up_turn(
        surface,
        monkeypatch,
        workspace,
        gateway,
        # The question, "Stop requested." and the turn's own last message.
        ended=lambda: len(slack_chat.sent) == 3,
    )

    assert "Stop requested." in [message.content for message in slack_chat.sent]
    assert len(gateway.requests) == 1
    # A later one finds no turn to stop.
    assert channel_mod._cancel_channel_session("slack", "c1") == (0, 0)


@pytest.mark.parametrize(
    ("pause", "ctrl_c"),
    [(_CHAINED_AGENT, False), (_QUESTION, False), (None, False), (None, True)],
    ids=["approval", "question", "idle", "idle-ctrl-c"],
)
def test_leaving_the_classic_cli_ends_its_chat_turns(
    monkeypatch, workspace, tmp_path, pause, ctrl_c
):
    """The turn that asked held the exit forever, or went on during it. Nor may
    the next message start one."""
    import signal
    import threading

    from EvoScientist.channels.bus.message_bus import MessageBus
    from EvoScientist.channels.channel_manager import ChannelManager
    from EvoScientist.cli import channel as channel_mod
    from tests.fakes.common import StubChannel, no_config_rule
    from tests.fakes.tui import scripted_stream

    asked = threading.Event()

    class Chat(StubChannel):
        async def _send_chunk(self, *args):
            asked.set()

        async def stop(self):
            # Time enough for the message to be taken.
            for _ in range(25):
                if channel_mod._message_queue.empty():
                    break
                await asyncio.sleep(0.02)

    async def ctrl_d(*args, **kwargs):
        assert pause is None or await asyncio.to_thread(asked.wait, 5)
        try:
            if ctrl_c:
                signal.raise_signal(signal.SIGINT)
                await asyncio.sleep(5)
        finally:
            channel_mod._register_channel_request(late)
            channel_mod._message_queue.put(late)
        raise EOFError

    manager = ChannelManager(MessageBus(), media_dir=tmp_path, health_port=0)
    manager.register(Chat())
    late = channel_mod.ChannelMessage(
        msg_id="m2",
        content="next",
        sender="u1",
        channel_type="stub",
        chat_id="c1",
        bus_ref=manager.bus,
    )
    monkeypatch.setattr(ChannelManager, "from_config", lambda *_, **__: manager)
    for name in ("_manager", "_bus_loop", "_bus_thread"):
        monkeypatch.setattr(channel_mod, name, None)
    no_config_rule(monkeypatch)
    gateway = FakeGraphGateway(
        stream=scripted_stream([[pause], [{"type": "done", "content": "went on"}]]),
        state_values={"bg_processes": {"p1": {"status": "running"}}},
        generated_thread_ids=["tid"],
    )
    channel_mod.restore_channel_origin(
        "tid", channel_type="stub", chat_id="c1", sender="u1", metadata=None
    )
    if pause is not None:
        _queue_exits("tid", with_agent=False)
    channel_mod._start_channels_bus_mode(
        SimpleNamespace(), None, "tid", media_dir=tmp_path
    )
    try:
        _rich_session(monkeypatch, workspace, gateway, ctrl_d)
    finally:
        channel_mod._channels_stop()
        channel_mod.forget_channel_origin("tid")
        channel_mod._complete_channel_request("m2")
        left = list(channel_mod._message_queue.queue)
        channel_mod._message_queue.queue.clear()

    assert len(gateway.requests) == (0 if pause is None else 1)
    assert left == [late]


@pytest.mark.parametrize("from_chat", [True, False], ids=["chat", "follow-up"])
def test_leaving_the_classic_cli_first_ends_the_running_turn(
    monkeypatch, workspace, from_chat
):
    """It went on working until the channels had stopped. No chat owns the
    follow-up's thread."""
    import threading

    from EvoScientist.cli import channel as channel_mod

    working, ended = threading.Event(), threading.Event()
    ended_by_then = []

    async def stream(_request):
        working.set()
        try:
            await asyncio.sleep(10)
            yield {"type": "done", "content": "went on"}
        finally:
            ended.set()

    async def ctrl_d(*args, **kwargs):
        await asyncio.to_thread(working.wait, 5)
        raise EOFError

    monkeypatch.setattr(
        channel_mod, "_channels_stop", lambda **_: ended_by_then.append(ended.wait(5))
    )
    gateway = FakeGraphGateway(
        stream=stream,
        state_values={"bg_processes": {"p1": {"status": "running"}}},
        generated_thread_ids=["tid"],
    )
    if from_chat:
        msg = channel_mod.ChannelMessage(
            msg_id="m1", content="hi", sender="u1", channel_type="stub", chat_id="c1"
        )
        channel_mod._register_channel_request(msg)
        channel_mod._message_queue.put(msg)
    else:
        _queue_exits("tid", with_agent=False)

    try:
        _rich_session(monkeypatch, workspace, gateway, ctrl_d)
    finally:
        channel_mod.forget_channel_origin("tid")

    assert working.is_set()
    assert ended_by_then == [True]


@pytest.mark.parametrize("ctrl_c", [True, False], ids=["ctrl-c", "quit"])
def test_ending_a_tui_follow_up_turn_ends_the_chats_prompt(
    monkeypatch, workspace, slack_chat, ctrl_c
):
    """Its thread would hold the app's exit until the prompt times out, and the
    chat would not hear that its request is over."""
    from EvoScientist.cli import channel as channel_mod
    from tests.fakes.tui import scripted_stream

    slack_chat.reply = None

    async def end(app):
        while "slack:c1" not in slack_chat.registry:
            await asyncio.sleep(0.01)
        if ctrl_c:
            app.action_request_quit()
        else:
            app._run_task.cancel()

    gateway = FakeGraphGateway(
        stream=scripted_stream([[_CHAINED_AGENT]]),
        state_values={"bg_processes": {"p1": {"status": "running"}}},
    )

    _follow_up_turn("tui", monkeypatch, workspace, gateway, during=end)

    if ctrl_c:
        # The bus loop has sent what the turn left it.
        done = asyncio.run_coroutine_threadsafe(asyncio.sleep(0), channel_mod._bus_loop)
        done.result(timeout=5)
        assert slack_chat.sent[-1].content == "Interrupted by user"
    assert "slack:c1" not in slack_chat.registry
    assert len(gateway.requests) == 1


async def test_serve_idle_reader_retries_a_failed_notification_stream_only_once(
    monkeypatch,
):
    import asyncio

    async def fail_stream(request):
        raise ConnectionError("notification stream disconnected")
        yield  # pragma: no cover

    gateway = FakeGraphGateway(
        stream=fail_stream,
        state_values=_running_registry(),
        run_statuses={"run-1": "success"},
    )
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    poll = async_notifier.enqueue_completions_from_state_throttled
    target = GraphTarget()
    await poll(gateway, target, "tid", min_interval_s=0)
    await asyncio.to_thread(_serve_drain, gateway)

    assert [req.notified_async_runs for req in gateway.requests] == [
        {"run-1": "task-1"}
    ]
    assert not async_notifier.has_pending_notifications("tid")
    await poll(gateway, target, "tid", min_interval_s=0)
    assert async_notifier.has_pending_notifications("tid")
    await asyncio.to_thread(_serve_drain, gateway)
    # Serve reads the checkpoint without throttling immediately after a drain.
    await async_notifier.enqueue_completions_from_state(gateway, target, "tid")
    assert [req.notified_async_runs for req in gateway.requests] == [
        {"run-1": "task-1"}
    ] * 2
    assert not async_notifier.has_pending_notifications("tid")


@pytest.mark.parametrize("record_status", ["running", "untracked", None, "offline"])
@pytest.mark.parametrize("status", ["success", "error", "interrupted", "untracked"])
async def test_consumer_carries_only_terminal_process_marks(
    monkeypatch, record_status, status
):
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    record = {"status": record_status, "returncode": None, "pid": 42}
    known = record_status in {"running", "untracked"}
    read = AsyncMock(return_value={"proc-1": record} if known else None)
    if record_status == "offline":
        read.side_effect = RuntimeError("offline")
    notice = async_notifier.AsyncTaskNotification(
        "proc-1", "demo", status, "", kind="bg-process"
    )
    task = async_notifier.AsyncTaskNotification("task-1", "writer", "success", "")
    for n in (notice, task):
        async_notifier.enqueue_task_notification(n)
    runner = AsyncMock()
    await async_notifier.consume_notifications(
        runner,
        AsyncMock(return_value={}),
        read_bg_processes_state=read,
    )
    sent = [notice, task]
    assert runner.await_args.args == (format_batch_message(sent), sent)
    marked = known and status != "untracked"
    expected = {"proc-1": {**record, "status": status}} if marked else None
    assert runner.await_args.kwargs == {
        "bg_processes": expected,
        "notified_async_runs": None,
    }
    assert record["status"] == record_status  # No write before the turn.


@pytest.mark.parametrize("receipt", [{}, {"run-1": "task-1"}], ids=["unsent", "sent"])
async def test_consumer_skips_a_notice_another_client_delivered(monkeypatch, receipt):
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    target = GraphTarget()
    gateway = FakeGraphGateway(
        state_values=_running_registry(), run_statuses={"run-1": "success"}
    )
    await async_notifier.enqueue_completions_from_state(gateway, target, "tid")
    assert async_notifier.has_pending_notifications("tid")
    # Another client can commit the receipt while our notice is still queued.
    gateway.state_values["notified_async_runs"] = receipt
    runner = AsyncMock()
    await async_notifier.consume_notifications(
        runner,
        lambda: async_notifier.read_async_tasks_from_gateway(gateway, target, "tid"),
        current_thread_id="tid",
    )
    assert runner.await_count == (0 if receipt else 1)


@pytest.mark.parametrize("delivery", ["commit", "fail", "checked"])
async def test_exit_notice_checkpoint_survives_a_fresh_reader(
    monkeypatch, tmp_path, delivery
):
    from contextlib import nullcontext

    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from EvoScientist import background
    from EvoScientist.middleware.background import BackgroundExecutionMiddleware
    from EvoScientist.stream.events import build_agent_stream_input
    from tests.fakes.goal import Scripted

    class Saver(InMemorySaver):
        reject = False

        async def aput(self, *args, **kwargs):
            if self.reject:
                raise RuntimeError("checkpoint unavailable")
            return await super().aput(*args, **kwargs)

    saver = Saver()
    agent = create_agent(
        model=Scripted(),
        middleware=[BackgroundExecutionMiddleware(work_dir=tmp_path, skills_dir=None)],
        checkpointer=saver,
    )
    config = {"configurable": {"thread_id": "legacy"}}
    # A record without origin_thread_id, as older threads hold.
    records = _bg_running_registry()["bg_processes"]
    records["proc-1"].pop("origin_thread_id")
    await agent.ainvoke({"messages": [], "bg_processes": records}, config)
    gateway = LocalGraphGateway()
    target = GraphTarget(local_graph=agent)
    monkeypatch.setattr(background, "poll_status", lambda _: "success")
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "legacy"
    )

    async def deliver(text, notifs, **kwargs):
        assert (await agent.aget_state(config)).values["bg_processes"] == records
        if delivery == "checked":
            # check_process lands after the consumer's read, before its input.
            checked = {**records["proc-1"], "status": "success", "returncode": 0}
            await agent.aupdate_state(config, {"bg_processes": {"proc-1": checked}})
        run_input = await build_agent_stream_input(text, **kwargs)
        saver.reject = delivery == "fail"
        await agent.ainvoke(run_input, config)

    failure = pytest.raises(RuntimeError, match="checkpoint unavailable")
    with failure if delivery == "fail" else nullcontext():
        await async_notifier.consume_notifications(
            deliver,
            AsyncMock(return_value={}),
            current_thread_id="legacy",
            read_bg_processes_state=lambda: (
                async_notifier.read_bg_processes_from_gateway(gateway, target, "legacy")
            ),
        )
    saver.reject = False
    state = (await agent.aget_state(config)).values
    committed = delivery in {"commit", "checked"}
    assert state["bg_processes"]["proc-1"]["status"] == (
        "success" if committed else "running"
    )
    assert any(m.type == "human" for m in state["messages"]) == committed
    if delivery == "checked":
        assert state["bg_processes"]["proc-1"]["returncode"] == 0
    if delivery == "commit":
        async for snapshot in agent.aget_state_history(config):
            record = snapshot.values.get("bg_processes", {}).get("proc-1", {})
            notice = any(m.type == "human" for m in snapshot.values.get("messages", []))
            assert notice == (record.get("status") == "success")
    _reset_notifier_state(async_notifier)
    background._PROCESSES.clear()  # Neither module remembers, as after a restart.
    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "legacy"
    )
    assert len(drain_notifications("legacy")) == (0 if committed else 1)


@pytest.mark.parametrize("status", ["success", "running"])
async def test_tui_notification_turn_carries_the_mark(monkeypatch, workspace, status):
    from tests.fakes.tui import capture_app, prepare_app

    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    app = await capture_app(monkeypatch, workspace)
    gateway = FakeGraphGateway(state_values=_notification_state(status))
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        prepare_app(app, workspace, gateway)
        _queue_exits(app._conversation_tid, with_agent=status == "running")
        await app._consume_notifications_tui()
        if status == "running":
            await app._run_task
    if status == "running":
        [request] = gateway.requests
        assert request.bg_processes == {"p1": {"status": "success"}}
        _assert_only_revision_delivered(request)
    else:
        assert gateway.requests == []
    assert gateway.updated_states == []


def _rich_session(monkeypatch, workspace, gateway, prompt) -> None:
    """Run the classic CLI on ``gateway`` until ``prompt`` raises ``EOFError``;
    its real queue poll delivers what is queued meanwhile."""
    from contextlib import asynccontextmanager, nullcontext

    from EvoScientist.cli import interactive
    from EvoScientist.config import EvoScientistConfig
    from EvoScientist.gateway import RuntimeGateways
    from EvoScientist.paths import SessionDirs

    @asynccontextmanager
    async def checkpointer():
        yield None

    monkeypatch.setattr(
        interactive, "PromptSession", lambda **kw: SimpleNamespace(prompt_async=prompt)
    )
    monkeypatch.setattr(interactive, "patch_stdout", lambda **_kw: nullcontext())
    monkeypatch.setattr(interactive, "get_checkpointer", checkpointer)
    monkeypatch.setattr(interactive, "_load_agent", lambda **kw: object())
    monkeypatch.setattr(
        interactive,
        "create_runtime_gateways_for_config",
        lambda *a, **kw: RuntimeGateways(
            graph_gateway=gateway, thread_store=gateway.thread_store
        ),
    )
    monkeypatch.setattr(
        "EvoScientist.update_check.is_update_available", lambda: (False, None)
    )
    monkeypatch.setattr(
        "EvoScientist.cli.status_bar._get_default_chat_model",
        lambda: SimpleNamespace(model_name="test"),
    )
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    interactive.cmd_interactive(
        dirs=SessionDirs(workspace), config=EvoScientistConfig()
    )


def test_rich_notification_turn_carries_the_mark(monkeypatch, workspace):
    gateway = FakeGraphGateway(
        state_values=_notification_state("running"),
        generated_thread_ids=["tid"],
    )

    async def prompt(*args, **kwargs):
        # The real queue poll delivers the notice while the prompt waits.
        for _ in range(250):
            if gateway.requests:
                break
            await asyncio.sleep(0.02)
        raise EOFError

    _queue_exits("tid", with_agent=True)
    _rich_session(monkeypatch, workspace, gateway, prompt)
    assert gateway.requests[0].bg_processes == {"p1": {"status": "success"}}
    _assert_only_revision_delivered(gateway.requests[0])


# ============================================================================
# Tests for Fix #3 — per-thread notification routing
# ============================================================================


def _drain_all(an_mod):
    """Drain every queue (per-thread + unrouted) so tests start clean."""
    while True:
        try:
            an_mod._notification_queue.get_nowait()
        except queue.Empty:
            break
    for q in list(an_mod._notifications_by_thread.values()):
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
    while True:
        try:
            an_mod._unrouted_queue.get_nowait()
        except queue.Empty:
            break


def _reset_notifier_state(an_mod):
    _drain_all(an_mod)
    an_mod._reader_enqueued_task_ids.clear()
    an_mod._reader_released_task_ids.clear()
    an_mod._idle_reader_last_poll.clear()
    an_mod._idle_reader_active_seen.clear()
    an_mod._reader_enqueued_process_ids.clear()
    an_mod._bg_reader_in_flight.clear()
    an_mod._bg_mark_failed_ids.clear()
    an_mod._bg_idle_reader_last_poll.clear()
    an_mod._bg_idle_reader_active_seen.clear()


@pytest.fixture(autouse=True)
def _clean_async_notifier_state():
    _reset_notifier_state(async_notifier)
    yield
    _reset_notifier_state(async_notifier)


async def test_unrouted_notifications_drain_on_any_thread():
    """Notifications without origin_cli_thread_id (legacy / direct put) drain
    regardless of the current_thread_id arg."""
    from EvoScientist.cli import async_notifier as an

    an._notification_queue.put(
        an.AsyncTaskNotification("tU", "writing-agent", "success", "", "")
    )

    captured: dict = {}

    async def runner(text: str, notifs: list, **_) -> None:
        captured["notifs"] = notifs

    async def state_reader() -> dict:
        return {}

    await an.consume_notifications(runner, state_reader, current_thread_id="anything")
    assert [n.task_id for n in captured["notifs"]] == ["tU"]


async def test_thread_switch_drains_pending():
    """Pending notifications for thread B are not delivered while consumer
    asks for thread A; once consumer runs with thread B they drain."""
    from EvoScientist.cli import async_notifier as an

    an._enqueue(
        an.AsyncTaskNotification(
            "tA", "writing-agent", "success", "", "", origin_cli_thread_id="threadA"
        )
    )
    an._enqueue(
        an.AsyncTaskNotification(
            "tB", "writing-agent", "success", "", "", origin_cli_thread_id="threadB"
        )
    )

    captured: dict = {"runs": []}

    async def runner(text: str, notifs: list, **_) -> None:
        captured["runs"].append([n.task_id for n in notifs])

    async def state_reader() -> dict:
        return {}

    # First consume in thread A → only A's notif drains, B's still queued
    await an.consume_notifications(runner, state_reader, current_thread_id="threadA")
    assert captured["runs"] == [["tA"]]
    assert an.has_pending_notifications("threadB")

    # Now switch to thread B → drains
    await an.consume_notifications(runner, state_reader, current_thread_id="threadB")
    assert captured["runs"] == [["tA"], ["tB"]]


def test_has_pending_notifications_respects_routing():
    """has_pending_notifications returns true only for matching or unrouted."""
    from EvoScientist.cli import async_notifier as an

    # Unrouted always counts
    an._notification_queue.put(
        an.AsyncTaskNotification("tU", "writing-agent", "success", "", "")
    )
    assert an.has_pending_notifications("threadA") is True
    assert an.has_pending_notifications() is True
    _drain_all(an)

    # Routed only counts for the matching current thread
    an._enqueue(
        an.AsyncTaskNotification(
            "tA", "writing-agent", "success", "", "", origin_cli_thread_id="threadA"
        )
    )
    assert an.has_pending_notifications("threadA") is True
    assert an.has_pending_notifications("threadB") is False
    assert an.has_pending_notifications() is False  # no unrouted, no current_thread


# ============================================================================
# Tests for Fix #1 (v2) — in-band error detection from SSE stream.
#
# We don't poll runs.get after a clean stream close (it had a server-side
# write-back race that returned "error" for successful runs). Instead we
# watch for ``event="error"`` SSE parts which langgraph dev emits when a
# run fails — that signal is authoritative and arrives in-band before the
# stream closes.
# ============================================================================


# ============================================================================
# Tests for Fix #4 — consume_notifications surfaces exceptions to caller
# (callers wrap the await in try/except — verify the inner contract is to
# propagate so the wrapper sees + logs).
# ============================================================================


async def test_consume_notifications_propagates_inject_exception():
    """If the run_message callback raises, consume_notifications propagates
    the exception to the caller — pollers wrap it in try/except so the
    poller task does not die."""
    from EvoScientist.cli import async_notifier as an

    an._notification_queue.put(
        an.AsyncTaskNotification("tX", "writing-agent", "success", "", "")
    )

    async def boom_runner(text: str, notifs: list, **_) -> None:
        raise RuntimeError("kaboom")

    async def state_reader() -> dict:
        return {}

    with pytest.raises(RuntimeError, match="kaboom"):
        await an.consume_notifications(boom_runner, state_reader)


# ============================================================================
# Slice 2.4a — state-based client reader (enqueue_completions_from_state)
#
# Backend-agnostic: the reader touches only the GraphGateway protocol
# (get_state_values + get_run_status), so FakeGraphGateway exercises the same
# path both real backends implement. The concrete per-backend get_run_status
# reads are pinned in test_graph_gateway.py.
# ============================================================================


def _running_registry(agent_name: str = "writing-agent"):
    return {
        "async_tasks": {
            "task-1": {
                "status": "running",
                "run_id": "run-1",
                "agent_name": agent_name,
            }
        }
    }


async def test_reader_enqueues_completion_from_state():
    gateway = FakeGraphGateway(
        state_values=_running_registry(),
        run_statuses={"run-1": "success"},
    )

    await async_notifier.enqueue_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    drained = drain_notifications("cli-tid")
    assert len(drained) == 1
    n = drained[0]
    assert n.task_id == "task-1"
    assert n.agent_name == "writing-agent"
    assert n.status == "success"
    assert n.origin_cli_thread_id == "cli-tid"


async def test_reader_no_op_while_task_running():
    gateway = FakeGraphGateway(
        state_values=_running_registry(),
        run_statuses={"run-1": "running"},
    )

    await async_notifier.enqueue_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    assert drain_notifications("cli-tid") == []


async def test_reader_dedupes_completion_across_polls():
    gateway = FakeGraphGateway(
        state_values=_running_registry(),
        run_statuses={"run-1": "success"},
    )
    target = GraphTarget(local_graph=MagicMock())

    await async_notifier.enqueue_completions_from_state(gateway, target, "cli-tid")
    await async_notifier.enqueue_completions_from_state(gateway, target, "cli-tid")

    # One enqueue total; the seen-set short-circuits the second poll before it
    # even issues a live status read.
    assert len(drain_notifications("cli-tid")) == 1
    assert gateway.run_status_calls == [("task-1", "run-1")]


async def test_reader_surfaces_revision_completion_after_update():
    """update_async_task rotates run_id on the same task_id (the revision
    re-dispatches with multitask_strategy="interrupt"). The reader keys dedup
    on (task_id, run_id), so the revision's completion surfaces even when the
    original run's completion already notified — one notification per run."""
    registry = {
        "async_tasks": {
            "task-1": {
                "status": "running",
                "run_id": "run-1",
                "agent_name": "writing-agent",
            }
        }
    }
    gateway = FakeGraphGateway(
        state_values=registry,
        run_statuses={"run-1": "success", "run-2": "success"},
    )
    target = GraphTarget(local_graph=MagicMock())

    # run-1 completes and surfaces.
    await async_notifier.enqueue_completions_from_state(gateway, target, "cli-tid")
    assert len(drain_notifications("cli-tid")) == 1

    # update_async_task after run-1 completed: new run_id on the SAME task_id,
    # registry entry back to running.
    registry["async_tasks"]["task-1"]["run_id"] = "run-2"
    registry["async_tasks"]["task-1"]["status"] = "running"
    await async_notifier.enqueue_completions_from_state(gateway, target, "cli-tid")

    # The revision's completion surfaces — not suppressed by run-1's notify.
    drained = drain_notifications("cli-tid")
    assert len(drained) == 1
    assert drained[0].task_id == "task-1"
    assert drained[0].status == "success"

    # And it notifies exactly once: the next poll of the same run is deduped.
    await async_notifier.enqueue_completions_from_state(gateway, target, "cli-tid")
    assert drain_notifications("cli-tid") == []


async def test_reader_skips_task_already_terminal_in_state():
    gateway = FakeGraphGateway(
        state_values={
            "async_tasks": {
                "task-1": {
                    "status": "success",
                    "run_id": "run-1",
                    "agent_name": "x",
                }
            }
        },
        run_statuses={"run-1": "success"},
    )

    await async_notifier.enqueue_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    assert drain_notifications("cli-tid") == []
    # Terminal-in-state means the agent already saw it — no live read at all.
    assert gateway.run_status_calls == []


async def test_reader_skips_cancelled_task_in_state():
    """An agent-initiated cancel writes ``cancelled`` into state; that is a
    terminal writeback like any other, so the reader must not poll the run and
    surface a spurious ``interrupted`` for something the agent cancelled on
    purpose."""
    gateway = FakeGraphGateway(
        state_values={
            "async_tasks": {
                "task-1": {
                    "status": "cancelled",
                    "run_id": "run-1",
                    "agent_name": "x",
                }
            }
        },
        run_statuses={"run-1": "interrupted"},  # would notify if polled
    )

    await async_notifier.enqueue_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    assert drain_notifications("cli-tid") == []
    assert gateway.run_status_calls == []


async def test_reader_drops_interrupted_when_run_rotated_mid_poll():
    """A poll landing in the rotation window reads the old ``run_id`` and gets
    ``interrupted``. A fresh state read then shows the new ``run_id``, marking a
    rotation, not a completion — the ``interrupted`` is dropped."""

    class _RotatingGateway(FakeGraphGateway):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._reads = 0

        async def get_state_values(self, target, thread_id):
            self._reads += 1
            values = await super().get_state_values(target, thread_id)
            # The re-read inside _run_was_rotated (second call) sees the new
            # run_id that update_async_task committed after interrupting run-1.
            if self._reads >= 2:
                values["async_tasks"]["task-1"]["run_id"] = "run-2"
            return values

    gateway = _RotatingGateway(
        state_values=_running_registry(),
        run_statuses={"run-1": "interrupted"},
    )

    await async_notifier.enqueue_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    assert drain_notifications("cli-tid") == []
    assert gateway.run_status_calls == [("task-1", "run-1")]


async def test_reader_notifies_genuine_interrupt():
    """A genuine interrupt (same ``run_id`` on the confirming re-read) still
    surfaces — the rotation guard must not suppress real interruptions."""
    gateway = FakeGraphGateway(
        state_values=_running_registry(),
        run_statuses={"run-1": "interrupted"},
    )

    await async_notifier.enqueue_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    drained = drain_notifications("cli-tid")
    assert len(drained) == 1
    assert drained[0].status == "interrupted"


async def test_reader_notification_carries_task_description():
    """The launch-time description rides in state so a completion notification
    can name which task finished when several are in flight."""
    registry = {
        "async_tasks": {
            "task-1": {
                "status": "running",
                "run_id": "run-1",
                "agent_name": "writing-agent",
                "description": "Draft the related-work section",
            }
        }
    }
    gateway = FakeGraphGateway(
        state_values=registry,
        run_statuses={"run-1": "success"},
    )

    await async_notifier.enqueue_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    drained = drain_notifications("cli-tid")
    assert len(drained) == 1
    assert drained[0].prompt == "Draft the related-work section"


async def test_reader_best_effort_on_status_read_error():
    gateway = FakeGraphGateway(
        state_values=_running_registry(),
        run_status_error=RuntimeError("server down"),
    )

    # Must not raise, and nothing is enqueued — the task is retried next poll.
    await async_notifier.enqueue_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    assert drain_notifications("cli-tid") == []


async def test_reader_skips_task_without_run_id():
    gateway = FakeGraphGateway(
        state_values={"async_tasks": {"task-1": {"status": "running"}}},
    )

    await async_notifier.enqueue_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    assert drain_notifications("cli-tid") == []
    assert gateway.run_status_calls == []


async def test_reader_returns_active_task_count():
    gateway = FakeGraphGateway(
        state_values=_running_registry(),
        run_statuses={"run-1": "running"},
    )
    target = GraphTarget(local_graph=MagicMock())

    # One still-running task → active count 1.
    assert (
        await async_notifier.enqueue_completions_from_state(gateway, target, "cli-tid")
        == 1
    )
    # It completes → surfaced once and no longer active.
    gateway.run_statuses["run-1"] = "success"
    assert (
        await async_notifier.enqueue_completions_from_state(gateway, target, "cli-tid")
        == 0
    )
    assert len(drain_notifications("cli-tid")) == 1


async def test_reader_surfaces_only_the_rerun_across_live_update():
    """update_async_task while the first run is still live: the interrupt
    kills it server-side and the registry rotates to the new run in the same
    turn, so the reader never sees the killed run terminal — it polls only
    the current run, and the re-run's completion is the one that surfaces.
    This replaced the watcher's pre_cancel for the still-live case; the
    completed-first case is pinned in test_reader_surfaces_revision_completion_after_update."""
    registry = {
        "async_tasks": {
            "task-1": {
                "status": "running",
                "run_id": "run-1",
                "agent_name": "writing-agent",
            }
        }
    }
    gateway = FakeGraphGateway(
        state_values=registry,
        # run-1 is still live when the update lands; the interrupt kills it
        # server-side ("interrupted"), but the reader must never observe
        # that: the registry rotates to run-2 in the same tool turn.
        run_statuses={"run-1": "running", "run-2": "success"},
    )
    target = GraphTarget(local_graph=MagicMock())

    # Pre-update pass: run-1 still live, nothing surfaces, polling stays armed.
    assert (
        await async_notifier.enqueue_completions_from_state(gateway, target, "cli-tid")
        == 1
    )
    assert drain_notifications("cli-tid") == []

    # update_async_task while run-1 is live: registry rotates to run-2.
    registry["async_tasks"]["task-1"]["run_id"] = "run-2"
    registry["async_tasks"]["task-1"]["status"] = "running"
    await async_notifier.enqueue_completions_from_state(gateway, target, "cli-tid")

    # The killed run-1 never surfaces (not polled, so no "interrupted"
    # notification); the re-run's completion surfaces exactly once.
    assert gateway.run_status_calls == [("task-1", "run-1"), ("task-1", "run-2")]
    drained = drain_notifications("cli-tid")
    assert len(drained) == 1
    assert drained[0].status == "success"


async def test_concurrent_readers_enqueue_a_completion_once():
    """Two reader invocations racing the same terminal task (idle tick vs
    turn-boundary read) must surface the completion exactly once: the
    (task_id, run_id) pair is claimed in-flight before the status await, so
    the second reader skips it while the first is still reading."""
    import asyncio

    registry = {
        "async_tasks": {
            "task-1": {
                "status": "running",
                "run_id": "run-1",
                "agent_name": "writing-agent",
            }
        }
    }

    release = asyncio.Event()

    class _SlowStatusGateway(FakeGraphGateway):
        """Blocks the status read until the test releases it."""

        async def get_run_status(self, target, thread_id, run_id):
            await release.wait()
            return "success"

    gateway = _SlowStatusGateway(state_values=registry)
    target = GraphTarget(local_graph=MagicMock())

    reader1 = asyncio.create_task(
        async_notifier.enqueue_completions_from_state(gateway, target, "cli-tid")
    )
    # Give reader1 time to reach (and block inside) its status read.
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    reader2 = asyncio.create_task(
        async_notifier.enqueue_completions_from_state(gateway, target, "cli-tid")
    )
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    release.set()
    await asyncio.gather(reader1, reader2)

    # Exactly one completion surfaced despite two concurrent readers.
    assert len(drain_notifications("cli-tid")) == 1


async def test_throttled_reader_rate_limits_within_interval(monkeypatch):
    gateway = FakeGraphGateway(
        state_values=_running_registry(),
        run_statuses={"run-1": "running"},
    )
    target = GraphTarget(local_graph=MagicMock())
    clock = {"t": 1000.0}
    monkeypatch.setattr(async_notifier.time, "monotonic", lambda: clock["t"])

    # First idle tick runs the reader (no prior observation → armed by default).
    await async_notifier.enqueue_completions_from_state_throttled(
        gateway, target, "cli-tid", min_interval_s=3.0
    )
    assert gateway.run_status_calls == [("task-1", "run-1")]

    # Second tick within the interval is throttled — no new state read.
    clock["t"] += 1.0
    await async_notifier.enqueue_completions_from_state_throttled(
        gateway, target, "cli-tid", min_interval_s=3.0
    )
    assert gateway.run_status_calls == [("task-1", "run-1")]

    # After the interval elapses, the reader runs again.
    clock["t"] += 3.0
    await async_notifier.enqueue_completions_from_state_throttled(
        gateway, target, "cli-tid", min_interval_s=3.0
    )
    assert gateway.run_status_calls == [("task-1", "run-1"), ("task-1", "run-1")]


async def test_throttled_reader_disarms_after_task_terminal(monkeypatch):
    gateway = FakeGraphGateway(
        state_values=_running_registry(),
        run_statuses={"run-1": "running"},
    )
    target = GraphTarget(local_graph=MagicMock())
    clock = {"t": 1000.0}
    monkeypatch.setattr(async_notifier.time, "monotonic", lambda: clock["t"])

    # Running task keeps idle polling armed.
    await async_notifier.enqueue_completions_from_state_throttled(
        gateway, target, "cli-tid", min_interval_s=3.0
    )
    assert async_notifier._idle_reader_active_seen["cli-tid"] is True

    # It completes; after the interval the idle tick surfaces it, then disarms.
    gateway.run_statuses["run-1"] = "success"
    clock["t"] += 5.0
    await async_notifier.enqueue_completions_from_state_throttled(
        gateway, target, "cli-tid", min_interval_s=3.0
    )
    assert len(drain_notifications("cli-tid")) == 1
    assert async_notifier._idle_reader_active_seen["cli-tid"] is False
    last_poll = async_notifier._idle_reader_last_poll["cli-tid"]

    # Nothing active now → further idle ticks short-circuit (no state read,
    # last_poll unchanged) even after the interval elapses.
    clock["t"] += 10.0
    await async_notifier.enqueue_completions_from_state_throttled(
        gateway, target, "cli-tid", min_interval_s=3.0
    )
    assert async_notifier._idle_reader_last_poll["cli-tid"] == last_poll


async def test_idle_polling_stays_armed_after_failed_state_read(monkeypatch):
    """A failed state read must not disarm idle polling - it is not the same
    as an empty registry. Recovery: once the failure clears, the next
    interval's poll surfaces the completion."""
    gateway = FakeGraphGateway(
        state_values=_running_registry(),
        run_statuses={"run-1": "success"},
        state_error=RuntimeError("transient gateway failure"),
    )
    target = GraphTarget(local_graph=MagicMock())
    clock = {"t": 1000.0}
    monkeypatch.setattr(async_notifier.time, "monotonic", lambda: clock["t"])

    # First idle poll: the state read fails - nothing enqueued, and the
    # reader must stay armed (default/previous observation) rather than
    # record "nothing active".
    await async_notifier.enqueue_completions_from_state_throttled(
        gateway, target, "cli-tid", min_interval_s=3.0
    )
    assert drain_notifications("cli-tid") == []
    assert async_notifier._idle_reader_active_seen.get("cli-tid", True) is True

    # Failure clears; after the interval the next poll surfaces the completion.
    gateway.state_error = None
    clock["t"] += 5.0
    await async_notifier.enqueue_completions_from_state_throttled(
        gateway, target, "cli-tid", min_interval_s=3.0
    )
    assert len(drain_notifications("cli-tid")) == 1


async def test_failed_read_rearms_disarmed_idle_polling(monkeypatch):
    """A prior all-terminal read disarms the idle throttle; if the
    turn-boundary read for a newly launched task then FAILS, the failed read
    must re-arm rather than preserve the stale disarmed observation -
    otherwise the completion sits unsurfaced until the next turn boundary."""
    gateway = FakeGraphGateway(
        state_values={"async_tasks": {}},
        run_statuses={"run-1": "success"},
    )
    target = GraphTarget(local_graph=MagicMock())
    clock = {"t": 1000.0}
    monkeypatch.setattr(async_notifier.time, "monotonic", lambda: clock["t"])

    # Successful read with an all-terminal registry: idle polling disarms.
    async_notifier._idle_reader_active_seen["cli-tid"] = False
    await async_notifier.enqueue_completions_from_state(gateway, target, "cli-tid")
    assert async_notifier._idle_reader_active_seen["cli-tid"] is False

    # A task launches; the turn-boundary read for it fails.
    gateway.state_values = _running_registry()
    gateway.state_error = RuntimeError("transient gateway failure")
    await async_notifier.enqueue_completions_from_state(gateway, target, "cli-tid")

    # The failed read must RE-ARM the disarmed thread, not preserve False.
    assert async_notifier._idle_reader_active_seen["cli-tid"] is True

    # Failure clears; the idle tick (throttled path) surfaces the completion.
    gateway.state_error = None
    clock["t"] += 5.0
    await async_notifier.enqueue_completions_from_state_throttled(
        gateway, target, "cli-tid", min_interval_s=3.0
    )
    assert len(drain_notifications("cli-tid")) == 1


# ============================================================================
# Background-process reader (mirror of the async-task reader; polls process
# status via the gateway and enqueues kind="bg-process" completions).
# ============================================================================


def _bg_running_registry(process_id="proc-1", name="demo", command="sleep 5", pid=None):
    record = {
        "process_id": process_id,
        "name": name,
        "command": command,
        "status": "running",
        "origin_thread_id": "cli-tid",
    }
    if pid is not None:
        # A record the middleware wrote carries both (``_record_dict``).
        record["pid"] = pid
        record["started_at"] = "2026-11-03T11:00:00Z"
    return {"bg_processes": {process_id: record}}


async def test_bg_reader_enqueues_completion_from_state():
    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(),
        process_statuses={"proc-1": "success"},
    )

    active = await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    assert active == 0
    drained = drain_notifications("cli-tid")
    assert len(drained) == 1
    n = drained[0]
    assert n.kind == "bg-process"
    assert n.task_id == "proc-1"
    assert n.agent_name == "demo"
    assert n.status == "success"
    assert n.prompt == "sleep 5"


async def test_bg_reader_skips_terminal_in_state():
    # Agent already observed the exit (a tool wrote the terminal status into the
    # record) → nothing to proactively surface, and no live poll.
    registry = {
        "bg_processes": {
            "proc-1": {"process_id": "proc-1", "name": "demo", "status": "success"}
        }
    }
    gateway = FakeGraphGateway(
        state_values=registry, process_statuses={"proc-1": "success"}
    )

    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    assert drain_notifications("cli-tid") == []
    assert gateway.process_status_calls == []


async def test_bg_reader_no_op_while_running():
    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(),
        process_statuses={"proc-1": "running"},
    )

    active = await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    assert active == 1  # still running → keeps idle polling armed
    assert drain_notifications("cli-tid") == []


async def test_bg_reader_idempotent_across_polls():
    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(),
        process_statuses={"proc-1": "error"},
    )
    target = GraphTarget(local_graph=MagicMock())

    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )

    # One enqueue; the seen-set short-circuits the second poll before it re-polls.
    assert len(drain_notifications("cli-tid")) == 1
    assert gateway.process_status_calls == ["proc-1"]


async def test_bg_idle_polling_stays_armed_after_failed_state_read():
    """A failed bg_processes state read must not disarm idle polling - not the
    same as an empty registry. Recovery: once the failure clears, the next
    poll surfaces the exit. Mirrors the async-task reader's contract."""
    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(),
        process_statuses={"proc-1": "success"},
        state_error=RuntimeError("transient gateway failure"),
    )
    target = GraphTarget(local_graph=MagicMock())

    # First poll: the state read fails - nothing enqueued, the reader stays
    # armed rather than recording "nothing active".
    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert drain_notifications("cli-tid") == []
    assert async_notifier._bg_idle_reader_active_seen.get("cli-tid", True) is True

    # Failure clears; the next poll surfaces the exit.
    gateway.state_error = None
    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert len(drain_notifications("cli-tid")) == 1


async def test_bg_failed_read_rearms_disarmed_idle_polling():
    """A prior all-terminal read disarms the bg idle throttle; if the
    turn-boundary read for a newly launched process then FAILS, the failed
    read must re-arm rather than preserve the stale disarmed observation -
    otherwise the exit sits unsurfaced until the next turn boundary.
    Mirrors the async-task reader's pin."""
    gateway = FakeGraphGateway(
        state_values={"bg_processes": {}},
        process_statuses={"proc-1": "success"},
    )
    target = GraphTarget(local_graph=MagicMock())

    # Successful read with an all-terminal registry: idle polling disarms.
    async_notifier._bg_idle_reader_active_seen["cli-tid"] = False
    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert async_notifier._bg_idle_reader_active_seen["cli-tid"] is False

    # A process launches; the turn-boundary read for it fails.
    gateway.state_values = _bg_running_registry()
    gateway.state_error = RuntimeError("transient gateway failure")
    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )

    # The failed read must RE-ARM the disarmed thread, not preserve False.
    assert async_notifier._bg_idle_reader_active_seen["cli-tid"] is True

    # Failure clears; the idle tick surfaces the exit.
    gateway.state_error = None
    await async_notifier.enqueue_bg_process_completions_from_state_throttled(
        gateway, target, "cli-tid", min_interval_s=0.0
    )
    assert len(drain_notifications("cli-tid")) == 1


async def test_bg_reader_normalizes_state_values_none():
    """A thread with no checkpoint yet yields values=None; the channel access
    must not raise."""
    gateway = FakeGraphGateway()
    gateway.state_values = None  # bypass the constructor's `or {}` default
    target = GraphTarget(local_graph=MagicMock())

    active = await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )

    assert active == 0
    assert drain_notifications("cli-tid") == []


async def test_bg_reader_marks_and_reports_an_untracked_process():
    # The registry no longer has the process (its owner restarted): mark the
    # record in state, then report it once, with the pid.
    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(pid=4242),
        process_statuses={"proc-1": "unknown"},
    )
    target = GraphTarget(local_graph=MagicMock())

    active = await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert active == 0
    [(_, thread_id, values, as_node)] = gateway.updated_states
    assert thread_id == "cli-tid"
    assert as_node is None
    assert values == {
        "bg_processes": {
            "proc-1": {
                **_bg_running_registry(pid=4242)["bg_processes"]["proc-1"],
                "status": "untracked",
            }
        }
    }
    [n] = drain_notifications("cli-tid")
    assert (n.kind, n.task_id, n.status, n.pid) == (
        "bg-process",
        "proc-1",
        "untracked",
        4242,
    )
    assert (n.prompt, n.started_at) == ("sleep 5", "2026-11-03T11:00:00Z")

    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert gateway.process_status_calls == ["proc-1"]  # not re-polled
    assert drain_notifications("cli-tid") == []


async def test_bg_reader_routes_an_untracked_notice_to_the_launching_thread():
    # The record's origin thread wins over the thread the reader polled, as for
    # an exit, so the notice reaches the session that launched the process.
    registry = _bg_running_registry()
    registry["bg_processes"]["proc-1"]["origin_thread_id"] = "launcher-tid"
    gateway = FakeGraphGateway(
        state_values=registry, process_statuses={"proc-1": "unknown"}
    )

    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    assert drain_notifications("cli-tid") == []
    assert [n.status for n in drain_notifications("launcher-tid")] == ["untracked"]


def _bg_untracked_registry():
    registry = _bg_running_registry()
    registry["bg_processes"]["proc-1"]["status"] = "untracked"
    return registry


async def test_bg_reader_does_not_report_a_marked_record_again():
    # A later EvoSci process resumes the thread: it polls the marked process
    # once, still gets "unknown", and stays silent from then on.
    gateway = FakeGraphGateway(
        state_values=_bg_untracked_registry(), process_statuses={"proc-1": "unknown"}
    )
    target = GraphTarget(local_graph=MagicMock())

    for _ in range(2):
        active = await async_notifier.enqueue_bg_process_completions_from_state(
            gateway, target, "cli-tid"
        )
        assert active == 0

    assert gateway.process_status_calls == ["proc-1"]
    assert gateway.updated_states == []
    assert drain_notifications("cli-tid") == []


@pytest.mark.parametrize("status", ["running", "success"])
async def test_bg_reader_lets_a_tracking_registry_win_over_the_mark(status):
    # Local backend, two EvoSci processes on one thread: the one that did not
    # launch the process marked it; the launcher's registry still tracks it,
    # keeps polling while it runs and reports its exit.
    gateway = FakeGraphGateway(
        state_values=_bg_untracked_registry(), process_statuses={"proc-1": status}
    )

    active = await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    notices = [n.status for n in drain_notifications("cli-tid")]
    if status == "running":
        assert (active, notices) == (1, [])
    else:
        assert (active, notices) == (0, ["success"])
    assert gateway.updated_states == []


async def test_bg_reader_leaves_a_paused_thread_alone_until_it_resumes(monkeypatch):
    # A state write drops a pending interrupt, so nothing is written or reported
    # while the thread has pending tasks; the next poll after that does both.
    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(),
        process_statuses={"proc-1": "unknown"},
    )
    pending = {"next": ("HumanInTheLoopMiddleware.after_model",)}

    async def snapshot(target, thread_id):
        return SimpleNamespace(next=pending["next"], values=gateway.state_values)

    monkeypatch.setattr(gateway, "get_state_snapshot", snapshot)
    target = GraphTarget(local_graph=MagicMock())

    active = await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert active == 1  # keeps idle polling armed for the retry
    assert gateway.updated_states == []
    assert drain_notifications("cli-tid") == []

    pending["next"] = ()
    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert len(gateway.updated_states) == 1
    assert [n.status for n in drain_notifications("cli-tid")] == ["untracked"]


async def test_bg_reader_does_not_mark_over_uncommitted_task_writes(monkeypatch):
    # A kill after a tool step wrote its results, before its checkpoint, leaves
    # ``next`` empty and the tools in ``tasks``; a write would drop the results.
    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(),
        process_statuses={"proc-1": "unknown"},
    )

    async def snapshot(target, thread_id):
        return SimpleNamespace(
            next=(), tasks=(SimpleNamespace(name="tools"),), values=gateway.state_values
        )

    monkeypatch.setattr(gateway, "get_state_snapshot", snapshot)

    active = await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    assert active == 1
    assert gateway.updated_states == []
    assert drain_notifications("cli-tid") == []


async def test_bg_reader_reports_nothing_until_the_mark_is_written():
    # The server refuses the write while a run is in flight on the thread; the
    # process is reported only after a later poll has written the mark.
    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(),
        process_statuses={"proc-1": "unknown"},
    )
    gateway.update_error = RuntimeError("409: thread has in-flight runs")
    target = GraphTarget(local_graph=MagicMock())

    active = await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert active == 1
    assert drain_notifications("cli-tid") == []

    gateway.update_error = None
    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert [n.status for n in drain_notifications("cli-tid")] == ["untracked"]
    assert gateway.process_status_calls == ["proc-1", "proc-1"]


async def test_bg_reader_does_not_report_a_mark_written_since_the_read(monkeypatch):
    # Another EvoSci process marked the record after this reader read the
    # registry; that process reports it, so this one writes and reports nothing.
    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(),
        process_statuses={"proc-1": "unknown"},
    )
    stored = _bg_running_registry()
    stored["bg_processes"]["proc-1"]["status"] = async_notifier.UNTRACKED_STATUS

    async def snapshot(target, thread_id):
        return SimpleNamespace(next=(), values=stored)

    monkeypatch.setattr(gateway, "get_state_snapshot", snapshot)
    target = GraphTarget(local_graph=MagicMock())

    active = await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert active == 0
    assert gateway.updated_states == []
    assert drain_notifications("cli-tid") == []

    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert gateway.process_status_calls == ["proc-1"]  # not polled again


async def test_bg_reader_does_not_mark_over_an_exit_stored_since_the_read(
    monkeypatch,
):
    # Another EvoSci process that tracks the process stored its exit after this
    # reader read the registry: the mark would overwrite it, so nothing is
    # written or reported, and the next poll skips the record as terminal.
    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(pid=4242),
        process_statuses={"proc-1": "unknown"},
    )
    stored = _bg_running_registry(pid=4242)
    stored["bg_processes"]["proc-1"].update(status="success", returncode=0)

    async def snapshot(target, thread_id):
        return SimpleNamespace(next=(), values=stored)

    monkeypatch.setattr(gateway, "get_state_snapshot", snapshot)
    target = GraphTarget(local_graph=MagicMock())

    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert gateway.updated_states == []
    assert drain_notifications("cli-tid") == []

    gateway.state_values = stored
    active = await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert active == 0
    assert gateway.process_status_calls == ["proc-1"]


async def test_bg_reader_forgets_a_failed_mark_once_it_is_written():
    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(),
        process_statuses={"proc-1": "unknown"},
    )
    gateway.update_error = RuntimeError("409: thread has in-flight runs")
    target = GraphTarget(local_graph=MagicMock())

    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert async_notifier._bg_mark_failed_ids == {"proc-1"}

    gateway.update_error = None
    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert async_notifier._bg_mark_failed_ids == set()


async def test_bg_reader_drops_an_untracked_process_on_a_legacy_server_thread(caplog):
    # The server backend refuses every write and every run on a legacy
    # (non-UUID) thread, so the mark can never land and a notice would start a
    # turn that fails: drop the process silently and stop polling it.
    from EvoScientist.gateway.composite import LegacyThreadServerExecutionError

    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(),
        process_statuses={"proc-1": "unknown"},
    )
    gateway.update_error = LegacyThreadServerExecutionError("abcd1234")
    target = GraphTarget(local_graph=MagicMock())

    with caplog.at_level("DEBUG", logger=async_notifier.logger.name):
        for _ in range(2):
            active = await async_notifier.enqueue_bg_process_completions_from_state(
                gateway, target, "abcd1234"
            )
            assert active == 0

    assert drain_notifications("cli-tid") == []
    assert drain_notifications("abcd1234") == []
    assert gateway.process_status_calls == ["proc-1"]
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


async def test_bg_reader_warns_once_when_the_mark_keeps_failing(caplog):
    # A write that never succeeds keeps the notice back; the first failure is
    # a WARNING so there is a trail, the retries are DEBUG.
    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(),
        process_statuses={"proc-1": "unknown"},
    )
    gateway.update_error = RuntimeError("Ambiguous update, specify as_node")
    target = GraphTarget(local_graph=MagicMock())

    with caplog.at_level("DEBUG", logger=async_notifier.logger.name):
        for _ in range(3):
            await async_notifier.enqueue_bg_process_completions_from_state(
                gateway, target, "cli-tid"
            )

    levels = [r.levelname for r in caplog.records if "Could not mark" in r.getMessage()]
    assert levels == ["WARNING", "DEBUG", "DEBUG"]
    assert drain_notifications("cli-tid") == []


@pytest.mark.usefixtures("no_mcp")
async def test_bg_reader_marks_untracked_on_the_real_graph_when_the_dev_server_is_down(
    tmp_path, monkeypatch
):
    # Local backend, real main graph: the in-process registry does not have the
    # process and the dev server refuses the connection, so the gateway answers
    # "unknown". The mark leaves the thread without pending tasks and the next
    # run works; a later EvoSci process (fresh reader state) does not report it.
    from tests.fakes.goal import cli_goal_agent, history, message_input, run

    agent, _ = cli_goal_agent(tmp_path)
    await run(agent, message_input("hi"), thread="cli-tid")
    config = {"configurable": {"thread_id": "cli-tid"}}
    await agent.aupdate_state(config, _bg_running_registry(pid=4242))
    client = MagicMock()
    client.http.get = AsyncMock(side_effect=httpx.ConnectError("refused"))
    scoped = MagicMock()
    scoped.return_value.__aenter__.return_value = client
    monkeypatch.setattr("EvoScientist.background.poll_status", lambda _: "unknown")
    monkeypatch.setattr(
        "EvoScientist.EvoScientist._ensure_config", lambda: SimpleNamespace()
    )
    monkeypatch.setattr(
        "EvoScientist.gateway.local.needs_langgraph_dev", lambda *a, **k: True
    )
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.sdk.configured_langgraph_dev_url",
        lambda: "http://dev",
    )
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.sdk.langgraph_async_client_scoped", scoped
    )
    gateway = LocalGraphGateway()
    target = GraphTarget(local_graph=agent)

    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )

    [n] = drain_notifications("cli-tid")
    assert (n.status, n.pid) == ("untracked", 4242)
    state = await agent.aget_state(config)
    assert state.next == ()
    assert state.values["bg_processes"]["proc-1"]["status"] == "untracked"
    after = await run(agent, message_input("again"), thread="cli-tid")
    assert after.next == ()
    assert history(after)[-2:] == [("human", "again"), ("ai", "working on it")]

    _reset_notifier_state(async_notifier)
    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )
    assert drain_notifications("cli-tid") == []
    assert client.http.get.await_count == 2  # polled once more, still unknown


@pytest.mark.usefixtures("no_mcp")
async def test_bg_reader_mark_leaves_no_step_pending_after_a_closed_approval(
    tmp_path, monkeypatch
):
    # Closing a declined approval ends with an ``__end__`` clear, after which the
    # node the mark is attributed to is not the end; nothing may stay pending.
    from langchain_core.messages import AIMessage

    from EvoScientist.backends import close_parked_checkpoint
    from tests.fakes.goal import cli_goal_agent, message_input, run, tool_call

    agent, _ = cli_goal_agent(tmp_path)
    await run(agent, message_input("hi"), thread="cli-tid")
    config = {"configurable": {"thread_id": "cli-tid"}}
    call = tool_call("execute", command="ls")
    records = {
        **_bg_running_registry("p1")["bg_processes"],
        **_bg_running_registry("p2")["bg_processes"],
    }
    await agent.aupdate_state(
        config,
        {"bg_processes": records, "messages": [AIMessage("", tool_calls=[call])]},
        as_node="model",
    )
    gateway = LocalGraphGateway()
    target = GraphTarget(local_graph=agent)
    await close_parked_checkpoint(gateway, target, "cli-tid", reason="rejected")
    monkeypatch.setattr("EvoScientist.background.poll_status", lambda _: "unknown")
    monkeypatch.setattr(
        "EvoScientist.EvoScientist._ensure_config", lambda: SimpleNamespace()
    )
    monkeypatch.setattr(
        "EvoScientist.gateway.local.needs_langgraph_dev", lambda *a, **k: False
    )

    active = await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, target, "cli-tid"
    )

    state = await agent.aget_state(config)
    assert (active, state.next) == (0, ())
    assert {k: r["status"] for k, r in state.values["bg_processes"].items()} == {
        "p1": "untracked",
        "p2": "untracked",
    }
    assert sorted(n.task_id for n in drain_notifications("cli-tid")) == ["p1", "p2"]


async def test_bg_reader_keeps_a_pause_that_appears_after_the_mark(monkeypatch):
    # Another client paused the thread between the mark and the re-read: its
    # pending step is that pause, so nothing is cleared.
    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(),
        process_statuses={"proc-1": "unknown"},
    )
    snapshots = iter(
        [
            SimpleNamespace(next=(), tasks=(), values=gateway.state_values),
            SimpleNamespace(
                next=("tools",), tasks=(), interrupts=("pause",), values={}
            ),
        ]
    )

    async def snapshot(target, thread_id):
        return next(snapshots)

    monkeypatch.setattr(gateway, "get_state_snapshot", snapshot)

    await async_notifier.enqueue_bg_process_completions_from_state(
        gateway, GraphTarget(local_graph=MagicMock()), "cli-tid"
    )

    assert [as_node for *_, as_node in gateway.updated_states] == [None]
    assert [n.status for n in drain_notifications("cli-tid")] == ["untracked"]


async def test_bg_reader_throttle_rate_limits(monkeypatch):
    gateway = FakeGraphGateway(
        state_values=_bg_running_registry(),
        process_statuses={"proc-1": "running"},
    )
    target = GraphTarget(local_graph=MagicMock())
    clock = {"t": 500.0}
    monkeypatch.setattr(async_notifier.time, "monotonic", lambda: clock["t"])

    await async_notifier.enqueue_bg_process_completions_from_state_throttled(
        gateway, target, "cli-tid", min_interval_s=3.0
    )
    assert gateway.process_status_calls == ["proc-1"]

    clock["t"] += 1.0
    await async_notifier.enqueue_bg_process_completions_from_state_throttled(
        gateway, target, "cli-tid", min_interval_s=3.0
    )
    assert gateway.process_status_calls == ["proc-1"]  # throttled

    clock["t"] += 3.0
    await async_notifier.enqueue_bg_process_completions_from_state_throttled(
        gateway, target, "cli-tid", min_interval_s=3.0
    )
    assert gateway.process_status_calls == ["proc-1", "proc-1"]


async def test_bg_reader_reserves_process_id_across_concurrent_polls():
    """An idle tick racing a turn-boundary read cannot double-enqueue one
    exit: the second invocation skips the in-flight reservation and its
    enqueue is short-circuited by the seen set."""
    import asyncio

    class _SlowStatusGateway(FakeGraphGateway):
        async def get_process_status(self, target, thread_id, process_id):
            await asyncio.sleep(0.05)
            return "success"

    gateway = _SlowStatusGateway(
        state_values={
            "bg_processes": {
                "proc-1": {
                    "process_id": "proc-1",
                    "name": "demo",
                    "command": "sleep 5",
                    "status": "running",
                    "origin_thread_id": "cli-tid",
                }
            }
        },
    )
    target = GraphTarget(local_graph=MagicMock())

    await asyncio.gather(
        async_notifier.enqueue_bg_process_completions_from_state(
            gateway, target, "cli-tid"
        ),
        async_notifier.enqueue_bg_process_completions_from_state(
            gateway, target, "cli-tid"
        ),
    )

    assert len(drain_notifications("cli-tid")) == 1
    assert async_notifier._bg_reader_in_flight == set()


@pytest.mark.parametrize("refused", [False, True], ids=["busy", "refused"])
def test_rich_keeps_notifications_while_the_thread_is_busy(
    monkeypatch, workspace, refused
):
    from EvoScientist.gateway import ThreadBusyError

    refusals: list[object] = []

    def stream(request):
        async def events():
            if refused and not refusals:
                refusals.append(request)
                raise ThreadBusyError("busy")
            yield {"type": "done", "content": "ok", "response": "ok"}

        return events()

    gateway = FakeGraphGateway(
        stream=stream,
        state_values={"bg_processes": {"p1": {"status": "running"}}},
        generated_thread_ids=["tid"],
    )
    gateway.idle = refused
    sent_while_busy: list[int] = []

    async def prompt(*args, **kwargs):
        # The real queue poll reaches the notice while the prompt waits.
        for _ in range(250):
            if refusals if refused else len(gateway.idle_waits) >= 2:
                break
            await asyncio.sleep(0.02)
        sent_while_busy.append(len(gateway.requests))
        gateway.idle = True
        for _ in range(250):
            if len(gateway.requests) >= (2 if refused else 1):
                break
            await asyncio.sleep(0.02)
        raise EOFError

    _queue_exits("tid", with_agent=False)
    _rich_session(monkeypatch, workspace, gateway, prompt)
    if not refused:
        assert sent_while_busy == [0]
    # Kept, then delivered once the thread is idle (a refused turn: sent again).
    assert len(gateway.requests) == (2 if refused else 1)
    drain_notifications()


def test_serve_leaves_an_unanswered_approvals_close_to_the_server(monkeypatch):
    """Nobody answers a notification turn's approval, and the serve loop
    handles no chat while the turn is open: the turn ends at once."""
    from langchain_core.messages import AIMessage

    from tests.fakes.common import (
        FakeCheckpointAgent,
        attended_config,
        interrupt_event,
    )

    async def park(_request):
        yield interrupt_event(1)

    call = {"name": "execute", "args": {"command": "ls"}, "id": "c1"}
    gateway = FakeGraphGateway(
        stream=park,
        state_values={"bg_processes": {"p1": {"status": "running"}}},
        checkpoint=FakeCheckpointAgent(
            next=("HumanInTheLoopMiddleware.after_model",),
            values={"messages": [AIMessage(content="", tool_calls=[call])]},
        ),
    )
    attended_config(monkeypatch)
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)

    async def no_terminal(**_kwargs):
        raise EOFError

    # Nobody at the terminal; Windows CI has no console for questionary at all.
    monkeypatch.setattr(
        "questionary.select", lambda *a, **kw: SimpleNamespace(ask_async=no_terminal)
    )
    _queue_exits("tid", with_agent=False)

    _serve_drain(gateway)

    assert [reason for _tid, reason, _ids in gateway.queued_closes] == ["unanswered"]
    assert gateway.joined_runs == []
