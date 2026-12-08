"""The TUI and consumer loops on the real main graph (scripted model, local gateway).

A decline closes the pauses it leaves, and parallel sub-agents' approvals,
however answered, run each command once.
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from contextlib import aclosing
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("textual")

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from EvoScientist.cli.widgets.subagent_widget import SubAgentWidget
from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget
from EvoScientist.config import EvoScientistConfig
from EvoScientist.EvoScientist import create_cli_agent
from EvoScientist.gateway import RuntimeGateways
from EvoScientist.gateway.local import LocalGraphGateway
from EvoScientist.paths import Workspace
from tests.fakes.common import close_result
from tests.fakes.tui import capture_app

pytestmark = pytest.mark.usefixtures("no_mcp")


# A call that had started when the user rejected an approval elsewhere.
NOT_FINISHED = ("did not finish", "rejected", False)


class _Held:
    """A scripted reply the model gives only once the test releases it (work
    that is still running)."""

    def __init__(self, message: AIMessage) -> None:
        self.message = message
        self.entered = threading.Event()
        self.release = threading.Event()
        self.returned = threading.Event()


class _ByTask(BaseChatModel):
    """Answers from the script named by the task's first human message, so the
    main agent and each sub-agent follow their own script whatever the order."""

    scripts: dict[str, list[Any]]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        key, start = None, 0
        for index, message in enumerate(messages):
            if message.type == "human":
                for name in self.scripts:
                    if str(message.content).strip().startswith(name):
                        key, start = name, index
        script = self.scripts.get(key or "", [])
        done = sum(1 for message in messages[start:] if message.type == "ai")
        step = script[done] if done < len(script) else AIMessage("extra")
        if isinstance(step, _Held):
            step.entered.set()
            step.release.wait(timeout=30)
            step.returned.set()
            step = step.message
        return ChatResult(generations=[ChatGeneration(message=step)])


def _call(call_id: str, name: str, **args) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _task(call_id: str, key: str) -> dict:
    return _call(
        call_id, "task", subagent_type="general-purpose", description=f"{key} work"
    )


def _write(call_id: str, name: str) -> dict:
    return _call(call_id, "write_file", file_path=f"/{name}", content="x")


def _two_sub_agents() -> tuple[dict[str, list[Any]], _Held]:
    """Sub-agent A asks to run a command at once; sub-agent B writes a file,
    keeps working until released, writes another and finishes."""
    held = _Held(AIMessage("", tool_calls=[_write("b2", "b2.txt")]))
    scripts = {
        "go": [AIMessage("", tool_calls=[_task("t1", "SUBA"), _task("t2", "SUBB")])],
        "SUBA": [
            AIMessage("", tool_calls=[_call("a1", "execute", command="echo a > a.txt")])
        ],
        "SUBB": [
            AIMessage("", tool_calls=[_write("b1", "b1.txt")]),
            held,
            AIMessage("subb done"),
        ],
    }
    return scripts, held


async def _until(condition, *, seconds: float = 20.0) -> None:
    for _ in range(int(seconds / 0.02)):
        if condition():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("the expected point was never reached")


async def _settle(task: asyncio.Future) -> None:
    """Never leave a turn running behind a failed test."""
    if not task.done():
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def _agent(tmp_path, scripts):
    cfg = EvoScientistConfig(enable_async_subagents=False, memory_workers_enabled=False)
    return create_cli_agent(
        workspace=Workspace(tmp_path),
        config=cfg,
        chat_model=_ByTask(scripts=scripts),
        checkpointer=InMemorySaver(),
    )


async def _results(agent, thread_id: str) -> tuple[tuple, dict[str, str]]:
    state = await agent.aget_state({"configurable": {"thread_id": thread_id}})
    return state.next, {
        message.tool_call_id: str(message.content)
        for message in state.values["messages"]
        if message.type == "tool"
    }


def _files(tmp_path) -> list[str]:
    return sorted(path.name for path in tmp_path.glob("*.txt"))


def _rows(app) -> dict[str, str]:
    """What the row of each tool call says, sub-agents' calls included."""
    return {widget._tool_id: widget._status for widget in app.query(ToolCallWidget)}


async def test_the_tui_lets_a_working_sibling_finish_then_closes_the_decline(
    monkeypatch, workspace, tmp_path
):
    scripts, held = _two_sub_agents()
    agent = _agent(tmp_path, scripts)
    app = await capture_app(monkeypatch, workspace)
    gateway = LocalGraphGateway()
    shown: list[int] = []

    async def _reject(_widget):
        shown.append(1)
        return SimpleNamespace(decisions=None, auto_approve_session=False)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app._runtime_gateways = RuntimeGateways(
            thread_store=gateway.thread_store, graph_gateway=gateway
        )
        monkeypatch.setattr(app, "_await_agent_ready", AsyncMock(return_value=agent))
        monkeypatch.setattr(app, "_wait_for_approval", _reject)
        turn = asyncio.ensure_future(app._stream_with_widgets("go"))
        try:
            await _until(lambda: shown and held.entered.is_set())
            # The sibling is held, so a turn that goes on reading cannot end.
            await asyncio.sleep(0.3)
            assert not turn.done()
            held.release.set()
            await asyncio.wait_for(turn, timeout=20)
            position, results = await _results(agent, app._conversation_tid)
            rows = _rows(app)
        finally:
            held.release.set()
            await _settle(turn)

    assert len(shown) == 1
    assert _files(tmp_path) == ["b1.txt", "b2.txt"]
    assert position == ()
    assert results["t2"] == "subb done"
    assert close_result(results["t1"]) == NOT_FINISHED
    # The declined command says so; the sibling's finished calls keep theirs.
    assert (rows["a1"], rows["b1"], rows["b2"]) == ("rejected", "success", "success")


def _slow_protocol_events(monkeypatch, seconds: float) -> None:
    """Hold back the decoder's protocol events (tool calls, approvals), so the
    sub-agent ends, which another producer announces, overtake them."""
    from EvoScientist.stream import events as events_mod

    process = events_mod._V3EventProcessor.process

    async def _late(self, event):
        await asyncio.sleep(seconds)
        return await process(self, event)

    if seconds:
        monkeypatch.setattr(events_mod._V3EventProcessor, "process", _late)


async def _thread_shows_the_pause(agent, thread_id: str) -> None:
    """Wait until the thread records the approval. An answer that leaves
    before that meets another, existing race: the resume finds nothing parked."""
    config = {"configurable": {"thread_id": thread_id}}
    for _ in range(500):
        state = await agent.aget_state(config)
        if any(task.interrupts for task in state.tasks):
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the thread never showed the approval")


async def _tui(monkeypatch, workspace, agent, answer):
    """The app on the real local gateway, its approval widget answered by ``answer``."""
    app = await capture_app(monkeypatch, workspace)
    gateway = LocalGraphGateway()
    monkeypatch.setattr(app, "_await_agent_ready", AsyncMock(return_value=agent))
    monkeypatch.setattr(app, "_wait_for_approval", answer)
    return app, gateway


@pytest.mark.parametrize("lag", [0.0, 0.05])
async def test_the_tui_marks_both_sub_agent_commands_when_the_first_is_declined(
    monkeypatch, workspace, tmp_path, lag
):
    """Two sub-agents each ask to run a command and the first approval is
    declined: the second is not asked, nothing runs, both rows read rejected."""
    _slow_protocol_events(monkeypatch, lag)
    scripts = {
        "go": [AIMessage("", tool_calls=[_task("t1", "SUBA"), _task("t2", "SUBB")])],
        "SUBA": [
            AIMessage("", tool_calls=[_call("a1", "execute", command="echo a > a.txt")])
        ],
        "SUBB": [
            AIMessage("", tool_calls=[_call("b1", "execute", command="echo b > b.txt")])
        ],
    }
    agent = _agent(tmp_path, scripts)
    shown: list[int] = []

    async def _reject(_widget):
        shown.append(1)
        return SimpleNamespace(decisions=None, auto_approve_session=False)

    app, gateway = await _tui(monkeypatch, workspace, agent, _reject)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app._runtime_gateways = RuntimeGateways(
            thread_store=gateway.thread_store, graph_gateway=gateway
        )
        turn = asyncio.ensure_future(app._stream_with_widgets("go"))
        try:
            await asyncio.wait_for(turn, timeout=20)
            position, _ = await _results(agent, app._conversation_tid)
            rows = _rows(app)
        finally:
            await _settle(turn)

    assert len(shown) == 1
    assert _files(tmp_path) == []
    assert position == ()
    assert rows == {"a1": "rejected", "b1": "rejected"}


@pytest.mark.skipif(sys.platform == "win32", reason="the command is a POSIX loop")
@pytest.mark.parametrize("lag", [0.0, 0.05])
async def test_the_tui_shows_an_approved_sub_agent_command_as_running(
    monkeypatch, workspace, tmp_path, lag
):
    """The command says when it has started and then waits for a file, so the
    row can be read while it runs."""
    _slow_protocol_events(monkeypatch, lag)
    waiting = (
        "echo started > started.txt; "
        "while [ ! -f go.txt ]; do sleep 0.05; done; echo a > a.txt"
    )
    scripts = {
        "go": [AIMessage("", tool_calls=[_task("t1", "SUBA")]), AIMessage("all done")],
        "SUBA": [
            AIMessage("", tool_calls=[_call("a1", "execute", command=waiting)]),
            AIMessage("suba done"),
        ],
    }
    agent = _agent(tmp_path, scripts)
    shown: list[int] = []

    async def _approve(_widget):
        await _thread_shows_the_pause(agent, app._conversation_tid)
        shown.append(1)
        return SimpleNamespace(
            decisions=[{"type": "approve"}], auto_approve_session=False
        )

    app, gateway = await _tui(monkeypatch, workspace, agent, _approve)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app._runtime_gateways = RuntimeGateways(
            thread_store=gateway.thread_store, graph_gateway=gateway
        )
        turn = asyncio.ensure_future(app._stream_with_widgets("go"))
        try:
            # The approved command is running: the round that asked has been
            # cleaned up and the resumed one is under way.
            started = tmp_path / "started.txt"
            await _until(lambda: started.exists() or turn.done(), seconds=10)
            assert not turn.done()
            box = app.query_one(SubAgentWidget)

            def _running() -> bool:
                return _rows(app) == {"a1": "running"} and box._is_active

            await _until(_running, seconds=5)
            # And it stays so while the command runs, which waits for the file.
            await asyncio.sleep(0.6)
            assert _running()
            assert not turn.done()
            (tmp_path / "go.txt").write_text("")
            await asyncio.wait_for(turn, timeout=20)
            rows = _rows(app)
        finally:
            # Let the command end by itself before the turn is given up: a turn
            # cancelled under a running command can keep the process alive.
            (tmp_path / "go.txt").write_text("")
            await asyncio.wait({turn}, timeout=5)
            await _settle(turn)

    assert len(shown) == 1
    assert _files(tmp_path) == ["a.txt", "go.txt", "started.txt"]
    assert rows == {"a1": "success"}
    assert not box._is_active


async def test_the_consumer_closes_a_declined_sub_agent_command(tmp_path, monkeypatch):
    import EvoScientist.channels.interaction as interaction_mod
    from EvoScientist.channels.bus.events import InboundMessage
    from EvoScientist.channels.bus.message_bus import MessageBus
    from EvoScientist.channels.channel_manager import ChannelManager
    from EvoScientist.channels.consumer import InboundConsumer
    from tests.fakes.common import StubChannel

    monkeypatch.setattr(
        interaction_mod, "config_policy_snapshot", lambda reqs: (None, {})
    )
    scripts = {
        "go": [AIMessage("", tool_calls=[_task("t1", "SUBA")])],
        "SUBA": [
            AIMessage("", tool_calls=[_write("a0", "a0.txt")]),
            AIMessage(
                "", tool_calls=[_call("a1", "execute", command="echo a > a.txt")]
            ),
        ],
    }
    work = tmp_path / "work"
    work.mkdir()
    agent = _agent(work, scripts)
    bus = MessageBus()
    manager = ChannelManager(bus, media_dir=tmp_path / "media")
    manager.register(StubChannel())
    consumer = InboundConsumer(
        bus=bus,
        manager=manager,
        agent=agent,
        thread_id="",
        workspace=Workspace("/tmp/channel-project"),
        graph_gateway=LocalGraphGateway(),
        max_concurrent=2,
        max_pending=10,
        inference_timeout=30.0,
        drain_timeout=1.0,
    )

    async def _send(content: str) -> None:
        await bus.publish_inbound(
            InboundMessage(
                channel="stub", sender_id="u1", chat_id="c1", content=content
            )
        )

    runner = asyncio.create_task(consumer.run())
    await _send("go")
    prompt = await asyncio.wait_for(bus.consume_outbound(), timeout=20.0)
    assert "Approval Required" in prompt.content
    await _send("2")
    feedback = await asyncio.wait_for(bus.consume_outbound(), timeout=10.0)
    assert feedback.content == "❌ Rejected"
    await consumer.stop()
    await runner

    position, results = await _results(agent, await consumer._get_thread_id("u1"))
    assert position == ()
    assert close_result(results["t1"]) == NOT_FINISHED
    assert _files(work) == ["a0.txt"]


async def test_the_tui_closes_a_decline_when_ctrl_c_stops_the_sibling(
    monkeypatch, workspace, tmp_path
):
    """The turn runs as the app runs it and is stopped with the app's own
    action while the sibling still works: the decline is recorded for both."""
    from EvoScientist.stream.display import discard_stream_cancel

    scripts, held = _two_sub_agents()
    agent = _agent(tmp_path, scripts)
    app = await capture_app(monkeypatch, workspace)
    gateway = LocalGraphGateway()
    shown: list[int] = []

    async def _reject(_widget):
        shown.append(1)
        return SimpleNamespace(decisions=None, auto_approve_session=False)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app._runtime_gateways = RuntimeGateways(
            thread_store=gateway.thread_store, graph_gateway=gateway
        )
        monkeypatch.setattr(app, "_await_agent_ready", AsyncMock(return_value=agent))
        monkeypatch.setattr(app, "_wait_for_approval", _reject)
        turn = asyncio.ensure_future(app._run_turn("go", resolve_mentions=False))
        app._run_task = turn
        try:
            await _until(lambda: shown and held.entered.is_set())
            await pilot.pause()
            assert app._busy
            app.action_request_quit()
            await asyncio.wait({turn}, timeout=20)
            assert turn.done()
            position, results = await _results(agent, app._conversation_tid)
            # The model call that was cut returns later; nothing is written then.
            held.release.set()
            await _until(held.returned.is_set)
            await asyncio.sleep(0.2)
            assert await _results(agent, app._conversation_tid) == (position, results)
        finally:
            held.release.set()
            await _settle(turn)
            discard_stream_cancel()

    assert position == ()
    assert close_result(results["t1"]) == NOT_FINISHED
    assert close_result(results["t2"]) == NOT_FINISHED
    assert _files(tmp_path) == ["b1.txt"]


# -- #629: two sub-agents at a pause at once ---------------------------------------

# Appends "start" to <name>.log, waits for go.txt, appends "end". Python, so
# the command runs the same in bash and in cmd.exe.
_WAITER = """\
import pathlib, sys, time
log = pathlib.Path(sys.argv[1] + ".log")
with log.open("a") as f:
    f.write("start\\n")
while not pathlib.Path("go.txt").exists():
    time.sleep(0.02)
with log.open("a") as f:
    f.write("end\\n")
"""


def _waiter(tmp_path, name: str) -> str:
    (tmp_path / "waiter.py").write_text(_WAITER)
    # By name, found on PATH (``_interpreter_on_path``): an absolute path in
    # the command is either refused (a quoted one under /home/, as on a CI
    # runner) or mapped into the workspace (an unquoted one elsewhere).
    return f"{Path(sys.executable).name} waiter.py {name}"


@pytest.fixture(autouse=True)
def _interpreter_on_path(monkeypatch):
    """The test's interpreter comes first on the agent shell's PATH."""
    monkeypatch.setenv(
        "PATH", os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]])
    )


def _log(tmp_path, name: str) -> list[str]:
    path = tmp_path / f"{name}.log"
    return path.read_text().split() if path.exists() else []


def _release_once_started(held: _Held, log, grace: float = 0.5) -> threading.Event:
    """Let the sibling go on once the approved command has started, or *grace*
    seconds after A's pause when it does not start: the approved command must
    not run before every pause of the run is answered. Set the returned event
    when A is answered, or, where A is asked only once the run stops, when its
    pause is streamed."""
    answered = threading.Event()

    def _watch() -> None:
        answered.wait(timeout=20.0)
        deadline = time.monotonic() + grace
        while not log.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        held.release.set()

    threading.Thread(target=_watch, daemon=True).start()
    return answered


def _parallel_commands(tmp_path) -> tuple[dict[str, list[Any]], _Held]:
    """Sub-agent A asks to run a command at once; B asks once released."""
    held = _Held(
        AIMessage(
            "", tool_calls=[_call("b1", "execute", command=_waiter(tmp_path, "b"))]
        )
    )
    scripts = {
        "go": [
            AIMessage("", tool_calls=[_task("t1", "SUBA"), _task("t2", "SUBB")]),
            AIMessage("main done"),
        ],
        "SUBA": [
            AIMessage(
                "", tool_calls=[_call("a1", "execute", command=_waiter(tmp_path, "a"))]
            ),
            AIMessage("suba done"),
        ],
        "SUBB": [held, AIMessage("subb done")],
    }
    return scripts, held


# How A and B are answered: a human approves A, then approves or declines B;
# or a config rule (an allow list) approves A and a human approves B.
PARALLEL_CASES = pytest.mark.parametrize("case", ["approve", "decline", "a-by-rule"])


def _config_rule(monkeypatch, case: str, a_answered: threading.Event) -> None:
    import EvoScientist.channels.interaction as interaction_mod

    def _snapshot(reqs):
        commands = [str(req.get("args", {}).get("command", "")) for req in reqs]
        if case == "a-by-rule" and all(c.endswith(" a") for c in commands):
            a_answered.set()
            return [{"type": "approve"} for _ in reqs], {}
        return None, {}

    monkeypatch.setattr(interaction_mod, "config_policy_snapshot", _snapshot)


@PARALLEL_CASES
async def test_the_tui_runs_an_approved_sub_agent_command_once(
    monkeypatch, workspace, tmp_path, case
):
    """#629: A's approval is answered while B still works, and B asks next.
    One resume answers both once the run has stopped, so A's command starts
    once; a declined B never runs and A still finishes."""
    scripts, held = _parallel_commands(tmp_path)
    a_answered = _release_once_started(held, tmp_path / "a.log")
    _config_rule(monkeypatch, case, a_answered)
    agent = _agent(tmp_path, scripts)
    asked: list[str] = []

    async def _answer(widget):
        command = widget._action_requests[0]["args"]["command"]
        asked.append(command[-1])
        if command.endswith(" a"):
            a_answered.set()
        if command.endswith(" b"):
            (tmp_path / "go.txt").write_text("")
        approved = command.endswith(" a") or case != "decline"
        return SimpleNamespace(
            decisions=[{"type": "approve"}] if approved else None,
            auto_approve_session=False,
        )

    app, gateway = await _tui(monkeypatch, workspace, agent, _answer)
    requests: list[Any] = []
    stream_events = LocalGraphGateway.stream_events

    def _recording(self, request):
        requests.append(request.message)
        return stream_events(self, request)

    monkeypatch.setattr(LocalGraphGateway, "stream_events", _recording)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app._runtime_gateways = RuntimeGateways(
            thread_store=gateway.thread_store, graph_gateway=gateway
        )
        turn = asyncio.ensure_future(app._stream_with_widgets("go"))
        try:
            await asyncio.wait_for(turn, timeout=30)
            position, _ = await _results(agent, app._conversation_tid)
            rows = _rows(app)
        finally:
            held.release.set()
            (tmp_path / "go.txt").write_text("")
            await _settle(turn)

    assert asked == (["b"] if case == "a-by-rule" else ["a", "b"])
    assert _log(tmp_path, "a") == ["start", "end"]
    assert position == ()
    # The prompt, then one resume carrying every answer.
    assert len(requests) == 2
    assert len(requests[1].resume) == (1 if case == "decline" else 2)
    if case == "decline":
        assert _log(tmp_path, "b") == []
        assert (rows["a1"], rows["b1"]) == ("success", "rejected")
    else:
        assert _log(tmp_path, "b") == ["start", "end"]
        assert (rows["a1"], rows["b1"]) == ("success", "success")


@PARALLEL_CASES
async def test_the_consumer_runs_an_approved_sub_agent_command_once(
    monkeypatch, tmp_path, case
):
    """#629 on a chat: both approvals are asked once the run has stopped and
    answered by one resume, so A's command starts once; a declined B never
    runs, A still finishes, and then the pause left is closed."""
    from EvoScientist.channels.bus.events import InboundMessage
    from EvoScientist.channels.bus.message_bus import MessageBus
    from EvoScientist.channels.channel_manager import ChannelManager
    from EvoScientist.channels.consumer import InboundConsumer
    from tests.fakes.common import StubChannel

    work = tmp_path / "work"
    work.mkdir()
    scripts, held = _parallel_commands(work)
    a_paused = _release_once_started(held, work / "a.log")
    _config_rule(monkeypatch, case, a_paused)
    stream_events = LocalGraphGateway.stream_events

    async def _watching(self, request):
        async with aclosing(stream_events(self, request)) as events:
            async for event in events:
                if event.get("type") == "interrupt" and any(
                    str(req.get("args", {}).get("command", "")).endswith(" a")
                    for req in event.get("action_requests", [])
                ):
                    a_paused.set()
                yield event

    monkeypatch.setattr(LocalGraphGateway, "stream_events", _watching)
    agent = _agent(work, scripts)
    bus = MessageBus()
    manager = ChannelManager(bus, media_dir=tmp_path / "media")
    manager.register(StubChannel())
    consumer = InboundConsumer(
        bus=bus,
        manager=manager,
        agent=agent,
        thread_id="",
        workspace=Workspace(str(tmp_path / "project")),
        graph_gateway=LocalGraphGateway(),
        max_concurrent=2,
        max_pending=10,
        inference_timeout=30.0,
        drain_timeout=1.0,
    )

    async def _send(content: str) -> None:
        await bus.publish_inbound(
            InboundMessage(
                channel="stub", sender_id="u1", chat_id="c1", content=content
            )
        )

    async def _closed() -> tuple[tuple, dict[str, str]]:
        thread_id = await consumer._get_thread_id("u1")
        for _ in range(1000):
            position, results = await _results(agent, thread_id)
            if position == () and "t1" in results:
                return position, results
            await asyncio.sleep(0.02)
        raise AssertionError("the turn never ended")

    runner = asyncio.create_task(consumer.run())
    asked: list[str] = []
    try:
        await _send("go")
        while True:
            out = await asyncio.wait_for(bus.consume_outbound(), timeout=20.0)
            if "Approval Required" in out.content:
                name = "a" if "waiter.py a" in out.content else "b"
                asked.append(name)
                if name == "b":
                    (work / "go.txt").write_text("")
                await _send("2" if name == "b" and case == "decline" else "1")
            elif "main done" in out.content or out.content == "❌ Rejected":
                break
        position, results = await _closed()
    finally:
        held.release.set()
        (work / "go.txt").write_text("")
        await consumer.stop()
        await runner

    assert asked == (["b"] if case == "a-by-rule" else ["a", "b"])
    assert _log(work, "a") == ["start", "end"]
    assert position == ()
    assert results["t1"] == "suba done"
    if case == "decline":
        assert _log(work, "b") == []
        assert close_result(results["t2"]) == NOT_FINISHED
    else:
        assert _log(work, "b") == ["start", "end"]
        assert results["t2"] == "subb done"


# -- #629: two questions and a command in one model message --------------------------


def _question(call_id: str, text: str) -> dict:
    return _call(call_id, "ask_user", questions=[{"question": text, "type": "text"}])


def _questions_and_a_command(tmp_path) -> dict[str, list[Any]]:
    """The main agent asks two questions and runs a command in one message."""
    return {
        "go": [
            AIMessage(
                "",
                tool_calls=[
                    _question("q1", "First?"),
                    _question("q2", "Second?"),
                    _call("x1", "execute", command=_waiter(tmp_path, "x")),
                ],
            ),
            AIMessage("main done"),
        ]
    }


def _answered(tmp_path, asked: list[str], what: str) -> None:
    """Record an answer; the command, if it has started, ends with the last one."""
    asked.append(what)
    if len(asked) == 3:
        (tmp_path / "go.txt").write_text("")


async def test_the_tui_runs_a_command_asked_beside_two_questions_once(
    monkeypatch, workspace, tmp_path
):
    """#629: once the command is approved and both questions are answered,
    the command has run once."""
    import EvoScientist.channels.interaction as interaction_mod

    monkeypatch.setattr(
        interaction_mod, "config_policy_snapshot", lambda _reqs: (None, {})
    )
    agent = _agent(tmp_path, _questions_and_a_command(tmp_path))
    asked: list[str] = []

    async def _approve(_widget):
        await asyncio.sleep(0.1)
        _answered(tmp_path, asked, "execute")
        return SimpleNamespace(
            decisions=[{"type": "approve"}], auto_approve_session=False
        )

    app, gateway = await _tui(monkeypatch, workspace, agent, _approve)

    async def _answer(ask_w):
        await asyncio.sleep(0.1)
        _answered(tmp_path, asked, ask_w._questions[0]["question"])
        return {"answers": ["yes"], "status": "answered"}

    monkeypatch.setattr(app, "_wait_for_ask_user", _answer)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app._runtime_gateways = RuntimeGateways(
            thread_store=gateway.thread_store, graph_gateway=gateway
        )
        turn = asyncio.ensure_future(app._stream_with_widgets("go"))
        try:
            await asyncio.wait_for(turn, timeout=30)
            position, results = await _results(agent, app._conversation_tid)
        finally:
            (tmp_path / "go.txt").write_text("")
            await _settle(turn)

    assert sorted(asked) == ["First?", "Second?", "execute"]
    assert _log(tmp_path, "x") == ["start", "end"]
    assert position == ()
    assert {"q1", "q2", "x1"} <= results.keys()


async def test_the_consumer_runs_a_command_asked_beside_two_questions_once(
    monkeypatch, tmp_path
):
    """#629 on a chat: the questions are asked once the run has stopped, so
    the command must be able to end before they are answered; it runs once."""
    import EvoScientist.channels.interaction as interaction_mod
    from EvoScientist.channels.bus.events import InboundMessage
    from EvoScientist.channels.bus.message_bus import MessageBus
    from EvoScientist.channels.channel_manager import ChannelManager
    from EvoScientist.channels.consumer import InboundConsumer
    from tests.fakes.common import StubChannel

    monkeypatch.setattr(
        interaction_mod, "config_policy_snapshot", lambda _reqs: (None, {})
    )
    work = tmp_path / "work"
    work.mkdir()
    (work / "go.txt").write_text("")
    agent = _agent(work, _questions_and_a_command(work))
    bus = MessageBus()
    manager = ChannelManager(bus, media_dir=tmp_path / "media")
    manager.register(StubChannel())
    consumer = InboundConsumer(
        bus=bus,
        manager=manager,
        agent=agent,
        thread_id="",
        workspace=Workspace(str(tmp_path / "project")),
        graph_gateway=LocalGraphGateway(),
        max_concurrent=2,
        max_pending=10,
        inference_timeout=30.0,
        drain_timeout=1.0,
    )

    async def _send(content: str) -> None:
        await bus.publish_inbound(
            InboundMessage(
                channel="stub", sender_id="u1", chat_id="c1", content=content
            )
        )

    runner = asyncio.create_task(consumer.run())
    asked: list[str] = []
    try:
        await _send("go")
        while True:
            out = await asyncio.wait_for(bus.consume_outbound(), timeout=20.0)
            if "Approval Required" in out.content:
                asked.append("execute")
                await _send("1")
            elif "First?" in out.content or "Second?" in out.content:
                asked.append("First?" if "First?" in out.content else "Second?")
                await _send("yes")
            elif "main done" in out.content:
                break
        thread_id = await consumer._get_thread_id("u1")
        position, results = await _results(agent, thread_id)
    finally:
        await consumer.stop()
        await runner

    assert sorted(asked) == ["First?", "Second?", "execute"]
    assert _log(work, "x") == ["start", "end"]
    assert position == ()
    assert {"q1", "q2", "x1"} <= results.keys()
