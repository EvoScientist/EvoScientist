"""The served graph's run entry (``_EvoFilteredGraph.astream``).

A run stopped from the WebUI or cut by the server gateway leaves the thread
parked mid-batch; new input would make LangGraph drop the finished calls'
results, so the entry repairs it first. A run that carries
``CLOSE_PAUSE_KEY`` closes the thread's pause instead of running the agent.
These tests drive a real deep agent, switched to the served class, on the
server's SQLite checkpointer with a config shaped like langgraph-api's.
"""

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from deepagents import create_deep_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.pregel import Pregel
from langgraph.types import Command

_REQUESTS: list[list[Any]] = []
_GATE: dict[str, asyncio.Event] = {}


class _Model(BaseChatModel):
    """Asks for three edits on "apply", for the user's answer and an edit on
    "ask", for a sub-agent with each of the two on "delegate"; else says "ok"."""

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_Model":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any):
        _REQUESTS.append(list(messages))
        last = messages[-1]
        if isinstance(last, HumanMessage) and "delegate" in str(last.content):
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "subagent_type": "general-purpose",
                            "description": text,
                        },
                        "id": f"call_{text}",
                        "type": "tool_call",
                    }
                    for text in ("ask", "apply")
                ],
            )
        elif isinstance(last, HumanMessage) and "ask" in str(last.content):
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "ask_here",
                        "args": {},
                        "id": "call_ask",
                        "type": "tool_call",
                    },
                    {
                        "name": "slow_edit",
                        "args": {"path": "a.py"},
                        "id": "call_edit",
                        "type": "tool_call",
                    },
                ],
            )
        elif isinstance(last, HumanMessage) and "apply" in str(last.content):
            message = AIMessage(
                content="applying",
                tool_calls=[
                    {
                        "name": "slow_edit",
                        "args": {"path": path},
                        "id": f"call_{i}",
                        "type": "tool_call",
                    }
                    for i, path in enumerate(["a.py", "b.py", "c.py"], start=1)
                ],
            )
        else:
            message = AIMessage(content="ok")
        return ChatResult(generations=[ChatGeneration(message=message)])


async def slow_edit(path: str) -> str:
    """Edit a file; every call but a.py waits on the test's gate."""
    if path != "a.py":
        await _GATE["held"].wait()
    return f"edited {path}"


def ask_here() -> str:
    """Wait for the user's answer inside the call, as a sub-agent's approval does."""
    from langgraph.types import interrupt

    return str(interrupt({"question": "go on?"}))


def _agent(saver: Any, *, served: bool = True) -> Any:
    from EvoScientist.langgraph_dev.main_graph import _EvoFilteredGraph

    agent = create_deep_agent(
        model=_Model(), tools=[slow_edit, ask_here], checkpointer=saver
    )
    if served:
        agent.__class__ = _EvoFilteredGraph
    return agent


def _run_config(thread_id: str, run_id: str = "run-2", **configurable: Any) -> dict:
    """A run's config as langgraph-api builds it."""
    from EvoScientist.sessions import AGENT_NAME

    return {
        "configurable": {
            "thread_id": thread_id,
            "run_id": run_id,
            "graph_id": AGENT_NAME,
            "assistant_id": "assistant-1",
            "user_id": "",
            **configurable,
        },
        "metadata": {"graph_id": AGENT_NAME, "assistant_id": "assistant-1"},
    }


def _message(text: str) -> dict:
    return {"messages": [{"role": "user", "content": text}]}


async def _run(agent: Any, input: Any, config: dict) -> None:
    """One run, as langgraph-api starts it: the served graphs are factories, so
    the run's config is also the ambient one."""
    from langgraph_api.utils.config import ensure_config

    token = var_child_runnable_config.set(ensure_config(config))
    try:
        async for _ in agent.astream(input, config):
            pass
    finally:
        var_child_runnable_config.reset(token)


async def _enter(agent: Any, input: Any, config: dict | None = None) -> list[Any]:
    """Enter a run through the served ``astream`` without running the graph;
    returns the configs the run went on with."""
    seen: list[Any] = []

    async def no_run(self, input, config=None, **kw):
        seen.append(config)
        return
        yield  # pragma: no cover

    with patch.object(Pregel, "astream", no_run):
        async for _ in agent.astream(input, config):
            pass
    return seen


async def _cut_mid_batch(agent: Any, thread_id: str) -> None:
    """Run "apply", then cancel it once a.py has its result and the rest wait."""
    _GATE["held"] = asyncio.Event()
    task = asyncio.create_task(
        _run(agent, _message("apply the edits"), _run_config(thread_id, "run-1"))
    )
    config = {"configurable": {"thread_id": thread_id}}
    finished = False
    try:
        for _ in range(200):
            messages = (await agent.aget_state(config)).values.get("messages") or []
            if any(isinstance(m, ToolMessage) for m in messages):
                finished = True
                break
            await asyncio.sleep(0.05)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert finished, "a.py never finished"
    assert (await agent.aget_state(config)).next


@asynccontextmanager
async def _server_saver(path: Path):
    """The server's checkpointer, wrapped as langgraph-api wraps a custom one:
    the wrapper copies the config's ``graph_id`` into the metadata the
    checkpointer stamps from."""
    from langgraph_api._checkpointer._adapter import (
        CheckpointerCapabilities,
        _CustomCheckpointerAdapter,
    )

    from EvoScientist.sessions import _ApiPruningCheckpointer

    async with _ApiPruningCheckpointer.from_conn_string_with_keep(str(path)) as inner:
        yield _CustomCheckpointerAdapter(
            inner, CheckpointerCapabilities.from_type(type(inner))
        )


@pytest.fixture
async def saver(tmp_path, langgraph_api_env):
    async with _server_saver(tmp_path / "sessions.db") as saver:
        yield saver


@pytest.fixture(autouse=True)
def _clean():
    _REQUESTS.clear()
    yield
    if "held" in _GATE:
        _GATE.pop("held").set()


@pytest.mark.parametrize("at_head", [False, True], ids=["latest", "head-addressed"])
async def test_next_run_keeps_finished_results_and_closes_the_rest(
    saver, tmp_path, workspace, at_head
):
    from EvoScientist.middleware.tool_history_repair import _INTERRUPTED_RESULT
    from EvoScientist.paths import SessionDirs
    from EvoScientist.sessions import AGENT_NAME, RESOLVED_FOLDERS

    # The graph factory sets the folders in the run's own task.
    RESOLVED_FOLDERS.set(SessionDirs(workspace))
    agent = _agent(saver)
    await _cut_mid_batch(agent, "t1")
    # The WebUI's ``useStream`` sends the thread head's checkpoint with every
    # message, and langgraph-api copies it into the run's ``configurable``.
    pinned = {}
    if at_head:
        head = await agent.aget_state({"configurable": {"thread_id": "t1"}})
        pinned = {
            "checkpoint_ns": "",
            "checkpoint_id": head.config["configurable"]["checkpoint_id"],
        }

    await _run(agent, _message("hello"), _run_config("t1", "run-2", **pinned))

    seen = _REQUESTS[-1]
    assert [
        (m.tool_call_id, m.status, m.content)
        for m in seen
        if isinstance(m, ToolMessage)
    ] == [
        ("call_1", "success", "edited a.py"),
        ("call_2", "error", _INTERRUPTED_RESULT),
        ("call_3", "error", _INTERRUPTED_RESULT),
    ]
    assert seen[-1].content == "hello"
    state = await agent.aget_state({"configurable": {"thread_id": "t1"}})
    assert state.next == ()
    assert [m.content for m in state.values["messages"][-2:]] == ["hello", "ok"]

    with closing(sqlite3.connect(tmp_path / "sessions.db")) as db:
        rows = db.execute(
            "SELECT metadata FROM checkpoints WHERE thread_id = 't1'"
        ).fetchall()
    repairs = [
        meta
        for meta in (json.loads(row[0]) for row in rows)
        if meta.get("source") == "update"
    ]
    assert len(repairs) == 3
    for meta in repairs:
        stamped = {k: meta.get(k) for k in ("graph_id", "agent_name", "workspace_dir")}
        assert stamped == {
            "graph_id": AGENT_NAME,
            "agent_name": AGENT_NAME,
            "workspace_dir": workspace.key,
        }, meta
        assert "updated_at" in meta
        assert "run_id" not in meta


@pytest.mark.parametrize(
    ("input", "configurable", "repaired"),
    [
        pytest.param(_message("hello"), {}, True, id="new-input"),
        pytest.param(None, {}, False, id="none-input"),
        pytest.param(Command(resume="x"), {}, False, id="command"),
        pytest.param(
            _message("hello"), {"__pregel_task_id": "t"}, False, id="parent-task"
        ),
        pytest.param(
            _message("hello"), {"__pregel_resuming": True}, False, id="resuming"
        ),
        pytest.param(_message("hello"), {"run_id": "run-1"}, False, id="same-run"),
    ],
)
async def test_entry_repairs_only_new_input_on_the_threads_own_run(
    saver, input, configurable, repaired
):
    agent = _agent(saver)
    await _cut_mid_batch(agent, "t1")
    config = {"configurable": {"thread_id": "t1"}}
    before = await agent.aget_state(config)

    configurable = {"run_id": "run-2", **configurable}
    await _enter(agent, input, _run_config("t1", **configurable))

    after = await agent.aget_state(config)
    assert (after.config != before.config) is repaired
    assert (after.next == ()) is repaired


async def test_run_addressed_to_an_earlier_checkpoint_forks_unrepaired(saver):
    """Editing or regenerating an earlier message forks from its checkpoint."""
    agent = _agent(saver)
    await _cut_mid_batch(agent, "t1")
    config = {"configurable": {"thread_id": "t1"}}
    before = await agent.aget_state(config)
    earlier = [snap async for snap in agent.aget_state_history(config)][1]
    assert earlier.config != before.config

    run_config = _run_config(
        "t1",
        checkpoint_ns="",
        checkpoint_id=earlier.config["configurable"]["checkpoint_id"],
    )

    assert await _enter(agent, _message("hello"), run_config) == [run_config]
    after = await agent.aget_state(config)
    assert after.config == before.config
    assert after.next == before.next


@pytest.mark.parametrize("ambient", [False, True], ids=["given", "ambient"])
async def test_run_addressed_to_the_head_keeps_the_rest_of_its_config(saver, ambient):
    """After the repair the run drops the checkpoint it addressed, nothing else."""
    agent = _agent(saver)
    await _cut_mid_batch(agent, "t1")
    head = await agent.aget_state({"configurable": {"thread_id": "t1"}})
    head_id = head.config["configurable"]["checkpoint_id"]
    config = _run_config("t1", checkpoint_ns="", checkpoint_id=head_id)
    token = var_child_runnable_config.set(config if ambient else None)
    try:
        seen = await _enter(agent, _message("hello"), None if ambient else config)
    finally:
        var_child_runnable_config.reset(token)

    expected = _run_config("t1", checkpoint_ns="")
    assert seen == [{"configurable": expected["configurable"]} if ambient else expected]


async def test_thread_parked_on_purpose_gets_the_same_values(tmp_path, saver):
    """A write outside a run that leaves ``next`` set (the proactive append's
    fallback, the background-process mark) loses nothing to the repair."""

    async def history(agent: Any) -> list[tuple[str, Any]]:
        config = {"configurable": {"thread_id": "t1"}}
        await _run(agent, _message("hi"), _run_config("t1", "run-1"))
        await agent.aupdate_state(
            config, {"messages": [AIMessage(content="pushed")]}, as_node="model"
        )
        assert (await agent.aget_state(config)).next
        await _run(agent, _message("hello"), _run_config("t1", "run-2"))
        state = await agent.aget_state(config)
        return [(m.type, m.content) for m in state.values["messages"]]

    async with _server_saver(tmp_path / "plain.db") as plain_saver:
        expected = await history(_agent(plain_saver, served=False))

    assert await history(_agent(saver)) == expected


async def test_unreadable_thread_is_logged_and_the_run_goes_on(saver, caplog):
    agent = _agent(saver)

    async def unreadable(config):
        raise RuntimeError("database is locked")

    agent.aget_state = unreadable
    config = _run_config("t1")
    with caplog.at_level("WARNING", logger="EvoScientist.langgraph_dev.main_graph"):
        assert await _enter(agent, _message("hello"), config) == [config]

    assert [r.name for r in caplog.records] == ["EvoScientist.langgraph_dev.main_graph"]


@pytest.mark.parametrize("parent_run", [True, False], ids=["nested", "root"])
async def test_astream_reads_a_parent_runs_config(saver, monkeypatch, parent_run):
    """A graph run inside another run's node gets the parent's config only
    through ``ensure_config``; that config marks it nested, so no repair."""
    import EvoScientist.langgraph_dev.main_graph as main_graph

    repairs: list[dict] = []

    async def spy(graph, config, snapshot=None):
        repairs.append(config)
        return True

    agent = _agent(saver)
    await _cut_mid_batch(agent, "t1")
    monkeypatch.setattr(main_graph, "_recover_interrupted_graph_state", spy)
    parent = {"configurable": {"thread_id": "t1", "run_id": "run-2"}}
    if parent_run:
        parent["configurable"]["__pregel_task_id"] = "parent-task"
    token = var_child_runnable_config.set(parent)
    try:
        await _enter(agent, _message("hello"))
    finally:
        var_child_runnable_config.reset(token)

    assert len(repairs) == (0 if parent_run else 1)


async def test_graph_without_a_checkpointer_is_skipped_quietly(caplog):
    agent = _agent(None)
    with caplog.at_level("WARNING"):
        await _enter(agent, _message("hello"), _run_config("t1"))

    assert caplog.text == ""


@pytest.mark.parametrize(
    ("thread_id", "configurable"),
    [("", {}), ("t1", {"checkpoint_ns": "sub"})],
    ids=["no-thread", "namespace"],
)
async def test_config_without_a_root_thread_is_not_read(saver, thread_id, configurable):
    agent = _agent(saver)
    reads: list[dict] = []

    async def read(config):
        reads.append(config)

    agent.aget_state = read
    await _enter(agent, _message("hello"), _run_config(thread_id, **configurable))

    assert reads == []


async def test_a_finished_sub_agent_leaves_the_chat_recorded_as_waiting(saver):
    """langgraph-api writes the thread's status, interrupts and values from what
    its tracker keeps of a run's ``debug`` events. Here one sub-agent finishes
    while the other waits for the user."""
    from langgraph_api.worker_runtime import RunCheckpointTracker

    _GATE["held"] = asyncio.Event()
    tracker = RunCheckpointTracker()
    async with asyncio.timeout(30):
        async for namespace, _, event in _agent(saver).astream(
            _message("delegate"),
            _run_config("t1"),
            stream_mode=["debug"],
            subgraphs=True,
        ):
            if event["type"] == "checkpoint":
                tracker.on_checkpoint(event["payload"])
            elif event["type"] == "task_result":
                tracker.on_task_result(event["payload"])
                if namespace and event["payload"]["interrupts"]:
                    _GATE["held"].set()

    record = tracker.checkpoint
    assert record["next"]
    assert [i["value"] for t in record["tasks"] for i in t["interrupts"]] == [
        {"question": "go on?"}
    ]
    assert record["values"]["messages"][0].content == "delegate"


@pytest.mark.parametrize("ours", [True, False], ids=["our-gateway", "other-client"])
async def test_only_our_gateways_run_streams_what_our_gateway_reads(saver, ours):
    """langgraph-api never asks the graph for tool events. The rest is weight: a
    step's input, which is the whole conversation, and the run's metadata at
    each piece of a message."""
    from EvoScientist.backends import GATEWAY_STREAM_KEY

    _GATE["held"] = asyncio.Event()
    _GATE["held"].set()
    config = _run_config("t1", **({GATEWAY_STREAM_KEY: True} if ours else {}))
    parts = [
        (mode, data)
        async for _, mode, data in _agent(saver).astream(
            _message("apply"),
            config,
            stream_mode=["tasks", "messages"],
            subgraphs=True,
        )
    ]

    tools = {data["event"] for mode, data in parts if mode == "tools"}
    assert tools == ({"tool-started", "tool-finished"} if ours else set())
    inputs = [d["input"] for mode, d in parts if mode == "tasks" and "input" in d]
    assert {step is None for step in inputs} == {ours}
    metadata = [data[1] for mode, data in parts if mode == "messages"]
    assert {fields.keys() == {"lc_source"} for fields in metadata} == {ours}


# -- a run that closes the pause (``CLOSE_PAUSE_KEY``) ---------------------------


async def _paused_beside_a_finished_edit(agent: Any, thread_id: str) -> str:
    """Run "ask": one call waits for the user while the other finishes, as
    when the close runs after the paused step's other tasks. Returns the
    pending interrupt's id."""
    await _run(agent, _message("ask and edit"), _run_config(thread_id, "run-1"))
    state = await agent.aget_state({"configurable": {"thread_id": thread_id}})
    (interrupt_id,) = {i.id for task in state.tasks for i in task.interrupts}
    return interrupt_id


def _close_config(thread_id: str, request: Any, **configurable: Any) -> dict:
    from EvoScientist.backends import CLOSE_PAUSE_KEY

    return _run_config(
        thread_id, "run-close", **{CLOSE_PAUSE_KEY: request}, **configurable
    )


@pytest.mark.parametrize("reason", ["rejected", "unanswered"])
async def test_a_close_run_closes_the_pause_without_a_model_step(saver, reason):
    from tests.fakes.common import close_result

    agent = _agent(saver)
    interrupt_id = await _paused_beside_a_finished_edit(agent, "t1")
    model_calls = len(_REQUESTS)

    await _run(
        agent,
        None,
        _close_config("t1", {"reason": reason, "interrupt_ids": [interrupt_id]}),
    )

    assert len(_REQUESTS) == model_calls
    state = await agent.aget_state({"configurable": {"thread_id": "t1"}})
    assert (state.next, state.tasks, state.interrupts) == ((), (), ())
    results = {
        m.tool_call_id: m
        for m in state.values["messages"]
        if isinstance(m, ToolMessage)
    }
    # The call that finished keeps its result; the paused one is closed.
    assert results["call_edit"].content == "edited a.py"
    assert close_result(results["call_ask"].content)[:2] == ("did not finish", reason)
    # Written outside the close run: LangGraph would take a later run with
    # the same id for a re-entry.
    assert state.metadata.get("run_id") != "run-close"


@pytest.mark.parametrize("moved_on", [False, True], ids=["closes", "moved-on"])
async def test_a_close_run_never_runs_the_graph(saver, moved_on):
    """Not even with nothing left to close: a run with no input resumes."""
    agent = _agent(saver)
    interrupt_id = await _paused_beside_a_finished_edit(agent, "t1")
    ids = ["0" * 32] if moved_on else [interrupt_id]

    seen = await _enter(
        agent, None, _close_config("t1", {"reason": "rejected", "interrupt_ids": ids})
    )

    assert seen == []


@pytest.mark.parametrize("left_at", ["a-new-pause", "a-cut-step"])
async def test_a_close_run_leaves_a_thread_that_moved_on(saver, left_at):
    """Another client answered first: its run paused anew, or was stopped
    mid-step with no pause, whose repair belongs to the next message."""
    agent = _agent(saver)
    if left_at == "a-new-pause":
        await _paused_beside_a_finished_edit(agent, "t1")
    else:
        await _cut_mid_batch(agent, "t1")
    config = {"configurable": {"thread_id": "t1"}}
    before = await agent.aget_state(config)

    await _run(
        agent,
        None,
        _close_config("t1", {"reason": "rejected", "interrupt_ids": ["0" * 32]}),
    )

    after = await agent.aget_state(config)
    assert after.config == before.config


@pytest.mark.parametrize(
    ("input", "request_"),
    [
        pytest.param(None, {"reason": "approved"}, id="approving"),
        pytest.param(None, {"reason": "stopped"}, id="other-reason"),
        pytest.param(None, {"reason": "rejected", "interrupt_ids": "i"}, id="bad-ids"),
        pytest.param(None, "rejected", id="not-a-map"),
        pytest.param(_message("hello"), {"reason": "rejected"}, id="with-input"),
    ],
)
async def test_a_close_run_that_is_not_one_is_refused_and_runs_nothing(
    saver, input, request_
):
    agent = _agent(saver)
    await _paused_beside_a_finished_edit(agent, "t1")
    config = {"configurable": {"thread_id": "t1"}}
    before = await agent.aget_state(config)
    model_calls = len(_REQUESTS)

    with pytest.raises(ValueError, match="evoscientist_close_pause"):
        await _run(agent, input, _close_config("t1", request_))

    assert len(_REQUESTS) == model_calls
    assert (await agent.aget_state(config)).config == before.config


async def test_a_nested_run_ignores_the_close_key_it_inherits(saver):
    """A sub-graph's run carries its parent's ``configurable``."""
    agent = _agent(saver)
    config = _close_config("t1", {"reason": "rejected"}, checkpoint_ns="tools:1")

    assert await _enter(agent, None, config) == [config]


async def test_a_close_that_does_not_verify_fails_the_run(saver, monkeypatch):
    async def not_closed(*_args, **_kwargs):
        return False

    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.main_graph._recover_interrupted_graph_state",
        not_closed,
    )
    agent = _agent(saver)
    await _paused_beside_a_finished_edit(agent, "t1")

    with pytest.raises(RuntimeError, match="Could not close the pause"):
        await _run(agent, None, _close_config("t1", {"reason": "rejected"}))
