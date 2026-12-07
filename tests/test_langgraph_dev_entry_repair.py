"""Repair at the served graph's run entry (``_EvoFilteredGraph.astream``).

A run stopped from the WebUI or cut by the server gateway leaves the thread
parked mid-batch; new input would make LangGraph drop the finished calls'
results. These tests drive a real deep agent, switched to the served class,
on the server's SQLite checkpointer with a config shaped like langgraph-api's.
"""

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Any

import pytest
from deepagents import create_deep_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.types import Command

pytestmark = pytest.mark.filterwarnings(
    "ignore:The v3 streaming protocol on Pregel is experimental"
)

_REQUESTS: list[list[Any]] = []
_GATE: dict[str, asyncio.Event] = {}


class _Model(BaseChatModel):
    """Asks for three edits on "apply", answers "ok" otherwise."""

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_Model":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any):
        _REQUESTS.append(list(messages))
        last = messages[-1]
        if isinstance(last, HumanMessage) and "apply" in str(last.content):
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


def _agent(saver: Any, *, served: bool = True) -> Any:
    from EvoScientist.langgraph_dev.main_graph import _EvoFilteredGraph

    agent = create_deep_agent(model=_Model(), tools=[slow_edit], checkpointer=saver)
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
    """One run through the v3 event stream, as langgraph-api starts it: the
    served graphs are factories, so the run's config is also the ambient one."""
    from langgraph_api.utils.config import ensure_config

    token = var_child_runnable_config.set(ensure_config(config))
    try:
        stream = await agent.astream_events(input, config, version="v3")
        async with stream:
            async for _ in stream:
                pass
    finally:
        var_child_runnable_config.reset(token)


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
    ("input", "configurable"),
    [
        pytest.param(None, {}, id="none-input"),
        pytest.param(Command(resume="x"), {}, id="command"),
        pytest.param(_message("hello"), {"checkpoint_ns": "sub"}, id="namespace"),
        pytest.param(_message("hello"), {"__pregel_task_id": "t"}, id="parent-task"),
        pytest.param(_message("hello"), {"__pregel_resuming": True}, id="resuming"),
        pytest.param(_message("hello"), {"run_id": "run-1"}, id="same-run"),
    ],
)
async def test_no_repair_where_the_run_keeps_or_does_not_own_the_tasks(
    saver, input, configurable
):
    from EvoScientist.langgraph_dev.main_graph import _repair_before_run

    agent = _agent(saver)
    await _cut_mid_batch(agent, "t1")
    config = {"configurable": {"thread_id": "t1"}}
    before = await agent.aget_state(config)

    configurable = {"run_id": "run-2", **configurable}
    await _repair_before_run(agent, input, _run_config("t1", **configurable))

    after = await agent.aget_state(config)
    assert after.config == before.config
    assert after.next == before.next


async def test_run_addressed_to_an_earlier_checkpoint_forks_unrepaired(saver):
    """Editing or regenerating an earlier message forks from its checkpoint."""
    from EvoScientist.langgraph_dev.main_graph import _repair_before_run

    agent = _agent(saver)
    await _cut_mid_batch(agent, "t1")
    config = {"configurable": {"thread_id": "t1"}}
    before = await agent.aget_state(config)
    earlier = [snap async for snap in agent.aget_state_history(config)][1]
    assert earlier.config != before.config

    repaired = await _repair_before_run(
        agent,
        _message("hello"),
        _run_config(
            "t1",
            checkpoint_ns="",
            checkpoint_id=earlier.config["configurable"]["checkpoint_id"],
        ),
    )

    assert repaired is False
    after = await agent.aget_state(config)
    assert after.config == before.config
    assert after.next == before.next


@pytest.mark.parametrize("ambient", [False, True], ids=["given", "ambient"])
async def test_run_addressed_to_the_head_keeps_the_rest_of_its_config(
    saver, monkeypatch, ambient
):
    """After the repair the run drops the checkpoint it addressed, nothing else."""
    from langgraph.pregel import Pregel

    seen: list[Any] = []

    async def no_run(self, input, config=None, **kw):
        seen.append(config)
        return
        yield  # pragma: no cover

    agent = _agent(saver)
    await _cut_mid_batch(agent, "t1")
    head = await agent.aget_state({"configurable": {"thread_id": "t1"}})
    head_id = head.config["configurable"]["checkpoint_id"]
    config = _run_config("t1", checkpoint_ns="", checkpoint_id=head_id)
    monkeypatch.setattr(Pregel, "astream", no_run)
    token = var_child_runnable_config.set(config if ambient else None)
    try:
        async for _ in agent.astream(_message("hello"), None if ambient else config):
            pass
    finally:
        var_child_runnable_config.reset(token)

    expected = _run_config("t1", checkpoint_ns="")
    assert seen == [{"configurable": expected["configurable"]} if ambient else expected]


async def test_fresh_run_repairs_the_parked_thread(saver):
    """The control for the skips above: a new run's input repairs it."""
    from EvoScientist.langgraph_dev.main_graph import _repair_before_run

    agent = _agent(saver)
    await _cut_mid_batch(agent, "t1")

    await _repair_before_run(agent, _message("hello"), _run_config("t1", "run-2"))

    assert (await agent.aget_state({"configurable": {"thread_id": "t1"}})).next == ()


async def test_completed_turn_is_left_alone(saver):
    from EvoScientist.langgraph_dev.main_graph import _repair_before_run

    agent = _agent(saver)
    await _run(agent, _message("hi"), _run_config("t1", "run-1"))
    config = {"configurable": {"thread_id": "t1"}}
    before = await agent.aget_state(config)

    await _repair_before_run(agent, _message("hello"), _run_config("t1", "run-2"))

    assert (await agent.aget_state(config)).config == before.config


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
    from EvoScientist.langgraph_dev.main_graph import _repair_before_run

    agent = _agent(saver)

    async def unreadable(config):
        raise RuntimeError("database is locked")

    agent.aget_state = unreadable
    with caplog.at_level("WARNING", logger="EvoScientist.langgraph_dev.main_graph"):
        await _repair_before_run(agent, _message("hello"), _run_config("t1"))

    assert "database is locked" in caplog.text


@pytest.mark.parametrize("parent_run", [True, False], ids=["nested", "root"])
async def test_astream_reads_a_parent_runs_config(saver, monkeypatch, parent_run):
    """A graph run inside another run's node gets the parent's config only
    through ``ensure_config``; that config marks it nested, so no repair."""
    from langchain_core.runnables.config import var_child_runnable_config
    from langgraph.pregel import Pregel

    import EvoScientist.langgraph_dev.main_graph as main_graph

    repairs: list[dict] = []

    async def spy(graph, config, snapshot=None):
        repairs.append(config)
        return True

    async def no_run(self, input, config=None, **kw):
        return
        yield  # pragma: no cover

    agent = _agent(saver)
    await _cut_mid_batch(agent, "t1")
    monkeypatch.setattr(main_graph, "_recover_interrupted_graph_state", spy)
    monkeypatch.setattr(Pregel, "astream", no_run)
    parent = {"configurable": {"thread_id": "t1", "run_id": "run-2"}}
    if parent_run:
        parent["configurable"]["__pregel_task_id"] = "parent-task"
    token = var_child_runnable_config.set(parent)
    try:
        async for _ in agent.astream(_message("hello")):
            pass
    finally:
        var_child_runnable_config.reset(token)

    assert len(repairs) == (0 if parent_run else 1)


async def test_graph_without_a_checkpointer_is_skipped_quietly(caplog):
    from EvoScientist.langgraph_dev.main_graph import _repair_before_run

    agent = _agent(None)
    with caplog.at_level("WARNING"):
        await _repair_before_run(agent, _message("hello"), _run_config("t1"))

    assert caplog.text == ""


@pytest.mark.parametrize(
    ("thread_id", "configurable"),
    [("", {}), ("t1", {"checkpoint_ns": "sub"})],
    ids=["no-thread", "namespace"],
)
async def test_config_without_a_root_thread_is_not_read(saver, thread_id, configurable):
    from EvoScientist.langgraph_dev.main_graph import _repair_before_run

    agent = _agent(saver)
    reads: list[dict] = []

    async def read(config):
        reads.append(config)

    agent.aget_state = read
    await _repair_before_run(
        agent, _message("hello"), _run_config(thread_id, **configurable)
    )

    assert reads == []
