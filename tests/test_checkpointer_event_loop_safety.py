"""Regression coverage for checkpointer ownership across event loops."""

from __future__ import annotations

import asyncio
import operator
import threading
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from EvoScientist import sessions as session_store
from EvoScientist.cli import async_notifier, interactive
from EvoScientist.gateway.local import LocalGraphGateway
from EvoScientist.gateway.types import GraphTarget
from EvoScientist.runtime import AsyncRuntime
from EvoScientist.sessions import PruningCheckpointer

_TIMEOUT = 10


class _State(TypedDict, total=False):
    items: Annotated[list[str], operator.add]
    async_tasks: dict[str, dict[str, Any]]
    bg_processes: dict[str, dict[str, Any]]
    marker: str


def _initial_state() -> _State:
    return {
        "items": [],
        "async_tasks": {},
        "bg_processes": {},
        "marker": "before",
    }


def _build_graph(
    saver: PruningCheckpointer,
    *,
    branches_waiting: threading.Event | None = None,
    release_branches: threading.Event | None = None,
) -> Any:
    waiting_count = 0
    waiting_lock = threading.Lock()

    async def checkpoint_step(_state: _State) -> dict[str, list[str]]:
        return {"items": ["subgraph"]}

    async def wait_step(_state: _State) -> dict[str, list[str]]:
        nonlocal waiting_count
        if branches_waiting is not None and release_branches is not None:
            with waiting_lock:
                waiting_count += 1
                if waiting_count == 4:
                    branches_waiting.set()
            await asyncio.to_thread(release_branches.wait)
        return {"items": []}

    subgraph_builder = StateGraph(_State)
    subgraph_builder.add_node("checkpoint", checkpoint_step)
    subgraph_builder.add_node("wait", wait_step)
    subgraph_builder.add_edge(START, "checkpoint")
    subgraph_builder.add_edge("checkpoint", "wait")
    subgraph_builder.add_edge("wait", END)
    subgraph = subgraph_builder.compile()

    graph_builder = StateGraph(_State)

    def branch_node(item: str):
        async def run(_state: _State, config: RunnableConfig) -> dict[str, list[str]]:
            await subgraph.ainvoke({"items": []}, config)
            return {"items": [item]}

        return run

    for item in ("a", "b", "c", "d"):
        graph_builder.add_node(item, branch_node(item))
        graph_builder.add_edge(START, item)
        graph_builder.add_edge(item, END)

    return graph_builder.compile(checkpointer=saver)


def _point_checkpointer_at(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "sessions.db"
    monkeypatch.setattr(session_store, "get_db_path", lambda: db_path)


@pytest.mark.asyncio
async def test_runtime_turn_and_main_loop_gateway_access_share_checkpointer(
    tmp_path, monkeypatch
):
    _point_checkpointer_at(tmp_path, monkeypatch)
    runtime = AsyncRuntime(thread_name="test-checkpointer-runtime")
    branches_waiting = threading.Event()
    release_branches = threading.Event()
    turn: asyncio.Task | None = None

    try:
        async with interactive._checkpointer_on_runtime(runtime) as saver:
            assert isinstance(saver, PruningCheckpointer)
            graph = _build_graph(
                saver,
                branches_waiting=branches_waiting,
                release_branches=release_branches,
            )
            gateway = LocalGraphGateway(async_runtime=runtime)
            target = GraphTarget(local_graph=graph)
            thread_id = "parallel-checkpointer-turn"
            config = {"configurable": {"thread_id": thread_id}}
            turn = asyncio.create_task(
                runtime.run_async(lambda: graph.ainvoke(_initial_state(), config))
            )

            assert await asyncio.wait_for(
                asyncio.to_thread(branches_waiting.wait, _TIMEOUT), _TIMEOUT
            )

            try:
                completion_counts, values, snapshot = await asyncio.wait_for(
                    asyncio.gather(
                        asyncio.gather(
                            async_notifier.enqueue_completions_from_state(
                                gateway, target, thread_id
                            ),
                            async_notifier.enqueue_bg_process_completions_from_state(
                                gateway, target, thread_id
                            ),
                        ),
                        gateway.get_state_values(target, thread_id),
                        gateway.get_state_snapshot(target, thread_id),
                    ),
                    _TIMEOUT,
                )
                assert completion_counts == [0, 0]
                assert values["async_tasks"] == {}
                assert values["bg_processes"] == {}
                assert snapshot.values["async_tasks"] == {}
                assert snapshot.values["bg_processes"] == {}

                await asyncio.wait_for(
                    gateway.update_state_values(
                        target, thread_id, {"marker": "updated"}
                    ),
                    _TIMEOUT,
                )
                updated_during_turn = await asyncio.wait_for(
                    gateway.get_state_values(target, thread_id), _TIMEOUT
                )
                assert updated_during_turn["marker"] == "updated"

                release_branches.set()
                await asyncio.wait_for(turn, _TIMEOUT)
                completed = await asyncio.wait_for(
                    gateway.get_state_values(target, thread_id), _TIMEOUT
                )
                assert {"a", "b", "c", "d"}.issubset(completed["items"])
            finally:
                release_branches.set()
                if turn is not None and not turn.done():
                    try:
                        await asyncio.wait_for(
                            asyncio.gather(turn, return_exceptions=True), _TIMEOUT
                        )
                    except TimeoutError:
                        turn.cancel()
    finally:
        release_branches.set()
        runtime.close(timeout=_TIMEOUT)


@pytest.mark.asyncio
async def test_gateway_state_methods_run_inline_on_runtime_loop(tmp_path, monkeypatch):
    _point_checkpointer_at(tmp_path, monkeypatch)
    runtime = AsyncRuntime(thread_name="test-checkpointer-runtime")

    try:
        async with interactive._checkpointer_on_runtime(runtime) as saver:
            assert isinstance(saver, PruningCheckpointer)
            graph = _build_graph(saver)
            gateway = LocalGraphGateway(async_runtime=runtime)
            target = GraphTarget(local_graph=graph)
            thread_id = "runtime-loop-gateway-calls"
            config = {"configurable": {"thread_id": thread_id}}

            async def exercise_gateway():
                await graph.ainvoke(_initial_state(), config)
                values = await gateway.get_state_values(target, thread_id)
                snapshot = await gateway.get_state_snapshot(target, thread_id)
                await gateway.update_state_values(
                    target,
                    thread_id,
                    {"marker": "runtime-updated"},
                    as_node="a",
                )
                updated = await gateway.get_state_values(target, thread_id)
                return values, snapshot, updated

            values, snapshot, updated = await asyncio.wait_for(
                runtime.run_async(exercise_gateway), _TIMEOUT
            )

            assert values["items"]
            assert snapshot.values == values
            assert updated["marker"] == "runtime-updated"
    finally:
        runtime.close(timeout=_TIMEOUT)


@pytest.mark.asyncio
async def test_checkpointer_context_enters_and_exits_on_runtime_loop(monkeypatch):
    runtime = AsyncRuntime(thread_name="test-checkpointer-runtime")
    calls: list[tuple[str, asyncio.AbstractEventLoop, type[BaseException] | None]] = []

    class _Manager:
        async def __aenter__(self):
            calls.append(("enter", asyncio.get_running_loop(), None))
            return self

        async def __aexit__(self, exc_type, _exc, _tb):
            calls.append(("exit", asyncio.get_running_loop(), exc_type))
            return False

    manager = _Manager()
    monkeypatch.setattr(interactive, "get_checkpointer", lambda: manager)

    async def exercise_contexts():
        async with interactive._checkpointer_on_runtime(runtime) as checkpointer:
            assert checkpointer is manager

        with pytest.raises(ValueError, match="context failure"):
            async with interactive._checkpointer_on_runtime(runtime):
                raise ValueError("context failure")

    async def get_runtime_loop() -> asyncio.AbstractEventLoop:
        return asyncio.get_running_loop()

    try:
        await asyncio.wait_for(exercise_contexts(), _TIMEOUT)
        runtime_loop = await asyncio.wait_for(
            runtime.run_async(get_runtime_loop), _TIMEOUT
        )
        assert [name for name, _, _ in calls] == ["enter", "exit", "enter", "exit"]
        assert all(loop is runtime_loop for _, loop, _ in calls)
        assert calls[1][2] is None
        assert calls[3][2] is ValueError
    finally:
        runtime.close(timeout=_TIMEOUT)
