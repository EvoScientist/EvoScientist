"""The local session checkpointer is shared with the CLI's async runtime."""

from __future__ import annotations

import asyncio
import operator
import threading
from typing import Annotated, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

from EvoScientist.cli import async_notifier
from EvoScientist.gateway.local import LocalGraphGateway
from EvoScientist.gateway.types import GraphTarget
from EvoScientist.runtime import AsyncRuntime
from EvoScientist.sessions import PruningCheckpointer, _CrossLoopAsyncLock

_TIMEOUT = 10


class _State(TypedDict):
    items: Annotated[list[str], operator.add]


async def _step(_state: _State) -> dict[str, list[str]]:
    return {"items": ["x"]}


def _build_graph(saver: PruningCheckpointer):
    subgraph = StateGraph(_State)
    subgraph.add_node("step", _step)
    subgraph.add_edge(START, "step")
    subgraph.add_edge("step", END)
    compiled_subgraph = subgraph.compile()

    graph = StateGraph(_State)
    for name in "abcd":

        async def node(_state: _State, config) -> dict[str, list[str]]:
            await compiled_subgraph.ainvoke({"items": []}, config)
            return {"items": ["y"]}

        graph.add_node(name, node)
        graph.add_edge(START, name)
        graph.add_edge(name, END)
    return graph.compile(checkpointer=saver)


def _run_with_runtime_lock_holder(lock, exercise):
    runtime = AsyncRuntime(thread_name="test-checkpointer-runtime")
    holder_started = threading.Event()
    release_holder = threading.Event()
    holder_released = threading.Event()

    async def hold_on_runtime_loop():
        await lock.acquire()
        holder_started.set()
        try:
            await asyncio.to_thread(release_holder.wait)
        finally:
            lock.release()
            holder_released.set()

    holder = runtime.submit(hold_on_runtime_loop)

    async def main():
        try:
            await exercise(holder_started, release_holder, holder_released, holder)
        finally:
            release_holder.set()

    try:
        asyncio.run(main())
    finally:
        release_holder.set()
        runtime.close()


def test_cross_loop_lock_hands_off_to_waiter_on_other_loop():
    """A runtime-loop release wakes a contending waiter on the main loop."""
    lock = _CrossLoopAsyncLock()

    async def exercise(holder_started, release_holder, _holder_released, holder):
        waiter_started = asyncio.Event()
        waiter_acquired = asyncio.Event()

        async def wait_on_main_loop():
            waiter_started.set()
            await lock.acquire()
            try:
                waiter_acquired.set()
            finally:
                lock.release()

        assert await asyncio.to_thread(holder_started.wait, _TIMEOUT)
        waiter = asyncio.create_task(wait_on_main_loop())
        await asyncio.wait_for(waiter_started.wait(), _TIMEOUT)
        release_holder.set()

        await asyncio.wait_for(asyncio.to_thread(holder.result, _TIMEOUT), _TIMEOUT)
        await asyncio.wait_for(waiter_acquired.wait(), _TIMEOUT)
        await asyncio.wait_for(waiter, _TIMEOUT)

    _run_with_runtime_lock_holder(lock, exercise)


def test_cancelled_cross_loop_grantee_wakes_next_waiter():
    """Cancelling a just-granted waiter passes the lock to the next one."""
    lock = _CrossLoopAsyncLock()

    async def exercise(holder_started, release_holder, holder_released, holder):
        first_started = asyncio.Event()
        second_started = asyncio.Event()
        second_acquired = asyncio.Event()

        async def wait_for_lock(started, acquired=None):
            started.set()
            await lock.acquire()
            try:
                if acquired is not None:
                    acquired.set()
            finally:
                lock.release()

        assert await asyncio.to_thread(holder_started.wait, _TIMEOUT)
        first = asyncio.create_task(wait_for_lock(first_started))
        second = asyncio.create_task(wait_for_lock(second_started, second_acquired))
        await asyncio.wait_for(
            asyncio.gather(first_started.wait(), second_started.wait()), _TIMEOUT
        )

        # Keep the main loop from running the granted task until it has
        # been cancelled. The runtime thread releases while this wait
        # blocks, exercising the cross-loop hand-off race deterministically.
        release_holder.set()
        assert holder_released.wait(_TIMEOUT)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        await asyncio.wait_for(second_acquired.wait(), _TIMEOUT)
        await asyncio.wait_for(second, _TIMEOUT)
        await asyncio.wait_for(asyncio.to_thread(holder.result, _TIMEOUT), _TIMEOUT)
        assert await asyncio.wait_for(lock.acquire(), _TIMEOUT)
        lock.release()

    _run_with_runtime_lock_holder(lock, exercise)


def test_rich_cli_checkpointer_supports_cross_loop_reads(tmp_path):
    """Concurrent Rich CLI reads and a runtime-loop turn share one saver."""
    runtime = AsyncRuntime(thread_name="test-checkpointer-runtime")

    async def main():
        async with PruningCheckpointer.from_conn_string_with_keep(
            str(tmp_path / "sessions.db")
        ) as saver:
            await saver.setup()
            graph = _build_graph(saver)
            gateway = LocalGraphGateway()
            target = GraphTarget(local_graph=graph)
            results = await asyncio.gather(
                async_notifier.enqueue_completions_from_state(
                    gateway, target, "cross-loop"
                ),
                async_notifier.enqueue_bg_process_completions_from_state(
                    gateway, target, "cross-loop"
                ),
            )
            assert results == [0, 0]
            config = {"configurable": {"thread_id": "cross-loop"}}
            await asyncio.to_thread(
                runtime.run_sync,
                lambda: graph.ainvoke({"items": []}, config),
            )

    try:
        asyncio.run(main())
    finally:
        runtime.close()
