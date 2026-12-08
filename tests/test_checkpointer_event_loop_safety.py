"""The local session checkpointer is shared with the CLI's async runtime."""

from __future__ import annotations

import asyncio
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from EvoScientist.cli import async_notifier
from EvoScientist.gateway.local import LocalGraphGateway
from EvoScientist.gateway.types import GraphTarget
from EvoScientist.runtime import AsyncRuntime
from EvoScientist.sessions import PruningCheckpointer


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


def test_rich_cli_checkpointer_supports_cross_loop_reads(tmp_path):
    """Concurrent Rich CLI reads and a runtime-loop turn share one saver."""

    async def reproduce() -> RuntimeError | None:
        runtime = AsyncRuntime(thread_name="test-checkpointer-runtime")
        runtime_failure: RuntimeError | None = None
        try:
            async with PruningCheckpointer.from_conn_string_with_keep(
                str(tmp_path / "sessions.db")
            ) as saver:
                await saver.setup()
                graph = _build_graph(saver)
                gateway = LocalGraphGateway()
                target = GraphTarget(local_graph=graph)
                config = {"configurable": {"thread_id": "cross-loop"}}

                # Contend the saver from the CLI loop before a turn uses it
                # from AsyncRuntime, matching the idle readers in Rich CLI.
                await asyncio.gather(
                    async_notifier.enqueue_completions_from_state(
                        gateway, target, "cross-loop"
                    ),
                    async_notifier.enqueue_bg_process_completions_from_state(
                        gateway, target, "cross-loop"
                    ),
                )

                try:
                    await asyncio.to_thread(
                        runtime.run_sync,
                        lambda: graph.ainvoke({"items": []}, config),
                    )
                except RuntimeError as exc:
                    runtime_failure = exc
        finally:
            runtime.close()
        return runtime_failure

    runtime_failure = asyncio.run(reproduce())

    assert runtime_failure is None, (
        f"cross-loop checkpointer access raised {runtime_failure!r}"
    )
