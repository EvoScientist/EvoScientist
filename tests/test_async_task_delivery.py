"""Checkpoint and retry behavior of completed async sub-agent notifications."""

from unittest.mock import AsyncMock

import pytest
from langchain.agents import create_agent
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from EvoScientist.cli import async_notifier as notifier
from EvoScientist.gateway import GraphTarget, LocalGraphGateway
from EvoScientist.middleware.expert_async_subagent import EvoAsyncSubAgentMiddleware
from EvoScientist.stream.events import build_agent_stream_input
from tests.fakes.goal import Scripted


@pytest.mark.parametrize("retry", [None, "same_process", "after_restart"])
async def test_task_completion_delivered_once_per_run_after_reopening_checkpoint(
    tmp_path, workspace, monkeypatch, retry
):
    thread_id = "research"
    config = {"configurable": {"thread_id": thread_id}}
    database = str(tmp_path / "agent.sqlite")
    monkeypatch.setattr(notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    # Use a fresh process-local queue and reservations each time the agent opens.
    spec = {"name": "writer", "description": "Write a report", "graph_id": "writer"}

    def open_agent(saver):
        monkeypatch.setattr(notifier, "_notifications_by_thread", {})
        monkeypatch.setattr(notifier, "_reader_enqueued_task_ids", set())
        monkeypatch.setattr(notifier, "_reader_released_task_ids", set())
        monkeypatch.setattr(notifier, "_idle_reader_active_seen", {})
        monkeypatch.setattr(notifier, "_idle_reader_last_poll", {})
        middleware = EvoAsyncSubAgentMiddleware(
            workspace=workspace, async_subagents=[spec]
        )
        return create_agent(
            model=Scripted(), middleware=[middleware], checkpointer=saver
        )

    gateway = LocalGraphGateway()
    monkeypatch.setattr(
        LocalGraphGateway, "get_run_status", AsyncMock(return_value="success")
    )

    async def poll_and_deliver(agent, *, reject=False, idle=False):
        target = GraphTarget(local_graph=agent)
        if idle:
            await notifier.enqueue_completions_from_state_throttled(
                gateway, target, thread_id, min_interval_s=0
            )
        else:
            await notifier.enqueue_completions_from_state(gateway, target, thread_id)

        async def deliver(text, notices, **marks):
            assert len(notices) == 1
            if reject:
                raise RuntimeError("notification turn unavailable")
            run_input = await build_agent_stream_input(text, **marks)
            await agent.ainvoke(run_input, config)

        await notifier.consume_notifications(
            deliver,
            lambda: notifier.read_async_tasks_from_gateway(gateway, target, thread_id),
            current_thread_id=thread_id,
        )

    async def assert_delivered(agent, *run_ids):
        state = (await agent.aget_state(config)).values
        assert state.get("notified_async_runs", {}) == dict.fromkeys(run_ids, "child")
        assert sum(message.type == "human" for message in state["messages"]) == len(
            run_ids
        )

    task = {"run_id": "run-1", "status": "running", "agent_name": "writer"}
    async with AsyncSqliteSaver.from_conn_string(database) as saver:
        agent = open_agent(saver)
        await agent.ainvoke({"messages": [], "async_tasks": {"child": task}}, config)
        if retry:
            with pytest.raises(RuntimeError, match="notification turn unavailable"):
                await poll_and_deliver(agent, reject=True)
            await assert_delivered(agent)
        if retry != "after_restart":
            await poll_and_deliver(agent, idle=True)
            await assert_delivered(agent, "run-1")

    async with AsyncSqliteSaver.from_conn_string(database) as saver:
        agent = open_agent(saver)
        await poll_and_deliver(agent)
        await poll_and_deliver(agent)
        await assert_delivered(agent, "run-1")
        # update_async_task reuses the child's task ID with a new run ID.
        await agent.aupdate_state(
            config, {"async_tasks": {"child": {**task, "run_id": "run-2"}}}
        )
        await poll_and_deliver(agent)
        await assert_delivered(agent, "run-1", "run-2")

    async with AsyncSqliteSaver.from_conn_string(database) as saver:
        agent = open_agent(saver)
        await poll_and_deliver(agent)
        await assert_delivered(agent, "run-1", "run-2")
