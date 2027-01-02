"""Tests for the graph/thread gateway abstraction."""

from __future__ import annotations

import asyncio
import functools
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import httpx
import pytest
import typer
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from langgraph_sdk.errors import NotFoundError
from rich.console import Console

from EvoScientist.gateway import (
    GraphTarget,
    LangGraphServerGateway,
    LangGraphServerThreadStore,
    LocalGraphGateway,
    RunRequest,
    RuntimeGateways,
    create_runtime_gateways,
)
from EvoScientist.gateway.server import _THREAD_SEARCH_LIMIT
from EvoScientist.gateway.types import DEFAULT_GRAPH_ID
from EvoScientist.paths import SessionDirs, Workspace
from EvoScientist.stream import display as display_mod
from tests.fakes.common import (
    TEST_WORKSPACE,
    THREAD_ID,
    FakeGraphGateway,
    FakeLangGraphClient,
    FakeLangGraphThreadsClient,
    FakeThreadStore,
    fake_server,
    not_found,
    paused_thread_state,
    server_turn,
)
from tests.fakes.stream import (
    FakeSubagent,
    approval_prompt,
    message_delta,
    message_finish,
    stream_part,
)


async def test_local_gateway_streams_from_injected_streamer():
    seen: dict[str, Any] = {}

    async def _streamer(agent, message, thread_id, **kwargs):
        seen.update(
            {
                "agent": agent,
                "message": message,
                "thread_id": thread_id,
                "metadata": kwargs.get("metadata"),
                "media": kwargs.get("media"),
                "bg_processes": kwargs.get("bg_processes"),
                "notified_async_runs": kwargs.get("notified_async_runs"),
            }
        )
        yield {"type": "text", "content": "hi"}
        yield {"type": "done", "response": "hi"}

    agent = MagicMock()
    gateway = LocalGraphGateway()

    async def _collect():
        request = RunRequest(
            message="hello",
            thread_id="t1",
            metadata={"workspace_dir": "/tmp/ws"},
            media=["plot.png"],
            bg_processes={"p1": {"status": "success"}},
            notified_async_runs={"run-1": "task-1"},
            target=GraphTarget(local_graph=agent, workspace_dir="/tmp/ws"),
        )
        return [event async for event in gateway.stream_events(request)]

    with patch("EvoScientist.stream.events.stream_agent_events", new=_streamer):
        events = await _collect()

    assert events == [
        {"type": "text", "content": "hi"},
        {"type": "done", "response": "hi"},
    ]
    assert seen == {
        "agent": agent,
        "message": "hello",
        "thread_id": "t1",
        "metadata": {"workspace_dir": "/tmp/ws"},
        "media": ["plot.png"],
        "bg_processes": {"p1": {"status": "success"}},
        "notified_async_runs": {"run-1": "task-1"},
    }


async def test_local_graph_gateway_delegates_thread_operations():
    thread_store = FakeThreadStore(
        generated_thread_id="new12345",
        threads=[{"thread_id": "abc12345"}],
        resolved_thread_id="abc12345",
        metadata={"workspace_dir": "/tmp/ws"},
        messages=["message"],
        exists=True,
        deleted=True,
    )

    async def _run():
        gateway = LocalGraphGateway(thread_store=thread_store)
        resolution = await gateway.resolve_thread("abc")
        return {
            "created": await gateway.create_thread(),
            "threads": await gateway.list_threads(
                limit=3,
                include_message_count=True,
            ),
            "resolution": resolution,
            "metadata": await gateway.get_thread_metadata("abc12345"),
            "messages": await gateway.get_thread_messages("abc12345"),
            "exists": await gateway.thread_exists("abc12345"),
            "deleted": await gateway.delete_thread("abc12345"),
        }

    result = await _run()

    assert result["created"] == "new12345"
    assert result["threads"] == [{"thread_id": "abc12345"}]
    assert result["resolution"].thread_id == "abc12345"
    assert result["resolution"].matches == ()
    assert result["resolution"].found
    assert not result["resolution"].ambiguous
    assert result["metadata"] == {"workspace_dir": "/tmp/ws"}
    assert result["messages"] == ["message"]
    assert result["exists"] is True
    assert result["deleted"] is True
    assert thread_store.calls == [
        ("resolve_thread_id_prefix", "abc"),
        ("generate_thread_id", None),
        (
            "list_threads",
            {
                "limit": 3,
                "include_message_count": True,
                "include_preview": False,
            },
        ),
        ("get_thread_metadata", "abc12345"),
        ("get_thread_messages", "abc12345"),
        ("thread_exists", "abc12345"),
        ("delete_thread", "abc12345"),
    ]


async def test_local_graph_gateway_reads_state_values():
    agent = MagicMock()
    agent.aget_state = AsyncMock(
        return_value=SimpleNamespace(values={"async_tasks": {"task-1": {}}})
    )
    gateway = LocalGraphGateway()

    values = await gateway.get_state_values(GraphTarget(local_graph=agent), "abc12345")

    assert values == {"async_tasks": {"task-1": {}}}
    agent.aget_state.assert_awaited_once_with(
        {"configurable": {"thread_id": "abc12345"}}
    )


async def test_local_graph_gateway_reads_state_snapshot():
    agent = MagicMock()
    snapshot = SimpleNamespace(
        next=("tools",),
        tasks=(),
        interrupts=(object(),),
        values={"async_tasks": {"task-1": {}}},
    )
    agent.aget_state = AsyncMock(return_value=snapshot)
    gateway = LocalGraphGateway()

    got = await gateway.get_state_snapshot(GraphTarget(local_graph=agent), "abc12345")

    assert got is snapshot
    agent.aget_state.assert_awaited_once_with(
        {"configurable": {"thread_id": "abc12345"}}
    )


# ---------------------------------------------------------------------------
# get_run_status seam (Slice 2.4a) — both backends read the live run status
# the state-based client reader uses to detect async-task completion.
# ---------------------------------------------------------------------------


async def test_server_gateway_get_run_status_reads_run_status():
    client = MagicMock()
    client.runs.get = AsyncMock(return_value={"status": "success"})
    thread_store = MagicMock()
    thread_store.client = client
    gateway = LangGraphServerGateway(thread_store=thread_store)

    status = await gateway.get_run_status(GraphTarget(), "task-thread", "run-1")

    assert status == "success"
    client.runs.get.assert_awaited_once_with("task-thread", "run-1")


async def test_local_gateway_get_run_status_reads_dev_server_run(monkeypatch):
    # Async tasks run on the dev server even under the local backend, so
    # get_run_status reads through a dev-server SDK client.
    client = MagicMock()
    client.runs.get = AsyncMock(return_value={"status": "error"})
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.sdk.configured_langgraph_dev_url",
        lambda: "http://dev",
    )
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.sdk.cached_langgraph_async_client",
        lambda url: client,
    )
    gateway = LocalGraphGateway()

    status = await gateway.get_run_status(GraphTarget(), "task-thread", "run-1")

    assert status == "error"
    client.runs.get.assert_awaited_once_with("task-thread", "run-1")


# get_process_status seam (Slice 2.6) — the bg-process reader polls background
# process status through the gateway (custom http route server-side, in-process
# registry locally).
# ---------------------------------------------------------------------------


async def test_server_gateway_get_process_status_reads_http_route():
    client = MagicMock()
    client.http.get = AsyncMock(return_value={"status": "success"})
    thread_store = MagicMock()
    thread_store.client = client
    gateway = LangGraphServerGateway(thread_store=thread_store)

    status = await gateway.get_process_status(GraphTarget(), "cli-thread", "proc-1")

    assert status == "success"
    client.http.get.assert_awaited_once_with(
        "/api/bg_process_status", params={"process_id": "proc-1"}
    )


def _query_dev_server(monkeypatch, client=None, *, enabled=True, url="http://dev"):
    needs = MagicMock(return_value=enabled)
    scoped = MagicMock()
    scoped.return_value.__aenter__.return_value = client
    monkeypatch.setattr("EvoScientist.background.poll_status", lambda _: "unknown")
    monkeypatch.setattr(
        "EvoScientist.EvoScientist._ensure_config", lambda: SimpleNamespace()
    )
    monkeypatch.setattr("EvoScientist.gateway.local.needs_langgraph_dev", needs)
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.sdk.configured_langgraph_dev_url", lambda: url
    )
    if client is not None:
        monkeypatch.setattr(
            "EvoScientist.langgraph_dev.sdk.langgraph_async_client_scoped", scoped
        )
    return needs, scoped


async def test_local_process_status_falls_back_to_dev_server(monkeypatch):
    client = MagicMock()
    client.http.get = AsyncMock(return_value={"status": "running"})
    needs, scoped = _query_dev_server(monkeypatch, client)
    assert (
        await LocalGraphGateway().get_process_status(
            GraphTarget(), "thread", "remote-process"
        )
        == "running"
    )
    assert needs.call_args.kwargs == {"backend": "local"}
    scoped.assert_called_once_with("http://dev")
    client.http.get.assert_awaited_once_with(
        "/api/bg_process_status", params={"process_id": "remote-process"}
    )


async def test_local_process_status_no_dev_server_returns_unknown(monkeypatch):
    _needs, scoped = _query_dev_server(monkeypatch, MagicMock(), enabled=False)
    assert (
        await LocalGraphGateway().get_process_status(GraphTarget(), "thread", "process")
        == "unknown"
    )
    scoped.assert_not_called()


async def test_local_process_status_connect_error_returns_unknown(monkeypatch):
    client = MagicMock()
    client.http.get = AsyncMock(side_effect=httpx.ConnectError("offline"))
    _query_dev_server(monkeypatch, client)
    assert (
        await LocalGraphGateway().get_process_status(GraphTarget(), "thread", "process")
        == "unknown"
    )


@pytest.mark.timeout(3)
async def test_local_process_status_refused_connect_returns_unknown_at_once(
    monkeypatch, unused_tcp_port
):
    _query_dev_server(monkeypatch, url=f"http://127.0.0.1:{unused_tcp_port}")
    assert (
        await LocalGraphGateway().get_process_status(GraphTarget(), "thread", "process")
        == "unknown"
    )


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadTimeout("timed out"),
        httpx.HTTPStatusError(
            "server error",
            request=httpx.Request("GET", "http://dev"),
            response=httpx.Response(503),
        ),
    ],
)
async def test_local_process_status_other_errors_propagate(monkeypatch, error):
    client = MagicMock()
    client.http.get = AsyncMock(side_effect=error)
    _query_dev_server(monkeypatch, client)
    with pytest.raises(type(error)):
        await LocalGraphGateway().get_process_status(GraphTarget(), "thread", "process")


async def test_known_local_process_never_queries_server(monkeypatch):
    needs, scoped = _query_dev_server(monkeypatch, MagicMock())
    monkeypatch.setattr("EvoScientist.background.poll_status", lambda _: "interrupted")
    assert (
        await LocalGraphGateway().get_process_status(GraphTarget(), "thread", "process")
        == "interrupted"
    )
    needs.assert_not_called()
    scoped.assert_not_called()


async def test_local_graph_gateway_updates_state_values():
    agent = MagicMock()
    agent.aupdate_state = AsyncMock()
    gateway = LocalGraphGateway()

    await gateway.update_state_values(
        GraphTarget(local_graph=agent),
        "abc12345",
        {"_summarization_event": {"cutoff_index": 2}},
    )

    agent.aupdate_state.assert_awaited_once_with(
        {"configurable": {"thread_id": "abc12345"}},
        {"_summarization_event": {"cutoff_index": 2}},
        as_node="model",
    )


async def test_local_stream_events_delegates_aclose_to_inner():
    cleanup_ran = False

    async def _streamer(_agent, _message, _thread_id, **_kwargs):
        nonlocal cleanup_ran
        try:
            while True:
                yield {"type": "event"}
        finally:
            cleanup_ran = True

    async def _run():
        gateway = LocalGraphGateway()
        stream = gateway.stream_events(
            RunRequest(
                message="hi",
                thread_id="t1",
                target=GraphTarget(local_graph=object()),
            )
        )
        await stream.__anext__()
        await stream.aclose()
        assert cleanup_ran is True

    with patch("EvoScientist.stream.events.stream_agent_events", new=_streamer):
        await _run()


def test_run_streaming_can_consume_injected_gateway():
    agent = MagicMock()
    gateway = FakeGraphGateway(
        events=[
            {"type": "text", "content": "gateway-ok"},
            {"type": "done", "response": "gateway-ok"},
        ]
    )

    with patch("EvoScientist.stream.display.Live"):
        result = display_mod._run_streaming(
            agent=agent,
            message="hello",
            thread_id="t1",
            show_thinking=False,
            interactive=True,
            metadata={"workspace_dir": "/tmp/ws"},
            gateway=gateway,
            rubric="- a",
        )

    assert result == "gateway-ok"
    assert gateway.requests == [
        RunRequest(
            message="hello",
            thread_id="t1",
            metadata={"workspace_dir": "/tmp/ws"},
            target=GraphTarget(local_graph=agent, workspace_dir="/tmp/ws"),
            rubric="- a",
        )
    ]


async def test_resume_command_consumes_context_gateway():
    from EvoScientist.commands.base import CommandContext
    from EvoScientist.commands.implementation.session import ResumeCommand

    ui = MagicMock()
    ui.handle_session_resume = AsyncMock()
    thread_store = FakeThreadStore(
        resolved_thread_id="abc12345",
        metadata={"workspace_dir": "/restored"},
    )
    ctx = CommandContext(
        dirs=SessionDirs(TEST_WORKSPACE, Path("/old")),
        agent=None,
        thread_id="current",
        ui=ui,
        graph_gateway=FakeGraphGateway(thread_store=thread_store),
    )

    await ResumeCommand().execute(ctx, ["abc"])

    restored = SessionDirs(Workspace("/restored"))
    assert ctx.thread_id == "abc12345"
    assert ctx.dirs == restored
    ui.handle_session_resume.assert_awaited_once_with("abc12345", restored)


def test_cmd_run_passes_local_graph_gateway(monkeypatch):
    from EvoScientist.cli import interactive

    thread_store = FakeThreadStore(generated_thread_id="generated-thread")

    runtime_gateways = RuntimeGateways(
        thread_store=thread_store,
        graph_gateway=LocalGraphGateway(thread_store=thread_store),
    )
    seen: dict[str, Any] = {}

    def _run_streaming(**kwargs):
        seen.update(kwargs)
        return "ok"

    monkeypatch.setattr(interactive, "run_streaming", _run_streaming)

    agent = MagicMock()
    interactive.cmd_run(
        agent,
        "hello",
        thread_id="generated-thread",
        show_thinking=False,
        dirs=SessionDirs(Workspace("/tmp/ws")),
        model="test-model",
        runtime_gateways=runtime_gateways,
    )

    assert seen["agent"] is agent
    assert seen["thread_id"] == "generated-thread"
    assert isinstance(seen["gateway"], LocalGraphGateway)
    assert seen["gateway"].thread_store is thread_store


@pytest.mark.parametrize(
    ("message", "event_first", "about_the_key"),
    [
        ("provider unavailable [x]", False, False),
        ("400 - reason: API_KEY_INVALID", True, True),
    ],
)
def test_cmd_run_converts_stream_failure_to_controlled_exit(
    monkeypatch, message, event_first, about_the_key
):
    from EvoScientist.cli import interactive
    from EvoScientist.stream import display

    provider_error = RuntimeError(message)

    async def fail(_request):
        yield {"type": "text", "content": "Half an answer"}
        if event_first:  # as the gateways do
            yield {"type": "error", "message": message}
        raise provider_error

    runtime_gateways = RuntimeGateways(
        thread_store=FakeThreadStore(),
        graph_gateway=FakeGraphGateway(stream=fail),
    )
    console = Console(record=True, width=200)
    monkeypatch.setattr(interactive, "console", console)
    monkeypatch.setattr(display, "console", console)

    with pytest.raises(typer.Exit) as exc_info:
        interactive.cmd_run(
            MagicMock(),
            "hello",
            thread_id="failed-thread",
            show_thinking=False,
            dirs=SessionDirs(Workspace("/tmp/ws")),
            runtime_gateways=runtime_gateways,
        )

    assert exc_info.value.exit_code == 1
    assert exc_info.value.__cause__ is provider_error
    out = console.export_text()
    assert f"Error: {message}" in out.splitlines()
    assert out.count(message) == 1
    assert ("EvoSci onboard" in out) is about_the_key


async def test_langgraph_server_thread_store_delegates_to_sdk_threads():
    threads = FakeLangGraphThreadsClient(
        threads=[
            {
                "thread_id": "abc12345",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-02T00:00:00Z",
                "metadata": {"graph_id": "EvoScientist", "workspace_dir": "/tmp/ws"},
            },
            {
                "thread_id": "worker123",
                "metadata": {"graph_id": "evomemory-turn-worker"},
            },
        ],
        states={
            "abc12345": {
                "values": {
                    "messages": [
                        {"role": "user", "content": "hello from server"},
                        {"role": "assistant", "content": "hi"},
                    ]
                }
            }
        },
    )
    client = FakeLangGraphClient(threads)

    store = LangGraphServerThreadStore(
        client=client,
    )

    async def _run():
        return {
            "created": await store.create_thread(
                metadata={"model": "test-model"},
                workspace_dir="/tmp/new-ws",
            ),
            "threads": await store.list_threads(
                include_message_count=True,
                include_preview=True,
            ),
            "resolution": await store.resolve_thread_id_prefix("abc"),
            "metadata": await store.get_thread_metadata("abc12345"),
            "messages": await store.get_thread_messages("abc12345"),
            "exists": await store.thread_exists("abc12345"),
            "deleted": await store.delete_thread("abc12345"),
        }

    result = await _run()

    assert result["created"] == "server-thread"
    assert len(threads.created) == 1
    assert threads.created[0]["thread_id"] == "server-thread"
    created_metadata = threads.created[0]["metadata"]
    assert created_metadata["graph_id"] == "EvoScientist"
    assert created_metadata["agent_name"] == "EvoScientist"
    assert created_metadata["workspace_dir"] == "/tmp/new-ws"
    assert created_metadata["model"] == "test-model"
    assert isinstance(created_metadata["updated_at"], str)
    assert result["threads"] == [
        {
            "thread_id": "abc12345",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-02T00:00:00Z",
            "workspace_dir": "/tmp/ws",
            "run_dir": None,
            "model": None,
            "metadata": {"graph_id": "EvoScientist", "workspace_dir": "/tmp/ws"},
            "message_count": 2,
            "preview": "hello from server",
        },
        {
            "thread_id": "server-thread",
            "created_at": None,
            "updated_at": None,
            "workspace_dir": "/tmp/new-ws",
            "run_dir": None,
            "model": "test-model",
            "metadata": created_metadata,
            "message_count": 0,
            "preview": "",
        },
    ]
    assert result["resolution"] == ("abc12345", [])
    assert result["metadata"] == {
        "graph_id": "EvoScientist",
        "workspace_dir": "/tmp/ws",
    }
    assert [message.type for message in result["messages"]] == ["human", "ai"]
    assert result["exists"] is True
    assert result["deleted"] is True
    assert threads.deleted == ["abc12345"]


async def test_langgraph_server_thread_store_limit_zero_pages_all_threads():
    rows = [
        {
            "thread_id": f"thread-{index}",
            "metadata": {"graph_id": "EvoScientist"},
        }
        for index in range(_THREAD_SEARCH_LIMIT + 1)
    ]
    threads = FakeLangGraphThreadsClient(threads=rows)
    store = LangGraphServerThreadStore(
        client=FakeLangGraphClient(threads),
    )

    result = await store.list_threads(limit=0)

    assert [row["thread_id"] for row in result] == [
        f"thread-{index}" for index in range(_THREAD_SEARCH_LIMIT + 1)
    ]
    assert [(search["limit"], search["offset"]) for search in threads.searches] == [
        (_THREAD_SEARCH_LIMIT, 0),
        (_THREAD_SEARCH_LIMIT, _THREAD_SEARCH_LIMIT),
    ]


async def test_langgraph_server_thread_store_positive_limit_uses_single_search():
    threads = FakeLangGraphThreadsClient(
        threads=[
            {
                "thread_id": f"thread-{index}",
                "metadata": {"graph_id": "EvoScientist"},
            }
            for index in range(3)
        ]
    )
    store = LangGraphServerThreadStore(
        client=FakeLangGraphClient(threads),
    )

    result = await store.list_threads(limit=2)

    assert [row["thread_id"] for row in result] == ["thread-0", "thread-1"]
    assert [(search["limit"], search["offset"]) for search in threads.searches] == [
        (2, 0)
    ]


async def test_langgraph_server_thread_store_prefix_resolution_skips_exact_lookup():
    threads = FakeLangGraphThreadsClient(
        threads=[
            {
                "thread_id": "abc12345",
                "metadata": {"graph_id": "EvoScientist"},
            }
        ]
    )
    store = LangGraphServerThreadStore(
        client=FakeLangGraphClient(threads),
    )

    result = await store.resolve_thread_id_prefix("abc")

    assert result == ("abc12345", [])
    assert threads.gets == []
    assert len(threads.searches) == 1


async def test_langgraph_server_thread_store_prefix_resolution_pages_all_threads():
    rows = [
        {
            "thread_id": f"thread-{index}",
            "metadata": {"graph_id": "EvoScientist"},
        }
        for index in range(_THREAD_SEARCH_LIMIT)
    ]
    rows.append(
        {
            "thread_id": "older-thread-match",
            "metadata": {"graph_id": "EvoScientist"},
        }
    )
    threads = FakeLangGraphThreadsClient(threads=rows)
    store = LangGraphServerThreadStore(
        client=FakeLangGraphClient(threads),
    )

    result = await store.resolve_thread_id_prefix("older-thread")

    assert result == ("older-thread-match", [])
    assert [(search["limit"], search["offset"]) for search in threads.searches] == [
        (_THREAD_SEARCH_LIMIT, 0),
        (_THREAD_SEARCH_LIMIT, _THREAD_SEARCH_LIMIT),
    ]


async def test_langgraph_server_thread_store_uuid_resolution_uses_exact_lookup():
    thread_id = "019ed9e4-4253-7f62-b50f-f0470a4b3c9f"
    threads = FakeLangGraphThreadsClient(
        threads=[
            {
                "thread_id": thread_id,
                "metadata": {"graph_id": "EvoScientist"},
            }
        ]
    )
    store = LangGraphServerThreadStore(
        client=FakeLangGraphClient(threads),
    )

    result = await store.resolve_thread_id_prefix(thread_id)

    assert result == (thread_id, [])
    assert threads.gets == [thread_id]
    assert threads.searches == []


async def test_langgraph_server_thread_store_uuid_resolution_filters_graph_id():
    thread_id = "019ed9e4-4253-7f62-b50f-f0470a4b3c9f"
    threads = FakeLangGraphThreadsClient(
        threads=[
            {
                "thread_id": thread_id,
                "metadata": {"graph_id": "other-agent"},
            }
        ]
    )
    store = LangGraphServerThreadStore(
        client=FakeLangGraphClient(threads),
    )

    result = await store.resolve_thread_id_prefix(thread_id)

    assert result == (None, [])
    assert threads.gets == [thread_id]
    assert [(search["limit"], search["offset"]) for search in threads.searches] == [
        (_THREAD_SEARCH_LIMIT, 0)
    ]


async def test_langgraph_server_thread_store_explicitly_clears_agent_name():
    """Non-default graphs must set ``agent_name: None`` so a previously
    stored main-graph stamp is overwritten under PATCH merge semantics.

    Without the explicit clear (``pop``), the key is absent from the
    payload and a stale ``agent_name`` from an earlier default-graph run
    survives the merge, leaving the thread visible to the main-thread
    filter.
    """
    threads = FakeLangGraphThreadsClient(
        threads=[
            {
                "thread_id": "thread-1",
                "metadata": {
                    "graph_id": DEFAULT_GRAPH_ID,
                    "agent_name": DEFAULT_GRAPH_ID,
                },
            }
        ]
    )
    store = LangGraphServerThreadStore(
        client=FakeLangGraphClient(threads),
    )

    new_id = await store.create_thread(
        graph_id="writing-agent",
        metadata={"model": "test-model"},
        workspace_dir="/tmp/ws",
    )

    assert new_id == "server-thread"
    created_metadata = threads.created[0]["metadata"]
    assert created_metadata["agent_name"] is None


async def test_langgraph_server_thread_store_clones_thread_with_metadata():
    clone_metadata = {
        "clone_purpose": "memory_extraction",
        "source_thread_id": "source-thread",
    }
    threads = FakeLangGraphThreadsClient(
        threads=[
            {
                "thread_id": "source-thread",
                "metadata": {"graph_id": "writing-agent", "workspace_dir": "/tmp/ws"},
            }
        ]
    )
    store = LangGraphServerThreadStore(
        client=FakeLangGraphClient(threads),
    )

    cloned_thread_id = await store.clone_thread(
        "source-thread", metadata=clone_metadata
    )

    assert cloned_thread_id == "source-thread-copy"
    assert threads.copied == ["source-thread"]
    assert threads.metadata_updates == [("source-thread-copy", clone_metadata)]
    assert threads.threads[-1] == {
        "thread_id": "source-thread-copy",
        "metadata": {
            "graph_id": "writing-agent",
            "workspace_dir": "/tmp/ws",
            "clone_purpose": "memory_extraction",
            "source_thread_id": "source-thread",
        },
    }


async def test_langgraph_server_thread_store_rejects_copy_without_thread_id():
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "source-thread", "metadata": {"graph_id": "agent"}}],
        copy_response=None,
    )
    store = LangGraphServerThreadStore(
        client=FakeLangGraphClient(threads),
    )

    async def _run():
        await store.clone_thread("source-thread")

    with pytest.raises(RuntimeError, match="did not return a cloned thread id"):
        await _run()


async def test_langgraph_server_gateway_clones_thread():
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "source-thread", "metadata": {"graph_id": "agent"}}]
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(
            client=FakeLangGraphClient(threads),
        )
    )

    cloned_thread_id = await gateway.clone_thread(
        "source-thread",
        metadata={"clone_purpose": "manual"},
        target=GraphTarget(graph_id="agent"),
    )

    assert cloned_thread_id == "source-thread-copy"
    assert threads.metadata_updates == [
        ("source-thread-copy", {"clone_purpose": "manual"})
    ]


async def test_local_graph_gateway_clone_thread_is_explicitly_unsupported():
    async def _run():
        await LocalGraphGateway().clone_thread("source-thread")

    with pytest.raises(NotImplementedError, match="does not support thread cloning"):
        await _run()


def test_runtime_gateways_can_use_langgraph_server_backend():
    threads = FakeLangGraphThreadsClient()
    client = FakeLangGraphClient(threads)
    sink = _RecordingSessionEvents()

    runtime_gateways = create_runtime_gateways(
        backend="langgraph_server",
        langgraph_client=client,
        events=sink,
    )

    gateway = runtime_gateways.graph_gateway

    assert isinstance(runtime_gateways.thread_store, LangGraphServerThreadStore)
    assert isinstance(gateway, LangGraphServerGateway)
    assert gateway.thread_store is runtime_gateways.thread_store
    assert gateway.events is sink


async def test_langgraph_server_gateway_reads_state_values():
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "abc12345", "metadata": {"graph_id": "EvoScientist"}}],
        states={"abc12345": {"values": {"async_tasks": {"task-1": {}}}}},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(
            client=FakeLangGraphClient(threads),
        )
    )

    values = await gateway.get_state_values(GraphTarget(), "abc12345")

    assert values == {"async_tasks": {"task-1": {}}}


async def test_langgraph_server_gateway_reads_state_snapshot():
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "abc12345", "metadata": {"graph_id": "EvoScientist"}}],
        states={
            "abc12345": {
                "values": {"async_tasks": {"task-1": {}}},
                "next": ["tools"],
                "tasks": [{"name": "tools", "interrupts": [{"id": "i1"}]}],
                "interrupts": [{"id": "i1"}],
            }
        },
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(
            client=FakeLangGraphClient(threads),
        )
    )

    snap = await gateway.get_state_snapshot(GraphTarget(), "abc12345")

    assert snap.next == ("tools",)
    assert snap.values == {"async_tasks": {"task-1": {}}}
    assert snap.interrupts == ({"id": "i1"},)
    assert snap.tasks[0].name == "tools"
    assert snap.tasks[0].interrupts == ({"id": "i1"},)


async def test_langgraph_server_gateway_messages_apply_summarization_event():
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "abc12345", "metadata": {"graph_id": "EvoScientist"}}],
        states={
            "abc12345": {
                "values": {
                    "messages": [
                        HumanMessage(content="first"),
                        AIMessage(content="second"),
                        HumanMessage(content="third"),
                    ],
                    "_summarization_event": {
                        "cutoff_index": 2,
                        "summary_message": AIMessage(content="summary"),
                        "file_path": None,
                    },
                }
            }
        },
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(
            client=FakeLangGraphClient(threads),
        )
    )

    messages = await gateway.get_thread_messages("abc12345")

    assert len(messages) == 2
    assert isinstance(messages[0], AIMessage)
    assert messages[0].content == "summary"
    assert isinstance(messages[1], HumanMessage)
    assert messages[1].content == "third"


async def test_langgraph_server_gateway_updates_state_values():
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "abc12345", "metadata": {"graph_id": "EvoScientist"}}],
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(
            client=FakeLangGraphClient(threads),
        )
    )

    await gateway.update_state_values(
        GraphTarget(),
        "abc12345",
        {"_summarization_event": {"cutoff_index": 2}},
    )

    assert threads.state_updates == [
        ("abc12345", {"_summarization_event": {"cutoff_index": 2}}, "model")
    ]


_ANSWER = Command(resume={"interrupt-1": {"decisions": [{"type": "approve"}]}})
_message_or_answer = pytest.mark.parametrize(
    "message", ["hi", _ANSWER], ids=["new-message", "resume"]
)

_HELLO = [message_delta("hello"), message_finish()]
_HELLO_EVENTS = [
    {"type": "text", "content": "hello"},
    {"type": "done", "content": "hello", "response": "hello"},
]


def _server_for(message: object, *scripts, state=None):
    """A server whose thread is paused at the prompt that an answer is for."""
    if isinstance(message, Command):
        state = {**(state or {}), **paused_thread_state("interrupt-1")}
    return fake_server(*scripts, state=state)


@pytest.fixture
def live_config(monkeypatch):
    """The session's config, which every run reads when it starts."""
    config = SimpleNamespace(
        model="live-model", provider="live-provider", recursion_limit=4242
    )
    monkeypatch.setattr("EvoScientist.EvoScientist._ensure_config", lambda *_: config)
    return config


async def test_a_turn_on_the_server_is_one_run(live_config):
    gateway, client = fake_server(_HELLO)

    events = await server_turn(
        gateway,
        metadata={"workspace_dir": "/tmp/ws"},
        target=GraphTarget(graph_id="writing-agent"),
    )

    assert events == _HELLO_EVENTS
    threads = client.threads
    (created,) = threads.created
    assert created["thread_id"] == THREAD_ID
    created_metadata = created["metadata"]
    assert created_metadata["graph_id"] == "writing-agent"
    assert created_metadata["agent_name"] is None
    assert created_metadata["workspace_dir"] == "/tmp/ws"
    assert isinstance(created_metadata["updated_at"], str)
    # The refresh never writes the request's folders; this thread is unbound.
    assert threads.metadata_updates == [
        (
            THREAD_ID,
            {
                key: value
                for key, value in created_metadata.items()
                if key != "workspace_dir"
            },
        )
    ]
    (start,) = client.runs.starts
    request_id = start["metadata"]["_evoscientist_gateway_request_id"]
    assert request_id
    assert start == {
        "thread_id": THREAD_ID,
        "assistant_id": "writing-agent",
        "input": {
            "messages": [{"role": "user", "content": "hi"}],
            "goal_request": None,
        },
        "config": {
            "configurable": {
                "model": "live-model",
                "model_provider": "live-provider",
                "hitl_suppressed": False,
                "model_retry": {"unattended": False, "wait_budget_seconds": 0},
                "thread_id": THREAD_ID,
                "__evoscientist_gateway_stream": True,
            },
            "recursion_limit": 4242,
        },
        "metadata": {
            "workspace_dir": "/tmp/ws",
            "_evoscientist_gateway_request_id": request_id,
        },
        "multitask_strategy": "reject",
        # The run outlives a dropped connection, and the client reads on from
        # where it was: from the start when nothing had come yet.
        "on_disconnect": "continue",
        "stream_resumable": True,
        "headers": {"Last-Event-ID": "-1"},
    }
    assert client.runs.cancelled == []


class _RecordingSessionEvents:
    """SessionEvents double recording middleware-event dispatches."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def emit_fallback_notice(self, text: str, style: str = "yellow") -> None:
        self.calls.append((text, style))


async def test_langgraph_server_gateway_delivers_custom_middleware_events():
    """Tagged middleware payloads on the ``custom`` channel reach the
    gateway's ``events`` sink — the delivery path for server-side
    fallback narration (StreamBroadcastSink mirror)."""
    from EvoScientist.stream.sink import SessionEventSink

    # Real session sink: fallback renders via the callback.
    lines: list[tuple[str, str]] = []
    sink = SessionEventSink(
        fallback_display=lambda text, style: lines.append((text, style))
    )
    notice = {"kind": "fallback_notice", "text": "fb", "style": "red"}
    gateway, _ = fake_server(
        [stream_part("custom", {"evoscientist": notice}), *_HELLO], events=sink
    )

    assert await server_turn(gateway) == _HELLO_EVENTS
    assert lines == [("fb", "red")]


async def test_langgraph_server_gateway_ignores_untagged_custom_events():
    """Custom-channel traffic without the middleware tag is not ours, and a
    tagged event may be of a kind that only an older server sends: both are
    ignored instead of failing the run."""
    payloads = [
        {"someone_else": {"kind": "fallback_notice"}},
        {"evoscientist": {"kind": "tool_selection_started", "total_tools": 9}},
        {"evoscientist": "not-a-mapping"},
    ]
    sink = _RecordingSessionEvents()
    gateway, _ = fake_server(
        [*(stream_part("custom", payload) for payload in payloads), *_HELLO],
        events=sink,
    )

    assert await server_turn(gateway) == _HELLO_EVENTS
    assert sink.calls == []


@pytest.mark.parametrize(
    "sink", [None, MagicMock(**{"emit_fallback_notice.side_effect": OSError})]
)
async def test_a_notice_that_cannot_be_shown_does_not_end_the_run(sink):
    """A headless run has no sink, and a closed terminal refuses the text."""
    notice = {"kind": "fallback_notice", "text": "fb"}
    gateway, _ = fake_server(
        [stream_part("custom", {"evoscientist": notice}), *_HELLO], events=sink
    )

    assert await server_turn(gateway) == _HELLO_EVENTS


async def test_resolve_per_run_config_extras_win_over_per_run_overrides():
    """An explicit per-run ``configurable_extra.model`` beats the session
    default — explicit injection is more specific than session state."""
    from EvoScientist.gateway.types import resolve_per_run_config

    run_config = resolve_per_run_config(
        "t1",
        {"model": "explicit-model"},
        per_run_overrides={
            "model": "session-model",
            "model_provider": "session-provider",
        },
        recursion_limit=100,
    )
    assert run_config["configurable"]["model"] == "explicit-model"
    assert run_config["configurable"]["model_provider"] == "session-provider"
    assert run_config["recursion_limit"] == 100


def test_resolve_per_run_config_default_shape_is_extras_only():
    """Without per-run overrides the shape is the always-written suppression
    key + caller extras + thread_id. Pure assembly - there is no config
    parameter to consult at all."""
    from EvoScientist.gateway.types import resolve_per_run_config

    run_config = resolve_per_run_config("t1", {"active_teams": ["a"]})
    assert run_config == {
        "configurable": {
            "hitl_suppressed": False,
            "active_teams": ["a"],
            "thread_id": "t1",
        }
    }


def test_resolve_per_run_config_hitl_suppression_local():
    """An unattended (auto_mode) run injects hitl_suppressed so the
    always-armed graph disarms the interrupt for THIS run."""
    from EvoScientist.gateway.types import resolve_per_run_config

    run_config = resolve_per_run_config("t1", None, hitl_suppressed=True)
    assert run_config["configurable"]["hitl_suppressed"] is True


def test_gateway_assembled_config_is_authoritative_for_is_hitl_suppressed(monkeypatch):
    """Composition: the config resolve_per_run_config assembles, read back by
    is_hitl_suppressed, ignores the serving process's auto_approve. A suppressed
    run reads True and an attended run reads False even when the server itself
    was launched auto-approving: a gateway run's own choice wins."""
    import EvoScientist.EvoScientist as evo_mod
    from EvoScientist.backends import is_hitl_suppressed
    from EvoScientist.gateway.types import resolve_per_run_config

    # Serving process is auto-approving; a run without the key would follow it
    # (the fallback for WebUI / SDK runs), so the gateway always writes the key.
    monkeypatch.setattr(
        evo_mod,
        "_ensure_config",
        lambda config=None: SimpleNamespace(auto_approve=True),
    )

    suppressed = resolve_per_run_config("t1", None, hitl_suppressed=True)
    assert is_hitl_suppressed(suppressed) is True

    attended = resolve_per_run_config("t1", None, hitl_suppressed=False)
    assert is_hitl_suppressed(attended) is False


def test_resolve_per_run_config_caller_extra_overrides_suppression():
    """An explicit per-run configurable_extra beats the derived value."""
    from EvoScientist.gateway.types import resolve_per_run_config

    run_config = resolve_per_run_config(
        "t1", {"hitl_suppressed": False}, hitl_suppressed=True
    )
    assert run_config["configurable"]["hitl_suppressed"] is False


async def test_server_gateway_leaves_out_an_invalid_recursion_limit(live_config):
    live_config.recursion_limit = 0
    gateway, client = fake_server()

    await server_turn(gateway)

    (start,) = client.runs.starts
    assert "recursion_limit" not in start["config"]


@_message_or_answer
async def test_server_gateway_streams_on_target_workspace_assistant(message):
    """A turn, a resume included, names its project by the target's workspace
    assistant and forwards its folders as a new message does."""
    from EvoScientist.langgraph_dev.assistants import workspace_assistant_id

    gateway, client = _server_for(message)

    await server_turn(
        gateway,
        message,
        target=GraphTarget(workspace_dir="/ws", run_dir="/ws/runs/r1"),
    )

    (start,) = client.runs.starts
    assert start["assistant_id"] == workspace_assistant_id("EvoScientist", "/ws")
    assert {
        key: start["config"]["configurable"].get(key)
        for key in ("workspace_dir", "run_dir")
    } == {"workspace_dir": "/ws", "run_dir": "/ws/runs/r1"}


async def test_server_gateway_target_without_workspace_runs_on_graph():
    gateway, client = fake_server()

    await server_turn(gateway)

    (start,) = client.runs.starts
    assert start["assistant_id"] == "EvoScientist"


@_message_or_answer
async def test_metadata_refresh_failure_does_not_drop_turn(message, caplog):
    gateway, client = _server_for(message, _HELLO)
    client.threads.update = AsyncMock(side_effect=RuntimeError("metadata unavailable"))

    assert await server_turn(gateway, message) == _HELLO_EVENTS

    records = [r for r in caplog.records if r.name == "EvoScientist.gateway.server"]
    assert any(
        r.levelno == logging.WARNING and THREAD_ID in r.getMessage() for r in records
    )
    assert len(client.threads.created) == 1


@pytest.mark.parametrize("second", ["again", _ANSWER], ids=["new-message", "resume"])
async def test_metadata_refresh_carries_the_model_of_each_turn(second):
    """Every turn refreshes the metadata, not only the one that registers the
    thread, and its run carries it too."""
    gateway, client = fake_server()
    threads = client.threads

    await server_turn(gateway, metadata={"model": "model-a"})
    if isinstance(second, Command):
        threads.states[THREAD_ID] = paused_thread_state("interrupt-1")
    await server_turn(gateway, second, metadata={"model": "model-b"})

    assert len(threads.created) == 1
    models = ["model-a", "model-b"]
    assert [metadata["model"] for _, metadata in threads.metadata_updates] == models
    assert [start["metadata"]["model"] for start in client.runs.starts] == models


async def test_server_gateway_suppresses_hitl_for_auto_mode_session(live_config):
    """The gateway derives the run's HITL suppression from the live session
    config's auto_mode and forwards it per run."""
    live_config.auto_mode = True
    gateway, client = fake_server()

    await server_turn(gateway)

    (start,) = client.runs.starts
    assert start["config"]["configurable"]["hitl_suppressed"] is True


async def test_server_gateway_never_forwards_the_session_grant(live_config):
    """An answer that carries it skips the pause, so a declined call would run:
    this gateway drops the key from every run."""
    gateway, client = fake_server()

    await server_turn(
        gateway,
        configurable_extra={"hitl_approve_all": True, "active_teams": ["reviewer"]},
    )

    (start,) = client.runs.starts
    configurable = start["config"]["configurable"]
    assert "hitl_approve_all" not in configurable
    assert configurable["active_teams"] == ["reviewer"]
    assert configurable["hitl_suppressed"] is False


def test_local_run_config_carries_the_session_grant():
    from EvoScientist.gateway.types import resolve_per_run_config

    run_config = resolve_per_run_config(
        "t1", {"hitl_approve_all": True}, hitl_suppressed=False
    )
    assert run_config["configurable"]["hitl_approve_all"] is True
    assert run_config["configurable"]["hitl_suppressed"] is False


async def test_a_message_is_sent_although_the_thread_cannot_be_read(caplog):
    gateway, client = fake_server(_HELLO)
    client.threads.get_state = AsyncMock(side_effect=RuntimeError("connection reset"))

    assert await server_turn(gateway) == _HELLO_EVENTS

    assert any(
        r.levelno == logging.WARNING and THREAD_ID in r.getMessage()
        for r in caplog.records
    )


_ID_A = "a" * 32
_ID_B = "b" * 32
_APPROVE = {"decisions": [{"type": "approve"}]}
_ANSWERS = {"answers": ["yes"], "status": "answered"}


@pytest.mark.parametrize("answered", [1, 2])
async def test_an_answer_resumes_the_prompts_it_names(answered):
    answers = dict([(_ID_A, _APPROVE), (_ID_B, _ANSWERS)][:answered])
    gateway, client = fake_server(_HELLO, state=paused_thread_state(_ID_A, _ID_B))

    assert await server_turn(gateway, Command(resume=answers)) == _HELLO_EVENTS

    (start,) = client.runs.starts
    assert start["command"] == {"resume": answers}
    assert "input" not in start
    # Another task of the paused run can still be at work.
    assert start["multitask_strategy"] == "enqueue"


async def test_server_gateway_resume_carries_the_config_of_a_new_message_run(
    live_config,
):
    """A resume runs with the same per-run config as a new message, read when
    the answer is sent: a ``/model`` switch made while the thread is parked
    reaches the resumed run."""
    live_config.auto_mode = True
    extra = {
        "active_teams": ["code-agent"],
        "rubric_run": {"mode": "thread"},
        # Stays off the server on a resume too.
        "hitl_approve_all": True,
    }
    gateway, client = fake_server()

    await server_turn(gateway, configurable_extra=extra)
    client.threads.states[THREAD_ID] = paused_thread_state("interrupt-1")
    # The session config is mutated in place, as ``/model`` does.
    live_config.model = "switched-model"
    await server_turn(gateway, _ANSWER, configurable_extra=extra)

    new_message, resume = (start["config"] for start in client.runs.starts)
    assert new_message["configurable"]["model"] == "live-model"
    assert new_message["configurable"]["active_teams"] == ["code-agent"]
    assert new_message["configurable"]["rubric_run"] == {"mode": "thread"}
    assert resume == {
        **new_message,
        "configurable": {**new_message["configurable"], "model": "switched-model"},
    }


@pytest.mark.parametrize(
    "answers",
    [{_ID_B: _APPROVE}, {_ID_A: _APPROVE, _ID_B: _ANSWERS}],
    ids=["one", "several"],
)
async def test_an_answer_may_wait_for_the_run_that_asked(monkeypatch, answers):
    """Thread state lists a sub-agent's prompt only once the tasks beside it
    have finished."""
    monkeypatch.setattr("EvoScientist.gateway.server._PROMPT_SETTLE_SECONDS", 0)
    gateway, client = fake_server(
        [*map(approval_prompt, answers), asyncio.Event()], _HELLO
    )
    await server_turn(gateway)

    assert await server_turn(gateway, Command(resume=answers)) == _HELLO_EVENTS

    assert client.runs.starts[1]["command"] == {"resume": answers}


async def test_an_answer_never_waits_for_another_run(monkeypatch):
    """Another client has answered the prompt first. Were its run stopped, a
    second answer would start its commands again."""
    monkeypatch.setattr("EvoScientist.gateway.server._PROMPT_SETTLE_SECONDS", 0)
    gateway, client = fake_server([approval_prompt(_ID_A), asyncio.Event()])
    await server_turn(gateway)
    client.threads.states[THREAD_ID] = paused_thread_state(_ID_A)
    client.runs.rows.append({"run_id": "other", "status": "pending"})

    with pytest.raises(RuntimeError, match="no longer open"):
        await server_turn(gateway, Command(resume={_ID_A: _APPROVE}))

    assert len(client.runs.starts) == 1


@pytest.mark.parametrize(
    "answer", [{"answers": ["yes"]}, {"status": "cancelled"}, _ANSWERS]
)
async def test_an_answer_without_an_id_is_for_the_only_open_prompt(answer, caplog):
    """The answers of ``ask_user`` are keyed by their own schema."""
    state = paused_thread_state("interrupt-1")
    # Only ``id`` names an interrupt in thread state.
    state["interrupts"].insert(0, {"interrupt_id": "other"})
    gateway, client = fake_server(state=state)

    await server_turn(gateway, Command(resume=answer))

    (start,) = client.runs.starts
    assert start["command"] == {"resume": {"interrupt-1": answer}}
    assert not [r for r in caplog.records if r.name == "EvoScientist.gateway.server"]


@pytest.mark.parametrize(
    ("pending", "answer", "error"),
    [
        pytest.param([], {"stale": _APPROVE}, "no longer open", id="closed"),
        pytest.param([_ID_A], {"stale": _APPROVE}, "no longer open", id="another-open"),
        pytest.param(
            [_ID_A],
            {_ID_A: _APPROVE, _ID_B: _ANSWERS},
            "no longer open",
            id="half-open",
        ),
        pytest.param(
            [_ID_A], {_ID_A: _APPROVE, "default": {}}, "other keys too", id="mixed-keys"
        ),
        pytest.param([_ID_A, _ID_B], _ANSWERS, "2 pending interrupts", id="no-id"),
        pytest.param([], _ANSWERS, "no pending interrupt", id="nothing-open"),
    ],
)
async def test_an_answer_that_fits_no_open_prompt_is_refused(pending, answer, error):
    gateway, client = fake_server(state=paused_thread_state(*pending))

    with pytest.raises(RuntimeError, match=error):
        await server_turn(gateway, Command(resume=answer))

    assert client.runs.starts == []


# A thread that a failed run left mid-step.
_STUCK = {"next": ("model",)}
# Its repair, when no call lacks a result: an end that commits finished writes,
# no patch, then the closing end.
_REPAIR = [(THREAD_ID, None, "__end__"), (THREAD_ID, None, "__end__")]
_CONNECTION_LOST = RuntimeError("provider connection lost")


@pytest.mark.parametrize("stops", [True, False])
async def test_langgraph_server_gateway_clears_stuck_state_after_run_failure(
    monkeypatch, stops
):
    """The repair waits for the cancelled run, since a busy thread refuses it;
    one that doesn't stop is left alone, without a warning: nobody stopped it."""
    monkeypatch.setattr("EvoScientist.gateway.server._IDLE_POLL_SECONDS", 0.01)
    if not stops:
        monkeypatch.setattr("EvoScientist.gateway.server._CANCEL_SECONDS", 0)

    def stop_soon():
        (run,) = client.runs.rows
        stop = functools.partial(run.update, status="interrupted")
        asyncio.get_running_loop().call_later(0.05, stop)

    gateway, client = fake_server(
        [message_delta("partial"), stop_soon, _CONNECTION_LOST], state=_STUCK
    )
    client.runs.stops = False
    warned = MagicMock()

    with pytest.raises(RuntimeError, match="provider connection lost"):
        await server_turn(gateway, on_stop_unconfirmed=warned)

    assert client.threads.state_updates == (_REPAIR if stops else [])
    warned.assert_not_called()


async def test_server_gateway_failure_closes_unanswered_calls_in_sdk_state():
    """The state read through the Threads API holds dicts; the repair still
    keeps the finished call and closes the others, invalid calls included, with
    the interrupted result."""
    from EvoScientist.middleware.tool_history_repair import _INTERRUPTED_RESULT

    calls = [
        {
            "name": "slow_edit",
            "args": {"path": p},
            "id": f"call_{i}",
            "type": "tool_call",
        }
        for i, p in enumerate(["a.py", "b.py", "c.py"], start=1)
    ]
    invalid = {"name": "slow_edit", "args": "{", "id": "call_4", "error": "bad json"}
    messages = [
        {"type": "human", "content": "apply", "id": "h1"},
        {
            "type": "ai",
            "content": "",
            "id": "a1",
            "tool_calls": calls,
            "invalid_tool_calls": [invalid],
        },
        {
            "type": "tool",
            "content": "edited a.py",
            "tool_call_id": "call_1",
            "id": "t1",
        },
    ]
    gateway, client = fake_server(
        [_CONNECTION_LOST],
        state={"values": {"messages": messages}, "next": ("tools", "tools")},
    )

    with pytest.raises(RuntimeError, match="provider connection lost"):
        await server_turn(gateway)

    first, patch_update, last = client.threads.state_updates
    assert first == last == (THREAD_ID, None, "__end__")
    _, values, as_node = patch_update
    assert as_node == "tools"
    assert [(m.tool_call_id, m.status, m.content) for m in values["messages"]] == [
        ("call_2", "error", _INTERRUPTED_RESULT),
        ("call_3", "error", _INTERRUPTED_RESULT),
        ("call_4", "error", _INTERRUPTED_RESULT),
    ]


async def test_server_gateway_failure_on_a_deleted_thread_repairs_nothing(caplog):
    """A thread deleted (e.g. from the WebUI) while its turn fails is left be,
    without a WARNING."""
    gateway, client = fake_server(
        [lambda: client.threads.states.clear(), _CONNECTION_LOST], state=_STUCK
    )

    with pytest.raises(RuntimeError, match="provider connection lost"):
        await server_turn(gateway)

    assert client.threads.state_updates == []
    assert "repair" not in caplog.text
    assert "recover" not in caplog.text


def _other_run() -> dict[str, Any]:
    """An active run that another client started."""
    metadata = {"_evoscientist_gateway_request_id": "other"}
    return {"run_id": "other-run", "status": "running", "metadata": metadata}


@pytest.mark.parametrize("server_error", ["boom", "An internal error occurred", ""])
@pytest.mark.parametrize(
    "other_run_active", [False, True], ids=["idle", "other-run-active"]
)
async def test_langgraph_server_gateway_reports_a_failed_server_run_as_an_error(
    server_error, other_run_active
):
    """A run that raises on the server ends the turn with an error, not done,
    without cancelling the run that has already ended; the thread is repaired
    unless another request's run is still active."""
    from EvoScientist.langgraph_dev.manager import RUNTIME

    expected = (
        "Run failed: boom"
        if server_error == "boom"
        else f"Run failed on the server; the cause is in {RUNTIME.log_file}"
    )
    failed = stream_part("error", {"error": "ValueError", "message": server_error})
    script: list[Any] = [message_delta("partial"), failed]

    def another_client_starts():
        other = _other_run()
        client.runs.rows.append(other)
        end = functools.partial(other.update, status="success")
        asyncio.get_running_loop().call_later(0.05, end)

    if other_run_active:
        script.insert(0, another_client_starts)
    gateway, client = fake_server(script, state=_STUCK)
    shown: list[dict[str, Any]] = []

    with pytest.raises(RuntimeError) as raised:
        await server_turn(gateway, shown=shown)

    assert str(raised.value) == expected
    assert [event["type"] for event in shown] == ["text", "error"]
    assert shown[-1]["message"] == expected
    assert client.runs.cancelled == []
    assert client.threads.state_updates == ([] if other_run_active else _REPAIR)


async def test_a_run_that_another_client_stopped_ends_the_turn_quietly():
    stopped = stream_part("error", {"error": "UserInterrupt", "message": "stopped"})
    gateway, client = fake_server([message_delta("partial"), stopped])

    events = await server_turn(gateway)

    assert [event["type"] for event in events] == ["text", "done"]
    assert client.runs.cancelled == []


@pytest.mark.parametrize(
    ("failure", "attempted"),
    [
        ("registration", False),
        ("input", False),
        ("refused-answer", False),
        ("non-resume-command", False),
        ("start", True),
        ("resume-start", True),
    ],
)
async def test_state_repair_requires_this_request_to_attempt_a_run(
    monkeypatch, failure, attempted
):
    message: Any = "hi"
    if failure == "refused-answer":
        message = Command(resume={"stale": _APPROVE})
    elif failure == "non-resume-command":
        message = Command(update={"configurable": {"model": "test"}})
    elif failure == "resume-start":
        message = _ANSWER

    # An answer that the server took consumed the pause.
    def accepted():
        client.threads.states[THREAD_ID].pop("interrupts", None)

    gateway, client = _server_for(message, [accepted, _CONNECTION_LOST], state=_STUCK)
    if failure == "registration":
        client.threads.create = AsyncMock(side_effect=RuntimeError("before run"))
    elif failure == "input":
        monkeypatch.setattr(
            "EvoScientist.gateway.server.build_agent_stream_input",
            AsyncMock(side_effect=RuntimeError("before run")),
        )

    with pytest.raises(RuntimeError):
        await server_turn(gateway, message)

    assert bool(client.runs.starts) is attempted
    assert client.threads.state_updates == (_REPAIR if attempted else [])


async def test_langgraph_server_gateway_repairs_state_when_consumer_closes_after_error_event():
    """A consumer that stops iterating once it has the error event triggers
    GeneratorExit at the yield - the repair must already have run."""
    gateway, client = fake_server([_CONNECTION_LOST], state=_STUCK)
    gen = gateway.stream_events(RunRequest(message="hi", thread_id=THREAD_ID))

    assert (await anext(gen))["type"] == "error"
    await gen.aclose()

    assert client.threads.state_updates == _REPAIR


async def test_langgraph_server_gateway_preserves_hitl_interrupt_after_run_failure():
    """The run paused, but its prompt did not arrive."""

    def pause():
        client.threads.states[THREAD_ID]["interrupts"] = [{"id": "i-1", "value": None}]

    gateway, client = fake_server([pause, _CONNECTION_LOST], state=_STUCK)

    with pytest.raises(RuntimeError, match="provider connection lost"):
        await server_turn(gateway)

    assert client.threads.state_updates == []


async def test_langgraph_server_gateway_repair_swallows_update_state_failure(caplog):
    gateway, client = fake_server([_CONNECTION_LOST], state=_STUCK)
    client.threads.update_state = AsyncMock(side_effect=RuntimeError("reset"))

    with pytest.raises(RuntimeError, match="provider connection lost"):
        await server_turn(gateway)

    assert any(
        record.name == "EvoScientist.stream.events"
        and record.levelno == logging.WARNING
        for record in caplog.records
    )


@pytest.mark.parametrize(
    ("status", "cancel_error"),
    [
        ("interrupted", None),
        ("running", None),
        ("success", not_found()),
        (None, not_found()),
        ("running", not_found()),
        ("running", ConnectionError("cancel failed")),
    ],
    ids=["stopped", "goes-on", "over", "deleted", "still-listed", "offline"],
)
async def test_langgraph_server_gateway_cancels_only_its_run_on_consumer_abort(
    monkeypatch, caplog, status, cancel_error
):
    """Also in the middle of a sub-agent's work, which gets no end event then."""
    monkeypatch.setattr("EvoScientist.gateway.server._CANCEL_SECONDS", 0.05)
    gateway, client = fake_server([FakeSubagent(("tools:1",)).started()])
    cancelled: list[tuple[str, list[str]]] = []

    async def cancel_many(*, thread_id, run_ids):
        cancelled.append((thread_id, list(run_ids)))
        (run,) = client.runs.rows
        run["status"] = status
        if status is None:
            client.runs.rows.clear()
        if cancel_error is not None:
            raise cancel_error

    client.runs.cancel_many = cancel_many
    warned = asyncio.Event()
    gen = gateway.stream_events(
        RunRequest(message="hi", thread_id=THREAD_ID, on_stop_unconfirmed=warned.set)
    )

    assert (await anext(gen))["type"] == "subagent_start"
    await gen.aclose()

    assert cancelled == [(THREAD_ID, ["run-1"])]
    assert warned.is_set() == (status == "running")
    if isinstance(cancel_error, NotFoundError):
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@_message_or_answer
async def test_server_gateway_does_not_cancel_a_run_paused_at_an_interrupt(message):
    """A consumer that stops at the interrupt event must leave the paused run alone."""
    gateway, client = _server_for(message, [approval_prompt("interrupt-2")])
    gen = gateway.stream_events(RunRequest(message=message, thread_id=THREAD_ID))

    assert (await anext(gen))["interrupt_id"] == "interrupt-2"
    await gen.aclose()

    assert client.runs.cancelled == []


@_message_or_answer
@pytest.mark.parametrize("failure", ["timeout", "cancel"])
@pytest.mark.parametrize("has_neighbour", [False, True])
async def test_server_gateway_cleans_up_a_run_accepted_before_its_reply(
    message, failure, has_neighbour, monkeypatch
):
    """The run is found by its request id, and another client's left alone."""
    # One run per page, so that ours is not on the first.
    monkeypatch.setattr("EvoScientist.gateway.server._RUN_LOOKUP_PAGE_SIZE", 1)
    accepted = asyncio.Event()

    def accept():
        # The answer consumed the pause; the run is left mid-step.
        client.threads.states[THREAD_ID].pop("interrupts", None)
        if has_neighbour:
            client.runs.rows.append(_other_run())
        accepted.set()

    lost = TimeoutError("no reply") if failure == "timeout" else asyncio.Event()
    gateway, client = _server_for(message, [accept, lost], state=_STUCK)
    client.runs.announces = False
    gen = gateway.stream_events(RunRequest(message=message, thread_id=THREAD_ID))
    if failure == "timeout":
        assert (await anext(gen))["type"] == "error"
    else:
        pending = asyncio.create_task(anext(gen))
        await asyncio.wait_for(accepted.wait(), timeout=2)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending

    # On the error path this must already hold before the first yield, since
    # the consumer may abandon the generator as soon as it receives the error.
    assert client.runs.cancelled == [(THREAD_ID, ["run-1"])]
    assert client.threads.state_updates == (
        _REPAIR if failure == "timeout" and not has_neighbour else []
    )
    await gen.aclose()
    assert client.runs.cancelled == [(THREAD_ID, ["run-1"])]


async def test_a_stop_while_a_message_waits_for_the_thread_has_no_run_to_stop():
    waits = asyncio.Event()
    sink = MagicMock(**{"emit_notice.side_effect": lambda text: waits.set()})
    gateway, client = fake_server(events=sink)
    client.runs.rows.append(_other_run())
    warned = MagicMock()

    turn = asyncio.create_task(server_turn(gateway, on_stop_unconfirmed=warned))
    await asyncio.wait_for(waits.wait(), 5)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn

    assert client.runs.cancelled == []
    warned.assert_not_called()


async def test_interrupting_stop_confirmation_warns_and_propagates():
    gateway, client = fake_server(_HELLO)
    warned = MagicMock()
    gen = gateway.stream_events(
        RunRequest(message="hi", thread_id=THREAD_ID, on_stop_unconfirmed=warned)
    )
    await anext(gen)
    client.runs.get = AsyncMock(side_effect=asyncio.CancelledError)
    with pytest.raises(asyncio.CancelledError):
        await gen.aclose()
    warned.assert_called_once_with()


@pytest.mark.parametrize("resume_status", [None, "pending", "running"])
@pytest.mark.parametrize(
    ("confirmed", "alone"), [(True, True), (True, False), (False, True)]
)
async def test_terminal_stop_before_resume_events_only_stops_this_turn(
    monkeypatch, caplog, resume_status, confirmed, alone
):
    """Before the answer is sent, while its run waits behind the paused one, or
    once that one is over and the answer's run works. The pause is closed once
    nothing works on the thread any more."""
    monkeypatch.setattr("EvoScientist.gateway.server._CANCEL_SECONDS", 0.05)
    monkeypatch.setattr("EvoScientist.gateway.server._PROMPT_SETTLE_SECONDS", 0)
    close = AsyncMock()
    monkeypatch.setattr("EvoScientist.backends.close_parked_checkpoint", close)
    reached = asyncio.Event()
    other = {"run_id": "other-client", "status": "pending"}

    def reach():
        if not alone:
            client.runs.rows.append(other)
        reached.set()

    def start():
        client.runs.rows[-1]["status"] = resume_status
        reach()

    gateway, client = fake_server(
        [approval_prompt(_ID_A), asyncio.Event()], [start, asyncio.Event()]
    )
    client.runs.stops = confirmed
    await server_turn(gateway)
    client.threads.states[THREAD_ID] = paused_thread_state(_ID_A)
    if resume_status == "running":
        client.runs.rows[0]["status"] = "success"
    elif resume_status is None:

        async def read_state(thread_id):
            reach()
            await asyncio.Event().wait()

        client.threads.get_state = read_state
    warned = asyncio.Event()
    gen = gateway.stream_events(
        RunRequest(
            message=Command(resume={_ID_A: _APPROVE}),
            thread_id=THREAD_ID,
            on_stop_unconfirmed=warned.set,
        )
    )
    task = asyncio.create_task(anext(gen))
    await asyncio.wait_for(reached.wait(), 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    cancelled = [run_id for _, run_ids in client.runs.cancelled for run_id in run_ids]
    assert cancelled == (["run-2", "run-1"] if resume_status else ["run-1"])
    assert other["status"] == "pending"
    assert warned.is_set() is not confirmed
    closing = {"reason": "stopped", "wait_seconds": 0, "interrupt_ids": (_ID_A,)}
    closed = [call(gateway, None, THREAD_ID, **closing)] if confirmed and alone else []
    assert close.await_args_list == closed
    # A warning in the log reaches the terminal too.
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


async def test_a_stop_before_submission_leaves_an_unknown_pause_alone():
    reached = asyncio.Event()
    gateway, client = fake_server(state=paused_thread_state(_ID_A))
    client.runs.rows.append({"run_id": "paused", "status": "interrupted"})

    async def read_state(thread_id):
        reached.set()
        await asyncio.Event().wait()

    client.threads.get_state = read_state
    warned = MagicMock()
    answer = Command(resume={_ID_A: _APPROVE})
    turn = asyncio.create_task(server_turn(gateway, answer, on_stop_unconfirmed=warned))
    await asyncio.wait_for(reached.wait(), 3)
    del client.threads.get_state
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn

    assert client.runs.cancelled == []
    assert client.threads.state_updates == []
    warned.assert_called_once_with()


async def test_server_gateway_resume_cleanup_skips_incomplete_run_listing(
    monkeypatch, caplog
):
    """A matching first page is not enough if a later page cannot be read."""
    monkeypatch.setattr("EvoScientist.gateway.server._RUN_LOOKUP_PAGE_SIZE", 1)
    gateway, client = _server_for(_ANSWER, [_CONNECTION_LOST])
    client.runs.announces = False
    list_runs = client.runs.list

    async def list_first_page(thread_id, *, offset, **kwargs):
        if offset:
            raise TimeoutError("second page unavailable")
        return await list_runs(thread_id, offset=offset, **kwargs)

    client.runs.list = list_first_page

    with pytest.raises(RuntimeError, match="provider connection lost"):
        await server_turn(gateway, _ANSWER)

    assert client.runs.cancelled == []
    assert client.threads.state_updates == []
    assert any("Could not list active runs" in r.message for r in caplog.records)


async def test_langgraph_server_thread_store_cancels_runs_before_delete():
    events: list[tuple[str, object]] = []

    class _RecordingThreadsClient(FakeLangGraphThreadsClient):
        async def delete(self, thread_id: str) -> None:
            events.append(("delete", thread_id))
            await super().delete(thread_id)

    threads = _RecordingThreadsClient(threads=[{"thread_id": "abc12345"}])
    client = FakeLangGraphClient(threads)

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            if status == "pending":
                return [{"run_id": "run-pending", "status": "pending"}]
            if status == "running":
                return [{"run_id": "run-running", "status": "running"}]
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            events.append(("cancel_many", list(run_ids)))

    client.runs = _FakeRunsClient()
    store = LangGraphServerThreadStore(client=client)

    assert await store.delete_thread("abc12345") is True
    assert events == [
        ("cancel_many", ["run-pending", "run-running"]),
        ("delete", "abc12345"),
    ]
    assert threads.deleted == ["abc12345"]


async def test_langgraph_server_thread_store_delete_survives_missing_runs_client():
    threads = FakeLangGraphThreadsClient(threads=[{"thread_id": "abc12345"}])
    store = LangGraphServerThreadStore(client=FakeLangGraphClient(threads))

    assert await store.delete_thread("abc12345") is True
    assert threads.deleted == ["abc12345"]


# ---------------------------------------------------------------------------
# Stage 1f — parity suite: shared contract across both backends + divergence pins
# ---------------------------------------------------------------------------


@pytest.fixture
def server_gateway() -> LangGraphServerGateway:
    threads = FakeLangGraphThreadsClient(
        threads=[
            {
                "thread_id": "parity-1",
                "metadata": {"graph_id": "EvoScientist", "workspace_dir": "/ws"},
            }
        ],
        states={
            "parity-1": {
                "values": {
                    "messages": [
                        {"role": "user", "content": "hi"},
                    ]
                }
            }
        },
    )
    return LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )


async def test_gateway_contract_create_returns_str(server_gateway):
    thread_id = await server_gateway.create_thread()
    assert isinstance(thread_id, str)
    assert thread_id


async def test_gateway_contract_list_returns_list_of_dicts(server_gateway):
    threads = await server_gateway.list_threads(limit=10)
    assert isinstance(threads, list)
    assert all(isinstance(row, dict) for row in threads)
    assert all("thread_id" in row for row in threads)


async def test_gateway_contract_resolve_returns_thread_resolution(server_gateway):
    resolution = await server_gateway.resolve_thread("parity")
    assert resolution.thread_id == "parity-1"
    assert resolution.found
    assert not resolution.ambiguous


async def test_gateway_contract_get_metadata_returns_dict(server_gateway):
    metadata = await server_gateway.get_thread_metadata("parity-1")
    assert isinstance(metadata, dict)
    assert metadata.get("workspace_dir") == "/ws"


async def test_gateway_contract_get_messages_returns_list(server_gateway):
    messages = await server_gateway.get_thread_messages("parity-1")
    assert isinstance(messages, list)
    assert len(messages) >= 1


async def test_gateway_contract_thread_exists_returns_true_for_known_thread(
    server_gateway,
):
    exists = await server_gateway.thread_exists("parity-1")
    assert exists is True


async def test_gateway_contract_delete_returns_bool(server_gateway):
    deleted = await server_gateway.delete_thread("parity-1")
    assert deleted is True


# Divergence pins — accepted differences between backends


async def test_divergence_server_thread_exists_returns_false_for_unknown_thread():
    """Server thread_exists hits the SDK (404 on missing); local delegates to
    session_store which may behave differently for unknown ids."""
    threads = FakeLangGraphThreadsClient(threads=[])
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )
    assert await gateway.thread_exists("nonexistent") is False


def _cmd_run_with_fake_stream(monkeypatch, *, verdict, **cmd_kwargs):
    from types import SimpleNamespace

    from EvoScientist.cli import interactive

    thread_store = FakeThreadStore(generated_thread_id="generated-thread")
    runtime_gateways = RuntimeGateways(
        thread_store=thread_store,
        graph_gateway=LocalGraphGateway(thread_store=thread_store),
    )
    seen: dict[str, Any] = {}

    def _run_streaming(**kwargs):
        seen.update(kwargs)
        callback = kwargs.get("on_stream_event")
        if callback is not None:
            callback("rubric_evaluation", SimpleNamespace(rubric_result=verdict))
        return "ok"

    monkeypatch.setattr(interactive, "run_streaming", _run_streaming)
    result = interactive.cmd_run(
        MagicMock(),
        "hello",
        thread_id="generated-thread",
        show_thinking=False,
        dirs=SessionDirs(Workspace("/tmp/ws")),
        model="test-model",
        runtime_gateways=runtime_gateways,
        **cmd_kwargs,
    )
    return result, seen


def test_cmd_run_forwards_the_rubric_and_returns_the_verdict(monkeypatch):
    result, seen = _cmd_run_with_fake_stream(
        monkeypatch, verdict="max_iterations_reached", rubric="- a"
    )
    assert seen["rubric"] == "- a"
    assert result == "max_iterations_reached"


def test_cmd_run_without_a_rubric_tracks_nothing(monkeypatch):
    result, seen = _cmd_run_with_fake_stream(monkeypatch, verdict="satisfied")
    assert seen["rubric"] is None
    assert seen["on_stream_event"] is None
    assert result is None


def test_resolve_per_run_config_marks_only_a_graded_run():
    from EvoScientist.gateway.types import resolve_per_run_config

    marked = resolve_per_run_config("t1", None, rubric_run=True)
    assert marked["configurable"]["rubric_run"] == {"mode": "input"}
    assert "rubric_run" not in resolve_per_run_config("t1", None)["configurable"]


def test_input_mode_wins_over_a_client_marker_but_keeps_its_changes():
    from EvoScientist.gateway.types import resolve_per_run_config

    change = {"session": "s", "seq": 1, "sticky": "- a"}
    extra = {"rubric_run": {"mode": "thread", "changes": [change]}}
    marked = resolve_per_run_config("t1", extra, rubric_run=True)
    assert marked["configurable"]["rubric_run"] == {
        "mode": "input",
        "changes": [change],
    }
    unmarked = resolve_per_run_config("t1", extra)
    assert unmarked["configurable"]["rubric_run"]["mode"] == "thread"


async def test_langgraph_server_gateway_marks_a_graded_run():
    gateway, client = fake_server()

    await server_turn(
        gateway,
        rubric="- a",
        media=["/data/results.csv"],
        bg_processes={"p1": {"status": "success"}},
        notified_async_runs={"run-1": "task-1"},
    )

    (start,) = client.runs.starts
    (message,) = start["input"]["messages"]
    assert "/data/results.csv" in str(message["content"])
    assert start["input"]["rubric"] == "- a"
    assert start["input"]["bg_processes"] == {"p1": {"status": "success"}}
    assert start["input"]["notified_async_runs"] == {"run-1": "task-1"}
    assert start["config"]["configurable"]["rubric_run"] == {"mode": "input"}


def test_server_gateway_run_carries_the_retry_key(monkeypatch):
    """A -p --auto-mode run on the server gateway must bring its own tier."""
    import EvoScientist.EvoScientist as evo_mod
    from EvoScientist.backends import MODEL_RETRY_RUN_KEY
    from EvoScientist.config import EvoScientistConfig
    from EvoScientist.gateway import server as server_mod

    cfg = EvoScientistConfig(auto_mode=True, auto_mode_retry_wait_seconds=1800)
    monkeypatch.setattr(evo_mod, "_ensure_config", lambda: cfg)
    gateway = server_mod.LangGraphServerGateway.__new__(
        server_mod.LangGraphServerGateway
    )
    config = gateway._resolve_run_config("t1", None)
    assert config["configurable"][MODEL_RETRY_RUN_KEY] == {
        "unattended": True,
        "wait_budget_seconds": 1800,
    }


async def test_server_gateway_delete_missing_thread_stops_at_exact_lookup():
    threads = FakeLangGraphThreadsClient(threads=[])
    client = FakeLangGraphClient(threads)
    client.runs.list = AsyncMock()
    gateway = LangGraphServerGateway(
        thread_store=LangGraphServerThreadStore(client=client)
    )
    assert not await gateway.delete_thread("11111111-1111-1111-1111-111111111111")
    assert threads.deleted == threads.searches == []
    client.runs.list.assert_not_awaited()


async def test_server_gateway_delete_does_not_resolve_unique_prefix():
    thread_id = "11111111-1111-1111-1111-111111111111"
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": thread_id, "metadata": {"graph_id": DEFAULT_GRAPH_ID}}]
    )
    client = FakeLangGraphClient(threads)
    client.runs.list = AsyncMock(return_value=[])
    gateway = LangGraphServerGateway(
        thread_store=LangGraphServerThreadStore(client=client)
    )
    assert not await gateway.delete_thread(thread_id[:8])
    assert threads.deleted == threads.searches == []
    client.runs.list.assert_not_awaited()


async def test_failed_run_cancellation_prevents_unreported_server_delete():
    client = SimpleNamespace(
        runs=SimpleNamespace(
            list=AsyncMock(side_effect=RuntimeError("cancel unavailable"))
        ),
        threads=SimpleNamespace(delete=AsyncMock()),
    )
    store = LangGraphServerThreadStore(client=client)
    with pytest.raises(RuntimeError, match="cancel unavailable"):
        await store.delete_thread("11111111-1111-1111-1111-111111111111")
    client.threads.delete.assert_not_awaited()


async def test_cancel_many_failure_keeps_server_registry_for_retry():
    client = SimpleNamespace(
        runs=SimpleNamespace(
            list=AsyncMock(return_value=[{"run_id": "r1"}]),
            cancel_many=AsyncMock(side_effect=RuntimeError("cancel rejected")),
        ),
        threads=SimpleNamespace(delete=AsyncMock()),
    )
    store = LangGraphServerThreadStore(client=client)
    with pytest.raises(RuntimeError, match="cancel rejected"):
        await store.delete_thread("11111111-1111-1111-1111-111111111111")
    client.threads.delete.assert_not_awaited()


async def test_runs_ending_before_cancel_still_delete_the_thread():
    client = SimpleNamespace(
        runs=SimpleNamespace(
            list=AsyncMock(return_value=[{"run_id": "r1"}]),
            cancel_many=AsyncMock(side_effect=not_found()),
        ),
        threads=SimpleNamespace(delete=AsyncMock()),
    )
    assert await LangGraphServerThreadStore(client=client).delete_thread(
        "11111111-1111-1111-1111-111111111111"
    )
    client.runs.cancel_many.assert_awaited_once()
    client.threads.delete.assert_awaited_once()


async def test_thread_gone_before_cancel_still_attempts_delete_and_returns_false():
    client = SimpleNamespace(
        runs=SimpleNamespace(list=AsyncMock(side_effect=not_found())),
        threads=SimpleNamespace(delete=AsyncMock(side_effect=not_found())),
    )
    assert not await LangGraphServerThreadStore(client=client).delete_thread(
        "11111111-1111-1111-1111-111111111111"
    )
    client.threads.delete.assert_awaited_once()


async def test_cancel_list_not_found_does_not_hide_later_server_delete_error():
    error = RuntimeError("delete unavailable")
    client = SimpleNamespace(
        runs=SimpleNamespace(list=AsyncMock(side_effect=not_found())),
        threads=SimpleNamespace(delete=AsyncMock(side_effect=error)),
    )
    with pytest.raises(RuntimeError) as raised:
        await LangGraphServerThreadStore(client=client).delete_thread(
            "11111111-1111-1111-1111-111111111111"
        )
    assert raised.value is error
    client.threads.delete.assert_awaited_once()


async def test_server_gateway_delete_rejects_other_graph_before_cancellation():
    thread_id = "11111111-1111-1111-1111-111111111111"
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": thread_id, "metadata": {"graph_id": "other"}}]
    )
    client = FakeLangGraphClient(threads)
    client.runs.list = AsyncMock(return_value=[])
    gateway = LangGraphServerGateway(
        thread_store=LangGraphServerThreadStore(client=client)
    )
    assert not await gateway.delete_thread(thread_id)
    assert threads.deleted == threads.searches == []
    client.runs.list.assert_not_awaited()


async def test_server_gateway_delete_uses_explicit_graph_target():
    thread_id = "11111111-1111-1111-1111-111111111111"
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": thread_id, "metadata": {"graph_id": "custom"}}]
    )
    client = FakeLangGraphClient(threads)
    client.runs.list = AsyncMock(return_value=[])
    gateway = LangGraphServerGateway(
        thread_store=LangGraphServerThreadStore(client=client)
    )
    assert await gateway.delete_thread(thread_id, GraphTarget(graph_id="custom"))
    assert threads.deleted == [thread_id]
    assert threads.searches == []


class _RegistryBackedThreadsClient(FakeLangGraphThreadsClient):
    """Reads the state of a registered thread only, as the server does."""

    async def get_state(self, thread_id: str) -> dict[str, Any]:
        if all(thread["thread_id"] != thread_id for thread in self.threads):
            raise not_found()
        return await super().get_state(thread_id)


@pytest.mark.parametrize(
    ("stored", "stamp", "requested", "written"),
    [
        # Bound to /ws/a: a run for /ws/b is refused and must not relabel it.
        ("/ws/a", {"workspace_dir": "/ws/a"}, "/ws/b", "/ws/a"),
        # Labelled /ws/b by such a run before: the binding heals it.
        ("/ws/b", {"workspace_dir": "/ws/a"}, "/ws/a", "/ws/a"),
        # Not bound yet: it keeps the folders it was created with.
        ("/ws/a", {}, "/ws/b", "/ws/a"),
        # Its checkpoints exist, but the server does not know the thread yet.
        (None, {"workspace_dir": "/ws/a"}, "/ws/b", "/ws/a"),
    ],
    ids=["bound", "mislabelled", "unbound", "unregistered"],
)
async def test_server_gateway_refresh_writes_the_threads_binding(
    stored, stamp, requested, written
):
    row = {"thread_id": THREAD_ID, "metadata": {"workspace_dir": stored}}
    threads = _RegistryBackedThreadsClient(
        threads=[row] if stored else [],
        states={THREAD_ID: {"values": {}, "metadata": stamp}},
    )
    gateway, _ = fake_server(threads=threads)

    await server_turn(
        gateway,
        # The CLI sends its folders in the metadata too.
        metadata={"workspace_dir": requested, "model": "m"},
        target=GraphTarget(workspace_dir=requested),
    )

    (thread,) = threads.threads
    assert thread["metadata"]["workspace_dir"] == written
    assert thread["metadata"]["model"] == "m"


@pytest.mark.parametrize(
    ("stamp", "written"),
    [
        ({"workspace_dir": "/ws/a", "run_dir": "/ws/a/runs/z"}, "/ws/a/runs/z"),
        ({"workspace_dir": "/ws/a"}, None),
        ({}, "/ws/a/runs/x"),
    ],
    ids=["bound to a run", "bound to the workspace", "unbound"],
)
async def test_server_gateway_refresh_writes_the_bindings_run_folder(stamp, written):
    stored = {"workspace_dir": "/ws/a", "run_dir": "/ws/a/runs/x"}
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": THREAD_ID, "metadata": stored}],
        states={THREAD_ID: {"values": {}, "metadata": stamp}},
    )
    gateway, _ = fake_server(threads=threads)

    await server_turn(
        gateway,
        metadata={"workspace_dir": "/ws/a", "run_dir": "/ws/a/runs/y"},
        target=GraphTarget(workspace_dir="/ws/a", run_dir="/ws/a/runs/y"),
    )

    assert threads.threads[0]["metadata"]["run_dir"] == written
