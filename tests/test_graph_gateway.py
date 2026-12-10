"""Tests for the graph/thread gateway abstraction."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import typer
from langchain_core.messages import AIMessage, HumanMessage
from langgraph_sdk.errors import NotFoundError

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
    FakeGraphGateway,
    FakeLangGraphClient,
    FakeLangGraphThreadsClient,
    FakeLangGraphThreadStream,
    FakeThreadStore,
    _not_found_response,
    paused_thread_state,
)


@pytest.fixture(autouse=True)
def _fast_thread_replay_skip_timeouts(monkeypatch):
    """Keep the replay skip and the wait for a run off the wall clock.

    Production defaults stay in ``EvoScientist.gateway.server``; skip_replay
    and the status wait read them at call time.
    """
    monkeypatch.setattr("EvoScientist.gateway.server._REPLAY_QUIET_SECONDS", 0.01)
    monkeypatch.setattr("EvoScientist.gateway.server._REPLAY_FIRST_EVENT_SECONDS", 0.05)
    monkeypatch.setattr("EvoScientist.gateway.server._REPLAY_MAX_SECONDS", 0.5)
    # A turn that loses its stream waits for the run by its status.
    monkeypatch.setattr("EvoScientist.gateway.server._QUIET_POLL_SECONDS", 0.02)
    monkeypatch.setattr("EvoScientist.gateway.server._FINISHED_GRACE_SECONDS", 0.02)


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


async def test_local_gateway_get_process_status_reads_registry(monkeypatch):
    # Background processes launched by the in-process main graph live in this
    # process's registry, so get_process_status reads it directly.
    monkeypatch.setattr(
        "EvoScientist.background.poll_status", lambda process_id: "interrupted"
    )
    gateway = LocalGraphGateway()

    status = await gateway.get_process_status(GraphTarget(), "cli-thread", "proc-9")

    assert status == "interrupted"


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


@pytest.mark.parametrize("remote_status", ["running", "success", "error", "unknown"])
async def test_local_process_status_falls_back_to_dev_server(
    monkeypatch, remote_status
):
    client = MagicMock()
    client.http.get = AsyncMock(return_value={"status": remote_status})
    needs, scoped = _query_dev_server(monkeypatch, client)
    assert (
        await LocalGraphGateway().get_process_status(
            GraphTarget(), "thread", "remote-process"
        )
        == remote_status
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


@pytest.mark.parametrize("status", ["running", "success", "error", "interrupted"])
async def test_known_local_process_never_queries_server(monkeypatch, status):
    needs, scoped = _query_dev_server(monkeypatch, MagicMock())
    monkeypatch.setattr("EvoScientist.background.poll_status", lambda _: status)
    assert (
        await LocalGraphGateway().get_process_status(GraphTarget(), "thread", "process")
        == status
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
        )

    assert result == "gateway-ok"
    assert gateway.requests == [
        RunRequest(
            message="hello",
            thread_id="t1",
            metadata={"workspace_dir": "/tmp/ws"},
            target=GraphTarget(local_graph=agent, workspace_dir="/tmp/ws"),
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


def test_cmd_run_converts_stream_failure_to_controlled_exit(monkeypatch):
    from EvoScientist.cli import interactive

    runtime_gateways = RuntimeGateways(
        thread_store=FakeThreadStore(),
        graph_gateway=FakeGraphGateway(),
    )
    provider_error = RuntimeError("provider unavailable")
    monkeypatch.setattr(
        interactive,
        "run_streaming",
        MagicMock(side_effect=provider_error),
    )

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

    runtime_gateways = create_runtime_gateways(
        backend="langgraph_server",
        langgraph_client=client,
    )

    gateway = runtime_gateways.graph_gateway

    assert isinstance(runtime_gateways.thread_store, LangGraphServerThreadStore)
    assert isinstance(gateway, LangGraphServerGateway)
    assert gateway.thread_store is runtime_gateways.thread_store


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


async def test_langgraph_server_gateway_streams_root_protocol_events():
    stream = FakeLangGraphThreadStream(
        "abc12345",
        events=[
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {
                        "event": "content-block-delta",
                        "delta": {"type": "text-delta", "text": "hello"},
                    },
                },
            },
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {"event": "message-finish"},
                },
            },
        ],
    )
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(
            client=FakeLangGraphClient(threads),
        )
    )

    async def _collect():
        return [
            event
            async for event in gateway.stream_events(
                RunRequest(
                    message="hi",
                    thread_id="abc12345",
                    metadata={"workspace_dir": "/tmp/ws"},
                    target=GraphTarget(graph_id="writing-agent"),
                )
            )
        ]

    live_cfg = SimpleNamespace(
        model="live-model", provider="live-provider", recursion_limit=4242
    )
    with patch("EvoScientist.EvoScientist._ensure_config", return_value=live_cfg):
        events = await _collect()

    assert len(threads.created) == 1
    assert threads.created[0]["thread_id"] == "abc12345"
    created_metadata = threads.created[0]["metadata"]
    assert created_metadata["graph_id"] == "writing-agent"
    assert created_metadata["agent_name"] is None
    assert created_metadata["workspace_dir"] == "/tmp/ws"
    assert isinstance(created_metadata["updated_at"], str)
    # The refresh never writes the request's folders; this thread is unbound.
    assert threads.metadata_updates == [
        (
            "abc12345",
            {
                key: value
                for key, value in threads.created[0]["metadata"].items()
                if key != "workspace_dir"
            },
        )
    ]
    assert threads.stream_calls == [("abc12345", "writing-agent")]
    run_request_id = stream.run.starts[0]["metadata"].get(
        "_evoscientist_gateway_request_id"
    )
    assert isinstance(run_request_id, str)
    assert run_request_id
    assert stream.run.starts == [
        {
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
                    "thread_id": "abc12345",
                },
                "recursion_limit": 4242,
            },
            "metadata": {
                "workspace_dir": "/tmp/ws",
                "_evoscientist_gateway_request_id": run_request_id,
            },
        }
    ]
    assert events == [
        {"type": "text", "content": "hello"},
        {"type": "done", "content": "hello", "response": "hello"},
    ]


async def test_langgraph_server_gateway_forwards_configurable_extra():
    stream = FakeLangGraphThreadStream(
        "abc12345",
        events=[
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {
                        "event": "content-block-delta",
                        "delta": {"type": "text-delta", "text": "hello"},
                    },
                },
            },
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {"event": "message-finish"},
                },
            },
        ],
    )
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(
            client=FakeLangGraphClient(threads),
        )
    )

    async def _collect():
        return [
            event
            async for event in gateway.stream_events(
                RunRequest(
                    message="hi",
                    thread_id="abc12345",
                    configurable_extra={
                        "active_teams": ["code-agent"],
                        "custom_key": "custom_value",
                    },
                )
            )
        ]

    live_cfg = SimpleNamespace(
        model="live-model", provider="live-provider", recursion_limit=4242
    )
    with patch("EvoScientist.EvoScientist._ensure_config", return_value=live_cfg):
        events = await _collect()

    run_request_id = stream.run.starts[0]["metadata"].get(
        "_evoscientist_gateway_request_id"
    )
    assert isinstance(run_request_id, str)
    assert run_request_id
    assert stream.run.starts == [
        {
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
                    "active_teams": ["code-agent"],
                    "custom_key": "custom_value",
                    "thread_id": "abc12345",
                },
                "recursion_limit": 4242,
            },
            "metadata": {"_evoscientist_gateway_request_id": run_request_id},
        }
    ]
    assert events == [
        {"type": "text", "content": "hello"},
        {"type": "done", "content": "hello", "response": "hello"},
    ]


class _RecordingSessionEvents:
    """SessionEvents double recording middleware-event dispatches."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def on_tool_selection_started(self, total_tools: int) -> None:
        self.calls.append(("started", total_tools))

    def on_tool_selection(self, selected, total_tools: int) -> None:
        self.calls.append(("selection", list(selected), total_tools))

    def on_tool_selection_ended(self) -> None:
        self.calls.append(("ended",))

    def emit_fallback_notice(self, text: str, style: str = "yellow") -> None:
        self.calls.append(("fallback", text, style))


def _custom_stream_event(payload: object) -> dict:
    return {"method": "custom", "params": {"data": payload}}


async def test_langgraph_server_gateway_delivers_custom_middleware_events():
    """Tagged middleware payloads on the ``custom`` channel reach the
    gateway's ``events`` sink — the delivery path for server-side
    tool-selection / fallback narration (StreamBroadcastSink mirror)."""
    stream = FakeLangGraphThreadStream(
        "abc12345",
        events=[
            _custom_stream_event(
                {
                    "evoscientist": {
                        "kind": "tool_selection_started",
                        "total_tools": 9,
                    }
                }
            ),
            _custom_stream_event(
                {
                    "evoscientist": {
                        "kind": "tool_selection",
                        "selected": ["read_file"],
                        "total_tools": 9,
                    }
                }
            ),
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {
                        "event": "content-block-delta",
                        "delta": {"type": "text-delta", "text": "hello"},
                    },
                },
            },
            _custom_stream_event(
                {
                    "evoscientist": {
                        "kind": "fallback_notice",
                        "text": "fb",
                        "style": "red",
                    }
                }
            ),
            _custom_stream_event({"evoscientist": {"kind": "tool_selection_ended"}}),
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {"event": "message-finish"},
                },
            },
        ],
    )
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    # Real session sink: fallback renders via the callback; tool-selection
    # writes are only recorded, and the gateway must poll the read side and
    # emit a tool_selection event (frontends render that event type on both
    # backends).
    fallback_lines: list[tuple[str, str]] = []
    from EvoScientist.stream.sink import SessionEventSink

    sink = SessionEventSink(
        fallback_display=lambda text, style: fallback_lines.append((text, style))
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads)),
        events=sink,
    )

    events = [
        event
        async for event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        )
    ]

    # Fallback notice rendered via the sink's display callback...
    assert fallback_lines == [("fb", "red")]
    # ...and the pending tool selection was polled off the read side and
    # yielded as a stream event in the same shape the local path emits.
    assert {
        "type": "tool_selection",
        "tools": ["read_file"],
    } in events
    # The selection is decided before the model produces text, so its
    # event must reach the stream before the first text delta.
    tool_selection_idx = events.index(
        {"type": "tool_selection", "tools": ["read_file"]}
    )
    first_text_idx = next(i for i, e in enumerate(events) if e["type"] == "text")
    assert tool_selection_idx < first_text_idx
    # Normal graph events unaffected.
    assert [e["type"] for e in events if e["type"] != "tool_selection"] == [
        "text",
        "done",
    ]


async def test_langgraph_server_gateway_ignores_untagged_custom_events():
    """Custom-channel traffic without the middleware tag is not ours — it
    must be ignored, and malformed tagged payloads degrade to silence
    instead of failing the run."""
    stream = FakeLangGraphThreadStream(
        "abc12345",
        events=[
            _custom_stream_event({"someone_else": {"kind": "tool_selection_started"}}),
            _custom_stream_event({"evoscientist": {"kind": "tool_selection_started"}}),
            _custom_stream_event(
                {"evoscientist": {"kind": "tool_selection", "selected": "not-a-list"}}
            ),
            _custom_stream_event({"evoscientist": {"kind": "unknown_kind"}}),
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {"event": "message-finish"},
                },
            },
        ],
    )
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    sink = _RecordingSessionEvents()
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads)),
        events=sink,
    )

    events = [
        event
        async for event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        )
    ]

    # Untagged traffic, missing fields (started without total_tools),
    # wrong-typed fields (selected not a list), and unknown kinds all
    # degrade to silence — nothing dispatches, run completes.
    assert sink.calls == []
    assert events[-1]["type"] == "done"


async def test_langgraph_server_gateway_custom_events_dropped_headless():
    """``events=None`` (headless single-shot) must drop custom payloads
    silently — no crash, run completes."""
    stream = FakeLangGraphThreadStream(
        "abc12345",
        events=[
            _custom_stream_event(
                {"evoscientist": {"kind": "tool_selection_started", "total_tools": 1}}
            ),
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {"event": "message-finish"},
                },
            },
        ],
    )
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads)),
    )

    events = [
        event
        async for event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        )
    ]

    assert events[-1]["type"] == "done"


def test_runtime_gateways_attach_events_to_server_backend():
    threads = FakeLangGraphThreadsClient()
    client = FakeLangGraphClient(threads)
    sink = _RecordingSessionEvents()

    runtime_gateways = create_runtime_gateways(
        backend="langgraph_server",
        langgraph_client=client,
        events=sink,
    )

    assert runtime_gateways.graph_gateway.events is sink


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


def test_resolve_per_run_config_hitl_suppression_server():
    from EvoScientist.gateway.types import resolve_per_run_config

    run_config = resolve_per_run_config(
        "t1", None, per_run_overrides={"model": "m"}, hitl_suppressed=True
    )
    assert run_config["configurable"]["hitl_suppressed"] is True
    assert run_config["configurable"]["model"] == "m"


def test_resolve_per_run_config_attended_run_writes_false():
    """Every gateway run writes the key; an attended run writes it False, so a
    gateway run's arming is fixed by its own config and never falls back to the
    serving process's auto_approve on an absent key."""
    from EvoScientist.gateway.types import resolve_per_run_config

    run_config = resolve_per_run_config("t1", None, hitl_suppressed=False)
    assert run_config["configurable"]["hitl_suppressed"] is False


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


async def test_server_gateway_resolves_per_run_overrides_from_live_session_config():
    """The gateway reads the live session config and forwards model/provider
    per run; an invalid recursion_limit is filtered out."""
    cfg = SimpleNamespace(model="m", provider="p", recursion_limit=0)
    stream = FakeLangGraphThreadStream("abc12345", events=[])
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "abc12345", "metadata": {"graph_id": "EvoScientist"}}],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )
    with patch("EvoScientist.EvoScientist._ensure_config", return_value=cfg):
        async for _event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        ):
            pass

    (start,) = stream.run.starts
    assert start["config"]["configurable"]["model"] == "m"
    assert start["config"]["configurable"]["model_provider"] == "p"
    assert start["config"]["configurable"]["thread_id"] == "abc12345"
    assert "recursion_limit" not in start["config"]


async def test_server_gateway_forwards_valid_recursion_limit_per_run():
    cfg = SimpleNamespace(model="m", provider="p", recursion_limit=100)
    stream = FakeLangGraphThreadStream("abc12345", events=[])
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "abc12345", "metadata": {"graph_id": "EvoScientist"}}],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )
    with patch("EvoScientist.EvoScientist._ensure_config", return_value=cfg):
        async for _event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        ):
            pass

    (start,) = stream.run.starts
    assert start["config"]["recursion_limit"] == 100


@pytest.mark.parametrize("resume", [False, True], ids=["new-message", "resume"])
async def test_server_gateway_streams_on_target_workspace_assistant(resume):
    """A turn, a resume included, names its project by the target's workspace
    assistant and forwards its folders as a new message does."""
    from langgraph.types import Command

    from EvoScientist.langgraph_dev.assistants import workspace_assistant_id

    stream = FakeLangGraphThreadStream("abc12345", events=[])
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={
            "abc12345": paused_thread_state("interrupt-1") if resume else {"values": {}}
        },
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )
    message = (
        Command(resume={"interrupt-1": {"decisions": [{"type": "approve"}]}})
        if resume
        else "hi"
    )
    request = RunRequest(
        message=message,
        thread_id="abc12345",
        target=GraphTarget(workspace_dir="/ws", run_dir="/ws/runs/r1"),
    )
    async for _event in gateway.stream_events(request):
        pass

    assert threads.stream_calls == [
        ("abc12345", workspace_assistant_id("EvoScientist", "/ws"))
    ]
    (start,) = stream.run.responds if resume else stream.run.starts
    assert {
        key: start["config"]["configurable"].get(key)
        for key in ("workspace_dir", "run_dir")
    } == {"workspace_dir": "/ws", "run_dir": "/ws/runs/r1"}


async def test_server_gateway_target_without_workspace_runs_on_graph():
    stream = FakeLangGraphThreadStream("abc12345", events=[])
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )
    async for _event in gateway.stream_events(
        RunRequest(message="hi", thread_id="abc12345")
    ):
        pass

    assert threads.stream_calls == [("abc12345", "EvoScientist")]


@pytest.mark.parametrize("resume", [False, True])
async def test_metadata_refresh_failure_does_not_drop_turn(resume, caplog):
    from langgraph.types import Command

    stream = FakeLangGraphThreadStream("abc12345", events=[])
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": paused_thread_state("first") if resume else {"values": {}}},
        streams={"abc12345": stream},
    )
    threads.update = AsyncMock(side_effect=RuntimeError("metadata unavailable"))
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )
    message = (
        Command(resume={"first": {"decisions": [{"type": "approve"}]}})
        if resume
        else "hi"
    )
    events = [
        event
        async for event in gateway.stream_events(
            RunRequest(message=message, thread_id="abc12345")
        )
    ]
    assert events[-1]["type"] == "done"
    records = [r for r in caplog.records if r.name == "EvoScientist.gateway.server"]
    assert any(
        r.levelno == logging.WARNING and "abc12345" in r.getMessage() for r in records
    )
    assert len(threads.created) == 1
    if resume:
        assert [respond["input"] for respond in stream.run.responds] == [
            {"first": {"decisions": [{"type": "approve"}]}}
        ]
    else:
        assert stream.run.starts[0]["input"] == {
            "messages": [{"role": "user", "content": "hi"}],
            "goal_request": None,
        }


async def test_metadata_best_effort_does_not_swallow_thread_registration_failure():
    """Guard against a future over-wide try that swallows registration errors."""
    stream = FakeLangGraphThreadStream("thread", events=[])
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"thread": {"values": {}}},
        streams={"thread": stream},
    )
    threads.create = AsyncMock(side_effect=RuntimeError("registration failed"))
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )
    with pytest.raises(RuntimeError, match="registration failed"):
        async for _ in gateway.stream_events(
            RunRequest(message="hi", thread_id="thread")
        ):
            pass
    assert stream.run.starts == []


@pytest.mark.parametrize("resume", [False, True], ids=["new-message", "resume"])
async def test_metadata_refresh_carries_the_model_of_each_turn(resume):
    """Every turn refreshes the metadata, not only the one that registers the thread."""
    from langgraph.types import Command

    stream = FakeLangGraphThreadStream("abc12345", events=[])
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )

    async for _event in gateway.stream_events(
        RunRequest(message="hi", thread_id="abc12345", metadata={"model": "model-a"})
    ):
        pass
    if resume:
        threads.states["abc12345"] = paused_thread_state("first")
    second = (
        Command(resume={"first": {"decisions": [{"type": "approve"}]}})
        if resume
        else "again"
    )
    async for _event in gateway.stream_events(
        RunRequest(message=second, thread_id="abc12345", metadata={"model": "model-b"})
    ):
        pass

    assert len(threads.created) == 1
    assert [
        (thread_id, metadata["model"])
        for thread_id, metadata in threads.metadata_updates
    ] == [("abc12345", "model-a"), ("abc12345", "model-b")]
    assert threads.threads[0]["metadata"]["model"] == "model-b"
    if resume:
        assert len(stream.run.starts) == 1
        (second_run,) = stream.run.responds
        assert second_run["input"] == {"first": {"decisions": [{"type": "approve"}]}}
    else:
        assert len(stream.run.starts) == 2
        second_run = stream.run.starts[1]
    # The resumed run carries this turn's metadata like a new-message run.
    assert second_run["metadata"]["model"] == "model-b"


async def test_server_gateway_suppresses_hitl_for_auto_mode_session():
    """The gateway derives the run's HITL suppression from the live session
    config's auto_mode and forwards it per run."""
    cfg = SimpleNamespace(model="m", provider="p", auto_mode=True)
    stream = FakeLangGraphThreadStream("abc12345", events=[])
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "abc12345", "metadata": {"graph_id": "EvoScientist"}}],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )
    with patch("EvoScientist.EvoScientist._ensure_config", return_value=cfg):
        async for _event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        ):
            pass

    (start,) = stream.run.starts
    assert start["config"]["configurable"]["hitl_suppressed"] is True


async def test_server_gateway_never_forwards_the_session_grant():
    """A keyed fresh run on a thread parked at a declined approval would run the
    declined batch on the server, so this gateway drops the key from every run."""
    cfg = SimpleNamespace(model="m", provider="p", auto_mode=False, auto_approve=False)
    stream = FakeLangGraphThreadStream("abc12345", events=[])
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "abc12345", "metadata": {"graph_id": "EvoScientist"}}],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )
    with patch("EvoScientist.EvoScientist._ensure_config", return_value=cfg):
        async for _event in gateway.stream_events(
            RunRequest(
                message="hi",
                thread_id="abc12345",
                configurable_extra={
                    "hitl_approve_all": True,
                    "active_teams": ["reviewer"],
                },
            )
        ):
            pass

    (start,) = stream.run.starts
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


async def test_langgraph_server_gateway_warns_on_pre_run_state_fetch_failure(
    caplog: pytest.LogCaptureFixture,
):
    class _StateErrorThreadsClient(FakeLangGraphThreadsClient):
        async def get_state(self, thread_id: str) -> dict[str, Any]:
            raise RuntimeError("connection reset")

    stream = FakeLangGraphThreadStream(
        "abc12345",
        events=[
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {
                        "event": "content-block-delta",
                        "delta": {"type": "text-delta", "text": "hello"},
                    },
                },
            },
            {
                "method": "messages",
                "params": {"namespace": [], "data": {"event": "message-finish"}},
            },
        ],
    )
    threads = _StateErrorThreadsClient(
        threads=[],
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(
            client=FakeLangGraphClient(threads),
        )
    )

    with caplog.at_level("WARNING", logger="EvoScientist.gateway.server"):
        events = [
            event
            async for event in gateway.stream_events(
                RunRequest(message="hi", thread_id="abc12345")
            )
        ]

    assert any(
        "value-message processing disabled" in record.message
        and "abc12345" in record.message
        for record in caplog.records
    )
    assert events == [
        {"type": "text", "content": "hello"},
        {"type": "done", "content": "hello", "response": "hello"},
    ]


_OLD_AI = {"type": "ai", "content": "old", "id": "old-ai"}
_HUMAN = {"type": "human", "content": "hi", "id": "human-1"}
_NEW_AI = {"type": "ai", "content": "new", "id": "new-ai"}


def _repair_updates(thread_id: str) -> list[tuple[str, None, str]]:
    """The repair of a thread parked with no unanswered call: an end that
    commits finished writes, no patch, then the closing end."""
    return [(thread_id, None, "__end__"), (thread_id, None, "__end__")]


def _value_snapshot(
    messages: list[dict[str, object]],
    *,
    namespace: list[str] | None = None,
) -> dict[str, object]:
    return {
        "method": "values",
        "params": {
            "namespace": namespace or [],
            "data": {"messages": messages},
        },
    }


def _root_text_delta(text: str) -> dict[str, object]:
    return {
        "method": "messages",
        "params": {
            "namespace": [],
            "data": {
                "event": "content-block-delta",
                "delta": {"type": "text-delta", "text": text},
            },
        },
    }


def _root_message_finish() -> dict[str, object]:
    return {
        "method": "messages",
        "params": {"namespace": [], "data": {"event": "message-finish"}},
    }


async def _collect_server_gateway_stream(
    events: list[dict[str, object]],
    *,
    state_messages: list[dict[str, object]] | None = None,
) -> list[dict[str, Any]]:
    stream = FakeLangGraphThreadStream("abc12345", events=events)
    state_values: dict[str, object] = {}
    if state_messages is not None:
        state_values["messages"] = state_messages
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": state_values}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(
            client=FakeLangGraphClient(threads),
        )
    )

    async def _collect():
        return [
            event
            async for event in gateway.stream_events(
                RunRequest(message="hi", thread_id="abc12345")
            )
        ]

    return await _collect()


async def test_langgraph_server_gateway_streams_value_message_snapshots():
    events = await _collect_server_gateway_stream(
        [
            _value_snapshot([_OLD_AI, _HUMAN]),
            _value_snapshot([_OLD_AI, _HUMAN, _NEW_AI]),
        ],
        state_messages=[_OLD_AI],
    )

    assert events == [
        {"type": "text", "content": "new"},
        {"type": "done", "content": "new", "response": "new"},
    ]


async def test_langgraph_server_gateway_registers_thread_before_state_read():
    """A thread missing from the registry must not replay prior turns (#490).

    Checkpoints can exist while the server's thread registry lacks the
    thread (local backend + dev server share one checkpointer), so the
    pre-run state read only succeeds after registration. Without the early
    ensure, the read fails with NotFoundError, the suppression baselines
    stay empty, and the first values snapshot re-emits prior messages.
    """

    class _RegistryBackedStateThreadsClient(FakeLangGraphThreadsClient):
        async def get_state(self, thread_id: str) -> dict[str, Any]:
            from langgraph_sdk.errors import NotFoundError

            if all(thread.get("thread_id") != thread_id for thread in self.threads):
                raise NotFoundError(
                    "not found", response=_not_found_response(), body=None
                )
            return await super().get_state(thread_id)

    stream = FakeLangGraphThreadStream(
        "abc12345",
        events=[_value_snapshot([_OLD_AI, _HUMAN, _NEW_AI])],
    )
    threads = _RegistryBackedStateThreadsClient(
        threads=[],
        states={"abc12345": {"values": {"messages": [_OLD_AI]}}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(
            client=FakeLangGraphClient(threads),
        )
    )

    create_calls = 0
    original_create = threads.create

    async def _counting_create(**kwargs):
        nonlocal create_calls
        create_calls += 1
        return await original_create(**kwargs)

    threads.create = _counting_create

    events = [
        event
        async for event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        )
    ]

    # One create: the pre-run ensure. The start/resume path must not
    # repeat it once registration succeeded. The state read happens
    # after that create, which is what lets the old turn be suppressed.
    assert create_calls == 1
    assert len(threads.created) == 1
    assert threads.state_gets
    assert events == [
        {"type": "text", "content": "new"},
        {"type": "done", "content": "new", "response": "new"},
    ]


async def test_langgraph_server_gateway_values_do_not_duplicate_message_stream():
    events = await _collect_server_gateway_stream(
        [
            _root_text_delta("new"),
            _root_message_finish(),
            _value_snapshot([_OLD_AI, _HUMAN, _NEW_AI]),
        ],
        state_messages=[_OLD_AI],
    )

    assert events == [
        {"type": "text", "content": "new"},
        {"type": "done", "content": "new", "response": "new"},
    ]


async def test_langgraph_server_gateway_ignores_non_root_value_messages():
    events = await _collect_server_gateway_stream(
        [
            _value_snapshot(
                [{"type": "ai", "content": "subagent text", "id": "subagent-ai"}],
                namespace=["research:task-1"],
            )
        ],
    )

    assert not any(event.get("type") == "text" for event in events)
    assert events[-1] == {"type": "done", "content": "", "response": ""}


async def test_langgraph_server_gateway_emits_state_interrupt_before_done():
    # Pause on the new-message path seen only as a root ``interrupted``: no
    # envelope carries the prompt, so it comes from thread state.
    stream = FakeLangGraphThreadStream(
        "abc12345",
        events=[
            {
                "method": "lifecycle",
                "params": {"namespace": [], "data": {"event": "running"}},
                "event_id": "synth:run-1:lc::running",
            },
            {
                "method": "lifecycle",
                "params": {"namespace": [], "data": {"event": "interrupted"}},
                "event_id": "synth:run-1:lc::interrupted",
            },
        ],
        stay_open=True,
    )
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={
            "abc12345": {
                "values": {},
                "interrupts": [
                    {
                        "id": "interrupt-1",
                        "value": {
                            "action_requests": [
                                {
                                    "name": "execute",
                                    "args": {"command": "echo hello"},
                                    "id": "tool-1",
                                }
                            ],
                            "review_configs": [
                                {
                                    "action_name": "execute",
                                    "allowed_decisions": ["approve", "reject"],
                                }
                            ],
                        },
                    }
                ],
            }
        },
        streams={"abc12345": stream},
        paused_by_run=True,
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(
            client=FakeLangGraphClient(threads),
        )
    )

    async def _collect():
        return [
            event
            async for event in gateway.stream_events(
                RunRequest(message="hi", thread_id="abc12345")
            )
        ]

    events = await _collect()

    assert events == [
        {
            "type": "interrupt",
            "interrupt_id": "interrupt-1",
            "action_requests": [
                {
                    "name": "execute",
                    "args": {"command": "echo hello"},
                    "id": "tool-1",
                }
            ],
            "review_configs": [
                {
                    "action_name": "execute",
                    "allowed_decisions": ["approve", "reject"],
                }
            ],
        },
        {"type": "done", "content": "", "response": ""},
    ]


def test_the_server_tracker_does_not_call_a_child_paused_when_the_stream_stops():
    """A child that is still open when the stream ends gets an end event, and
    nothing says that it paused."""
    from EvoScientist.gateway.server import _ServerSubagentTracker
    from EvoScientist.stream.emitter import StreamEventEmitter
    from EvoScientist.stream.events import _SubagentRegistry

    tracker = _ServerSubagentTracker(
        emitter=StreamEventEmitter(), registry=_SubagentRegistry()
    )
    started = {
        "method": "lifecycle",
        "params": {"namespace": ["tools:task-1"], "data": {"event": "started"}},
    }
    events = [*tracker.process(started), *tracker.finish()]
    (end,) = [event for event in events if event["type"] == "subagent_end"]
    assert "paused" not in end


async def test_langgraph_server_gateway_streams_subagent_protocol_events():
    stream = FakeLangGraphThreadStream(
        "abc12345",
        events=[
            {
                "method": "lifecycle",
                "params": {
                    "namespace": ["data-analysis-agent:tool-1"],
                    "data": {"event": "started"},
                },
            },
            {
                "method": "messages",
                "params": {
                    "namespace": ["data-analysis-agent:tool-1"],
                    "data": {
                        "event": "content-block-delta",
                        "delta": {"type": "text-delta", "text": "sub text"},
                    },
                },
            },
            {
                "method": "lifecycle",
                "params": {
                    "namespace": ["data-analysis-agent:tool-1"],
                    "data": {"event": "completed"},
                },
            },
        ],
    )
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "abc12345", "metadata": {"graph_id": "EvoScientist"}}],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(
            client=FakeLangGraphClient(threads),
        )
    )

    async def _collect():
        return [
            event
            async for event in gateway.stream_events(
                RunRequest(message="hi", thread_id="abc12345")
            )
        ]

    events = await _collect()

    assert events == [
        {
            "type": "subagent_start",
            "name": "data-analysis-agent",
            "description": "",
            "instance_id": "data-analysis-agent:tool-1",
            "tool_call_id": "tool-1",
        },
        {
            "type": "subagent_text",
            "subagent": "data-analysis-agent",
            "content": "sub text",
            "instance_id": "data-analysis-agent:tool-1",
        },
        {
            "type": "subagent_end",
            "name": "data-analysis-agent",
            "instance_id": "data-analysis-agent:tool-1",
        },
        {"type": "done", "content": "", "response": ""},
    ]


async def test_langgraph_server_gateway_names_a_subagent_in_server_order():
    """A real server sends the child's input values before its lifecycle start
    and mirrors the task result to messages under ``tools:<call id>``."""
    child = ["tools:task-1"]
    mirror = ["tools:call-1"]
    events = await _collect_server_gateway_stream(
        [
            _value_snapshot([], namespace=child),
            {
                "method": "lifecycle",
                "params": {
                    "namespace": child,
                    "data": {
                        "event": "started",
                        "graph_name": "code-agent",
                        "trigger_call_id": "task-1",
                        "cause": {"type": "toolCall", "tool_call_id": "call-1"},
                    },
                },
            },
            {
                "method": "messages",
                "params": {
                    "namespace": child,
                    "data": {
                        "event": "content-block-delta",
                        "delta": {"type": "text-delta", "text": "sub text"},
                    },
                },
            },
            {
                "method": "messages",
                "params": {
                    "namespace": mirror,
                    "data": {
                        "event": "message-start",
                        "role": "tool",
                        "tool_call_id": "call-1",
                    },
                },
            },
            {
                "method": "lifecycle",
                "params": {
                    "namespace": child,
                    "data": {"event": "completed"},
                },
            },
        ]
    )

    assert events == [
        {
            "type": "subagent_start",
            "name": "code-agent",
            "description": "",
            "instance_id": "tools:task-1",
            "tool_call_id": "call-1",
        },
        {
            "type": "subagent_text",
            "subagent": "code-agent",
            "content": "sub text",
            "instance_id": "tools:task-1",
        },
        {
            "type": "subagent_end",
            "name": "code-agent",
            "instance_id": "tools:task-1",
        },
        {"type": "done", "content": "", "response": ""},
    ]


def _resume_gateway(
    *interrupt_ids: str,
    interrupts: list[dict[str, Any]] | None = None,
    paused_by_run: bool = False,
) -> tuple[LangGraphServerGateway, FakeLangGraphThreadStream]:
    """A gateway on a thread paused at *interrupt_ids*; *interrupts* is the replay."""
    stream = FakeLangGraphThreadStream("abc12345", events=[], interrupts=interrupts)
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "abc12345", "metadata": {"graph_id": "EvoScientist"}}],
        states={"abc12345": paused_thread_state(*interrupt_ids)},
        streams={"abc12345": stream},
        paused_by_run=paused_by_run,
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )
    return gateway, stream


async def _resume(gateway: LangGraphServerGateway, request: RunRequest) -> list[dict]:
    return [event async for event in gateway.stream_events(request)]


async def test_langgraph_server_gateway_resumes_interrupt_with_thread_stream():
    from langgraph.types import Command

    gateway, stream = _resume_gateway("interrupt-1")

    events = await _resume(
        gateway,
        RunRequest(
            message=Command(resume={"interrupt-1": {"decisions": [{"allowed": True}]}}),
            thread_id="abc12345",
        ),
    )

    assert stream.run.starts == []
    (respond,) = stream.run.responds
    assert respond["input"] == {"interrupt-1": {"decisions": [{"allowed": True}]}}
    assert respond["namespace"] == []
    assert respond["metadata"]["_evoscientist_gateway_request_id"]
    assert events == [{"type": "done", "content": "", "response": ""}]


async def test_server_gateway_raises_when_the_server_refuses_the_answer():
    """A refused ``input.respond`` (an id answered meanwhile) comes back as an
    error envelope with a success status; the turn fails instead of waiting."""
    from langgraph.types import Command

    gateway, stream = _resume_gateway("interrupt-1")
    stream.run.respond_reply = {
        "type": "error",
        "id": 1,
        "error": "no_such_interrupt",
        "message": "Unknown or already-consumed interrupt: interrupt-1",
    }

    with pytest.raises(RuntimeError, match=r"refused the answer.*no_such_interrupt"):
        await _resume(
            gateway,
            RunRequest(
                message=Command(resume={"interrupt-1": {"decisions": []}}),
                thread_id="abc12345",
            ),
        )
    assert len(stream.run.responds) == 1
    assert stream.run.runs == []


@pytest.mark.parametrize("found", [True, False])
async def test_server_gateway_finds_the_resumed_run_by_request_id(found, monkeypatch):
    """The command's result has no run id: the run is found by its request id,
    among finished runs too, across pages."""
    monkeypatch.setattr("EvoScientist.gateway.server._RUN_LOOKUP_PAGE_SIZE", 2)
    gateway, stream = _resume_gateway("interrupt-1")
    key = "_evoscientist_gateway_request_id"
    stream.run.runs = [
        {
            "run_id": "ours",
            "status": "success",
            "metadata": {key: "ours" if found else "x"},
        },
        {"run_id": "older", "status": "success", "metadata": {key: "older"}},
        {"run_id": "newer", "status": "running", "metadata": {key: "newer"}},
        {"run_id": "newest", "status": "pending", "metadata": {}},
    ]

    run_id = await gateway._find_run_for_request("abc12345", "ours")

    assert run_id == ("ours" if found else None)


async def test_server_gateway_resume_carries_the_config_of_a_new_message_run():
    """#482: a resume runs with the same per-run config as a new message, read
    when the answer is sent: a ``/model`` switch made while the thread is
    parked reaches the resumed run."""
    from langgraph.types import Command

    gateway, stream = _resume_gateway("interrupt-1", paused_by_run=True)
    live_cfg = SimpleNamespace(
        model="live-model",
        provider="live-provider",
        recursion_limit=4242,
        auto_mode=True,
    )
    extra = {
        "active_teams": ["code-agent"],
        "rubric_run": {"mode": "thread"},
        "hitl_approve_all": True,
    }
    with patch("EvoScientist.EvoScientist._ensure_config", return_value=live_cfg):
        await _resume(
            gateway,
            RunRequest(message="hi", thread_id="abc12345", configurable_extra=extra),
        )
        # The session config is mutated in place, as ``/model`` does.
        live_cfg.model = "switched-model"
        await _resume(
            gateway,
            RunRequest(
                message=Command(
                    resume={"interrupt-1": {"decisions": [{"type": "approve"}]}}
                ),
                thread_id="abc12345",
                configurable_extra=extra,
            ),
        )

    new_message = stream.run.starts[0]["config"]
    resume = stream.run.responds[0]["config"]
    assert new_message["configurable"]["model"] == "live-model"
    assert resume["configurable"]["model"] == "switched-model"
    assert resume == {
        **new_message,
        "configurable": {**new_message["configurable"], "model": "switched-model"},
    }
    assert resume["recursion_limit"] == 4242
    assert {
        key: resume["configurable"].get(key)
        for key in (
            "model",
            "model_provider",
            "active_teams",
            "rubric_run",
            "hitl_suppressed",
            "hitl_approve_all",
        )
    } == {
        "model": "switched-model",
        "model_provider": "live-provider",
        "active_teams": ["code-agent"],
        "rubric_run": {"mode": "thread"},
        "hitl_suppressed": True,
        # The session grant stays off the server on a resume too.
        "hitl_approve_all": None,
    }
    assert "model_retry" in resume["configurable"]


async def test_server_gateway_resume_answers_the_pending_interrupt_not_a_replayed_one():
    """#706: a new stream replays answered interrupts too; thread state decides."""
    from langgraph.types import Command

    answer = {"answers": ["yes"], "status": "answered"}
    gateway, stream = _resume_gateway(
        "interrupt-2",
        interrupts=[{"interrupt_id": "answered-1"}, {"interrupt_id": "interrupt-2"}],
    )

    await _resume(
        gateway, RunRequest(message=Command(resume=answer), thread_id="abc12345")
    )

    assert [respond["input"] for respond in stream.run.responds] == [
        {"interrupt-2": answer}
    ]


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param({"decisions": [{"allowed": True}]}, id="approval"),
        pytest.param({"answers": ["yes"], "status": "answered"}, id="ask-user"),
    ],
)
@pytest.mark.parametrize(
    "pending", [[], ["interrupt-1"], ["interrupt-a", "interrupt-b"]]
)
async def test_langgraph_server_gateway_resume_sends_an_unlisted_keyed_answer_as_keyed(
    pending, answer
):
    """An answer keyed by an id the state does not list is not unwrapped onto
    the pending interrupt, whatever the answer's shape: it goes out keyed, and
    the server refuses a stale id."""
    from langgraph.types import Command

    gateway, stream = _resume_gateway(*pending)
    stream.run.respond_reply = {
        "type": "error",
        "id": 1,
        "error": "no_such_interrupt",
        "message": "Unknown or already-consumed interrupt: stale-interrupt",
    }

    with pytest.raises(RuntimeError, match=r"refused the answer.*no_such_interrupt"):
        await _resume(
            gateway,
            RunRequest(
                message=Command(resume={"stale-interrupt": answer}),
                thread_id="abc12345",
            ),
        )
    assert [respond["input"] for respond in stream.run.responds] == [
        {"stale-interrupt": answer}
    ]


async def test_server_gateway_resume_answers_a_subgraph_interrupt_state_does_not_list_yet():
    """Thread state lists a sub-graph's interrupt only once the sub-graph's
    other tasks finish; an answer keyed by the prompt's id is sent before
    that, and the server applies it."""
    from langgraph.types import Command

    answer = {"decisions": [{"type": "approve"}]}
    gateway, stream = _resume_gateway()

    await _resume(
        gateway,
        RunRequest(
            message=Command(resume={"interrupt-sub": answer}), thread_id="abc12345"
        ),
    )

    assert [respond["input"] for respond in stream.run.responds] == [
        {"interrupt-sub": answer}
    ]


async def test_langgraph_server_gateway_resume_answers_a_single_key_list_payload():
    """``{"answers": [...]}`` alone is single-key but not keyed by an id."""
    from langgraph.types import Command

    gateway, stream = _resume_gateway("interrupt-1")

    await _resume(
        gateway,
        RunRequest(message=Command(resume={"answers": ["yes"]}), thread_id="abc12345"),
    )

    assert [respond["input"] for respond in stream.run.responds] == [
        {"interrupt-1": {"answers": ["yes"]}}
    ]


async def test_langgraph_server_gateway_resume_keys_a_non_hitl_single_key_payload(
    caplog,
):
    """ask_user resumes ({"status": "cancelled"}) are single-key but keyed by
    their own schema, not the interrupt id: they answer the pending interrupt
    without a warning."""
    from langgraph.types import Command

    gateway, stream = _resume_gateway("interrupt-1")

    with caplog.at_level(logging.WARNING, logger="EvoScientist.gateway.server"):
        await _resume(
            gateway,
            RunRequest(
                message=Command(resume={"status": "cancelled"}),
                thread_id="abc12345",
            ),
        )

    assert [respond["input"] for respond in stream.run.responds] == [
        {"interrupt-1": {"status": "cancelled"}}
    ]
    assert not [r for r in caplog.records if r.name == "EvoScientist.gateway.server"]


async def test_langgraph_server_gateway_resume_matches_one_of_multiple_interrupts():
    from langgraph.types import Command

    gateway, stream = _resume_gateway("interrupt-a", "interrupt-b")

    await _resume(
        gateway,
        RunRequest(
            message=Command(resume={"interrupt-a": {"decisions": [{"allowed": True}]}}),
            thread_id="abc12345",
        ),
    )

    assert [respond["input"] for respond in stream.run.responds] == [
        {"interrupt-a": {"decisions": [{"allowed": True}]}}
    ]


_ID_A = "a" * 32
_ID_B = "b" * 32


@pytest.mark.parametrize(
    "pending",
    [
        pytest.param([], id="none-listed"),
        # Thread state lists a sub-graph's interrupt only once its other
        # tasks finish: the map was once passed whole as this id's answer.
        pytest.param([_ID_A], id="one-listed"),
        pytest.param([_ID_A, _ID_B], id="both-listed"),
    ],
)
async def test_server_gateway_resume_sends_several_answers_as_one_batch(pending):
    """#629: answers to several pauses of a stopped run go out as one
    ``input.respond`` batch, which the server merges into one resume."""
    from langgraph.types import Command

    approve = {"decisions": [{"type": "approve"}]}
    question = {"answers": ["yes"], "status": "answered"}
    gateway, stream = _resume_gateway(*pending)

    await _resume(
        gateway,
        RunRequest(
            message=Command(resume={_ID_A: approve, _ID_B: question}),
            thread_id="abc12345",
        ),
    )

    (respond,) = stream.run.responds
    assert respond["input"] == {_ID_A: approve, _ID_B: question}
    assert respond["namespace"] == [[], []]
    assert respond["metadata"]["_evoscientist_gateway_request_id"]
    assert respond["config"]["configurable"]


async def test_server_gateway_resume_refuses_a_map_mixing_ids_and_other_keys():
    """A mixed map is neither one id's answer nor a batch: nothing is sent."""
    from langgraph.types import Command

    gateway, stream = _resume_gateway(_ID_A)

    with pytest.raises(RuntimeError, match="other keys too"):
        await _resume(
            gateway,
            RunRequest(
                message=Command(resume={_ID_A: {"decisions": []}, "default": {}}),
                thread_id="abc12345",
            ),
        )
    assert stream.run.responds == []


async def test_langgraph_server_gateway_resume_raises_on_unkeyed_multiple_interrupts():
    from langgraph.types import Command

    gateway, stream = _resume_gateway("interrupt-a", "interrupt-b")

    with pytest.raises(RuntimeError, match="2 pending interrupts"):
        await _resume(
            gateway,
            RunRequest(
                message=Command(resume={"answers": ["yes"], "status": "answered"}),
                thread_id="abc12345",
            ),
        )
    assert stream.run.responds == []


async def test_server_gateway_resume_skips_a_state_interrupt_without_an_id():
    """Only interrupts with an ``id`` count as pending (``threads.get_state``
    shape; ``stream.interrupts`` uses ``interrupt_id``)."""
    from langgraph.types import Command

    gateway, stream = _resume_gateway("interrupt-1")
    state = gateway.thread_store.client.threads.states["abc12345"]
    state["interrupts"].insert(0, {"interrupt_id": "not-a-state-id", "value": {}})

    await _resume(
        gateway,
        RunRequest(
            message=Command(resume={"status": "cancelled"}), thread_id="abc12345"
        ),
    )

    assert [respond["input"] for respond in stream.run.responds] == [
        {"interrupt-1": {"status": "cancelled"}}
    ]


async def test_langgraph_server_gateway_resume_raises_on_no_interrupt():
    """An unkeyed answer on a thread with nothing pending has nothing to
    answer: the resume is refused before the command is sent."""
    from langgraph.types import Command

    gateway, stream = _resume_gateway(
        interrupts=[{"interrupt_id": "answered-1"}],
    )

    with pytest.raises(RuntimeError, match="no pending interrupt"):
        await _resume(
            gateway,
            RunRequest(
                message=Command(resume={"answers": ["yes"], "status": "answered"}),
                thread_id="abc12345",
            ),
        )
    assert stream.run.responds == []


async def test_langgraph_server_gateway_abort_during_subagent_does_not_raise():
    """aclose() mid-subagent must not raise RuntimeError from yields in finally."""
    stream = FakeLangGraphThreadStream(
        "abc12345",
        events=[
            {
                "method": "lifecycle",
                "params": {
                    "namespace": ["data-analysis-agent:tool-1"],
                    "data": {"event": "started"},
                },
            },
            {
                "method": "messages",
                "params": {
                    "namespace": ["data-analysis-agent:tool-1"],
                    "data": {
                        "event": "content-block-delta",
                        "delta": {"type": "text-delta", "text": "partial"},
                    },
                },
            },
        ],
    )
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    client = FakeLangGraphClient(threads)

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            pass

    client.runs = _FakeRunsClient()
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=client),
    )

    gen = gateway.stream_events(RunRequest(message="hi", thread_id="abc12345"))
    await gen.__anext__()
    # Consumer aborts while a subagent is still tracked
    await gen.aclose()


async def test_langgraph_server_gateway_clears_stuck_state_after_run_failure():
    class _FailingStream(FakeLangGraphThreadStream):
        async def _iter_events(self):
            for event in self.queued_events:
                yield event
            raise RuntimeError("provider connection lost")

    failing_stream = _FailingStream(
        "abc12345",
        events=[
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {
                        "event": "content-block-delta",
                        "delta": {"type": "text-delta", "text": "partial"},
                    },
                },
            },
        ],
    )
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={
            "abc12345": {
                "values": {},
                "next": ("model",),
            }
        },
        streams={"abc12345": failing_stream},
    )
    client = FakeLangGraphClient(threads)

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            pass

    client.runs = _FakeRunsClient()
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=client),
    )

    with pytest.raises(RuntimeError, match="provider connection lost"):
        async for _event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        ):
            pass

    assert threads.state_updates == [
        *_repair_updates("abc12345"),
    ]


async def test_server_gateway_failure_closes_unanswered_calls_in_sdk_state():
    """The state read through the Threads API holds dicts; the repair still
    keeps the finished call and closes the others with the interrupted result."""
    from EvoScientist.middleware.tool_history_repair import _INTERRUPTED_RESULT

    class _FailingStream(FakeLangGraphThreadStream):
        async def _iter_events(self):
            for event in self.queued_events:
                yield event
            raise RuntimeError("provider connection lost")

    calls = [
        {
            "name": "slow_edit",
            "args": {"path": p},
            "id": f"call_{i}",
            "type": "tool_call",
        }
        for i, p in enumerate(["a.py", "b.py", "c.py"], start=1)
    ]
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={
            "abc12345": {
                "values": {
                    "messages": [
                        {"type": "human", "content": "apply", "id": "h1"},
                        {"type": "ai", "content": "", "id": "a1", "tool_calls": calls},
                        {
                            "type": "tool",
                            "content": "edited a.py",
                            "tool_call_id": "call_1",
                            "id": "t1",
                        },
                    ]
                },
                "next": ("tools", "tools"),
            }
        },
        streams={"abc12345": _FailingStream("abc12345", events=[])},
    )
    client = FakeLangGraphClient(threads)

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            pass

    client.runs = _FakeRunsClient()
    gateway = LangGraphServerGateway(LangGraphServerThreadStore(client=client))

    with pytest.raises(RuntimeError, match="provider connection lost"):
        async for _event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        ):
            pass

    first, patch_update, last = threads.state_updates
    assert first == last == ("abc12345", None, "__end__")
    _, values, as_node = patch_update
    assert as_node == "tools"
    assert [(m.tool_call_id, m.status, m.content) for m in values["messages"]] == [
        ("call_2", "error", _INTERRUPTED_RESULT),
        ("call_3", "error", _INTERRUPTED_RESULT),
    ]


async def test_server_gateway_failure_on_a_deleted_thread_repairs_nothing(
    caplog: pytest.LogCaptureFixture,
):
    """A thread deleted (e.g. from the WebUI) while its turn fails is left be,
    without a WARNING."""
    states = {"abc12345": {"values": {}, "next": ("tools",)}}

    class _DeletedThenFailingStream(FakeLangGraphThreadStream):
        async def _iter_events(self):
            states.clear()
            raise RuntimeError("provider connection lost")
            yield  # pragma: no cover

    threads = FakeLangGraphThreadsClient(
        threads=[],
        states=states,
        streams={"abc12345": _DeletedThenFailingStream("abc12345", events=[])},
    )
    client = FakeLangGraphClient(threads)

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            pass

    client.runs = _FakeRunsClient()
    gateway = LangGraphServerGateway(LangGraphServerThreadStore(client=client))

    with caplog.at_level("WARNING"):
        with pytest.raises(RuntimeError, match="provider connection lost"):
            async for _event in gateway.stream_events(
                RunRequest(message="hi", thread_id="abc12345")
            ):
                pass

    assert threads.state_updates == []
    assert "repair" not in caplog.text
    assert "recover" not in caplog.text


def _run_lifecycle(phase: str, *, namespace=(), error=None) -> dict[str, Any]:
    data: dict[str, Any] = {"event": phase}
    if error is not None:
        data["error"] = error
    return {
        "method": "lifecycle",
        "params": {"namespace": list(namespace), "data": data},
    }


@pytest.mark.parametrize("hidden", [False, True], ids=["server-error", "hidden-error"])
@pytest.mark.parametrize(
    "other_run_active", [False, True], ids=["idle", "other-run-active"]
)
async def test_langgraph_server_gateway_reports_a_failed_server_run_as_an_error(
    hidden, other_run_active
):
    """A run that raises on the server ends the turn with an error, not done,
    without cancelling the run that has already ended; the thread is repaired
    unless another request's run is still active."""
    from EvoScientist.langgraph_dev.manager import RUNTIME

    server_error = "An internal error occurred" if hidden else "RuntimeError('boom')"
    expected = (
        f"Run failed on the server; the cause is in {RUNTIME.log_file}"
        if hidden
        else "Run failed: RuntimeError('boom')"
    )
    stream = FakeLangGraphThreadStream(
        "abc12345",
        events=[
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {
                        "event": "content-block-delta",
                        "delta": {"type": "text-delta", "text": "partial"},
                    },
                },
            },
            _run_lifecycle("failed", error=server_error),
        ],
    )
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}, "next": ("boom",)}},
        streams={"abc12345": stream},
    )
    client = FakeLangGraphClient(threads)
    cancel_calls: list[list[str]] = []

    class _EndedRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            if other_run_active and status == "running" and offset == 0:
                return [{"run_id": "other-run", "status": "running"}]
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            cancel_calls.append(list(run_ids))

    client.runs = _EndedRunsClient()
    gateway = LangGraphServerGateway(LangGraphServerThreadStore(client=client))

    events: list[dict[str, Any]] = []

    async def collect() -> None:
        async for event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        ):
            events.append(event)

    with pytest.raises(RuntimeError) as raised:
        await collect()

    assert str(raised.value) == expected
    types = [event["type"] for event in events]
    assert "done" not in types
    (error,) = [event for event in events if event["type"] == "error"]
    assert error["message"] == expected
    assert cancel_calls == []
    assert threads.state_updates == (
        [] if other_run_active else _repair_updates("abc12345")
    )


@pytest.mark.parametrize(
    "event",
    [
        _run_lifecycle("completed"),
        _run_lifecycle("failed", namespace=["research-agent:tool-1"], error="x"),
    ],
    ids=["root-completed", "subagent-failed"],
)
async def test_langgraph_server_gateway_finishes_normally_without_a_root_failure(
    event,
):
    """Only a root-namespace failure fails the turn: a completed run, or a
    sub-agent whose own run failed, still ends with done."""
    stream = FakeLangGraphThreadStream("abc12345", events=[event])
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )

    events = [
        event
        async for event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        )
    ]

    types = [event["type"] for event in events]
    assert types[-1] == "done"
    assert "error" not in types
    assert threads.state_updates == []


@pytest.mark.parametrize(
    "failure",
    [
        "registration",
        "input",
        "resume-validation",
        "non-resume-command",
        "unmatched-id-keyed",
        "wrong-hitl-id",
        "refused-unlisted-id",
        "start",
        "resume-start",
        "multi-resume-start",
    ],
)
async def test_state_repair_requires_this_request_to_attempt_a_run(
    monkeypatch, failure
):
    from langgraph.types import Command

    stream = FakeLangGraphThreadStream("thread", events=[])
    state: dict[str, Any] = {"values": {}, "next": ("model",)}
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"thread": state},
        streams={"thread": stream},
    )
    client = FakeLangGraphClient(threads)

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            pass

    client.runs = _FakeRunsClient()
    gateway = LangGraphServerGateway(LangGraphServerThreadStore(client=client))
    message = "hi"
    if failure == "registration":
        threads.create = AsyncMock(side_effect=RuntimeError("before run"))
    elif failure == "input":
        monkeypatch.setattr(
            "EvoScientist.gateway.server.build_agent_stream_input",
            AsyncMock(side_effect=RuntimeError("before run")),
        )
    elif failure == "resume-validation":
        message = Command(resume={"answer": "yes"})
    elif failure == "non-resume-command":
        message = Command(update={"configurable": {"model": "test"}})
    elif failure in {"unmatched-id-keyed", "wrong-hitl-id", "refused-unlisted-id"}:
        # An id the state does not list goes to the server, which refuses it
        # and starts no run; with nothing listed, a repair would clear ``next``.
        if failure != "refused-unlisted-id":
            state["interrupts"] = [{"id": "first"}]
        if failure == "unmatched-id-keyed":
            state["interrupts"].append({"id": "second"})
        message = Command(resume={"wrong": {"decisions": [{"type": "approve"}]}})
        stream.run.respond_reply = {
            "type": "error",
            "id": 1,
            "error": "no_such_interrupt",
            "message": "Unknown or already-consumed interrupt: wrong",
        }
    elif failure == "start":
        stream.run.start = AsyncMock(side_effect=RuntimeError("start attempted"))
    else:
        state["interrupts"] = [{"id": "first"}]
        if failure == "multi-resume-start":
            state["interrupts"].append({"id": "second"})
        message = Command(resume={"first": {"decisions": [{"type": "approve"}]}})

        async def resume_then_fail(params):
            # The resumed run consumed the pause, then failed mid-step.
            state.pop("interrupts")
            raise RuntimeError("start attempted")

        stream.run.respond_command = resume_then_fail
    with pytest.raises(RuntimeError):
        async for _ in gateway.stream_events(
            RunRequest(message=message, thread_id="thread")
        ):
            pass
    expected = (
        _repair_updates("thread")
        if failure in {"start", "resume-start", "multi-resume-start"}
        else []
    )
    assert threads.state_updates == expected


async def test_langgraph_server_gateway_repairs_state_when_consumer_closes_after_error_event():
    """A consumer that stops iterating once it has the error event triggers
    GeneratorExit at the yield - the repair must already have run."""

    class _FailingStream(FakeLangGraphThreadStream):
        async def _iter_events(self):
            for event in self.queued_events:
                yield event
            raise RuntimeError("provider connection lost")

    failing_stream = _FailingStream(
        "abc12345",
        events=[],
    )
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={
            "abc12345": {
                "values": {},
                "next": ("model",),
            }
        },
        streams={"abc12345": failing_stream},
    )
    client = FakeLangGraphClient(threads)

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            pass

    client.runs = _FakeRunsClient()
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=client),
    )

    gen = gateway.stream_events(RunRequest(message="hi", thread_id="abc12345"))
    async for event in gen:
        assert event["type"] == "error"
        break  # consumer abandons the generator after the error event
    await gen.aclose()

    assert threads.state_updates == [
        *_repair_updates("abc12345"),
    ]


async def test_langgraph_server_gateway_preserves_hitl_interrupt_after_run_failure():
    class _FailingStream(FakeLangGraphThreadStream):
        async def _iter_events(self):
            for event in self.queued_events:
                yield event
            raise RuntimeError("provider connection lost")

    failing_stream = _FailingStream(
        "abc12345",
        events=[
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {
                        "event": "content-block-delta",
                        "delta": {"type": "text-delta", "text": "partial"},
                    },
                },
            },
        ],
    )
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={
            "abc12345": {
                "values": {},
                "next": ("model",),
                "interrupts": [
                    {"id": "hitl-interrupt-1", "value": None},
                ],
            }
        },
        streams={"abc12345": failing_stream},
        paused_by_run=True,
    )
    client = FakeLangGraphClient(threads)

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            pass

    client.runs = _FakeRunsClient()
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=client),
    )

    with pytest.raises(RuntimeError, match="provider connection lost"):
        async for _event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        ):
            pass

    assert threads.state_gets.count("abc12345") >= 2
    assert threads.state_updates == []


async def test_langgraph_server_gateway_repair_swallows_update_state_failure(
    caplog: pytest.LogCaptureFixture,
):
    class _FailingStream(FakeLangGraphThreadStream):
        async def _iter_events(self):
            for event in self.queued_events:
                yield event
            raise RuntimeError("provider connection lost")

    failing_stream = _FailingStream(
        "abc12345",
        events=[
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {
                        "event": "content-block-delta",
                        "delta": {"type": "text-delta", "text": "partial"},
                    },
                },
            },
        ],
    )

    class _FailingUpdateThreadsClient(FakeLangGraphThreadsClient):
        async def update_state(self, thread_id, values, *, as_node=None):
            raise RuntimeError("repair-time connection reset")

    threads = _FailingUpdateThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}, "next": ("model",)}},
        streams={"abc12345": failing_stream},
    )
    client = FakeLangGraphClient(threads)

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            pass

    client.runs = _FakeRunsClient()
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=client),
    )

    with caplog.at_level("WARNING", logger="EvoScientist.stream.events"):
        with pytest.raises(RuntimeError, match="provider connection lost"):
            async for _event in gateway.stream_events(
                RunRequest(message="hi", thread_id="abc12345")
            ):
                pass

    assert any(
        "Could not recover interrupted graph state" in record.message
        for record in caplog.records
    )


async def test_langgraph_server_gateway_cancels_only_its_run_on_consumer_abort():
    stream = FakeLangGraphThreadStream(
        "abc12345",
        events=[
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {
                        "event": "content-block-delta",
                        "delta": {"type": "text-delta", "text": "partial"},
                    },
                },
            },
        ],
    )
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    client = FakeLangGraphClient(threads)

    cancel_calls: list[tuple[str, list[str]]] = []

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            if status == "running":
                return [
                    {"run_id": "run-1", "status": "running"},
                    {"run_id": "other-run", "status": "running"},
                ]
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            cancel_calls.append((thread_id, list(run_ids)))

    client.runs = _FakeRunsClient()

    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=client),
    )

    gen = gateway.stream_events(RunRequest(message="hi", thread_id="abc12345"))
    await gen.__anext__()
    await gen.aclose()

    assert cancel_calls == [("abc12345", ["run-1"])]


_PAUSE_VALUE = {
    "action_requests": [{"name": "execute", "args": {"command": "ls"}, "id": "t-1"}],
    "review_configs": [{"action_name": "execute", "allowed_decisions": ["approve"]}],
}
_RESUME_DECISIONS = {"decisions": [{"type": "approve"}]}


_ROOT_PAUSES = {
    "input.requested": {
        "method": "input.requested",
        "params": {
            "namespace": [],
            "data": {"interrupt_id": "interrupt-2", "payload": _PAUSE_VALUE},
        },
        "event_id": "2-0",
    },
    "interrupted": {
        "method": "lifecycle",
        "params": {"namespace": [], "data": {"event": "interrupted"}},
        "event_id": "2-0",
    },
}


@pytest.mark.parametrize("resume", [False, True], ids=["new-message", "resume"])
@pytest.mark.parametrize(
    "pause",
    [
        # The envelope's prompt is emitted inside the loop, before the run is
        # marked completed: only the ``emitted_interrupt`` gate keeps it.
        "input.requested",
        # A pause with no prompt in its envelope is read from state after the
        # loop, once the run is marked completed: this case pins that ordering.
        "interrupted",
    ],
)
async def test_server_gateway_does_not_cancel_a_run_paused_at_an_interrupt(
    resume, pause
):
    """A consumer that stops at the interrupt event must leave the paused run alone."""
    from langgraph.types import Command

    stream = FakeLangGraphThreadStream("abc12345", events=[_ROOT_PAUSES[pause]])
    # The ``interrupted`` cases read the pause from here.
    paused_at_2 = [{"id": "interrupt-2", "value": _PAUSE_VALUE}]
    state = {"values": {}, "next": ("tools",), "interrupts": paused_at_2}
    if resume:
        state["interrupts"] = [{"id": "interrupt-1"}]
        respond = stream.run.respond_command

        async def respond_and_pause(params):
            # The resumed run pauses again on a new interrupt.
            reply = await respond(params)
            state["interrupts"] = paused_at_2
            return reply

        stream.run.respond_command = respond_and_pause
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "abc12345", "metadata": {"graph_id": "EvoScientist"}}],
        states={"abc12345": state},
        streams={"abc12345": stream},
        paused_by_run=not resume,
    )
    client = FakeLangGraphClient(threads)
    gateway = LangGraphServerGateway(LangGraphServerThreadStore(client=client))
    message = Command(resume={"interrupt-1": _RESUME_DECISIONS}) if resume else "hi"

    gen = gateway.stream_events(RunRequest(message=message, thread_id="abc12345"))
    interrupt = None
    async for event in gen:
        if event["type"] == "interrupt":
            interrupt = event
            break
    await gen.aclose()

    assert interrupt is not None
    assert interrupt["interrupt_id"] == "interrupt-2"
    # The finally would cancel the run by its id if the gate let it.
    assert client.runs.cancelled == []


@pytest.mark.parametrize("ours_active", [True, False], ids=["active", "finished"])
async def test_server_gateway_cancels_a_resume_without_run_id_by_its_request_id(
    ours_active, monkeypatch
):
    """A resume whose command reply was lost is found by its request id, not
    confused with another client's identical approval."""
    from langgraph.types import Command

    stream = FakeLangGraphThreadStream("abc12345", events=[_root_text_delta("partial")])
    respond = stream.run.respond_command

    async def respond_and_lose_the_reply(params):
        await respond(params)
        raise ConnectionError("reply lost")

    stream.run.respond_command = respond_and_lose_the_reply
    threads = FakeLangGraphThreadsClient(
        states={"abc12345": paused_thread_state("interrupt-1")},
        streams={"abc12345": stream},
    )
    client = FakeLangGraphClient(threads)
    cancel_calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr("EvoScientist.gateway.server._RUN_LOOKUP_PAGE_SIZE", 1)
    answer = {"interrupt-1": {"decisions": [{"type": "approve"}]}}

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            runs = [
                {
                    "run_id": "identical-resume",
                    "status": "running",
                    "metadata": {"_evoscientist_gateway_request_id": "other"},
                    "kwargs": {"command": {"resume": answer}},
                }
            ]
            if stream.run.responds and ours_active:
                runs.append(
                    {
                        "run_id": "our-resume",
                        "status": "pending",
                        "metadata": stream.run.responds[0]["metadata"],
                        "kwargs": {"command": {"resume": answer}},
                    }
                )
            return [run for run in runs if run["status"] == status][
                offset : offset + limit
            ]

        async def cancel_many(self, *, thread_id: str, run_ids):
            cancel_calls.append((thread_id, list(run_ids)))

    client.runs = _FakeRunsClient()
    gateway = LangGraphServerGateway(LangGraphServerThreadStore(client=client))

    gen = gateway.stream_events(
        RunRequest(message=Command(resume=answer), thread_id="abc12345")
    )
    assert (await gen.__anext__())["type"] == "error"
    await gen.aclose()

    assert cancel_calls == ([("abc12345", ["our-resume"])] if ours_active else [])


async def test_server_gateway_cancels_the_resumed_run_by_its_id_on_consumer_abort():
    """The resumed run's id is found right after the command, so an abort
    cancels it by that id."""
    from langgraph.types import Command

    stream = FakeLangGraphThreadStream("thread", events=[_root_text_delta("partial")])
    threads = FakeLangGraphThreadsClient(
        states={"thread": paused_thread_state("interrupt-1")},
        streams={"thread": stream},
    )
    client = FakeLangGraphClient(threads)
    gateway = LangGraphServerGateway(LangGraphServerThreadStore(client=client))

    gen = gateway.stream_events(
        RunRequest(
            message=Command(
                resume={"interrupt-1": {"decisions": [{"type": "approve"}]}}
            ),
            thread_id="thread",
        )
    )
    await gen.__anext__()
    await gen.aclose()

    assert client.runs.cancelled == [("thread", ["run-1"])]


@pytest.mark.parametrize("multiple_interrupts", [False, True])
async def test_server_gateway_successful_resume_does_not_list_active_runs(
    multiple_interrupts,
):
    """A successful resume lists runs only to find its own, never the active
    ones a cleanup reads, and only the fields it matches on."""
    from langgraph.types import Command

    interrupt_ids = ["interrupt-1"]
    if multiple_interrupts:
        interrupt_ids.append("interrupt-2")
    stream = FakeLangGraphThreadStream("thread")
    threads = FakeLangGraphThreadsClient(
        states={"thread": paused_thread_state(*interrupt_ids)},
        streams={"thread": stream},
    )
    client = FakeLangGraphClient(threads)
    list_runs = client.runs.list
    calls: list[tuple[str | None, list[str] | None]] = []

    async def spy_list(thread_id, *, status=None, select=None, **kwargs):
        calls.append((status, select))
        return await list_runs(thread_id, status=status, select=select, **kwargs)

    client.runs.list = spy_list
    gateway = LangGraphServerGateway(LangGraphServerThreadStore(client=client))

    async for _ in gateway.stream_events(
        RunRequest(
            message=Command(
                resume={"interrupt-1": {"decisions": [{"type": "approve"}]}}
            ),
            thread_id="thread",
        )
    ):
        pass

    assert [respond["input"] for respond in stream.run.responds] == [
        {"interrupt-1": {"decisions": [{"type": "approve"}]}}
    ]
    assert calls == [(None, ["run_id", "metadata"])]
    assert client.runs.cancelled == []


@pytest.mark.parametrize("failure", ["timeout", "cancel"])
@pytest.mark.parametrize(
    ("run_status", "multiple_interrupts", "response"),
    [
        ("pending", False, 0),
        ("running", False, None),
        ("pending", True, {"decisions": [{"type": "approve"}]}),
        ("running", True, {"decisions": [{"type": "approve"}]}),
    ],
)
@pytest.mark.parametrize("has_neighbour", [False, True])
async def test_server_gateway_cleans_up_resume_accepted_before_its_reply(
    failure, run_status, multiple_interrupts, response, has_neighbour, monkeypatch
):
    """A resume accepted before its command returns is found by its request id."""
    import asyncio

    from langgraph.types import Command

    interrupt_ids = ["interrupt-1"]
    if multiple_interrupts:
        interrupt_ids.append("interrupt-2")
    stream = FakeLangGraphThreadStream("thread")
    accepted = asyncio.Event()
    respond = stream.run.respond_command

    state = {**paused_thread_state(*interrupt_ids), "next": ("model",)}

    async def _accepted_then_interrupted(params):
        await respond(params)
        # The accepted resume consumed the pause; the run is left mid-step.
        state.pop("interrupts")
        accepted.set()
        if failure == "timeout":
            raise TimeoutError("input.respond reply timed out")
        await asyncio.Event().wait()

    stream.run.respond_command = _accepted_then_interrupted
    threads = FakeLangGraphThreadsClient(
        states={"thread": state},
        streams={"thread": stream},
    )
    client = FakeLangGraphClient(threads)
    cancelled = False
    cancel_calls = []
    # Exercise pagination as well as both active statuses; the neighbour is
    # another request's run and must never be cancelled.
    monkeypatch.setattr("EvoScientist.gateway.server._RUN_LOOKUP_PAGE_SIZE", 1)

    class _FakeRunsClient:
        async def list(self, thread_id, *, limit, offset, status):
            runs = []
            if has_neighbour:
                runs.append(
                    {
                        "run_id": "other-run",
                        "status": "running",
                        "metadata": {"_evoscientist_gateway_request_id": "other"},
                    }
                )
            if accepted.is_set() and not cancelled:
                runs.append(
                    {
                        "run_id": "accepted-resume",
                        "status": run_status,
                        "metadata": stream.run.responds[0]["metadata"],
                    }
                )
            return [run for run in runs if run["status"] == status][
                offset : offset + limit
            ]

        async def cancel_many(self, *, thread_id, run_ids):
            nonlocal cancelled
            cancel_calls.append((thread_id, list(run_ids)))
            cancelled = True

    client.runs = _FakeRunsClient()
    gateway = LangGraphServerGateway(LangGraphServerThreadStore(client=client))
    gen = gateway.stream_events(
        RunRequest(
            message=Command(resume={"interrupt-1": response}), thread_id="thread"
        )
    )
    if failure == "timeout":
        event = await gen.__anext__()
        assert event["type"] == "error"
    else:
        pending = asyncio.create_task(gen.__anext__())
        await asyncio.wait_for(accepted.wait(), timeout=2)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending

    # On the error path this must already hold before the first yield, since
    # the consumer may abandon the generator as soon as it receives the error.
    assert cancel_calls == [("thread", ["accepted-resume"])]
    assert threads.state_updates == (
        _repair_updates("thread") if failure == "timeout" and not has_neighbour else []
    )
    await gen.aclose()
    assert cancel_calls == [("thread", ["accepted-resume"])]


async def test_server_gateway_resume_cleanup_skips_incomplete_run_listing(
    monkeypatch, caplog
):
    """A matching first page is not enough if a later page cannot be read."""
    from langgraph.types import Command

    stream = FakeLangGraphThreadStream(
        "thread",
        events=[
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {
                        "event": "content-block-delta",
                        "delta": {"type": "text-delta", "text": "partial"},
                    },
                },
            }
        ],
    )
    respond = stream.run.respond_command

    async def respond_and_lose_the_reply(params):
        await respond(params)
        raise ConnectionError("reply lost")

    stream.run.respond_command = respond_and_lose_the_reply
    threads = FakeLangGraphThreadsClient(
        states={"thread": paused_thread_state("interrupt-1")},
        streams={"thread": stream},
    )
    client = FakeLangGraphClient(threads)
    cancel = AsyncMock()
    monkeypatch.setattr("EvoScientist.gateway.server._RUN_LOOKUP_PAGE_SIZE", 1)

    async def _list(thread_id, *, limit, offset, status):
        if not stream.run.responds or status != "pending":
            return []
        if offset:
            raise TimeoutError("second page unavailable")
        return [
            {
                "run_id": "matching-first-page",
                "status": "pending",
                "metadata": stream.run.responds[0]["metadata"],
            }
        ]

    client.runs = SimpleNamespace(list=_list, cancel_many=cancel)
    gateway = LangGraphServerGateway(LangGraphServerThreadStore(client=client))
    gen = gateway.stream_events(
        RunRequest(message=Command(resume="yes"), thread_id="thread")
    )
    with caplog.at_level("WARNING", logger="EvoScientist.gateway.server"):
        await gen.__anext__()
        await gen.aclose()

    cancel.assert_not_awaited()
    assert threads.state_updates == []
    assert any("Could not list active runs" in r.message for r in caplog.records)


async def test_server_gateway_failure_does_not_cancel_or_repair_another_run():
    class _FailingStream(FakeLangGraphThreadStream):
        async def _iter_events(self):
            raise RuntimeError("subscription failed")
            yield  # pragma: no cover

    stream = _FailingStream("abc12345")
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}, "next": ("slow",)}},
        streams={"abc12345": stream},
    )
    client = FakeLangGraphClient(threads)
    cancel_calls: list[tuple[str, list[str]]] = []

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            if status == "running":
                return [{"run_id": "other-run", "status": "running"}]
            if status == "pending":
                return [{"run_id": "run-1", "status": "pending"}]
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            cancel_calls.append((thread_id, list(run_ids)))

    client.runs = _FakeRunsClient()
    gateway = LangGraphServerGateway(LangGraphServerThreadStore(client=client))

    with pytest.raises(RuntimeError, match="subscription failed"):
        async for _event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        ):
            pass

    assert cancel_calls == [("abc12345", ["run-1"])]
    assert threads.state_updates == []


async def test_server_gateway_recovers_run_accepted_before_start_timeout():
    stream = FakeLangGraphThreadStream("abc12345")

    async def _accepted_then_timeout(**kwargs):
        stream.run.starts.append(kwargs)
        raise TimeoutError("run.start response timed out")

    stream.run.start = _accepted_then_timeout
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    client = FakeLangGraphClient(threads)
    cancel_calls: list[tuple[str, list[str]]] = []
    cancelled = False

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            if cancelled or status != "running":
                return []
            return [
                {
                    "run_id": "accepted-run",
                    "status": "running",
                    "metadata": stream.run.starts[0]["metadata"],
                },
                {
                    "run_id": "other-run",
                    "status": "success",
                    "metadata": {},
                },
            ]

        async def cancel_many(self, *, thread_id: str, run_ids):
            nonlocal cancelled
            cancel_calls.append((thread_id, list(run_ids)))
            cancelled = True

    client.runs = _FakeRunsClient()
    gateway = LangGraphServerGateway(LangGraphServerThreadStore(client=client))

    with pytest.raises(TimeoutError, match=r"run\.start response timed out"):
        async for _event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        ):
            pass

    assert cancel_calls == [("abc12345", ["accepted-run"])]
    metadata = stream.run.starts[0]["metadata"]
    assert metadata["_evoscientist_gateway_request_id"]


async def test_langgraph_server_gateway_does_not_cancel_on_normal_completion():
    stream = FakeLangGraphThreadStream(
        "abc12345",
        events=[
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {
                        "event": "content-block-delta",
                        "delta": {"type": "text-delta", "text": "hello"},
                    },
                },
            },
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": {"event": "message-finish"},
                },
            },
        ],
    )
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    client = FakeLangGraphClient(threads)

    cancel_calls: list[tuple[str, list[str]]] = []

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            cancel_calls.append((thread_id, list(run_ids)))

    client.runs = _FakeRunsClient()

    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=client),
    )

    events = [
        event
        async for event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        )
    ]

    assert cancel_calls == []
    assert events == [
        {"type": "text", "content": "hello"},
        {"type": "done", "content": "hello", "response": "hello"},
    ]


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
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            events.append(("cancel_many", list(run_ids)))

    client.runs = _FakeRunsClient()
    store = LangGraphServerThreadStore(client=client)

    assert await store.delete_thread("abc12345") is True
    assert events == [
        ("cancel_many", ["run-pending"]),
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
def local_gateway() -> LocalGraphGateway:
    return LocalGraphGateway(
        thread_store=FakeThreadStore(
            generated_thread_id="parity-1",
            threads=[{"thread_id": "parity-1"}],
            resolved_thread_id="parity-1",
            metadata={"workspace_dir": "/ws"},
            messages=[HumanMessage(content="hi")],
            exists=True,
            deleted=True,
        )
    )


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


@pytest.mark.parametrize(
    "fixture_name",
    ["local_gateway", "server_gateway"],
)
async def test_gateway_contract_create_returns_str(request, fixture_name):
    gateway = request.getfixturevalue(fixture_name)
    thread_id = await gateway.create_thread()
    assert isinstance(thread_id, str)
    assert thread_id


@pytest.mark.parametrize(
    "fixture_name",
    ["local_gateway", "server_gateway"],
)
async def test_gateway_contract_list_returns_list_of_dicts(request, fixture_name):
    gateway = request.getfixturevalue(fixture_name)
    threads = await gateway.list_threads(limit=10)
    assert isinstance(threads, list)
    assert all(isinstance(row, dict) for row in threads)
    assert all("thread_id" in row for row in threads)


@pytest.mark.parametrize(
    "fixture_name",
    ["local_gateway", "server_gateway"],
)
async def test_gateway_contract_resolve_returns_thread_resolution(
    request, fixture_name
):
    gateway = request.getfixturevalue(fixture_name)
    resolution = await gateway.resolve_thread("parity")
    assert resolution.thread_id == "parity-1"
    assert resolution.found
    assert not resolution.ambiguous


@pytest.mark.parametrize(
    "fixture_name",
    ["local_gateway", "server_gateway"],
)
async def test_gateway_contract_get_metadata_returns_dict(request, fixture_name):
    gateway = request.getfixturevalue(fixture_name)
    metadata = await gateway.get_thread_metadata("parity-1")
    assert isinstance(metadata, dict)
    assert metadata.get("workspace_dir") == "/ws"


@pytest.mark.parametrize(
    "fixture_name",
    ["local_gateway", "server_gateway"],
)
async def test_gateway_contract_get_messages_returns_list(request, fixture_name):
    gateway = request.getfixturevalue(fixture_name)
    messages = await gateway.get_thread_messages("parity-1")
    assert isinstance(messages, list)
    assert len(messages) >= 1


@pytest.mark.parametrize(
    "fixture_name",
    ["local_gateway", "server_gateway"],
)
async def test_gateway_contract_thread_exists_returns_true_for_known_thread(
    request, fixture_name
):
    gateway = request.getfixturevalue(fixture_name)
    exists = await gateway.thread_exists("parity-1")
    assert exists is True


@pytest.mark.parametrize(
    "fixture_name",
    ["local_gateway", "server_gateway"],
)
async def test_gateway_contract_delete_returns_bool(request, fixture_name):
    gateway = request.getfixturevalue(fixture_name)
    deleted = await gateway.delete_thread("parity-1")
    assert deleted is True


# Divergence pins — accepted differences between backends


async def test_divergence_local_clone_unsupported():
    """Local gateway does not support thread cloning; server gateway does."""
    gateway = LocalGraphGateway(thread_store=FakeThreadStore())
    with pytest.raises(NotImplementedError, match="does not support thread cloning"):
        await gateway.clone_thread("source")


async def test_divergence_server_delete_cancels_in_flight_runs():
    """Server delete cancels live runs before deleting; local delete does not."""
    threads = FakeLangGraphThreadsClient(threads=[{"thread_id": "abc12345"}])
    client = FakeLangGraphClient(threads)
    cancel_called = False

    class _FakeRunsClient:
        async def list(self, thread_id: str, *, limit: int, offset: int, status: str):
            if status == "running":
                return [{"run_id": "run-1", "status": "running"}]
            return []

        async def cancel_many(self, *, thread_id: str, run_ids):
            nonlocal cancel_called
            cancel_called = True

    client.runs = _FakeRunsClient()
    store = LangGraphServerThreadStore(client=client)
    await store.delete_thread("abc12345")
    assert cancel_called


async def test_divergence_server_thread_exists_returns_false_for_unknown_thread():
    """Server thread_exists hits the SDK (404 on missing); local delegates to
    session_store which may behave differently for unknown ids."""
    threads = FakeLangGraphThreadsClient(threads=[])
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )
    assert await gateway.thread_exists("nonexistent") is False


async def test_divergence_local_delete_does_not_cancel_runs():
    """Local delete delegates to session_store without run cancellation."""
    thread_store = FakeThreadStore(
        threads=[{"thread_id": "abc12345"}],
        deleted=True,
    )
    gateway = LocalGraphGateway(thread_store=thread_store)
    deleted = await gateway.delete_thread("abc12345")
    assert deleted is True
    assert thread_store.calls == [("delete_thread", "abc12345")]


async def test_divergence_server_enqueue_serializes_concurrent_runs():
    """Server gateway accepts a second run while one is in flight (enqueue);
    local gateway has no cross-process guard. The serialization is a property
    of the langgraph dev server, not the gateway — this test pins the contract:
    both backends accept the second request without rejection."""
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "abc12345", "metadata": {"graph_id": "EvoScientist"}}],
        states={"abc12345": {"values": {}}},
        streams={
            "abc12345": FakeLangGraphThreadStream(
                "abc12345",
                events=[
                    {
                        "method": "messages",
                        "params": {
                            "namespace": [],
                            "data": {
                                "event": "content-block-delta",
                                "delta": {"type": "text-delta", "text": "ok"},
                            },
                        },
                    },
                    {
                        "method": "messages",
                        "params": {
                            "namespace": [],
                            "data": {"event": "message-finish"},
                        },
                    },
                ],
            )
        },
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )
    events = [
        event
        async for event in gateway.stream_events(
            RunRequest(message="hi", thread_id="abc12345")
        )
    ]
    assert events[-1]["type"] == "done"


def test_run_streaming_puts_the_rubric_on_the_run_request():
    agent = MagicMock()
    gateway = FakeGraphGateway(
        events=[
            {"type": "text", "content": "ok"},
            {"type": "done", "response": "ok"},
        ]
    )

    with patch("EvoScientist.stream.display.Live"):
        display_mod._run_streaming(
            agent=agent,
            message="hello",
            thread_id="t1",
            show_thinking=False,
            interactive=True,
            gateway=gateway,
            rubric="- a",
        )

    assert [request.rubric for request in gateway.requests] == ["- a"]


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
    stream = FakeLangGraphThreadStream("abc12345", events=[])
    threads = FakeLangGraphThreadsClient(
        threads=[],
        states={"abc12345": {"values": {}}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )
    live_cfg = SimpleNamespace(
        model="live-model", provider="live-provider", recursion_limit=4242
    )
    with patch("EvoScientist.EvoScientist._ensure_config", return_value=live_cfg):
        async for _event in gateway.stream_events(
            RunRequest(
                message="hi",
                thread_id="abc12345",
                rubric="- a",
                bg_processes={"p1": {"status": "success"}},
            )
        ):
            pass

    start = stream.run.starts[0]
    assert start["input"]["rubric"] == "- a"
    assert start["input"]["bg_processes"] == {"p1": {"status": "success"}}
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


def _model_call(phase: str, call: str, status: str | None = None) -> dict:
    payload: dict[str, object] = {"type": "model_call", "phase": phase, "call": call}
    if status is not None:
        payload["status"] = status
    return _custom_stream_event(payload)


async def test_langgraph_server_gateway_recovers_a_whole_message_fallback_after_a_discard():
    """The transport drops a non-streamed message, so the values snapshot must deliver it.

    The failed primary's text had switched snapshot recovery off; once that
    text is discarded the fallback's answer has no other way to arrive.
    """
    events = await _collect_server_gateway_stream(
        [
            _model_call("start", "1"),
            _root_text_delta("WRO"),
            _model_call("end", "1", "failed"),
            _model_call("start", "2"),
            _model_call("end", "2", "clean"),
            _value_snapshot([_OLD_AI, _HUMAN, _NEW_AI]),
        ],
        state_messages=[_OLD_AI],
    )

    assert [event["type"] for event in events] == [
        "text",
        "model_output_discarded",
        "text",
        "done",
    ]
    assert events[-1]["response"] == "new"


async def test_langgraph_server_gateway_recovery_after_a_discard_skips_streamed_messages():
    first = {"type": "ai", "content": "first", "id": "ai-1"}
    events = await _collect_server_gateway_stream(
        [
            _model_call("start", "1"),
            _root_text_delta("first"),
            _root_message_finish(),
            _model_call("end", "1", "clean"),
            _value_snapshot([_OLD_AI, _HUMAN, first]),
            _model_call("start", "2"),
            _root_text_delta("WRO"),
            _model_call("end", "2", "failed"),
            _model_call("start", "3"),
            _model_call("end", "3", "clean"),
            _value_snapshot([_OLD_AI, _HUMAN, first, _NEW_AI]),
        ],
        state_messages=[_OLD_AI],
    )

    texts = [event["content"] for event in events if event["type"] == "text"]
    assert texts == ["first", "\n\nWRO", "\n\nnew"]
    assert events[-1]["response"] == "first\n\nnew"


async def test_langgraph_server_gateway_streamed_retry_after_a_discard_is_not_duplicated():
    events = await _collect_server_gateway_stream(
        [
            _model_call("start", "1"),
            _root_text_delta("WRO"),
            _model_call("end", "1", "failed"),
            _custom_stream_event(
                {
                    "type": "model_retry",
                    "attempt": 2,
                    "wait_seconds": 1.0,
                    "reason": "503: starting up",
                    "budget_left_seconds": 9.0,
                    "cause": "exception",
                }
            ),
            _model_call("start", "2"),
            _root_text_delta("new"),
            _root_message_finish(),
            _model_call("end", "2", "clean"),
            _value_snapshot([_OLD_AI, _HUMAN, _NEW_AI]),
        ],
        state_messages=[_OLD_AI],
    )

    texts = [event["content"] for event in events if event["type"] == "text"]
    assert texts == ["WRO", "new"]
    assert events[-1]["response"] == "new"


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


def _cancel_not_found():
    return NotFoundError(
        "not found",
        response=httpx.Response(
            404, request=httpx.Request("GET", "http://localhost/runs")
        ),
        body=None,
    )


async def test_runs_ending_before_cancel_still_delete_the_thread():
    client = SimpleNamespace(
        runs=SimpleNamespace(
            list=AsyncMock(return_value=[{"run_id": "r1"}]),
            cancel_many=AsyncMock(side_effect=_cancel_not_found()),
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
        runs=SimpleNamespace(list=AsyncMock(side_effect=_cancel_not_found())),
        threads=SimpleNamespace(delete=AsyncMock(side_effect=_cancel_not_found())),
    )
    assert not await LangGraphServerThreadStore(client=client).delete_thread(
        "11111111-1111-1111-1111-111111111111"
    )
    client.threads.delete.assert_awaited_once()


async def test_cancel_list_not_found_does_not_hide_later_server_delete_error():
    error = RuntimeError("delete unavailable")
    client = SimpleNamespace(
        runs=SimpleNamespace(list=AsyncMock(side_effect=_cancel_not_found())),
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


@pytest.mark.parametrize(
    ("stored", "stamp", "requested", "written"),
    [
        # Bound to /ws/a: a run for /ws/b is refused and must not relabel it.
        ("/ws/a", {"workspace_dir": "/ws/a"}, "/ws/b", "/ws/a"),
        # Labelled /ws/b by such a run before: the binding heals it.
        ("/ws/b", {"workspace_dir": "/ws/a"}, "/ws/a", "/ws/a"),
        # Not bound yet: it keeps the folders it was created with.
        ("/ws/a", {}, "/ws/b", "/ws/a"),
    ],
    ids=["bound", "mislabelled", "unbound"],
)
async def test_server_gateway_refresh_writes_the_threads_binding(
    stored, stamp, requested, written
):
    stream = FakeLangGraphThreadStream("abc12345", events=[])
    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "abc12345", "metadata": {"workspace_dir": stored}}],
        states={"abc12345": {"values": {}, "metadata": stamp}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )

    _ = [
        event
        async for event in gateway.stream_events(
            RunRequest(
                message="hi",
                thread_id="abc12345",
                # The CLI sends its folders in the metadata too.
                metadata={"workspace_dir": requested, "model": "m"},
                target=GraphTarget(workspace_dir=requested),
            )
        )
    ]

    assert threads.threads[0]["metadata"]["workspace_dir"] == written
    assert threads.threads[0]["metadata"]["model"] == "m"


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
    stream = FakeLangGraphThreadStream("abc12345", events=[])
    threads = FakeLangGraphThreadsClient(
        threads=[
            {
                "thread_id": "abc12345",
                "metadata": {"workspace_dir": "/ws/a", "run_dir": "/ws/a/runs/x"},
            }
        ],
        states={"abc12345": {"values": {}, "metadata": stamp}},
        streams={"abc12345": stream},
    )
    gateway = LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )

    _ = [
        event
        async for event in gateway.stream_events(
            RunRequest(
                message="hi",
                thread_id="abc12345",
                metadata={"workspace_dir": "/ws/a", "run_dir": "/ws/a/runs/y"},
                target=GraphTarget(workspace_dir="/ws/a", run_dir="/ws/a/runs/y"),
            )
        )
    ]

    assert threads.threads[0]["metadata"]["run_dir"] == written
