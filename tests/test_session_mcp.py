"""Editor MCP servers held per thread on the server (``mcp.session_sets``),
the routes that manage them and the middleware that gives them to the model."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import ToolMessage

from EvoScientist.mcp import session_sets

_SERVER = str(Path(__file__).parent / "fakes" / "mcp_counter_server.py")


@pytest.fixture(autouse=True)
async def _no_sets():
    yield
    await session_sets.close_all()
    session_sets._ENDED.clear()
    session_sets._PARENTS.clear()


def _counter(name: str = "counter") -> dict:
    return {
        "name": name,
        "transport": "stdio",
        "command": sys.executable,
        "args": [_SERVER],
    }


def _text(result) -> str:
    """An MCP tool result's text (the adapter returns content blocks)."""
    if isinstance(result, list):
        return "".join(block.get("text", "") for block in result)
    return str(result)


def _tool(thread_id: str, name: str):
    return next(t for t in session_sets.tools_for(thread_id) if t.name == name)


async def test_a_stdio_server_is_one_process_in_the_sessions_folder(tmp_path):
    statuses = await session_sets.attach("t-1", [_counter()], str(tmp_path))

    first = await _tool("t-1", "counter_count").ainvoke({})
    second = await _tool("t-1", "counter_count").ainvoke({})
    where = await _tool("t-1", "counter_where").ainvoke({})

    assert statuses == {"counter": {"status": "connected", "tools": 2}}
    (n1, pid1), (n2, pid2) = (_text(first).split(), _text(second).split())
    assert (n1, n2) == ("1", "2")
    assert pid1 == pid2  # the same live process
    assert Path(_text(where)).resolve() == tmp_path.resolve()


async def test_a_failing_server_is_reported_and_left_out(tmp_path):
    bad = {
        "name": "broken",
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-c", "raise SystemExit(3)"],
    }

    statuses = await session_sets.attach("t-1", [bad, _counter()], str(tmp_path))

    assert statuses["broken"]["status"] == "failed"
    assert statuses["counter"]["status"] == "connected"
    assert {t.name for t in session_sets.tools_for("t-1")} == {
        "counter_count",
        "counter_where",
    }


async def _gone(thread_id: str) -> None:
    async with asyncio.timeout(5):
        while thread_id in session_sets._SETS:
            await asyncio.sleep(0.02)


async def test_a_dropped_hold_closes_the_set_after_the_grace_period(monkeypatch):
    monkeypatch.setattr(session_sets, "GRACE_SECONDS", 0.05)
    await session_sets.attach("t-1", [], None)

    first = session_sets.hold("t-1")
    session_sets.release("t-1", first)
    again = session_sets.hold("t-1")  # a quick reconnect keeps it
    await asyncio.sleep(0.1)
    assert "t-1" in session_sets._SETS
    session_sets.release("t-1", again)
    await _gone("t-1")
    assert session_sets.hold("t-1") is None


async def test_a_set_nobody_holds_closes_after_the_grace_period(monkeypatch):
    """The adapter can go away before its first hold."""
    monkeypatch.setattr(session_sets, "GRACE_SECONDS", 0.05)
    await session_sets.attach("t-1", [], None)

    await _gone("t-1")


async def test_a_server_slower_than_the_grace_period_still_connects(
    monkeypatch, tmp_path
):
    """A first ``npx`` download can take longer than the grace period."""
    monkeypatch.setattr(session_sets, "GRACE_SECONDS", 0.05)
    slow = _counter()
    slow["args"] = [
        "-c",
        "import runpy, sys, time; time.sleep(0.5); sys.argv = [sys.argv[1]]; "
        "runpy.run_path(sys.argv[0], run_name='__main__')",
        _SERVER,
    ]

    statuses = await session_sets.attach("t-1", [slow], str(tmp_path))

    assert statuses["counter"]["status"] == "connected"
    assert session_sets.tools_for("t-1")  # not closed during the start
    await _gone("t-1")  # then unheld, it closes after the grace period


async def test_a_stale_hold_does_not_close_the_set_that_replaced_its_own(monkeypatch):
    monkeypatch.setattr(session_sets, "GRACE_SECONDS", 0.05)
    await session_sets.attach("t-1", [], None)
    stale = session_sets.hold("t-1")
    await session_sets.attach("t-1", [], None)  # another window, same thread
    fresh = session_sets.hold("t-1")

    session_sets.release("t-1", stale)
    await asyncio.sleep(0.15)

    assert not session_sets.current("t-1", stale)
    assert session_sets.current("t-1", fresh)


@pytest.mark.parametrize("replaced", [False, True])
async def test_a_hold_streams_a_few_lines_and_ends(monkeypatch, replaced):
    """A server that stops waits for open responses: a hold must end."""
    import EvoScientist.langgraph_dev.http as http

    monkeypatch.setattr(http, "require_local_secret", lambda request: None)
    monkeypatch.setattr(http, "_HOLD_INTERVAL_SECONDS", 0)
    await session_sets.attach("t-1", [], None)
    request = SimpleNamespace(path_params={"thread_id": "t-1"})

    response = await http.hold_thread_mcp(request)
    lines = []
    async with asyncio.timeout(5):
        async for line in response.body_iterator:
            lines.append(line)
            if replaced:
                await session_sets.attach("t-1", [], None)

    assert len(lines) == (1 if replaced else http._HOLD_LINES)


# --- the middleware -----------------------------------------------------------


def _model_request(tools):
    return SimpleNamespace(
        tools=tools, override=lambda **kw: _model_request(kw["tools"])
    )


async def test_middleware_adds_the_threads_tools_and_runs_them(monkeypatch, tmp_path):
    import EvoScientist.middleware.session_mcp as mod

    await session_sets.attach("parent", [_counter()], str(tmp_path))
    session_sets.link("async-child", "parent")
    thread = ["async-child"]
    proactive = [False]
    monkeypatch.setattr(mod, "_current_thread_id", lambda: thread[0])
    monkeypatch.setattr(mod, "_read_proactive_mode", lambda: proactive[0])
    middleware = mod.SessionMCPMiddleware()

    async def model(request):
        return [getattr(t, "name", t) for t in request.tools]

    async def run(request):
        return await request.tool.ainvoke({})

    seen = await middleware.awrap_model_call(_model_request(["read_file"]), model)
    call = SimpleNamespace(
        tool=None,
        tool_call={"name": "counter_count", "id": "c1"},
        override=lambda tool: SimpleNamespace(tool=tool),
    )
    ran = await middleware.awrap_tool_call(call, run)
    proactive[0] = True
    stripped = await middleware.awrap_model_call(_model_request([]), model)

    # An async sub-agent uses the session that launched it.
    assert seen == ["read_file", "counter_count", "counter_where"]
    assert _text(ran).startswith("1 ")
    assert stripped == []


async def test_tools_of_a_closed_set_fail_with_a_clear_message(monkeypatch, tmp_path):
    import EvoScientist.middleware.session_mcp as mod

    await session_sets.attach("t-1", [_counter()], str(tmp_path))
    await session_sets.detach("t-1")
    monkeypatch.setattr(mod, "_current_thread_id", lambda: "t-1")
    monkeypatch.setattr(mod, "_read_proactive_mode", lambda: False)

    async def passed_on(request):
        return "unknown tool"

    def call(name):
        return SimpleNamespace(tool=None, tool_call={"name": name, "id": "c1"})

    gone = await mod.SessionMCPMiddleware().awrap_tool_call(
        call("counter_count"), passed_on
    )
    other = await mod.SessionMCPMiddleware().awrap_tool_call(call("made_up"), passed_on)

    assert isinstance(gone, ToolMessage)
    assert gone.status == "error"
    assert gone.content == session_sets.ENDED_MESSAGE
    assert other == "unknown tool"


async def test_async_subagent_launch_links_to_the_launching_session():
    from unittest.mock import AsyncMock, MagicMock, patch

    from EvoScientist.middleware.expert_async_subagent import EvoAsyncSubAgentMiddleware
    from EvoScientist.paths import Workspace

    spec = {"name": "helper", "description": "d", "graph_id": "g", "url": "http://x"}
    middleware = EvoAsyncSubAgentMiddleware(
        workspace=Workspace("/nonexistent/ws"), async_subagents=[spec]
    )
    start = next(t for t in middleware.tools if t.name == "start_async_task")
    client = MagicMock()
    client.threads.create = AsyncMock(return_value={"thread_id": "child"})
    client.runs.create = AsyncMock(return_value={"run_id": "r"})
    runtime = SimpleNamespace(
        tool_call_id="tc", config={"configurable": {"thread_id": "parent"}}
    )
    with patch(
        "EvoScientist.middleware.expert_async_subagent._ClientCache.get_async",
        return_value=client,
    ):
        await start.coroutine(description="go", subagent_type="helper", runtime=runtime)

    assert session_sets.owner("child") == "parent"


# --- the routes ---------------------------------------------------------------


@pytest.fixture
def routes(monkeypatch):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    import EvoScientist.langgraph_dev.http as http

    calls = []

    async def attach(thread_id, servers, cwd):
        calls.append((thread_id, servers, cwd))
        return {s["name"]: {"status": "connected", "tools": 0} for s in servers}

    monkeypatch.setattr(session_sets, "attach", attach)
    secret = {"X-EvoScientist-Local-Secret": "s3cret"}
    monkeypatch.setattr(
        http,
        "require_local_secret",
        lambda request: (
            None
            if request.headers.get("X-EvoScientist-Local-Secret") == "s3cret"
            else http.JSONResponse({"error": "local_secret_required"}, status_code=403)
        ),
    )
    app = Starlette(
        routes=[
            Route("/api/threads/{thread_id}/mcp", http.put_thread_mcp, methods=["PUT"]),
            Route(
                "/api/threads/{thread_id}/mcp",
                http.delete_thread_mcp,
                methods=["DELETE"],
            ),
            Route(
                "/api/threads/{thread_id}/mcp/hold",
                http.hold_thread_mcp,
                methods=["GET"],
            ),
        ]
    )
    return TestClient(app), secret, calls


def test_routes_need_the_local_secret(routes):
    client, _secret, calls = routes

    assert client.put("/api/threads/t-1/mcp", json={"servers": []}).status_code == 403
    assert client.get("/api/threads/t-1/mcp/hold").status_code == 403
    assert calls == []


def test_put_attaches_and_hold_needs_a_set(routes):
    client, secret, calls = routes
    body = {
        "servers": [{"name": "s", "transport": "stdio", "command": "x"}],
        "cwd": "/w",
    }

    put = client.put("/api/threads/t-1/mcp", json=body, headers=secret)
    missing = client.get("/api/threads/t-2/mcp/hold", headers=secret)
    invalid = client.put("/api/threads/t-1/mcp", json={"servers": [{}]}, headers=secret)

    assert put.json() == {
        "servers": {"s": {"status": "connected", "tools": 0}},
        "boot": session_sets.BOOT_TOKEN,
    }
    assert calls == [("t-1", body["servers"], "/w")]
    assert missing.status_code == 404
    assert invalid.status_code == 400


def test_middleware_lets_a_synchronous_run_call_its_tools():
    """A synchronous run (``agent.invoke`` / ``.stream``) has no editor tools,
    and its own tools still run."""
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import (
        FakeMessagesListChatModel,
    )
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool

    from EvoScientist.middleware.session_mcp import SessionMCPMiddleware

    class Scripted(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    @tool
    def echo(text: str) -> str:
        """Echo *text*."""
        return text

    call = {"name": "echo", "args": {"text": "hi"}, "id": "c1", "type": "tool_call"}
    model = Scripted(responses=[AIMessage("", tool_calls=[call]), AIMessage("done")])
    agent = create_agent(model, tools=[echo], middleware=[SessionMCPMiddleware()])

    result = agent.invoke({"messages": [("user", "go")]})

    (answer,) = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert (answer.content, answer.status) == ("hi", "success")
