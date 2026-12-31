"""Editor MCP servers held per thread on the server (``mcp.session_sets``),
the routes that manage them and the middleware that gives them to the model."""

from __future__ import annotations

import asyncio
import contextlib
import re
import socket
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import httpx2
import pytest
from anyio import BrokenResourceError
from langchain_core.messages import ToolMessage

from EvoScientist.mcp import session_sets

_SERVER = str(Path(__file__).parent / "fakes" / "mcp_counter_server.py")
_TOOLS = ("count", "where", "stall", "crash")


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


def _silent(name: str) -> dict:
    """A server that starts and never answers."""
    return {**_counter(name), "args": ["-c", "import time; time.sleep(600)"]}


def _tool(thread_id: str, name: str):
    return next(t for t in session_sets.tools_for(thread_id) if t.name == name)


class _Refused:
    """A client whose connection fails with *error*."""

    def __init__(self, error: BaseException) -> None:
        self.error = error

    async def __aenter__(self):
        raise self.error

    async def __aexit__(self, *exc_info):
        return None


async def test_a_stdio_server_is_one_process_in_the_sessions_folder(tmp_path):
    statuses = await session_sets.attach("t-1", [_counter()], str(tmp_path))

    first = await _tool("t-1", "counter_count").ainvoke({})
    second = await _tool("t-1", "counter_count").ainvoke({})
    where = await _tool("t-1", "counter_where").ainvoke({})

    assert statuses == {"counter": {"status": "connected", "tools": len(_TOOLS)}}
    (n1, pid1), (n2, pid2) = (_text(first).split(), _text(second).split())
    assert (n1, n2) == ("1", "2")
    assert pid1 == pid2  # the same live process
    assert Path(_text(where)).resolve() == tmp_path.resolve()


async def test_tools_have_names_that_providers_accept(tmp_path):
    """An editor's server name is free text, and the model sees it in the names
    of the server's tools. Similar ones stay apart."""
    similar = ["My Notes.v1", "My.Notes v1", "1st", "long" * 20]

    await session_sets.attach("t-1", [_counter(n) for n in similar], str(tmp_path))

    tools = session_sets.tools_for("t-1")
    names = [tool.name for tool in tools]
    assert {f"My_Notes_v1_{tool}" for tool in _TOOLS} < set(names)
    # Tool search tells the model the names as they are.
    assert {t.metadata["mcp"]["server"]["name"] for t in tools} == set(similar)
    assert len(set(names)) == len(similar) * len(_TOOLS)
    assert all(re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_-]{,63}", name) for name in names)
    pids = {
        _text(await _tool("t-1", name).ainvoke({})).split()[1]
        for name in names
        if "count" in name
    }
    assert len(pids) == len(similar)


async def test_a_failing_server_is_reported_with_its_reason(tmp_path):
    bad = {**_counter("broken"), "args": ["-c", "raise SystemExit(3)"]}

    statuses = await session_sets.attach("t-1", [bad, _counter()], str(tmp_path))

    assert statuses["broken"] == {"status": "failed", "error": "Connection closed"}
    assert statuses["counter"]["status"] == "connected"
    assert {t.name for t in session_sets.tools_for("t-1")} == {
        f"counter_{tool}" for tool in _TOOLS
    }


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (httpx2.ConnectError("All connection attempts failed"), None),
        (FileNotFoundError(2, "No such file or directory", "npx"), None),
        (
            httpx2.LocalProtocolError("Illegal header value b's3cret'"),
            "LocalProtocolError",
        ),
        (RuntimeError("Invalid API key: s3cret"), "RuntimeError"),
        (BrokenResourceError(), "Connection closed"),
        (
            httpx2.HTTPStatusError(
                "Client error '401 Unauthorized' for url 'https://x/mcp?key=s3cret'",
                request=httpx2.Request("POST", "https://x/mcp?key=s3cret"),
                response=httpx2.Response(401),
            ),
            "HTTP 401",
        ),
    ],
)
@pytest.mark.parametrize("fastmcp_wraps", [False, True])
async def test_the_reason_has_no_credentials(monkeypatch, error, reason, fastmcp_wraps):
    if fastmcp_wraps:  # as FastMCP does for a server it cannot reach
        wrapped = RuntimeError(f"Client failed to connect: {error}")
        wrapped.__cause__ = error
        error_raised = wrapped
    else:
        error_raised = ExceptionGroup("unhandled errors in a TaskGroup", [error])
    monkeypatch.setattr(
        "EvoScientist.mcp.client._fastmcp_client", lambda _c: _Refused(error_raised)
    )
    server = {"name": "s", "transport": "streamable_http", "url": "https://x/mcp"}

    statuses = await session_sets.attach("t-1", [server], None)

    assert statuses["s"] == {"status": "failed", "error": reason or str(error)}


@pytest.mark.parametrize("transport", ["streamable_http", "sse"])
async def test_a_refused_http_server_is_reported_with_its_status(
    monkeypatch, caplog, transport
):
    """A wrong token: the editor and the mcp.yaml loader show the status, not
    the URL's key."""
    import http.server
    import threading

    from EvoScientist.mcp.client import aload_mcp_tools

    class Refusing(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            self.send_response(401)
            self.send_header("content-length", "0")
            self.end_headers()

        do_GET = do_DELETE = do_POST

        def log_message(self, *args):
            pass

    monkeypatch.setenv("no_proxy", "*")
    refusing = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Refusing)
    threading.Thread(target=refusing.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{refusing.server_port}/mcp?key=s3cret"
    server = {"transport": transport, "url": url}
    progress = []
    try:
        statuses = await session_sets.attach("t-1", [{**server, "name": "web"}], None)
        loaded = await aload_mcp_tools(
            {"web": server}, on_progress=lambda *event: progress.append(event)
        )
    finally:
        refusing.shutdown()
        refusing.server_close()

    assert statuses["web"] == {"status": "failed", "error": "HTTP 401"}
    assert not any(loaded.values())
    [(_, _, detail)] = [event for event in progress if event[0] == "error"]
    assert "401" in detail
    assert "s3cret" not in detail + caplog.text


@pytest.mark.parametrize("transport", ["streamable_http", "sse"])
async def test_a_remote_server_started_later_still_connects(monkeypatch, transport):
    """The user may start an HTTP or SSE server after opening the session."""
    from EvoScientist.mcp import client

    real_client, real_sleep = client._fastmcp_client, asyncio.sleep
    attempts = 0

    def fastmcp_client(connection):
        nonlocal attempts
        attempts += 1
        if attempts <= session_sets._RECONNECTS + 2:
            return _Refused(httpx2.ConnectError("All connection attempts failed"))
        # Up now: the counter stands in for the remote server.
        return real_client(
            {"transport": "stdio", "command": sys.executable, "args": [_SERVER]}
        )

    async def no_backoff(delay, *args, **kwargs):
        # Only the retry's backoff (2 s to 60 s); other waits stay as they are.
        backoff = 2 <= delay <= 60
        return await real_sleep(0 if backoff else delay, *args, **kwargs)

    monkeypatch.setattr(client, "_fastmcp_client", fastmcp_client)
    monkeypatch.setattr(asyncio, "sleep", no_backoff)
    monkeypatch.setattr(session_sets, "LEASE_SECONDS", 600)  # kept meanwhile
    server = {"name": "web", "transport": transport, "url": "http://x/mcp"}

    statuses = await session_sets.attach("t-1", [server], None)
    async with asyncio.timeout(20):
        while not session_sets.tools_for("t-1"):
            await real_sleep(0.01)

    assert statuses["web"]["status"] == "failed"
    assert attempts > session_sets._RECONNECTS + 1
    assert session_sets.renew("t-1")["web"]["status"] == "connected"


async def test_a_stdio_server_that_cannot_start_is_not_run_again(monkeypatch):
    """Unlike a remote server: its command needs a new session."""
    from EvoScientist.mcp import client

    real_sleep = asyncio.sleep
    attempts = 0

    def fastmcp_client(connection):
        nonlocal attempts
        attempts += 1
        return _Refused(FileNotFoundError("no-such-command"))

    monkeypatch.setattr(client, "_fastmcp_client", fastmcp_client)
    # No backoff; the lease keeps its own wait, so it does not close the set.
    monkeypatch.setattr(
        asyncio,
        "sleep",
        lambda delay: real_sleep(delay if delay == session_sets.LEASE_SECONDS else 0),
    )

    await session_sets.attach("t-1", [_counter()], None)
    # It gives up: the server's task ends.
    await asyncio.wait_for(session_sets._SETS["t-1"].servers["counter"]._task, 5)

    assert attempts == session_sets._RECONNECTS + 1
    assert "t-1" in session_sets._SETS


async def test_a_node_server_without_node_says_how_to_install_it(monkeypatch, tmp_path):
    monkeypatch.setattr("EvoScientist.paths.SERVER_PROCESS", True)  # no download
    monkeypatch.setenv("PATH", str(tmp_path))

    statuses = await session_sets.attach(
        "t-1", [{"name": "n", "transport": "stdio", "command": "npx"}], str(tmp_path)
    )

    assert "Run 'EvoSci setup' to install Node.js" in statuses["n"]["error"]


async def test_slow_servers_are_waited_for_together(monkeypatch, tmp_path):
    started = []

    def timeout(_transport):
        started.append(time.monotonic())
        return 0.5

    monkeypatch.setattr("EvoScientist.mcp.client._get_tools_timeout", timeout)

    statuses = await session_sets.attach(
        "t-1", [_silent(name) for name in "abcd"], str(tmp_path)
    )

    assert len(started) == 4
    assert started[-1] - started[0] < 0.5
    assert statuses["d"] == {"status": "failed", "error": "no answer within 0.5 s"}


async def test_a_lost_connection_fails_its_call_and_is_opened_again(tmp_path):
    await session_sets.attach("t-1", [_counter()], str(tmp_path))
    before = _text(await _tool("t-1", "counter_count").ainvoke({}))

    crash = {"type": "tool_call", "id": "c-1", "name": "counter_crash", "args": {}}
    failed = await asyncio.wait_for(_tool("t-1", "counter_crash").ainvoke(crash), 20)
    assert (failed.status, failed.tool_call_id) == ("error", "c-1")
    assert "was lost" in _text(failed.content)
    async with asyncio.timeout(20):
        while "was lost" in (
            after := _text(await _tool("t-1", "counter_count").ainvoke({}))
        ):
            await asyncio.sleep(0.02)  # not connected again yet

    (n1, pid1), (n2, pid2) = before.split(), after.split()
    assert (n1, n2) == ("1", "1")
    assert pid1 != pid2


async def _http_counter(port: int) -> asyncio.subprocess.Process:
    server = await asyncio.create_subprocess_exec(
        sys.executable,
        _SERVER,
        "--http",
        str(port),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(20):
            while True:
                if server.returncode is not None:
                    raise RuntimeError(f"the counter could not serve port {port}")
                try:
                    _, writer = await asyncio.open_connection("127.0.0.1", port)
                except OSError:
                    await asyncio.sleep(0.05)
                else:
                    writer.close()
                    return server
    except BaseException:
        if server.returncode is None:
            server.kill()
        await server.wait()
        raise


@pytest.mark.parametrize("cancelled_call", [False, True])
async def test_a_restarted_http_server_is_connected_again(
    monkeypatch, tmp_path, cancelled_call
):
    """A development server that reloads no longer knows the old session, and
    its restart ends the request of a cancelled call it was still running."""
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setenv("COUNTER_MARKS", str(tmp_path))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}/mcp"
    server = await _http_counter(port)
    try:
        await session_sets.attach(
            "t-1", [{"name": "web", "transport": "streamable_http", "url": url}], None
        )
        before = _text(await _tool("t-1", "web_count").ainvoke({}))
        if cancelled_call:
            call = asyncio.create_task(_tool("t-1", "web_stall").ainvoke({}))
            async with asyncio.timeout(20):
                while not (tmp_path / "stalled").exists():
                    await asyncio.sleep(0.05)
            call.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await call
        server.kill()
        await server.wait()
        server = await _http_counter(port)

        assert "was lost" in _text(await _tool("t-1", "web_count").ainvoke({}))
        async with asyncio.timeout(20):
            while session_sets.renew("t-1")["web"]["status"] != "connected":
                await asyncio.sleep(0.05)
        after = _text(await _tool("t-1", "web_count").ainvoke({}))
    finally:
        if server.returncode is None:  # not the one already killed above
            server.kill()
        await server.wait()

    (n1, pid1), (n2, pid2) = before.split(), after.split()
    assert (n1, n2) == ("1", "1")
    assert pid1 != pid2


async def test_an_error_of_the_call_itself_keeps_the_connection(monkeypatch, tmp_path):
    from mcp import ClientSession, MCPError

    await session_sets.attach("t-1", [_counter()], str(tmp_path))
    before = _text(await _tool("t-1", "counter_count").ainvoke({}))
    refused = MCPError(code=-32000, message="quota used up")
    no_ping = MCPError(code=-32601, message="Method not found")
    with monkeypatch.context() as patch:
        patch.setattr(ClientSession, "call_tool", AsyncMock(side_effect=refused))
        patch.setattr(ClientSession, "send_ping", AsyncMock(side_effect=no_ping))
        failed = await _tool("t-1", "counter_count").ainvoke({})
    assert "quota used up" in _text(failed)  # the model sees the server's reason

    after = _text(await _tool("t-1", "counter_count").ainvoke({}))

    assert (before.split()[1], after.split()[0]) == (after.split()[1], "2")


async def test_a_tool_keeps_its_name_when_another_server_connects(tmp_path):
    """The model was shown one server's tool: its call must not reach another."""
    late = tmp_path / "late.py"
    first = {**_counter("s" * 70 + "1"), "args": [str(late)]}
    await session_sets.attach("t-1", [first, _counter("s" * 70 + "2")], str(tmp_path))
    [name] = [t.name for t in session_sets.tools_for("t-1") if "count" in t.name]
    before = _text(await _tool("t-1", name).ainvoke({}))

    late.write_text(Path(_SERVER).read_text(encoding="utf-8"), encoding="utf-8")
    async with asyncio.timeout(30):
        while session_sets.renew("t-1")[first["name"]]["status"] != "connected":
            await asyncio.sleep(0.05)
    after = _text(await _tool("t-1", name).ainvoke({}))

    assert (after.split()[0], after.split()[1]) == ("2", before.split()[1])


async def test_a_new_set_replaces_the_one_before(tmp_path):
    """Also when another one comes while the first still closes: the last one
    stays, and no server of the others is left running."""
    import psutil

    def running():
        return [
            child.pid
            for child in psutil.Process().children(recursive=True)
            if _SERVER in child.cmdline()
        ]

    attach = partial(session_sets.attach, "t-1", cwd=str(tmp_path))
    await attach([_counter()])
    before = running()

    second = asyncio.create_task(attach([_counter("second")]))
    async with asyncio.timeout(10):
        while "t-1" in session_sets._SETS:
            await asyncio.sleep(0)
    third = asyncio.create_task(attach([_counter("third")]))
    await asyncio.wait_for(asyncio.gather(second, third), 30)

    names = [tool.name for tool in session_sets.tools_for("t-1")]
    assert names == [f"third_{tool}" for tool in _TOOLS]
    assert len(running()) == len(before)
    assert not set(running()) & set(before)


async def test_closing_a_set_ends_a_call_that_runs(tmp_path):
    """A background sub-agent can be in one when the editor closes the
    session."""
    await session_sets.attach("t-1", [_counter()], str(tmp_path))
    call = asyncio.create_task(_tool("t-1", "counter_stall").ainvoke({}))
    await _tool("t-1", "counter_count").ainvoke({})  # it has reached the server

    await session_sets.detach("t-1")

    assert "has ended" in _text(await asyncio.wait_for(call, 5))


async def test_closing_does_not_wait_for_a_server_that_still_connects(tmp_path):
    attaching = asyncio.create_task(
        session_sets.attach("t-1", [_silent("a")], str(tmp_path))
    )
    async with asyncio.timeout(20):
        while "t-1" not in session_sets._SETS:
            await asyncio.sleep(0.02)

    await asyncio.wait_for(session_sets.detach("t-1"), 8)

    statuses = await asyncio.wait_for(attaching, 1)
    assert statuses["a"]["status"] == "failed"


async def _gone(thread_id: str) -> None:
    async with asyncio.timeout(5):
        while thread_id in session_sets._SETS:
            await asyncio.sleep(0.02)


async def test_a_set_closes_once_it_is_no_longer_renewed(monkeypatch):
    monkeypatch.setattr(session_sets, "LEASE_SECONDS", 0.5)
    await session_sets.attach("t-1", [], None)

    for _ in range(14):  # over the lease
        await asyncio.sleep(0.05)
        assert session_sets.renew("t-1") == {}
    await _gone("t-1")

    assert session_sets.renew("t-1") is None


async def test_a_server_slower_than_the_lease_still_connects(monkeypatch, tmp_path):
    """A first ``npx`` download can take longer than the lease."""
    monkeypatch.setattr(session_sets, "LEASE_SECONDS", 0.05)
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
    await _gone("t-1")  # then nobody renews it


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
        return request.tools

    async def run(request):
        return await request.tool.ainvoke({})

    # The agent has tools of those names already: two alike would be refused.
    own = [SimpleNamespace(name="counter_where"), {"name": "counter_count"}]
    seen = await middleware.awrap_model_call(_model_request(own), model)
    call = SimpleNamespace(
        tool=None,
        tool_call={"name": "counter_count", "id": "c1"},
        override=lambda tool: SimpleNamespace(tool=tool),
    )
    ran = await middleware.awrap_tool_call(call, run)
    proactive[0] = True
    stripped = await middleware.awrap_model_call(_model_request([]), model)

    # An async sub-agent uses the session that launched it.
    assert seen[:2] == own
    assert [tool.name for tool in seen[2:]] == ["counter_stall", "counter_crash"]
    assert _text(ran).startswith("1 ")
    assert stripped == []

    # A call of the agent's own tool stays its own.
    call.tool = SimpleNamespace(ainvoke=AsyncMock(return_value="own"))
    proactive[0] = False
    assert await middleware.awrap_tool_call(call, run) == "own"


@pytest.mark.parametrize("caller", ["t-1", "its-subagent"])
async def test_tools_of_a_closed_set_fail_with_a_clear_message(
    monkeypatch, tmp_path, caller
):
    import EvoScientist.middleware.session_mcp as mod

    await session_sets.attach("t-1", [_counter()], str(tmp_path))
    session_sets.link("its-subagent", "t-1")
    await session_sets.detach("t-1")
    monkeypatch.setattr(mod, "_current_thread_id", lambda: caller)
    monkeypatch.setattr(mod, "_read_proactive_mode", lambda: False)

    async def passed_on(request):
        return request.tool or "unknown tool"

    def call(name, tool=None):
        return SimpleNamespace(
            tool=tool,
            tool_call={"name": name, "id": "c1"},
            override=lambda tool: SimpleNamespace(tool=tool),
        )

    gone = await mod.SessionMCPMiddleware().awrap_tool_call(
        call("counter_count"), passed_on
    )
    other = await mod.SessionMCPMiddleware().awrap_tool_call(call("made_up"), passed_on)
    configured = SimpleNamespace(name="counter_count", metadata={"mcp": {}})
    back = await mod.SessionMCPMiddleware().awrap_tool_call(
        call("counter_count", configured), passed_on
    )

    assert isinstance(gone, ToolMessage)
    assert gone.status == "error"
    assert gone.content == session_sets.ENDED_MESSAGE
    assert other == "unknown tool"
    # One of ``mcp.yaml`` with that name is the agent's again.
    assert back is configured


@pytest.mark.parametrize("sync", [False, True])
async def test_async_subagent_launch_links_to_the_launching_session(sync):
    from unittest.mock import MagicMock, patch

    from EvoScientist.middleware.expert_async_subagent import EvoAsyncSubAgentMiddleware
    from EvoScientist.paths import Workspace

    spec = {"name": "helper", "description": "d", "graph_id": "g", "url": "http://x"}
    middleware = EvoAsyncSubAgentMiddleware(
        workspace=Workspace("/nonexistent/ws"), async_subagents=[spec]
    )
    start = next(t for t in middleware.tools if t.name == "start_async_task")
    client = MagicMock()
    mock = Mock if sync else AsyncMock
    client.threads.create = mock(return_value={"thread_id": "child"})
    client.runs.create = mock(return_value={"run_id": "r"})
    runtime = SimpleNamespace(
        tool_call_id="tc", config={"configurable": {"thread_id": "parent"}}
    )
    kwargs = {"description": "go", "subagent_type": "helper", "runtime": runtime}
    with patch(
        "EvoScientist.middleware.expert_async_subagent._ClientCache."
        + ("get_sync" if sync else "get_async"),
        return_value=client,
    ):
        if sync:
            start.func(**kwargs)
        else:
            await start.coroutine(**kwargs)

    assert session_sets.owner("child") == "parent"


@pytest.mark.parametrize(
    ("sync", "task_id", "linked"),
    [(False, "child", True), (True, "child", True), (False, "other", False)],
    ids=["async", "sync", "untracked"],
)
async def test_async_subagent_follow_up_restores_the_link(sync, task_id, linked):
    """After a server restart only the task the caller's state records is
    linked again: the model names the task."""
    from unittest.mock import MagicMock, patch

    from EvoScientist.middleware.expert_async_subagent import EvoAsyncSubAgentMiddleware
    from EvoScientist.paths import Workspace

    spec = {"name": "helper", "description": "d", "graph_id": "g", "url": "http://x"}
    middleware = EvoAsyncSubAgentMiddleware(
        workspace=Workspace("/nonexistent/ws"), async_subagents=[spec]
    )
    update = next(t for t in middleware.tools if t.name == "update_async_task")
    client = MagicMock()
    client.runs.create = (Mock if sync else AsyncMock)(return_value={"run_id": "r2"})
    tracked = {
        "task_id": "child",
        "agent_name": "helper",
        "thread_id": "child",
        "run_id": "r1",
        "status": "success",
    }
    runtime = SimpleNamespace(
        tool_call_id="tc",
        config={"configurable": {"thread_id": "parent"}},
        state={"async_tasks": {"child": tracked}},
    )
    kwargs = {"task_id": task_id, "message": "more", "runtime": runtime}
    with patch(
        "EvoScientist.middleware.expert_async_subagent._ClientCache."
        + ("get_sync" if sync else "get_async"),
        return_value=client,
    ):
        if sync:
            update.func(**kwargs)
        else:
            await update.coroutine(**kwargs)

    assert (session_sets.owner(task_id) == "parent") is linked


def test_every_agent_has_the_editors_tools(monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    from EvoScientist.EvoScientist import (
        _get_default_middleware,
        _inject_subagent_middleware,
    )
    from EvoScientist.paths import Workspace

    model = MagicMock(profile={"max_input_tokens": 200_000})
    monkeypatch.setattr("EvoScientist.EvoScientist._ensure_chat_model", lambda: model)
    workspace = Workspace(tmp_path)
    subagent = {"name": "helper"}
    _inject_subagent_middleware([subagent], workspace=workspace)

    for stack in (
        _get_default_middleware(workspace=workspace),
        _get_default_middleware(workspace=workspace, for_async_subagent=True),
        subagent["middleware"],
    ):
        assert [m.name for m in stack].count("session_mcp") == 1


# --- the routes and the adapter ------------------------------------------------


@pytest.fixture
def routes(monkeypatch, no_workspace_setup):
    """The server's own app, with its lifespan and secret."""
    from starlette.testclient import TestClient

    from EvoScientist import local_secret
    from EvoScientist.langgraph_dev.http import app

    monkeypatch.setattr(local_secret, "_value", None)
    with TestClient(
        app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)
    ) as client:
        yield client, {local_secret.HEADER: local_secret.ensure_local_secret()}


@pytest.mark.parametrize(
    ("method", "path"), [("PUT", "mcp"), ("DELETE", "mcp"), ("POST", "mcp/renew")]
)
def test_routes_need_the_local_secret(routes, method, path):
    client, _secret = routes

    response = client.request(method, f"/api/threads/t-1/{path}", json={"servers": []})

    assert response.status_code == 403


def test_routes_attach_renew_and_close(routes):
    client, secret = routes
    url = "/api/threads/t-1/mcp"

    missing = client.post(f"{url}/renew", headers=secret)
    invalid = client.put(url, json={"servers": [{}]}, headers=secret)
    put = client.put(
        url, json={"servers": [{"name": "s", "transport": "x"}]}, headers=secret
    )
    renewed = client.post(f"{url}/renew", headers=secret)
    client.delete(url, headers=secret)
    closed = client.post(f"{url}/renew", headers=secret)

    assert (missing.status_code, invalid.status_code) == (404, 400)
    failed = {"s": {"status": "failed", "error": "unknown transport"}}
    assert put.json() == renewed.json() == {"servers": failed}
    assert (renewed.status_code, closed.status_code) == (200, 404)


def test_the_server_closes_every_set_when_it_stops(routes):
    client, secret = routes
    client.put("/api/threads/t-1/mcp", json={"servers": []}, headers=secret)

    client.__exit__(None, None, None)

    assert session_sets._SETS == {}


@pytest.fixture
def adapter(monkeypatch, tmp_path):
    """An adapter's session, talking to the server's app without a socket."""
    import EvoScientist.acp.mcp as acp_mcp
    from EvoScientist import local_secret
    from EvoScientist.langgraph_dev import registration
    from EvoScientist.langgraph_dev.http import app

    value = local_secret.ensure_local_secret()
    monkeypatch.setattr(local_secret, "_value", value)
    monkeypatch.setattr(
        registration, "secret_headers", lambda _url: {local_secret.HEADER: value}
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        partial(httpx.AsyncClient, transport=httpx.ASGITransport(app)),
    )
    monkeypatch.setattr(acp_mcp, "_RENEW_SECONDS", 0.05)
    monkeypatch.setattr(session_sets, "LEASE_SECONDS", 0.5)
    return lambda servers=None: acp_mcp.SessionMCP(
        "t-1", servers or [_counter()], str(tmp_path)
    )


async def test_the_adapter_keeps_the_set_and_closes_it(adapter, tmp_path):
    session = adapter()
    await asyncio.wait_for(session.ready(), 20)
    assert session.new_failures() == []
    tools = session_sets.tools_for("t-1")
    # The session's folder reaches a stdio server through the route too.
    where = await _tool("t-1", "counter_where").ainvoke({})
    assert Path(_text(where)).resolve() == tmp_path.resolve()

    await asyncio.sleep(1.2)  # more than two leases
    assert session_sets.tools_for("t-1") == tools  # the same connection

    await session.close()
    assert session_sets.tools_for("t-1") == []


async def test_a_prompt_gets_the_servers_back_after_a_restart(adapter, monkeypatch):
    """Whoever started the server again, at whatever address, and before the
    next renewal."""
    from EvoScientist.langgraph_dev import registration

    monkeypatch.setattr("EvoScientist.acp.mcp._RENEW_SECONDS", 600)
    session = adapter()
    await asyncio.wait_for(session.ready(), 20)
    await session_sets.close_all()  # what a restart loses
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.sdk.configured_langgraph_dev_url",
        lambda: "http://127.0.0.1:2",
    )
    secret = registration.secret_headers("")
    monkeypatch.setattr(
        registration, "secret_headers", lambda url: secret if url.endswith(":2") else {}
    )

    await asyncio.wait_for(session.ready(), 20)

    assert len(session_sets.tools_for("t-1")) == len(_TOOLS)
    session.stop()
    await _gone("t-1")


async def test_a_server_at_a_new_address_that_cannot_attach_is_reported(
    adapter, monkeypatch
):
    """It never had the set, so the statuses of the one before say nothing."""
    from EvoScientist.langgraph_dev import registration

    monkeypatch.setattr("EvoScientist.acp.mcp._RENEW_SECONDS", 600)
    session = adapter()
    await asyncio.wait_for(session.ready(), 20)
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.sdk.configured_langgraph_dev_url",
        lambda: "http://127.0.0.1:2",
    )
    monkeypatch.setattr(
        registration, "secret_headers", Mock(side_effect=RuntimeError("starting"))
    )

    await asyncio.wait_for(session.ready(), 5)

    assert session.new_failures() == [
        "the editor's MCP servers: could not attach them (starting)"
    ]
    session.stop()


async def test_a_cancelled_prompt_leaves_the_attach_running(adapter, monkeypatch):
    attached = []
    attach = session_sets.attach

    async def counted(*args):
        attached.append(args)
        return await attach(*args)

    monkeypatch.setattr(session_sets, "attach", counted)
    monkeypatch.setattr("EvoScientist.acp.mcp._RENEW_SECONDS", 600)
    session = adapter()
    await asyncio.wait_for(session.ready(), 20)
    await session_sets.close_all()  # the prompt is the first to notice
    waiting = asyncio.create_task(session.ready())
    async with asyncio.timeout(10):
        while len(attached) < 2:
            await asyncio.sleep(0)
    waiting.cancel()

    await asyncio.wait_for(session.ready(), 20)

    assert len(session_sets.tools_for("t-1")) == len(_TOOLS)
    assert len(attached) == 2
    await session.close()


async def test_a_failure_to_attach_is_reported_once(adapter, monkeypatch):
    from EvoScientist.langgraph_dev import registration

    def refuse(_url):
        raise RuntimeError("the server is older than this EvoScientist")

    monkeypatch.setattr(registration, "secret_headers", refuse)
    session = adapter()
    await asyncio.wait_for(session.ready(), 5)

    assert session.new_failures() == [
        "the editor's MCP servers: could not attach them (the server is older "
        "than this EvoScientist)"
    ]
    await asyncio.wait_for(session.ready(), 5)
    assert session.new_failures() == []
    session.stop()


async def test_a_server_is_reported_as_it_is_now(adapter, monkeypatch, tmp_path):
    """Not as it was when the session opened: the prompt may come later."""
    late = tmp_path / "late.py"
    session = adapter([{**_counter("late"), "args": [str(late)]}])
    await asyncio.wait_for(session.ready(), 20)
    assert session.new_failures() == ["late: Connection closed"]

    late.write_text(Path(_SERVER).read_text(encoding="utf-8"), encoding="utf-8")
    async with asyncio.timeout(30):
        while not session_sets.tools_for("t-1"):
            await asyncio.sleep(0.05)
    await asyncio.wait_for(session.ready(), 5)

    # It fails again, starts and never answers: that is a new failure.
    late.write_text("import time; time.sleep(600)", encoding="utf-8")
    await _tool("t-1", "late_crash").ainvoke({})
    async with asyncio.timeout(10):
        while session_sets.renew("t-1")["late"]["status"] == "connected":
            await asyncio.sleep(0.05)
    await asyncio.wait_for(session.ready(), 5)
    assert session.new_failures() == ["late: connection lost"]
    await session.close()


async def test_a_restart_during_a_renewal_is_noticed(adapter, monkeypatch):
    """The prompt that finds the server restarted does not settle for the
    renewal that the old server left hanging."""
    monkeypatch.setattr("EvoScientist.acp.mcp._RENEW_SECONDS", 600)
    session = adapter()
    await asyncio.wait_for(session.ready(), 20)
    stuck = asyncio.Event()
    send = session._send

    async def dying(*_args, **_kwargs):
        monkeypatch.setattr(session, "_send", send)
        await stuck.wait()
        raise httpx.ReadError("")

    monkeypatch.setattr(session, "_send", dying)
    renewal = asyncio.create_task(session.ready())
    await asyncio.sleep(0)
    await session_sets.close_all()
    prompt = asyncio.create_task(session.ready())
    await asyncio.sleep(0)
    stuck.set()

    await asyncio.wait_for(asyncio.gather(renewal, prompt), 20)

    assert len(session_sets.tools_for("t-1")) == len(_TOOLS)
    await session.close()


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
