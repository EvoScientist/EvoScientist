"""MCP servers an editor session brings, held in the server's memory.

An ACP editor sends its MCP servers with each session. They are never
persisted: the adapter ``PUT``s them per thread, the server connects to each
and keeps one live connection per server (a stdio server is one process for
the life of the set), and the session middleware hands the tools to the
model. A set closes on ``DELETE``, at server shutdown, or once the adapter has
not renewed it for :data:`LEASE_SECONDS`. The table is lost when the server
restarts: a renewal then finds no set, and the adapter sends it again.
"""

from __future__ import annotations

import asyncio
import logging
import re
import tempfile
import weakref
from collections.abc import Callable, Iterable
from typing import Any

from langchain_core.tools import ToolException

logger = logging.getLogger(__name__)

# A set nobody renewed for this long closes. The adapter renews it more often.
LEASE_SECONDS = 30.0
# A server that cannot be reached is tried again this many times in a row.
_RECONNECTS = 3
# How long the ping after a failed call may take before the call's error is
# returned as it is.
_PING_SECONDS = 10.0
# The longest tool name every provider takes.
_NAME_LENGTH = 64
ENDED_MESSAGE = (
    "The editor session that provided this tool has ended, so the tool is no "
    "longer available."
)
_LOST_MESSAGE = (
    "The connection to this tool's MCP server was lost and is being opened "
    "again. If the call changes something, check whether it ran before repeating "
    "it."
)


class _ConnectionEnded(ToolException):
    """A call whose server connection ended; the model gets the message."""


def _show_ended(handle: Callable[[ToolException], Any]) -> Callable[..., Any]:
    """A tool's error handler that also returns :class:`_ConnectionEnded` as
    the call's error output. The MCP handler re-raises every error it did not
    make, and a re-raised error skips the tool's end event, so a client showing
    live tool status sees the call fail only once the turn is over."""

    def handle_error(error: ToolException) -> Any:
        return str(error) if isinstance(error, _ConnectionEnded) else handle(error)

    return handle_error


def _clean(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def _prefixes(servers: Iterable[str]) -> dict[str, str]:
    """What each server's tool names start with: an editor's server name is free
    text, and providers refuse most characters. Similar names get a number."""
    prefixes: dict[str, str] = {}
    for server in servers:
        base = _clean(server)
        if not base[:1].isalpha():
            base = f"_{base}"
        prefix, n = base, 1
        while prefix in prefixes.values():
            n += 1
            prefix = f"{base}_{n}"
        prefixes[server] = prefix
    return prefixes


def _reason(exc: BaseException) -> str:
    """Why a connection failed. Other errors can quote the URL or a header, and
    with them a credential: only their type is named."""
    import httpx2

    while True:
        if isinstance(exc, BaseExceptionGroup):  # the transports' task groups
            exc = exc.exceptions[0]
        elif type(exc) is RuntimeError and exc.__cause__ is not None:
            exc = exc.__cause__  # FastMCP's "Client failed to connect: ..."
        else:
            break
    if isinstance(exc, httpx2.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    if _is_lost(exc):
        return "Connection closed"
    known = isinstance(exc, (OSError, httpx2.ConnectError))
    return (known and str(exc)) or type(exc).__name__


def _is_lost(exc: BaseException) -> bool:
    """Whether a request failed because its connection is gone."""
    from anyio import BrokenResourceError, ClosedResourceError
    from mcp import MCPError

    if isinstance(exc, MCPError):
        # Not the code: servers use the SDK's ``CONNECTION_CLOSED`` (-32000)
        # for their own errors too.
        return exc.message in ("Connection closed", "Session terminated")
    return isinstance(exc, (ClosedResourceError, BrokenResourceError))


async def _is_gone(client: Any, exc: BaseException, remote: bool) -> bool:
    """Whether a failed call's connection is gone. A restarted HTTP server
    answers an old session with its own error ("Session not found"), so after
    any MCP error a remote server is asked whether it still knows the session;
    a local process ends its session only with its pipes."""
    from mcp import MCPError

    if _is_lost(exc) or not client.is_connected():
        return True
    if not remote or not isinstance(exc, MCPError):
        return False
    try:
        await asyncio.wait_for(client.ping(), _PING_SECONDS)
    except TimeoutError:
        return False  # it just answered the call: busy, not gone
    except Exception:
        return True
    return False


class _Server:
    """One MCP server of a set, connected by its own task.

    The MCP session is entered and left in that task: anyio refuses to exit
    a session from another task.
    """

    def __init__(
        self,
        name: str,
        prefix: str,
        connection: dict[str, Any],
        names: dict[str, tuple[str, str]],
    ) -> None:
        self.name = name
        self.prefix = prefix
        self.connection = connection
        self._names = names
        self.tools: list[Any] = []
        self.error: str | None = None
        self.ready = asyncio.Event()
        self._closing = False
        self._connected = False
        # Set once the current connection is gone or has to go.
        self._left = asyncio.Event()
        self._task = asyncio.create_task(self._own(), name=f"mcp-session-{name}")

    async def _own(self) -> None:
        from langchain.mcp import as_langchain_tool

        from . import client as mcp_client

        failures = 0
        while not self._closing:
            left = self._left = asyncio.Event()
            try:
                if self.connection["transport"] == "stdio":
                    # See ``client._list_server_tools``: a blocking call on Windows.
                    await asyncio.to_thread(tempfile.gettempdir)
                async with mcp_client._fastmcp_client(self.connection) as client:
                    tools = [
                        mcp_client._with_server_message(
                            await as_langchain_tool(mcp_tool, client)
                        )
                        for mcp_tool in await client.list_tools()
                    ]
                    for tool in tools:
                        tool.coroutine = self._guarded(left, client, tool.coroutine)
                        tool.handle_tool_error = _show_ended(tool.handle_tool_error)
                    self.tools = [tool for tool in tools if self._take_name(tool)]
                    self.error = None
                    failures = 0
                    self._connected = True
                    self.ready.set()
                    try:
                        await left.wait()
                    finally:
                        self._connected = False
                        self.error = "connection lost"  # until it is back
            except Exception as exc:
                self.error = _reason(exc)
                failures += 1
                logger.log(
                    logging.DEBUG if failures > _RECONNECTS + 1 else logging.WARNING,
                    "Editor MCP server %r: %s",
                    self.name,
                    self.error,
                )
                self.ready.set()
                left.set()
                if failures > _RECONNECTS:
                    self.tools = []
                    # A command that does not start needs a new session; a
                    # remote server may be started later.
                    if self.connection["transport"] == "stdio":
                        return
                await asyncio.sleep(min(2.0 ** min(failures, 6), 60.0))

    def _take_name(self, tool: Any) -> bool:
        """Name *tool* for the model, unless another tool has that name."""
        own = (self.name, tool.name)
        name = _clean(tool.name)[:50]
        tool.name = f"{self.prefix[: _NAME_LENGTH - len(name) - 1]}_{name}"
        return self._names.setdefault(tool.name, own) == own

    def _guarded(
        self, left: asyncio.Event, client: Any, run: Callable[..., Any]
    ) -> Callable[..., Any]:
        """Run a tool's calls on this connection only, and end them with it.

        The client does not say when the connection has died, and a call made
        after it closed would quietly open a new one (a new stdio process).
        """

        async def call(**arguments: Any) -> Any:
            if not left.is_set():
                running = asyncio.ensure_future(run(**arguments))
                gone = asyncio.ensure_future(left.wait())
                try:
                    await asyncio.wait(
                        {running, gone}, return_when=asyncio.FIRST_COMPLETED
                    )
                    if running.done():
                        return running.result()
                except Exception as exc:
                    remote = self.connection["transport"] != "stdio"
                    if not await _is_gone(client, exc.__cause__ or exc, remote):
                        raise
                    if not (self._closing or left.is_set()):
                        logger.warning(
                            "Editor MCP server %r: the connection was lost during "
                            "a call",
                            self.name,
                        )
                    left.set()
                finally:
                    running.cancel()
                    gone.cancel()
            raise _ConnectionEnded(ENDED_MESSAGE if self._closing else _LOST_MESSAGE)

        return call

    def status(self) -> dict[str, Any]:
        if self.error:
            return {"status": "failed", "error": self.error}
        return {"status": "connected", "tools": len(self.tools)}

    async def close(self) -> None:
        self._closing = True
        self._left.set()
        if not self._connected:  # there is no session to leave cleanly
            self.error = "closed before it connected"
            self.ready.set()
            self._task.cancel()
        _, running = await asyncio.wait({self._task}, timeout=10)
        if running:
            logger.warning("Editor MCP server %r did not close cleanly", self.name)
            self._task.cancel()


class _Set:
    def __init__(
        self, connections: dict[str, dict[str, Any]], failed: dict[str, str]
    ) -> None:
        prefixes = _prefixes(connections)
        # Tool name -> its server and tool. Kept while the set lives: a call must
        # reach the tool the model was shown, whichever server connects later.
        names: dict[str, tuple[str, str]] = {}
        self.servers = {
            n: _Server(n, prefixes[n], c, names) for n, c in connections.items()
        }
        self.failed = failed
        self.renewed = True
        self.expiry: asyncio.Task | None = None

    def statuses(self) -> dict[str, Any]:
        return {name: s.status() for name, s in self.servers.items()} | {
            name: {"status": "failed", "error": error}
            for name, error in self.failed.items()
        }

    def tools(self) -> list[Any]:
        return [tool for server in self.servers.values() for tool in server.tools]

    async def close(self) -> None:
        if self.expiry is not None:
            self.expiry.cancel()
        await asyncio.gather(*(s.close() for s in self.servers.values()))


_SETS: dict[str, _Set] = {}
# One replacement of a thread's set at a time, in the order they came.
_LOCKS: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
# Async sub-agent thread -> the thread whose set it uses.
_PARENTS: dict[str, str] = {}
# Thread id -> the tools of its closed set, so calls to them fail with a clear
# message.
_ENDED: dict[str, set[str]] = {}


def _connections(
    servers: list[dict[str, Any]], cwd: str | None
) -> tuple[dict[str, dict], dict[str, str]]:
    """Loader connections for the editor's servers, and why the others have
    none; stdio servers start in *cwd*."""
    from .client import (
        _build_connections,
        _ensure_node_for_stdio,
        _quiet_import_langchain_mcp,
        _unresolved_node_servers,
    )

    _quiet_import_langchain_mcp()

    config = {server["name"]: server for server in servers}
    _ensure_node_for_stdio(config)
    failed = {
        name: f"{config[name]['command']} was not found on PATH. Run 'EvoSci "
        "setup' to install Node.js, then open the session again"
        for name in _unresolved_node_servers(config)
    }
    connections = _build_connections(
        {name: server for name, server in config.items() if name not in failed}
    )
    for name in config:
        if name not in connections:
            failed.setdefault(name, "unknown transport")
    for connection in connections.values():
        if connection["transport"] == "stdio" and cwd:
            connection["cwd"] = cwd
    return connections, failed


async def attach(
    thread_id: str, servers: list[dict[str, Any]], cwd: str | None
) -> dict[str, Any]:
    """Connect *thread_id*'s servers, replacing a set it had.

    Returns each server's status (``connected`` with its tool count, or the
    error) once every server connected or failed.
    """
    from .client import _get_tools_timeout

    async with _LOCKS.setdefault(thread_id, asyncio.Lock()):
        connections, failed = await asyncio.to_thread(_connections, servers, cwd)
        await detach(thread_id)
        held = _SETS[thread_id] = _Set(connections, failed)
        _ENDED.pop(thread_id, None)

    async def answer(server: _Server) -> None:
        timeout = _get_tools_timeout(server.connection["transport"])
        try:
            await asyncio.wait_for(server.ready.wait(), timeout)
        except TimeoutError:
            server.error = f"no answer within {timeout:g} s"

    try:
        await asyncio.gather(*(answer(s) for s in held.servers.values()))
    finally:
        # Only now: a slow start must not use up the first lease.
        if _SETS.get(thread_id) is held:
            held.expiry = asyncio.create_task(_expire(thread_id, held))
    return held.statuses()


async def detach(thread_id: str) -> None:
    """Close *thread_id*'s set now."""
    held = _SETS.pop(thread_id, None)
    if held is not None:
        _ENDED[thread_id] = {tool.name for tool in held.tools()}
        await held.close()


def renew(thread_id: str) -> dict[str, Any] | None:
    """Keep *thread_id*'s set for another lease. Returns each server's status
    now, or ``None`` when the thread has no set."""
    held = _SETS.get(thread_id)
    if held is None:
        return None
    held.renewed = True
    return held.statuses()


async def _expire(thread_id: str, held: _Set) -> None:
    """Close the set after a whole lease without a renewal."""
    while held.renewed:
        held.renewed = False
        await asyncio.sleep(LEASE_SECONDS)
    if _SETS.get(thread_id) is held:
        held.expiry = None
        await detach(thread_id)


def link(child_thread_id: str, parent_thread_id: str) -> None:
    """An async sub-agent's thread uses its parent's set."""
    _PARENTS[child_thread_id] = parent_thread_id


def owner(thread_id: str) -> str:
    """The thread whose set *thread_id* uses."""
    return _PARENTS.get(thread_id, thread_id)


def tools_for(thread_id: str) -> list[Any]:
    held = _SETS.get(owner(thread_id))
    return held.tools() if held is not None else []


def ended(thread_id: str, tool_name: str) -> bool:
    """Whether *tool_name* was one of *thread_id*'s editor tools, now gone."""
    return tool_name in _ENDED.get(owner(thread_id), ())


async def close_all() -> None:
    """Server shutdown: close every set."""
    await asyncio.gather(*(detach(thread_id) for thread_id in list(_SETS)))
