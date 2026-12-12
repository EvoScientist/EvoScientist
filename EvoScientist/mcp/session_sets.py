"""MCP servers an editor session brings, held in the server's memory.

An ACP editor sends its MCP servers with each session. They are never
persisted: the adapter ``PUT``s them per thread, the server connects to each
and keeps one live connection per server (a stdio server is one process for
the life of the set), and the session middleware hands the tools to the
model. A set closes on ``DELETE``, when the adapter's held request has been
gone for :data:`GRACE_SECONDS`, or at server shutdown. The table is lost when
the server restarts; :data:`BOOT_TOKEN` tells the adapter to send it again.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from typing import Any

logger = logging.getLogger(__name__)

BOOT_TOKEN = uuid.uuid4().hex
# How long a set outlives its adapter's held request: a quick reconnect keeps
# its processes.
GRACE_SECONDS = 30.0
# A connection that dies is reopened this many times in a row before the
# server is given up on.
_RECONNECTS = 3
ENDED_MESSAGE = (
    "The editor session that provided this tool has ended, so the tool is no "
    "longer available."
)


class _Server:
    """One MCP server of a set, connected by its own task.

    The MCP session is entered and left in that task: anyio refuses to exit
    a session from another task.
    """

    def __init__(self, name: str, connection: dict[str, Any]) -> None:
        self.name = name
        self.connection = connection
        self.tools: list[Any] = []
        self.error: str | None = None
        self.ready = asyncio.Event()
        self._closing = asyncio.Event()
        self._task = asyncio.create_task(self._own(), name=f"mcp-session-{name}")

    async def _own(self) -> None:
        from langchain_mcp_adapters.sessions import create_session
        from langchain_mcp_adapters.tools import load_mcp_tools

        failures = 0
        while not self._closing.is_set():
            try:
                async with create_session(self.connection) as session:
                    await session.initialize()
                    self.tools = await load_mcp_tools(
                        session, server_name=self.name, tool_name_prefix=True
                    )
                    self.error = None
                    failures = 0
                    self.ready.set()
                    await self._closing.wait()
            except Exception as exc:  # the server failed or its connection died
                self.tools = []
                self.error = str(exc) or type(exc).__name__
                failures += 1
                logger.warning("Editor MCP server %r: %s", self.name, self.error)
                self.ready.set()
                if failures > _RECONNECTS:
                    return
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._closing.wait(), 2.0**failures)

    async def close(self) -> None:
        self._closing.set()
        try:
            await asyncio.wait_for(self._task, 10)
        except Exception:
            logger.warning("Editor MCP server %r did not close cleanly", self.name)
            self._task.cancel()


class _Set:
    def __init__(self, servers: dict[str, _Server]) -> None:
        self.servers = servers
        self.holds = 0
        self.expiry: asyncio.Task | None = None

    def tools(self) -> list[Any]:
        return [tool for server in self.servers.values() for tool in server.tools]

    async def close(self) -> None:
        if self.expiry is not None:
            self.expiry.cancel()
        await asyncio.gather(*(s.close() for s in self.servers.values()))


_SETS: dict[str, _Set] = {}
# Async sub-agent thread -> the thread whose set it uses.
_PARENTS: dict[str, str] = {}
# Thread id -> the servers of its closed set, so calls to their tools fail
# with a clear message.
_ENDED: dict[str, set[str]] = {}


def _connections(servers: list[dict[str, Any]], cwd: str | None) -> dict[str, dict]:
    """Loader connections for the editor's servers; stdio ones start in *cwd*."""
    from .client import _build_connections

    config = {server["name"]: server for server in servers}
    connections = _build_connections(config)
    for connection in connections.values():
        if connection["transport"] == "stdio" and cwd:
            connection["cwd"] = cwd
    return connections


async def attach(
    thread_id: str, servers: list[dict[str, Any]], cwd: str | None
) -> dict[str, Any]:
    """Connect *thread_id*'s servers, replacing a set it had.

    Returns each server's status (``connected`` with its tool count, or the
    error) once every server connected or failed.
    """
    from .client import _get_tools_timeout

    await detach(thread_id)
    connections = await asyncio.to_thread(_connections, servers, cwd)
    started = {name: _Server(name, conn) for name, conn in connections.items()}
    held = _SETS[thread_id] = _Set(started)
    _ENDED.pop(thread_id, None)
    statuses: dict[str, Any] = {}
    for name, server in started.items():
        timeout = _get_tools_timeout(server.connection["transport"])
        try:
            await asyncio.wait_for(server.ready.wait(), timeout)
        except TimeoutError:
            server.error = f"no answer within {timeout:g} s"
        statuses[name] = (
            {"status": "failed", "error": server.error}
            if server.error
            else {"status": "connected", "tools": len(server.tools)}
        )
    for server in servers:
        if server["name"] not in started:
            statuses[server["name"]] = {
                "status": "failed",
                "error": "unknown transport",
            }
    # From the answer on, the set closes after the grace period unless the
    # adapter holds it: it may have gone away during a slow start.
    if current(thread_id, held) and held.holds <= 0 and held.expiry is None:
        held.expiry = asyncio.create_task(_expire(thread_id, held))
    return statuses


async def detach(thread_id: str) -> None:
    """Close *thread_id*'s set now."""
    held = _SETS.pop(thread_id, None)
    if held is not None:
        _ENDED[thread_id] = set(held.servers)
        await held.close()


def hold(thread_id: str) -> _Set | None:
    """The adapter holds *thread_id*'s set open; ``None`` when it has none.

    Pass the result to :func:`release` and :func:`current`: a hold belongs to
    one set, and a set replaced by a new ``PUT`` is not the one it holds.
    """
    held = _SETS.get(thread_id)
    if held is None:
        return None
    held.holds += 1
    if held.expiry is not None:
        held.expiry.cancel()
        held.expiry = None
    return held


def current(thread_id: str, held: _Set) -> bool:
    """Whether *held* is still *thread_id*'s set."""
    return _SETS.get(thread_id) is held


def release(thread_id: str, held: _Set) -> None:
    """A hold on *held* ended: close it after the grace period unless it is
    held again."""
    held.holds -= 1
    if held.holds <= 0 and held.expiry is None:
        held.expiry = asyncio.create_task(_expire(thread_id, held))


async def _expire(thread_id: str, held: _Set) -> None:
    await asyncio.sleep(GRACE_SECONDS)
    if _SETS.get(thread_id) is held and held.holds <= 0:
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
    """Whether *tool_name* was one of *thread_id*'s editor tools, now gone.

    Tool names carry their server's name as a prefix."""
    servers = _ENDED.get(owner(thread_id), ())
    return any(tool_name.startswith(f"{server}_") for server in servers)


async def close_all() -> None:
    """Server shutdown: close every set."""
    for thread_id in list(_SETS):
        await detach(thread_id)
