"""MCP (Model Context Protocol) client integration.

Loads MCP server configurations from YAML, connects via ``langchain.mcp``,
and routes the resulting LangChain tools to the appropriate agents.
"""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import logging
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from .. import paths
from ..runtime import AsyncRuntime, AsyncRuntimeError

logger = logging.getLogger(__name__)


# =============================================================================
# MCP servers through langchain.mcp and FastMCP
# =============================================================================
#
# One FastMCP client per server: a server that fails to start leaves the others
# working, tool names stay the server's own, and ``fastmcp-slim``'s client is
# enough (a multi-server config needs FastMCP's server half). Each tool call
# opens its own connection (``_server_tool``).


@cache
def _quiet_import_langchain_mcp() -> None:
    """Import ``langchain.mcp`` without its beta warning, its log handlers and
    the settings FastMCP would read from the current folder.

    Reads files: call it off the event loop, which refuses that in the server.
    """
    from langchain_core._api import suppress_langchain_beta_warning

    no_env_file = "FASTMCP_ENV_FILE" not in os.environ
    if no_env_file:
        os.environ["FASTMCP_ENV_FILE"] = os.devnull
    try:
        # The SDK imports jsonschema only to check a first tool result.
        import jsonschema  # noqa: F401

        with suppress_langchain_beta_warning():
            import langchain.mcp  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"MCP servers are configured but the MCP client cannot be imported "
            f"({exc}). Reinstall EvoScientist, or: "
            f"pip install 'langchain>=1.6' 'fastmcp-slim[client]'"
        ) from exc
    finally:
        if no_env_file:
            os.environ.pop("FASTMCP_ENV_FILE", None)
    fastmcp_logger = logging.getLogger("fastmcp")
    fastmcp_logger.handlers.clear()
    fastmcp_logger.propagate = True
    # As quiet as MCP was before: a server's info-level log notifications
    # stay out of the application's logs.
    fastmcp_logger.setLevel(logging.WARNING)
    _stop_stdio_servers_with_the_loop()


def _stop_stdio_servers_with_the_loop() -> None:
    """Stop the stdio servers that still run when their event loop closes.

    The SDK shields a server's shutdown from its own cancel scopes only. A
    closing loop cancels the tasks themselves, and the server would live on, or
    hold up the exit until it is done.
    """
    from mcp.client import stdio

    create = getattr(stdio, "_create_platform_compatible_process", None)
    kill = getattr(stdio, "_terminate_process_tree", None)
    stop = getattr(stdio, "_stop_server_process", None)
    if create is None or kill is None or stop is None:
        logger.debug("MCP SDK layout changed: stdio servers may outlive their loop")
        return

    guards: set[asyncio.Task] = set()

    async def guard(process: Any, connection: asyncio.Task) -> None:
        try:
            await asyncio.wait([connection])
        finally:
            # Private SDK helpers: a later SDK may change them, and this runs
            # as a background task nobody awaits.
            try:
                if process.returncode is None:
                    await kill(process)
                await stop(process)  # closes its pipes, which a child may still hold
            except Exception:
                logger.debug("Could not stop an MCP stdio server", exc_info=True)

    async def create_guarded(*args: Any, **kwargs: Any) -> Any:
        process = await create(*args, **kwargs)
        task = asyncio.create_task(guard(process, asyncio.current_task()))
        guards.add(task)
        task.add_done_callback(guards.discard)
        return process

    stdio._create_platform_compatible_process = create_guarded


def _stdio_errlog_is_usable(errlog: object) -> bool:
    """Return ``True`` if *errlog* can back a subprocess ``stderr`` pipe.

    A usable errlog exposes a ``fileno()`` that resolves to a live OS file
    descriptor. Textual's ``_PrintCapture`` and similar redirected streams
    return ``-1`` (or raise), so they are rejected here. A closed stream may
    still report its former (positive) fd, so we additionally ``os.fstat``
    the descriptor to confirm it is still open.
    """
    fileno = getattr(errlog, "fileno", None)
    if not callable(fileno):
        return False
    try:
        fd = fileno()
    except Exception:
        return False
    if not isinstance(fd, int) or fd < 0:
        return False
    try:
        os.fstat(fd)
    except (OSError, OverflowError):
        return False
    return True


def _stdio_log_file() -> Any:
    """Where a stdio server's stderr goes: the console, or nowhere.

    Under the Textual TUI (and in GUI hosts) ``sys.stderr`` has no file
    descriptor, and a child started with it fails with ``[Errno 9]``.
    ``sys.__stderr__`` is the process's original console handle, which Textual
    leaves alone; without one, ``devnull``.
    """
    dunder = getattr(sys, "__stderr__", None)
    if dunder is not None and _stdio_errlog_is_usable(dunder):
        return dunder
    return Path(os.devnull)


def _http_client(**options: Any) -> Any:
    """An HTTP or SSE connection's client. A server that refuses the
    connection (a wrong token or URL) fails it with its HTTP status alone: the
    SDK reports "Server returned an error response" for streamable HTTP, and
    quotes the URL, with any key in it, for SSE."""
    import httpx2
    from mcp.shared._httpx_utils import create_mcp_http_client

    answered = False

    # Not with ``auth=`` (OAuth): its flow starts with a 401 this would raise.
    async def refused(response: Any) -> None:
        nonlocal answered
        if response.is_success:
            answered = True
        elif response.is_error and not answered:
            # Not ``raise_for_status``: its message quotes the URL, and with
            # it a key in the query.
            raise httpx2.HTTPStatusError(
                f"HTTP {response.status_code}",
                request=response.request,
                response=response,
            )

    # FastMCP's own client (without a factory) leaves redirects to the SDK.
    options.pop("follow_redirects", None)
    client = create_mcp_http_client(**options)
    client.event_hooks["response"].append(refused)
    return client


def _fastmcp_client(connection: dict[str, Any]) -> Any:
    """A FastMCP client for one server's connection (see ``_build_connections``)."""
    from fastmcp import Client
    from fastmcp.client.transports import (
        SSETransport,
        StdioTransport,
        StreamableHttpTransport,
    )

    class ServerClient(Client):
        async def list_tools_mcp(self, **kwargs: Any) -> Any:
            page = await super().list_tools_mcp(**kwargs)
            # Some servers end the list with an empty cursor.
            page.next_cursor = page.next_cursor or None
            return page

    transport = connection["transport"]
    if transport == "stdio":
        target: Any = StdioTransport(
            connection["command"],
            list(connection.get("args") or []),
            env=connection.get("env"),
            cwd=connection.get("cwd"),
            keep_alive=False,
            log_file=_stdio_log_file(),
        )
    elif transport == "sse":
        target = SSETransport(
            connection["url"],
            headers=connection.get("headers"),
            httpx_client_factory=_http_client,
        )
    else:
        # No size limit on a result: the default refuses events over 1 MiB.
        target = StreamableHttpTransport(
            connection["url"],
            headers=connection.get("headers"),
            max_sse_event_size=None,
            httpx_client_factory=_http_client,
        )
    # No time limit on a call: a tool may legitimately run long, as before.
    # No elicitation handler: the client does not offer elicitation, so a
    # server does not ask the user for input, as before.
    # ``legacy`` starts with ``initialize``, as before: ``auto`` first sends a
    # probe that older servers log, leave unanswered or exit on.
    return ServerClient(target, timeout=None, mode="legacy")


def _without_empty(schema: dict[str, Any]) -> dict[str, Any]:
    """*schema* without ``properties`` and ``required`` that are empty or null."""
    return {k: v for k, v in schema.items() if v or k not in ("properties", "required")}


async def _langchain_tool(mcp_tool: Any, client: Any, server: str) -> Any | None:
    """The LangChain tool for *mcp_tool* of the server the user calls *server*.

    ``None`` if LangChain cannot read its parameters: every model call with the
    tool would fail, and so would every search that finds it.
    """
    from langchain.mcp import as_langchain_tool
    from langchain_core.utils.function_calling import convert_to_openai_tool
    from langchain_core.utils.json_schema import dereference_refs

    tool = await as_langchain_tool(mcp_tool, client)
    # Tool search shows this name. The server's own may be a default, for some
    # with a new random part at each start.
    tool.metadata["mcp"]["server"]["name"] = server
    # A tool without parameters may leave them out or send null, and then every
    # search fails (langchain-ai/langchain#42626) or the call ends the turn.
    schema = _without_empty(tool.args_schema)
    if "$ref" in schema:
        # Empty ``properties`` would win over those it refers to. A reference that
        # cannot be resolved must not cost the server's other tools.
        with contextlib.suppress(Exception):
            schema = _without_empty(dereference_refs(schema))
    tool.args_schema = {"properties": {}, **schema}
    try:
        convert_to_openai_tool(tool)
    except Exception as exc:
        logger.warning(
            "MCP server %r: skipping tool %r, its parameters cannot be read: %r",
            server,
            tool.name,
            exc,
        )
        return None
    return _with_server_message(tool)


async def _server_tool(
    mcp_tool: Any, client: Any, server: str, connection: dict[str, Any]
) -> Any | None:
    """The LangChain tool for *mcp_tool*, with its own connection for each call.

    Overlapping calls on one FastMCP client share its session, and so a stdio
    server's process and the event loop of the first call.
    """
    from langchain.mcp import as_langchain_tool

    tool = await _langchain_tool(mcp_tool, client, server)
    if tool is None:
        return None

    async def call(**arguments: Any) -> Any:
        own = await as_langchain_tool(mcp_tool, _fastmcp_client(connection))
        return await own.coroutine(**arguments)

    tool.coroutine = call
    return tool


def _with_server_message(tool: Any) -> Any:
    """Let a failed call's error output carry the server's own message."""
    from langchain_core.tools import ToolException
    from mcp import MCPError

    describe_error = tool.handle_tool_error

    def with_server_message(error: Any) -> Any:
        try:
            content = describe_error(error)
        except ToolException:
            # An editor server's lost connection (``session_sets``). Raised, it
            # would skip the tool's end event: live views show the call running.
            return str(error)
        if isinstance(error.__cause__, MCPError):
            content[0]["text"] += f" {error.__cause__.message[:1000]}"
        return content

    tool.handle_tool_error = with_server_message
    return tool


async def _list_server_tools(name: str, connection: dict[str, Any]) -> list:
    """The LangChain tools of server *name*.

    A discovery cut short (a deadline, a failure) closes the client: FastMCP
    keeps the connection in its own task, which a cancelled call does not stop,
    so a stdio server would otherwise keep running.
    """
    if connection["transport"] == "stdio":
        # On Windows, older asyncio versions start a process through
        # ``tempfile``, which first looks for the temp folder: a blocking call.
        await asyncio.to_thread(tempfile.gettempdir)
    client = _fastmcp_client(connection)
    try:
        async with client:
            return [
                tool
                for mcp_tool in await client.list_tools()
                if (tool := await _server_tool(mcp_tool, client, name, connection))
            ]
    except BaseException:
        await asyncio.shield(client.close())
        raise


# =============================================================================
# Constants
# =============================================================================

# Regex for ${VAR} env var interpolation
ENV_VAR_RE = re.compile(r"\$\{([^}]+)\}")

# Supported transport protocols
VALID_TRANSPORTS = {"stdio", "http", "streamable_http", "sse"}
# The MCP client has no WebSocket transport (the MCP spec defines stdio and
# streamable HTTP; SSE is its older HTTP transport).
_WEBSOCKET_GONE = (
    "WebSocket MCP servers are no longer supported; use the server's HTTP "
    "endpoint instead (transport: http)"
)

# URL-based transports (share the same connection shape)
_URL_TRANSPORTS = {"http", "streamable_http", "sse"}

# Upper bound on simultaneous ``get_tools`` attempts in :func:`_load_tools`.
# Keeps stdio-server fleets from spawning 20+ subprocesses at once while
# still parallelizing the common 3–7 server case to completion.
_MAX_CONCURRENT_CONNECTIONS = 8

# Per-server time limit for ``get_tools`` inside ``langgraph dev`` (see
# :func:`_get_tools_timeout`).  A server that hasn't answered by then is
# skipped like one that failed, so a single slow server can't hold up the
# rest.  The server loads MCP tools when it first builds a project's graph,
# after it answers ``/ok``, one build at a time: a slow load holds up the
# builds waiting behind it, so this is bounded while still leaving room for a
# first ``npx -y`` launch that downloads its package.  Shutting down a stdio
# server that timed out adds up to ~4s on top (the MCP SDK's termination
# waits).
#
# It is not a hard bound on the whole load: the limit starts once a server
# gets a slot under ``_MAX_CONCURRENT_CONNECTIONS``, so with more than that
# many servers hanging, the ones queued behind them can still push the load
# past it.
_SERVER_GET_TOOLS_TIMEOUT_SECONDS = 40

# Healthy remote servers usually list tools within a few seconds; 20s leaves
# room for hosted cold starts without holding up CLI/TUI startup for 40s.
# Unlike stdio servers, they need no first-launch package download.
_NETWORK_GET_TOOLS_TIMEOUT_SECONDS = 20

# Give a timed-out server a short window to close its session before cancelling
# cleanup that may itself be waiting on a DELETE response.
_GET_TOOLS_CLEANUP_GRACE_SECONDS = 5

# Env vars forwarded to stdio MCP subprocesses on top of the MCP SDK's
# minimal default set (HOME/PATH/USER/…). Without this, servers behind
# a proxy or with a custom CA bundle silently fail with long timeouts.
# User-provided ``env`` still wins via dict merge.
_STDIO_FORWARDED_ENV_VARS = (
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "all_proxy",
    "ALL_PROXY",
    "no_proxy",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
    # Also read by node_network_env(): a user's 0 must not become our 1.
    "NODE_USE_SYSTEM_CA",
    "NODE_USE_ENV_PROXY",
)


# User-level config path
USER_CONFIG_DIR = paths.CONFIG_DIR
USER_MCP_CONFIG = USER_CONFIG_DIR / "mcp.yaml"


# =============================================================================
# Environment variable interpolation
# =============================================================================


def _interpolate_env(value: str) -> str:
    """Replace ``${VAR}`` patterns with environment variable values.

    Missing variables are replaced with an empty string and a warning is logged.
    """

    def _replace(match: re.Match) -> str:
        var = match.group(1)
        val = os.environ.get(var)
        if val is None:
            logger.warning("MCP config: env var $%s is not set", var)
            return ""
        return val

    return ENV_VAR_RE.sub(_replace, value)


def _interpolate_value(value: Any) -> Any:
    """Recursively interpolate env vars in strings, dicts, and lists."""
    if isinstance(value, str):
        return _interpolate_env(value)
    if isinstance(value, dict):
        return {k: _interpolate_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate_value(v) for v in value]
    return value


# =============================================================================
# User config persistence
# =============================================================================


def _load_user_config() -> dict[str, Any]:
    """Load the user-level MCP config, returning an empty dict if absent."""
    if USER_MCP_CONFIG.is_file():
        try:
            data = yaml.safe_load(USER_MCP_CONFIG.read_text(encoding="utf-8")) or {}
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}


def _save_user_config(config: dict[str, Any]) -> None:
    """Write *config* to the user-level MCP config file."""
    USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    USER_MCP_CONFIG.write_text(
        yaml.dump(config, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )


# =============================================================================
# CRUD operations
# =============================================================================


def _check_transport(transport: str) -> None:
    if transport == "websocket":
        raise ValueError(_WEBSOCKET_GONE)
    if transport not in VALID_TRANSPORTS:
        raise ValueError(
            f"Unknown transport {transport!r}. "
            f"Must be one of: {', '.join(sorted(VALID_TRANSPORTS))}"
        )


def add_mcp_server(
    name: str,
    transport: str,
    *,
    command: str | None = None,
    args: list[str] | None = None,
    url: str | None = None,
    headers: dict[str, str] | None = None,
    env: dict[str, str] | None = None,
    tools: list[str] | None = None,
    expose_to: list[str] | None = None,
) -> dict[str, Any]:
    """Add or replace an MCP server in the user config.

    Returns the server entry that was written.
    """
    _check_transport(transport)

    entry: dict[str, Any] = {"transport": transport}

    if transport == "stdio":
        if not command:
            raise ValueError("stdio transport requires a command")
        entry["command"] = command
        entry["args"] = args or []
        if env:
            entry["env"] = env
    else:
        if not url:
            raise ValueError(f"{transport} transport requires a url")
        entry["url"] = url
        if headers:
            entry["headers"] = headers

    if tools:
        entry["tools"] = tools
    if expose_to:
        entry["expose_to"] = expose_to

    _ensure_node_for_stdio({name: entry})
    user_cfg = _load_user_config()
    user_cfg[name] = entry
    _save_user_config(user_cfg)
    return entry


def edit_mcp_server(name: str, **fields: Any) -> dict[str, Any]:
    """Update fields on an existing MCP server entry.

    Only the provided *fields* are changed; everything else is preserved.
    Passing ``None`` for a field removes it.

    Returns the updated entry.

    Raises:
        KeyError: if *name* doesn't exist in the user config.
        ValueError: on invalid transport or missing required fields.
    """
    user_cfg = _load_user_config()
    if name not in user_cfg:
        raise KeyError(f"MCP server {name!r} not found in user config")

    entry = user_cfg[name]

    for key, value in fields.items():
        if value is None:
            entry.pop(key, None)
        else:
            entry[key] = value

    # Re-validate after edits
    transport = entry.get("transport", "")
    if transport:
        _check_transport(transport)
    if transport == "stdio" and not entry.get("command"):
        raise ValueError("stdio transport requires a command")
    if transport in _URL_TRANSPORTS and not entry.get("url"):
        raise ValueError(f"{transport} transport requires a url")

    _ensure_node_for_stdio({name: entry})
    user_cfg = _load_user_config()
    if name not in user_cfg:
        raise KeyError(f"MCP server {name!r} not found in user config")
    user_cfg[name] = entry
    _save_user_config(user_cfg)
    return entry


def remove_mcp_server(name: str) -> bool:
    """Remove an MCP server from the user config.

    Returns True if removed, False if it didn't exist.
    """
    user_cfg = _load_user_config()
    if name not in user_cfg:
        return False
    del user_cfg[name]
    _save_user_config(user_cfg)
    return True


# =============================================================================
# CLI argument parsing
# =============================================================================


def _infer_transport(target: str) -> str:
    """Return transport type inferred from *target* URL scheme."""
    if target.startswith(("ws://", "wss://")):
        return "websocket"
    if target.startswith(("http://", "https://")):
        return "http"
    return "stdio"


def build_mcp_add_kwargs(
    name: str,
    target: str,
    extra_args: list[str] | None = None,
    transport: str | None = None,
    tools: list[str] | None = None,
    expose_to: list[str] | None = None,
    headers: dict[str, str] | None = None,
    env: dict[str, str] | None = None,
) -> dict:
    """Build kwargs dict for :func:`add_mcp_server` from structured parameters.

    If *transport* is ``None`` it is inferred from *target* (URL → ``http``,
    otherwise ``stdio``).
    """
    if transport is None:
        transport = _infer_transport(target)
    kwargs: dict = {"name": name, "transport": transport}
    if transport == "stdio":
        kwargs["command"] = target
        kwargs["args"] = list(extra_args) if extra_args else []
        if env:
            kwargs["env"] = env
    else:
        kwargs["url"] = target
        if headers:
            kwargs["headers"] = headers
    if tools:
        kwargs["tools"] = tools
    if expose_to:
        kwargs["expose_to"] = expose_to
    return kwargs


def build_mcp_edit_fields(
    transport: str | None = None,
    command: str | None = None,
    url: str | None = None,
    tools: str | None = None,
    expose_to: str | None = None,
    headers: list[str] | None = None,
    env: list[str] | None = None,
) -> dict:
    """Build fields dict for :func:`edit_mcp_server` from structured parameters.

    *tools* and *expose_to* accept the string ``"none"`` to clear the field,
    or a comma-separated list.  *headers* and *env* are lists of
    ``"Key:Value"`` / ``"KEY=VALUE"`` strings respectively.
    """
    fields: dict = {}
    if transport is not None:
        fields["transport"] = transport
    if command is not None:
        fields["command"] = command
    if url is not None:
        fields["url"] = url
    if tools is not None:
        fields["tools"] = (
            None
            if tools == "none"
            else [t.strip() for t in tools.split(",") if t.strip()]
        )
    if expose_to is not None:
        fields["expose_to"] = (
            None
            if expose_to == "none"
            else [a.strip() for a in expose_to.split(",") if a.strip()]
        )
    if headers:
        hdr: dict[str, str] = {}
        for h in headers:
            if ":" in h:
                k, v = h.split(":", 1)
                hdr[k.strip()] = v.strip()
        if hdr:
            fields["headers"] = hdr
    if env:
        env_dict: dict[str, str] = {}
        for e in env:
            if "=" in e:
                k, v = e.split("=", 1)
                env_dict[k.strip()] = v.strip()
        if env_dict:
            fields["env"] = env_dict
    return fields


def parse_mcp_add_args(tokens: list[str]) -> dict:
    """Parse CLI tokens for ``/mcp add`` into kwargs for :func:`add_mcp_server`.

    Syntax::

        <name> <command-or-url> [extra-args...]
            [--transport T] [--tools t1,t2] [--expose-to a1,a2]
            [--header Key:Value]... [--env KEY=VALUE]...

    Transport defaults to ``stdio`` for commands and ``http`` for URLs.
    """
    if len(tokens) < 2:
        raise ValueError(
            "Usage: <name> <command-or-url> [args...]\n"
            "  Options: --transport T  --tools t1,t2  --expose-to agent1,agent2  --header Key:Value  --env KEY=VALUE"
        )

    name = tokens[0]

    positional: list[str] = []
    transport: str | None = None
    tools: list[str] | None = None
    expose_to: list[str] | None = None
    headers: dict[str, str] = {}
    env: dict[str, str] = {}

    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("--transport", "-T") and i + 1 < len(tokens):
            transport = tokens[i + 1]
            i += 2
        elif tok == "--tools" and i + 1 < len(tokens):
            tools = [t.strip() for t in tokens[i + 1].split(",") if t.strip()]
            i += 2
        elif tok == "--expose-to" and i + 1 < len(tokens):
            expose_to = [a.strip() for a in tokens[i + 1].split(",") if a.strip()]
            i += 2
        elif tok == "--header" and i + 1 < len(tokens):
            kv = tokens[i + 1]
            if ":" in kv:
                k, v = kv.split(":", 1)
                headers[k.strip()] = v.strip()
            i += 2
        elif tok == "--env" and i + 1 < len(tokens):
            kv = tokens[i + 1]
            if "=" in kv:
                k, v = kv.split("=", 1)
                env[k.strip()] = v.strip()
            i += 2
        elif tok == "--env-ref" and i + 1 < len(tokens):
            env[tokens[i + 1]] = "${" + tokens[i + 1] + "}"
            i += 2
        elif tok == "--":
            i += 1  # skip -- separator (used by shells, not meaningful here)
        else:
            positional.append(tok)
            i += 1

    if not positional:
        raise ValueError("A command or URL is required after the server name")

    return build_mcp_add_kwargs(
        name=name,
        target=positional[0],
        extra_args=positional[1:] or None,
        transport=transport,
        tools=tools,
        expose_to=expose_to,
        headers=headers or None,
        env=env or None,
    )


def parse_mcp_edit_args(tokens: list[str]) -> tuple[str, dict]:
    """Parse CLI tokens for ``/mcp edit`` into (name, fields).

    Syntax::

        <name> [--transport T] [--command C] [--url U]
               [--tools t1,t2] [--tools none] [--expose-to a1,a2]
               [--header Key:Value]... [--env KEY=VALUE]...

    ``--tools none`` and ``--expose-to none`` clear those fields.
    """
    if not tokens:
        raise ValueError(
            "Usage: <name> [--transport T] [--command C] [--url U] "
            "[--tools t1,t2] [--expose-to a1,a2] [--header K:V] [--env K=V]"
        )

    name = tokens[0]

    # Parse tokens into raw values
    transport_val: str | None = None
    command_val: str | None = None
    url_val: str | None = None
    args_val: list[str] | None = None
    tools_val: str | None = None
    expose_to_val: str | None = None
    header_list: list[str] = []
    env_list: list[str] = []

    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--transport" and i + 1 < len(tokens):
            transport_val = tokens[i + 1]
            i += 2
        elif tok == "--command" and i + 1 < len(tokens):
            command_val = tokens[i + 1]
            i += 2
        elif tok == "--url" and i + 1 < len(tokens):
            url_val = tokens[i + 1]
            i += 2
        elif tok == "--args" and i + 1 < len(tokens):
            args_val = tokens[i + 1].split(",")
            i += 2
        elif tok == "--tools" and i + 1 < len(tokens):
            tools_val = tokens[i + 1]
            i += 2
        elif tok == "--expose-to" and i + 1 < len(tokens):
            expose_to_val = tokens[i + 1]
            i += 2
        elif tok == "--header" and i + 1 < len(tokens):
            header_list.append(tokens[i + 1])
            i += 2
        elif tok == "--env" and i + 1 < len(tokens):
            env_list.append(tokens[i + 1])
            i += 2
        else:
            i += 1

    fields = build_mcp_edit_fields(
        transport=transport_val,
        command=command_val,
        url=url_val,
        tools=tools_val,
        expose_to=expose_to_val,
        headers=header_list or None,
        env=env_list or None,
    )
    if args_val is not None:
        fields["args"] = args_val

    if not fields:
        raise ValueError(
            "No fields to edit. Use --transport, --command, --url, --tools, --expose-to, etc."
        )

    return name, fields


# =============================================================================
# Config loading & merging
# =============================================================================


# Type each known server field must have. Other keys are not read, so they
# are not checked.
_FIELD_TYPES: dict[str, type | tuple[type, ...]] = {
    "transport": str,
    "command": str,
    "url": str,
    "args": list,
    "env": dict,
    "headers": dict,
    "tools": list,
    "expose_to": (str, list),
}
# Fields whose empty (null) value is valid: all tools, no env, no headers.
_NULLABLE_FIELDS = frozenset({"tools", "env", "headers"})


def _entry_problems(server: Any) -> list[str]:
    """Why ``load_mcp_config`` skips this ``mcp.yaml`` entry; empty if it loads."""
    if not isinstance(server, dict):
        return ["it has no settings"]
    if server.get("transport") == "websocket":
        return [_WEBSOCKET_GONE]
    problems = []
    for key, expected in _FIELD_TYPES.items():
        value = server.get(key)
        if value is None:
            if key in server and key not in _NULLABLE_FIELDS:
                problems.append(f"{key} has no value")
        elif not isinstance(value, expected):
            problems.append(f"{key} has the wrong type ({type(value).__name__})")
        elif key in ("tools", "expose_to") and not all(
            isinstance(item, str) for item in value
        ):
            problems.append(f"{key} has a non-string item")
    return problems


def skipped_mcp_servers() -> dict[str, str]:
    """The ``mcp.yaml`` entries ``load_mcp_config`` skips, with the reason."""
    return {
        name: ", ".join(problems)
        for name, server in _load_user_config().items()
        if (problems := _entry_problems(server))
    }


def load_mcp_config() -> dict[str, Any]:
    """Load MCP configuration from user config.

    Reads ``~/.config/evoscientist/mcp.yaml`` and interpolates ``${VAR}``
    environment variable references.

    Returns an empty dict if no servers are configured (MCP is optional).
    """
    if not USER_MCP_CONFIG.is_file():
        return {}

    try:
        data = yaml.safe_load(USER_MCP_CONFIG.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            return {}
    except Exception as exc:
        logger.warning("Failed to load MCP config %s: %s", USER_MCP_CONFIG, exc)
        return {}

    servers: dict[str, Any] = {}
    for name, server in data.items():
        if problems := _entry_problems(server):
            logger.warning(
                "Skipping MCP server %r in %s: %s",
                name,
                USER_MCP_CONFIG,
                ", ".join(problems),
            )
            continue
        servers[name] = server

    return _interpolate_value(servers)


_WINDOWS = os.name == "nt"


def _is_env_key(key: str, name: str) -> bool:
    """True when ``key`` names the variable ``name`` on this OS."""
    return key.upper() == name.upper() if _WINDOWS else key == name


def _server_path(server: dict[str, Any]) -> str | None:
    """The ``PATH`` a stdio server sets in its ``mcp.yaml`` env, or None. On
    POSIX the server's bare command is searched there when it starts."""
    env = server.get("env")
    if not isinstance(env, dict):
        return None
    for key, value in env.items():
        if isinstance(key, str) and isinstance(value, str) and _is_env_key(key, "PATH"):
            return value
    return None


def _node_command_on_path(command: str, server_path: str | None) -> str | None:
    """A bare ``node`` / ``npx`` / ``npm`` on the server's own ``PATH`` (from
    ``mcp.yaml``), else on ours, or None. Never the current directory: on
    Windows shutil.which() would return an npx.cmd found there."""
    from ..setup._install import which_on_path

    found = which_on_path(command, path=server_path) if server_path else None
    return found or which_on_path(command)


def _resolve_command(command: str, server_path: str | None = None) -> str:
    """Resolve a stdio command to its full path.

    Checks PATH first, then the current Python environment's bin directory
    (handles conda/venv envs where newly installed binaries may not be on PATH).
    A ``node`` / ``npx`` / ``npm`` is looked up on ``server_path`` (the server's
    own ``PATH``) first, see :func:`_node_command_on_path`. A command found is
    made absolute (``./srv.sh`` is read against the current directory), so the
    stdio transport has nothing left to look up. A command found nowhere is
    returned as given (let the OS report the error).
    """
    if os.path.isabs(command):
        return command
    if not os.path.dirname(command) and Path(command).stem.lower() in _NODE_COMMANDS:
        found = _node_command_on_path(command, server_path)
    else:
        found = shutil.which(command)
    if found:
        return os.path.abspath(found)
    candidate = os.path.join(os.path.dirname(sys.executable), command)
    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
        return candidate
    if os.name == "nt" and os.path.isfile(candidate + ".exe"):
        return candidate + ".exe"
    return command


_NODE_COMMANDS = frozenset({"node", "npx", "npm"})


def _ensure_node_for_stdio(config: dict[str, Any]) -> None:
    """Install the private Node when a stdio server runs ``node`` / ``npx`` /
    ``npm`` and that command is not on PATH.

    Covers users who never ran ``EvoSci setup``. A failed install is logged and
    the server then fails to start as it would without Node. Never installs
    inside ``langgraph dev`` (``paths.SERVER_PROCESS``): a download there would
    race the server's health deadline with its progress hidden in the server
    log, so ``ensure_server`` runs this before spawning instead. The
    server, which outlives sessions, only puts on its PATH a private Node that
    a session or ``EvoSci setup`` installed since it started, at its next MCP
    load or retry.
    """
    missing = [
        name
        for name, server in config.items()
        if server.get("transport") == "stdio"
        and (command := str(server.get("command", "")))
        and not os.path.isabs(command)
        # A path with a folder part (node_modules/.bin/npx) is not looked up
        # on PATH.
        and not os.path.dirname(command)
        and Path(command).stem.lower() in _NODE_COMMANDS
        and _node_command_on_path(command, _server_path(server)) is None
    ]
    if not missing:
        return
    from ..setup.node import activate_runtime, ensure_node, log_progress
    from ..setup.protocol import StageError

    if paths.SERVER_PROCESS:
        activate_runtime()
        return

    try:
        ensure_node(progress=log_progress(logger))
    except StageError as exc:
        logger.warning(
            f"MCP servers {', '.join(missing)} need Node.js, and installing it "
            f"failed: {exc.message}. Run 'EvoSci setup' to retry."
        )
        return
    except Exception as exc:
        # Unpacking can still raise outside StageError (zipfile's
        # NotImplementedError / RuntimeError, lzma.LZMAError). This hook runs
        # before every MCP load; letting it raise would drop all servers, not
        # just the Node ones.
        logger.warning(
            f"MCP servers {', '.join(missing)} need Node.js, and installing it "
            f"failed unexpectedly: {exc!r}. Run 'EvoSci setup' to retry.",
            exc_info=True,
        )
        return
    activate_runtime()


def _unresolved_node_servers(config: dict[str, Any]) -> list[str]:
    """Stdio servers whose bare ``node`` / ``npx`` / ``npm`` command is not on
    ``PATH``, theirs (from ``mcp.yaml``) or ours. Started anyway, the OS would take that command from the current
    directory (Windows, or a ``.`` entry on POSIX), which the lookup never
    searches, so they are reported as failed instead."""
    return [
        name
        for name, server in config.items()
        if server.get("transport") == "stdio"
        and (command := str(server.get("command", "")))
        # A path with a folder part (node_modules/.bin/npx) is started as written.
        and not os.path.dirname(command)
        and Path(command).stem.lower() in _NODE_COMMANDS
        and _resolve_command(command, _server_path(server)) == command
    ]


def _node_server_env(command: str, env: dict[Any, Any]) -> dict[str, str]:
    """What a ``node`` / ``npx`` / ``npm`` server gets on top of the forwarded
    variables: a ``PATH`` without empty or relative entries (unless the server
    set ``PATH`` in ``mcp.yaml``), the user's npm network settings, the
    npmmirror registry under ``mirror: cn`` (unless the user set a registry)
    and, for our private Node, the system-certificate and proxy switches for
    Node's own requests. On Windows ``cmd.exe`` otherwise searches the current
    directory before ``PATH``, so Node servers also get
    ``NoDefaultCurrentDirectoryInExePath`` unless their ``mcp.yaml`` env sets it.
    ``env`` is what the server gets so far, its ``mcp.yaml`` env included,
    which still wins over all of it. Only its string keys and values are read:
    a key with no value in ``mcp.yaml`` loads as None, and fails that server
    alone.
    """
    from ..setup._install import clean_path
    from ..setup.node import (
        is_private,
        node_network_env,
        npm_network_env,
        npm_registry_override,
    )

    env = {k: v for k, v in env.items() if isinstance(k, str) and isinstance(v, str)}
    extra = npm_network_env(os.environ)
    if _WINDOWS and not any(
        _is_env_key(k, "NoDefaultCurrentDirectoryInExePath") for k in env
    ):
        extra["NoDefaultCurrentDirectoryInExePath"] = "1"
    if not any(_is_env_key(k, "PATH") for k in env):
        extra["PATH"] = clean_path()
    # An unresolved command (no npx found) has no folder to read npm from; a
    # bare name would make the lookup try the current directory. npm reads the
    # server's environment: a HOME or npm_config_userconfig in mcp.yaml points
    # it at another .npmrc.
    registry = (
        npm_registry_override({**os.environ, **env}, Path(command))
        if os.path.isabs(command)
        else None
    )
    if registry is not None:
        extra["npm_config_registry"] = registry
    extra.update(node_network_env(env, private=is_private(command)))
    return extra


def _build_connections(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Turn ``mcp.yaml`` entries into the per-server connections
    ``_fastmcp_client`` reads.

    Unknown transports are skipped with a warning.
    """
    connections: dict[str, dict[str, Any]] = {}

    for name, server in config.items():
        transport = server.get("transport", "")

        if transport == "stdio":
            command = _resolve_command(server.get("command", ""), _server_path(server))
            conn: dict[str, Any] = {
                "transport": "stdio",
                "command": command,
                "args": server.get("args", []),
            }
            forwarded = {
                k: os.environ[k] for k in _STDIO_FORWARDED_ENV_VARS if k in os.environ
            }
            user_env = server.get("env") or {}
            if Path(command).stem.lower() in _NODE_COMMANDS:
                forwarded.update(_node_server_env(command, {**forwarded, **user_env}))
            merged = {**forwarded, **user_env}
            if merged:
                conn["env"] = merged
            connections[name] = conn

        elif transport in _URL_TRANSPORTS:
            conn = {
                "transport": transport,
                "url": server.get("url", ""),
            }
            if "headers" in server:
                conn["headers"] = server["headers"]
            connections[name] = conn

        else:
            logger.warning(
                "MCP server %r: unknown transport %r, skipping", name, transport
            )

    return connections


# =============================================================================
# Tool loading, filtering & routing
# =============================================================================


def _filter_tools(tools: list, allowed_names: list[str] | None) -> list:
    """Filter tools by allowlist with wildcard support.

    If *allowed_names* is ``None``, all tools pass through.

    Supports glob-style wildcards:
    - ``*`` matches any sequence of characters
    - ``?`` matches any single character
    - ``[seq]`` matches any character in seq
    - ``[!seq]`` matches any character not in seq

    Examples:
    - ``*_exa`` matches ``web_search_exa``, ``get_code_context_exa``
    - ``read_*`` matches ``read_file``, ``read_directory``
    - ``tool_[0-9]`` matches ``tool_1``, ``tool_2``, etc.
    """
    if allowed_names is None:
        return tools

    # Check if any pattern contains wildcard characters
    has_wildcards = any(
        any(char in pattern for char in "*?[]") for pattern in allowed_names
    )

    if not has_wildcards:
        # Fast path: exact matching with set lookup
        allowed_set = set(allowed_names)
        return [t for t in tools if t.name in allowed_set]

    # Wildcard matching: check each tool against all patterns
    filtered = []
    for tool in tools:
        if any(fnmatch.fnmatch(tool.name, pattern) for pattern in allowed_names):
            filtered.append(tool)
    return filtered


def _route_tools(
    config: dict[str, Any],
    server_tools: dict[str, list | Exception],
) -> dict[str, list]:
    """Group filtered tools by target agent.

    Args:
        config: Full MCP config dict (server name -> server settings).
        server_tools: server name -> list of LangChain tools from that server,
            or the error it failed with.

    Returns:
        Dict mapping agent name -> list of tools. Key ``"main"`` targets the
        main EvoScientist agent; other keys match subagent names.
    """
    by_agent: dict[str, list] = {}

    for server_name, server_cfg in config.items():
        tools = server_tools.get(server_name)
        if tools is None:
            continue
        if isinstance(tools, Exception):
            tools = []

        # Apply tool name filter
        allowed = server_cfg.get("tools")  # None means all
        filtered = _filter_tools(tools, allowed)

        # Determine target agents
        expose_to = server_cfg.get("expose_to", ["main"])
        if isinstance(expose_to, str):
            expose_to = [expose_to]

        for agent_name in expose_to:
            by_agent.setdefault(agent_name, []).extend(filtered)

    return by_agent


ProgressCallback = Callable[[str, str, str], None]
"""Per-server progress callback: ``(event, server_name, detail)``.

- ``event="start"``   — connection attempt has begun.  ``detail`` is empty.
- ``event="success"`` — tools fetched.  ``detail`` is the count as a string.
- ``event="error"``   — failed.  ``detail`` is the exception message.
"""


def _get_tools_timeout(transport: str) -> float | None:
    """The default ``get_tools`` limit for this transport and process.

    URL transports always have a discovery deadline. Stdio servers have a
    deadline only inside ``langgraph dev`` (``paths.SERVER_PROCESS``),
    whose health check gives up after 60s. CLI/TUI stdio discovery may wait
    as long as needed for first-launch package downloads.
    """
    if transport in _URL_TRANSPORTS:
        return _NETWORK_GET_TOOLS_TIMEOUT_SECONDS
    if paths.SERVER_PROCESS:
        return _SERVER_GET_TOOLS_TIMEOUT_SECONDS
    return None


class DiscoveryTimeout(TimeoutError):
    """An MCP server did not return its tools in the time it had."""


async def _load_tools(
    config: dict[str, Any],
    *,
    on_progress: ProgressCallback | None = None,
    timeout: float | None = None,
) -> dict[str, list | Exception]:
    """Connect to MCP servers and retrieve tools.

    Returns a dict of server name -> list of LangChain tools, or the error the
    server failed with.

    Args:
        timeout: Seconds each server gets to return its tools before it is
            skipped like a failed one. With ``None``, network servers use the
            default discovery budget. Stdio servers wait as long as needed in
            the CLI/TUI, or use the server health budget in ``langgraph dev``.

    Raises:
        ImportError: if the MCP client cannot be imported.
    """
    await asyncio.to_thread(_quiet_import_langchain_mcp)

    # May download Node (in the CLI process only); off the event loop so the
    # running session stays responsive.
    await asyncio.to_thread(_ensure_node_for_stdio, config)
    # Looking commands up on PATH touches the disk (``os.access``), which
    # blockbuster refuses on an event loop inside ``langgraph dev``.
    unresolved = await asyncio.to_thread(_unresolved_node_servers, config)
    # Off the event loop too: under mirror: cn the first Node server runs
    # `npm config get registry`.
    connections = await asyncio.to_thread(
        _build_connections,
        {name: server for name, server in config.items() if name not in unresolved},
    )

    def _report(event: str, name: str, detail: str = "") -> None:
        if on_progress is None:
            return
        try:
            on_progress(event, name, detail)
        except Exception:
            # Progress callbacks are UI glue — never let their bugs break
            # the actual MCP load.
            logger.debug("MCP progress callback raised", exc_info=True)

    def _fail(name: str, error: Exception) -> tuple[str, Exception]:
        # When the caller wired up ``on_progress`` they own the
        # user-facing display; downgrade the logger so we don't
        # double-print.
        if on_progress is None:
            logger.warning("MCP server %r: failed to load tools: %s", name, error)
        else:
            logger.debug("MCP server %r: failed to load tools: %s", name, error)
        _report("error", name, str(error))
        return name, error

    skipped: dict[str, Exception] = {}
    for name in unresolved:
        _report("start", name)
        command = config[name]["command"]
        skipped[name] = FileNotFoundError(
            f"{command} was not found on PATH. Run 'EvoSci setup' to install Node.js"
        )
        _fail(name, skipped[name])
    if not connections:
        return skipped

    # Cap in-flight connections so a user with many servers doesn't
    # spawn all their stdio subprocesses at once (fd/ulimit pressure,
    # load spikes).  The cap still parallelizes ~an order of magnitude
    # better than the old serial loop.
    sem = asyncio.Semaphore(_MAX_CONCURRENT_CONNECTIONS)

    async def _fetch(name: str) -> tuple[str, list | Exception]:
        async with sem:
            _report("start", name)
            server_timeout = (
                timeout
                if timeout is not None
                else _get_tools_timeout(connections[name]["transport"])
            )
            deadline = asyncio.timeout(server_timeout)
            backstop = asyncio.timeout(
                None
                if server_timeout is None
                else server_timeout + _GET_TOOLS_CLEANUP_GRACE_SECONDS
            )
            try:
                async with backstop, deadline:
                    tools = await _list_server_tools(name, connections[name])
                logger.info("MCP server %r: loaded %d tool(s)", name, len(tools))
                _report("success", name, str(len(tools)))
                return name, tools
            except Exception as exc:
                # Only our own deadline gets the "timed out" message.  A
                # TimeoutError raised inside the discovery (a handshake,
                # ``socket.timeout``) keeps its real error.
                if isinstance(exc, TimeoutError) and deadline.expired():
                    exc = DiscoveryTimeout(f"timed out after {server_timeout}s")
                return _fail(name, exc)

    # ``return_exceptions=False`` is fine because ``_fetch`` already
    # swallows errors per server.
    results = await asyncio.gather(*(_fetch(name) for name in connections))
    return {**skipped, **dict(results)}


async def aload_mcp_tools(
    config: dict[str, Any] | None = None,
    *,
    on_progress: ProgressCallback | None = None,
) -> dict[str, list]:
    """Async version of :func:`load_mcp_tools`.

    Prefer this when already inside an async context (e.g. Jupyter, async CLI).

    Args:
        config: Optional pre-loaded MCP config dict.  When ``None``,
            loads from ``~/.config/evoscientist/mcp.yaml``.
        on_progress: Optional callback invoked per server with
            ``(event, server_name, detail)``.  See :data:`ProgressCallback`.
    """
    if config is None:
        config = load_mcp_config()
    if not config:
        return {}
    try:
        server_tools = await _load_tools(config, on_progress=on_progress)
    except Exception as exc:
        logger.warning("MCP tool loading failed: %s", exc)
        return {}
    return _route_tools(config, server_tools)


def load_server_tools(
    config: dict[str, Any],
    *,
    on_progress: ProgressCallback | None = None,
    runtime: AsyncRuntime | None = None,
) -> dict[str, list | Exception]:
    """Sync version of :func:`_load_tools`, on *runtime* or one of its own.

    A load that fails as a whole returns nothing.
    """
    if not config:
        return {}

    if runtime is None:
        owned_runtime = AsyncRuntime(thread_name="evosci-mcp-runtime")
        owned_runtime.start()
        try:
            return load_server_tools(
                config,
                on_progress=on_progress,
                runtime=owned_runtime,
            )
        finally:
            # A name lookup that hangs cannot be cancelled. It must not cost the
            # loaded tools: the runtime ends by itself once the lookup returns.
            with contextlib.suppress(TimeoutError):
                owned_runtime.close()

    try:
        return runtime.run_sync(lambda: _load_tools(config, on_progress=on_progress))
    except AsyncRuntimeError as exc:
        # A bridge lifecycle/call-site error is not an MCP availability
        # failure.  In particular, hiding a running-loop violation here makes
        # callers cache an empty tool set for the rest of the process.
        if "cannot block a running event loop" in str(exc):
            raise AsyncRuntimeError(
                "load_mcp_tools() cannot run inside an async context; use "
                "`await aload_mcp_tools(config, on_progress=...)` instead"
            ) from exc
        raise
    except Exception as exc:
        logger.warning("MCP tool loading failed: %s", exc)
        return {}


def load_mcp_tools(
    config: dict[str, Any] | None = None,
    *,
    on_progress: ProgressCallback | None = None,
    runtime: AsyncRuntime | None = None,
) -> dict[str, list]:
    """Load MCP tools and return them grouped by target agent.

    This is the main synchronous entry point. It:
    1. Loads user config from ``~/.config/evoscientist/mcp.yaml``
    2. Connects to each configured MCP server
    3. Filters tools per server allowlist
    4. Routes tools to target agents

    Args:
        config: Optional pre-loaded MCP config dict.  When ``None``,
            loads from ``~/.config/evoscientist/mcp.yaml``.  Passing a
            pre-loaded config avoids duplicate env-var interpolation
            warnings when the caller has already loaded the config.
        on_progress: Optional callback invoked per server with
            ``(event, server_name, detail)``.  See :data:`ProgressCallback`.
        runtime: Runtime that owns MCP discovery work. When omitted, this
            function creates one scoped to this call. The returned adapters
            open a fresh MCP session for each tool call and do not retain the
            discovery loop.

    Returns:
        Dict mapping agent name -> list of LangChain ``BaseTool`` objects.
        Key ``"main"`` = main agent. Other keys = subagent names.
        Returns empty dict if no MCP servers are configured.
    """
    if config is None:
        config = load_mcp_config()
    return _route_tools(
        config, load_server_tools(config, on_progress=on_progress, runtime=runtime)
    )
