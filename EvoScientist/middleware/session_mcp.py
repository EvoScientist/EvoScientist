"""Give the model the MCP tools an editor session attached to its thread.

The tools live in the server's memory (``mcp.session_sets``), keyed by thread
id, and change while a graph is cached: they are added at each model call and
executed here, since the graph was built without them. A tool of ``mcp.yaml``
gives way to the editor's of the same name: its server can connect in the
middle of a chat that uses the editor's. An async sub-agent uses the set of
the thread that launched it. Once a set has closed, calls to its tools get an
error that says so, unless ``mcp.yaml`` has a tool of that name, and the agent
carries on.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from ..mcp import session_sets
from .memory import _current_thread_id
from .proactive_mode import _read_proactive_mode
from .utils import _tool_name, is_mcp_tool


def session_tools() -> list[Any]:
    """The MCP tools an editor attached to the thread that runs."""
    thread_id = _current_thread_id()
    if thread_id is None or _read_proactive_mode():
        return []
    return session_sets.tools_for(thread_id)


class SessionMCPMiddleware(AgentMiddleware):
    """Adds the thread's editor MCP tools to model calls and runs them."""

    name = "session_mcp"

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        # The editor's tools are asynchronous: synchronous runs go without them.
        return handler(request)

    async def awrap_model_call(
        self, request: Any, handler: Callable[[Any], Awaitable[Any]]
    ) -> Any:
        if editors := {tool.name: tool for tool in session_tools()}:
            # Providers refuse a request that names two tools alike.
            tools = [
                tool
                for tool in request.tools
                if not (is_mcp_tool(tool) and tool.name in editors)
            ]
            taken = {_tool_name(tool) for tool in tools}
            tools += [tool for name, tool in editors.items() if name not in taken]
            request = request.override(tools=tools)
        return await handler(request)

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        # Overriding one tool hook puts this middleware in both chains, and
        # the base sync hook raises: synchronous runs have no editor tools.
        return handler(request)

    async def awrap_tool_call(
        self, request: Any, handler: Callable[[Any], Awaitable[Any]]
    ) -> Any:
        if request.tool is not None and not is_mcp_tool(request.tool):
            return await handler(request)
        name = request.tool_call.get("name")
        tool = next((t for t in session_tools() if t.name == name), request.tool)
        if tool is not None:
            return await handler(request.override(tool=tool))
        thread_id = _current_thread_id()
        if thread_id is not None and session_sets.ended(thread_id, str(name)):
            return ToolMessage(
                content=session_sets.ENDED_MESSAGE,
                tool_call_id=request.tool_call.get("id") or "",
                name=name,
                status="error",
            )
        return await handler(request)
