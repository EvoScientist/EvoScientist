"""Let the model search its MCP tools once there are too many to list.

LangChain's ``ToolSearchMiddleware`` offers ``tool_search`` and ``call_tool`` in
their place and turns a ``call_tool`` call that it accepts into a direct call of
the tool. Approvals, results and the stored conversation have the tool's own
name. The live stream of the reply says ``call_tool``, and so do later requests
while the search is on.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import Any
from uuid import uuid4

from langchain.agents.middleware import (
    AgentMiddleware,
    BM25ToolRetriever,
    ModelRequest,
    ModelResponse,
    ToolSearchMiddleware,
)
from langchain_core._api import suppress_langchain_beta_warning
from langchain_core.tools import BaseTool

from .proactive_mode import _read_proactive_mode
from .session_mcp import session_tools
from .tool_history_repair import _is_blank_tool_call_id
from .utils import _tool_name

# Up to this many MCP tools are listed like the built-in ones.
MCP_TOOL_THRESHOLD = 12
_FOUND_PER_SEARCH = 10

# Every built-in tool. The prompt and the skills tell the model to use them, so an
# MCP tool that takes one of these names stays listed.
BUILT_IN_TOOLS = frozenset(
    {
        # Core
        "think_tool",
        "task",
        "write_todos",
        "skill_manager",
        "ask_user",
        "update_goal",
        "code_interpreter",
        "tavily_search",
        # Files and shell
        "ls",
        "read_file",
        "write_file",
        "edit_file",
        "glob",
        "grep",
        "execute",
        "delete",
        # Background processes
        "run_in_background",
        "check_process",
        "list_processes",
        "stop_process",
        # Scheduled tasks
        "schedule_task",
        "list_scheduled_tasks",
        "cancel_scheduled_task",
        # Memory
        "read_memory",
        "record_observation",
        "search_observations",
        # Async sub-agents
        "start_async_task",
        "check_async_task",
        "update_async_task",
        "cancel_async_task",
        "list_async_tasks",
    }
)

_SEARCH_DESCRIPTION = (
    "Search the tools of the connected MCP servers, which are not listed until you "
    "search: {servers}. Search in English with the service and the action, such as "
    "'github list issues'. Run the tools it finds with call_tool(name, arguments). "
    f"A search returns at most {_FOUND_PER_SEARCH} tools, not everything a server "
    "offers: search again before saying that a tool does not exist."
)


def _searched(mcp_tools: Iterable[BaseTool]) -> dict[str, BaseTool]:
    """*mcp_tools* and the editor's by name, or nothing if they are few enough to list."""
    if _read_proactive_mode():
        # The turn is given no tools, but its reply could still call one.
        return {}
    # Of two tools with one name, the agent runs its own, not the editor's.
    tools = {
        tool.name: tool
        for tool in (*session_tools(), *mcp_tools)
        if tool.name not in BUILT_IN_TOOLS
    }
    # The search cannot share the names of its two tools with an MCP tool.
    if len(tools) <= MCP_TOOL_THRESHOLD or {"tool_search", "call_tool"} & tools.keys():
        return {}
    return tools


def listed_tools(tools: Sequence[Any]) -> list[Any]:
    """*tools* without the MCP tools that the model has to search for."""
    searched = _searched(
        tool for tool in tools if "mcp" in (getattr(tool, "metadata", None) or {})
    )
    return [tool for tool in tools if _tool_name(tool) not in searched]


class McpToolSearchMiddleware(ToolSearchMiddleware):
    """Hides *mcp_tools* and the editor's MCP tools behind a search."""

    # deepagents gives a middleware of this name its place in the stack and
    # passes it on to the general-purpose sub-agent.
    name = "ToolSearchMiddleware"

    # Only ``bind`` uses what this hook records, and a hook costs a checkpoint
    # per turn.
    before_agent = AgentMiddleware.before_agent

    def __init__(self, mcp_tools: Sequence[BaseTool] = ()) -> None:
        with suppress_langchain_beta_warning():
            retriever = BM25ToolRetriever(k=_FOUND_PER_SEARCH)
        super().__init__(
            searchable_tools=lambda state, runtime: [*_searched(mcp_tools).values()],
            loading="dispatch",
            retriever=retriever,
        )

    def prepare_request(
        self, request: ModelRequest, catalog: Mapping[str, BaseTool]
    ) -> ModelRequest:
        search, call = self.tools
        if not catalog:
            return request.override(
                tools=[t for t in request.tools if t is not search and t is not call]
            )
        servers = Counter(t.metadata["mcp"]["server"]["name"] for t in catalog.values())
        description = _SEARCH_DESCRIPTION.format(
            servers=", ".join(f"{name} ({count})" for name, count in servers.items())
        )
        described = search.model_copy(update={"description": description})
        request = request.override(
            tools=[described if t is search else t for t in request.tools]
        )
        return super().prepare_request(request, catalog)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> Any:
        async def repaired(request: ModelRequest) -> ModelResponse:
            response = await handler(request)
            # While the search is off, ``call_tool`` can be an MCP server's tool.
            searching = any(tool is self.tools[1] for tool in request.tools)
            for message in response.result:
                for call in getattr(message, "tool_calls", ()):
                    if call["name"] != "call_tool":
                        continue
                    # Some models leave the id blank, and LangChain then refuses
                    # the call instead of running the tool.
                    if _is_blank_tool_call_id(call["id"]):
                        call["id"] = f"call_{uuid4().hex}"
                    # Others put the tool's arguments beside its name, where
                    # LangChain does not read them.
                    args = call["args"]
                    if searching and not args.get("arguments"):
                        args["arguments"] = {
                            key: args.pop(key)
                            for key in [*args]
                            if key not in ("name", "arguments")
                        }
            return response

        return await super().awrap_model_call(request, repaired)
