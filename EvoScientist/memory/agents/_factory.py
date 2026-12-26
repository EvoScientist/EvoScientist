"""Shared construction helpers for background EvoMemory agents."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from deepagents.backends.protocol import BackendProtocol
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph

from ... import paths as _paths
from ...paths import Workspace
from ..types import MEMORY_AGENT_RECURSION_LIMIT

MEMORY_MAINTENANCE_EXCLUDED_TOOLS = frozenset(
    {
        "delete",
        "edit_file",
        "execute",
        "task",
        "write_file",
        "write_todos",
    }
)


@dataclass(frozen=True, slots=True)
class MemoryAgentPaths:
    memory_dir: Path
    workspace_dir: Path


def resolve_memory_agent_paths(
    *,
    workspace: Workspace,
    memory_dir: str | Path | None = None,
) -> MemoryAgentPaths:
    """Resolve the workspace and memory roots for a memory graph."""
    resolved_memory_dir = Path(
        _paths.MEMORIES_DIR if memory_dir is None else memory_dir
    ).expanduser()
    return MemoryAgentPaths(
        memory_dir=resolved_memory_dir,
        workspace_dir=workspace.root,
    )


def memory_agent_middleware(
    *extra_middleware: AgentMiddleware,
    excluded_tools: Iterable[str] = MEMORY_MAINTENANCE_EXCLUDED_TOOLS,
    unattended_retry: bool = False,
) -> list[AgentMiddleware]:
    """Compose the standard middleware stack for the background memory agents."""
    from deepagents.middleware._tool_exclusion import _ToolExclusionMiddleware

    from ...EvoScientist import _model_retry_middleware
    from ...middleware.error_normalization import ErrorNormalizationMiddleware
    from ...middleware.tool_error_handler import ToolErrorHandlerMiddleware
    from ...middleware.tool_history_repair import ToolHistoryRepairMiddleware

    middleware: list[AgentMiddleware] = [
        # Workers and the linker share the server's run slots between turns, so
        # they keep the short budget; AutoSkills runs alone on a schedule.
        _model_retry_middleware(
            unattended=unattended_retry, follow_auto_mode=False, honor_run_key=False
        ),
        # Inside the retry: provider-SDK exceptions reach it normalized.
        ErrorNormalizationMiddleware(),
        ToolErrorHandlerMiddleware(),
        ToolHistoryRepairMiddleware(),
        *extra_middleware,
    ]
    excluded = frozenset(excluded_tools)
    if excluded:
        middleware.append(_ToolExclusionMiddleware(excluded=excluded))
    return middleware


def build_memory_agent_graph(
    *,
    name: str,
    system_prompt: str,
    memory_dir: str | Path,
    workspace_dir: str | Path,
    tools: Sequence[BaseTool],
    middleware: Sequence[AgentMiddleware],
    recursion_limit: int = MEMORY_AGENT_RECURSION_LIMIT,
    skills: list[str] | None = None,
    backend: BackendProtocol | None = None,
) -> CompiledStateGraph:
    """Build a background memory graph with the shared model/backend wiring."""
    from deepagents import create_deep_agent

    from ...backends import build_memory_agent_backend
    from ...EvoScientist import _ensure_auxiliary_chat_model

    model = _ensure_auxiliary_chat_model()

    if backend is None:
        backend = build_memory_agent_backend(
            workspace_dir=workspace_dir,
            memory_dir=memory_dir,
        )

    agent = create_deep_agent(
        name=name,
        model=model,
        system_prompt=system_prompt,
        tools=list(tools),
        backend=backend,
        middleware=list(middleware),
        subagents=[],
        skills=skills,
    )
    return agent.with_config({"recursion_limit": recursion_limit})
