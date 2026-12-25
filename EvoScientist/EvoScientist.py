"""EvoScientist Agent graph construction.

This module defines the agent graph and its factory functions.  All heavy
initialization (deepagents, backends, LLM, middleware) is deferred to first
use so that importing this module is fast and non-agent CLI commands
(``EvoSci config list``, ``EvoSci onboard``) never pay the cost.

Usage:
    from EvoScientist import EvoScientist_agent
    from EvoScientist.stream.events import stream_agent_events

    # Notebook / programmatic usage
    async for event in stream_agent_events(
        EvoScientist_agent, "your question", thread_id="1"
    ):
        ...
"""

import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from langchain.agents.middleware import (
    AgentMiddleware,
    TodoListMiddleware,
)

from . import paths as _paths_mod
from .agent_shell import uses_bash
from .config import (
    MemoryControls,
    MemoryObservationTarget,
    apply_config_to_env,
    get_effective_config,
)
from .memory import MemorySourceType
from .paths import (
    SessionDirs,
    Workspace,
    process_session_dirs,
    resolve_virtual_path,
)
from .prompts import get_system_prompt

# Suppress noisy warnings from deepagents skill loader (non-string frontmatter fields, etc.)
logging.getLogger("deepagents.middleware.skills").setLevel(logging.ERROR)

if TYPE_CHECKING:
    from deepagents.backends.protocol import BackendProtocol
    from langchain.agents.middleware import InterruptOnConfig
    from langgraph.graph.state import CompiledStateGraph

    from .middleware.events import MiddlewareEventSink
    from .runtime import AsyncRuntime

# =============================================================================
# Constants
# =============================================================================

SUBAGENTS_CONFIG = Path(__file__).parent / "subagents"
SKILLS_DIR = str(Path(__file__).parent / "skills")
DEFAULT_SKILL_SOURCES = ("/skills/",)

# Tools requiring human approval on attended agents (deepagents 0.7.0 ships a
# recursive `delete` FS tool that would otherwise bypass the execute blocklist).
HITL_INTERRUPT_ON: dict[str, bool] = {
    "execute": True,
    "run_in_background": True,
    "schedule_task": True,
    "delete": True,
}

# =============================================================================
# Lazy state — initialized on first use, not at import time
# =============================================================================

_config = None
_chat_model = None
# Track the (model, provider) binding of _chat_model so cache invalidates
# when config.model/provider change (e.g. via /model). Without this,
# _ensure_chat_model() returns the stale cached instance even after
# _ensure_config(new_cfg) has overwritten the active config — causing
# /model switch to lag one step (see issue #179).
_chat_model_key: tuple[str | None, str | None] | None = None

# Auxiliary model for background/helper LLM calls (memory workers + main-agent
# tool selector). Cached separately from the main model; falls back to the main
# instance when the auxiliary_* config fields are empty (see
# _ensure_auxiliary_chat_model).
_auxiliary_chat_model = None
_auxiliary_chat_model_key: tuple[str | None, str | None] | None = None

# Cache MCP tools by the effective config signature to avoid reconnecting
# to MCP servers on every `/new` when config is unchanged.
_MCP_TOOLS_CACHE_KEY: str | None = None
_MCP_TOOLS_CACHE_VALUE: dict[str, list] | None = None

# Default agent (no checkpointer) — used by LangSmith / notebooks; the server
# builds its graphs per project (``build_main_graph``).
# Lazily constructed on first access so MCP tools are included without
# spawning subprocesses at import time.
_EvoScientist_agent = None


# =============================================================================
# Lazy initialization helpers
# =============================================================================


def set_active_config(cfg) -> None:
    """Commit *cfg* as the active module config.

    Public commit path for callers (e.g. ``/model``) that built an agent on
    the pure ``create_cli_agent(config=..., chat_model=...)`` path and now
    want it to become the session-wide active config.  This is the write half
    of ``_ensure_config(cfg)`` extracted so the pure path can defer the commit
    until the agent has been built successfully.
    """
    global _config
    _config = cfg
    apply_config_to_env(cfg)


def _apply_env_from_config(cfg) -> None:
    """Apply *cfg*'s API-key env vars without caching it as ``_config``.

    ``apply_config_to_env`` is set-if-unset (guards on ``not
    os.environ.get(...)``), so this is idempotent and safe to call on the pure
    path, where no module globals may be written.
    """
    apply_config_to_env(cfg)


def _ensure_config(config=None):
    """Return cached config.  If *config* is passed, cache and use it."""
    if config is not None:
        set_active_config(config)
    if _config is None:
        set_active_config(get_effective_config())
    return _config


def _build_chat_model(cfg):
    """Build a chat model from *cfg* without writing any module globals.

    Pure-construction counterpart to ``_ensure_chat_model``: used by ``/model``
    to verify a switch before committing, and threaded into
    ``create_cli_agent(chat_model=...)`` so the new agent binds the requested
    model without touching the cached ``_chat_model``.
    """
    from .llm import get_chat_model

    return get_chat_model(model=cfg.model, provider=cfg.provider)


def _replace_chat_model(instance, key: tuple[str | None, str | None]) -> None:
    """Install a new chat model and propagate the related invariants.

    Single write point for ``_chat_model`` / ``_chat_model_key`` /
    ``_EvoScientist_agent``: both ``_ensure_chat_model`` (cache-miss
    rebuild) and ``set_chat_model`` (explicit switch via ``/model``)
    funnel through here so the three globals can never drift.
    """
    global _chat_model, _chat_model_key, _EvoScientist_agent
    _chat_model = instance
    _chat_model_key = key
    # The lazy default agent captured a reference to the previous
    # ``_chat_model`` at build time, so it must be rebuilt on next access.
    _EvoScientist_agent = None


def _ensure_chat_model():
    """Return cached chat model, rebuilding if cfg.model/provider changed.

    The cache key is the current config's ``(model, provider)``. If it
    differs from the key that built ``_chat_model``, rebuild — this makes
    ``create_cli_agent(config=temp_cfg)`` bind the freshly requested model
    into the new agent without requiring callers to interleave
    ``set_chat_model()`` calls in any particular order.
    """
    cfg = _ensure_config()
    key = (cfg.model, cfg.provider)
    if _chat_model is None or _chat_model_key != key:
        _replace_chat_model(_build_chat_model(cfg), key)
    return _chat_model


def _ensure_auxiliary_chat_model():
    """Return the auxiliary chat model for background/helper LLM calls.

    Resolves ``(cfg.auxiliary_model or cfg.model, cfg.auxiliary_provider or
    cfg.provider)``. When the auxiliary fields are empty — or resolve to the same
    ``(model, provider)`` pair as the main model — returns the main
    ``_ensure_chat_model()`` instance directly, so no second client is built.
    Otherwise it is cached separately under its own key. Onboard sets the
    provider alongside the model, so the ``or cfg.provider`` fallback only
    matters for a model set without an explicit auxiliary provider.
    """
    global _auxiliary_chat_model, _auxiliary_chat_model_key
    from .llm import get_chat_model

    cfg = _ensure_config()
    aux_model = cfg.auxiliary_model or cfg.model
    aux_provider = cfg.auxiliary_provider or cfg.provider
    if (aux_model, aux_provider) == (cfg.model, cfg.provider):
        return _ensure_chat_model()
    key = (aux_model, aux_provider)
    if _auxiliary_chat_model is None or _auxiliary_chat_model_key != key:
        _auxiliary_chat_model = get_chat_model(model=aux_model, provider=aux_provider)
        _auxiliary_chat_model_key = key
    return _auxiliary_chat_model


def set_chat_model(model: str, provider: str | None = None):
    """Replace the cached chat model with a new one.

    Called by ``/model`` to switch the LLM mid-session.  No-op when the
    cache already holds the requested ``(model, provider)`` — avoids
    spawning a second ``get_chat_model`` instance (and its HTTP client)
    under the ``/model`` flow where ``_ensure_chat_model`` has already
    rebuilt ``_chat_model`` during the preceding ``_load_agent`` call.
    Returns the current chat model instance.
    """
    from .llm import get_chat_model

    # Invalidate the auxiliary cache too: when auxiliary_* is empty it mirrors
    # the main model, so a /model switch must let it re-resolve to the new main.
    global _auxiliary_chat_model, _auxiliary_chat_model_key
    _auxiliary_chat_model = None
    _auxiliary_chat_model_key = None

    key = (model, provider)
    if _chat_model is None or _chat_model_key != key:
        _replace_chat_model(get_chat_model(model=model, provider=provider), key)
    return _chat_model


def set_chat_model_instance(instance, key: tuple[str | None, str | None]) -> None:
    """Commit an already-built chat model *instance* as the active model.

    Companion to ``set_active_config`` for the pure path: installs a model that
    ``_build_chat_model`` already constructed (e.g. during a ``/model`` verify)
    without rebuilding it, keeping ``_chat_model`` / ``_chat_model_key`` /
    ``_EvoScientist_agent`` in sync via ``_replace_chat_model``.  Unlike
    ``set_chat_model``, the caller owns the ``(model, provider)`` *key*.
    """
    _replace_chat_model(instance, key)


# =============================================================================
# MCP caching
# =============================================================================


def _load_mcp_config_once() -> tuple[str, dict]:
    """Load MCP config and return ``(signature, config)``."""
    from .mcp.client import load_mcp_config

    cfg = load_mcp_config()
    if not cfg:
        return "", {}
    try:
        sig = json.dumps(cfg, sort_keys=True, ensure_ascii=True)
    except TypeError:
        sig = repr(cfg)
    return sig, cfg


def _load_mcp_tools_cached(
    on_progress=None,
    *,
    runtime: "AsyncRuntime | None" = None,
) -> dict[str, list]:
    """Load MCP tools with config-aware caching.

    Args:
        on_progress: Optional per-server progress callback forwarded to
            :func:`EvoScientist.mcp.load_mcp_tools`.  Only invoked on a
            cache miss — cached replays don't re-emit progress events.
    """
    global _MCP_TOOLS_CACHE_KEY, _MCP_TOOLS_CACHE_VALUE

    from .mcp import load_mcp_tools

    cfg_key, cfg = _load_mcp_config_once()
    if not cfg_key:
        _MCP_TOOLS_CACHE_KEY = ""
        _MCP_TOOLS_CACHE_VALUE = {}
        return {}

    if _MCP_TOOLS_CACHE_KEY == cfg_key and _MCP_TOOLS_CACHE_VALUE is not None:
        return {k: list(v) for k, v in _MCP_TOOLS_CACHE_VALUE.items()}

    loaded = load_mcp_tools(
        config=cfg,
        on_progress=on_progress,
        runtime=runtime,
    )
    _MCP_TOOLS_CACHE_KEY = cfg_key
    _MCP_TOOLS_CACHE_VALUE = {k: list(v) for k, v in loaded.items()}
    return {k: list(v) for k, v in loaded.items()}


# =============================================================================
# Agent construction helpers
# =============================================================================


def _configured_system_prompt(
    cfg, work_dir: str | Path, backend=None, workspace: Workspace | None = None
) -> str:
    from .backends import sandboxed_shell
    from .prompts import SandboxedRun

    # In dangerous mode the agent works on the real filesystem; give it the real
    # cwd so it can use absolute paths instead of the virtual `/` workspace root.
    real_cwd = str(resolve_virtual_path(work_dir, "/")) if cfg.dangerous_mode else None
    shell = sandboxed_shell(backend)
    sandboxed = None
    if shell is not None:
        # The skills folders as configured, in the order /skills/ searches them.
        workspace_skills = workspace.skills_dir if workspace is not None else None
        skills = (workspace_skills, _paths_mod.GLOBAL_SKILLS_DIR, SKILLS_DIR)
        sandboxed = SandboxedRun(
            work_dir=shell.cwd.as_posix(),
            skills_dirs=tuple(Path(d).as_posix() for d in skills if d is not None),
            memories_dir=Path(_paths_mod.MEMORIES_DIR).as_posix(),
            launcher=str(shell.command_sandbox.state.launcher),
        )
    return get_system_prompt(
        dangerous=cfg.dangerous_mode,
        cwd=real_cwd,
        bash_on_windows=uses_bash(),
        sandboxed=sandboxed,
    )


def _inject_subagent_middleware(
    subs: list[dict],
    *,
    workspace: Workspace,
    cfg=None,
    chat_model=None,
    backend=None,
    unattended: bool = False,
    model_retry_honors_run_key: bool = True,
) -> None:
    """Ensure every subagent gets error handling and context management middleware.

    Memory middleware is keyed to the workspace root, so a ``--mode=run``
    session shares its project's memory.

    Without this, subagent tool errors are caught by LangGraph's default
    ToolNode handler which produces terse messages without tracebacks or
    retry guidance — reducing the subagent's ability to self-recover.

    *chat_model*, when provided, is forwarded to the subagents'
    ``create_context_editing_middleware`` so the pure ``create_cli_agent``
    path doesn't fall back to the global-writing ``_ensure_chat_model()``.

    *backend*, when provided, also installs the per-run summarization
    subclass. ``_ensure_general_purpose_subagent`` materializes
    ``general-purpose`` as an explicit spec, so deepagents does not build
    the auto-GP and the parent's middleware is not inherited by name.
    The spec's own list has to carry the subclass; deepagents' name merge
    then replaces the stock frozen-window instance in that subagent's
    core slot (#466).
    """
    from .backends import sandboxed_work_dir
    from .middleware import (
        ConfigurableModelMiddleware,
        ContextOverflowMapperMiddleware,
        ErrorNormalizationMiddleware,
        ExtraWritePathsMiddleware,
        FileDiffMiddleware,
        ModelRefusalDetectionMiddleware,
        SandboxedFilePathMiddleware,
        SessionMCPMiddleware,
        SkillsListingMiddleware,
        SubagentMessageTimestampMiddleware,
        ToolErrorHandlerMiddleware,
        ToolHistoryRepairMiddleware,
        WindowsFilePathMiddleware,
        create_context_editing_middleware,
        create_memory_lifecycle_middleware,
        create_memory_middleware,
        create_per_run_summarization_middleware,
        create_runtime_context_middleware,
        default_memory_scheduler,
    )
    from .middleware.model_retry import ModelCallBoundaryMiddleware

    cfg = cfg if cfg is not None else _ensure_config()
    memory_controls = MemoryControls.from_config(cfg)
    memory_dir = str(_paths_mod.MEMORIES_DIR)
    memory_scheduler = default_memory_scheduler()
    sandboxed_dir = sandboxed_work_dir(backend)
    for sa in subs:
        name = str(sa.get("name") or "sub-agent")
        source_type = MemorySourceType.SUBAGENT
        memory_middleware = create_memory_middleware(
            memory_dir,
            workspace_dir=workspace.root,
            source_type=source_type,
            source_agent=name,
            enable_profile_memory=memory_controls.profile_enabled,
            enable_observation_memory=memory_controls.observations_enabled,
            enable_observation_tool=memory_controls.observation_tool_enabled(
                MemoryObservationTarget.AGENT
            ),
            memory_scheduler=memory_scheduler,
        )
        model_retry = _model_retry_middleware(
            cfg, unattended=unattended, honor_run_key=model_retry_honors_run_key
        )
        middleware = [
            # Retries transient provider failures around everything below.
            model_retry,
            # Right inside the retry layer — catches provider-SDK exceptions
            # from the model call (including inner middlewares) and
            # normalizes them into a non-dataclass envelope wrapper before
            # anything downstream sees them.
            ErrorNormalizationMiddleware(pass_through_refusals=True),
            # Stamps the reply of the attempt that succeeded: a failed one
            # raises before the stamp. Outside the tool error handler, so the
            # error results it builds are stamped when the tool fails. No input
            # stamp: that hook would add a checkpoint to every ``task`` call.
            SubagentMessageTimestampMiddleware(),
            # Sync subagents replay their own history to strict providers too.
            ToolHistoryRepairMiddleware(),
            # Per-run model channel: mirrors the main agent's stack so a
            # ``configurable.model`` override (server backend, propagated
            # into subgraph runs) also swaps the subagent's model. First in
            # the injected list so the swapped model reaches the
            # context-editing trigger sync below; a no-op when no override
            # is set (local backend passes none).
            ConfigurableModelMiddleware(),
            # Subagents share the main agent's model: use the threaded
            # ``chat_model`` on the pure path, else defer to the factory's
            # ``_ensure_chat_model()`` fallback (when ``chat_model=None``).
            create_context_editing_middleware(chat_model),
            create_runtime_context_middleware(work_dir=sandboxed_dir),
            ToolErrorHandlerMiddleware(),
            TodoListMiddleware(),
            WindowsFilePathMiddleware(),
            *(
                [
                    SandboxedFilePathMiddleware(backend),
                    FileDiffMiddleware(backend),
                    ExtraWritePathsMiddleware(backend),
                ]
                if backend is not None
                else []
            ),
            SessionMCPMiddleware(),
            ContextOverflowMapperMiddleware(),
            # Inside the retry layer: marks each provider call for the
            # stream decoder.
            ModelCallBoundaryMiddleware(),
            ModelRefusalDetectionMiddleware(),
        ]
        if memory_controls.memory_enabled:
            middleware.append(memory_middleware)
        if memory_controls.worker_needed(MemoryObservationTarget.SUBAGENT_WORKER):
            middleware.append(
                create_memory_lifecycle_middleware(
                    memory_dir,
                    workspace_dir=workspace.root,
                    project_id=memory_middleware.project_id,
                    source_type=MemorySourceType.SUBAGENT,
                    source_agent=name,
                    memory_scheduler=memory_scheduler,
                )
            )
        if backend is not None:
            if sa.get("skills"):
                middleware.append(
                    SkillsListingMiddleware(backend=backend, sources=sa["skills"])
                )
            summarization_model = (
                chat_model if chat_model is not None else _ensure_chat_model()
            )
            middleware.append(
                create_per_run_summarization_middleware(
                    summarization_model, backend, model_retry=model_retry
                )
            )
        sa.setdefault("middleware", []).extend(middleware)


def _ensure_general_purpose_subagent(subs: list[dict]) -> None:
    """Materialize DeepAgents' default subagent so our middleware wraps it."""
    from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT

    name = GENERAL_PURPOSE_SUBAGENT["name"]
    if any(sa.get("name") == name for sa in subs):
        return

    subs.insert(
        0,
        {
            **GENERAL_PURPOSE_SUBAGENT,
            "skills": list(DEFAULT_SKILL_SOURCES),
        },
    )


def _fold_expert_subagents(
    subs: list[dict], tool_registry: dict, workspace: Workspace
) -> None:
    """Append expert-skill sub-agent specs to ``subs``, guarding names.

    Each installed expert skill becomes an in-process sub-agent entry so
    the main agent's ``task`` tool (and the QuickJS ``task()`` global) can
    dispatch to it in-turn by name. The same experts independently get a
    background reach via ``build_expert_async_subagent_specs``; the two
    reaches land on separate tool schemas, so sharing the name is safe.

    Skips (with a warning) any expert whose ``name`` collides with a
    subagent already in ``subs`` or with ``general-purpose``. The reserved
    name matters because ``_ensure_general_purpose_subagent`` runs right
    after this and early-returns when it sees the slot occupied — an expert
    named ``general-purpose`` would silently take the slot and deepagents'
    default subagent prompt would never reach the agent.
    """
    from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT

    from .subagents.expert_container import build_expert_subagent_specs

    logger = logging.getLogger(__name__)
    taken = {s.get("name") for s in subs} | {GENERAL_PURPOSE_SUBAGENT["name"]}
    for spec in build_expert_subagent_specs(
        tool_registry=tool_registry, workspace=workspace
    ):
        name = spec["name"]
        if name in taken:
            logger.warning(
                "Expert skill %r collides with an existing sub-agent name; skipping.",
                name,
            )
            continue
        taken.add(name)
        subs.append(spec)


def _maybe_swap_async_subagents(
    subs: list,
    *,
    tool_registry: dict | None = None,
    cfg=None,
) -> list:
    """Replace ``_async``-flagged sub-agents with ``AsyncSubAgent`` specs when enabled.

    Reads the ``_async`` field carried through by ``utils.load_subagents._build_one``
    (sourced from each yaml's ``async: true`` flag). When
    ``config.enable_async_subagents`` is also set, those sub-agents are
    swapped from synchronous in-process dicts to ``AsyncSubAgent`` references
    pointing at the langgraph dev graph of the same name.

    The deployed graphs are built in ``EvoScientist.langgraph_dev.factories``
    and registered in ``EvoScientist/langgraph_dev/langgraph.json``.

    Adding a new async sub-agent requires no change here — flip
    ``async: true`` in its yaml and create the matching deployment graph.

    YAML tool names stay in the internal ``_tool_names`` field until this
    decision point. In-process specs resolve them against ``tool_registry``;
    swapped remote specs discard them because their graph factory resolves
    tools in its own process. All return paths strip internal fields before
    handoff, since deepagents may schema-validate the kwargs.
    """
    from .utils import resolve_subagent_tools

    cfg = cfg if cfg is not None else _ensure_config()
    tool_registry = tool_registry or {}
    if not getattr(cfg, "enable_async_subagents", False):
        # Async fully disabled: every spec will run in-process.
        for s in subs:
            resolve_subagent_tools(s, tool_registry)
            s.pop("_async", None)
        return subs

    # Guard: if the langgraph dev subprocess never came up (port conflict,
    # binary missing, etc.), routing sub-agents to a dead URL produces hangs
    # and confusing tool errors. Fall back to in-process sync delegation.
    from .langgraph_dev.manager import is_async_subagents_available

    if not is_async_subagents_available():
        logging.getLogger(__name__).warning(
            "enable_async_subagents=true but langgraph dev is not reachable; "
            "falling back to in-process sync delegation for all sub-agents."
        )
        # Every spec falls back to in-process execution.
        for s in subs:
            resolve_subagent_tools(s, tool_registry)
            s.pop("_async", None)
        return subs

    # The ``_async`` flag was set by ``utils.load_subagents._build_one`` from
    # each yaml's ``async:`` field. No need to re-parse the yaml files here.
    async_specs: dict[str, str] = {
        s["name"]: s.get("description", "") for s in subs if s.get("_async")
    }

    if not async_specs:
        for s in subs:
            resolve_subagent_tools(s, tool_registry)
            s.pop("_async", None)
        return subs

    from deepagents import AsyncSubAgent

    from .langgraph_dev.sdk import configured_langgraph_dev_url

    # Self-dispatch target: the server this process's session uses, else (in
    # the server itself) the one ``langgraph_dev_port`` and
    # ``langgraph_dev_host`` name — a wildcard bind maps back to loopback, a
    # pinned interface is honored verbatim.
    dev_url = configured_langgraph_dev_url(cfg)
    out = []
    # MCP tools routed to async sub-agents (via ``expose_to: <name>`` in
    # mcp.yaml) ARE delivered — the deployed factory
    # ``subagents/_factory.py:build_async_subagent_graph`` loads its own MCP
    # connection per server (cost: one extra MCP server subprocess per
    # exposed server, since stdio transports can't share across processes).
    for s in subs:
        name = s.get("name")
        if name in async_specs:
            out.append(
                AsyncSubAgent(
                    name=name,
                    description=async_specs[name],
                    graph_id=name,
                    url=dev_url,
                )
            )
        else:
            resolve_subagent_tools(s, tool_registry)
            s.pop("_async", None)
            out.append(s)

    return out


def _route_async_specs_through_evo_middleware(
    subs: list,
    base_middleware: list,
    *,
    workspace: Workspace,
    work_dir: str | Path | None = None,
    cfg=None,
) -> list:
    """Move ``AsyncSubAgent`` specs from ``subs`` into ``EvoAsyncSubAgentMiddleware``.

    Deepagents' ``create_deep_agent`` auto-composes the vanilla
    ``AsyncSubAgentMiddleware`` when it sees ``graph_id``-carrying entries
    in ``subagents=``. We need our payload-aware subclass to handle those
    (see ``EvoScientist/middleware/expert_async_subagent.py`` for the
    upstream-workaround rationale). To prevent the auto-composition and
    route all async dispatch through our subclass, we strip AsyncSubAgent
    specs from ``subs`` here and hand them to our middleware.

    Also folds in ``AsyncSubAgent`` specs for installed expert skills —
    all pointing at the shared ``expert-container-async`` graph, marked
    ``is_expert=True`` so the middleware requires a payload with
    ``skill_name``.

    Returns:
        ``subs`` with ``graph_id``-carrying entries removed. Safe to pass
        as ``create_deep_agent(subagents=...)`` — the async-auto-compose
        branch is skipped for empty async lists.
    """
    from .middleware.expert_async_subagent import EvoAsyncSubAgentMiddleware
    from .subagents.expert_container_async import build_expert_async_subagent_specs

    cfg = cfg if cfg is not None else _ensure_config()

    async_specs = [s for s in subs if "graph_id" in s]
    sync_subs = [s for s in subs if "graph_id" not in s]
    expert_specs = build_expert_async_subagent_specs(cfg=cfg, workspace=workspace)
    async_specs.extend(expert_specs)

    if async_specs:
        # Prepend rather than append so the ``## Async subagents`` prompt
        # section stays in the stable prefix. Appending pushes it past the
        # volatile memory tail, invalidating the cached prefix on every
        # memory change.
        base_middleware.insert(
            0,
            EvoAsyncSubAgentMiddleware(
                async_subagents=async_specs,
                workspace=workspace,
                work_dir=work_dir,
                # The construction cfg, so resolve-on-miss specs the same
                # langgraph_dev_port the construction-time specs used instead
                # of re-reading config from disk at dispatch time.
                cfg=cfg,
            ),
        )

    # Expert completions (like all async-task completions) are detected from
    # thread state by the client-side reader, so no per-agent watcher client
    # cache is needed here — the expert specs are already routed through
    # ``EvoAsyncSubAgentMiddleware`` above.
    return sync_subs


def _build_base_kwargs(
    base_backend,
    base_middleware,
    *,
    workspace: Workspace,
    work_dir: str | Path | None = None,
    cfg=None,
    chat_model=None,
):
    """Build agent kwargs *without* MCP (fast, no subprocess spawning)."""
    from .backends import sandboxed_shell
    from .tools import make_skill_manager_tool, tavily_search, think_tool
    from .utils import load_subagents

    cfg = cfg if cfg is not None else _ensure_config()
    work_dir = work_dir if work_dir is not None else workspace.root
    tool_registry = {"think_tool": think_tool}
    if os.environ.get("TAVILY_API_KEY"):
        tool_registry["tavily_search"] = tavily_search
    base_tools = [
        think_tool,
        make_skill_manager_tool(
            workspace,
            work_dir=work_dir,
            sandboxed=sandboxed_shell(base_backend) is not None,
        ),
    ]

    subs = load_subagents(
        SUBAGENTS_CONFIG,
    )
    _fold_expert_subagents(subs, tool_registry, workspace)
    _ensure_general_purpose_subagent(subs)
    _inject_subagent_middleware(
        subs,
        workspace=workspace,
        cfg=cfg,
        chat_model=chat_model,
        backend=base_backend,
    )
    subs = _maybe_swap_async_subagents(
        subs,
        tool_registry=tool_registry,
        cfg=cfg,
    )
    # Route AsyncSubAgent specs (both standard and expert) through
    # EvoAsyncSubAgentMiddleware so the payload-aware start_async_task tool
    # replaces upstream's non-parameterisable one.
    subs = _route_async_specs_through_evo_middleware(
        subs, base_middleware, workspace=workspace, work_dir=work_dir, cfg=cfg
    )
    return {
        "name": "EvoScientist",
        "model": chat_model if chat_model is not None else _ensure_chat_model(),
        "tools": list(base_tools),
        "backend": base_backend,
        "subagents": subs,
        "middleware": base_middleware,
        "system_prompt": _configured_system_prompt(
            cfg, work_dir, base_backend, workspace
        ),
        "skills": list(DEFAULT_SKILL_SOURCES),
    }


def load_mcp_and_build_kwargs(
    base_backend,
    base_middleware,
    *,
    workspace: Workspace,
    work_dir: str | Path | None = None,
    on_mcp_progress=None,
    cfg=None,
    chat_model=None,
    runtime: "AsyncRuntime | None" = None,
):
    """Load MCP tools (cached by config) and build agent kwargs.

    Re-connects to MCP servers only when the effective MCP config changes.
    Falls back to base kwargs if no MCP configured.

    Args:
        on_mcp_progress: Optional per-server progress callback.  Forwarded
            to the MCP loader so UIs can render live status.
        cfg: Explicit config to thread through instead of reading the cached
            ``_config``.  Used by the pure ``create_cli_agent`` path.
        chat_model: Explicit chat model to bind instead of
            ``_ensure_chat_model()`` (which would write module globals).
    """
    from .backends import sandboxed_shell
    from .tools import make_skill_manager_tool, tavily_search, think_tool
    from .utils import load_subagents

    cfg = cfg if cfg is not None else _ensure_config()
    work_dir = work_dir if work_dir is not None else workspace.root
    mcp_by_agent = _load_mcp_tools_cached(
        on_progress=on_mcp_progress,
        runtime=runtime,
    )
    if not mcp_by_agent:
        return _build_base_kwargs(
            base_backend,
            base_middleware,
            workspace=workspace,
            work_dir=work_dir,
            cfg=cfg,
            chat_model=chat_model,
        )

    tool_registry = {"think_tool": think_tool}
    if os.environ.get("TAVILY_API_KEY"):
        tool_registry["tavily_search"] = tavily_search
    base_tools = [
        think_tool,
        make_skill_manager_tool(
            workspace,
            work_dir=work_dir,
            sandboxed=sandboxed_shell(base_backend) is not None,
        ),
    ]

    # Fresh tool registry — start from base tools + MCP tools
    registry = dict(tool_registry)
    for tools in mcp_by_agent.values():
        for t in tools:
            registry[t.name] = t

    mcp_main = mcp_by_agent.pop("main", [])

    subs = load_subagents(
        SUBAGENTS_CONFIG,
    )
    _fold_expert_subagents(subs, registry, workspace)

    _ensure_general_purpose_subagent(subs)
    _inject_subagent_middleware(
        subs,
        workspace=workspace,
        cfg=cfg,
        chat_model=chat_model,
        backend=base_backend,
    )

    # Inject MCP tools into subagents by name
    for sa in subs:
        if sa_tools := mcp_by_agent.get(sa["name"], []):
            sa.setdefault("tools", []).extend(sa_tools)

    # Swap selected sub-agents to AsyncSubAgent (must happen AFTER MCP injection
    # since async sub-agents are remote graphs that load their own tools).
    subs = _maybe_swap_async_subagents(
        subs,
        tool_registry=registry,
        cfg=cfg,
    )
    # Mirror the base path: route AsyncSubAgent specs through
    # EvoAsyncSubAgentMiddleware so the payload-aware start_async_task tool
    # is the one composed into the main agent.
    subs = _route_async_specs_through_evo_middleware(
        subs, base_middleware, workspace=workspace, work_dir=work_dir, cfg=cfg
    )

    return {
        "name": "EvoScientist",
        "model": chat_model if chat_model is not None else _ensure_chat_model(),
        "tools": base_tools + mcp_main,
        "backend": base_backend,
        "subagents": subs,
        "middleware": base_middleware,
        "system_prompt": _configured_system_prompt(
            cfg, work_dir, base_backend, workspace
        ),
        "skills": list(DEFAULT_SKILL_SOURCES),
    }


# =============================================================================
# Default agent (langgraph dev / notebooks)
# =============================================================================


def _run_media_dir(workspace: Workspace, work_dir: str | Path) -> Path | None:
    """The media folder a sandbox rooted at *work_dir* is told about.

    See :attr:`SessionDirs.sandbox_media_dir`.
    """
    return SessionDirs(workspace, work_dir).sandbox_media_dir


def file_tool_routes(workspace: Workspace) -> "dict[str, BackendProtocol]":
    """The agent's file tool routes: path prefix to the backend it reaches.

    ``/skills/`` merges the workspace, global and built-in skill tiers;
    ``/memories/`` is the memory folder. Every other path goes to the
    sandbox, which the caller roots at its work folder.
    """
    from .backends import MemoryFilesystemBackend, MergedSkillsBackend

    return {
        "/skills/": MergedSkillsBackend(
            primary_dir=str(workspace.skills_dir),
            global_dir=str(_paths_mod.GLOBAL_SKILLS_DIR),
            secondary_dir=SKILLS_DIR,
        ),
        "/memories/": MemoryFilesystemBackend(
            root_dir=str(_paths_mod.MEMORIES_DIR),
            virtual_mode=True,
        ),
    }


def _get_default_backend(
    workspace: Workspace,
    *,
    work_dir: str | Path | None = None,
    never_pauses: bool = False,
    refuse_delete: bool = False,
):
    """Build the default composite backend for ``workspace``.

    The sandbox is rooted at ``work_dir`` (the folder the agent works in),
    which defaults to the workspace root; ``/skills/`` merges the
    workspace, global and built-in skill tiers. When ``work_dir`` is a
    ``--mode=run`` folder, channel attachments in the workspace's ``media/``
    stay readable by their real path.

    ``never_pauses`` — the graphs that never pause for a person (the async
    sub-agents, the scheduler and the async expert container) pass ``True``;
    other graphs get the same per call from the run's HITL-suppression state
    (see ``CustomSandboxBackend.run_never_pauses``).
    ``refuse_delete`` — the two research async graphs (``writing-agent`` /
    ``data-analysis-agent``) pass ``True`` so the recursive ``delete`` FS tool
    is refused and relayed to the orchestrator for approval, rather than
    deleting unattended.
    """
    from deepagents.backends import CompositeBackend

    from .backends import CustomSandboxBackend
    from .setup.agent_env import agent_shell_overrides

    cfg = _ensure_config()
    root_dir = str(work_dir if work_dir is not None else workspace.root)

    # Dangerous mode opens the workspace (`/`) route to the real filesystem;
    # the /skills/ and /memories/ routes stay confined (virtual_mode=True).
    media_dir = _run_media_dir(workspace, root_dir)
    ws_backend = CustomSandboxBackend(
        root_dir=root_dir,
        virtual_mode=True,
        timeout=cfg.sandbox_execute_timeout,
        dangerous=cfg.dangerous_mode,
        never_pauses=never_pauses,
        refuse_delete=refuse_delete,
        env=agent_shell_overrides(),
        skills_dir=workspace.skills_dir,
        media_dir=media_dir,
    )
    return CompositeBackend(default=ws_backend, routes=file_tool_routes(workspace))


def _model_retry_middleware(
    cfg=None,
    *,
    unattended: bool = False,
    honor_run_key: bool = True,
    follow_auto_mode: bool = True,
):
    """The retry layer for one middleware list; always mounted, the budget may be 0."""
    from .middleware.model_retry import ModelRetryMiddleware

    cfg = cfg if cfg is not None else _ensure_config()
    tier_unattended = unattended or (
        follow_auto_mode and bool(getattr(cfg, "auto_mode", False))
    )
    budget = (
        cfg.auto_mode_retry_wait_seconds
        if tier_unattended
        else cfg.model_retry_wait_seconds
    )
    # The config puts a malformed value back to its default itself; this only
    # meets an object built some other way, where both readers agree on no retry.
    try:
        budget = max(0, int(budget))
    except (TypeError, ValueError, OverflowError):
        budget = 0
    return ModelRetryMiddleware(
        wait_budget_seconds=budget,
        unattended=tier_unattended,
        honor_run_key=honor_run_key,
    )


def _get_default_middleware(
    *,
    workspace: Workspace,
    work_dir: str | Path | None = None,
    for_async_subagent: bool = False,
    cfg=None,
    chat_model=None,
    backend=None,
    memory_source_agent: str = "EvoScientist",
    events: "MiddlewareEventSink | None" = None,
    unattended: bool = False,
    model_retry_honors_run_key: bool = True,
    skills: Sequence[str] | None = DEFAULT_SKILL_SOURCES,
):
    """Build the default middleware list.

    Args:
        workspace: The workspace the agent serves (skills, experts).
        work_dir: The folder the agent works in: background processes start
            there and memory is keyed to it. Defaults to the workspace root.
        for_async_subagent: When True, omit middleware that would deadlock a
            deployed async sub-agent. Specifically: ``AskUserMiddleware`` uses
            ``interrupt()`` to pause the graph waiting for a user reply, but
            async sub-agents run in the ``langgraph dev`` subprocess where
            the parent only holds a ``task_id`` and has no UI path to surface
            (or resume) an interrupt — the sub-agent would hang forever the
            first time it called ``ask_user``. This mirrors the same reason
            ``subagents/_factory.py`` deliberately gives async sub-agents no
            approval middleware. Defaults to False (full middleware list)
            for the CLI's in-process agent.
        cfg: Explicit config to use instead of the cached ``_config``.
        chat_model: Explicit model to bind instead of ``_ensure_chat_model()``
            (avoids writing module globals on the pure path).
        backend: Agent backend (as passed to ``create_deep_agent``). When
            provided, the per-run-limits SummarizationMiddleware subclass is
            appended; deepagents' name-based merge then REPLACES its frozen
            built-in in place so the replacement offloads history to this
            same backend. Every graph built on a real backend — main, CLI,
            async sub-agents, expert container — passes it; only backend-less
            test assemblies omit it, leaving the stock frozen-limits built-in
            untouched.
        memory_source_agent: Attribution name for profile/observation writes.
            Async sub-agent factories pass their deployed agent name here.
        events: Frontend/session-supplied event sink. Middleware report
            tool-selection events and model-fallback notices to it.
            Defaults to the current stream run's sink for main agents; async
            sub-agent stacks are always forced to ``NoOpSink`` (they must not
            drive the main-agent widgets).
        skills: The ``skills=`` sources the graph passes to
            ``create_deep_agent``; with a backend, the skills listing lists
            them (none: no listing).
    """
    from .backends import sandboxed_work_dir
    from .middleware import (
        ConfigurableModelMiddleware,
        ContextOverflowMapperMiddleware,
        ErrorNormalizationMiddleware,
        ExtraWritePathsMiddleware,
        FileDiffMiddleware,
        MessageTimestampMiddleware,
        ModelFallbackMiddleware,
        ModelRefusalDetectionMiddleware,
        SandboxedFilePathMiddleware,
        SessionMCPMiddleware,
        SkillPinMiddleware,
        SkillsListingMiddleware,
        SkillsReloadMiddleware,
        ToolErrorHandlerMiddleware,
        ToolHistoryRepairMiddleware,
        WindowsFilePathMiddleware,
        create_active_team_middleware,
        create_code_interpreter_middleware,
        create_context_editing_middleware,
        create_memory_lifecycle_middleware,
        create_memory_middleware,
        create_per_run_summarization_middleware,
        create_proactive_mode_middleware,
        create_runtime_context_middleware,
        create_scheduler_middleware,
        create_tool_selector_middleware,
        default_memory_scheduler,
    )

    # Sink selection policy lives in middleware/events.py (single home):
    # subagent stacks get the no-op sink; main stacks get the caller-supplied
    # or run-scoped sink; main stacks in a langgraph dev subprocess
    # additionally mirror events onto the run's `custom` stream channel so
    # the server gateway can render them client-side.
    from .middleware.events import resolve_middleware_event_sink
    from .middleware.model_fallback import seed_fallback_chain
    from .middleware.model_retry import ModelCallBoundaryMiddleware

    events = resolve_middleware_event_sink(
        events, for_async_subagent=for_async_subagent
    )

    cfg = cfg if cfg is not None else _ensure_config()
    # Seed the fallback chain from the factory-resolved config: every graph
    # (main, sync/async subagent) is built through this factory, so this is
    # the single seeding site that covers every load path. First-touch only
    # (idempotent per process) and pure in-memory — the resolved ``cfg``
    # performs no disk read here, so later calls cannot clobber session edits
    # made via /model-fallback (see model_fallback._ensure_chain_initialized).
    seed_fallback_chain(cfg)
    model = chat_model if chat_model is not None else _ensure_chat_model()
    memory_dir = str(_paths_mod.MEMORIES_DIR)
    work_dir = work_dir if work_dir is not None else workspace.root
    source_type = (
        MemorySourceType.SUBAGENT if for_async_subagent else MemorySourceType.TURN
    )
    memory_controls = MemoryControls.from_config(cfg)
    memory_scheduler = default_memory_scheduler()
    worker_target = (
        MemoryObservationTarget.SUBAGENT_WORKER
        if for_async_subagent
        else MemoryObservationTarget.TURN_WORKER
    )
    # ``ConfigurableModelMiddleware`` is placed first so it wraps
    # ``ModelFallbackMiddleware``: a configurable.model override sets the
    # PRIMARY model only, leaving the fallback chain free to try its own
    # alternatives instead of re-overriding every retry to the same model.
    memory_middleware = create_memory_middleware(
        memory_dir,
        workspace_dir=workspace.root,
        source_type=source_type,
        source_agent=memory_source_agent,
        enable_profile_memory=memory_controls.profile_enabled,
        enable_observation_memory=memory_controls.observations_enabled,
        enable_observation_tool=memory_controls.observation_tool_enabled(
            MemoryObservationTarget.AGENT
        ),
        memory_scheduler=memory_scheduler,
        # First-contact intro: main agent only, and never in unattended runs.
        enable_profile_bootstrap=not for_async_subagent and not bool(cfg.auto_mode),
    )
    # Main-agent tool selection may use the auxiliary model; async sub-agents
    # keep the main model (they do real work, not a one-off helper call).
    # context_editing stays on the main model — its model only sizes the
    # context-window trigger for the main agent's own history.
    if for_async_subagent:
        tool_selector_model = model
    elif chat_model is None:
        tool_selector_model = _ensure_auxiliary_chat_model()
    else:
        aux_model = cfg.auxiliary_model or cfg.model
        aux_provider = cfg.auxiliary_provider or cfg.provider
        if (aux_model, aux_provider) == (cfg.model, cfg.provider):
            tool_selector_model = model
        else:
            from .llm import get_chat_model

            tool_selector_model = get_chat_model(model=aux_model, provider=aux_provider)
    model_retry = _model_retry_middleware(
        cfg, unattended=unattended, honor_run_key=model_retry_honors_run_key
    )
    mw = [
        # Retries transient provider failures around everything below.
        model_retry,
        # Right inside the retry layer — catches provider-SDK exceptions
        # from the model call (including exceptions surfaced through inner
        # middlewares) and normalizes them into a non-dataclass envelope
        # wrapper before anything downstream sees them.
        ErrorNormalizationMiddleware(),
        # Stamps the reply of the attempt that succeeded: a failed one
        # raises before the stamp. Outside the fallback chain, so messages
        # added mid-run get the time that attempt started.
        MessageTimestampMiddleware(),
        ToolHistoryRepairMiddleware(),
        ConfigurableModelMiddleware(),
        create_context_editing_middleware(model),
        ModelFallbackMiddleware(events=events),
        ContextOverflowMapperMiddleware(),
        ToolErrorHandlerMiddleware(),
        # deepagents 0.7.0 dropped TodoListMiddleware from its defaults;
        # EXPERIMENT_WORKFLOW planning and the todo UI pipeline require it.
        TodoListMiddleware(),
        WindowsFilePathMiddleware(),
        # On a sandboxed run: refuses paths outside the work folder, before
        # the file diff reads the file.
        *([SandboxedFilePathMiddleware(backend)] if backend is not None else []),
        # Inside the path rewrite, so it reads the path the tool uses.
        *([FileDiffMiddleware(backend)] if backend is not None else []),
        # Inside the approval middleware, so it checks a reviewer's edit.
        *([ExtraWritePathsMiddleware(backend)] if backend is not None else []),
        # Before the tool selector, so an editor's tools count toward its
        # threshold.
        SessionMCPMiddleware(),
        *create_tool_selector_middleware(
            model=tool_selector_model,
            events=events,
        ),
        # Interpreter prompt must land before runtime/memory context, so this
        # middleware sits ahead of runtime_context in the stack.
        create_code_interpreter_middleware(
            timeout=cfg.code_interpreter_timeout,
            max_result_chars=cfg.code_interpreter_max_result_chars,
        ),
        # Inside the fallback chain and the tool selector: marks each
        # provider call for the stream decoder.
        ModelCallBoundaryMiddleware(),
        ModelRefusalDetectionMiddleware(),
    ]
    if cfg.enable_scheduler and not for_async_subagent:
        mw.append(create_scheduler_middleware(workspace))
    mw.append(create_runtime_context_middleware(work_dir=sandboxed_work_dir(backend)))
    if memory_controls.memory_enabled:
        mw.append(memory_middleware)
    if memory_controls.worker_needed(worker_target):
        mw.append(
            create_memory_lifecycle_middleware(
                memory_dir,
                workspace_dir=workspace.root,
                project_id=memory_middleware.project_id,
                source_type=source_type,
                source_agent=memory_source_agent,
                memory_scheduler=memory_scheduler,
            )
        )

    if cfg.enable_ask_user and not cfg.auto_mode and not for_async_subagent:
        from .middleware.ask_user import AskUserMiddleware

        mw.insert(0, AskUserMiddleware())

    # Expert prompt for the main agent — injects the ## Experts concept every
    # turn (plus the invited-expert list when experts are invited). Inserted
    # AFTER AskUser so it sits ahead of AskUser in the stack and runs first,
    # landing its block right after ## Skills System (experts mirror skills).
    # Main agent only: a running expert graph must not inject the expert prompt
    # into its own baked-in persona.
    if not for_async_subagent:
        mw.insert(0, create_active_team_middleware(workspace))

    # Proactive shadow turns (#263) strip every tool, so the model returns a
    # text-only push or no-push decision. Inserted last at index 0 so it wraps
    # every middleware in this list: tool_selector, memory and the rest then
    # see the empty tool list. deepagents places its own core middleware
    # (skills, filesystem, sub-agents, summarization, tool-call patching)
    # outside this list; none of them calls the model. It acts only on runs
    # with configurable.proactive_mode; main agent only, since no async
    # sub-agent run carries the flag.
    if not for_async_subagent:
        mw.insert(0, create_proactive_mode_middleware())

    # Background-process tools (run_in_background / check_process / stop_process /
    # list_processes) — main agent only. Async sub-agents run on langgraph-dev and
    # must not spawn local OS processes.
    if not for_async_subagent:
        from .middleware.background import BackgroundExecutionMiddleware

        # Capture the assembly-time dangerous-mode policy (agents rebuild on config
        # change, so the flag is never staler than the agent it lives on). Process-exit
        # notifications are delivered client-side from the ``bg_processes`` thread-state
        # mirror, not pushed from here. The dangerous-command guard is NOT baked from
        # auto_approve: run_in_background derives it per call from the run's
        # HITL-suppression state, mirroring execute().
        mw.append(
            BackgroundExecutionMiddleware(
                work_dir=work_dir,
                skills_dir=workspace.skills_dir,
                dangerous=cfg.dangerous_mode,
                guard_dangerous=False,
                media_dir=_run_media_dir(workspace, work_dir),
            )
        )

    # Main agent only: /skill-name input only comes from the user.
    if not for_async_subagent:
        mw.append(SkillPinMiddleware())
    # Every run rescans, async sub-agent threads included (continued with
    # update_async_task), so the folders the skills listing names match the
    # files read_file serves; sync sub-agents never inherit skills_metadata,
    # so each task call rescans anyway.
    mw.append(SkillsReloadMiddleware())

    # SummarizationMiddleware with per-run context limits (#466): deepagents
    # installs its own (frozen on the construction model's window) inside the
    # core stack. Appending this same-named subclass makes deepagents'
    # name-based merge REPLACE the stock instance in place, so the per-run
    # limits land in the identical stack slot. Explicit subagent specs
    # (including general-purpose, which we materialize ourselves) do not
    # inherit this list; ``_inject_subagent_middleware`` installs the same
    # subclass on those specs when a backend is supplied. Without a backend,
    # leave the stock built-in (tests that build the middleware list with
    # no agent backend).
    if backend is not None:
        if skills:
            # Same name merge: replaces deepagents' skills listing in place.
            mw.append(SkillsListingMiddleware(backend=backend, sources=list(skills)))
        mw.append(
            create_per_run_summarization_middleware(
                model, backend, model_retry=model_retry
            )
        )

    # Last on purpose: after_agent hooks run in reverse order, so a revision
    # jumps back to the model before the memory worker launches or the code
    # interpreter slot is released. Same helper model as the tool selector.
    if backend is not None and not for_async_subagent:
        from .background import poll_status
        from .message_meta import this_run_messages
        from .middleware.rubric import (
            MAIN_RUBRIC_MAX_ITERATIONS,
            create_rubric_middleware,
            dev_server_reachable,
            live_task_status,
        )

        mw.append(
            create_rubric_middleware(
                model=tool_selector_model,
                backend=backend,
                max_iterations=MAIN_RUBRIC_MAX_ITERATIONS,
                prepare_messages=this_run_messages,
                require_run_marker=True,
                task_status=live_task_status,
                process_status=poll_status,
                server_available=dev_server_reachable,
                model_retry=_model_retry_middleware(
                    cfg, unattended=unattended, honor_run_key=model_retry_honors_run_key
                ),
            )
        )
        from .middleware.goal import GoalContextMiddleware, GoalMiddleware

        # After the grader in the list, which is safe only because it has no
        # end hook; its block then closes our part of the system prompt.
        mw.append(GoalContextMiddleware())
        # First: its start hook answers a /goal request before any other
        # start hook runs, and the message it adds at acceptance is then an
        # ordinary user turn for skill pinning and checklist selection.
        mw.insert(
            0,
            GoalMiddleware(
                model=model,
                backend=backend,
                model_retry=_model_retry_middleware(
                    cfg, unattended=unattended, honor_run_key=model_retry_honors_run_key
                ),
                # Nobody answers a review in auto mode.
                unattended=bool(getattr(cfg, "auto_mode", False)),
            ),
        )

    return mw


def _hitl_when(request) -> bool:
    """HITL ``when`` predicate: interrupt unless the call says not to.

    A call skips the interrupt when its config carries
    ``configurable.hitl_suppressed`` (an unattended run, backend-guarded) or
    ``configurable.hitl_approve_all`` (the session's human "approve all").
    Both are read off the run's own config, carried on
    ``request.runtime.config`` — langchain builds the runtime for both its
    batch (``tool=None``) and per-call request shapes, so the request always
    carries it (batch mode falls back to an empty config when langgraph has
    none, which arms — same as before). Falls back to the ambient
    ``get_config()`` when there is no runtime, and arms (``True``) when there
    is no config at all: outside a run there is nothing to skip.

    The predicate is evaluated again when a parked approval is resumed, and a
    call that skips then drops that resume's decisions. Clients therefore send
    the grant with an approval answer only when the grant itself produced it
    (all approve; never the reply that grants), and otherwise with a
    question's answer or a turn's first call while a grant is in force.

    The grant does not cover a call with ``extra_write_paths``: a message
    holding one is asked about whole, so the resume answers every call.
    """
    from .backends import is_hitl_approve_all
    from .middleware.extra_write_paths import holds_extra_write_paths

    if not _hitl_when_served(request):
        return False
    config = getattr(getattr(request, "runtime", None), "config", None)
    return not is_hitl_approve_all(config) or holds_extra_write_paths(
        getattr(request, "state", None)
    )


def _hitl_when_served(request) -> bool:
    """``_hitl_when`` for the graph a server serves: no session grant.

    No server run has a use for the session grant (the server gateway drops
    it), so a client that sends the key anyway is still asked. A call with
    ``extra_write_paths`` is always asked about, unless they were refused:
    then the tool returns the refusal without a card.
    """
    from .backends import is_hitl_suppressed
    from .middleware.extra_write_paths import approval_override

    override = approval_override(request)
    if override is not None:
        return override
    config = getattr(getattr(request, "runtime", None), "config", None)
    return not is_hitl_suppressed(config)


def _build_hitl_interrupt_on(
    *, honor_approve_all: bool, file_paths=None
) -> dict[str, "InterruptOnConfig"]:
    """Return the always-armed HITL config for the approval middleware.

    The main graph is *always* armed; per-run suppression is left to the
    ``when`` predicate rather than keyed on ``auto_approve`` at construction:
    :func:`_hitl_when` (``honor_approve_all``, the CLI agent) also skips under
    the session grant, :func:`_hitl_when_served` (a served graph) only under
    ``hitl_suppressed``. Otherwise a graph built once for an unattended session
    would silently disable HITL for a later attended session on the same
    shared server. :func:`_with_approvals` arms the main agent and each
    declarative sub-agent with it.

    *file_paths* (the agent's ``FileToolPaths`` on a sandboxed run): a
    ``delete`` whose path the file-tool check refuses on its text gets no
    card, since the tool would refuse it anyway. That stage reads no file,
    so it is safe on the event loop and answers the same on resume.
    """
    from langchain.agents.middleware import InterruptOnConfig

    when = _hitl_when if honor_approve_all else _hitl_when_served

    def delete_when(request) -> bool:
        value = (request.tool_call.get("args") or {}).get("file_path")
        if isinstance(value, str) and file_paths.flagged(value):
            return False
        return when(request)

    return {
        tool: InterruptOnConfig(
            allowed_decisions=["approve", "edit", "reject", "respond"],
            when=delete_when if tool == "delete" and file_paths is not None else when,
        )
        for tool in HITL_INTERRUPT_ON
    }


def _with_approvals(kwargs: dict, *, honor_approve_all: bool) -> dict:
    """*kwargs* for ``create_deep_agent`` with the approval middleware added to
    the main agent and to each declarative sub-agent.

    Not passed as ``interrupt_on``: deepagents would build LangChain's own
    middleware, whose requests do not name their tool call. Async and compiled
    sub-agents get none, as with ``interrupt_on``: an async agent's pause has
    nobody to answer it.
    """
    from .middleware import SandboxedFilePathMiddleware, WindowsFilePathMiddleware
    from .middleware.hitl import ToolCallApprovalMiddleware

    def with_approval(middleware) -> list:
        # Outside the path rewrite and the file diff, so both see a reviewer's
        # edit. After TodoListMiddleware: a thread parked at the approval still
        # has that one's after_model hook to run.
        mw = list(middleware)
        at = next(
            (i for i, m in enumerate(mw) if m.name == WindowsFilePathMiddleware.name),
            len(mw),
        )
        # The agent's own file-tool check, which a sub-agent may not have.
        file_paths = next(
            (m.paths for m in mw if m.name == SandboxedFilePathMiddleware.name), None
        )
        interrupt_on = _build_hitl_interrupt_on(
            honor_approve_all=honor_approve_all, file_paths=file_paths
        )
        mw.insert(at, ToolCallApprovalMiddleware(interrupt_on=interrupt_on))
        return mw

    def armed(spec: dict) -> dict:
        if "graph_id" in spec or "runnable" in spec:
            return spec
        return {
            **spec,
            "middleware": with_approval(spec.get("middleware", ())),
        }

    return {
        **kwargs,
        "subagents": [armed(spec) for spec in kwargs.get("subagents", ())],
        "middleware": with_approval(kwargs.get("middleware", ())),
    }


def _get_default_agent():
    """Build the default agent (no checkpointer) on first access.

    The agent a plain ``from EvoScientist import EvoScientist_agent`` gets
    (notebooks, LangSmith), built for this process's folders. The server
    builds its main graphs per project with :func:`build_main_graph`.
    """
    global _EvoScientist_agent
    if _EvoScientist_agent is None:
        dirs = process_session_dirs()
        _EvoScientist_agent = build_main_graph(dirs.workspace, work_dir=dirs.work_dir)
    return _EvoScientist_agent


def build_main_graph(workspace: Workspace, *, work_dir: str | Path):
    """Build the main graph for *workspace*, working in *work_dir*.

    What the server serves for a project, and the default agent's builder.
    It always loads MCP; async sub-agents dispatch back to the server inside
    the server process only.
    """
    from deepagents import create_deep_agent

    cfg = _ensure_config()
    be = _get_default_backend(workspace, work_dir=work_dir)
    mw = _get_default_middleware(workspace=workspace, work_dir=work_dir, backend=be)
    kwargs = load_mcp_and_build_kwargs(be, mw, workspace=workspace, work_dir=work_dir)
    return create_deep_agent(
        **_with_approvals(kwargs, honor_approve_all=False),
    ).with_config({"recursion_limit": cfg.recursion_limit})


def __getattr__(name: str):
    if name == "EvoScientist_agent":
        return _get_default_agent()
    # Backward compat for module-level names
    if name == "chat_model":
        return _ensure_chat_model()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# =============================================================================
# CLI agent factory
# =============================================================================


def create_cli_agent(
    work_dir: str | Path | None = None,
    checkpointer=None,
    config=None,
    chat_model=None,
    *,
    workspace: Workspace,
    on_mcp_progress=None,
    events: "MiddlewareEventSink | None" = None,
    runtime: "AsyncRuntime | None" = None,
) -> "CompiledStateGraph":
    """Create agent with checkpointer for CLI multi-turn support.

    A fresh backend is constructed on every call from *workspace* and
    *work_dir*, so the agent always reflects the session's folders.

    **Pure path:** when *both* ``config`` and ``chat_model`` are explicit, this
    writes none of the cached config/model module globals (``_config``,
    ``_chat_model``, ``_chat_model_key``, ``_EvoScientist_agent``) — the agent
    is built purely from the passed-in locals.  The caller commits the switch
    on success via ``set_active_config`` / ``set_chat_model_instance`` (see
    ``/model``).  Otherwise the existing module-global path runs (langgraph
    dev, notebooks, and CLI startup, which pass ``config=`` only).

    Args:
        work_dir: The folder the agent works in (the session's
            ``--mode=run`` folder, or the workspace root). If ``None``,
            defaults to ``workspace.root``.
        workspace: The workspace whose skills, experts and memory the
            agent uses.
        checkpointer: Optional LangGraph checkpointer. If ``None``,
            falls back to ``InMemorySaver`` (non-persistent).
        config: Optional pre-loaded ``EvoScientistConfig``.  If ``None``,
            loads from file/env/defaults.  Passing this avoids double
            loading when the CLI has already loaded config.
        chat_model: Optional pre-built chat model.  Only triggers the pure
            path when ``config`` is also explicit; otherwise it is ignored in
            favor of the ``_ensure_chat_model()`` fallback.
        runtime: Optional application-scoped runtime for synchronous MCP tool
            discovery. Direct callers get a scoped runtime when omitted.
    """
    from deepagents import create_deep_agent
    from deepagents.backends import CompositeBackend

    from .backends import CustomSandboxBackend
    from .setup.agent_env import agent_shell_overrides

    # Pure path only when BOTH config and chat_model are explicit: build from
    # locals and write no module globals. Otherwise keep the legacy
    # global-writing behavior — callers that pass config= only (CLI startup,
    # langgraph dev) rely on it to seat the active config/model.
    if config is not None and chat_model is not None:
        cfg = config
        _apply_env_from_config(cfg)
    else:
        cfg = _ensure_config(config)
        chat_model = None

    # The fallback chain is seeded by _get_default_middleware below (the
    # factory every graph is built through), which receives this same
    # resolved ``cfg`` — first-touch seeding, so a caller-supplied config's
    # model_fallbacks still wins over the on-disk chain, and no separate
    # seeding is needed here.

    if checkpointer is None:
        from langgraph.checkpoint.memory import InMemorySaver

        checkpointer = InMemorySaver()

    work_dir = str(work_dir if work_dir is not None else workspace.root)

    media_dir = _run_media_dir(workspace, work_dir)
    ws_backend = CustomSandboxBackend(
        root_dir=work_dir,
        virtual_mode=True,
        timeout=cfg.sandbox_execute_timeout,
        dangerous=cfg.dangerous_mode,
        env=agent_shell_overrides(),
        skills_dir=workspace.skills_dir,
        media_dir=media_dir,
    )
    be = CompositeBackend(default=ws_backend, routes=file_tool_routes(workspace))

    # Delegate middleware construction to the single source of truth so the
    # CLI agent never drifts from the default chain.
    mw: list[AgentMiddleware] = _get_default_middleware(
        workspace=workspace,
        work_dir=work_dir,
        cfg=cfg,
        chat_model=chat_model,
        backend=be,
        events=events,
    )

    # Re-load MCP tools from current config (picks up /mcp add changes)
    kwargs = load_mcp_and_build_kwargs(
        be,
        mw,
        workspace=workspace,
        work_dir=work_dir,
        on_mcp_progress=on_mcp_progress,
        cfg=cfg,
        chat_model=chat_model,
        runtime=runtime,
    )

    return create_deep_agent(
        **_with_approvals(kwargs, honor_approve_all=True),
        checkpointer=checkpointer,
    ).with_config({"recursion_limit": cfg.recursion_limit})
