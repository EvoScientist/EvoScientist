"""Skill-name-injecting AsyncSubAgentMiddleware for expert dispatch.

Upstream ``deepagents.AsyncSubAgentMiddleware`` hardcodes the invocation
input to ``{"messages": [{"role": "user", "content": description}]}`` — no
way for ``start_async_task`` to pass per-run state to the target graph. That
blocks the generic-container async pattern we need for agent-teams' expert
dispatch (one container graph, parameterised by which skill is active via
``skill_name`` in the initial state).

Multiple community issues on the deepagents tracker target this gap
(``#2440``, ``#3838``, ``#4668``, ``#606``, ``#2512``) and the maintainers
have been closing implementation PRs (``#2617``, ``#3839``, ``#4669``) with
process-gate comments, none assigned. Upstream fix is not expected on any
predictable timeline; this subclass gives us the mechanism locally.

Design
------
- Subclass ``AsyncSubAgentMiddleware``; call ``super().__init__()`` for spec
  validation + system-prompt composition, then rebuild all five tools on a
  config-injecting client cache: the start tool injects
  ``skill_name=subagent_type`` by construction, update forwards the caller's
  model, and check / cancel / list keep upstream bodies.
- The tool signature matches upstream exactly: ``(description, subagent_type,
  runtime)``. No LLM-visible ``payload`` field: every value the middleware
  can derive itself (the skill name) is injected inside the middleware, not
  entrusted to a channel the model can get wrong. Any run-specific
  information the model uniquely holds (e.g. the desired ``output_path``)
  belongs in the description string.
- Extend the ``AsyncSubAgent`` typed dict with an optional ``is_expert``
  marker so the middleware knows when to add ``skill_name`` to the run
  input. Standard specs (``writing-agent`` / ``data-analysis-agent`` /
  ``scheduler``) reach ``client.runs.create`` with the upstream shape.
- Resolve-on-miss: when ``start_async_task`` is asked for a
  ``subagent_type`` absent from ``agent_map`` — typically an expert
  installed after the agent was built — the tool runs one
  ``build_expert_async_subagent_specs`` walk and merges every unknown
  expert into ``agent_map`` — and into the optional second dispatch
  table, when one is supplied — before re-validating (see
  ``_resolve_merge_validate``). New experts become
  background-dispatchable the first time they are named, with no agent
  rebuild, no registry watcher, and no restart; in-turn ``task`` reach
  for a new expert still requires a rebuilt agent (``/new``). The merge
  and the map-iterating validation serialize on one per-instance lock
  (``self._resolve_lock``); the event loop never touches it — the async
  variant miss-checks by keyed lookup and does all lock work on the
  ``asyncio.to_thread`` worker.

If deepagents ever lands a skill-name-passthrough of its own, delete this
file and rebind ``EvoAsyncSubAgentMiddleware`` → ``AsyncSubAgentMiddleware``
in one commit; the state-schema shape on the container graph doesn't change.

Do NOT add ``from __future__ import annotations`` to this module. langchain's
``StructuredTool._injected_args_keys`` uses ``inspect.signature(fn)`` (raw
annotations, not ``get_type_hints``) to decide which parameters are injected
runtime args. With PEP 563 in effect ``runtime: ToolRuntime`` becomes the
string ``"ToolRuntime"``, fails the ``issubclass(type_, _DirectlyInjectedToolArg)``
check, and gets stripped from tool_input at parse time — the coroutine is
then called without ``runtime`` and raises ``TypeError``.
"""

import asyncio
import json
import logging
import operator
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, NotRequired

from deepagents.middleware.async_subagents import (
    ASYNC_TASK_TOOL_DESCRIPTION,
    AsyncSubAgent,
    AsyncSubAgentMiddleware,
    AsyncSubAgentState,
    AsyncTask,
    StartAsyncTaskSchema,
    _build_cancel_tool,
    _build_check_tool,
    _build_list_tasks_tool,
    _build_update_tool,
    _ClientCache,
    _resolve_tracked_task,
    _validate_agent_type,
)
from langchain.agents.middleware.types import AgentMiddleware
from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.types import Command

from ..paths import SessionDirs, Workspace

_logger = logging.getLogger(__name__)


def _share_session_mcp(child_thread_id: str, runtime: Any) -> None:
    """The sub-agent uses the MCP servers its launching session attached."""
    from ..mcp import session_sets

    config = getattr(runtime, "config", None) or {}
    parent = (config.get("configurable") or {}).get("thread_id")
    if isinstance(parent, str) and parent:
        session_sets.link(child_thread_id, session_sets.owner(parent))


def _share_tracked_session_mcp(task_id: str, runtime: Any) -> None:
    """A follow-up restores the link a server restart dropped, for a task the
    caller's state records: the model's ``task_id`` alone is not trusted."""
    tracked = _resolve_tracked_task(task_id, runtime)
    if not isinstance(tracked, str):
        _share_session_mcp(tracked["thread_id"], runtime)


@contextmanager
def _caller_model_scope(runtime: ToolRuntime):
    """Forward the launching run's model to any ``runs.create`` in the block.

    An async sub-agent is launched via a bare ``runs.create`` inside the
    caller's run. Without help it falls back to the server's config-default
    model rather than the model the caller is running on — so a run started on
    a free model silently bills the config-default. Read the caller's per-run
    model from ``runtime.config`` — the config langgraph's ToolNode injects
    into every tool call, the same ``configurable`` channel that carries
    ``thread_id`` (``runtime`` is already injected into these tool
    signatures, so it is the channel already in hand) — and publish it, for
    the duration of the block,
    to the contextvar the ``runs.create`` proxy reads. A sync ``with`` around an
    ``await`` is fine: the value is set before the await and reset after, and
    contextvars propagate across awaits within the same task. Empty when the
    caller has no override, preserving the default-model behaviour.
    """
    from ..llm.patches import _caller_configurable, _extract_caller_configurable

    token = _caller_configurable.set(
        _extract_caller_configurable(getattr(runtime, "config", None))
    )
    try:
        yield
    finally:
        _caller_configurable.reset(token)


def _build_expert_update_tool(
    agent_map: dict[str, AsyncSubAgent],
    clients: Any,
) -> StructuredTool:
    """``update_async_task`` wrapped to inherit the caller's model.

    Delegates to upstream's tool body verbatim — preserving its
    ``multitask_strategy`` and task-envelope semantics — inside
    ``_caller_model_scope`` so the follow-up ``runs.create`` reaches the
    sub-agent on the caller's model, not the config-default. The explicit
    ``runtime: ToolRuntime`` signature is required: langchain decides runtime
    injection from ``inspect.signature``, so a ``*args`` wrapper would strip it.
    """
    base = _build_update_tool(agent_map, clients)
    orig_func = base.func
    orig_coro = base.coroutine

    def update_async_task(
        task_id: str, message: str, runtime: ToolRuntime
    ) -> str | Command:
        with _caller_model_scope(runtime):
            _share_tracked_session_mcp(task_id, runtime)
            return orig_func(task_id=task_id, message=message, runtime=runtime)

    async def aupdate_async_task(
        task_id: str, message: str, runtime: ToolRuntime
    ) -> str | Command:
        with _caller_model_scope(runtime):
            _share_tracked_session_mcp(task_id, runtime)
            return await orig_coro(task_id=task_id, message=message, runtime=runtime)

    return StructuredTool.from_function(
        name=base.name,
        func=update_async_task,
        coroutine=aupdate_async_task,
        description=base.description,
        infer_schema=False,
        args_schema=base.args_schema,
    )


def _keep_stopping_cancelled(
    out: str | Command, task_id: str, runtime: ToolRuntime
) -> str | Command:
    """Answer ``cancelled`` for a cancelled task whose run is still stopping.

    A cancelled run reads ``running`` until it has stopped; upstream's check
    keeps ``cancelled`` only for a paused task.
    """
    tracked = _resolve_tracked_task(task_id, runtime)
    if (
        isinstance(out, str)
        or isinstance(tracked, str)
        or tracked["status"] != "cancelled"
    ):
        return out
    checked = out.update["async_tasks"][tracked["task_id"]]
    if checked["status"] != "running" or checked["run_id"] != tracked["run_id"]:
        return out
    result = {"status": "cancelled", "thread_id": tracked["thread_id"]}
    return Command(
        update={
            "messages": [
                ToolMessage(json.dumps(result), tool_call_id=runtime.tool_call_id)
            ]
        }
    )


def _build_expert_check_tool(clients: Any) -> StructuredTool:
    """``check_async_task`` that keeps a cancelled task cancelled while it stops."""
    base = _build_check_tool(clients)
    orig_func = base.func
    orig_coro = base.coroutine

    def check_async_task(task_id: str, runtime: ToolRuntime) -> str | Command:
        out = orig_func(task_id=task_id, runtime=runtime)
        return _keep_stopping_cancelled(out, task_id, runtime)

    async def acheck_async_task(task_id: str, runtime: ToolRuntime) -> str | Command:
        out = await orig_coro(task_id=task_id, runtime=runtime)
        return _keep_stopping_cancelled(out, task_id, runtime)

    return StructuredTool.from_function(
        name=base.name,
        func=check_async_task,
        coroutine=acheck_async_task,
        description=base.description,
        infer_schema=False,
        args_schema=base.args_schema,
    )


class ExpertAsyncSubAgent(AsyncSubAgent):
    """AsyncSubAgent spec extended with the expert-dispatch marker.

    Same wire fields as upstream ``AsyncSubAgent`` plus an internal
    ``is_expert`` marker. Expert specs get ``skill_name`` injected into
    the run input by construction so the shared container graph knows
    which persona to load; standard specs reach ``runs.create`` with the
    upstream shape.
    """

    is_expert: NotRequired[bool]


def _build_run_input(
    spec: AsyncSubAgent, subagent_type: str, description: str
) -> dict[str, Any]:
    """Build the ``input`` dict for ``client.runs.create``.

    ``skill_name`` is injected by construction for expert specs — never
    accepted from the LLM, because the value is derivable from
    ``subagent_type`` and every LLM-authored field is a field the LLM can
    get wrong (silently overwriting ``messages`` was the pre-fix bug).
    Standard specs (``writing-agent`` / ``data-analysis-agent`` /
    ``scheduler``) reach ``runs.create`` with the upstream single-key shape.
    """
    input_dict: dict[str, Any] = {
        "messages": [{"role": "user", "content": description}]
    }
    if spec.get("is_expert"):
        input_dict["skill_name"] = subagent_type
    return input_dict


def _build_task_envelope(
    subagent_type: str,
    thread_id: str,
    run_id: str,
    tool_call_id: str,
    description: str,
) -> Command:
    """Wrap a successful launch in the ``Command`` shape the router expects."""
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    task: AsyncTask = {
        "task_id": thread_id,
        "agent_name": subagent_type,
        "thread_id": thread_id,
        "run_id": run_id,
        "status": "running",
        "created_at": now,
        "last_checked_at": now,
        "last_updated_at": now,
        # Carried so a completion notification can name which task finished
        # when several are in flight (read back in ``cli/async_notifier``).
        "description": description[:200],
    }
    msg = f"Launched async subagent. task_id: {thread_id}"
    return Command(
        update={
            "messages": [ToolMessage(msg, tool_call_id=tool_call_id)],
            "async_tasks": {thread_id: task},
        }
    )


def _resolve_merge_validate(
    agent_map: dict[str, AsyncSubAgent],
    watcher_agents: dict[str, AsyncSubAgent] | None,
    cfg: Any | None,
    workspace: Workspace,
    subagent_type: str,
    lock: Any = None,
) -> str | None:
    """Resolve a start-tool miss, merge the walk's specs, re-validate.

    Called from ``start_async_task`` only when ``subagent_type`` missed
    ``agent_map`` — the resolve-on-miss path that makes an expert installed
    mid-session dispatchable without an agent rebuild. Returns the
    refreshed ``_validate_agent_type`` error for *subagent_type*: ``None``
    when the walk resolved it, upstream's unknown-type message (with the
    now-updated allowed-type list) for a genuine miss. Both dicts are
    mutated in place; the middleware and its tools hold them by reference,
    so the update is visible to every tool that resolves a name at call
    time (start / check / update / cancel all reach ``agent_map`` or
    ``_ClientCache._agents``, which share the object).

    One walk, every unknown expert: ``build_expert_async_subagent_specs``
    already walks the whole skills tree, so merging every not-yet-known
    spec costs nothing extra and N newly installed experts resolve on the
    first miss rather than one walk each.

    ``setdefault`` semantics on both dicts — an existing entry is never
    overwritten. The middleware's constructor already raised on duplicate
    names at build time, so an overwrite here could only smuggle in a spec
    the running agent was not validated against.

    Known limitation — installs only, never uninstalls: the merge adds
    names, nothing removes them, so an expert uninstalled mid-session
    stays in the dispatch tables until the next agent rebuild (``/new``).
    Its runs fail late — the container graph reads the persona from disk
    at dispatch time and reports the unknown skill — rather than at this
    start-tool boundary.

    *cfg* is the config the agent was constructed with, threaded through
    the middleware. The specs must point at the same ``langgraph_dev_port``
    the construction-time specs used — re-deriving config from disk here
    (the builder's ``get_effective_config()`` fallback) would let a
    mid-session port change spec a newly resolved expert onto a port the
    running dev subprocess is not on: dispatch accepts the name and only
    ``runs.create`` fails, an advertise/provide split.

    *lock* serializes the merge AND the re-validation — both run under one
    acquisition — against every other ``_validate_agent_type`` reader of
    ``agent_map`` (the sync start tool's initial validation), which
    iterates the map to build its error string: an unsynchronized insert
    under that reader raises ``RuntimeError: dictionary changed size
    during iteration``. The skills-tree walk runs OUTSIDE the lock; only
    the ``setdefault`` loop and the validation — microseconds of pure
    dict operations — hold it. Keyed lookups (``_ClientCache.get_sync`` /
    ``get_async``, the update tool) are single GIL-protected operations
    and need no lock.

    ``watcher_agents`` is an optional second dispatch table, separate
    from ``agent_map``: when supplied, every merged expert is also
    ``setdefault``-ed into it so a caller-side consumer keyed by agent
    name sees the new expert. No in-tree caller supplies one today —
    the async-watcher middleware that did was removed in favor of the
    client-side state reader (completions are detected from thread
    state); the parameter stays for tests and external wiring.
    ``None`` (the default) skips the second merge; dispatch resolves
    through ``agent_map`` alone.

    Blocking (a skills-tree walk under ``list_expert_skills``); callers on
    an event loop must run it via ``asyncio.to_thread``.
    """
    from ..subagents.expert_container_async import build_expert_async_subagent_specs

    # The walk is the blocking part — never hold the lock over I/O.
    specs = build_expert_async_subagent_specs(cfg=cfg, workspace=workspace)
    if lock is not None:
        with lock:
            _merge_expert_specs(agent_map, watcher_agents, specs)
            return _validate_agent_type(agent_map, subagent_type)
    _merge_expert_specs(agent_map, watcher_agents, specs)
    return _validate_agent_type(agent_map, subagent_type)


def _merge_expert_specs(
    agent_map: dict[str, AsyncSubAgent],
    watcher_agents: dict[str, AsyncSubAgent] | None,
    specs: list,
) -> None:
    """Merge built expert specs into both dispatch tables.

    Split out of ``_resolve_merge_validate`` so the lock guards exactly
    this — microseconds of ``setdefault`` — and not the skills-tree walk
    that produced *specs*.
    """
    for spec in specs:
        name = spec["name"]
        agent_map.setdefault(name, spec)
        if watcher_agents is not None:
            watcher_agents.setdefault(name, spec)


def _build_expert_start_tool(
    agent_map: dict[str, AsyncSubAgent],
    clients: _ClientCache,
    tool_description: str,
    watcher_agents: dict[str, AsyncSubAgent] | None = None,
    cfg: Any | None = None,
    map_lock: Any = None,
    *,
    workspace: Workspace,
) -> StructuredTool:
    """Build the skill-name-injecting ``start_async_task`` tool.

    Tool signature is upstream's exact shape (``description``,
    ``subagent_type``, ``runtime``). For expert specs the middleware
    injects ``skill_name=subagent_type`` into the run input before
    dispatch, so the container graph resolves the right persona without
    the model contributing (or being able to corrupt) that value.

    An unknown ``subagent_type`` triggers one resolve-on-miss pass before
    the error is returned (see ``_resolve_merge_validate``); a name that
    is still unknown after it is a genuine miss and gets upstream's error
    message, now with the refreshed allowed-type list.

    ``map_lock`` serializes every ``agent_map`` *iteration* against the
    resolver's merge: ``_validate_agent_type`` builds its error string by
    joining over the map, so an unsynchronized insert from the async
    resolver's worker thread (or a concurrent sync miss on another
    tool-executor thread) can raise ``RuntimeError: dictionary changed
    size during iteration`` under the reader. The two variants divide the
    work differently:

    - the sync variant validates under the lock up front and delegates
      the miss to ``_resolve_merge_validate`` (merge and re-validation
      share one lock acquisition, on this tool-executor thread);
    - the async variant only does a keyed ``subagent_type not in
      agent_map`` check on the event loop — no iteration, and the loop
      never touches the lock; the miss path runs merge + re-validation
      inside one ``asyncio.to_thread`` acquisition on the worker thread
      and returns the refreshed error.
    """

    def _locked_validate(agent_type: str) -> str | None:
        """``_validate_agent_type`` under ``map_lock`` when provided.

        The validation error message iterates ``agent_map``; the resolver
        merges into it under the same lock. Used by the sync variant's
        initial validation only. ``None`` lock degrades to the unguarded
        read, matching pre-lock behavior.
        """
        if map_lock is not None:
            with map_lock:
                return _validate_agent_type(agent_map, agent_type)
        return _validate_agent_type(agent_map, agent_type)

    def start_async_task(
        description: str,
        subagent_type: str,
        runtime: ToolRuntime,
    ) -> str | Command:
        error = _locked_validate(subagent_type)
        if error:
            error = _resolve_merge_validate(
                agent_map, watcher_agents, cfg, workspace, subagent_type, map_lock
            )
            if error:
                return error
        spec = agent_map[subagent_type]
        input_dict = _build_run_input(spec, subagent_type, description)
        try:
            client = clients.get_sync(subagent_type)
            thread = client.threads.create()
            _share_session_mcp(thread["thread_id"], runtime)
            with _caller_model_scope(runtime):
                run = client.runs.create(
                    thread_id=thread["thread_id"],
                    assistant_id=spec["graph_id"],
                    input=input_dict,
                )
        except Exception as e:
            _logger.warning(
                "Failed to launch async subagent '%s': %s", subagent_type, e
            )
            return f"Failed to launch async subagent '{subagent_type}': {e}"
        return _build_task_envelope(
            subagent_type,
            thread["thread_id"],
            run["run_id"],
            runtime.tool_call_id,
            description,
        )

    async def astart_async_task(
        description: str,
        subagent_type: str,
        runtime: ToolRuntime,
    ) -> str | Command:
        # Keyed miss check — no map iteration, and the event loop never
        # touches the lock: all lock work runs on the to_thread worker.
        # (The validation error message joins over ``agent_map``, so it
        # cannot run unlocked here; it runs inside the worker instead.)
        if subagent_type not in agent_map:
            # to_thread: the resolver walks the skills tree synchronously,
            # and this coroutine runs on the event loop where langgraph-dev's
            # blockbuster guard raises BlockingError on filesystem calls.
            error = await asyncio.to_thread(
                _resolve_merge_validate,
                agent_map,
                watcher_agents,
                cfg,
                workspace,
                subagent_type,
                map_lock,
            )
            if error:
                return error
        spec = agent_map[subagent_type]
        input_dict = _build_run_input(spec, subagent_type, description)
        try:
            client = clients.get_async(subagent_type)
            thread = await client.threads.create()
            _share_session_mcp(thread["thread_id"], runtime)
            with _caller_model_scope(runtime):
                run = await client.runs.create(
                    thread_id=thread["thread_id"],
                    assistant_id=spec["graph_id"],
                    input=input_dict,
                )
        except Exception as e:
            _logger.warning(
                "Failed to launch async subagent '%s': %s", subagent_type, e
            )
            return f"Failed to launch async subagent '{subagent_type}': {e}"
        return _build_task_envelope(
            subagent_type,
            thread["thread_id"],
            run["run_id"],
            runtime.tool_call_id,
            description,
        )

    return StructuredTool.from_function(
        name="start_async_task",
        func=start_async_task,
        coroutine=astart_async_task,
        description=tool_description,
        infer_schema=False,
        args_schema=StartAsyncTaskSchema,
    )


def _merge_async_tasks(
    existing: dict[str, AsyncTask] | None, update: dict[str, AsyncTask]
) -> dict[str, AsyncTask]:
    """Merge task updates without reviving a cancelled task.

    A cancelled run reads ``running`` until it has stopped; taken over from a
    check, that status would get the stop announced as a completion.
    """
    merged = dict(existing or {})
    for task_id, task in update.items():
        known = merged.get(task_id)
        if (
            known
            and known["status"] == "cancelled"
            and task["status"] == "running"
            and task["run_id"] == known["run_id"]
        ):
            continue
        merged[task_id] = task
    return merged


class EvoAsyncSubAgentState(AsyncSubAgentState):
    async_tasks: Annotated[NotRequired[dict[str, AsyncTask]], _merge_async_tasks]
    # A notice and its receipt enter the parent checkpoint in the same input.
    # Keeping receipts separate from async_tasks lets a later revision of the
    # task keep its own status and receive its own completion notice.
    notified_async_runs: Annotated[NotRequired[dict[str, str]], operator.or_]


class EvoAsyncSubAgentMiddleware(AsyncSubAgentMiddleware):
    """AsyncSubAgentMiddleware with skill-name-injecting ``start_async_task``.

    Composes exactly like upstream — same constructor kwargs, same
    ``system_prompt`` handling, same ``wrap_model_call`` / ``awrap_model_call``,
    same tool signature (``description``, ``subagent_type``, ``runtime``).
    Only difference: for expert specs (``is_expert=True``) the middleware
    injects ``skill_name=subagent_type`` into ``client.runs.create(input=...)``
    so the shared container graph resolves the right persona.

    Existing async subagents (``writing-agent``, ``data-analysis-agent``,
    ``scheduler``) work unchanged — they are declared without ``is_expert``
    and reach ``runs.create`` with the upstream single-key shape.
    """

    state_schema = EvoAsyncSubAgentState

    # cli/async_notifier reports finished tasks; upstream's in-run status pull
    # would report them a second time, as a user-role message.
    before_agent = AgentMiddleware.before_agent
    abefore_agent = AgentMiddleware.abefore_agent
    before_model = AgentMiddleware.before_model
    abefore_model = AgentMiddleware.abefore_model
    after_model = AgentMiddleware.after_model
    aafter_model = AgentMiddleware.aafter_model

    def __init__(
        self,
        *,
        async_subagents: list[AsyncSubAgent],
        workspace: Workspace,
        work_dir: str | Path | None = None,
        system_prompt: str | None = None,
        watcher_agents: dict[str, AsyncSubAgent] | None = None,
        cfg: Any | None = None,
    ) -> None:
        from ..llm.patches import _ClientCacheProxy

        # Upstream's __init__ validates spec shape, builds the default 5-tool
        # list, and composes the system_prompt. Delegate to it, then swap in
        # all five tools using our config-injecting client cache below.
        # This wastes one tool-build cycle
        # (~microseconds at construction) but avoids duplicating upstream's
        # validation and system-prompt-composition logic. Pass ``system_prompt``
        # through unchanged — deepagents 0.7.0 dropped its ``ASYNC_TASK_SYSTEM_PROMPT``
        # default text; callers that want extra guidance in the async-task
        # section of the prompt now supply it explicitly.
        super().__init__(
            async_subagents=async_subagents,
            system_prompt=system_prompt,
        )
        agent_map: dict[str, AsyncSubAgent] = {a["name"]: a for a in async_subagents}
        # Wrap the client cache in ``_ClientCacheProxy`` so ``client.runs.create``
        # in our replacement start tool (and in the rebuilt check / update /
        # cancel / list tools below) injects ``configurable.model`` /
        # ``configurable.model_provider`` per run. ``_ClientCacheProxy`` exposes
        # the same ``get_sync`` / ``get_async`` surface as ``_ClientCache``, so
        # the upstream tool builders accept it without a type change.
        # Every launched run also goes to this graph's project, through its
        # workspace assistant, and carries its run folder.
        clients = _ClientCacheProxy(
            _ClientCache(agent_map),
            folders=SessionDirs(workspace, work_dir).metadata(),
        )
        agents_desc = "\n".join(
            f"- {a['name']}: {a['description']}" for a in async_subagents
        )
        launch_desc = ASYNC_TASK_TOOL_DESCRIPTION.format(available_agents=agents_desc)
        # Serializes ``agent_map`` iteration (the sync start tool's
        # validation and the resolver's merge + re-validation, whose error
        # message joins over the map) against the resolve-on-miss merge,
        # which can run on a worker thread (``asyncio.to_thread`` in the
        # async variant) while the event loop keeps reading. Instance-
        # scoped: the map is per-middleware, so the lock is too. The async
        # variant's event loop never acquires it — the miss check there is
        # a keyed lookup and all lock work happens on the worker thread.
        self._resolve_lock = threading.Lock()
        self.tools = [
            _build_expert_start_tool(
                agent_map,
                clients,
                launch_desc,
                watcher_agents,
                cfg,
                self._resolve_lock,
                workspace=workspace,
            ),
            _build_expert_check_tool(clients),
            _build_expert_update_tool(agent_map, clients),
            _build_cancel_tool(clients),
            _build_list_tasks_tool(clients),
        ]
