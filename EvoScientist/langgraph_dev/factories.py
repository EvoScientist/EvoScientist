"""Graph factories: each served graph is built per project and run folder.

langgraph-api calls a registered factory on every access to a graph: runs,
state and history reads, state updates and schema reads. The factory picks
the folders the access is for and returns the graph built for them from a
cache, built once per (graph, project, run folder).

Graphs in ``FOLDER_GRAPH_IDS`` work in a thread's run folder, so their key
includes it; every other graph works in the project root and is built once
per project.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any

from langgraph_sdk.runtime import ServerRuntime
from starlette.exceptions import HTTPException

from ..paths import SessionDirs, Workspace
from ..sessions import (
    FOLDER_GRAPH_IDS,
    RESOLVED_FOLDERS,
    ThreadBindingError,
    thread_binding,
)
from . import registry, server_ccproxy
from .folder_check import (
    ProjectNotServedError,
    RunFolderMismatchError,
    resolve_folders,
)

logger = logging.getLogger(__name__)


def _main(dirs: SessionDirs) -> Any:
    from ..EvoScientist import build_main_graph

    return build_main_graph(dirs.workspace, work_dir=dirs.work_dir)


def _async_subagent(name: str) -> Callable[[SessionDirs], Any]:
    def build(dirs: SessionDirs) -> Any:
        from ..subagents._factory import build_async_subagent_graph

        if name in FOLDER_GRAPH_IDS:
            return build_async_subagent_graph(
                name, workspace=dirs.workspace, work_dir=dirs.work_dir
            )
        # Scheduled tasks belong to the workspace, not to one run.
        return build_async_subagent_graph(name, workspace=dirs.workspace)

    return build


def _expert_container(dirs: SessionDirs) -> Any:
    # One graph for every installed expert skill, parameterised per invocation
    # by the ``skill_name`` payload; the loader middleware resolves the skill
    # body at model-call time.
    from ..subagents.expert_container_async import build_expert_container_async_graph

    return build_expert_container_async_graph(
        workspace=dirs.workspace, work_dir=dirs.work_dir
    )


def _memory_worker(source: str) -> Callable[[SessionDirs], Any]:
    def build(dirs: SessionDirs) -> Any:
        from ..memory.agents import build_memory_worker_graph
        from ..memory.types import MemorySourceType

        return build_memory_worker_graph(
            MemorySourceType[source], workspace=dirs.workspace
        )

    return build


def _observation_linker(dirs: SessionDirs) -> Any:
    from ..memory.agents import build_observation_linker_graph

    return build_observation_linker_graph(workspace=dirs.workspace)


def _autoskills(dirs: SessionDirs) -> Any:
    from ..memory.agents import build_autoskills_graph

    return build_autoskills_graph(workspace=dirs.workspace)


def _proactive(dirs: SessionDirs) -> Any:
    # Proactive pushes (#263): one tick of the workspace's proactive cron.
    from ..proactive.graph import build_proactive_graph

    return build_proactive_graph(workspace=dirs.workspace)


# How each graph in ``langgraph.json`` is built. Blocking: builds load MCP and
# touch the disk.
BUILDERS: dict[str, Callable[[SessionDirs], Any]] = {
    "EvoScientist": _main,
    "writing-agent": _async_subagent("writing-agent"),
    "data-analysis-agent": _async_subagent("data-analysis-agent"),
    "scheduler": _async_subagent("scheduler"),
    "expert-container-async": _expert_container,
    "evomemory-subagent-worker": _memory_worker("SUBAGENT"),
    "evomemory-turn-worker": _memory_worker("TURN"),
    "evomemory-observation-linker": _observation_linker,
    "evomemory-autoskills": _autoskills,
    "proactive": _proactive,
}


def _build(graph_id: str, dirs: SessionDirs) -> Any:
    """Build *graph_id* for *dirs*, its checkpoint reads filtered."""
    from langgraph.graph.state import CompiledStateGraph

    from .main_graph import _EvoFilteredGraph

    try:
        graph = BUILDERS[graph_id](dirs)
    except Exception as exc:
        raise RuntimeError(
            f"Graph {graph_id!r} failed to build for {dirs.workspace.root}: {exc}"
        ) from exc
    # Strip private state fields from checkpoint reads (see ``main_graph``).
    if not isinstance(graph, CompiledStateGraph):
        raise TypeError(f"Graph {graph_id!r} is not a compiled graph: {graph!r}")
    graph.__class__ = _EvoFilteredGraph
    return graph


# The stamp of a ``config.yaml`` not read yet: no file has it.
_UNREAD = (-1, -1)


class GraphCache:
    """Built graphs by (graph, project, run folder).

    Builds share process-wide state (the active config, chat model and MCP
    caches, ``os.environ``), so they run one at a time; a graph already built
    is returned without waiting for another's build. A project's graphs stay
    built; graphs built for a run folder are dropped, least recently used
    first, past ``RUN_FOLDER_GRAPHS``. An unregistered project's graphs stay
    too: resolving an access refuses that project before its graph is asked
    for. A valid ``mcp.yaml`` edit drops every cached graph: builds bind the
    MCP tools loaded at build time, so the next access rebuilds lazily with
    the new file. A broken file is stamped without dropping existing graphs;
    builds first made against it bind no MCP tools and are cached until the
    file is fixed. Each access also retries the MCP servers that failed to load
    and are due again; one that answers counts as an edit, and so does another
    value of a ``${VAR}`` in the file, once a retry or a build reads it. A
    build that reloads changed servers is not cached itself: the cache sees that
    the tools were replaced while it ran, but not that this graph has the new
    ones. A ``config.yaml`` edit that changes one of the
    :data:`~EvoScientist.config.settings.RELOADED_FIELDS` (the models, the
    fallback chain, the recursion limit) is taken into the active config
    and drops every cached graph too; a file that does not parse changes
    nothing.
    """

    RUN_FOLDER_GRAPHS = 32

    def __init__(self) -> None:
        self._build_lock = threading.Lock()
        self._lock = threading.Lock()
        self._graphs: OrderedDict[tuple[str, str, str | None], Any] = OrderedDict()
        # ``(mtime_ns, size, digest)`` of the ``mcp.yaml`` the cached graphs
        # were built against, or None when there is none.
        self._mcp_stamp: tuple[int, int, str] | None = None
        # The ``ToolCache.version`` they were built with.
        self._mcp_version: object = None
        # Bumped on every invalidation, so a build that overlapped an
        # ``mcp.yaml`` edit can tell its result is stale.
        self._generation = 0
        # ``(mtime_ns, size)`` of ``config.yaml`` at the last look, None
        # when there was none; ``_UNREAD`` makes the next look read it.
        self._config_stamp: tuple[int, int] | None = _UNREAD

    def _mcp_yaml_changed(self) -> bool:
        """Whether ``mcp.yaml`` changed since the cached graphs were built.

        Compared by modification time and size; the content is read and
        digested only when those differ. Broken YAML is still stamped: graphs
        built before the break keep their tools, builds made against the broken
        file bind the empty config and are cached under its digest, and fixing
        the file changes the digest so the next access rebuilds. A parseable
        list or scalar counts as broken too: the file as a whole cannot be
        read. Called under ``self._lock``.
        """
        import hashlib

        import yaml

        from ..mcp.client import USER_MCP_CONFIG
        from ..mcp.tool_cache import ToolCache

        if self._mcp_version is not ToolCache.version:
            # Another build would get other tools: take the file for edited.
            self._mcp_version = ToolCache.version
            self._mcp_stamp = (-1, -1, "")
        try:
            stat = USER_MCP_CONFIG.stat()
        except OSError:
            changed = self._mcp_stamp is not None
            self._mcp_stamp = None
            return changed
        if (
            self._mcp_stamp is not None
            and (
                stat.st_mtime_ns,
                stat.st_size,
            )
            == self._mcp_stamp[:2]
        ):
            return False
        try:
            data = USER_MCP_CONFIG.read_bytes()
        except OSError:
            return False
        try:
            parsed = yaml.safe_load(data.decode("utf-8"))
        except Exception:
            broken = True
        else:
            broken = parsed is not None and not isinstance(parsed, dict)
        digest = hashlib.sha256(data).hexdigest()
        stamp = (stat.st_mtime_ns, stat.st_size, digest)
        previous, self._mcp_stamp = self._mcp_stamp, stamp
        if broken:
            return False
        return previous is None or digest != previous[2]

    def _config_yaml_changed(self) -> bool:
        """Whether ``config.yaml``'s modification time or size changed
        since the last look; always on the first. Called under
        ``self._lock``.
        """
        from ..config.settings import get_config_path

        try:
            stat = get_config_path().stat()
        except OSError:
            stamp = None
        else:
            stamp = (stat.st_mtime_ns, stat.st_size)
        previous, self._config_stamp = self._config_stamp, stamp
        return stamp != previous

    def _reload_config_if_changed(self) -> None:
        """Take a changed ``config.yaml`` into the active config, and drop
        the cached graphs when one of its reloaded settings changed.

        A file that does not parse is skipped: reading it would give the
        defaults. A model whose provider's key, base URL or auth mode changed
        since the start stays as it is (``settings_api.held_until_restart``).
        The swap holds the build lock, so no build reads the config halfway
        through it.
        """
        from dataclasses import replace

        from ..config import store
        from ..config.settings import get_effective_config
        from ..EvoScientist import _ensure_config, reload_active_config
        from .settings_api import held_until_restart

        with self._lock:
            if not self._config_yaml_changed():
                return
        try:
            before = store.read_config_bytes()
            mapping = store.parse_config_mapping(before)
        except (store.ConfigParseError, OSError):
            logger.warning("config.yaml does not parse; the server keeps its settings.")
            return
        with self._build_lock:
            fresh = get_effective_config()
            if store.read_config_bytes() != before:
                # Written again while it was read: the next access reads it
                # again, whatever its stamp.
                with self._lock:
                    self._config_stamp = _UNREAD
                return
            if held := held_until_restart(_ensure_config(), fresh, mapping):
                logger.info(
                    "config.yaml moves to a provider whose key, base URL or auth"
                    " mode changed; %s stay until the server restarts.",
                    ", ".join(sorted(held)),
                )
                fresh = replace(fresh, **held)
            changed = reload_active_config(fresh)
            if not changed:
                return
            with self._lock:
                self._generation += 1
                self._graphs.clear()
        logger.info(
            "config.yaml changed %s; graphs are built again with it.",
            ", ".join(changed),
        )

    def _cached(self, key: tuple[str, str, str | None]) -> Any:
        with self._lock:
            graph = self._graphs.get(key)
            if graph is not None and key[2] is not None:
                self._graphs.move_to_end(key)
            return graph

    def _drop_graphs_if_mcp_yaml_changed(self) -> bool:
        """Drop the cached graphs when ``mcp.yaml`` changed on disk.

        The generation bump also tells a build in flight that its result is
        stale. Returns whether the graphs were dropped.
        """
        with self._lock:
            if not self._mcp_yaml_changed():
                return False
            self._generation += 1
            self._graphs.clear()
            return True

    def get(self, graph_id: str, dirs: SessionDirs) -> Any:
        """The graph for *dirs*, built on a miss. Blocking."""
        from ..EvoScientist import retry_failed_mcp_servers

        retry_failed_mcp_servers()
        if graph_id not in FOLDER_GRAPH_IDS:
            dirs = SessionDirs(dirs.workspace)
        run_dir = dirs.run_dir.as_posix() if dirs.run_dir is not None else None
        key = (graph_id, dirs.workspace.key, run_dir)
        self._reload_config_if_changed()
        self._drop_graphs_if_mcp_yaml_changed()
        if (graph := self._cached(key)) is not None:
            return graph
        with self._build_lock:
            if (graph := self._cached(key)) is not None:
                return graph
            with self._lock:
                generation = self._generation
                build_mcp_stamp = self._mcp_stamp
            graph = _build(graph_id, dirs)
            with self._lock:
                # An ``mcp.yaml`` edit during the build is not in this graph:
                # drop the cache instead of caching it, so the next access
                # rebuilds. The built graph still goes back to its access.
                if self._mcp_yaml_changed():
                    self._generation += 1
                    self._graphs.clear()
                    return graph
                if self._generation != generation:
                    # Another access invalidated while this built: serve the
                    # graph but do not cache it.
                    return graph
                if self._mcp_stamp != build_mcp_stamp:
                    # The file was replaced while this built, even if the same
                    # bytes came back. Which bytes the build read is unknowable
                    # here, so serve the graph but do not cache it.
                    return graph
                self._graphs[key] = graph
                run_folder_keys = [k for k in self._graphs if k[2] is not None]
                for stale in run_folder_keys[: -self.RUN_FOLDER_GRAPHS]:
                    del self._graphs[stale]
            return graph


GRAPHS = GraphCache()


def _graph_for(
    graph_id: str, config: dict[str, Any], access: str
) -> tuple[Any, SessionDirs | None]:
    """The graph for an access, and the folders its writes are stamped with."""
    configurable = config.get("configurable") or {}
    thread_id = configurable.get("thread_id")
    writes = access in ("threads.create_run", "threads.update")
    bound = thread_binding(thread_id) if thread_id and writes else None
    dirs, stamp = resolve_folders(
        graph_id, access, configurable, registry.REGISTRY, bound
    )
    return GRAPHS.get(graph_id, dirs), stamp


async def _drop_system_cron(cron_id: str, workspace: Workspace) -> None:
    """Delete *cron_id* if it is one of *workspace*'s system crons; a failure is
    logged, so the refusal still reaches the run's client."""
    from .server_crons import drop_system_cron

    try:
        await drop_system_cron(cron_id, workspace)
    except Exception:
        logger.exception("Could not delete cron %s of %s.", cron_id, workspace.root)


def served_graph(graph_id: str) -> Callable[..., Awaitable[Any]]:
    """The factory registered for *graph_id* in ``langgraph.json``.

    Picks the folders of each access from the registry, its thread's binding
    and its request (``folder_check.resolve_folders``), refusing an access
    this server must not serve, and hands them to the checkpointer to stamp.
    A system cron's run refused because its project's folder is missing
    deletes the cron (``server_crons.drop_system_cron``). A run start first
    checks the server's ccproxy (``server_ccproxy.ensure_serving``), except a
    pause's close run (``CLOSE_PAUSE_KEY``), which calls no model.
    """

    async def factory(config: dict[str, Any], runtime: ServerRuntime) -> Any:
        try:
            # Reading the binding, resolving folders and building touch the
            # disk, which blockbuster refuses on the event loop.
            graph, stamp = await asyncio.to_thread(
                _graph_for, graph_id, config, runtime.access_context
            )
        except (RunFolderMismatchError, ThreadBindingError) as exc:
            run = runtime.access_context == "threads.create_run"
            cron_id = (config.get("configurable") or {}).get("cron_id")
            missing = isinstance(exc, ProjectNotServedError) and exc.missing_folder
            if run and cron_id and missing:
                await _drop_system_cron(cron_id, exc.workspace)
            if run:
                # A run's error reaches its client by name.
                raise
            status = 409 if isinstance(exc, RunFolderMismatchError) else 503
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        if runtime.access_context == "threads.create_run" and server_ccproxy.needed():
            # ccproxy is started before a run when it is not running; when it
            # cannot be and a configured model is Anthropic's, the run fails
            # with the reason. A pause's close run calls no model.
            from ..backends import CLOSE_PAUSE_KEY

            if CLOSE_PAUSE_KEY not in (config.get("configurable") or {}):
                await asyncio.to_thread(server_ccproxy.ensure_serving)
        # Set here, in the access's own task, so the checkpoint writes of the
        # run or update that follow see it; a value set in the worker thread
        # would stay there.
        RESOLVED_FOLDERS.set(stamp)
        return graph

    return factory
