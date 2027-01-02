"""Shared types for graph/thread gateway implementations."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph
    from langgraph.types import Command

    from ..backends import ParkedCloseReason
    from ..middleware.events import SessionEvents

GraphEvent: TypeAlias = dict[str, Any]
# String alias keeps this module langgraph-free at import time (~950 modules).
GraphRunInput: TypeAlias = "str | Command"
GraphStateValues: TypeAlias = dict[str, Any]
DEFAULT_GRAPH_ID = "EvoScientist"


def resolve_per_run_config(
    thread_id: str,
    configurable_extra: Mapping[str, Any] | None,
    *,
    per_run_overrides: Mapping[str, Any] | None = None,
    recursion_limit: int | None = None,
    hitl_suppressed: bool = False,
    rubric_run: bool = False,
    model_retry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the per-run LangGraph config for a gateway stream call.

    Pure assembly - this module reads no config. Each backend resolves the
    per-run values and passes them in:

    - the server gateway extracts ``model`` / ``model_provider`` /
      ``recursion_limit`` from the live session config (a per-call
      ``recursion_limit`` overrides the server's construction-time
      ``.with_config`` binding, so a shared server picks up the client's
      live limit per run instead of at restart);
    - both backends pass ``hitl_suppressed`` from
      ``backends.hitl_suppressed_for_run`` (``config.auto_mode`` or
      ``config.auto_approve``): a run that disarms the always-armed interrupt
      is then backend-guarded. The key is written on every gateway run (``True``
      and ``False``), so a gateway run's arming is fixed by its own session
      config and never falls back to the serving process's ``auto_approve`` on
      an absent key;
    - the local backend passes no model/limit overrides: its agent is
      rebuilt on model switches and already binds ``recursion_limit`` at
      construction from the same live config.

    Merges, in precedence order (lowest to highest):

    1. ``per_run_overrides`` (server backend session defaults),
    2. the suppression key (always written, ``True`` or ``False``),
    3. caller-supplied ``configurable_extra`` (e.g. ``active_teams``) - an
       explicit per-run injection is more specific than the session default,
    3b. the retry tier this run carries (``model_retry``), when the caller
       resolved one - the main agent follows the CLI's tier on either backend,
    4. for a run that carries a rubric, ``rubric_run["mode"] = "input"`` on
       top of whatever marker the caller supplied,
    5. ``thread_id`` - structural key, always set last.
    """
    configurable: dict[str, Any] = dict(per_run_overrides or {})
    from ..backends import HITL_SUPPRESSED_KEY, MODEL_RETRY_RUN_KEY, RUBRIC_RUN_KEY

    configurable[HITL_SUPPRESSED_KEY] = bool(hitl_suppressed)
    if configurable_extra:
        configurable.update(configurable_extra)
    if model_retry is not None:
        configurable[MODEL_RETRY_RUN_KEY] = dict(model_retry)
    if rubric_run:
        # Input text is the most specific source; a client marker may still
        # carry checklist operations to apply.
        marker = configurable.get(RUBRIC_RUN_KEY)
        configurable[RUBRIC_RUN_KEY] = {
            **(marker if isinstance(marker, dict) else {}),
            "mode": "input",
        }
    configurable["thread_id"] = thread_id

    run_config: dict[str, Any] = {"configurable": configurable}
    if recursion_limit is not None:
        run_config["recursion_limit"] = recursion_limit
    return run_config


@dataclass(frozen=True, slots=True)
class GraphTarget:
    """Identifies the graph/workspace a thread operation targets.

    ``workspace_dir`` is the workspace root and ``run_dir`` the run folder a
    ``--mode=run`` session works in (``SessionDirs.metadata()`` fills both).
    ``local_graph`` is the in-process execution handle required only by the
    local backend. Server backends select execution via ``graph_id``.
    """

    graph_id: str = DEFAULT_GRAPH_ID
    workspace_dir: str | None = None
    run_dir: str | None = None
    local_graph: CompiledStateGraph | None = None


@dataclass(slots=True)
class TurnPause:
    """Shared only by a terminal turn and its successive answers."""

    run_id: str | None = None


@dataclass(frozen=True, slots=True)
class RunRequest:
    """A graph turn request, independent of the UI that initiated it."""

    message: GraphRunInput
    thread_id: str
    metadata: dict[str, Any] | None = None
    media: list[str] | None = None
    target: GraphTarget | None = None
    configurable_extra: dict[str, Any] | None = None
    """Extra keys to merge into the LangGraph ``configurable`` dict alongside
    ``thread_id`` — e.g. ``{"active_teams": [...]}`` from the TUI
    ``/expert`` command. WebUI callers achieve the same effect via
    ``langgraph_sdk``'s ``config.configurable`` on their own; this field is
    the local-gateway equivalent so CLI / TUI / headless serve can bias
    the run identically."""
    rubric: str | None = None
    """Acceptance criteria this turn is graded against; ``None`` means ungraded."""
    goal_request: dict[str, Any] | None = None
    """A ``/goal`` request; the run then carries no message (``message`` is ``""``)."""
    bg_processes: dict[str, dict] | None = None
    """Terminal process records to checkpoint with a notification message."""
    notified_async_runs: dict[str, str] | None = None
    """Map of async run IDs to task IDs announced in this notification message."""
    on_stop_unconfirmed: Callable[[], None] | None = field(
        default=None, compare=False, repr=False
    )
    """Notify a terminal that closing its stream did not confirm its run stopped."""
    turn_pause: TurnPause | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class ThreadResolution:
    """Result of resolving an exact or prefix thread id."""

    thread_id: str | None
    matches: tuple[str, ...] = ()

    @property
    def found(self) -> bool:
        return self.thread_id is not None

    @property
    def ambiguous(self) -> bool:
        return self.thread_id is None and bool(self.matches)


class ThreadStore(Protocol):
    """Thread persistence operations used by graph gateways."""

    def generate_thread_id(self) -> str:
        """Generate a new thread id."""

    async def list_threads(
        self,
        *,
        limit: int = 20,
        include_message_count: bool = False,
        include_preview: bool = False,
    ) -> list[dict[str, Any]]:
        """Return persisted threads."""

    async def resolve_thread_id_prefix(
        self,
        thread_id_or_prefix: str,
    ) -> tuple[str | None, list[str]]:
        """Resolve an exact or prefix thread id."""

    async def get_thread_metadata(self, thread_id: str) -> dict[str, Any] | None:
        """Return persisted metadata for a thread, if available."""

    async def get_thread_messages(self, thread_id: str) -> list[Any]:
        """Return persisted messages for a thread."""

    async def thread_exists(self, thread_id: str) -> bool:
        """Return whether a thread exists."""

    async def delete_thread(self, thread_id: str) -> bool:
        """Delete a thread and its persisted state."""


class PauseNotClosedError(RuntimeError):
    """A new message was refused because the thread's open pause could not be
    closed: the server would take the message as the pause's answer. Sending
    again may fail the same way; a new conversation works.
    """


class ThreadBusyError(RuntimeError):
    """A run is still in flight on the thread, so the request was refused.

    Raised for a new message the server refuses because the thread is busy,
    and for a pause that cannot be closed while its run still works. The
    caller can send again once the thread is idle (``wait_until_idle``).
    """


class GraphGateway(Protocol):
    """One authority for graph runs and thread lifecycle operations."""

    events: SessionEvents | None

    async def create_thread(
        self,
        target: GraphTarget | None = None,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Create or reserve a new thread id."""

    async def list_threads(
        self,
        *,
        limit: int = 20,
        include_message_count: bool = False,
        include_preview: bool = False,
        target: GraphTarget | None = None,
    ) -> list[dict[str, Any]]:
        """Return user-facing threads for the active backend."""

    async def resolve_thread(
        self,
        thread_id_or_prefix: str,
        target: GraphTarget | None = None,
    ) -> ThreadResolution:
        """Resolve a thread id or prefix."""

    async def get_thread_metadata(
        self,
        thread_id: str,
        target: GraphTarget | None = None,
    ) -> dict[str, Any] | None:
        """Return persisted metadata for a thread, if available."""

    async def get_thread_messages(
        self,
        thread_id: str,
        target: GraphTarget | None = None,
    ) -> list[Any]:
        """Return persisted messages for a thread."""

    async def thread_exists(
        self,
        thread_id: str,
        target: GraphTarget | None = None,
    ) -> bool:
        """Return whether a thread exists in the active backend."""

    async def delete_thread(
        self,
        thread_id: str,
        target: GraphTarget | None = None,
    ) -> bool:
        """Delete a thread and its persisted state."""

    async def clone_thread(
        self,
        source_thread_id: str,
        *,
        metadata: dict[str, Any] | None = None,
        target: GraphTarget | None = None,
    ) -> str:
        """Clone a thread and return the cloned thread id."""

    def stream_events(self, request: RunRequest) -> AsyncIterator[GraphEvent]:
        """Stream normalized graph events for the request target."""

    async def get_state_values(
        self,
        target: GraphTarget,
        thread_id: str,
    ) -> GraphStateValues:
        """Return the graph state values for a thread."""

    async def get_state_snapshot(
        self,
        target: GraphTarget,
        thread_id: str,
    ) -> Any:
        """Return the checkpoint snapshot for a thread.

        Recovery and HITL close inspect ``next``, ``tasks``, ``interrupts``,
        and ``values`` through this method instead of
        ``GraphTarget.local_graph``. Local backends return the compiled
        graph's ``StateSnapshot``; server backends normalize
        ``threads.get_state`` to the same attribute surface.
        """

    async def wait_until_idle(
        self,
        target: GraphTarget,
        thread_id: str,
        *,
        timeout: float,
    ) -> bool:
        """Wait until no run is in flight on the thread.

        Returns ``False`` when one still is after *timeout* seconds. A run
        paused at an approval keeps working on the other tasks of its step,
        and the server refuses state writes until it stops. A local backend
        has nothing in flight between turns and returns ``True`` at once.
        """

    async def cancel(self, target: GraphTarget, thread_id: str) -> bool:
        """Stop what runs on the thread and close what it left open as stopped.

        Closes a pause, and the calls a run cut mid-step left without a
        result; a clean thread with nothing running is left as it is. Raises
        when the thread could not be closed. A stop that does not settle
        within a few seconds returns ``False``: the runs may still be going, and the
        next message closes the pause once the thread is idle.
        A local backend's run is stopped by cancelling its task, so there it
        only closes the thread. Returns ``True`` on confirmation.
        """

    async def queue_close(
        self,
        target: GraphTarget,
        thread_id: str,
        *,
        reason: ParkedCloseReason,
        interrupt_ids: Collection[str] | None = None,
    ) -> str | None:
        """Close the thread's pause as *reason* once the runs before it end.

        A server backend queues a run that closes the pause without another
        model step (``CLOSE_PAUSE_KEY``) and returns its id at once, for
        ``join_run``; the other tasks of the paused step finish first, and
        the thread reads busy until the close has run. A stop cancels it with
        the thread's other runs. With *interrupt_ids*, a thread no longer parked
        at any of them has moved on and is left as it is. A local backend has
        nothing running between turns: it closes at once and returns
        ``None``.
        """

    async def join_run(self, target: GraphTarget, thread_id: str, run_id: str) -> str:
        """Wait for the thread's run *run_id* to end; return its status
        (``success``, ``error``, ``interrupted`` for a cancelled run)."""

    async def update_state_values(
        self,
        target: GraphTarget,
        thread_id: str,
        values: GraphStateValues | None,
        *,
        as_node: str | None = None,
    ) -> None:
        """Update graph state values for a thread.

        ``as_node`` attributes the write. ``None`` keeps the historical
        default (``"model"`` when the values carry a summarization event).
        ``values=None`` with ``as_node="__end__"`` clears pending tasks.
        """

    async def get_run_status(
        self,
        target: GraphTarget,
        thread_id: str,
        run_id: str,
    ) -> str:
        """Return the task run's status from the server it runs on.

        Async sub-agent tasks run on the langgraph dev server under both
        backends, so this reads the run's status there. The client-side
        async-task read path uses it to detect completion without the
        in-process notifier. Propagates read errors (server unavailable, run
        not found) like the other state reads; the reader treats a failed read
        as "not yet terminal".
        """

    async def get_run_events(self, thread_id: str, run_id: str) -> list[GraphEvent]:
        """Replay just the messages produced by this async sub-agent run."""

    async def get_process_status(
        self,
        target: GraphTarget,
        thread_id: str,
        process_id: str,
    ) -> str:
        """Return a background process's live status from the graph process.

        Background processes launched via ``run_in_background`` run in the graph
        process (in-process on the local backend, the langgraph dev server on the
        server backend), so their status lives in that process's registry. On the
        local backend, the gateway falls back to the dev server for ids it does not
        know (e.g. processes launched by the WebUI on a shared thread). The
        client-side ``bg_processes`` read path polls this to detect exit without
        the in-process notifier, mirroring :meth:`get_run_status`. Returns one of
        ``running`` / ``success`` / ``error`` / ``interrupted`` / ``unknown``;
        a failed read is treated as "not yet terminal" by the reader.
        """


def runs_in_process(graph_gateway: Any) -> bool:
    """Whether a session's runs execute in-process (the local gateway)."""
    from .server import LangGraphServerGateway

    execute_gateway = getattr(graph_gateway, "execute_gateway", graph_gateway)
    return not isinstance(execute_gateway, LangGraphServerGateway)
