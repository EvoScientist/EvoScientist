"""Composite gateway: read from the local store, execute on the langgraph server.

Stage 4 of the gateway migration (issue #432) keeps every catalog/history read on
the local SQLite readers while routing graph execution to the langgraph server.
Both backends write the same checkpoint database — the local gateway and the
server's ``create_checkpointer_for_langgraph_api`` resolve the same
``sessions.py:get_db_path()`` — so once a thread has run on the server it is
fully readable through the local route with no server round-trip, and for any
thread that has executed the local reader is never stale relative to the server.
(A server thread created but not yet run is the one gap — see the catalog note
below.) Reads and execution are already separate
methods on the :class:`~EvoScientist.gateway.types.GraphGateway` protocol, but a
single gateway instance serves both, so the split lives here: a wrapper holding
one ``read`` gateway and one ``execute`` gateway and dispatching each protocol
method to the right one.

Routing table (read = local, execute = langgraph server):

- Catalog / history / existence: ``list_threads``, ``resolve_thread``,
  ``get_thread_metadata``, ``get_thread_messages`` and ``thread_exists`` all go to
  the local reader only. Because both backends share the one database this still
  returns server-executed threads, matches the flag-off behavior exactly, and
  keeps reads working with no live server. (The server registry additionally
  knows UUID threads that were created but never run; those hold no checkpoint
  state, so surfacing them — as empty sessions whose short ids the local resolver
  cannot match — would cost a per-thread ``get_state`` for no user-visible gain.
  For the same reason ``resolve_thread`` and ``thread_exists`` report a miss for a
  server thread created but not yet run, until its first run writes a checkpoint;
  the execution surfaces go create -> stream without resolving in between, so this
  is unreachable on the current paths.)
- Live state: ``get_state_values`` and ``get_state_snapshot`` route UUIDs to the
  server with NO local fallback (the local versions need a local graph the
  server-execute caller does not supply); they reflect the run's live ``next`` /
  interrupts, which only the executor holds. Legacy ids read local.
- Execution: ``create_thread`` goes to the server (it mints the id, so there is
  no id to guard); ``stream_events`` / ``update_state_values`` / ``clone_thread``
  go to the server guarded on a UUID id; ``get_run_status`` / ``get_process_status``
  go to the server, where runs and background processes live.
- ``delete_thread`` deletes a UUID on the server first (it asks the thread's
  runs to stop, then deletes the thread), then removes the local rows. A server
  error propagates and leaves the local rows for a plain retry; a thread the
  server does not have is still removed locally. A local failure after a server
  delete is only logged, since the server's delete already removed the thread's
  checkpoints from the shared database. Legacy ids are local-only.

**Legacy (non-UUID) thread ids** are local-only: langgraph-api rejects non-UUID
ids, so a legacy thread can never be registered or executed server-side. Reads
keep working through the local route; execution raises
:class:`LegacyThreadServerExecutionError` with clear guidance rather than failing
silently or splitting execution back across two live executors.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Collection
from contextlib import aclosing
from typing import TYPE_CHECKING, Any

from .server import _is_uuid
from .types import (
    GraphEvent,
    GraphStateValues,
    GraphTarget,
    RunRequest,
    ThreadResolution,
)

if TYPE_CHECKING:
    from ..backends import ParkedCloseReason
    from ..middleware.events import SessionEvents
    from .types import GraphGateway

logger = logging.getLogger(__name__)


class LegacyThreadServerExecutionError(RuntimeError):
    """Raised when server execution is requested for a legacy (non-UUID) thread.

    langgraph-api only accepts UUID-shaped thread ids, so a pre-migration thread
    (short-hex id) can never run server-side. Its history stays readable through
    the local route; only execution is refused.
    """

    def __init__(self, thread_id: str) -> None:
        super().__init__(
            f"Thread {thread_id!r} predates server execution (legacy non-UUID id) "
            f"and cannot run on the langgraph server. Start a new session with "
            f"/new to continue on the server backend; the old thread stays readable."
        )
        self.thread_id = thread_id


class CompositeGraphGateway:
    """Route reads to ``read`` and execution to ``execute`` per the module docstring."""

    def __init__(self, *, read: GraphGateway, execute: GraphGateway) -> None:
        self._read = read
        self._execute = execute

    @property
    def execute_gateway(self) -> GraphGateway:
        """The execution-side gateway (server), e.g. for boot-time parked-thread repair."""
        return self._execute

    # ``events`` is the streaming event sink; it belongs to the execution side.
    @property
    def events(self) -> SessionEvents | None:
        return self._execute.events

    @events.setter
    def events(self, value: SessionEvents | None) -> None:
        self._execute.events = value

    # --- Catalog / read -------------------------------------------------------

    async def list_threads(
        self,
        *,
        limit: int = 20,
        include_message_count: bool = False,
        include_preview: bool = False,
        target: GraphTarget | None = None,
    ) -> list[dict[str, Any]]:
        # Local reader only: it already sees server-executed threads (shared
        # sessions.db). Unioning the server registry would append never-run
        # empty sessions after the local rows without re-sorting.
        return await self._read.list_threads(
            limit=limit,
            include_message_count=include_message_count,
            include_preview=include_preview,
            target=target,
        )

    async def resolve_thread(
        self,
        thread_id_or_prefix: str,
        target: GraphTarget | None = None,
    ) -> ThreadResolution:
        return await self._read.resolve_thread(thread_id_or_prefix, target)

    async def get_thread_metadata(
        self,
        thread_id: str,
        target: GraphTarget | None = None,
    ) -> dict[str, Any] | None:
        return await self._read.get_thread_metadata(thread_id, target)

    async def get_thread_messages(
        self,
        thread_id: str,
        target: GraphTarget | None = None,
    ) -> list[Any]:
        return await self._read.get_thread_messages(thread_id, target)

    async def get_state_values(
        self,
        target: GraphTarget,
        thread_id: str,
    ) -> GraphStateValues:
        # No local fallback here: local get_state_values needs target.local_graph,
        # which a server-execute caller does not supply.
        if _is_uuid(thread_id):
            return await self._execute.get_state_values(target, thread_id)
        return await self._read.get_state_values(target, thread_id)

    async def get_state_snapshot(
        self,
        target: GraphTarget,
        thread_id: str,
    ) -> Any:
        # Same routing as get_state_values: HITL close reads ``next`` / tasks /
        # interrupts and then writes through the server, so the snapshot must
        # come from the executor too.
        if _is_uuid(thread_id):
            return await self._execute.get_state_snapshot(target, thread_id)
        return await self._read.get_state_snapshot(target, thread_id)

    async def wait_until_idle(
        self,
        target: GraphTarget,
        thread_id: str,
        *,
        timeout: float,
    ) -> bool:
        if _is_uuid(thread_id):
            return await self._execute.wait_until_idle(
                target, thread_id, timeout=timeout
            )
        return True

    async def cancel(self, target: GraphTarget, thread_id: str) -> bool:
        if _is_uuid(thread_id):
            return await self._execute.cancel(target, thread_id)
        return True

    async def queue_close(
        self,
        target: GraphTarget,
        thread_id: str,
        *,
        reason: ParkedCloseReason,
        interrupt_ids: Collection[str] | None = None,
    ) -> str | None:
        if _is_uuid(thread_id):
            return await self._execute.queue_close(
                target, thread_id, reason=reason, interrupt_ids=interrupt_ids
            )
        from ..backends import close_parked_checkpoint

        await close_parked_checkpoint(
            self,
            target,
            thread_id,
            reason=reason,
            wait_seconds=0,
            interrupt_ids=interrupt_ids,
        )
        return None

    async def join_run(self, target: GraphTarget, thread_id: str, run_id: str) -> str:
        return await self._execute.join_run(target, thread_id, run_id)

    async def thread_exists(
        self,
        thread_id: str,
        target: GraphTarget | None = None,
    ) -> bool:
        return await self._read.thread_exists(thread_id, target)

    async def delete_thread(
        self,
        thread_id: str,
        target: GraphTarget | None = None,
    ) -> bool:
        # Server first, so a server error leaves the local rows for a retry.
        exec_ok = False
        if _is_uuid(thread_id):
            exec_ok = await self._execute.delete_thread(thread_id, target)
        try:
            read_ok = await self._read.delete_thread(thread_id, target)
        except Exception as exc:
            if exec_ok:
                logger.warning(
                    "Server deletion completed for thread %r, but local cleanup failed: %r",
                    thread_id,
                    exc,
                )
                return True
            raise
        return read_ok or exec_ok

    # --- Execution ------------------------------------------------------------

    async def create_thread(
        self,
        target: GraphTarget | None = None,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        return await self._execute.create_thread(target, metadata=metadata)

    async def clone_thread(
        self,
        source_thread_id: str,
        *,
        metadata: dict[str, Any] | None = None,
        target: GraphTarget | None = None,
    ) -> str:
        if not _is_uuid(source_thread_id):
            raise LegacyThreadServerExecutionError(source_thread_id)
        return await self._execute.clone_thread(
            source_thread_id, metadata=metadata, target=target
        )

    async def stream_events(self, request: RunRequest) -> AsyncIterator[GraphEvent]:
        # Async generator, not a plain method returning the inner iterator: the
        # legacy-thread guard must fire *inside* iteration, not at call time. If
        # it raised at call time, a stream consumer that only guards its
        # ``async for`` (``--output-format stream-json`` via ``write_events_as_json``)
        # would get an empty stream — no ``error`` line, no ``done`` — because the
        # raise escapes before the first ``__anext__``. Yielding a normalized
        # error event first lets that consumer emit the failure; the raise still
        # reaches surfaces that render the exception directly (the Rich CLI).
        if not _is_uuid(request.thread_id):
            exc = LegacyThreadServerExecutionError(request.thread_id)
            yield {"type": "error", "message": str(exc)}
            raise exc
        # ``aclosing`` forwards an early close (the consumer leaving the stream
        # at an approval or a question) to the inner iterator, so it is closed
        # in the consumer's task and context rather than by the loop's
        # generator finalizer.
        async with aclosing(self._execute.stream_events(request)) as events:
            async for event in events:
                yield event

    async def update_state_values(
        self,
        target: GraphTarget,
        thread_id: str,
        values: GraphStateValues | None,
        *,
        as_node: str | None = None,
    ) -> None:
        if not _is_uuid(thread_id):
            raise LegacyThreadServerExecutionError(thread_id)
        await self._execute.update_state_values(
            target, thread_id, values, as_node=as_node
        )

    async def get_run_status(
        self,
        target: GraphTarget,
        thread_id: str,
        run_id: str,
    ) -> str:
        return await self._execute.get_run_status(target, thread_id, run_id)

    async def get_run_events(self, thread_id: str, run_id: str) -> list[GraphEvent]:
        return await self._execute.get_run_events(thread_id, run_id)

    async def get_process_status(
        self,
        target: GraphTarget,
        thread_id: str,
        process_id: str,
    ) -> str:
        return await self._execute.get_process_status(target, thread_id, process_id)
