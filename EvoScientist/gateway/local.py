"""Local in-process gateway backend preserving current behavior."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Collection
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx

from .. import sessions as session_store
from ..langgraph_dev.manager import needs_langgraph_dev
from .types import (
    GraphEvent,
    GraphStateValues,
    GraphTarget,
    RunRequest,
    ThreadResolution,
    ThreadStore,
)

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from ..backends import ParkedCloseReason
    from ..middleware.events import SessionEvents
    from ..runtime import AsyncRuntime


@dataclass(frozen=True, slots=True)
class LocalThreadStore:
    """Thread store backed by the current ``sessions.py`` module."""

    def generate_thread_id(self) -> str:
        return session_store.generate_thread_id()

    async def list_threads(
        self,
        *,
        limit: int = 20,
        include_message_count: bool = False,
        include_preview: bool = False,
    ) -> list[dict[str, Any]]:
        return await session_store.list_threads(
            limit=limit,
            include_message_count=include_message_count,
            include_preview=include_preview,
        )

    async def resolve_thread_id_prefix(
        self,
        thread_id_or_prefix: str,
    ) -> tuple[str | None, list[str]]:
        return await session_store.resolve_thread_id_prefix(thread_id_or_prefix)

    async def get_thread_metadata(self, thread_id: str) -> dict[str, Any] | None:
        return await session_store.get_thread_metadata(thread_id)

    async def get_thread_messages(self, thread_id: str) -> list[Any]:
        return await session_store.get_thread_messages(thread_id)

    async def thread_exists(self, thread_id: str) -> bool:
        return await session_store.thread_exists(thread_id)

    async def delete_thread(self, thread_id: str) -> bool:
        return await session_store.delete_thread(thread_id)


@dataclass(slots=True)
class LocalGraphGateway:
    """Gateway backed by the current in-process graph and session helpers.

    ``events`` is the frontend/session event sink for this runtime — normally
    the same instance injected into the agent's middleware. If it is ``None``,
    ``stream_agent_events`` creates a per-run session sink and binds it for
    default main-agent middleware via ``RunScopedEventSink``.
    """

    thread_store: ThreadStore = field(default_factory=LocalThreadStore)
    events: SessionEvents | None = None
    async_runtime: AsyncRuntime | None = None

    async def create_thread(
        self,
        target: GraphTarget | None = None,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        return self.thread_store.generate_thread_id()

    async def list_threads(
        self,
        *,
        limit: int = 20,
        include_message_count: bool = False,
        include_preview: bool = False,
        target: GraphTarget | None = None,
    ) -> list[dict[str, Any]]:
        return await self.thread_store.list_threads(
            limit=limit,
            include_message_count=include_message_count,
            include_preview=include_preview,
        )

    async def resolve_thread(
        self,
        thread_id_or_prefix: str,
        target: GraphTarget | None = None,
    ) -> ThreadResolution:
        resolved, matches = await self.thread_store.resolve_thread_id_prefix(
            thread_id_or_prefix
        )
        return ThreadResolution(resolved, tuple(matches))

    async def get_thread_metadata(
        self,
        thread_id: str,
        target: GraphTarget | None = None,
    ) -> dict[str, Any] | None:
        return await self.thread_store.get_thread_metadata(thread_id)

    async def get_thread_messages(
        self,
        thread_id: str,
        target: GraphTarget | None = None,
    ) -> list[Any]:
        return await self.thread_store.get_thread_messages(thread_id)

    async def thread_exists(
        self,
        thread_id: str,
        target: GraphTarget | None = None,
    ) -> bool:
        return await self.thread_store.thread_exists(thread_id)

    async def delete_thread(
        self,
        thread_id: str,
        target: GraphTarget | None = None,
    ) -> bool:
        return await self.thread_store.delete_thread(thread_id)

    async def clone_thread(
        self,
        source_thread_id: str,
        *,
        metadata: dict[str, Any] | None = None,
        target: GraphTarget | None = None,
    ) -> str:
        raise NotImplementedError("LocalGraphGateway does not support thread cloning.")

    def stream_events(self, request: RunRequest) -> AsyncIterator[GraphEvent]:
        target = request.target
        local_graph = self._require_local_graph(target)
        if target is None:
            raise RuntimeError("LocalGraphGateway requires GraphTarget.local_graph")
        return self._stream_events(local_graph, target, request)

    async def _stream_events(
        self,
        local_graph: CompiledStateGraph,
        target: GraphTarget,
        request: RunRequest,
    ) -> AsyncIterator[GraphEvent]:
        from ..stream.events import stream_agent_events

        inner = stream_agent_events(
            local_graph,
            request.message,
            request.thread_id,
            metadata=request.metadata,
            media=request.media,
            events=self.events,
            configurable_extra=request.configurable_extra,
            rubric=request.rubric,
            goal_request=request.goal_request,
            bg_processes=request.bg_processes,
            notified_async_runs=request.notified_async_runs,
            async_media_runs=request.async_media_runs,
        )
        try:
            async for event in inner:
                yield event
        finally:
            await inner.aclose()

    async def get_state_snapshot(
        self,
        target: GraphTarget,
        thread_id: str,
    ) -> Any:
        async def read() -> Any:
            local_graph = self._require_local_graph(target)
            return await local_graph.aget_state(
                {"configurable": {"thread_id": thread_id}}
            )

        return await self._run_on_runtime(read)

    async def get_state_values(
        self,
        target: GraphTarget,
        thread_id: str,
    ) -> GraphStateValues:
        snapshot = await self.get_state_snapshot(target, thread_id)
        values: GraphStateValues = snapshot.values
        return values

    async def wait_until_idle(
        self,
        target: GraphTarget,
        thread_id: str,
        *,
        timeout: float,
    ) -> bool:
        return True

    async def queue_close(
        self,
        target: GraphTarget,
        thread_id: str,
        *,
        reason: ParkedCloseReason,
        interrupt_ids: Collection[str] | None = None,
    ) -> str | None:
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
        raise NotImplementedError("The local backend queues no runs")

    async def cancel(self, target: GraphTarget, thread_id: str) -> None:
        from ..backends import close_parked_checkpoint

        await close_parked_checkpoint(
            self, target, thread_id, reason="stopped", wait_seconds=0
        )

    async def update_state_values(
        self,
        target: GraphTarget,
        thread_id: str,
        values: GraphStateValues | None,
        *,
        as_node: str | None = None,
    ) -> None:
        async def update() -> None:
            local_graph = self._require_local_graph(target)
            effective_as_node = as_node
            if (
                effective_as_node is None
                and isinstance(values, dict)
                and "_summarization_event" in values
            ):
                effective_as_node = "model"
            await local_graph.aupdate_state(
                {"configurable": {"thread_id": thread_id}},
                values,
                as_node=effective_as_node,
            )

        await self._run_on_runtime(update)

    async def _run_on_runtime(
        self,
        operation: Callable[[], Awaitable[Any]],
    ) -> Any:
        """Run checkpointer state access on the runtime loop when configured."""
        runtime = self.async_runtime
        if runtime is None or runtime.is_current_loop():
            return await operation()
        return await runtime.run_async(operation)

    def _dev_server_client(self):
        from ..langgraph_dev.sdk import (
            cached_langgraph_async_client,
            configured_langgraph_dev_url,
        )

        return cached_langgraph_async_client(configured_langgraph_dev_url())

    async def get_run_status(
        self,
        target: GraphTarget,
        thread_id: str,
        run_id: str,
    ) -> str:
        # The main graph runs in-process, but async sub-agent tasks still run
        # on the langgraph dev server (launching them requires it up), so their
        # run status lives there — read it through the dev-server SDK client.
        client = self._dev_server_client()
        run = await client.runs.get(thread_id, run_id)
        return run["status"]

    async def get_run_events(self, thread_id: str, run_id: str) -> list[GraphEvent]:
        from .server import async_run_events

        return await async_run_events(self._dev_server_client(), thread_id, run_id)

    async def get_process_status(
        self,
        target: GraphTarget,
        thread_id: str,
        process_id: str,
    ) -> str:
        # Processes launched by the in-process graph are in this registry;
        # processes launched by the dev server (e.g. WebUI turns on a shared
        # thread) are only in its registry.
        from .. import background

        status = background.poll_status(process_id)
        if status != "unknown":
            return status

        # Only query the dev server when the config says one should exist.
        # If it's down or was never started, return "unknown" (the notifier
        # reports this id as untracked). Timeouts and HTTP errors propagate for
        # retry.
        from ..EvoScientist import _ensure_config
        from ..langgraph_dev.sdk import (
            configured_langgraph_dev_url,
            langgraph_async_client_scoped,
        )

        cfg = _ensure_config()
        if not needs_langgraph_dev(cfg, backend="local"):
            return "unknown"

        try:
            async with langgraph_async_client_scoped(
                configured_langgraph_dev_url()
            ) as client:
                data = await client.http.get(
                    "/api/bg_process_status", params={"process_id": process_id}
                )
        except httpx.ConnectError:
            return "unknown"
        return data["status"]

    def _require_local_graph(self, target: GraphTarget | None) -> CompiledStateGraph:
        if target is None or target.local_graph is None:
            raise RuntimeError("LocalGraphGateway requires GraphTarget.local_graph")
        return target.local_graph
