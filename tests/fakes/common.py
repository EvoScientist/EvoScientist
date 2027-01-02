"""Shared test doubles for gateway/runtime boundaries."""

from __future__ import annotations

import asyncio
import dataclasses
import io
import json
import re
import threading
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
from langchain_core.messages import BaseMessage
from langgraph_sdk.client import LangGraphClient
from langgraph_sdk.errors import APIStatusError, ConflictError, NotFoundError
from langgraph_sdk.schema import StreamPart
from rich.console import Console

from EvoScientist.backends import REJECT_WAIT_NOTICE_GRACE_SECONDS
from EvoScientist.channels.base import Channel
from EvoScientist.channels.bus.events import InboundMessage, OutboundMessage
from EvoScientist.commands.base import CommandUI
from EvoScientist.gateway import (
    GraphEvent,
    GraphGateway,
    GraphStateValues,
    GraphTarget,
    LangGraphServerGateway,
    LangGraphServerThreadStore,
    RunRequest,
    ThreadResolution,
    ThreadStore,
)
from EvoScientist.paths import Workspace

# A path value for tests whose code never touches the workspace folder.
TEST_WORKSPACE = Workspace("/nonexistent/evosci-test-workspace")

_DEFAULT_COPY_RESPONSE = object()


def printed(renderable: object) -> str:
    """What a terminal shows for *renderable*."""
    out = io.StringIO()
    Console(file=out, width=200, color_system=None).print(renderable)
    return out.getvalue()


def plain(output: str) -> str:
    """Printed *output* without its colors and line breaks."""
    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", output).split())


class BusLoopThread:
    """A dedicated event loop running in a background thread (like the bus)."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self.loop

    def __exit__(self, *exc):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=2)
        self.loop.close()


class FakeCommandUI(CommandUI):
    """Command UI test double with recorded calls and inert pickers."""

    def __init__(self, *, supports_interactive: bool = True) -> None:
        self._supports_interactive = supports_interactive
        self.system_messages: list[str] = []
        self.renderables: list[object] = []
        self.started = 0
        self.stopped = 0
        self.updated_tokens: list[int] = []
        self.chat_cleared = False
        self.quit_requested = False
        self.force_quit_requested = False
        self.started_sessions = 0
        self.resumed_sessions: list[tuple[str, str | None]] = []
        self.flushes = 0

    @property
    def supports_interactive(self) -> bool:
        return self._supports_interactive

    def append_system(self, text: str, style: str = "dim") -> None:
        self.system_messages.append(text)

    def mount_renderable(self, renderable: object) -> None:
        self.renderables.append(renderable)

    async def wait_for_thread_pick(
        self,
        threads: list[dict],
        current_thread: str,
        title: str,
    ) -> str | None:
        return None

    async def wait_for_skill_browse(
        self,
        index: list[dict],
        installed_names: set[str],
        pre_filter_tag: str,
    ) -> list[str] | None:
        return None

    async def wait_for_mcp_browse(
        self,
        servers: list,
        installed_names: set[str],
        pre_filter_tag: str,
    ) -> list | None:
        return None

    async def wait_for_model_pick(
        self,
        entries: list[tuple[str, str, str]],
        current_model: str | None,
        current_provider: str | None,
    ) -> tuple[str, str] | None:
        return None

    def clear_chat(self) -> None:
        self.chat_cleared = True

    def request_quit(self) -> None:
        self.quit_requested = True

    def force_quit(self) -> None:
        self.force_quit_requested = True

    async def start_new_session(self) -> None:
        self.started_sessions += 1

    async def handle_session_resume(
        self,
        thread_id: str,
        workspace_dir: str | None = None,
    ) -> None:
        self.resumed_sessions.append((thread_id, workspace_dir))

    async def flush(self) -> None:
        self.flushes += 1

    async def start_compacting_indicator(self) -> None:
        self.started += 1

    async def stop_compacting_indicator(self) -> None:
        self.stopped += 1

    def update_status_after_compact(self, tokens_after: int) -> None:
        self.updated_tokens.append(tokens_after)


@dataclass
class FakeChannelConfig:
    """Minimal config surface consumed by channel base tests."""

    text_chunk_limit: int = 4096
    allowed_senders: list | None = None
    allowed_channels: list | None = None
    proxy: str | None = None
    require_mention: str = "group"
    dm_policy: str = "allowlist"


class StubChannel(Channel):
    """Minimal concrete channel for unit tests of channel base behavior."""

    name = "stub"

    def __init__(self, config: Any | None = None) -> None:
        super().__init__(config or FakeChannelConfig())
        self._sent_chunks: list[tuple] = []
        self._typing_started: list[str] = []
        self._typing_stopped: list[str] = []
        self._started = False

    async def start(self) -> None:
        self._started = True
        self._running = True

    async def _send_chunk(
        self,
        chat_id: str,
        formatted_text: str,
        raw_text: str,
        reply_to: str | None,
        metadata: dict,
    ) -> None:
        self._sent_chunks.append(
            (chat_id, formatted_text, raw_text, reply_to, metadata)
        )

    async def _send_typing_action(self, chat_id: str) -> None:
        self._typing_started.append(chat_id)


def stub_consumer(workspace, gateway, **kwargs):
    """An ``InboundConsumer`` over one ``StubChannel`` and *gateway*."""
    from EvoScientist.channels.bus.message_bus import MessageBus
    from EvoScientist.channels.channel_manager import ChannelManager
    from EvoScientist.channels.consumer import InboundConsumer

    bus = MessageBus()
    manager = ChannelManager(bus, media_dir=workspace.root / "media")
    manager.register(StubChannel())
    return InboundConsumer(
        bus=bus,
        manager=manager,
        agent=MagicMock(),
        thread_id="",
        workspace=workspace,
        graph_gateway=gateway,
        inference_timeout=5.0,
        drain_timeout=1.0,
        **kwargs,
    )


class QueueFakeChannel(Channel):
    """Concrete channel with queue receive and captured outbound messages."""

    name = "fake"

    def __init__(self, config: Any | None = None) -> None:
        super().__init__(config or FakeChannelConfig())
        self._started = False
        self._stopped = False
        self._sent: list[OutboundMessage] = []

    async def start(self) -> None:
        self._started = True

    async def stop(self) -> None:
        self._stopped = True

    async def receive(self) -> AsyncIterator[InboundMessage]:
        while True:
            try:
                msg = await asyncio.wait_for(self._queue.get(), timeout=0.5)
                yield msg
            except TimeoutError:
                return

    async def send(self, message: OutboundMessage) -> bool:
        self._sent.append(message)
        return True

    async def _send_chunk(
        self,
        chat_id: str,
        formatted_text: str,
        raw_text: str,
        reply_to: str | None,
        metadata: dict,
    ) -> None:
        pass


class FakeThreadStore(ThreadStore):
    """Configurable ``ThreadStore`` test double with call recording."""

    def __init__(
        self,
        *,
        generated_thread_id: str = "unused",
        threads: list[dict[str, Any]] | None = None,
        resolved_thread_id: str | None = None,
        matches: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        messages: list[Any] | None = None,
        exists: bool = False,
        deleted: bool = False,
        errors: dict[str, BaseException] | None = None,
    ) -> None:
        self.generated_thread_id = generated_thread_id
        self.threads = threads or []
        self.resolved_thread_id = resolved_thread_id
        self.matches = matches or []
        self.metadata = metadata
        self.messages = messages or []
        self.exists = exists
        self.deleted = deleted
        self.errors = errors or {}
        self.calls: list[tuple[str, Any]] = []

    def _maybe_raise(self, method: str) -> None:
        error = self.errors.get(method)
        if error is not None:
            raise error

    def generate_thread_id(self) -> str:
        self.calls.append(("generate_thread_id", None))
        self._maybe_raise("generate_thread_id")
        return self.generated_thread_id

    async def list_threads(
        self,
        *,
        limit: int = 20,
        include_message_count: bool = False,
        include_preview: bool = False,
    ) -> list[dict[str, Any]]:
        self.calls.append(
            (
                "list_threads",
                {
                    "limit": limit,
                    "include_message_count": include_message_count,
                    "include_preview": include_preview,
                },
            )
        )
        self._maybe_raise("list_threads")
        return self.threads

    async def resolve_thread_id_prefix(
        self,
        thread_id_or_prefix: str,
    ) -> tuple[str | None, list[str]]:
        self.calls.append(("resolve_thread_id_prefix", thread_id_or_prefix))
        self._maybe_raise("resolve_thread_id_prefix")
        return self.resolved_thread_id, self.matches

    async def get_thread_metadata(self, thread_id: str) -> dict[str, Any] | None:
        self.calls.append(("get_thread_metadata", thread_id))
        self._maybe_raise("get_thread_metadata")
        return self.metadata

    async def get_thread_messages(self, thread_id: str) -> list[Any]:
        self.calls.append(("get_thread_messages", thread_id))
        self._maybe_raise("get_thread_messages")
        return self.messages

    async def thread_exists(self, thread_id: str) -> bool:
        self.calls.append(("thread_exists", thread_id))
        self._maybe_raise("thread_exists")
        return self.exists

    async def delete_thread(self, thread_id: str) -> bool:
        self.calls.append(("delete_thread", thread_id))
        self._maybe_raise("delete_thread")
        return self.deleted


FakeStreamFactory = Callable[[RunRequest], AsyncIterator[GraphEvent]]


class FakeGraphGateway(GraphGateway):
    """Configurable graph gateway test double with request recording."""

    def __init__(
        self,
        events: Iterable[GraphEvent] | None = None,
        *,
        stream: FakeStreamFactory | None = None,
        state_values: GraphStateValues | None = None,
        state_error: BaseException | None = None,
        generated_thread_ids: Iterable[str] | None = None,
        thread_store: ThreadStore | None = None,
        run_statuses: dict[str, str] | None = None,
        run_status_error: BaseException | None = None,
        process_statuses: dict[str, str] | None = None,
        process_status_error: BaseException | None = None,
        checkpoint: Any | None = None,
    ) -> None:
        self.events = list(events or [])
        self.stream = stream
        self.state_values = state_values or {}
        self.state_error = state_error
        self.generated_thread_ids = list(generated_thread_ids or [])
        self.thread_store = thread_store or FakeThreadStore()
        # run_id -> status, consulted by get_run_status; unknown ids read as
        # the non-terminal "running" so the reader leaves them for a later poll.
        self.run_statuses = run_statuses or {}
        self.run_status_error = run_status_error
        self.run_status_calls: list[tuple[str, str]] = []
        # process_id -> status, consulted by get_process_status; unknown ids read
        # as "running" so the reader leaves them for a later poll.
        self.process_statuses = process_statuses or {}
        self.process_status_error = process_status_error
        self.process_status_calls: list[str] = []
        self.checkpoint = checkpoint
        # What ``wait_until_idle`` answers, and its calls. ``busy_until_waited``:
        # still busy after the wait notice's grace, idle at the end of a
        # longer wait.
        self.idle = True
        self.busy_until_waited = False
        self.idle_waits: list[tuple[str, float]] = []
        # The threads ``cancel`` was called for.
        self.cancelled: list[str] = []
        self.stop_confirmed = True
        # ``queue_close`` calls as (thread_id, reason, interrupt_ids), and the
        # runs ``join_run`` waited for. A queued close closes the checkpoint
        # at once, as the server does on an idle thread; with ``hold_close``
        # it closes only when the event is set, at the end of its join.
        # ``close_status`` is how the close run ends; a close whose recovery
        # fails ends ``error``, as the server's close run does.
        self.queued_closes: list[tuple[str, str, list[str] | None]] = []
        self.joined_runs: list[str] = []
        self.hold_close: asyncio.Event | None = None
        self.close_status = "success"
        self.failed_closes: set[str] = set()
        self.requests: list[RunRequest] = []
        self.clone_calls: list[
            tuple[str, dict[str, Any] | None, GraphTarget | None]
        ] = []
        self.updated_states: list[
            tuple[GraphTarget, str, GraphStateValues | None, str | None]
        ] = []
        self.update_error: BaseException | None = None

    async def create_thread(
        self,
        target: GraphTarget | None = None,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        if self.generated_thread_ids:
            return self.generated_thread_ids.pop(0)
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
        self.clone_calls.append((source_thread_id, metadata, target))
        if self.generated_thread_ids:
            return self.generated_thread_ids.pop(0)
        return f"{source_thread_id}-clone"

    def stream_events(self, request: RunRequest) -> AsyncIterator[GraphEvent]:
        self.requests.append(request)
        if self.stream is not None:
            return self.stream(request)

        async def _events() -> AsyncIterator[GraphEvent]:
            for event in self.events:
                yield event

        return _events()

    async def get_state_values(
        self,
        target: GraphTarget,
        thread_id: str,
    ) -> GraphStateValues:
        if self.state_error is not None:
            raise self.state_error
        if self.checkpoint is not None:
            snapshot = await self.get_state_snapshot(target, thread_id)
            values = getattr(snapshot, "values", None) or {}
            return dict(values) if isinstance(values, dict) else {}
        return self.state_values

    async def get_state_snapshot(
        self,
        target: GraphTarget,
        thread_id: str,
    ) -> Any:
        if self.checkpoint is not None:
            return await self.checkpoint.aget_state(
                {"configurable": {"thread_id": thread_id}}
            )
        return SimpleNamespace(
            next=(),
            tasks=(),
            interrupts=(),
            values=self.state_values,
        )

    async def update_state_values(
        self,
        target: GraphTarget,
        thread_id: str,
        values: GraphStateValues | None,
        *,
        as_node: str | None = None,
    ) -> None:
        if self.update_error is not None:
            raise self.update_error
        self.updated_states.append((target, thread_id, values, as_node))
        if self.checkpoint is not None:
            await self.checkpoint.aupdate_state(
                {"configurable": {"thread_id": thread_id}},
                values,
                as_node=as_node,
            )

    async def wait_until_idle(
        self,
        target: GraphTarget,
        thread_id: str,
        *,
        timeout: float,
    ) -> bool:
        self.idle_waits.append((thread_id, timeout))
        if self.busy_until_waited:
            return timeout > REJECT_WAIT_NOTICE_GRACE_SECONDS
        return self.idle

    async def cancel(self, target: GraphTarget, thread_id: str) -> bool:
        self.cancelled.append(thread_id)
        return self.stop_confirmed

    async def queue_close(
        self,
        target: GraphTarget,
        thread_id: str,
        *,
        reason: Any,
        interrupt_ids: Any = None,
    ) -> str | None:
        ids = None if interrupt_ids is None else list(interrupt_ids)
        self.queued_closes.append((thread_id, reason, ids))
        run_id = f"close-{len(self.queued_closes)}"
        if self.hold_close is None and self.close_status == "success":
            if not await self._close_now(target, thread_id, reason, ids):
                self.failed_closes.add(run_id)
        return run_id

    async def join_run(self, target: GraphTarget, thread_id: str, run_id: str) -> str:
        self.joined_runs.append(run_id)
        if self.hold_close is not None:
            await self.hold_close.wait()
            if self.close_status == "success":
                _tid, reason, ids = self.queued_closes[int(run_id.split("-")[1]) - 1]
                if not await self._close_now(target, thread_id, reason, ids):
                    self.failed_closes.add(run_id)
        return "error" if run_id in self.failed_closes else self.close_status

    async def _close_now(
        self, target: GraphTarget, thread_id: str, reason: Any, ids: Any
    ) -> bool:
        """What the server's close run does (``main_graph._close_pause``):
        False when the close fails, which fails the server's run."""
        from EvoScientist.stream.events import (
            _GatewayCheckpointOps,
            _recover_interrupted_graph_state,
            _snapshot_interrupt_ids,
        )

        ops = _GatewayCheckpointOps(self, target, thread_id)
        pending = _snapshot_interrupt_ids(await ops.aget_state({}))
        if ids is not None and pending.isdisjoint(ids):
            return True
        return await _recover_interrupted_graph_state(
            ops,
            {"configurable": {"thread_id": thread_id}},
            close_interrupts=True,
            close_reason=reason,
        )

    async def get_run_status(
        self,
        target: GraphTarget,
        thread_id: str,
        run_id: str,
    ) -> str:
        self.run_status_calls.append((thread_id, run_id))
        if self.run_status_error is not None:
            raise self.run_status_error
        return self.run_statuses.get(run_id, "running")

    async def get_process_status(
        self,
        target: GraphTarget,
        thread_id: str,
        process_id: str,
    ) -> str:
        self.process_status_calls.append(process_id)
        if self.process_status_error is not None:
            raise self.process_status_error
        return self.process_statuses.get(process_id, "running")


class FakeCheckpointAgent:
    """Compiled-graph stand-in for ``_recover_interrupted_graph_state``.

    Models a HITL park: the first ``as_node="__end__"`` commits an optional
    pending sibling write and schedules ``model``; a trailing ``__end__``
    leaves ``next`` and ``tasks`` empty so recovery's verify can pass.
    """

    def __init__(
        self,
        *,
        values: dict[str, Any] | None = None,
        next: tuple[str, ...] = ("tools",),
        pending_write: Any | None = None,
        update_error: BaseException | None = None,
    ) -> None:
        self.values: dict[str, Any] = dict(values or {})
        self.next: tuple[str, ...] = next
        self.tasks: tuple[Any, ...] = (
            (SimpleNamespace(name=next[0], interrupts=()),) if next else ()
        )
        self.interrupts: tuple[Any, ...] = (object(),) if next else ()
        self.pending_write = pending_write
        self.update_error = update_error
        self.updates: list[tuple[Any, str | None]] = []

    async def aget_state(self, _config: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(
            next=self.next,
            tasks=self.tasks,
            interrupts=self.interrupts,
            values=self.values,
        )

    async def aupdate_state(
        self,
        _config: dict[str, Any],
        values: dict[str, Any] | None,
        as_node: str | None = None,
    ) -> None:
        if self.update_error is not None:
            raise self.update_error
        self.updates.append((values, as_node))
        if as_node == "__end__":
            if self.pending_write is not None:
                messages = list(self.values.get("messages") or [])
                messages.append(self.pending_write)
                self.values = {**self.values, "messages": messages}
                self.pending_write = None
            if self.next and self.next != ("model",):
                self.next = ("model",)
                self.tasks = (SimpleNamespace(name="model", interrupts=()),)
                self.interrupts = ()
            else:
                self.next = ()
                self.tasks = ()
                self.interrupts = ()
        elif isinstance(values, dict):
            # Results are written as the node the graph was parked at.
            messages = list(self.values.get("messages") or [])
            messages.extend(values.get("messages") or [])
            self.values = {**self.values, "messages": messages}


def paused_thread_state(*interrupt_ids: str) -> dict[str, Any]:
    """``threads.get_state`` of a thread paused at *interrupt_ids*."""
    return {"values": {}, "interrupts": [{"id": i} for i in interrupt_ids]}


def _json_fields(value: Any) -> dict[str, Any]:
    """An object of a stream part, as the server's JSON holds it."""
    if isinstance(value, BaseMessage):
        return value.model_dump()
    return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}


def server_event(part: Mapping[str, Any], event_id: str) -> StreamPart:
    """A local run's stream *part* (``tests.fakes.stream``), as the server sends it."""
    name = "|".join([part["type"], *part["ns"]])
    data = json.loads(json.dumps(part["data"], default=_json_fields))
    return StreamPart(name, data, event_id)


def sdk_error(error: type[APIStatusError], status: int, text: str) -> APIStatusError:
    """What the SDK raises when the server answers with *status*."""
    request = httpx.Request("POST", "http://127.0.0.1:2024/threads")
    response = httpx.Response(status, request=request)
    return error(text, response=response, body=None)


def not_found() -> APIStatusError:
    return sdk_error(NotFoundError, 404, "not found")


class FakeLangGraphRunsClient:
    """``client.runs``: each ``stream`` starts a run, ``run-1``, ``run-2``, ...,
    that streams the next of *scripts* and ends; with none left, a step that
    shows nothing.

    A script lists stream parts, of which the client gets those it asked for.
    An exception in it is raised there, an ``asyncio.Event`` awaited, a
    function called; an ``error`` part ends the run. An exception in place of
    a script refuses the run.
    """

    def __init__(self, *scripts: Iterable[Any] | Exception) -> None:
        self.scripts = list(scripts)
        self.starts: list[dict[str, Any]] = []
        self.rows: list[dict[str, Any]] = []  # oldest first
        self.cancelled: list[tuple[str, list[str]]] = []
        # Unset, the client never learns the id of the run it starts, or a
        # cancelled run goes on.
        self.announces = True
        self.stops = True

    async def stream(
        self,
        thread_id: str,
        assistant_id: str,
        *,
        metadata: dict[str, Any],
        stream_mode: list[str],
        stream_subgraphs: bool = False,
        on_run_created: Callable[[dict[str, Any]], None],
        **options: Any,
    ) -> AsyncIterator[StreamPart]:
        self.starts.append(
            {
                "thread_id": thread_id,
                "assistant_id": assistant_id,
                "metadata": metadata,
                **options,
            }
        )
        sent_as = {"messages-tuple": "messages", "messages": "messages/partial"}
        kinds = {sent_as.get(mode, mode) for mode in stream_mode} | {"error"}
        step = {"type": "updates", "ns": (), "data": {}}
        script = self.scripts.pop(0) if self.scripts else [step]
        if isinstance(script, Exception):
            raise script
        run_id = f"run-{len(self.starts)}"
        run = {"run_id": run_id, "status": "running", "metadata": metadata}
        self.rows.append(run)
        if self.announces:
            on_run_created({"run_id": run_id, "thread_id": thread_id})
            yield StreamPart("metadata", {"run_id": run_id}, "0")
        for number, item in enumerate(script, start=1):
            if isinstance(item, dict):
                if item["type"] not in kinds or (item["ns"] and not stream_subgraphs):
                    continue
                item = server_event(item, str(number))
            match item:
                case StreamPart(event="error"):
                    stopped = item.data["error"] == "UserInterrupt"
                    run["status"] = "interrupted" if stopped else "error"
                    yield item
                    return
                case StreamPart():
                    yield item
                case asyncio.Event():
                    await item.wait()
                case Exception():
                    raise item
                case _:
                    item()
        if run["status"] == "running":
            run["status"] = "success"

    async def get(self, thread_id: str, run_id: str) -> dict[str, Any]:
        for run in self.rows:
            if run["run_id"] == run_id:
                return run
        raise not_found()

    def active(self) -> list[dict[str, Any]]:
        return [run for run in self.rows if run["status"] in ("pending", "running")]

    async def cancel_many(self, *, thread_id: str, run_ids: list[str]) -> None:
        self.cancelled.append((thread_id, list(run_ids)))
        runs = [run for run in self.active() if run["run_id"] in run_ids]
        if not runs:
            raise not_found()
        for run in runs if self.stops else ():
            run["status"] = "interrupted"

    async def list(
        self,
        thread_id: str,
        *,
        limit: int = 10,
        offset: int = 0,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        runs = [run for run in reversed(self.rows) if status in (None, run["status"])]
        return runs[offset : offset + limit]


class FakeLangGraphThreadsClient:
    """Fake LangGraph ``client.threads`` surface.

    While one of its client's *runs* is active, the thread is busy and
    refuses state writes.
    """

    runs: FakeLangGraphRunsClient | None = None

    def __init__(
        self,
        *,
        threads: list[dict[str, Any]] | None = None,
        states: dict[str, dict[str, Any]] | None = None,
        copy_response: object = _DEFAULT_COPY_RESPONSE,
    ) -> None:
        self.threads = threads or []
        self.states = states or {}
        self.copy_response = copy_response
        self.created: list[dict[str, Any]] = []
        self.copied: list[str] = []
        self.metadata_updates: list[tuple[str, dict[str, Any]]] = []
        self.deleted: list[str] = []
        self.gets: list[str] = []
        self.state_gets: list[str] = []
        # Checkpoints ``get_history`` returns for a run id: its last one, and
        # its input one.
        self.run_states: dict[tuple[str, str], dict[str, Any]] = {}
        self.input_states: dict[tuple[str, str], dict[str, Any]] = {}
        self.searches: list[dict[str, Any]] = []
        self.state_updates: list[tuple[str, GraphStateValues, str | None]] = []

    async def create(
        self,
        *,
        metadata: dict[str, Any] | None = None,
        thread_id: str | None = None,
        if_exists: str | None = None,
        graph_id: str | None = None,
    ) -> dict[str, Any]:
        if thread_id is not None and if_exists == "do_nothing":
            for thread in self.threads:
                if thread.get("thread_id") == thread_id:
                    return thread
        created = {
            "thread_id": thread_id or "server-thread",
            "metadata": {
                **(metadata or {}),
                **({"graph_id": graph_id} if graph_id else {}),
            },
        }
        self.created.append(created)
        self.threads.append(created)
        return created

    async def search(
        self,
        *,
        metadata: dict[str, Any] | None = None,
        limit: int = 10,
        offset: int = 0,
        sort_by: str | None = None,
        sort_order: str | None = None,
    ) -> list[dict[str, Any]]:
        self.searches.append(
            {
                "metadata": metadata,
                "limit": limit,
                "offset": offset,
                "sort_by": sort_by,
                "sort_order": sort_order,
            }
        )
        rows = self.threads
        if metadata:
            rows = [
                thread
                for thread in rows
                if all(
                    (thread.get("metadata") or {}).get(key) == value
                    for key, value in metadata.items()
                )
            ]
        return rows[offset : offset + limit]

    def _busy(self) -> bool:
        return self.runs is not None and bool(self.runs.active())

    def _row(self, thread_id: str) -> dict[str, Any]:
        self.gets.append(thread_id)
        for thread in self.threads:
            if thread.get("thread_id") == thread_id:
                return thread
        raise not_found()

    async def get(self, thread_id: str) -> dict[str, Any]:
        thread = self._row(thread_id)
        return {**thread, "status": "busy"} if self._busy() else thread

    async def copy(self, thread_id: str) -> object:
        source = self._row(thread_id)
        self.copied.append(thread_id)
        if self.copy_response is not _DEFAULT_COPY_RESPONSE:
            return self.copy_response
        copied = {
            "thread_id": f"{thread_id}-copy",
            "metadata": dict(source.get("metadata") or {}),
        }
        self.threads.append(copied)
        return copied

    async def update(
        self,
        thread_id: str,
        *,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        thread = self._row(thread_id)
        existing_metadata = thread.get("metadata")
        merged = {
            **(existing_metadata if isinstance(existing_metadata, dict) else {}),
            **metadata,
        }
        thread["metadata"] = merged
        self.metadata_updates.append((thread_id, metadata))
        return thread

    async def get_state(self, thread_id: str) -> dict[str, Any]:
        self.state_gets.append(thread_id)
        if thread_id in self.states:
            return self.states[thread_id]
        raise not_found()

    async def get_history(
        self,
        thread_id: str,
        *,
        limit: int = 10,
        metadata: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """A run's last checkpoint from ``run_states``, or with ``source: "input"``
        its input one from ``input_states`` (none: an empty list)."""
        checkpoints = (
            self.input_states if metadata.get("source") == "input" else self.run_states
        )
        checkpoint = checkpoints.get((thread_id, metadata["run_id"]))
        return [] if checkpoint is None else [checkpoint]

    async def update_state(
        self,
        thread_id: str,
        values: GraphStateValues,
        *,
        as_node: str | None = None,
    ) -> dict[str, Any]:
        if self._busy():
            raise sdk_error(ConflictError, 409, "Thread is already running a task.")
        self.state_updates.append((thread_id, values, as_node))
        state = self.states.get(thread_id)
        if state is not None:
            # Enough of the server for the repair: messages are appended and
            # an ``__end__`` update ends the step.
            messages = (values or {}).get("messages") or []
            if messages:
                state["values"] = {
                    **(state.get("values") or {}),
                    "messages": [
                        *((state.get("values") or {}).get("messages") or []),
                        *messages,
                    ],
                }
            if as_node == "__end__":
                state["next"] = ()
                state["tasks"] = []
        return {"checkpoint": {"thread_id": thread_id}}

    async def delete(self, thread_id: str) -> None:
        self._row(thread_id)
        self.deleted.append(thread_id)
        self.threads = [
            thread for thread in self.threads if thread.get("thread_id") != thread_id
        ]


class FakeLangGraphClient(LangGraphClient):
    """Fake LangGraph SDK async client."""

    def __init__(
        self,
        threads: FakeLangGraphThreadsClient,
        runs: FakeLangGraphRunsClient | None = None,
    ) -> None:
        self.threads = threads
        self.runs = threads.runs = runs or FakeLangGraphRunsClient()


THREAD_ID = "abc12345"


def fake_server(
    *scripts: Iterable[Any] | Exception,
    state: dict[str, Any] | None = None,
    threads: FakeLangGraphThreadsClient | None = None,
    events: Any = None,
) -> tuple[LangGraphServerGateway, FakeLangGraphClient]:
    """A gateway to a server whose runs stream *scripts*; ``THREAD_ID`` is in *state*."""
    if threads is None:
        threads = FakeLangGraphThreadsClient(
            states={THREAD_ID: {"values": {}, **(state or {})}}
        )
    client = FakeLangGraphClient(threads, FakeLangGraphRunsClient(*scripts))
    store = LangGraphServerThreadStore(client=client)
    return LangGraphServerGateway(store, events=events), client


async def server_turn(
    gateway: LangGraphServerGateway,
    message: Any = "hi",
    *,
    shown: list[dict[str, Any]] | None = None,
    **request: Any,
) -> list[dict[str, Any]]:
    """The events of a turn on ``THREAD_ID``; *shown* gets them also when it fails."""
    events = [] if shown is None else shown
    run = RunRequest(message=message, thread_id=THREAD_ID, **request)
    async with asyncio.timeout(30):
        async for event in gateway.stream_events(run):
            events.append(event)
    return events


def deepseek_tool_call_response(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """DeepSeek chat-completion body whose only content is one call to ``name``."""
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "deepseek-v4-pro",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


# -- a closed approval or question ----------------------------------------------


def close_result(text: str) -> tuple[str, str, bool]:
    """What a closed call's result says: what happened, why, and the retry ban.

    ``asked``: the user was asked and the call did not run. ``not executed``:
    nobody was asked. ``did not finish``: the call had started. The reason is
    a ``ParkedCloseReason``. Read off the sentences in ``backends``, so a test
    states the facts without repeating the wording.
    """
    from EvoScientist import backends

    banned = backends._NO_RETRY in text
    for reason, template in backends._ASKED_RESULT.items():
        # A name has no backtick and an id no blank, so one reason's sentence
        # cannot swallow the extra clause of another.
        pattern = re.escape(template)
        pattern = pattern.replace(re.escape("{name}"), "[^`]+")
        pattern = pattern.replace(re.escape("{call_id}"), r"\S+")
        if re.fullmatch(pattern, text):
            return "asked", reason, banned
    if "did not finish" in text:
        what = "did not finish"
    elif "was not executed" in text:
        what = "not executed"
    else:
        return "", "", banned
    clauses = backends._TURN_ENDED
    reason = next((r for r, clause in clauses.items() if clause in text), "")
    return what, reason, banned


# -- an approval in the Rich loop ------------------------------------------------


def interrupt_event(n: int) -> dict:
    """The stream event for the *n*-th parked approval of a turn."""
    return {
        "type": "interrupt",
        "interrupt_id": f"i{n}",
        "action_requests": [{"name": "execute", "args": {"command": f"echo step-{n}"}}],
    }


def attended_config(monkeypatch) -> None:
    """A session in which no config rule answers an approval."""
    monkeypatch.setattr(
        "EvoScientist.EvoScientist._ensure_config",
        lambda: SimpleNamespace(
            auto_approve=False, dangerous_mode=False, shell_allow_list=""
        ),
    )


def no_config_rule(monkeypatch) -> None:
    """The config policy leaves every approval to a human."""
    import EvoScientist.channels.interaction as interaction_mod

    monkeypatch.setattr(
        interaction_mod,
        "config_policy_snapshot",
        lambda reqs, _settings=None: (None, {}),
    )


def _mock_config():
    cfg = MagicMock()
    cfg.enable_ask_user = False
    cfg.auto_mode = False
    cfg.auto_approve = False
    cfg.model_fallbacks = None
    cfg.auxiliary_model = ""
    cfg.auxiliary_provider = ""
    cfg.code_interpreter_timeout = 60
    cfg.code_interpreter_max_result_chars = 6000
    return cfg


def build_default_middleware(workspace, *, for_async_subagent: bool):
    from EvoScientist.EvoScientist import _get_default_middleware

    with (
        patch(
            "EvoScientist.EvoScientist._ensure_chat_model",
            return_value=MagicMock(profile={"max_input_tokens": 200_000}),
        ),
        patch("EvoScientist.EvoScientist._ensure_config", return_value=_mock_config()),
    ):
        return _get_default_middleware(
            workspace=workspace, for_async_subagent=for_async_subagent
        )


def status_snapshot():
    """A status bar snapshot with a model and a little context in use."""
    from EvoScientist.cli.status_bar import SessionStatusSnapshot

    return SessionStatusSnapshot(
        model_full="claude-sonnet-4-6",
        model_short="sonnet-4-6",
        context_tokens=1000,
        context_window=200000,
        context_percent=1,
    )
