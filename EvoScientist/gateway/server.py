"""LangGraph server-backed gateway implementation."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Callable, Collection, Mapping
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from ..backends import ParkedCloseReason
    from ..middleware.events import SessionEvents

from langchain_core.messages import BaseMessage, convert_to_messages, messages_from_dict
from langgraph.types import Command, Interrupt
from langgraph_sdk.client import LangGraphClient
from langgraph_sdk.errors import ConflictError, NotFoundError
from langgraph_sdk.schema import RunCreateMetadata, Thread, ThreadState

from ..langgraph_dev.assistants import launch_assistant_id
from ..langgraph_dev.manager import RUNTIME
from ..message_meta import is_pinned_skill, is_rubric_feedback
from ..middleware.events import MIDDLEWARE_EVENT_TAG, FallbackNotice
from ..sessions import _apply_summarization_event
from ..stream.emitter import StreamEventEmitter
from ..stream.events import (
    _STREAM_MODES,
    _as_message,
    _GatewayCheckpointOps,
    _recover_interrupted_graph_state,
    _snapshot_has_pending_interrupt,
    _snapshot_interrupt_ids,
    _StreamEventProcessor,
    build_agent_stream_input,
)
from ..stream.payloads import _as_raw_map
from ..stream.replay import history_events
from .background_runs import _acancel_thread_runs
from .types import (
    DEFAULT_GRAPH_ID,
    GraphEvent,
    GraphStateValues,
    GraphTarget,
    RunRequest,
    ThreadBusyError,
    ThreadResolution,
    ThreadStore,
    resolve_per_run_config,
)

logger = logging.getLogger(__name__)

_THREAD_SEARCH_LIMIT = 1000
_RUN_REQUEST_ID_METADATA_KEY = "_evoscientist_gateway_request_id"
_RUN_LOOKUP_PAGE_SIZE = 100
_ACTIVE_RUN_STATUSES = ("pending", "running")
# How often ``wait_until_idle`` reads the thread's status.
_IDLE_POLL_SECONDS = 0.5
# How long a new message waits for a busy thread before it is refused: long
# enough for a stop that is still landing (``cancel_many`` does not wait).
_MESSAGE_WAIT_SECONDS = 5.0
_BUSY_THREAD_NOTICE = "Waiting for the task still running on this thread."
# How long ``cancel`` waits for the runs to stop. Its close runs after this
# deadline, and both must fit in the 5 s the Rich CLI gives a stopped turn to
# settle (``STREAM_CANCEL_SETTLE_TIMEOUT``): the rest is the close's margin.
_CANCEL_SECONDS = 3.0
# How long a turn that has shown a prompt waits for the next one. Prompts of
# one step come together; what else the run does goes on without the turn.
_PROMPT_SETTLE_SECONDS = 0.5
# What a local run streams; the server has another name for ``messages``.
_SERVER_STREAM_MODES = [
    {"messages": "messages-tuple"}.get(mode, mode) for mode in _STREAM_MODES
]
# langgraph-api's text for an exception it does not pass on to clients.
_SERVER_HIDDEN_ERROR = "An internal error occurred"


def _run_has_request_id(run: Mapping[str, Any], request_id: str) -> bool:
    metadata = run.get("metadata")
    return (
        isinstance(metadata, Mapping)
        and metadata.get(_RUN_REQUEST_ID_METADATA_KEY) == request_id
    )


def _thread_metadata(thread: Thread) -> dict[str, Any]:
    metadata = thread.get("metadata")
    return dict(metadata) if isinstance(metadata, dict) else {}


def _build_thread_metadata(
    *,
    graph_id: str,
    workspace_dir: str | None,
    run_dir: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    merged = dict(metadata or {})
    merged["graph_id"] = graph_id
    if graph_id == DEFAULT_GRAPH_ID:
        merged["agent_name"] = DEFAULT_GRAPH_ID
    else:
        merged["agent_name"] = None
    if workspace_dir is not None:
        merged["workspace_dir"] = workspace_dir
    if run_dir is not None:
        merged["run_dir"] = run_dir
    merged.setdefault("updated_at", datetime.now(UTC).isoformat())
    return merged


def _thread_preview(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if (
            getattr(message, "type", None) != "human"
            or is_pinned_skill(message)
            or is_rubric_feedback(message)
        ):
            continue
        content = message.content
        if isinstance(content, str):
            return content.strip().replace("\n", " ")[:120]
        if isinstance(content, list):
            text_parts = [
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            if text := " ".join(part for part in text_parts if part).strip():
                return text.replace("\n", " ")[:120]
    return ""


def _is_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True


def _as_tuple(value: object) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    return (value,)


# The thread metadata fields that name its folders.
_FOLDER_KEYS = ("workspace_dir", "run_dir")


def _binding_stamp(state: Mapping[str, Any]) -> dict[str, Any] | None:
    """The folders a thread's newest checkpoint is stamped with, or ``None``.

    The server stamps the folders a thread is bound to on every checkpoint it
    writes and refuses runs for others, so these are the folders the thread
    works in.
    """
    metadata = state.get("metadata")
    if not isinstance(metadata, Mapping) or not metadata.get("workspace_dir"):
        return None
    return {key: metadata.get(key) for key in _FOLDER_KEYS}


def _busy_thread_message(thread_id: str) -> str:
    return (
        f"An earlier task is still running on thread {thread_id}. The message "
        "was not sent: send it again once that task finishes."
    )


def _state_values(state: Mapping[str, Any]) -> GraphStateValues:
    """The ``values`` of an SDK ``threads.get_state`` result."""
    values = state.get("values")
    if not isinstance(values, dict):
        return {}
    return {str(key): value for key, value in values.items()}


def _thread_state_as_snapshot(state: Mapping[str, Any]) -> SimpleNamespace:
    """Normalize SDK ``threads.get_state`` to the recovery snapshot surface.

    ``_recover_interrupted_graph_state`` inspects ``next``, ``tasks`` (with
    ``name`` / ``interrupts``), ``interrupts``, and ``values`` via attributes,
    matching ``langgraph.types.StateSnapshot``. The SDK returns a dict.
    """
    tasks: list[Any] = []
    for task in state.get("tasks") or ():
        if isinstance(task, Mapping):
            tasks.append(
                SimpleNamespace(
                    name=task.get("name") or "",
                    interrupts=_as_tuple(task.get("interrupts")),
                )
            )
        else:
            tasks.append(task)
    values = state.get("values")
    if not isinstance(values, dict):
        values = {}
    return SimpleNamespace(
        next=_as_tuple(state.get("next")),
        tasks=tuple(tasks),
        interrupts=_as_tuple(state.get("interrupts")),
        values=values,
    )


class _RunFailedError(RuntimeError):
    """The run ended with an error on the server."""


class _Pause(NamedTuple):
    """Where this gateway's last turn on a thread stopped."""

    run_id: str | None
    # The main agent's calls still running then. They end after the turn
    # stopped reading, and the run that resumes the pause brings their results.
    running_calls: set[str]


def _resume_target(
    thread_id: str, response: object, pending: Collection[str]
) -> dict[str, object]:
    """*response* by the ids of the interrupts it answers.

    A payload of two or more keys that are all interrupt ids answers each of
    them (``build_combined_resume`` builds it once the run has stopped); a
    map that mixes ids with other keys is refused rather than sent whole as
    one interrupt's answer.

    A single-key payload keyed by a pending id answers that interrupt
    (``build_hitl_resume`` keys approvals that way), and so does one whose
    value is a mapping under any other id, which the caller checks: unwrapping
    it onto the pending interrupt would pass the wrapper as the answer. Any
    other payload answers the only pending interrupt: ask_user's ``{"status":
    "cancelled"}`` (a string value) and ``{"answers": [...], "status":
    "answered"}`` (two keys) are not keyed.
    """
    from ..backends import is_interrupt_id

    if isinstance(response, Mapping) and len(response) > 1:
        ids = [key for key in response if is_interrupt_id(key)]
        if len(ids) == len(response):
            return dict(response)
        if ids:
            raise RuntimeError(
                f"Thread {thread_id}: a resume keyed by interrupt ids has "
                f"other keys too ({sorted(set(response) - set(ids))!r})"
            )
    if isinstance(response, Mapping) and len(response) == 1:
        (key,) = response
        if str(key) in pending or isinstance(response[key], Mapping):
            return {str(key): response[key]}
    if not pending:
        raise RuntimeError(
            f"Thread {thread_id} has no pending interrupt; nothing to resume"
        )
    if len(pending) > 1:
        raise RuntimeError(
            f"Thread {thread_id} has {len(pending)} pending interrupts; "
            "resume requires an id-keyed payload matching one of them"
        )
    (interrupt_id,) = pending
    return {interrupt_id: response}


def _is_interrupt_event(event: Mapping[str, object]) -> bool:
    return event.get("type") in {"interrupt", "ask_user"}


def _run_failure_message(error: object) -> str:
    """The turn's error for the data of a run's ``error`` event."""
    message = (_as_raw_map(error) or {}).get("message")
    if not message or message == _SERVER_HIDDEN_ERROR:
        return f"Run failed on the server; the cause is in {RUNTIME.log_file}"
    return f"Run failed: {message}"


def _stream_part(event: str, data: Any) -> dict[str, Any]:
    """A server's event as the part that a local run streams.

    JSON holds a message and an interrupt as plain fields.
    """
    kind, *namespace = event.split("|")
    if kind == "messages":
        message, metadata = data
        data = (_as_message(message), metadata)
    elif kind == "updates" and "__interrupt__" in data:
        interrupts = [
            Interrupt(value=interrupt["value"], id=interrupt["id"])
            for interrupt in data["__interrupt__"]
        ]
        data = {**data, "__interrupt__": interrupts}
    return {"type": kind, "ns": tuple(namespace), "data": data}


async def async_run_events(
    client: LangGraphClient, thread_id: str, run_id: str
) -> list[GraphEvent]:
    """A revision uses the same thread. Neither earlier nor later writes belong to it."""
    start = await client.threads.get_history(
        thread_id, limit=1, metadata={"run_id": run_id, "source": "input"}
    )
    if not start:
        logger.warning(
            "No input checkpoint for async run %s on thread %s", run_id, thread_id
        )
        return []
    end = await client.threads.get_history(
        thread_id, limit=1, metadata={"run_id": run_id}
    )
    if not end or end[0].get("next"):
        logger.info("Async run %s on thread %s did not finish", run_id, thread_id)
        return []
    earlier = {message["id"] for message in _state_values(start[0]).get("messages", ())}
    messages = _state_values(end[0]).get("messages", ())
    return history_events([m for m in messages if m["id"] not in earlier])


def _messages_from_state(state: ThreadState) -> list[BaseMessage]:
    values = state.get("values")
    if not isinstance(values, dict):
        return []
    raw_messages = values.get("messages")
    if not isinstance(raw_messages, list):
        return []
    event = values.get("_summarization_event")
    summarization_event = dict(event) if isinstance(event, Mapping) else None
    effective_messages = _apply_summarization_event(
        raw_messages,
        summarization_event,
    )
    try:
        return list(convert_to_messages(effective_messages))
    except ValueError:
        return messages_from_dict(
            [message for message in effective_messages if isinstance(message, dict)]
        )


@dataclass(frozen=True, slots=True)
class LangGraphServerThreadStore(ThreadStore):
    """Thread store backed by the LangGraph server Threads API."""

    client: LangGraphClient
    graph_id: str = DEFAULT_GRAPH_ID

    def generate_thread_id(self) -> str:
        return str(uuid.uuid4())

    def _target_graph_id(self, graph_id: str | None = None) -> str:
        return graph_id or self.graph_id

    async def create_thread(
        self,
        graph_id: str | None = None,
        *,
        metadata: Mapping[str, Any] | None = None,
        workspace_dir: str | None = None,
        run_dir: str | None = None,
    ) -> str:
        target_graph_id = self._target_graph_id(graph_id)
        thread = await self.client.threads.create(
            graph_id=target_graph_id,
            metadata=_build_thread_metadata(
                graph_id=target_graph_id,
                workspace_dir=workspace_dir,
                run_dir=run_dir,
                metadata=metadata,
            ),
        )
        return thread["thread_id"]

    async def ensure_thread_exists(
        self,
        thread_id: str,
        graph_id: str | None = None,
        *,
        metadata: Mapping[str, Any] | None = None,
        workspace_dir: str | None = None,
        run_dir: str | None = None,
    ) -> None:
        target_graph_id = self._target_graph_id(graph_id)
        await self.client.threads.create(
            thread_id=thread_id,
            graph_id=target_graph_id,
            metadata=_build_thread_metadata(
                graph_id=target_graph_id,
                workspace_dir=workspace_dir,
                run_dir=run_dir,
                metadata=metadata,
            ),
            if_exists="do_nothing",
        )

    async def list_threads(
        self,
        *,
        limit: int = 20,
        include_message_count: bool = False,
        include_preview: bool = False,
        graph_id: str | None = None,
    ) -> list[dict[str, Any]]:
        target_graph_id = self._target_graph_id(graph_id)

        threads = await self._search_threads(
            target_graph_id=target_graph_id,
            limit=limit,
        )
        rows: list[dict[str, Any]] = []
        for thread in threads:
            thread_id = thread["thread_id"]
            metadata = _thread_metadata(thread)
            row: dict[str, Any] = {
                "thread_id": thread_id,
                "created_at": thread.get("created_at"),
                "updated_at": thread.get("updated_at"),
                "workspace_dir": metadata.get("workspace_dir"),
                "run_dir": metadata.get("run_dir"),
                "model": metadata.get("model"),
                "metadata": metadata,
            }
            if include_message_count or include_preview:
                messages = await self.get_thread_messages(thread_id)
                if include_message_count:
                    row["message_count"] = len(messages)
                if include_preview:
                    row["preview"] = _thread_preview(messages)
            rows.append(row)
        return rows

    async def resolve_thread_id_prefix(
        self,
        thread_id_or_prefix: str,
        graph_id: str | None = None,
    ) -> tuple[str | None, list[str]]:
        target_graph_id = self._target_graph_id(graph_id)
        if _is_uuid(thread_id_or_prefix):
            try:
                thread = await self.client.threads.get(thread_id_or_prefix)
                if _thread_metadata(thread).get("graph_id") == target_graph_id:
                    return thread["thread_id"], []
            except NotFoundError:
                pass

        threads = await self._search_threads(target_graph_id=target_graph_id)
        matches = sorted(
            thread["thread_id"]
            for thread in threads
            if thread["thread_id"].startswith(thread_id_or_prefix)
        )
        if len(matches) == 1:
            return matches[0], []
        return None, matches

    async def _search_threads(
        self,
        *,
        target_graph_id: str,
        limit: int | None = None,
    ) -> list[Thread]:
        if limit is not None and limit > 0:
            return await self._search_thread_page(
                target_graph_id=target_graph_id,
                limit=limit,
            )
        return await self._search_all_threads(target_graph_id=target_graph_id)

    async def _search_thread_page(
        self,
        *,
        target_graph_id: str,
        limit: int,
        offset: int = 0,
    ) -> list[Thread]:
        return await self.client.threads.search(
            metadata={"graph_id": target_graph_id},
            limit=limit,
            offset=offset,
            sort_by="updated_at",
            sort_order="desc",
        )

    async def _search_all_threads(self, *, target_graph_id: str) -> list[Thread]:
        threads: list[Thread] = []
        offset = 0
        while True:
            page = await self._search_thread_page(
                target_graph_id=target_graph_id,
                limit=_THREAD_SEARCH_LIMIT,
                offset=offset,
            )
            threads.extend(page)
            if len(page) < _THREAD_SEARCH_LIMIT:
                break
            offset += _THREAD_SEARCH_LIMIT
        return threads

    async def get_thread_metadata(self, thread_id: str) -> dict[str, Any] | None:
        try:
            thread = await self.client.threads.get(thread_id)
        except NotFoundError:
            return None
        return _thread_metadata(thread)

    async def get_thread_messages(self, thread_id: str) -> list[BaseMessage]:
        try:
            state = await self.client.threads.get_state(thread_id)
        except NotFoundError:
            return []
        return _messages_from_state(state)

    async def thread_exists(self, thread_id: str) -> bool:
        try:
            await self.client.threads.get(thread_id)
        except NotFoundError:
            return False
        return True

    async def delete_thread(self, thread_id: str) -> bool:
        # Interrupt live runs first: the server's cascade delete clears
        # queued runs from the registry but does not stop a run that is
        # already executing (issue #358).
        try:
            await _acancel_thread_runs(
                self.client, thread_id, name="thread delete", strict=True
            )
        except NotFoundError:
            # The listed runs have ended, or the thread is already gone.
            pass
        try:
            await self.client.threads.delete(thread_id)
        except NotFoundError:
            return False
        return True

    async def clone_thread(
        self,
        source_thread_id: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        copy_response: object = await self.client.threads.copy(source_thread_id)
        if not isinstance(copy_response, Mapping):
            raise RuntimeError(
                "LangGraph thread copy did not return a cloned thread id"
            )
        cloned_thread_id = copy_response.get("thread_id")
        if not isinstance(cloned_thread_id, str) or not cloned_thread_id:
            raise RuntimeError(
                "LangGraph thread copy did not return a cloned thread id"
            )
        if metadata:
            await self.client.threads.update(
                cloned_thread_id,
                metadata=metadata,
            )
        return cloned_thread_id


def _target_folders(target: GraphTarget | None) -> dict[str, Any]:
    """The folders a run on *target* is for, as its ``configurable`` names them."""
    if target is None:
        return {}
    return {"workspace_dir": target.workspace_dir, "run_dir": target.run_dir}


@dataclass(slots=True)
class LangGraphServerGateway:
    """Gateway backed by a running LangGraph server."""

    thread_store: LangGraphServerThreadStore
    graph_id: str = DEFAULT_GRAPH_ID
    events: SessionEvents | None = None
    """Frontend event sink — delivery point for middleware custom events.

    Consumers read ``gateway.events`` via the ``GraphGateway`` protocol
    (``tui_interactive.py``, ``commands/implementation/model.py``). On the
    server backend this sink additionally receives middleware events
    (fallback narration) mirrored by the server process onto the run's
    ``custom`` stream channel
    (``StreamBroadcastSink``): each tagged payload consumed from the stream
    is dispatched onto this sink during ``stream_events`` iteration.
    ``None`` (headless single-shot runs) drops those events.
    """
    _pauses: dict[str, _Pause] = field(default_factory=dict, init=False, repr=False)

    def _target_graph_id(self, target: GraphTarget | None = None) -> str:
        return target.graph_id if target is not None else self.graph_id

    def _target_assistant_id(self, target: GraphTarget | None = None) -> str:
        """The assistant a turn on *target* runs on: its graph's assistant for
        the target's workspace, which names the project; the graph itself for
        a target without a workspace."""
        return launch_assistant_id(
            self._target_graph_id(target),
            target.workspace_dir if target is not None else None,
        )

    async def create_thread(
        self,
        target: GraphTarget | None = None,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        return await self.thread_store.create_thread(
            graph_id=self._target_graph_id(target),
            metadata=metadata,
            workspace_dir=target.workspace_dir if target is not None else None,
            run_dir=target.run_dir if target is not None else None,
        )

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
            graph_id=self._target_graph_id(target),
        )

    async def resolve_thread(
        self,
        thread_id_or_prefix: str,
        target: GraphTarget | None = None,
    ) -> ThreadResolution:
        resolved, matches = await self.thread_store.resolve_thread_id_prefix(
            thread_id_or_prefix,
            graph_id=self._target_graph_id(target),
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
    ) -> list[BaseMessage]:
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
        metadata = await self.thread_store.get_thread_metadata(thread_id)
        if metadata is None or metadata.get("graph_id") != self._target_graph_id(
            target
        ):
            return False
        return await self.thread_store.delete_thread(thread_id)

    async def clone_thread(
        self,
        source_thread_id: str,
        *,
        metadata: dict[str, Any] | None = None,
        target: GraphTarget | None = None,
    ) -> str:
        return await self.thread_store.clone_thread(
            source_thread_id,
            metadata=metadata,
        )

    def _resolve_run_config(
        self,
        thread_id: str,
        configurable_extra: Mapping[str, Any] | None,
        *,
        target: GraphTarget | None = None,
        rubric_run: bool = False,
    ) -> dict[str, Any]:
        """Assemble this run's config, reading the live session config here.

        The target's folders go in last and replace any a caller put in
        ``configurable_extra``. The server reads the run's project from its
        assistant (or its thread's binding) and the run folder from
        ``run_dir``, and refuses a run folder that is not one of that
        project's.

        ``_ensure_config`` returns the cached, in-place-mutated session
        config — NOT a fresh disk read — so mid-session ``/model`` edits that
        have not been ``--save``d still reach the server per run. The
        ``configurable.model`` / ``model_provider`` overrides are picked up
        server-side by ``ConfigurableModelMiddleware``; ``recursion_limit``
        overrides the server's construction-time ``.with_config`` binding.
        """
        from ..backends import (
            GATEWAY_STREAM_KEY,
            HITL_APPROVE_ALL_KEY,
            hitl_suppressed_for_run,
            model_retry_for_run,
        )
        from ..EvoScientist import _ensure_config

        cfg = _ensure_config()
        overrides: dict[str, Any] = {}
        model = getattr(cfg, "model", None)
        provider = getattr(cfg, "provider", None)
        if model:
            overrides["model"] = model
        if provider:
            overrides["model_provider"] = provider
        limit = getattr(cfg, "recursion_limit", None)
        recursion_limit = (
            limit
            if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0
            else None
        )
        folders = _target_folders(target)
        # The session grant never reaches the server: sent along with an
        # answer that declines, it would run the declined calls.
        extra = {
            key: value
            for key, value in (configurable_extra or {}).items()
            if key not in folders and key != HITL_APPROVE_ALL_KEY
        }
        config = resolve_per_run_config(
            thread_id,
            extra,
            per_run_overrides=overrides,
            recursion_limit=recursion_limit,
            hitl_suppressed=hitl_suppressed_for_run(cfg),
            rubric_run=rubric_run,
            model_retry=model_retry_for_run(cfg),
        )
        for key, value in folders.items():
            if value:
                config["configurable"][key] = value
        config["configurable"][GATEWAY_STREAM_KEY] = True
        return config

    async def _ensure_thread(self, request: RunRequest) -> None:
        await self.thread_store.ensure_thread_exists(
            request.thread_id,
            graph_id=self._target_graph_id(request.target),
            metadata=request.metadata,
            workspace_dir=(
                request.target.workspace_dir if request.target is not None else None
            ),
            run_dir=request.target.run_dir if request.target is not None else None,
        )

    async def _refresh_thread_metadata(
        self, request: RunRequest, binding: Mapping[str, Any] | None
    ) -> None:
        """Write this turn's model and time, which the thread lists show.

        ``ensure_thread_exists`` changes nothing on an existing thread. The
        folders written are the thread's binding, never the request's: the
        server refuses a run for other folders, and that run must not relabel
        the thread. An unbound thread keeps the folders it was created with
        until a run binds it. A failure only leaves the lists stale.
        """
        metadata = _build_thread_metadata(
            graph_id=self._target_graph_id(request.target),
            workspace_dir=None,
            metadata={
                key: value
                for key, value in (request.metadata or {}).items()
                if key not in _FOLDER_KEYS
            },
        )
        metadata.update(binding or {})
        try:
            await self.thread_store.client.threads.update(
                request.thread_id, metadata=metadata
            )
        except Exception:
            logger.warning(
                "Thread metadata refresh failed for %s; continuing the run",
                request.thread_id,
                exc_info=True,
            )

    async def _state_for_message(self, request: RunRequest) -> Mapping[str, Any]:
        """The thread's state, once the thread can take a new message.

        A message never queues behind a run: a prompt that run still shows
        would be dropped unanswered. An open prompt is closed as unanswered
        first, which keeps the results of the calls beside it.
        """
        from ..backends import close_parked_checkpoint

        thread_id = request.thread_id
        if await self._thread_is_busy(thread_id):
            # Give a stop that is still landing a moment.
            logger.info("Thread %s is busy; waiting before the new message", thread_id)
            self._notify(_BUSY_THREAD_NOTICE)
            if not await self.wait_until_idle(
                request.target, thread_id, timeout=_MESSAGE_WAIT_SECONDS
            ):
                raise ThreadBusyError(_busy_thread_message(thread_id))
        try:
            state = await self.thread_store.client.threads.get_state(thread_id)
        except Exception:
            logger.warning(
                "Could not read thread %s before a new message",
                thread_id,
                exc_info=True,
            )
            return {}
        if _snapshot_has_pending_interrupt(_thread_state_as_snapshot(state)):
            try:
                await close_parked_checkpoint(
                    self, request.target, thread_id, reason="unanswered"
                )
            except ThreadBusyError:
                raise ThreadBusyError(_busy_thread_message(thread_id)) from None
            except Exception:
                logger.warning(
                    "Could not close the pause on thread %s before a new message",
                    thread_id,
                    exc_info=True,
                )
        return state

    async def _state_for_answer(
        self, request: RunRequest
    ) -> tuple[Mapping[str, Any], dict[str, object]]:
        """The thread's state, and the answers by the ids of their prompts."""
        thread_id = request.thread_id
        if request.message.resume is None:
            raise RuntimeError(
                "LangGraph server gateway only supports Command(resume=...) messages."
            )
        active = {
            run["run_id"] for run in await self._list_active_runs(thread_id) or ()
        }
        state = await self.thread_store.client.threads.get_state(thread_id)
        pending = _snapshot_interrupt_ids(_thread_state_as_snapshot(state))
        answers = _resume_target(thread_id, request.message.resume, pending)
        # Thread state lists a sub-agent's prompt only once the tasks beside it
        # have finished, so an answer may wait for the run that asked. Behind
        # any other run it is late: once that run is stopped, it would start
        # its tools again.
        pause = self._pauses.get(thread_id)
        asked = {pause.run_id} if pause else set()
        if active - asked or not (active or answers.keys() <= pending):
            raise RuntimeError(
                f"The approval or question on thread {thread_id} is no longer "
                "open, or another task is running there. The answer was not sent."
            )
        return state, answers

    async def _run_parts(
        self,
        request: RunRequest,
        run_input: Mapping[str, Any],
        *,
        metadata: Mapping[str, Any],
        on_run_created: Callable[[RunCreateMetadata], None],
    ) -> AsyncIterator[dict[str, Any]]:
        """Start the turn's run and yield its parts, as a local run does."""
        stream = self.thread_store.client.runs.stream(
            request.thread_id,
            self._target_assistant_id(request.target),
            **run_input,
            config=self._resolve_run_config(
                request.thread_id,
                request.configurable_extra,
                target=request.target,
                rubric_run=request.rubric is not None,
            ),
            metadata=metadata,
            stream_mode=_SERVER_STREAM_MODES,
            stream_subgraphs=True,
            # The run outlives a dropped connection; the SDK opens another
            # and reads on from where it was, or from the start (``-1``).
            stream_resumable=True,
            on_disconnect="continue",
            headers={"Last-Event-ID": "-1"},
            # An answer waits for what the paused run still does.
            multitask_strategy="enqueue" if "command" in run_input else "reject",
            on_run_created=on_run_created,
        )
        seen: set[str | None] = set()
        try:
            async with aclosing(stream):
                async for event, data, event_id in stream:
                    if event == "error":
                        if data["error"] == "UserInterrupt":
                            return  # Another client stopped the run.
                        raise _RunFailedError(_run_failure_message(data))
                    if event_id in seen:
                        continue  # Sent again after a dropped connection.
                    seen.add(event_id)
                    if event.partition("|")[0] in _STREAM_MODES:
                        part = _stream_part(event, data)
                        yield part
                        match part:
                            # A server started before an update sends no ``tools``
                            # events, but each step's input: a tool step's call.
                            case {
                                "type": "tasks",
                                "data": {"name": "tools", "input": [call]},
                            }:
                                started = {
                                    "event": "tool-started",
                                    "tool_call_id": call["id"],
                                    "tool_name": call["name"],
                                    "input": call["args"],
                                }
                                yield {**part, "type": "tools", "data": started}
        except ConflictError:
            raise ThreadBusyError(_busy_thread_message(request.thread_id)) from None

    async def _thread_is_busy(self, thread_id: str) -> bool:
        """Whether a run is in flight on the thread; ``False`` when unknown."""
        try:
            thread = await self.thread_store.client.threads.get(thread_id)
        except Exception:
            logger.warning(
                "Could not read the status of thread %s", thread_id, exc_info=True
            )
            return False
        return thread.get("status") == "busy"

    async def wait_until_idle(
        self,
        target: GraphTarget,
        thread_id: str,
        *,
        timeout: float,
    ) -> bool:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while await self._thread_is_busy(thread_id):
            if loop.time() >= deadline:
                return False
            await asyncio.sleep(_IDLE_POLL_SECONDS)
        return True

    async def cancel(self, target: GraphTarget, thread_id: str) -> bool:
        from ..backends import close_parked_checkpoint

        try:
            async with asyncio.timeout(_CANCEL_SECONDS):
                try:
                    await _acancel_thread_runs(
                        self.thread_store.client, thread_id, name="stop", strict=True
                    )
                except NotFoundError:
                    # The listed runs have ended, or the thread is gone.
                    pass
                # A failed status read is not evidence that the run stopped.
                threads = self.thread_store.client.threads
                while (await threads.get(thread_id))["status"] == "busy":
                    await asyncio.sleep(_IDLE_POLL_SECONDS)
        except NotFoundError:
            return True  # The thread is gone.
        except TimeoutError:
            logger.warning(
                "Stopping thread %s took more than %g s; its runs may still be "
                "going, and its pause, if any, is closed by the next message "
                "once the thread is idle",
                thread_id,
                _CANCEL_SECONDS,
            )
            return False
        # Outside the deadline: on an idle thread the close is a few state
        # writes, and a close cut part way leaves calls with no result. It
        # also closes calls a run cut mid-step left; a clean thread gets no
        # writes.
        await close_parked_checkpoint(
            self, target, thread_id, reason="stopped", wait_seconds=0
        )
        return True

    async def queue_close(
        self,
        target: GraphTarget,
        thread_id: str,
        *,
        reason: ParkedCloseReason,
        interrupt_ids: Collection[str] | None = None,
    ) -> str | None:
        from ..backends import CLOSE_PAUSE_KEY

        # The folders let the served graph's folder check pass, as a turn's do.
        run = await self.thread_store.client.runs.create(
            thread_id,
            self._target_assistant_id(target),
            input=None,
            config={
                "configurable": {
                    **{k: v for k, v in _target_folders(target).items() if v},
                    CLOSE_PAUSE_KEY: {
                        "reason": reason,
                        "interrupt_ids": (
                            None if interrupt_ids is None else list(interrupt_ids)
                        ),
                    },
                }
            },
            multitask_strategy="enqueue",
        )
        return str(run["run_id"])

    async def join_run(self, target: GraphTarget, thread_id: str, run_id: str) -> str:
        client = self.thread_store.client
        await client.runs.join(thread_id, run_id)
        return str((await client.runs.get(thread_id, run_id))["status"])

    async def _list_active_runs(self, thread_id: str) -> list[Mapping[str, Any]] | None:
        """Return active runs on the thread, or ``None`` when listing fails."""
        runs: list[Mapping[str, Any]] = []
        try:
            for status in _ACTIVE_RUN_STATUSES:
                offset = 0
                while True:
                    page = await self.thread_store.client.runs.list(
                        thread_id,
                        limit=_RUN_LOOKUP_PAGE_SIZE,
                        offset=offset,
                        status=status,
                    )
                    runs.extend(page)
                    if len(page) < _RUN_LOOKUP_PAGE_SIZE:
                        break
                    offset += _RUN_LOOKUP_PAGE_SIZE
        except Exception:
            logger.warning(
                "Could not list active runs on thread %s",
                thread_id,
                exc_info=True,
            )
            return None
        return runs

    async def _find_active_run_for_request(
        self,
        thread_id: str,
        request_id: str,
    ) -> str | None:
        """Recover a run that was accepted before its response was lost."""
        for run in await self._list_active_runs(thread_id) or []:
            if _run_has_request_id(run, request_id):
                run_id = run.get("run_id")
                return str(run_id) if run_id else None
        return None

    async def _cancel_incomplete_run(
        self,
        thread_id: str,
        run_id: str | None,
        request_id: str | None,
    ) -> str | None:
        """Cancel an identified run, recovering a lost response conservatively."""
        resolved_run_id = run_id
        if resolved_run_id is None and request_id is not None:
            resolved_run_id = await self._find_active_run_for_request(
                thread_id, request_id
            )
        if resolved_run_id is None:
            return None
        try:
            await self.thread_store.client.runs.cancel_many(
                thread_id=thread_id,
                run_ids=[resolved_run_id],
            )
        except NotFoundError:
            return None  # The run has already ended.
        except Exception:
            logger.warning(
                "Failed to cancel incomplete run %s on thread %s",
                resolved_run_id,
                thread_id,
                exc_info=True,
            )
            return None
        return resolved_run_id

    async def _wait_for_run_stop(self, thread_id: str, run_id: str) -> None:
        """A finished or missing run confirms a stop, even after a cancel 404."""
        while True:
            try:
                run = await self.thread_store.client.runs.get(thread_id, run_id)
            except NotFoundError:
                return
            if run["status"] not in _ACTIVE_RUN_STATUSES:
                return
            await asyncio.sleep(_IDLE_POLL_SECONDS)

    async def _close_turn_pause(self, request: RunRequest) -> None:
        """Leave a newer prompt or another client's active turn alone."""
        from ..backends import close_parked_checkpoint, is_interrupt_id

        if not isinstance(request.message, Command):
            return
        answer = request.message.resume
        if (
            not isinstance(answer, Mapping)
            or not answer
            or not all(map(is_interrupt_id, answer))
        ):
            return
        try:
            await close_parked_checkpoint(
                self,
                request.target,
                request.thread_id,
                reason="stopped",
                wait_seconds=0,
                interrupt_ids=tuple(answer),
            )
        except ThreadBusyError:
            # A new run started after we confirmed our own stopped.
            return

    async def _stop_stream_run(
        self,
        request: RunRequest,
        run_id: str | None = None,
        request_id: str | None = None,
    ) -> None:
        """Stop only the runs owned by this turn, even before its first event."""
        warn = request.on_stop_unconfirmed
        if warn is None:
            await self._cancel_incomplete_run(request.thread_id, run_id, request_id)
            return
        pause = self._pauses.get(request.thread_id)
        paused_id = (
            pause.run_id if pause and isinstance(request.message, Command) else None
        )
        try:
            async with asyncio.timeout(_CANCEL_SECONDS):
                # Cancel the queued answer before releasing the paused run.
                # A lost response can still be checked by its known run id.
                stopped_id = (
                    await self._cancel_incomplete_run(
                        request.thread_id, run_id, request_id
                    )
                    or run_id
                )
                if paused_id and paused_id != stopped_id:
                    await self._cancel_incomplete_run(
                        request.thread_id, paused_id, None
                    )
                if stopped_id:
                    await self._wait_for_run_stop(request.thread_id, stopped_id)
                if paused_id:
                    await self._wait_for_run_stop(request.thread_id, paused_id)
                # A missing id after submission leaves the answer unaccounted for.
                if not stopped_id and (request_id is not None or not paused_id):
                    raise RuntimeError("Could not identify the stopped run")
                if not paused_id:
                    return
                remaining = await self._list_active_runs(request.thread_id)
                if remaining is None or remaining:
                    return
            # Do not interrupt checkpoint writes at the cancellation deadline.
            await self._close_turn_pause(request)
            return
        except asyncio.CancelledError:
            warn()
            raise
        except Exception:
            # A warning would show in the terminal as a second notice.
            logger.debug(
                "Could not confirm the stop on thread %s",
                request.thread_id,
                exc_info=True,
            )
        warn()

    async def _has_other_active_runs(self, thread_id: str, run_id: str) -> bool:
        """Conservatively protect another request before repairing thread state."""
        runs = await self._list_active_runs(thread_id)
        return runs is None or any(
            str(run.get("run_id") or "") != run_id for run in runs
        )

    async def _repair_stuck_thread_state(
        self, target: GraphTarget | None, thread_id: str
    ) -> None:
        """Close out a thread a failed run left mid-step, preserving HITL pauses.

        Same repair as the in-process path and the server's run entry
        (``_recover_interrupted_graph_state``): finished calls keep their
        results, unfinished ones get the interrupted result. Best-effort: the
        helper logs a failure, and the server repairs the thread when its next
        run starts; so does a thread whose cancelled run has not stopped in
        time. A thread deleted meanwhile needs nothing.
        """
        # A cancelled run holds the thread until it has stopped.
        if not await self.wait_until_idle(target, thread_id, timeout=_CANCEL_SECONDS):
            logger.warning(
                "Thread %s was still busy %g s after its run was cancelled; "
                "the next run repairs it",
                thread_id,
                _CANCEL_SECONDS,
            )
            return
        try:
            snapshot = await self.get_state_snapshot(target, thread_id)
        except NotFoundError:
            return
        except Exception as exc:
            logger.warning("Could not read thread %s to repair it: %s", thread_id, exc)
            return
        await _recover_interrupted_graph_state(
            _GatewayCheckpointOps(self, target, thread_id),
            {"configurable": {"thread_id": thread_id}},
            snapshot=snapshot,
        )

    def stream_events(self, request: RunRequest) -> AsyncIterator[GraphEvent]:
        return self._stream_events(request)

    async def get_state_snapshot(
        self,
        target: GraphTarget,
        thread_id: str,
    ) -> SimpleNamespace:
        state = await self.thread_store.client.threads.get_state(thread_id)
        return _thread_state_as_snapshot(state)

    async def get_state_values(
        self,
        target: GraphTarget,
        thread_id: str,
    ) -> GraphStateValues:
        return await self._get_state_values(thread_id)

    async def update_state_values(
        self,
        target: GraphTarget,
        thread_id: str,
        values: GraphStateValues | None,
        *,
        as_node: str | None = None,
    ) -> None:
        if (
            as_node is None
            and isinstance(values, dict)
            and "_summarization_event" in values
        ):
            as_node = "model"
        await self.thread_store.client.threads.update_state(
            thread_id,
            values,
            as_node=as_node,
        )

    async def _get_state_values(self, thread_id: str) -> GraphStateValues:
        state = await self.thread_store.client.threads.get_state(thread_id)
        return _state_values(state)

    async def get_run_status(
        self,
        target: GraphTarget,
        thread_id: str,
        run_id: str,
    ) -> str:
        run = await self.thread_store.client.runs.get(thread_id, run_id)
        return run["status"]

    def _notify(self, text: str) -> None:
        """One line in the turn for an attended frontend; headless ones
        (``events is None``) have only the log."""
        if self.events is None:
            return
        try:
            self.events.emit_notice(text)
        except Exception:
            logger.debug("turn notice failed", exc_info=True)

    async def get_run_events(self, thread_id: str, run_id: str) -> list[GraphEvent]:
        return await async_run_events(self.thread_store.client, thread_id, run_id)

    async def get_process_status(
        self,
        target: GraphTarget,
        thread_id: str,
        process_id: str,
    ) -> str:
        # Background processes run in the langgraph dev server process; read their
        # status from the custom route on the server's http sub-app (there is no
        # SDK resource for OS processes, unlike runs).
        data = await self.thread_store.client.http.get(
            "/api/bg_process_status", params={"process_id": process_id}
        )
        return data["status"]

    def _deliver_custom_middleware_events(self, part: Mapping[str, Any]) -> None:
        """Hand a tagged middleware payload from the ``custom`` channel to the sink.

        ``StreamBroadcastSink`` writes ``{MIDDLEWARE_EVENT_TAG: {"kind": ...,
        ...}}`` on the server. Payloads without the tag, any other
        custom-channel traffic, are ignored: this is display narration, so a
        payload it cannot show must degrade to silence rather than fail the
        run. Headless runs (``events is None``) drop everything.
        """
        if self.events is None or part["type"] != "custom":
            return
        payload = _as_raw_map(part["data"])
        if payload is not None:
            payload = _as_raw_map(payload.get(MIDDLEWARE_EVENT_TAG))
        notice = FallbackNotice.from_wire(payload) if payload is not None else None
        if notice is None:
            return
        try:
            self.events.emit_fallback_notice(notice.text, notice.style)
        except Exception:
            logger.debug("fallback notice not shown: %r", notice, exc_info=True)

    async def _stream_events(self, request: RunRequest) -> AsyncIterator[GraphEvent]:
        thread_id = request.thread_id
        is_answer = isinstance(request.message, Command)
        pause = self._pauses.get(thread_id) if is_answer else None
        emitter = StreamEventEmitter()
        processor = _StreamEventProcessor(
            emitter,
            # A new message closed the pause, which gave its calls their results.
            running_calls=pause.running_calls if pause else (),
        )
        request_id = uuid.uuid4().hex
        run_id: str | None = None
        run_attempted = False
        run_over = False
        # The turn has shown a prompt: its run is left alone from then on.
        prompted = False
        cleaned_up = False

        def run_created(run: RunCreateMetadata) -> None:
            nonlocal run_id
            run_id = run["run_id"]

        try:
            # First of all: the server reads no state of a thread that only the
            # shared checkpointer knows.
            await self._ensure_thread(request)
            run_input: dict[str, Any]
            if is_answer:
                state, answers = await self._state_for_answer(request)
                run_input = {"command": {"resume": answers}}
            else:
                state = await self._state_for_message(request)
                run_input = {
                    "input": await build_agent_stream_input(
                        request.message,
                        media=request.media,
                        rubric=request.rubric,
                        goal_request=request.goal_request,
                        bg_processes=request.bg_processes,
                        notified_async_runs=request.notified_async_runs,
                    )
                }
            await self._refresh_thread_metadata(request, _binding_stamp(state))
            parts = self._run_parts(
                request,
                run_input,
                metadata={
                    **(request.metadata or {}),
                    _RUN_REQUEST_ID_METADATA_KEY: request_id,
                },
                on_run_created=run_created,
            )
            loop = asyncio.get_running_loop()
            leave_at: float | None = None
            async with aclosing(parts):
                run_attempted = True
                while leave_at is None or loop.time() < leave_at:
                    try:
                        async with asyncio.timeout_at(leave_at):
                            part = await anext(parts, None)
                    except TimeoutError:
                        if leave_at is None:
                            raise
                        break
                    if part is None:
                        run_over = True
                        # A server that restarted has lost the run's events, not
                        # its status.
                        run = await self.thread_store.client.runs.get(thread_id, run_id)
                        if run["status"] in ("error", "timeout"):
                            raise _RunFailedError(_run_failure_message(None))
                        break
                    self._deliver_custom_middleware_events(part)
                    for event in processor.process(part):
                        is_prompt = _is_interrupt_event(event)
                        prompted |= is_prompt
                        yield event
                        if is_prompt:
                            leave_at = loop.time() + _PROMPT_SETTLE_SECONDS
            for event in processor.subagents.finish(detached=not run_over):
                yield event
        except Exception as exc:
            run_over = run_over or isinstance(exc, _RunFailedError)
            if not prompted and not isinstance(exc, ThreadBusyError):
                # Before the first yield: a consumer that stops at the error
                # event closes this generator there.
                stopped_id = (
                    None
                    if run_over
                    else await self._cancel_incomplete_run(
                        thread_id, run_id, request_id if run_attempted else None
                    )
                )
                if run_attempted and not await self._has_other_active_runs(
                    thread_id, stopped_id or run_id or ""
                ):
                    await self._repair_stuck_thread_state(request.target, thread_id)
            cleaned_up = True
            yield emitter.error(str(exc)).data
            for event in processor.subagents.finish(detached=prompted and not run_over):
                yield event
            raise
        finally:
            if prompted:
                self._pauses[thread_id] = _Pause(run_id, processor.running_calls)
            elif run_over:
                self._pauses.pop(thread_id, None)
            elif not cleaned_up and (run_attempted or is_answer):
                await self._stop_stream_run(
                    request, run_id, request_id if run_attempted else None
                )
        yield emitter.done(
            processor.full_response, last_pass_response=processor.last_pass_response
        ).data
