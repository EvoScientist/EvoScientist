"""LangGraph server-backed gateway implementation."""

from __future__ import annotations

import asyncio
import itertools
import logging
import uuid
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Iterator,
    Mapping,
)
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..backends import ParkedCloseReason
    from ..middleware.events import SessionEvents

from langchain_core.messages import BaseMessage, convert_to_messages, messages_from_dict
from langgraph.types import Command
from langgraph_sdk.client import LangGraphClient
from langgraph_sdk.errors import NotFoundError
from langgraph_sdk.schema import Thread, ThreadState

from ..langgraph_dev.assistants import launch_assistant_id
from ..langgraph_dev.manager import RUNTIME
from ..message_meta import is_pinned_skill, is_rubric_feedback
from ..middleware.events import MIDDLEWARE_EVENT_TAG, FallbackNotice
from ..sessions import _apply_summarization_event
from ..stream.emitter import StreamEventEmitter
from ..stream.events import (
    _GatewayCheckpointOps,
    _recover_interrupted_graph_state,
    _snapshot_has_pending_interrupt,
    _StreamEventProcessor,
    _SubagentRegistry,
    build_agent_stream_input,
)
from ..stream.summarization import _find_summarization_event_payload
from ..stream.v3_payloads import _as_raw_map, _as_stream_part, _event_namespace
from .background_runs import _acancel_thread_runs
from .types import (
    DEFAULT_GRAPH_ID,
    GraphEvent,
    GraphStateValues,
    GraphTarget,
    PauseNotClosedError,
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
_REPLAY_QUIET_SECONDS = 2.0
_REPLAY_FIRST_EVENT_SECONDS = 5.0
_REPLAY_MAX_SECONDS = 30.0
# The replay ends with the newest run's root completed/failed/interrupted. A
# paused run's root interrupted goes out at its first input.requested, so the
# rest of that run follows it: the skip ends once none arrives for this long.
_REPLAY_SETTLE_SECONDS = 0.5
# A read-back of a finished run ends when no envelope arrives for this long.
_READ_BACK_FIRST_EVENT_SECONDS = 5.0
# The read-back's budget for a run started past the replay cap: its
# first-event window plus a margin.
_CAPPED_READ_BACK_SECONDS = 10.0
# A turn asks for its run's status once it has had none of the run's envelopes
# for this long, and again at this interval while that lasts.
_QUIET_POLL_SECONDS = 5.0
# How long a run that has finished gets to deliver its last live envelopes.
_FINISHED_GRACE_SECONDS = 2.0
# Status requests in a row that may fail after the turn's event stream ended,
# before the turn ends with the stream's error.
_CLOSED_STATUS_ATTEMPTS = 3
_FINISHED_RUN_STATUSES = frozenset({"success", "error", "timeout", "interrupted"})
_ROOT_END_PHASES = frozenset({"completed", "failed", "interrupted"})
_LOST_LIVE_EVENTS_ERROR = "Lost the run's live events"
# The run succeeded, but neither its read-back nor its checkpoint shows the reply.
_UNSHOWN_REPLY_ERROR = "The run finished, but its reply could not be shown"
_STREAM_CLOSED_NOTICE = (
    "Lost the live connection to this run; "
    "the result is shown when the run has finished."
)
_REPLAY_CAP_NOTICE = (
    "This thread's history is too long to follow live; "
    "the result is shown when the run has finished."
)
_RECOVERED_TURN_NOTICE = (
    "The live events of this turn were lost; "
    "the result is shown now that the run has finished."
)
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


def _input_requested_event_from_interrupt(
    interrupt: Mapping[str, object],
) -> dict[str, Any]:
    return {
        "type": "event",
        "method": "input.requested",
        "params": {
            "namespace": interrupt.get("namespace") or [],
            "data": {
                "interrupt_id": interrupt.get("interrupt_id")
                or interrupt.get("id")
                or "default",
                "payload": interrupt.get("value"),
            },
        },
    }


def _state_interrupts(state: ThreadState) -> list[Mapping[str, object]]:
    """The state's interrupts, each with the namespace of the task that raised it.

    The state's own ``interrupts`` carry no namespace; each pending task lists
    its own. A sub-agent runs in a ``tools`` task, whose ``tools:<task id>`` is
    the namespace its events carry; other tasks' interrupts are left without
    one, so a root hook's pause is never taken for a sub-agent's. A ``tools``
    task can also be the main agent's own tool call (``ask_user``), which the
    state does not tell apart: only a sub-agent this turn has seen is named.
    """
    interrupts = state.get("interrupts")
    if not isinstance(interrupts, list):
        return []
    namespaces: dict[object, list[str]] = {}
    for task in state.get("tasks") or ():
        if (
            not isinstance(task, Mapping)
            or task.get("name") != "tools"
            or not task.get("id")
        ):
            continue
        for interrupt in task.get("interrupts") or ():
            if isinstance(interrupt, Mapping) and interrupt.get("id"):
                namespaces[interrupt["id"]] = [f"tools:{task['id']}"]
    return [
        {**interrupt, "namespace": namespaces.get(interrupt.get("id"), [])}
        for interrupt in interrupts
        if isinstance(interrupt, Mapping)
    ]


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


def _pause_not_closed_message(thread_id: str) -> str:
    return (
        f"The open approval or question on thread {thread_id} could not be "
        "closed, so the message was not sent: start a new conversation with /new."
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


class _PauseStateReadError(RuntimeError):
    """``threads.get_state`` failed after a pause; leave the run paused."""


class _ReplayCapError(RuntimeError):
    """The thread SSE never went quiet within the replay cap."""


class _RunGoneError(RuntimeError):
    """The server no longer has the turn's run."""


# ``_ThreadEvents.next_within`` got no envelope in time.
_QUIET = object()


def _resume_target(
    thread_id: str, response: object, pending: list[str]
) -> list[tuple[str, object]]:
    """The interrupts *response* answers, each with its answer.

    A payload of two or more keys that are all interrupt ids answers each of
    them (``build_combined_resume`` builds it once the run has stopped); a
    map that mixes ids with other keys is refused rather than sent whole as
    one interrupt's answer.

    A single-key payload keyed by a pending id answers that interrupt
    (``build_hitl_resume`` keys approvals that way). A single-key payload whose
    value is a mapping, keyed by any other id, answers that id too, and the
    server checks it: thread state lists a sub-graph's interrupt only once the
    sub-graph's other tasks finish, while its prompt arrives at once, and the
    server refuses a stale or hand-built id. Unwrapping it onto the pending
    interrupt would pass the wrapper as the answer. Any other payload answers
    the only pending interrupt: ask_user's ``{"status": "cancelled"}`` (a
    string value) and ``{"answers": [...], "status": "answered"}`` (two keys)
    are not keyed.
    """
    from ..backends import is_interrupt_id

    if isinstance(response, Mapping) and len(response) > 1:
        ids = [key for key in response if is_interrupt_id(key)]
        if len(ids) == len(response):
            return [(key, response[key]) for key in ids]
        if ids:
            raise RuntimeError(
                f"Thread {thread_id}: a resume keyed by interrupt ids has "
                f"other keys too ({sorted(set(response) - set(ids))!r})"
            )
    if isinstance(response, Mapping) and len(response) == 1:
        (key,) = response
        if str(key) in pending or isinstance(response[key], Mapping):
            return [(str(key), response[key])]
    if not pending:
        raise RuntimeError(
            f"Thread {thread_id} has no pending interrupt; nothing to resume"
        )
    if len(pending) > 1:
        raise RuntimeError(
            f"Thread {thread_id} has {len(pending)} pending interrupts; "
            "resume requires an id-keyed payload matching one of them"
        )
    return [(pending[0], response)]


def _is_interrupt_event(event: Mapping[str, object]) -> bool:
    return event.get("type") in {"interrupt", "ask_user"}


def _synth_event_run_id(event: Mapping[str, Any]) -> str | None:
    """Return the run id in a synthetic ``synth:{run_id}:...`` event id, if any.

    Plain stream-entry ids carry no run id; they belong to the run whose
    synthetic lifecycle was seen last.
    """
    event_id = event.get("event_id")
    if not isinstance(event_id, str) or not event_id.startswith("synth:"):
        return None
    _, _, rest = event_id.partition(":")
    run_id, sep, _ = rest.partition(":")
    if not sep or not run_id:
        return None
    return run_id


def _root_lifecycle_data(event: Mapping[str, Any]) -> Mapping[str, object] | None:
    """The data of a root-namespace lifecycle envelope, else None."""
    if event.get("method") != "lifecycle" or _event_namespace(event):
        return None
    params = _as_raw_map(event.get("params"))
    return _as_raw_map(params.get("data")) if params is not None else None


def _root_lifecycle_phase(event: Mapping[str, Any]) -> object:
    """The phase of a root-namespace lifecycle envelope, else None."""
    data = _root_lifecycle_data(event)
    return data.get("event") if data is not None else None


def _run_failure_message(event: Mapping[str, Any]) -> str:
    """The turn's error for a root ``lifecycle: failed`` envelope."""
    data = _root_lifecycle_data(event)
    error = data.get("error") if data is not None else None
    if not error or error == _SERVER_HIDDEN_ERROR:
        return f"Run failed on the server; the cause is in {RUNTIME.log_file}"
    return f"Run failed: {error}"


async def _wait_for(aw: Awaitable[Any], timeout: float) -> Any:
    """Keep cancellation when a read completes in the same tick on Python 3.11."""
    async with asyncio.timeout(timeout):
        return await aw


class _ThreadEvents:
    """``stream.events`` read ahead into a queue, so the history replay can be skipped.

    A fresh thread SSE replays every earlier run first, and the server sends a
    run's envelopes only to connections that finished the replay before the
    run published them, so a turn starts its run after the replay. Past the
    replay cap a turn starts it anyway and reads it back later (#710).
    """

    def __init__(
        self,
        events: AsyncIterator[Any],
        *,
        quiet_seconds: float | None = None,
        first_event_seconds: float | None = None,
        max_seconds: float | None = None,
        clock: Callable[[], float] | None = None,
        wait_for: Callable[..., Any] = _wait_for,
    ) -> None:
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        # None means "read the module constants when skip_replay runs" so
        # tests can lower ``_REPLAY_*`` without reconstructing instances.
        self._quiet_seconds = quiet_seconds
        self._first_event_seconds = first_event_seconds
        self._max_seconds = max_seconds
        self._clock = clock or asyncio.get_running_loop().time
        self._wait_for = wait_for
        self._reader = asyncio.create_task(self._read(events))

    async def __aenter__(self) -> _ThreadEvents:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Stop reading the stream and drop what is queued."""
        self._reader.cancel()
        # ``wait`` does not raise the reader's cancellation, so a cancel of
        # the caller still reaches it.
        await asyncio.wait([self._reader])
        while not self._queue.empty():
            self._queue.get_nowait()

    async def _read(self, events: AsyncIterator[Any]) -> None:
        try:
            async for event in events:
                self._queue.put_nowait(event)
        except Exception as exc:
            self._queue.put_nowait(exc)
        else:
            self._queue.put_nowait(None)

    async def skip_replay(
        self, newest_run: Callable[[], Awaitable[str | None]] | None = None
    ) -> int:
        """Drop envelopes until none arrives for the quiet window; return the count.

        The quiet window only starts after the first envelope. A fresh SSE can
        take longer than the quiet window to deliver the first replayed event,
        and treating that setup delay as the end of the replay would start the
        run too early and lose its live envelopes.

        *newest_run* gives the id of the thread's newest finished run. It is
        asked once the first envelope arrived, so the server has taken the
        replay's snapshot: a run that started later is not the replay's, and
        its end never comes. Once that run's root end has been skipped, the
        quiet window shrinks to ``_REPLAY_SETTLE_SECONDS``. While waiting for
        that end, a quiet stretch inside an open replayed run does not end the
        skip; if that wait reaches the cap, ``_ReplayCapError`` is raised.

        Timeouts are read from the module ``_REPLAY_*`` constants when the
        constructor left them unset, so tests can lower them for the suite.
        """
        quiet_seconds = (
            _REPLAY_QUIET_SECONDS
            if self._quiet_seconds is None
            else self._quiet_seconds
        )
        first_event_seconds = (
            _REPLAY_FIRST_EVENT_SECONDS
            if self._first_event_seconds is None
            else self._first_event_seconds
        )
        max_seconds = (
            _REPLAY_MAX_SECONDS if self._max_seconds is None else self._max_seconds
        )
        deadline = self._clock() + max_seconds
        skipped = 0
        end_run_id: str | None = None
        ended_run_ids: set[str] = set()
        # The replayed run whose root running came but not yet its root end.
        open_run_id: str | None = None
        # Seconds of the next quiet window already spent with nothing queued.
        quiet_spent = 0.0
        while (left := deadline - self._clock()) > 0:
            # Wait longer for the first event than for later quiet gaps: a
            # fresh SSE can take a moment to deliver the first replayed
            # envelope. After that, a short quiet stretch means the replay
            # is done.
            # With the newest run known, the replay can only end at a run
            # boundary: the server sends a replayed run's root end after a
            # state read, which can stall for seconds under load, so a quiet
            # stretch inside a run waits for the cap.
            inside_run = False
            if skipped == 0:
                gap = first_event_seconds
            elif end_run_id in ended_run_ids:
                gap = _REPLAY_SETTLE_SECONDS
            elif end_run_id is not None and open_run_id is not None:
                inside_run = True
                gap = left
            else:
                gap = quiet_seconds
            if not inside_run:
                gap -= quiet_spent
                if gap <= 0:
                    return skipped
            timeout = min(gap, left)
            try:
                event = await self._wait_for(self._queue.get(), timeout)
            except TimeoutError:
                # After the first envelope, raise if the cap cut the gap
                # short or ended the wait inside an open run.
                if skipped > 0 and (timeout < gap or inside_run):
                    raise _ReplayCapError(
                        f"Thread history replay did not finish within {max_seconds:g}s"
                    ) from None
                return skipped
            quiet_spent = 0.0
            if event is None or isinstance(event, Exception):
                self._queue.put_nowait(event)
                return skipped
            skipped += 1
            raw_event = _as_raw_map(event)
            if (
                raw_event is not None
                and (run_id := _synth_event_run_id(raw_event)) is not None
            ):
                phase = _root_lifecycle_phase(raw_event)
                if phase == "running":
                    open_run_id = run_id
                elif phase in _ROOT_END_PHASES:
                    ended_run_ids.add(run_id)
                    if open_run_id == run_id:
                        open_run_id = None
            if skipped == 1 and newest_run is not None:
                # Bounded by the quiet window: a stalled lookup leaves no
                # marker, and the replay goes on as without one. Envelopes
                # keep queuing meanwhile; with none queued, the replay has
                # been quiet for the whole lookup.
                lookup_started = self._clock()
                try:
                    end_run_id = await self._wait_for(
                        newest_run(), min(quiet_seconds, left)
                    )
                except TimeoutError:
                    logger.warning(
                        "Reading the newest run took over %gs; waiting for the "
                        "history replay to go quiet instead",
                        quiet_seconds,
                    )
                if self._queue.empty():
                    quiet_spent = self._clock() - lookup_started
        # Hitting the cap means replay is still producing envelopes. Starting
        # the run now would miss its live events on this connection.
        raise _ReplayCapError(
            f"Thread history replay did not finish within {max_seconds:g}s"
        )

    async def next_within(self, seconds: float) -> Any:
        """The next envelope, ``_QUIET`` when none arrives in time, ``None`` at the end."""
        try:
            event = await self._wait_for(self._queue.get(), seconds)
        except TimeoutError:
            return _QUIET
        if event is None:
            self._queue.put_nowait(None)
            return None
        if isinstance(event, Exception):
            raise event
        return event

    def __aiter__(self) -> _ThreadEvents:
        return self

    async def __anext__(self) -> Any:
        event = await self._queue.get()
        if event is None:
            raise StopAsyncIteration
        if isinstance(event, Exception):
            raise event
        return event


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
    processor = _StreamEventProcessor(StreamEventEmitter(), _SubagentRegistry(), None)
    return (
        processor.complete_turn_from_messages(
            _state_values(end[0]).get("messages"),
            _state_values(start[0]).get("messages"),
        )
        or []
    )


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


def _lifecycle_graph_name(data: Mapping[str, Any] | None) -> str | None:
    """The sub-agent name a lifecycle start event carries, if any.

    LangGraph's lifecycle transformer copies the nested run's
    ``lc_agent_name`` (its own or one inherited from the parent) into
    ``graph_name`` on its start event, and the namespace segment when there
    is none. The server's stream suppresses the raw ``tasks`` events that
    carry the same name in their metadata, so this is where the name
    actually arrives.
    """
    if data is None:
        return None
    name = data.get("graph_name")
    if not isinstance(name, str):
        return None
    stripped = name.strip()
    return stripped or None


def _lifecycle_is_subagent(data: Mapping[str, Any] | None) -> bool:
    """Whether the lifecycle event names a real sub-agent.

    LangGraph's lifecycle transformer sets ``cause`` to a ``toolCall`` only
    when the nested run was started by a tool call -- a run started by
    anything else (an agent run inside a middleware hook, for instance) gets
    no cause at all. The cause is therefore what tells the two apart, and it
    decides on its own.

    The absence of a cause means no tool call started a named run; a
    tool-started run without a name keeps its namespace segment either way.
    """
    if data is None:
        return False
    cause = _as_raw_map(data.get("cause"))
    if cause is None:
        return False
    return cause.get("type") == "toolCall"


def _lifecycle_cause_tool_call_id(data: Mapping[str, Any] | None) -> str | None:
    """The LLM tool call that started a nested run, if the event names it.

    The transformer's cause carries the tool call the model made, so the
    sub-agent can be announced under its own ``task`` line -- the way the
    local gateway does -- rather than under the namespace segment.
    """
    if data is None:
        return None
    cause = _as_raw_map(data.get("cause"))
    if cause is None:
        return None
    call_id = cause.get("tool_call_id")
    if not isinstance(call_id, str):
        return None
    stripped = call_id.strip()
    return stripped or None


@dataclass(slots=True)
class _ServerSubagentTracker:
    """Infer subagent start/end events from LangGraph server namespaces."""

    emitter: StreamEventEmitter
    registry: _SubagentRegistry
    # Open sub-agents: name and the ``task`` call that started them.
    _active: dict[tuple[str, ...], tuple[str, str]] = field(default_factory=dict)
    # Paths whose child already ended. A late event for one of these must not
    # announce a second start with no matching end.
    _ended: set[tuple[str, ...]] = field(default_factory=set)
    # ``task`` call descriptions by call id, for the start of the sub-agent
    # whose lifecycle names that call as its cause.
    _task_descriptions: dict[str, str] = field(default_factory=dict)
    # Paths of the sub-agents that raised a prompt, with their ancestors: at
    # a pause only these wait for the answer; the others run to their end.
    _asking: set[tuple[str, ...]] = field(default_factory=set)
    # The ``task`` call that started each sub-agent this turn, open or ended.
    _task_calls: dict[tuple[str, ...], str] = field(default_factory=dict)

    def process(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        namespace = tuple(_event_namespace(event))
        method = event.get("method")
        params = _as_raw_map(event.get("params"))
        data = _as_raw_map(params.get("data")) if params is not None else None

        if method == "tools" and data is not None:
            self._remember_task_description(data)
        elif method == "input.requested":
            self._asking.update(
                namespace[:depth] for depth in range(1, len(namespace) + 1)
            )
        if method == "lifecycle":
            phase = data.get("event") if data is not None else None
            if phase == "started" and namespace:
                # A nested run announces its own name in ``graph_name``: the
                # server's lifecycle transformer copies the sub-agent's
                # ``lc_agent_name`` there when the nested run is a sub-agent.
                # Without it the name falls back to the namespace segment,
                # which is the tool name -- so a sync sub-agent showed up as
                # "tools" (#791).
                events.extend(
                    self._ensure_registered(
                        namespace,
                        tool_call_id=_lifecycle_cause_tool_call_id(data),
                        name=self._lifecycle_name(data),
                    )
                )
            elif phase in ("completed", "failed") and namespace:
                events.extend(self._end(namespace))
        elif namespace and self.registry.resolve(namespace[:1]) is None:
            # A child's input values come before its lifecycle start, and the
            # server mirrors tool results under ``tools:<call id>``: register
            # the path for routing only, so only a lifecycle start announces.
            head = namespace[:1]
            self.registry.register(head, self._parse_namespace_segment(head[0])[0])
        return events

    def process_recovered(self, envelope: Mapping[str, Any]) -> list[dict[str, Any]]:
        """A prompt read back from thread state, recorded only for a sub-agent
        this turn has seen: its ``tools`` task can also be the main agent's own
        tool call (see ``_state_interrupts``)."""
        if self.registry.resolve(tuple(_event_namespace(envelope))) is None:
            return []
        return self.process(envelope)

    def finish(
        self, *, paused: bool = False, prompted: bool = False
    ) -> list[dict[str, Any]]:
        """End the sub-agents still open. At a pause those that asked end as
        paused; at a prompt the others go on in the run on the server, so they
        end as detached (a cancel, a pause without one, ends them plainly)."""
        events: list[dict[str, Any]] = []
        for path in sorted(
            self._active.keys(), key=lambda item: len(item), reverse=True
        ):
            asked = path in self._asking
            events.extend(
                self._end(
                    path,
                    paused=paused and asked,
                    detached=paused and prompted and not asked,
                )
            )
        self._active.clear()
        self._ended.clear()
        self._task_calls.clear()
        self._task_descriptions.clear()
        self._asking.clear()
        return events

    def task_call(self, path: tuple[str, ...]) -> str:
        """The ``task`` call that started the sub-agent at *path* this turn."""
        return self._task_calls.get(path, "")

    def _remember_task_description(self, data: Mapping[str, Any]) -> None:
        if data.get("event") != "tool-started" or data.get("tool_name") != "task":
            return
        call_id = data.get("tool_call_id")
        args = _as_raw_map(data.get("input"))
        description = args.get("description") if args is not None else None
        if isinstance(call_id, str) and isinstance(description, str):
            self._task_descriptions[call_id] = description

    def _lifecycle_name(self, data: Mapping[str, Any] | None) -> str | None:
        """The name to announce for a nested run the lifecycle event names.

        The transformer copies any ``lc_agent_name`` the nested run carries
        into ``graph_name``, including one inherited from the parent (an
        unnamed agent run inside a middleware hook), so the name counts only
        when ``cause`` says a tool call started the run.
        """
        if not _lifecycle_is_subagent(data):
            return None
        return _lifecycle_graph_name(data)

    def _ensure_registered(
        self,
        path: tuple[str, ...],
        *,
        tool_call_id: str | None,
        name: str | None = None,
    ) -> list[dict[str, Any]]:
        if not path:
            return []
        if path in self._ended:
            # The child already ended. A late start for it must not announce
            # a second start, and must not overwrite the registry's name.
            return []
        active = self._active.get(path)
        if active is not None:
            # Already announced: the start is not repeated and the name is not
            # rewritten, so a late event cannot rename a child the user
            # already sees.
            return []
        fallback_name, parsed_tool_call_id = self._parse_namespace_segment(path[-1])
        resolved = name or fallback_name
        instance_id = ":".join(path)
        call_id = tool_call_id or parsed_tool_call_id or ""
        self._active[path] = (resolved, call_id)
        self._task_calls[path] = call_id
        self.registry.register(path, resolved)
        return [
            self.emitter.subagent_start(
                resolved,
                self._task_descriptions.get(tool_call_id or "", ""),
                instance_id=instance_id,
                tool_call_id=call_id,
            ).data
        ]

    def _end(
        self, path: tuple[str, ...], *, paused: bool = False, detached: bool = False
    ) -> list[dict[str, Any]]:
        active = self._active.pop(path, None)
        if active is None:
            return []
        name, tool_call_id = active
        self._ended.add(path)
        end = self.emitter.subagent_end(
            name,
            instance_id=":".join(path),
            tool_call_id=tool_call_id,
            paused=paused,
            detached=detached,
        )
        return [end.data]

    @staticmethod
    def _parse_namespace_segment(segment: str) -> tuple[str, str | None]:
        name, sep, task_id = segment.partition(":")
        return name, task_id if sep else None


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
    # By thread: the main agent's calls still running when a turn stopped at
    # a pause. They end in that run after the turn stopped reading, and the
    # run that resumes it does not stream them again.
    _running_at_pause: dict[str, set[str]] = field(
        default_factory=dict, init=False, repr=False
    )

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
        # The session grant never reaches the server. The server turns a new
        # message on a thread parked at an approval into a resume and keeps
        # this run's config, so a keyed run would execute a batch nobody
        # approved.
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

    async def _start_or_resume(
        self,
        request: RunRequest,
        *,
        binding: Mapping[str, Any] | None = None,
        thread_ready: bool = False,
        on_run_attempt: Callable[[], None],
        request_id: str,
        run_metadata: Mapping[str, object] | None = None,
    ) -> str | None:
        config = self._resolve_run_config(
            request.thread_id,
            request.configurable_extra,
            target=request.target,
            rubric_run=request.rubric is not None,
        )
        # ``_stream_events`` already registered the thread before the pre-run
        # state read. Skip the second ``threads.create(if_exists="do_nothing")``
        # when that succeeded; retry only if it raised (the warn-and-continue
        # branch swallows the failure and leaves the thread unregistered).
        if not thread_ready:
            await self._ensure_thread(request)
        # Refresh metadata on every run: ensure_thread_exists is a no-op on
        # existing threads (if_exists="do_nothing"), so without this update
        # fields like updated_at and model would go stale after the first run.
        # Best-effort: the graph is selected by the stream's assistant_id and
        # the workspace by server config, so a failed refresh only leaves
        # listing metadata stale until the next successful turn.
        # The folders written are the thread's binding, never the request's:
        # the server refuses a run for other folders, and that run must not
        # relabel the thread. An unbound thread keeps the folders it was
        # created with until a run binds it.
        metadata = _build_thread_metadata(
            graph_id=self._target_graph_id(request.target),
            workspace_dir=None,
            metadata={
                key: value
                for key, value in (request.metadata or {}).items()
                if key not in _FOLDER_KEYS
            },
        )
        if binding is not None:
            metadata.update(binding)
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
        if isinstance(request.message, Command):
            if request.message.resume is not None:
                return await self._resume_interrupt(
                    request.thread_id,
                    request.message.resume,
                    config=config,
                    metadata=run_metadata,
                    request_id=request_id,
                    on_run_attempt=on_run_attempt,
                )
            raise RuntimeError(
                "LangGraph server gateway only supports Command(resume=...) messages."
            )

        run_input = await build_agent_stream_input(
            request.message,
            media=request.media,
            rubric=request.rubric,
            goal_request=request.goal_request,
            bg_processes=request.bg_processes,
            notified_async_runs=request.notified_async_runs,
        )
        # Posted directly: ``run.start`` in the SDK sends no multitask
        # strategy, and the server's default queues a new message behind a
        # busy run, which takes it as an answer if it pauses.
        try:
            reply = await self.thread_store.client.http.post(
                f"/threads/{request.thread_id}/commands",
                json={
                    "id": 1,
                    "method": "run.start",
                    "params": {
                        "assistant_id": self._target_assistant_id(request.target),
                        "input": run_input,
                        "config": config,
                        "metadata": (
                            dict(run_metadata) if run_metadata is not None else None
                        ),
                        "multitaskStrategy": "reject",
                    },
                },
            )
        except BaseException:
            # A lost reply can still have started the run.
            on_run_attempt()
            raise
        if isinstance(reply, Mapping) and reply.get("type") == "error":
            message = str(reply.get("message"))
            # The start carries ``reject``: a 409 is the busy refusal.
            if "already running" in message or message.startswith("409"):
                raise ThreadBusyError(_busy_thread_message(request.thread_id))
            raise RuntimeError(
                f"Thread {request.thread_id} refused the new run: "
                f"{reply.get('error')}: {reply.get('message')}"
            )
        on_run_attempt()
        result = reply.get("result") if isinstance(reply, Mapping) else None
        run_id = result.get("run_id") if isinstance(result, Mapping) else None
        return str(run_id) if run_id else None

    async def _resume_interrupt(
        self,
        thread_id: str,
        response: object,
        *,
        config: dict[str, Any],
        metadata: Mapping[str, object] | None,
        request_id: str,
        on_run_attempt: Callable[[], None],
    ) -> str | None:
        """Resume the thread's pending interrupt with this run's config.

        The answer goes out as an ``input.respond`` command, which always
        resumes, also while another task of the paused run is still working.
        ``run.start`` would not: it takes its input as a resume only once the
        thread record lists the interrupt, which happens when the run stops,
        and otherwise starts the graph over. ``run.respond`` sends no config
        or metadata, so the command is posted directly. The pending ids are
        read from thread state, since ``stream.interrupts`` cannot tell them
        apart from answered ones, which a new stream replays too. The
        command's result has no run id, so the run is found by its request id.
        """
        client = self.thread_store.client
        # The prompt can reach the client before the state lists its
        # interrupt. A root one is listed once the turn has waited out the
        # replay's quiet window (``skip_replay``); a sub-graph's only once the
        # sub-graph's other tasks finish, so a keyed answer is sent unlisted.
        state = await client.threads.get_state(thread_id)
        pending = [
            str(interrupt_id)
            for interrupt in _state_interrupts(state)
            if (interrupt_id := interrupt.get("id"))
        ]
        targets = _resume_target(thread_id, response, pending)
        # The server checks each id; for a subgraph's interrupt it accepts an
        # empty namespace, the only one thread state could give here. Several
        # answers go out as one batch, which the server merges into one resume.
        if len(targets) == 1:
            ((interrupt_id, answer),) = targets
            answers: dict[str, object] = {
                "interrupt_id": interrupt_id,
                "namespace": [],
                "response": answer,
            }
        else:
            answers = {
                "responses": [
                    {"interrupt_id": interrupt_id, "namespace": [], "response": answer}
                    for interrupt_id, answer in targets
                ]
            }
        try:
            reply = await client.http.post(
                f"/threads/{thread_id}/commands",
                json={
                    "id": 1,
                    "method": "input.respond",
                    "params": {
                        **answers,
                        "config": config,
                        "metadata": (dict(metadata) if metadata is not None else None),
                    },
                },
            )
        except BaseException:
            # A lost reply can still have started the run.
            on_run_attempt()
            raise
        # A refused command comes back with a success status and starts no
        # run, so it is no run attempt: an unlisted id is the server's to check.
        if isinstance(reply, Mapping) and reply.get("type") == "error":
            raise RuntimeError(
                f"Thread {thread_id} refused the answer to interrupt "
                f"{', '.join(interrupt_id for interrupt_id, _ in targets)}: "
                f"{reply.get('error')}: {reply.get('message')}"
            )
        on_run_attempt()
        return await self._find_run_for_request(thread_id, request_id)

    async def _newest_finished_run_id(self, thread_id: str) -> str | None:
        """The id of the thread's newest run if its replay ends, else None.

        The replay sends a run's end only for success, error and interrupted:
        langgraph-api reports any other status, a timeout too, as running.
        """
        try:
            runs = await self.thread_store.client.runs.list(
                thread_id, limit=1, select=["run_id", "status"]
            )
        except Exception:
            logger.warning(
                "Could not read the newest run of thread %s; waiting for its "
                "history replay to go quiet instead",
                thread_id,
                exc_info=True,
            )
            return None
        if not runs or runs[0].get("status") not in ("success", "error", "interrupted"):
            return None
        run_id = runs[0].get("run_id")
        return str(run_id) if run_id else None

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
                    # langgraph-api's private marker: the thread's interrupts
                    # are refreshed after the run, even when it is stopped.
                    "__event_streaming_v2": True,
                    CLOSE_PAUSE_KEY: {
                        "reason": reason,
                        "interrupt_ids": (
                            None if interrupt_ids is None else list(interrupt_ids)
                        ),
                    },
                }
            },
            multitask_strategy="enqueue",
            # Kept so a client replaying the thread's stream sees this run end.
            stream_resumable=True,
        )
        return str(run["run_id"])

    async def join_run(self, target: GraphTarget, thread_id: str, run_id: str) -> str:
        client = self.thread_store.client
        await client.runs.join(thread_id, run_id)
        return str((await client.runs.get(thread_id, run_id))["status"])

    async def _find_run_for_request(
        self, thread_id: str, request_id: str
    ) -> str | None:
        """Find this request's run among all of the thread's runs.

        Not only active ones: a short resume can finish before the lookup.
        """
        offset = 0
        while True:
            # Whole rows carry every run's input (attached images included).
            page = await self.thread_store.client.runs.list(
                thread_id,
                limit=_RUN_LOOKUP_PAGE_SIZE,
                offset=offset,
                select=["run_id", "metadata"],
            )
            for run in page:
                if _run_has_request_id(run, request_id):
                    run_id = run.get("run_id")
                    return str(run_id) if run_id else None
            if len(page) < _RUN_LOOKUP_PAGE_SIZE:
                return None
            offset += _RUN_LOOKUP_PAGE_SIZE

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
        """Recover a run accepted before ``run.start`` lost its response."""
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
        paused_id = (
            request.turn_pause.run_id
            if request.turn_pause is not None and isinstance(request.message, Command)
            else None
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

    async def _finished_run_status(self, thread_id: str, run_id: str) -> str | None:
        """The run's status once it has finished, else ``None``.

        ``None`` also for a status this gateway does not know: the turn keeps
        waiting. A run the server no longer has can never deliver, so that
        raises ``_RunGoneError``; any other failed request raises as is.
        """
        try:
            run = await self.thread_store.client.runs.get(thread_id, run_id)
        except NotFoundError:
            raise _RunGoneError(
                f"Run {run_id} no longer exists on thread {thread_id}"
            ) from None
        status = run.get("status")
        return status if status in _FINISHED_RUN_STATUSES else None

    async def _finished_run_envelopes(
        self, request: RunRequest, max_seconds: float | None = None
    ) -> AsyncIterator[Any]:
        """The thread's envelopes from a new connection, for a run that has finished.

        A new connection replays every stored run, the finished one included.
        Ends when no envelope arrives for the first-event window, after
        ``max_seconds`` (default: the replay cap), or when the connection
        fails (logged): the caller checks whether it saw the run's end.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (
            _REPLAY_MAX_SECONDS if max_seconds is None else max_seconds
        )
        try:
            stream = self.thread_store.client.threads.stream(
                request.thread_id,
                assistant_id=self._target_assistant_id(request.target),
            )
            async with stream, _ThreadEvents(stream.events) as events:
                while (left := deadline - loop.time()) > 0:
                    event = await events.next_within(
                        min(_READ_BACK_FIRST_EVENT_SECONDS, left)
                    )
                    if event is _QUIET or event is None:
                        return
                    yield event
        except Exception:
            logger.warning(
                "Could not read the finished run back on thread %s",
                request.thread_id,
                exc_info=True,
            )

    async def _run_start_messages(
        self, thread_id: str, run_id: str
    ) -> list[Any] | None:
        """The thread's messages when the run started, from its input checkpoint.

        The pre-run read can be stale: a run the new one queued behind adds its
        messages after it. ``None`` when the run has no usable input checkpoint
        (missing, pruned, malformed, or unreadable); each case is logged.
        """
        try:
            history = await self.thread_store.client.threads.get_history(
                thread_id, limit=1, metadata={"run_id": run_id, "source": "input"}
            )
        except Exception:
            logger.warning(
                "Could not read the input checkpoint of run %s on thread %s; "
                "value-message processing disabled for the read-back",
                run_id,
                thread_id,
                exc_info=True,
            )
            return None
        values = history[0].get("values") if history else None
        messages = values.get("messages") if isinstance(values, dict) else None
        if not isinstance(messages, list):
            logger.warning(
                "Run %s on thread %s has no usable input checkpoint; "
                "value-message processing disabled for the read-back",
                run_id,
                thread_id,
            )
            return None
        return messages

    def _notify(self, text: str) -> None:
        """One line in the turn for an attended frontend; headless ones
        (``events is None``) have the WARNING log only."""
        if self.events is None:
            return
        try:
            self.events.emit_notice(text)
        except Exception:
            logger.debug("turn notice failed", exc_info=True)

    def _notify_recovered_turn(self) -> None:
        """Tell an attended frontend that this turn's result arrives late.

        The TUI and the Rich CLI carry a sink and show the line in the turn;
        headless frontends (``events is None``) have the WARNING log only.
        """
        self._notify(_RECOVERED_TURN_NOTICE)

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

    def _remember_running_at_pause(
        self,
        thread_id: str,
        processor: _StreamEventProcessor,
        carried: set[str],
        *,
        at_pause: bool,
    ) -> None:
        """Keep the main agent's calls still running at the pause a run ended
        at, for the run that resumes it; forget them when it ended otherwise."""
        if at_pause:
            self._running_at_pause[thread_id] = processor.unshown(
                carried
            ) | processor.open_tool_calls(started_only=True)
        else:
            self._running_at_pause.pop(thread_id, None)

    async def _late_tool_results(
        self,
        thread_id: str,
        run_id: str,
        processor: _StreamEventProcessor,
        call_ids: set[str],
        *,
        subagent_path: tuple[str, ...] = (),
        checkpoint_ns: str = "",
    ) -> list[GraphEvent]:
        """The stored results of *call_ids*, calls whose results did not
        stream: the main agent's from the run's last checkpoint, or with
        *subagent_path* that sub-agent's from its own, under *checkpoint_ns*."""
        where: dict[str, Any] = (
            {"checkpoint": {"checkpoint_ns": checkpoint_ns}}
            if checkpoint_ns
            else {"metadata": {"run_id": run_id}}
        )
        try:
            history = await self.thread_store.client.threads.get_history(
                thread_id, limit=1, **where
            )
        except Exception:
            logger.warning(
                "Could not read the stored tool results of run %s on thread %s",
                run_id,
                thread_id,
                exc_info=True,
            )
            return []
        values = history[0].get("values") if history else None
        if not isinstance(values, dict):
            return []
        return processor.late_tool_results(
            values.get("messages"), call_ids, subagent_path
        )

    async def _late_subagent_results(
        self,
        thread_id: str,
        run_id: str,
        processor: _StreamEventProcessor,
        tracker: _ServerSubagentTracker,
    ) -> list[GraphEvent]:
        """Stored results of sub-agents' calls whose results did not stream,
        for each sub-agent whose ``task`` result was shown: each stored its
        messages under its own checkpoint namespace."""
        events: list[GraphEvent] = []
        for path, call_ids in processor.open_subagent_calls().items():
            checkpoint_ns = processor.task_checkpoint_ns(tracker.task_call(path))
            if checkpoint_ns:
                events.extend(
                    await self._late_tool_results(
                        thread_id,
                        run_id,
                        processor,
                        call_ids,
                        subagent_path=path,
                        checkpoint_ns=checkpoint_ns,
                    )
                )
        return events

    async def _paused_interrupt_events(
        self,
        thread_id: str,
        processor: _StreamEventProcessor,
        tracker: _ServerSubagentTracker,
        *,
        paused: bool,
        prompted: bool,
        run_id: str,
    ) -> list[GraphEvent]:
        """The prompts of a turn that saw its own pause, read from thread state.

        The ``input.requested`` envelope already gave a prompt when *prompted*;
        the state adds the rest: the turn stops at the root ``interrupted`` that
        follows the first interrupting task's envelopes, before another task's,
        and a pause seen only as a root ``lifecycle: interrupted`` has none. The
        processor drops a prompt it already emitted. ``stream.interrupts`` is no source: a new stream replays
        interrupts that were already answered, the SDK leaves their value empty
        (the server sends it as ``data.payload``), and ``stream.interrupted``
        comes from a separate SSE that can lag this one.
        """
        if not paused:
            return []
        events: list[GraphEvent] = []
        try:
            state = await self.thread_store.client.threads.get_state(thread_id)
        except NotFoundError:
            return events
        except Exception as exc:
            logger.warning(
                "Pause state read failed for thread %s; leaving the pause",
                thread_id,
                exc_info=True,
            )
            if prompted:
                # The turn already shows its prompt.
                return events
            # The run already paused. Propagate as _PauseStateReadError so the
            # outer handler can emit error without cancelling the pause.
            raise _PauseStateReadError(
                f"Could not read the pause state for thread {thread_id}"
            ) from exc
        # Once the envelope gave the prompt, a checkpoint an earlier run wrote
        # adds nothing: it can still list the interrupt just answered.
        written_by = (state.get("metadata") or {}).get("run_id")
        if prompted and written_by is not None and written_by != run_id:
            return events
        for interrupt in _state_interrupts(state):
            envelope = _input_requested_event_from_interrupt(interrupt)
            events.extend(tracker.process_recovered(envelope))
            events.extend(processor.process(_as_stream_part(envelope)))
        return events

    def _deliver_custom_middleware_events(self, raw_event: Mapping[str, Any]) -> None:
        """Hand tagged middleware payloads from the ``custom`` channel to the sink.

        Wire shape (v3 protocol): ``{"method": "custom", "params": {"data":
        {MIDDLEWARE_EVENT_TAG: {"kind": ..., ...}}}}``, written server-side by
        ``StreamBroadcastSink``. Payloads without the tag — any other
        custom-channel traffic — are ignored: this is display narration, so a
        payload it cannot show must degrade to silence rather than fail the
        run. Headless runs (``events is None``) drop everything.
        """
        if self.events is None or raw_event.get("method") != "custom":
            return
        params = _as_raw_map(raw_event.get("params"))
        payload = _as_raw_map(params.get("data")) if params is not None else None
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
        emitter = StreamEventEmitter()
        state_values: GraphStateValues = {}
        existing_summarization_event: Mapping[str, object] | None = None
        process_value_messages = True
        thread_ready = False
        binding: dict[str, Any] | None = None
        new_message = not isinstance(request.message, Command)
        # A new message closed the pause: its calls got their results without
        # a run. Read, not taken: a resume that fails before its run is retried.
        running_at_pause = (
            set()
            if new_message
            else set(self._running_at_pause.get(request.thread_id, ()))
        )
        try:
            # Register the thread before the pre-run state read: a thread
            # whose checkpoints exist (shared checkpointer) but which is
            # missing from the server registry would fail the read with
            # NotFoundError, leaving the suppression baselines empty and
            # replaying prior turns on the next values snapshot (#490).
            await self._ensure_thread(request)
            thread_ready = True
            if new_message and await self._thread_is_busy(request.thread_id):
                # A new message never queues behind a run: one that can still
                # pause would take it as its answer. Give a stop that is
                # still landing a moment; the run's start refuses a thread
                # that is busy past that.
                logger.info(
                    "Thread %s is busy; waiting before the new message",
                    request.thread_id,
                )
                self._notify(_BUSY_THREAD_NOTICE)
                if not await self.wait_until_idle(
                    request.target,
                    request.thread_id,
                    timeout=_MESSAGE_WAIT_SECONDS,
                ):
                    # Its run can still pause before this message's run
                    # would start, which then takes the message as its answer.
                    raise ThreadBusyError(_busy_thread_message(request.thread_id))
            state = await self.thread_store.client.threads.get_state(request.thread_id)
            binding = _binding_stamp(state)
            if new_message and _snapshot_has_pending_interrupt(
                _thread_state_as_snapshot(state)
            ):
                # The server would hand a new message to the paused tool as
                # its answer: an approval fails the run, a question records
                # an error answer, and the message is lost. Close the pause
                # as unanswered first.
                from ..backends import close_parked_checkpoint

                try:
                    await close_parked_checkpoint(
                        self, request.target, request.thread_id, reason="unanswered"
                    )
                except ThreadBusyError:
                    raise ThreadBusyError(
                        _busy_thread_message(request.thread_id)
                    ) from None
                except Exception as exc:
                    # Sent anyway, the message would answer the pause.
                    logger.warning(
                        "Could not close the pause on thread %s before a new message",
                        request.thread_id,
                        exc_info=True,
                    )
                    raise PauseNotClosedError(
                        _pause_not_closed_message(request.thread_id)
                    ) from exc
                state = await self.thread_store.client.threads.get_state(
                    request.thread_id
                )
            state_values = _state_values(state)
            existing_summarization_event = _find_summarization_event_payload(
                state_values
            )
        except asyncio.CancelledError:
            if not new_message:
                await self._stop_stream_run(request)
            raise
        except (ThreadBusyError, PauseNotClosedError) as exc:
            yield emitter.error(str(exc)).data
            raise
        except Exception:
            # A 404 after registration is unexpected (a missing registry
            # entry is handled by ``_ensure_thread``; a registered thread
            # returns an empty snapshot, not NotFoundError). Treat it like
            # any other pre-run read failure: disable value-message
            # processing instead of replaying with an empty baseline.
            process_value_messages = False
            logger.warning(
                "Pre-run state fetch failed for thread %s; "
                "value-message processing disabled for this run",
                request.thread_id,
                exc_info=True,
            )

        subagents = _SubagentRegistry()
        processor = _StreamEventProcessor(
            emitter,
            subagents,
            existing_summarization_event,
            state_values.get("messages"),
            process_value_messages=process_value_messages,
        )
        tracker = _ServerSubagentTracker(emitter, subagents)
        stream = self.thread_store.client.threads.stream(
            request.thread_id,
            assistant_id=self._target_assistant_id(request.target),
        )

        request_id = uuid.uuid4().hex
        run_metadata: dict[str, object] = {
            **(request.metadata or {}),
            _RUN_REQUEST_ID_METADATA_KEY: request_id,
        }
        run_attempted = False
        run_id: str | None = None
        run_completed = False
        # The server reported the run as over (a finished status, or a root
        # ``failed``): the cleanup has nothing to cancel. A root ``completed``
        # or ``interrupted`` sets ``run_completed`` instead.
        run_ended = False
        # The run ended in an error or timeout status, or a root ``failed``:
        # none of its sub-agents waits at a pause.
        run_failed = False
        emitted_interrupt = False
        run_cleaned_up = False
        accepting_run = False
        # Envelope ids processed live, so a read-back skips them.
        live_event_ids: set[str] = set()

        def mark_run_attempted() -> None:
            nonlocal run_attempted
            run_attempted = True

        def feed(
            event: object, *, read_back: bool = False
        ) -> tuple[list[GraphEvent], dict[str, Any]] | None:
            """One envelope through the turn's processing.

            Returns the turn's events for it and the envelope, or ``None``
            for an envelope that is not this run's or that a read-back
            already had live. A read-back's middleware events are left to
            ``released``, which shows them with the held events.
            """
            nonlocal accepting_run, emitted_interrupt
            raw_event = _as_raw_map(event)
            if raw_event is None:
                return None
            event_run_id = _synth_event_run_id(raw_event)
            if event_run_id is not None:
                accepting_run = event_run_id == run_id
            if not accepting_run:
                return None
            event_id = raw_event.get("event_id")
            if isinstance(event_id, str):
                if read_back and event_id in live_event_ids:
                    return None
                if not read_back:
                    live_event_ids.add(event_id)
            if not read_back:
                self._deliver_custom_middleware_events(raw_event)
            event_map: dict[str, Any] = dict(raw_event)
            out: list[GraphEvent] = list(tracker.process(event_map))
            for normalized in processor.process(_as_stream_part(event_map)):
                emitted_interrupt = emitted_interrupt or _is_interrupt_event(normalized)
                out.append(normalized)
            return out, event_map

        def released(
            held: list[tuple[dict[str, Any], list[GraphEvent]]],
        ) -> Iterator[GraphEvent]:
            """Held read-back events, each envelope's middleware events first."""
            for event_map, turn_events in held:
                self._deliver_custom_middleware_events(event_map)
                yield from turn_events

        try:
            # Every turn reads ``stream.events`` and stops at its own run's end
            # or pause. A fresh SSE replays the thread's history, so
            # ``subscribe`` would end at an earlier run's root ``completed``
            # (#558); and on a resume the replayed pause has already set the
            # SDK's ``interrupted`` flag, so ``subscribe`` would never end at
            # the resumed run's next pause (#738).
            paused = False
            # An answer to a busy thread: it queues behind that run, whose
            # envelopes without a run id would otherwise read as its own.
            behind_busy_run = False
            # Any other turn past the replay cap: its run starts anyway and is
            # read back when it has finished (#710).
            past_replay_cap: _ReplayCapError | None = None
            async with stream, _ThreadEvents(stream.events) as events:
                # A thread without state has no earlier runs to replay.
                # Skip also when the state read failed: an empty baseline
                # would leave us draining history and risk losing live
                # envelopes for the run we are about to start.
                if state_values or not process_value_messages:
                    replay_cap: _ReplayCapError | None = None
                    try:
                        await events.skip_replay(
                            lambda: self._newest_finished_run_id(request.thread_id)
                        )
                    except _ReplayCapError as exc:
                        replay_cap = exc
                    if isinstance(
                        request.message, Command
                    ) and await self._thread_is_busy(request.thread_id):
                        # Another task of the paused run is still working:
                        # its tool and model envelopes carry no run id, so
                        # wait for the answer's run's own lifecycle. Past
                        # the cap too: that run's live envelopes mean this
                        # connection is normally past the replay when the
                        # answer's run starts.
                        behind_busy_run = True
                    elif replay_cap is not None:
                        # A connection still replaying gets none of a
                        # new run's envelopes, and on a long thread no
                        # cursor skips the replay: start the run, wait
                        # for it by its status and read it back. An
                        # answer on an idle thread too, or a prompt
                        # shown past the cap could never be answered.
                        # A frontend with a sink shows the cap's line.
                        logger.log(
                            logging.WARNING if self.events is None else logging.INFO,
                            "%s on thread %s; starting the run without reading it live",
                            replay_cap,
                            request.thread_id,
                        )
                        past_replay_cap = replay_cap
                run_id = await self._start_or_resume(
                    request,
                    binding=binding,
                    thread_ready=thread_ready,
                    on_run_attempt=mark_run_attempted,
                    request_id=request_id,
                    run_metadata=run_metadata,
                )
                if run_id is None:
                    # ``events`` stays open after the run; without its id
                    # no stop condition below can fire.
                    raise RuntimeError(
                        f"Could not identify the run for thread {request.thread_id}"
                    )
                if past_replay_cap is not None:
                    # Said once the run has started: a refused start ends the
                    # turn with its own error.
                    self._notify(_REPLAY_CAP_NOTICE)
                    # Nothing reads this connection any more: stop it from
                    # buffering the rest of the replay while the run works.
                    # Closing it does not stop the run. The SDK stream goes
                    # first: unread, its bounded queue fills up, and closing
                    # it then fails.
                    await stream.close()
                    await events.aclose()
                # Envelopes without a run id (model tokens) belong to the run
                # of the last tagged one: behind a busy run, wait for this
                # run's own.
                accepting_run = not behind_busy_run
                # Stop at this run's root completed/failed/interrupted. The
                # server sends the root interrupted right after the pause's
                # input.requested, also while another task of the run still
                # works.
                end_event: dict[str, Any] | None = None
                # A run can finish without this connection getting its
                # envelopes (#709): while none arrives, ask for its status.
                loop = asyncio.get_running_loop()
                finished_status: str | None = None
                status_failures = 0
                # A stream that ends or fails before the run's end does not
                # end the run (#711): wait for it by its status instead.
                # Past the replay cap the live connection is closed: the turn
                # waits as for a closed stream, and gives up with the cap's
                # error.
                stream_closed = past_replay_cap is not None
                stream_error: Exception | None = past_replay_cap
                closed_status_failures = 0
                # The turn already said its result comes when the run finishes
                # (past the cap: the cap's line).
                told_late = past_replay_cap is not None
                quiet_deadline = loop.time() + (
                    0.0 if stream_closed else _QUIET_POLL_SECONDS
                )
                while end_event is None:
                    wait = max(0.0, quiet_deadline - loop.time())
                    if stream_closed:
                        await asyncio.sleep(wait)
                        event = _QUIET
                    else:
                        try:
                            event = await events.next_within(wait)
                        except Exception as exc:
                            # langgraph-sdk 0.4 ends ``stream.events`` on a
                            # read error and keeps the error to itself; this
                            # catches a transport that raises.
                            logger.warning(
                                "Reading the event stream of run %s on thread "
                                "%s failed",
                                run_id,
                                request.thread_id,
                                exc_info=True,
                            )
                            stream_error = exc
                            event = None
                    if event is None:
                        if finished_status is None:
                            # The rest of the run can take minutes: say so now.
                            self._notify(_STREAM_CLOSED_NOTICE)
                            told_late = True
                        # The count tells a stream that never delivered (a
                        # rejected open looks like an end) from one that
                        # dropped mid-run; a frontend with a sink has its line.
                        logger.log(
                            logging.WARNING if self.events is None else logging.INFO,
                            "The event stream of run %s on thread %s %s after "
                            "%d of the run's envelopes%s",
                            run_id,
                            request.thread_id,
                            "failed" if stream_error is not None else "ended",
                            len(live_event_ids),
                            "; waiting for the run to finish"
                            if finished_status is None
                            else "",
                        )
                        stream_closed = True
                        quiet_deadline = loop.time()
                        continue
                    if event is _QUIET:
                        if finished_status is not None:
                            break
                        try:
                            finished_status = await self._finished_run_status(
                                request.thread_id, run_id
                            )
                        except _RunGoneError:
                            raise
                        except Exception as status_exc:
                            # Keep waiting. A long silent tool call polls
                            # for its whole length: one traceback is enough.
                            status_failures += 1
                            logger.log(
                                logging.WARNING
                                if status_failures == 1
                                else logging.DEBUG,
                                "Could not read the status of run %s on "
                                "thread %s (failure %d)",
                                run_id,
                                request.thread_id,
                                status_failures,
                                exc_info=status_failures == 1,
                            )
                            finished_status = None
                            if stream_closed:
                                closed_status_failures += 1
                                if closed_status_failures >= _CLOSED_STATUS_ATTEMPTS:
                                    # The run cannot be followed any more:
                                    # end the turn with the stream's read
                                    # error (past the replay cap, the cap's
                                    # error), or with "ended before the run
                                    # finished", caused by the status request
                                    # that failed last (a server that died
                                    # answers neither).
                                    if stream_error is not None:
                                        raise stream_error from status_exc
                                    raise RuntimeError(
                                        "Thread event stream ended before the "
                                        "run finished"
                                    ) from status_exc
                        else:
                            closed_status_failures = 0
                        run_ended = finished_status is not None
                        run_failed = finished_status in ("error", "timeout")
                        if run_ended and stream_closed:
                            # No live envelope can come any more.
                            break
                        quiet_deadline = loop.time() + (
                            _FINISHED_GRACE_SECONDS
                            if run_ended
                            else _QUIET_POLL_SECONDS
                        )
                        continue
                    fed = feed(event)
                    if fed is None:
                        # Another run's envelope does not end the quiet.
                        continue
                    quiet_deadline = loop.time() + (
                        _FINISHED_GRACE_SECONDS if run_ended else _QUIET_POLL_SECONDS
                    )
                    turn_events, event_map = fed
                    for turn_event in turn_events:
                        yield turn_event
                    if _root_lifecycle_phase(event_map) in _ROOT_END_PHASES:
                        end_event = event_map
            # The live connection is closed before any read-back opens another.
            recovered: list[tuple[dict[str, Any], list[GraphEvent]]] = []
            value_messages_disabled = False
            if end_event is None:
                # The run finished and its live envelopes stopped coming:
                # read it back from a new connection, which replays it.
                logger.warning(
                    "%s of run %s on thread %s (status %s); reading the "
                    "finished run back",
                    "Did not read the live events"
                    if past_replay_cap is not None
                    else "Lost the live events",
                    run_id,
                    request.thread_id,
                    finished_status,
                )
                # A new message's run starts at its input checkpoint: what
                # the thread had then is not this turn's, also in the value
                # snapshots the read-back replays.
                start_messages = (
                    await self._run_start_messages(request.thread_id, run_id)
                    if new_message
                    else None
                )
                if new_message and start_messages is None:
                    # The pre-run read can predate another run's answer: skip snapshots.
                    processor.stop_value_messages()
                    value_messages_disabled = True
                if start_messages is not None:
                    processor.mark_messages_seen(start_messages)
                # The new connection replays earlier runs first. Hold
                # its events until the turn can end with a result or an error
                # (including an unavailable-reply error); only the recovered-turn
                # notice waits for a result, so it is never followed by a loss.
                accepting_run = False
                # Past the cap a long history makes the read-back hit the cap
                # too: a short budget still reads back a short replay (a busy
                # thread), and the checkpoint covers the rest.
                async with aclosing(
                    self._finished_run_envelopes(
                        request,
                        None if past_replay_cap is None else _CAPPED_READ_BACK_SECONDS,
                    )
                ) as envelopes:
                    async for event in envelopes:
                        fed = feed(event, read_back=True)
                        if fed is None:
                            continue
                        turn_events, event_map = fed
                        recovered.append((event_map, turn_events))
                        if _root_lifecycle_phase(event_map) in _ROOT_END_PHASES:
                            end_event = event_map
                            break
                unshown_error = _UNSHOWN_REPLY_ERROR + (
                    f" ({past_replay_cap})" if past_replay_cap else ""
                )
                if end_event is not None:
                    if (
                        _root_lifecycle_phase(end_event) == "completed"
                        and value_messages_disabled
                        and not processor.full_response
                        and not emitted_interrupt
                    ):
                        # With an unusable baseline, an empty completion cannot
                        # be distinguished from a value-only reply we had to
                        # skip, so this path deliberately reports it as
                        # unavailable. Release all held read-back events first so
                        # the frontend can discard failed live text; the live
                        # loop already marked this finished run as ended.
                        for turn_event in released(recovered):
                            yield turn_event
                        raise RuntimeError(unshown_error) from stream_error
                    # A failed run ends the turn with its error, not a result.
                    if not told_late and _root_lifecycle_phase(end_event) != "failed":
                        self._notify_recovered_turn()
                    for turn_event in released(recovered):
                        yield turn_event
            if end_event is None:
                # The read-back did not reach the run's end: thread state
                # still has the reply, or the prompts of a pause.
                logger.warning(
                    "Read-back of run %s on thread %s did not reach its "
                    "end; using the thread state",
                    run_id,
                    request.thread_id,
                )
                if finished_status != "success":
                    # Past the replay cap the read-back usually runs out of its
                    # budget: say so, the run's own error is not reachable.
                    raise RuntimeError(
                        f"{_LOST_LIVE_EVENTS_ERROR}: the run ended with "
                        f"status {finished_status}"
                        + (f" ({past_replay_cap})" if past_replay_cap else "")
                    ) from stream_error
                # The run's last checkpoint, not the thread's latest state: a
                # later run on the thread may already have added its own.
                try:
                    history = await self.thread_store.client.threads.get_history(
                        request.thread_id, limit=1, metadata={"run_id": run_id}
                    )
                except Exception as exc:
                    raise RuntimeError(unshown_error) from exc
                # No checkpoint (a resume that pauses again in the same step
                # writes none): a prompt the read-back holds is still a result.
                state = history[0] if history else {}
                # What the turn has not shown of its answer, matched
                # against the text shown so far. A resumed run has no input
                # checkpoint, and a run it queued behind can add messages
                # after the pre-run read: only its prompts, which are its
                # own, are taken.
                values = state.get("values")
                answer_events = (
                    None
                    if start_messages is None
                    else processor.complete_turn_from_messages(
                        values.get("messages") if isinstance(values, dict) else None,
                        start_messages,
                    )
                )
                state_events = list(answer_events or [])
                for interrupt in _state_interrupts(state):
                    envelope = _input_requested_event_from_interrupt(interrupt)
                    state_events.extend(tracker.process_recovered(envelope))
                    state_events.extend(processor.process(_as_stream_part(envelope)))
                # A prompt the read-back already holds is a result too: the
                # state's copy of it is not emitted twice.
                if (
                    answer_events is None
                    and not state_events
                    and not any(
                        _is_interrupt_event(e) for _, held in recovered for e in held
                    )
                ):
                    # Release all held read-back events before the error so a
                    # cut-short replay shows what it already recovered, and
                    # the frontend can discard failed live text.
                    for turn_event in released(recovered):
                        yield turn_event
                    raise RuntimeError(
                        _LOST_LIVE_EVENTS_ERROR if emitted_interrupt else unshown_error
                    ) from stream_error
                if not told_late and (
                    any(held for _, held in recovered) or state_events
                ):
                    self._notify_recovered_turn()
                for turn_event in itertools.chain(released(recovered), state_events):
                    emitted_interrupt = emitted_interrupt or _is_interrupt_event(
                        turn_event
                    )
                    yield turn_event
            phase = None if end_event is None else _root_lifecycle_phase(end_event)
            if phase == "failed":
                # End the turn through the error path, like a local failure.
                run_ended = True
                run_failed = True
                # Calls whose result did not stream are stored all the same:
                # those of sub-agents left running at the pause this run
                # resumed (they ended in the earlier run), and this run's own.
                late_calls = running_at_pause | processor.open_tool_calls()
                if late_calls:
                    for event in await self._late_tool_results(
                        request.thread_id, run_id, processor, late_calls
                    ):
                        yield event
                for event in await self._late_subagent_results(
                    request.thread_id, run_id, processor, tracker
                ):
                    yield event
                # No pause is left to resume.
                self._running_at_pause.pop(request.thread_id, None)
                raise RuntimeError(_run_failure_message(end_event))
            paused = phase == "interrupted"
            run_completed = True
            # A root ``interrupted`` can come at the first prompt while a
            # sibling task still works: when a status poll (live, or before a
            # read-back) saw the run fail first, no sub-agent waits at it.
            at_pause = (paused or emitted_interrupt) and not run_failed
            # Calls whose result did not stream: those that ran on beside the
            # pause this run resumed, and at the run's end any call still
            # open (a result a middleware wrote without the tool reporting).
            late_calls = processor.unshown(running_at_pause) | (
                set() if at_pause else processor.open_tool_calls()
            )
            if late_calls:
                for event in await self._late_tool_results(
                    request.thread_id, run_id, processor, late_calls
                ):
                    yield event
            for event in await self._late_subagent_results(
                request.thread_id, run_id, processor, tracker
            ):
                yield event
            for event in await self._paused_interrupt_events(
                request.thread_id,
                processor,
                tracker,
                paused=paused,
                prompted=emitted_interrupt,
                run_id=run_id,
            ):
                emitted_interrupt = emitted_interrupt or _is_interrupt_event(event)
                yield event
            self._remember_running_at_pause(
                request.thread_id, processor, running_at_pause, at_pause=at_pause
            )
            for event in tracker.finish(paused=at_pause, prompted=emitted_interrupt):
                yield event
        except _PauseStateReadError as exc:
            # Pause already accepted; emit the gateway error shape and leave
            # the run so a later turn can still show the prompt.
            yield emitter.error(str(exc)).data
            for event in tracker.finish():
                yield event
            raise
        except Exception as exc:
            if emitted_interrupt:
                # The turn already shows its prompt; cancel or repair could
                # stop a task still working or clear the pause it answers.
                self._remember_running_at_pause(
                    request.thread_id,
                    processor,
                    running_at_pause,
                    at_pause=not run_failed,
                )
                yield emitter.error(str(exc)).data
                for event in tracker.finish(paused=not run_failed, prompted=True):
                    yield event
                raise
            # Cancel this request's run, then repair, both before the first yield:
            # a consumer that stops iterating after the error event (aclose /
            # abandon) triggers GeneratorExit at the yield, so nothing after it
            # runs and the thread stays parked until its next run repairs it,
            # holding back the background-process mark. A run that is over (see
            # ``run_ended``) or that the server no longer has needs no cancel,
            # so only the repair is left.
            cancelled_run_id = None
            if not run_ended and not isinstance(exc, _RunGoneError):
                cancelled_run_id = await self._cancel_incomplete_run(
                    request.thread_id,
                    run_id,
                    request_id if run_attempted else None,
                )
            run_cleaned_up = True
            can_repair = (
                cancelled_run_id is not None
                and not await self._has_other_active_runs(
                    request.thread_id, cancelled_run_id
                )
            )
            if cancelled_run_id is None and run_attempted:
                # A synchronous start rejection creates no run to
                # cancel. Preserve the existing repair in that safe case, but
                # never repair state while any unidentified active run remains.
                can_repair = await self._list_active_runs(request.thread_id) == []
            if can_repair:
                await self._repair_stuck_thread_state(request.target, request.thread_id)
            yield emitter.error(str(exc)).data
            for event in tracker.finish():
                yield event
            raise
        finally:
            if emitted_interrupt and request.turn_pause is not None:
                request.turn_pause.run_id = run_id
            if not (run_completed or emitted_interrupt or run_cleaned_up or run_ended):
                if run_attempted or not new_message:
                    await self._stop_stream_run(
                        request, run_id, request_id if run_attempted else None
                    )
        yield emitter.done(processor.full_response).data
