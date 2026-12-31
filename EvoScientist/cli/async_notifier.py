"""Async sub-agent auto-notification.

Completions are detected from thread state by the client-side reader
(:func:`enqueue_completions_from_state`): it reads deepagents' ``async_tasks``
registry through the graph gateway, checks each active task's live run status,
and enqueues a lightweight notification onto a thread-safe queue. The CLI loop
drains the queue, dedups against ``async_tasks`` state, batches survivors, and
injects a synthetic user message that triggers one LLM turn. The reader runs at
every turn/stream-close boundary and, throttled, on the idle poll tick
(:func:`enqueue_completions_from_state_throttled`) so a completion still surfaces
while the user sits idle.
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias, TypedDict

if TYPE_CHECKING:
    from ..gateway import GraphGateway, GraphTarget

TERMINAL_STATUSES: Final = frozenset(
    {"cancelled", "success", "error", "timeout", "interrupted"}
)
"""Terminal statuses that need no further polling.

Checked against both a langgraph run status and a deepagents task status. A
langgraph run cancel surfaces as ``interrupted``, but deepagents'
``cancel_async_task`` writes ``cancelled`` into the task's own
``async_tasks[*].status`` — so both must count as terminal, or a cancelled task
gets polled and reported as a spurious ``interrupted``.
"""


class AsyncTaskState(TypedDict, total=False):
    status: str
    # Read-side view of the checkpoint receipt for this record's current run.
    completion_notified: bool
    last_checked_at: str
    last_updated_at: str
    # Registry fields carried by the deepagents ``async_tasks`` channel; the
    # state-based reader needs these to look up and label a task's live run.
    agent_name: str
    run_id: str
    # Task description captured at launch (``_build_task_envelope``) so the
    # completion notification can name which task finished when several are in
    # flight; the removed watcher carried this from the launch call directly.
    description: str


AsyncTasksState: TypeAlias = dict[str, AsyncTaskState]


@dataclass(frozen=True)
class AsyncTaskNotification:
    """A signal enqueued by a state reader: a finished async task or background
    process, or a background process that is no longer tracked."""

    task_id: str
    agent_name: str
    status: str  # one of TERMINAL_STATUSES, or UNTRACKED_STATUS (bg-process)
    received_at: str  # ISO-8601 UTC timestamp
    prompt: str = ""  # original task description sent to the sub-agent
    kind: str = "agent"  # "agent" (sub-agent) | "bg-process" (background shell)
    # The CLI/main-agent thread_id the task was launched under. Used
    # to route the notification back to the originating CLI session so a
    # /new between launch and completion does not inject the synthetic
    # message into an unrelated thread (where ``check_async_task`` cannot
    # find the task_id). ``None`` means "unrouted" — the notification
    # drains for any current_thread_id (back-compat for direct callers).
    origin_cli_thread_id: str | None = None
    # OS pid and launch time (ISO-8601 UTC) of a background process, for an
    # ``untracked`` one the agent can only check from its shell.
    pid: int | None = None
    started_at: str | None = None
    run_id: str | None = None


# Per-thread routing: notifications with ``origin_cli_thread_id`` land in
# the matching sub-queue. Notifications without one go to ``_unrouted_queue``
# and drain regardless of current thread (back-compat for legacy callers
# and direct-put test paths).
_notifications_by_thread: dict[str, queue.Queue[AsyncTaskNotification]] = {}
_notifications_lock = threading.Lock()
_unrouted_queue: queue.Queue[AsyncTaskNotification] = queue.Queue()
# Public alias for the unrouted bucket — preserved so legacy tests and any
# external direct callers that did ``_notification_queue.put(...)`` keep
# working unchanged. New code should call ``_enqueue`` instead.
_notification_queue = _unrouted_queue


logger = logging.getLogger(__name__)


def _enqueue(notification: AsyncTaskNotification) -> None:
    """Route a notification to its origin-thread queue or the unrouted bucket."""
    tid = notification.origin_cli_thread_id
    if not tid:
        _unrouted_queue.put(notification)
        return
    with _notifications_lock:
        q = _notifications_by_thread.get(tid)
        if q is None:
            q = queue.Queue()
            _notifications_by_thread[tid] = q
    q.put(notification)


def enqueue_task_notification(notification: AsyncTaskNotification) -> None:
    """Route a completed-task notification onto the consumer queue.

    Thin wrapper over :func:`_enqueue` so the state reader can enqueue without
    reaching into the module's private symbols.
    """
    _enqueue(notification)


def enqueue_bg_process_notification(
    *,
    task_id: str,
    agent_name: str,
    status: str,
    prompt: str = "",
    origin_cli_thread_id: str | None = None,
    pid: int | None = None,
    started_at: str | None = None,
) -> None:
    """Build and enqueue a background-process notification (an exit, or an
    ``untracked`` process).

    Called by the ``bg_processes`` state reader
    (:func:`enqueue_bg_process_completions_from_state`) so it never constructs the
    ``AsyncTaskNotification`` itself — the ``kind="bg-process"`` tag and the UTC
    ``received_at`` timestamp are filled in here.
    """
    _enqueue(
        AsyncTaskNotification(
            task_id=task_id,
            agent_name=agent_name,
            status=status,
            received_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            prompt=prompt,
            kind="bg-process",
            origin_cli_thread_id=origin_cli_thread_id,
            pid=pid,
            started_at=started_at,
        )
    )


def has_pending_notifications(current_thread_id: str | None = None) -> bool:
    """Cheap predicate for poller idle paths — true iff there's anything to consume.

    If ``current_thread_id`` is given, only the matching thread queue and
    the unrouted bucket count. With no argument, only the unrouted bucket
    counts (legacy behavior).
    """
    if not _unrouted_queue.empty():
        return True
    if current_thread_id is None:
        return False
    with _notifications_lock:
        q = _notifications_by_thread.get(current_thread_id)
    return q is not None and not q.empty()


def pending_thread_ids() -> set[str]:
    """Return the set of thread_ids with pending routed notifications."""
    with _notifications_lock:
        return {tid for tid, q in _notifications_by_thread.items() if not q.empty()}


async def read_async_tasks_from_gateway(
    gateway: GraphGateway,
    target: GraphTarget,
    thread_id: str,
) -> AsyncTasksState | None:
    """Read task records and flag current runs already notified in this thread.

    Returns ``None`` when the read fails, so callers can distinguish a
    transient failure from a genuinely empty registry (``{}``). Display-side
    callers degrade with ``or {}``; the completion reader treats ``None``
    as "keep idle polling armed, retry next interval" - a failed read must
    never look like "no active tasks", or idle polling would disarm and a
    completion landing later would sit unsurfaced until the next turn
    boundary.
    """
    try:
        values = await gateway.get_state_values(target, thread_id)
    except Exception:
        return None
    values = values or {}
    tasks = values.get("async_tasks", {})
    notified = values.get("notified_async_runs", {})
    if not tasks or not notified:
        return tasks
    return {
        task_id: {**task, "completion_notified": True}
        if notified.get(task.get("run_id")) == task_id
        else task
        for task_id, task in tasks.items()
    }


async def runs_reported_by_turn(
    gateway: GraphGateway,
    target: GraphTarget,
    thread_id: str,
    *,
    since: str,
    announced: dict[str, str] | None,
) -> dict[str, str]:
    """Task ID to run ID of the sub-agent runs whose result this turn reports.

    They are the runs its notice announced (``announced``, run ID to task ID)
    and those a check in this turn, started at ``since``, first saw finished.
    """
    tasks = await read_async_tasks_from_gateway(gateway, target, thread_id)
    if tasks is None:
        logger.warning("Could not read the sub-agent tasks of thread %s", thread_id)
        return {task_id: run_id for run_id, task_id in (announced or {}).items()}
    return {
        task_id: run_id
        for task_id, task in tasks.items()
        if (run_id := task.get("run_id"))
        and (
            run_id in (announced or {})
            or (
                task.get("status") == "success"
                and not task.get("completion_notified")
                and task.get("last_updated_at", "") >= since
            )
        )
    }


# (task_id, run_id) pairs the reader has already enqueued a completion for.
# The persisted ``async_tasks[*].status`` lags the live run (it only advances
# when the agent calls ``check_async_task``), so without this a fast reader
# would re-enqueue the same completion every poll until the agent checks.
# Keyed on the run, not the task: ``update_async_task`` rotates ``run_id`` on
# the same ``task_id`` (the revision re-dispatches with
# ``multitask_strategy="interrupt"``), and the revision's completion must
# surface even when the original run's completion already notified — one
# reservation per run until the queued notice has had a chance to commit.
_reader_enqueued_task_ids: set[tuple[str, str]] = set()

# A missing checkpoint receipt allows one retry per run in this process.
_reader_released_task_ids: set[tuple[str, str]] = set()

# (task_id, run_id) pairs with a status read currently in flight, so
# concurrent reader invocations (idle tick racing a turn-boundary read)
# cannot both pass the enqueued-set check and double-enqueue the same
# completion. Keyed on the same pair as ``_reader_enqueued_task_ids`` so
# the claim covers the run the reader is actually about to poll.
_reader_in_flight: set[tuple[str, str]] = set()

# Idle-tick throttle state for ``enqueue_completions_from_state_throttled``:
# the last monotonic time the reader polled per thread_id, and whether that
# poll still saw an active (not-yet-terminal) task worth re-polling. The active
# flag is refreshed on EVERY reader call (turn-boundary and idle), so a freshly
# launched task re-arms idle polling and a fully-terminal registry lets idle
# ticks skip the state read entirely.
IDLE_READER_MIN_INTERVAL_SECONDS: Final = 3.0
_idle_reader_last_poll: dict[str | None, float] = {}
_idle_reader_active_seen: dict[str | None, bool] = {}


def release_async_notification_reservations(
    notified_async_runs: dict[str, str] | None, thread_id: str | None
) -> None:
    """Allow the reader to check for a missing receipt once more per run."""
    newly_released = {
        (task_id, run_id) for run_id, task_id in (notified_async_runs or {}).items()
    } - _reader_released_task_ids
    if not newly_released:
        return
    _reader_released_task_ids.update(newly_released)
    _reader_enqueued_task_ids.difference_update(newly_released)
    if thread_id is not None:
        _idle_reader_active_seen[thread_id] = True


async def _run_was_rotated(
    gateway: GraphGateway,
    target: GraphTarget,
    thread_id: str,
    task_id: str,
    run_id: str,
) -> bool:
    """True when the task's current ``run_id`` in state no longer matches ``run_id``.

    ``update_async_task`` interrupts the old run before it commits the record
    with the new ``run_id``. A poll that lands in that window reads the old
    ``run_id``, polls it, and gets ``interrupted`` for a task the user asked to
    keep going. A changed ``run_id`` on a fresh read means a rotation, not a
    completion, so the ``interrupted`` should be dropped.
    """
    registry = await read_async_tasks_from_gateway(gateway, target, thread_id)
    current = (registry or {}).get(task_id, {}).get("run_id")
    return bool(current) and current != run_id


async def enqueue_completions_from_state(
    gateway: GraphGateway,
    target: GraphTarget,
    thread_id: str,
) -> int:
    """Detect async-task completions from thread state and enqueue them.

    Read the ``async_tasks`` registry through the gateway and, for each task not
    already known terminal, ask the gateway for the live run status. Newly
    terminal tasks are enqueued onto the shared consumer queue, so
    ``consume_notifications`` handles dedup/batching/injection unchanged. Both
    reads go through the gateway, so it behaves identically on either backend.
    This is the sole async-task completion mechanism on both backends.

    Called at every turn/stream-close boundary and, throttled, on the idle poll
    tick (via :func:`enqueue_completions_from_state_throttled`). Best-effort
    throughout: a failed status read leaves the task for the next poll (treated
    as not-yet-terminal), and a failed *state* read re-arms the idle throttle
    unconditionally — preserving a prior "disarmed" observation would silence
    idle polling for a task launched after the last successful all-terminal
    read, leaving its completion unsurfaced until the next turn boundary.

    Returns the number of still-active tasks (non-terminal, or not yet
    pollable / transiently unread) seen this pass — used to arm/disarm the idle
    throttle so idle polling stops once every launched task is terminal.
    """
    registry = await read_async_tasks_from_gateway(gateway, target, thread_id)
    if registry is None:
        # Failed read - NOT an empty registry. RE-ARM the idle throttle
        # unconditionally: preserving a prior "disarmed" observation would
        # silence idle polling for a task launched after the last successful
        # read saw everything terminal - its completion would then sit
        # unsurfaced until the next turn boundary. Arming costs one state
        # read per idle interval and self-corrects on the first successful
        # read (it re-disarms when the registry is genuinely all-terminal).
        _idle_reader_active_seen[thread_id] = True
        return 1
    still_active = 0
    for task_id, task in registry.items():
        if task.get("completion_notified") or task.get("status") in TERMINAL_STATUSES:
            # Either the notice was delivered or a check tool saw the result.
            continue
        run_id = task.get("run_id")
        if not run_id:
            # Mid-launch: no run to poll yet, but it may gain one — keep idle
            # polling armed so we don't stop before the run exists.
            still_active += 1
            continue
        run_key = (task_id, run_id)
        if run_key in _reader_enqueued_task_ids or run_key in _reader_in_flight:
            continue
        # Reserve before the await so a concurrent reader invocation (idle
        # tick racing a turn-boundary read) cannot double-enqueue.
        _reader_in_flight.add(run_key)
        try:
            # task_id == the sub-agent thread_id (deepagents keys the registry by it).
            try:
                status = await gateway.get_run_status(target, task_id, run_id)
            except Exception:
                still_active += 1  # server unavailable / transient — retry next poll
                continue
            if status not in TERMINAL_STATUSES:
                still_active += 1
                continue
            if status == "interrupted" and await _run_was_rotated(
                gateway, target, thread_id, task_id, run_id
            ):
                # A revision rotated the run mid-poll; the interrupt is the old
                # run being replaced, not a completion. Keep polling armed so
                # the new run's completion surfaces under its own run_key.
                still_active += 1
                continue
            enqueue_task_notification(
                AsyncTaskNotification(
                    task_id=task_id,
                    agent_name=task.get("agent_name", ""),
                    status=status,
                    received_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    prompt=str(task.get("description", "")),
                    origin_cli_thread_id=thread_id,
                    run_id=run_id,
                )
            )
            _reader_enqueued_task_ids.add(run_key)
        finally:
            _reader_in_flight.discard(run_key)
    _idle_reader_active_seen[thread_id] = still_active > 0
    return still_active


async def _run_throttled_reader(
    reader,
    gateway: GraphGateway,
    target: GraphTarget,
    thread_id: str,
    *,
    min_interval_s: float,
    last_poll: dict[str | None, float],
    active_seen: dict[str | None, bool],
) -> None:
    """Idle-tick throttle shared by the async-task and bg-process readers.

    Runs ``reader`` at most once per ``min_interval_s`` per thread, and skips
    entirely once the last poll saw nothing active — a turn-boundary reader call
    re-arms it. ``reader`` sets ``active_seen[thread_id]`` itself. This bounds the
    idle state read (an HTTP round-trip on the server backend) to zero when
    nothing is pending, and to one poll per interval while work is in flight.
    Default-arm (``active_seen.get(..., True)``) so a thread with no prior
    observation still polls once, then disarms itself.
    """
    now = time.monotonic()
    last = last_poll.get(thread_id)
    if last is not None and (now - last) < min_interval_s:
        return
    if not active_seen.get(thread_id, True):
        return
    last_poll[thread_id] = now
    await reader(gateway, target, thread_id)


async def enqueue_completions_from_state_throttled(
    gateway: GraphGateway,
    target: GraphTarget,
    thread_id: str,
    *,
    min_interval_s: float = IDLE_READER_MIN_INTERVAL_SECONDS,
) -> None:
    """Idle-poll counterpart to :func:`enqueue_completions_from_state`."""
    await _run_throttled_reader(
        enqueue_completions_from_state,
        gateway,
        target,
        thread_id,
        min_interval_s=min_interval_s,
        last_poll=_idle_reader_last_poll,
        active_seen=_idle_reader_active_seen,
    )


# --- Background-process reader (mirror of the async-task reader above) --------
# Process ids the bg-process reader has already surfaced an exit for. The mirrored
# ``bg_processes[*].status`` goes terminal when a tool observes the exit or a
# notification turn records it. This set keeps one enqueue per CLI process,
# whether or not that turn completes.
_reader_enqueued_process_ids: set[str] = set()
# Process ids a reader invocation is currently awaiting a status for. The
# idle tick and a turn-boundary read can interleave at the status await;
# without this reservation both would observe the same terminal status and
# enqueue the completion twice.
_bg_reader_in_flight: set[str] = set()
# Process ids whose ``untracked`` mark failed to write at least once.
_bg_mark_failed_ids: set[str] = set()
_bg_idle_reader_last_poll: dict[str | None, float] = {}
_bg_idle_reader_active_seen: dict[str | None, bool] = {}

UNTRACKED_STATUS: Final = "untracked"
"""``bg_processes[*].status`` of a process its registry no longer has.

The reader writes it into thread state when it reports the process, so a later
EvoSci process that resumes the thread does not report it again. It still polls
a marked process until its status is unknown, or terminal and so reported.
"""

UNTRACKED_HINT: Final = (
    "(untracked: the process that tracked this background process restarted or "
    "cannot be reached, so check_process no longer knows it and its exit will not "
    "be reported. It may still be running. The pid may have been reused: confirm "
    "it against the command and started_at above. The pid is the shell that ran "
    "the command, or the command itself; processes the command started have other "
    "pids and can outlive it. On Windows it is a Windows pid: Git Bash lists it "
    "with `ps -W`, not `ps`. Its output log is .bg_processes/<task_id>.log in the "
    "folder it ran in.)"
)
"""Closing line of a synthetic message that reports an ``untracked`` process."""


async def read_bg_processes_from_gateway(
    gateway: GraphGateway,
    target: GraphTarget,
    thread_id: str,
) -> dict[str, dict] | None:
    """Read the ``bg_processes`` state channel through the active graph gateway.

    Returns ``None`` when the read fails, so the reader can distinguish a
    transient failure from a genuinely empty registry (``{}``) — mirroring
    :func:`read_async_tasks_from_gateway`. Also normalizes a successful
    ``None`` values read (a thread with no checkpoint yet) to ``{}`` before
    the channel access.
    """
    try:
        values = await gateway.get_state_values(target, thread_id)
    except Exception:
        return None
    values = values or {}
    return values.get("bg_processes", {})


async def _mark_untracked(
    gateway: GraphGateway,
    target: GraphTarget,
    thread_id: str,
    process_id: str,
) -> Literal["marked", "retry", "never"]:
    """Write ``status: "untracked"`` into the thread's record of ``process_id``.

    Returns ``"never"`` for a legacy (non-UUID) thread on the server backend:
    the gateway refuses every write and every run on it, so neither the mark
    nor the agent turn a notice starts can happen. Also returns ``"never"`` when
    the snapshot's record is already ``untracked``: another EvoSci process
    marked it since the poll read it and reports it itself.

    Returns ``"retry"`` when the mark cannot be written yet, so the caller
    retries on a later poll and reports the process only once the mark is in
    state:

    - the thread has pending tasks (``next``) or task writes not yet committed
      (``tasks``, left by a kill before the step checkpoint): a state write
      drops a pending interrupt and those writes, so the thread is left alone
      until the user answers it or the next run commits them;
    - the record in the snapshot is already terminal (or gone): the next poll
      skips it, so nothing is retried;
    - the write fails: the server refuses ``update_state`` while a run is in
      flight on the thread (409).

    The mark is built from the snapshot's record, not the one read at the top
    of the poll, so a terminal status stored since is not overwritten. In
    the gap between the snapshot and the write, the channel's reducer keeps a
    terminal status over this mark.

    ``as_node`` is left to the graph, which infers the node that ran last. An
    ``__end__`` clear counts the tasks it drops as run, and a closed approval and
    the recovery after a failed run both end with one, so a mark right after
    them leaves a step pending. It is cleared unless a pause has appeared since,
    so the server does not show the thread as interrupted until its next run.

    An in-process run has no in-flight check, and the idle reader does not hold
    the turn lock: a run that starts between the snapshot and the write builds
    its next checkpoint without the mark, so a later EvoSci process reports the
    process once more. The clear has the same window: a run that starts before
    it and fails or is cut before its next checkpoint is left with its step
    cleared.
    """
    from ..gateway.composite import LegacyThreadServerExecutionError
    from ..stream.events import (
        _snapshot_has_pending_interrupt,
        _snapshot_needs_recovery,
    )

    try:
        snapshot = await gateway.get_state_snapshot(target, thread_id)
        if _snapshot_needs_recovery(snapshot):
            return "retry"
        # The record read at the top of the poll may be stale by now: another
        # EvoSci process that tracks the process may have stored its exit.
        current = ((snapshot.values or {}).get("bg_processes") or {}).get(process_id)
        if not current or current.get("status") in TERMINAL_STATUSES:
            return "retry"  # the next poll skips it as terminal
        if current.get("status") == UNTRACKED_STATUS:
            return "never"  # marked and reported by another EvoSci process
        await gateway.update_state_values(
            target,
            thread_id,
            {"bg_processes": {process_id: {**current, "status": UNTRACKED_STATUS}}},
        )
    except LegacyThreadServerExecutionError:
        logger.debug(
            "Background process %s is not tracked, but thread %s is a legacy "
            "thread the server backend cannot write; not reporting it",
            process_id,
            thread_id,
        )
        return "never"
    except Exception:
        # The first failure per process is a WARNING: a write that never
        # succeeds would otherwise keep the notice back with no trail.
        log = logger.debug if process_id in _bg_mark_failed_ids else logger.warning
        _bg_mark_failed_ids.add(process_id)
        log(
            "Could not mark background process %s untracked; it is reported "
            "once a later poll writes the mark",
            process_id,
            exc_info=True,
        )
        return "retry"
    _bg_mark_failed_ids.discard(process_id)
    try:
        written = await gateway.get_state_snapshot(target, thread_id)
        if written.next and not _snapshot_has_pending_interrupt(written):
            await gateway.update_state_values(
                target, thread_id, None, as_node="__end__"
            )
    except Exception:
        logger.debug(
            "Could not clear the step the untracked mark left on thread %s",
            thread_id,
            exc_info=True,
        )
    return "marked"


async def enqueue_bg_process_completions_from_state(
    gateway: GraphGateway,
    target: GraphTarget,
    thread_id: str,
) -> int:
    """Detect background-process exits from thread state and enqueue them.

    Mirror of :func:`enqueue_completions_from_state` for OS background processes.
    Reads the ``bg_processes`` registry the middleware mirrors into state and, for
    each process not already surfaced and not terminal-in-state (a terminal state
    means a tool or notification turn already recorded the exit — nothing to
    proactively surface, which is the state-based dedup), polls
    ``gateway.get_process_status``. Newly-terminal processes are enqueued as
    ``kind="bg-process"`` notifications via the shared queue. A process no
    registry this EvoSci process can ask has is marked ``untracked`` in state
    (:func:`_mark_untracked`) and then reported with that status; a marked
    record is still polled until its status is unknown or terminal, so a
    terminal status wins over the mark. Returns the still-active count for the
    idle throttle.
    """
    registry = await read_bg_processes_from_gateway(gateway, target, thread_id)
    if registry is None:
        # Failed read - NOT an empty registry. RE-ARM the idle throttle
        # unconditionally, mirroring the async-task reader: preserving a
        # prior "disarmed" observation would silence idle polling for a
        # process launched after the last successful read saw everything
        # terminal - its exit would then sit unsurfaced until the next turn
        # boundary. Arming costs one state read per idle interval and
        # self-corrects on the first successful read (it re-disarms when the
        # registry is genuinely all-terminal).
        _bg_idle_reader_active_seen[thread_id] = True
        return 1
    still_active = 0
    for process_id, record in registry.items():
        if (
            process_id in _reader_enqueued_process_ids
            or process_id in _bg_reader_in_flight
        ):
            continue
        if record.get("status") in TERMINAL_STATUSES:
            continue
        # Reserve before the await so a concurrent reader invocation (idle
        # tick racing a turn-boundary read) cannot double-enqueue this exit.
        _bg_reader_in_flight.add(process_id)
        try:
            try:
                status = await gateway.get_process_status(target, thread_id, process_id)
            except Exception:
                still_active += 1  # gateway unavailable / transient — retry next poll
                continue
            if status == "unknown":
                # No registry this EvoSci process can ask has the process: the
                # process holding it restarted, or the dev server cannot be
                # reached. Its exit is unknowable here and it may still be
                # running. A record already marked was reported once; stay
                # silent. The mark is not trusted further than that: on the
                # local backend another EvoSci process on the same thread may
                # still track the process, and its terminal status still wins.
                if record.get("status") == UNTRACKED_STATUS:
                    _reader_enqueued_process_ids.add(process_id)
                    continue
                result = await _mark_untracked(gateway, target, thread_id, process_id)
                if result == "never":
                    _reader_enqueued_process_ids.add(process_id)  # silent drop
                    continue
                if result == "retry":
                    still_active += 1  # not writable yet — retry next poll
                    continue
                enqueue_bg_process_notification(
                    task_id=process_id,
                    agent_name=record.get("name", ""),
                    status=UNTRACKED_STATUS,
                    prompt=record.get("command", ""),
                    origin_cli_thread_id=record.get("origin_thread_id") or thread_id,
                    pid=record.get("pid"),
                    started_at=record.get("started_at"),
                )
                _reader_enqueued_process_ids.add(process_id)
                continue
            if status not in TERMINAL_STATUSES:
                still_active += 1
                continue
            enqueue_bg_process_notification(
                task_id=process_id,
                agent_name=record.get("name", ""),
                status=status,
                prompt=record.get("command", ""),
                origin_cli_thread_id=record.get("origin_thread_id") or thread_id,
            )
            _reader_enqueued_process_ids.add(process_id)
        finally:
            _bg_reader_in_flight.discard(process_id)
    _bg_idle_reader_active_seen[thread_id] = still_active > 0
    return still_active


async def enqueue_bg_process_completions_from_state_throttled(
    gateway: GraphGateway,
    target: GraphTarget,
    thread_id: str,
    *,
    min_interval_s: float = IDLE_READER_MIN_INTERVAL_SECONDS,
) -> None:
    """Idle-poll counterpart to :func:`enqueue_bg_process_completions_from_state`."""
    await _run_throttled_reader(
        enqueue_bg_process_completions_from_state,
        gateway,
        target,
        thread_id,
        min_interval_s=min_interval_s,
        last_poll=_bg_idle_reader_last_poll,
        active_seen=_bg_idle_reader_active_seen,
    )


def _drain_one_queue(q: queue.Queue) -> list[AsyncTaskNotification]:
    items: list[AsyncTaskNotification] = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            return items


def drain_notifications(
    current_thread_id: str | None = None,
) -> list[AsyncTaskNotification]:
    """Pull pending notifications off the queue (non-blocking).

    With ``current_thread_id``: drains the matching per-thread queue plus
    the unrouted bucket. Without it: drains EVERY queue (legacy behavior;
    used by tests and diagnostics).
    """
    if current_thread_id is None:
        items: list[AsyncTaskNotification] = _drain_one_queue(_unrouted_queue)
        with _notifications_lock:
            queues = list(_notifications_by_thread.values())
        for q in queues:
            items.extend(_drain_one_queue(q))
        return items

    items = _drain_one_queue(_unrouted_queue)
    with _notifications_lock:
        q = _notifications_by_thread.get(current_thread_id)
    if q is not None:
        items.extend(_drain_one_queue(q))
    return items


def dedup_notifications(
    notifs: list[AsyncTaskNotification],
    async_tasks: AsyncTasksState | None,
    *,
    bg_processes: dict[str, dict] | None = None,
) -> list[AsyncTaskNotification]:
    """Filter notifications the thread already records as seen.

    Async tasks can already have a delivery receipt or a recorded status check.
    Background processes use a terminal thread record or a local observation.
    An ``untracked`` mark alone does not suppress a notice: the reader stores
    that mark before enqueueing its first delivery.
    """
    from .. import background  # cli -> core import; lazy to avoid import-order issues

    async_tasks = async_tasks or {}
    bg_processes = bg_processes or {}
    survivors: list[AsyncTaskNotification] = []
    for n in notifs:
        if n.kind == "bg-process":
            # Skip an exit this thread already records as terminal (a check from
            # any client, or an earlier notice turn), or one this process's
            # registry shows was checked from the launching thread. A
            # server-owned process is absent from that registry.
            if bg_processes.get(n.task_id, {}).get("status") in TERMINAL_STATUSES or (
                background.was_observed_done(n.task_id, n.origin_cli_thread_id)
            ):
                logger.debug("Dedup: skipping shell notification for %s", n.task_id)
                continue
            survivors.append(n)
            continue
        task = async_tasks.get(n.task_id)
        if n.run_id and task and task.get("run_id"):
            # The queued completion may have already been delivered or the
            # task may have been revised while the notification waited.
            if task["run_id"] != n.run_id or task.get("completion_notified"):
                continue
        if (
            task
            and task.get("status") in TERMINAL_STATUSES
            and task.get("last_checked_at", "") >= task.get("last_updated_at", "")
            and task.get("last_checked_at", "") != ""
        ):
            logger.debug(
                "Dedup: skipping notification for already-checked task %s", n.task_id
            )
            continue
        survivors.append(n)
    return survivors


def _render_notification_group(
    notifs: list[AsyncTaskNotification], title: str, label: str
) -> list[tuple[str, str]]:
    """Render one group of notifications inside a titled open-right frame.

    Open-right compact frame; bottom matches the top's width:
        ╭──  ✦ Agent Teams ✦  ────
             ✔ writing  Task: ...  success
        ╰─────────────────────────
    """
    top_divider = "╭──" + title + "────"  # 4 dashes on the right (2x of left)
    bottom_divider = "╰" + "─" * (len(top_divider) - 1)
    lines: list[tuple[str, str]] = [(top_divider, "dim")]
    for n in notifs:
        # `writing-agent` → `writing`.
        name = n.agent_name.removesuffix("-agent")
        if n.status == "success":
            icon, color = "✔", "#e67e22"  # carrot orange (CSS hex; Rich+Textual)
        elif n.status == "error":
            icon, color = "✗", "red"
        else:  # cancelled, timeout, interrupted, untracked
            icon, color = "⚠", "yellow"
        # Collapse newlines, truncate prompt/command preview to 60 chars.
        prompt_preview = (n.prompt or "").replace("\n", " ").strip()
        if len(prompt_preview) > 60:
            prompt_preview = prompt_preview[:60] + "…"
        if prompt_preview:
            text = f"     {icon} {name:18s}  {label}: {prompt_preview}  {n.status}"
        else:
            # Fallback: short task_id when no prompt is available
            short_tid = (
                f"{n.task_id[:8]}…{n.task_id[-4:]}"
                if len(n.task_id) > 12
                else n.task_id
            )
            text = f"     {icon} {name:18s}  ({short_tid})  {n.status}"
        lines.append((text, color))
    lines.append((bottom_divider, "dim"))
    return lines


def format_notification_lines(
    notifs: list[AsyncTaskNotification],
) -> list[tuple[str, str]]:
    """Render notifications as compact tool-result-style lines for screen display.

    Async sub-agents and background processes get SEPARATE titled frames so a shell
    background process is never mislabeled as an "Agent Team". Returns (text, rich_style)
    tuples. The LLM still receives the full ``format_batch_message`` text; this is purely
    the visual representation for the human operator.
    """
    if not notifs:
        return []
    tasks = [n for n in notifs if n.kind == "agent"]
    shell = [n for n in notifs if n.kind == "bg-process"]
    unknown = [n for n in notifs if n.kind not in {"agent", "bg-process"}]
    lines: list[tuple[str, str]] = []
    if tasks:
        lines += _render_notification_group(tasks, " ✦ Agent Teams ✦ ", "Task")
    if shell:
        lines += _render_notification_group(shell, " ✦ Background ✦ ", "Cmd")
    if unknown:
        # Fallback so a future kind is never silently dropped from the display.
        lines += _render_notification_group(unknown, " ✦ Updates ✦ ", "Task")
    return lines


def format_batch_message(notifs: list[AsyncTaskNotification]) -> str:
    """Compose the synthetic user message that wakes the supervisor.

    Each task is rendered as a compact JSON object (one per line) so the LLM
    can reliably parse agent name, status, and task_id without ambiguity.
    ``ensure_ascii=False`` lets non-ASCII agent names pass through unchanged.
    Visual decoration lives in ``format_notification_lines``.
    """
    if not notifs:
        return ""
    lines = ["[Async tasks update]"]
    for n in notifs:
        entry = {
            "agent": n.agent_name,
            "kind": n.kind,
            "status": n.status,
            "task_id": n.task_id,
        }
        if n.pid is not None:
            entry["pid"] = n.pid
        if n.status == UNTRACKED_STATUS:
            # What the hint asks the agent to confirm the pid against.
            entry["command"] = n.prompt
            if n.started_at:
                entry["started_at"] = n.started_at
        lines.append(json.dumps(entry, ensure_ascii=False))
    # An untracked process has nothing to fetch: check_process no longer knows it.
    fetchable = [n for n in notifs if n.status != UNTRACKED_STATUS]
    if fetchable:
        # bg-process is inspected with check_process; sub-agents with check_async_task.
        hints: list[str] = []
        if any(n.kind == "agent" for n in fetchable):
            hints.append("check_async_task (sub-agents)")
        if any(n.kind == "bg-process" for n in fetchable):
            hints.append("check_process (background processes)")
        # Fallback when a batch has only unrecognized kinds (hints empty).
        hint_text = " or ".join(hints) if hints else "the appropriate status tool"
        lines.append(
            f"(Signal only — fetch full result via {hint_text} if relevant to "
            "the current step, else acknowledge & continue.)"
        )
    if len(fetchable) < len(notifs):
        lines.append(UNTRACKED_HINT)
    return "\n".join(lines)


# Brief grace window after the last drain: catch one final burst of arrivals
NOTIFICATION_BATCH_GRACE_SECONDS = 0.3


class RunMessage(Protocol):
    def __call__(
        self,
        text: str,
        notifs: list[AsyncTaskNotification],
        *,
        bg_processes: dict[str, dict] | None = None,
        notified_async_runs: dict[str, str] | None = None,
    ) -> Awaitable[None]: ...


async def consume_notifications(
    run_message: RunMessage,
    read_async_tasks_state: Callable[[], Awaitable[AsyncTasksState]],
    current_thread_id: str | None = None,
    *,
    read_bg_processes_state: Callable[[], Awaitable[dict[str, dict] | None]]
    | None = None,
) -> None:
    """Drain queue, dedup, batch, and inject as a synthetic user message.

    Args:
        run_message: async callable receiving (llm_text, notifs_list).
            ``llm_text`` is the full structured message for the LLM
            (from ``format_batch_message``).  ``notifs_list`` is the
            survivors list so callers can render per-task visual lines
            without re-parsing the text. ``bg_processes`` holds the records to
            checkpoint with the message, or ``None`` when none needs a mark.
        read_async_tasks_state: async callable returning current ``async_tasks``
                                from the agent's state for dedup.
        read_bg_processes_state: optional reader of ``bg_processes``, for dedup
            and for the records to mark; ``None`` or a failed read marks nothing.
        current_thread_id: the active CLI thread id. When given, only
            notifications whose ``origin_cli_thread_id`` matches (or that
            were enqueued unrouted) are drained — notifications belonging
            to other threads stay queued and naturally drain on the next
            poller tick after the user ``/resume``s back into them. When
            omitted (legacy callers / tests), every queue drains.
    """
    notifs = drain_notifications(current_thread_id)
    if not notifs:
        return
    # Brief fixed grace to catch reader enqueues arriving just before this tick,
    # so co-completing tasks batch into a single agent turn.
    await asyncio.sleep(NOTIFICATION_BATCH_GRACE_SECONDS)
    notifs.extend(drain_notifications(current_thread_id))

    try:
        async_tasks = await read_async_tasks_state()
    except Exception:
        logger.warning("Failed to read async_tasks state for dedup", exc_info=True)
        async_tasks = {}

    bg_processes = None
    if read_bg_processes_state is not None and any(
        n.kind == "bg-process" for n in notifs
    ):
        try:
            bg_processes = await read_bg_processes_state()
        except Exception:
            logger.warning("Failed to read bg_processes state for dedup", exc_info=True)

    survivors = dedup_notifications(notifs, async_tasks, bg_processes=bg_processes)
    if not survivors:
        logger.info(
            "All %d notifications deduped (already known to agent)", len(notifs)
        )
        return

    text = format_batch_message(survivors)
    marks = {
        n.task_id: {**bg_processes[n.task_id], "status": n.status}
        for n in survivors
        if n.kind == "bg-process"
        and n.status in TERMINAL_STATUSES
        and bg_processes is not None
        and n.task_id in bg_processes
    }
    notified = {
        n.run_id: n.task_id for n in survivors if n.kind == "agent" and n.run_id
    }
    try:
        await run_message(
            text,
            survivors,
            bg_processes=marks or None,
            notified_async_runs=notified or None,
        )
    except (Exception, asyncio.CancelledError):
        release_async_notification_reservations(notified, current_thread_id)
        raise
