"""Stream event generator and the translation of a run's stream into UI events."""

import asyncio
import base64
import json
import mimetypes
import ntpath
import os
from collections.abc import AsyncGenerator, Iterable, Iterator, Mapping
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ToolMessage,
    convert_to_messages,
    messages_from_dict,
)
from langchain_core.messages.ai import add_ai_message_chunks
from langchain_core.messages.tool import ToolCall, ToolCallChunk
from langgraph.graph import END
from langgraph.types import Command, Interrupt

from ..memory.worker_activity import clear_completed_memory_activity_counts
from ..middleware.message_timestamp import created_at_now, with_created_at
from ..middleware.tool_history_repair import (
    _INTERRUPTED_RESULT as _INTERRUPTED_TOOL_RESULT,
)
from ..paths import file_tool_path
from .emitter import StreamEventEmitter
from .state import paragraph_break
from .summarization import (
    _extract_summary_message_text,
    _find_summarization_event_payload,
    _summarization_event_signature,
)
from .tool_results import (
    _as_tool_message,
    _command_tool_message,
    _extract_tool_content,
    is_file_change,
)
from .utils import tool_result_succeeded

if TYPE_CHECKING:
    from ..backends import ParkedCloseReason
    from ..middleware.events import MiddlewareEventSink
from .payloads import (
    RawMap,
    _as_raw_map,
    _strip_legacy_thinking_tags,
    _text_from_content,
    _thinking_and_text,
    _usage_counts,
)

UserMessageContent: TypeAlias = str | list[dict[str, object]]
GraphRunInput: TypeAlias = str | Command
LangGraphStreamInput: TypeAlias = dict[str, object] | Command
_STREAM_MODES = ["messages", "tools", "tasks", "updates", "custom"]
_INTERRUPT_CHECKPOINT_WAIT_SECONDS = 5.0
_INTERRUPT_CHECKPOINT_POLL_SECONDS = 0.05


def _snapshot_has_pending_interrupt(snapshot: Any) -> bool:
    """True if the graph is parked at a genuine human-in-the-loop interrupt.

    A non-empty ``next`` alone can't distinguish "crashed mid-node" from
    "legitimately waiting at ``interrupt()`` for a ``Command(resume=...)``".
    The presence of pending interrupts — surfaced both on the snapshot and on
    its tasks — is what tells them apart.
    """
    if getattr(snapshot, "interrupts", None):
        return True
    for task in getattr(snapshot, "tasks", None) or ():
        if getattr(task, "interrupts", None):
            return True
    return False


def _snapshot_interrupt_ids(snapshot: Any) -> set[str]:
    """Return interrupt IDs currently persisted at the root or task level.

    The server gateway's snapshot keeps each interrupt as the SDK's dict.
    """
    if snapshot is None:
        return set()
    interrupts = list(getattr(snapshot, "interrupts", None) or ())
    for task in getattr(snapshot, "tasks", None) or ():
        interrupts.extend(getattr(task, "interrupts", None) or ())
    return {
        str(interrupt_id)
        for interrupt in interrupts
        if (
            interrupt_id := interrupt.get("id")
            if isinstance(interrupt, Mapping)
            else getattr(interrupt, "id", None)
        )
        is not None
    }


async def _wait_for_checkpointed_interrupt(
    agent: Any, config: dict[str, Any], interrupt_id: str
) -> None:
    """Wait for an emitted interrupt to become visible in its checkpoint."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _INTERRUPT_CHECKPOINT_WAIT_SECONDS
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            return
        try:
            snapshot = await asyncio.wait_for(
                agent.aget_state(config), timeout=remaining
            )
        except Exception:
            return
        if str(interrupt_id) in _snapshot_interrupt_ids(snapshot):
            return
        if snapshot is None:
            return
        remaining = deadline - loop.time()
        if remaining <= 0:
            return
        await asyncio.sleep(min(_INTERRUPT_CHECKPOINT_POLL_SECONDS, remaining))


def _snapshot_needs_recovery(snapshot: Any) -> bool:
    """True if the checkpoint has unfinished work or uncommitted task writes.

    LangGraph computes ``next`` as the tasks that have not yet produced
    writes. A SIGKILL between ``put_writes`` and ``put_checkpoint`` can
    leave every tool call finished (so ``next`` is empty) while
    ``snapshot.tasks`` still holds those tools with their pending results.
    A completed turn has both ``next`` and ``tasks`` empty.
    """
    if snapshot is None:
        return False
    return bool(getattr(snapshot, "next", None) or getattr(snapshot, "tasks", None))


class _GatewayCheckpointOps:
    """Compiled-graph state ops backed by a GraphGateway.

    ``_recover_interrupted_graph_state`` talks to ``aget_state`` /
    ``aupdate_state``. HITL close and the server gateway's failed-turn repair
    have a gateway, and after #470 ``GraphTarget.local_graph`` may be None;
    this adapter is the seam so recovery does not reach into the in-process
    graph. State read through the server holds messages as dicts.
    """

    def __init__(self, gateway: Any, target: Any, thread_id: str) -> None:
        self._gateway = gateway
        self._target = target
        self._thread_id = thread_id

    async def aget_state(self, _config: dict[str, Any]) -> Any:
        return await self._gateway.get_state_snapshot(self._target, self._thread_id)

    async def aupdate_state(
        self,
        _config: dict[str, Any],
        values: dict[str, Any] | None,
        as_node: str | None = None,
    ) -> None:
        await self._gateway.update_state_values(
            self._target,
            self._thread_id,
            values,
            as_node=as_node,
        )


# Where the root graph parks while a gated call waits for approval: nothing of
# that batch has run yet. Any other position means tools were running.
_HITL_PARK_NODE = "HumanInTheLoopMiddleware.after_model"


def _one_line(value: Any, limit: int = 200) -> str:
    """*value* as one bounded log line (a server refusal embeds the run payload)."""
    return " ".join(str(value).split())[:limit]


def _every_call_answered(snapshot: Any) -> bool:
    """Whether no call of the last AI message lacks a result (unreadable: no)."""
    from ..backends import _unanswered_calls

    values = getattr(snapshot, "values", None) or {}
    return _unanswered_calls(list(values.get("messages") or [])) == []


def _interrupted_dangling_patch(messages: list) -> list[ToolMessage]:
    """Synthetic error results for tool calls still unanswered in *messages*.

    State read through the Threads API holds messages as dicts.
    """
    messages = list(convert_to_messages(messages))
    answered_ids = {
        m.tool_call_id
        for m in messages
        if getattr(m, "type", None) == "tool" and getattr(m, "tool_call_id", None)
    }
    return [
        ToolMessage(
            content=_INTERRUPTED_TOOL_RESULT,
            tool_call_id=call["id"],
            name=call.get("name") or "unknown",
            status="error",
        )
        for m in messages
        if isinstance(m, AIMessage)
        for call in (
            *m.tool_calls,
            # ``convert_to_messages`` leaves a dict's ``invalid_tool_calls``
            # in ``additional_kwargs``.
            *(
                m.invalid_tool_calls
                or m.additional_kwargs.get("invalid_tool_calls")
                or ()
            ),
        )
        if call.get("id") and call["id"] not in answered_ids
    ]


async def _recover_interrupted_graph_state(
    agent: Any,
    config: dict[str, Any],
    snapshot: Any | None = None,
    *,
    close_interrupts: bool = False,
    close_reason: "ParkedCloseReason" = "round_limit",
) -> bool:
    """Close out a run that ended mid-step so the next turn starts fresh.

    A cancelled (Ctrl+C / ``/stop``), crashed, or hard-killed run can leave the
    LangGraph checkpoint in two kinds of trouble:

    1. Pending tasks: ``next`` stays parked on the interrupted node. New
       input makes LangGraph discard those tasks, along with the results of
       any tool call in the batch that had already finished. ``next`` is
       computed as the tasks without writes, so a SIGKILL between
       ``put_writes`` and ``put_checkpoint`` can leave ``next`` empty while
       ``snapshot.tasks`` still holds the finished tools; recovery has to
       look at both.
    2. Dangling tool calls: the assistant message that dispatched the tools was
       committed, but its results never were. deepagents'
       ``PatchToolCallsMiddleware`` then closes each dangling call with "was
       cancelled - another message came in before it could be completed" and
       rewrites the whole messages channel — which re-broadcasts every
       historical tool call to the UI and actively invites the model to
       re-issue the entire interrupted batch, re-applying real side effects.

    Recovery commits the turn as finished via ``aupdate_state(config, None,
    as_node=END)`` — which also lands the pending writes of tool calls that
    did finish, so they keep their real results — and synthesizes an honest
    ``ToolMessage`` for every still-dangling call (telling the model the run
    was interrupted and side effects may already have partially applied),
    leaving ``next`` empty and a self-consistent history the next turn can
    build on normally. Channel values (message history) are otherwise
    preserved.

    The dangling-call patch is computed from the state re-read after the
    first END, the same view the verify step sees, so the patch and the
    final checkpoint agree on which calls are still unanswered.

    Critically, the default path only runs when the stuck state is *not* a
    legitimate human-in-the-loop interrupt. The agent pauses via
    ``interrupt()`` / ``Command(resume=...)`` for ask-user flows, which also
    leaves ``next`` non-empty; clearing those would silently discard a pending
    question the user still needs to answer.
    ``_snapshot_has_pending_interrupt`` distinguishes the two.

    Pass ``close_interrupts=True`` to close a genuine HITL/ask_user pause
    anyway (the turn ended there: declined, unanswered, or out of rounds).
    Synthetic results are then worded for ``close_reason`` and for whether
    the graph had stopped before any tool of the batch ran. The checkpoint
    is verified empty of pending tasks and interrupts, and every call of the
    last AI message must have a result: a close that stopped half-way is
    reported, not repaired.

    ``agent`` is any object with ``aget_state`` / ``aupdate_state`` — the
    compiled graph on the crash-recovery path and at a served graph's run
    entry, or ``_GatewayCheckpointOps`` when HITL close or the server
    gateway's failed-turn repair drives recovery through ``GraphGateway``.

    Returns:
        ``True`` when the thread is safe to run: it was already clean, it is
        parked at a genuine human-in-the-loop interrupt (left untouched,
        unless ``close_interrupts``), or recovery completed and the
        checkpoint verified clean. ``False`` when the checkpoint may still
        be stuck — recovery failed or could not be verified. The next run is
        still safe to start: LangGraph discards the stale tasks and
        deepagents closes the dangling calls, with the "was cancelled"
        wording this recovery exists to avoid.

    Best-effort: any failure is logged and swallowed so it never shadows the
    original exception or cancellation that triggered recovery — the return
    value is how callers learn the outcome. HITL budget close raises when
    this returns ``False``.
    """
    import logging

    _log = logging.getLogger(__name__)
    try:
        if snapshot is None:
            snapshot = await agent.aget_state(config)
        if not snapshot:
            return True
        parked = _snapshot_has_pending_interrupt(snapshot)
        if parked and not close_interrupts:
            _log.debug(
                "Leaving interrupted graph state intact for thread %s: "
                "pending human-in-the-loop interrupt (next=%s)",
                config.get("configurable", {}).get("thread_id", "?"),
                snapshot.next,
            )
            return True
        # Only act when the graph is genuinely stuck: non-empty next, or
        # tasks whose writes never made it into a checkpoint. A HITL close
        # also proceeds when the pause is parked even if ``next`` is empty.
        if not _snapshot_needs_recovery(snapshot) and not (close_interrupts and parked):
            if close_interrupts and not _every_call_answered(snapshot):
                _log.warning(
                    "Thread %s has nothing pending but a tool call without a "
                    "result; an earlier close did not finish",
                    config.get("configurable", {}).get("thread_id", "?"),
                )
                return False
            return True

        stuck_at = snapshot.next or tuple(
            t.name for t in (getattr(snapshot, "tasks", None) or ())
        )
        # Clear first: it commits the pending writes of calls that did finish.
        # Patching first would reuse a finished task's id and lose the patch.
        await agent.aupdate_state(config, None, as_node=END)
        after = await agent.aget_state(config)
        values = getattr(after, "values", None) or {}
        messages = values.get("messages") or []
        if close_interrupts:
            from ..backends import abandoned_tool_messages

            patch = abandoned_tool_messages(
                list(messages),
                reason=close_reason,
                parked_before_tools=bool(stuck_at)
                and all(node == _HITL_PARK_NODE for node in stuck_at),
            )
        else:
            patch = _interrupted_dangling_patch(list(messages))
        if patch:
            # Written outside the agent, so no hook stamps these results.
            now = created_at_now()
            patch = [with_created_at(m, now) for m in patch]
            # Attribute the synthetic results to the stuck execution node so
            # they land in history exactly where the real results would have.
            write_node = (
                "tools"
                if "tools" in stuck_at
                else (stuck_at[0] if stuck_at else "tools")
            )
            await agent.aupdate_state(config, {"messages": patch}, as_node=write_node)
        # Unconditional: with pending writes and an empty patch, the first
        # END commits those writes and leaves next == ('model',). Nesting the
        # trailing clear under ``if patch`` would then warn-fail a thread
        # that is actually fine.
        await agent.aupdate_state(config, None, as_node=END)
        # Verify the checkpoint actually cleared, so a failed repair is
        # observable (logged + reported via the return value) rather than
        # silently reverting to the dangling-calls state.
        verify = await agent.aget_state(config)
        still_stuck = _snapshot_needs_recovery(verify) or (
            close_interrupts and _snapshot_has_pending_interrupt(verify)
        )
        if still_stuck:
            stuck = getattr(verify, "next", None) or getattr(verify, "tasks", None)
            _log.warning(
                "Interrupted graph state for thread %s is still stuck at %s "
                "after recovery",
                config.get("configurable", {}).get("thread_id", "?"),
                _one_line(stuck) if close_interrupts else stuck,
            )
            return False
        if close_interrupts and not _every_call_answered(verify):
            _log.warning(
                "Closed the parked checkpoint of thread %s but a tool call "
                "still has no result",
                config.get("configurable", {}).get("thread_id", "?"),
            )
            return False
        _log.debug(
            "Recovered interrupted graph state for thread %s (was stuck at: "
            "%s; closed %d dangling tool call(s))",
            config.get("configurable", {}).get("thread_id", "?"),
            stuck_at,
            len(patch),
        )
        return True
    except asyncio.CancelledError:
        if close_interrupts:
            _log.warning(
                "Closing the parked checkpoint of thread %s was cancelled "
                "before it finished",
                config.get("configurable", {}).get("thread_id", "?"),
            )
        raise
    except Exception as exc:
        thread_id = config.get("configurable", {}).get("thread_id", "?")
        if close_interrupts:
            _log.warning(
                "Could not close the parked checkpoint of thread %s: %s",
                thread_id,
                _one_line(exc),
            )
            _log.debug("Parked checkpoint close failed", exc_info=True)
        else:
            _log.warning(
                "Could not recover interrupted graph state for thread %s: %s",
                thread_id,
                exc,
                exc_info=True,
            )
        return False


@dataclass(frozen=True)
class _SubagentInfo:
    name: str
    instance_id: str
    tool_call_id: str  # the call that started it


@dataclass
class _CallRecord:
    """One provider call of a namespace, between its ``model_call`` start and end events."""

    call: str
    state: str = "open"  # open | clean | error | failed
    text_chars: int = 0
    thinking_chars: int = 0
    tool_call_ids: list[str] = field(default_factory=list)
    full_response_len: int = 0

    def discard_payload(self) -> dict[str, Any]:
        return {
            "text_chars": self.text_chars,
            "thinking_chars": self.thinking_chars,
            "tool_call_ids": list(self.tool_call_ids),
        }

    @property
    def discardable(self) -> bool:
        return self.state != "clean"

    @property
    def ended_badly(self) -> bool:
        return self.state in ("error", "failed")

    @property
    def empty(self) -> bool:
        return not (self.text_chars or self.thinking_chars or self.tool_call_ids)


@dataclass(slots=True)
class _SubagentTracker:
    """Announces a run's sub-agents as its tasks start and end.

    A sub-agent is known by the main agent's task that it runs in, the first
    part of its namespace. What runs further down is that sub-agent's work.
    """

    emitter: StreamEventEmitter
    _known: dict[str, _SubagentInfo] = field(default_factory=dict)
    _running: dict[str, _SubagentInfo] = field(default_factory=dict)
    _asking: set[str] = field(default_factory=set)
    # What each ``task`` call asks for, by call id.
    _descriptions: dict[str, str] = field(default_factory=dict)

    def resolve(self, namespace: tuple[str, ...]) -> _SubagentInfo | None:
        """The sub-agent that works in *namespace*."""
        return self._known.get(namespace[0]) if namespace else None

    def process(self, part: Mapping[str, Any]) -> list[dict[str, Any]]:
        kind, namespace, data = part["type"], part["ns"], part["data"]
        if kind == "tools" and data.get("tool_name") == "task":
            args = data.get("input") or {}
            self._descriptions[data["tool_call_id"]] = args.get("description") or ""
        if kind == "updates" and namespace and "__interrupt__" in data:
            self._asking.add(namespace[0])
        if kind != "tasks":
            return []
        if "result" in data:
            # The task a sub-agent ran in is over: done, failed or paused.
            task = f"{data['name']}:{data['id']}"
            return self._end(task, paused=bool(data["interrupts"]))
        metadata = data.get("metadata") or {}
        name = metadata.get("lc_agent_name")
        if len(namespace) != 1 or not name or self.resolve(namespace):
            return []
        (task,) = namespace
        call_id = metadata.get("lc_tool_call_id") or ""
        self._known[task] = subagent = _SubagentInfo(name, task, call_id)
        if _is_grader(namespace):
            # Shown through the rubric lines; known here for its retry notices.
            return []
        self._running[task] = subagent
        return [
            self.emitter.subagent_start(
                name,
                self._descriptions.get(call_id, ""),
                instance_id=task,
                tool_call_id=call_id,
            ).data
        ]

    def finish(self, *, detached: bool = False) -> list[dict[str, Any]]:
        """End the sub-agents still running. *detached* ones go on without us,
        but those that ask wait for the answer."""
        events: list[dict[str, Any]] = []
        for task in list(self._running):
            asks = detached and task in self._asking
            events += self._end(task, paused=asks, detached=detached and not asks)
        return events

    def _end(
        self, task: str, *, paused: bool = False, detached: bool = False
    ) -> list[dict[str, Any]]:
        subagent = self._running.pop(task, None)
        if subagent is None:
            return []
        return [
            self.emitter.subagent_end(
                subagent.name,
                instance_id=task,
                tool_call_id=subagent.tool_call_id,
                paused=paused,
                detached=detached,
            ).data
        ]


def _is_grader(namespace: tuple[str, ...]) -> bool:
    """Whether the grader works there, which the rubric middleware runs in its
    end hook: the harness's own check, never shown as a sub-agent."""
    return bool(namespace) and namespace[0].startswith(
        "EvoRubricMiddleware.after_agent:"
    )


def _count(value: Any) -> int:
    """A non-negative int from a custom stream payload field, else 0."""
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(value, 0)


def _as_message(message: object) -> BaseMessage:
    """A state message as a message object, keeping fields such as ``usage_metadata``.

    ``convert_to_messages`` builds a dict's message from a few fields only.
    """
    if isinstance(message, BaseMessage):
        return message
    message_map = _as_raw_map(message)
    if message_map is not None and isinstance(message_map.get("type"), str):
        return messages_from_dict(
            [{"type": message_map["type"], "data": dict(message_map)}]
        )[0]
    return convert_to_messages([message])[0]


def _whole_calls(chunks: Iterable[ToolCallChunk]) -> list[ToolCall]:
    """The calls of a streamed reply whose arguments are whole JSON.

    The merged reply's own ``tool_calls`` also hold those cut off halfway,
    closed as if they were whole.
    """
    calls: list[ToolCall] = []
    for chunk in chunks:
        with suppress(ValueError):
            args = json.loads(chunk["args"] or "{}", strict=False)
            if isinstance(args, dict):
                calls.append(ToolCall(name=chunk["name"], args=args, id=chunk["id"]))
    return calls


def _written_messages(update: RawMap) -> Iterator[object]:
    """The messages a step wrote: one write, a list of them or None by node."""
    for written in update.values():
        for write in written if isinstance(written, list) else [written]:
            messages = (_as_raw_map(write) or {}).get("messages")
            yield from messages if isinstance(messages, list) else ()


class _StreamEventProcessor:
    """Translate the parts of a run's stream into EvoScientist UI events."""

    def __init__(
        self,
        emitter: StreamEventEmitter,
        existing_summarization_event: Mapping[str, object] | None = None,
        running_calls: Iterable[str] = (),
    ) -> None:
        """*running_calls*: the main agent's tool calls that a pause left
        running; this run brings their results."""
        self.emitter = emitter
        self.subagents = _SubagentTracker(emitter)
        self._suppressed_summarization_signature = _summarization_event_signature(
            existing_summarization_event
        )
        self.full_response = ""
        self._main_message_has_text = False
        # Where the pass a graded run's last verdict applies to starts in
        # ``full_response``; ``None`` until a verdict arrives.
        self._last_pass_start: int | None = None
        self._summarization_in_progress = False
        # Tool calls by namespace and id: two sub-agents' calls can share an id,
        # and so can those of the helpers below one, which share its row.
        self._running_tools: dict[tuple[tuple[str, ...], str], str] = {
            ((), call_id): "unknown" for call_id in running_calls
        }
        self._emitted_tool_calls: set[tuple[tuple[str, ...], str]] = set()
        self._shown_file_changes: set[tuple[tuple[str, ...], str]] = set()
        self._shown_tool_results: set[str] = set()  # the main agent's
        self._emitted_interrupts: set[str] = set()
        # Whitespace each message holds back until its next text (key: sub-agent
        # instance, None for the main agent); no key yet = the message has no text.
        self._held_space: dict[str | None, str] = {}
        # The chunks of each reply that is still streaming, by namespace and id.
        self._chunks: dict[tuple[str, ...], dict[str | None, list[AIMessageChunk]]] = {}
        self._records: dict[tuple[str, ...], _CallRecord] = {}
        self._namespace: tuple[str, ...] = ()

    # -- provider calls: what a retry or a fallback may discard -------------
    # The boundary is the ``model_call`` custom event pair: a message does not
    # say which attempt it belongs to. Output is attributed by timing, so a
    # stream that bypasses the boundary yet overlaps an open call in the same
    # namespace is counted with it.

    def _current_record(self) -> _CallRecord | None:
        record = self._records.get(self._namespace)
        return record if record is not None and record.state == "open" else None

    def _count_text(self, chars: int) -> None:
        record = self._current_record()
        if record is not None:
            record.text_chars += chars

    def _count_thinking(self, chars: int) -> None:
        record = self._current_record()
        if record is not None:
            record.thinking_chars += chars

    def _discard(self, record: _CallRecord) -> dict[str, Any] | None:
        """Roll back to the call's start; the payload the clients apply, or None if nothing was emitted."""
        if not self._namespace:
            # The root answer loses everything it gained since the call began;
            # report that amount so clients trim exactly what is cut here.
            record.text_chars = max(
                0, len(self.full_response) - record.full_response_len
            )
            self.full_response = self.full_response[: record.full_response_len]
            self._main_message_has_text = False
        for tool_call_id in record.tool_call_ids:
            self._emitted_tool_calls.discard((self._namespace[:1], tool_call_id))
        self._records.pop(self._namespace, None)
        return None if record.empty else record.discard_payload()

    def _process_model_call(
        self, payload: RawMap, subagent: _SubagentInfo | None
    ) -> list[dict[str, Any]]:
        """Open or close this namespace's call; a new call discards a predecessor that ended badly.

        A predecessor whose end mark never arrived is left alone: dropping it
        would cost a good answer if only the mark was lost.
        """
        call = str(payload.get("call") or "")
        phase = payload.get("phase")
        record = self._records.get(self._namespace)
        if phase == "end":
            self._chunks.pop(self._namespace, None)  # of a reply that broke off
            if record is not None and record.state == "open" and record.call == call:
                status = payload.get("status")
                record.state = status if status in ("clean", "error") else "failed"
            return []
        if phase != "start":
            return []
        events: list[dict[str, Any]] = []
        if record is not None and record.ended_badly:
            discarded = self._discard(record)
            if discarded is not None:
                events.append(
                    self.emitter.model_output_discarded(
                        instance_id=subagent.instance_id if subagent else "",
                        discarded=discarded,
                    ).data
                )
        self._end_text_message(subagent)
        self._records[self._namespace] = _CallRecord(
            call=call,
            full_response_len=len(self.full_response),
        )
        return events

    def _process_model_retry(
        self, payload: RawMap, subagent: _SubagentInfo | None
    ) -> list[dict[str, Any]]:
        record = self._records.get(self._namespace)
        discarded = None
        if record is not None and record.discardable:
            discarded = self._discard(record)
        name = ""
        if subagent is not None:
            # The event names its own agent: helpers share their sub-agent's row.
            agent = payload.get("agent")
            name = agent if isinstance(agent, str) and agent else subagent.name
        return [
            self.emitter.model_retry(
                attempt=_count(payload.get("attempt")) or 1,
                wait_seconds=float(payload.get("wait_seconds") or 0.0),
                reason=str(payload.get("reason") or ""),
                budget_left_seconds=float(payload.get("budget_left_seconds") or 0.0),
                cause=str(payload.get("cause") or "exception"),
                instance_id=subagent.instance_id if subagent else "",
                subagent=name,
                discarded=discarded
                or {"text_chars": 0, "thinking_chars": 0, "tool_call_ids": []},
            ).data
        ]

    def process(self, part: Mapping[str, Any]) -> list[dict[str, Any]]:
        kind, namespace, data = part["type"], part["ns"], part["data"]
        self._namespace = namespace
        events = self.subagents.process(part)
        if kind == "tasks":
            return events
        payload = _as_raw_map(data) if kind == "custom" else None
        if payload is not None and payload.get("type") == "goal_state":
            # About the thread, whichever run wrote it.
            return self._process_goal_event(payload)
        subagent = self.subagents.resolve(namespace)
        if kind == "updates":
            return self._process_update_event(data, subagent)
        if namespace and subagent is None:
            return []
        if kind == "custom":
            return self._process_custom_event(data, subagent)
        if _is_grader(namespace):
            return []
        if kind == "tools":
            return self._process_tool_event(namespace, data, subagent)
        return self._process_message_event(data, subagent, namespace)

    def _process_rubric_event(self, kind: str, payload: Any) -> list[dict[str, Any]]:
        if kind == "rubric_evaluation_deferred":
            return [
                self.emitter.rubric_evaluation_deferred(
                    tasks=_count(payload.get("tasks")),
                    processes=_count(payload.get("processes")),
                ).data
            ]
        raw_iteration = payload.get("iteration")
        iteration = raw_iteration if isinstance(raw_iteration, int) else 0
        if kind == "rubric_evaluation_start":
            return [self.emitter.rubric_evaluation_start(iteration=iteration).data]
        result = payload.get("result")
        explanation = payload.get("explanation")
        criteria = payload.get("criteria")
        if self._last_pass_start is None:
            self._last_pass_start = 0
        events: list[dict[str, Any]] = []
        if result == "needs_revision":
            self._end_text_message(None)
            if self.full_response.strip() and not self.full_response.endswith("\n\n"):
                # Keep the draft; the revision starts on its own paragraph.
                self.full_response += "\n\n"
                events.append(self.emitter.text("\n\n").data)
            self._last_pass_start = len(self.full_response)
        return [
            *events,
            self.emitter.rubric_evaluation(
                iteration=iteration,
                result=result if isinstance(result, str) else "",
                explanation=explanation if isinstance(explanation, str) else "",
                criteria=[dict(c) for c in criteria if isinstance(c, Mapping)]
                if isinstance(criteria, list)
                else [],
                unverified=payload.get("unverified") is True,
            ).data,
        ]

    @property
    def last_pass_response(self) -> str | None:
        """The text after the last revision request; ``None`` for an ungraded run."""
        if self._last_pass_start is None:
            return None
        return self.full_response[self._last_pass_start :]

    def _process_goal_event(self, payload: Any) -> list[dict[str, Any]]:
        change = payload.get("change")
        if not isinstance(change, str) or not change:
            return []

        def _text(key: str) -> str:
            value = payload.get(key)
            return value if isinstance(value, str) else ""

        return [
            self.emitter.goal_state(
                change=change,
                status=_text("status"),
                note=_text("note"),
                objective=_text("objective"),
                criteria=_text("criteria"),
                message=_text("message"),
                unreviewed=payload.get("unreviewed") is True,
            ).data
        ]

    def _process_file_change(
        self,
        namespace: tuple[str, ...],
        payload: dict[str, Any],
        subagent: _SubagentInfo | None,
    ) -> list[dict[str, Any]]:
        """What a file tool changed, as the file-diff middleware reports it."""
        call_id = payload.get("tool_call_id")
        change = payload.get("file_change")
        if not isinstance(call_id, str) or not is_file_change(change):
            return []
        key = (namespace[:1], call_id)
        if key in self._shown_file_changes:
            return []
        self._shown_file_changes.add(key)
        return [
            self.emitter.file_change(
                call_id,
                change,  # type: ignore[arg-type]
                subagent=subagent.name if subagent else "",
                instance_id=subagent.instance_id if subagent else "",
            ).data
        ]

    def _process_custom_event(
        self, data: object, subagent: _SubagentInfo | None = None
    ) -> list[dict[str, Any]]:
        """Translate a ``custom`` stream payload into UI events.

        Currently handles the ``subagent`` lifecycle emitted by
        ``langchain_quickjs`` for in-eval ``task()`` fan-out: ``start`` /
        ``complete`` / ``error`` become ``panel_dispatch_start`` /
        ``panel_dispatch_complete`` / ``panel_dispatch_error`` UI events.
        Also handles the acceptance grader's ``rubric_evaluation_start`` /
        ``rubric_evaluation_end`` / ``rubric_evaluation_deferred``. Unrecognised event types are ignored so
        future producers can extend the custom channel without breaking
        existing consumers.
        """
        payload = _as_raw_map(data)
        if payload is None:
            return []
        kind = payload.get("type")
        if kind == "model_call":
            return self._process_model_call(payload, subagent)
        if kind == "model_retry":
            return self._process_model_retry(payload, subagent)
        if kind == "file_change":
            return self._process_file_change(self._namespace, payload, subagent)
        if kind in (
            "rubric_evaluation_start",
            "rubric_evaluation_end",
            "rubric_evaluation_deferred",
        ):
            return self._process_rubric_event(kind, payload)
        if kind != "subagent":
            return []
        phase = payload.get("phase")
        eval_id = payload.get("eval_id")
        dispatch_id = payload.get("id")
        if not isinstance(dispatch_id, str):
            return []
        eval_id_str = eval_id if isinstance(eval_id, str) else ""
        if phase == "start":
            subagent_type = payload.get("subagent_type")
            label = payload.get("label")
            description = payload.get("description")
            return [
                self.emitter.panel_dispatch_start(
                    eval_id=eval_id_str,
                    dispatch_id=dispatch_id,
                    subagent_type=subagent_type
                    if isinstance(subagent_type, str)
                    else "",
                    label=label if isinstance(label, str) else "",
                    description=description if isinstance(description, str) else "",
                ).data
            ]
        raw_duration = payload.get("duration_ms")
        duration_ms = raw_duration if isinstance(raw_duration, int) else 0
        if phase == "complete":
            return [
                self.emitter.panel_dispatch_complete(
                    eval_id=eval_id_str,
                    dispatch_id=dispatch_id,
                    duration_ms=duration_ms,
                ).data
            ]
        if phase == "error":
            error = payload.get("error")
            return [
                self.emitter.panel_dispatch_error(
                    eval_id=eval_id_str,
                    dispatch_id=dispatch_id,
                    duration_ms=duration_ms,
                    error=error if isinstance(error, str) else "",
                ).data
            ]
        return []

    @property
    def running_calls(self) -> set[str]:
        """The main agent's tool calls that started and have no result yet."""
        return {call_id for namespace, call_id in self._running_tools if not namespace}

    def _process_unreported_results(
        self, update: RawMap, subagent: _SubagentInfo | None
    ) -> list[dict[str, Any]]:
        """The results in a step's *update* that no ``tools`` event brought."""
        namespace = self._namespace
        calls = {call_id for ns, call_id in self._running_tools if ns == namespace}
        if not namespace:
            # Also a call that was refused before it ran. A sub-agent's helpers
            # can use the same ids, so there only a start tells whose it is.
            announced = {call_id for ns, call_id in self._emitted_tool_calls if not ns}
            calls |= announced - self._shown_tool_results
        events: list[dict[str, Any]] = []
        for message in _written_messages(update) if calls else ():
            result = _as_tool_message(message)
            if result is None or result.tool_call_id not in calls:
                continue
            call = {"tool_call_id": result.tool_call_id}
            finished = {**call, "event": "tool-finished", "output": result}
            changed = {**call, "file_change": result.artifact}
            events += self._process_tool_event(namespace, finished, subagent)
            events += self._process_file_change(namespace, changed, subagent)
        return events

    def _process_message_event(
        self,
        data: tuple[BaseMessage, Mapping[str, object]],
        subagent: _SubagentInfo | None,
        namespace: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        message, metadata = data
        if not isinstance(message, AIMessage):
            return []
        if metadata.get("lc_source") == "summarization":
            return self._emit_summarization_text(_text_from_content(message.content))
        return self._process_message(message, subagent, namespace)

    def _emit_tool_call_once(
        self,
        *,
        namespace: tuple[str, ...],
        subagent: _SubagentInfo | None,
        name: str,
        args: dict[str, Any],
        tool_call_id: str,
    ) -> list[dict[str, Any]]:
        key = (namespace[:1], tool_call_id)
        if key in self._emitted_tool_calls:
            return []
        self._emitted_tool_calls.add(key)
        record = self._current_record()
        if record is not None:
            record.tool_call_ids.append(tool_call_id)
        if subagent is not None:
            return [
                self.emitter.subagent_tool_call(
                    subagent.name,
                    name,
                    args,
                    tool_call_id,
                    instance_id=subagent.instance_id,
                ).data
            ]
        return [self.emitter.tool_call(name, args, tool_call_id).data]

    def _process_message(
        self,
        msg: AIMessage,
        subagent: _SubagentInfo | None,
        namespace: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        """A reply, or a chunk of one: the last gives its calls and usage."""
        events: list[dict[str, Any]] = []
        for thinking, text in _thinking_and_text(msg):
            events.extend(self._emit_thinking(thinking, subagent))
            events.extend(self._emit_text(text, subagent))
        calls = msg.tool_calls
        if isinstance(msg, AIMessageChunk):
            replies = self._chunks.setdefault(namespace, {})
            replies.setdefault(msg.id, []).append(msg)
            if msg.chunk_position != "last":
                return events
            msg = add_ai_message_chunks(*replies.pop(msg.id))
            calls = _whole_calls(msg.tool_call_chunks)

        self._end_text_message(subagent)
        events.extend(self._emit_tool_calls(calls, subagent, namespace))
        if subagent is None:
            inp, out = _usage_counts(msg.usage_metadata)
            if inp or out:
                events.append(self.emitter.usage_stats(inp, out).data)
        return events

    def _emit_tool_calls(
        self,
        calls: Iterable[ToolCall],
        subagent: _SubagentInfo | None,
        namespace: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        """The calls of a message that were not emitted yet."""
        events: list[dict[str, Any]] = []
        for call in calls:
            name, tool_call_id = call["name"], call["id"]
            # Tool search: the tool that ``call_tool`` runs is shown when it starts.
            if not name or not tool_call_id or name == "call_tool":
                continue
            events.extend(
                self._emit_tool_call_once(
                    namespace=namespace,
                    subagent=subagent,
                    name=name,
                    args=dict(call["args"]),
                    tool_call_id=tool_call_id,
                )
            )
        return events

    def _process_tool_event(
        self,
        namespace: tuple[str, ...],
        data: object,
        subagent: _SubagentInfo | None,
    ) -> list[dict[str, Any]]:
        data_map = _as_raw_map(data)
        if data_map is None:
            return []
        event_type = data_map.get("event")
        tool_call_id = str(data_map.get("tool_call_id") or "")
        if event_type == "tool-started":
            name = str(data_map.get("tool_name") or "")
            if not tool_call_id or not name:
                return []
            input_args = _as_raw_map(data_map.get("input"))
            args = dict(input_args) if input_args is not None else {}
            self._running_tools[(namespace, tool_call_id)] = name
            return self._emit_tool_call_once(
                namespace=namespace,
                subagent=subagent,
                name=name,
                args=args,
                tool_call_id=tool_call_id,
            )

        if event_type in ("tool-finished", "tool-error"):
            if not tool_call_id:
                return []
            name = self._running_tools.pop((namespace, tool_call_id), "unknown")
            # Events carry the whole result; renderers shorten it.
            artifact: object = None
            if event_type == "tool-error":
                content = str(data_map.get("message") or "")
                success = False
            else:
                output = data_map.get("output")
                output = _as_tool_message(output) or output
                # A tool that returns a ``Command`` carries its message in it,
                # under the name of the tool that ran.
                command_message = _command_tool_message(output, tool_call_id)
                if command_message is not None:
                    output = command_message.model_copy(update={"name": None})
                status: str | None = None
                if isinstance(output, ToolMessage):
                    name = output.name or name
                    raw_content, _ = _extract_tool_content(output)
                    status = output.status
                    artifact = output.artifact
                else:
                    raw_content = "" if output is None else str(output)
                content = raw_content
                success = tool_result_succeeded(
                    name, raw_content, status=status, artifact=artifact
                )

            if subagent is not None:
                return [
                    self.emitter.subagent_tool_result(
                        subagent.name,
                        name,
                        content,
                        success,
                        tool_call_id,
                        instance_id=subagent.instance_id,
                    ).data
                ]
            self._shown_tool_results.add(tool_call_id)
            return [
                self.emitter.tool_result(
                    name, content, success, tool_call_id=tool_call_id
                ).data
            ]

        return []

    def _process_update_event(
        self, data: RawMap, subagent: _SubagentInfo | None
    ) -> list[dict[str, Any]]:
        events = [
            event
            for interrupt in data.get("__interrupt__") or ()
            for event in self._process_interrupt(interrupt, subagent)
        ]
        events += self._process_unreported_results(data, subagent)

        summarization_event = _find_summarization_event_payload(data)
        if summarization_event and not self._summarization_in_progress:
            signature = _summarization_event_signature(summarization_event)
            if (
                signature is not None
                and signature == self._suppressed_summarization_signature
            ):
                return events
            summary_message = summarization_event.get("summary_message")
            summary_text = _extract_summary_message_text(
                summary_message if isinstance(summary_message, BaseMessage) else None
            )
            events.extend(self._emit_summarization_text(summary_text))
        return events

    def _process_interrupt(
        self, interrupt: Interrupt, subagent: _SubagentInfo | None
    ) -> list[dict[str, Any]]:
        value = _as_raw_map(interrupt.value) or {}
        # A nested interrupt comes in its own namespace, then again at the root.
        if interrupt.id in self._emitted_interrupts:
            return []

        asker = {
            "subagent": subagent.name if subagent else "",
            "instance_id": subagent.instance_id if subagent else "",
        }
        requests = value.get("action_requests")
        if value.get("type") == "ask_user":
            questions = value.get("questions")
            event = self.emitter.ask_user_interrupt(
                interrupt.id,
                questions if isinstance(questions, list) else [],
                str(value.get("tool_call_id", "")),
                **asker,
            )
        elif isinstance(requests, list):
            reviews = value.get("review_configs")
            event = self.emitter.interrupt(
                interrupt.id,
                requests,
                reviews if isinstance(reviews, list) else None,
                **asker,
            )
        else:
            return []
        self._emitted_interrupts.add(interrupt.id)
        return [event.data]

    def _end_text_message(self, subagent: _SubagentInfo | None) -> None:
        self._held_space.pop(subagent.instance_id if subagent else None, None)
        if subagent is None:
            self._main_message_has_text = False

    def _append_main_text(self, text: str) -> str:
        # Put the separator in the emitted delta too: stateful frontends and
        # standalone channels concatenate these deltas, independently of done.
        if not self._main_message_has_text:
            text = paragraph_break(self.full_response, text) + text
        self._main_message_has_text = True
        self.full_response += text
        return text

    def _emit_text(
        self, text: str, subagent: _SubagentInfo | None
    ) -> list[dict[str, Any]]:
        if not text:
            return []
        cleaned = _strip_legacy_thinking_tags(text)
        if not cleaned:
            return []
        # A whitespace-only delta waits for the text it separates, so a message
        # that opens with "\n\n" before reasoning does not start the answer early.
        key = subagent.instance_id if subagent else None
        if cleaned.isspace():
            if key in self._held_space:
                self._held_space[key] += cleaned
            return []
        cleaned = self._held_space.get(key, "") + cleaned
        self._held_space[key] = ""
        if subagent is not None:
            self._count_text(len(cleaned))
            return [
                self.emitter.subagent_text(
                    subagent.name, cleaned, instance_id=subagent.instance_id
                ).data
            ]
        cleaned = self._append_main_text(cleaned)
        self._count_text(len(cleaned))
        return [self.emitter.text(cleaned).data]

    def _emit_thinking(
        self, text: str, subagent: _SubagentInfo | None
    ) -> list[dict[str, Any]]:
        if not text or subagent is not None:
            return []
        self._count_thinking(len(text))
        return [self.emitter.thinking(text).data]

    def _emit_summarization_text(self, text: str) -> list[dict[str, Any]]:
        if not text:
            return []
        events: list[dict[str, Any]] = []
        if not self._summarization_in_progress:
            events.append(self.emitter.summarization_start().data)
        self._summarization_in_progress = True
        events.append(self.emitter.summarization(text).data)
        return events


async def build_agent_stream_input(
    message: GraphRunInput,
    *,
    media: list[str] | None = None,
    rubric: str | None = None,
    bg_processes: dict[str, dict] | None = None,
    notified_async_runs: dict[str, str] | None = None,
    goal_request: dict[str, Any] | None = None,
) -> LangGraphStreamInput:
    """Build the LangGraph run input shared by local and server gateways.

    Every new input writes ``goal_request``: a ``/goal`` request travels
    without a message, and a message clears a request whose own run never
    finished, so it cannot take over this turn.
    """
    if not isinstance(message, str):
        return message
    if goal_request is not None:
        return {"messages": [], "goal_request": dict(goal_request)}

    user_content: UserMessageContent = message
    if media:
        image_exts = frozenset({".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"})
        max_inline_size = 5 * 1024 * 1024
        content_blocks: list[dict[str, object]] = []
        if message:
            content_blocks.append({"type": "text", "text": message})

        def _read_file_b64(path: str) -> str:
            with open(path, "rb") as fh:
                return base64.b64encode(fh.read()).decode("ascii")

        file_refs: list[str] = []
        for path in media:
            ext = os.path.splitext(path)[1].lower()
            is_image = ext in image_exts and await asyncio.to_thread(
                os.path.isfile, path
            )
            if is_image:
                fsize = await asyncio.to_thread(os.path.getsize, path)
                if fsize <= max_inline_size:
                    mime = mimetypes.guess_type(path)[0] or "image/png"
                    b64 = await asyncio.to_thread(_read_file_b64, path)
                    content_blocks.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime};base64,{b64}",
                            },
                        }
                    )
                else:
                    file_refs.append(path)
            else:
                file_refs.append(path)
        if file_refs:
            references = []
            for path in file_refs:
                tool_path = file_tool_path(path)
                if tool_path != path:
                    shell_path = path.replace("\\", "/")
                    references.append(
                        f"[attached file: {ntpath.basename(path)}] "
                        f"file tools path: {tool_path}; shell path: {shell_path}"
                    )
                else:
                    references.append(
                        f"[attached file: {os.path.basename(path)}] path: {path}"
                    )
            ref_text = "\n".join(references)
            content_blocks.append({"type": "text", "text": ref_text})
        if content_blocks:
            user_content = content_blocks
    run_input: dict[str, object] = {
        "messages": [{"role": "user", "content": user_content}],
        "goal_request": None,
    }
    if rubric is not None:
        run_input["rubric"] = rubric
    if bg_processes is not None:
        run_input["bg_processes"] = bg_processes
    if notified_async_runs is not None:
        run_input["notified_async_runs"] = notified_async_runs
    return run_input


async def stream_agent_events(
    agent: Any,
    message: GraphRunInput,
    thread_id: str,
    metadata: dict[str, Any] | None = None,
    media: list[str] | None = None,
    events: "MiddlewareEventSink | None" = None,
    configurable_extra: dict[str, Any] | None = None,
    rubric: str | None = None,
    goal_request: dict[str, Any] | None = None,
    *,
    bg_processes: dict[str, dict] | None = None,
    notified_async_runs: dict[str, str] | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Stream events from a DeepAgents/LangGraph run.

    Args:
        agent: Compiled state graph from create_deep_agent()
        message: User message
        thread_id: Thread ID for conversation persistence
        metadata: Optional metadata dict merged into the LangGraph config
            (e.g. agent_name, updated_at for checkpoint persistence).
        media: Optional list of local file paths for attachments.
        events: Optional sink for the run's fallback notices.
        configurable_extra: Optional extra keys merged into ``configurable``
            alongside ``thread_id`` — e.g. ``{"active_teams": [...]}`` from
            TUI ``/expert`` bindings, mirroring what WebUI writes via
            langgraph-sdk. Ignored if ``None`` or empty.

    Yields:
        Event dicts: thinking, text, tool_call, tool_result,
                     subagent_start, subagent_tool_call, subagent_tool_result, subagent_end,
                     done, error
    """
    if events is None:
        from .sink import SessionEventSink

        events = SessionEventSink()

    # Single assembly point for the run config (see gateway.types). No
    # per-run model/limit overrides on the local path: the local agent is
    # rebuilt on model switches and binds recursion_limit at construction
    # from the same live config. The HITL suppression flag is the exception -
    # a per-run signal both backends need (the graph is always armed).
    from ..backends import (
        HITL_APPROVE_ALL_KEY,
        hitl_suppressed_for_run,
        model_retry_for_run,
        resume_declines,
    )
    from ..gateway.types import resolve_per_run_config

    config = resolve_per_run_config(
        thread_id,
        configurable_extra,
        hitl_suppressed=hitl_suppressed_for_run(),
        rubric_run=rubric is not None,
        model_retry=model_retry_for_run(),
    )
    # The callers already keep the grant off a declining answer. Every local
    # run passes here, so one that slips still cannot run a declined call.
    if resume_declines(message) and config["configurable"].pop(
        HITL_APPROVE_ALL_KEY, None
    ):
        import logging

        logging.getLogger(__name__).warning(
            "dropped %s from a resume that does not keep the grant",
            HITL_APPROVE_ALL_KEY,
        )
    if metadata:
        config["metadata"] = metadata
    emitter = StreamEventEmitter()
    existing_summarization_event: Mapping[str, object] | None = None
    snapshot: Any = None
    try:
        snapshot = await agent.aget_state(config)
        existing_summarization_event = _find_summarization_event_payload(
            getattr(snapshot, "values", None)
        )
    except Exception:
        pass

    # A previous run cancelled (Ctrl+C), crashed, or hard-killed mid-step leaves
    # the checkpoint parked with pending tasks and dangling tool calls. Close
    # it out before this run's input is applied, or deepagents patches the
    # calls as "was cancelled", re-broadcasts the history to the UI and invites
    # the model to re-issue the batch. A failed repair is logged, not fatal.
    # Also covers the all-writes-uncommitted case (next empty, tasks present).
    if _snapshot_needs_recovery(snapshot):
        await _recover_interrupted_graph_state(agent, config, snapshot=snapshot)

    clear_completed_memory_activity_counts()
    astream_input = await build_agent_stream_input(
        message,
        media=media,
        rubric=rubric,
        goal_request=goal_request,
        bg_processes=bg_processes,
        notified_async_runs=notified_async_runs,
    )

    reader: asyncio.Task[None] | None = None
    _run_raised: bool = False
    event_sink_token = None
    try:
        from ..middleware.events import bind_run_event_sink, reset_run_event_sink

        event_sink_token = bind_run_event_sink(events)

        processor = _StreamEventProcessor(emitter, existing_summarization_event)
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def read() -> None:
            parts = agent.astream(
                astream_input,
                config=config,
                stream_mode=_STREAM_MODES,
                subgraphs=True,
                version="v2",
            )
            async with aclosing(parts):
                async for part in parts:
                    for event in processor.process(part):
                        queue.put_nowait(event)

        # Read ahead, so the run does not wait while the client shows an event.
        reader = asyncio.create_task(read())
        reader.add_done_callback(lambda _: queue.put_nowait(None))
        while (event := await queue.get()) is not None:
            if event["type"] in ("interrupt", "ask_user"):
                # The client may close this generator as soon as it sees the
                # pause. Let LangGraph persist the interrupt before the
                # ``finally`` block ends the run.
                await _wait_for_checkpointed_interrupt(
                    agent, config, event["interrupt_id"]
                )
            yield event
        await reader
    except Exception as e:
        _run_raised = True
        yield emitter.error(str(e)).data
        raise
    finally:
        if reader is not None:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        if event_sink_token is not None:
            reset_run_event_sink(event_sink_token)
        # When the run ended with an exception the LangGraph checkpoint may be
        # left interrupted (``next`` non-empty). Recover — unless it's a real
        # human-in-the-loop pause. Cancelled and hard-killed runs are recovered
        # at the start of the next run instead.
        if _run_raised:
            await _recover_interrupted_graph_state(agent, config)

    yield emitter.done(
        processor.full_response, last_pass_response=processor.last_pass_response
    ).data
