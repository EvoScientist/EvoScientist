"""Shared fakes of an agent run's stream: the parts ``astream`` yields."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

from langchain_core.messages import AIMessageChunk
from langgraph.types import Interrupt

from EvoScientist.stream.events import stream_agent_events


async def collect_events(
    agent,
    message: str = "hi",
    thread_id: str = "t1",
    *,
    events=None,
    configurable_extra: dict[str, Any] | None = None,
):
    """Collect stream_agent_events output for tests.

    ``events`` is the frontend's sink for fallback notices.
    ``configurable_extra`` is forwarded verbatim to ``stream_agent_events``
    for tests that assert plumbing into the LangGraph ``configurable`` dict.
    """
    collected = []
    async for ev in stream_agent_events(
        agent,
        message,
        thread_id,
        events=events,
        configurable_extra=configurable_extra,
    ):
        collected.append(ev)
    return collected


def stream_part(kind: str, data, namespace: Iterable[str] = ()) -> dict[str, Any]:
    """One part of ``astream(version="v2")``."""
    return {"type": kind, "ns": tuple(namespace), "data": data}


def message_part(
    message,
    metadata: dict[str, Any] | None = None,
    namespace: Iterable[str] = (),
) -> dict[str, Any]:
    """A message, or a chunk of one."""
    return stream_part("messages", (message, metadata or {}), namespace)


def message_chunk(
    content: str | list = "", *, namespace: Iterable[str] = (), metadata=None, **fields
) -> dict[str, Any]:
    """A chunk of the reply being streamed: only one at a time, so all share an id."""
    chunk = AIMessageChunk(content=content, **{"id": "reply", **fields})
    return message_part(chunk, metadata, namespace)


def message_delta(
    text: str,
    metadata: dict[str, Any] | None = None,
    namespace: Iterable[str] = (),
) -> dict[str, Any]:
    return message_chunk(text, metadata=metadata, namespace=namespace)


def message_finish(
    usage: dict[str, int] | None = None, namespace: Iterable[str] = ()
) -> dict[str, Any]:
    """The chunk that ends the reply."""
    return message_chunk(
        usage_metadata=usage, chunk_position="last", namespace=namespace
    )


def message_tool_call(
    name: str,
    args: dict[str, Any] | None = None,
    *,
    tool_call_id: str = "tc1",
    namespace: Iterable[str] = (),
) -> dict[str, Any]:
    """The chunk that ends a reply which calls a tool."""
    call = {"name": name, "args": args or {}, "id": tool_call_id}
    return message_chunk(tool_calls=[call], chunk_position="last", namespace=namespace)


def custom_subagent_event(
    payload: dict[str, Any],
    namespace: Iterable[str] = (),
) -> dict[str, Any]:
    """A ``custom`` part carrying a subagent-lifecycle payload.

    Mirrors the shape ``langchain_quickjs._subagent`` emits via
    ``stream_writer(event)`` for in-eval ``task()`` fan-out.
    """
    return stream_part("custom", payload, namespace)


def tool_started(
    name: str,
    args: dict[str, Any] | None = None,
    *,
    tool_call_id: str = "tc1",
    namespace: Iterable[str] = (),
) -> dict[str, Any]:
    return stream_part(
        "tools",
        {
            "event": "tool-started",
            "tool_name": name,
            "input": args or {},
            "tool_call_id": tool_call_id,
        },
        namespace,
    )


def tool_finished(
    output,
    *,
    tool_call_id: str = "tc1",
    namespace: Iterable[str] = (),
) -> dict[str, Any]:
    return stream_part(
        "tools",
        {
            "event": "tool-finished",
            "output": output,
            "tool_call_id": tool_call_id,
        },
        namespace,
    )


def approval_prompt(interrupt_id: str, namespace: Iterable[str] = ()) -> dict[str, Any]:
    """The update of a task that pauses for an approval."""
    call = {"name": "execute", "args": {"command": "ls"}}
    asked = Interrupt({"action_requests": [call]}, id=interrupt_id)
    return stream_part("updates", {"__interrupt__": (asked,)}, namespace)


@dataclass
class FakeStateSnapshot:
    values: dict[str, Any] = field(default_factory=dict)
    interrupts: tuple[Interrupt, ...] = ()


def _interrupts_in(value: Any) -> list[Interrupt]:
    """Every ``Interrupt`` inside a part, however deeply nested."""
    if isinstance(value, Interrupt):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list | tuple):
        return [found for item in value for found in _interrupts_in(item)]
    return []


@dataclass
class FakeSubagent:
    """A sub-agent, as the tasks around its run show it."""

    path: tuple[str, ...]
    name: str = "research-agent"
    tool_call_id: str = "call_1"

    def started(self) -> dict[str, Any]:
        """The first task of its own run."""
        metadata = {"lc_agent_name": self.name, "lc_tool_call_id": self.tool_call_id}
        task = {"id": "first", "name": "model", "input": {}, "triggers": []}
        return stream_part("tasks", {**task, "metadata": metadata}, self.path)

    def ended(self, *, paused: bool = False) -> dict[str, Any]:
        """The result of the task it runs in."""
        node, task_id = self.path[-1].split(":")
        task = {"id": task_id, "name": node, "error": None, "result": {}}
        interrupts = [{"id": "asked"}] if paused else []
        return stream_part("tasks", {**task, "interrupts": interrupts})


class FakeStreamAgent:
    """An agent whose run streams *parts*; *subagents* run from its start to its end."""

    def __init__(
        self,
        parts: Iterable[Any],
        *,
        state_values: dict[str, Any] | None = None,
        subagents: Iterable[FakeSubagent] = (),
    ):
        self._parts = [
            *(subagent.started() for subagent in subagents),
            *parts,
            *(subagent.ended() for subagent in subagents),
        ]
        self.astream = MagicMock(side_effect=self._stream)
        self._state_values = state_values if state_values is not None else {}
        # As a checkpointer would have saved them by the time they stream.
        self._interrupts = tuple(_interrupts_in(self._parts))

    async def _stream(self, *_args, stream_mode, **_kwargs):
        for part in self._parts:
            if part["type"] in stream_mode:
                yield part

    async def aget_state(self, _config):
        return FakeStateSnapshot(values=self._state_values, interrupts=self._interrupts)


class ErroringStreamAgent:
    def __init__(self, exc: Exception):
        self.exc = exc

    def astream(self, *_args, **_kwargs):
        raise self.exc

    async def aget_state(self, _config):
        return FakeStateSnapshot()


class HangingStreamAgent:
    """An agent whose run streams *parts* and then never ends by itself."""

    def __init__(self, parts: Iterable[Any]):
        self._parts = list(parts)
        self.parts_read = asyncio.Event()
        self.stopped = False

    async def astream(self, *_args, **_kwargs):
        try:
            for part in self._parts:
                yield part
            self.parts_read.set()
            await asyncio.Event().wait()
        finally:
            self.stopped = True

    async def aget_state(self, _config):
        return FakeStateSnapshot()


def model_call_start(call: str, *, namespace: Iterable[str] = ()) -> dict[str, Any]:
    """The boundary middleware's ``model_call`` start event for one provider call."""
    return stream_part(
        "custom", {"type": "model_call", "phase": "start", "call": call}, namespace
    )


def model_call_end(
    call: str, status: str = "clean", *, namespace: Iterable[str] = ()
) -> dict[str, Any]:
    """The matching end event: ``clean`` / ``error`` (finish_reason) / ``failed`` (raised)."""
    return stream_part(
        "custom",
        {"type": "model_call", "phase": "end", "call": call, "status": status},
        namespace,
    )


def whole_message(message) -> dict[str, Any]:
    """The reply of a model that does not stream."""
    return message_part(message)


def retry_event(
    *,
    cause: str = "exception",
    namespace: Iterable[str] = (),
    agent: str = "",
) -> dict[str, Any]:
    return stream_part(
        "custom",
        {
            "type": "model_retry",
            "attempt": 2,
            "wait_seconds": 1.0,
            "reason": "503: starting up",
            "budget_left_seconds": 50.0,
            "cause": cause,
            "agent": agent,
        },
        namespace,
    )
