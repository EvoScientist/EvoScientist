"""Turn a thread's stored messages into the UI events a live turn emits.

Frontends replay a restored conversation from these events. Sub-agent
activity is not stored in the thread: a ``task`` call replays as its call and
final result only.
"""

import asyncio
import logging
from collections.abc import Collection, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from ..message_meta import (
    TURN_CLOSED_SOURCE,
    harness_label,
    message_source,
    message_text,
)
from ..middleware.tool_history_repair import _INTERRUPTED_RESULT
from .emitter import StreamEventEmitter
from .events import _as_message, _V3EventProcessor
from .state import paragraph_break
from .summarization import _extract_summary_message_text
from .tool_results import _extract_tool_content, is_file_change
from .utils import tool_result_succeeded
from .v3_payloads import (
    _as_raw_map,
    _reasoning_from_content,
    _strip_legacy_thinking_tags,
    _text_from_content,
)

_emit = StreamEventEmitter
logger = logging.getLogger(__name__)


def history_events(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """The events replaying *messages*, in order; malformed messages are skipped."""
    events: list[dict[str, Any]] = []
    call_names: dict[str, str] = {}
    # The turn's text so far, to separate its messages as the live stream does.
    turn_text = ""
    for raw in messages:
        try:
            message = _as_message(raw)
            if isinstance(message, HumanMessage):
                user_events = _user_events(message)
                if user_events:
                    turn_text = ""
                events.extend(user_events)
            elif isinstance(message, AIMessage):
                ai_events, text = _ai_events(message, turn_text, call_names)
                events.extend(ai_events)
                turn_text += text
            elif isinstance(message, ToolMessage):
                events.extend(_tool_events(message, call_names))
        except Exception:
            logger.debug(
                "Skipped a stored %s message in history replay",
                type(raw).__name__,
                exc_info=True,
            )
            continue
    return events


# How long the read of late results may take before the turn ends without them.
_LATE_RESULTS_SECONDS = 10.0


async def late_results(
    gateway: Any, target: Any, thread_id: str, call_ids: Collection[str]
) -> list[dict[str, Any]]:
    """The stored results of the last turn's calls *call_ids*, as replay
    events (``tool_result``, and ``file_change`` for a file write).

    For calls that ended while another one waited for the user, when the turn
    closes that pause instead of resuming it: no run streams their results,
    so only the thread has them. A failed read is logged and gives none.
    """
    if not call_ids:
        return []
    try:
        async with asyncio.timeout(_LATE_RESULTS_SECONDS):
            values = await gateway.get_state_values(target, thread_id)
    except Exception:
        logger.warning(
            "Could not read the results of thread %s", thread_id, exc_info=True
        )
        return []
    results: list[dict[str, Any]] = []
    for event in history_events(values.get("messages") or []):
        if event["type"] == "user_message" and not event.get("label"):
            results = []  # an earlier turn's, which may have the same call ids
        elif event["type"] in ("tool_result", "file_change"):
            results.append(event)
    return [event for event in results if event.get("id") in call_ids]


def _user_events(message: HumanMessage) -> list[dict[str, Any]]:
    # deepagents puts the summary of the compacted history in a user message.
    if message_source(message) == "summarization":
        summary = _extract_summary_message_text(message)
        return [_emit.summarization(summary).data] if summary else []
    source = message_source(message)
    if source is not None:
        label = harness_label(message)
        if label is None:
            logger.debug("Skipped a harness-added %s message in history replay", source)
            return []
        return [_emit.user_message("", label=label).data]
    # Typed text and attachment references are separate blocks.
    text = message_text(message.content).strip()
    return [_emit.user_message(text).data] if text else []


def _ai_events(
    message: AIMessage, turn_text: str, call_names: dict[str, str]
) -> tuple[list[dict[str, Any]], str]:
    events: list[dict[str, Any]] = []
    reasoning = message.additional_kwargs.get("reasoning_content")
    if not isinstance(reasoning, str) or not reasoning:
        reasoning = _reasoning_from_content(message.content)
    if reasoning:
        events.append(_emit.thinking(reasoning).data)
    text = _strip_legacy_thinking_tags(_text_from_content(message.content)).strip()
    if text:
        text = paragraph_break(turn_text, text) + text
        events.append(_emit.text(text).data)
    for raw_call in message.tool_calls:
        call_map = _as_raw_map(raw_call)
        call = (
            _V3EventProcessor._tool_call_from_message_block(call_map)
            if call_map is not None
            else None
        )
        if call is None:
            continue
        name, args, call_id = call
        call_names[call_id] = name
        events.append(_emit.tool_call(name, args, call_id).data)
    return events, text


def _tool_events(
    message: ToolMessage, call_names: dict[str, str]
) -> list[dict[str, Any]]:
    call_id = message.tool_call_id
    if not isinstance(call_id, str) or not call_id:
        return []
    name = message.name or call_names.get(call_id, "unknown")
    content, _ = _extract_tool_content(message)
    success = tool_result_succeeded(
        name, content, status=message.status, artifact=message.artifact
    )
    events = [
        _emit.tool_result(
            name, content, success, call_id, ended=_ended(message, content)
        ).data
    ]
    if is_file_change(message.artifact):
        events.append(_emit.file_change(call_id, message.artifact).data)
    return events


# deepagents' result for a call its PatchToolCallsMiddleware found unanswered.
_PATCHED_RESULT = "did not complete - no result was recorded"


def _ended(message: ToolMessage, content: str) -> str:
    """How a call that did not run to its end ended: rejected at an approval,
    or closed after an interrupted run; empty for any other result."""
    kwargs = message.additional_kwargs
    if kwargs.get("lc_source") == "hitl_interrupt_decision":
        data = kwargs.get("lc_data")
        if isinstance(data, dict) and data.get("decision") == "reject":
            return "rejected"
    if kwargs.get("lc_source") == TURN_CLOSED_SOURCE:
        data = kwargs.get("lc_data")
        asked = isinstance(data, dict) and data.get("asked")
        return "rejected" if asked else "interrupted"
    if message.status == "error" and (
        content == _INTERRUPTED_RESULT or _PATCHED_RESULT in content
    ):
        return "interrupted"
    return ""
