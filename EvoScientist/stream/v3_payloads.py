"""Small helpers for raw LangGraph stream payloads."""

import re
from collections.abc import Mapping
from typing import Any, cast

from langchain_core.messages import AIMessage, AIMessageChunk

RawMap = Mapping[str, object]

_THINKING_TAG_RE = re.compile(r"<thinking>.*?</thinking>", re.DOTALL)


def _as_raw_map(value: object) -> RawMap | None:
    if not isinstance(value, Mapping):
        return None
    if not all(isinstance(key, str) for key in value):
        return None
    return cast("RawMap", value)


def _strip_legacy_thinking_tags(content: str) -> str:
    """Remove ``<thinking>...</thinking>`` tags from content strings."""
    return _THINKING_TAG_RE.sub("", content)


def _event_namespace(event: Mapping[str, object]) -> tuple[str, ...]:
    params = _as_raw_map(event.get("params")) or {}
    namespace = params.get("namespace")
    if not isinstance(namespace, list | tuple):
        return ()
    return tuple(str(part) for part in namespace)


# The functional task the goal middleware drafts criteria in, and where its
# run sits: below that middleware's start hook. It is no sub-agent, so nothing
# ever registers its namespace.
GOAL_DRAFT_TASK = "draft_goal"
GOAL_DRAFT_LINEAGE = ("GoalMiddleware.before_agent", GOAL_DRAFT_TASK)

# The grader the rubric middleware runs in its end hook. It is the harness's
# own check, shown through the rubric lines and never as a sub-agent.
RUBRIC_GRADER_LINEAGE = ("EvoRubricMiddleware.after_agent",)


def _under(namespace: tuple[str, ...], lineage: tuple[str, ...]) -> bool:
    """Whether *namespace* starts with the nodes named in *lineage*."""
    return len(namespace) >= len(lineage) and all(
        part.split(":", 1)[0] == name
        for part, name in zip(namespace, lineage, strict=False)
    )


def _as_stream_part(event: Mapping[str, object]) -> dict[str, Any]:
    """A server event in the shape of a local run's stream parts."""
    params = _as_raw_map(event.get("params")) or {}
    return {
        "type": event.get("method"),
        "ns": _event_namespace(event),
        "data": params.get("data"),
    }


def _usage_counts(usage: Mapping[str, object] | None) -> tuple[int, int]:
    if not usage:
        return 0, 0
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    return (
        input_tokens if isinstance(input_tokens, int) else 0,
        output_tokens if isinstance(output_tokens, int) else 0,
    )


def _text_from_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue
            block_map = _as_raw_map(block)
            if block_map is not None:
                text = block_map.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _reasoning_content(message: AIMessage) -> str:
    reasoning = message.additional_kwargs.get("reasoning_content")
    return reasoning if isinstance(reasoning, str) else ""


def _reasoning_from_message(message: AIMessage) -> str:
    return _reasoning_content(message) or "".join(
        block.get("reasoning") or "" for block in message.content_blocks
    )


def _thinking_and_text(message: AIMessage) -> list[tuple[str, str]]:
    """What *message* shows, in turn: a whole one's thinking and text, a chunk's
    block by block."""
    if not isinstance(message, AIMessageChunk):
        return [(_reasoning_from_message(message), _text_from_content(message.content))]
    pairs = [
        (block.get("reasoning") or "", block.get("text") or "")
        for block in message.content_blocks
    ]
    if any(thinking for thinking, _ in pairs):
        return pairs
    # What an OpenAI-compatible server sends as thinking is in no block.
    return [(_reasoning_content(message), ""), *pairs]
