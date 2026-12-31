"""Tool result extraction helpers for stream events."""

from contextlib import suppress

from langchain_core.messages import ToolMessage
from langgraph.types import Command
from pydantic import ValidationError

from .payloads import _as_raw_map


def _extract_tool_content(msg: ToolMessage) -> tuple[str, bool]:
    """Extract display-safe content from a ToolMessage.

    DeepAgents ``read_file`` returns a binary file (an image, a PDF, audio)
    as a base64 content block with
    ``additional_kwargs["read_file_media_type"]`` set. Stringifying that would
    dump huge base64 data into the display.
    """
    additional = msg.additional_kwargs
    media_type = additional.get("read_file_media_type", "")
    if media_type:
        file_path = additional.get("read_file_path", "") or msg.name or "file"
        is_image = media_type.startswith("image/")
        shown = "Image displayed" if is_image else "File read"
        return f"[OK] {shown}: {file_path} ({media_type})", is_image

    content = msg.content
    if isinstance(content, list):
        for block in content:
            block_map = _as_raw_map(block)
            if block_map is not None:
                if block_map.get("type") == "image" or "base64" in block_map:
                    return "[OK] Image displayed", True

        parts: list[str] = []
        for block in content:
            block_map = _as_raw_map(block)
            if block_map is not None:
                text = block_map.get("text")
                if text:
                    parts.append(str(text))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts) if parts else str(content), False

    return str(content), False


def _as_tool_message(message: object) -> ToolMessage | None:
    """*message* if it is a tool's, also in the form that a server sends."""
    if isinstance(message, ToolMessage):
        return message
    message_map = _as_raw_map(message)
    if message_map is not None and message_map.get("type") == "tool":
        with suppress(ValidationError):
            return ToolMessage.model_validate(message_map)
    return None


def _command_tool_message(output: object, tool_call_id: str) -> ToolMessage | None:
    """The result of call *tool_call_id* in a tool's ``Command`` output.

    Tools such as ``ask_user`` and ``task`` return a ``Command`` whose update
    carries their ``ToolMessage``. The local path hands over the ``Command``;
    the server path hands over its serialized form, with the message as a
    dict.
    """
    if not tool_call_id:
        return None
    if isinstance(output, Command):
        update = _as_raw_map(output.update)
    else:
        output_map = _as_raw_map(output)
        if output_map is None:
            return None
        update = _as_raw_map(output_map.get("update"))
    if update is None:
        return None
    messages = update.get("messages")
    if not isinstance(messages, list):
        return None
    for message in map(_as_tool_message, messages):
        if message is not None and message.tool_call_id == tool_call_id:
            return message
    return None


def is_file_change(artifact: object) -> bool:
    """Whether a tool result's *artifact* is a file change, as
    ``middleware.file_diffs`` stores it."""
    return (
        isinstance(artifact, dict)
        and isinstance(artifact.get("path"), str)
        and any(key in artifact for key in ("diff", "truncated", "deleted"))
    )
