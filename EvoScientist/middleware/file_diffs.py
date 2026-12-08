"""Middleware that records what the file tools changed.

deepagents' ``write_file`` and ``edit_file`` only report that a file was
updated. This middleware reads the file through the agent's backend before and
after the call and stores a unified diff in the result's ``artifact``, which
the model never sees. Frontends can then show a reviewable diff, also when a
conversation is restored.

The diff is capped, because a stored artifact is re-sent with the message list
on every later step of the thread. It is a snapshot of the file before and
after the call: another agent writing the same file at that moment shows up in
it too.
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import posixpath
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deepagents.backends import CompositeBackend, FilesystemBackend
from deepagents.backends.utils import validate_path
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.messages import ToolMessage

if TYPE_CHECKING:
    from deepagents.backends.protocol import (
        BackendProtocol,
        FileDownloadResponse,
        LsResult,
    )
    from langchain.agents.middleware.types import ToolCallRequest
    from langgraph.types import Command

# The file tools whose change is recorded, all with their path in ``file_path``.
_WRITE_TOOLS = frozenset({"write_file", "edit_file"})
_DELETE_TOOL = "delete"

# Longest diff text stored; above it only the line counts are kept.
DIFF_MAX_CHARS = 64_000
# Old plus new text above which no diff is computed: ``difflib`` slows down
# sharply on large inputs (seconds for a few hundred KB).
DIFF_INPUT_MAX_CHARS = 256_000

logger = logging.getLogger(__name__)

# A file that exists but cannot be diffed: binary or unreadable.
_UNREADABLE = object()
# A file too large to diff.
_TOO_LARGE = object()

_NO_NEWLINE = "\\ No newline at end of file\n"


def _lines(text: str) -> list[str]:
    """*text*'s lines with their newline; split on ``\\n`` only, as ``diff``
    does (``str.splitlines`` also splits at form feeds and Unicode breaks)."""
    parts = text.split("\n")
    return [f"{part}\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def file_change(path: str, old: str | None, new: str) -> dict[str, Any]:
    """The change from *old* (``None``: no file) to *new*, as stored."""
    if len(old or "") + len(new) > DIFF_INPUT_MAX_CHARS:
        return {"path": path, "truncated": True}
    lines = list(
        difflib.unified_diff(
            _lines(old or ""),
            _lines(new),
            fromfile=path,
            tofile=path,
        )
    )
    # A last line without a newline gets the marker ``diff`` writes.
    lines = [
        line if line.endswith("\n") else f"{line}\n{_NO_NEWLINE}" for line in lines
    ]
    added = sum(1 for line in lines[2:] if line.startswith("+"))
    removed = sum(1 for line in lines[2:] if line.startswith("-"))
    change: dict[str, Any] = {
        "path": path,
        "added": added,
        "removed": removed,
        "created": old is None,
    }
    diff = "".join(lines)
    if len(diff) > DIFF_MAX_CHARS:
        change["truncated"] = True
    else:
        change["diff"] = diff
    return change


def _text(response: FileDownloadResponse) -> str | object | None:
    """A downloaded file's text; ``None`` when it does not exist."""
    if response.error == "file_not_found":
        return None
    content = response.content
    if response.error is not None or content is None:
        return _UNREADABLE
    if len(content) > DIFF_INPUT_MAX_CHARS:
        return _TOO_LARGE
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return _UNREADABLE


class FileDiffMiddleware(AgentMiddleware):
    """Store the change a file tool made in its result's ``artifact``."""

    name = "file_diffs"

    def __init__(self, backend: BackendProtocol) -> None:
        super().__init__()
        self._backend = backend

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        name, path = _file_target(request)
        if path is None:
            return handler(request)
        before = (
            self._read(path, size_first=name == "write_file")
            if name in _WRITE_TOOLS
            else None
        )
        result = handler(request)
        after = self._read(path) if name in _WRITE_TOOLS else None
        return _reported(request, _with_change(result, name, path, before, after))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        name, path = _file_target(request)
        if path is None:
            return await handler(request)
        before = (
            await self._aread(path, size_first=name == "write_file")
            if name in _WRITE_TOOLS
            else None
        )
        result = await handler(request)
        after = await self._aread(path) if name in _WRITE_TOOLS else None
        # ``difflib`` is CPU-bound; the server's loop serves every other run.
        changed = await asyncio.to_thread(
            _with_change, result, name, path, before, after
        )
        return _reported(request, changed)

    # ``write_file`` may overwrite a file of any size, and a download reads
    # all of it: its size is checked first (``edit_file`` reads the file
    # itself anyway).
    def _read(self, path: str, *, size_first: bool = False) -> str | object | None:
        if size_first and self._listed_too_large(path):
            return _TOO_LARGE
        try:
            (response,) = self._backend.download_files([path])
        except Exception:
            logger.debug("Could not read %s for its diff", path, exc_info=True)
            return _UNREADABLE
        return _text(response)

    async def _aread(
        self, path: str, *, size_first: bool = False
    ) -> str | object | None:
        if size_first and await self._alisted_too_large(path):
            return _TOO_LARGE
        try:
            (response,) = await self._backend.adownload_files([path])
        except Exception:
            logger.debug("Could not read %s for its diff", path, exc_info=True)
            return _UNREADABLE
        return _text(response)

    def _listed_too_large(self, path: str) -> bool:
        too_large = _local_too_large(self._backend, path)
        if too_large is not None:
            return too_large
        try:
            return _too_large(self._backend.ls(_parent(path)), path)
        except Exception:
            # Not listed: the download reads it.
            return False

    async def _alisted_too_large(self, path: str) -> bool:
        too_large = await asyncio.to_thread(_local_too_large, self._backend, path)
        if too_large is not None:
            return too_large
        try:
            return _too_large(await self._backend.als(_parent(path)), path)
        except Exception:
            return False


def _local_file(backend: BackendProtocol, path: str) -> Path | None:
    """The disk file a filesystem tier maps *path* to, as the tool resolves it;
    ``None`` for any other backend."""
    if isinstance(backend, CompositeBackend):
        backend, path = backend._get_backend_and_key(path)
    if not isinstance(backend, FilesystemBackend):
        return None
    try:
        return backend._resolve_path(path)
    except (ValueError, OSError, RuntimeError):
        return None


def _local_too_large(backend: BackendProtocol, path: str) -> bool | None:
    """Whether the disk file *path* maps to is over the cap; ``None`` when
    the backend does not keep it on disk."""
    local = _local_file(backend, path)
    if local is None:
        return None
    try:
        return local.stat().st_size > DIFF_INPUT_MAX_CHARS
    except OSError:
        # Missing or unreadable: the download says which.
        return False


def _parent(path: str) -> str:
    return posixpath.dirname(path) or "/"


def _too_large(listing: LsResult, path: str) -> bool:
    """Whether the folder *listing* gives *path* a size over the cap.

    Backends report sizes best effort: an unknown size is not too large.
    """
    for entry in getattr(listing, "entries", None) or ():
        if entry.get("path", "").rstrip("/") == path:
            size = entry.get("size")
            return isinstance(size, int) and size > DIFF_INPUT_MAX_CHARS
    return False


def _reported(
    request: ToolCallRequest, result: ToolMessage | Command[Any]
) -> ToolMessage | Command[Any]:
    """Send the stored change to the stream as a ``file_change`` custom event.

    The tool's own result event is sent from inside the tool, before this
    middleware sees the result, so it cannot carry the change.
    """
    change = result.artifact if isinstance(result, ToolMessage) else None
    writer = getattr(getattr(request, "runtime", None), "stream_writer", None)
    if not isinstance(change, dict) or writer is None:
        return result
    try:
        writer(
            {
                "type": "file_change",
                "tool_call_id": result.tool_call_id,
                "file_change": change,
            }
        )
    except Exception:
        logger.debug("file_change: stream_writer raised; ignoring", exc_info=True)
    return result


def _file_target(request: ToolCallRequest) -> tuple[str, str | None]:
    """The tool's name, and the path it changes when it is a file tool.

    A reviewer's edit at an approval is read from the state, as the approval
    middleware, which runs inside this one, reads it.
    """
    edited = (getattr(request, "state", None) or {}).get("hitl_edited_tool_calls")
    call = (edited or {}).get(request.tool_call.get("id")) or request.tool_call
    name = call.get("name") or ""
    if name not in _WRITE_TOOLS and name != _DELETE_TOOL:
        return name, None
    path = (call.get("args") or {}).get("file_path")
    if not isinstance(path, str) or not path:
        return name, None
    # The path the tool itself uses, so a routed backend reads the same file.
    try:
        return name, validate_path(path)
    except ValueError:
        return name, None


def _with_change(
    result: ToolMessage | Command[Any],
    name: str,
    path: str,
    before: str | object | None,
    after: str | object | None,
) -> ToolMessage | Command[Any]:
    if (
        not isinstance(result, ToolMessage)
        or result.status == "error"
        or result.artifact is not None
    ):
        return result
    if name == _DELETE_TOOL:
        change: dict[str, Any] = {"path": path, "deleted": True}
    elif before is _TOO_LARGE or after is _TOO_LARGE:
        change = {"path": path, "truncated": True}
    elif before is _UNREADABLE or not isinstance(after, str) or before == after:
        # Nothing to show: unreadable, or the file did not change.
        return result
    else:
        change = file_change(path, before, after)  # type: ignore[arg-type]
    return result.model_copy(update={"artifact": change})
