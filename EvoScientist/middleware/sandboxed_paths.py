"""File tools on a sandboxed run take real paths, as commands do.

On a sandboxed run (``CustomSandboxBackend.sandboxed``) a file tool's path is
a path in the work folder, written in full or relative to it, or one of the
routes (``/skills/``, ``/memories/``) and deepagents' own internal folders.
Any other absolute path is refused before the tool runs, with the path to
use, instead of landing silently in a workspace folder of the same name.
The check reads the raw argument, before deepagents turns ``report.md`` into
``/report.md``, and hands the tool the work folder's real spelling, so the
results deepagents builds from it name real paths too.

``code_interpreter`` calls the read-only tools without any tool-call
middleware: there a path is still read as a path in the work folder.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import posixpath
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.messages import ToolMessage

from .. import paths
from .windows_paths import _PATH_ARGS

if TYPE_CHECKING:
    from langchain.agents.middleware.types import ToolCallRequest
    from langgraph.types import Command

# deepagents' own folders under the work folder (no ``artifacts_root`` is set),
# which old threads and offloaded results name with a leading ``/``.
_INTERNAL = ("/large_tool_results/", "/conversation_history/", "/blobs/")


def _under(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder.rstrip("/") + "/")


@dataclass(frozen=True)
class FileToolPaths:
    """Which paths one agent's file tools take on a sandboxed run.

    ``work_dir`` is the work folder, resolved; ``media_dirs`` the run's
    ``media/`` folder as configured and resolved (``--mode=run`` only);
    ``routes`` each route prefix with the resolved folders it serves.
    """

    work_dir: Path
    media_dirs: tuple[Path, ...]
    routes: tuple[tuple[str, tuple[Path, ...]], ...]

    @classmethod
    def of(cls, backend: Any) -> FileToolPaths | None:
        """The paths of *backend*'s agent on a sandboxed run, else None.

        Reads the sandbox state, so it is built with the agent.
        """
        from ..backends import route_folders, sandboxed_shell

        shell = sandboxed_shell(backend)
        if shell is None:
            return None
        routes = getattr(backend, "routes", None) or {}
        return cls(
            work_dir=shell.cwd,
            media_dirs=shell.media_dirs,
            routes=tuple(
                (prefix, route_folders(route)) for prefix, route in routes.items()
            ),
        )

    def _passes_as_written(self, value: str) -> bool:
        """A route or deepagents' internal folder: not a host path. A path
        written under the work folder is the work folder's, also when the
        work folder's real path starts like a route (``/skills/project``)."""
        if _under(posixpath.normpath(value), self.work_dir.as_posix()):
            return False
        return self._routed(value)

    def _routed(self, value: str) -> bool:
        prefixes = (*(prefix for prefix, _ in self.routes), *_INTERNAL)
        return any(
            value == prefix.rstrip("/") or value.startswith(prefix)
            for prefix in prefixes
        )

    def flagged(self, value: str) -> bool:
        """Whether the text of *value* names a path outside the work folder,
        not counting routes, internal folders and the media folder. Reads
        no file, so it gives the same answer whenever it is asked."""
        if self._passes_as_written(value):
            return False
        if value.startswith("~"):
            return True
        path = posixpath.normpath(posixpath.join(self.work_dir.as_posix(), value))
        folders = (self.work_dir, *self.media_dirs)
        return not any(_under(path, folder.as_posix()) for folder in folders)

    def check(self, value: str) -> tuple[str | None, str | None]:
        """``(path, None)``: the spelling to hand the tool; ``(None,
        refusal)``: why the path is refused. Resolves symlinks and case."""
        if self._passes_as_written(value):
            return value, None
        if value.startswith("~"):
            # The file tools do not expand it; joined to the work folder it
            # would name a folder called `~` there.
            return None, self.outside(value)
        written = Path(self.work_dir, value)
        try:
            if written.name in ("", ".", ".."):
                real = paths.normalize_path(written)
            else:
                # The last step stays as written: a link is reached as a link.
                real = paths.normalize_path(written.parent) / written.name
        except paths.PATH_ERRORS as exc:
            return None, f"Error: cannot read the path {value}: {exc}"
        found = self._locate(real)
        if found is None:
            return None, self.outside(value)
        prefix, folder, inner = found
        if prefix is not None:
            route = prefix if inner == "." else prefix + inner
            return None, (
                f"Error: {value} is in a folder the file tools reach "
                f"as {prefix}: use {route}."
            )
        spelled = (folder / inner).as_posix()
        if folder == self.work_dir and self._routed(spelled):
            # The tools' routing would hand this spelling to the route; the
            # work folder's backend reads `/rel` as its own path.
            return ("/" if inner == "." else f"/{inner}"), None
        return spelled, None

    def _folders(self) -> list[tuple[str | None, Path]]:
        """Each folder a path may lie in, with its route prefix (None for the
        work folder and the media folder), routes first: a route wins."""
        return [
            *(
                (prefix, folder)
                for prefix, folders in self.routes
                for folder in folders
            ),
            (None, self.work_dir),
            *((None, folder) for folder in self.media_dirs),
        ]

    def _locate(self, real: Path) -> tuple[str | None, Path, str] | None:
        """The folder *real* lies in, its route prefix and the path inside it.

        By the text first; then by file identity, for a spelling that
        ``normalize_path`` does not fold, such as another case on a
        case-insensitive filesystem (``/mnt/c`` under WSL): the nearest
        parent that is one of the folders. Identity only picks the folder the
        path is rebuilt under, so a false match (inode numbers reused across
        an overlay's layers or on a CIFS mount) cannot hand the tool a path
        outside that folder.
        """
        folders = self._folders()
        for prefix, folder in folders:
            if real.is_relative_to(folder):
                return prefix, folder, real.relative_to(folder).as_posix()
        identities = {}
        for prefix, folder in folders:
            with contextlib.suppress(OSError):
                stat = os.stat(folder)
                identities.setdefault((stat.st_dev, stat.st_ino), (prefix, folder))
        for parent in real.parents:
            try:
                stat = os.stat(parent)
            except OSError:
                continue
            if (match := identities.get((stat.st_dev, stat.st_ino))) is not None:
                return *match, real.relative_to(parent).as_posix()
        return None

    def outside(self, value: str) -> str:
        """The refusal of *value*, a path outside the work folder.

        An absolute path gets the work folder's path of the same name, for a
        model that still writes ``/report.md`` for a workspace file, unless it
        starts with the work folder's own top folder: then it is a host path
        written in full, and that name would glue one host path onto another.
        Known limit: with the work folder under ``/tmp``, ``/tmp/x`` gets no
        such hint either.
        """
        work = self.work_dir.as_posix()
        top = "/" + work.split("/")[1]
        same_name = (
            f" The work folder's path of the same name is "
            f"{posixpath.normpath(work + value)}."
            if value.startswith("/")
            and value != top
            and not value.startswith(top + "/")
            else ""
        )
        return (
            f"Error: {value} is outside the work folder {work}. File tools reach "
            f"the work folder, /skills/ and /memories/ only.{same_name} Reach "
            "files outside the work folder with commands (execute)."
        )


def _path_arg(request: ToolCallRequest) -> tuple[str, str] | None:
    call = request.tool_call
    arg = _PATH_ARGS.get(call.get("name", ""))
    value = (call.get("args") or {}).get(arg) if arg is not None else None
    return (arg, value) if isinstance(value, str) else None


class SandboxedFilePathMiddleware(AgentMiddleware):
    """Refuse a file-tool path outside the work folder on a sandboxed run,
    and hand an accepted one to the tool in its real spelling.

    Inside the approval middleware, so a reviewer's edit is checked, and
    outside ``FileDiffMiddleware``, which reads the file before the tool.
    Does nothing on a run without the sandbox.
    """

    name = "sandboxed_file_paths"

    def __init__(self, backend: Any) -> None:
        super().__init__()
        self.paths = FileToolPaths.of(backend)

    def _checked(self, request: ToolCallRequest) -> ToolCallRequest | ToolMessage:
        found = _path_arg(request) if self.paths is not None else None
        if found is None:
            return request
        arg, value = found
        call = request.tool_call
        path, refusal = self.paths.check(value)
        if call["name"] == "delete" and self.paths.flagged(value):
            # Its approval skipped the card for this text (``delete_when`` in
            # ``_build_hitl_interrupt_on``): refuse every path it skipped,
            # also one that resolves inside, naming the spelling to use.
            refusal = refusal or (
                f"Error: {value} is written outside the work folder; it is "
                f"{path} there: delete that path."
            )
            path = None
        if refusal is not None:
            return ToolMessage(
                refusal, name=call["name"], tool_call_id=call["id"], status="error"
            )
        if path == value:
            return request
        args = {**call["args"], arg: path}
        return request.override(tool_call={**call, "args": args})

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        checked = self._checked(request)
        if isinstance(checked, ToolMessage):
            return checked
        return handler(checked)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        if self.paths is None or _path_arg(request) is None:
            return await handler(request)
        # Resolving reads links, which the server refuses on the event loop.
        checked = await asyncio.to_thread(self._checked, request)
        if isinstance(checked, ToolMessage):
            return checked
        return await handler(checked)
