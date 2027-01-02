"""File tools on a sandboxed run take real paths, as commands do.

On a sandboxed run (``CustomSandboxBackend.sandboxed``) a file tool's path is
a path in the work folder, written in full or relative to it, or one of the
routes (``/skills/``, ``/memories/``) and deepagents' own internal folders.
A path outside the work folder and the routes is refused with the path to use,
instead of landing silently in a workspace folder of the same name. The check
reads the raw argument, before deepagents turns ``report.md`` into
``/report.md``.

``code_interpreter`` calls the read-only tools without any tool-call
middleware: there a path is still read as a path in the work folder.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import posixpath
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.messages import ToolMessage

from .. import paths
from ..backends import sandboxed_shell
from .windows_paths import _PATH_ARGS

if TYPE_CHECKING:
    from langchain.agents.middleware.types import ToolCallRequest
    from langgraph.types import Command

# Not host paths: the routes, and deepagents' own folders under the work folder
# (no ``artifacts_root`` is set), which old threads and offloaded results name
# with a leading ``/``.
_AS_WRITTEN = (
    "/skills",
    "/memories",
    "/large_tool_results",
    "/conversation_history",
    "/blobs",
)


def _as_written(path: str) -> bool:
    return any(Path(path).is_relative_to(folder) for folder in _AS_WRITTEN)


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
        self._shell = sandboxed_shell(backend)

    def _check(self, value: str, tool: str) -> tuple[str | None, str | None]:
        """``(path, None)``: the spelling to hand *tool*; ``(None, refusal)``:
        why the path is refused. Resolves symlinks and case; where *tool*
        takes a file, a link at the end stays one, for ``delete``."""
        work = self._shell.cwd
        # A work folder at /skills/project comes before the route.
        if _as_written(value) and not Path(value).is_relative_to(work):
            return value, None
        if value.startswith("~"):
            # The file tools do not expand it; joined to the work folder it
            # would name a folder called `~` there.
            return None, self._outside(value)
        written = work / value
        try:
            if _PATH_ARGS[tool] == "path" or written.name == "..":
                real = paths.normalize_path(written)
            else:
                real = paths.normalize_path(written.parent) / written.name
        except paths.PATH_ERRORS as exc:
            return None, f"Error: cannot read the path {value}: {exc}"
        found = self._locate(real)
        if found is None:
            return None, self._outside(value)
        route, root, inner = found
        if route is not None:
            return None, self._routed(value, tool, route, root, inner)
        path = (root / inner).as_posix()
        if root == work and _as_written(path):
            # The routing would take it; `/x` is the work folder's own `x`.
            path = posixpath.normpath(f"/{inner}")
        if tool in ("write_file", "edit_file"):
            # Here, while the path still shows a link in a listed folder: the
            # resolved one no longer does.
            if listed := self._shell._listed_file_error(path, written):
                return None, listed
        return path, None

    def _routed(self, value: str, tool: str, route: str, root: Path, inner: str) -> str:
        """The refusal of *value*, which lies in *route*'s folder *root*: the
        route to use, or why the route cannot do what *tool* asks there."""
        use = route if inner == "." else route + inner
        if route == "/skills/" and tool == "delete":
            return (
                f"Error: {value} is in a skills folder, which the file tools "
                "cannot delete from. To remove a skill, use "
                'skill_manager(action="uninstall", name=...).'
            )
        # The global and built-in folders: /skills/ writes the workspace's.
        installed = {Path(f).resolve() for f in self._shell.skills_dirs[-2:]}
        if tool in ("write_file", "edit_file") and root in installed:
            return (
                f"Error: {value} belongs to an installed skill, which you can "
                f"only read (as {use}). Writing {use} creates a copy for this "
                "workspace only, which overrides the installed skill here. Tell "
                "the user if they wanted the installed skill itself changed."
            )
        return (
            f"Error: {value} is in a folder the file tools reach as {route}: use {use}."
        )

    def _locate(self, real: Path) -> tuple[str | None, Path, str] | None:
        """The nearest folder *real* lies in, its route and the path inside it.

        By the text first, then by file identity, for a spelling that
        ``normalize_path`` does not fold (another case on ``/mnt/c`` under
        WSL). Identity only picks the folder the path is rebuilt under, so a
        false match cannot hand the tool a path outside that folder.
        """
        folders = self._shell.tool_folders
        for route, folder in folders:
            if real.is_relative_to(folder):
                return route, folder, real.relative_to(folder).as_posix()
        identities = {}
        for route, folder in folders:
            with contextlib.suppress(OSError):
                stat = os.stat(folder)
                identities.setdefault((stat.st_dev, stat.st_ino), (route, folder))
        for parent in (real, *real.parents):
            try:
                stat = os.stat(parent)
            except OSError:
                continue
            if (match := identities.get((stat.st_dev, stat.st_ino))) is not None:
                return *match, real.relative_to(parent).as_posix()
        return None

    def _outside(self, value: str) -> str:
        """The refusal of *value*, a path outside the work folder.

        ``/report.md`` gets the work folder's path of the same name, except
        under the work folder's own top folder, where that would glue one host
        path onto another.
        """
        work = self._shell.cwd.as_posix()
        top = "/" + work.split("/")[1]
        same_name = (
            f" The work folder's path of the same name is "
            f"{posixpath.normpath(work + value)}."
            if value.startswith("/") and not f"{value}/".startswith(f"{top}/")
            else ""
        )
        return (
            f"Error: {value} is outside the work folder {work}. File tools reach "
            f"the work folder, /skills/ and /memories/ only.{same_name} Reach "
            "files outside the work folder with commands (execute)."
        )

    def _checked(self, request: ToolCallRequest) -> ToolCallRequest | ToolMessage:
        found = _path_arg(request) if self._shell is not None else None
        if found is None:
            return request
        arg, value = found
        call = request.tool_call
        path, refusal = self._check(value, call["name"])
        if refusal is not None:
            return ToolMessage(
                refusal, name=call["name"], tool_call_id=call["id"], status="error"
            )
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
        if self._shell is None or _path_arg(request) is None:
            return await handler(request)
        # Resolving reads links, which the server refuses on the event loop.
        checked = await asyncio.to_thread(self._checked, request)
        if isinstance(checked, ToolMessage):
            return checked
        return await handler(checked)
