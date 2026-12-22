"""``execute``'s ``extra_write_paths``: paths one command may write beyond
the sandbox's write scope, approved by a person on every call.

The field is offered to the model only on a sandboxed run that can pause for
a person: the model's ``execute`` gets deepagents' schema plus the field, and
its description one more line. After each model reply the paths of every call
that carries the field are checked off the event loop, and the verdict is kept
in the graph state, where the approval rule reads it: a refused call gets no
card, any other one always gets one. When the call runs, its paths (a
reviewer's edit included: this middleware sits inside the approval one) are
checked again and handed to the backend for that one command.
"""

from __future__ import annotations

import asyncio
import functools
import os
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, NotRequired

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    PrivateStateAttr,
)
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import Field, create_model

from .. import paths
from ..backends import (
    EXTRA_WRITE_PATHS,
    CustomSandboxBackend,
    carries_extra_write_paths,
    current_extra_write_paths,
    is_extra_write_paths_call,
)

if TYPE_CHECKING:
    from langchain.agents.middleware.types import (
        ModelRequest,
        ModelResponse,
        ToolCallRequest,
    )
    from langchain_core.tools import BaseTool
    from langgraph.types import Command

VERDICTS_KEY = "extra_write_paths_verdicts"
_EXECUTE = "execute"
_BACKGROUND = "run_in_background"

_FIELD_DESCRIPTION = (
    "Only when this command must write outside the workspace: the files or "
    "folders it writes there (absolute, ~, or relative to the working folder). "
    "A person approves each such call."
)
_LINE = (
    "\n\nextra_write_paths: when a command must write outside the workspace, "
    "list the files or folders it writes there; a person approves each such "
    "call, and the paths apply to that command and the processes it starts, "
    "not to later commands. A folder covers "
    "everything below it. A path must exist: when a program creates or "
    "replaces a file (git config --global writes ~/.gitconfig.lock), name its "
    "folder. Prefer writing in the workspace; a folder the user writes to "
    "often can be added to sandbox_writable_paths in their config instead."
)
_BACKGROUND_REFUSAL = (
    "The job did not start: run_in_background does not take extra_write_paths. "
    "That field belongs to execute, for one command a person approves. A long "
    "job writes in the workspace, or in a folder the user adds to "
    "sandbox_writable_paths in their config."
)


class ExtraWritePathsState(AgentState):
    """The verdict on each call of the last model reply that carries the
    field, by call id: its refusal, or the resolved paths it may write."""

    extra_write_paths_verdicts: NotRequired[
        Annotated[dict[str, str | list[str]], PrivateStateAttr]
    ]


def _shell(backend: Any) -> CustomSandboxBackend | None:
    shell = getattr(backend, "default", backend)
    return shell if isinstance(shell, CustomSandboxBackend) else None


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def extra_write_paths_problem(value: Any, backend: Any) -> str | tuple[str, ...]:
    """The refusal for ``extra_write_paths`` *value* on *backend*'s run, or
    the paths to add, absolute and resolved.

    ``~`` is expanded and a relative path starts in the backend's working
    folder (the run folder in ``--mode=run``). Reads the filesystem.
    """
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(p, str) and p.strip() for p in value)
    ):
        return (
            "The command did not run: extra_write_paths must be a list of "
            "paths (files or folders), none of them empty."
        )
    shell = _shell(backend)
    if shell is None or shell.run_never_pauses():
        return (
            "The command did not run: this run never pauses for a person, so "
            "it cannot be given extra_write_paths. Write in the workspace "
            "instead, or report that the command needs to write elsewhere."
        )
    if not shell.command_sandbox.state.on:
        return (
            "The command did not run: commands here run without the sandbox, "
            "so extra_write_paths does not apply. Run it without that field."
        )
    own = {
        "config": Path(os.path.realpath(paths.CONFIG_DIR)),
        "data": Path(os.path.realpath(paths.DATA_DIR)),
        "memories": Path(os.path.realpath(paths.MEMORIES_DIR)),
    }
    resolved: list[str] = []
    for named in value:
        # The filesystem calls below raise on a NUL byte.
        if "\0" in named:
            return f"The command did not run: {named!r} is not a usable path."
        path = Path(os.path.realpath(shell.cwd / os.path.expanduser(named)))
        shown = named if named == str(path) else f"{named} ({path})"
        if path == Path(path.anchor):
            return f"The command did not run: {shown} is the filesystem root."
        folder = next((k for k, root in own.items() if _inside(path, root)), None)
        if folder is not None:
            return (
                f"The command did not run: {shown} is EvoScientist's {folder} "
                "folder or lies inside it, which commands may never write."
            )
        if sys.platform.startswith("linux") and not os.path.exists(path):
            return (
                f"The command did not run: {shown} in extra_write_paths does "
                "not exist, and a path is never widened to its parent. For a "
                "program that creates or replaces a file there, name its folder."
            )
        resolved.append(str(path))
    refused = shell.command_sandbox.refusal(resolved)
    if refused is not None:
        return f"The command did not run: {refused}"
    return tuple(dict.fromkeys(resolved))


def _verdict(tool_call: dict[str, Any], state: Any) -> str | list[str] | None:
    """The verdict kept for *tool_call* before the card, if any."""
    verdicts = (state or {}).get(VERDICTS_KEY) or {}
    return verdicts.get(tool_call.get("id") or "")


def _refusal(tool_call: dict[str, Any], state: Any) -> str | None:
    """The refusal kept for *tool_call* before the card, if any."""
    verdict = _verdict(tool_call, state)
    return verdict if isinstance(verdict, str) else None


def approval_override(request: Any) -> bool | None:
    """For the approval rule: ``True`` when the call must be asked about (an
    ``execute`` call with ``extra_write_paths`` that may run), ``False`` when
    it must not (they were refused: the tool returns the refusal), ``None``
    for any other call, the key on another tool included."""
    tool_call = getattr(request, "tool_call", None) or {}
    if not is_extra_write_paths_call(tool_call):
        return None
    return _refusal(tool_call, getattr(request, "state", None)) is None


def holds_extra_write_paths(state: Any) -> bool:
    """Whether the last model reply holds an ``execute`` call with
    ``extra_write_paths`` that may run: under a session's "approve all" its
    gated calls are then all asked about, so a resume answers every one."""
    messages = (state or {}).get("messages") or []
    last = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    if last is None:
        return False
    return any(
        call.get("name") == _EXECUTE
        and carries_extra_write_paths(call.get("args"))
        and _refusal(call, state) is None
        for call in last.tool_calls
    )


@functools.cache
def _schema_with_field(base: type) -> type:
    return create_model(
        f"{base.__name__}WithExtraWritePaths",
        __base__=base,
        extra_write_paths=(
            list[str] | None,
            Field(default=None, description=_FIELD_DESCRIPTION),
        ),
    )


class ExtraWritePathsMiddleware(AgentMiddleware):
    """Offer, check and apply ``execute``'s ``extra_write_paths``.

    Sits inside the approval middleware, so the call it runs is the one a
    reviewer approved or edited.
    """

    name = "extra_write_paths"
    state_schema = ExtraWritePathsState

    def __init__(self, backend: Any) -> None:
        super().__init__()
        self._backend = backend

    # -- the model's schema ------------------------------------------------ #
    def _offered(self) -> bool:
        shell = _shell(self._backend)
        # The sandbox first: without it the run's config is not read.
        return (
            shell is not None
            and shell.command_sandbox.state.on
            and not shell.run_never_pauses()
        )

    def _with_field(self, request: ModelRequest, offered: bool) -> ModelRequest:
        if not offered:
            return request

        def extended(tool: BaseTool | dict) -> BaseTool | dict:
            if getattr(tool, "name", None) != _EXECUTE:
                return tool
            return tool.model_copy(
                update={
                    "args_schema": _schema_with_field(tool.args_schema),
                    "description": tool.description + _LINE,
                }
            )

        return request.override(tools=[extended(t) for t in request.tools])

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(self._with_field(request, self._offered()))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        shell = _shell(self._backend)
        if shell is None or (
            shell.command_sandbox.state_known and not shell.command_sandbox.state.on
        ):
            offered = False
        else:
            # The sandbox's state is decided on its first read, which runs
            # git; the run's config may be read from disk.
            offered = await asyncio.to_thread(self._offered)
        return await handler(self._with_field(request, offered))

    # -- the verdicts the approval rule reads ------------------------------ #
    def _verdicts(self, state: Any) -> dict[str, Any] | None:
        """Each call's verdict. A call that may run shows its paths resolved
        on the card, so the person sees the folders that will be bound."""
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        verdicts: dict[str, str | list[str]] = {}
        update: dict[str, Any] = {}
        if isinstance(last, AIMessage):
            calls = []
            for call in last.tool_calls:
                if carries_extra_write_paths(call.get("args")):
                    if call.get("name") == _BACKGROUND:
                        verdicts[call["id"]] = _BACKGROUND_REFUSAL
                    elif call.get("name") == _EXECUTE:
                        found = extra_write_paths_problem(
                            call["args"][EXTRA_WRITE_PATHS], self._backend
                        )
                        if isinstance(found, str):
                            verdicts[call["id"]] = found
                        else:
                            verdicts[call["id"]] = list(found)
                            args = {**call["args"], EXTRA_WRITE_PATHS: list(found)}
                            call = {**call, "args": args}
                calls.append(call)
            if calls != last.tool_calls:
                update["messages"] = [last.model_copy(update={"tool_calls": calls})]
        # A reply whose calls carry the field replaces them all; another
        # reply's calls never read them.
        if verdicts:
            update[VERDICTS_KEY] = verdicts
        return update or None

    def after_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        return self._verdicts(state)

    async def aafter_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        if isinstance(last, AIMessage) and any(
            is_extra_write_paths_call(call) for call in last.tool_calls
        ):
            # The check reads the filesystem.
            return await asyncio.to_thread(self._verdicts, state)
        return self._verdicts(state)

    # -- the call ---------------------------------------------------------- #
    def _paths(self, request: ToolCallRequest) -> tuple[str, ...] | ToolMessage:
        """The paths to add for a call that carries the field, or its refusal.
        Checks the call as it runs now: a reviewer may have edited its paths
        after the verdict. deepagents' ``execute`` ignores the field itself."""
        tool_call = request.tool_call
        if tool_call.get("name") == _BACKGROUND:
            found: str | tuple[str, ...] = _BACKGROUND_REFUSAL
        else:
            named = tool_call["args"][EXTRA_WRITE_PATHS]
            verdict = _verdict(tool_call, request.state)
            # Refused before the card: the call was never asked about.
            found = _refusal(tool_call, request.state) or extra_write_paths_problem(
                named, self._backend
            )
            # The card showed these resolved paths; a link changed since then
            # would bind another folder. A reviewer's edit is checked as is.
            if named == verdict and isinstance(found, tuple) and list(found) != named:
                found = (
                    "The command did not run: a path in extra_write_paths "
                    "leads elsewhere than when it was approved (a link changed). "
                    "Ask again with the paths it needs now."
                )
        if isinstance(found, str):
            return ToolMessage(
                content=found,
                tool_call_id=tool_call["id"],
                name=tool_call.get("name"),
                status="error",
            )
        return found

    @staticmethod
    def _applies(request: ToolCallRequest) -> bool:
        return request.tool_call.get("name") in (
            _EXECUTE,
            _BACKGROUND,
        ) and carries_extra_write_paths(request.tool_call.get("args"))

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        if not self._applies(request):
            return handler(request)
        extra = self._paths(request)
        if isinstance(extra, ToolMessage):
            return extra
        token = current_extra_write_paths.set(extra)
        try:
            return handler(request)
        finally:
            current_extra_write_paths.reset(token)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        if not self._applies(request):
            return await handler(request)
        # The check reads the filesystem.
        extra = await asyncio.to_thread(self._paths, request)
        if isinstance(extra, ToolMessage):
            return extra
        token = current_extra_write_paths.set(extra)
        try:
            return await handler(request)
        finally:
            current_extra_write_paths.reset(token)
