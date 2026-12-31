"""``execute``'s ``extra_write_paths``: paths one command may write beyond
the sandbox's write scope, approved by a person on every call.

The field is offered only on a sandboxed run that can pause for a person.
After each reply the calls that carry it are checked, and the verdicts kept in
the graph state for the approval rule: a refused call gets no card, any other
one always does. The call is checked again when it runs, since a reviewer may
have edited it.
"""

from __future__ import annotations

import asyncio
import functools
import os
import sys
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, NotRequired

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    PrivateStateAttr,
)
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command
from pydantic import Field, create_model

from .. import paths
from ..backends import (
    EXTRA_WRITE_PATHS,
    CustomSandboxBackend,
    current_extra_write_paths,
    is_extra_write_paths_call,
)
from ..sandbox.scope import resolved

if TYPE_CHECKING:
    from langchain.agents.middleware.types import (
        ModelRequest,
        ModelResponse,
        ToolCallRequest,
    )
    from langchain_core.tools import BaseTool

_FIELD_DESCRIPTION = "Absolute, ~, or relative to the working folder."
# Seatbelt goes by the path; the Linux launchers mount or open it, so there it
# has to exist.
_WHICH_PATHS = (
    "Name every file it writes, also one that does not exist yet (git config "
    "--global writes ~/.gitconfig.lock too), or their folder. "
    if sys.platform == "darwin"
    else "A path must exist: when a program creates or replaces a file (git "
    "config --global writes ~/.gitconfig.lock), name its folder. "
)
_LINE = (
    "\n\nextra_write_paths: when a command must write outside the workspace, "
    "list the files or folders it writes there; a person approves each such "
    "call, and the paths apply to that command and the processes it starts, "
    "not to later commands. A folder covers "
    f"everything below it. {_WHICH_PATHS}Prefer writing in the workspace; a "
    "folder the user writes to often can be added to sandbox_writable_paths in "
    "their config instead."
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


def _check(
    call: dict[str, Any], shell: CustomSandboxBackend, *, asked: bool = False
) -> str | list[str]:
    """The refusal for a call that carries the field, or its paths, absolute
    and resolved. Reads the filesystem. ``asked``: a person decided on it, so
    the run's config no longer counts."""
    if call["name"] == "run_in_background":
        return _BACKGROUND_REFUSAL
    value = call["args"][EXTRA_WRITE_PATHS]
    if not isinstance(value, list) or not all(
        isinstance(p, str) and p.strip() for p in value
    ):
        return (
            "The command did not run: extra_write_paths must be a list of "
            "paths (files or folders), none of them empty."
        )
    if shell.run_never_pauses() and not asked:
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
        "config": resolved(paths.CONFIG_DIR),
        "data": resolved(paths.DATA_DIR),
        "memories": resolved(paths.MEMORIES_DIR),
    }
    found: list[str] = []
    for named in value:
        try:
            path = resolved(shell.cwd / os.path.expanduser(named))
        except ValueError:  # a NUL byte, or half of a surrogate pair
            return f"The command did not run: {named!r} is not a usable path."
        shown = named if named == str(path) else f"{named} ({path})"
        if path == Path(path.anchor):
            return f"The command did not run: {shown} is the filesystem root."
        folder = next((k for k, root in own.items() if path.is_relative_to(root)), None)
        if folder is not None:
            return (
                f"The command did not run: {shown} is EvoScientist's {folder} "
                "folder or lies inside it, which commands may never write."
            )
        found.append(str(path))
    refused = shell.command_sandbox.refusal(found)
    if refused is not None:
        return f"The command did not run: {refused}"
    return list(dict.fromkeys(found))


def _saved(request: ModelRequest) -> bool:
    """Whether the state holds verdicts from an earlier reply."""
    return bool(
        (getattr(request, "state", None) or {}).get("extra_write_paths_verdicts")
    )


def _verdict(call: dict[str, Any], state: Any) -> str | list[str] | None:
    """The verdict kept for *call* before the card, if any."""
    return (state.get("extra_write_paths_verdicts") or {}).get(call["id"])


def approval_override(request: Any) -> bool | None:
    """For the approval rule: whether to ask about a call whatever the run's
    config says, or ``None`` to go by the config.

    A call that carries the field is asked about unless it was refused. Then so
    is every gated call of that reply, so a resume answers each one.
    """
    state = getattr(request, "state", None) or {}

    def asked(call: Any) -> bool:
        return is_extra_write_paths_call(call) and not isinstance(
            _verdict(call, state), str
        )

    call = getattr(request, "tool_call", None)
    if is_extra_write_paths_call(call):
        return asked(call)
    messages = state.get("messages") or []
    last = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    return True if last and any(map(asked, last.tool_calls)) else None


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


def _extended(tool: BaseTool | dict) -> BaseTool | dict:
    schema = getattr(tool, "args_schema", None)
    # An MCP tool may have the name too; its schema is a dict.
    if getattr(tool, "name", None) != "execute" or not isinstance(schema, type):
        return tool
    return tool.model_copy(
        update={
            "args_schema": _schema_with_field(schema),
            "description": tool.description + _LINE,
        }
    )


class ExtraWritePathsMiddleware(AgentMiddleware):
    """Offer, check and apply ``execute``'s ``extra_write_paths``.

    Sits inside the approval middleware, so the call it runs is the one a
    reviewer approved or edited. Its checks read the filesystem and may run
    git, so the async hooks run them off the event loop.
    """

    name = "extra_write_paths"
    state_schema = ExtraWritePathsState

    def __init__(self, backend: Any) -> None:
        super().__init__()
        self._shell: CustomSandboxBackend = getattr(backend, "default", backend)

    def _with_field(self, request: ModelRequest) -> ModelRequest:
        # The sandbox first: without it the run's config is not read.
        if not self._shell.command_sandbox.state.on or self._shell.run_never_pauses():
            return request
        return request.override(tools=[_extended(tool) for tool in request.tools])

    def _checked(
        self, response: ModelResponse, saved: bool
    ) -> ModelResponse | ExtendedModelResponse:
        """Keep each verdict, and put the resolved paths on the call, so the
        card shows the folders that will be bound. Not an ``after_model``
        hook: that is a graph node, one more step and checkpoint per reply.
        Each reply replaces the *saved* verdicts, also with none: a later call
        may reuse an earlier call's id."""
        verdicts: dict[str, str | list[str]] = {}

        def checked(call: Any) -> Any:
            if not is_extra_write_paths_call(call):
                return call
            found = verdicts[call["id"]] = _check(call, self._shell)
            if isinstance(found, str):
                return call
            return {**call, "args": {**call["args"], EXTRA_WRITE_PATHS: found}}

        result = [
            m.model_copy(update={"tool_calls": [checked(c) for c in m.tool_calls]})
            if isinstance(m, AIMessage)
            else m
            for m in response.result
        ]
        if not verdicts and not saved:
            return response
        return ExtendedModelResponse(
            model_response=replace(response, result=result),
            command=Command(update={"extra_write_paths_verdicts": verdicts}),
        )

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse | ExtendedModelResponse:
        response = handler(self._with_field(request))
        return self._checked(response, _saved(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | ExtendedModelResponse:
        response = await handler(await asyncio.to_thread(self._with_field, request))
        return await asyncio.to_thread(self._checked, response, _saved(request))

    def _paths(self, request: ToolCallRequest) -> tuple[str, ...] | ToolMessage:
        """The paths to add for a call that carries the field, or its refusal."""
        call = request.tool_call
        named, verdict = call["args"][EXTRA_WRITE_PATHS], _verdict(call, request.state)
        # Refused before the card: the call was never asked about.
        found = (
            verdict
            if isinstance(verdict, str)
            else _check(call, self._shell, asked=verdict is not None)
        )
        # The card showed these resolved paths; a link changed since then
        # would bind another folder. A reviewer's edit is checked as is.
        if isinstance(found, list) and named == verdict and found != verdict:
            found = (
                "The command did not run: a path in extra_write_paths "
                "leads elsewhere than when it was approved (a link changed). "
                "Ask again with the paths it needs now."
            )
        if isinstance(found, str):
            return ToolMessage(
                content=found,
                tool_call_id=call["id"],
                name=call["name"],
                status="error",
            )
        return tuple(found)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        if not is_extra_write_paths_call(request.tool_call):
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
        if not is_extra_write_paths_call(request.tool_call):
            return await handler(request)
        extra = await asyncio.to_thread(self._paths, request)
        if isinstance(extra, ToolMessage):
            return extra
        token = current_extra_write_paths.set(extra)
        try:
            return await handler(request)
        finally:
            current_extra_write_paths.reset(token)
