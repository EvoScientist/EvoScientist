"""Runtime context middleware for EvoScientist."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime

from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
)

RUNTIME_CONTEXT_TEMPLATE = """<runtime_context>
Current date: {date}
Local timezone: {timezone}{work_folder}

Use this context to resolve relative time references like today, yesterday, and
next week.
</runtime_context>"""

# A sandboxed run's work folder: commands and file tools use real paths.
WORK_FOLDER_LINE = (
    "\nWork folder: {work_dir} (commands and file tools take a path in it "
    "written in full or relative to it; `/` is not the work folder)"
)
# For a sub-agent, which gets no shell guidance: where commands may write.
WRITES_LINE = "\nCommands write only in the work folder, `$TMPDIR`{folders}."


def _format_timezone(now: datetime) -> str:
    """Return a compact local timezone label for prompt injection."""
    offset = now.utcoffset()
    if offset is None:
        return "local"

    total_seconds = int(offset.total_seconds())
    sign = "+" if total_seconds >= 0 else "-"
    total_seconds = abs(total_seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes = remainder // 60
    offset_text = f"UTC{sign}{hours:02d}:{minutes:02d}"

    name = now.tzname()
    if name and name != offset_text:
        return f"{name} ({offset_text})"
    return offset_text


class RuntimeContextMiddleware(AgentMiddleware):
    """Inject per-turn runtime context into model calls.

    ``work_dir`` is the work folder's real path on a sandboxed run, where
    the agent is told it; None leaves it out. ``write_folders`` (a
    sub-agent's, on such a run) are the other folders its commands may
    write, named; None leaves the line out.
    """

    def __init__(
        self,
        *,
        now_fn: Callable[[], datetime] | None = None,
        work_dir: str | None = None,
        write_folders: Sequence[str] | None = None,
    ) -> None:
        self._now_fn = now_fn or (lambda: datetime.now().astimezone())
        self._work_dir = work_dir
        self._write_folders = write_folders

    def _runtime_context(self) -> str:
        now = self._now_fn()
        work_folder = ""
        if self._work_dir is not None:
            work_folder = WORK_FOLDER_LINE.format(work_dir=self._work_dir)
            if self._write_folders is not None:
                work_folder += WRITES_LINE.format(
                    folders="".join(f", {f}" for f in self._write_folders)
                )
        return RUNTIME_CONTEXT_TEMPLATE.format(
            date=now.strftime("%Y-%m-%d"),
            timezone=_format_timezone(now),
            work_folder=work_folder,
        )

    def modify_request(self, request: ModelRequest) -> ModelRequest:
        """Append runtime context to the system prompt."""
        from deepagents.middleware._utils import append_to_system_message

        new_system = append_to_system_message(
            request.system_message,
            self._runtime_context(),
        )
        return request.override(system_message=new_system)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Inject runtime context before the sync model handler."""
        return handler(self.modify_request(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Inject runtime context before the async model handler."""
        return await handler(self.modify_request(request))


def create_runtime_context_middleware(
    *,
    now_fn: Callable[[], datetime] | None = None,
    work_dir: str | None = None,
    write_folders: Sequence[str] | None = None,
) -> RuntimeContextMiddleware:
    """Build runtime-context middleware."""
    return RuntimeContextMiddleware(
        now_fn=now_fn, work_dir=work_dir, write_folders=write_folders
    )
