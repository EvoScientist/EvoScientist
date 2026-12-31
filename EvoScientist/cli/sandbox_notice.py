"""The sandbox of a session with an agent of its own (the Rich CLI, the TUI,
``-p``, ``EvoSci serve``), and the background server's when that differs."""

from __future__ import annotations

from typing import Any

from ..sandbox import message
from ..sandbox.message import View
from ..sandbox.state import SandboxState


def session_view(dirs: Any, *, dangerous: bool, gateway: Any) -> View | None:
    """The sandbox of the process that runs this session's turns, as
    *gateway* runs them: this process's for an in-process agent (reading it
    decides it, as the agent build does; also when the server backend fell
    back to it), the server's registration answer when the turns run there
    (None from an older server)."""
    from ..gateway.types import runs_in_process

    if not runs_in_process(gateway):
        from ..langgraph_dev import manager

        exposure = manager.SERVER_EXPOSURE
        return None if exposure is None else exposure.sandbox
    from ..backends import session_sandbox_state

    return message.view(session_sandbox_state(dirs, dangerous=dangerous))


def show_once(view: View | None, said: set[str], show: Any) -> None:
    """Hand *show* a sandbox that is off, or on with caveats (Landlock's
    unprotected paths), once per message: the badge says neither, and hides
    on a narrow terminal. ``/new`` and ``/resume`` read the state again, and
    say only what changed."""
    if view is None or view.plain or view.key in said:
        return
    said.add(view.key)
    show(view)


def server_line(*, dangerous: bool) -> View | None:
    """The background server's sandbox when it differs from this process's
    (another launcher, or ``dangerous_mode`` on one side only): async
    sub-agents, scheduled tasks and the WebUI's turns run there. Compared as
    process facts, so no workspace lookup runs here."""
    from .. import sandbox
    from ..langgraph_dev.manager import read_record
    from ..langgraph_dev.server_record import SANDBOX_KEY

    record = read_record()
    if record is None:
        return None
    server = message.facts_state(record.fields.get(SANDBOX_KEY))
    if server is None:
        return None
    own = message.facts_state(sandbox.process_facts(dangerous=dangerous))
    if own is not None and _fact(own) == _fact(server):
        return None
    words = message.view(server)
    return View(
        words.launcher,
        words.code,
        "The background server (async sub-agents, scheduled tasks, the "
        f"WebUI's turns): {words.line}",
    )


def _fact(state: SandboxState) -> tuple[str | None, str | None]:
    return state.launcher, None if state.reason is None else str(state.reason.code)
