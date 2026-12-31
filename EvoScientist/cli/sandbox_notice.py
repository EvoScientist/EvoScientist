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
    # The consent too: a `--dangerous` session needs none, but the server's
    # unattended runs do.
    return View(
        words.launcher,
        words.code,
        "The background server (async sub-agents, scheduled tasks, the "
        f"WebUI's turns): {words.line}",
        consent=words.consent,
    )


QUESTION = (
    "Runs that no person approves (auto_approve, auto_mode, async sub-agents, "
    "scheduled tasks, AutoSkills) need your consent to run shell commands "
    "without a sandbox. If you allow it, their commands run on this machine "
    "with no sandbox and no approval, guarded only by the always-refused list "
    "and the dangerous-command check (a pipe into an interpreter or a network "
    "tool is refused). That check looks at the top-level command only, not "
    "inside a quoted payload such as `bash -c '...'` or `ssh host '...'`. The "
    "answer covers every run on this machine without a sandbox, whatever the "
    "reason. Change it any time with `EvoSci config set "
    "allow_unattended_without_sandbox true` (or false). See "
    f"{message.docs_link(message.CONSENT_ANCHOR)}"
)


def ask_unattended_consent(exposure: Any, *, dangerous: bool, out: Any) -> Any:
    """At a start with a person at the terminal, ask once whether runs nobody
    approves may run commands without a sandbox, and store the answer.

    Asked when the server's answer for the workspace (*exposure*, a
    :class:`~EvoScientist.langgraph_dev.registration.ServerExposure`) says
    so; with no answer from it (the server was not started or could not be
    used, or predates the answer), when this process's own facts say no
    sandbox can run on this machine, outside ``dangerous_mode``, and the
    setting is not answered. What was typed while the server started is no
    answer: it is taken away, and the question opens once typing stops.
    Ctrl+C or Ctrl+D stores nothing; a stop signal (SIGTERM,
    SIGHUP) still stops the command; a save that fails says so and how to
    save it, and the start goes on.

    Returns *exposure* as it stands after the answer, for what the start
    shows next: a stored answer no longer asks for one."""
    import asyncio
    import dataclasses

    from .. import sandbox
    from ..deploy.stop_signals import stop_signalled
    from ..sandbox import consent

    answered = None if exposure is None else exposure.sandbox
    view = answered or message.view(
        message.facts_state(sandbox.process_facts(dangerous=dangerous))
    )
    if not view.asks:
        return exposure
    import questionary
    from prompt_toolkit.application import get_app_session
    from rich.markup import escape

    from ..config.settings import set_config_values
    from ..config.store import ConfigError
    from ..stream.display import _typing_stopped

    out.print(f"[yellow]⚠ {escape(view.line)}[/yellow]", soft_wrap=True)
    out.print(escape(QUESTION))
    try:
        # What was typed while the server started is taken away, not an
        # answer; Ctrl+C there cancels as at the question.
        if not asyncio.run(_typing_stopped(get_app_session().input, [])):
            raise KeyboardInterrupt
        # Not .ask(): it reads every KeyboardInterrupt as a cancel, also the
        # one a stop signal raises (deploy/stop_signals.py).
        answer = questionary.confirm(
            "Allow runs nobody approves to run commands without a sandbox?",
            default=False,
            # Enter answers, not the y or n key itself: a sentence typed on
            # after the question opened ("why is the sky...") must not.
            auto_enter=False,
        ).unsafe_ask()
    except (KeyboardInterrupt, EOFError):  # Ctrl+C, Ctrl+D
        if stop_signalled():
            raise
        answer = None
    if answer is None:
        out.print("[dim]Not answered; the next start asks again.[/dim]")
        return exposure
    try:
        set_config_values({consent.KEY: answer})
    except (ConfigError, OSError) as exc:
        out.print(f"[red]Could not save the answer: {escape(str(exc))}[/red]")
        out.print(
            f"To save it, run `EvoSci config set {consent.KEY} {str(answer).lower()}`."
        )
        return exposure
    out.print(f"[dim]Saved {consent.KEY}: {str(answer).lower()}.[/dim]")
    if answered is None:
        return exposure
    stored = consent.Consent.YES if answer else consent.Consent.NO
    return dataclasses.replace(
        exposure, sandbox=dataclasses.replace(view, consent=stored.value)
    )


def _fact(state: SandboxState) -> tuple[str | None, str | None]:
    return state.launcher, None if state.reason is None else str(state.reason.code)
