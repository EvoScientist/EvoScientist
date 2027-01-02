"""The launcher slot: how a platform confines one command's writes.

A launcher unit (Seatbelt on macOS, bubblewrap and Landlock on Linux) adds a
factory to :data:`LAUNCHERS` under its ``sys.platform``. The first launcher
whose probe passes is this process's launcher; its per-session ``check`` can
still turn the sandbox off for one session.
"""

from __future__ import annotations

import functools
import logging
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .. import uv_tool
from .scope import Entry, Kind, Role, WriteScope
from .state import Code, Note, Reason

logger = logging.getLogger(__name__)


class SandboxRefused(RuntimeError):
    """A launcher could not sandbox this command, so it did not run. The
    message is meant for the agent's tool result as it is."""


@dataclass(frozen=True)
class Wrapped:
    """What a launcher turns a command into.

    ``argv`` runs the command confined. ``pass_fds`` stay open in the child
    (a launcher's report pipe: bubblewrap's shell reports its pid on it,
    Landlock's script that its rules applied); once ``Popen`` has returned
    or failed the caller closes its own copies, so a launcher must not close
    them itself.

    ``shell_pid`` gives the shell's pid once the launcher confirmed the
    start: ``Popen.pid`` when the launcher execs the shell in place
    (Landlock), the shell's own when it stays its parent (bubblewrap). None
    means ``Popen.pid``, with nothing to confirm (Seatbelt). Every caller calls it
    once, and it must return or raise within a few seconds: a launcher that
    waits for a report reads it with a deadline, and the report ends early
    when the process dies. ``execute`` calls it after the process can be
    cancelled; a background launch records the job only after it, so there
    the deadline alone bounds the wait. ``release`` frees what the launcher
    kept for the report (the pipe's read end); the caller calls it once the
    command has ended or failed to start, also when ``shell_pid`` never
    ran, so it must be safe to call after ``shell_pid`` and more than once.

    An exception from ``wrap`` or ``shell_pid`` refuses the command, and the
    caller tells the agent it did not run, so a launcher reports before the
    command runs: a missing report must mean nothing ran. The process group
    stays ``Popen.pid``'s either way: stopping a command signals that group.
    """

    argv: list[str]
    pass_fds: tuple[int, ...] = ()
    shell_pid: Callable[[subprocess.Popen], int] | None = None
    release: Callable[[], None] | None = None


class Launcher(Protocol):
    name: str

    def probe(self) -> Reason | None:
        """None when this machine can run the launcher, else why not.
        Called once per process."""

    def check(self, scope: WriteScope) -> Reason | tuple[Note, ...]:
        """Whether the launcher can confine this session's scope: a reason
        turns the sandbox off for the session (a workspace that holds the
        home folder or EvoScientist's own folders), otherwise the notes
        the state carries (paths it cannot protect, a kernel gap). Called
        once per session, with the scope at its start."""

    def refusal(self, scope: WriteScope) -> str | None:
        """Why a command with ``scope`` cannot be confined, or None: what
        ``wrap`` would refuse, asked before a person approves extra paths."""

    def wrap(self, argv: list[str], scope: WriteScope, cwd: Path) -> Wrapped:
        """Confine ``argv`` to ``scope``. A launcher that can layer paths
        applies ``scope.writable``, ``scope.protected``, ``scope.reopened``,
        then ``scope.extra``, then protects the ``EVO_CONFIG``, ``EVO_DATA``
        and ``MEMORIES`` entries again and reopens the ``reopened`` entries
        inside them; one that can only grant (Landlock) leaves out what it
        cannot protect, as its ``check`` says. Raises
        :class:`SandboxRefused` when the command cannot be confined."""


# A command may remove these and make them again (a clone, a new venv). They are
# looked up once per session, so a link in their place opens nothing.
MAY_BE_REMADE = (Role.GIT, Role.AGENT_ENV)


def make_missing_folders(entries: Iterable[Entry]) -> None:
    """Create the missing folders among ``entries`` before the launch, or
    leave one out when it cannot be (logged at debug level); nothing is
    removed after.

    A missing ``sandbox_writable_paths`` entry cannot be told from a file, so
    it is created as a folder too. A missing writable file (``known_hosts``)
    is not created, nor a ``MAY_BE_REMADE`` folder: an empty one would be in
    the way of a clone (`git clone <url> .`, `[ -d .git ] || git init`).
    """
    for entry in entries:
        if entry.kind is not Kind.DIR or entry.role in MAY_BE_REMADE:
            continue
        if not os.path.lexists(entry.path):
            try:
                os.makedirs(entry.path, exist_ok=True)
            except OSError as exc:
                logger.debug(f"Left out {entry.path}: {exc}")


def _bubblewrap() -> Launcher:
    from .bubblewrap import Bubblewrap

    return Bubblewrap()


def _landlock() -> Launcher:
    from .landlock import Landlock

    return Landlock()


def _seatbelt() -> Launcher:
    from .seatbelt import Seatbelt

    return Seatbelt()


# Launcher factories per ``sys.platform``, in the order they are tried. A
# factory imports its module, so other platforms never load it.
LAUNCHERS: dict[str, list[Callable[[], Launcher]]] = {
    "linux": [_bubblewrap, _landlock],
    "darwin": [_seatbelt],
}


@dataclass(frozen=True)
class Picked:
    """The launcher this process uses (None: ``reason`` says why there is
    none), and the reasons of the launchers tried before it decided."""

    launcher: Launcher | None
    reason: Reason | None
    skipped: tuple[Reason, ...] = ()


_pick_lock = threading.Lock()


def pick() -> Picked:
    """The launcher this process uses, or why there is none: decided once,
    also when two threads ask first (a TUI reads the server's line while it
    builds the agent), so each launcher is probed once."""
    with _pick_lock:
        return _picked()


@functools.cache
def _picked() -> Picked:
    """The launcher this process uses, or why there is none.

    When no launcher can run, the reason is the last one's, and the earlier
    ones are ``skipped``: Landlock's reason alone would hide how to get
    bubblewrap running. A launcher's text says why it cannot run and how to
    fix that; that commands then run unconfined is said once here, since a
    launcher tried later may still run them.
    """
    factories = LAUNCHERS.get(sys.platform, [])
    if factories and uv_tool.docker_image():
        return Picked(
            None,
            Reason(
                Code.OFFICIAL_IMAGE,
                "EvoScientist runs in its official Docker image, where the "
                "container is the boundary, so commands run without a sandbox.",
            ),
        )
    tried: list[Reason] = []
    for factory in factories:
        launcher = factory()
        refused = launcher.probe()
        if refused is None:
            return Picked(launcher, None, tuple(tried))
        tried.append(refused)
    if not tried:
        return Picked(
            None,
            Reason(
                Code.NO_LAUNCHER,
                f"No sandbox launcher exists for this platform ({sys.platform}) yet.",
            ),
        )
    last = tried.pop()
    return Picked(
        None,
        Reason(last.code, f"{last.text} Commands run without the sandbox."),
        tuple(tried),
    )
