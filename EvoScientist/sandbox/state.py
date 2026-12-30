"""The sandbox state: on, or off with a reason."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from .scope import WriteScope


class Code(StrEnum):
    """Why the sandbox is off. Every reason the launcher units give is listed
    here, so a reader (start-up message, server record, consent check) can
    tell them apart without parsing text."""

    NOT_ENABLED = "not_enabled"
    DANGEROUS_MODE = "dangerous_mode"
    NO_LAUNCHER = "no_launcher"
    TMPDIR_UNAVAILABLE = "tmpdir_unavailable"
    # macOS (Seatbelt)
    SANDBOX_EXEC_MISSING = "sandbox_exec_missing"
    SANDBOX_EXEC_FAILED = "sandbox_exec_failed"
    ALREADY_SANDBOXED = "already_sandboxed"
    # Linux (bubblewrap)
    BWRAP_MISSING = "bwrap_missing"
    USERNS_BLOCKED = "userns_blocked"
    IN_CONTAINER = "in_container"
    OFFICIAL_IMAGE = "official_image"
    PROTECTED_LINK = "protected_link"
    # Linux (Landlock)
    LANDLOCK_UNAVAILABLE = "landlock_unavailable"
    WORKSPACE_HOLDS_HOME = "workspace_holds_home"
    WORKSPACE_HOLDS_EVOSCIENTIST = "workspace_holds_evoscientist"


# How a fix takes effect: the launcher and each session's state are decided
# once per process, so a background server keeps the old ones until stopped.
RESTART = (
    "restart EvoScientist (run `EvoSci server stop` first, so the background "
    "server restarts too)"
)


@dataclass(frozen=True)
class Reason:
    code: Code
    # For the user, and may name the fix (``install bubblewrap, or ...``).
    text: str


@dataclass(frozen=True)
class SandboxState:
    """Whether a session's commands run in the sandbox, decided once.

    ``reason`` is None exactly when the sandbox is on. ``scope`` is the write
    scope when the state was first read, at the latest the session's first
    command; each command gets its own, so a folder made later counts from
    the next command. ``notes`` are a
    launcher's caveats (paths it cannot protect, a kernel gap).
    """

    launcher: str | None
    reason: Reason | None
    scope: WriteScope | None
    agent_python: Path | None
    agent_python_note: str
    notes: tuple[str, ...] = ()

    @property
    def on(self) -> bool:
        return self.launcher is not None
