"""The user's consent for runs that never pause for a person (``auto_approve``,
``auto_mode``, async sub-agents, scheduled tasks, AutoSkills) to run commands
where no sandbox runs: ``allow_unattended_without_sandbox`` in config.yaml.

Read from the file at each command that needs it, so a change applies at
once, also in a server that is already running.
"""

from __future__ import annotations

from enum import StrEnum

from .state import Code, SandboxState

KEY = "allow_unattended_without_sandbox"
ALLOW_COMMAND = f"EvoSci config set {KEY} true"


class Consent(StrEnum):
    YES = "yes"
    NO = "no"
    NOT_ANSWERED = "not_answered"
    UNREADABLE = "unreadable"


def read() -> Consent:
    """The answer in config.yaml now. Reads only: a missing file or folder is
    "not answered", and nothing is created."""
    from ..config import store
    from ..config.settings import unattended_consent

    try:
        value = store.read_config_mapping().get(KEY)
    except (store.ConfigError, OSError):
        return Consent.UNREADABLE
    value = unattended_consent(value)
    if value is None:
        return Consent.NOT_ANSWERED
    return Consent.YES if value else Consent.NO


def unattended(state: SandboxState) -> Consent | None:
    """The answer that decides a run without approvals on a session in
    *state*; None where none is needed (a sandbox runs, or
    ``dangerous_mode``). The official Docker image counts "not answered" as
    yes: the container is the boundary."""
    if state.on:
        return None
    assert state.reason is not None
    if state.reason.code is Code.DANGEROUS_MODE:
        return None
    answer = read()
    if answer is Consent.NOT_ANSWERED and state.reason.code is Code.OFFICIAL_IMAGE:
        return Consent.YES
    return answer


def refusal(state: SandboxState, answer: Consent) -> str:
    """Why a command of a run without approvals did not run, and how the
    user allows it: one line, so every interface shows it as the failure."""
    from ..config.settings import get_config_path
    from .message import off_reason

    reason = off_reason(state)
    if answer is Consent.NO:
        why = f"This run has no sandbox ({reason}), nobody approves its commands, and `{KEY}` is false."
    elif answer is Consent.UNREADABLE:
        why = (
            f"This run has no sandbox ({reason}), nobody approves its commands, "
            f"and {get_config_path()} cannot be read to see whether the user allows that."
        )
    else:
        why = f"This run has no sandbox ({reason}) and nobody approves its commands."
    fix = (
        "To allow that, the user fixes that file and runs"
        if answer is Consent.UNREADABLE
        else "To allow that, the user runs"
    )
    return (
        f"Error: the command did not run. {why} {fix} `{ALLOW_COMMAND}`; "
        "a run with approvals needs no consent."
    )
