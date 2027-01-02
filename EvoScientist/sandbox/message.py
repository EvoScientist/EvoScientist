"""The words every surface shows for a sandbox state.

One line for the state (which sandbox, or why there is none and where the
guide says what to do), and the v0.5.0 notice for a run without one. The
full sentences stay in the state; the line names each caveat in a word and
links the guide's section, whose anchor ids are fixed (a test checks that
each one exists).
"""

from __future__ import annotations

import dataclasses
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

from . import consent
from .scope import Kind, Role, resolved
from .state import Code, Note, NoteKind, Reason, SandboxState

DOCS_URL = (
    "https://github.com/EvoScientist/EvoScientist/blob/main/docs/guides/sandbox.md"
)
UPGRADE_ANCHOR = "v0-5-0"
CONSENT_ANCHOR = "unattended-runs"

_ANCHORS: dict[Code, str] = {
    Code.DANGEROUS_MODE: "dangerous-mode",
    Code.TMPDIR_UNAVAILABLE: "temporary-folder",
    Code.SANDBOX_EXEC_MISSING: "macos",
    Code.SANDBOX_EXEC_FAILED: "macos",
    Code.ALREADY_SANDBOXED: "macos-already-sandboxed",
    Code.BWRAP_MISSING: "install-bubblewrap",
    Code.APPARMOR_USERNS: "ubuntu-apparmor",
    Code.USERNS_BLOCKED: "user-namespaces",
    Code.IN_CONTAINER: "containers",
    Code.OFFICIAL_IMAGE: "docker",
    Code.PROTECTED_LINK: "protected-links",
    Code.LANDLOCK_UNAVAILABLE: "landlock",
    Code.WORKSPACE_HOLDS_HOME: "landlock-workspace",
    Code.WORKSPACE_HOLDS_EVOSCIENTIST: "landlock-workspace",
}
# No launcher: native Windows, or a platform none was written for.
_NO_LAUNCHER_ANCHORS = {"win32": "windows"}
_NO_LAUNCHER_ANCHOR = "other-platforms"

_NOTE_ANCHORS: dict[NoteKind, str] = {
    NoteKind.UNPROTECTED: "landlock-limits",
    NoteKind.LEFT_OUT: "landlock-limits",
    NoteKind.NINE_P: "landlock-limits",
    NoteKind.OWN_PYTHON: "landlock-limits",
    NoteKind.TRUNCATION: "landlock-limits",
    NoteKind.ROOT: "landlock-limits",
    NoteKind.LINKED_STARTUP: "linked-start-up-files",
}

# bubblewrap's reasons in a few words, for a run that went on to Landlock
# (or found no launcher): the guide's section has the fix.
_SKIPPED_WORDS: dict[Code, str] = {
    Code.BWRAP_MISSING: "bubblewrap is not installed",
    Code.APPARMOR_USERNS: (
        "bubblewrap is blocked by Ubuntu's AppArmor restriction (an "
        "administrator can allow it)"
    ),
    Code.USERNS_BLOCKED: (
        "bubblewrap cannot start here (user namespaces may be turned off)"
    ),
    Code.IN_CONTAINER: "bubblewrap cannot start inside this container",
}

_LAUNCHER_NAMES = {"bubblewrap": "bubblewrap", "landlock": "Landlock"}

# Caveats without a path, named in a word.
_NOTE_WORDS: dict[NoteKind, str] = {
    NoteKind.OWN_PYTHON: "EvoScientist's Python",
    NoteKind.TRUNCATION: "truncation by path",
    NoteKind.ROOT: "root's privileges",
}
_NOT_PROTECTED = (
    NoteKind.UNPROTECTED,
    NoteKind.LINKED_STARTUP,
    NoteKind.OWN_PYTHON,
    NoteKind.TRUNCATION,
    NoteKind.ROOT,
)


def docs_link(anchor: str) -> str:
    return f"{DOCS_URL}#{anchor}"


def reason_anchor(code: Code, platform: str | None = None) -> str | None:
    """The guide's section for ``code``, or None for a code it has none for."""
    if code is Code.NO_LAUNCHER:
        platform = platform or sys.platform
        return _NO_LAUNCHER_ANCHORS.get(platform, _NO_LAUNCHER_ANCHOR)
    return _ANCHORS.get(code)


def note_anchor(kind: NoteKind) -> str:
    return _NOTE_ANCHORS[kind]


def describe(state: SandboxState, *, platform: str | None = None) -> str:
    """The state in one line: the sandbox and what it leaves out, or the
    reason there is none with the guide's section for it."""
    if not state.on:
        return f"Sandbox: off. {off_reason(state, platform=platform)}"
    skipped = " ".join(_skipped(r, platform) for r in state.skipped)
    assert state.launcher is not None
    parts = [_on_line(state.launcher), skipped]
    if state.agent_python is None and state.agent_python_note:
        parts.append(
            "The agent's Python environment stays read-only: "
            f"{state.agent_python_note}."
        )
    parts.extend(_notes(state))
    return " ".join(p for p in parts if p)


def _on_line(launcher: str) -> str:
    name = _LAUNCHER_NAMES.get(launcher, launcher.capitalize())
    return f"Sandbox: commands run under {name}."


def off_reason(state: SandboxState, *, platform: str | None = None) -> str:
    """Why a run has no sandbox: the launchers skipped, the reason with its
    fix, and the guide's section for it."""
    assert state.reason is not None
    parts = [" ".join(_skipped(r, platform) for r in state.skipped), state.reason.text]
    anchor = reason_anchor(state.reason.code, platform)
    if anchor is not None:
        parts.append(f"See {docs_link(anchor)}")
    return " ".join(p for p in parts if p)


ALLOW_SENTENCE = (
    f"Unattended commands are refused until you allow them: `{consent.ALLOW_COMMAND}`."
)
UNREADABLE_SENTENCE = (
    "Unattended commands are refused: config.yaml cannot be read to see whether "
    "you allow them. Fix the file."
)
_CONSENT_SENTENCES = {
    consent.Consent.NOT_ANSWERED: ALLOW_SENTENCE,
    consent.Consent.UNREADABLE: UNREADABLE_SENTENCE,
}


@dataclass(frozen=True)
class View:
    """What a surface shows for a session's sandbox: the launcher (None
    when off), the reason's code, the line, the v0.5.0 notice, and the
    answer that decides its runs nobody approves (a
    :class:`~EvoScientist.sandbox.consent.Consent` value; None where none is
    needed)."""

    launcher: str | None
    code: str | None
    line: str
    notice: str | None = None
    consent: str | None = None

    @property
    def on(self) -> bool:
        return self.launcher is not None

    @property
    def asks(self) -> bool:
        """Whether a start with a person at the terminal asks for consent:
        no sandbox, and the setting not answered yet."""
        return self.consent == consent.Consent.NOT_ANSWERED

    @property
    def refuses_unattended(self) -> bool:
        """Whether runs nobody approves have their commands refused."""
        return self.consent not in (None, consent.Consent.YES)

    @property
    def message(self) -> str:
        """The line, how to allow unattended runs while that is not answered
        (or cannot be read), and the notice, for a surface that shows one
        string; one line each, as the line can end in a link."""
        parts = [self.line, _CONSENT_SENTENCES.get(self.consent), self.notice]
        return "\n".join(p for p in parts if p is not None)

    @property
    def key(self) -> str:
        """Changes whenever :attr:`message` does: a surface that shows a
        message once shows a new one again."""
        return hashlib.sha256(self.message.encode("utf-8")).hexdigest()[:16]

    @property
    def badge(self) -> str:
        return f"sandbox: {self.launcher}" if self.on else "sandbox: off"

    @property
    def plain(self) -> bool:
        """On, and the line says no more than the badge: no caveat, no
        launcher skipped on the way."""
        return self.launcher is not None and self.line == _on_line(self.launcher)


def view(state: SandboxState, *, platform: str | None = None) -> View:
    """The words for *state*; the consent is read from config.yaml now."""
    answer = consent.unattended(state)
    return View(
        state.launcher,
        None if state.reason is None else str(state.reason.code),
        describe(state, platform=platform),
        upgrade_notice(state),
        None if answer is None else answer.value,
    )


def answer(state: SandboxState) -> dict:
    """A session's state for another process (the server's registration
    answer), in the words of the process that runs its commands."""
    return dataclasses.asdict(view(state))


def answered(value: object) -> View | None:
    """The :class:`View` in an :func:`answer`; None for anything else, such
    as an older server's answer without one. A consent value this release
    does not know is left out."""
    if not isinstance(value, dict) or not isinstance(value.get("line"), str):
        return None
    launcher, code, notice, answer = (
        value.get(k) for k in ("launcher", "code", "notice", "consent")
    )
    return View(
        launcher if isinstance(launcher, str) else None,
        code if isinstance(code, str) else None,
        value["line"],
        notice if isinstance(notice, str) else None,
        answer if isinstance(answer, str) and answer in set(consent.Consent) else None,
    )


def write_folders(state: SandboxState) -> list[str]:
    """The folders besides the work folder and ``$TMPDIR`` that commands may
    write on this run, named for the agent's prompt, from the scope the state
    was decided with (so the text stays the same for the session). A folder
    from ``sandbox_writable_paths`` is named unless Landlock left it out; a
    missing one is made before the first command, so it is named too."""
    if state.scope is None:
        return []
    scope = state.scope
    work = next((e.path for e in scope.writable if e.role is Role.WORKSPACE), None)
    left_out = {n.subject for n in state.notes if n.kind is NoteKind.LEFT_OUT}

    def under(path: Path, tops: list[Path]) -> bool:
        return any(top == path or top in path.parents for top in tops)

    # Launchers apply protected over writable, and reopened over both: a
    # writable folder EvoScientist keeps read-only (its config folder named
    # in sandbox_writable_paths) is not named.
    protected = [e.path for e in scope.protected]
    reopened = [e.path for e in scope.reopened]
    entries = [
        *(
            e
            for e in scope.writable
            if not under(e.path, protected) or under(e.path, reopened)
        ),
        *scope.reopened,
    ]

    def named_already(path: Path) -> bool:
        # The work folder covers what lies in it.
        return path in left_out or (
            work is not None and (path == work or work in path.parents)
        )

    def paths(role: Role) -> list[Path]:
        return list(
            dict.fromkeys(
                e.path for e in entries if e.role is role and not named_already(e.path)
            )
        )

    named: list[str] = []
    research, agent = paths(Role.RESEARCH_ENV), paths(Role.AGENT_ENV)
    for path in research:
        both = " (the agent's Python)" if path in agent else ""
        named.append(f"the research environment `{path}`{both}")
    named.extend(
        f"the agent's Python environment `{p}`" for p in agent if p not in research
    )
    named.extend(f"the repository's git folder `{p}`" for p in paths(Role.GIT))
    added = paths(Role.USER_ADDED)
    if added:
        listed = ", ".join(f"`{p}`" for p in added)
        named.append(f"the folders added in `sandbox_writable_paths` ({listed})")
    caches = [*paths(Role.CACHE), *paths(Role.PRIVATE_NODE)]
    if caches:
        named.append(f"the package caches ({', '.join(f'`{p}`' for p in caches)})")
    # Not `~/.ssh/known_hosts`, a file of the same role that can only be
    # appended to.
    tools = [e.path for e in entries if e.role is Role.HOME_FILE and e.kind is Kind.DIR]
    tools = [p for p in dict.fromkeys(tools) if not named_already(p)]
    if tools:
        listed = ", ".join(f"`{p}`" for p in tools)
        named.append(f"Jupyter's, matplotlib's and uv's Python folders ({listed})")
    named.extend(f"the system's temporary folder `{p}`" for p in paths(Role.USER_TEMP))
    return named


def read_only_repository(state: SandboxState) -> Path | None:
    """The repository the work folder is a subfolder of, for the prompt's
    line that its other files are read-only; None when a folder commands may
    write on this run holds it (the user added it to
    ``sandbox_writable_paths``)."""
    repository, scope = state.repository, state.scope
    if repository is None or scope is None:
        return repository
    left_out = {n.subject for n in state.notes if n.kind is NoteKind.LEFT_OUT}
    if any(
        e.path == repository or e.path in repository.parents
        for e in scope.writable
        if e.path not in left_out
    ):
        return None
    return repository


def facts_state(facts: object) -> SandboxState | None:
    """A process's facts as :func:`~EvoScientist.sandbox.process_facts`
    gives them (a server's record, a registration answer), as a state
    without a scope; None for anything else, such as an older server's
    record without them. A reason code this release does not know (a newer
    server's) is kept as text."""
    if not isinstance(facts, dict) or not isinstance(facts.get("skipped"), list):
        return None
    skipped = []
    for item in facts["skipped"]:
        if isinstance(item, list) and len(item) == 2:
            skipped.append(_reason(*item))
    launcher = facts.get("launcher")
    if isinstance(launcher, str):
        return SandboxState(launcher, None, None, None, "", skipped=tuple(skipped))
    code, text = facts.get("code"), facts.get("text")
    if not isinstance(code, str) or not isinstance(text, str):
        return None
    return SandboxState(
        None, _reason(code, text), None, None, "", skipped=tuple(skipped)
    )


def _reason(code: object, text: object) -> Reason:
    try:
        known: object = Code(code)
    except ValueError:
        known = str(code)
    # An unknown code is a plain string: it maps to no section.
    return Reason(known, str(text))  # type: ignore[arg-type]


def upgrade_notice(state: SandboxState) -> str | None:
    """What v0.5.0 changes for this run: only for a run without a sandbox,
    outside ``dangerous_mode``. Consent is said by :data:`ALLOW_SENTENCE`,
    while it is not answered."""
    if state.on:
        return None
    assert state.reason is not None
    if state.reason.code is Code.DANGEROUS_MODE:
        return None
    return (
        "From v0.5.0, runs without a sandbox lose the command rewrite and the "
        "text checks; approvals and the always-refused list stay. "
        f"See {docs_link(UPGRADE_ANCHOR)}"
    )


def _skipped(reason: Reason, platform: str | None) -> str:
    words = _SKIPPED_WORDS.get(reason.code)
    anchor = reason_anchor(reason.code, platform)
    if words is None:
        return reason.text if anchor is None else f"{reason.text} ({docs_link(anchor)})"
    return f"{words[0].upper()}{words[1:]}" + (
        "." if anchor is None else f": {docs_link(anchor)}."
    )


def _notes(state: SandboxState) -> list[str]:
    if not state.notes:
        return []
    work = None
    if state.scope is not None:
        work = next(
            (e.path for e in state.scope.writable if e.role is Role.WORKSPACE), None
        )

    def named(kinds: tuple[NoteKind, ...]) -> list[str]:
        out: list[str] = []
        for note in state.notes:
            if note.kind not in kinds:
                continue
            word = (
                _shown(note, work)
                if note.kind not in _NOTE_WORDS
                else _NOTE_WORDS[note.kind]
            )
            if word not in out:
                out.append(word)
        return out

    lines = []
    for label, kinds in (
        ("Not protected on this run", _NOT_PROTECTED),
        ("Not writable on this run", (NoteKind.LEFT_OUT,)),
        ("On a 9p drive", (NoteKind.NINE_P,)),
    ):
        names = named(kinds)
        if names:
            lines.append(f"{label}: {', '.join(names)}.")
    lines.append(f"Details: {docs_link(note_anchor(state.notes[0].kind))}")
    return lines


def _shown(note: Note, work: Path | None) -> str:
    """The note's path, relative to the workspace or the home folder when
    it lies in one."""
    assert note.subject is not None
    path = note.subject
    suffix = "/" if note.folder else ""
    if work is not None and work in path.parents:
        return f"{path.relative_to(work).as_posix()}{suffix}"
    home = resolved(Path("~"))
    if home in path.parents:
        return f"~/{path.relative_to(home).as_posix()}{suffix}"
    return f"{path.as_posix()}{suffix}"
