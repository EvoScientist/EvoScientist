"""The Linux launcher: commands run under the system's bubblewrap (``bwrap``).

A command sees the whole filesystem read-only, with the write scope's folders
bound writable on top, a minimal ``/dev`` with the GPU nodes added, and the
host's ``/proc`` and ``/dev/shm``. The network, IPC and the process table stay
the host's, so ``ps``, ``kill`` and ``nohup`` behave as without the sandbox.
bubblewrap stays the shell's parent, in its process group (no
``--new-session``, no ``--die-with-parent``), so stopping that group stops
the command.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import os
import subprocess
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from ._linux import (
    failed_start,
    gpu_nodes,
    missing_extra,
    read_report,
)
from .launcher import SandboxRefused, Wrapped, make_missing_folders
from .scope import EVO_ROLES, Entry, Kind, Role, WriteScope, is_kept, resolved
from .state import RESTART, Code, Note, NoteKind, Reason

logger = logging.getLogger(__name__)

# The system's own copies only: a bwrap in a writable folder could be replaced
# by a command, and Ubuntu's AppArmor profile names /usr/bin/bwrap.
BWRAP_PATHS = (
    "/usr/bin/bwrap",
    "/bin/bwrap",
    "/usr/local/bin/bwrap",
    "/run/current-system/sw/bin/bwrap",  # NixOS
)
CONTAINER_MARKERS = ("/.dockerenv", "/run/.containerenv")
APPARMOR_SYSCTL = "/proc/sys/kernel/apparmor_restrict_unprivileged_userns"

# The host's /proc is bound writable: the NVIDIA library writes
# /proc/self/task/<tid>/comm and fails without it. Without its own bind,
# /dev/shm would be a private tmpfs the host does not see.
_BASE = (
    "--ro-bind", "/", "/",
    "--dev", "/dev",
    "--bind", "/proc", "/proc",
    "--bind-try", "/dev/shm", "/dev/shm",
)  # fmt: skip
_SHM = Path("/dev/shm")
# Both are needed: --unshare-user lets a root without CAP_SYS_ADMIN start
# bubblewrap, and --cap-drop ALL keeps root from remounting a read-only path.
_PRIVILEGE = ("--unshare-user", "--cap-drop", "ALL")
# A link to these does not turn the sandbox off: everyone on uv's Python would
# lose it, and so would anyone who links the workspace's skills/.
_LINK_MAY_CHANGE = (Role.EVO_PYTHON, Role.WS_SKILLS)
_PROBE_TIMEOUT = 10.0
_PID_TIMEOUT = 10.0


class Bubblewrap:
    """The launcher for Linux (see :class:`~.launcher.Launcher`)."""

    name = "bubblewrap"

    def __init__(self) -> None:
        self.bwrap = ""

    def probe(self) -> Reason | None:
        bwrap = next((p for p in BWRAP_PATHS if os.access(p, os.X_OK)), None)
        if bwrap is None:
            return Reason(
                Code.BWRAP_MISSING,
                "bubblewrap is not installed. Install bubblewrap with your "
                f"package manager, then {RESTART}.",
            )
        failure = _try_start(bwrap)
        if failure is None:
            self.bwrap = bwrap
            return None
        return _failure_reason(failure)

    def check(self, scope: WriteScope) -> Reason | tuple[Note, ...]:
        link = _replaceable_link(scope)
        if link is None:
            # Start-up files keep the sandbox on: a command can create a
            # missing one too.
            # One note per link, naming the first listed file behind it.
            notes: dict[Path, Note] = {}
            for entry, part in _replaceable_links(scope):
                if entry.role is Role.STARTUP:
                    notes.setdefault(
                        part,
                        Note(
                            NoteKind.LINKED_STARTUP,
                            f"{part} is a link in a folder commands may write, "
                            "so a command can replace it"
                            + (
                                "."
                                if part == entry.link
                                else f" and change {entry.link}."
                            ),
                            part,
                            # A folder on the way, or the listed path itself.
                            part != entry.link or entry.kind is Kind.DIR,
                        ),
                    )
            return tuple(notes.values())
        return Reason(
            Code.PROTECTED_LINK,
            f"Commands run without the sandbox: {link} Then {RESTART}.",
        )

    def refusal(self, scope: WriteScope) -> str | None:
        return missing_extra(scope) or _replaceable_link(scope)

    def wrap(self, argv: list[str], scope: WriteScope, cwd: Path) -> Wrapped:
        # A link made after the session's check.
        refused = self.refusal(scope)
        if refused is not None:
            raise SandboxRefused(f"The command did not run: {refused}")
        make_missing_folders((*scope.writable, *scope.reopened))
        scope = _without_missing(scope)
        read, write = os.pipe()
        # The shell runs only once bubblewrap's setup succeeded: it reports
        # its pid, then becomes the command. dash rejects a two-digit fd in a
        # redirection, so it writes through /dev/fd and the command keeps the
        # unused write end.
        report = [
            "/bin/sh",
            "-c",
            f'printf "%s\\n" "$$" > /dev/fd/{write} || exit 125; exec "$@"',
            "sh",
        ]
        released = False

        def release() -> None:
            nonlocal released
            if not released:
                released = True
                os.close(read)

        return Wrapped(
            argv=[
                self.bwrap,
                *arguments([*report, *argv], scope, gpu_nodes()),
            ],
            pass_fds=(write,),
            shell_pid=lambda popen: _read_pid(read, popen),
            release=release,
        )


def arguments(
    argv: Sequence[str], scope: WriteScope, devices: Iterable[str]
) -> list[str]:
    """bubblewrap's options that run ``argv`` confined to ``scope``.

    bubblewrap applies mounts in order and a later one covers an earlier one:
    the base, the GPU ``devices``, then the writable folders, the not-writable
    paths inside them, the writable entries inside those and the not-writable
    paths inside these again, ``scope.extra``, and after an extra path
    EvoScientist's own folders read-only again. A
    not-writable path that neither lies in nor holds a writable mount needs
    no mount: the read-only root covers it.
    """
    mounts = _mounts(scope)
    args = list(_BASE)
    for device in devices:
        args += ["--dev-bind-try", device, device]
    writable = {e.path for e in scope.writable}
    for entry in scope.writable:
        # One inside another is writable already; a mount of its own would
        # refuse removing or renaming it (EBUSY).
        if writable.isdisjoint(entry.path.parents):
            args += _bind("--bind-try", entry)
    # One inside an extra path is writable for that command; a mount of its
    # own would stay under the extra bind, and a program that replaces the
    # file (`git config --global`, `ssh-keygen -R`) would fail with EBUSY.
    extras = [e.path for e in scope.extra]
    kept = tuple(
        e for e in scope.protected if not _inside(e.path, extras) and is_kept(e, scope)
    )
    args += _in_place(kept, mounts)
    args += _protect(kept, mounts)
    for entry in scope.reopened:
        if not _inside(entry.path.parent, extras):
            args += _bind("--bind-try", entry)
    # A not-writable path inside a writable-again folder (`~/.bashrc` linked
    # into the research environment) is bound read-only again after it.
    again = [e for e in kept if any(r.path in e.path.parents for r in scope.reopened)]
    args += _protect(again, mounts)
    if scope.extra:
        before = dataclasses.replace(scope, protected=kept, extra=())
        for entry in scope.extra:
            # As above: no mount of its own where it is writable already.
            if not (
                _inside(entry.path.parent, extras) or _writable(entry.path, before)
            ):
                args += _bind("--bind", entry)
        evo = [e for e in scope.protected if e.role in EVO_ROLES and is_kept(e, scope)]
        args += _in_place(evo, mounts)
        args += _protect(evo, mounts)
        for entry in scope.reopened:
            if _inside(entry.path, [e.path for e in evo]):
                args += _bind("--bind-try", entry)
        args += _protect(again, mounts)
        # An extra path inside one of those stays writable for this command.
        for entry in scope.extra:
            if _inside(entry.path, [e.path for e in again]):
                args += _bind("--bind", entry)
    return [*args, *_PRIVILEGE, "--", *argv]


def _in_place(entries: Sequence[Entry], mounts: list[Path]) -> list[str]:
    """Each folder on the way from a writable mount to one of EvoScientist's
    own folders among ``entries``, mounted on itself so that a command cannot
    rename it (EBUSY): renamed, ``~/.config`` would take the config folder
    with it, and a command could make another in its place for the next
    start. Seatbelt's last rule does the same. A bare ``rename()`` between
    that folder and the one above then fails with EXDEV; ``mv`` copies. A
    folder that is an entry itself (the data folder above memories) gets a
    mount of its own anyway."""
    own = {entry.path for entry in entries}
    way = {
        folder
        for entry in entries
        if entry.role in EVO_ROLES
        for folder in entry.path.parents
        if _inside(folder, mounts) and folder not in mounts and folder not in own
    }
    return [arg for folder in sorted(way) for arg in ("--bind-try", *[str(folder)] * 2)]


def _protect(entries: Sequence[Entry], mounts: list[Path]) -> list[str]:
    """Read-only mounts for the not-writable ``entries``.

    One inside a writable mount, or one that holds a writable mount (so that
    it still covers that mount), is bound read-only when it exists. A missing
    one holds nothing to protect, so it is left out rather than made.
    """
    return [
        arg
        for entry in entries
        if _inside(entry.path, mounts) or any(_inside(m, [entry.path]) for m in mounts)
        for arg in _bind("--ro-bind-try", entry)
    ]


def _bind(option: str, entry: Entry) -> list[str]:
    return [option, str(entry.path), str(entry.path)]


def _mounts(scope: WriteScope) -> list[Path]:
    """The writable mounts: the scope's, and the base's ``/dev/shm``, so a
    not-writable path placed there is bound read-only too."""
    return [_SHM, *(e.path for e in (*scope.writable, *scope.reopened, *scope.extra))]


def _inside(path: Path, roots: Iterable[Path]) -> bool:
    return any(path == root or root in path.parents for root in roots)


def _try_start(bwrap: str) -> str | None:
    """None when ``/bin/sh`` runs under the flags a command gets, else what
    happened, for the reason's text. Every command needs ``/bin/sh``, which
    systems without ``/bin/true`` (NixOS) still have."""
    try:
        result = subprocess.run(
            [bwrap, *_BASE, *_PRIVILEGE, "--", "/bin/sh", "-c", ":"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=_PROBE_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return f"it did not start /bin/sh within {_PROBE_TIMEOUT:g} s"
    except OSError as exc:
        return f"it could not be run: {exc}"
    if result.returncode == 0:
        return None
    # The message differs by cause, so it is logged, not parsed.
    message = result.stderr.decode("utf-8", errors="replace").strip()
    logger.debug(f"{bwrap} failed its start probe: {message}")
    return f"it exits {result.returncode} at start"


def _failure_reason(failure: str) -> Reason:
    """Why bubblewrap cannot start, named from the machine, not its message."""
    if any(os.path.exists(marker) for marker in CONTAINER_MARKERS):
        return Reason(
            Code.IN_CONTAINER,
            f"EvoScientist runs inside a container where bubblewrap cannot "
            f"start ({failure}).",
        )
    try:
        restricted = Path(APPARMOR_SYSCTL).read_text().strip() == "1"
    except OSError:
        restricted = False
    if restricted:
        return Reason(
            Code.APPARMOR_USERNS,
            f"Ubuntu's AppArmor restriction on user namespaces blocks "
            f"bubblewrap ({failure}). An "
            "administrator can allow it once with an AppArmor profile for "
            f"/usr/bin/bwrap that grants userns; then {RESTART}.",
        )
    return Reason(
        Code.USERNS_BLOCKED,
        f"bubblewrap cannot start on this machine ({failure}); user namespaces "
        "may be turned off.",
    )


def _replaceable_link(scope: WriteScope) -> str | None:
    """Why and how to fix it, when a link on the way to a not-writable path
    other than a start-up file lies in a folder commands may write."""
    for entry, part in _replaceable_links(scope):
        if entry.role is not Role.STARTUP:
            return (
                f"{part} is a link in a folder commands may write, so a "
                f"command could replace it and change {entry.link}, which "
                "must stay read-only. Replace the link with what it points "
                f"to ({resolved(part)}), or work in a folder that does not "
                "hold it."
            )
    return None


def _replaceable_links(scope: WriteScope) -> Iterator[tuple[Entry, Path]]:
    """Each not-writable entry with a link on its way that lies in a folder
    commands may write: bubblewrap cannot mount on a link, so a command
    could replace it and the path would lead to a file of its own. A link in
    a folder an extra path grants is writable for that command, unless it
    leads to one of EvoScientist's folders."""
    extras = [e.path for e in scope.extra]
    # Each call builds every mount; with a linked home folder all entries ask
    # about the same folder.
    writable = functools.cache(lambda folder: _writable(folder, scope))
    for entry in scope.protected:
        if entry.link is None or entry.role in _LINK_MAY_CHANGE:
            continue
        parts = entry.link.parts
        for i in range(2, len(parts) + 1):
            part = Path(*parts[:i])
            if not os.path.islink(part):
                continue
            # Resolved, as the extra paths are: the home folder may be
            # reached through a link too.
            folder = resolved(part.parent)
            if entry.role not in EVO_ROLES and _inside(folder, extras):
                continue
            if writable(folder):
                yield entry, part


def _writable(folder: Path, scope: WriteScope) -> bool:
    """Whether commands may write in ``folder``: the last of the scope's
    mounts over it decides, and the read-only root covers the rest."""
    mounts = arguments([], scope, [])[len(_BASE) : -len(_PRIVILEGE) - 1]
    writable = _inside(folder, [_SHM])  # the base binds it writable
    for option, target in zip(mounts[::3], mounts[2::3], strict=True):
        if _inside(folder, [Path(target)]):
            writable = option != "--ro-bind-try"
    return writable


def _without_missing(scope: WriteScope) -> WriteScope:
    """The scope without the entries still missing: bubblewrap skips a
    ``--bind-try`` or ``--ro-bind-try`` source only when its lookup fails with
    ``ENOENT``, and one under a file (``ENOTDIR``, a file at
    ``~/.config/systemd``) would refuse every command. A missing not-writable
    path holds nothing to protect."""

    def present(entries: tuple[Entry, ...]) -> tuple[Entry, ...]:
        return tuple(e for e in entries if os.path.exists(e.path))

    return dataclasses.replace(
        scope,
        writable=present(scope.writable),
        protected=present(scope.protected),
        reopened=present(scope.reopened),
    )


def _read_pid(fd: int, popen: subprocess.Popen) -> int:
    """The shell's pid from its report, or :class:`SandboxRefused` when the
    report never comes: bubblewrap's setup failed, or it took too long."""
    data = read_report(fd, _PID_TIMEOUT, "bubblewrap", line=True)
    line = data.split(b"\n", 1)[0].strip()
    if line.isdigit():
        return int(line)
    raise failed_start(
        popen,
        "bubblewrap",
        "bubblewrap could not set up the sandbox",
        _last_stderr_line(popen),
    )


def _last_stderr_line(popen: subprocess.Popen) -> str:
    """bubblewrap's last line on stderr when that is a pipe (``execute``),
    read without waiting; a background job's stderr is its log file, which
    ``background.launch`` reads."""
    if popen.stderr is None:
        return ""
    try:
        fd = popen.stderr.fileno()
        os.set_blocking(fd, False)
        data = os.read(fd, 4096)
    except (OSError, ValueError):
        return ""
    lines = data.decode("utf-8", errors="replace").strip().splitlines()
    return lines[-1].strip() if lines else ""
