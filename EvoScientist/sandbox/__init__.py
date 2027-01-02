"""Command confinement: agent commands run in an OS sandbox that limits writes.

Every agent shell command (``execute`` and ``run_in_background``) passes
through :meth:`Sandbox.wrap` between ``agent_shell.prepare`` and ``Popen``.
Reads and the network stay open; writes are limited to the session's
:class:`~.scope.WriteScope`. A platform launcher (:mod:`.launcher`) enforces
the scope; where none can run, the state is off with the reason and commands
run as before. ``dangerous_mode`` is the only way to turn it off.
"""

from __future__ import annotations

import atexit
import dataclasses
import errno
import functools
import logging
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from .launcher import LAUNCHERS, Launcher, SandboxRefused, Wrapped, pick
from .scope import (
    Entry,
    Kind,
    Role,
    SessionFolders,
    WriteScope,
    build_scope,
    resolved,
)
from .state import (
    DANGEROUS_TEXT,
    RESTART,
    Code,
    Note,
    NoteKind,
    Reason,
    SandboxState,
)

if TYPE_CHECKING:
    from ..agent_shell import ShellLaunch

__all__ = [
    "LAUNCHERS",
    "Code",
    "Entry",
    "Kind",
    "Launcher",
    "Note",
    "NoteKind",
    "Reason",
    "Role",
    "Sandbox",
    "SandboxRefused",
    "SandboxState",
    "SessionFolders",
    "Wrapped",
    "WriteScope",
    "agent_environment",
    "for_session",
    "git_folders",
    "process_facts",
]

logger = logging.getLogger(__name__)

# A short folder: a Unix socket path is limited to about 100 bytes, and a
# TMPDIR inside a deep workspace breaks multiprocessing managers on Python 3.12.
TMP_ROOT = "/tmp"
# An inherited TMPDIR up to this long holds the folder instead (clusters give
# each job a large one while /tmp is small). Measured on Python 3.12: a
# multiprocessing manager works under a root of up to 62 characters and fails
# from 64; the rest is room for other sockets, such as tmux's.
_MAX_SITE_ROOT = 46
_GIT_TIMEOUT = 10
_PYTHON_TIMEOUT = 10


# --------------------------------------------------------------------------- #
# The commands' TMPDIR: one private folder per process
# --------------------------------------------------------------------------- #
_tmpdir: Path | None = None
_tmpdir_lock = threading.Lock()


def _site_root() -> str | None:
    """The inherited ``TMPDIR`` when it can hold the folder: an existing
    absolute folder other than /tmp, short enough for socket names."""
    value = os.environ.get("TMPDIR", "").strip()
    if not value or not os.path.isabs(value) or len(value) > _MAX_SITE_ROOT:
        return None
    if not os.path.isdir(value) or resolved(value) == resolved(TMP_ROOT):
        return None
    return value


def _process_tmpdir() -> Path:
    """Create this process's ``TMPDIR`` folder on first use (mode 0700), in
    the inherited ``TMPDIR`` when it is short enough, else in /tmp.

    Raises ``OSError`` from the /tmp attempt when both fail.
    """
    global _tmpdir
    with _tmpdir_lock:
        if _tmpdir is None:
            path = None
            site = _site_root()
            if site is not None:
                try:
                    path = Path(tempfile.mkdtemp(prefix="evo-", dir=site))
                except OSError as exc:
                    logger.warning(
                        f"Could not create the commands' temporary folder in "
                        f"{site} ({exc}); using {TMP_ROOT}."
                    )
            if path is None:
                path = Path(tempfile.mkdtemp(prefix="evo-", dir=TMP_ROOT))
            os.chmod(path, 0o700)
            atexit.register(_remove_tmpdir, path)
            _tmpdir = path
        return _tmpdir


# Process groups of the sandboxed commands this process started (each starts
# its own); a detached worker (`nohup job &`) stays in its command's group.
_started_groups: set[int] = set()
_groups_lock = threading.Lock()


def _group_alive(pgid: int) -> bool:
    if not hasattr(os, "killpg"):  # native Windows runs no launcher
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True  # it exists, but is not ours to signal
    return True


def _record_group(pgid: int) -> None:
    """Remember a command's process group, forgetting the ones that ended."""
    with _groups_lock:
        for ended in [g for g in _started_groups if not _group_alive(g)]:
            _started_groups.discard(ended)
        _started_groups.add(pgid)


def _remove_tmpdir(path: Path) -> None:
    """Remove the folder at exit, unless a process a command started may
    still use it; then it is left for the system's /tmp cleanup."""
    with _groups_lock:
        if any(_group_alive(g) for g in _started_groups):
            return
    shutil.rmtree(path, ignore_errors=True)


def _tmp_fix(exc: OSError, root: str | Path | None = None) -> str:
    """What the user can do about a folder that could not be made in ``root``
    (/tmp by default)."""
    root = TMP_ROOT if root is None else root
    if exc.errno == errno.ENOSPC:
        return f"Free space in {root}"
    if exc.errno == errno.EROFS:
        return f"{root} is read-only: mount a writable {root} (a tmpfs)"
    if exc.errno in (errno.EACCES, errno.EPERM):
        return (
            f"This user cannot create folders in {root}: make it writable (mode 1777)"
        )
    return f"Make sure {root} exists and this user can write it"


def _ready_tmpdir(path: Path) -> None:
    """Check the folder is still this user's private folder before a command;
    create it again at the same path when something removed it."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        try:
            os.mkdir(path, 0o700)
            os.chmod(path, 0o700)
        except FileExistsError:
            pass
        except OSError as exc:
            raise SandboxRefused(
                f"The command did not run: the commands' temporary folder {path} "
                f"was removed and could not be created again ({exc}). "
                f"{_tmp_fix(exc, path.parent)}, or {RESTART}."
            ) from None
        info = os.lstat(path)
    getuid = getattr(os, "getuid", None)
    private = stat.S_ISDIR(info.st_mode) and (
        getuid is None
        or (info.st_uid == getuid() and stat.S_IMODE(info.st_mode) == 0o700)
    )
    if not private:
        raise SandboxRefused(
            f"The command did not run: the commands' temporary folder {path} is no "
            "longer a folder only this user can open (mode 0700). To get a new "
            f"one, {RESTART}."
        )


# --------------------------------------------------------------------------- #
# Per-session lookups
# --------------------------------------------------------------------------- #
def git_folders(work_dir: str | Path) -> tuple[Path | None, Path | None]:
    """The repository's git folder for ``work_dir`` as git reports it (the
    main repository's for a worktree, ``.git/modules/...`` for a submodule),
    and the repository's top folder when ``work_dir`` is a subfolder of it
    (None at a repository's, a worktree's or a submodule's top); both None
    outside a repository or without git."""
    git = shutil.which("git")
    if git is None:
        return None, None
    # Asked one at a time: a path may hold a newline, so two answers in one
    # output could not be told apart.
    common_dir = _rev_parse(git, work_dir, "--git-common-dir")
    if not common_dir:
        return None, None
    # A relative answer is relative to the folder git ran in.
    common = resolved(Path(work_dir) / common_dir)
    prefix = (_rev_parse(git, work_dir, "--show-prefix") or "").strip("/")
    if not prefix:
        return common, None
    return common, resolved(work_dir).parents[len(Path(prefix).parts) - 1]


def _rev_parse(git: str, work_dir: str | Path, flag: str) -> str | None:
    """What ``git rev-parse <flag>`` prints in ``work_dir``, without its final
    newline; None when it fails."""
    try:
        result = subprocess.run(
            [git, "rev-parse", flag],
            cwd=str(work_dir),
            capture_output=True,
            stdin=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.debug(f"git rev-parse {flag} in {work_dir}: {exc}")
        return None
    if result.returncode != 0:
        return None
    return result.stdout.removesuffix("\n")


def _git_name(work_dir: Path, found: Path) -> Path:
    """The ``.git`` in ``work_dir`` or a folder above it that leads to
    ``found``, git's answer, or ``found`` itself (a worktree's or a
    submodule's): from a subfolder, git names the target of a link that
    stands in that ``.git``'s place."""
    for folder in (work_dir, *work_dir.parents):
        if resolved(folder / ".git") == found:
            return folder / ".git"
    return found


def _python_prefix(python: str, cwd: Path) -> str | None:
    """The ``sys.prefix`` ``python`` reports, run in ``cwd``, or None.

    Asking the interpreter covers a pyenv, asdf or mise shim, a script that
    picks its Python from the folder it runs in, as well as a link.
    """
    try:
        result = subprocess.run(
            [python, "-c", "import sys; print(sys.prefix)"],
            cwd=cwd if cwd.is_dir() else None,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
            timeout=_PYTHON_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.debug(f"{python} -c 'print(sys.prefix)' in {cwd}: {exc}")
        return None
    # The last line: a broken .pth line can print a warning first.
    lines = result.stdout.strip().splitlines()
    return lines[-1] if result.returncode == 0 and lines else None


def agent_environment(
    python: str | None, prefix: str | None, own_prefixes: Sequence[str]
) -> tuple[Path | None, str]:
    """The agent's Python environment when it may be written, and why or why not
    (no reason when the agent's shell has no ``python``).

    ``prefix`` is the ``sys.prefix`` the agent's ``python`` reports. A venv,
    a conda environment, or a Python installation this user owns (pyenv's)
    is added; conda's base, a Python installed by the system or marked
    externally managed, and the environments EvoScientist runs from
    (``own_prefixes``: its venv and that venv's base) are not.
    """
    if python is None:
        # Nothing was left out, so there is nothing to say.
        return None, ""
    if prefix is None:
        return None, f"{python} did not say where it is installed"
    root = Path(prefix)
    if (root / "pyvenv.cfg").is_file():
        kind = "venv"
    elif (root / "conda-meta").is_dir():
        if (root / "condabin").is_dir():
            return None, f"{resolved(root)} is conda's base environment"
        kind = "conda environment"
    elif _owned_installation(root):
        kind = "Python installation"
    else:
        return None, (
            f"{python} is not in a venv, a conda environment or a Python "
            "installation this user owns"
        )
    env = resolved(root)
    if any(env == resolved(own) for own in own_prefixes):
        return None, f"{env} is the environment EvoScientist runs from"
    return env, f"{env} is the agent's {kind}"


def _owned_installation(prefix: Path) -> bool:
    """Whether ``prefix`` is a Python installation this user owns
    (``~/.pyenv/versions/3.12.x``).

    It must hold the standard library (``lib/python3.*/os.py``), so a user
    site folder does not count, and must not be marked externally managed
    (uv's interpreters, which pip refuses anyway).
    """
    getuid = getattr(os, "getuid", None)
    if getuid is None:  # native Windows runs no launcher
        return False
    stdlib = [p.parent for p in prefix.glob("lib/python3*/os.py")]
    if not stdlib or any((lib / "EXTERNALLY-MANAGED").exists() for lib in stdlib):
        return False
    try:
        return prefix.stat().st_uid == getuid()
    except OSError:
        return False


# --------------------------------------------------------------------------- #
# The session's sandbox
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class _Session:
    launcher: Launcher
    tmpdir: Path
    git_dir: Path | None
    agent_env: Path | None
    writable_paths: str
    # The writable entries as resolved when the state was decided: a command
    # that replaces one of their paths with a link must not move what the next
    # command may write. The reopened entries are built for each command: all
    # but known_hosts (which build_scope checks) lie in EvoScientist's data
    # folder, which no command may write, and a Node installed mid-session
    # joins them.
    writable: tuple[Entry, ...] = ()


class Sandbox:
    """One session's sandbox: its state, and the wrap of each command."""

    def __init__(self, folders: SessionFolders, *, dangerous: bool) -> None:
        self.folders = folders
        self._dangerous = dangerous
        self._session: _Session | None = None
        self._state: SandboxState | None = None
        # The first read runs the git and Python lookups: the server's
        # registration and its graph build may both make it.
        self._state_lock = threading.Lock()

    def _off(
        self, code: Code, text: str, skipped: tuple[Reason, ...] = ()
    ) -> SandboxState:
        return SandboxState(
            launcher=None,
            reason=Reason(code, text),
            scope=None,
            agent_python=None,
            agent_python_note="",
            skipped=skipped,
        )

    @property
    def state(self) -> SandboxState:
        """Decided on first read, which is when an agent is built: the
        state picks the run's mode (real paths or the rewritten ones), so
        the git lookup, the commands' temporary folder and the launcher's
        check run then, not at the first command. Read once also when two
        threads read it first."""
        if self._state is None:
            with self._state_lock:
                if self._state is None:
                    self._state = self._decide()
        return self._state

    def _decide(self) -> SandboxState:
        if self._dangerous:
            return self._off(Code.DANGEROUS_MODE, DANGEROUS_TEXT)
        picked = pick()
        launcher, skipped = picked.launcher, picked.skipped
        if launcher is None:
            assert picked.reason is not None
            return self._off(picked.reason.code, picked.reason.text, skipped)
        try:
            tmpdir = _process_tmpdir()
        except OSError as exc:
            return self._off(
                Code.TMPDIR_UNAVAILABLE,
                f"Could not create the commands' temporary folder in {TMP_ROOT} "
                f"({exc.strerror or exc}). {_tmp_fix(exc)}, then {RESTART}.",
                skipped,
            )
        from ..config.settings import load_config
        from ..setup.research_env import agent_python

        python = agent_python()
        prefix = (
            None if python is None else _python_prefix(python, self.folders.work_dir)
        )
        agent_env, note = agent_environment(
            python, prefix, (sys.prefix, sys.base_prefix)
        )
        git_dir, repository = git_folders(self.folders.work_dir)
        session = _Session(
            launcher=launcher,
            tmpdir=tmpdir,
            # As named, so that a link a command left in their place is seen.
            git_dir=None
            if git_dir is None
            else _git_name(self.folders.work_dir, git_dir),
            agent_env=None if agent_env is None else Path(prefix).absolute(),
            # config.yaml only; a change applies after a restart.
            writable_paths=load_config().sandbox_writable_paths,
        )
        scope = self._build(session)
        pinned = _pinned(scope.writable)
        if pinned != scope.writable:
            scope = self._build(session, fixed_writable=pinned)
        session.writable = scope.writable
        # Only now: a command's scope reads the writable entries.
        self._session = session
        checked = launcher.check(scope)
        if isinstance(checked, Reason):
            return self._off(checked.code, checked.text, skipped)
        return SandboxState(
            launcher=launcher.name,
            reason=None,
            scope=scope,
            agent_python=agent_env,
            agent_python_note=note,
            notes=tuple(checked),
            skipped=skipped,
            repository=repository,
        )

    def _scope(self, extra: Sequence[str] = ()) -> WriteScope:
        """One command's scope: the writable entries as when the state was
        decided, less those whose path now leads elsewhere; the rest, decided
        from those, and ``extra`` as the filesystem is now."""
        session = self._session
        assert session is not None
        return self._build(session, extra, fixed_writable=_unmoved(session.writable))

    def _build(
        self,
        session: _Session,
        extra: Sequence[str] = (),
        fixed_writable: Sequence[Entry] | None = None,
    ) -> WriteScope:
        from .. import paths
        from ..setup.research_env import env_dir

        return build_scope(
            self.folders,
            session.writable_paths,
            tmpdir=session.tmpdir,
            git_dir=session.git_dir,
            agent_env=session.agent_env,
            config_dir=paths.CONFIG_DIR,
            data_dir=paths.DATA_DIR,
            memories_dir=paths.MEMORIES_DIR,
            research_env=env_dir(),
            extra=extra,
            fixed_writable=fixed_writable,
        )

    def unattended_refusal(self, *, never_pauses: bool) -> str | None:
        """The refusal of a command on a run that never pauses for a person
        (*never_pauses*) where this sandbox is off and the user has not
        consented to that (:mod:`.consent`), or None: the command may go on
        to the other checks."""
        if not never_pauses:
            return None
        if self.folders.autoskill:
            # Never built dangerous; dangerous_mode as this process started
            # with it, as every other agent of the process has it.
            from ..EvoScientist import _ensure_config

            if _ensure_config().dangerous_mode:
                return None
        from . import consent

        answer = consent.unattended(self.state)
        if answer is None or answer is consent.Consent.YES:
            return None
        return consent.refusal(self.state, answer)

    def refusal(self, extra_write_paths: Sequence[str]) -> str | None:
        """Why the launcher would refuse a command given ``extra_write_paths``
        (absolute paths), or None. Only for a sandbox that is on."""
        session = self._session
        assert session is not None
        return session.launcher.refusal(self._scope(extra_write_paths))

    def wrap(
        self, launch: ShellLaunch, *, extra_write_paths: Sequence[str] = ()
    ) -> ShellLaunch:
        """The launch to run for one command.

        Off: ``launch`` itself, unchanged. On: the same launch run by the
        launcher, with ``TMPDIR`` set. Raises :class:`SandboxRefused` when
        the command cannot be sandboxed; it must not run then.
        """
        if not self.state.on:
            return launch
        session = self._session
        assert session is not None
        _ready_tmpdir(session.tmpdir)
        # Popen(shell=True) runs a string command the same way.
        argv = (
            list(launch.args)
            if isinstance(launch.args, list)
            else ["/bin/sh", "-c", launch.args]
        )
        name = session.launcher.name
        try:
            wrapped = session.launcher.wrap(
                argv, self._scope(extra_write_paths), resolved(self.folders.work_dir)
            )
        except SandboxRefused:
            raise
        except Exception as exc:
            raise _launcher_failed(name, exc) from exc
        env = dict(os.environ if launch.env is None else launch.env)
        env["TMPDIR"] = str(session.tmpdir)
        # zsh writes a here-document to $TMPPREFIX*, by default in /tmp.
        env["TMPPREFIX"] = str(session.tmpdir / "zsh")
        return dataclasses.replace(
            launch,
            args=list(wrapped.argv),
            env=env,
            pass_fds=wrapped.pass_fds,
            shell_pid=_tracked_pid(name, wrapped.shell_pid),
            release=wrapped.release,
        )


# Where each writable entry led when a session of this process first
# resolved it, by the path as named: a link that a command re-pointed in one
# session must not widen a session opened later (another workspace, a
# --mode=run folder).
_first_place: dict[Path, Path] = {}
_first_place_lock = threading.Lock()


def _pinned(entries: tuple[Entry, ...]) -> tuple[Entry, ...]:
    """``entries`` less those that a link now leads elsewhere than when this
    process first resolved them. An entry with no link is a real folder at
    the name given, so nothing redirected it, though an earlier link may have
    had that name."""
    kept, left_out = [], []
    for entry in entries:
        named = entry.link or entry.path
        with _first_place_lock:
            first = _first_place.setdefault(named, entry.path)
            # The destination leads to itself: replaced by a link later, it is
            # no first sighting for a session that names it directly.
            _first_place.setdefault(entry.path, entry.path)
        if first == entry.path or entry.link is None:
            kept.append(entry)
        else:
            left_out.append((named, first))
    for named, first in left_out:
        if not _within_kept(named, kept):
            _warn_repointed(named, first)
    return tuple(kept)


def _within_kept(path: Path, kept: list[Entry]) -> bool:
    """Whether ``path`` now leads into a kept entry, so commands may write
    there anyway (``mv .venv .venv-old && ln -s .venv-old .venv``)."""
    now = resolved(path)
    return any(e.path == now or e.path in now.parents for e in kept)


@functools.cache
def _warn_repointed(named: Path, first: Path) -> None:
    logger.warning(
        f"Commands may not write {named}: it now leads to {resolved(named)}, not "
        f"to {first} as when this EvoScientist process first used it. If that "
        f"change is wanted, {RESTART}."
    )


def _unmoved(entries: tuple[Entry, ...]) -> tuple[Entry, ...]:
    """``entries`` less those whose path no longer resolves to itself: a
    launcher would follow the new link to wherever it leads. One whose link,
    as named, now leads elsewhere stays: only the link moved."""
    kept, moved = [], []
    for entry in entries:
        if resolved(entry.path) != entry.path:
            moved.append(entry.path)
            continue
        kept.append(entry)
    for entry in kept:
        if entry.link is not None and not _within_kept(entry.link, kept):
            _warn_relinked(entry.link, entry.path)
    for path in moved:
        if not _within_kept(path, kept):
            _warn_moved(path)
    return tuple(kept)


@functools.cache
def _warn_relinked(link: Path, path: Path) -> None:
    logger.warning(
        f"{link} no longer leads to {path}, as it did when the session started. "
        f"Commands may still write {path}; a write through {link} counts where "
        f"it leads now, like any other path. If that change is wanted, {RESTART}."
    )


@functools.cache
def _warn_moved(path: Path) -> None:
    logger.warning(
        f"Commands may no longer write {path}: it now leads to {resolved(path)}, "
        f"through a link made since the session started. If that change is "
        f"wanted, {RESTART}."
    )


def process_facts(*, dangerous: bool) -> dict:
    """What holds for every session of this process, for the server's
    record: ``dangerous_mode``, and without it the launcher (None when there
    is none) with the reason and the launchers tried before. A workspace can
    still run without the sandbox (Landlock and a workspace at the home
    folder); only its own state says so."""
    if dangerous:
        return {
            "dangerous_mode": True,
            "launcher": None,
            "code": Code.DANGEROUS_MODE.value,
            "text": DANGEROUS_TEXT,
            "skipped": [],
        }
    picked = pick()
    facts: dict = {
        "dangerous_mode": False,
        "launcher": picked.launcher.name if picked.launcher is not None else None,
        "skipped": [[r.code.value, r.text] for r in picked.skipped],
    }
    if picked.reason is not None:
        facts["code"] = picked.reason.code.value
        facts["text"] = picked.reason.text
    return facts


def _launcher_failed(name: str, exc: Exception) -> SandboxRefused:
    return SandboxRefused(
        f"The command did not run: the {name} sandbox failed "
        f"({type(exc).__name__}: {exc})."
    )


def _tracked_pid(
    name: str, shell_pid: Callable[[subprocess.Popen], int] | None
) -> Callable[[subprocess.Popen], int]:
    """The shell's pid for a sandboxed command, which also records the
    command's process group (``Popen.pid``, see :data:`_started_groups`).

    A failure of the launcher's ``shell_pid`` is reported as
    :class:`SandboxRefused`; the caller then stops the process, which did not
    start as it should.
    """

    def pid(process: subprocess.Popen) -> int:
        _record_group(process.pid)
        if shell_pid is None:
            return process.pid
        try:
            return shell_pid(process)
        except SandboxRefused:
            raise
        except Exception as exc:
            raise _launcher_failed(name, exc) from exc

    return pid


@functools.lru_cache(maxsize=128)
def _session_sandbox(
    work_dir: Path,
    skills_dir: Path | None,
    media_dir: Path | None,
    dangerous: bool,
    autoskill: bool,
) -> Sandbox:
    return Sandbox(
        SessionFolders(work_dir, skills_dir, media_dir, autoskill), dangerous=dangerous
    )


def for_session(
    work_dir: str | Path,
    skills_dir: str | Path | None,
    media_dir: str | Path | None,
    *,
    dangerous: bool,
    autoskill: bool = False,
) -> Sandbox:
    """The sandbox for a session's folders, one object per set of inputs, so
    ``execute`` and ``run_in_background`` share it.

    ``media_dir`` is the workspace's ``media/`` when ``work_dir`` is a run
    folder; None means ``<work_dir>/media``. AutoSkills has none.
    """
    # Resolved, so the backend's resolved folder and run_in_background's
    # configured one give the same object.
    work = resolved(work_dir)
    if autoskill:
        media = None
    else:
        media = resolved(media_dir) if media_dir is not None else work / "media"
    skills = None
    if skills_dir is not None:
        # The folder's own name is kept: when it is a link, the scope says so.
        skills = resolved(Path(skills_dir).parent) / Path(skills_dir).name
    return _session_sandbox(work, skills, media, dangerous, autoskill)
