"""The Linux fallback launcher: commands run under Landlock where bubblewrap
cannot start.

A short standard-library script (``_landlock_exec.py``), run on EvoScientist's
own Python, grants the write scope's paths, restricts itself and execs the
shell in place, so ``Popen.pid`` and its process group are the shell's.
Landlock only grants: it cannot keep a path inside a granted folder read-only.
``check`` turns the session off where that would expose the home folder or
EvoScientist's own folders, leaves out the other entries that hold such a
path, and names every gap in the state's notes.
"""

from __future__ import annotations

import ctypes
import errno
import functools
import logging
import os
import select
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from .. import uv_tool
from .bubblewrap import gpu_nodes, make_missing_folders
from .launcher import SandboxRefused, Wrapped
from .scope import Entry, Role, WriteScope, resolved
from .state import Code, Reason

logger = logging.getLogger(__name__)

# landlock_create_ruleset, the same number on x86_64 and arm64.
_SYS_CREATE_RULESET = 444
_CREATE_RULESET_VERSION = 1

# LANDLOCK_ACCESS_FS_* rights.
WRITE_FILE = 1 << 1
REMOVE_DIR = 1 << 4
REMOVE_FILE = 1 << 5
MAKE_CHAR = 1 << 6
MAKE_DIR = 1 << 7
MAKE_REG = 1 << 8
MAKE_SOCK = 1 << 9
MAKE_FIFO = 1 << 10
MAKE_BLOCK = 1 << 11
MAKE_SYM = 1 << 12
REFER = 1 << 13
TRUNCATE = 1 << 14  # ABI 3

V9FS_MAGIC = 0x01021997

# Single files a command writes. /dev/pts and /proc are granted as folders:
# a pty is created after the rules are built, and CUDA writes /proc/self/...
DEVICE_FILES = ("/dev/null", "/dev/zero", "/dev/full", "/dev/tty", "/dev/ptmx")
FILE_RIGHT_FOLDERS = ("/dev/pts", "/proc")
SHARED_FOLDERS = ("/dev/shm",)

_EVO_ROLES = (Role.EVO_CONFIG, Role.EVO_DATA)
_EXTRA_REFUSED = (Role.EVO_CONFIG, Role.EVO_DATA, Role.MEMORIES)
_REPORT_TIMEOUT = 10.0
_SCRIPT = Path(__file__).with_name("_landlock_exec.py")


def handled_rights(abi: int) -> int:
    """The rights the ruleset handles: the write rights only. Reads, running
    programs, device ioctls (ABI 5), the network (ABI 4) and scopes (ABI 6)
    stay open, as under bubblewrap."""
    rights = (
        WRITE_FILE
        | REMOVE_DIR
        | REMOVE_FILE
        | MAKE_CHAR
        | MAKE_DIR
        | MAKE_REG
        | MAKE_SOCK
        | MAKE_FIFO
        | MAKE_BLOCK
        | MAKE_SYM
        | REFER
    )
    return rights | TRUNCATE if abi >= 3 else rights


def folder_rights(abi: int) -> int:
    """The rights a writable folder gets: every handled one but making device
    nodes, which nothing in a workspace needs and which root could use to
    write a disk through a node it made there. The same for every folder, so
    moves between them keep working (``REFER``)."""
    rights = handled_rights(abi)
    return rights & ~(MAKE_CHAR | MAKE_BLOCK)


def file_rights(abi: int) -> int:
    """The rights a single file can hold."""
    return WRITE_FILE | TRUNCATE if abi >= 3 else WRITE_FILE


class Landlock:
    """The fallback launcher for Linux (see :class:`~.launcher.Launcher`)."""

    name = "landlock"

    def __init__(self) -> None:
        self.abi = 0
        self.skipped: tuple[Reason, ...] = ()
        # 9p folders held open for the life of the process (see _plan).
        self._pins: dict[Path, int] = {}
        self._pins_lock = threading.Lock()

    def probe(self) -> Reason | None:
        if uv_tool.docker_image():
            return Reason(
                Code.OFFICIAL_IMAGE,
                "EvoScientist runs in its official Docker image, where the "
                "container is the boundary, so commands run without a sandbox.",
            )
        try:
            abi = landlock_abi()
        except OSError as exc:
            return _unavailable(exc)
        if abi < 2:
            return Reason(
                Code.LANDLOCK_UNAVAILABLE,
                f"Landlock cannot run either: this kernel offers only Landlock "
                f"ABI {abi}, which refuses every move between folders; ABI 2 "
                "(Linux 5.19) or later is needed.",
            )
        self.abi = abi
        return None

    def check(self, scope: WriteScope) -> Reason | tuple[str, ...]:
        plan = _plan(scope, self.abi)
        if isinstance(plan, Reason):
            return plan
        notes = list(plan.notes)
        if self.skipped:
            # With bubblewrap's cause and fix: running it keeps the paths
            # Landlock cannot protect read-only too.
            codes = ", ".join(dict.fromkeys(r.code.value for r in self.skipped))
            texts = " ".join(dict.fromkeys(r.text for r in self.skipped))
            notes.insert(
                0,
                f"Commands run under Landlock because bubblewrap cannot start "
                f"here ({codes}): {texts}",
            )
        return tuple(notes)

    def wrap(self, argv: list[str], scope: WriteScope, cwd: Path) -> Wrapped:
        plan = _plan(scope, self.abi)
        if isinstance(plan, Reason):
            raise SandboxRefused(f"The command did not run: {plan.text}")
        _refuse_extra(scope)
        make_missing_folders([*plan.granted, *plan.covered])
        # After the folders are made: one made just now is pinned too.
        self._pin(e.path for e in plan.granted if filesystem_type(e.path) == V9FS_MAGIC)
        pairs = rules(plan.granted, self.abi, gpu_nodes())
        script = _script()  # before the pipe: a failure here leaks nothing
        read, write = os.pipe()
        released = False

        def release() -> None:
            nonlocal released
            if not released:
                released = True
                os.close(read)

        flat = [str(item) for pair in pairs for item in pair]
        return Wrapped(
            argv=[
                sys.executable,
                "-I",
                "-S",
                "-c",
                script,
                str(handled_rights(self.abi)),
                str(write),
                *flat,
                "--",
                *argv,
            ],
            pass_fds=(write,),
            shell_pid=lambda popen: _read_report(read, popen),
            release=release,
        )

    def _pin(self, paths: Iterable[Path]) -> None:
        """Hold each folder open (``O_PATH``, not inherited) so its inode,
        and the Landlock rule tied to it, outlive the lookups. Kept until
        the process exits: no hook tells when a session ends. A folder that
        cannot be opened is left unpinned; its writes are then refused."""
        with self._pins_lock:
            for path in paths:
                if path in self._pins:
                    continue
                try:
                    self._pins[path] = os.open(path, os.O_PATH | os.O_CLOEXEC)
                except OSError as exc:
                    logger.debug(f"Could not pin {path}: {exc}")


# --------------------------------------------------------------------------- #
# Availability
# --------------------------------------------------------------------------- #
def landlock_abi() -> int:
    """The kernel's Landlock ABI version; raises :class:`OSError` with the
    system call's error when Landlock cannot be used."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(
        ctypes.c_long(_SYS_CREATE_RULESET),
        None,
        ctypes.c_size_t(0),
        ctypes.c_uint32(_CREATE_RULESET_VERSION),
    )
    if result < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return int(result)


def _unavailable(exc: OSError) -> Reason:
    if exc.errno == errno.ENOSYS:
        cause = (
            "this kernel is built without Landlock (Linux 5.19 or later with "
            "Landlock is needed)"
        )
    elif exc.errno == errno.EOPNOTSUPP:
        cause = (
            "Landlock is built into this kernel but turned off at boot (add "
            "landlock to the kernel's lsm= option)"
        )
    else:
        cause = (
            f"the Landlock system call fails here ({exc.strerror}), for example "
            "because a container's seccomp profile refuses it"
        )
    return Reason(Code.LANDLOCK_UNAVAILABLE, f"Landlock cannot run either: {cause}.")


# --------------------------------------------------------------------------- #
# What one session or command may write
# --------------------------------------------------------------------------- #
class _Plan:
    def __init__(
        self,
        granted: list[Entry],
        notes: list[str],
        pinned: list[Path],
        covered: list[Entry],
    ) -> None:
        self.granted = granted
        self.notes = notes
        self.pinned = pinned
        # Writable entries another grant covers: no rule of their own, but
        # made when missing like the granted ones.
        self.covered = covered


def _plan(
    scope: WriteScope,
    abi: int,
    *,
    home: Path | None = None,
    filesystem: Callable[[Path], int | None] | None = None,
) -> Reason | _Plan:
    """The entries to grant and the notes, or why Landlock cannot run.

    Landlock cannot keep a not-writable path inside a granted folder
    read-only. So a workspace at or above the home folder, or one that
    overlaps EvoScientist's config or data folder, turns it off; the
    workspace's other not-writable paths stay writable and are named; any
    other writable entry that overlaps a not-writable path is left out,
    except the folder that holds the Python EvoScientist runs on (uv's Python
    downloads), which stays granted and is named. Granted folders on 9p are
    listed for pinning and named.
    """
    home = resolved(Path("~")) if home is None else home
    filesystem = filesystem_type if filesystem is None else filesystem
    work = next((e for e in scope.writable if e.role is Role.WORKSPACE), None)
    notes: list[str] = []
    noted: set[Path] = set()

    def note_writable(entry: Entry, where: Path) -> None:
        if entry.path not in noted:
            noted.add(entry.path)
            notes.append(
                f"{entry.path} is writable on this run where it overlaps "
                f"{where}: Landlock cannot keep part of a granted folder "
                "read-only."
            )

    granted: list[Entry] = []
    covered: list[Entry] = []
    if work is not None:
        if _within(home, work.path):
            return Reason(
                Code.WORKSPACE_HOLDS_HOME,
                f"The workspace {work.path} holds the home folder {home}, and "
                "Landlock cannot keep the credentials and settings there "
                "read-only, so commands run without the sandbox. Start "
                "EvoScientist from a project folder to get it back.",
            )
        for entry in scope.protected:
            if entry.role in _EVO_ROLES and _overlap(entry.path, work.path):
                return Reason(
                    Code.WORKSPACE_HOLDS_EVOSCIENTIST,
                    f"The workspace {work.path} overlaps EvoScientist's folder "
                    f"{entry.path}, which Landlock cannot keep read-only, so "
                    "commands run without the sandbox. Use a workspace outside "
                    "it.",
                )
        granted.append(work)
        for entry in scope.protected:
            if _overlap(entry.path, work.path):
                note_writable(entry, work.path)

    for entry in scope.writable:
        if entry is work:
            continue
        # Covered by another grant: the workspace's (a folder added inside
        # it), or a reopened entry's (the research environment as the
        # agent's Python). Not called unwritable for what lies around it.
        if (work is not None and _within(entry.path, work.path)) or any(
            _within(entry.path, r.path) for r in scope.reopened
        ):
            covered.append(entry)
            continue
        held = [
            p
            for p in scope.protected
            if _overlap(p.path, entry.path) and p.role is not Role.EVO_PYTHON
        ]
        if held:
            notes.append(
                f"{entry.path} is not writable on this run: it overlaps "
                f"{held[0].path}, which must stay read-only."
            )
            continue
        granted.append(entry)
    granted.extend(scope.reopened)
    granted.extend(scope.extra)

    # 9p makes a new inode on each lookup and a Landlock rule is tied to one,
    # so a grant there holds only while something keeps the folder open: the
    # launcher pins these folders for the life of the process.
    pinned = [e.path for e in granted if filesystem(e.path) == V9FS_MAGIC]
    for path in pinned:
        notes.append(
            f"{path} is on a 9p filesystem (a Windows drive under WSL2): "
            "Landlock's grant there holds only while EvoScientist keeps the "
            "folder open, which it does until it exits. If the folder is "
            "renamed, or removed and made again, writes there are refused "
            "until EvoScientist restarts."
        )

    # The launcher runs on sys.executable: its venv (sys.prefix) and that
    # venv's base installation both run before Landlock applies.
    for python in dict.fromkeys((resolved(sys.prefix), resolved(sys.base_prefix))):
        holder = next((e.path for e in granted if _within(python, e.path)), None)
        if holder is None:
            continue
        notes.append(
            f"EvoScientist's own Python ({python}) lies in {holder}, which "
            "commands may write; a change there runs in the next command's "
            "launcher before Landlock applies, and in EvoScientist at its next "
            "start."
        )
    if abi < 3:
        notes.append(
            f"This kernel offers Landlock ABI {abi}, which does not refuse "
            "truncating a file by its path outside the write scope."
        )
    if _is_root():
        notes.append(
            "EvoScientist runs as root, and Landlock leaves root's privileges "
            "to commands: writes through /proc/sys and loading kernel modules "
            "are not refused. Run EvoScientist as a regular user to close this."
        )
    return _Plan(granted, notes, pinned, covered)


def _is_root() -> bool:
    geteuid = getattr(os, "geteuid", None)
    return geteuid is not None and geteuid() == 0


def _refuse_extra(scope: WriteScope) -> None:
    """``extra_write_paths`` that Landlock cannot grant safely: a missing
    path, or one that overlaps EvoScientist's config, data or memories
    folder outside its reopened entries."""
    for entry in scope.extra:
        if not os.path.exists(entry.path):
            raise SandboxRefused(
                f"The command did not run: {entry.path} in extra_write_paths "
                "does not exist; create it first."
            )
        if any(_within(entry.path, r.path) for r in scope.reopened):
            continue
        for p in scope.protected:
            if p.role in _EXTRA_REFUSED and _overlap(entry.path, p.path):
                raise SandboxRefused(
                    f"The command did not run: {entry.path} in "
                    f"extra_write_paths overlaps EvoScientist's folder {p.path}, "
                    "which Landlock cannot keep read-only inside it."
                )


def rules(
    entries: Iterable[Entry], abi: int, devices: Iterable[str]
) -> list[tuple[int, str]]:
    """``(rights, path)`` for each path that exists: every handled right on a
    folder, the file rights on a file or device node."""
    folder, single = folder_rights(abi), file_rights(abi)
    out: list[tuple[int, str]] = []
    for path in [*(str(e.path) for e in entries), *SHARED_FOLDERS]:
        try:
            mode = os.stat(path).st_mode
        except OSError:
            continue  # left out for this command
        out.append((folder if stat.S_ISDIR(mode) else single, path))
    for path in [*DEVICE_FILES, *devices, *FILE_RIGHT_FOLDERS]:
        if os.path.exists(path):
            out.append((single, path))
    return out


def filesystem_type(path: Path) -> int | None:
    """``statfs``'s ``f_type`` for ``path``, or None when it cannot be read.
    ``f_type`` is the first field on every Linux architecture."""
    buffer = ctypes.create_string_buffer(256)
    if _libc().statfs(os.fsencode(path), buffer) != 0:
        return None
    return ctypes.c_long.from_buffer(buffer).value


def _within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _overlap(a: Path, b: Path) -> bool:
    return _within(a, b) or _within(b, a)


@functools.cache
def _libc() -> ctypes.CDLL:
    return ctypes.CDLL(None, use_errno=True)


@functools.cache
def _script() -> str:
    return _SCRIPT.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# The start report
# --------------------------------------------------------------------------- #
def _read_report(fd: int, popen: subprocess.Popen) -> int:
    """``popen.pid`` once the launcher reported ``ok`` and the exec closed
    the pipe, else :class:`SandboxRefused` with the launcher's reason."""
    deadline = time.monotonic() + _REPORT_TIMEOUT
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    data = b""
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            raise SandboxRefused(
                f"The command did not run: Landlock did not start it within "
                f"{_REPORT_TIMEOUT:g} s."
            )
        if not poller.poll(left * 1000):
            continue
        chunk = os.read(fd, 4096)
        if not chunk:
            break
        data += chunk
    text = data.decode("utf-8", errors="replace")
    if text == "ok\n":
        return popen.pid
    if text.startswith("ok\n"):
        raise SandboxRefused(
            f"The command did not run: Landlock applied, but the shell could "
            f"not be started ({text[3:]})."
        )
    if text:
        raise SandboxRefused(
            f"The command did not run: Landlock could not be applied ({text})."
        )
    try:
        code = popen.wait(timeout=1)
    except subprocess.TimeoutExpired:
        code = None
    if code is not None and code < 0:
        raise SandboxRefused(
            f"The command did not run: it was stopped (signal {-code}) before "
            "Landlock started it."
        )
    exit_code = "" if code is None else f" (exit {code})"
    raise SandboxRefused(
        f"The command did not run: the Landlock launcher ended before applying "
        f"its rules{exit_code}."
    )
