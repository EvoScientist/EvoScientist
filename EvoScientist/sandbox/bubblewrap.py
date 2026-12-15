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

import glob
import logging
import os
import select
import subprocess
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

from .. import uv_tool
from .launcher import SandboxRefused, Wrapped
from .scope import Entry, Kind, Role, WriteScope, resolved
from .state import Code, Reason

logger = logging.getLogger(__name__)

# The system's own copies only: a bwrap in a writable folder could be replaced
# by a command, and Ubuntu's AppArmor profile names /usr/bin/bwrap.
BWRAP_PATHS = ("/usr/bin/bwrap", "/bin/bwrap", "/usr/local/bin/bwrap")
CONTAINER_MARKERS = ("/.dockerenv", "/run/.containerenv")
APPARMOR_SYSCTL = "/proc/sys/kernel/apparmor_restrict_unprivileged_userns"
# NVIDIA (with /dev/nvidia-caps/), AMD's ROCm and WSL2's GPU nodes. A missing
# /dev/nvidiaN would hide that GPU and renumber the rest.
GPU_NODES = ("/dev/nvidia*", "/dev/kfd", "/dev/dri/renderD*", "/dev/dxg")

# The host's /proc is bound writable: the NVIDIA library writes
# /proc/self/task/<tid>/comm and fails without it. Without its own bind,
# /dev/shm would be a private tmpfs the host does not see.
_BASE = (
    "--ro-bind", "/", "/",
    "--dev", "/dev",
    "--bind", "/proc", "/proc",
    "--bind-try", "/dev/shm", "/dev/shm",
)  # fmt: skip
# Both are needed: --unshare-user lets a root without CAP_SYS_ADMIN start
# bubblewrap, and --cap-drop ALL keeps root from remounting a read-only path.
_PRIVILEGE = ("--unshare-user", "--cap-drop", "ALL")
_EVO_ROLES = (Role.EVO_CONFIG, Role.EVO_DATA, Role.MEMORIES)
_PROBE_TIMEOUT = 10.0
_PID_TIMEOUT = 10.0


class Bubblewrap:
    """The launcher for Linux (see :class:`~.launcher.Launcher`)."""

    name = "bubblewrap"

    def __init__(self) -> None:
        self.bwrap = ""

    def probe(self) -> Reason | None:
        if uv_tool.docker_image():
            return Reason(
                Code.OFFICIAL_IMAGE,
                "EvoScientist runs in its official Docker image, where the "
                "container is the boundary, so commands run without a sandbox.",
            )
        bwrap = next((p for p in BWRAP_PATHS if os.access(p, os.X_OK)), None)
        if bwrap is None:
            return Reason(
                Code.BWRAP_MISSING,
                "bubblewrap is not installed, so commands run without the "
                "sandbox. Install it (sudo apt install bubblewrap, or sudo dnf "
                "install bubblewrap), then restart EvoScientist.",
            )
        failure = _try_start(bwrap)
        if failure is None:
            self.bwrap = bwrap
            return None
        return _failure_reason(failure)

    def check(self, scope: WriteScope) -> tuple[str, ...]:
        return ()

    def wrap(self, argv: list[str], scope: WriteScope, cwd: Path) -> Wrapped:
        mounts = _mounts(scope)
        _refuse_replaceable_links(scope.protected, mounts)
        _create_missing(scope, mounts)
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
    paths inside them, the writable entries inside those, ``scope.extra``,
    and after an extra path EvoScientist's own folders read-only again. A
    not-writable path that neither lies in nor holds a writable mount needs
    no mount: the read-only root covers it.
    """
    mounts = _mounts(scope)
    args = list(_BASE)
    for device in devices:
        args += ["--dev-bind-try", device, device]
    for entry in scope.writable:
        args += _bind("--bind-try", entry)
    args += _protect(scope.protected, mounts)
    for entry in scope.reopened:
        args += _bind("--bind-try", entry)
    if scope.extra:
        for entry in scope.extra:
            args += _bind("--bind", entry)
        evo = [e for e in scope.protected if e.role in _EVO_ROLES]
        args += _protect(evo, mounts)
        for entry in scope.reopened:
            if _inside(entry.path, [e.path for e in evo]):
                args += _bind("--bind-try", entry)
    return [*args, *_PRIVILEGE, "--", *argv]


def gpu_nodes() -> list[str]:
    """The GPU device nodes on this machine, looked up for each command:
    ``/dev/nvidia-uvm`` appears only once a CUDA program has run."""
    found: set[str] = set()
    for pattern in GPU_NODES:
        found.update(glob.glob(pattern))
    return sorted(found)


def _protect(entries: Sequence[Entry], mounts: list[Path]) -> list[str]:
    """Read-only mounts for the not-writable ``entries``.

    One inside a writable mount is bound read-only; it is made before the
    launch when missing, so a failed mount refuses the command. A mount point
    cannot be moved, but the folders above it can, and a command could then
    make a new folder at the old path (``mv ~/.config ~/x``, then write
    ``~/.config/git/config``). So every folder between the writable mount and
    the entry is bound onto itself first, which makes it a mount point too.
    One that only holds a writable mount is bound when it exists, so that it
    still covers that mount.
    """
    folders: set[Path] = set()
    bound: set[Path] = set()
    protect: list[str] = []
    for entry in entries:
        if _inside(entry.path, mounts):
            bound.add(entry.path)
            holder = max(
                (m for m in mounts if m in entry.path.parents),
                key=lambda m: len(m.parts),
                default=None,
            )
            if holder is not None:
                folders.update(p for p in entry.path.parents if holder in p.parents)
            protect += _bind("--ro-bind", entry)
        elif any(_inside(m, [entry.path]) for m in mounts):
            protect += _bind("--ro-bind-try", entry)
    # Folders first, outermost first: a later bind of a folder would cover the
    # read-only mounts below it. One bound read-only is a mount point anyway.
    args: list[str] = []
    for folder in sorted(folders - bound, key=lambda p: len(p.parts)):
        args += ["--bind", str(folder), str(folder)]
    return args + protect


def _bind(option: str, entry: Entry) -> list[str]:
    return [option, str(entry.path), str(entry.path)]


def _mounts(scope: WriteScope) -> list[Path]:
    return [e.path for e in (*scope.writable, *scope.reopened, *scope.extra)]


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
            f"start ({failure}), so commands run without the sandbox.",
        )
    try:
        restricted = Path(APPARMOR_SYSCTL).read_text().strip() == "1"
    except OSError:
        restricted = False
    if restricted:
        return Reason(
            Code.USERNS_BLOCKED,
            f"Ubuntu's AppArmor restriction on user namespaces blocks "
            f"bubblewrap ({failure}), so commands run without the sandbox. An "
            "administrator can allow it once with an AppArmor profile for "
            "/usr/bin/bwrap that grants userns; then restart EvoScientist.",
        )
    return Reason(
        Code.USERNS_BLOCKED,
        f"bubblewrap cannot start on this machine ({failure}); user namespaces "
        "may be turned off. Commands run without the sandbox.",
    )


def _refuse_replaceable_links(protected: Sequence[Entry], mounts: list[Path]) -> None:
    """Refuse when a link on the way to a not-writable path lies in a
    writable folder: bubblewrap cannot mount on a link, so a command could
    replace it and the path would lead to a file of its own."""
    for entry in protected:
        if entry.link is None:
            continue
        parts = entry.link.parts
        for i in range(2, len(parts) + 1):
            part = Path(*parts[:i])
            if os.path.islink(part) and _inside(resolved(part.parent), mounts):
                raise SandboxRefused(
                    f"The command did not run: {part} is a link in a folder "
                    f"commands may write, so a command could replace it and "
                    f"change {entry.link}, which must stay read-only. Replace "
                    f"the link with what it points to ({resolved(part)}), or "
                    "work in a folder that does not hold it."
                )


def _create_missing(scope: WriteScope, mounts: list[Path]) -> None:
    """Create what a mount needs before the launch; nothing is removed after.

    A missing writable folder is created, or left out when it cannot be; a
    missing ``sandbox_writable_paths`` entry cannot be told from a file, so it
    is created as a folder too. A missing writable file (``known_hosts``) is
    not created. A missing not-writable path inside a writable folder is
    created empty and
    bound read-only, so the command cannot create it; removing it later is
    not safe while another sandboxed command may still run.
    """
    for entry in (*scope.writable, *scope.reopened):
        if entry.kind is Kind.DIR and not os.path.lexists(entry.path):
            try:
                os.makedirs(entry.path, exist_ok=True)
            except OSError as exc:
                logger.debug(f"Left out {entry.path}: {exc}")
    for entry in scope.protected:
        if os.path.lexists(entry.path) or not _inside(entry.path, mounts):
            continue
        try:
            _create_empty(entry)
        except OSError as exc:
            raise SandboxRefused(
                f"The command did not run: {entry.path} must stay read-only, "
                f"and it does not exist and could not be created empty to "
                f"protect it ({exc})."
            ) from None
        if os.path.islink(entry.path):
            raise SandboxRefused(
                f"The command did not run: {entry.path} must stay read-only, "
                "and a link appeared in its place."
            )


def _create_empty(entry: Entry) -> None:
    """``entry`` as an empty folder (mode 0700) or file (0600), with its
    missing parent folders (0700)."""
    missing = []
    parent = entry.path.parent
    while not os.path.lexists(parent):
        missing.append(parent)
        parent = parent.parent
    for folder in reversed(missing):
        try:
            os.mkdir(folder, 0o700)
        except FileExistsError:
            pass
    if entry.kind is Kind.DIR:
        try:
            os.mkdir(entry.path, 0o700)
        except FileExistsError:
            pass
        return
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        os.close(os.open(entry.path, flags, 0o600))
    except FileExistsError:
        pass


def _read_pid(fd: int, popen: subprocess.Popen) -> int:
    """The shell's pid from its report, or :class:`SandboxRefused` when the
    report never comes: bubblewrap's setup failed, or it took too long."""
    deadline = time.monotonic() + _PID_TIMEOUT
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    data = b""
    while b"\n" not in data:
        left = deadline - time.monotonic()
        if left <= 0:
            raise SandboxRefused(
                f"The command did not run: bubblewrap did not start it within "
                f"{_PID_TIMEOUT:g} s."
            )
        if not poller.poll(left * 1000):
            continue
        chunk = os.read(fd, 64)
        if not chunk:
            break
        data += chunk
    line = data.split(b"\n", 1)[0].strip()
    if line.isdigit():
        return int(line)
    try:
        code = popen.wait(timeout=1)
    except subprocess.TimeoutExpired:
        code = None
    if code is not None and code < 0:
        # Stopped from outside (a cancel stops the group), not a failed setup.
        raise SandboxRefused(
            f"The command did not run: it was stopped (signal {-code}) before "
            "bubblewrap started it."
        )
    exit_code = "" if code is None else f" (exit {code})"
    raise SandboxRefused(
        f"The command did not run: bubblewrap could not set up the sandbox{exit_code}."
    )
