"""What the two Linux launchers (bubblewrap and Landlock) share: the GPU
nodes, the folders made before a launch, EvoScientist's own folders, and the
reading of a launcher's start report."""

from __future__ import annotations

import glob
import logging
import os
import select
import subprocess
import time
from collections.abc import Iterable

from .launcher import SandboxRefused
from .scope import Entry, Kind, Role, WriteScope

logger = logging.getLogger(__name__)

# NVIDIA (with /dev/nvidia-caps/), AMD's ROCm and WSL2's GPU nodes. A missing
# /dev/nvidiaN would hide that GPU and renumber the rest.
GPU_NODES = ("/dev/nvidia*", "/dev/kfd", "/dev/dri/renderD*", "/dev/dxg")
# Read-only again after an extra path (see Launcher.wrap).
EVO_ROLES = (Role.EVO_CONFIG, Role.EVO_DATA, Role.MEMORIES)


def gpu_nodes() -> list[str]:
    """The GPU device nodes on this machine, looked up for each command:
    ``/dev/nvidia-uvm`` appears only once a CUDA program has run."""
    found: set[str] = set()
    for pattern in GPU_NODES:
        found.update(glob.glob(pattern))
    return sorted(found)


def missing_extra(scope: WriteScope) -> str | None:
    """The refusal for an extra path that does not exist: neither launcher
    can add one."""
    for entry in scope.extra:
        if not os.path.exists(entry.path):
            return (
                f"{entry.path} in extra_write_paths does not exist, and a path is "
                "never widened to its parent. For a program that creates or "
                "replaces a file there, name its folder."
            )
    return None


def make_missing_folders(entries: Iterable[Entry]) -> None:
    """Create the missing folders among ``entries`` before the launch, or
    leave one out when it cannot be (logged at debug level); nothing is
    removed after.

    A missing ``sandbox_writable_paths`` entry cannot be told from a file, so
    it is created as a folder too. A missing writable file (``known_hosts``)
    is not created.
    """
    for entry in entries:
        if entry.kind is Kind.DIR and not os.path.lexists(entry.path):
            try:
                os.makedirs(entry.path, exist_ok=True)
            except OSError as exc:
                logger.debug(f"Left out {entry.path}: {exc}")


def read_report(fd: int, timeout: float, launcher: str, *, line: bool) -> bytes:
    """What the launcher wrote on its report pipe: up to the first newline
    when ``line`` is set, else up to the end of file. Raises
    :class:`SandboxRefused` when nothing ends it within ``timeout``."""
    deadline = time.monotonic() + timeout
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    data = b""
    while not (line and b"\n" in data):
        left = deadline - time.monotonic()
        # At the deadline, what is already in the pipe still counts: a report
        # (or the exec's end of file) that came in just before it.
        if left <= 0 and not poller.poll(0):
            raise SandboxRefused(
                f"The command did not run: {launcher} did not start it within "
                f"{timeout:g} s."
            )
        if left > 0 and not poller.poll(left * 1000):
            continue
        chunk = os.read(fd, 4096)
        if not chunk:
            break
        data += chunk
    return data


def failed_start(
    popen: subprocess.Popen, launcher: str, failure: str, said: str = ""
) -> SandboxRefused:
    """The refusal for a launcher that ended without a report: stopped from
    outside (a cancel stops the group), or ``failure`` with its exit code and
    ``said``, which is logged as a warning too."""
    try:
        code = popen.wait(timeout=1)
    except subprocess.TimeoutExpired:
        code = None
    if code is not None and code < 0:
        return SandboxRefused(
            f"The command did not run: it was stopped (signal {-code}) before "
            f"{launcher} started it."
        )
    exit_code = "" if code is None else f" (exit {code})"
    said = f": {said}" if said else ""
    logger.warning(f"{failure}{exit_code}{said}")
    return SandboxRefused(f"The command did not run: {failure}{exit_code}{said}.")
