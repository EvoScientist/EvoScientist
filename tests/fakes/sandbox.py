"""Shared pieces of the sandbox tests: fresh per-process state, a backend,
waits for files and processes, and the folders a write scope is built from."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from EvoScientist import background as bg
from EvoScientist import sandbox
from EvoScientist.sandbox import launcher as launcher_mod
from EvoScientist.sandbox.scope import SessionFolders, WriteScope, build_scope

POSIX = pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs a POSIX shell under the launcher; native Windows has no launcher",
)

STUB_RUNTIME = type(
    "Runtime",
    (),
    {"tool_call_id": "call-test", "config": {"configurable": {"thread_id": "T"}}},
)()


def fresh_sandbox(monkeypatch, tmp_path: Path) -> Iterator[None]:
    """The TMPDIR folder goes under ``tmp_path``, and no background process
    outlives the test. Use it as an autouse fixture (``_sandbox_off`` in
    ``conftest.py`` empties the caches)."""
    monkeypatch.setattr(sandbox, "_started_groups", set())
    # The developer's own TMPDIR would hold the folder otherwise.
    monkeypatch.delenv("TMPDIR", raising=False)
    root = tmp_path / "tmproot"
    root.mkdir()
    monkeypatch.setattr(sandbox, "TMP_ROOT", str(root))
    monkeypatch.setattr(sandbox, "_tmpdir", None)
    monkeypatch.setattr("EvoScientist.setup.research_env.agent_python", lambda: None)
    bg._PROCESSES.clear()
    yield
    for proc in list(bg._PROCESSES.values()):
        try:
            bg._kill_process_tree(proc.popen, forceful=True)
        except Exception:
            pass
    bg._PROCESSES.clear()


class StandIn:
    """A launcher under any name (all but ``landlock`` confine ``chmod``)
    that records the shell command it was given and, in its place, runs
    nothing: a command that should have been refused never reaches the host.
    ``runs=True`` runs the command unconfined, for harmless commands only."""

    def __init__(self, name: str = "stand-in", *, runs: bool = False):
        self.name = name
        self.runs = runs
        self.commands: list[str] = []

    def probe(self):
        return None

    def check(self, scope):
        return ()

    def refusal(self, scope):
        return None

    def wrap(self, argv, scope, cwd):
        self.commands.append(argv[-1])
        if not self.runs:
            return sandbox.Wrapped([sys.executable, "-c", ""])
        code = "import os, sys; os.execvp(sys.argv[1], sys.argv[1:])"
        return sandbox.Wrapped([sys.executable, "-c", code, *argv])


def use_launcher(monkeypatch, launcher):
    """Turn the sandbox on with ``launcher`` as this platform's only one."""
    monkeypatch.setenv(sandbox.OPT_IN, "1")
    monkeypatch.setattr(launcher_mod, "LAUNCHERS", {sys.platform: [lambda: launcher]})
    return launcher


def make_backend(work: Path, **kwargs):
    from EvoScientist.backends import CustomSandboxBackend

    return CustomSandboxBackend(root_dir=str(work), virtual_mode=True, **kwargs)


LINKED_ENTRIES = ("added link", "nested added", "git folder", "agent env")


def linked_entry(monkeypatch, tmp_path: Path, work: Path, entry: str) -> Path:
    """Set up ``entry`` (one of :data:`LINKED_ENTRIES`) as a writable folder
    of the next session in ``work``, and return the path a command then
    replaces with a link."""
    from EvoScientist import paths

    def writable_paths(value: str) -> None:
        monkeypatch.setattr(paths, "CONFIG_DIR", tmp_path / "config")
        paths.CONFIG_DIR.mkdir(exist_ok=True)
        (paths.CONFIG_DIR / "config.yaml").write_text(
            f'sandbox_writable_paths: "{value}"\n', encoding="utf-8"
        )

    big = tmp_path / "big"
    if entry == "added link":
        # The folder the user added is a link in the workspace.
        big.mkdir()
        (work / "data").symlink_to(big)
        writable_paths(str(work / "data"))
        return work / "data"
    if entry == "nested added":
        # Two added folders outside the workspace, one inside the other.
        (big / "inner").mkdir(parents=True)
        writable_paths(f"{big}, {big / 'inner'}")
        return big / "inner"
    if entry == "git folder":
        subprocess.run(["git", "init", "-q"], cwd=work, check=True)
        return work / ".git"
    env = work / ".venv"
    (env / "bin").mkdir(parents=True)
    (env / "pyvenv.cfg").write_text("")
    # The session asks the interpreter for its sys.prefix.
    (env / "bin" / "python").write_text(f'#!/bin/sh\necho "{env}"\n')
    (env / "bin" / "python").chmod(0o755)
    monkeypatch.setattr(
        "EvoScientist.setup.research_env.agent_python",
        lambda: str(env / "bin" / "python"),
    )
    return env


def run_wrapped(box, command: str, extra: list[str] | None = None) -> str:
    """Run ``command`` through ``box.wrap`` as ``execute`` does, with
    ``extra`` as the call's approved ``extra_write_paths``; return its output."""
    from EvoScientist import agent_shell

    launch = box.wrap(agent_shell.prepare(command, None), extra_write_paths=extra or [])
    proc = subprocess.Popen(
        launch.args, env=launch.env, cwd=box.folders.work_dir,
        pass_fds=launch.pass_fds, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip
    launch.close_pass_fds()
    launch.pid(proc)
    out = proc.communicate(timeout=60)[0]
    launch.cleanup()
    return out


def wait_for(path: Path, timeout: float = 10.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and path.read_text().strip():
            return path.read_text().strip()
        time.sleep(0.05)
    raise AssertionError(f"{path} was not written")


def children_running(marker: str) -> list:
    import psutil

    found = []
    for child in psutil.Process().children(recursive=True):
        try:
            if child.status() != psutil.STATUS_ZOMBIE and marker in " ".join(
                child.cmdline()
            ):
                found.append(child)
        except psutil.Error:
            pass
    return found


def sleeping(marker: str) -> list:
    """The ``sleep`` children with ``marker`` in their command line, not the
    shell or launcher whose command line holds it too."""
    import psutil

    found = []
    for child in children_running(marker):
        try:
            if child.name() == "sleep":
                found.append(child)
        except psutil.Error:
            pass
    return found


def running_anywhere(marker: str) -> bool:
    """Whether a live process anywhere has ``marker`` in its command line: a
    leaked child is reparented and no longer counts as this test's."""
    import psutil

    for proc in psutil.process_iter(["cmdline", "status"]):
        if proc.info["status"] != psutil.STATUS_ZOMBIE and marker in " ".join(
            proc.info["cmdline"] or ()
        ):
            return True
    return False


def gone(running, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while running():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def evo_folders(tmp_path: Path) -> dict[str, Path]:
    """EvoScientist's own folders for a scope, under ``tmp_path``."""
    home = Path(os.path.expanduser("~"))
    data = tmp_path / "data"
    return {
        "home": home,
        "config_dir": tmp_path / "config",
        "data_dir": data,
        "memories_dir": data / "memories",
        "research_env": data / "envs" / "default",
        "tmpdir": tmp_path / "evo-tmp",
    }


def scope_of(
    evo: dict[str, Path], folders: SessionFolders, writable_paths: str = "", **kwargs
) -> WriteScope:
    kwargs = {"git_dir": None, "agent_env": None, **kwargs}
    return build_scope(
        folders,
        writable_paths,
        tmpdir=evo["tmpdir"],
        config_dir=evo["config_dir"],
        data_dir=evo["data_dir"],
        memories_dir=evo["memories_dir"],
        research_env=evo["research_env"],
        **kwargs,
    )
