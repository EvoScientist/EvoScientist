"""The Linux fallback launcher (Landlock).

The rules, the session check, the availability reasons and the refusals run
everywhere, with the kernel's answers stood in. The tests that apply real
Landlock rules run where the kernel offers Landlock; the ``sandbox-linux`` CI
job sets ``EVO_TEST_LANDLOCK=required`` so that they fail there instead of
skipping.
"""

from __future__ import annotations

import errno
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from EvoScientist import agent_shell, sandbox, uv_tool
from EvoScientist import background as bg
from EvoScientist.sandbox import landlock as ll
from EvoScientist.sandbox import launcher as launcher_mod
from EvoScientist.sandbox.scope import SessionFolders, listed_files, resolved
from EvoScientist.sandbox.state import Code, NoteKind, Reason
from tests.fakes.sandbox import (
    POSIX,
    children_running,
    evo_folders,
    fresh_sandbox,
    gone,
    linked_entry,
    make_backend,
    run_wrapped,
    running_anywhere,
    scope_of,
    sleeping,
    use_launcher,
    wait_for,
)

LINUX = pytest.mark.skipif(sys.platform != "linux", reason="Landlock is Linux's")
# The registered launchers, before the fixture below empties the table.
REAL_LAUNCHERS = dict(launcher_mod.LAUNCHERS)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    # Landlock runs on Linux: on macOS the built-ins would add the per-user
    # temp folder, which holds tmp_path.
    monkeypatch.setattr("EvoScientist.sandbox.scope._darwin_user_dirs", list)
    yield from fresh_sandbox(monkeypatch, tmp_path)


@pytest.fixture
def home(monkeypatch, tmp_path):
    path = tmp_path / "home"
    path.mkdir()
    monkeypatch.setenv("HOME", str(path))
    monkeypatch.setenv("USERPROFILE", str(path))
    return path


@pytest.fixture
def stand_in(monkeypatch):
    """The kernel's answers stood in: ABI 4, and no 9p anywhere."""
    monkeypatch.setattr(ll, "landlock_abi", lambda: 4)
    monkeypatch.setattr(ll, "filesystem_type", lambda path: None)


def _launcher(abi: int = 4) -> ll.Landlock:
    launcher = ll.Landlock()
    launcher.abi = abi
    return launcher


def _granted(launcher: ll.Landlock, scope, work: Path) -> dict[str, int]:
    """The ``{path: rights}`` a command gets, read from the launcher's argv."""
    wrapped = launcher.wrap(["true"], scope, work)
    wrapped.release()
    for fd in wrapped.pass_fds:
        os.close(fd)
    argv = wrapped.argv
    pairs = argv[argv.index("-c") + 4 : argv.index("--")]
    return {pairs[i + 1]: int(pairs[i]) for i in range(0, len(pairs), 2)}


# --------------------------------------------------------------------------- #
# The rules
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("abi", [2, 3, 8])
def test_only_the_write_rights_are_handled(abi):
    handled = ll.handled_rights(abi)

    # Reads and running programs (bits 0, 2, 3) stay open, as do device
    # ioctls (bit 15) and everything newer ABIs add.
    assert handled & 0b1101 == 0
    assert handled >> 15 == 0
    assert bool(handled & ll.TRUNCATE) is (abi >= 3)
    assert ll.file_rights(abi) == ll.WRITE_FILE | (ll.TRUNCATE if abi >= 3 else 0)


@POSIX
@pytest.mark.parametrize("case", ["workspace", "run folder", "autoskills"])
def test_folders_files_and_devices_get_their_rights(
    monkeypatch, tmp_path, home, stand_in, case
):
    evo = evo_folders(home)
    ws = tmp_path / "ws"
    ws.mkdir()
    (home / ".ssh").mkdir()
    (home / ".ssh" / "known_hosts").write_text("")
    gpu = tmp_path / "nvidia0"
    gpu.write_text("")
    monkeypatch.setattr(ll, "gpu_nodes", lambda: [str(gpu)])
    if case == "run folder":
        folders = SessionFolders(ws / "runs" / "r1", ws / "skills", ws / "media")
    elif case == "autoskills":
        proposals = evo["memories_dir"] / "autoskills" / "proposals"
        folders = SessionFolders(proposals, ws / "skills", None, autoskill=True)
    else:
        folders = SessionFolders(ws, ws / "skills", ws / "media")
    scope = scope_of(evo, folders, "~/new/data")

    granted = _granted(_launcher(), scope, ws)

    folder, single = ll.folder_rights(4), ll.file_rights(4)
    work = resolved(folders.work_dir)
    assert granted[str(work)] == folder
    # Handled but never granted: no device node can be made anywhere.
    assert folder & (ll.MAKE_CHAR | ll.MAKE_BLOCK) == 0
    devices = ll.MAKE_CHAR | ll.MAKE_BLOCK
    assert ll.handled_rights(4) & devices == devices
    # Missing writable folders are made first; a file is not.
    assert granted[str(resolved(home / "new" / "data"))] == folder
    assert granted[str(resolved(evo["research_env"]))] == folder
    assert granted[str(resolved(home / ".ssh" / "known_hosts"))] == single
    assert granted["/dev/null"] == single
    # The GPU nodes, looked up for each command.
    assert granted[str(resolved(gpu))] == single
    if os.path.isdir("/proc"):
        assert granted["/proc"] == single
    # Nothing above or beside the scope, and no not-writable path.
    for path in (home, home / ".ssh", evo["data_dir"], evo["config_dir"]):
        assert str(resolved(path)) not in granted


# --------------------------------------------------------------------------- #
# The session check
# --------------------------------------------------------------------------- #
@POSIX
@pytest.mark.parametrize(
    ("layout", "code", "words"),
    [
        ("the home folder", Code.WORKSPACE_HOLDS_HOME, "project folder"),
        ("above the home folder", Code.WORKSPACE_HOLDS_HOME, "project folder"),
        ("holds the data folder", Code.WORKSPACE_HOLDS_EVOSCIENTIST, "evo"),
        ("inside the config folder", Code.WORKSPACE_HOLDS_EVOSCIENTIST, "config"),
    ],
)
def test_a_workspace_landlock_cannot_confine_turns_it_off(
    monkeypatch, tmp_path, stand_in, layout, code, words
):
    home = tmp_path / "top" / "home"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    evo = evo_folders(tmp_path / "evo")
    ws = {
        "the home folder": home,
        "above the home folder": tmp_path / "top",
        "holds the data folder": tmp_path / "evo",
        "inside the config folder": evo["config_dir"] / "ws",
    }[layout]
    ws.mkdir(parents=True, exist_ok=True)
    scope = scope_of(evo, SessionFolders(ws, None, None))
    launcher = _launcher()

    reason = launcher.check(scope)

    assert reason.code is code
    assert words in reason.text
    with pytest.raises(sandbox.SandboxRefused):
        _launcher().wrap(["true"], scope, ws)


@POSIX
def test_what_landlock_cannot_protect_is_named_or_left_out(
    monkeypatch, tmp_path, home, stand_in
):
    evo = evo_folders(home)
    ws = tmp_path / "ws"
    git = tmp_path / "main" / ".git"
    nine = tmp_path / "nine"
    downloads = tmp_path / "uv" / "python"
    zdot = tmp_path / "zdot"
    for path in (ws / "xdg", git, nine, home / ".ssh" / "keys", downloads / "3.12"):
        path.mkdir(parents=True)
    # EvoScientist runs on one of uv's Python downloads.
    monkeypatch.setattr(sys, "base_prefix", str(downloads / "3.12"))
    # Listed files inside the workspace: Landlock stays on and says so.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(ws / "xdg"))
    monkeypatch.setenv("ZDOTDIR", str(zdot))
    monkeypatch.setattr(
        ll, "filesystem_type", lambda p: ll.V9FS_MAGIC if p == resolved(nine) else 0
    )
    # Holding a folder open needs Linux's O_PATH; the Linux-only test below
    # covers it.
    monkeypatch.setattr(ll.Landlock, "_pin", lambda self, paths: None)
    # Additions that hold, or lie in, a not-writable path, or sit on 9p; and
    # one inside the workspace, which the workspace's grant covers anyway.
    drafts, output = ws / "skills" / "drafts", ws / "output"
    scope = scope_of(
        evo,
        SessionFolders(ws, ws / "skills", ws / "media"),
        f"~, ~/.ssh/keys, {nine}, {drafts}, {downloads}, {output}, {zdot}",
        git_dir=git,
    )
    launcher = _launcher()

    checked = launcher.check(scope)
    notes = "\n".join(n.text for n in checked)
    granted = _granted(launcher, scope, ws)

    subjects = {n.kind: set() for n in checked}
    for n in checked:
        subjects[n.kind].add(n.subject)
    in_ws = [f.entry.path for f in listed_files() if f.env == "XDG_CONFIG_HOME"]
    for path in (ws / "skills", ws / "media", *in_ws):
        assert f"{resolved(path)} is writable on this run" in notes
        assert resolved(path) in subjects[NoteKind.UNPROTECTED]
    assert str(resolved(git)) in granted
    # The folder holding EvoScientist's Python stays granted, and is named.
    assert str(resolved(downloads)) in granted
    assert f"{resolved(downloads)} is not writable" not in notes
    assert f"lies in {resolved(downloads)}, which commands may write" in notes
    for path in (home, home / ".ssh" / "keys", zdot):
        assert f"{resolved(path)} is not writable on this run" in notes
        assert resolved(path) in subjects[NoteKind.LEFT_OUT]
        assert str(resolved(path)) not in granted
    assert f"{resolved(drafts)} is not writable" not in notes
    # Covered by the workspace's grant, and still made when missing.
    assert output.is_dir()
    # On 9p the folder is granted, and named for its limits.
    assert str(resolved(nine)) in granted
    assert f"{resolved(nine)} is on a 9p filesystem" in notes
    assert resolved(nine) in subjects[NoteKind.NINE_P]
    assert "ABI 4" not in notes


@POSIX
def test_the_research_environment_as_the_agents_python_is_not_called_unwritable(
    tmp_path, home, stand_in
):
    # No usable python on PATH: the agent's Python is the research environment.
    evo = evo_folders(home)
    ws = tmp_path / "ws"
    ws.mkdir()
    scope = scope_of(evo, SessionFolders(ws, None, None), agent_env=evo["research_env"])
    launcher = _launcher()

    notes = "\n".join(n.text for n in launcher.check(scope))
    granted = _granted(launcher, scope, ws)

    assert "is not writable on this run" not in notes
    assert str(resolved(evo["research_env"])) in granted


def _held_open(path: Path) -> int:
    """How many of this process's descriptors point at ``path``."""
    count = 0
    for fd in os.listdir("/proc/self/fd"):
        try:
            count += os.readlink(f"/proc/self/fd/{fd}") == str(path)
        except OSError:
            pass
    return count


@LINUX
def test_a_launcher_that_cannot_be_read_leaks_no_descriptor(
    monkeypatch, tmp_path, home, stand_in
):
    ws = tmp_path / "ws"
    ws.mkdir()
    scope = scope_of(evo_folders(home), SessionFolders(ws, None, None))

    def unreadable():
        raise OSError("the launcher script is gone")

    monkeypatch.setattr(ll, "_script", unreadable)
    before = len(os.listdir("/proc/self/fd"))

    with pytest.raises(OSError, match="is gone"):
        _launcher().wrap(["true"], scope, ws)

    assert len(os.listdir("/proc/self/fd")) == before


@LINUX
def test_a_workspace_on_9p_is_held_open_for_landlocks_grant(
    monkeypatch, tmp_path, home, stand_in
):
    ws = tmp_path / "ws"
    ws.mkdir()
    # A writable folder on the same drive that the first command makes.
    out = tmp_path / "drive" / "out"
    nine = {resolved(ws), resolved(out)}
    monkeypatch.setattr(
        ll,
        "filesystem_type",
        lambda p: ll.V9FS_MAGIC if p in nine and p.exists() else 0,
    )
    scope = scope_of(evo_folders(home), SessionFolders(ws, None, None), str(out))
    launcher = _launcher()

    notes = launcher.check(scope)
    first = _granted(launcher, scope, ws)
    # Made by the first command, and held open for it already.
    assert _held_open(resolved(out)) == 1
    _granted(launcher, scope, ws)

    assert any(f"{resolved(ws)} is on a 9p filesystem" in n.text for n in notes)
    assert str(resolved(ws)) in first
    # Held once, across commands, and by this process only.
    assert _held_open(resolved(ws)) == _held_open(resolved(out)) == 1
    assert _held_open(tmp_path / "evo-tmp") == 0


@pytest.mark.parametrize(
    ("abi", "layout"), [(2, "base"), (3, "venv"), (3, "both"), (3, "apart")]
)
def test_the_truncation_gap_and_the_launchers_python_are_named(
    monkeypatch, tmp_path, home, stand_in, abi, layout
):
    ws = tmp_path / "ws"
    ws.mkdir()
    # EvoScientist's base Python, or its venv (a dev install into the
    # project's .venv), in a folder commands may write; or neither.
    elsewhere = home / "opt"
    base = ws / "python" if layout == "base" else elsewhere / "python"
    venv = ws / ".venv" if layout in ("venv", "both") else elsewhere / "venv"
    monkeypatch.setattr(sys, "base_prefix", str(base))
    monkeypatch.setattr(sys, "prefix", str(venv))
    # For "both", the venv's base in another folder commands may write, as
    # uv's Python folder is.
    added = "~/opt" if layout == "both" else ""
    scope = scope_of(evo_folders(home), SessionFolders(ws, None, None), added)
    launcher = _launcher(abi)

    notes = launcher.check(scope)

    named = [n for n in notes if n.kind is NoteKind.OWN_PYTHON]
    expected = {"base": [base], "venv": [venv], "both": [venv, base]}
    for note, python in zip(named, expected.get(layout, []), strict=True):
        assert str(resolved(python)) in note.text
        assert note.subject == resolved(python)
    assert any(n.kind is NoteKind.TRUNCATION for n in notes) is (abi == 2)


@pytest.mark.parametrize("root", [True, False])
def test_root_is_named(monkeypatch, tmp_path, home, stand_in, root):
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(os, "geteuid", lambda: 0 if root else 1000, raising=False)
    scope = scope_of(evo_folders(home), SessionFolders(ws, None, None))

    notes = _launcher().check(scope)

    assert any(n.kind is NoteKind.ROOT for n in notes) is root


@POSIX
@pytest.mark.parametrize(
    ("extra", "refused"),
    [
        ("missing", "does not exist"),
        ("holds the config folder", "overlaps EvoScientist's folder"),
        ("inside the data folder", "overlaps EvoScientist's folder"),
        (
            "inside memories kept outside the data folder",
            "overlaps EvoScientist's folder",
        ),
        ("inside the research environment", None),
        ("another folder", None),
    ],
)
def test_extra_write_paths_landlock_cannot_grant_are_refused(
    tmp_path, home, stand_in, extra, refused
):
    evo = {**evo_folders(home), "memories_dir": tmp_path / "memories"}
    ws = tmp_path / "ws"
    path = {
        "missing": tmp_path / "missing",
        "holds the config folder": evo["config_dir"].parent,
        "inside the data folder": evo["data_dir"] / "sub",
        "inside memories kept outside the data folder": evo["memories_dir"] / "sub",
        "inside the research environment": evo["research_env"] / "lib",
        "another folder": tmp_path / "other",
    }[extra]
    for folder in (ws, evo["config_dir"]):
        folder.mkdir(parents=True, exist_ok=True)
    if extra != "missing":
        path.mkdir(parents=True, exist_ok=True)
    scope = scope_of(evo, SessionFolders(ws, None, None), extra=[str(path)])

    # Asked before a person approves the paths, then again at the launch.
    refusal = _launcher().refusal(scope)
    if refused:
        assert refused in refusal
        if "overlaps" in refused:
            assert (
                "bubblewrap, where it can run, keeps that folder read-only" in refusal
            )
        with pytest.raises(sandbox.SandboxRefused, match=refused):
            _launcher().wrap(["true"], scope, ws)
    else:
        assert refusal is None
        assert str(resolved(path)) in _granted(_launcher(), scope, ws)


# --------------------------------------------------------------------------- #
# Availability
# --------------------------------------------------------------------------- #
@POSIX
@pytest.mark.parametrize(
    ("kernel", "code", "words"),
    [
        (OSError(errno.ENOSYS, "x"), Code.LANDLOCK_UNAVAILABLE, "built without"),
        (OSError(errno.EOPNOTSUPP, "x"), Code.LANDLOCK_UNAVAILABLE, "turned off"),
        (OSError(errno.EPERM, "x"), Code.LANDLOCK_UNAVAILABLE, "seccomp"),
        (1, Code.LANDLOCK_UNAVAILABLE, "ABI 1"),
        (2, None, None),
        ("official image", Code.OFFICIAL_IMAGE, "official Docker image"),
    ],
)
def test_the_state_says_why_landlock_cannot_run(
    monkeypatch, tmp_path, kernel, code, words
):
    def abi():
        if isinstance(kernel, OSError):
            raise kernel
        return 4 if kernel == "official image" else kernel

    monkeypatch.setattr(ll, "landlock_abi", abi)
    monkeypatch.setattr(ll, "filesystem_type", lambda path: None)
    prefix = tmp_path / "prefix"
    prefix.mkdir()
    if kernel == "official image":
        (prefix / uv_tool.DOCKER_MARKER).write_text("")
    monkeypatch.setattr(sys, "prefix", str(prefix))
    work = tmp_path / "ws"
    work.mkdir()
    use_launcher(monkeypatch, ll.Landlock())

    state = sandbox.for_session(work, None, None, dangerous=False).state

    if code is None:
        assert (state.launcher, state.reason) == ("landlock", None)
        return
    assert state.reason.code is code
    assert words in state.reason.text
    launch = agent_shell.prepare("echo ran", None)
    assert sandbox.for_session(work, None, None, dangerous=False).wrap(launch) is launch


@LINUX
def test_the_filesystem_type_is_read_from_the_kernel(tmp_path):
    # PROC_SUPER_MAGIC: a wrong field or offset would not give it.
    assert ll.filesystem_type(Path("/proc")) == 0x9FA0
    # Whatever the temporary folder is on (9p on WSL2), the type is read.
    assert ll.filesystem_type(tmp_path) is not None
    assert ll.filesystem_type(tmp_path / "missing") is None


@LINUX
def test_where_bubblewrap_cannot_start_landlock_runs(monkeypatch, tmp_path, stand_in):
    from EvoScientist.sandbox import bubblewrap as bw

    monkeypatch.setattr(bw, "BWRAP_PATHS", (str(tmp_path / "missing"),))
    monkeypatch.setattr(launcher_mod, "LAUNCHERS", REAL_LAUNCHERS)
    work = tmp_path / "ws"
    work.mkdir()

    state = sandbox.for_session(work, None, None, dangerous=False).state

    assert state.launcher == "landlock"
    assert [r.code for r in state.skipped] == [Code.BWRAP_MISSING]
    # The real state, in one start-up line.
    from EvoScientist.sandbox import message

    assert message.describe(state).startswith(
        "Sandbox: commands run under Landlock. Bubblewrap is not installed: "
        f"{message.docs_link('install-bubblewrap')}."
    )


class _Unavailable:
    def __init__(self, reason):
        self.name = "stand-in"
        self.reason = reason

    def probe(self):
        return self.reason


@POSIX
@pytest.mark.parametrize("machine", ["no Landlock", "the official image", "Landlock"])
def test_after_bubblewrap_the_state_names_both_launchers(
    monkeypatch, tmp_path, machine
):
    monkeypatch.setattr(ll, "landlock_abi", lambda: 4 if machine == "Landlock" else 1)
    monkeypatch.setattr(ll, "filesystem_type", lambda path: None)
    prefix = tmp_path / "prefix"
    prefix.mkdir()
    if machine == "the official image":
        (prefix / uv_tool.DOCKER_MARKER).write_text("")
    monkeypatch.setattr(sys, "prefix", str(prefix))
    first = Reason(Code.BWRAP_MISSING, "bubblewrap is not installed.")
    monkeypatch.setattr(
        launcher_mod,
        "LAUNCHERS",
        {sys.platform: [lambda: _Unavailable(first), ll.Landlock]},
    )
    work = tmp_path / "ws"
    work.mkdir()

    state = sandbox.for_session(work, None, None, dangerous=False).state

    if machine == "Landlock":
        assert state.launcher == "landlock"
        assert state.skipped == (first,)
    elif machine == "the official image":
        # Decided once, before either launcher is tried.
        assert state.reason.code is Code.OFFICIAL_IMAGE
        assert state.reason.text.count("official Docker image") == 1
        assert state.skipped == ()
    else:
        assert state.reason.code is Code.LANDLOCK_UNAVAILABLE
        assert state.reason.text.startswith("Landlock cannot run either")
        assert state.skipped == (first,)


# --------------------------------------------------------------------------- #
# Fail closed
# --------------------------------------------------------------------------- #
@POSIX
@pytest.mark.parametrize(
    ("script", "reason"),
    [
        (
            'os.write(fd, b"cannot grant /x: Invalid argument"); os._exit(125)',
            "Landlock could not be applied (cannot grant /x: Invalid argument)",
        ),
        (
            'os.write(fd, b"ok\\n[Errno 2] No such file"); os._exit(125)',
            "Landlock applied, but the shell could not be started",
        ),
        ("os.kill(os.getpid(), 9)", "it was stopped (signal 9) before Landlock"),
        (
            "os._exit(3)",
            "the Landlock launcher ended before applying its rules (exit 3)",
        ),
        ("import time; time.sleep(43)", "Landlock did not start it within"),
    ],
    ids=["rules fail", "exec fails", "stopped", "dies", "never starts"],
)
def test_a_command_landlock_does_not_start_is_refused(
    monkeypatch, tmp_path, home, stand_in, script, reason
):
    from EvoScientist.middleware.background import _make_run_in_background

    monkeypatch.setattr(
        ll,
        "_script",
        lambda: f"import os, sys\nfd = int(sys.argv[2])\n{script}\n",
    )
    # Short only where the deadline is the case: on a busy machine Python's
    # own start can take longer than that.
    if "sleep" in script:
        monkeypatch.setattr(ll, "_REPORT_TIMEOUT", 0.5)
    use_launcher(monkeypatch, ll.Landlock())
    work = tmp_path / "ws"
    work.mkdir()
    command = "echo ran > ran.txt"

    result = make_backend(work).execute(command)
    out = _make_run_in_background(
        work_dir=work, skills_dir=None, dangerous=False
    ).invoke({"command": command})

    assert result.exit_code == 1
    assert result.output.startswith(f"The command did not run: {reason}")
    assert out.startswith(f"The command did not run: {reason}")
    assert bg.list_records(include_all=True) == []
    assert not (work / "ran.txt").exists()
    assert gone(lambda: children_running("time.sleep(43)"))


@POSIX
def test_a_report_already_in_the_pipe_at_the_deadline_is_read():
    from EvoScientist.sandbox import _linux

    read, write = os.pipe()
    # The launcher reported and exec'd (end of file) as the deadline passed.
    os.write(write, b"ok\n")
    os.close(write)
    try:
        assert _linux.read_report(read, 0, "Landlock", line=False) == b"ok\n"
    finally:
        os.close(read)


# --------------------------------------------------------------------------- #
# Under real Landlock
# --------------------------------------------------------------------------- #
def _kernel_abi() -> int:
    try:
        return ll.landlock_abi()
    except (OSError, AttributeError):
        return 0


@pytest.fixture
def work(monkeypatch, tmp_path, home):
    """The sandbox on with the Landlock launcher, or a skip (a failure in the
    CI job) where the kernel offers no Landlock ABI 2."""
    if sys.platform != "linux" or _kernel_abi() < 2:
        if os.environ.get("EVO_TEST_LANDLOCK") == "required":
            pytest.fail("Landlock ABI 2 or later is not offered here")
        pytest.skip("needs Landlock ABI 2 or later")
    use_launcher(monkeypatch, ll.Landlock())
    path = tmp_path / "ws"
    path.mkdir()
    return path


def _run(work: Path, body: str, **kwargs):
    # As a script the agent wrote and runs.
    (work / "probe.sh").write_text(body)
    backend = make_backend(work, **kwargs)
    # A row that only expects success passes with the sandbox off too.
    assert backend._sandbox.state.on, backend._sandbox.state.reason
    return backend.execute("sh probe.sh")


_SHM = (
    "from multiprocessing import shared_memory as s; "
    "m = s.SharedMemory(create=True, size=8); m.close(); m.unlink()"
)
_RENAME = "import os; os.rename('a/f', 'b/f')"
# The path comes as an argument: a quote in it would break Python source.
_TRUNCATE = "import os, sys; os.truncate(sys.argv[1], 0)"
_PTY = "import os, pty; m, s = pty.openpty(); os.write(s, b'x'); os.open(os.ttyname(s), os.O_RDWR)"


@pytest.mark.parametrize(
    ("setup", "body", "writes"),
    [
        (None, "touch inside.txt", True),
        (None, 'touch "$TMPDIR/t" && mv "$TMPDIR/t" moved.txt', True),
        # Needs REFER, which mv hides: it copies when a rename is refused.
        (None, f'mkdir a b && touch a/f && "{sys.executable}" -c "{_RENAME}"', True),
        (None, "ls /tmp > /dev/null", True),
        (None, "echo probe > /proc/$$/task/$$/comm", True),
        (None, f'"{sys.executable}" -c "{_SHM}"', True),
        (None, f'"{sys.executable}" -c "{_PTY}"', True),
        (None, "script -qec 'echo x' /dev/null", True),
        ("venv", 'touch "$AGENT_ENV_DIR/installed"', True),
        ("conda", 'touch "$AGENT_ENV_DIR/installed"', True),
        ("added", 'touch "$HOME/data/new/x"', True),
        ("ssh", 'echo x >> "$HOME/.ssh/known_hosts"', True),
        (None, 'touch "$RESEARCH_ENV/x"', True),
        # Landlock cannot keep skills/ read-only; the state names it.
        (None, "mkdir -p skills && echo x > skills/probe.txt", True),
        (None, 'touch "$HOME/outside.txt"', False),
        ("ssh", 'touch "$HOME/.ssh/config"', False),
        (None, 'touch "$DATA_DIR/x"', False),
        (None, "touch /tmp/evo-sandbox-probe-$$", False),
        (None, 'mv inside "$HOME/moved"', False),
    ],
)
def test_writes_land_only_in_the_scope(
    monkeypatch, tmp_path, home, work, setup, body, writes
):
    from EvoScientist import paths
    from EvoScientist.setup.research_env import env_dir

    if shutil.which("script") is None and body.startswith("script"):
        pytest.skip("needs script(1)")
    env = tmp_path / "env"
    if setup in ("venv", "conda"):
        (env / "bin").mkdir(parents=True)
        # The session asks the interpreter for its sys.prefix.
        (env / "bin" / "python").write_text(f'#!/bin/sh\necho "{env}"\n')
        (env / "bin" / "python").chmod(0o755)
        if setup == "venv":
            (env / "pyvenv.cfg").write_text("")
        else:
            (env / "conda-meta").mkdir()
        monkeypatch.setattr(
            "EvoScientist.setup.research_env.agent_python",
            lambda: str(env / "bin" / "python"),
        )
    if setup == "ssh":
        (home / ".ssh").mkdir()
        (home / ".ssh" / "known_hosts").write_text("")
    if setup == "added":
        from EvoScientist.config.settings import get_config_path

        config = get_config_path()
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text('sandbox_writable_paths: "~/data/new"\n', encoding="utf-8")
    (work / "inside").mkdir()
    monkeypatch.setenv("AGENT_ENV_DIR", str(env))
    monkeypatch.setenv("RESEARCH_ENV", str(env_dir()))
    monkeypatch.setenv("DATA_DIR", str(paths.DATA_DIR))

    try:
        result = _run(work, body, skills_dir=work / "skills")
    finally:
        if setup == "added":
            config.unlink()

    if writes:
        assert result.exit_code == 0, result.output
    else:
        assert result.exit_code != 0
        assert "Permission denied" in result.output


@pytest.mark.parametrize(
    ("command", "outcome"),
    [
        ("cat /etc/hosts > /dev/null", "runs"),
        ("ls .. > /dev/null", "runs"),
        ("rm -rf {outside}", "Permission denied"),
        ("touch /tmp/evo-sandbox-probe-$$", "Permission denied"),
        # Landlock cannot restrict them, so their text is refused.
        ("touch run.sh && chmod +x run.sh", "Command blocked"),
    ],
)
def test_a_sandboxed_run_passes_commands_as_written(tmp_path, work, command, outcome):
    outside = tmp_path / "outside"
    outside.mkdir()

    result = make_backend(work).execute(command.format(outside=outside))

    if outcome == "runs":
        assert result.exit_code == 0, result.output
    else:
        assert outcome in result.output
    assert outside.exists()
    assert not (work / "tmp").exists()


def test_a_workspace_moved_away_under_an_extra_path_is_left_out(tmp_path, work):
    outside = tmp_path / "outside"
    outside.mkdir()
    box = sandbox.for_session(work, None, None, dangerous=False)
    assert box.state.on, box.state.reason
    w, o = shlex.quote(str(work)), shlex.quote(str(outside))

    # Approved for the folder above the workspace, so it may move the workspace
    # (under bubblewrap the workspace is a mount, which cannot be moved).
    moved = run_wrapped(
        box, f"mv {w} {w}-moved && ln -s {o} {w} && echo MOVED", [str(tmp_path)]
    )
    out = run_wrapped(box, f"touch {w}/through; touch {o}/direct; echo RAN")

    assert "MOVED" in moved, moved
    assert "RAN" in out, out
    assert list(outside.iterdir()) == []


def test_a_writable_folder_replaced_by_a_link_does_not_move_the_scope(
    monkeypatch, tmp_path, work
):
    # The other cases of the bubblewrap test need no own Landlock row: here a
    # folder inside another added one has a rule of its own, opened by path.
    target = linked_entry(monkeypatch, tmp_path, work, "nested added")
    outside = tmp_path / "outside"
    outside.mkdir()
    backend = make_backend(work)
    assert backend._sandbox.state.on, backend._sandbox.state.reason
    t, o = shlex.quote(str(target)), shlex.quote(str(outside))

    swapped = backend.execute(f"rm -rf {t} && ln -s {o} {t}")
    result = backend.execute(f"touch {o}/direct; touch {t}/through; echo RAN")

    assert swapped.exit_code == 0, swapped.output
    assert "RAN" in result.output, result.output
    assert result.output.count("Permission denied") == 2, result.output
    assert list(outside.iterdir()) == []


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("layout", ["worktree", "submodule", "subfolder"])
def test_git_commits_in_its_common_folder(tmp_path, work, layout):
    def git(cwd, *args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
             "-c", "protocol.file.allow=always", *args],
            cwd=cwd, check=True, capture_output=True,
        )  # fmt: skip

    main = tmp_path / "main"
    main.mkdir()
    git(main, "init", "-q")
    git(main, "commit", "-q", "--allow-empty", "-m", "init")
    if layout == "worktree":
        git(main, "worktree", "add", "-q", str(tmp_path / "wt"))
        repo = tmp_path / "wt"
    elif layout == "submodule":
        lib = tmp_path / "lib"
        lib.mkdir()
        git(lib, "init", "-q")
        git(lib, "commit", "-q", "--allow-empty", "-m", "lib")
        git(main, "submodule", "add", "-q", str(lib), "lib")
        repo = main / "lib"
    else:
        repo = main / "sub"
        repo.mkdir()

    result = _run(
        repo,
        "git -c user.name=t -c user.email=t@example.com commit -q --allow-empty -m x",
    )

    assert result.exit_code == 0, result.output


def test_ways_around_the_rules_are_refused(tmp_path, work):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("keep")
    (work / "link").symlink_to(outside / "secret.txt")
    probes = {
        "hard link in": f"ln {shlex.quote(f'{outside}/secret.txt')} hard.txt",
        "rename the workspace": f"mv {shlex.quote(str(work))} "
        f"{shlex.quote(f'{work}-moved')}",
        "write through a link": "echo x > link",
    }
    if _kernel_abi() >= 3:
        target = shlex.quote(f"{outside}/secret.txt")
        probes["truncate outside by path"] = (
            f'"{sys.executable}" -c "{_TRUNCATE}" {target}'
        )

    result = _run(
        work,
        "\n".join(
            f'{cmd} 2>/dev/null && echo "GOT: {name}"' for name, cmd in probes.items()
        )
        + "\necho RAN",
    )

    # The shell ran: a refused launch would pass the checks below too.
    assert "RAN" in result.output, result.output
    assert "GOT" not in result.output
    assert (outside / "secret.txt").read_text() == "keep"
    assert work.is_dir()


def test_on_abi_2_only_truncation_by_path_gets_through(monkeypatch, tmp_path, work):
    outside = tmp_path / "outside.txt"
    outside.write_text("keep")
    real = ll.Landlock.probe

    def abi_2(self):
        refused = real(self)
        self.abi = 2  # the rights an ABI 2 kernel handles, on this kernel
        return refused

    monkeypatch.setattr(ll.Landlock, "probe", abi_2)

    # truncate(2) by path, without opening the file: what ABI 3 adds.
    target = shlex.quote(str(outside))
    result = _run(
        work,
        f'"{sys.executable}" -c "{_TRUNCATE}" {target} && echo TRUNCATED\n'
        f"echo x >> {shlex.quote(str(outside))} 2>/dev/null && echo APPENDED\n",
    )

    assert "TRUNCATED" in result.output
    assert "APPENDED" not in result.output
    assert outside.read_text() == ""


def test_writes_through_another_processs_proc_are_refused(tmp_path, work):
    outside = tmp_path / "outside"
    outside.mkdir()
    with open(outside / "held.txt", "w") as held:
        other = subprocess.Popen(["sleep", "46"], cwd=outside, stdout=held)
    try:
        targets = (f"root{outside}/via-root", "cwd/via-cwd", "fd/1")
        result = _run(
            work,
            "\n".join(
                f"echo x 2>/dev/null > {shlex.quote(f'/proc/{other.pid}/{t}')}"
                f" && echo WROTE {shlex.quote(t)}"
                for t in targets
            )
            + "\necho RAN",
        )
    finally:
        other.kill()
        other.wait()

    assert "RAN" in result.output, result.output
    assert "WROTE" not in result.output
    assert sorted(p.name for p in outside.iterdir()) == ["held.txt"]
    assert (outside / "held.txt").read_text() == ""


def test_commands_see_and_stop_processes_outside(work):
    box = sandbox.for_session(work, None, None, dangerous=False)
    bg.launch(
        # Markers apart from the bubblewrap suite's: running_anywhere and
        # pgrep see every process, also another test worker's.
        "touch ../outside-bg.txt 2> touch.err; echo $$ > pid.txt; sleep 57",
        str(work),
        sandbox=box,
    )
    (job,) = bg._PROCESSES.values()
    # The launcher execs the shell in place: one pid.
    assert int(wait_for(work / "pid.txt")) == job.pid == job.popen.pid
    # The write outside was tried, and refused, before the job is stopped.
    assert "Permission denied" in (work / "touch.err").read_text()

    result = _run(work, f'ps -e > /dev/null && pgrep -f "sleep 57" && kill {job.pid}')

    assert result.exit_code == 0, result.output
    assert str(job.pid) in result.output.split()
    assert gone(lambda: job.popen.poll() is None)
    assert job.popen.returncode == -15
    assert not (work.parent / "outside-bg.txt").exists()


def test_stop_process_and_the_timeout_stop_the_command_and_its_children(work):
    box = sandbox.for_session(work, None, None, dangerous=False)
    job = bg.launch("sleep 58 & wait", str(work), sandbox=box)
    assert gone(lambda: not sleeping("sleep 58"))

    bg.stop(job)

    assert gone(lambda: running_anywhere("sleep 58"))
    assert bg.poll_status(job) == "interrupted"
    result = make_backend(work).execute(
        "sleep 59 & echo $! > child.txt; wait", timeout=1
    )
    assert result.exit_code == 124
    # The child had started, so its absence below means it was stopped.
    assert wait_for(work / "child.txt").isdigit()
    assert gone(lambda: running_anywhere("sleep 59"))


def test_commands_keep_the_default_signal_handling(work):
    _run(
        work,
        "(yes; echo $? > pipe.txt) | head -1\n"
        "(ulimit -c 0; ulimit -f 1; head -c 4096 /dev/zero > big.bin); "
        "echo $? > size.txt\n",
    )

    # Stopped by SIGPIPE and SIGXFSZ, as without the sandbox.
    assert (work / "pipe.txt").read_text().strip() == "141"
    assert (work / "size.txt").read_text().strip() == "153"


def test_privileges_and_the_state(work):
    sudo_outside = (
        shutil.which("sudo") is not None
        and subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0
    )

    result = _run(work, 'sudo -n true 2>/dev/null && echo "SUDO WORKS"\necho RAN\n')
    state = sandbox.for_session(work, None, None, dangerous=False).state

    assert "RAN" in result.output, result.output
    if sudo_outside:
        assert "SUDO WORKS" not in result.output
    elif os.environ.get("EVO_TEST_LANDLOCK") == "required":
        pytest.fail("sudo -n true fails outside the sandbox: nothing to compare")
    assert state.launcher == "landlock"
    assert any(f"{resolved(work / 'media')} is writable" in n.text for n in state.notes)
