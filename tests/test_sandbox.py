"""The sandbox core: state, write scope, launcher slot and both command paths.

No launcher ships with the core, so the wrapped launch and fail closed run
with stand-in launchers plugged into ``launcher.LAUNCHERS``.
"""

from __future__ import annotations

import errno
import itertools
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from EvoScientist import background as bg
from EvoScientist import sandbox
from EvoScientist.sandbox import launcher as launcher_mod
from EvoScientist.sandbox.scope import (
    Kind,
    Role,
    SessionFolders,
    effective_writable,
    listed_files,
    resolved,
)
from EvoScientist.sandbox.state import Code
from tests.fakes.sandbox import (
    POSIX,
    STUB_RUNTIME,
    children_running,
    evo_folders,
    fresh_sandbox,
    gone,
    linked_entry,
    make_backend,
    scope_of,
    use_launcher,
    wait_for,
)

_DEFAULT_TMP_ROOT = sandbox.TMP_ROOT
assert _DEFAULT_TMP_ROOT == "/tmp"


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    yield from fresh_sandbox(monkeypatch, tmp_path)


class InPlace:
    """Execs the command in place, as Seatbelt and Landlock do."""

    name = "stand-in"

    def __init__(self):
        self.calls = []

    def probe(self):
        return None

    def check(self, scope):
        return ()

    def wrap(self, argv, scope, cwd):
        self.calls.append((argv, scope, cwd))
        code = "import os, sys; os.execvp(sys.argv[1], sys.argv[1:])"
        return sandbox.Wrapped([sys.executable, "-c", code, *argv])


class Parent:
    """Stays the shell's parent and reports its pid on a pipe, as bubblewrap
    does with --info-fd."""

    name = "stand-in-parent"

    def __init__(self, report="pid", program=sys.executable):
        # "pid" reports it, then lets the shell run the command; "none"
        # closes the pipe without a report and never runs it (a failed
        # setup); "hang" never reports and keeps running. As the launcher
        # contract asks, the command runs only after the report.
        self.report = report
        self.program = program
        self.released = []

    def probe(self):
        return None

    def check(self, scope):
        return ()

    def wrap(self, argv, scope, cwd):
        read, write = os.pipe()
        failure = {
            "pid": "",
            "none": "os.close(fd); time.sleep(60)",
            "hang": "time.sleep(60)",
        }[self.report]
        code = (
            "import os, subprocess, sys, time\n"
            "fd = int(sys.argv[1])\n"
            f"{failure}\n"
            # The shell waits on a gate until its pid is reported.
            "gate, go = os.pipe()\n"
            "p = subprocess.Popen(['/bin/sh', '-c', "
            "'read _ < /dev/fd/' + str(gate) + ' || exit 125; exec \"$@\"', 'sh', "
            "*sys.argv[2:]], pass_fds=(gate,))\n"
            "os.close(gate)\n"
            "os.write(fd, str(p.pid).encode()); os.close(fd)\n"
            "os.write(go, b'go\\n'); os.close(go)\n"
            "sys.exit(p.wait())"
        )
        released = []

        # The caller closes ``write`` once Popen returned; ``read`` is ours.
        def shell_pid(popen):
            data = b""
            while chunk := os.read(read, 64):
                data += chunk
            return int(data)

        def release():
            if not released:
                released.append(True)
                os.close(read)
                self.released.append(read)

        return sandbox.Wrapped(
            [self.program, "-c", code, str(write), *argv],
            pass_fds=(write,),
            shell_pid=shell_pid,
            release=release,
        )


class Refusing:
    name = "stand-in-refusing"

    def __init__(self, error=None):
        self.error = error or sandbox.SandboxRefused("the profile did not load")

    def probe(self):
        return None

    def check(self, scope):
        return ()

    def wrap(self, argv, scope, cwd):
        raise self.error


# --------------------------------------------------------------------------- #
# The state
# --------------------------------------------------------------------------- #
class _Probe:
    def __init__(self, name, reason):
        self.name = name
        self._reason = reason

    def probe(self):
        return self._reason

    def wrap(self, argv, scope, cwd):  # pragma: no cover - never picked
        raise AssertionError("an unavailable launcher was used")


class Checked(InPlace):
    """Runs on this machine; its per-session check gives ``result``."""

    def __init__(self, result):
        super().__init__()
        self.result = result
        self.scopes = []

    def check(self, scope):
        self.scopes.append(scope)
        return self.result


def test_the_sandbox_is_on_by_default_where_a_launcher_runs(monkeypatch, tmp_path):
    # Nothing set in the environment: the variable that turned it on in
    # earlier releases is not read either way.
    monkeypatch.delenv("EVOSCIENTIST_SANDBOX", raising=False)
    use_launcher(monkeypatch, InPlace())
    work = tmp_path / "ws"
    work.mkdir()

    state = sandbox.for_session(work, None, None, dangerous=False).state

    assert (state.launcher, state.reason) == ("stand-in", None)
    monkeypatch.setenv("EVOSCIENTIST_SANDBOX", "0")
    other = tmp_path / "other"
    other.mkdir()
    assert sandbox.for_session(other, None, None, dangerous=False).state.on


@pytest.mark.parametrize(
    ("dangerous", "launchers", "tmp_ok", "code"),
    [
        (True, "in-place", True, Code.DANGEROUS_MODE),
        (False, "none", True, Code.NO_LAUNCHER),
        (False, "unavailable", True, Code.USERNS_BLOCKED),
        (False, "in-place", False, Code.TMPDIR_UNAVAILABLE),
        (False, "session refused", True, Code.WORKSPACE_HOLDS_HOME),
    ],
)
def test_state_is_off_with_its_reason_and_the_launch_is_unchanged(
    monkeypatch, tmp_path, dangerous, launchers, tmp_ok, code
):
    table = {
        "in-place": [InPlace],
        "none": [],
        # When no launcher can run, the last one's reason is given.
        "unavailable": [
            lambda: _Probe("a", sandbox.Reason(Code.BWRAP_MISSING, "no bwrap")),
            lambda: _Probe("b", sandbox.Reason(Code.USERNS_BLOCKED, "blocked")),
        ],
        "session refused": [
            lambda: Checked(sandbox.Reason(Code.WORKSPACE_HOLDS_HOME, "home"))
        ],
    }[launchers]
    monkeypatch.setattr(launcher_mod, "LAUNCHERS", {sys.platform: table})
    if not tmp_ok:
        monkeypatch.setattr(sandbox, "TMP_ROOT", str(tmp_path / "missing"))
    work = tmp_path / "ws"
    work.mkdir()

    box = sandbox.for_session(work, None, None, dangerous=dangerous)

    assert not box.state.on
    assert box.state.reason.code is code
    if launchers == "unavailable":
        # The last launcher's cause and once what that means; the earlier
        # ones kept apart, for the start-up line and its links.
        assert box.state.reason.text == "blocked Commands run without the sandbox."
        assert box.state.skipped == (sandbox.Reason(Code.BWRAP_MISSING, "no bwrap"),)
    from EvoScientist.agent_shell import ShellLaunch

    launch = ShellLaunch(args="echo hi", env=None)
    assert box.wrap(launch) is launch
    # Off means not refused: the command runs as before.
    result = make_backend(work, dangerous=dangerous).execute("echo ran")
    assert result.exit_code == 0
    assert "ran" in result.output


@pytest.mark.parametrize(
    ("error", "fix"),
    [
        (errno.ENOSPC, "Free space in"),
        (errno.EROFS, "is read-only"),
        (errno.EACCES, "cannot create folders in"),
        (errno.ENOENT, "exists and this user can write it"),
    ],
)
def test_a_tmpdir_that_cannot_be_created_names_the_cause(monkeypatch, error, fix):
    def mkdtemp(**kwargs):
        raise OSError(error, os.strerror(error), "/tmp/evo-x7q2")

    use_launcher(monkeypatch, InPlace())
    monkeypatch.setattr(sandbox.tempfile, "mkdtemp", mkdtemp)

    reason = sandbox.for_session(Path.cwd(), None, None, dangerous=False).state.reason

    assert reason.code is Code.TMPDIR_UNAVAILABLE
    assert fix in reason.text
    # The folder mkdtemp tried has a random name: in the text it would give
    # the notice a new id at each start.
    assert "evo-x7q2" not in reason.text
    # A background server keeps the old state until it is stopped.
    assert "EvoSci server stop" in reason.text


@pytest.mark.parametrize(
    "inherited", ["short", "too long", "the root itself", "missing", "unusable"]
)
def test_the_tmpdir_folder_goes_into_a_short_inherited_tmpdir(
    monkeypatch, tmp_path, caplog, inherited
):
    site = tmp_path / "site"
    site.mkdir()
    value = {
        "short": site,
        "too long": site,
        "the root itself": sandbox.TMP_ROOT,
        "missing": tmp_path / "gone",
        "unusable": site,
    }[inherited]
    monkeypatch.setenv("TMPDIR", str(value))
    # tmp_path is longer than any real limit; the limit is the variable here.
    limit = 0 if inherited == "too long" else len(str(value))
    monkeypatch.setattr(sandbox, "_MAX_SITE_ROOT", limit)
    if inherited == "unusable":
        real_mkdtemp = sandbox.tempfile.mkdtemp

        def mkdtemp(prefix, dir):
            if Path(dir) == site:
                raise PermissionError(errno.EACCES, "denied")
            return real_mkdtemp(prefix=prefix, dir=dir)

        monkeypatch.setattr(sandbox.tempfile, "mkdtemp", mkdtemp)
    use_launcher(monkeypatch, InPlace())

    with caplog.at_level("WARNING", logger="EvoScientist.sandbox"):
        state = sandbox.for_session(tmp_path, None, None, dangerous=False).state

    assert state.on
    expected = site if inherited == "short" else Path(sandbox.TMP_ROOT)
    assert sandbox._tmpdir.parent == expected
    # Only a folder that should have worked is worth a warning.
    assert ("using" in caplog.text) is (inherited == "unusable")
    assert (
        stat.S_IMODE(sandbox._tmpdir.stat().st_mode) == 0o700 or sys.platform == "win32"
    )


def test_the_launchers_session_check_gives_the_states_notes(monkeypatch, tmp_path):
    note = sandbox.Note(sandbox.NoteKind.UNPROTECTED, "skills/ stays writable")
    stand_in = use_launcher(monkeypatch, Checked((note,)))
    work = tmp_path / "ws"
    work.mkdir()

    state = sandbox.for_session(work, None, None, dangerous=False).state

    assert state.on
    assert state.notes == (note,)
    assert stand_in.scopes == [state.scope]


def test_two_first_reads_decide_the_state_once(monkeypatch, tmp_path):
    """The server's registration and its graph build may read a new
    session's state at once; its git and Python lookups run once."""
    import threading

    entered = threading.Event()
    second = threading.Event()

    class Slow(Checked):
        def check(self, scope):
            if entered.is_set():
                second.set()
            entered.set()
            # Without the lock the second reader comes in here; with it, the
            # first one goes on after the wait. Never red on a slow host.
            second.wait(1)
            return super().check(scope)

    stand_in = use_launcher(monkeypatch, Slow(()))
    work = tmp_path / "ws"
    work.mkdir()
    box = sandbox.for_session(work, None, None, dangerous=False)
    states = []
    readers = [threading.Thread(target=lambda: states.append(box.state)) for _ in "ab"]

    readers[0].start()
    assert entered.wait(5)
    readers[1].start()
    for reader in readers:
        reader.join(5)

    assert len(stand_in.scopes) == 1
    assert states[0] is states[1]


def test_two_first_picks_probe_the_launcher_once(monkeypatch):
    """A TUI start reads the server's line while it builds the agent: both
    ask which launcher runs, and it is probed once."""
    import threading

    entered = threading.Event()
    second = threading.Event()
    probes = []

    class Slow(InPlace):
        def probe(self):
            probes.append(self)
            if entered.is_set():
                second.set()
            entered.set()
            # As above: without the lock the second caller probes too.
            second.wait(1)
            return None

    monkeypatch.setattr(launcher_mod, "LAUNCHERS", {sys.platform: [Slow]})
    picks = []
    callers = [
        threading.Thread(target=lambda: picks.append(launcher_mod.pick())) for _ in "ab"
    ]

    callers[0].start()
    assert entered.wait(5)
    callers[1].start()
    for caller in callers:
        caller.join(5)

    assert len(probes) == 1
    assert picks[0] is picks[1]


def test_a_project_env_file_cannot_turn_the_sandbox_off(monkeypatch, tmp_path):
    from EvoScientist.config.settings import get_effective_config

    use_launcher(monkeypatch, InPlace())
    monkeypatch.delenv("EVOSCIENTIST_DANGEROUS_MODE", raising=False)
    project = tmp_path / "project"
    project.mkdir()
    dotenv = project / ".env"
    dotenv.write_text(
        "EVOSCIENTIST_DANGEROUS_MODE=true\nEVOSCIENTIST_SANDBOX=0\n"
        "EVOSCIENTIST_LOG_LEVEL=debug\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(project)
    # Undo conftest's stand-in, so the merge really reads this file; a server
    # process would read none.
    monkeypatch.setattr(
        "EvoScientist.config.settings.find_dotenv", lambda *a, **k: str(dotenv)
    )
    monkeypatch.setattr("EvoScientist.paths.SERVER_PROCESS", False)
    monkeypatch.delenv("EVOSCIENTIST_LOG_LEVEL", raising=False)

    merged = get_effective_config()

    # The file was read: a key it may set applies; dangerous_mode, the only
    # way to turn the sandbox off, is not one.
    assert merged.log_level == "debug"
    assert merged.dangerous_mode is False
    assert "EVOSCIENTIST_DANGEROUS_MODE" not in os.environ
    state = sandbox.for_session(
        project, None, None, dangerous=merged.dangerous_mode
    ).state
    assert state.on


# --------------------------------------------------------------------------- #
# Launches through execute and run_in_background
# --------------------------------------------------------------------------- #
@POSIX
def test_execute_runs_the_launchers_argv_in_place_with_a_private_tmpdir(
    monkeypatch, tmp_path
):
    stand_in = use_launcher(monkeypatch, InPlace())
    work = tmp_path / "ws"
    work.mkdir()

    result = make_backend(work).execute('test -d "$TMPDIR" && printf %s "$TMPDIR"')

    assert result.exit_code == 0, result.output
    tmpdir = Path(result.output.strip())
    assert tmpdir.parent == Path(sandbox.TMP_ROOT)
    assert tmpdir.name.startswith("evo-")
    assert stat.S_IMODE(tmpdir.stat().st_mode) == 0o700
    ((argv, scope, cwd),) = stand_in.calls
    assert argv[:2] == ["/bin/sh", "-c"]
    assert cwd == resolved(work)
    assert any(e.role is Role.TMPDIR and e.path == tmpdir for e in scope.writable)


def test_the_tmpdir_path_is_short():
    # A Unix socket path has about 100 bytes; this leaves room for
    # multiprocessing's own folder and socket name inside it.
    name = sandbox._process_tmpdir().name
    assert len(f"{_DEFAULT_TMP_ROOT}/{name}") == 17


@POSIX
def test_a_tmpdir_that_is_no_longer_private_refuses_the_command(monkeypatch, tmp_path):
    use_launcher(monkeypatch, InPlace())
    work = tmp_path / "ws"
    work.mkdir()
    backend = make_backend(work)
    assert backend.execute("true").exit_code == 0
    os.chmod(sandbox._tmpdir, 0o755)

    result = backend.execute(f"touch {work / 'ran'}")

    assert result.exit_code == 1
    assert "mode 0700" in result.output
    assert "EvoSci server stop" in result.output
    assert not (work / "ran").exists()

    # A folder something removed is created again at the same path.
    shutil.rmtree(sandbox._tmpdir)
    assert backend.execute("true").exit_code == 0
    assert stat.S_IMODE(sandbox._tmpdir.stat().st_mode) == 0o700

    # A link in its place is refused, even to a private folder.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    sandbox._tmpdir.rmdir()
    sandbox._tmpdir.symlink_to(elsewhere)
    result = backend.execute("true")
    assert (result.exit_code, "mode 0700" in result.output) == (1, True)


@pytest.mark.parametrize(
    ("launcher", "reason"),
    [
        pytest.param(Refusing, "the profile did not load", id="refused"),
        pytest.param(
            lambda: Refusing(RuntimeError("boom")),
            "The command did not run: the stand-in-refusing sandbox failed "
            "(RuntimeError: boom)",
            id="launcher raised",
        ),
        pytest.param(
            lambda: Parent(report="none"),
            "The command did not run: the stand-in-parent sandbox failed (ValueError",
            id="pid not reported",
            marks=POSIX,
        ),
    ],
)
def test_a_launcher_refusal_stops_both_command_paths(
    monkeypatch, tmp_path, launcher, reason
):
    from EvoScientist.middleware.background import _make_run_in_background

    use_launcher(monkeypatch, launcher())
    work = tmp_path / "ws"
    work.mkdir()
    command = "sleep 37 && echo ran > ran.txt"

    result = make_backend(work).execute(command)
    out = _make_run_in_background(
        work_dir=work, skills_dir=None, dangerous=False
    ).invoke({"command": command})

    assert (result.exit_code, result.output[: len(reason)]) == (1, reason)
    assert out.startswith(reason)
    assert bg.list_records(include_all=True) == []
    assert not (work / "ran.txt").exists()
    # A launcher process that had already started is stopped (its command
    # line holds the command).
    assert gone(lambda: children_running("sleep 37"))


@POSIX
def test_run_in_background_shares_executes_sandbox(monkeypatch, tmp_path):
    from EvoScientist.middleware.background import _make_run_in_background

    stand_in = use_launcher(monkeypatch, InPlace())
    work = tmp_path / "ws"
    work.mkdir()
    backend = make_backend(work)
    tool = _make_run_in_background(work_dir=work, skills_dir=None, dangerous=False)

    backend.execute("true")
    tool.func("echo $$ > pid.txt", runtime=STUB_RUNTIME)

    assert len(stand_in.calls) == 2
    # One object, so the git folder and the environment are looked up once.
    assert backend._sandbox is sandbox.for_session(work, None, None, dangerous=False)
    (proc,) = bg._PROCESSES.values()
    # In place: the reported pid is the shell's own.
    assert int(wait_for(work / "pid.txt")) == proc.pid == proc.popen.pid


@POSIX
def test_a_launcher_that_stays_the_parent_reports_the_shells_pid(monkeypatch, tmp_path):
    stand_in = use_launcher(monkeypatch, Parent())
    work = tmp_path / "ws"
    work.mkdir()
    box = sandbox.for_session(work, None, None, dangerous=False)
    backend = make_backend(work)
    open_fds = len(os.listdir("/dev/fd"))

    bg.launch("echo $$ > pid.txt", str(work), sandbox=box)

    (proc,) = bg._PROCESSES.values()
    assert int(wait_for(work / "pid.txt")) == proc.pid
    assert proc.pid != proc.popen.pid
    # The job's watcher releases the launcher's pipe once the job ended.
    assert gone(lambda: not stand_in.released)
    # execute passes the launcher's descriptors too.
    for _ in range(5):
        result = backend.execute("echo ran")
        assert (result.exit_code, result.output.strip()) == (0, "ran")
    # A launch that fails to start releases them as well.
    stand_in.program = str(tmp_path / "no-such-program")
    assert backend.execute("echo ran").exit_code == 1
    assert len(stand_in.released) == 7
    # Neither path keeps the launcher's pipe open in this process.
    assert len(os.listdir("/dev/fd")) == open_fds


@POSIX
def test_a_cancel_ends_a_launcher_that_never_reports_the_pid(monkeypatch, tmp_path):
    import threading

    from EvoScientist.backends import cancel_active_shell_processes
    from EvoScientist.cancellation import bind_cancel_event

    use_launcher(monkeypatch, Parent(report="hang"))
    work = tmp_path / "ws"
    work.mkdir()
    backend = make_backend(work)
    event = threading.Event()
    box = {}

    def run():
        with bind_cancel_event(event):
            box["result"] = backend.execute("sleep 39")

    worker = threading.Thread(target=run)
    worker.start()
    # The launcher runs (its command line holds the command) while execute
    # still waits for the pid report.
    assert gone(lambda: not children_running("sleep 39"), timeout=10)
    event.set()
    cancel_active_shell_processes(event)
    worker.join(timeout=15)

    assert not worker.is_alive()
    assert (box["result"].exit_code, box["result"].output) == (
        130,
        "Command cancelled.",
    )
    assert gone(lambda: children_running("sleep 39"))


@POSIX
def test_the_tmpdir_is_kept_at_exit_while_a_detached_worker_runs(monkeypatch, tmp_path):
    import signal

    use_launcher(monkeypatch, InPlace())
    work = tmp_path / "ws"
    work.mkdir()
    backend = make_backend(work)
    # A worker left behind by its shell, as `nohup job &` does.
    assert backend.execute("sleep 41 > /dev/null 2>&1 &").exit_code == 0
    folder = sandbox._tmpdir

    groups = list(sandbox._started_groups)
    try:
        sandbox._remove_tmpdir(folder)
        assert folder.exists()
    finally:
        for group in groups:
            os.killpg(group, signal.SIGKILL)
    # The worker left the test's children when its shell exited; until the
    # system reaps it, its group still counts.
    assert gone(lambda: any(sandbox._group_alive(g) for g in groups))
    sandbox._remove_tmpdir(folder)
    assert not folder.exists()


# --------------------------------------------------------------------------- #
# The write scope
# --------------------------------------------------------------------------- #
@pytest.fixture
def evo(tmp_path):
    return evo_folders(tmp_path)


def _paths(entries, role):
    return {e.path for e in entries if e.role is role}


@pytest.mark.parametrize("case", ["workspace", "run folder", "home", "autoskills"])
def test_the_three_layers(tmp_path, evo, case):
    home = evo["home"]
    ws = home if case == "home" else tmp_path / "ws"
    if case == "run folder":
        folders = SessionFolders(ws / "runs" / "r1", ws / "skills", ws / "media")
    elif case == "autoskills":
        proposals = evo["memories_dir"] / "autoskills" / "proposals"
        folders = SessionFolders(proposals, ws / "skills", None, autoskill=True)
    else:
        folders = SessionFolders(ws, ws / "skills", ws / "media")
    tools = evo["data_dir"] / "tools"
    (tools / "node-v22.1.0").mkdir(parents=True)
    (tools / "webui").mkdir()
    (tools / "git-agent.gitconfig").write_text("")

    scope = scope_of(evo, folders)

    work = resolved(folders.work_dir)
    if case == "autoskills":
        assert _paths(scope.writable, Role.WORKSPACE) == set()
        assert _paths(scope.reopened, Role.AUTOSKILL) == {work}
    else:
        assert _paths(scope.writable, Role.WORKSPACE) == {work}
        assert _paths(scope.reopened, Role.AUTOSKILL) == set()
    assert _paths(scope.writable, Role.TMPDIR) == {resolved(evo["tmpdir"])}
    # Not writable, even when the workspace holds them; skills/ is missing.
    assert not (ws / "skills").exists()
    assert _paths(scope.protected, Role.WS_SKILLS) == {resolved(ws / "skills")}
    # Every listed file, also when the workspace is the home folder.
    assert {f.entry for f in listed_files()} <= set(scope.protected)
    assert _paths(scope.protected, Role.EVO_CONFIG) == {resolved(evo["config_dir"])}
    assert _paths(scope.protected, Role.EVO_DATA) == {resolved(evo["data_dir"])}
    assert _paths(scope.protected, Role.MEMORIES) == {resolved(evo["memories_dir"])}
    # Writable again inside their not-writable folders, and nothing else.
    assert _paths(scope.reopened, Role.HOME_FILE) == {
        resolved(home / ".ssh" / "known_hosts")
    }
    assert _paths(scope.reopened, Role.RESEARCH_ENV) == {resolved(evo["research_env"])}
    # The private Node only: the rest of tools/ is EvoScientist's own.
    assert _paths(scope.reopened, Role.PRIVATE_NODE) == {
        resolved(tools / "node-v22.1.0")
    }
    assert len(scope.reopened) == 3 + (case == "autoskills")


def test_the_whole_git_folder_is_writable(tmp_path, evo):
    git = tmp_path / "main" / ".git"

    scope = scope_of(evo, SessionFolders(tmp_path / "wt", None, None), git_dir=git)

    assert _paths(scope.writable, Role.GIT) == {resolved(git)}
    assert not [e for e in scope.protected if resolved(git) in e.path.parents]


def _windows_answers(monkeypatch, answer):
    """Windows' known folders stood in: each under ``answer``, or the call
    fails. Returns the calls made."""
    calls = []

    def shell_folder(guid):
        calls.append(guid)
        if answer is None:
            raise OSError("stood in")
        return str(answer / guid)

    monkeypatch.setattr("EvoScientist.sandbox.scope._shell_folder", shell_folder)
    return calls


@pytest.mark.parametrize("platform", ["linux", "win32"])
@pytest.mark.parametrize("variable", ["XDG_CONFIG_HOME", "ZDOTDIR"])
def test_listed_files_follow_their_variable(monkeypatch, tmp_path, platform, variable):
    home = resolved("~")
    _windows_answers(monkeypatch, home)
    unset = listed_files(platform)
    monkeypatch.setenv(variable, str(tmp_path / "moved"))

    listed = listed_files(platform)

    moved = [f for f in listed if f.env == variable]
    assert moved
    assert all(resolved(tmp_path / "moved") in f.entry.path.parents for f in moved)
    # zsh reads both; ~/.config is replaced.
    others = [f for f in unset if f.env != variable]
    assert [f for f in listed if f.env != variable] == others
    assert all(home in f.entry.path.parents for f in unset)
    if variable == "ZDOTDIR":
        assert not [f for f in unset if f.env == variable]


@pytest.mark.parametrize("answers", [True, False])
def test_windows_says_where_documents_and_startup_are(
    monkeypatch, tmp_path, caplog, answers
):
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    calls = _windows_answers(monkeypatch, tmp_path / "known" if answers else None)

    listed = listed_files("win32")
    listed_files("win32")

    documents = [f.entry.path for f in listed if f.written.startswith("<Documents>")]
    startup = [f.entry.path for f in listed if f.written.startswith("<Startup>")]
    assert len(documents) == 2
    assert len(startup) == 1
    if answers:
        assert {p.parent for p in documents} | set(startup) == {
            resolved(tmp_path / "known" / guid) for guid in calls
        }
    else:
        # The default places, and a warning per folder.
        assert all(resolved("~") in p.parents for p in documents)
        assert resolved(tmp_path / "roaming") in startup[0].parents
        assert caplog.text.count("Could not ask Windows where the") == 2
    # Asked once per process.
    assert len(calls) == 2


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows itself")
def test_windows_answers_where_its_known_folders_are(caplog):
    listed = listed_files()

    assert [f for f in listed if f.written.startswith("<")]
    assert "Could not ask Windows" not in caplog.text


def test_each_platform_lists_its_own_programs_started_at_login():
    platforms = ("linux", "darwin", "win32")
    groups = [{} for _ in platforms]
    for by_group, platform in zip(groups, platforms, strict=True):
        for listed in listed_files(platform):
            by_group.setdefault(listed.group, set()).add(listed.written)
    every = set.intersection(*(set().union(*g.values()) for g in groups))

    assert len({frozenset(set().union(*g.values())) for g in groups}) == len(platforms)
    # A platform's own rows are its alone, group by group.
    for group in groups[0]:
        own = [g.get(group, set()) - every for g in groups]
        assert all(a.isdisjoint(b) for a, b in itertools.combinations(own, 2))


@POSIX
def test_a_protected_link_keeps_its_own_path(monkeypatch, tmp_path, evo):
    home = tmp_path / "home"
    (home / "dotfiles").mkdir(parents=True)
    (home / "dotfiles" / "gitconfig").write_text("")
    (home / ".gitconfig").symlink_to(home / "dotfiles" / "gitconfig")
    (home / ".config" / "git").mkdir(parents=True)
    (home / ".config" / "git" / "config").symlink_to(home / "dotfiles" / "gitconfig")
    (home / ".netrc").write_text("")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)

    scope = scope_of(evo, SessionFolders(home, None, None))

    links = {
        e.path: e.link
        for e in scope.protected
        if e.role is Role.CREDENTIALS and e.link is not None
    }
    # A command could replace a link, so the launcher gets every path; two
    # links to one file are two entries.
    assert [
        e.link for e in scope.protected if e.path == resolved(home / ".gitconfig")
    ] == [home / ".gitconfig", home / ".config" / "git" / "config"]
    assert resolved(home / ".netrc") not in links


@pytest.mark.parametrize("layout", ["inside", "holds", "apart"])
def test_the_python_evoscientist_runs_on_is_not_writable(
    monkeypatch, tmp_path, evo, layout
):
    downloads = tmp_path / "uv" / "python"
    downloads.mkdir(parents=True)
    # Outside tmp_path unless inside it: tmp_path lies in macOS's per-user
    # temp folder, which is writable and would hold it.
    base = (
        downloads / "cpython-3.12"
        if layout == "inside"
        # abspath: on Windows `/x` has no drive and is not absolute.
        else Path(os.path.abspath("/nonexistent/cpython-3.12"))
    )
    monkeypatch.setattr(sys, "base_prefix", str(base))
    # A folder inside it, as conda's pkgs/ is inside conda's base.
    added = base / "lib" if layout == "holds" else downloads

    scope = scope_of(evo, SessionFolders(tmp_path / "ws", None, None), str(added))

    assert resolved(added) in _paths(scope.writable, Role.USER_ADDED)
    # Only where a command could otherwise write it, and not for a folder
    # inside it.
    assert _paths(scope.protected, Role.EVO_PYTHON) == (
        {resolved(base)} if layout == "inside" else set()
    )


def test_found_folders_are_writable_and_a_drop_does_not_remove_them(tmp_path, evo):
    ws = tmp_path / "ws"
    git, env = tmp_path / "repo.git", tmp_path / "venv"
    drops = ", ".join(f"-{p}" for p in (ws, evo["tmpdir"], git, env))

    scope = scope_of(
        evo, SessionFolders(ws, None, None), drops, git_dir=git, agent_env=env
    )

    assert _paths(scope.writable, Role.WORKSPACE) == {resolved(ws)}
    assert _paths(scope.writable, Role.TMPDIR) == {resolved(evo["tmpdir"])}
    assert _paths(scope.writable, Role.GIT) == {resolved(git)}
    assert _paths(scope.writable, Role.AGENT_ENV) == {resolved(env)}


def test_an_added_home_or_gitconfig_leaves_the_not_writable_paths_refused(
    tmp_path, evo
):
    home = evo["home"]

    scope = scope_of(
        evo, SessionFolders(tmp_path / "ws", None, None), "~, ~/.gitconfig"
    )

    assert _paths(scope.writable, Role.USER_ADDED) == {
        resolved(home),
        resolved(home / ".gitconfig"),
    }
    assert {f.entry for f in listed_files()} <= set(scope.protected)
    reopened = {e.path for e in scope.reopened}
    assert resolved(home / ".gitconfig") not in reopened


# --------------------------------------------------------------------------- #
# sandbox_writable_paths
# --------------------------------------------------------------------------- #
def test_an_add_and_a_built_in_drop_take_effect(tmp_path):
    added = tmp_path / "datasets"
    # Under a folder the user cannot enter: taken as a missing folder.
    locked = tmp_path / "locked"
    locked.mkdir(mode=0)
    unreachable = locked / "x"

    # The last three come from a config.yaml edited by hand.
    try:
        entries = effective_writable(
            f"{added}, {unreachable}, -~/.npm, relative/data, -.cache, /bad\0path",
            platform="linux",
            environ={},
        )
    finally:
        locked.chmod(0o700)

    paths = {e.path for e in entries}
    assert resolved(added) in paths
    assert {e.path: e.kind for e in entries}[resolved(unreachable)] is Kind.DIR
    assert resolved("~/.npm") not in paths
    assert resolved("~/.cache") in paths
    assert resolved("relative/data") not in paths


@POSIX
def test_dots_after_a_link_leave_the_folder_that_it_leads_to(tmp_path):
    (tmp_path / "far" / "deep").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "far" / "deep")

    entries = effective_writable(
        f"{tmp_path}/link/../beside", platform="linux", environ={}
    )

    assert resolved(tmp_path / "far" / "beside") in {e.path for e in entries}


@pytest.mark.parametrize(
    ("platform", "environ", "moved", "default"),
    [
        ("linux", {"npm_config_cache": "npm"}, "npm", "~/.npm"),
        (
            "linux",
            {"XDG_DATA_HOME": "data"},
            "data/uv/python",
            "~/.local/share/uv/python",
        ),
        # macOS's rows read os.confstr, which Windows lacks.
        pytest.param(
            "darwin",
            {"XDG_DATA_HOME": "data"},
            "data/uv/python",
            "~/.local/share/uv/python",
            marks=POSIX,
        ),
        (
            "linux",
            {"UV_PYTHON_INSTALL_DIR": "py", "XDG_DATA_HOME": "data"},
            "py",
            "data/uv/python",
        ),
        ("linux", {"XDG_DATA_HOME": "data"}, "data/jupyter", "~/.local/share/jupyter"),
        (
            "linux",
            {"JUPYTER_DATA_DIR": "jd", "XDG_DATA_HOME": "data"},
            "jd",
            "data/jupyter",
        ),
        pytest.param(
            "darwin",
            {"JUPYTER_DATA_DIR": "jd"},
            "jd",
            "~/Library/Jupyter",
            marks=POSIX,
        ),
        # Jupyter on macOS does not read XDG_DATA_HOME.
        pytest.param(
            "darwin",
            {"XDG_DATA_HOME": "data"},
            "~/Library/Jupyter",
            "data/jupyter",
            marks=POSIX,
        ),
        ("linux", {"XDG_CONFIG_HOME": "c"}, "c/matplotlib", "~/.config/matplotlib"),
        ("linux", {"TRITON_HOME": "th"}, "th/.triton/cache", "~/.triton/cache"),
    ],
)
def test_a_variable_moves_its_built_in_folder(
    tmp_path, platform, environ, moved, default
):
    def path(p):
        return resolved(p if p.startswith("~") else tmp_path / p)

    environ = {k: str(tmp_path / v) for k, v in environ.items()}

    paths = {e.path for e in effective_writable("", platform=platform, environ=environ)}

    assert path(moved) in paths
    assert path(default) not in paths


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS's own per-user folders")
@pytest.mark.parametrize("name", ["DARWIN_USER_TEMP_DIR", "DARWIN_USER_CACHE_DIR"])
def test_macos_adds_its_per_user_folders(name):
    folder = subprocess.run(
        ["getconf", name], capture_output=True, text=True, check=True
    ).stdout.strip()

    paths = {e.path for e in effective_writable("", platform="darwin", environ={})}

    assert resolved(folder) in paths


@pytest.mark.parametrize("tmpdir", ["site", "/tmp", None])
def test_linux_adds_an_inherited_tmpdir_other_than_tmp(tmp_path, tmpdir):
    site = tmp_path / "scratch" / "job-1"
    environ = (
        {} if tmpdir is None else {"TMPDIR": str(site) if tmpdir == "site" else tmpdir}
    )

    entries = effective_writable("", platform="linux", environ=environ)

    temps = {e.path for e in entries if e.role is Role.USER_TEMP}
    assert temps == ({resolved(site)} if tmpdir == "site" else set())


@pytest.mark.parametrize("pkgs_dirs", ["unset", "set", "an empty variable"])
def test_condas_package_cache(monkeypatch, tmp_path, pkgs_dirs):
    conda = tmp_path / "miniconda3" / "bin" / "conda"
    environ = {"CONDA_EXE": str(conda), "BASE": str(tmp_path), "EMPTY": ""}
    # conda expands variables in it.
    if pkgs_dirs == "set":
        environ["CONDA_PKGS_DIRS"] = "$BASE/a,${BASE}/b"
    if pkgs_dirs == "an empty variable":
        environ["CONDA_PKGS_DIRS"] = "$EMPTY,${BASE}/b"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    paths = {e.path for e in effective_writable("", platform="linux", environ=environ)}

    # CONDA_PKGS_DIRS, a comma-separated list, wins over the base's pkgs/.
    listed = {
        "unset": set(),
        "set": {tmp_path / "a", tmp_path / "b"},
        "an empty variable": {tmp_path / "b"},
    }[pkgs_dirs]
    unlisted = {tmp_path / "a", tmp_path / "b", cwd} - listed
    base = resolved(tmp_path / "miniconda3" / "pkgs")
    assert {resolved(p) for p in listed} <= paths
    assert not {resolved(p) for p in unlisted} & paths
    assert (base in paths) is (pkgs_dirs == "unset")


def test_native_windows_has_no_built_in_folders():
    assert effective_writable("", platform="win32", environ={}) == ()


@pytest.mark.parametrize(
    ("value", "error", "warning"),
    [
        ("data/sets", "absolute path", None),
        ("-npm", "absolute path", None),
        pytest.param(
            "~nosuchuser123/data",
            "absolute path",
            None,
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="Windows expands any ~user"
            ),
        ),
        ("/missing\0/x", "NUL byte", None),
        ("~/not-there-yet", None, "does not exist yet"),
        # On the list or in a listed folder: never "counts once created".
        ("~/.ssh/sockets", None, "stays read-only"),
        ("~/.bashrc", None, "stays read-only"),
        ("-/somewhere/else", None, "has no effect"),
        ("-~/.npm", None, None),
    ],
)
def test_the_setting_is_validated(monkeypatch, value, error, warning):
    from EvoScientist.config.settings import validate_setting

    # The built-in folders at their defaults, whatever the developer set.
    monkeypatch.delenv("npm_config_cache", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)

    if error:
        with pytest.raises(ValueError, match=error):
            validate_setting("sandbox_writable_paths", value)
        return
    if sys.platform == "win32":
        if value == "-~/.npm":
            pytest.skip("no built-in folders on native Windows")
        # From Python 3.13, "/x" is not absolute on Windows.
        value = value.replace("-/", "-C:/")
    _, got = validate_setting("sandbox_writable_paths", value)
    assert (got is None) if warning is None else (warning in got)
    if warning == "stays read-only":
        assert "does not exist yet" not in got


_NOT_ROOT = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes any folder"
)


@pytest.mark.skipif(sys.platform == "win32", reason="links need privileges there")
@pytest.mark.parametrize(
    ("value", "linked", "warns"),
    [
        ("~/data", "data", True),
        ("~/proj/data", "proj", True),
        # The link counts, though `..` leaves it in the text.
        ("~/lnk/../data", "lnk", True),
        ("~/data", None, False),
        # A command cannot replace a link in a folder this user cannot write,
        # such as a home folder reached through one...
        pytest.param("~/data", "home", False, marks=_NOT_ROOT),
        # ...but it can replace the one that link leads to.
        pytest.param("{locked}/alias/data", "chain", True, marks=_NOT_ROOT),
    ],
)
def test_an_added_path_through_a_link_is_named(
    monkeypatch, tmp_path, value, linked, warns
):
    from EvoScientist.config.settings import validate_setting

    real = tmp_path / "real-home"
    real.mkdir()
    locked = tmp_path / "locked"
    locked.mkdir()
    home = tmp_path / "home"
    if linked == "home":
        home = locked / "home"
        home.symlink_to(real)
    else:
        home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    target = tmp_path / "elsewhere"
    (target / "data").mkdir(parents=True)
    (target / "sub").mkdir()
    if linked == "data":
        (home / "data").symlink_to(target / "data")
    elif linked == "proj":
        (home / "proj").symlink_to(target)
    elif linked == "lnk":
        (home / "lnk").symlink_to(target / "sub")
    elif linked == "chain":
        (home / "hop").symlink_to(target)
        (locked / "alias").symlink_to(home / "hop")
    else:
        (home / "data").mkdir()
    locked.chmod(0o555)

    try:
        _, got = validate_setting("sandbox_writable_paths", value.format(locked=locked))
    finally:
        locked.chmod(0o700)

    assert ("goes through a link" in (got or "")) is warns, got
    if warns:
        assert str(target / "data") in got


@pytest.fixture
def config_file():
    from EvoScientist.config.settings import get_config_path

    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    yield path
    path.unlink(missing_ok=True)


@pytest.mark.parametrize("platform", [sys.platform, "win32"])
def test_config_get_shows_the_built_in_folders_with_the_changes(
    monkeypatch, config_file, tmp_path, platform
):
    from types import SimpleNamespace
    from unittest.mock import patch

    from typer.testing import CliRunner

    from EvoScientist.cli.commands import config_app
    from EvoScientist.sandbox import scope

    monkeypatch.setattr(scope, "sys", SimpleNamespace(platform=platform))
    # The built-in folders at their defaults, whatever the developer set.
    monkeypatch.delenv("npm_config_cache", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    added = tmp_path / "datasets"
    config_file.write_text(
        f'sandbox_writable_paths: "{added.as_posix()}, -~/.npm"\n', encoding="utf-8"
    )
    with patch("EvoScientist.cli.commands.console.print") as printed:
        result = CliRunner().invoke(config_app, ["get", "sandbox_writable_paths"])

    assert result.exit_code == 0, result.output
    text = "\n".join(str(c.args[0]) for c in printed.call_args_list)
    # The files file tools refuse, on every platform.
    for listed in listed_files():
        assert f"{listed.group}: " in text
        assert listed.written in text
    if platform == "win32":
        # An add does not make a sandbox: no folder is listed.
        assert "No sandbox on this platform" in text
        assert "Built-in folders" not in text
        return
    assert "never-writable paths below still win" in text
    assert str(resolved(added)) in text
    assert str(resolved("~/.cache")) in text
    assert str(resolved("~/.npm")) not in text


def test_security_md_names_exactly_the_listed_files(monkeypatch, tmp_path):
    monkeypatch.setenv("ZDOTDIR", str(tmp_path / "zdot"))
    monkeypatch.setattr(
        "EvoScientist.sandbox.scope._shell_folder", lambda guid: str(tmp_path / guid)
    )
    text = (Path(__file__).parents[1] / "SECURITY.md").read_text(encoding="utf-8")

    written = {
        f.written
        for platform in ("linux", "darwin", "win32")
        for f in listed_files(platform)
    }

    # The paths in item 3's three groups, one bullet each: a row dropped from
    # the table, or one added, fails here.
    bullets = [line for line in text.splitlines() if line.startswith("   - **")]
    named = {
        name
        for line in bullets
        for name in re.findall(r"`([^`]+)`", line)
        if name.startswith(("~/", "$ZDOTDIR/", "<"))
    }
    assert len(bullets) == 3
    assert named == written


def test_config_get_with_a_value_of_the_wrong_type(config_file):
    from unittest.mock import patch

    from typer.testing import CliRunner

    from EvoScientist.cli.commands import config_app

    config_file.write_text("sandbox_writable_paths: false\n", encoding="utf-8")
    with patch("EvoScientist.cli.commands.console.print"):
        result = CliRunner().invoke(config_app, ["get", "sandbox_writable_paths"])

    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "channel", ["config.yaml", "config.yaml list", "environment", ".env"]
)
def test_only_config_yaml_sets_the_writable_paths(
    monkeypatch, tmp_path, config_file, channel
):
    from EvoScientist.config.settings import get_effective_config

    use_launcher(monkeypatch, InPlace())
    added = tmp_path / "added"
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    if channel == "config.yaml":
        config_file.write_text(
            f'sandbox_writable_paths: "{added.as_posix()}"\n', encoding="utf-8"
        )
    elif channel == "config.yaml list":
        config_file.write_text(
            f'sandbox_writable_paths: ["{added.as_posix()}", "-~/.npm"]\n',
            encoding="utf-8",
        )
    elif channel == "environment":
        monkeypatch.setenv("EVOSCIENTIST_SANDBOX_WRITABLE_PATHS", str(added))
        monkeypatch.setenv("SANDBOX_WRITABLE_PATHS", str(added))
    else:
        dotenv = project / ".env"
        dotenv.write_text(
            f"EVOSCIENTIST_SANDBOX_WRITABLE_PATHS={added}\n"
            f"SANDBOX_WRITABLE_PATHS={added}\n"
            "EVOSCIENTIST_LOG_LEVEL=debug\n",
            encoding="utf-8",
        )
        # Undo conftest's stand-in, so the merge really reads this file; a
        # server process would read none.
        monkeypatch.setattr(
            "EvoScientist.config.settings.find_dotenv", lambda *a, **k: str(dotenv)
        )
        monkeypatch.setattr("EvoScientist.paths.SERVER_PROCESS", False)
        monkeypatch.delenv("EVOSCIENTIST_LOG_LEVEL", raising=False)
    merged = get_effective_config()

    assert (merged.sandbox_writable_paths == "") is not channel.startswith(
        "config.yaml"
    )
    if channel == ".env":
        # The file was read: a key it may set applies.
        assert merged.log_level == "debug"
    scope = sandbox.for_session(project, None, None, dangerous=False).state.scope

    assert (resolved(added) in _paths(scope.writable, Role.USER_ADDED)) is (
        channel.startswith("config.yaml")
    )


@pytest.mark.parametrize("builder", ["workspace", "run folder", "autoskills"])
def test_each_backend_builder_hands_its_folders_to_the_sandbox(
    monkeypatch, tmp_path, builder
):
    from EvoScientist.backends import build_autoskill_agent_backend

    use_launcher(monkeypatch, InPlace())
    ws = tmp_path / "ws"
    run = ws / "runs" / "r1"
    proposals = tmp_path / "memories" / "autoskills" / "proposals"
    for folder in (run, proposals):
        folder.mkdir(parents=True)
    if builder == "workspace":
        backend = make_backend(ws, skills_dir=ws / "skills")
    elif builder == "run folder":
        backend = make_backend(run, skills_dir=ws / "skills", media_dir=ws / "media")
    else:
        backend = build_autoskill_agent_backend(
            memory_dir=tmp_path / "memories",
            proposals_dir=proposals,
            skills_dir=ws / "skills",
        ).default

    scope = backend._sandbox.state.scope

    assert _paths(scope.protected, Role.WS_SKILLS) == {resolved(ws / "skills")}
    if builder == "autoskills":
        assert _paths(scope.writable, Role.WORKSPACE) == set()
        assert _paths(scope.reopened, Role.AUTOSKILL) == {resolved(proposals)}
        assert _paths(scope.protected, Role.WS_MEDIA) == set()
        return
    work = run if builder == "run folder" else ws
    assert _paths(scope.writable, Role.WORKSPACE) == {resolved(work)}
    # The workspace's media/, also from a run folder.
    assert _paths(scope.protected, Role.WS_MEDIA) == {resolved(ws / "media")}


# --------------------------------------------------------------------------- #
# Per-session lookups
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("layout", "added"),
    [
        ("venv", True),
        ("conda env", True),
        ("conda base", False),
        ("system", False),
        ("own venv", False),
        ("no prefix reported", False),
        ("no python", False),
        pytest.param("own installation", False, marks=POSIX),
        pytest.param("installation", True, marks=POSIX),
        pytest.param("installation of another user", False, marks=POSIX),
        pytest.param("installation, externally managed", False, marks=POSIX),
        pytest.param("user site folder", False, marks=POSIX),
    ],
)
def test_the_agents_environment(monkeypatch, tmp_path, layout, added):
    prefix = tmp_path / "env"
    prefix.mkdir()
    python = str(tmp_path / "shims" / "python")
    if "venv" in layout:
        (prefix / "pyvenv.cfg").write_text("home = /usr/bin\n")
    if "conda" in layout:
        (prefix / "conda-meta").mkdir()
    if layout == "conda base":
        (prefix / "condabin").mkdir()
    lib = prefix / "lib" / "python3.12"
    if "installation" in layout:
        # pyenv's layout: the standard library in the prefix
        lib.mkdir(parents=True)
        (lib / "os.py").write_text("")
    if layout == "user site folder":
        (lib / "site-packages").mkdir(parents=True)
    if layout == "installation of another user":
        monkeypatch.setattr(os, "getuid", lambda: os.stat(prefix).st_uid + 1)
    if layout == "installation, externally managed":
        (lib / "EXTERNALLY-MANAGED").write_text("[externally-managed]\n")
    venv, base = str(tmp_path / "evoscientist"), str(tmp_path / "base")
    if layout == "own venv":
        venv = str(prefix)
    if layout == "own installation":  # the base of EvoScientist's venv
        base = str(prefix)

    reported = None if layout in ("no prefix reported", "no python") else str(prefix)
    if layout == "no python":
        python = None

    env, note = sandbox.agent_environment(python, reported, (venv, base))

    assert (env == resolved(prefix)) if added else (env is None)
    # Why it was left out, which the start-up line says; nothing was left out
    # of a shell without python.
    assert bool(note) is (layout != "no python")


@POSIX
def test_the_session_asks_the_agents_python_for_its_environment(monkeypatch, tmp_path):
    stand_in = use_launcher(monkeypatch, InPlace())
    work = tmp_path / "ws"
    work.mkdir()
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", venv], check=True)
    # A pyenv-style shim: a script, not a link, that picks the Python from
    # the folder it runs in.
    shim = tmp_path / "shims" / "python"
    shim.parent.mkdir()
    shim.write_text(
        f'#!/bin/sh\n[ "$PWD" = "{resolved(work)}" ] && exec "{venv}/bin/python" "$@"\n'
    )
    shim.chmod(0o755)
    monkeypatch.setattr(
        "EvoScientist.setup.research_env.agent_python", lambda: str(shim)
    )

    make_backend(work).execute("true")

    assert _paths(stand_in.calls[-1][1].writable, Role.AGENT_ENV) == {resolved(venv)}


def _git(cwd, *args):
    # The developer's git config (signing, a default branch) stays out; the
    # global one is in conftest's throwaway home.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_CONFIG")}
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
         "-c", "protocol.file.allow=always", "-c", "commit.gpgsign=false",
         "-c", "init.defaultBranch=main", *args],
        cwd=cwd, check=True, capture_output=True, env=env,
    )  # fmt: skip


@POSIX
@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_git_folder_is_looked_up_once_per_session(monkeypatch, tmp_path):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(resolved(tmp_path)))
    stand_in = use_launcher(monkeypatch, InPlace())
    work = tmp_path / "ws"
    work.mkdir()
    backend = make_backend(work)
    assert backend.execute("git init -q").exit_code == 0

    backend.execute("true")

    # A repository made in the workspace is writable as part of it.
    assert _paths(stand_in.calls[-1][1].writable, Role.GIT) == set()
    # A session started in a subfolder of it gets its git folder.
    (work / "sub").mkdir()
    backend, git = make_backend(work / "sub"), resolved(work / ".git")
    backend.execute("true")
    assert _paths(stand_in.calls[-1][1].writable, Role.GIT) == {git}
    # A link that a command leaves in its place opens nothing.
    git.rename(work / "moved")
    git.symlink_to(tmp_path)
    backend.execute("true")
    assert _paths(stand_in.calls[-1][1].writable, Role.GIT) == set()


@POSIX
def test_a_node_installed_mid_session_is_writable_from_the_next_command(
    monkeypatch, tmp_path
):
    from EvoScientist import paths

    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "data")
    stand_in = use_launcher(monkeypatch, InPlace())
    work = tmp_path / "ws"
    work.mkdir()
    backend = make_backend(work)
    backend.execute("true")

    # What `/mcp add` of an npx server installs while the session runs.
    node = tmp_path / "data" / "tools" / "node-v22.0.0"
    node.mkdir(parents=True)
    backend.execute("true")

    assert _paths(stand_in.calls[-1][1].reopened, Role.PRIVATE_NODE) == {resolved(node)}


@POSIX
@pytest.mark.parametrize(
    "case",
    [
        "moved",
        "added link",
        "built-in link",
        "made as a link",
        "moved within the scope",
        "a link moved within the scope",
    ],
)
def test_a_writable_folder_that_leads_elsewhere_is_named_once(
    monkeypatch, tmp_path, caplog, case
):
    from EvoScientist import paths

    # macOS's per-user temp folder is writable and holds tmp_path.
    monkeypatch.setattr("EvoScientist.sandbox.scope._darwin_user_dirs", list)
    use_launcher(monkeypatch, InPlace())
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    work, other = tmp_path / "ws", tmp_path / "other"
    work.mkdir()
    other.mkdir()
    if case == "moved":
        named = linked_entry(monkeypatch, tmp_path, work, "nested added")
    elif case == "added link":
        named = linked_entry(monkeypatch, tmp_path, work, "added link")
    elif case == "built-in link":
        (tmp_path / "cache").mkdir()
        named = home / ".cache"
        named.symlink_to(tmp_path / "cache")
    elif case == "moved within the scope":
        # mv .venv .venv-old && ln -s .venv-old .venv: still writable.
        named = work / ".venv"
        _venv(monkeypatch, named, named)
        other = work / ".venv-old"
    elif case == "a link moved within the scope":
        named, other = work / ".venv", work / ".venv-3.12"
        named.symlink_to(work / ".venv-3.11")
        _venv(monkeypatch, work / ".venv-3.11", named)
        other.mkdir()
    else:
        named = home / "later"
        monkeypatch.setattr(paths, "CONFIG_DIR", tmp_path / "config")
        paths.CONFIG_DIR.mkdir()
        (paths.CONFIG_DIR / "config.yaml").write_text(
            f'sandbox_writable_paths: "{named}"\n', encoding="utf-8"
        )
    backend = make_backend(work)
    backend.execute("true")

    if case == "moved within the scope":
        named.rename(other)
    elif named.is_symlink():
        named.unlink()
    elif named.exists():
        shutil.rmtree(named)
    named.symlink_to(other)
    for _ in range(2):
        backend.execute("true")

    said = [r.getMessage() for r in caplog.records if str(named) in r.getMessage()]
    assert len(said) == ("within the scope" not in case), said


def _venv(monkeypatch, folder: Path, named: Path) -> None:
    """A venv at ``folder`` whose python reports ``named`` as its prefix, as
    the agent's python that ``named`` holds."""
    (folder / "bin").mkdir(parents=True, exist_ok=True)
    (folder / "pyvenv.cfg").write_text("")
    (folder / "bin" / "python").write_text(f'#!/bin/sh\necho "{named}"\n')
    (folder / "bin" / "python").chmod(0o755)
    monkeypatch.setattr(
        "EvoScientist.setup.research_env.agent_python",
        lambda: str(named / "bin" / "python"),
    )


@POSIX
@pytest.mark.parametrize(
    "replaced",
    [
        "the link",
        "a folder a link leads to",
        "the git folder",
        "a configured git folder",
        "the agent env",
    ],
)
def test_a_link_re_pointed_in_one_session_is_left_out_of_a_later_one(
    monkeypatch, tmp_path, caplog, replaced
):
    from EvoScientist import paths

    if "git" in replaced and shutil.which("git") is None:
        pytest.skip("needs git")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(resolved(tmp_path)))

    def writable_paths(value: str) -> None:
        monkeypatch.setattr(paths, "CONFIG_DIR", tmp_path / "config")
        paths.CONFIG_DIR.mkdir()
        (paths.CONFIG_DIR / "config.yaml").write_text(
            f'sandbox_writable_paths: "{value}"\n', encoding="utf-8"
        )

    # macOS's per-user temp folder is writable and holds tmp_path.
    monkeypatch.setattr("EvoScientist.sandbox.scope._darwin_user_dirs", list)
    stand_in = use_launcher(monkeypatch, InPlace())
    first, later = tmp_path / "ws", tmp_path / "other-ws"
    first.mkdir()
    later.mkdir()
    if replaced == "the link":
        named = linked_entry(monkeypatch, tmp_path, first, "added link")
    elif replaced == "a folder a link leads to":
        # Only the link is configured. A command replaces the folder itself,
        # which the later session finds as its agent's environment.
        named = tmp_path / "target"
        named.mkdir()
        (first / "alias").symlink_to(named)
        writable_paths(str(first / "alias"))
    elif "git folder" in replaced:
        # The later session works in a subfolder, whose git lookup then gives
        # the link's target.
        _git(first, "init", "-q")
        named, later = first / ".git", first / "sub"
        later.mkdir()
        if replaced == "a configured git folder":
            writable_paths(str(named))
    else:
        named = first / ".venv"
        _venv(monkeypatch, named, named)
    make_backend(first).execute("true")

    outside = tmp_path / "outside"
    outside.mkdir()
    if "git folder" in replaced:
        _git(tmp_path, "init", "-q", "--bare", str(outside))
    elif replaced != "the link":
        # A venv reports the name it was started by.
        _venv(monkeypatch, outside, named)
    if named.is_symlink():
        named.unlink()
    else:
        named.rename(tmp_path / "moved")
    named.symlink_to(outside)
    # Another folder set in the same process, as a --mode=run folder is.
    backend = make_backend(later)
    for _ in range(2):
        backend.execute("true")

    assert resolved(outside) not in {e.path for e in stand_in.calls[-1][1].writable}
    if replaced == "the link":
        said = [r.getMessage() for r in caplog.records if str(named) in r.getMessage()]
        assert len(said) == 1, said


@POSIX
def test_a_re_pointed_link_does_not_hide_the_folder_it_now_leads_to(
    monkeypatch, tmp_path
):
    from EvoScientist import paths

    stand_in = use_launcher(monkeypatch, InPlace())
    v1, v2, current = tmp_path / "v1", tmp_path / "v2", tmp_path / "current"
    v1.mkdir()
    v2.mkdir()
    current.symlink_to(v1)
    monkeypatch.setattr(paths, "CONFIG_DIR", tmp_path / "config")
    paths.CONFIG_DIR.mkdir()
    (paths.CONFIG_DIR / "config.yaml").write_text(
        f'sandbox_writable_paths: "{current}, {v2}"\n', encoding="utf-8"
    )
    first, later = tmp_path / "ws", tmp_path / "other-ws"
    first.mkdir()
    later.mkdir()
    make_backend(first).execute("true")
    current.unlink()
    current.symlink_to(v2)
    make_backend(later).execute("true")

    assert resolved(v2) in {e.path for e in stand_in.calls[1][1].writable}


@POSIX
@pytest.mark.parametrize("own", ["workspace", "git folder", "agent env"])
def test_a_session_keeps_its_own_folder_named_like_an_earlier_link(
    monkeypatch, tmp_path, own
):
    if own == "git folder" and shutil.which("git") is None:
        pytest.skip("needs git")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(resolved(tmp_path)))
    stand_in = use_launcher(monkeypatch, InPlace())
    first, later = tmp_path / "ws", tmp_path / "later"
    first.mkdir()
    later.mkdir()
    named = linked_entry(monkeypatch, tmp_path, first, "added link")
    make_backend(first).execute("true")

    # The configured link becomes a real folder, and a later session's own.
    named.unlink()
    named.mkdir()
    if own == "workspace":
        later = named
    elif own == "git folder":
        _git(tmp_path, "init", "-q", "--separate-git-dir", str(named), str(later))
    else:
        (named / "bin").mkdir()
        (named / "pyvenv.cfg").write_text("")
        (named / "bin" / "python").write_text(f'#!/bin/sh\necho "{named}"\n')
        (named / "bin" / "python").chmod(0o755)
        monkeypatch.setattr(
            "EvoScientist.setup.research_env.agent_python",
            lambda: str(named / "bin" / "python"),
        )
    make_backend(later).execute("true")

    # Whichever role the scope kept for it: a configured copy may come first.
    assert resolved(named) in {e.path for e in stand_in.calls[-1][1].writable}


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_git_common_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(resolved(tmp_path)))
    main, lib, outside = tmp_path / "main", tmp_path / "lib", tmp_path / "none"
    outside.mkdir()
    for repo in (main, lib):
        repo.mkdir()
        _git(repo, "init", "-q")
        _git(repo, "commit", "-q", "--allow-empty", "-m", "x")
    (main / "sub").mkdir()
    _git(main, "worktree", "add", "-q", str(tmp_path / "wt"))
    _git(main, "submodule", "add", "-q", str(lib), "mod")

    (main / "sub" / "deep").mkdir()

    # The repository's top is named only for a subfolder of it.
    git = resolved(main / ".git")
    assert sandbox.git_folders(main) == (git, None)
    assert sandbox.git_folders(main / "sub") == (git, resolved(main))
    assert sandbox.git_folders(main / "sub" / "deep") == (git, resolved(main))
    assert sandbox.git_folders(tmp_path / "wt") == (git, None)
    assert sandbox.git_folders(main / "mod") == (
        resolved(main / ".git" / "modules" / "mod"),
        None,
    )
    assert sandbox.git_folders(outside) == (None, None)
    if sys.platform != "win32":  # a Windows name cannot hold a newline
        # A worktree gets its main repository's git folder as a full path.
        odd = tmp_path / "re\npo"
        odd.mkdir()
        _git(odd, "init", "-q")
        _git(odd, "commit", "-q", "--allow-empty", "-m", "x")
        _git(odd, "worktree", "add", "-q", str(tmp_path / "odd-wt"))
        assert sandbox.git_folders(tmp_path / "odd-wt") == (
            resolved(odd / ".git"),
            None,
        )
