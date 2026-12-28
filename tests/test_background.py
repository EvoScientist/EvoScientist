"""Tests for EvoScientist.background — the background-process manager."""

import ctypes
import errno
import os
import shlex
import signal
import sys
import time

import psutil
import pytest

from EvoScientist import background as bg

_posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
_linux_only = pytest.mark.skipif(sys.platform != "linux", reason="Linux prctl")


def _sleep_cmd(seconds: int) -> str:
    """Cross-platform command that sleeps for *seconds* and exits 0."""
    if sys.platform == "win32":
        # ``ping -n N+1 127.0.0.1 > nul`` sleeps ~N seconds.
        return f"ping -n {seconds + 1} 127.0.0.1 > nul"
    return f"sleep {seconds}"


def _true_cmd() -> str:
    """Cross-platform command that exits 0 immediately."""
    if sys.platform == "win32":
        return "cmd /c exit /b 0"
    return "true"


def _wait_until(predicate, timeout=4.0, interval=0.05):
    """Poll ``predicate`` until true or ``timeout`` — avoids flaky fixed sleeps on slow CI."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def _pid_writing_cmd(
    pid_file, *, shape: str = "child", handles_term: bool = True
) -> str:
    """A command that writes its pid (after ignoring SIGTERM, when it does).

    ``shape``: ``child`` keeps the shell as its parent on every POSIX shell (the
    trailing ``; true`` stops bash replacing itself with a simple command); ``exec``
    makes it the shell itself; ``orphan`` detaches it from the shell at once.
    """
    ignore = "signal.signal(signal.SIGTERM, lambda *a: None); " if handles_term else ""
    code = (
        f"import os, signal, sys, time; {ignore}"
        "open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(600)"
    )
    program = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)} {shlex.quote(str(pid_file))}"
    return {
        "child": f"{program}; true",
        "exec": f"exec {program}",
        "orphan": f"( {program} & ); exec sleep 600",
    }[shape]


def _set_child_subreaper(on: bool) -> None:
    """Make this process adopt orphaned descendants (Linux ``PR_SET_CHILD_SUBREAPER``)."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, int(on), 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_CHILD_SUBREAPER)")


def _alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.fixture
def command_pid(tmp_path):
    """Path the command writes its pid to, and a reader; kills the command at teardown."""
    pid_file = tmp_path / "command.pid"

    def read() -> int:
        assert _wait_until(lambda: pid_file.exists() and pid_file.read_text().strip())
        return int(pid_file.read_text())

    read.path = pid_file
    yield read
    if pid_file.exists() and pid_file.read_text().strip():
        try:
            os.kill(int(pid_file.read_text()), signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.fixture(autouse=True)
def _clean_registry():
    """Isolate each test: clear the module-global registry and reap leftovers."""
    bg._PROCESSES.clear()
    yield
    for proc in list(bg._PROCESSES.values()):
        try:
            proc.popen.kill()
        except Exception:
            pass
    bg._PROCESSES.clear()


def test_launch_applies_agent_shell_overrides(tmp_path, monkeypatch):
    """Background jobs get the same env overrides as the execute shell, merged
    over the inherited environment."""
    from EvoScientist.setup import agent_env

    monkeypatch.setattr(
        agent_env, "agent_shell_overrides", lambda: {"EVOSCI_BG_PROBE": "venv"}
    )
    monkeypatch.setenv("EVOSCI_BG_INHERITED", "kept")
    if sys.platform == "win32":
        cmd = "echo %EVOSCI_BG_PROBE% %EVOSCI_BG_INHERITED%"
    else:
        cmd = "echo $EVOSCI_BG_PROBE $EVOSCI_BG_INHERITED"
    pid = bg.launch(cmd, str(tmp_path))
    assert _wait_until(lambda: "EXITED" in bg.status(pid))
    log = (tmp_path / ".bg_processes" / f"{pid}.log").read_text()
    assert "venv kept" in log


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pwd and symlinks")
def test_launch_pwd_prints_the_folder_it_runs_in(tmp_path, monkeypatch):
    """``pwd`` prints the launch folder even when the parent process started
    in a symlink to it, like the execute shell."""
    real = (tmp_path / "real").resolve()
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    monkeypatch.setenv("PWD", str(link))

    pid = bg.launch("pwd", str(real))
    assert _wait_until(lambda: "EXITED" in bg.status(pid))
    log = (real / ".bg_processes" / f"{pid}.log").read_text()
    assert log.strip() == str(real)


def test_status_running_then_exited(tmp_path):
    pid = bg.launch(_sleep_cmd(1), str(tmp_path))
    assert "RUNNING" in bg.status(pid)
    assert _wait_until(lambda: "EXITED" in bg.status(pid))
    out = bg.status(pid)
    assert "EXITED" in out
    assert "code 0" in out


def test_terminal_status_maps_returncode():
    """terminal_status: None while running, else success/error/interrupted."""
    proc = bg.BgProcess(
        process_id="p",
        name="p",
        command="x",
        popen=None,
        pid=1,
        log_path=None,
        started_at="",
        started_ts=0.0,
    )
    assert bg.terminal_status(proc) is None  # returncode None -> running
    proc.returncode = 0
    assert bg.terminal_status(proc) == "success"
    proc.returncode = 3
    assert bg.terminal_status(proc) == "error"
    proc.returncode = -9  # killed by signal
    assert bg.terminal_status(proc) == "interrupted"


def test_poll_status_and_state_record(tmp_path):
    """poll_status/state_record drive the gateway + the client reader."""
    pid = bg.launch(_true_cmd(), str(tmp_path))
    assert bg.poll_status("no-such-id") == "unknown"
    assert _wait_until(lambda: bg.poll_status(pid) == "success")
    rec = bg.state_record(pid)
    assert rec["process_id"] == pid
    assert rec["status"] == "success"
    assert rec["returncode"] == 0
    assert rec["command"] == _true_cmd()
    assert bg.state_record("no-such-id") is None


def test_list_records_scopes_to_thread(tmp_path):
    bg.launch("echo a", str(tmp_path), origin_thread_id="T-1")
    bg.launch("echo b", str(tmp_path), origin_thread_id="T-2")
    mine = bg.list_records("T-1")
    assert {r["origin_thread_id"] for r in mine} == {"T-1"}
    assert len(bg.list_records(None, include_all=True)) == 2


def test_running_records_lists_only_running_across_threads(tmp_path):
    """running_records() backs the pre-stop busy check: every still-running
    process across all threads, and nothing that has already finished."""
    long_a = bg.launch(_sleep_cmd(3), str(tmp_path), origin_thread_id="T-1")
    long_b = bg.launch(_sleep_cmd(3), str(tmp_path), origin_thread_id="T-2")
    done = bg.launch(_true_cmd(), str(tmp_path), origin_thread_id="T-1")
    assert _wait_until(lambda: bg.poll_status(done) == "success")

    running_ids = {r["process_id"] for r in bg.running_records()}
    assert running_ids == {long_a, long_b}  # both threads, finished one excluded


def test_the_server_reports_a_job_with_half_an_emoji_in_its_name(tmp_path):
    """A stop asks first only when this route answers."""
    from starlette.testclient import TestClient

    from EvoScientist.langgraph_dev.http import app

    client = TestClient(app, base_url="http://localhost")
    pid = bg.launch(_sleep_cmd(600), str(tmp_path), "Training \ud83d")
    try:
        resp = client.get("/api/bg_processes/running")
    finally:
        bg.stop(pid)
    assert resp.json() == {"running": [{"process_id": pid, "name": "Training \ufffd"}]}


def test_running_records_empty_when_none_running(tmp_path):
    done = bg.launch(_true_cmd(), str(tmp_path))
    assert _wait_until(lambda: bg.poll_status(done) == "success")
    assert bg.running_records() == []


def test_output_captured_in_status(tmp_path):
    pid = bg.launch("echo hello-from-bg", str(tmp_path))
    assert _wait_until(lambda: "hello-from-bg" in bg.status(pid))


def test_large_log_returns_truncated_tail(tmp_path):
    """status() preserves the truncation contract for a large log (output shape, not I/O)."""
    pid = bg.launch(_true_cmd(), str(tmp_path))
    log_path = tmp_path / ".bg_processes" / f"{pid}.log"
    log_path.write_bytes(b"A" * 5000 + b"TAIL_MARKER")
    out = bg.status(pid, tail_bytes=64)
    assert "...(truncated)..." in out
    assert "TAIL_MARKER" in out
    assert "A" * 5000 not in out  # the head was not loaded


@pytest.mark.parametrize(
    ("shape", "handles_term", "unreaped"),
    [
        pytest.param(None, False, False, id="dies on SIGTERM"),
        pytest.param("child", True, False, id="handles SIGTERM", marks=_posix_only),
        pytest.param(
            "exec", True, False, id="handles SIGTERM, exec", marks=_posix_only
        ),
        pytest.param(
            "orphan",
            False,
            True,
            id="dies on SIGTERM, nothing reaps it",
            marks=_linux_only,
        ),
    ],
)
def test_stop_kills_running_process(
    tmp_path, monkeypatch, request, command_pid, shape, handles_term, unreaped
):
    fast = not handles_term
    # Large for the fast cases, so a stop that waits for the grace period fails.
    monkeypatch.setattr(bg, "_KILL_GRACE_SECONDS", 10.0 if fast else 0.5)
    if unreaped:
        # The orphaned command is adopted by this process, which does not reap
        # it, as a PID 1 without an init would not: a zombie stays in the group.
        _set_child_subreaper(True)
        request.addfinalizer(lambda: _set_child_subreaper(False))
    if shape is None:
        pid = bg.launch(_sleep_cmd(600), str(tmp_path))
    else:
        pid = bg.launch(
            _pid_writing_cmd(command_pid.path, shape=shape, handles_term=handles_term),
            str(tmp_path),
        )
        survivor = command_pid()
    assert "RUNNING" in bg.status(pid)
    started = time.monotonic()
    try:
        out = bg.stop(pid)
        elapsed = time.monotonic() - started
        # Read before the cleanup below reaps the unreaped case's command.
        survivor_alive = shape is not None and _alive(survivor)
    finally:
        if unreaped:
            os.kill(survivor, signal.SIGKILL)
            os.waitpid(survivor, 0)
    assert "Stopped" in out
    record = bg._PROCESSES[pid]
    assert record.returncode is not None  # recorded when stop returns
    if sys.platform != "win32":  # Windows records TerminateProcess's exit code 1
        assert bg.terminal_status(record) == "interrupted"
    if fast:
        assert elapsed < 3.0
    else:
        assert elapsed >= bg._KILL_GRACE_SECONDS
    assert not survivor_alive


def test_stop_answers_stopped_when_the_job_dies_at_once(tmp_path, monkeypatch):
    kill = bg._kill_process_tree

    def kill_and_reap(popen, *, forceful):  # the job is gone before stop looks
        kill(popen, forceful=forceful)
        popen.wait()

    monkeypatch.setattr(bg, "_kill_process_tree", kill_and_reap)
    pid = bg.launch(_sleep_cmd(600), str(tmp_path))
    assert "Stopped" in bg.stop(pid)


@_posix_only
@pytest.mark.parametrize("signal_denied", [False, True])
def test_stop_kills_a_command_no_scan_sees(
    tmp_path, monkeypatch, command_pid, signal_denied
):
    monkeypatch.setattr(bg, "_KILL_GRACE_SECONDS", 0.2)
    pid = bg.launch(_pid_writing_cmd(command_pid.path), str(tmp_path))
    survivor = command_pid()
    group = bg._PROCESSES[pid].popen.pid
    scan = bg._group_members
    killpg = os.killpg
    scans_after_sigkill = []

    def group_kill(pgid, sig):
        if pgid == group and signal_denied:
            # what kill(2) does when no member may be signalled
            raise PermissionError(errno.EPERM, "Operation not permitted")
        killpg(pgid, sig)
        if pgid == group and sig == signal.SIGKILL:
            scans_after_sigkill.append(None)

    # A scan misses every member, as it does a command that forks a successor and
    # exits faster than a scan; only a group signal reaches such a command, and
    # nothing forks after a group SIGKILL, so scans see what is left from then on.
    def scan_blind_until_sigkill(popen):
        if not scans_after_sigkill:
            return []
        scans_after_sigkill.append(scan(popen))
        return scans_after_sigkill[-1]

    monkeypatch.setattr(os, "killpg", group_kill)
    monkeypatch.setattr(bg, "_group_members", scan_blind_until_sigkill)
    out = bg.stop(pid)
    if signal_denied:
        assert "Stopped" not in out
        assert "members it may not signal" in out
    else:
        assert "Stopped" in out
        # stop waited until a scan after its SIGKILL saw the group empty
        assert scans_after_sigkill[-1] == []
        assert _wait_until(lambda: not _alive(survivor))


@_posix_only
def test_stop_answers_stopped_while_the_killed_command_is_exiting(
    tmp_path, monkeypatch, command_pid
):
    monkeypatch.setattr(bg, "_KILL_GRACE_SECONDS", 0.2)
    pid = bg.launch(_pid_writing_cmd(command_pid.path), str(tmp_path))
    survivor = command_pid()
    group = bg._PROCESSES[pid].popen.pid
    killpg = os.killpg
    refusals = [errno.EPERM]

    def refused_while_the_command_exits(pgid, sig):
        if (
            pgid == group
            and sig == signal.SIGKILL
            and not _alive(survivor)
            and refusals
        ):
            raise PermissionError(refusals.pop(), "Operation not permitted")
        killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", refused_while_the_command_exits)
    assert "Stopped" in bg.stop(pid)
    assert not _alive(survivor)


@pytest.mark.parametrize(
    "shell_killed_first", [False, pytest.param(True, marks=_posix_only)]
)
def test_stop_already_finished_is_graceful(tmp_path, command_pid, shell_killed_first):
    if shell_killed_first:
        pid = bg.launch(_pid_writing_cmd(command_pid.path), str(tmp_path))
        survivor = command_pid()
        os.kill(bg._PROCESSES[pid].pid, signal.SIGTERM)  # `kill <reported pid>`
    else:
        pid = bg.launch(_true_cmd(), str(tmp_path))
    assert _wait_until(lambda: bg._PROCESSES[pid].popen.poll() is not None)
    out = bg.stop(pid)
    assert "already finished" in out
    if shell_killed_first:
        assert f"still running: pids {survivor}." in out
        assert _alive(survivor)  # named, not killed
    else:
        assert "still running" not in out


@_posix_only
def test_stop_names_processes_it_may_not_signal(tmp_path, monkeypatch, command_pid):
    monkeypatch.setattr(bg, "_KILL_GRACE_SECONDS", 0.2)
    pid = bg.launch(_pid_writing_cmd(command_pid.path), str(tmp_path))
    survivor = command_pid()
    group = bg._PROCESSES[pid].popen.pid
    killpg = os.killpg

    def denied(pgid, sig):
        if pgid == group:  # what kill(2) does when no member may be signalled
            raise PermissionError(errno.EPERM, "Operation not permitted")
        killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", denied)
    out = bg.stop(pid)
    assert "Stopped" not in out
    assert "still running" in out
    assert str(survivor) in out


def test_exited_elapsed_is_frozen(tmp_path, monkeypatch):
    """Elapsed for an exited process freezes at its runtime, it must not keep growing."""
    pid = bg.launch(_true_cmd(), str(tmp_path))
    assert _wait_until(lambda: bg._PROCESSES[pid].finished_ts is not None)
    bg.status(pid)  # observe exit -> records finished_ts
    proc = bg._PROCESSES[pid]
    assert proc.finished_ts is not None
    first = bg._elapsed(proc)
    monkeypatch.setattr(bg.time, "time", lambda: proc.finished_ts + 100.0)
    assert bg._elapsed(proc) == first


def test_watcher_records_exit_without_polling(tmp_path):
    """The daemon watcher records exit on its own (no status() call needed)."""
    pid = bg.launch(_true_cmd(), str(tmp_path))
    assert _wait_until(lambda: bg._PROCESSES[pid].finished_ts is not None)
    proc = bg._PROCESSES[pid]
    assert proc.finished_ts is not None
    assert proc.returncode == 0


def test_unknown_id_errors_gracefully():
    assert "No such background process" in bg.status("deadbeef")
    assert "No such background process" in bg.stop("deadbeef")


def test_list_all(tmp_path):
    assert "No background processes" in bg.list_all()
    pid = bg.launch(_sleep_cmd(1), str(tmp_path))
    listing = bg.list_all()
    assert pid in listing
    assert "RUNNING" in listing


def test_list_all_scopes_to_origin_thread(tmp_path):
    """list_all defaults to the launching session; include_all sees every session."""
    pid_a = bg.launch(_sleep_cmd(1), str(tmp_path), origin_thread_id="A")
    pid_b = bg.launch(_sleep_cmd(1), str(tmp_path), origin_thread_id="B")
    listing_a = bg.list_all("A")
    assert pid_a in listing_a
    assert pid_b not in listing_a  # B's process is hidden from session A
    everything = bg.list_all("A", include_all=True)
    assert pid_a in everything
    assert pid_b in everything


def test_list_all_hints_at_other_sessions(tmp_path):
    """A session with no processes of its own is told others exist."""
    bg.launch(_sleep_cmd(1), str(tmp_path), origin_thread_id="A")
    out = bg.list_all("B")  # a different session
    assert "other sessions" in out
    assert "all_threads=True" in out


def test_dedup_is_per_thread(tmp_path):
    """A check from one session must not suppress another session's completion ping."""
    pid = bg.launch(_true_cmd(), str(tmp_path), origin_thread_id="A")
    assert _wait_until(lambda: bg._PROCESSES[pid].finished_ts is not None)
    bg.status(pid, thread_id="B")  # a DIFFERENT session inspects it
    assert bg.was_observed_done(pid, "B") is True  # B saw it
    assert bg.was_observed_done(pid, "A") is False  # launcher A did not -> still notify
