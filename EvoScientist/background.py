"""Background OS-process execution for the sandbox.

A *process* here is a single detached OS process launched via ``run_in_background``
(distinct from an async sub-agent *task* and a future cron *schedule* — the word
"job" is intentionally never used).

The registry is **module-global (process-level)**: processes survive ``/new`` and
``/resume`` within the same CLI process, but are not persisted across a CLI restart.
The live ``Popen`` handle is held so ``poll()`` / ``returncode`` stay authoritative
for the shell. On POSIX the job's process group is addressed by the shell's pid
(``start_new_session=True``), which POSIX does not reuse while the group has a member.

Command validation and cwd resolution happen at the tool layer
(``middleware/background.py``); this module is the pure execution + tracking mechanism
and is safe to unit-test on its own. A future scheduler (cron) would reuse ``launch``.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import psutil

from .message_meta import encodable

if TYPE_CHECKING:
    from .sandbox import Sandbox

logger = logging.getLogger(__name__)

_BG_DIRNAME = ".bg_processes"
_KILL_GRACE_SECONDS = 2.0
_REFUSAL_TAIL_BYTES = 4096


@dataclass
class BgProcess:
    """A tracked background OS process."""

    process_id: str
    name: str
    command: str
    popen: subprocess.Popen
    pid: int
    log_path: Path
    started_at: str  # ISO-8601 UTC (record/display)
    started_ts: float  # epoch seconds (elapsed computation)
    origin_thread_id: str | None = None  # CLI thread/session that launched it
    # Under Seatbelt no later command may signal what the job leaves behind.
    kill_refused: bool = False
    returncode: int | None = None
    finished_at: str | None = None
    finished_ts: float | None = None  # epoch at exit; freezes elapsed once done
    # epoch each thread last checked this process (status/list); keyed by thread_id
    # so a check from one session can't dedup another session's completion ping.
    last_checked_by_thread: dict[str | None, float] = field(default_factory=dict)


_PROCESSES: dict[str, BgProcess] = {}
_LOCK = threading.Lock()


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _record_exit(proc: BgProcess) -> None:
    """Record terminal state on first observed exit. Caller MUST hold ``_LOCK``.

    ``finished_ts`` is set when the exit is first observed. The per-process daemon
    watcher (:func:`_watch`) calls this right after ``popen.wait()`` returns, so in
    practice ``finished_ts`` ≈ the real exit time. Calls from ``status`` / ``list_all`` /
    ``stop`` are a fallback for the brief window before the watcher runs.
    """
    rc = proc.popen.poll()
    if rc is not None and proc.returncode is None:
        proc.returncode = rc
        proc.finished_at = _now_iso()
        proc.finished_ts = time.time()


def _elapsed(proc: BgProcess) -> int:
    """Seconds the process has run — frozen at first-observed exit once it has exited."""
    end = proc.finished_ts if proc.finished_ts is not None else time.time()
    return int(end - proc.started_ts)


EXIT_STATUSES: Final = frozenset({"success", "error", "interrupted"})


def terminal_status(proc: BgProcess) -> str | None:
    """Map a finished process's returncode to a notification status, or ``None`` if running.

    Shared by the ``bg_processes`` state snapshot the tools write, the
    :func:`poll_status` accessor the gateway reads, and the client-side completion
    notification, so all three agree on the same terminal vocabulary
    (``success`` / ``error`` / ``interrupted``, aligned with
    ``async_notifier.TERMINAL_STATUSES``).
    """
    rc = proc.returncode
    if rc is None:
        return None
    if rc == 0:
        return "success"
    if rc < 0:
        return "interrupted"  # terminated by a signal
    return "error"


def poll_status(process_id: str) -> str:
    """Live status of ``process_id`` for the state-driven client reader.

    Records the exit first (like :func:`status`), then returns ``"running"`` or the
    terminal status. Returns ``"unknown"`` when the process is not in the registry
    (e.g. a server restart cleared it); the reader then reports it as untracked.
    """
    with _LOCK:
        proc = _PROCESSES.get(process_id)
        if proc is None:
            return "unknown"
        _record_exit(proc)
        return terminal_status(proc) or "running"


def was_observed_done(process_id: str, origin_thread_id: str | None = None) -> bool:
    """True if ``origin_thread_id`` already saw this process's completion itself.

    i.e. the process has exited AND was checked (``status``/``list_all``) from that thread
    at or after it finished. Used to dedup the completion notification (routed to the
    launching thread), so a check from a *different* session can't suppress it.
    """
    with _LOCK:
        proc = _PROCESSES.get(process_id)
        if proc is None or proc.finished_ts is None:
            return False
        seen_ts = proc.last_checked_by_thread.get(origin_thread_id)
        return seen_ts is not None and seen_ts >= proc.finished_ts


def _record_dict(proc: BgProcess) -> dict[str, Any]:
    """Plain snapshot of a process for the ``bg_processes`` thread-state channel."""
    return {
        "process_id": proc.process_id,
        "name": proc.name,
        "command": proc.command,
        "pid": proc.pid,
        "status": terminal_status(proc) or "running",
        "returncode": proc.returncode,
        "started_at": proc.started_at,
        "origin_thread_id": proc.origin_thread_id,
    }


def state_record(process_id: str) -> dict[str, Any] | None:
    """Structured mirror of a single process for ``bg_processes`` state.

    Records the exit first (so ``status`` reflects a just-finished process), then
    returns the fields the client reader needs to detect completion and build the
    notification. ``None`` when the process is not tracked. When ``status`` is
    terminal, writing this into thread state marks the process as observed — the
    reader skips terminal-in-state records, exactly like the async-task reader.
    """
    with _LOCK:
        proc = _PROCESSES.get(process_id)
        if proc is None:
            return None
        _record_exit(proc)
        return _record_dict(proc)


def list_records(
    thread_id: str | None = None, *, include_all: bool = False
) -> list[dict[str, Any]]:
    """Mirror records for the thread's tracked processes (scoping mirrors :func:`list_all`)."""
    with _LOCK:
        procs = [
            p
            for p in _PROCESSES.values()
            if include_all or p.origin_thread_id == thread_id
        ]
        for p in procs:
            _record_exit(p)
        return [_record_dict(p) for p in procs]


def running_records() -> list[dict[str, Any]]:
    """Mirror records for every tracked process still running, across all threads.

    Backs ``GET /api/bg_processes/running``: before restarting or stopping the
    backend (which tree-kills all bg children), a caller asks whether any bg
    job is still running so it can wait for or confirm stopping them, naming
    each. Records exits first (like :func:`list_records`), so a just-finished
    process drops out.
    """
    return [r for r in list_records(include_all=True) if r.get("status") == "running"]


def _read_tail(log_path: Path, tail_bytes: int) -> str:
    # Seek from the end so a huge log isn't fully read into memory on each status check.
    try:
        with log_path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size == 0:
                return "(no output yet)"
            if size > tail_bytes:
                f.seek(-tail_bytes, os.SEEK_END)
                return "...(truncated)...\n" + f.read().decode("utf-8", "replace")
            f.seek(0)
            data = f.read()
    except OSError:
        return "(no output captured yet)"
    return data.decode("utf-8", "replace")


def _watch(proc: BgProcess, on_exit: Callable[[], None] | None = None) -> None:
    """Block until ``proc`` exits, record the exit promptly, then run ``on_exit``.

    Running in a daemon thread, ``popen.wait()`` lets us record ``finished_ts`` at
    (very close to) the real exit time, fixing the observation-time inflation. The
    CLI completion notification is derived from thread state (mirrored records +
    the state reader), not pushed from here. ``on_exit`` only cleans up: it
    deletes the command's script file when it ran in Git Bash.
    """
    try:
        proc.popen.wait()
    except Exception:
        pass
    with _LOCK:
        _record_exit(proc)
    if on_exit is not None:
        on_exit()


def _refusal_with_log(exc: Exception, log_file, log_path: Path) -> Exception:
    """A refused launch's error with the last line its launcher wrote to the
    job's log (bubblewrap's cause), and the log removed: no job points to it."""
    try:
        # The tail only: a command may have filled the log before the refusal.
        log_file.seek(0, os.SEEK_END)
        log_file.seek(max(0, log_file.tell() - _REFUSAL_TAIL_BYTES))
        lines = log_file.read().decode("utf-8", "replace").splitlines()
    except (OSError, ValueError):
        lines = []
    log_file.close()
    try:
        log_path.unlink(missing_ok=True)
    except OSError as err:
        logger.debug(f"Could not remove the refused job's log {log_path}: {err}")
    said = next((line.strip() for line in reversed(lines) if line.strip()), "")
    message = str(exc)
    if said and said not in message:
        message = f"{message.rstrip('.')}: {said}."
    return type(exc)(message)


def launch(
    command: str,
    cwd: str,
    name: str | None = None,
    *,
    origin_thread_id: str | None = None,
    sandbox: Sandbox | None = None,
) -> str:
    """Launch ``command`` detached in ``cwd``; return a short ``process_id``.

    The command runs in the agent's shell (:mod:`~EvoScientist.agent_shell`: ``/bin/sh``,
    or on Windows the recorded Git Bash, else ``cmd.exe``) with output redirected to a
    per-process log file under ``<cwd>/.bg_processes/`` and ``start_new_session=True`` so
    on POSIX the child is a process-group leader (survives this call's return and can be
    killed as a group).
    The caller is responsible for validating ``command`` first.

    ``origin_thread_id`` records the launching CLI session so ``list_all`` can scope to it.

    ``sandbox`` is the session's :class:`~EvoScientist.sandbox.Sandbox`, the
    one its ``execute`` uses; it raises
    :class:`~EvoScientist.sandbox.SandboxRefused` when the command cannot be
    sandboxed, and nothing starts.

    The child gets the same env overrides as the ``execute`` shell
    (:func:`~EvoScientist.setup.agent_env.agent_shell_overrides`), so a
    background ``python`` or ``node`` resolves the same program as a
    foreground one.
    """
    from . import agent_shell
    from .setup.agent_env import agent_shell_overrides

    # PWD as in the execute shell: the folder the job runs in, not a symlink
    # this process was started in.
    overrides = agent_shell_overrides()
    env = {**os.environ, **(overrides or {}), "PWD": cwd}
    process_id = uuid.uuid4().hex[:8]
    log_dir = Path(cwd) / _BG_DIRNAME
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{process_id}.log"

    # Readable too: a refused launch reads its launcher's last line back
    # through this handle, not the name, which a command could have replaced.
    log_file = open(log_path, "w+b")
    # Inside the try, after the log opens: a failure at any step closes the log
    # and leaves no script file behind.
    launch: agent_shell.ShellLaunch | None = None
    popen: subprocess.Popen | None = None
    try:
        launch = agent_shell.prepare(command, env)
        if sandbox is not None:
            launch = sandbox.wrap(launch)
        platform_options: dict[str, Any] = {}
        if launch.creationflags:
            platform_options["creationflags"] = launch.creationflags
        try:
            popen = subprocess.Popen(
                launch.args,
                shell=launch.shell,
                cwd=cwd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env=launch.env,
                pass_fds=launch.pass_fds,
                **platform_options,
            )
        finally:
            launch.close_pass_fds()
        launch.started(popen)
        pid = launch.pid(popen)
    except BaseException as exc:
        if popen is not None:
            # Started but not recorded: stop_process and list_processes could
            # never reach it, so it must not keep running.
            _kill_process_tree(popen, forceful=True)
        if launch is not None:
            launch.cleanup()
        from .sandbox import SandboxRefused

        if isinstance(exc, SandboxRefused):
            raise _refusal_with_log(exc, log_file, log_path) from None
        raise
    finally:
        # The child inherited its own dup of the fd during spawn; the parent's copy
        # is no longer needed (and must be closed so the pipe/file isn't held open).
        log_file.close()

    proc = BgProcess(
        process_id=process_id,
        name=encodable(name or command[:40]),
        command=command,
        popen=popen,
        pid=pid,
        log_path=log_path,
        started_at=_now_iso(),
        started_ts=time.time(),
        origin_thread_id=origin_thread_id,
        kill_refused=sandbox is not None and sandbox.state.launcher == "seatbelt",
    )
    with _LOCK:
        _PROCESSES[process_id] = proc
    # Daemon watcher: records the precise exit time, then deletes the script.
    threading.Thread(
        target=_watch, args=(proc,), kwargs={"on_exit": launch.cleanup}, daemon=True
    ).start()
    return process_id


def status(
    process_id: str, *, thread_id: str | None = None, tail_bytes: int = 16_000
) -> str:
    """Return a human-readable status + recent output tail for ``process_id``."""
    with _LOCK:
        proc = _PROCESSES.get(process_id)
        if proc is None:
            return (
                f"No such background process: {process_id!r}. "
                "Use list_processes to see tracked processes."
            )
        _record_exit(proc)
        proc.last_checked_by_thread[thread_id] = time.time()  # this thread observed it
        running = proc.returncode is None
        elapsed = _elapsed(proc)
        name, pid, command, returncode, log_path = (
            proc.name,
            proc.pid,
            proc.command,
            proc.returncode,
            proc.log_path,
        )
    if running:
        head = f"Process {process_id} (name={name!r}) RUNNING — {elapsed}s elapsed, pid {pid}."
    else:
        head = f"Process {process_id} (name={name!r}) EXITED code {returncode} after ~{elapsed}s."
    tail = _read_tail(log_path, tail_bytes)  # file IO outside the lock
    return (
        f"{head}\nCommand: {command}\n--- output (last {tail_bytes} bytes) ---\n{tail}"
    )


def check(
    process_id: str, *, thread_id: str | None = None
) -> tuple[str, dict[str, Any] | None]:
    """Return status text and a state record that agree on whether a process exited."""
    text = status(process_id, thread_id=thread_id)
    record = state_record(process_id)
    if record is not None and record["status"] != "running":
        text = status(process_id, thread_id=thread_id)
    return text, record


def _kill_process_tree(popen: subprocess.Popen, *, forceful: bool) -> None:
    """Kill the process group/tree in a cross-platform way.

    On POSIX ``start_new_session=True`` makes the child a process-group
    leader; ``os.killpg`` terminates the entire group (shell + any
    grandchildren).  On Windows ``TerminateProcess`` (used by
    ``Popen.terminate()`` / ``Popen.kill()``) only kills the direct
    child — it does *not* cascade to grandchildren.  We use ``psutil``
    to walk the process tree and signal every descendant. A command running
    in Git Bash is in a job object, which is stopped as a whole instead
    (:func:`~EvoScientist.agent_shell.terminate_job`): MSYS programs whose
    parent bash has exited are not in the tree.
    """
    from . import agent_shell

    if agent_shell.terminate_job(popen):
        return
    if os.name == "nt":
        try:
            proc = psutil.Process(popen.pid)
            targets = [proc, *proc.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return
        for p in targets:
            try:
                if forceful:
                    p.kill()
                else:
                    p.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    else:
        # The group id is the shell's pid (start_new_session=True). POSIX does not
        # reuse it while the group has a member, so this reaches a command that
        # outlived its shell, which a getpgid lookup on the reaped shell cannot.
        # EPERM: no member may be signalled; stop() reports what is still running.
        sig = signal.SIGKILL if forceful else signal.SIGTERM
        try:
            os.killpg(popen.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass


def _still_running(popen: subprocess.Popen) -> bool:
    """Whether any process of the job is alive: the shell, or on POSIX a member of
    its process group that is not a zombie (nothing may reap one, e.g. EvoSci as
    PID 1 without an init)."""
    return popen.poll() is None or bool(_group_members(popen))


def _group_members(popen: subprocess.Popen) -> list[int]:
    """Pids of the job's process group still running, zombies left out (POSIX)."""
    if os.name == "nt":
        return []
    try:
        os.killpg(popen.pid, 0)  # cheap test for an empty group
    except ProcessLookupError:
        return []
    except PermissionError:
        pass  # members exist that we may not signal
    # POSIX does not reuse a pid while a group with that id exists, so once our
    # shell is reaped, a live process holding its pid means our group has ended.
    if popen.returncode is not None and psutil.pid_exists(popen.pid):
        return []
    members = []
    # getpgid first: reading every process's status costs far more on a busy host.
    for pid in psutil.pids():
        try:
            if os.getpgid(pid) != popen.pid:
                continue
            if psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                members.append(pid)
        except (OSError, psutil.Error):
            pass
    return members


def _kill_unseen_members(popen: subprocess.Popen) -> bool:
    """SIGKILL the group of a job no scan sees running (POSIX); False if refused.

    A process that forks a successor and exits is never in a pid snapshot, but a
    group signal reaches it; zombies ignore the signal, an empty group raises ESRCH.
    EPERM: the group still has members, none of which we may signal. macOS also
    answers EPERM while a member just killed is still exiting, so it counts only
    once it outlasts ``_KILL_GRACE_SECONDS``.
    """
    if os.name == "nt":
        return True
    deadline = time.monotonic() + _KILL_GRACE_SECONDS
    while True:
        if popen.returncode is not None and psutil.pid_exists(popen.pid):
            return True  # the shell's pid was reused, so our group has ended
        try:
            os.killpg(popen.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            if time.monotonic() < deadline:
                time.sleep(0.1)
                continue
            return False
        return True


def _wait_until_stopped(proc: BgProcess) -> bool:
    """Poll for up to ``_KILL_GRACE_SECONDS`` until no process of the job runs."""
    deadline = time.monotonic() + _KILL_GRACE_SECONDS
    while True:
        # The group scan runs outside the lock; only the record needs it.
        if not _still_running(proc.popen):
            with _LOCK:
                _record_exit(proc)
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)


def stop(process_id: str) -> str:
    """Terminate ``process_id`` and its process group.

    SIGTERM, then SIGKILL after ``_KILL_GRACE_SECONDS``, then up to the same time
    again for the exit, so a stop takes at most about twice the grace period (three
    times when its final SIGKILL is refused, or reaches a member no scan saw that
    is slow to exit). A running job is stopped as a whole
    group, ``nohup ... &`` children included; when members remain that it may not
    signal, the answer says so instead of "Stopped".
    A job that already finished is not signalled: processes of its group that are
    still running (a command left behind with ``nohup ... &``) are named instead,
    or stopped too when the agent could not ``kill`` them.
    """
    with _LOCK:
        proc = _PROCESSES.get(process_id)
        if proc is None:
            return f"No such background process: {process_id!r}."
        finished = proc.popen.poll() is not None
        if finished:
            _record_exit(proc)
        else:
            # The watcher's popen.wait() reaps without the lock, so a tiny PID-reuse
            # race remains (killpg on a recycled pid once the group is empty). On
            # Windows ``Popen.terminate()`` is a no-op on a dead handle; the wait
            # below polls, so a job that died first is answered at once.
            _kill_process_tree(proc.popen, forceful=False)

    if finished:
        # A command left behind on purpose (nohup ... &) is named, not killed.
        text = f"Process {process_id} already finished (code {proc.returncode})"
        survivors = _group_members(proc.popen)
        if not survivors:
            return f"{text}."
        if not proc.kill_refused:
            return (
                f"{text}, but processes it started are still running: pids "
                f"{', '.join(map(str, survivors))}. stop_process does not stop them; "
                "use kill <PID> if they should stop."
            )
        _kill_process_tree(proc.popen, forceful=False)

    def survivors_answer() -> str | None:
        survivors = _group_members(proc.popen)
        if not survivors:
            return None
        return (
            f"Could not stop background process {process_id} (name={proc.name!r}): "
            "processes of this job are still running after SIGKILL was attempted: "
            f"pids {', '.join(map(str, survivors))}."
        )

    if not _wait_until_stopped(proc):
        if _still_running(proc.popen):
            _kill_process_tree(proc.popen, forceful=True)
        if not _wait_until_stopped(proc) and (answer := survivors_answer()):
            return answer

    if not _kill_unseen_members(proc.popen):
        return (
            f"Could not stop background process {process_id} (name={proc.name!r}): "
            "its process group still has members it may not signal."
        )
    # A member that SIGKILL just reached keeps its memory and ports until the
    # kernel has torn it down. Nothing forks after a group SIGKILL, so a scan now
    # sees what is left; an empty group costs one killpg probe.
    if not _wait_until_stopped(proc) and (answer := survivors_answer()):
        return answer
    with _LOCK:
        _record_exit(proc)
        name = proc.name
    return f"Stopped background process {process_id} (name={name!r})."


def list_all(thread_id: str | None = None, *, include_all: bool = False) -> str:
    """List tracked background processes with live statuses.

    Scoped to the launching session (``thread_id``) unless ``include_all`` is set.
    """
    with _LOCK:
        all_procs = list(_PROCESSES.values())
        procs = (
            all_procs
            if include_all
            else [p for p in all_procs if p.origin_thread_id == thread_id]
        )
        if not procs:
            if all_procs and not include_all:
                return (
                    "No background processes in this session "
                    f"({len(all_procs)} in other sessions — pass all_threads=True to see them)."
                )
            return "No background processes tracked."
        lines = []
        now = time.time()
        for p in procs:
            _record_exit(p)
            p.last_checked_by_thread[thread_id] = now  # this thread observed it
            state = "RUNNING" if p.returncode is None else f"exited({p.returncode})"
            lines.append(
                f"  {p.process_id}  {state:12}  {_elapsed(p)}s  name={p.name!r}"
            )
        return f"{len(procs)} background process(es):\n" + "\n".join(lines)
