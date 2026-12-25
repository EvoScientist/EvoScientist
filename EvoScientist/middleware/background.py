"""``BackgroundExecutionMiddleware`` — background-process tools for the main agent.

Mirrors deepagents' ``AsyncSubAgentMiddleware`` shape (a middleware that owns a set of
tools). The tools are wrappers over :mod:`EvoScientist.background`, which holds the live,
process-level registry. They reuse the sandbox's ``validate_command`` so a background
launch cannot bypass the same safety checks as ``execute``.

Lifecycle mirror: each tool also writes a snapshot of the affected process(es) into the
``bg_processes`` thread-state channel (a merge-reducer dict keyed by ``process_id``,
modelled on deepagents' ``async_tasks``). The client detects a process exit by reading
that state through the gateway and polling ``gateway.get_process_status`` — the same
state-driven read path the async-task reader uses — so completion notifications work
across the CLI↔server process boundary. There is no in-process push: the daemon watcher
(``background._watch``) still records the exit in the registry, but nothing is enqueued
from it.

Naming: these manage OS *processes* (never "job" — that word is reserved-free; async
sub-agents are *tasks*, future cron is *schedules*).

This module intentionally does NOT use ``from __future__ import annotations``: the tools
inject ``ToolRuntime`` and return ``Command``, and ``StructuredTool`` inspects the raw
signature to wire the injected runtime — PEP 563 stringized annotations break that
detection (same reason as ``middleware/expert_async_subagent.py``).
"""

from pathlib import Path
from typing import Annotated, Any, NotRequired, TypedDict

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState
from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command

from .. import agent_shell, background, paths, sandbox
from ..backends import is_hitl_suppressed, prepare_sandbox_command


def _bg_processes_reducer(
    existing: "dict[str, BgProcessRecord] | None",
    update: "dict[str, BgProcessRecord]",
) -> "dict[str, BgProcessRecord]":
    """Merge per process, keeping a recorded exit over an older snapshot."""
    merged = dict(existing or {})
    for process_id, record in update.items():
        current = merged.get(process_id, {})
        if record.get("returncode") is None and (
            # A tool may have stored the exit after the notification consumer
            # read state. Its returncode must survive that stale input.
            current.get("returncode") is not None
            # A notice mark has no returncode, and an ``untracked`` mark built
            # from an older snapshot must not undo it.
            or (
                current.get("status") in background.EXIT_STATUSES
                and record.get("status") not in background.EXIT_STATUSES
            )
        ):
            continue
        merged[process_id] = record
    return merged


class BgProcessRecord(TypedDict, total=False):
    """One process's mirror in the ``bg_processes`` state channel."""

    process_id: str
    name: str
    command: str
    pid: int
    # "running" | terminal (success/error/interrupted) | "untracked" (written by
    # the client reader when no registry it can ask has the process). A notice
    # turn can set a terminal status without a returncode.
    status: str
    returncode: int | None
    started_at: str
    origin_thread_id: str | None


class BackgroundState(AgentState):
    """State extension registering the ``bg_processes`` channel + its merge reducer."""

    bg_processes: Annotated[
        NotRequired[dict[str, BgProcessRecord]], _bg_processes_reducer
    ]


def _origin_thread_id(runtime: ToolRuntime | None) -> str | None:
    """Best-effort current CLI thread_id, used to route the completion notification."""
    try:
        return (runtime.config or {}).get("configurable", {}).get("thread_id")
    except Exception:
        return None


def _bg_command(
    text: str,
    records: list[dict[str, Any] | None],
    runtime: ToolRuntime | None,
) -> "str | Command":
    """Return a ``Command`` carrying the tool message + a ``bg_processes`` state update.

    Falls back to the plain ``text`` string only when there is nothing to
    mirror (every record is ``None`` — e.g. an untracked process id). A
    missing ``tool_call_id`` is a caller bug and raises: in a real graph
    call the framework always provides one, and tests must reflect that
    contract instead of silently exercising a no-runtime fallback.
    """
    tool_call_id = getattr(runtime, "tool_call_id", None)
    valid = [r for r in records if r is not None]
    if not valid:
        return text
    if tool_call_id is None:
        raise RuntimeError(
            "_bg_command requires a tool_call_id (a ToolRuntime from a real "
            "graph tool call); nothing to attach the state update to."
        )
    return Command(
        update={
            "messages": [ToolMessage(text, tool_call_id=tool_call_id)],
            "bg_processes": {r["process_id"]: r for r in valid},
        }
    )


def _make_run_in_background(
    *,
    work_dir: str | Path,
    skills_dir: str | Path | None,
    dangerous: bool,
    guard_dangerous: bool = False,
    media_dir: str | Path | None = None,
):
    """Build the ``run_in_background`` tool bound to a work directory and sandbox policy.

    Processes start in ``work_dir``; ``/skills/...`` paths resolve through
    ``skills_dir`` first, and ``media_dir`` (set for a ``--mode=run`` folder)
    is reachable, as they are for ``execute``.

    ``dangerous`` is captured from ``cfg.dangerous_mode`` at assembly (the agent is
    rebuilt when config changes, so the captured value never goes stale).
    ``guard_dangerous`` is a construction-time floor for the dangerous-command
    check; on top of it, a run with HITL suppressed (``auto_mode`` or attended
    ``auto_approve``) is checked per call, as ``execute`` is in a run that
    never pauses (``CustomSandboxBackend.run_never_pauses``). The tool is the
    main agent's only, so no graph-level flag applies. A plain attended run
    relies on the interrupt + client policy instead.
    """
    # The same object the session's execute backend uses.
    session_sandbox = sandbox.for_session(
        work_dir, skills_dir, media_dir, dangerous=dangerous
    )

    @tool(parse_docstring=True)
    def run_in_background(
        command: str, name: str | None = None, runtime: ToolRuntime = None
    ) -> "str | Command":
        """Launch a long-running shell command in the background and return immediately.

        Use for unbounded or very long tasks (model training, large downloads, servers)
        that should not block the conversation. Output goes only to a log file: read it
        with check_process and stop the process with stop_process. For a command that
        finishes in seconds use execute, which returns its output directly; for a bounded
        command that just needs more time, use execute(..., timeout=N).

        Args:
            command: The shell command to run in the background.
            name: Optional short label to recognize the process later.
        """
        cwd = str(Path(work_dir).resolve())
        launcher = session_sandbox.state.launcher
        # The same preparation as execute's (shared helper): without the
        # sandbox, virtual paths resolve to the workspace and the text checks
        # run; on a sandboxed run, the command stays as written.
        command, error = prepare_sandbox_command(
            command,
            cwd,
            virtual_mode=not dangerous,
            dangerous=dangerous,
            guard_dangerous=guard_dangerous or is_hitl_suppressed(),
            skills_dir=skills_dir,
            media_dir=media_dir,
            sandbox_launcher=launcher,
        )
        if error:
            return error
        tid = _origin_thread_id(runtime)
        try:
            process_id = background.launch(
                command, cwd, name, origin_thread_id=tid, sandbox=session_sandbox
            )
        except (agent_shell.BashMissingError, sandbox.SandboxRefused) as exc:
            return str(exc)
        label = f" (name={name!r})" if name else ""
        # In dangerous mode and on a sandboxed run paths are real, so advertise
        # the real log path; otherwise `/.bg_processes/...` maps to the workspace.
        log_path = (
            f"{cwd}/.bg_processes/{process_id}.log"
            if dangerous or launcher is not None
            else f"/.bg_processes/{process_id}.log"
        )
        text = (
            f"Started background process {process_id}{label}. "
            f"Output -> {log_path}. "
            f"Poll with check_process('{process_id}'), stop with stop_process('{process_id}')."
        )
        record = background.state_record(process_id)
        if record is not None and record.get("status") != "running":
            # The process already exited (e.g. an invalid command that the
            # shell rejected at spawn). The mirrored record is terminal, so
            # the client reader will - correctly - never surface a
            # notification; report the exit here instead so the agent (and
            # the operator) actually learns the launch did not stick.
            text = (
                f"Background process {process_id}{label} exited immediately "
                f"(code {record.get('returncode')}). "
                f"Output -> {log_path}."
            )
        return _bg_command(text, [record], runtime)

    return run_in_background


@tool(parse_docstring=True)
def check_process(process_id: str, runtime: ToolRuntime = None) -> "str | Command":
    """Check a background process's status and recent output.

    Args:
        process_id: The id returned by run_in_background.
    """
    text, record = background.check(process_id, thread_id=_origin_thread_id(runtime))
    if record is not None or paths.SERVER_PROCESS:
        return _bg_command(text, [record], runtime)

    from ..EvoScientist import _ensure_config
    from ..langgraph_dev.manager import needs_langgraph_dev
    from ..langgraph_dev.sdk import (
        configured_langgraph_dev_url,
        langgraph_dev_headers,
    )
    from ..local_secret import HEADER, read_local_secret

    if not needs_langgraph_dev(_ensure_config(), backend="local"):
        return text

    secret = read_local_secret()
    if secret is None:
        return text

    import httpx

    try:
        response = httpx.get(
            f"{configured_langgraph_dev_url()}/api/bg_process_check",
            params={
                "process_id": process_id,
                "thread_id": _origin_thread_id(runtime) or "",
            },
            headers={**langgraph_dev_headers(), HEADER: secret},
            timeout=10.0,
            trust_env=False,
        )
    except httpx.ConnectError:
        return text
    if response.status_code in (403, 404):
        return text
    response.raise_for_status()
    data = response.json()
    if data["record"] is not None and data["record"].get("status") == "running":
        data["text"] += "\nThis process is owned by the dev server; stop it from there."
    return _bg_command(data["text"], [data["record"]], runtime)


@tool(parse_docstring=True)
def stop_process(process_id: str, runtime: ToolRuntime = None) -> "str | Command":
    """Stop (kill) a running background process and its child process group.

    Args:
        process_id: The id returned by run_in_background.
    """
    # Thread-scoped ownership (matches list_processes' default scoping): under
    # a shared server, one session's agent must not kill another
    # session's processes. Legacy records without an origin thread stay
    # stoppable; a caller without a resolvable thread id is treated as
    # legacy-owner too.
    caller_tid = _origin_thread_id(runtime)
    record = background.state_record(process_id)
    origin = (record or {}).get("origin_thread_id")
    if origin is not None and caller_tid is not None and origin != caller_tid:
        return (
            f"Background process {process_id} belongs to another session "
            f"({origin}); only its launching session can stop it."
        )
    text = background.stop(process_id)
    return _bg_command(text, [background.state_record(process_id)], runtime)


@tool(parse_docstring=True)
def list_processes(
    all_threads: bool = False, runtime: ToolRuntime = None
) -> "str | Command":
    """List background processes launched this session with their live statuses.

    Args:
        all_threads: List processes from every session, not just the current one.
    """
    tid = _origin_thread_id(runtime)
    text = background.list_all(tid, include_all=all_threads)
    return _bg_command(
        text, background.list_records(tid, include_all=all_threads), runtime
    )


class BackgroundExecutionMiddleware(AgentMiddleware):
    """Adds run_in_background / check_process / stop_process / list_processes.

    Modelled on ``AsyncSubAgentMiddleware``: exposes the tool set and declares the
    ``bg_processes`` state channel the tools write into. Attached to the main agent only
    (async sub-agents must not spawn local processes).
    """

    state_schema = BackgroundState

    def __init__(
        self,
        *,
        work_dir: str | Path,
        skills_dir: str | Path | None,
        dangerous: bool = False,
        guard_dangerous: bool = False,
        media_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.tools = [
            _make_run_in_background(
                work_dir=work_dir,
                skills_dir=skills_dir,
                dangerous=dangerous,
                guard_dangerous=guard_dangerous,
                media_dir=media_dir,
            ),
            check_process,
            stop_process,
            list_processes,
        ]
