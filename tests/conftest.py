"""Shared fixtures for EvoScientist tests."""

import errno
import ipaddress
import logging
import os
import shutil
import socket
import sys
import tempfile
from asyncio.proactor_events import BaseProactorEventLoop
from pathlib import Path

import pytest

_NONEXISTENT_DOTENV = str(Path(__file__).with_name(".pytest-dotenv-does-not-exist"))
_test_home: Path | None = None


def pytest_configure(config):
    """Point the home folder at an empty one before EvoScientist is imported.

    ``EvoScientist.paths`` resolves the data and config folders from it at
    import, so a fixture would act too late. ``XDG_CONFIG_HOME`` and
    ``EVOSCIENTIST_DATA_DIR`` would override it, so they go too, as does
    ``ZDOTDIR``, which moves listed start-up files out of it.
    """
    global _test_home
    if "EvoScientist" in sys.modules:
        raise pytest.UsageError(
            "EvoScientist was imported before tests/conftest.py could isolate "
            "the home folder; import it inside fixtures or tests instead"
        )
    _test_home = Path(tempfile.mkdtemp(prefix="evosci-test-home-"))
    os.environ["HOME"] = str(_test_home)
    os.environ["USERPROFILE"] = str(_test_home)
    for name in ("XDG_CONFIG_HOME", "EVOSCIENTIST_DATA_DIR", "ZDOTDIR"):
        os.environ.pop(name, None)
    # The shared Rich console takes its width from COLUMNS when it is created;
    # pin it so printed output wraps the same everywhere.
    os.environ["COLUMNS"] = "200"


def pytest_unconfigure(config):
    if _test_home is not None:
        shutil.rmtree(_test_home, ignore_errors=True)


_CLEARED_ENV_PREFIXES = ("EVOSCIENTIST_", "LANGCHAIN_", "LANGSMITH_")
_CLEARED_ENV_SUFFIXES = ("_API_KEY", "_BASE_URL")
_CLEARED_ENV_NAMES = frozenset(
    {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"}
    | {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}
)


def _cleared_env_name(name: str) -> bool:
    from EvoScientist.config.settings import _ENV_MAPPINGS

    return (
        name in _CLEARED_ENV_NAMES
        or name in _ENV_MAPPINGS.values()
        or name.upper().startswith(_CLEARED_ENV_PREFIXES)
        or name.upper().endswith(_CLEARED_ENV_SUFFIXES)
    )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """Start every test without the developer's provider, EvoScientist,
    tracing and proxy settings, and undo whatever it writes to the
    environment. Production code (``apply_config_to_env``, the ccproxy setup)
    assigns ``os.environ`` directly, which monkeypatch cannot undo.

    A hook, not a fixture: it restores after every fixture, monkeypatch
    included, has been torn down. Scoped fixtures must not set environment
    variables; the restore after each test removes them.
    """
    saved = dict(os.environ)
    for name in [name for name in os.environ if _cleared_env_name(name)]:
        del os.environ[name]
    # Child processes are out of the socket guard's reach: git, uv and pip
    # refuse the network at once instead of waiting out a timeout.
    os.environ.update(
        {"GIT_ALLOW_PROTOCOL": "file", "UV_OFFLINE": "1", "PIP_NO_INDEX": "1"}
    )
    try:
        return (yield)
    finally:
        for name in [name for name in os.environ if name not in saved]:
            del os.environ[name]
        for name, value in saved.items():
            if os.environ.get(name) != value:
                os.environ[name] = value


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Refuse every connection a test opens to another machine, and fail the
    test that tried; loopback stays open for the servers tests start.

    Nothing answers on the langgraph dev port either, as on CI: a developer's
    running server would otherwise serve the tests its threads and schedules.
    A refusal raises, or returns from ``connect_ex``, as a closed port would,
    so code that handles an offline network carries on.

    uvloop connects in C, past both patches; a test that installs it is not
    guarded.
    """
    from EvoScientist import update_check
    from EvoScientist.langgraph_dev.sdk import DEFAULT_LANGGRAPH_DEV_PORT

    attempts: list[str] = []
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_sock_connect = BaseProactorEventLoop.sock_connect

    def _refused(sock: socket.socket, address) -> bool:
        if sock.family not in (socket.AF_INET, socket.AF_INET6):
            return False
        host, port = str(address[0]), address[1]
        if not _is_loopback(host):
            attempts.append(f"{host}:{port}")
            return True
        return port == DEFAULT_LANGGRAPH_DEV_PORT

    def connect(sock, address):
        if _refused(sock, address):
            raise ConnectionRefusedError(errno.ECONNREFUSED, "refused by the tests")
        return real_connect(sock, address)

    def connect_ex(sock, address):
        if _refused(sock, address):
            return errno.ECONNREFUSED
        return real_connect_ex(sock, address)

    # Windows' default event loop connects through ConnectEx, never calling
    # socket.connect, so async clients are checked here instead.
    async def sock_connect(loop, sock, address):
        if _refused(sock, address):
            raise ConnectionRefusedError(errno.ECONNREFUSED, "refused by the tests")
        return await real_sock_connect(loop, sock, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(BaseProactorEventLoop, "sock_connect", sock_connect)
    # The TUI and CLI check PyPI for a newer release at start.
    monkeypatch.setattr(update_check, "is_update_available", lambda: (False, None))
    yield
    assert not attempts, f"the test tried to reach the network: {attempts}"


@pytest.fixture
def langgraph_api_env(monkeypatch):
    """Read when langgraph-api's config is first imported, as in the server."""

    for name, value in {
        "LANGGRAPH_RUNTIME_EDITION": "inmem",
        "REDIS_URI": "fake",
        "DATABASE_URI": ":memory:",
        "MIGRATIONS_PATH": "__inmem",
    }.items():
        monkeypatch.setenv(name, value)
    # Importing langgraph-api's logging sets the root logger's level.
    root = logging.getLogger()
    level = root.level
    yield
    root.setLevel(level)


@pytest.fixture
def sample_tool_call():
    """A minimal tool call dict."""
    return {"id": "tc_001", "name": "execute", "args": {"command": "ls -la"}}


@pytest.fixture
def sample_tool_result():
    """A minimal tool result dict."""
    return {
        "id": "tc_001",
        "name": "execute",
        "content": "[OK] file1.py file2.py",
        "success": True,
    }


@pytest.fixture
def sample_events():
    """A sequence of stream event dicts covering common types."""
    return [
        {"type": "thinking", "content": "Let me think..."},
        {"type": "text", "content": "Here is the answer."},
        {
            "type": "tool_call",
            "id": "tc_001",
            "name": "execute",
            "args": {"command": "ls"},
        },
        {
            "type": "tool_result",
            "id": "tc_001",
            "name": "execute",
            "content": "[OK] done",
            "success": True,
        },
        {
            "type": "subagent_start",
            "name": "research-agent",
            "description": "Find papers",
            "instance_id": "task:research",
            "tool_call_id": "tc_task_001",
        },
        {
            "type": "subagent_tool_call",
            "subagent": "research-agent",
            "instance_id": "task:research",
            "name": "tavily_search",
            "args": {"query": "test"},
            "id": "tc_sa_001",
        },
        {
            "type": "subagent_tool_result",
            "subagent": "research-agent",
            "instance_id": "task:research",
            "name": "tavily_search",
            "content": "Results...",
            "success": True,
            "id": "tc_sa_001",
        },
        {
            "type": "subagent_end",
            "name": "research-agent",
            "instance_id": "task:research",
        },
        {"type": "done", "response": "Here is the answer."},
    ]


@pytest.fixture
def tmp_workspace(tmp_path):
    """Provide a temporary workspace directory path."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    return str(ws)


@pytest.fixture(autouse=True)
def _fresh_langgraph_dev_state(monkeypatch):
    """Start every test with no server handle and no drift recorded.

    ``langgraph_dev.manager`` keeps the server it started and what it found
    in module globals; a test that leaves one set (a fake ``Popen`` among
    them) changes what the next test's ``ensure_server`` does.
    """
    from EvoScientist.langgraph_dev import manager, sdk

    monkeypatch.setattr(sdk, "_SERVED_URL", None)
    for name, value in {
        "_PROCESS": None,
        "SERVER_UNAVAILABLE": False,
        "SERVER_UNAVAILABLE_REASON": None,
        "OLDER_SERVER": None,
        "CCPROXY_MISSING": None,
        "CONFIG_DRIFT_SINCE_LAUNCH": False,
        "AGENT_SHELL_DRIFT": None,
        "SERVER_EXPOSURE": None,
        "_ASYNC_SUBAGENTS_AVAILABLE": False,
        "_LOG_OFFSET_AT_START": 0,
    }.items():
        monkeypatch.setattr(manager, name, value)


@pytest.fixture(autouse=True)
def _sandbox_off(monkeypatch):
    """Every test starts with the sandbox off: no launcher is listed, and the
    per-process launcher, session and known-folder caches, and the record of
    where shared writable folders first led, are empty before and after it,
    so one test's state never reaches the next on the same worker. The
    ``sandboxed`` fixture turns it on."""
    from EvoScientist import sandbox
    from EvoScientist.sandbox import launcher, scope

    def clear():
        launcher._picked.cache_clear()
        sandbox._session_sandbox.cache_clear()
        sandbox._first_place.clear()
        scope._known_folder.cache_clear()

    clear()
    monkeypatch.setattr(launcher, "LAUNCHERS", {})
    yield
    clear()


_read_consent = None


@pytest.fixture(autouse=True)
def _consented(monkeypatch):
    """Every test runs with the user's consent to unattended runs without a
    sandbox (every test runs without one), so runs that never pause run
    their commands. The ``unattended_consent`` fixture sets another answer."""
    global _read_consent
    from EvoScientist.sandbox import consent

    _read_consent = consent.read
    monkeypatch.setattr(consent, "read", lambda: consent.Consent.YES)


@pytest.fixture
def unattended_consent(monkeypatch):
    """Set the consent: a :class:`~EvoScientist.sandbox.consent.Consent`, or
    ``"file"`` to read it from config.yaml as EvoScientist does."""
    from EvoScientist.sandbox import consent

    def answer(value):
        read = _read_consent if value == "file" else (lambda: value)
        monkeypatch.setattr(consent, "read", read)

    return answer


@pytest.fixture
def sandboxed(monkeypatch, tmp_path):
    """A sandboxed run: the sandbox is on with a stand-in launcher that
    records each command and runs nothing in its place (see ``StandIn``).
    Returns the launcher."""
    from tests.fakes.sandbox import StandIn, fresh_sandbox, use_launcher

    fresh = fresh_sandbox(monkeypatch, tmp_path)
    next(fresh)
    yield use_launcher(monkeypatch, StandIn())
    next(fresh, None)


@pytest.fixture(autouse=True)
def _quickjs_snapshots_without_diffs(monkeypatch):
    """Store every QuickJS snapshot whole, as ``encode_snapshot`` itself does
    when a diff would not pay off. Diffing it against the previous turn's
    costs seconds per turn of a real graph, and no test reads the diff."""
    from langchain_quickjs import _snapshot, middleware

    monkeypatch.setattr(
        middleware,
        "encode_snapshot",
        lambda payload, prior: (_snapshot.SNAP, payload),
    )


@pytest.fixture(autouse=True)
def _no_health_server(monkeypatch):
    """Channel runners start no health server unless a test asks for a port.

    The default binds ``0.0.0.0:8080``: open to the LAN while tests run, and
    shared by every test that starts a runner at the same time.
    """
    from EvoScientist.channels.channel_manager import ChannelManager

    monkeypatch.setitem(ChannelManager.__init__.__kwdefaults__, "health_port", 0)


@pytest.fixture(autouse=True)
def _restore_logging_setup():
    """Put back what the CLI and standalone logging setups change: the capped
    logger levels and the root handlers' formatters (pytest's log capture
    handlers are root handlers too, and live for the whole run)."""
    from EvoScientist.channels.logging_caps import CREDENTIAL_URL_LOGGERS

    names = ("langchain_google_genai._function_utils", *CREDENTIAL_URL_LOGGERS)
    levels = {name: logging.getLogger(name).level for name in names}
    formatters = [(h, h.formatter) for h in logging.getLogger().handlers]
    yield
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)
    for handler, formatter in formatters:
        handler.setFormatter(formatter)


@pytest.fixture(autouse=True)
def _fresh_secret_registry(monkeypatch):
    """Building a channel registers its secrets for the whole process."""
    from EvoScientist.channels import logging_caps

    monkeypatch.setattr(logging_caps, "_registry", logging_caps._SecretRegistry())


@pytest.fixture(autouse=True)
def _fresh_process_workspace():
    """``process_workspace()`` and ``process_session_dirs()`` are read once
    per process; tests change env/cwd."""
    from EvoScientist.paths import process_session_dirs, process_workspace

    for cached in (process_workspace, process_session_dirs):
        cached.cache_clear()
    yield
    for cached in (process_workspace, process_session_dirs):
        cached.cache_clear()


@pytest.fixture
def tiny_graph():
    """A function returning a new small compiled graph, as graph builders do."""

    def build(*_args, **_kwargs):
        from typing import TypedDict

        from langgraph.graph import StateGraph

        class State(TypedDict):
            x: int

        builder = StateGraph(State)
        builder.add_node("n", lambda state: state)
        builder.set_entry_point("n")
        return builder.compile()

    return build


@pytest.fixture
def no_mcp(monkeypatch):
    """For tests that build the real agent: it would load the user's MCP servers,
    which cannot start inside a running loop. Opt in with ``usefixtures``."""
    monkeypatch.setattr(
        "EvoScientist.EvoScientist._load_mcp_tools_cached", lambda *a, **k: {}
    )


@pytest.fixture
def workspace(tmp_path):
    """A ``Workspace`` rooted at a fresh temporary folder."""
    from EvoScientist.paths import Workspace

    root = tmp_path / "ws"
    root.mkdir()
    return Workspace(root)


@pytest.fixture
def runtime_paths():
    """The server's files (``langgraph_dev.manager.RUNTIME``), in the
    test's server home, created: ``_isolate_user_dirs`` points
    ``paths.SERVER_HOME`` at a fresh folder, and the files follow it."""
    from EvoScientist.langgraph_dev import manager, server_home

    server_home.ensure_server_home()
    return manager.RUNTIME


@pytest.fixture(autouse=True)
def _isolate_dotenv(monkeypatch):
    """Keep the developer's real .env out of the test environment.

    ``get_effective_config`` merges the cwd .env into ``os.environ``, which
    would leak into every later test; a nonexistent path makes it a no-op.
    """
    monkeypatch.setattr(
        "EvoScientist.config.settings.find_dotenv",
        lambda *args, **kwargs: _NONEXISTENT_DOTENV,
    )


@pytest.fixture(autouse=True)
def _isolate_user_dirs(tmp_path_factory, monkeypatch):
    """Keep the developer's real data and config folders out of every test.

    Both are read once at import (``paths.DATA_DIR``, ``paths.CONFIG_DIR``), so
    setting ``EVOSCIENTIST_DATA_DIR`` or ``XDG_CONFIG_HOME`` in a test does not
    move them; point them, and the copies taken at import, at fresh folders.
    """
    from EvoScientist import paths, update_check
    from EvoScientist.cli import tui_interactive
    from EvoScientist.mcp import client as mcp_client

    # mktemp() lists the whole base folder, which gains a folder every test.
    users = tmp_path_factory.getbasetemp() / "users"
    users.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=users))
    data_dir = root / ".evoscientist"
    config_dir = root / "config" / "evoscientist"
    monkeypatch.setattr(paths, "DATA_DIR", data_dir)
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", data_dir / "skills")
    monkeypatch.setattr(paths, "GLOBAL_MEMORIES_DIR", data_dir / "memories")
    monkeypatch.setattr(paths, "MEMORIES_DIR", data_dir / "memories")
    monkeypatch.setattr(paths, "SERVER_HOME", data_dir / "server")
    # Where an older release kept the server's record.
    from EvoScientist.langgraph_dev import manager

    monkeypatch.setattr(manager, "OLDER_RUNTIME_DIR", root / "older-runtime")
    monkeypatch.setattr(tui_interactive, "DATA_DIR", data_dir)
    monkeypatch.setattr(paths, "CONFIG_DIR", config_dir)
    monkeypatch.setattr(mcp_client, "USER_CONFIG_DIR", config_dir)
    monkeypatch.setattr(mcp_client, "USER_MCP_CONFIG", config_dir / "mcp.yaml")
    monkeypatch.setattr(update_check, "CACHE_DIR", config_dir)
    monkeypatch.setattr(update_check, "CACHE_FILE", config_dir / "latest_version.json")


@pytest.fixture(autouse=True)
def _fresh_stream_cancel(monkeypatch):
    """Stop requests live in one process-wide registry. A stop left on the
    default scope (the TUI's stop key sends one) would end a later test's
    turn before it streams, since only a turn without its own state clears
    it on start."""
    from EvoScientist.stream import display

    default = display._StreamCancelEvent()
    monkeypatch.setattr(
        display,
        "_stream_cancel_events",
        {display._DEFAULT_STREAM_CANCEL_SCOPE: default},
    )
    monkeypatch.setattr(display, "_stream_cancel_handles", {})


@pytest.fixture(autouse=True)
def _fresh_env_origins(monkeypatch):
    """Where this process's configuration variables came from is recorded in
    one dict; what one test records (a flag's, say) would change what the
    server gets and the drift fingerprint in later tests."""
    from EvoScientist.config import settings

    monkeypatch.setattr(settings, "_ENV_ORIGINS", {})
    monkeypatch.setattr(settings, "_USER_ENV", {})


def _drop_active_config() -> None:
    evosci = sys.modules.get("EvoScientist.EvoScientist")
    if evosci is not None:
        evosci._config = None


@pytest.fixture(autouse=True)
def _fresh_active_config():
    """``current_config`` caches the config it reads as the process's active
    one, which a later test's model would otherwise be built from. It is
    dropped before and after each test; until a test imports the module there
    is nothing cached."""
    _drop_active_config()
    yield
    _drop_active_config()


@pytest.fixture(autouse=True)
def _restore_console_stream(monkeypatch):
    """The CLI points the shared console at stderr (stream-json, ``deploy
    --json``), and reading ``console.file`` back yields the running test's
    captured stream: either would stay for every later test in the worker,
    whose CLI output then goes missing."""
    from EvoScientist.stream.console import console

    monkeypatch.setattr(console, "_file", console._file)
    monkeypatch.setattr(console, "stderr", console.stderr)


@pytest.fixture(autouse=True)
def _no_registration(monkeypatch):
    """Clients register their project with the server they use; tests that
    fake a running server would otherwise send the request. A test of the
    registration itself imports ``register_folder`` at module level."""
    from EvoScientist.langgraph_dev import registration

    monkeypatch.setattr(
        registration, "register_folder", lambda *_a, **_k: registration.ServerExposure()
    )


@pytest.fixture(autouse=True)
def _fresh_dotenv_record(monkeypatch):
    """The ``.env`` keys a merge warned about are per test."""
    from EvoScientist.config import settings

    monkeypatch.setattr(settings, "_DOTENV_IGNORED", set())


@pytest.fixture(autouse=True)
def _fresh_registry(monkeypatch):
    """Each test reads the project registry from its own data folder,
    registers projects with a lock of its own event loop, and starts with no
    threads restored and no project set up."""
    import sys

    module = sys.modules.get("EvoScientist.langgraph_dev.registry")
    if module is not None:
        monkeypatch.setattr(module, "REGISTRY", module.Registry())
    module = sys.modules.get("EvoScientist.langgraph_dev.workspace_setup")
    if module is not None:
        monkeypatch.setattr(module, "_lock", None)
        monkeypatch.setattr(module, "_warm_lock", None)
        monkeypatch.setattr(module, "SET_UP", set())
    module = sys.modules.get("EvoScientist.sessions")
    if module is not None:
        monkeypatch.setattr(module, "RESTORED_WORKSPACES", set())


@pytest.fixture
def no_workspace_setup(monkeypatch):
    """Start the custom app without setting the registered projects up: that
    needs the runtime's store, which only ``runtime_store`` provides."""
    from EvoScientist.langgraph_dev import workspace_setup

    async def skip():
        return None

    monkeypatch.setattr(workspace_setup, "set_up_at_start", skip)


@pytest.fixture
def runtime_store(langgraph_api_env, monkeypatch):
    """The in-memory runtime's store, empty, with every served graph registered."""
    import langgraph_api.graph as lg_graph
    from langgraph_runtime_inmem.database import GLOBAL_STORE

    from EvoScientist.langgraph_dev.assistants import served_graph_ids
    from EvoScientist.langgraph_dev.legacy_import import IMPORTED_KEY

    for graph_id in served_graph_ids():
        monkeypatch.setitem(lg_graph.GRAPHS, graph_id, object())
    monkeypatch.setitem(GLOBAL_STORE, IMPORTED_KEY, {})
    tables = ("assistants", "assistant_versions", "threads", "runs", "crons")
    saved = {key: list(GLOBAL_STORE.get(key, [])) for key in tables}
    for key in tables:
        GLOBAL_STORE[key] = []
    yield GLOBAL_STORE
    GLOBAL_STORE.update(saved)


@pytest.fixture(autouse=True)
def _no_agent_python_probe(monkeypatch):
    """Keep the agent-shell python decision away from the real machine.

    It is cached per process and, unstubbed, any test that builds a backend,
    launches a background job or starts a server would run a real ``python``
    probe against the developer's PATH (or a test's faked ``subprocess`` /
    ``shutil.which``) and read the real research environment. Pinned to "no
    python, no environment"; ``tests/test_setup_research_env.py`` restores
    the real functions for its own tests.
    """
    from EvoScientist.setup import research_env

    monkeypatch.setattr(research_env, "_agent_python", lambda: (None, None))


@pytest.fixture(autouse=True)
def _no_uv_probes(monkeypatch):
    """Keep uv lookups away from the real machine: no ``uv ... --help`` run
    (a test's faked ``subprocess`` would record it), and no uv recorded in
    the developer's data dir, only ``uv`` on PATH (a test's faked
    ``shutil.which``). ``tests/test_uv_tool.py`` tests the real functions."""
    import shutil

    from EvoScientist import uv_tool

    monkeypatch.setattr(uv_tool, "_knows_system_certs", lambda uv: True)
    monkeypatch.setattr(uv_tool, "find_uv", lambda: shutil.which("uv"))


@pytest.fixture(autouse=True)
def _no_agent_bash(monkeypatch):
    """Keep the agent-shell bash decision away from the real machine.

    It is cached per process and reads ``tools/git.json`` from the real data
    dir, so on a Windows developer machine every ``execute`` test would run in
    that Git Bash. Pinned to "no bash" (``cmd.exe`` on Windows, ``/bin/sh``
    elsewhere); ``tests/test_agent_shell.py`` opts into a real bash. The setup
    hint leaves out the Git Bash part, so hint tests read the same on every
    OS, and its once-per-process log is silenced
    (``tests/test_setup_research_env.py`` restores it).
    """
    from EvoScientist import agent_shell

    monkeypatch.setattr(agent_shell, "agent_bash", lambda: None)
    monkeypatch.setattr(agent_shell, "_bash_missing", lambda: False)
    monkeypatch.setattr(agent_shell, "log_setup_hint", lambda: None)


@pytest.fixture
def no_git(tmp_path, monkeypatch):
    """Run as if git were not installed.

    ``EvoScientist.git_cli.subprocess.run`` is the process-wide
    ``subprocess.run``, so the fake asserts the command is git: a test must not
    pass because some other subprocess call failed. ``DATA_DIR`` points at an
    empty dir, so on Windows the retry with a recorded PortableGit finds none
    instead of changing this process's ``PATH``.
    """
    from unittest.mock import patch

    from EvoScientist import paths

    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "no-git-data")

    def fake_run(argv, *args, **kwargs):
        assert argv[0] == "git", f"unexpected subprocess.run call: {argv!r}"
        raise FileNotFoundError(2, "No such file or directory", "git")

    with patch("EvoScientist.git_cli.subprocess.run", side_effect=fake_run):
        yield
