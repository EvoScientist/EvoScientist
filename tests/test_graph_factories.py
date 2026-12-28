"""The served graphs are built per project and run folder, and kept."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import FIRST_COMPLETED, wait
from types import SimpleNamespace

import pytest

from EvoScientist import paths
from EvoScientist.langgraph_dev import factories
from EvoScientist.langgraph_dev.assistants import served_graph_ids
from EvoScientist.langgraph_dev.factories import GraphCache
from EvoScientist.mcp.tool_cache import ToolCache
from EvoScientist.paths import SessionDirs, Workspace


@pytest.fixture
def builds(monkeypatch):
    """Record each build as ``(graph_id, dirs)`` and return a fresh object."""
    calls: list[tuple[str, SessionDirs]] = []

    def build(graph_id, dirs):
        calls.append((graph_id, dirs))
        return object()

    monkeypatch.setattr(factories, "_build", build)
    return calls


def test_graph_cache_builds_a_project_graph_once(builds, tmp_path):
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    assert graphs.get("EvoScientist", dirs) is graphs.get("EvoScientist", dirs)
    assert builds == [("EvoScientist", dirs)]


def test_graph_cache_shares_root_graphs_across_run_folders(builds, tmp_path):
    """Scheduled tasks and memory workers work in the root, whichever run
    folder the access comes from."""
    workspace = Workspace(tmp_path)
    graphs = GraphCache()
    first = graphs.get("scheduler", SessionDirs(workspace, workspace.runs_dir / "a"))
    second = graphs.get("scheduler", SessionDirs(workspace, workspace.runs_dir / "b"))
    assert first is second
    assert builds == [("scheduler", SessionDirs(workspace))]


def test_graph_cache_builds_folder_graphs_per_run_folder(builds, tmp_path):
    workspace = Workspace(tmp_path)
    graphs = GraphCache()
    run_a = SessionDirs(workspace, workspace.runs_dir / "a")
    run_b = SessionDirs(workspace, workspace.runs_dir / "b")
    assert graphs.get("writing-agent", run_a) is not graphs.get("writing-agent", run_b)
    assert builds == [("writing-agent", run_a), ("writing-agent", run_b)]


def test_graph_cache_drops_least_recently_used_run_folder_graphs(
    builds, monkeypatch, tmp_path
):
    """Project graphs stay; run-folder graphs past the cap are rebuilt."""
    monkeypatch.setattr(GraphCache, "RUN_FOLDER_GRAPHS", 2)
    workspace = Workspace(tmp_path)
    graphs = GraphCache()
    run_a, run_b, run_c = (
        SessionDirs(workspace, workspace.runs_dir / name) for name in "abc"
    )
    project = graphs.get("scheduler", run_a)
    graphs.get("writing-agent", run_a)
    graphs.get("writing-agent", run_b)
    graphs.get("writing-agent", run_a)
    graphs.get("writing-agent", run_c)
    builds.clear()

    graphs.get("writing-agent", run_a)
    graphs.get("writing-agent", run_b)
    assert graphs.get("scheduler", run_c) is project
    assert builds == [("writing-agent", run_b)]


def test_graph_cache_builds_one_graph_at_a_time(monkeypatch, tmp_path):
    """Builds share process-wide state, so concurrent accesses never overlap
    them, and the same graph is not built twice."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    active, overlapped, calls = [0], [False], []
    guard = threading.Lock()

    def build(graph_id, dirs):
        with guard:
            active[0] += 1
            overlapped[0] |= active[0] > 1
            calls.append(graph_id)
        time.sleep(0.05)
        with guard:
            active[0] -= 1
        return object()

    monkeypatch.setattr(factories, "_build", build)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                lambda g: graphs.get(g, dirs), ["EvoScientist"] * 2 + ["scheduler"] * 2
            )
        )
    assert not overlapped[0]
    assert sorted(calls) == ["EvoScientist", "scheduler"]


def test_every_served_graph_has_a_builder():
    assert set(factories.BUILDERS) == set(served_graph_ids())


def test_built_graphs_filter_their_checkpoint_reads(monkeypatch, tmp_path, tiny_graph):
    """Every graph gets the ``__class__`` swap, and the subclass survives
    ``Pregel.copy(update=...)`` - the call langgraph-api makes in ``get_graph``
    before yielding the graph to endpoint handlers."""
    from EvoScientist.langgraph_dev.main_graph import _EvoFilteredGraph

    monkeypatch.setitem(factories.BUILDERS, "EvoScientist", tiny_graph)
    graph = factories._build("EvoScientist", SessionDirs(Workspace(tmp_path)))
    assert isinstance(graph, _EvoFilteredGraph)
    assert isinstance(graph.copy(update={}), _EvoFilteredGraph)


def test_build_refuses_what_is_not_a_compiled_graph(monkeypatch, tmp_path):
    """Its checkpoint reads could not be filtered."""
    monkeypatch.setitem(factories.BUILDERS, "EvoScientist", lambda _dirs: object())
    with pytest.raises(TypeError, match="EvoScientist"):
        factories._build("EvoScientist", SessionDirs(Workspace(tmp_path)))


def test_build_failure_names_the_graph(monkeypatch, tmp_path):
    def fail(_dirs):
        raise ValueError("bad yaml")

    monkeypatch.setitem(factories.BUILDERS, "scheduler", fail)
    with pytest.raises(RuntimeError, match=r"'scheduler' failed to build.*bad yaml"):
        factories._build("scheduler", SessionDirs(Workspace(tmp_path)))


# ---------------------------------------------------------------------------
# mcp.yaml edits drop the cached graphs
# ---------------------------------------------------------------------------


def _mcp_yaml():
    """The mcp.yaml the server reads (its config folder, isolated per test)."""
    from EvoScientist.mcp import client as mcp_client

    return mcp_client.USER_MCP_CONFIG


def _write_mcp_yaml_bytes(data: bytes, tick: int):
    """Write *data* with an mtime of *tick* seconds, so consecutive writes
    differ in modification time however coarse the filesystem's clock is."""
    import os

    path = _mcp_yaml()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, ns=(tick * 10**9, tick * 10**9))
    return path


def _write_mcp_yaml(text: str, tick: int):
    return _write_mcp_yaml_bytes(text.encode("utf-8"), tick)


def test_graph_cache_rebuilds_after_an_mcp_yaml_edit(builds, tmp_path):
    """An edit applies to the next access: the cached graph is dropped and
    the next ``get`` builds again with the new file's tools."""
    _write_mcp_yaml("servers: {}\n", 1)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    first = graphs.get("EvoScientist", dirs)
    _write_mcp_yaml("servers: {fs: {}}\n", 2)
    assert graphs.get("EvoScientist", dirs) is not first
    assert builds == [("EvoScientist", dirs), ("EvoScientist", dirs)]


def test_graph_cache_keeps_graphs_while_mcp_yaml_is_unchanged(builds, tmp_path):
    _write_mcp_yaml("servers: {}\n", 1)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    graph = graphs.get("EvoScientist", dirs)
    assert graphs.get("EvoScientist", dirs) is graph
    assert builds == [("EvoScientist", dirs)]


def test_graph_cache_rebuilds_lazily_after_an_edit(builds, tmp_path):
    """A project not accessed since the edit is not rebuilt."""
    _write_mcp_yaml("servers: {}\n", 1)
    graphs = GraphCache()
    a = SessionDirs(Workspace(tmp_path / "a"))
    b = SessionDirs(Workspace(tmp_path / "b"))
    graphs.get("EvoScientist", a)
    graphs.get("EvoScientist", b)
    _write_mcp_yaml("servers: {fs: {}}\n", 2)
    builds.clear()
    graphs.get("EvoScientist", a)
    assert builds == [("EvoScientist", a)]


def test_graph_cache_drops_run_folder_graphs_on_an_edit(builds, tmp_path):
    workspace = Workspace(tmp_path)
    _write_mcp_yaml("servers: {}\n", 1)
    graphs = GraphCache()
    run_a = SessionDirs(workspace, workspace.runs_dir / "a")
    graphs.get("writing-agent", run_a)
    _write_mcp_yaml("servers: {fs: {}}\n", 2)
    builds.clear()
    graphs.get("writing-agent", run_a)
    assert builds == [("writing-agent", run_a)]


def test_graph_cache_catches_a_same_size_edit(builds, tmp_path):
    """An edit that keeps the file's size is caught by the modification
    time, and the content digest then tells it from a bare touch."""
    _write_mcp_yaml("servers: {fs: 1}\n", 1)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    first = graphs.get("EvoScientist", dirs)
    _write_mcp_yaml("servers: {fs: 2}\n", 2)
    assert graphs.get("EvoScientist", dirs) is not first


def test_graph_cache_keeps_graphs_while_mcp_yaml_does_not_parse(builds, tmp_path):
    """An mcp.yaml that does not parse keeps the graphs the server has
    (rebuilding would read it as ``{}`` and drop every MCP tool); once the
    file parses, the next access rebuilds."""
    _write_mcp_yaml("servers: {}\n", 1)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    first = graphs.get("EvoScientist", dirs)
    _write_mcp_yaml("servers: [unclosed\n", 2)
    assert graphs.get("EvoScientist", dirs) is first
    _write_mcp_yaml("servers: {fs: {}}\n", 3)
    assert graphs.get("EvoScientist", dirs) is not first


def test_graph_cache_keeps_graphs_for_utf16_mcp_yaml(builds, tmp_path):
    """A PowerShell UTF-16 edit is broken to the UTF-8 loader, so it must not
    drop the working graphs. A later UTF-8 edit still rebuilds them."""
    _write_mcp_yaml("servers: {}\n", 1)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    first = graphs.get("EvoScientist", dirs)
    utf16 = b"\xff\xfe" + "servers: {fs: {}}\n".encode("utf-16le")
    _write_mcp_yaml_bytes(utf16, 2)
    assert graphs.get("EvoScientist", dirs) is first
    _write_mcp_yaml("servers: {fs: {}}\n", 3)
    assert graphs.get("EvoScientist", dirs) is not first


def test_graph_cache_rebuilds_when_mcp_yaml_is_removed(builds, tmp_path):
    """Removing the file drops the MCP tools too."""
    path = _write_mcp_yaml("servers: {}\n", 1)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    first = graphs.get("EvoScientist", dirs)
    path.unlink()
    assert graphs.get("EvoScientist", dirs) is not first


def test_graph_cache_edit_during_a_build_is_not_cached(builds, monkeypatch, tmp_path):
    """A build that reads the file before an edit must not be cached under
    the edit's stamp: it is returned to its access but the next access
    builds again."""
    _write_mcp_yaml("servers: {}\n", 1)

    def build_during_edit(graph_id, dirs):
        _write_mcp_yaml("servers: {fs: {}}\n", 2)
        builds.append((graph_id, dirs))
        return object()

    monkeypatch.setattr(factories, "_build", build_during_edit)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    graphs.get("EvoScientist", dirs)
    builds.clear()
    graphs.get("EvoScientist", dirs)
    assert builds == [("EvoScientist", dirs)]


@pytest.mark.parametrize("broken_yaml", ["servers: [unclosed\n", "servers\n"])
def test_graph_cache_caches_a_first_build_on_broken_mcp_yaml(
    builds, tmp_path, broken_yaml
):
    """A graph first built while ``mcp.yaml`` is broken binds the empty MCP
    config and is cached under the broken file's digest, so the second access
    does not rebuild. Fixing the file changes the digest and rebuilds."""
    _write_mcp_yaml(broken_yaml, 1)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    first = graphs.get("EvoScientist", dirs)
    assert graphs.get("EvoScientist", dirs) is first
    assert builds == [("EvoScientist", dirs)]
    _write_mcp_yaml("servers: {}\n", 2)
    assert graphs.get("EvoScientist", dirs) is not first


def test_graph_cache_restore_during_a_build_is_not_cached(
    builds, monkeypatch, tmp_path
):
    """A broken edit restored before the build ends still leaves it unknown
    which bytes the build read. The graph is served but not cached."""
    _write_mcp_yaml("servers: {}\n", 1)

    def build_during_restore(graph_id, dirs):
        _write_mcp_yaml("servers: [unclosed\n", 2)
        _write_mcp_yaml("servers: {}\n", 3)
        builds.append((graph_id, dirs))
        return object()

    monkeypatch.setattr(factories, "_build", build_during_restore)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    restored = graphs.get("EvoScientist", dirs)
    builds.clear()
    assert graphs.get("EvoScientist", dirs) is not restored
    assert builds == [("EvoScientist", dirs)]


@pytest.mark.parametrize("cause", ["edit", "MCP server recovered"])
def test_graph_cache_invalidation_during_a_build_is_not_cached(
    builds, monkeypatch, tmp_path, cause
):
    """A concurrent access can observe an ``mcp.yaml`` edit first and
    invalidate the cache itself: the overlapping build's closing file check
    then sees no change, so only the generation says its result is stale."""
    _write_mcp_yaml("servers: {}\n", 1)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    graphs.get("EvoScientist", dirs)

    def build_during_invalidation(graph_id, build_dirs):
        if cause == "edit":
            _write_mcp_yaml("servers: {fs: {}}\n", 2)
        else:
            monkeypatch.setattr(ToolCache, "version", object())
        graphs._drop_graphs_if_mcp_yaml_changed()
        builds.append((graph_id, build_dirs))
        return object()

    monkeypatch.setattr(factories, "_build", build_during_invalidation)
    other = SessionDirs(Workspace(tmp_path / "other"))
    stale = graphs.get("EvoScientist", other)
    builds.clear()
    assert graphs.get("EvoScientist", other) is not stale
    assert builds == [("EvoScientist", other)]


# ---------------------------------------------------------------------------
# MCP servers that failed to load are retried
# ---------------------------------------------------------------------------


@pytest.fixture
def mcp(monkeypatch):
    """A graph cache and the MCP servers behind it. A main graph is the tools it
    was built with; other graphs load none.

    ``answers`` maps a server's address to its tools, or to an async function that
    returns them or the error it fails with; ``tried`` lists the attempts,
    ``built`` the builds, ``now`` is the clock. ``hang`` is an answer that comes
    once ``release`` is set; ``ended`` tells that such a server has stopped.
    """
    import EvoScientist.EvoScientist as agent
    from EvoScientist.mcp import client, tool_cache
    from EvoScientist.runtime import AsyncRuntime

    mcp = SimpleNamespace(
        graphs=GraphCache(), answers={}, tried=[], built=[], retries=[], now=0.0
    )
    mcp.hanging, mcp.release, mcp.ended = (threading.Event() for _ in range(3))
    spawn = AsyncRuntime.spawn

    async def list_tools(name, connection):
        address = connection.get("url", name).rpartition("/")[2]
        mcp.tried.append(address)
        answer = mcp.answers[address]
        if callable(answer):
            answer = await answer()
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def hang():
        mcp.hanging.set()
        try:
            while not mcp.release.is_set():
                await asyncio.sleep(0.01)
        finally:
            await asyncio.sleep(0.1)  # a process takes a while to stop
            mcp.ended.set()
        return ["late_tool"]

    def build(graph_id, _dirs):
        mcp.built.append(graph_id)
        main = graph_id == "EvoScientist"
        return agent._load_mcp_tools_cached() if main else object()

    def record(runtime, factory, *, name):
        mcp.retries.append(spawn(runtime, factory, name=name))
        return mcp.retries[-1]

    def finish_retries():
        for retry in mcp.retries:
            assert retry.wait_settled(10)  # a URL server is cut off after 20 s

    mcp.hang, mcp.finish_retries = hang, finish_retries
    monkeypatch.setattr(client, "_list_server_tools", list_tools)
    monkeypatch.setattr(tool_cache, "monotonic", lambda: mcp.now)
    monkeypatch.setattr(agent, "_mcp_tools", None)
    monkeypatch.setattr(factories, "_build", build)
    monkeypatch.setattr(AsyncRuntime, "spawn", record)
    yield mcp
    agent.close_mcp_tools()
    finish_retries()


async def refused():
    return ConnectionError("refused")


def _write_servers(transport: str, *servers: str, tick: int = 1):
    """A server's address is its name, unless given as ``name=address``."""
    entry = "{}: {{transport: {}, url: 'http://x.test/{}', command: '{}'}}\n"
    text = ""
    for server in servers:
        name, _, address = server.partition("=")
        address = address or name
        text += entry.format(name, transport, address, address)
    _write_mcp_yaml(text, tick)


def _mcp_warnings(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelname == "WARNING" and r.name.startswith("EvoScientist.mcp.")
    ]


@pytest.mark.parametrize("used", ["built graph", "new run folder"])
def test_a_server_that_comes_up_reaches_every_built_graph(
    mcp, monkeypatch, tmp_path, used
):
    """Any use of a graph retries the failed server, and only it. Its tools go
    where ``mcp.yaml`` lists it, so two of one name resolve as ever, and are
    there for a graph that is built as soon as the retry is over."""
    _write_servers("http", "down", "empty", "ok")
    mcp.answers = {"down": refused, "empty": [], "ok": ["ok_tool"]}
    a, b = (SessionDirs(Workspace(tmp_path / name)) for name in "ab")
    for dirs in (a, b):
        assert mcp.graphs.get("EvoScientist", dirs) == {"main": ["ok_tool"]}
    keep = ToolCache._keep

    def keep_after_a_build(*args):
        mcp.graphs.get("EvoScientist", a)
        keep(*args)

    monkeypatch.setattr(ToolCache, "_keep", keep_after_a_build)

    mcp.answers["down"] = ["down_tool"]
    new = SessionDirs(a.workspace, a.workspace.runs_dir / "new")
    mcp.now += 30
    mcp.graphs.get("EvoScientist", a if used == "built graph" else new)
    mcp.finish_retries()

    for dirs in (a, b):
        assert mcp.graphs.get("EvoScientist", dirs) == {
            "main": ["down_tool", "ok_tool"]
        }
    assert sorted(mcp.tried) == ["down", "down", "empty", "ok"]


def test_a_hanging_retry_holds_up_no_graph_and_no_other_retry(mcp, tmp_path):
    _write_servers("http", "ok", "hung", "down")
    mcp.answers = {"ok": ["ok_tool"], "hung": refused, "down": refused}
    a, b = (SessionDirs(Workspace(tmp_path / name)) for name in "ab")
    mcp.graphs.get("EvoScientist", a)

    async def answer_beside_it():
        while not mcp.hanging.is_set():
            await asyncio.sleep(0.01)
        return ["down_tool"]

    mcp.answers.update(hung=mcp.hang, down=answer_beside_it)
    mcp.now += 30
    mcp.graphs.get("EvoScientist", a)
    wait(mcp.retries, 10, FIRST_COMPLETED)

    mcp.now += 300  # the running retry is not started again
    for dirs in (a, b):
        assert mcp.graphs.get("EvoScientist", dirs) == {
            "main": ["ok_tool", "down_tool"]
        }
    mcp.release.set()
    mcp.finish_retries()

    tools = ["ok_tool", "late_tool", "down_tool"]
    assert mcp.graphs.get("EvoScientist", b) == {"main": tools}
    assert sorted(mcp.tried) == ["down", "down", "hung", "hung", "ok"]


def test_retries_over_the_limit_take_turns(mcp, monkeypatch, tmp_path):
    from EvoScientist.mcp import client

    running = peak = 0

    async def answer():
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.1)  # time for the other one to start
        running -= 1
        return ["tool"]

    monkeypatch.setattr(client, "_MAX_CONCURRENT_CONNECTIONS", 1)
    _write_servers("stdio", "a", "b")
    mcp.answers = {"a": refused, "b": refused}
    dirs = SessionDirs(Workspace(tmp_path))
    mcp.graphs.get("EvoScientist", dirs)
    mcp.answers = {"a": answer, "b": answer}
    mcp.now += 30
    mcp.graphs.get("EvoScientist", dirs)
    mcp.finish_retries()
    assert mcp.graphs.get("EvoScientist", dirs) == {"main": ["tool", "tool"]}
    assert peak == 1


@pytest.mark.parametrize(
    ("edited", "used_first", "loaded"),
    [
        (("srv=right",), "EvoScientist", ["right"]),
        (("srv=right",), "proactive", ["right"]),
        (("srv=typo", "new"), "EvoScientist", ["typo", "new"]),
    ],
)
def test_an_edit_loads_a_server_due_for_a_retry_once(
    mcp, tmp_path, edited, used_first, loaded
):
    """Also when the first graph used after the edit has no MCP tools."""
    _write_servers("http", "srv=typo")
    mcp.answers = {"typo": refused, "right": ["tool"], "new": ["tool"]}
    dirs = SessionDirs(Workspace(tmp_path))
    mcp.graphs.get("EvoScientist", dirs)

    _write_servers("http", *edited, tick=2)
    mcp.now += 30
    mcp.graphs.get(used_first, dirs)
    mcp.finish_retries()
    for _ in range(3):
        assert mcp.graphs.get("EvoScientist", dirs) == {"main": ["tool"]}
    assert sorted(mcp.tried) == sorted(["typo", *loaded])
    assert mcp.built.count("EvoScientist") <= 3  # not built again and again


def test_a_removed_server_is_forgotten_until_it_is_back(mcp, tmp_path):
    """Also while only graphs without MCP tools are used, which are not built
    again and again for it."""
    _write_servers("http", "down")
    mcp.answers = {"down": refused}
    dirs = SessionDirs(Workspace(tmp_path))
    mcp.graphs.get("EvoScientist", dirs)
    _mcp_yaml().unlink()
    for _ in range(4):
        mcp.now += 300
        mcp.graphs.get("proactive", dirs)
        mcp.finish_retries()
    assert mcp.tried == ["down"]
    assert mcp.built.count("proactive") <= 2

    mcp.answers["down"] = ["tool"]
    _write_servers("http", "down", tick=2)
    assert mcp.graphs.get("EvoScientist", dirs) == {"main": ["tool"]}


def test_an_edit_ends_the_running_retries_first(mcp, tmp_path):
    """Some servers can run only once at a time."""

    async def run_once():
        return ["srv_tool"] if mcp.ended.is_set() else await refused()

    _write_servers("http", "ok", "srv")
    mcp.answers = {"ok": ["ok_tool"], "srv": refused, "new": []}
    dirs = SessionDirs(Workspace(tmp_path))
    mcp.graphs.get("EvoScientist", dirs)
    mcp.answers["srv"] = mcp.hang
    mcp.now += 30
    mcp.graphs.get("EvoScientist", dirs)
    assert mcp.hanging.wait(20)

    mcp.answers["srv"] = run_once
    _write_servers("http", "ok", "srv", "new", tick=2)
    assert mcp.graphs.get("EvoScientist", dirs) == {"main": ["ok_tool", "srv_tool"]}


def test_an_edit_whose_load_broke_can_be_undone(mcp, monkeypatch, tmp_path, caplog):
    from EvoScientist.mcp import client

    def fail(*_args, **_kwargs):
        raise TimeoutError("evosci-mcp-runtime tasks did not settle")

    _write_servers("http", "down")
    mcp.answers = {"down": refused}
    dirs = SessionDirs(Workspace(tmp_path))
    mcp.graphs.get("EvoScientist", dirs)
    _write_servers("http", "other", tick=2)
    with monkeypatch.context() as patch:
        patch.setattr(client, "load_server_tools", fail)
        with pytest.raises(TimeoutError):
            mcp.graphs.get("EvoScientist", dirs)
    mcp.now += 30
    mcp.graphs.get("proactive", dirs)
    assert len(_mcp_warnings(caplog)) == 1  # the old servers are not retried

    mcp.answers["down"] = ["tool"]
    _write_servers("http", "down", tick=3)
    assert mcp.graphs.get("EvoScientist", dirs) == {"main": ["tool"]}


@pytest.mark.parametrize("used", ["built graph", "new project"])
def test_a_key_saved_since_reaches_every_built_graph(mcp, monkeypatch, tmp_path, used):
    """The key behind a server's ``${VAR}``: a retry reads ``mcp.yaml`` again, and
    so does a new graph, which may come first."""
    monkeypatch.delenv("MCP_KEY", raising=False)
    _write_servers("http", "srv=${MCP_KEY}")
    mcp.answers = {"": refused, "saved": ["tool"]}
    a, b = (SessionDirs(Workspace(tmp_path / name)) for name in "ab")
    mcp.graphs.get("EvoScientist", a)

    monkeypatch.setenv("MCP_KEY", "saved")
    if used == "built graph":
        mcp.now += 30
        mcp.graphs.get("EvoScientist", a)
        mcp.finish_retries()
    else:
        mcp.graphs.get("EvoScientist", b)
    for dirs in (a, b):
        assert mcp.graphs.get("EvoScientist", dirs) == {"main": ["tool"]}
    assert mcp.tried == ["", "saved"]


@pytest.mark.parametrize(
    ("mcp_yaml", "tools"), [("ok: [unclosed\n", {"main": ["ok_tool"]}), (None, {})]
)
def test_late_tools_do_not_hide_a_broken_or_removed_mcp_yaml(
    mcp, tmp_path, mcp_yaml, tools
):
    """A broken file still costs no graph its tools: a new build finds none."""
    _write_servers("http", "ok", "down")
    mcp.answers = {"ok": ["ok_tool"], "down": refused}
    dirs, new = (SessionDirs(Workspace(tmp_path / name)) for name in ("a", "new"))
    mcp.graphs.get("EvoScientist", dirs)
    mcp.answers["down"] = mcp.hang
    mcp.now += 30
    mcp.graphs.get("EvoScientist", dirs)
    assert mcp.hanging.wait(20)

    if mcp_yaml is None:
        _mcp_yaml().unlink()
    else:
        _write_mcp_yaml(mcp_yaml, 2)
    mcp.release.set()
    mcp.finish_retries()
    assert mcp.graphs.get("EvoScientist", dirs) == tools
    assert mcp.graphs.get("EvoScientist", new) == {}
    assert mcp.graphs.get("EvoScientist", dirs) == tools

    _write_servers("http", "ok", "down", tick=3)
    assert mcp.graphs.get("EvoScientist", dirs) == {"main": ["ok_tool", "late_tool"]}


@pytest.mark.parametrize(
    ("transport", "hangs", "waits", "reason"),
    [
        ("stdio", False, (30, 60, 120, 240, 300, 300), "no handshake"),
        ("http", True, (30, 60, 120), "timed out after 0.05s"),
        ("stdio", True, (30, 3600, 3600), "timed out after 0.1s"),
    ],
)
def test_a_server_that_stays_down_is_retried_less_and_less(
    mcp, monkeypatch, tmp_path, caplog, transport, hangs, waits, reason
):
    """The wait starts when an attempt ends, and no graph is built again. A stdio
    server gets longer in a retry; if it hangs all the same it may be waiting for
    a sign-in, and each start would open another page."""
    from EvoScientist.mcp import client, tool_cache

    async def fail():
        mcp.now += 10
        if hangs:
            await asyncio.sleep(3600)
        return TimeoutError("no handshake")  # its own limit, not ours

    monkeypatch.setattr(paths, "SERVER_PROCESS", True)
    monkeypatch.setattr(client, "_SERVER_GET_TOOLS_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(client, "_NETWORK_GET_TOOLS_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(tool_cache, "_STDIO_RETRY_TIMEOUT", 0.1)
    _write_servers(transport, "down")
    mcp.answers = {"down": fail}
    dirs = SessionDirs(Workspace(tmp_path))
    graph = mcp.graphs.get("EvoScientist", dirs)

    for tries, pause in enumerate(waits, start=1):
        for seconds, expected in ((pause - 1, tries), (1, tries + 1)):
            mcp.now += seconds
            assert mcp.graphs.get("EvoScientist", dirs) is graph
            mcp.finish_retries()
            assert len(mcp.tried) == expected
    warnings = _mcp_warnings(caplog)
    assert len(warnings) == len(mcp.tried)
    assert "down" in warnings[-1]
    assert reason in warnings[-1]


@pytest.mark.parametrize(
    ("part", "in_retry"),
    [
        ("EvoScientist.mcp.client._quiet_import_langchain_mcp", False),
        ("EvoScientist.mcp.client._quiet_import_langchain_mcp", True),
        ("threading.Thread.start", True),
    ],
)
def test_a_load_that_breaks_is_tried_again(
    mcp, monkeypatch, tmp_path, caplog, part, in_retry
):
    def fail(*_args):
        raise RuntimeError("out of memory")

    _write_servers("stdio", "srv")
    mcp.answers = {"srv": refused}
    dirs = SessionDirs(Workspace(tmp_path))
    if in_retry:
        mcp.graphs.get("EvoScientist", dirs)
    mcp.answers["srv"] = ["tool"]

    with monkeypatch.context() as patch:
        patch.setattr(part, fail)
        mcp.now += 30
        mcp.graphs.get("EvoScientist", dirs)
        mcp.finish_retries()
    assert "out of memory" in _mcp_warnings(caplog)[-1]
    mcp.now += 60
    mcp.graphs.get("EvoScientist", dirs)
    mcp.finish_retries()
    assert mcp.graphs.get("EvoScientist", dirs) == {"main": ["tool"]}


async def test_a_stopping_server_ends_the_running_retries(
    mcp, monkeypatch, tmp_path, caplog
):
    """It does not wait for them: langgraph-api saves the runs only after the lifespan."""
    from EvoScientist.langgraph_dev import server_record
    from EvoScientist.langgraph_dev.http import app

    monkeypatch.setattr(server_record, "mark_serving", lambda: None)
    stopped, in_time = threading.Event(), []

    async def slow_to_end():
        mcp.hanging.set()
        try:
            await asyncio.sleep(60)
        finally:
            # A server that waits for this retry has not stopped by then.
            in_time.append(stopped.wait(2))
            mcp.ended.set()

    _write_servers("stdio", "up", "down", "other")
    mcp.answers = {"up": ["tool"], "down": refused, "other": refused}
    dirs = SessionDirs(Workspace(tmp_path))
    async with app.router.lifespan_context(app):
        await asyncio.to_thread(mcp.graphs.get, "EvoScientist", dirs)
        mcp.answers["down"] = slow_to_end
        mcp.now += 30
        mcp.graphs.get("EvoScientist", dirs)
        assert await asyncio.to_thread(mcp.hanging.wait, 20)
        assert await asyncio.to_thread(mcp.retries[1].wait_settled, 20)
    stopped.set()
    assert await asyncio.to_thread(mcp.ended.wait, 20)
    assert in_time == [True]

    # A build that still comes starts no server, nor does it warn about one.
    mcp.answers["down"] = mcp.answers["other"] = ["late_tool"]
    mcp.now += 60
    caplog.clear()
    late = SessionDirs(Workspace(tmp_path / "late"))
    late_build = await asyncio.to_thread(mcp.graphs.get, "EvoScientist", late)
    assert late_build == {"main": ["tool"]}
    assert _mcp_warnings(caplog) == []


# ---------------------------------------------------------------------------
# config.yaml edits apply the reloaded settings
# ---------------------------------------------------------------------------


@pytest.fixture
def built_with(monkeypatch):
    """Record the active config each build reads, as the real builders do."""
    from EvoScientist import EvoScientist as evosci
    from EvoScientist.langgraph_dev import settings_api
    from EvoScientist.middleware import model_fallback

    # The fallback chain and the restart baseline are process-wide: start each
    # test unseeded.
    monkeypatch.setattr(model_fallback, "_fallback_chain", [])
    monkeypatch.setattr(model_fallback, "_chain_initialized", False)
    monkeypatch.setattr(settings_api, "_baseline", None)
    seen = []

    def build(graph_id, dirs):
        seen.append(evosci._ensure_config())
        return object()

    monkeypatch.setattr(factories, "_build", build)
    return seen


def _save_config(values: dict, tick: int):
    """Save *values* as ``EvoSci config set`` does, with an mtime of *tick*
    seconds, so consecutive saves differ however coarse the clock is."""
    import os

    from EvoScientist.config.settings import get_config_path, set_config_values

    set_config_values(values)
    path = get_config_path()
    os.utime(path, ns=(tick * 10**9, tick * 10**9))
    return path


@pytest.mark.parametrize(
    ("field", "before", "after"),
    [
        ("model", "claude-sonnet-4-6", "gpt-5.5"),
        ("auxiliary_model", "claude-haiku-4-5", "gpt-5-mini"),
        ("recursion_limit", 500, 900),
    ],
)
def test_graph_cache_rebuilds_with_a_saved_setting(
    built_with, tmp_path, field, before, after
):
    """A saved model or recursion limit reaches the next access: the cached
    graph is dropped and built again with the new value."""
    _save_config({field: before}, 1)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    first = graphs.get("EvoScientist", dirs)
    _save_config({field: after}, 2)
    assert graphs.get("EvoScientist", dirs) is not first
    assert [getattr(cfg, field) for cfg in built_with] == [before, after]


def test_graph_cache_seeds_the_fallback_chain_again(built_with, tmp_path):
    from EvoScientist.middleware.model_fallback import (
        get_fallback_chain,
        seed_fallback_chain,
    )

    _save_config({"model_fallbacks": "gpt-5.5:openai"}, 1)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    graphs.get("EvoScientist", dirs)
    seed_fallback_chain(built_with[-1])
    _save_config({"model_fallbacks": "deepseek-chat:deepseek"}, 2)
    graphs.get("EvoScientist", dirs)
    assert get_fallback_chain() == [("deepseek-chat", "deepseek")]


@pytest.mark.parametrize(
    "setup",
    [
        {"openai_api_key": "sk-saved-after-start"},
        {"anthropic_base_url": "https://proxy.example/v1"},
        {"anthropic_auth_mode": "oauth"},
    ],
)
@pytest.mark.parametrize("earlier", [False, True])
def test_graph_cache_keeps_the_model_while_its_provider_waits_for_a_restart(
    built_with, tmp_path, setup, earlier
):
    """A move to a provider whose key, base URL or auth mode was saved since
    the server started, in the same save or an earlier one, keeps the current
    model: the server still has the provider's old ones until it restarts."""
    from EvoScientist import EvoScientist as evosci
    from EvoScientist.langgraph_dev import settings_api

    _save_config({"provider": "deepseek", "model": "deepseek-chat"}, 1)
    settings_api.capture_restart_baseline()
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    first = graphs.get("EvoScientist", dirs)
    provider = "openai" if "openai_api_key" in setup else "anthropic"
    model = "gpt-5.5" if provider == "openai" else "claude-sonnet-4-6"
    if earlier:
        _save_config(setup, 2)
        assert graphs.get("EvoScientist", dirs) is first
        _save_config({"provider": provider, "model": model}, 3)
    else:
        _save_config({"provider": provider, "model": model, **setup}, 2)
    assert graphs.get("EvoScientist", dirs) is first
    active = evosci._ensure_config()
    assert (active.provider, active.model) == ("deepseek", "deepseek-chat")


def test_graph_cache_keeps_the_auxiliary_model_while_its_provider_waits(
    built_with, tmp_path
):
    from EvoScientist import EvoScientist as evosci
    from EvoScientist.langgraph_dev import settings_api

    _save_config({"provider": "deepseek", "model": "deepseek-chat"}, 1)
    settings_api.capture_restart_baseline()
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    graphs.get("EvoScientist", dirs)
    _save_config(
        {
            "auxiliary_provider": "openai",
            "auxiliary_model": "gpt-5-mini",
            "openai_api_key": "sk-saved-after-start",
            "recursion_limit": 900,
        },
        2,
    )
    graphs.get("EvoScientist", dirs)
    active = evosci._ensure_config()
    assert (active.auxiliary_provider, active.auxiliary_model) == ("", "")
    assert active.recursion_limit == 900


def test_graph_cache_moves_to_a_provider_set_up_before_the_start(built_with, tmp_path):
    from EvoScientist.langgraph_dev import settings_api

    _save_config(
        {
            "provider": "deepseek",
            "model": "deepseek-chat",
            "openai_api_key": "sk-saved-before-start",
        },
        1,
    )
    settings_api.capture_restart_baseline()
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    first = graphs.get("EvoScientist", dirs)
    _save_config({"provider": "openai", "model": "gpt-5.5"}, 2)
    assert graphs.get("EvoScientist", dirs) is not first
    assert [(cfg.provider, cfg.model) for cfg in built_with][-1] == (
        "openai",
        "gpt-5.5",
    )


def test_graph_cache_keeps_graphs_for_a_setting_that_needs_a_restart(
    built_with, tmp_path
):
    """Only the reloaded settings are taken; anything else keeps the value
    the server started with, and the graphs stay."""
    _save_config({"sandbox_execute_timeout": 300}, 1)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    first = graphs.get("EvoScientist", dirs)
    _save_config({"sandbox_execute_timeout": 600}, 2)
    assert graphs.get("EvoScientist", dirs) is first
    graphs.get("EvoScientist", SessionDirs(Workspace(tmp_path / "other")))
    assert [cfg.sandbox_execute_timeout for cfg in built_with] == [300, 300]


def test_graph_cache_keeps_settings_while_config_yaml_does_not_parse(
    built_with, tmp_path
):
    """A file that does not parse reads as the defaults, so it changes
    nothing; once it parses, its settings apply."""
    import os

    path = _save_config({"model": "gpt-5.5"}, 1)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    first = graphs.get("EvoScientist", dirs)
    path.write_text("model: [unclosed\n", encoding="utf-8")
    os.utime(path, ns=(2 * 10**9, 2 * 10**9))
    assert graphs.get("EvoScientist", dirs) is first
    path.write_text("model: deepseek-chat\n", encoding="utf-8")
    os.utime(path, ns=(3 * 10**9, 3 * 10**9))
    assert graphs.get("EvoScientist", dirs) is not first
    assert [cfg.model for cfg in built_with] == ["gpt-5.5", "deepseek-chat"]


def test_graph_cache_keeps_a_setting_the_environment_sets(
    built_with, tmp_path, monkeypatch
):
    """The environment wins over the file, so a saved value it overrides
    changes nothing."""
    monkeypatch.setenv("EVOSCIENTIST_RECURSION_LIMIT", "700")
    _save_config({"recursion_limit": 500}, 1)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    first = graphs.get("EvoScientist", dirs)
    _save_config({"recursion_limit": 900}, 2)
    assert graphs.get("EvoScientist", dirs) is first
    assert [cfg.recursion_limit for cfg in built_with] == [700]


def test_graph_cache_edit_while_the_config_is_read_is_read_again(
    built_with, monkeypatch, tmp_path
):
    """A save that lands while the server reads the file is read at the next
    access, even if its stamp was already seen."""
    from EvoScientist.config import settings

    _save_config({"model": "gpt-5.5"}, 1)
    graphs = GraphCache()
    dirs = SessionDirs(Workspace(tmp_path))
    first = graphs.get("EvoScientist", dirs)
    real = settings.get_effective_config
    saves = iter([3])

    def read_during_a_save(*args, **kwargs):
        config = real(*args, **kwargs)
        for tick in saves:
            _save_config({"model": "deepseek-chat"}, tick)
        return config

    monkeypatch.setattr(settings, "get_effective_config", read_during_a_save)
    _save_config({"model": "kimi-k2"}, 2)
    assert graphs.get("EvoScientist", dirs) is first
    assert graphs.get("EvoScientist", dirs) is not first
    assert [cfg.model for cfg in built_with] == ["gpt-5.5", "deepseek-chat"]
