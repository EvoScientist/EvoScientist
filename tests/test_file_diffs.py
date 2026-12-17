"""What the file tools changed, stored on their results and carried by events."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from deepagents.backends import FilesystemBackend
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from EvoScientist.config import EvoScientistConfig
from EvoScientist.EvoScientist import create_cli_agent
from EvoScientist.middleware import windows_paths
from EvoScientist.middleware.file_diffs import (
    DIFF_INPUT_MAX_CHARS,
    DIFF_MAX_CHARS,
    FileDiffMiddleware,
    file_change,
)
from EvoScientist.paths import Workspace, file_tool_path
from EvoScientist.stream.events import stream_agent_events
from tests.fakes.stream_v3 import FakeV3Agent, protocol_event


def test_a_long_diff_keeps_only_its_counts():
    new = "".join(f"line {i}\n" for i in range(DIFF_MAX_CHARS // 5))
    change = file_change("/a.txt", "", new)
    assert change["truncated"] is True
    assert "diff" not in change
    assert change["added"] == DIFF_MAX_CHARS // 5


def test_large_files_are_not_diffed():
    change = file_change("/a.txt", "x" * DIFF_INPUT_MAX_CHARS, "y")
    assert change == {"path": "/a.txt", "truncated": True}


def _request(name: str, **args) -> SimpleNamespace:
    return SimpleNamespace(tool_call={"name": name, "args": args, "id": "tc1"})


def _result(content: str = "Updated file /a.txt") -> ToolMessage:
    return ToolMessage(content=content, tool_call_id="tc1")


@pytest.fixture
def backend(tmp_path):
    return FilesystemBackend(root_dir=str(tmp_path), virtual_mode=True)


async def test_a_write_stores_the_change(backend, tmp_path):
    (tmp_path / "a.txt").write_text("old\n", newline="\n")

    async def write(_request):
        (tmp_path / "a.txt").write_text("new\n", newline="\n")
        return _result()

    result = await FileDiffMiddleware(backend).awrap_tool_call(
        _request("write_file", file_path="/a.txt", content="new\n"), write
    )

    assert result.artifact["path"] == "/a.txt"
    assert result.artifact["created"] is False
    assert (result.artifact["added"], result.artifact["removed"]) == (1, 1)
    assert "-old\n" in result.artifact["diff"]
    assert "+new\n" in result.artifact["diff"]


def test_a_new_file_from_the_sync_path_is_created(backend, tmp_path):
    def write(_request):
        (tmp_path / "b.txt").write_text("hi\n", newline="\n")
        return _result()

    result = FileDiffMiddleware(backend).wrap_tool_call(
        _request("write_file", file_path="/b.txt", content="hi\n"), write
    )

    assert result.artifact["created"] is True
    assert (result.artifact["added"], result.artifact["removed"]) == (1, 0)
    assert "+hi\n" in result.artifact["diff"]


@pytest.mark.parametrize(
    "case",
    [
        "refused edit",
        "refused delete",
        "binary file",
        "binary file made text",
        "unchanged",
        "other tool",
    ],
)
async def test_results_without_a_readable_change_are_left_alone(
    case, backend, tmp_path
):
    (tmp_path / "a.txt").write_text("same\n")
    (tmp_path / "img.bin").write_bytes(b"\xff\xfe\x00")
    request, result = {
        "refused edit": (
            _request("edit_file", file_path="/a.txt"),
            ToolMessage(
                content="Error: String not found in file",
                tool_call_id="tc1",
                status="error",
            ),
        ),
        "refused delete": (
            _request("delete", file_path="/a.txt"),
            ToolMessage(content="Error: denied", tool_call_id="tc1", status="error"),
        ),
        "binary file": (_request("write_file", file_path="/img.bin"), _result()),
        "binary file made text": (
            _request("write_file", file_path="/img.bin"),
            _result(),
        ),
        "unchanged": (_request("write_file", file_path="/a.txt"), _result()),
        "other tool": (_request("read_file", file_path="/a.txt"), _result()),
    }[case]

    async def tool(_request):
        if case == "binary file":
            (tmp_path / "img.bin").write_bytes(b"\xff\xfd\x00")
        if case == "binary file made text":
            (tmp_path / "img.bin").write_text("text\n", newline="\n")
        return result

    out = await FileDiffMiddleware(backend).awrap_tool_call(request, tool)

    assert out.artifact is None


def test_a_last_line_without_a_newline_gets_the_marker():
    diff = file_change("/a.py", "x = 1\ny = 2", "x = 1\ny = 3")["diff"]
    assert "-y = 2\n\\ No newline at end of file\n" in diff
    assert "+y = 3\n\\ No newline at end of file\n" in diff


def test_lines_split_at_newlines_only():
    diff = file_change("/a.py", "a\n\x0c\nb\n", "a\n\x0c\nc\n")["diff"]
    assert "No newline" not in diff
    assert "@@ -1,3 +1,3 @@" in diff


async def test_a_file_too_large_to_diff_is_reported_truncated(backend, tmp_path):
    (tmp_path / "big.log").write_text("x" * (DIFF_INPUT_MAX_CHARS + 1))

    async def edit(_request):
        (tmp_path / "big.log").write_text("y" * (DIFF_INPUT_MAX_CHARS + 1))
        return _result()

    result = await FileDiffMiddleware(backend).awrap_tool_call(
        _request("edit_file", file_path="/big.log"), edit
    )

    assert result.artifact == {"path": "/big.log", "truncated": True}


async def test_a_relative_path_is_read_as_the_tool_resolves_it(backend, tmp_path):
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.md").write_text("old\n", newline="\n")

    async def edit(_request):
        (tmp_path / "notes" / "a.md").write_text("new\n", newline="\n")
        return _result()

    result = await FileDiffMiddleware(backend).awrap_tool_call(
        _request("edit_file", file_path="notes/a.md"), edit
    )

    assert result.artifact["path"] == "/notes/a.md"
    assert "+new\n" in result.artifact["diff"]


async def test_a_delete_records_its_path(backend):
    async def delete(_request):
        return _result("Deleted /old")

    result = await FileDiffMiddleware(backend).awrap_tool_call(
        _request("delete", file_path="/old"), delete
    )

    assert result.artifact == {"path": "/old", "deleted": True}


class _Scripted(FakeMessagesListChatModel):
    """Replies with the scripted messages in order, tool calls included."""

    def bind_tools(self, tools, **kwargs):
        return self


def _call(name: str, call_id: str, **args) -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


@pytest.mark.usefixtures("no_mcp")
@pytest.mark.parametrize("stack", ["main agent", "sub-agent"])
async def test_a_file_change_follows_the_tool_result_of_a_real_run(stack, tmp_path):
    """The change is reported after the tool returns, so its event follows
    the tool's own result and carries the result's sub-agent fields."""
    write = _call("write_file", "call_w", file_path="/a.txt", content="hi\n")
    responses = [write, AIMessage("done")]
    if stack == "sub-agent":
        delegate = _call(
            "task", "call_t", description="write a.txt", subagent_type="code-agent"
        )
        responses = [delegate, write, AIMessage("written"), AIMessage("done")]
    cfg = EvoScientistConfig(enable_async_subagents=False, memory_workers_enabled=False)
    agent = create_cli_agent(
        workspace=Workspace(tmp_path),
        config=cfg,
        chat_model=_Scripted(responses=responses),
        checkpointer=InMemorySaver(),
    )

    events = [e async for e in stream_agent_events(agent, "go", "t-1")]

    types = [e["type"] for e in events if e.get("id") == "call_w"]
    assert types[-2].endswith("tool_result")
    assert types[-1] == "file_change"
    (change,) = [e for e in events if e["type"] == "file_change"]
    (result,) = [
        e for e in events if e["type"].endswith("tool_result") and e["id"] == "call_w"
    ]
    assert change["id"] == "call_w"
    assert change.get("subagent") == result.get("subagent")
    assert change.get("instance_id") == result.get("instance_id")
    assert change["file_change"]["created"] is True
    assert "+hi\n" in change["file_change"]["diff"]


async def test_a_reported_file_change_becomes_one_event():
    """The server forwards the middleware's custom event as it was written."""
    change = file_change("/a.txt", "old\n", "new\n")
    reported = protocol_event(
        "custom", {"type": "file_change", "tool_call_id": "tc1", "file_change": change}
    )
    not_a_change = protocol_event(
        "custom", {"type": "file_change", "tool_call_id": "tc2", "file_change": {}}
    )
    agent = FakeV3Agent([reported, reported, not_a_change])

    events = [e async for e in stream_agent_events(agent, "go", "t-1")]

    changes = [e for e in events if e["type"] == "file_change"]
    assert changes == [{"type": "file_change", "id": "tc1", "file_change": change}]


@pytest.mark.parametrize("live", ["nothing", "the result", "the change"])
async def test_a_turn_completed_from_its_messages_shows_each_change_once(live):
    """A server turn whose live events fell short is completed from the
    stored messages, with the changes the stream did not show."""
    from langchain_core.messages import HumanMessage

    from EvoScientist.stream.emitter import StreamEventEmitter
    from EvoScientist.stream.events import _SubagentRegistry, _V3EventProcessor

    change = file_change("/a.txt", None, "hi\n")
    start = [HumanMessage("go", id="h1")]
    messages = [
        *start,
        _call("write_file", "call_w", file_path="/a.txt", content="hi\n"),
        ToolMessage(
            "Updated file /a.txt",
            tool_call_id="call_w",
            name="write_file",
            artifact=change,
        ),
        AIMessage("done"),
    ]
    finished = {"event": "tool-finished", "tool_call_id": "call_w", "output": "ok"}
    reported = {"type": "file_change", "tool_call_id": "call_w", "file_change": change}
    live_events = {
        "nothing": [],
        "the result": [protocol_event("tools", finished)],
        "the change": [
            protocol_event("tools", finished),
            protocol_event("custom", reported),
        ],
    }[live]
    # The stream ends in a sub-agent whose call has the same id.
    live_events.append(protocol_event("custom", reported, ["tools:a"]))
    registry = _SubagentRegistry()
    registry.register(("tools:a",), "alpha")
    processor = _V3EventProcessor(StreamEventEmitter(), registry, None)
    shown = []
    for event in live_events:
        shown += await processor.process(event)

    shown += processor.complete_turn_from_messages(messages, start)

    root = [e["type"] for e in shown if e.get("id") == "call_w" and "subagent" not in e]
    assert root.count("file_change") == 1
    assert root.index("tool_result") < root.index("file_change")


async def test_changes_of_two_subagents_sharing_a_call_id_are_both_shown():
    """Some providers number their calls: two sub-agents can both have a ``tc1``."""
    from EvoScientist.stream.emitter import StreamEventEmitter
    from EvoScientist.stream.events import _SubagentRegistry, _V3EventProcessor

    registry = _SubagentRegistry()
    registry.register(("tools:a",), "alpha")
    registry.register(("tools:b",), "beta")
    processor = _V3EventProcessor(StreamEventEmitter(), registry, None)

    shown = []
    for namespace, path in ((["tools:a"], "/a.txt"), (["tools:b"], "/b.txt")) * 2:
        payload = {
            "type": "file_change",
            "tool_call_id": "tc1",
            "file_change": file_change(path, "old\n", "new\n"),
        }
        shown += await processor.process(protocol_event("custom", payload, namespace))

    assert [(e["instance_id"], e["file_change"]["path"]) for e in shown] == [
        ("tools:a", "/a.txt"),
        ("tools:b", "/b.txt"),
    ]


async def test_a_write_over_a_large_file_does_not_read_it_first(backend, tmp_path):
    """``write_file`` may overwrite a file of any size: its listed size is
    checked before anything reads it."""
    (tmp_path / "big.log").write_text("x" * (DIFF_INPUT_MAX_CHARS + 1))
    downloads: list[list[str]] = []
    download = backend.adownload_files

    async def counted(paths):
        downloads.append(paths)
        return await download(paths)

    backend.adownload_files = counted

    async def write(_request):
        downloads.append(["(write)"])
        (tmp_path / "big.log").write_text("short\n", newline="\n")
        return _result()

    result = await FileDiffMiddleware(backend).awrap_tool_call(
        _request("write_file", file_path="/big.log", content="short\n"), write
    )

    assert downloads[0] == ["(write)"]
    assert result.artifact == {"path": "/big.log", "truncated": True}


@pytest.mark.parametrize("spelling", ["workspace name", "host path", "skills"])
async def test_a_write_over_a_large_file_by_another_spelling_does_not_read_it(
    tmp_path, spelling
):
    """The sandbox maps ``/<workspace>/x`` and the host path to the same file;
    a ``/skills/`` file is checked by its listing."""
    from EvoScientist.EvoScientist import _get_default_backend

    workspace = Workspace(tmp_path / "project")
    (workspace.skills_dir / "s").mkdir(parents=True)
    for big in (workspace.root / "big.log", workspace.skills_dir / "s" / "big.md"):
        big.write_text("x" * (DIFF_INPUT_MAX_CHARS + 1))
    sandbox = _get_default_backend(workspace)
    path = {
        "workspace name": "/project/big.log",
        "host path": file_tool_path(workspace.root / "big.log"),
        "skills": "/skills/s/big.md",
    }[spelling]
    downloads: list[list[str]] = []
    download = sandbox.adownload_files

    async def counted(paths):
        downloads.append(paths)
        return await download(paths)

    sandbox.adownload_files = counted

    async def write(_request):
        downloads.append(["(write)"])
        return _result()

    result = await FileDiffMiddleware(sandbox).awrap_tool_call(
        _request("write_file", file_path=path, content="short\n"), write
    )

    assert downloads[0] == ["(write)"]
    assert result.artifact == {"path": path, "truncated": True}


@pytest.mark.parametrize("in_subagent", [False, True])
@pytest.mark.usefixtures("no_mcp")
async def test_a_delete_a_reviewer_edited_records_the_path_it_deleted(
    tmp_path, monkeypatch, in_subagent
):
    from langgraph.types import Command

    # Off Windows the sandbox maps ``/C:/b.txt`` to a folder named ``C:``.
    path, target = str(tmp_path / "b.txt"), tmp_path / "b.txt"
    if os.name != "nt":
        monkeypatch.setattr(windows_paths, "os", SimpleNamespace(name="nt"))
        path, target = r"C:\b.txt", tmp_path / "C:" / "b.txt"
        target.parent.mkdir()
    (tmp_path / "a.txt").write_text("a\n")
    target.write_text("b\n")
    delete = _call("delete", "call_d", file_path="/a.txt")
    responses = [delete, AIMessage("done")]
    if in_subagent:
        task = _call("task", "call_t", description="go", subagent_type="code-agent")
        responses = [task, *responses, AIMessage("done")]
    cfg = EvoScientistConfig(enable_async_subagents=False, memory_workers_enabled=False)
    agent = create_cli_agent(
        workspace=Workspace(tmp_path),
        config=cfg,
        chat_model=_Scripted(responses=responses),
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "t-1", "hitl_suppressed": False}}
    await agent.ainvoke({"messages": [("user", "go")]}, config)
    edit = {
        "type": "edit",
        "edited_action": {"name": "delete", "args": {"file_path": path}},
    }

    state = await agent.ainvoke(Command(resume={"decisions": [edit]}), config)

    (result,) = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    if not in_subagent:
        assert result.artifact == {"path": file_tool_path(path), "deleted": True}
    assert (tmp_path / "a.txt").exists()
    assert not target.exists()
