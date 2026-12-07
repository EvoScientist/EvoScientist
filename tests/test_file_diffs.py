"""What the file tools changed, stored on their results and carried by events."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from EvoScientist.middleware.file_diffs import (
    DIFF_INPUT_MAX_CHARS,
    DIFF_MAX_CHARS,
    FileDiffMiddleware,
    file_change,
)
from EvoScientist.stream.events import stream_agent_events
from tests.fakes.stream_v3 import FakeV3Agent, protocol_event


def test_a_new_file_is_a_created_change():
    change = file_change("/a.txt", None, "one\ntwo\n")
    assert change["created"] is True
    assert (change["added"], change["removed"]) == (2, 0)
    assert "+one\n" in change["diff"]


def test_an_edit_is_a_diff_with_its_counts():
    change = file_change("/a.txt", "one\ntwo\n", "one\nthree\n")
    assert change["created"] is False
    assert (change["added"], change["removed"]) == (1, 1)
    assert "-two\n" in change["diff"]
    assert "+three\n" in change["diff"]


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
    assert "-old\n" in result.artifact["diff"]
    assert "+new\n" in result.artifact["diff"]


def test_a_new_file_from_the_sync_path_is_created(backend, tmp_path):
    def write(_request):
        (tmp_path / "b.txt").write_text("hi\n")
        return _result()

    result = FileDiffMiddleware(backend).wrap_tool_call(
        _request("write_file", file_path="/b.txt", content="hi\n"), write
    )

    assert result.artifact["created"] is True


@pytest.mark.parametrize(
    "case", ["refused edit", "binary file", "unchanged", "other tool"]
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
        "binary file": (_request("write_file", file_path="/img.bin"), _result()),
        "unchanged": (_request("write_file", file_path="/a.txt"), _result()),
        "other tool": (_request("read_file", file_path="/a.txt"), _result()),
    }[case]

    async def tool(_request):
        if case == "binary file":
            (tmp_path / "img.bin").write_bytes(b"\xff\xfd\x00")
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


class _ToolCallingModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


async def test_a_file_change_follows_the_tool_result_of_a_real_run(tmp_path):
    """The change is attached after the tool returns, so it reaches the
    stream from the stored message, after the tool's own result."""
    backend = FilesystemBackend(root_dir=str(tmp_path), virtual_mode=True)
    model = _ToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"file_path": "/a.txt", "content": "hi\n"},
                        "id": "call_w",
                    }
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    agent = create_deep_agent(
        model=model,
        tools=[],
        backend=backend,
        middleware=[FileDiffMiddleware(backend)],
        checkpointer=InMemorySaver(),
    )

    events = [e async for e in stream_agent_events(agent, "go", "t-1")]

    types = [e["type"] for e in events if e["type"] in ("tool_result", "file_change")]
    assert types == ["tool_result", "file_change"]
    (change,) = [e for e in events if e["type"] == "file_change"]
    assert change["id"] == "call_w"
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
