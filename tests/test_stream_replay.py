"""History replay: a thread's stored messages as the events a live turn emits."""

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from EvoScientist.stream.replay import history_events

_CHANGE = {
    "path": "/notes.md",
    "diff": "--- /notes.md\n+++ /notes.md\n@@ -0,0 +1 @@\n+hi\n",
    "added": 1,
    "removed": 0,
    "created": True,
}


def _thread() -> list:
    return [
        SystemMessage("You are a researcher."),
        HumanMessage("write the notes"),
        HumanMessage(
            "<skill>BODY</skill>",
            additional_kwargs={
                "lc_source": "pinned_skill",
                "skill": {"name": "alpha"},
            },
        ),
        AIMessage(
            content=[
                {"type": "thinking", "thinking": "Plan the notes."},
                {"type": "text", "text": "<thinking>old</thinking>On it."},
            ],
            tool_calls=[
                {"name": "execute", "args": {"command": "ls"}, "id": "c1"},
                {"name": "read_file", "args": {"file_path": "/x"}, "id": "c2"},
            ],
        ),
        ToolMessage("a.txt", tool_call_id="c1", name="execute"),
        {"not": "a message"},
        ToolMessage(
            "Error: no such file", tool_call_id="c2", name="read_file", status="error"
        ),
        AIMessage(
            "",
            tool_calls=[
                {"name": "write_file", "args": {"file_path": "/notes.md"}, "id": "c3"},
                {"name": "task", "args": {"subagent_type": "writer"}, "id": "c4"},
            ],
        ),
        ToolMessage(
            "Updated file /notes.md",
            tool_call_id="c3",
            name="write_file",
            artifact=_CHANGE,
        ),
        ToolMessage("The writer's report.", tool_call_id="c4", name="task"),
        AIMessage("Done."),
    ]


def test_history_events_replays_a_turn_in_order():
    assert history_events(_thread()) == [
        {"type": "user_message", "content": "write the notes"},
        {"type": "user_message", "content": "", "label": "skill: alpha"},
        {"type": "thinking", "content": "Plan the notes.", "id": 0},
        {"type": "text", "content": "On it."},
        {"type": "tool_call", "name": "execute", "args": {"command": "ls"}, "id": "c1"},
        {
            "type": "tool_call",
            "name": "read_file",
            "args": {"file_path": "/x"},
            "id": "c2",
        },
        {
            "type": "tool_result",
            "name": "execute",
            "content": "a.txt",
            "success": True,
            "id": "c1",
        },
        {
            "type": "tool_result",
            "name": "read_file",
            "content": "Error: no such file",
            "success": False,
            "id": "c2",
        },
        {
            "type": "tool_call",
            "name": "write_file",
            "args": {"file_path": "/notes.md"},
            "id": "c3",
        },
        {
            "type": "tool_call",
            "name": "task",
            "args": {"subagent_type": "writer"},
            "id": "c4",
        },
        {
            "type": "tool_result",
            "name": "write_file",
            "content": "Updated file /notes.md",
            "success": True,
            "id": "c3",
        },
        {"type": "file_change", "id": "c3", "file_change": _CHANGE},
        {
            "type": "tool_result",
            "name": "task",
            "content": "The writer's report.",
            "success": True,
            "id": "c4",
        },
        {"type": "text", "content": "\n\nDone."},
    ]


def test_history_events_skips_a_message_it_cannot_read():
    assert history_events([object(), HumanMessage("hi")]) == [
        {"type": "user_message", "content": "hi"}
    ]


def test_history_events_names_a_result_after_its_call():
    messages = [
        AIMessage("", tool_calls=[{"name": "execute", "args": {}, "id": "c1"}]),
        ToolMessage("ok", tool_call_id="c1"),
    ]

    assert history_events(messages)[-1]["name"] == "execute"


def test_history_events_keeps_attachments_apart_from_the_typed_text():
    message = HumanMessage(
        content=[
            {"type": "text", "text": "summarize this"},
            {"type": "text", "text": "[attached file: a.pdf] path: /a.pdf"},
        ]
    )

    assert history_events([message]) == [
        {
            "type": "user_message",
            "content": "summarize this [attached file: a.pdf] path: /a.pdf",
        }
    ]


def test_history_events_replays_a_summary_as_a_summarization():
    summary = HumanMessage(
        "Here is a summary of the conversation to date:\n\nWe wrote notes.",
        additional_kwargs={"lc_source": "summarization"},
    )

    assert history_events([summary, AIMessage("Next.")]) == [
        {"type": "summarization", "content": "We wrote notes."},
        {"type": "text", "content": "Next."},
    ]


def test_history_events_skips_harness_messages_without_a_label():
    notification = HumanMessage(
        "An async subagent task you started has an update.",
        additional_kwargs={"lc_source": "async_subagent", "lc_data": {}},
    )
    media = HumanMessage(
        content=[{"type": "text", "text": "frame 1"}],
        additional_kwargs={"lc_source": "read_file_media"},
    )

    assert history_events([HumanMessage("hi"), notification, media]) == [
        {"type": "user_message", "content": "hi"}
    ]


def _result(content: str, **kwargs) -> dict:
    messages = [
        AIMessage("", tool_calls=[{"name": "execute", "args": {}, "id": "c1"}]),
        ToolMessage(
            content, tool_call_id="c1", name="execute", status="error", **kwargs
        ),
    ]
    return history_events(messages)[-1]


def test_history_events_marks_a_rejected_call():
    result = _result(
        "User rejected the tool call for `execute` with id c1.",
        additional_kwargs={
            "lc_source": "hitl_interrupt_decision",
            "lc_data": {"decision": "reject"},
        },
    )

    assert result["ended"] == "rejected"


def test_history_events_marks_a_call_closed_by_the_run_repair():
    from EvoScientist.middleware.tool_history_repair import _INTERRUPTED_RESULT

    assert _result(_INTERRUPTED_RESULT)["ended"] == "interrupted"


def test_history_events_marks_a_call_deepagents_patched():
    content = (
        "Tool call execute with id c1 did not complete - no result was recorded. "
        "It may have been cancelled or interrupted."
    )

    assert _result(content)["ended"] == "interrupted"


def test_history_events_leaves_a_failed_call_unmarked():
    assert "ended" not in _result("Error: boom")


def test_history_events_leaves_a_successful_result_quoting_the_patch_text():
    """A read of deepagents' own source contains the patch text."""
    messages = [
        AIMessage("", tool_calls=[{"name": "grep", "args": {}, "id": "c1"}]),
        ToolMessage(
            'msg = "did not complete - no result was recorded"',
            tool_call_id="c1",
            name="grep",
        ),
    ]

    assert "ended" not in history_events(messages)[-1]
