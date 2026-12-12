"""Gateway events to ACP updates (``EvoScientist.acp.translate``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from EvoScientist.acp.questions import OTHER, form_answers
from EvoScientist.acp.translate import ChildSessions, Translator, diff_hunks, host_path

WORK = Path("/work/project")


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/notes.md", WORK / "notes.md"),
        ("src/a.py", WORK / "src" / "a.py"),
        ("/skills/x/SKILL.md", None),
        ("/memories/profile.md", None),
        ("C:\\work\\a.py", Path("C:\\work\\a.py")),
    ],
)
def test_host_path_maps_sandbox_paths_to_the_folder(path, expected):
    assert host_path(path, WORK) == expected


def test_diff_hunks_one_item_per_hunk_with_context():
    diff = (
        "--- /a\n+++ /a\n"
        "@@ -1,2 +1,2 @@\n keep\n-old\n+new\n"
        "@@ -9 +9,2 @@\n tail\n+added\n"
    )
    hunks = diff_hunks("/w/a", diff)
    assert [(h.old_text, h.new_text) for h in hunks] == [
        ("keep\nold\n", "keep\nnew\n"),
        ("tail\n", "tail\nadded\n"),
    ]


def test_diff_hunks_of_a_new_file_have_no_old_text():
    hunks = diff_hunks("/w/a", "--- /a\n+++ /a\n@@ -0,0 +1 @@\n+hi\n")
    assert [(h.old_text, h.new_text) for h in hunks] == [(None, "hi\n")]


def test_todos_become_a_plan_once_the_call_succeeds():
    translator = Translator(WORK)
    todos = [
        {"content": "read", "status": "completed"},
        {"content": "write", "status": "doing"},
    ]
    translator.translate(
        {
            "type": "tool_call",
            "name": "write_todos",
            "args": {"todos": todos},
            "id": "t",
        }
    )
    updates = translator.translate(
        {"type": "tool_result", "name": "write_todos", "content": "ok", "id": "t"}
    )

    plan = updates[-1]
    assert plan.session_update == "plan"
    assert [(e.content, e.status) for e in plan.entries] == [
        ("read", "completed"),
        ("write", "pending"),
    ]


def test_subagent_calls_fold_into_their_task_call():
    translator = Translator(WORK)
    translator.translate(
        {"type": "subagent_start", "instance_id": "i1", "tool_call_id": "task-1"}
    )
    updates = translator.translate(
        {
            "type": "subagent_tool_call",
            "subagent": "research",
            "name": "execute",
            "args": {"command": "ls"},
            "id": "inner",
            "instance_id": "i1",
        }
    )

    assert [(u.tool_call_id, u.content[0].content.text) for u in updates] == [
        ("task-1", "research: ls")
    ]
    assert translator.task_call_for("i1") == "task-1"


@pytest.mark.parametrize(("size", "sent"), [(200_000, True), (None, False)])
def test_usage_is_sent_only_with_a_known_context_size(size, sent):
    updates = Translator(WORK, context_size=size).translate(
        {"type": "usage_stats", "input_tokens": 1200, "output_tokens": 30}
    )
    assert [(u.used, u.size) for u in updates] == ([(1200, size)] if sent else [])


_CHOICE = {"question": "Pick", "type": "multiple_choice", "choices": [{"value": "A"}]}


@pytest.mark.parametrize(
    ("question", "content", "resume"),
    [
        (_CHOICE, {"q1": "A"}, {"answers": ["A"], "status": "answered"}),
        (
            _CHOICE,
            {"q1": OTHER, "q1_other": " mine "},
            {"answers": ["mine"], "status": "answered"},
        ),
        (_CHOICE, {"q1": OTHER}, {"status": "cancelled"}),
        ({**_CHOICE, "required": False}, {}, {"answers": [""], "status": "answered"}),
    ],
)
def test_form_answers_read_other_and_required(question, content, resume):
    assert form_answers([question], content) == resume


def test_a_resumed_subagent_continues_its_child_session():
    children = ChildSessions("p", WORK)
    start = {
        "type": "subagent_start",
        "name": "r",
        "instance_id": "i1",
        "tool_call_id": "t",
    }
    first = children.translate(start)
    children.translate({"type": "subagent_end", "instance_id": "i1", "paused": True})
    again = children.translate(start)

    # A state change only: the child is not announced again.
    assert [(to, u.session_id, u.title, u.state.state) for to, u in again] == [
        ("p", "p/i1", None, "running")
    ]
    assert children.ids == {"p/i1"}
    # Without a description the card still gets a message: the sub-agent's name.
    sent = [u for to, u in first if to == "p" and u.session_update == "session_message"]
    assert [m.content[0].text for m in sent] == ["r"]


def test_diff_hunks_keep_a_missing_final_newline():
    diff = (
        "--- /a\n+++ /a\n@@ -1,2 +1,2 @@\n a\n-b\n"
        "\\ No newline at end of file\n+c\n\\ No newline at end of file\n"
    )
    assert [(h.old_text, h.new_text) for h in diff_hunks("/w/a", diff)] == [
        ("a\nb", "a\nc")
    ]


def test_form_keeps_a_supplied_choice_named_other():
    question = {
        "question": "Pick",
        "type": "multiple_choice",
        "choices": [{"value": "A"}, {"value": "Other"}],
    }
    assert form_answers([question], {"q1": "Other"}) == {
        "answers": ["Other"],
        "status": "answered",
    }
