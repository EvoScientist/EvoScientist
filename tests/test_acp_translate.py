"""Gateway events to ACP updates (``EvoScientist.acp.translate``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from EvoScientist.acp.questions import OTHER, form_answers
from EvoScientist.acp.translate import (
    ChildSessions,
    Translator,
    diff_hunks,
    host_path,
    tool_title,
)

WORK = Path("/work/project")


@pytest.mark.parametrize(
    ("path", "dangerous", "expected"),
    [
        ("/notes.md", False, "{work}/notes.md"),
        ("src/a.py", False, "{work}/src/a.py"),
        ("{work}/src/a.py", False, "{work}/src/a.py"),
        ("{work}/src/a.py", True, "{work}/src/a.py"),
        ("{other}/a.py", True, "{other}/a.py"),
        ("/skills", False, None),
        ("skills/x/SKILL.md", False, None),
        ("/memories/profile.md", False, None),
    ],
)
def test_host_path_is_the_file_the_sandbox_reaches(tmp_path, path, dangerous, expected):
    folders = {"work": tmp_path / "project", "other": tmp_path / "other"}
    real = host_path(path.format(**folders), folders["work"], dangerous=dangerous)
    assert real == (expected and Path(expected.format(**folders)))


def test_host_path_in_a_folder_that_cannot_be_opened_is_none(tmp_path):
    (tmp_path / "file").touch()
    assert host_path("/a.py", tmp_path / "file" / "project") is None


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


def test_todos_become_a_plan_once_the_call_succeeds(tmp_path):
    translator = Translator(tmp_path)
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


def test_subagent_calls_fold_into_their_task_call(tmp_path):
    translator = Translator(tmp_path)
    translator.translate(
        {"type": "subagent_start", "instance_id": "i1", "tool_call_id": "task-1"}
    )
    call = {
        "type": "subagent_tool_call",
        "subagent": "research",
        "name": "execute",
        "args": {"command": "ls"},
        "id": "inner",
        "instance_id": "i1",
    }
    translator.translate(call)
    translator.translate({**call, "args": {"command": "pwd"}, "id": "inner-2"})
    updates = translator.translate(call)  # sent again once it is approved

    assert [(u.tool_call_id, u.content[0].content.text) for u in updates] == [
        ("task-1", "research: ls\nresearch: pwd")
    ]
    assert translator.task_call_for("i1") == "task-1"


@pytest.mark.parametrize(
    ("kind", "said"),
    [("model_output_discarded", "answering again"), ("model_retry", "overloaded")],
)
def test_discarded_output_ends_its_calls_and_says_so(tmp_path, kind, said):
    """The next attempt answers again, so the first one's calls never run."""
    translator = Translator(tmp_path)
    call = {"type": "tool_call", "name": "execute", "args": {}, "id": "t"}
    translator.translate(call)
    event = {
        "type": kind,
        "reason": "overloaded",
        "discarded": {"text_chars": 12, "tool_call_ids": ["t", "never-shown"]},
    }

    # A sub-agent may use the same id for a call of its own.
    subagent = translator.translate({**event, "instance_id": "i1"})
    ended, notice = translator.translate(event)

    assert [u.session_update for u in subagent] == (
        ["agent_message_chunk"] if kind == "model_retry" else []
    )
    assert (ended.tool_call_id, ended.status) == ("t", "failed")
    assert said in notice.content.text
    # The next attempt may use the same id again.
    assert translator.translate(call)[0].status == "in_progress"


@pytest.mark.parametrize(
    ("name", "args", "title"),
    [
        ("execute", {"command": "ls -l"}, "ls -l"),
        ("read_file", {"file_path": "/a.py"}, "read_file /a.py"),
        ("grep", {"pattern": "TODO", "path": "/src"}, "grep(TODO, /src)"),
        ("tavily_search", {"query": "protein"}, "tavily_search(protein)"),
        ("tavily_search", {}, "tavily_search"),
    ],
)
def test_tool_title_names_what_the_call_is_about(name, args, title):
    assert tool_title(name, args) == title


@pytest.mark.parametrize(("size", "sent"), [(200_000, True), (None, False)])
def test_usage_is_sent_only_with_a_known_context_size(tmp_path, size, sent):
    updates = Translator(tmp_path, context_size=size).translate(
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


def test_diff_hunks_split_only_at_newlines():
    diff = "--- /a\n+++ /a\n@@ -1 +1 @@\n-a\u2028b\n+a\u2028c\n"
    assert [(h.old_text, h.new_text) for h in diff_hunks("/w/a", diff)] == [
        ("a\u2028b\n", "a\u2028c\n")
    ]


def test_file_change_keeps_the_tool_output_with_the_diff(tmp_path):
    translator = Translator(tmp_path)
    diff = "--- /a\n+++ /a\n@@ -1 +1 @@\n-x\n+y\n"
    translator.translate(
        {"type": "tool_call", "name": "edit_file", "args": {}, "id": "t"}
    )
    translator.translate(
        {"type": "tool_result", "name": "edit_file", "content": "Updated /a", "id": "t"}
    )
    (update,) = translator.translate(
        {"type": "file_change", "id": "t", "file_change": {"path": "/a", "diff": diff}}
    )

    assert [item.type for item in update.content] == ["content", "diff"]
    assert update.content[0].content.text == "Updated /a"


@pytest.mark.parametrize("created", [True, False])
def test_file_change_with_an_empty_diff_is_not_called_too_large(created):
    """An empty new file, or a write that changed nothing, has an empty diff;
    only a truncated change is too large to show."""
    from EvoScientist.acp.translate import file_change_content

    counts = {"path": "/a", "added": 0, "removed": 0, "created": created}
    empty = {**counts, "diff": ""}
    truncated = {**counts, "truncated": True}

    (shown,) = file_change_content(empty, "/a")
    (too_large,) = file_change_content(truncated, "/a")

    assert shown.content.text != too_large.content.text
    assert "/a" in shown.content.text


@pytest.mark.parametrize("dangerous", [False, True])
def test_child_session_locations_follow_dangerous_mode(tmp_path, dangerous):
    """With ``dangerous_mode`` the file tools take real paths, in a sub-agent's
    child session as in the main one."""
    work, other = tmp_path / "project", tmp_path / "other"
    children = ChildSessions("p", work, dangerous=dangerous)
    children.translate(
        {
            "type": "subagent_start",
            "name": "r",
            "instance_id": "i1",
            "tool_call_id": "t",
        }
    )
    real = str(other / "a.py")

    sent = children.translate(
        {
            "type": "subagent_tool_call",
            "instance_id": "i1",
            "name": "read_file",
            "args": {"file_path": real},
            "id": "c1",
        }
    )

    locations = [
        str(loc.path) for to, u in sent if to == "p/i1" for loc in u.locations or []
    ]
    assert (real in locations) is dangerous


@pytest.mark.parametrize("kind", ["model_retry", "model_output_discarded"])
def test_subagent_retry_ends_its_calls_in_the_child_session(kind):
    """A sub-agent's retry ends the calls it discarded where they show: in its
    child session, not the parent's."""
    children = ChildSessions("p", WORK)
    children.translate(
        {
            "type": "subagent_start",
            "name": "r",
            "instance_id": "i1",
            "tool_call_id": "t",
        }
    )
    children.translate(
        {
            "type": "subagent_tool_call",
            "instance_id": "i1",
            "name": "execute",
            "args": {},
            "id": "c1",
        }
    )
    retry = {
        "type": kind,
        "instance_id": "i1",
        "reason": "overloaded",
        "discarded": {"text_chars": 0, "tool_call_ids": ["c1"]},
    }

    assert children.handles(retry)
    ended = [
        (to, u.tool_call_id, u.status)
        for to, u in children.translate(retry)
        if u.session_update == "tool_call_update"
    ]
    assert ended == [("p/i1", "c1", "failed")]
    # Folded, or for an instance with no child, the parent keeps it.
    assert not children.handles({**retry, "instance_id": "i2"})
