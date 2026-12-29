"""The TUI's restored conversation history, rendered through the real app."""

from __future__ import annotations

import re

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

pytest.importorskip("textual")

from tests.fakes.tui import (
    capture_app,
    isolated_skills,  # noqa: F401  (autouse fixture)
    prepare_app,
    system_lines,
)


def _gateway(messages):
    from tests.fakes.common import FakeGraphGateway, FakeThreadStore

    return FakeGraphGateway(events=[], thread_store=FakeThreadStore(messages=messages))


def _user_lines(app) -> list[str]:
    from EvoScientist.cli.widgets.user_message import UserMessage

    return [str(w.render()) for w in _chat(app, UserMessage)]


def _chat(app, widget_type) -> list:
    return [w for w in app.query_one("#chat").children if isinstance(w, widget_type)]


async def test_history_shows_tool_calls_with_their_results(monkeypatch, workspace):
    from EvoScientist.cli.widgets.assistant_message import AssistantMessage
    from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget

    gateway = _gateway(
        [
            HumanMessage("list and read"),
            AIMessage(
                "Looking.",
                tool_calls=[
                    {"name": "execute", "args": {"command": "ls"}, "id": "c1"},
                    {"name": "read_file", "args": {"file_path": "/x"}, "id": "c2"},
                    {"name": "execute", "args": {"command": "pwd"}, "id": "c3"},
                    {
                        "name": "think_tool",
                        "args": {"reflection": "Read x again."},
                        "id": "c4",
                    },
                    # An MCP tool may have this name and another type of argument.
                    {"name": "think_tool", "args": {"reflection": ["x"]}, "id": "c5"},
                    {"name": "think_tool", "args": {"note": "x"}, "id": "c6"},
                ],
            ),
            ToolMessage("a.txt", tool_call_id="c1", name="execute"),
            ToolMessage(
                "Error: missing", tool_call_id="c2", name="read_file", status="error"
            ),
            ToolMessage("Reflection recorded.", tool_call_id="c4", name="think_tool"),
            ToolMessage("Saved.", tool_call_id="c5", name="think_tool"),
            ToolMessage("Saved.", tool_call_id="c6", name="think_tool"),
            AIMessage("Done."),
        ]
    )

    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        prepare_app(app, workspace, gateway)

        await app.handle_session_resume("tid")
        await pilot.pause()

        tools = _chat(app, ToolCallWidget)
        assert [(t.tool_id, t._status) for t in tools] == [
            ("c1", "success"),
            ("c2", "error"),
            ("c3", "interrupted"),
            ("c4", "success"),
            ("c5", "success"),
            ("c6", "success"),
        ]
        assert tools[0]._result_content == "a.txt"
        # Its result only confirms it, so the text comes from the call, if it has one.
        for row, text in ((3, "Read x again."), (5, "Saved.")):
            shown = tools[row].query_one(".tool-output")
            assert shown.display
            assert str(shown.render()) == text
        assert [w._content for w in _chat(app, AssistantMessage)] == [
            "Looking.",
            "Done.",
        ]


async def test_history_window_keeps_a_long_turn_with_its_prompt_and_answer(
    monkeypatch, workspace
):
    from EvoScientist.cli.widgets.assistant_message import AssistantMessage
    from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget

    messages: list = []
    for i in range(30):
        messages += [HumanMessage(f"q{i}"), AIMessage(f"a{i}")]
    messages.append(HumanMessage("go"))
    for i in range(60):
        messages.append(
            AIMessage("", tool_calls=[{"name": "execute", "args": {}, "id": f"c{i}"}])
        )
        messages.append(ToolMessage("ok", tool_call_id=f"c{i}", name="execute"))
    messages.append(AIMessage("answer"))

    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        prepare_app(app, workspace, _gateway(messages))

        await app.handle_session_resume("tid")
        await pilot.pause()

        lines = system_lines(app)
        # One notice each for the hidden messages and the hidden tool calls.
        assert sum(bool(re.search(r"\b12\b", line)) for line in lines) == 1
        assert sum(bool(re.search(r"\b50\b", line)) for line in lines) == 1
        assert _user_lines(app)[-1] == "> go"
        assert _chat(app, AssistantMessage)[-1]._content == "answer"
        tools = _chat(app, ToolCallWidget)
        assert [t.tool_id for t in tools] == [f"c{i}" for i in range(50, 60)]
        assert all(t._status == "success" for t in tools)


async def test_history_draws_tool_calls_for_its_last_five_turns_only(
    monkeypatch, workspace
):
    """An older turn keeps its prompt and answer; a line stands in for its calls.
    A pinned skill's label starts no turn, and a turn under the per-turn limit
    keeps every call."""
    from EvoScientist.cli.widgets.assistant_message import AssistantMessage
    from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget

    messages: list = []
    pinned = HumanMessage(
        "<skill>BODY</skill>",
        additional_kwargs={"lc_source": "pinned_skill", "skill": {"name": "alpha"}},
    )
    for turn in range(7):
        ids = [f"t{turn}c{i}" for i in range(9)]
        calls = [{"name": "execute", "args": {}, "id": i} for i in ids]
        messages += [HumanMessage(f"q{turn}"), pinned]
        messages.append(AIMessage("", tool_calls=calls))
        messages += [ToolMessage("ok", tool_call_id=i, name="execute") for i in ids]
        messages.append(AIMessage(f"a{turn}"))

    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        prepare_app(app, workspace, _gateway(messages))

        await app.handle_session_resume("tid")
        await pilot.pause()

        assert [t.tool_id for t in _chat(app, ToolCallWidget)] == [
            f"t{turn}c{i}" for turn in range(2, 7) for i in range(9)
        ]
        assert sum("9 tool calls" in line for line in system_lines(app)) == 2
        assert len(_user_lines(app)) == 7
        assert len(_chat(app, AssistantMessage)) == 7


@pytest.mark.parametrize(("turns", "drawn"), [(7, 5), (3, 3)])
async def test_history_draws_thinking_for_its_last_five_turns_only(
    monkeypatch, workspace, turns, drawn
):
    """Thinking is drawn like tool calls: only for the last five turns."""
    from EvoScientist.cli.widgets.thinking_widget import ThinkingWidget

    messages: list = []
    for turn in range(turns):
        messages.append(HumanMessage(f"q{turn}"))
        messages += [
            AIMessage(content=[{"type": "thinking", "thinking": f"t{turn}-{step}"}])
            for step in range(2)
        ]
        messages.append(AIMessage(f"a{turn}"))

    app = await capture_app(monkeypatch, workspace, show_thinking=True)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        prepare_app(app, workspace, _gateway(messages))

        await app.handle_session_resume("tid")
        await pilot.pause()

        assert len(_chat(app, ThinkingWidget)) == drawn * 2
        assert len(_user_lines(app)) == turns


async def test_history_window_keeps_the_thinking_of_its_first_step(
    monkeypatch, workspace
):
    from EvoScientist.cli.widgets.assistant_message import AssistantMessage
    from EvoScientist.cli.widgets.thinking_widget import ThinkingWidget

    messages: list = [HumanMessage("go")]
    messages += [
        AIMessage(
            content=[
                {"type": "thinking", "thinking": f"t{i}"},
                {"type": "text", "text": f"s{i}"},
            ]
        )
        for i in range(55)
    ]

    app = await capture_app(monkeypatch, workspace, show_thinking=True)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        prepare_app(app, workspace, _gateway(messages))

        await app.handle_session_resume("tid")
        await pilot.pause()

        assert len(_chat(app, ThinkingWidget)) == len(_chat(app, AssistantMessage))


async def test_history_interrupts_a_call_whose_id_comes_back(monkeypatch, workspace):
    from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget

    call = {"name": "execute", "args": {}, "id": "functions.execute:0"}
    gateway = _gateway(
        [
            HumanMessage("go"),
            AIMessage("", tool_calls=[call]),
            AIMessage("", tool_calls=[call]),
            ToolMessage("ok", tool_call_id="functions.execute:0", name="execute"),
        ]
    )

    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        prepare_app(app, workspace, gateway)

        await app.handle_session_resume("tid")
        await pilot.pause()

        assert [t._status for t in _chat(app, ToolCallWidget)] == [
            "interrupted",
            "success",
        ]


async def test_history_shows_a_summary_and_maps_closed_calls_to_widget_states(
    monkeypatch, workspace
):
    from EvoScientist.cli.widgets.summarization_widget import SummarizationWidget
    from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget
    from EvoScientist.middleware.tool_history_repair import _INTERRUPTED_RESULT

    gateway = _gateway(
        [
            HumanMessage(
                "<summary>Earlier work.</summary>",
                additional_kwargs={"lc_source": "summarization"},
            ),
            AIMessage(
                "",
                tool_calls=[
                    {"name": "execute", "args": {"command": "ls"}, "id": "c1"},
                    {"name": "execute", "args": {"command": "pwd"}, "id": "c2"},
                    {"name": "read_file", "args": {"file_path": "/x"}, "id": "c3"},
                    {"name": "code_interpreter", "args": {"code": "f()"}, "id": "c4"},
                ],
            ),
            ToolMessage(
                _INTERRUPTED_RESULT, tool_call_id="c1", name="execute", status="error"
            ),
            ToolMessage(
                "User rejected the tool call for `execute` with id c2.",
                tool_call_id="c2",
                name="execute",
                status="error",
                additional_kwargs={
                    "lc_source": "hitl_interrupt_decision",
                    "lc_data": {"decision": "reject"},
                },
            ),
            ToolMessage("x" * 5000, tool_call_id="c3", name="read_file"),
            ToolMessage(
                "printed\n" * 300
                + '<error type="TypeError">Cannot read x\n'
                + "    at frame\n" * 100
                + "</error>",
                tool_call_id="c4",
                name="code_interpreter",
                status="error",
            ),
        ]
    )

    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        prepare_app(app, workspace, gateway)

        await app.handle_session_resume("tid")
        await pilot.pause()

        assert [w._content for w in _chat(app, SummarizationWidget)] == [
            "Earlier work."
        ]
        interrupted, rejected, long_read, long_error = _chat(app, ToolCallWidget)
        assert interrupted._status == "interrupted"
        assert rejected._status == "rejected"
        assert long_read._status == "success"
        assert len(long_read._result_content) < 5000
        # The failure line is read from the whole result, not the cut one.
        assert long_error._result_summary() == "TypeError: Cannot read x"
