"""A turn on the LangGraph server: what it shows, and when it ends."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command
from langgraph_sdk.schema import StreamPart

from EvoScientist.gateway import RunRequest
from EvoScientist.gateway import server as server_mod
from tests.fakes.common import (
    THREAD_ID,
    fake_server,
    paused_thread_state,
    server_event,
    server_turn,
)
from tests.fakes.stream import (
    FakeStreamAgent,
    FakeSubagent,
    approval_prompt,
    collect_events,
    message_chunk,
    message_delta,
    message_finish,
    message_tool_call,
    model_call_end,
    model_call_start,
    stream_part,
    tool_finished,
    tool_started,
    whole_message,
)

_RESEARCHER = FakeSubagent(("tools:task-1",), "research", "call-1")
_WRITER = FakeSubagent(("tools:task-2",), "writer", "call-2")
_ANSWER = Command(resume={"interrupt-1": {"decisions": [{"type": "approve"}]}})


def _failed(kind: str, message: str = "boom") -> dict[str, Any]:
    return stream_part("error", {"error": kind, "message": message})


def _written(*results: ToolMessage) -> dict[str, Any]:
    """The update of the step that ran the tools."""
    return stream_part("updates", {"tools": {"messages": list(results)}})


def _result(call_id: str, name: str = "task", **fields: Any) -> ToolMessage:
    return ToolMessage("done", name=name, tool_call_id=call_id, **fields)


@pytest.fixture
def short_settle(monkeypatch):
    monkeypatch.setattr(server_mod, "_PROMPT_SETTLE_SECONDS", 0.1)


_USAGE = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
_CHANGE = {"path": "/a.txt", "created": True, "diff": "+hi\n"}
_SURVEY = {"description": "Survey the literature", "subagent_type": "research"}
_IN_RESEARCH = _RESEARCHER.path
_VERDICT = {"type": "rubric_evaluation_end", "iteration": 0, "result": "needs_revision"}


@pytest.mark.parametrize(
    "parts",
    [
        pytest.param(
            [
                message_chunk([{"type": "thinking", "thinking": "Let me look."}]),
                message_delta("Checking."),
                message_tool_call("search", {"query": "x"}),
                tool_started("search", {"query": "x"}),
                tool_finished(_result("tc1", "search")),
                message_delta("Found it."),
                message_finish(_USAGE),
            ],
            id="reply",
        ),
        pytest.param(
            [whole_message(AIMessage("Hello.", usage_metadata=_USAGE))],
            id="model that does not stream",
        ),
        pytest.param(
            [
                tool_started("write_todos"),
                tool_finished(Command(update={"messages": [_result("tc1", "")]})),
                tool_started("write_file", tool_call_id="tc2"),
                _written(_result("tc2", "write_file", artifact=_CHANGE)),
            ],
            id="results",
        ),
        pytest.param(
            [
                tool_started("task", _SURVEY, tool_call_id="call-1"),
                _RESEARCHER.started(),
                message_delta("Reading.", namespace=_IN_RESEARCH),
                message_tool_call("search", namespace=_IN_RESEARCH),
                tool_started("search", namespace=_IN_RESEARCH),
                tool_finished(_result("tc1", "search"), namespace=_IN_RESEARCH),
                _RESEARCHER.ended(),
                tool_finished(_result("call-1"), tool_call_id="call-1"),
            ],
            id="sub-agent",
        ),
        pytest.param(
            [
                _RESEARCHER.started(),
                approval_prompt("interrupt-1", _IN_RESEARCH),
                approval_prompt("interrupt-1"),
                _RESEARCHER.ended(paused=True),
                approval_prompt("interrupt-2"),
            ],
            id="prompts",
        ),
        pytest.param(
            [
                model_call_start("1"),
                message_delta("Hal"),
                model_call_end("1", "failed"),
                model_call_start("2"),
                message_delta("Hello."),
                message_finish(),
                model_call_end("2"),
                stream_part("custom", _VERDICT),
                message_delta("Better."),
                message_finish(),
            ],
            id="fallback and revision",
        ),
    ],
)
async def test_a_turn_on_the_server_shows_what_a_local_one_shows(parts):
    gateway, _ = fake_server(parts)

    assert await server_turn(gateway) == await collect_events(FakeStreamAgent(parts))


async def test_a_server_from_before_the_tool_events_shows_every_call_and_result():
    """One can still run after an update. It sends the input of each step,
    which for a tool's step is the call."""

    def step(name: str, call_id: str, args: dict[str, Any], namespace=()):
        call = {"name": name, "args": args, "id": call_id, "type": "tool_call"}
        task = {"id": "1", "name": "tools", "input": [call], "triggers": []}
        return stream_part("tasks", task, namespace)

    gateway, _ = fake_server(
        [
            step("task", "call-1", _SURVEY),
            _RESEARCHER.started(),
            step("search", "tc1", {"query": "x"}, _IN_RESEARCH),
            {**_written(_result("tc1", "search")), "ns": _IN_RESEARCH},
            _written(_result("call-1")),
            _RESEARCHER.ended(),
        ]
    )

    events = await server_turn(gateway)

    assert [(e["type"], e.get("args") or e.get("description")) for e in events] == [
        ("tool_call", _SURVEY),
        ("subagent_start", "Survey the literature"),
        ("subagent_tool_call", {"query": "x"}),
        ("subagent_tool_result", None),
        ("tool_result", None),
        ("subagent_end", None),
        ("done", None),
    ]


async def test_what_the_server_sends_again_is_shown_once():
    """After a dropped connection the SDK reads on, and an event can come
    twice; a newer server also reports the gap and the end."""
    delta = server_event(message_delta("hello"), "1-0")
    gateway, _ = fake_server(
        [
            delta,
            delta,
            StreamPart("gap", {"reason": "expired"}, "1-1"),
            message_finish(),
            StreamPart("end", None, "1-2"),
        ]
    )

    events = await server_turn(gateway)

    assert [event["type"] for event in events] == ["text", "done"]


async def test_an_error_without_an_id_of_its_own_ends_the_turn():
    """The SDK gives it the id of the event before it."""
    error = {"error": "HTTPException", "message": "Run not found"}
    gateway, _ = fake_server(
        [server_event(message_delta("hello"), "1-0"), StreamPart("error", error, "1-0")]
    )

    with pytest.raises(RuntimeError, match="Run not found"):
        await server_turn(gateway)


@pytest.mark.parametrize(
    ("status", "end"),
    [("error", "error"), ("timeout", "error"), ("interrupted", "done")],
)
async def test_a_run_that_failed_while_nobody_read_is_an_error(status, end):
    """A server that restarted since has lost the run's events, not its status."""
    gateway, client = fake_server(
        [message_delta("half"), lambda: client.runs.rows[0].update(status=status)]
    )
    shown: list[dict[str, Any]] = []

    failed = pytest.raises(RuntimeError, match="Run failed on the server")
    with failed if end == "error" else nullcontext():
        await server_turn(gateway, shown=shown)

    assert [event["type"] for event in shown] == ["text", end]


async def test_a_turn_ends_at_its_prompts_while_another_subagent_works(short_settle):
    """Prompts that come together are all shown; the run goes on without the turn."""
    coder = FakeSubagent(("tools:task-3",), "code", "call-3")
    a_moment_later = asyncio.Event()
    gateway, client = fake_server(
        [
            _RESEARCHER.started(),
            _WRITER.started(),
            coder.started(),
            approval_prompt("interrupt-1", _RESEARCHER.path),
            _RESEARCHER.ended(paused=True),
            lambda: asyncio.get_running_loop().call_soon(a_moment_later.set),
            a_moment_later,
            approval_prompt("interrupt-2", _WRITER.path),
            _WRITER.ended(paused=True),
            asyncio.Event(),
        ]
    )

    events = await server_turn(gateway)

    asked = [event["subagent"] for event in events if event["type"] == "interrupt"]
    assert asked == ["research", "writer"]
    (left,) = (event for event in events if event.get("detached"))
    assert (left["name"], left["tool_call_id"]) == ("code", "call-3")
    assert events[-1]["type"] == "done"
    assert client.runs.cancelled == []


async def test_a_slow_reader_gets_every_prompt_that_came(short_settle):
    """The turn waits for more prompts once the reader has taken the last one."""
    ids = ["interrupt-1", "interrupt-2", "interrupt-3"]
    gateway, _ = fake_server([approval_prompt(interrupt_id) for interrupt_id in ids])
    asked = []
    async for event in gateway.stream_events(RunRequest("hi", THREAD_ID)):
        if event["type"] == "interrupt":
            asked.append(event["interrupt_id"])
            await asyncio.sleep(0.2)

    assert asked == ids


_PROMPT = approval_prompt("interrupt-1")
_ITS_PROMPT = approval_prompt("interrupt-1", _RESEARCHER.path)
_ITS_STEP = stream_part("updates", {"model": None}, _RESEARCHER.path)
_LOST = ConnectionError("connection lost")


@pytest.mark.parametrize(
    ("ending", "end", "error"),
    [
        pytest.param([], "ended", None, id="run over"),
        pytest.param([_failed("UserInterrupt")], "ended", None, id="stopped elsewhere"),
        pytest.param([_failed("ValueError")], "ended", "boom", id="run failed"),
        pytest.param([_LOST], "ended", "connection lost", id="connection lost"),
        # The main agent asks, so no sub-agent waits for the answer.
        pytest.param(
            [_ITS_STEP, _PROMPT, asyncio.Event()], "detached", None, id="prompt"
        ),
        pytest.param([_PROMPT, _LOST], "detached", "lost", id="lost after a prompt"),
        pytest.param([_ITS_PROMPT, asyncio.Event()], "paused", None, id="it asks"),
        pytest.param(
            [_ITS_PROMPT, _failed("ValueError")], "ended", "boom", id="failed after it"
        ),
    ],
)
async def test_an_open_subagent_ends_with_the_turn(short_settle, ending, end, error):
    """It works on without the turn only when the run does."""
    gateway, _ = fake_server([_RESEARCHER.started(), *ending])
    shown: list[dict[str, Any]] = []
    with pytest.raises(Exception, match=error) if error else nullcontext():
        await server_turn(gateway, shown=shown)

    assert ("error" in [event["type"] for event in shown]) == bool(error)
    (ended,) = (event for event in shown if event["type"] == "subagent_end")
    labels = [label for label in ("paused", "detached") if ended.get(label)]
    assert (labels or ["ended"]) == [end]


async def test_a_stream_lost_after_a_prompt_keeps_the_pause():
    """The run and the prompt it belongs to are left alone."""
    gateway, client = fake_server([_PROMPT, _LOST], state={"next": ("tools",)})
    shown: list[dict[str, Any]] = []

    with pytest.raises(ConnectionError):
        await server_turn(gateway, shown=shown)

    assert [event["type"] for event in shown] == ["interrupt", "error"]
    assert client.runs.cancelled == []
    assert client.threads.state_updates == []


async def test_a_stalled_server_does_not_hold_a_prompt_back():
    """The dialog opens when the turn is over."""
    gateway, client = fake_server([_PROMPT])
    client.runs.get = lambda *_: asyncio.Event().wait()

    async with asyncio.timeout(5):
        events = await server_turn(gateway)

    assert [event["type"] for event in events] == ["interrupt", "done"]


# --- results that come after a pause --------------------------------------------


def _call(call_id: str, name: str = "task") -> dict[str, Any]:
    return {"name": name, "args": {}, "id": call_id}


# The researcher asks while the writer's ``task`` call still runs; ``execute``
# waits for its approval.
_PAUSED_BESIDE_THE_WRITER = [
    message_chunk(
        tool_calls=[_call("call-1"), _call("call-2"), _call("call-3", "execute")],
        chunk_position="last",
    ),
    tool_started("task", tool_call_id="call-1"),
    tool_started("task", tool_call_id="call-2"),
    approval_prompt("interrupt-1", _RESEARCHER.path),
]
_LATE = _written(_result("call-2"))
_RESEARCHER_DONE = [
    tool_started("task", tool_call_id="call-1"),
    tool_finished(_result("call-1"), tool_call_id="call-1"),
]


async def _results(gateway, message: object) -> list[str]:
    events = await server_turn(gateway, message)
    return [event["id"] for event in events if event["type"] == "tool_result"]


async def test_the_answers_run_shows_a_result_that_came_after_the_pause():
    """The writer finished on the server when the turn had left. A call that
    had not started, here one that was declined, gets no result."""
    declined = _result("call-3", "execute", status="error")
    late = _written(_result("call-2"), declined)
    gateway, client = fake_server(
        _PAUSED_BESIDE_THE_WRITER, _LOST, [late, *_RESEARCHER_DONE], [late]
    )

    assert await _results(gateway, "go") == []
    client.threads.states[THREAD_ID] = paused_thread_state("interrupt-1")
    with pytest.raises(ConnectionError):  # The answer did not get there.
        await _results(gateway, _ANSWER)
    assert await _results(gateway, _ANSWER) == ["call-2", "call-1"]
    # A model can use the same ids again in a later turn.
    assert await _results(gateway, _ANSWER) == []


@pytest.mark.parametrize("came", ["before", "after"])
async def test_a_late_result_is_shown_once_across_two_pauses(came):
    """Every run that goes on from the paused step brings it again."""
    second = [*([_LATE] if came == "before" else []), _PROMPT]
    gateway, client = fake_server(
        _PAUSED_BESIDE_THE_WRITER, second, [_LATE, *_RESEARCHER_DONE]
    )

    shown = [await _results(gateway, "go")]
    client.threads.states[THREAD_ID] = paused_thread_state("interrupt-1")
    shown += [await _results(gateway, _ANSWER), await _results(gateway, _ANSWER)]

    assert shown == (
        [[], ["call-2"], ["call-1"]]
        if came == "before"
        else [[], [], ["call-2", "call-1"]]
    )


async def test_a_new_message_shows_no_result_of_the_closed_pause():
    gateway, _ = fake_server(_PAUSED_BESIDE_THE_WRITER, [_LATE, message_delta("Next")])
    await _results(gateway, "go")

    assert await _results(gateway, "next") == []


async def test_a_message_waits_for_a_busy_thread_although_its_notice_fails():
    other = {"run_id": "other", "status": "running"}

    def refuse(text: str) -> None:
        other["status"] = "success"
        raise OSError("closed terminal")

    sink = MagicMock(**{"emit_notice.side_effect": refuse})
    gateway, client = fake_server([message_delta("hello")], events=sink)
    client.runs.rows.append(other)

    assert (await server_turn(gateway))[-1]["response"] == "hello"
    sink.emit_notice.assert_called_once()
