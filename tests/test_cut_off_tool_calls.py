"""A reply the output limit cuts off inside a tool call, on the real main agent."""

from __future__ import annotations

import json

import httpx
import openrouter
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from EvoScientist.config import EvoScientistConfig
from EvoScientist.EvoScientist import create_cli_agent
from EvoScientist.llm import get_chat_model
from EvoScientist.middleware import model_fallback
from EvoScientist.middleware.error_normalization import ModelOutputTruncatedError
from EvoScientist.paths import Workspace
from EvoScientist.stream.events import stream_agent_events
from tests.fakes.goal import Scripted, tool_call

pytestmark = pytest.mark.usefixtures("no_mcp")

CONFIG = {"configurable": {"thread_id": "t"}}
WHOLE = tool_call("write_file", "c1", file_path="/whole.txt", content="all of it")
CUT = tool_call("write_file", "c2", file_path="/cut.txt", content="half of i")
# The same half call where it was parsed strictly; merged chunks complete it.
UNPARSED = {
    "type": "invalid_tool_call",
    "name": "write_file",
    "args": '{"file_path": "/cut.txt", "content": "half of i',
    "id": "c2",
    "error": None,
}
MALFORMED = {**UNPARSED, "name": "ls", "args": '{"path": "a "b""}', "id": "c0"}


def _cut_off(*tool_calls: dict, unparsed: tuple = (), **metadata) -> AIMessage:
    return AIMessage(
        "Working on it.",
        tool_calls=list(tool_calls),
        invalid_tool_calls=list(unparsed),
        response_metadata=metadata or {"finish_reason": "length"},
    )


def _agent(tmp_path, model):
    return create_cli_agent(
        workspace=Workspace(tmp_path),
        config=EvoScientistConfig(
            enable_async_subagents=False, memory_workers_enabled=False
        ),
        chat_model=model,
        checkpointer=InMemorySaver(),
    )


def _say(text: str) -> dict:
    return {"messages": [("user", text)]}


def _written(tmp_path) -> list[str]:
    return sorted(p.name for p in tmp_path.glob("*.txt"))


@pytest.mark.parametrize(
    ("reply", "written"),
    [
        (_cut_off(WHOLE, CUT, finish_reason="MAX_TOKENS"), ["whole.txt"]),
        (_cut_off(WHOLE, unparsed=(UNPARSED,)), ["whole.txt"]),
        (_cut_off(unparsed=(UNPARSED,), finish_reason="tool_calls"), []),
        (_cut_off(unparsed=({**UNPARSED, "args": "{]"},)), []),
        (_cut_off(CUT, unparsed=(MALFORMED,)), []),
        (_cut_off(WHOLE, unparsed=(MALFORMED, UNPARSED)), ["whole.txt"]),
        (_cut_off(CUT, stop_reason="model_context_window_exceeded"), []),
        (_cut_off(CUT, finish_reason="lengthlength"), []),
        (_cut_off({**WHOLE, "id": ""}, {**CUT, "id": " "}), ["whole.txt"]),
    ],
    ids=[
        "parsed",
        "unparsed",
        "unparsed and said to be finished",
        "malformed alone",
        "parsed after a malformed one",
        "unparsed after a malformed one",
        "full context",
        "reason sent twice",
        "calls without an id",
    ],
)
async def test_only_the_cut_off_call_is_held_back_and_the_model_is_told(
    tmp_path, reply, written
):
    model = Scripted(replies=[reply, "In smaller parts, then."])
    done = await _agent(tmp_path, model).ainvoke(_say("go"), config=CONFIG)

    assert _written(tmp_path) == written
    assert done["messages"][-1].text == "In smaller parts, then."
    _system, _user, sent, *results = model.seen[1]
    calls = [*sent.tool_calls, *sent.invalid_tool_calls]
    assert len(calls) == len(reply.tool_calls) + len(reply.invalid_tool_calls)
    assert [call["id"] for call in calls] == [r.tool_call_id for r in results]
    (told,) = [r for r in results if "output limit" in r.text]
    assert told.tool_call_id == sent.tool_calls[-1]["id"]
    assert (told.name, told.status) == ("write_file", "error")


async def test_the_terminal_shows_at_once_that_the_call_did_not_run(tmp_path):
    model = Scripted(replies=[_cut_off(WHOLE, CUT), "In smaller parts, then."])
    events = stream_agent_events(_agent(tmp_path, model), "go", "t")
    assert [
        (event["type"], event.get("id"), event.get("success"))
        async for event in events
        if event["type"] in ("text", "tool_call", "tool_result")
    ] == [
        ("text", None, None),
        ("tool_call", "c1", None),
        ("tool_call", "c2", None),
        ("tool_result", "c2", False),
        ("tool_result", "c1", True),
        ("text", None, None),
    ]


@pytest.mark.parametrize("stream_mode", ["messages", "values"])
async def test_openrouter_names_the_limit_only_in_the_providers_own_reason(
    tmp_path, stream_mode
):
    """The model is asked for a stream only when the run streams its messages."""
    args = json.dumps({"file_path": "/cut.txt", "content": "closed by the ser"})
    half = {"name": "write_file", "arguments": args}
    call = {"index": 0, "id": "c2", "type": "function", "function": half}
    streamed = []
    replies = iter(
        [
            ({"tool_calls": [call]}, "tool_calls", "length"),
            # An odd value must not fail the reply.
            ({"content": "In smaller parts, then."}, "stop", 0),
        ]
    )

    def respond(request) -> httpx.Response:
        message, reason, native = next(replies)
        stream = json.loads(request.content)["stream"]
        streamed.append(stream)
        choice = {
            "index": 0,
            "delta" if stream else "message": {"role": "assistant", **message},
            "finish_reason": reason,
            "native_finish_reason": native,
        }
        kind = "chat.completion.chunk" if stream else "chat.completion"
        body = {"id": "g", "object": kind, "created": 0, "model": "m"}
        body |= {"choices": [choice], "system_fingerprint": None}
        if not stream:
            return httpx.Response(200, json=body)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"data: {json.dumps(body)}\n\n",
        )

    server = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    client = openrouter.OpenRouter(api_key="k", async_client=server)
    model = get_chat_model("m/m", provider="openrouter", api_key="k", client=client)
    agent = _agent(tmp_path, model)
    async for _ in agent.astream(_say("go"), config=CONFIG, stream_mode=stream_mode):
        pass

    assert streamed == [stream_mode == "messages"] * 2
    assert _written(tmp_path) == []


async def test_a_cut_off_command_is_not_put_up_for_approval(tmp_path):
    """A later command is, also when the server gives it the same id again."""
    replies = [
        _cut_off(
            tool_call("execute", "c1", command="echo a > a.txt"),
            tool_call("execute", "c2", command="echo b > b.txt"),
        ),
        AIMessage("", tool_calls=[tool_call("execute", "c2", command="echo c")]),
    ]
    agent = _agent(tmp_path, Scripted(replies=replies))
    parked = await agent.ainvoke(_say("go"), config=CONFIG)
    (first,) = parked["__interrupt__"]
    approve = Command(resume={first.id: {"decisions": [{"type": "approve"}]}})
    parked = await agent.ainvoke(approve, config=CONFIG)
    (second,) = parked["__interrupt__"]

    assert _written(tmp_path) == ["a.txt"]
    assert [
        [request["args"]["command"] for request in interrupt.value["action_requests"]]
        for interrupt in (first, second)
    ] == [["echo a > a.txt"], ["echo c"]]


async def test_three_replies_in_a_row_that_get_nothing_done_fail_the_turn(tmp_path):
    # LangChain adds a result of its own to the request for the malformed call.
    lost = [_cut_off(CUT, unparsed=({**MALFORMED, "id": f"m{i}"},)) for i in range(8)]
    model = Scripted(replies=[*lost[:2], _cut_off(WHOLE, CUT), *lost[2:]])
    agent = _agent(tmp_path, model)
    for asked in (6, 9):
        with pytest.raises(ModelOutputTruncatedError, match="output-token limit"):
            await agent.ainvoke(_say("go"), config=CONFIG)
        assert len(model.seen) == asked
    assert _written(tmp_path) == ["whole.txt"]


async def test_the_third_try_goes_to_a_fallback_model(tmp_path, monkeypatch):
    """Its reply takes the place of the third one, also on the screen."""
    fallback = Scripted(replies=["In smaller parts, then."])
    monkeypatch.setattr("EvoScientist.llm.models.get_chat_model", lambda **_: fallback)
    model_fallback.set_fallback_chain([("fallback-model", "openai")])
    try:
        model = Scripted(replies=[_cut_off({**CUT, "id": f"c{i}"}) for i in range(3)])
        events = [
            event
            async for event in stream_agent_events(_agent(tmp_path, model), "go", "t")
        ]
    finally:
        model_fallback._reset_chain_initialization()
    assert [len(m.seen) for m in (model, fallback)] == [3, 1]
    assert [e["id"] for e in events if e["type"] == "tool_result"] == ["c0", "c1"]
    (lost,) = [e for e in events if e["type"] == "model_output_discarded"]
    assert lost["discarded"]["tool_call_ids"] == ["c2"]
    assert events[-1]["response"].split("\n\n") == [
        "Working on it.",
        "Working on it.",
        "In smaller parts, then.",
    ]
