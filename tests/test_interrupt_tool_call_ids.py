"""Approval interrupts name their tool calls and the sub-agent that asks."""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from EvoScientist.config import EvoScientistConfig
from EvoScientist.EvoScientist import create_cli_agent
from EvoScientist.paths import Workspace
from EvoScientist.stream.emitter import StreamEventEmitter
from EvoScientist.stream.events import _SubagentRegistry, _V3EventProcessor

pytestmark = pytest.mark.usefixtures("no_mcp")


class _Scripted(GenericFakeChatModel):
    """Returns the scripted messages in order, for the main agent and its sub-agents alike."""

    def bind_tools(self, tools, **kwargs):
        return self


def _call(call_id: str, name: str, **args) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _agent(tmp_path, messages):
    cfg = EvoScientistConfig(enable_async_subagents=False, memory_workers_enabled=False)
    return create_cli_agent(
        workspace=Workspace(tmp_path),
        config=cfg,
        chat_model=_Scripted(messages=iter([*messages, *[AIMessage("extra")] * 4])),
        checkpointer=InMemorySaver(),
    )


_CONFIG = {"configurable": {"thread_id": "t", "hitl_suppressed": False}}


async def test_main_agent_approval_names_each_tool_call(tmp_path):
    agent = _agent(
        tmp_path,
        [
            AIMessage(
                "",
                tool_calls=[
                    _call("c1", "execute", command="echo 1 > one.txt"),
                    _call("c2", "execute", command="echo 2 > two.txt"),
                ],
            ),
            AIMessage("Done."),
        ],
    )

    result = await agent.ainvoke({"messages": [("user", "go")]}, config=_CONFIG)

    (interrupt,) = result["__interrupt__"]
    assert [
        request["tool_call_id"] for request in interrupt.value["action_requests"]
    ] == ["c1", "c2"]

    # The decisions sent back are unchanged.
    resumed = await agent.ainvoke(
        Command(
            resume={
                interrupt.id: {"decisions": [{"type": "approve"}, {"type": "approve"}]}
            }
        ),
        config=_CONFIG,
    )
    assert sorted(p.name for p in tmp_path.glob("*.txt")) == ["one.txt", "two.txt"]
    assert resumed["messages"][-1].text == "Done."


async def test_subagent_approval_names_its_tool_call(tmp_path):
    agent = _agent(
        tmp_path,
        [
            AIMessage(
                "",
                tool_calls=[
                    _call(
                        "t1",
                        "task",
                        subagent_type="general-purpose",
                        description="write a file",
                    )
                ],
            ),
            AIMessage("", tool_calls=[_call("s1", "execute", command="echo sub")]),
            AIMessage("Sub done."),
            AIMessage("Main done."),
        ],
    )

    result = await agent.ainvoke({"messages": [("user", "go")]}, config=_CONFIG)

    (interrupt,) = result["__interrupt__"]
    assert [r["tool_call_id"] for r in interrupt.value["action_requests"]] == ["s1"]


_PAYLOAD = {
    "action_requests": [
        {"name": "execute", "args": {"command": "ls"}, "tool_call_id": "s1"}
    ],
    "review_configs": [],
}


def _input_requested(
    namespace: list[str], interrupt_id: str = "i-1", payload: dict = _PAYLOAD
) -> dict:
    return {
        "method": "input.requested",
        "params": {
            "namespace": namespace,
            "data": {"interrupt_id": interrupt_id, "payload": payload},
        },
    }


def _processor() -> _V3EventProcessor:
    registry = _SubagentRegistry()
    registry.register(("tools:task-a",), "researcher")
    return _V3EventProcessor(StreamEventEmitter(), registry, None)


async def test_subagent_interrupt_carries_the_subagent_instance():
    events = await _processor().process(_input_requested(["tools:task-a"]))

    assert events == [
        {
            "type": "interrupt",
            "interrupt_id": "i-1",
            "action_requests": _PAYLOAD["action_requests"],
            "review_configs": [],
            "subagent": "researcher",
            "instance_id": "tools:task-a",
        }
    ]


async def test_main_agent_interrupt_names_no_subagent():
    (event,) = await _processor().process(_input_requested([]))

    assert "instance_id" not in event
    assert "subagent" not in event


async def test_interrupt_seen_again_without_its_namespace_is_shown_once():
    """The live event names the sub-agent; a read-back of thread state can
    give the same interrupt with no namespace."""
    processor = _processor()

    first = await processor.process(_input_requested(["tools:task-a"]))
    again = await processor.process(_input_requested([]))
    other = await processor.process(_input_requested([], interrupt_id="i-2"))

    assert [e["instance_id"] for e in first] == ["tools:task-a"]
    assert again == []
    assert [e["interrupt_id"] for e in other] == ["i-2"]


def test_state_interrupts_take_their_namespace_from_a_tools_task_only():
    """A sub-agent's pause sits in a ``tools`` task; a root hook's pause (the
    goal review, for instance) must not be taken for a sub-agent's."""
    from EvoScientist.gateway.server import _state_interrupts

    in_subagent = {"id": "i-sub", "value": _PAYLOAD}
    in_hook = {"id": "i-hook", "value": {"type": "ask_user", "questions": []}}
    state = {
        "interrupts": [in_subagent, in_hook],
        "tasks": [
            {"id": "task-a", "name": "tools", "interrupts": [in_subagent]},
            {
                "id": "task-g",
                "name": "GoalMiddleware.before_agent",
                "interrupts": [in_hook],
            },
        ],
    }

    assert [(i["id"], i["namespace"]) for i in _state_interrupts(state)] == [
        ("i-sub", ["tools:task-a"]),
        ("i-hook", []),
    ]


_QUESTION = {
    "type": "ask_user",
    "questions": [{"question": "Which dataset?", "type": "text"}],
    "tool_call_id": "q1",
}


@pytest.mark.parametrize(
    ("namespace", "asker"),
    [
        (["tools:task-a"], {"subagent": "researcher", "instance_id": "tools:task-a"}),
        ([], {}),
    ],
    ids=["sub-agent", "main agent"],
)
async def test_a_question_names_the_subagent_that_asks(namespace, asker):
    (event,) = await _processor().process(
        _input_requested(namespace, payload=_QUESTION)
    )

    assert event == {
        "type": "ask_user",
        "interrupt_id": "i-1",
        "questions": _QUESTION["questions"],
        "tool_call_id": "q1",
        **asker,
    }


def test_an_approval_for_a_call_without_an_id_has_an_empty_tool_call_id():
    """As the stream guide documents: the field is there, empty."""
    from langchain.agents.middleware import InterruptOnConfig

    from EvoScientist.middleware.hitl import ToolCallApprovalMiddleware

    middleware = ToolCallApprovalMiddleware(interrupt_on={"execute": True})
    request, _config = middleware._create_action_and_config(
        {"name": "execute", "args": {"command": "ls"}, "id": None},
        InterruptOnConfig(allowed_decisions=["approve", "reject"]),
        {"messages": []},
        None,
    )

    assert request["tool_call_id"] == ""
