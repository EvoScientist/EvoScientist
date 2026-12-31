"""Interrupt prompts name the sub-agent that asks."""

from __future__ import annotations

import pytest

from EvoScientist.stream.emitter import StreamEventEmitter
from EvoScientist.stream.events import _StreamEventProcessor, _SubagentRegistry
from tests.fakes.stream import stream_part

_PAYLOAD = {
    "action_requests": [
        {"name": "execute", "args": {"command": "ls"}, "tool_call_id": "s1"}
    ],
    "review_configs": [],
}


def _input_requested(
    namespace: list[str], interrupt_id: str = "i-1", payload: dict = _PAYLOAD
) -> dict:
    data = {"interrupt_id": interrupt_id, "payload": payload}
    return stream_part("input.requested", data, namespace)


def _processor() -> _StreamEventProcessor:
    registry = _SubagentRegistry()
    registry.register(("tools:task-a",), "researcher")
    return _StreamEventProcessor(StreamEventEmitter(), registry, None)


def test_interrupt_seen_again_without_its_namespace_is_shown_once():
    """The live event names the sub-agent; a read-back of thread state can
    give the same interrupt with no namespace."""
    processor = _processor()

    first = processor.process(_input_requested(["tools:task-a"]))
    again = processor.process(_input_requested([]))
    other = processor.process(_input_requested([], interrupt_id="i-2"))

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
def test_a_question_names_the_subagent_that_asks(namespace, asker):
    (event,) = _processor().process(_input_requested(namespace, payload=_QUESTION))

    assert event == {
        "type": "ask_user",
        "interrupt_id": "i-1",
        "questions": _QUESTION["questions"],
        "tool_call_id": "q1",
        **asker,
    }
