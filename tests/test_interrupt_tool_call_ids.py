"""Interrupt prompts name the sub-agent that asks."""

from __future__ import annotations

import pytest
from langgraph.types import Interrupt

from tests.fakes.stream import (
    FakeStreamAgent,
    FakeSubagent,
    collect_events,
    stream_part,
)

_APPROVAL = {
    "action_requests": [
        {"name": "execute", "args": {"command": "ls"}, "tool_call_id": "s1"}
    ],
    "review_configs": [],
}
_QUESTION = {
    "type": "ask_user",
    "questions": [{"question": "Which dataset?", "type": "text"}],
    "tool_call_id": "q1",
}
_RESEARCHER = {"subagent": "researcher", "instance_id": "tools:task-a"}


@pytest.mark.parametrize(
    ("namespace", "asker"),
    [
        (("tools:task-a",), _RESEARCHER),
        (("tools:task-a", "tools:helper"), _RESEARCHER),
        ((), {}),
    ],
    ids=["sub-agent", "its helper", "main agent"],
)
@pytest.mark.parametrize("asked", [_APPROVAL, _QUESTION], ids=["approval", "question"])
async def test_a_prompt_names_the_subagent_that_asks(asked, namespace, asker):
    """LangGraph reports a nested interrupt again at the root, under the same
    id: it is one prompt."""
    update = {"__interrupt__": (Interrupt(value=asked, id="i-1"),)}
    agent = FakeStreamAgent(
        [stream_part("updates", update, namespace), stream_part("updates", update)],
        subagents=[FakeSubagent(("tools:task-a",), "researcher")],
    )

    (prompt,) = (e for e in await collect_events(agent) if "interrupt_id" in e)

    fields = {key: value for key, value in asked.items() if key != "type"}
    assert prompt == {
        "type": asked.get("type", "interrupt"),
        "interrupt_id": "i-1",
        **fields,
        **asker,
    }
