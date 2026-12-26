"""A server event that holds half an emoji is still sent."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Interrupt, Send
from langgraph_api.serde import json_dumpb

import EvoScientist.llm.patches  # noqa: F401 - installs the patch


def _event(text: str) -> dict:
    call = {"name": "execute", "args": {"command": text}, "id": "one"}
    return {
        "messages": [
            HumanMessage(text, id="h"),
            AIMessage([{"type": "text", "text": text}], tool_calls=[call], id="a"),
            ToolMessage(text, tool_call_id="one", id="t"),
        ],
        "tasks": [Send("tools", call)],
        "__interrupt__": (Interrupt({"action_requests": [call]}, id="pause"),),
    }


def test_an_unpaired_surrogate_becomes_a_question_mark():
    """UTF-8 cannot encode one, and an event that cannot be encoded ends the run."""
    assert json_dumpb(_event("half \ud83d")) == json_dumpb(_event("half ?"))
