"""Approval middleware whose requests name the tool call they gate.

LangChain's ``HumanInTheLoopMiddleware`` in its default batched mode builds
each action request as ``{name, args, description}``, so a frontend can only
match an approval to its tool call by name and arguments. This subclass adds
the call's ``tool_call_id``; the decisions sent back stay the same. It also
asks nothing about a call that already has a result, and gives a call that
came without an id one when it is answered.
"""

from __future__ import annotations

from itertools import takewhile
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import ToolMessage

from .tool_history_repair import _is_blank_tool_call_id

if TYPE_CHECKING:
    from langchain.agents.middleware.human_in_the_loop import (
        ActionRequest,
        Decision,
        InterruptOnConfig,
        ReviewConfig,
    )
    from langchain.agents.middleware.types import AgentState
    from langchain_core.messages import ToolCall
    from langgraph.runtime import Runtime


class ToolCallApprovalMiddleware(HumanInTheLoopMiddleware):
    """``HumanInTheLoopMiddleware`` with each request's ``tool_call_id``."""

    @property
    def name(self) -> str:
        # The pause is found by its node, ``HumanInTheLoopMiddleware.after_model``.
        return HumanInTheLoopMiddleware.__name__

    def _should_interrupt(
        self,
        tool_call: ToolCall,
        config: InterruptOnConfig,
        state: AgentState[Any],
        runtime: Runtime[Any],
    ) -> bool:
        # A call with a result will not run, such as one the output limit cut off.
        # Only this reply's results count: some servers use the same id again.
        results = takewhile(
            lambda m: isinstance(m, ToolMessage), reversed(state["messages"])
        )
        if any(m.tool_call_id == tool_call["id"] for m in results):
            return False
        return super()._should_interrupt(tool_call, config, state, runtime)

    def _create_action_and_config(
        self,
        tool_call: ToolCall,
        config: InterruptOnConfig,
        state: AgentState[Any],
        runtime: Runtime[Any],
    ) -> tuple[ActionRequest, ReviewConfig]:
        action_request, review_config = super()._create_action_and_config(
            tool_call, config, state, runtime
        )
        action_request["tool_call_id"] = tool_call.get("id") or ""  # type: ignore[typeddict-unknown-key]
        return action_request, review_config

    def _process_decision(
        self, decision: Decision, tool_call: ToolCall, config: InterruptOnConfig
    ) -> tuple[ToolCall | None, ToolMessage | None]:
        # LangChain drops an edit of a call without an id, and one result
        # answers every call with the same id.
        if _is_blank_tool_call_id(tool_call.get("id")):
            tool_call = {**tool_call, "id": str(uuid4())}
        return super()._process_decision(decision, tool_call, config)
