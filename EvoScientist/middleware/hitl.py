"""Approval middleware whose requests name the tool call they gate.

LangChain's ``HumanInTheLoopMiddleware`` in its default batched mode builds
each action request as ``{name, args, description}``, so a frontend can only
match an approval to its tool call by name and arguments. This subclass adds
the call's ``tool_call_id``; the decisions sent back stay the same.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langchain.agents.middleware import HumanInTheLoopMiddleware

if TYPE_CHECKING:
    from langchain.agents.middleware.human_in_the_loop import (
        ActionRequest,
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
