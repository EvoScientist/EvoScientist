"""Unit tests for EvoScientist.middleware.utils helpers.

Focuses on the ``system_message`` composition primitives shared across
middleware modules, and on the DeepSeek copies of ``disable_thinking``.
"""

from __future__ import annotations

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI

from EvoScientist.middleware.utils import (
    disable_thinking,
    replace_block_by_sentinel,
)


class TestReplaceBlockBySentinel:
    """``replace_block_by_sentinel`` swaps the block containing the sentinel
    for a replacement text block, preserving every other block. Used by
    ``ExpertSkillLoaderMiddleware`` to inject the persona in place of the
    graph's fallback block while keeping the base-stack sections intact."""

    _SENTINEL = "__TEST_PERSONA_SLOT__"

    def test_swaps_matching_block(self):
        original = SystemMessage(
            content=[
                {"type": "text", "text": f"{self._SENTINEL}\n\nfallback"},
                {"type": "text", "text": "## `task` (subagent spawner)"},
                {"type": "text", "text": "## Skills System"},
            ]
        )
        result = replace_block_by_sentinel(original, self._SENTINEL, "persona body")
        assert result is not None
        block_texts = [b.get("text", "") for b in result.content_blocks]
        assert block_texts == [
            "persona body",
            "## `task` (subagent spawner)",
            "## Skills System",
        ]

    def test_returns_none_when_sentinel_missing(self):
        """Signal path: caller decides fallback policy (typically log + append)
        so a deepagents refactor degrades gracefully instead of hard-failing."""
        original = SystemMessage(
            content=[
                {"type": "text", "text": "## `task` (subagent spawner)"},
                {"type": "text", "text": "## Skills System"},
            ]
        )
        assert replace_block_by_sentinel(original, self._SENTINEL, "persona") is None

    def test_returns_none_when_message_is_none(self):
        assert replace_block_by_sentinel(None, self._SENTINEL, "persona") is None


def _deepseek_model(monkeypatch, **kwargs):
    from EvoScientist.llm.deepseek import EvoChatDeepSeek

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    return EvoChatDeepSeek(model="deepseek-v4-pro", **kwargs)


def test_disable_thinking_deepseek_sets_request_field(monkeypatch):
    """DeepSeek thinking is a server-side default; the helper copy must
    disable it in the request body, or a forced tool_choice is rejected
    ("Thinking mode does not support this tool_choice")."""
    model = _deepseek_model(monkeypatch)
    safe = disable_thinking(model)

    assert safe is not model
    assert safe.extra_body == {"thinking": {"type": "disabled"}}
    assert model.extra_body is None  # original untouched
    assert type(safe) is type(model)


def test_disable_thinking_deepseek_preserves_extra_body(monkeypatch):
    model = _deepseek_model(monkeypatch, extra_body={"custom": 1})
    safe = disable_thinking(model)

    assert safe.extra_body == {"custom": 1, "thinking": {"type": "disabled"}}
    assert model.extra_body == {"custom": 1}


def test_disable_thinking_of_other_clients_at_deepseek():
    """A Claude or OpenAI client can point there, each with its own field."""
    claude = ChatAnthropic(
        model="deepseek-v4-pro",
        api_key="sk-test",
        base_url="https://api.deepseek.com/anthropic",
        thinking={"type": "enabled", "budget_tokens": 2048},
    )
    gpt = ChatOpenAI(
        model="deepseek-v4-pro",
        api_key="sk-test",
        base_url="https://api.deepseek.com/v1",
        reasoning={"effort": "high"},
    )

    assert disable_thinking(claude).thinking is None
    assert disable_thinking(gpt).reasoning is None
