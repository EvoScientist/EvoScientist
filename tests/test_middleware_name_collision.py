"""deepagents 0.7.0 merges caller middleware into its default stack by `.name`:
a name match silently REPLACES the built-in. None of EvoScientist's middleware
may collide unintentionally. TodoListMiddleware is deliberately absent from
the forbidden set: we pass it on purpose and replacing a profile-added
instance (e.g. the Codex harness profile's) with our identical one is
desired dedup.

SummarizationMiddleware and SkillsMiddleware stay in the forbidden set for the
no-backend list. The per-run summarization subclass (#466) and the skills
listing (#884) are appended only when a backend is supplied; those two
deliberate overlaps are asserted separately.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

DEEPAGENTS_BASE_STACK_NAMES = {
    "SkillsMiddleware",
    "FilesystemMiddleware",
    "SubAgentMiddleware",
    "SummarizationMiddleware",
    "PatchToolCallsMiddleware",
    "AsyncSubAgentMiddleware",
    "AnthropicPromptCachingMiddleware",
}


def test_no_name_collision_with_deepagents_base_stack(workspace):
    from EvoScientist.EvoScientist import _get_default_middleware

    ours = {m.name for m in _get_default_middleware(workspace=workspace)}
    assert not ours & DEEPAGENTS_BASE_STACK_NAMES

    ours_async = {
        m.name
        for m in _get_default_middleware(workspace=workspace, for_async_subagent=True)
    }
    assert not ours_async & DEEPAGENTS_BASE_STACK_NAMES


@patch(
    "EvoScientist.middleware.create_tool_selector_middleware",
    return_value=[MagicMock(), MagicMock()],
)
@patch("EvoScientist.EvoScientist._ensure_chat_model")
@patch("EvoScientist.EvoScientist._ensure_config")
@pytest.mark.parametrize(
    ("kwargs", "sources"),
    [
        # As the main agent and the async expert container build it: by default.
        ({}, ["/skills/"]),
        ({"for_async_subagent": True, "skills": ["/skills/team/"]}, ["/skills/team/"]),
        ({"for_async_subagent": True, "skills": None}, None),
    ],
)
def test_backend_summarization_and_skills_are_the_only_deliberate_collisions(
    mock_config, mock_model, mock_ts, workspace, kwargs, sources
):
    from EvoScientist.EvoScientist import _get_default_middleware
    from EvoScientist.middleware.skills_listing import SkillsListingMiddleware
    from EvoScientist.middleware.summarization import (
        _PerRunLimitsSummarizationMiddleware,
    )

    mock_model.return_value = MagicMock(profile={"max_input_tokens": 200_000})
    cfg = MagicMock()
    cfg.code_interpreter_timeout = 60
    cfg.enable_ask_user = False
    cfg.auto_approve = False
    cfg.auxiliary_model = ""
    cfg.auxiliary_provider = ""
    mock_config.return_value = cfg

    mw = _get_default_middleware(
        workspace=workspace, backend=SimpleNamespace(), **kwargs
    )
    overlap = [m for m in mw if m.name in DEEPAGENTS_BASE_STACK_NAMES]
    listing = [m for m in overlap if isinstance(m, SkillsListingMiddleware)]
    assert [m.sources for m in listing] == ([sources] if sources else [])
    assert [m.name for m in overlap if m not in listing] == ["SummarizationMiddleware"]
    assert isinstance(overlap[-1], _PerRunLimitsSummarizationMiddleware)
