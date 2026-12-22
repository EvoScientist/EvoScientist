"""Tests for ``EvoScientist.subagents._factory.build_async_subagent_graph``.

Pins the integration contract that the factory must request middleware
in async-safe mode (``for_async_subagent=True``). Without this, a future
refactor that drops the keyword argument would silently re-introduce
``AskUserMiddleware`` into the deployed graph and reproduce the
``interrupt()``-based deadlock the flag was added to prevent.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

# Imported before any patch is active: the module binds ``get_effective_config``
# at import, and a first import under the patch would freeze the mock in place.
import EvoScientist.EvoScientist  # noqa: F401
from EvoScientist.config import MemoryObservationWriter
from EvoScientist.memory import MemorySourceType


def _single_middleware(subagent: dict, class_name: str):
    matches = [m for m in subagent["middleware"] if type(m).__name__ == class_name]
    assert len(matches) == 1
    return matches[0]


def _assert_subagent_memory_middleware(subagent: dict, *, source_agent: str) -> None:
    memory_middleware = _single_middleware(subagent, "EvoMemoryMiddleware")
    lifecycle_middleware = _single_middleware(
        subagent,
        "EvoMemoryLifecycleMiddleware",
    )

    assert [tool.name for tool in memory_middleware.tools] == [
        "search_observations",
        "read_memory",
        "record_observation",
    ]
    assert lifecycle_middleware._source_type == MemorySourceType.SUBAGENT
    assert lifecycle_middleware._source_agent == source_agent
    assert lifecycle_middleware._project_id == memory_middleware.project_id


@patch("deepagents.create_deep_agent")
@patch("EvoScientist.EvoScientist._load_mcp_tools_cached", return_value={})
@patch("EvoScientist.EvoScientist._get_default_middleware", return_value=[])
@patch("EvoScientist.EvoScientist._get_default_backend")
@patch("EvoScientist.EvoScientist._ensure_chat_model")
@patch("EvoScientist.utils.load_subagents")
@patch("EvoScientist.config.apply_config_to_env")
@patch("EvoScientist.config.get_effective_config")
def test_factory_requests_async_safe_middleware(
    mock_get_cfg,
    mock_apply_env,
    mock_load_subs,
    mock_chat,
    mock_backend,
    mock_get_mw,
    mock_mcp,
    mock_create,
    workspace,
):
    """``build_async_subagent_graph`` must call ``_get_default_middleware``
    with ``for_async_subagent=True``.

    The bare argument call would silently include ``AskUserMiddleware`` in
    the deployed graph, which deadlocks via ``interrupt()`` (no UI in the
    langgraph dev subprocess to resume the interrupt).
    """
    # Minimal config stub so factory's `cfg.recursion_limit` access works.
    cfg = MagicMock()
    cfg.recursion_limit = 1_000_000
    cfg.memory_profile_enabled = True
    cfg.memory_observations_enabled = True
    cfg.memory_observation_writer = MemoryObservationWriter.ALL
    cfg.memory_workers_enabled = True
    mock_get_cfg.return_value = cfg
    # Factory looks up the requested name in the loaded subagent specs;
    # any matching name is fine.
    mock_load_subs.return_value = [
        {
            "name": "writing-agent",
            "system_prompt": "",
            "tools": [],
            "skills": ["/skills/"],
        }
    ]
    # ``create_deep_agent(...).with_config({...})`` chain — return something
    # chainable so the factory's terminal ``.with_config(...)`` doesn't blow up.
    mock_create.return_value.with_config.return_value = MagicMock()

    from EvoScientist.subagents._factory import build_async_subagent_graph

    build_async_subagent_graph("writing-agent", workspace=workspace)

    # The contract: factory MUST pass async-safe mode, the source agent name,
    # and its backend — the backend is what makes the per-run
    # SummarizationMiddleware subclass replace the frozen-window built-in in
    # the deployed graph (#466) — and the spec's own skills, which the skills
    # listing lists (#884).
    mock_get_mw.assert_called_once_with(
        workspace=workspace,
        work_dir=None,
        for_async_subagent=True,
        memory_source_agent="writing-agent",
        unattended=False,
        model_retry_honors_run_key=True,
        backend=mock_backend.return_value,
        chat_model=mock_chat.return_value,
        skills=["/skills/"],
    )
    subagents = mock_create.call_args.kwargs["subagents"]
    assert subagents[0]["name"] == "general-purpose"
    _assert_subagent_memory_middleware(
        subagents[0],
        source_agent="general-purpose",
    )


@patch("deepagents.create_deep_agent")
@patch("EvoScientist.EvoScientist._load_mcp_tools_cached", return_value={})
@patch("EvoScientist.EvoScientist._get_default_middleware", return_value=[])
@patch("EvoScientist.EvoScientist._get_default_backend")
@patch("EvoScientist.EvoScientist._ensure_chat_model")
@patch("EvoScientist.utils.load_subagents")
@patch("EvoScientist.config.apply_config_to_env")
@patch("EvoScientist.config.get_effective_config")
def test_factory_never_arms_approvals(
    mock_get_cfg,
    mock_apply_env,
    mock_load_subs,
    mock_chat,
    mock_backend,
    mock_get_mw,
    mock_mcp,
    mock_create,
    workspace,
):
    """Async sub-agent graphs must NEVER be armed for approvals.

    The main graph is always armed (``_build_hitl_interrupt_on``), but an armed
    async sub-agent would hang on its first ``execute`` — the parent holds only
    a ``task_id`` and cannot deliver approval. Pins the intentional asymmetry
    documented in ``_factory.py`` so always-arm never leaks into the children.
    """
    cfg = MagicMock()
    cfg.recursion_limit = 1_000_000
    cfg.memory_profile_enabled = True
    cfg.memory_observations_enabled = True
    cfg.memory_observation_writer = MemoryObservationWriter.ALL
    cfg.memory_workers_enabled = True
    mock_get_cfg.return_value = cfg
    mock_load_subs.return_value = [
        {"name": "writing-agent", "system_prompt": "", "tools": [], "skills": None}
    ]
    mock_create.return_value.with_config.return_value = MagicMock()

    from langchain.agents.middleware import HumanInTheLoopMiddleware

    from EvoScientist.subagents._factory import build_async_subagent_graph

    build_async_subagent_graph("writing-agent", workspace=workspace)

    kwargs = mock_create.call_args.kwargs
    assert "interrupt_on" not in kwargs
    # deepagents arms a sub-agent spec that carries its own ``interrupt_on``.
    assert not any(spec.get("interrupt_on") for spec in kwargs.get("subagents", ()))
    stacks = [
        kwargs.get("middleware", ()),
        *(spec.get("middleware", ()) for spec in kwargs.get("subagents", ())),
    ]
    assert not any(
        isinstance(m, HumanInTheLoopMiddleware) for stack in stacks for m in stack
    )


@patch("EvoScientist.EvoScientist._ensure_chat_model")
def test_inject_subagent_adds_memory_middleware(mock_model, workspace):
    mock_model.return_value = MagicMock(profile={"max_input_tokens": 200_000})

    from EvoScientist.EvoScientist import _inject_subagent_middleware

    subs = [{"name": "test-agent"}]

    _inject_subagent_middleware(subs, workspace=workspace)

    _assert_subagent_memory_middleware(subs[0], source_agent="test-agent")


@patch("EvoScientist.EvoScientist._ensure_chat_model")
@patch("EvoScientist.EvoScientist._ensure_config")
def test_inject_subagent_omits_memory_middleware_when_memory_disabled(
    mock_config, mock_model, workspace
):
    mock_model.return_value = MagicMock(profile={"max_input_tokens": 200_000})
    cfg = MagicMock()
    cfg.memory_profile_enabled = False
    cfg.memory_observations_enabled = False
    cfg.memory_observation_writer = MemoryObservationWriter.ALL
    cfg.memory_workers_enabled = True
    cfg.auxiliary_model = ""
    cfg.auxiliary_provider = ""
    mock_config.return_value = cfg

    from EvoScientist.EvoScientist import _inject_subagent_middleware

    subs = [{"name": "test-agent"}]

    _inject_subagent_middleware(subs, workspace=workspace)

    assert not [
        m
        for m in subs[0]["middleware"]
        if type(m).__name__ in {"EvoMemoryMiddleware", "EvoMemoryLifecycleMiddleware"}
    ]


@patch("EvoScientist.EvoScientist._ensure_chat_model")
@patch("EvoScientist.EvoScientist._ensure_config")
def test_inject_subagent_worker_only_observation_writer_keeps_live_tool_off(
    mock_config, mock_model, workspace
):
    mock_model.return_value = MagicMock(profile={"max_input_tokens": 200_000})
    cfg = MagicMock()
    cfg.memory_profile_enabled = False
    cfg.memory_observations_enabled = True
    cfg.memory_observation_writer = MemoryObservationWriter.WORKER
    cfg.memory_workers_enabled = True
    cfg.auxiliary_model = ""
    cfg.auxiliary_provider = ""
    mock_config.return_value = cfg

    from EvoScientist.EvoScientist import _inject_subagent_middleware

    subs = [{"name": "test-agent"}]

    _inject_subagent_middleware(subs, workspace=workspace)

    memory_middleware = _single_middleware(subs[0], "EvoMemoryMiddleware")
    lifecycle_middleware = _single_middleware(
        subs[0],
        "EvoMemoryLifecycleMiddleware",
    )
    assert [tool.name for tool in memory_middleware.tools] == [
        "search_observations",
        "read_memory",
    ]
    assert lifecycle_middleware._source_type == MemorySourceType.SUBAGENT


@patch(
    "EvoScientist.middleware.create_tool_selector_middleware",
    return_value=[MagicMock()],
)
@patch("EvoScientist.EvoScientist._ensure_chat_model")
@patch("EvoScientist.EvoScientist._ensure_config")
def test_all_observation_writer_schedules_turn_worker_without_profile_memory(
    mock_config, mock_chat, mock_tool_selector, workspace
):
    cfg = MagicMock()
    cfg.code_interpreter_timeout = 60
    cfg.enable_ask_user = False
    cfg.auto_mode = False
    cfg.auto_approve = False
    cfg.model_fallbacks = None
    cfg.memory_profile_enabled = False
    cfg.memory_observations_enabled = True
    cfg.memory_observation_writer = MemoryObservationWriter.ALL
    cfg.memory_workers_enabled = True
    cfg.auxiliary_model = ""
    cfg.auxiliary_provider = ""
    mock_config.return_value = cfg
    mock_chat.return_value = MagicMock(profile={"max_input_tokens": 200_000})

    from EvoScientist.EvoScientist import _get_default_middleware

    middleware = _get_default_middleware(workspace=workspace)
    memory_middleware = next(
        m for m in middleware if type(m).__name__ == "EvoMemoryMiddleware"
    )

    assert [tool.name for tool in memory_middleware.tools] == [
        "search_observations",
        "read_memory",
        "record_observation",
    ]
    lifecycle_middleware = next(
        m for m in middleware if type(m).__name__ == "EvoMemoryLifecycleMiddleware"
    )
    assert lifecycle_middleware._source_type == MemorySourceType.TURN


# ---------------------------------------------------------------------------
# Direct behavior test for ``_get_default_middleware`` filter
# ---------------------------------------------------------------------------
#
# The factory test above pins the *contract* (factory passes the flag).
# This test pins the *behavior* (the flag actually excludes
# AskUserMiddleware), so a future refactor that renames the flag or
# restructures the middleware list cannot silently re-introduce the
# interrupt-based deadlock.


@patch(
    "EvoScientist.middleware.create_tool_selector_middleware",
    return_value=[MagicMock()],
)
@patch("EvoScientist.EvoScientist._ensure_chat_model")
@patch("EvoScientist.EvoScientist._ensure_config")
def test_async_subagent_mode_filters_ask_user(
    mock_config, mock_chat, mock_tool_selector, workspace
):
    """``_get_default_middleware(for_async_subagent=True)`` must drop
    ``AskUserMiddleware`` even when ``enable_ask_user`` is on.

    Without mocking the middleware list itself: we let the real list be
    constructed and assert ``AskUserMiddleware`` is absent. Mocks here
    cover only the heavy dependencies (chat model, tool-selector) that
    the middleware list builder pulls in transitively.
    """
    cfg = MagicMock()
    cfg.code_interpreter_timeout = 60
    cfg.enable_ask_user = True  # would normally include AskUserMiddleware
    cfg.auto_mode = False
    cfg.auto_approve = False
    cfg.model_fallbacks = None
    cfg.memory_profile_enabled = True
    cfg.memory_observations_enabled = True
    cfg.memory_observation_writer = MemoryObservationWriter.ALL
    cfg.memory_workers_enabled = True
    cfg.auxiliary_model = ""
    cfg.auxiliary_provider = ""
    mock_config.return_value = cfg
    mock_chat.return_value = MagicMock(profile={"max_input_tokens": 200_000})

    from EvoScientist.EvoScientist import _get_default_middleware
    from EvoScientist.middleware.ask_user import AskUserMiddleware

    # CLI / in-process path includes AskUserMiddleware …
    cli_mw = _get_default_middleware(workspace=workspace)
    assert any(isinstance(m, AskUserMiddleware) for m in cli_mw), (
        "Sanity check: with enable_ask_user=True and CLI mode, "
        "AskUserMiddleware should be present."
    )

    # … but the async-subagent path filters it out.
    async_mw = _get_default_middleware(workspace=workspace, for_async_subagent=True)
    assert not any(isinstance(m, AskUserMiddleware) for m in async_mw), (
        "AskUserMiddleware leaked into async sub-agent middleware — its "
        "interrupt() call deadlocks the deployed graph (no UI to resume)."
    )


@patch(
    "EvoScientist.middleware.create_tool_selector_middleware",
    return_value=[MagicMock()],
)
@patch("EvoScientist.EvoScientist._ensure_chat_model")
@patch("EvoScientist.EvoScientist._ensure_config")
def test_async_subagent_disables_tool_selector_stream_tracking(
    mock_config, mock_chat, mock_tool_selector, workspace
):
    """Async subagents still select tools, but must not drive main-agent UI state."""
    cfg = MagicMock()
    cfg.code_interpreter_timeout = 60
    cfg.enable_ask_user = False
    cfg.auto_mode = False
    cfg.auto_approve = False
    cfg.model_fallbacks = None
    cfg.memory_profile_enabled = True
    cfg.memory_observations_enabled = True
    cfg.memory_observation_writer = MemoryObservationWriter.ALL
    cfg.memory_workers_enabled = True
    cfg.auxiliary_model = ""
    cfg.auxiliary_provider = ""
    mock_config.return_value = cfg
    mock_chat.return_value = MagicMock(profile={"max_input_tokens": 200_000})

    from EvoScientist.EvoScientist import _get_default_middleware
    from EvoScientist.middleware.events import NoOpSink

    _get_default_middleware(workspace=workspace, for_async_subagent=True)

    # Async subagents still select tools, but are wired to the silent NoOpSink
    # so they never drive the main-agent tool-selection widget.
    mock_tool_selector.assert_called_once()
    assert isinstance(mock_tool_selector.call_args.kwargs["events"], NoOpSink)


@patch(
    "EvoScientist.middleware.create_per_run_summarization_middleware",
    return_value=MagicMock(name="summarization"),
)
@patch(
    "EvoScientist.middleware.create_tool_selector_middleware",
    return_value=[MagicMock()],
)
@patch("EvoScientist.EvoScientist._ensure_chat_model")
@patch("EvoScientist.EvoScientist._ensure_config")
def test_main_agent_mounts_the_grader_after_our_other_after_agent_hooks(
    mock_config, mock_chat, mock_tool_selector, mock_summarization, workspace, tmp_path
):
    from deepagents.backends import FilesystemBackend

    cfg = MagicMock()
    cfg.code_interpreter_timeout = 60
    cfg.enable_ask_user = False
    cfg.auto_mode = False
    cfg.auto_approve = False
    cfg.model_fallbacks = None
    cfg.memory_profile_enabled = True
    cfg.memory_observations_enabled = True
    cfg.memory_observation_writer = MemoryObservationWriter.ALL
    cfg.memory_workers_enabled = True
    cfg.auxiliary_model = ""
    cfg.auxiliary_provider = ""
    mock_config.return_value = cfg
    mock_chat.return_value = MagicMock(profile={"max_input_tokens": 200_000})

    from EvoScientist.EvoScientist import _get_default_middleware
    from EvoScientist.message_meta import this_run_messages
    from EvoScientist.middleware.rubric import EvoRubricMiddleware

    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    main = _get_default_middleware(workspace=workspace, backend=backend)

    from langchain.agents.middleware.types import AgentMiddleware

    def _has(m, *hooks):
        # The tool selector and summarization are mocked in this test.
        return isinstance(m, AgentMiddleware) and any(
            getattr(type(m), hook) is not getattr(AgentMiddleware, hook)
            for hook in hooks
        )

    # End hooks run in reverse list order, so the grader must be the last
    # middleware that has one; what follows it may only shape model calls.
    with_end_hook = [m for m in main if _has(m, "after_agent", "aafter_agent")]
    grader = with_end_hook[-1]
    assert isinstance(grader, EvoRubricMiddleware)
    assert grader.max_iterations == 3
    assert grader._prepare_run_messages is this_run_messages
    assert grader._require_run_marker is True
    after_grader = main[main.index(grader) + 1 :]
    assert [type(m).__name__ for m in after_grader] == ["GoalContextMiddleware"]
    assert not _has(
        after_grader[0], "before_agent", "abefore_agent", "after_agent", "aafter_agent"
    )
    names = [type(m).__name__ for m in main]
    assert {"EvoMemoryLifecycleMiddleware", "EvoCodeInterpreterMiddleware"} <= set(
        names[: main.index(grader)]
    )
    # The goal's start hook answers a request before any other start hook.
    assert names[0] == "GoalMiddleware"

    sub = _get_default_middleware(
        workspace=workspace, backend=backend, for_async_subagent=True
    )
    assert not any(isinstance(m, EvoRubricMiddleware) for m in sub)

    no_backend = _get_default_middleware(workspace=workspace)
    assert not any(isinstance(m, EvoRubricMiddleware) for m in no_backend)
