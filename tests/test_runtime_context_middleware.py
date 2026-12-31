from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import SystemMessage

from EvoScientist.middleware.runtime_context import (
    RuntimeContextMiddleware,
)


def _request():
    request = SimpleNamespace(
        state={},
        runtime=object(),
        system_message=SystemMessage(content="base system"),
    )
    request.override = lambda **kwargs: SimpleNamespace(
        **{
            "state": request.state,
            "runtime": request.runtime,
            "system_message": kwargs.get("system_message", request.system_message),
        }
    )
    return request


def _system_text(modified) -> str:
    system_message = modified.system_message
    assert system_message is not None
    return str(system_message.content)


def _mock_config():
    cfg = MagicMock()
    cfg.enable_ask_user = False
    cfg.auto_mode = False
    cfg.auto_approve = False
    cfg.model_fallbacks = None
    cfg.auxiliary_model = ""
    cfg.auxiliary_provider = ""
    cfg.code_interpreter_timeout = 60
    cfg.code_interpreter_max_result_chars = 6000
    return cfg


def test_runtime_context_injects_current_date_and_timezone():
    middleware = RuntimeContextMiddleware(
        now_fn=lambda: datetime(2026, 6, 2, 12, 0, tzinfo=UTC)
    )

    modified = middleware.modify_request(_request())
    system_text = _system_text(modified)

    assert "<runtime_context>" in system_text
    assert "Current date: 2026-06-02" in system_text
    assert "Local timezone: UTC (UTC+00:00)" in system_text
    assert "today" in system_text


@patch("EvoScientist.EvoScientist._ensure_chat_model")
@patch("EvoScientist.EvoScientist._ensure_config")
def test_default_middleware_includes_runtime_context(
    mock_config, mock_model, workspace
):
    mock_config.return_value = _mock_config()
    mock_model.return_value = MagicMock(profile={"max_input_tokens": 200_000})

    from EvoScientist.EvoScientist import _get_default_middleware

    middleware = _get_default_middleware(workspace=workspace)

    assert any(isinstance(m, RuntimeContextMiddleware) for m in middleware)


@pytest.mark.parametrize("for_async_subagent", [True, False])
@patch("EvoScientist.backends.sandboxed_write_folders", return_value=["`/env`"])
@patch("EvoScientist.backends.sandboxed_work_dir", return_value="/ws")
@patch("EvoScientist.EvoScientist._ensure_chat_model")
@patch("EvoScientist.EvoScientist._ensure_config")
def test_on_a_sandboxed_run_only_an_async_subagent_is_told_where_commands_write(
    mock_config,
    mock_model,
    mock_work_dir,
    mock_write_folders,
    workspace,
    for_async_subagent,
):
    """An async sub-agent gets no shell guidance, so its turn names the
    folders; the main agent's prompt already does."""
    mock_config.return_value = _mock_config()
    mock_model.return_value = MagicMock(profile={"max_input_tokens": 200_000})

    from EvoScientist.EvoScientist import _get_default_middleware

    middleware = _get_default_middleware(
        workspace=workspace, for_async_subagent=for_async_subagent
    )

    (runtime,) = [m for m in middleware if isinstance(m, RuntimeContextMiddleware)]
    system_text = _system_text(runtime.modify_request(_request()))
    assert "/ws" in system_text
    assert (
        "Commands write only in the work folder, `$TMPDIR`, `/env`." in system_text
    ) is for_async_subagent


@patch("EvoScientist.EvoScientist._ensure_chat_model")
def test_configured_subagent_middleware_includes_runtime_context(mock_model, workspace):
    mock_model.return_value = MagicMock(profile={"max_input_tokens": 200_000})

    from EvoScientist.EvoScientist import _inject_subagent_middleware

    subs = [{"name": "test-agent"}]
    _inject_subagent_middleware(subs, workspace=workspace)

    assert any(isinstance(m, RuntimeContextMiddleware) for m in subs[0]["middleware"])
