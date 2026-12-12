"""Tests for the ask_user middleware, stream events, state, and UI helpers."""

from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# BeforeValidator: _coerce_questions_list
# ---------------------------------------------------------------------------


class TestCoerceQuestionsList:
    """Test _coerce_questions_list() — the BeforeValidator that handles
    LLMs serializing the questions param as a JSON string instead of a list."""

    def test_json_string_parsed_to_list(self):
        from EvoScientist.middleware.ask_user import _coerce_questions_list

        raw = '[{"question": "Which dataset?", "type": "text"}]'
        result = _coerce_questions_list(raw)
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["question"] == "Which dataset?"
        assert _coerce_questions_list("[]") == []

    def test_list_passthrough(self):
        from EvoScientist.middleware.ask_user import _coerce_questions_list

        data = [{"question": "Q?", "type": "text"}]
        result = _coerce_questions_list(data)
        assert result is data  # same object, no copy

    def test_non_list_json_string_passthrough(self):
        from EvoScientist.middleware.ask_user import _coerce_questions_list

        # JSON object string should NOT be parsed (not a list)
        raw = '{"question": "Q?", "type": "text"}'
        result = _coerce_questions_list(raw)
        assert result == raw  # returned as-is

    def test_invalid_json_string_passthrough(self):
        from EvoScientist.middleware.ask_user import _coerce_questions_list

        raw = "not json at all"
        result = _coerce_questions_list(raw)
        assert result == raw

    def test_non_string_non_list_passthrough(self):
        from EvoScientist.middleware.ask_user import _coerce_questions_list

        assert _coerce_questions_list(42) == 42
        assert _coerce_questions_list(None) is None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidateQuestions:
    """Test _validate_questions()."""

    def test_empty_list_raises(self):
        from EvoScientist.middleware.ask_user import _validate_questions

        with pytest.raises(ValueError, match="at least one question"):
            _validate_questions([])

    def test_missing_question_text_raises(self):
        from EvoScientist.middleware.ask_user import _validate_questions

        with pytest.raises(ValueError, match="non-empty 'question' text"):
            _validate_questions([{"question": "", "type": "text"}])

    def test_wrong_type_raises(self):
        from EvoScientist.middleware.ask_user import _validate_questions

        with pytest.raises(ValueError, match="unsupported"):
            _validate_questions([{"question": "Q?", "type": "radio"}])

    def test_multiple_choice_no_choices_raises(self):
        from EvoScientist.middleware.ask_user import _validate_questions

        with pytest.raises(ValueError, match="non-empty 'choices' list"):
            _validate_questions([{"question": "Q?", "type": "multiple_choice"}])

    def test_text_with_choices_raises(self):
        from EvoScientist.middleware.ask_user import _validate_questions

        with pytest.raises(ValueError, match="must not define 'choices'"):
            _validate_questions(
                [
                    {
                        "question": "Q?",
                        "type": "text",
                        "choices": [{"value": "A"}],
                    }
                ]
            )

    def test_valid_text_question(self):
        from EvoScientist.middleware.ask_user import _validate_questions

        # Should not raise
        _validate_questions([{"question": "What dataset?", "type": "text"}])

    def test_valid_multiple_choice_question(self):
        from EvoScientist.middleware.ask_user import _validate_questions

        _validate_questions(
            [
                {
                    "question": "Which?",
                    "type": "multiple_choice",
                    "choices": [{"value": "A"}, {"value": "B"}],
                }
            ]
        )


# ---------------------------------------------------------------------------
# _parse_answers
# ---------------------------------------------------------------------------


class TestParseAnswers:
    """Test _parse_answers()."""

    def test_answered_status(self):
        from EvoScientist.middleware.ask_user import _parse_answers

        questions = [{"question": "Q1?", "type": "text"}]
        result = _parse_answers(
            {"answers": ["my answer"], "status": "answered"},
            questions,
            "tc_1",
        )
        assert hasattr(result, "update")
        msgs = result.update["messages"]
        assert len(msgs) == 1
        assert "Q: Q1?" in msgs[0].content
        assert "A: my answer" in msgs[0].content

    def test_cancelled_status(self):
        from EvoScientist.middleware.ask_user import _parse_answers

        questions = [{"question": "Q1?", "type": "text"}]
        result = _parse_answers(
            {"status": "cancelled"},
            questions,
            "tc_1",
        )
        msgs = result.update["messages"]
        assert "(cancelled)" in msgs[0].content

    def test_malformed_payload_non_dict(self):
        from EvoScientist.middleware.ask_user import _parse_answers

        questions = [{"question": "Q1?", "type": "text"}]
        result = _parse_answers("not a dict", questions, "tc_1")
        msgs = result.update["messages"]
        assert "(error:" in msgs[0].content

    def test_missing_answers_key(self):
        from EvoScientist.middleware.ask_user import _parse_answers

        questions = [{"question": "Q1?", "type": "text"}]
        result = _parse_answers(
            {"status": "answered"},
            questions,
            "tc_1",
        )
        msgs = result.update["messages"]
        assert "(error:" in msgs[0].content

    def test_unknown_status(self):
        from EvoScientist.middleware.ask_user import _parse_answers

        questions = [{"question": "Q1?", "type": "text"}]
        result = _parse_answers(
            {"answers": ["x"], "status": "unknown_status"},
            questions,
            "tc_1",
        )
        msgs = result.update["messages"]
        assert "(error:" in msgs[0].content


# ---------------------------------------------------------------------------
# Middleware class
# ---------------------------------------------------------------------------


class TestAskUserMiddleware:
    """Test AskUserMiddleware initialization and tool creation."""

    def test_init_creates_tool(self):
        from EvoScientist.middleware.ask_user import AskUserMiddleware

        mw = AskUserMiddleware()
        assert len(mw.tools) == 1
        assert mw.tools[0].name == "ask_user"

    def test_system_prompt_defaults_and_overrides(self):
        from EvoScientist.middleware.ask_user import (
            ASK_USER_SYSTEM_PROMPT,
            AskUserMiddleware,
        )

        assert AskUserMiddleware().system_prompt == ASK_USER_SYSTEM_PROMPT
        mw = AskUserMiddleware(system_prompt="custom prompt")
        assert mw.system_prompt == "custom prompt"


# ---------------------------------------------------------------------------
# Stream event emitter
# ---------------------------------------------------------------------------


class TestStreamEmitter:
    """Test ask_user_interrupt event creation."""

    def test_ask_user_interrupt_event_structure(self):
        from EvoScientist.stream.emitter import StreamEventEmitter

        emitter = StreamEventEmitter()
        event = emitter.ask_user_interrupt(
            interrupt_id="default",
            questions=[{"question": "Q?", "type": "text"}],
            tool_call_id="tc_1",
        )
        assert event.type == "ask_user"
        assert event.data["type"] == "ask_user"
        assert event.data["interrupt_id"] == "default"
        assert event.data["tool_call_id"] == "tc_1"
        assert len(event.data["questions"]) == 1

    def test_ask_user_interrupt_default_tool_call_id(self):
        from EvoScientist.stream.emitter import StreamEventEmitter

        emitter = StreamEventEmitter()
        event = emitter.ask_user_interrupt("ns1", [])
        assert event.data["tool_call_id"] == ""


# ---------------------------------------------------------------------------
# Stream state
# ---------------------------------------------------------------------------


class TestStreamState:
    """Test StreamState handling of ask_user events."""

    def test_handle_ask_user_sets_pending(self):
        from EvoScientist.stream.state import StreamState

        state = StreamState()
        event = {
            "type": "ask_user",
            "interrupt_id": "default",
            "questions": [{"question": "Q?", "type": "text"}],
            "tool_call_id": "tc_1",
        }
        result = state.handle_event(event)
        assert result == "ask_user"
        assert state.pending_ask_user is not None
        assert state.pending_ask_user["tool_call_id"] == "tc_1"

    def test_ask_user_does_not_affect_pending_interrupt(self):
        from EvoScientist.stream.state import StreamState

        state = StreamState()
        event = {
            "type": "ask_user",
            "interrupt_id": "default",
            "questions": [],
            "tool_call_id": "tc_1",
        }
        state.handle_event(event)
        assert state.pending_interrupt is None
        assert state.pending_ask_user is not None


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestConfig:
    """Test enable_ask_user config field."""

    def test_default_is_true(self):
        from EvoScientist.config.settings import EvoScientistConfig

        cfg = EvoScientistConfig()
        assert cfg.enable_ask_user is True

    def test_auto_mode_default_is_false(self):
        from EvoScientist.config.settings import EvoScientistConfig

        cfg = EvoScientistConfig()
        assert cfg.auto_mode is False


@patch("EvoScientist.middleware.create_tool_selector_middleware", return_value=[])
@patch("EvoScientist.EvoScientist._ensure_chat_model")
@patch("EvoScientist.EvoScientist._ensure_config")
def test_auto_approve_still_includes_ask_user_middleware(
    mock_config, mock_model, mock_tool_selector, workspace
):
    cfg = MagicMock()
    cfg.code_interpreter_timeout = 60
    cfg.enable_ask_user = True
    cfg.auto_approve = True
    cfg.auto_mode = False
    cfg.auxiliary_model = ""
    cfg.auxiliary_provider = ""
    mock_config.return_value = cfg
    mock_model.return_value = MagicMock(profile={"max_input_tokens": 200_000})

    from EvoScientist.EvoScientist import _get_default_middleware

    type_names = [
        type(m).__name__ for m in _get_default_middleware(workspace=workspace)
    ]
    assert "AskUserMiddleware" in type_names


@patch("EvoScientist.middleware.create_tool_selector_middleware", return_value=[])
@patch("EvoScientist.EvoScientist._ensure_chat_model")
@patch("EvoScientist.EvoScientist._ensure_config")
def test_auto_mode_disables_ask_user_middleware(
    mock_config, mock_model, mock_tool_selector, workspace
):
    cfg = MagicMock()
    cfg.code_interpreter_timeout = 60
    cfg.enable_ask_user = True
    cfg.auto_approve = True
    cfg.auto_mode = True
    cfg.auxiliary_model = ""
    cfg.auxiliary_provider = ""
    mock_config.return_value = cfg
    mock_model.return_value = MagicMock(profile={"max_input_tokens": 200_000})

    from EvoScientist.EvoScientist import _get_default_middleware

    type_names = [
        type(m).__name__ for m in _get_default_middleware(workspace=workspace)
    ]
    assert "AskUserMiddleware" not in type_names


@patch("EvoScientist.middleware.create_tool_selector_middleware", return_value=[])
@patch("EvoScientist.EvoScientist._ensure_chat_model")
@patch("EvoScientist.EvoScientist._ensure_config")
def test_for_async_subagent_omits_ask_user_middleware(
    mock_config, mock_model, mock_tool_selector, workspace
):
    """``AskUserMiddleware`` uses ``interrupt()`` to wait on user input.

    Async sub-agents run in the langgraph dev subprocess where the parent
    only holds a ``task_id`` and has no UI path to surface or resume an
    interrupt. Including ``AskUserMiddleware`` would deadlock the
    sub-agent the first time the LLM calls ``ask_user``. The
    ``for_async_subagent=True`` flag must suppress it even when the user
    has globally enabled ``ask_user``.
    """
    cfg = MagicMock()
    cfg.code_interpreter_timeout = 60
    cfg.enable_ask_user = True
    cfg.auto_approve = False
    cfg.auto_mode = False
    cfg.auxiliary_model = ""
    cfg.auxiliary_provider = ""
    mock_config.return_value = cfg
    mock_model.return_value = MagicMock(profile={"max_input_tokens": 200_000})

    from EvoScientist.EvoScientist import _get_default_middleware

    # Sanity: with the default flag, ask_user IS present.
    default_names = [
        type(m).__name__ for m in _get_default_middleware(workspace=workspace)
    ]
    assert "AskUserMiddleware" in default_names

    # With for_async_subagent=True, ask_user is suppressed.
    async_mw = _get_default_middleware(workspace=workspace, for_async_subagent=True)
    async_names = [type(m).__name__ for m in async_mw]
    assert "AskUserMiddleware" not in async_names
    # Other middleware must remain — only ask_user is filtered.
    assert "ConfigurableModelMiddleware" in async_names
    # By isinstance, not name: the list carries the per-run trigger subclass
    # of ContextEditingMiddleware.
    from langchain.agents.middleware import ContextEditingMiddleware

    assert any(isinstance(m, ContextEditingMiddleware) for m in async_mw)
    assert "ModelFallbackMiddleware" in async_names


# ---------------------------------------------------------------------------
# Rich CLI prompt (mocking input)
# ---------------------------------------------------------------------------


class TestRichCLIPrompt:
    """Test _resolve_ask_user_prompt with mocked questionary."""

    def test_text_question_returns_answered(self):
        from unittest.mock import MagicMock

        from EvoScientist.stream.display import _resolve_ask_user_prompt

        data = {
            "questions": [{"question": "What dataset?", "type": "text"}],
            "tool_call_id": "tc_1",
        }
        mock_text = MagicMock()
        mock_text.return_value.ask.return_value = "CIFAR-10"
        with patch("questionary.text", mock_text):
            result = _resolve_ask_user_prompt(data)
        assert result["status"] == "answered"
        assert result["answers"] == ["CIFAR-10"]

    def test_keyboard_interrupt_returns_cancelled(self):
        from unittest.mock import MagicMock

        from EvoScientist.stream.display import _resolve_ask_user_prompt

        data = {
            "questions": [{"question": "What?", "type": "text"}],
            "tool_call_id": "tc_1",
        }
        # questionary returns None when user presses Ctrl+C
        mock_text = MagicMock()
        mock_text.return_value.ask.return_value = None
        with patch("questionary.text", mock_text):
            result = _resolve_ask_user_prompt(data)
        assert result["status"] == "cancelled"

    def test_empty_questions_returns_empty(self):
        from EvoScientist.stream.display import _resolve_ask_user_prompt

        data = {"questions": [], "tool_call_id": "tc_1"}
        result = _resolve_ask_user_prompt(data)
        assert result["status"] == "answered"
        assert result["answers"] == []

    def test_multiple_choice_selection(self):
        from unittest.mock import MagicMock

        from EvoScientist.stream.display import _resolve_ask_user_prompt

        data = {
            "questions": [
                {
                    "question": "Which?",
                    "type": "multiple_choice",
                    "choices": [{"value": "CIFAR-10"}, {"value": "ImageNet"}],
                }
            ],
            "tool_call_id": "tc_1",
        }
        mock_select = MagicMock()
        mock_select.return_value.ask.return_value = "ImageNet"
        with patch("questionary.select", mock_select):
            result = _resolve_ask_user_prompt(data)
        assert result["status"] == "answered"
        assert result["answers"] == ["ImageNet"]

    def test_multiple_choice_other_option(self):
        from unittest.mock import MagicMock

        from EvoScientist.stream.display import _resolve_ask_user_prompt

        data = {
            "questions": [
                {
                    "question": "Which?",
                    "type": "multiple_choice",
                    "choices": [{"value": "CIFAR-10"}, {"value": "ImageNet"}],
                }
            ],
            "tool_call_id": "tc_1",
        }
        mock_select = MagicMock()
        mock_select.return_value.ask.return_value = "Other (type your answer)"
        mock_text = MagicMock()
        mock_text.return_value.ask.return_value = "custom dataset"
        with (
            patch("questionary.select", mock_select),
            patch("questionary.text", mock_text),
        ):
            result = _resolve_ask_user_prompt(data)
        assert result["status"] == "answered"
        assert result["answers"] == ["custom dataset"]


# ---------------------------------------------------------------------------
# TUI widget
# ---------------------------------------------------------------------------


async def test_ask_user_widget_answered_message_carries_the_answers():
    from textual.app import App

    from EvoScientist.cli.widgets.ask_user_widget import AskUserWidget

    class Host(App):
        def __init__(self):
            super().__init__()
            self.answered: list[list[str]] = []

        def compose(self):
            yield AskUserWidget([{"question": "Which dataset?", "type": "text"}])

        def on_ask_user_widget_answered(self, message):
            self.answered.append(message.answers)

    app = Host()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press(*"mnist", "enter")
        await pilot.pause()

    assert app.answered == [["mnist"]]
