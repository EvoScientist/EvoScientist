"""Tests for the auxiliary-model resolver and its middleware scoping.

Covers ``EvoScientist.EvoScientist._ensure_auxiliary_chat_model`` (fallback to
the main model when unset) and the wiring in ``_get_default_middleware`` that
grades with the auxiliary model while keeping context editing on the main
model.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import EvoScientist.EvoScientist as E


@pytest.fixture(autouse=True)
def _reset_model_caches(monkeypatch):
    """Isolate the module-level model caches per test."""
    monkeypatch.setattr(E, "_chat_model", None, raising=False)
    monkeypatch.setattr(E, "_chat_model_key", None, raising=False)
    monkeypatch.setattr(E, "_auxiliary_chat_model", None, raising=False)
    monkeypatch.setattr(E, "_auxiliary_chat_model_key", None, raising=False)


def _cfg(**over):
    base = {
        "model": "main-m",
        "provider": "main-p",
        "auxiliary_model": "",
        "auxiliary_provider": "",
    }
    base.update(over)
    return SimpleNamespace(**base)


class TestAuxiliaryResolver:
    def test_empty_returns_main_instance(self, monkeypatch):
        main = object()
        monkeypatch.setattr(E, "_ensure_config", lambda config=None: _cfg())
        monkeypatch.setattr(E, "_ensure_chat_model", lambda: main)
        assert E._ensure_auxiliary_chat_model() is main

    def test_aux_equal_to_main_reuses_main_instance(self, monkeypatch):
        main = object()
        monkeypatch.setattr(
            E,
            "_ensure_config",
            lambda config=None: _cfg(
                auxiliary_model="main-m", auxiliary_provider="main-p"
            ),
        )
        monkeypatch.setattr(E, "_ensure_chat_model", lambda: main)
        assert E._ensure_auxiliary_chat_model() is main

    def test_set_builds_auxiliary(self, monkeypatch):
        fake = object()
        get_chat_model = MagicMock(return_value=fake)
        monkeypatch.setattr(
            E,
            "_ensure_config",
            lambda config=None: _cfg(
                auxiliary_model="aux-m", auxiliary_provider="aux-p"
            ),
        )
        monkeypatch.setattr("EvoScientist.llm.get_chat_model", get_chat_model)
        assert E._ensure_auxiliary_chat_model() is fake
        get_chat_model.assert_called_once_with(model="aux-m", provider="aux-p")

    def test_empty_provider_falls_back_to_main_provider(self, monkeypatch):
        get_chat_model = MagicMock(return_value=object())
        monkeypatch.setattr(
            E,
            "_ensure_config",
            lambda config=None: _cfg(auxiliary_model="aux-m", auxiliary_provider=""),
        )
        monkeypatch.setattr("EvoScientist.llm.get_chat_model", get_chat_model)
        E._ensure_auxiliary_chat_model()
        get_chat_model.assert_called_once_with(model="aux-m", provider="main-p")

    def test_set_chat_model_resets_aux_cache(self, monkeypatch):
        monkeypatch.setattr(E, "_auxiliary_chat_model", object(), raising=False)
        monkeypatch.setattr(E, "_auxiliary_chat_model_key", ("x", "y"), raising=False)
        monkeypatch.setattr(
            "EvoScientist.llm.get_chat_model", MagicMock(return_value=object())
        )
        E.set_chat_model("new-m", "new-p")
        assert E._auxiliary_chat_model is None
        assert E._auxiliary_chat_model_key is None


def _mock_cfg():
    cfg = MagicMock()
    cfg.code_interpreter_timeout = 60
    cfg.enable_ask_user = False
    cfg.auto_mode = False
    cfg.auto_approve = False
    cfg.model_fallbacks = None
    cfg.auxiliary_model = ""
    cfg.auxiliary_provider = ""
    return cfg


def _model():
    return MagicMock(profile={"max_input_tokens": 200_000})


class TestAuxiliaryMiddlewareScope:
    """``_get_default_middleware`` routes only the right components to aux."""

    def _build(self, workspace, **kwargs):
        """The models of the grader and of context editing."""
        with (
            patch("EvoScientist.middleware.rubric.create_rubric_middleware") as rubric,
            patch(
                "EvoScientist.middleware.create_context_editing_middleware"
            ) as context_editing,
        ):
            E._get_default_middleware(
                workspace=workspace, backend=SimpleNamespace(), **kwargs
            )
        return rubric.call_args.kwargs["model"], context_editing.call_args.args[0]

    def test_the_grader_uses_the_auxiliary_model(self, workspace):
        main_model, aux_model = _model(), _model()
        with (
            patch.object(E, "_ensure_config", return_value=_mock_cfg()),
            patch.object(E, "_ensure_chat_model", return_value=main_model),
            patch.object(E, "_ensure_auxiliary_chat_model", return_value=aux_model),
        ):
            assert self._build(workspace) == (aux_model, main_model)

    @pytest.mark.parametrize("auxiliary", [("", ""), ("new-aux", "aux-provider")])
    def test_pure_path_reads_the_threaded_config(self, workspace, auxiliary):
        cfg = _mock_cfg()
        cfg.model, cfg.provider = "new-main", "new-provider"
        cfg.auxiliary_model, cfg.auxiliary_provider = auxiliary
        main_model, aux_model = _model(), _model()
        with (
            patch.object(E, "_ensure_config", side_effect=AssertionError),
            patch.object(E, "_ensure_chat_model", side_effect=AssertionError),
            patch.object(E, "_ensure_auxiliary_chat_model", side_effect=AssertionError),
            patch("EvoScientist.llm.get_chat_model", return_value=aux_model) as build,
        ):
            models = self._build(workspace, cfg=cfg, chat_model=main_model)

        if auxiliary == ("", ""):
            assert models == (main_model, main_model)
        else:
            assert models == (aux_model, main_model)
            build.assert_called_once_with(model="new-aux", provider="aux-provider")
