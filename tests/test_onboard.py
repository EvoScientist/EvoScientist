"""Tests for EvoScientist onboarding wizard."""

import os
import subprocess
from contextlib import contextmanager
from unittest.mock import MagicMock, Mock, patch

import pytest
from prompt_toolkit.formatted_text import fragment_list_to_text

from EvoScientist.config import EvoScientistConfig
from EvoScientist.config.onboard.wizard import _skills_workspace
from EvoScientist.paths import Workspace
from tests.fakes.common import plain


@contextmanager
def _patch_all_questionary(mock_q):
    """Patch ``questionary`` in every onboard submodule that imports it.

    The wizard delegates to step functions across multiple submodules
    (steps/helpers/channels/style/wizard), and each submodule binds its own
    ``questionary`` name at import time. Patching just one location wouldn't
    intercept calls made from the others.

    Also forces ``_check_npx`` to True so the skills-step easter egg never
    probes the host: on runners where npx is missing/slow, ``_ensure_npx``
    would otherwise fire an extra ``questionary.confirm`` and shift the
    mocked side_effect sequences (platform-dependent StopIteration).
    """
    with (
        patch("EvoScientist.config.onboard.wizard.questionary", mock_q),
        patch("EvoScientist.config.onboard.steps.questionary", mock_q),
        patch("EvoScientist.config.onboard.helpers.questionary", mock_q),
        patch("EvoScientist.config.onboard.channels.questionary", mock_q),
        patch("EvoScientist.config.onboard.style.questionary", mock_q),
        patch("EvoScientist.config.onboard.helpers._check_npx", return_value=True),
    ):
        yield mock_q


# =============================================================================
# Test constants
# =============================================================================


class TestSharedConstantsAlignment:
    """Drift guard: the canonical valid-value sets in
    ``EvoScientist.config.onboard.constants`` must match the actual
    ``Choice(value=...)`` ids built by the interactive step functions in
    ``steps.py``. Without this, adding a new provider to one file but not
    the other would silently break either CLI flag validation or the
    interactive picker.
    """

    def test_provider_constants_match_step_choices(self):
        """Every value in `_step_provider`'s Choice list must be in
        ``VALID_PROVIDERS`` — and vice versa."""
        from unittest.mock import MagicMock, patch

        from EvoScientist.config.onboard.constants import VALID_PROVIDERS
        from EvoScientist.config.onboard.steps import _step_provider

        # Intercept questionary.select to capture the choices list before
        # any user prompt happens.
        captured = {}

        def _capture(*args, **kwargs):
            captured["choices"] = kwargs.get("choices") or (
                args[1] if len(args) > 1 else []
            )
            fake = MagicMock()
            fake.ask.return_value = "anthropic"
            return fake

        with patch(
            "EvoScientist.config.onboard.steps.questionary.select",
            side_effect=_capture,
        ):
            _step_provider(EvoScientistConfig())

        actual_provider_ids = {c.value for c in captured["choices"]}
        assert actual_provider_ids == set(VALID_PROVIDERS), (
            "VALID_PROVIDERS in constants.py drifted from _step_provider's "
            f"choices. Only-in-constants: {set(VALID_PROVIDERS) - actual_provider_ids}; "
            f"only-in-choices: {actual_provider_ids - set(VALID_PROVIDERS)}"
        )

    @staticmethod
    def _offered_values(step) -> set:
        """The ``Choice`` values *step* offers in its ``questionary.select``."""
        captured = {}

        def _capture(*args, **kwargs):
            captured["choices"] = kwargs["choices"]
            fake = MagicMock()
            fake.ask.return_value = kwargs["choices"][-1].value
            return fake

        with patch(
            "EvoScientist.config.onboard.steps.questionary.select",
            side_effect=_capture,
        ):
            picked = step(EvoScientistConfig())
        assert picked == captured["choices"][-1].value
        return {c.value for c in captured["choices"]}

    def test_ui_constants_match_step_choices(self):
        from EvoScientist.config.onboard.constants import VALID_UI_BACKENDS
        from EvoScientist.config.onboard.steps import _step_ui_backend

        assert self._offered_values(_step_ui_backend) == set(VALID_UI_BACKENDS)

    def test_workspace_mode_constants_match_step_choices(self):
        from EvoScientist.config.onboard.constants import VALID_WORKSPACE_MODES
        from EvoScientist.config.onboard.steps import _step_workspace

        assert self._offered_values(_step_workspace) == set(VALID_WORKSPACE_MODES)

    def test_valid_providers_aligns_with_provider_table(self):
        """The provider table in ``provider_keys`` has exactly one row per
        provider in ``VALID_PROVIDERS``: an unknown provider is an error, not
        an OpenAI fallback, so a missing row would break that provider."""
        from EvoScientist.config.onboard.constants import VALID_PROVIDERS
        from EvoScientist.config.provider_keys import PROVIDERS

        assert set(PROVIDERS) == set(VALID_PROVIDERS)

    def test_provider_key_fields_exist_on_config(self):
        """Every key and base URL field in the table is a config field."""
        from dataclasses import fields

        from EvoScientist.config.provider_keys import KEY_SPECS

        names = {f.name for f in fields(EvoScientistConfig)}
        for provider, spec in KEY_SPECS.items():
            for attr in (spec.key_field, spec.base_url_field):
                assert attr is None or attr in names, (provider, attr)

    def test_provider_key_info_rejects_unknown_provider(self):
        from EvoScientist.config.onboard.helpers import _provider_key_info

        with pytest.raises(KeyError):
            _provider_key_info(EvoScientistConfig(), "no-such-provider")


class TestOAuthModeReconcile:
    def test_reconcile_preserves_auxiliary_openai_oauth(self):
        from EvoScientist.config.onboard.wizard import _reconcile_oauth_modes

        config = EvoScientistConfig(
            provider="minimax",
            auxiliary_provider="openai",
            auxiliary_model="gpt-6-luna",
            openai_auth_mode="oauth",
            anthropic_auth_mode="oauth",
        )

        _reconcile_oauth_modes(config)

        assert config.openai_auth_mode == "oauth"
        assert config.anthropic_auth_mode == "api_key"

    def test_reconcile_preserves_auxiliary_provider_without_model(self):
        from EvoScientist.config.onboard.wizard import _reconcile_oauth_modes

        config = EvoScientistConfig(
            provider="minimax",
            auxiliary_provider="openai",
            auxiliary_model="",
            openai_auth_mode="oauth",
        )

        _reconcile_oauth_modes(config)

        assert config.openai_auth_mode == "oauth"

    def test_reconcile_preserves_fallback_anthropic_oauth(self):
        from EvoScientist.config.onboard.wizard import _reconcile_oauth_modes

        config = EvoScientistConfig(
            provider="minimax",
            model_fallbacks="claude-sonnet-4-5:anthropic",
            anthropic_auth_mode="oauth",
        )

        _reconcile_oauth_modes(config)

        assert config.anthropic_auth_mode == "oauth"


# =============================================================================
# Test Validators
# =============================================================================


class TestValidateAtlasCloudKey:
    def test_empty_key_skipped(self):
        from EvoScientist.config.onboard.validators import validate_atlascloud_key

        is_valid, msg = validate_atlascloud_key("")
        assert is_valid is True
        assert "Skipped" in msg

    @pytest.mark.parametrize("status", [200, 404])
    def test_accepts_authenticated_sentinel_statuses(self, status):
        from EvoScientist.config.onboard.validators import validate_atlascloud_key

        with patch("httpx.post") as mock_post:
            mock_post.return_value.status_code = status
            is_valid, msg = validate_atlascloud_key("atlas-key")

        assert is_valid is True
        assert msg == "Valid"
        payload = mock_post.call_args.kwargs["json"]
        assert payload["model"] == "atlascloud/auth-preflight"
        assert payload["max_tokens"] == 1

    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_rejection_is_invalid(self, status):
        from EvoScientist.config.onboard.validators import validate_atlascloud_key

        with patch("httpx.post") as mock_post:
            mock_post.return_value.status_code = status
            is_valid, msg = validate_atlascloud_key("bad-key")

        assert is_valid is False
        assert msg == "Invalid API key"

    def test_insufficient_balance_means_valid_key(self):
        """402 fires before model resolution, so auth passed — key is valid."""
        from EvoScientist.config.onboard.validators import validate_atlascloud_key

        with patch("httpx.post") as mock_post:
            mock_post.return_value.status_code = 402
            is_valid, msg = validate_atlascloud_key("atlas-key")

        assert is_valid is True
        assert "insufficient balance" in msg.lower()

    @pytest.mark.parametrize("status", [400, 429, 500])
    def test_transient_status_is_inconclusive(self, status):
        from EvoScientist.config.onboard.validators import validate_atlascloud_key

        with patch("httpx.post") as mock_post:
            mock_post.return_value.status_code = status
            is_valid, msg = validate_atlascloud_key("atlas-key")

        assert is_valid is False
        assert "inconclusive" in msg.lower()


class TestValidateNovitaKey:
    def test_empty_key_skipped(self):
        from EvoScientist.config.onboard.validators import validate_novita_key

        is_valid, msg = validate_novita_key("")
        assert is_valid is True
        assert "Skipped" in msg

    @pytest.mark.parametrize("status", [200, 404])
    def test_accepts_authenticated_sentinel_statuses(self, status):
        from EvoScientist.config.onboard.validators import validate_novita_key

        with patch("httpx.post") as mock_post:
            mock_post.return_value.status_code = status
            is_valid, msg = validate_novita_key("novita-key")

        assert is_valid is True
        assert msg == "Valid"
        payload = mock_post.call_args.kwargs["json"]
        assert payload["model"] == "novita/auth-preflight"
        assert payload["max_tokens"] == 1

    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_rejection_is_invalid(self, status):
        from EvoScientist.config.onboard.validators import validate_novita_key

        with patch("httpx.post") as mock_post:
            mock_post.return_value.status_code = status
            is_valid, msg = validate_novita_key("bad-key")

        assert is_valid is False
        assert msg == "Invalid API key"

    @pytest.mark.parametrize("status", [400, 429, 500])
    def test_transient_status_is_inconclusive(self, status):
        from EvoScientist.config.onboard.validators import validate_novita_key

        with patch("httpx.post") as mock_post:
            mock_post.return_value.status_code = status
            is_valid, msg = validate_novita_key("novita-key")

        assert is_valid is False
        assert "inconclusive" in msg.lower()


class TestValidateXiaomiKey:
    @staticmethod
    def _run(status, body, **kwargs):
        import httpx
        import openai

        from EvoScientist.config.onboard.validators import validate_xiaomi_key

        seen = []

        def handler(request):
            seen.append(request)
            return httpx.Response(status, json=body)

        real = openai.OpenAI
        with patch(
            "openai.OpenAI",
            side_effect=lambda **kw: real(
                **kw,
                http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            ),
        ) as client_cls:
            result = validate_xiaomi_key("sk-mimo", **kwargs)
        assert client_cls.call_args.kwargs["timeout"] == 10
        assert client_cls.call_args.kwargs["max_retries"] == 0
        return result, seen

    def test_empty_key_skipped(self):
        from EvoScientist.config.onboard.validators import validate_xiaomi_key

        assert validate_xiaomi_key("") == (True, "Skipped (no key provided)")

    def test_valid_key_lists_models(self):
        (is_valid, msg), seen = self._run(
            200, {"object": "list", "data": [{"id": "mimo-v2.6-pro"}]}
        )

        assert (is_valid, msg) == (True, "Valid")
        assert str(seen[0].url) == "https://api.xiaomimimo.com/v1/models"
        assert seen[0].headers["authorization"] == "Bearer sk-mimo"

    def test_token_plan_region_lists_models_on_its_own_host(self):
        (is_valid, _), seen = self._run(
            200,
            {"object": "list", "data": []},
            base_url="https://token-plan-sgp.xiaomimimo.com/anthropic",
        )

        assert is_valid is True
        assert str(seen[0].url) == "https://token-plan-sgp.xiaomimimo.com/v1/models"

    def test_auth_rejection_is_invalid(self):
        body = {
            "error": {
                "message": "Invalid API Key",
                "param": "Please provide valid API Key",
                "code": "401",
                "type": "invalid_key",
            }
        }
        (is_valid, msg), _ = self._run(401, body)

        assert (is_valid, msg) == (False, "Invalid API key")


# =============================================================================
# Test Step Functions (Mocked questionary)
# =============================================================================


class TestStepPortsRenderConfiguredHost:
    """The wizard's confirmation lines used to hard-code ``127.0.0.1`` /
    ``localhost``, which lies once a bind host is pinned to a real interface.
    They now render whatever the configured host resolves to."""

    def _capture(self, step, config, answer=""):
        printed: list[str] = []
        with (
            patch("EvoScientist.config.onboard.steps.questionary") as mock_q,
            patch("EvoScientist.config.onboard.steps.console") as mock_console,
            patch(
                "EvoScientist.langgraph_dev.manager._is_port_occupied",
                lambda *_a, **_kw: False,
            ),
            patch(
                "EvoScientist.langgraph_dev.manager.is_langgraph_dev_running",
                lambda *_a, **_kw: False,
            ),
        ):
            mock_q.text.return_value.ask.return_value = answer
            mock_console.print.side_effect = lambda *a, **k: printed.append(str(a[0]))
            step(config)
        return "\n".join(printed)

    def test_langgraph_dev_step_shows_pinned_interface(self):
        from EvoScientist.config.onboard.steps import _step_langgraph_dev_port

        config = EvoScientistConfig(
            langgraph_dev_port=6174, langgraph_dev_host="192.168.1.5"
        )
        assert "http://192.168.1.5:6174" in self._capture(
            _step_langgraph_dev_port, config
        )

    def test_langgraph_dev_step_shows_loopback_for_wildcard(self):
        """A wildcard bind is reported as loopback — that is the address this
        machine's own browser opens."""
        from EvoScientist.config.onboard.steps import _step_langgraph_dev_port

        config = EvoScientistConfig(
            langgraph_dev_port=6174, langgraph_dev_host="0.0.0.0"
        )
        assert "http://127.0.0.1:6174" in self._capture(
            _step_langgraph_dev_port, config
        )

    def test_webui_step_shows_pinned_interface(self):
        from EvoScientist.config.onboard.steps import _step_webui_port

        config = EvoScientistConfig(webui_port=4716, webui_host="192.168.1.5")
        assert "http://192.168.1.5:4716" in self._capture(_step_webui_port, config)


class TestStepProvider:
    def test_returns_selected_provider(self):
        """Test that _step_provider returns selected provider."""
        from EvoScientist.config.onboard.steps import _step_provider

        config = EvoScientistConfig()

        with patch("EvoScientist.config.onboard.steps.questionary") as mock_q:
            mock_q.select.return_value.ask.return_value = "anthropic"
            result = _step_provider(config)

        assert result == "anthropic"
        mock_q.select.assert_called_once()

    def test_default_value_and_label_override(self):
        """default_value preselects a provider (re-run co-pilot default) and
        label customizes the prompt text."""
        from EvoScientist.config.onboard.steps import _step_provider

        config = EvoScientistConfig(provider="anthropic")
        with patch("EvoScientist.config.onboard.steps.questionary") as mock_q:
            mock_q.select.return_value.ask.return_value = "openai"
            _step_provider(config, label="co-pilot", default_value="openrouter")

        call = mock_q.select.call_args
        assert call.kwargs["default"] == "openrouter"  # override, not config.provider
        assert "co-pilot" in call.args[0]

    def test_raises_keyboard_interrupt_on_cancel(self):
        """Test that _step_provider raises KeyboardInterrupt on cancel."""
        from EvoScientist.config.onboard.steps import _step_provider

        config = EvoScientistConfig()

        with patch("EvoScientist.config.onboard.steps.questionary") as mock_q:
            mock_q.select.return_value.ask.return_value = None
            with pytest.raises(KeyboardInterrupt):
                _step_provider(config)


class TestStepOAuthAuthMode:
    @pytest.mark.parametrize(
        (
            "step_name",
            "config_attr",
            "provider_label",
            "oauth_choice_label",
            "ccproxy_provider",
            "status_label",
            "question_label",
            "login_prompt",
        ),
        [
            (
                "_step_anthropic_auth_mode",
                "anthropic_auth_mode",
                "Anthropic",
                "Claude Code OAuth",
                "claude_api",
                "OAuth",
                "Authentication mode",
                "Log in to Claude now?",
            ),
        ],
    )
    def test_oauth_wrappers_use_provider_specific_ccproxy_flow(
        self,
        step_name,
        config_attr,
        provider_label,
        oauth_choice_label,
        ccproxy_provider,
        status_label,
        question_label,
        login_prompt,
    ):
        """The Anthropic wrapper passes its provider-specific IDs to the ccproxy flow."""
        from EvoScientist.config.onboard import steps as onboard_steps

        config = EvoScientistConfig(**{config_attr: "oauth"})
        select_question = MagicMock()
        select_question.ask.return_value = "oauth"
        confirm_question = MagicMock()
        confirm_question.ask.return_value = True

        with (
            patch(
                "EvoScientist.ccproxy_manager.is_ccproxy_available", return_value=True
            ),
            patch(
                "EvoScientist.ccproxy_manager.check_ccproxy_auth",
                return_value=(False, "not authenticated"),
            ) as mock_check_auth,
            patch(
                "EvoScientist.config.onboard.prompter.install_navigation_keys"
            ) as mock_nav,
            patch(
                "EvoScientist.config.onboard.steps.questionary.select",
                return_value=select_question,
            ) as mock_select,
            patch(
                "EvoScientist.config.onboard.steps.questionary.confirm",
                return_value=confirm_question,
            ) as mock_confirm,
            patch(
                "EvoScientist.config.onboard.steps._prompt_ccproxy_port"
            ) as mock_port,
            patch("EvoScientist.config.onboard.steps._run_ccproxy_login") as mock_login,
        ):
            result = getattr(onboard_steps, step_name)(config)

        assert result == "oauth"
        mock_nav.assert_called_once_with(select_question, with_back=True)
        mock_port.assert_called_once_with(config)
        mock_check_auth.assert_called_once_with(ccproxy_provider)
        mock_login.assert_called_once_with(ccproxy_provider, status_label)

        select_call = mock_select.call_args
        assert select_call.args[0] == f"{question_label}  [Esc/← to go back]:"
        assert select_call.kwargs["default"] == "oauth"
        choice_titles = [
            choice.title
            for choice in select_call.kwargs["choices"]
            if getattr(choice, "value", None) in {"api_key", "oauth"}
        ]
        assert choice_titles == [
            f"API Key (direct {provider_label} access)",
            f"{oauth_choice_label} (via ccproxy — no API key needed)",
        ]
        mock_confirm.assert_called_once()
        assert mock_confirm.call_args.args[0] == login_prompt

    def test_declined_install_names_the_package_with_its_extra(self, capsys):
        from EvoScientist.config.onboard import steps as onboard_steps

        with (
            patch(
                "EvoScientist.ccproxy_manager.is_ccproxy_available", return_value=False
            ),
            patch("EvoScientist.config.onboard.prompter.install_navigation_keys"),
            patch("EvoScientist.config.onboard.steps.questionary") as mock_q,
        ):
            mock_q.select.return_value.ask.return_value = "oauth"
            mock_q.confirm.return_value.ask.return_value = False
            result = onboard_steps._step_anthropic_auth_mode(EvoScientistConfig())
        assert result == "api_key"
        shown = plain(capsys.readouterr().out)
        assert 'pip install "evoscientist[oauth]"' in shown


class TestStepOpenAIAuthMode:
    def _run(self, *, picked, signed_in, confirm=True, plan="plus"):
        from EvoScientist.config.onboard import steps as onboard_steps
        from EvoScientist.llm.chatgpt_oauth import ChatGPTLogin

        select_question = MagicMock()
        select_question.ask.return_value = picked
        confirm_question = MagicMock()
        confirm_question.ask.return_value = confirm
        state = ChatGPTLogin(signed_in=signed_in, plan=plan if signed_in else None)
        with (
            patch("EvoScientist.config.onboard.prompter.install_navigation_keys"),
            patch(
                "EvoScientist.config.onboard.steps.questionary.select",
                return_value=select_question,
            ) as mock_select,
            patch(
                "EvoScientist.config.onboard.steps.questionary.confirm",
                return_value=confirm_question,
            ) as mock_confirm,
            patch("EvoScientist.llm.chatgpt_oauth.status", return_value=state),
            patch("EvoScientist.config.onboard.steps._run_chatgpt_login") as mock_login,
            patch("EvoScientist.ccproxy_manager.is_ccproxy_available") as mock_ccproxy,
            patch(
                "EvoScientist.config.onboard.steps._prompt_ccproxy_port"
            ) as mock_port,
            patch("EvoScientist.config.onboard.steps.console") as mock_console,
        ):
            result = onboard_steps._step_openai_auth_mode(
                EvoScientistConfig(openai_auth_mode="oauth")
            )
        printed = " ".join(str(c.args[0]) for c in mock_console.print.call_args_list)
        return {
            "result": result,
            "select": mock_select,
            "confirm": mock_confirm,
            "login": mock_login,
            "ccproxy": mock_ccproxy,
            "port": mock_port,
            "printed": printed,
        }

    def test_choices_offer_chatgpt_sign_in_and_back(self):
        from questionary import Separator

        out = self._run(picked="api_key", signed_in=False)

        assert out["result"] == "api_key"
        select_call = out["select"].call_args
        assert select_call.args[0] == "OpenAI authentication mode  [Esc/← to go back]:"
        assert select_call.kwargs["default"] == "oauth"
        titles = [
            choice.title
            for choice in select_call.kwargs["choices"]
            if not isinstance(choice, Separator)
        ]
        assert titles == [
            "API Key (direct OpenAI access)",
            "ChatGPT sign-in (no API key needed)",
            "← Back (re-pick provider)",
        ]
        out["confirm"].assert_not_called()

    def test_not_signed_in_offers_login_without_ccproxy(self):
        out = self._run(picked="oauth", signed_in=False, confirm=True)

        assert out["result"] == "oauth"
        assert out["confirm"].call_args.args[0] == "Log in to ChatGPT now?"
        assert out["confirm"].call_args.kwargs["default"] is True
        out["login"].assert_called_once_with()
        out["ccproxy"].assert_not_called()
        out["port"].assert_not_called()
        assert "Unofficial; OpenAI's terms apply." in out["printed"]

    def test_signed_in_shows_plan_and_offers_reauthentication(self):
        out = self._run(picked="oauth", signed_in=True, confirm=False)

        assert out["result"] == "oauth"
        assert "ChatGPT: signed in (plus)" in out["printed"]
        assert out["confirm"].call_args.args[0] == (
            "Re-authenticate to refresh credentials?"
        )
        assert out["confirm"].call_args.kwargs["default"] is False
        out["login"].assert_not_called()

    def test_declining_login_keeps_oauth(self):
        out = self._run(picked="oauth", signed_in=False, confirm=False)

        assert out["result"] == "oauth"
        out["login"].assert_not_called()

    def test_back_goes_back(self):
        from EvoScientist.config.onboard.prompter import BACK_SENTINEL, GoBack

        with pytest.raises(GoBack):
            self._run(picked=BACK_SENTINEL, signed_in=False)


class TestStepReasoningEffort:
    def _run(self, provider, stored, picked="high"):
        from EvoScientist.config.onboard import steps as onboard_steps

        question = MagicMock()
        question.ask.return_value = picked
        with patch(
            "EvoScientist.config.onboard.steps.questionary.select",
            return_value=question,
        ) as mock_select:
            result = onboard_steps._step_reasoning_effort(
                EvoScientistConfig(reasoning_effort=stored), provider
            )
        call = mock_select.call_args
        return result, [c.value for c in call.kwargs["choices"]], call.kwargs["default"]

    def test_openai_offers_the_levels_its_current_models_accept(self):
        result, values, default = self._run("openai", "", picked="max")

        assert result == "max"
        assert values == ["max", "xhigh", "high", "medium", "low"]
        assert default == "high"

    def test_anthropic_offers_the_levels_current_claude_accepts(self):
        _, values, default = self._run("anthropic", "")

        assert values == ["max", "xhigh", "high", "medium", "low"]
        assert default == "high"

    def test_deepseek_offers_its_documented_levels(self):
        _, values, default = self._run("deepseek", "")

        assert values == ["max", "high", "low", "none"]
        assert default == "high"

    @pytest.mark.parametrize(
        "provider", ["openai", "openrouter", "anthropic", "deepseek"]
    )
    def test_picking_the_default_level_stores_no_level(self, provider):
        """Routes outside these providers then keep their own default."""
        assert self._run(provider, "", picked="high")[0] == ""
        assert self._run(provider, "", picked="low")[0] == "low"
        assert self._run(provider, "low", picked="high")[0] == ""

    @pytest.mark.parametrize(
        "provider", ["openai", "openrouter", "anthropic", "deepseek"]
    )
    def test_a_stored_default_level_stays_when_accepted(self, provider):
        """Enter on a stored high keeps it for routes that only send a set level."""
        assert self._run(provider, "high", picked="high")[0] == "high"

    @pytest.mark.parametrize(
        "provider", ["openai", "openrouter", "anthropic", "deepseek"]
    )
    def test_every_list_runs_from_the_deepest_level(self, provider):
        from EvoScientist.config.onboard import steps as onboard_steps
        from EvoScientist.llm.models import _REASONING_SCALE

        levels = [v for v, _ in onboard_steps._REASONING_EFFORT_CHOICES[provider]]
        ranks = [_REASONING_SCALE.index(level) for level in levels]

        assert ranks == sorted(ranks, reverse=True)

    @pytest.mark.parametrize(
        "provider", ["openai", "openrouter", "anthropic", "deepseek"]
    )
    def test_the_shared_default_is_offered_and_recommended(self, provider):
        from EvoScientist.config.onboard import steps as onboard_steps
        from EvoScientist.llm import DEFAULT_REASONING_EFFORT

        levels = dict(onboard_steps._REASONING_EFFORT_CHOICES[provider])
        recommended = [v for v, title in levels.items() if "(recommended)" in title]

        assert recommended == [DEFAULT_REASONING_EFFORT]
        assert self._run(provider, "")[2] == DEFAULT_REASONING_EFFORT

    def test_openrouter_list_is_unchanged(self):
        _, values, default = self._run("openrouter", "")

        assert values == ["xhigh", "high", "medium", "low", "minimal", "none"]
        assert default == "high"

    @pytest.mark.parametrize(
        ("provider", "stored", "default"),
        [
            ("openai", "max", "max"),
            ("openai", "", "high"),
            ("openai", "minimal", "high"),  # carried over from another provider
            ("openrouter", "minimal", "minimal"),
            ("openrouter", "max", "high"),
            ("anthropic", "minimal", "high"),
            ("anthropic", "low", "low"),
            ("deepseek", "xhigh", "high"),
            ("deepseek", "none", "none"),
        ],
    )
    def test_highlights_the_stored_level_only_when_it_is_offered(
        self, provider, stored, default
    ):
        assert self._run(provider, stored)[2] == default

    @pytest.mark.parametrize(
        ("provider", "route"),
        [
            ("openai", "openai"),
            ("openai", "chatgpt"),
            ("openrouter", "openrouter"),
            ("anthropic", "anthropic"),
        ],
    )
    def test_every_offered_level_is_sent_unchanged(self, provider, route):
        from EvoScientist.llm.models import _resolve_reasoning_effort

        _, values, _ = self._run(provider, "")

        with patch.dict("os.environ"):
            for value in values:
                os.environ["EVOSCIENTIST_REASONING_EFFORT"] = value
                assert _resolve_reasoning_effort("high", route) == value

    @pytest.mark.parametrize(
        ("provider", "anthropic_auth_mode", "asked"),
        [
            ("openai", "api_key", True),
            ("openrouter", "api_key", True),
            ("anthropic", "api_key", True),
            ("anthropic", "oauth", False),
            ("deepseek", "api_key", True),
            ("siliconflow", "api_key", False),
            ("", "api_key", False),
        ],
    )
    def test_only_providers_with_a_level_list_are_asked(
        self, provider, anthropic_auth_mode, asked
    ):
        from EvoScientist.config.onboard import steps as onboard_steps

        config = EvoScientistConfig(anthropic_auth_mode=anthropic_auth_mode)
        assert onboard_steps._asks_reasoning_effort(config, provider) is asked

    def test_model_section_asks_openai_users_for_a_level(self):
        from EvoScientist.config.onboard.wizard import run_onboard

        mock_q = MagicMock()
        with (
            _patch_all_questionary(mock_q),
            patch("EvoScientist.config.onboard.wizard.load_config") as mock_load,
            patch("EvoScientist.config.onboard.wizard.save_config") as mock_save,
            patch("EvoScientist.config.onboard.wizard.console"),
            patch("EvoScientist.config.onboard.steps.console"),
            patch("EvoScientist.config.onboard.helpers.console"),
        ):
            mock_load.return_value = EvoScientistConfig(
                provider="openai", model="gpt-6-sol", openai_api_key="sk-test"
            )
            mock_q.select.return_value.ask.side_effect = [
                "gpt-6-luna",  # Model
                "max",  # Reasoning effort
            ]
            mock_q.confirm.return_value.ask.side_effect = [True]  # Save config

            result = run_onboard(skip_validation=True, only_sections={"model"})

        assert result is True
        final_config = mock_save.call_args_list[-1].args[0]
        assert final_config.model == "gpt-6-luna"
        assert final_config.reasoning_effort == "max"


class TestRunChatGPTLogin:
    @pytest.mark.parametrize(
        ("platform", "env", "expected"),
        [
            ("darwin", {}, True),
            ("darwin", {"SSH_CONNECTION": "1.2.3.4 5 6.7.8.9 22"}, False),
            ("darwin", {"SSH_TTY": "/dev/ttys001"}, False),
            ("linux", {"DISPLAY": ":0"}, True),
            ("linux", {}, False),
            ("linux", {"BROWSER": "firefox"}, True),
            ("win32", {}, True),
        ],
    )
    def test_browser_is_opened_only_where_the_user_can_see_it(
        self, platform, env, expected, monkeypatch
    ):
        from EvoScientist.config.onboard import helpers

        for name in (
            "SSH_CONNECTION",
            "SSH_TTY",
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "BROWSER",
        ):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr("EvoScientist.deploy.launcher.sys.platform", platform)

        assert helpers._open_browser_here() is expected

    def test_success_prints_the_status(self):
        from EvoScientist.config.onboard import helpers
        from EvoScientist.llm.chatgpt_oauth import ChatGPTLogin

        with (
            patch.object(helpers, "_open_browser_here", return_value=True),
            patch(
                "EvoScientist.llm.chatgpt_oauth.login",
                return_value=ChatGPTLogin(signed_in=True, plan="pro"),
            ) as mock_login,
            patch.object(helpers, "console") as mock_console,
        ):
            assert helpers._run_chatgpt_login() is True

        mock_login.assert_called_once_with(open_browser=True)
        assert "ChatGPT: signed in (pro)" in str(mock_console.print.call_args.args[0])

    @pytest.mark.parametrize(
        "error",
        [
            RuntimeError("Port 1455 is in use"),
            TimeoutError("Timed out waiting for ChatGPT OAuth callback"),
            ValueError("Expecting value: line 1 column 1 (char 0)"),
            KeyboardInterrupt(),
        ],
    )
    def test_failure_prints_one_line_and_returns_false(self, error):
        from EvoScientist.config.onboard import helpers

        with (
            patch.object(helpers, "_open_browser_here", return_value=False),
            patch("EvoScientist.llm.chatgpt_oauth.login", side_effect=error),
            patch.object(helpers, "console") as mock_console,
        ):
            assert helpers._run_chatgpt_login() is False

        assert mock_console.print.call_count == 1

    def test_http_failure_is_reported_too(self):
        import httpx

        from EvoScientist.config.onboard import helpers

        with (
            patch.object(helpers, "_open_browser_here", return_value=True),
            patch(
                "EvoScientist.llm.chatgpt_oauth.login",
                side_effect=httpx.ConnectError("no route"),
            ),
            patch.object(helpers, "console") as mock_console,
        ):
            assert helpers._run_chatgpt_login() is False

        assert "Login failed: no route" in str(mock_console.print.call_args.args[0])

    def test_failure_text_cannot_break_the_console_markup(self):
        from rich.console import Console

        from EvoScientist.config.onboard import helpers

        console = Console(record=True, width=120)
        with (
            patch.object(helpers, "_open_browser_here", return_value=True),
            patch(
                "EvoScientist.llm.chatgpt_oauth.login",
                side_effect=RuntimeError("server said [/red] and [bold]"),
            ),
            patch.object(helpers, "console", console),
        ):
            assert helpers._run_chatgpt_login() is False

        assert "Login failed: server said [/red] and [bold]" in console.export_text()


class TestStepModel:
    def test_returns_selected_model(self):
        """Test that _step_model returns selected model."""
        from EvoScientist.config.onboard.steps import _step_model

        config = EvoScientistConfig()

        with patch("EvoScientist.config.onboard.steps.questionary") as mock_q:
            mock_q.select.return_value.ask.return_value = "claude-sonnet-4-6"
            result = _step_model(config, "anthropic")

        assert result == "claude-sonnet-4-6"

    def test_main_model_not_in_provider_list_defaults_to_first(self):
        """Reset/main flow: a config.model that isn't in the chosen provider's
        list (e.g. provider switched to google-genai) defaults to that
        provider's first model, NOT the custom 'Type a model name...' entry."""
        from EvoScientist.config.onboard.steps import _step_model
        from EvoScientist.llm.models import get_models_for_provider

        config = EvoScientistConfig(model="claude-sonnet-4-6")
        entries = get_models_for_provider("google-genai")
        with patch("EvoScientist.config.onboard.steps.questionary") as mock_q:
            mock_q.select.return_value.ask.return_value = entries[0][0]
            _step_model(config, "google-genai")

        default = mock_q.select.call_args.kwargs["default"]
        assert default == entries[0][0]
        assert default != "__custom__"

    def test_removed_model_defaults_to_the_default_model(self):
        """A saved model the provider no longer lists preselects the default
        model, not the provider's first (most expensive) entry."""
        from EvoScientist.config.onboard.steps import _step_model
        from EvoScientist.llm import DEFAULT_MODEL

        config = EvoScientistConfig(model="claude-sonnet-4-6")
        with patch("EvoScientist.config.onboard.steps.questionary") as mock_q:
            mock_q.select.return_value.ask.return_value = DEFAULT_MODEL
            _step_model(config, "anthropic")

        assert mock_q.select.call_args.kwargs["default"] == DEFAULT_MODEL

    def test_custom_default_value_preselects_and_prefills(self):
        """Co-pilot re-run: a saved custom (non-registry) model preselects and
        prefills the 'Type a model name...' entry."""
        from EvoScientist.config.onboard.steps import _step_model

        config = EvoScientistConfig()
        with patch("EvoScientist.config.onboard.steps.questionary") as mock_q:
            mock_q.select.return_value.ask.return_value = "__custom__"
            mock_q.text.return_value.ask.return_value = "my-private/model"
            result = _step_model(config, "openrouter", default_value="my-private/model")

        assert mock_q.select.call_args.kwargs["default"] == "__custom__"
        assert mock_q.text.call_args.kwargs["default"] == "my-private/model"
        assert result == "my-private/model"

    def test_raises_keyboard_interrupt_on_cancel(self):
        """Test that _step_model raises KeyboardInterrupt on cancel."""
        from EvoScientist.config.onboard.steps import _step_model

        config = EvoScientistConfig()

        with patch("EvoScientist.config.onboard.steps.questionary") as mock_q:
            mock_q.select.return_value.ask.return_value = None
            with pytest.raises(KeyboardInterrupt):
                _step_model(config, "anthropic")

    def test_custom_openai_offers_discovered_names(self, monkeypatch):
        """The probe prefers the environment key and offers the listed IDs verbatim."""
        from EvoScientist.config.onboard.steps import _step_model

        monkeypatch.setenv("CUSTOM_OPENAI_API_KEY", "sk-from-env")
        monkeypatch.delenv("CUSTOM_OPENAI_BASE_URL", raising=False)
        config = EvoScientistConfig(
            custom_openai_base_url="https://llm.test/v1",
            custom_openai_api_key="sk-from-config",
        )
        seen: dict[str, object] = {}

        def fake_list(base_url, api_key=None, *, timeout=5.0):
            seen["base_url"] = base_url
            seen["api_key"] = api_key
            return ["fake-agent", "other-model"]

        with (
            patch("EvoScientist.config.onboard.steps.questionary") as mock_q,
            patch(
                "EvoScientist.config.onboard.steps.list_custom_openai_models",
                side_effect=fake_list,
            ),
        ):
            mock_q.select.return_value.ask.return_value = "fake-agent"
            result = _step_model(config, "custom-openai")

        assert result == "fake-agent"
        assert seen == {
            "base_url": "https://llm.test/v1",
            "api_key": "sk-from-env",
        }
        choices = mock_q.select.call_args.kwargs["choices"]
        assert [choice.value for choice in choices] == [
            "fake-agent",
            "other-model",
            "__custom__",
        ]
        assert [choice.title for choice in choices[:-1]] == [
            "fake-agent",
            "other-model",
        ]

    @pytest.mark.parametrize(
        ("names", "message"),
        [
            (["custom-model"], "✓ The endpoint listed 1 model(s)"),
            ([], "✗ No models listed, showing the defaults"),
        ],
    )
    def test_custom_openai_reports_progress_before_probe_and_result_after(
        self, names, message
    ):
        from EvoScientist.config.onboard import steps

        events = []

        def print_status(text, **kwargs):
            events.append(text)

        def discover(*args):
            events.append("probe")
            return names

        config = EvoScientistConfig(custom_openai_base_url="https://llm.test/v1")
        with (
            patch.object(steps.console, "print", side_effect=print_status),
            patch.object(steps, "list_custom_openai_models", side_effect=discover),
            patch.object(steps, "questionary") as choices,
        ):
            choices.select.return_value.ask.return_value = "custom-model"
            steps._step_model(config, "custom-openai")

        assert len(events) == 3
        assert "Checking endpoint for models..." in events[0]
        assert events[1] == "probe"
        assert message in events[2]

    def test_custom_openai_keeps_registry_defaults_when_discovery_empty(self):
        from EvoScientist.config.onboard.steps import _step_model
        from EvoScientist.llm.models import get_models_for_provider

        config = EvoScientistConfig(
            custom_openai_base_url="https://llm.test/v1",
            custom_openai_api_key="sk-test",
        )
        with (
            patch("EvoScientist.config.onboard.steps.questionary") as mock_q,
            patch(
                "EvoScientist.config.onboard.steps.list_custom_openai_models",
                return_value=[],
            ),
        ):
            mock_q.select.return_value.ask.return_value = "gpt-6-luna"
            result = _step_model(config, "custom-openai")

        assert result == "gpt-6-luna"
        choices = mock_q.select.call_args.kwargs["choices"]
        assert [choice.value for choice in choices] == [
            name for name, _ in get_models_for_provider("custom-openai")
        ] + ["__custom__"]


class TestStepWorkspace:
    def test_returns_daemon_mode(self):
        """Test workspace step returns selected mode."""
        from EvoScientist.config.onboard.steps import _step_workspace

        config = EvoScientistConfig()

        with patch("EvoScientist.config.onboard.steps.questionary") as mock_q:
            mock_q.select.return_value.ask.return_value = "daemon"
            result = _step_workspace(config)

        assert result == "daemon"


class TestPromptAndValidateApiKey:
    def test_keep_existing_key_still_validates(self):
        """Pressing Enter to keep current key should validate the existing key."""
        from EvoScientist.config.onboard.helpers import _prompt_and_validate_api_key

        validate_fn = Mock(return_value=(True, "Valid"))

        with (
            patch("EvoScientist.config.onboard.helpers.questionary") as mock_q,
            patch("EvoScientist.config.onboard.helpers.console"),
        ):
            mock_q.password.return_value.ask.return_value = ""  # keep existing
            result = _prompt_and_validate_api_key(
                "Enter key:",
                current="existing-key",
                validate_fn=validate_fn,
                skip_validation=False,
            )

        assert result is None  # None means "keep existing, don't overwrite"
        validate_fn.assert_called_once_with("existing-key")

    def test_new_key_still_validates(self):
        """Entering a new key should still run validation."""
        from EvoScientist.config.onboard.helpers import _prompt_and_validate_api_key

        validate_fn = Mock(return_value=(True, "valid"))

        with patch("EvoScientist.config.onboard.helpers.questionary") as mock_q:
            mock_q.password.return_value.ask.return_value = "new-key"
            result = _prompt_and_validate_api_key(
                "Enter key:",
                current="old-key",
                validate_fn=validate_fn,
                skip_validation=False,
            )

        assert result == "new-key"
        validate_fn.assert_called_once_with("new-key")


class TestValidateImessage:
    def test_valid_when_cli_found_with_rpc(self):
        """Test validate_imessage returns valid when imsg CLI found and RPC works."""
        from EvoScientist.config.onboard.helpers import validate_imessage

        version_result = Mock(returncode=0, stdout="imsg 1.2.3")
        rpc_result = Mock(returncode=0)

        with (
            patch("EvoScientist.config.onboard.helpers.sys") as mock_sys,
            patch("EvoScientist.channels.imessage.probe.shutil") as mock_shutil,
            patch("EvoScientist.config.onboard.helpers.subprocess") as mock_sub,
        ):
            mock_sys.platform = "darwin"
            mock_shutil.which.return_value = "/opt/homebrew/bin/imsg"
            mock_sub.run.side_effect = [version_result, rpc_result]
            valid, msg = validate_imessage()

        assert valid is True
        assert "imsg" in msg
        assert "1.2.3" in msg

    def test_invalid_when_cli_not_found(self):
        """Test validate_imessage returns not_installed when imsg CLI missing."""
        from EvoScientist.config.onboard.helpers import validate_imessage

        with (
            patch("EvoScientist.config.onboard.helpers.sys") as mock_sys,
            patch("EvoScientist.channels.imessage.probe.shutil") as mock_shutil,
        ):
            mock_sys.platform = "darwin"
            mock_shutil.which.return_value = None
            valid, msg = validate_imessage()

        assert valid is False
        assert msg == "not_installed"

    def test_invalid_on_non_macos(self):
        """Test validate_imessage returns invalid on non-macOS."""
        from EvoScientist.config.onboard.helpers import validate_imessage

        with patch("EvoScientist.config.onboard.helpers.sys") as mock_sys:
            mock_sys.platform = "linux"
            valid, msg = validate_imessage()

        assert valid is False
        assert "macOS" in msg

    def test_invalid_when_rpc_not_supported(self):
        """Test validate_imessage returns invalid when RPC check fails."""
        from EvoScientist.config.onboard.helpers import validate_imessage

        version_result = Mock(returncode=0, stdout="imsg 0.1.0")
        rpc_result = Mock(returncode=1)

        with (
            patch("EvoScientist.config.onboard.helpers.sys") as mock_sys,
            patch("EvoScientist.channels.imessage.probe.shutil") as mock_shutil,
            patch("EvoScientist.config.onboard.helpers.subprocess") as mock_sub,
        ):
            mock_sys.platform = "darwin"
            mock_shutil.which.return_value = "/usr/local/bin/imsg"
            mock_sub.run.side_effect = [version_result, rpc_result]
            valid, msg = validate_imessage()

        assert valid is False
        assert "RPC not supported" in msg


class TestInstallImsg:
    def test_install_success(self):
        """Test _install_imsg returns True on success."""
        from EvoScientist.config.onboard.helpers import _install_imsg

        with patch("EvoScientist.config.onboard.helpers.subprocess") as mock_sub:
            mock_sub.run.return_value = Mock(returncode=0)
            mock_sub.TimeoutExpired = subprocess.TimeoutExpired
            result = _install_imsg()

        assert result is True

    def test_install_brew_not_found(self):
        """Test _install_imsg handles missing Homebrew."""
        from EvoScientist.config.onboard.helpers import _install_imsg

        with (
            patch("EvoScientist.config.onboard.helpers.subprocess") as mock_sub,
            patch("EvoScientist.config.onboard.helpers.console"),
        ):
            mock_sub.run.side_effect = FileNotFoundError()
            mock_sub.TimeoutExpired = subprocess.TimeoutExpired
            result = _install_imsg()

        assert result is False

    def test_install_failure(self):
        """Test _install_imsg returns False on non-zero exit."""
        from EvoScientist.config.onboard.helpers import _install_imsg

        with patch("EvoScientist.config.onboard.helpers.subprocess") as mock_sub:
            mock_sub.run.return_value = Mock(returncode=1)
            mock_sub.TimeoutExpired = subprocess.TimeoutExpired
            result = _install_imsg()

        assert result is False


class TestSetupImessage:
    def test_already_installed(self):
        """Test _setup_imessage returns True when already installed."""
        from EvoScientist.config.onboard.helpers import _setup_imessage

        with (
            patch(
                "EvoScientist.config.onboard.helpers.validate_imessage",
                return_value=(True, "imsg at /bin/imsg"),
            ),
            patch("EvoScientist.config.onboard.helpers.console"),
        ):
            result = _setup_imessage()

        assert result is True

    def test_not_macos(self):
        """Off macOS no install is offered: setup reports why and stops.

        The final ``else`` behaves identically, so this cannot catch the macOS
        branch being deleted -- only it being routed into the install path.
        """
        from EvoScientist.config.onboard.helpers import _setup_imessage

        with (
            patch(
                "EvoScientist.config.onboard.helpers.validate_imessage",
                return_value=(False, "iMessage requires macOS"),
            ),
            patch("EvoScientist.config.onboard.helpers._install_imsg") as mock_install,
            patch("EvoScientist.config.onboard.helpers.questionary") as mock_q,
            patch("EvoScientist.config.onboard.helpers.console") as mock_console,
        ):
            result = _setup_imessage()

        assert result is False
        printed = [str(c.args[0]) for c in mock_console.print.call_args_list if c.args]
        assert any("iMessage requires macOS" in line for line in printed)
        mock_q.confirm.assert_not_called()
        mock_install.assert_not_called()

    def test_install_then_valid(self):
        """Test _setup_imessage installs and re-validates successfully."""
        from EvoScientist.config.onboard.helpers import _setup_imessage

        with (
            patch("EvoScientist.config.onboard.helpers.validate_imessage") as mock_val,
            patch(
                "EvoScientist.config.onboard.helpers._install_imsg", return_value=True
            ),
            patch("EvoScientist.config.onboard.helpers.questionary") as mock_q,
            patch("EvoScientist.config.onboard.helpers.console"),
        ):
            mock_val.side_effect = [
                (False, "not_installed"),  # First check
                (True, "imsg at /bin/imsg"),  # After install
            ]
            mock_q.confirm.return_value.ask.return_value = True  # Yes, install
            result = _setup_imessage()

        assert result is True

    def test_user_declines_install(self):
        """Test _setup_imessage returns False when user declines install."""
        from EvoScientist.config.onboard.helpers import _setup_imessage

        with (
            patch(
                "EvoScientist.config.onboard.helpers.validate_imessage",
                return_value=(False, "not_installed"),
            ),
            patch("EvoScientist.config.onboard.helpers.questionary") as mock_q,
            patch("EvoScientist.config.onboard.helpers.console"),
        ):
            mock_q.confirm.return_value.ask.return_value = False
            result = _setup_imessage()

        assert result is False


class TestSkillsWorkspace:
    """Onboarding checks skills where the CLI starts: env override, config, cwd."""

    def test_uses_default_workdir(self, monkeypatch, tmp_path):
        monkeypatch.delenv("EVOSCIENTIST_WORKSPACE_DIR", raising=False)
        config = EvoScientistConfig(default_workdir=str(tmp_path / "cfg"))
        assert _skills_workspace(config) == Workspace(tmp_path / "cfg")

    def test_prefers_env_override(self, monkeypatch, tmp_path):
        monkeypatch.setenv("EVOSCIENTIST_WORKSPACE_DIR", str(tmp_path / "env"))
        config = EvoScientistConfig(default_workdir=str(tmp_path / "cfg"))
        assert _skills_workspace(config) == Workspace(tmp_path / "env")

    def test_falls_back_to_cwd(self, monkeypatch, tmp_path):
        monkeypatch.delenv("EVOSCIENTIST_WORKSPACE_DIR", raising=False)
        monkeypatch.chdir(tmp_path)
        assert _skills_workspace(EvoScientistConfig()) == Workspace(tmp_path)


class TestStepSkills:
    def test_returns_empty_when_none_selected(self, workspace):
        """Test skills step returns empty list when user selects nothing."""
        from EvoScientist.config.onboard.steps import _step_skills

        with (
            patch("EvoScientist.config.onboard.style.questionary") as mock_q,
            patch("EvoScientist.config.onboard.steps.console"),
            # Empty selection triggers the npx easter-egg check; without this
            # mock the real questionary.confirm in _ensure_npx fires on hosts
            # where npx is missing/slow (NoConsoleScreenBufferError on
            # headless Windows CI).
            patch("EvoScientist.config.onboard.steps._ensure_npx", return_value=True),
        ):
            mock_q.checkbox.return_value.ask.return_value = []
            result = _step_skills(workspace)

        assert result == []

    def test_installs_selected_skills(self, workspace):
        """Test skills step installs selected skills and returns sources."""
        from EvoScientist.config.onboard.steps import _RECOMMENDED_SKILLS, _step_skills

        source = _RECOMMENDED_SKILLS[0]["source"]

        with (
            patch("EvoScientist.config.onboard.style.questionary") as mock_q,
            patch("EvoScientist.config.onboard.steps.console"),
            patch("EvoScientist.tools.skills_manager.install_skill") as mock_install,
        ):
            mock_q.checkbox.return_value.ask.return_value = [source]
            mock_install.return_value = {"success": True, "name": "test"}
            result = _step_skills(workspace)

        assert result == [source]
        mock_install.assert_called_once_with(source, workspace=workspace)

    def test_handles_install_failure(self, workspace):
        """Test skills step handles installation errors gracefully."""
        from EvoScientist.config.onboard.steps import _RECOMMENDED_SKILLS, _step_skills

        source = _RECOMMENDED_SKILLS[0]["source"]

        with (
            patch("EvoScientist.config.onboard.style.questionary") as mock_q,
            patch("EvoScientist.config.onboard.steps.console"),
            patch("EvoScientist.tools.skills_manager.install_skill") as mock_install,
        ):
            mock_q.checkbox.return_value.ask.return_value = [source]
            mock_install.side_effect = Exception("network error")
            result = _step_skills(workspace)

        assert result == []

    def test_raises_keyboard_interrupt_on_cancel(self, workspace):
        """Test skills step raises KeyboardInterrupt on cancel."""
        from EvoScientist.config.onboard.steps import _step_skills

        with patch("EvoScientist.config.onboard.style.questionary") as mock_q:
            mock_q.checkbox.return_value.ask.return_value = None
            with pytest.raises(KeyboardInterrupt):
                _step_skills(workspace)

    def test_detects_pack_via_manifest(self, tmp_path, workspace):
        """A pack source recorded in the manifest is detected as installed
        even when none of the unpacked child dir names match the source."""
        from EvoScientist.config.onboard.steps import _RECOMMENDED_SKILLS, _step_skills

        # Recreate the EvoSkills-style layout: child dirs in GLOBAL_SKILLS_DIR
        # whose names share nothing with the pack source URL.
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        for child in ("paper-writing", "evo-memory", "research-survey"):
            (global_dir / child).mkdir()
            (global_dir / child / "SKILL.md").write_text(
                f"---\nname: {child}\ndescription: x\n---\n"
            )
        pack_source = _RECOMMENDED_SKILLS[0]["source"]
        (global_dir / ".installed.yaml").write_text(
            f"paper-writing:\n  source: {pack_source}\n"
            f"evo-memory:\n  source: {pack_source}\n"
            f"research-survey:\n  source: {pack_source}\n"
        )
        workspace.skills_dir.mkdir()

        captured: list = []

        def _capture(choices, _msg, **_kw):
            captured.extend(choices)
            return []

        with (
            patch("EvoScientist.paths.GLOBAL_SKILLS_DIR", global_dir),
            patch(
                "EvoScientist.config.onboard.steps._checkbox_ask", side_effect=_capture
            ),
            patch("EvoScientist.config.onboard.steps.console"),
            # _capture returns [] (empty selection), which would otherwise
            # reach the real _ensure_npx — see test_returns_empty_when_none_selected.
            patch("EvoScientist.config.onboard.steps._ensure_npx", return_value=True),
        ):
            _step_skills(workspace)

        pack_choice = next(c for c in captured if c.value == pack_source)
        # Detection signal: an "installed" hint appears in the choice title,
        # but the choice stays selectable so users can re-sync (important for
        # packs where one child was deleted but the rest keep the entry).
        title_text = "".join(seg[1] for seg in pack_choice.title)
        assert "installed" in title_text, (
            "EvoSkills pack should be marked as installed via the manifest "
            "even though no child dir name matches the pack source string"
        )
        assert not pack_choice.disabled, (
            "Installed packs must remain selectable so users can re-sync them"
        )

    def test_surfaces_update_available_when_upstream_moved(self, tmp_path, workspace):
        """When a pack records an install-time commit and `git ls-remote`
        reports a different SHA, the choice label should call out the update."""
        from EvoScientist.config.onboard.steps import _RECOMMENDED_SKILLS, _step_skills

        pack_source = _RECOMMENDED_SKILLS[0]["source"]
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        (global_dir / "paper-writing").mkdir()
        (global_dir / "paper-writing" / "SKILL.md").write_text(
            "---\nname: paper-writing\ndescription: x\n---\n"
        )
        # Recorded install-time commit.
        (global_dir / ".installed.yaml").write_text(
            f"paper-writing:\n  source: {pack_source}\n  commit: aaa111\n"
        )
        workspace.skills_dir.mkdir()

        captured: list = []

        def _capture(choices, _msg, **_kw):
            captured.extend(choices)
            return []

        with (
            patch("EvoScientist.paths.GLOBAL_SKILLS_DIR", global_dir),
            # Upstream moved past the recorded commit.
            patch(
                "EvoScientist.tools.skills_manager.resolve_remote_head",
                return_value="bbb222",
            ),
            patch(
                "EvoScientist.config.onboard.steps._checkbox_ask", side_effect=_capture
            ),
            patch("EvoScientist.config.onboard.steps.console"),
            # _capture returns [] (empty selection), which would otherwise
            # reach the real _ensure_npx — see test_returns_empty_when_none_selected.
            patch("EvoScientist.config.onboard.steps._ensure_npx", return_value=True),
        ):
            _step_skills(workspace)

        pack_choice = next(c for c in captured if c.value == pack_source)
        title_text = "".join(seg[1] for seg in pack_choice.title)
        assert "update available" in title_text, (
            f"expected an 'update available' hint in the label, got: {title_text!r}"
        )

    def test_no_update_hint_when_remote_check_fails(self, tmp_path, workspace):
        """If `git ls-remote` returns None (offline, timeout, etc.), the label
        must fall back to plain 'installed' — never falsely claim 'update'."""
        from EvoScientist.config.onboard.steps import _RECOMMENDED_SKILLS, _step_skills

        pack_source = _RECOMMENDED_SKILLS[0]["source"]
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        (global_dir / "paper-writing").mkdir()
        (global_dir / "paper-writing" / "SKILL.md").write_text(
            "---\nname: paper-writing\ndescription: x\n---\n"
        )
        (global_dir / ".installed.yaml").write_text(
            f"paper-writing:\n  source: {pack_source}\n  commit: aaa111\n"
        )
        workspace.skills_dir.mkdir()

        captured: list = []

        def _capture(choices, _msg, **_kw):
            captured.extend(choices)
            return []

        with (
            patch("EvoScientist.paths.GLOBAL_SKILLS_DIR", global_dir),
            patch(
                "EvoScientist.tools.skills_manager.resolve_remote_head",
                return_value=None,
            ),
            patch(
                "EvoScientist.config.onboard.steps._checkbox_ask", side_effect=_capture
            ),
            patch("EvoScientist.config.onboard.steps.console"),
            # _capture returns [] (empty selection), which would otherwise
            # reach the real _ensure_npx — see test_returns_empty_when_none_selected.
            patch("EvoScientist.config.onboard.steps._ensure_npx", return_value=True),
        ):
            _step_skills(workspace)

        pack_choice = next(c for c in captured if c.value == pack_source)
        title_text = "".join(seg[1] for seg in pack_choice.title)
        assert "update available" not in title_text, (
            f"must not claim 'update available' when remote check fails: {title_text!r}"
        )
        assert "installed" in title_text


class TestStepChannels:
    def test_returns_disabled_when_skip(self):
        """Test channels step returns empty dict when user selects nothing."""
        from EvoScientist.config.onboard.channels import _step_channels

        config = EvoScientistConfig()

        with patch("EvoScientist.config.onboard.channels.questionary") as mock_q:
            mock_q.checkbox.return_value.ask.return_value = []
            result = _step_channels(config)

        assert result == {"channel_enabled": ""}

    def test_returns_enabled_when_setup_passes(self):
        """Test channels step returns enabled when iMessage setup succeeds."""
        from EvoScientist.config.onboard.channels import _step_channels

        config = EvoScientistConfig()

        with (
            patch("EvoScientist.config.onboard.channels.questionary") as mock_q,
            patch(
                "EvoScientist.config.onboard.channels._setup_imessage",
                return_value=True,
            ),
        ):
            mock_q.checkbox.return_value.ask.return_value = ["imessage"]
            mock_q.text.return_value.ask.return_value = ""
            result = _step_channels(config)

        assert result["channel_enabled"] == "imessage"

    def test_returns_enabled_with_senders(self):
        """Test channels step returns enabled with specific senders."""
        from EvoScientist.config.onboard.channels import _step_channels

        config = EvoScientistConfig()

        with (
            patch("EvoScientist.config.onboard.channels.questionary") as mock_q,
            patch(
                "EvoScientist.config.onboard.channels._setup_imessage",
                return_value=True,
            ),
        ):
            mock_q.checkbox.return_value.ask.return_value = ["imessage"]
            mock_q.text.return_value.ask.return_value = "+1234567890,+0987654321"
            result = _step_channels(config)

        assert result["channel_enabled"] == "imessage"
        assert result["imessage_allowed_senders"] == "+1234567890,+0987654321"

    def test_setup_fails_user_declines(self):
        """Test channels step skips iMessage when setup fails and user declines."""
        from EvoScientist.config.onboard.channels import _step_channels

        config = EvoScientistConfig()

        with (
            patch("EvoScientist.config.onboard.channels.questionary") as mock_q,
            patch(
                "EvoScientist.config.onboard.channels._setup_imessage",
                return_value=False,
            ),
        ):
            mock_q.checkbox.return_value.ask.return_value = ["imessage"]
            mock_q.confirm.return_value.ask.return_value = False
            result = _step_channels(config)

        assert result["channel_enabled"] == ""

    def test_setup_fails_user_enables_anyway(self):
        """Test channels step enables iMessage when setup fails but user confirms."""
        from EvoScientist.config.onboard.channels import _step_channels

        config = EvoScientistConfig()

        with (
            patch("EvoScientist.config.onboard.channels.questionary") as mock_q,
            patch(
                "EvoScientist.config.onboard.channels._setup_imessage",
                return_value=False,
            ),
        ):
            mock_q.checkbox.return_value.ask.return_value = ["imessage"]
            mock_q.confirm.return_value.ask.return_value = True
            mock_q.text.return_value.ask.return_value = ""
            result = _step_channels(config)

        assert result["channel_enabled"] == "imessage"

    def test_raises_keyboard_interrupt_on_cancel(self):
        """Test channels step raises KeyboardInterrupt on cancel."""
        from EvoScientist.config.onboard.channels import _step_channels

        config = EvoScientistConfig()

        with patch("EvoScientist.config.onboard.channels.questionary") as mock_q:
            mock_q.checkbox.return_value.ask.return_value = None
            with pytest.raises(KeyboardInterrupt):
                _step_channels(config)

    def test_telegram_channel_selected(self):
        """Test channels step handles Telegram selection."""
        from EvoScientist.config.onboard.channels import _step_channels

        config = EvoScientistConfig()

        _real_import = (
            __builtins__.__import__
            if hasattr(__builtins__, "__import__")
            else __import__
        )

        def _fake_import(name, *args, **kwargs):
            if name == "telegram":
                return  # pretend installed
            return _real_import(name, *args, **kwargs)

        with (
            patch("EvoScientist.config.onboard.channels.questionary") as mock_q,
            patch("EvoScientist.config.onboard.channels._probe_channel"),
            patch("builtins.__import__", side_effect=_fake_import),
        ):
            mock_q.checkbox.return_value.ask.return_value = ["telegram"]
            # Bot token is a secret → prompted via questionary.password.
            mock_q.password.return_value.ask.return_value = "test-token"
            mock_q.text.return_value.ask.return_value = ""
            result = _step_channels(config)

        assert result["channel_enabled"] == "telegram"
        assert result["telegram_bot_token"] == "test-token"

    @pytest.mark.parametrize(
        (
            "channel",
            "choice",
            "region",
            "region_default",
            "config",
            "passwords",
            "saved",
        ),
        [
            (
                "wechat",
                "wecom",
                None,
                None,
                {},
                ["secret", "", "tok", "", "short", "k" * 43],
                {
                    "wechat_wecom_token": "tok",
                    "wechat_wecom_encoding_aes_key": "k" * 43,
                },
            ),
            (
                "wechat",
                "wechatmp",
                None,
                None,
                {},
                ["secret", "", "tok", "", "k" * 43],
                {"wechat_mp_token": "tok", "wechat_mp_encoding_aes_key": "k" * 43},
            ),
            (
                "wechat",
                "wecom",
                None,
                None,
                {"channel_enabled": "wechat"},
                ["", "", ""],
                {"channel_enabled": "wechat"},
            ),
            (
                "feishu",
                "webhook",
                "lark",
                "lark",
                {"feishu_domain": "https://open.larksuite.com"},
                ["secret", "tok", ""],
                {
                    "feishu_domain": "https://open.larksuite.com",
                    "feishu_subscription_mode": "webhook",
                    "feishu_verification_token": "tok",
                },
            ),
            (
                "feishu",
                "webhook",
                "feishu",
                "feishu",
                {},
                ["secret", "", "key"],
                {
                    "feishu_domain": "https://open.feishu.cn",
                    "feishu_subscription_mode": "webhook",
                    "feishu_encrypt_key": "key",
                },
            ),
            (
                "feishu",
                "webhook",
                "feishu",
                "feishu",
                {"feishu_encrypt_key": "old"},
                ["secret", "", ""],
                {
                    "feishu_domain": "https://open.feishu.cn",
                    "feishu_subscription_mode": "webhook",
                    "feishu_encrypt_key": "old",
                },
            ),
            (
                "feishu",
                "webhook",
                "feishu",
                "feishu",
                {},
                ["secret", "", ""],
                {
                    "feishu_domain": "https://open.feishu.cn",
                    "feishu_subscription_mode": "websocket",
                },
            ),
            (
                "feishu",
                "webhook",
                "lark",
                "feishu",
                {},
                ["secret", "tok", ""],
                {
                    "feishu_domain": "https://open.larksuite.com",
                    "feishu_subscription_mode": "webhook",
                    "feishu_verification_token": "tok",
                },
            ),
        ],
        ids=[
            "wecom",
            "official account",
            "wechat already enabled",
            "feishu token",
            "feishu encrypt key",
            "feishu keeps its key",
            "feishu without key",
            "feishu switches to lark",
        ],
    )
    def test_webhook_channel_keys(
        self, channel, choice, region, region_default, config, passwords, saved
    ):
        """These channels refuse to start without the keys. WeChat asks again
        for a blank one when it is being turned on, and for an EncodingAESKey
        of the wrong length; Feishu falls back to WebSocket mode."""
        from EvoScientist.config.onboard.channels import _step_channels

        with (
            patch("EvoScientist.config.onboard.channels.questionary") as mock_q,
            patch("EvoScientist.config.onboard.channels._probe_channel"),
            # Without the extras, the wizard would install them.
            patch.dict(
                "sys.modules",
                dict.fromkeys(("Crypto", "qrcode", "lark_oapi"), MagicMock()),
            ),
        ):
            mock_q.checkbox.return_value.ask.return_value = [channel]
            # Feishu asks how to sign in and its region; WeChat only backend.
            mock_q.select.return_value.ask.side_effect = (
                ["manual", region, choice] if channel == "feishu" else [choice]
            ) + [True]  # then whether to forward the model's thinking
            mock_q.password.return_value.ask.side_effect = passwords
            mock_q.text.return_value.ask.return_value = "id"
            result = _step_channels(EvoScientistConfig(**config))

        assert saved.items() <= result.items()
        if channel == "feishu":
            region_call = mock_q.select.call_args_list[1]
            assert region_call.args[0] == "Region:"
            assert region_call.kwargs["default"] == region_default

    def test_feishu_failed_scan_keeps_its_region_answer(self):
        """Falling back to manual entry must not ask the region again."""
        from EvoScientist.config.onboard.channels import _step_channels

        with (
            patch("EvoScientist.config.onboard.channels.questionary") as mock_q,
            patch("EvoScientist.config.onboard.channels._probe_channel"),
            patch(
                "EvoScientist.channels.feishu.onboard.qr_register",
                return_value=None,
            ) as mock_register,
            patch.dict(
                "sys.modules",
                dict.fromkeys(("aiohttp", "qrcode"), MagicMock()),
            ),
        ):
            mock_q.checkbox.return_value.ask.return_value = ["feishu"]
            mock_q.select.return_value.ask.side_effect = [
                "scan",
                "lark",
                "webhook",
                True,
            ]
            # Blank manual answers keep the existing credentials.
            mock_q.password.return_value.ask.side_effect = ["", "", ""]
            mock_q.text.return_value.ask.return_value = ""
            result = _step_channels(
                EvoScientistConfig(
                    feishu_domain="https://open.larksuite.com",
                    feishu_app_id="existing-id",
                    feishu_app_secret="existing-secret",
                    feishu_verification_token="existing-token",
                )
            )

        mock_register.assert_called_once_with(initial_domain="lark")
        region_call = mock_q.select.call_args_list[1]
        assert region_call.args[0] == "Region:"
        assert region_call.kwargs["default"] == "lark"
        assert result["feishu_domain"] == "https://open.larksuite.com"
        # Existing credentials are preserved: the failed scan and blank
        # manual answers must not overwrite the saved App ID or Secret,
        # and the verification token is carried through unchanged.
        assert "feishu_app_id" not in result
        assert "feishu_app_secret" not in result
        assert result["feishu_verification_token"] == "existing-token"
        prompts = [call.args[0] for call in mock_q.select.call_args_list]
        assert prompts.count("Region:") == 1

    def test_discord_channel_selected(self):
        """Test channels step handles Discord selection."""
        from EvoScientist.config.onboard.channels import _step_channels

        config = EvoScientistConfig()

        _real_import = (
            __builtins__.__import__
            if hasattr(__builtins__, "__import__")
            else __import__
        )

        def _fake_import(name, *args, **kwargs):
            if name == "discord":
                return  # pretend installed
            return _real_import(name, *args, **kwargs)

        with (
            patch("EvoScientist.config.onboard.channels.questionary") as mock_q,
            patch("EvoScientist.config.onboard.channels._probe_channel"),
            patch("builtins.__import__", side_effect=_fake_import),
        ):
            mock_q.checkbox.return_value.ask.return_value = ["discord"]
            # Bot token is a secret → prompted via questionary.password.
            mock_q.password.return_value.ask.return_value = "discord-token"
            mock_q.text.return_value.ask.return_value = ""
            result = _step_channels(config)

        assert result["channel_enabled"] == "discord"
        assert result["discord_bot_token"] == "discord-token"


class TestStepMcpServersNpxFailure:
    def _make_test_servers(self):
        from EvoScientist.mcp.registry import MCPServerEntry

        return [
            MCPServerEntry(
                name="npx-server",
                label="NPX Server",
                tags=["onboarding"],
                command="npx",
                args=["-y", "test-server"],
            ),
            MCPServerEntry(
                name="url-server",
                label="URL Server",
                tags=["onboarding"],
                transport="streamable_http",
                url="https://example.com/mcp",
            ),
        ]

    def test_npx_failure_skips_npx_servers(self):
        """When _ensure_npx returns False, npx-dependent servers must be skipped."""
        from EvoScientist.config.onboard.steps import _step_mcp_servers

        servers = self._make_test_servers()

        with (
            patch(
                "EvoScientist.mcp.registry.fetch_marketplace_index",
                return_value=servers,
            ),
            patch(
                "EvoScientist.config.onboard.steps._checkbox_ask",
                return_value=["npx-server", "url-server"],
            ),
            patch("EvoScientist.config.onboard.steps._ensure_npx", return_value=False),
            patch("EvoScientist.config.onboard.helpers._check_npx", return_value=False),
            patch("EvoScientist.mcp.client._load_user_config", return_value={}),
            patch("EvoScientist.mcp.client.add_mcp_server") as mock_add,
            patch("EvoScientist.config.onboard.steps.console"),
        ):
            result = _step_mcp_servers()

        # The npx server must NOT have been added
        added_names = [call.args[0] for call in mock_add.call_args_list]
        assert "npx-server" not in added_names
        # The URL server should still be added
        assert "url-server" in added_names
        assert "url-server" in result
        assert "npx-server" not in result

    def test_no_choice_shows_how_to_add_a_server_later(self, capsys):
        from EvoScientist.config.onboard.steps import _step_mcp_servers

        with (
            patch(
                "EvoScientist.mcp.registry.fetch_marketplace_index",
                return_value=self._make_test_servers(),
            ),
            patch("EvoScientist.config.onboard.steps._checkbox_ask", return_value=[]),
        ):
            assert _step_mcp_servers() == []
        assert "-- [args]" in plain(capsys.readouterr().out)

    def test_npx_failure_returns_empty_when_all_npx(self):
        """When all selected servers are npx-based and npx fails, return []."""
        from EvoScientist.config.onboard.steps import _step_mcp_servers

        servers = self._make_test_servers()
        npx_names = [s.name for s in servers if s.command == "npx"]

        with (
            patch(
                "EvoScientist.mcp.registry.fetch_marketplace_index",
                return_value=servers,
            ),
            patch(
                "EvoScientist.config.onboard.steps._checkbox_ask",
                return_value=npx_names,
            ),
            patch("EvoScientist.config.onboard.steps._ensure_npx", return_value=False),
            patch("EvoScientist.config.onboard.helpers._check_npx", return_value=False),
            patch("EvoScientist.mcp.client._load_user_config", return_value={}),
            patch("EvoScientist.mcp.client.add_mcp_server") as mock_add,
            patch("EvoScientist.config.onboard.steps.console"),
        ):
            result = _step_mcp_servers()

        assert result == []
        mock_add.assert_not_called()

    @staticmethod
    def _render_fetch_failure(exc):
        """Run the step with a failing index fetch through a real Rich console."""
        import io

        from rich.console import Console

        from EvoScientist.config.onboard.steps import _step_mcp_servers

        out = io.StringIO()
        with (
            patch("EvoScientist.mcp.registry.fetch_marketplace_index", side_effect=exc),
            patch(
                "EvoScientist.config.onboard.steps.console",
                Console(file=out, width=500, color_system=None),
            ),
        ):
            result = _step_mcp_servers()
        return result, out.getvalue()

    def test_index_failure_prints_the_reason(self):
        from EvoScientist.git_cli import GitNotFoundError

        result, output = self._render_fetch_failure(GitNotFoundError())

        assert result == []
        assert "git was not found on PATH." in output
        assert "GitNotFoundError" not in output

    def test_index_failure_reason_is_not_read_as_markup(self):
        result, output = self._render_fetch_failure(
            RuntimeError("git clone failed: fatal: [/b] bad")
        )

        assert result == []
        assert "git clone failed: fatal: [/b] bad" in output


class TestStepThinking:
    def test_returns_show_thinking(self):
        """Test thinking step returns selected value."""
        from EvoScientist.config.onboard.steps import _step_thinking

        config = EvoScientistConfig(show_thinking=False)

        with patch("EvoScientist.config.onboard.steps.questionary") as mock_q:
            mock_q.select.return_value.ask.return_value = True
            result = _step_thinking(config)

        assert result is True

    def test_returns_false_when_off(self):
        """Test thinking step returns False when user selects Off."""
        from EvoScientist.config.onboard.steps import _step_thinking

        config = EvoScientistConfig()

        with patch("EvoScientist.config.onboard.steps.questionary") as mock_q:
            mock_q.select.return_value.ask.return_value = False
            result = _step_thinking(config)

        assert result is False


# =============================================================================
# Test run_onboard (Integration-like test with mocked questionary)
# =============================================================================


class TestRunOnboard:
    @pytest.fixture(autouse=True)
    def _no_mcp_marketplace(self, monkeypatch):
        """The MCP step clones the marketplace from GitHub; its own tests
        above cover it with the clone stubbed."""
        monkeypatch.setattr(
            "EvoScientist.config.onboard.wizard._step_mcp_servers", lambda: None
        )

    def test_returns_true_on_save(self):
        """Test that run_onboard returns True when config is saved."""
        from EvoScientist.config.onboard.wizard import run_onboard

        mock_q = MagicMock()
        with (
            _patch_all_questionary(mock_q),
            patch("EvoScientist.config.onboard.wizard.load_config") as mock_load,
            patch("EvoScientist.config.onboard.wizard.save_config") as mock_save,
            patch("EvoScientist.config.onboard.wizard.console"),
            patch("EvoScientist.config.onboard.steps.console"),
            patch("EvoScientist.config.onboard.channels.console"),
            patch("EvoScientist.config.onboard.helpers.console"),
            patch("EvoScientist.config.onboard.wizard._step_tinytex"),
        ):
            # Setup mock config
            mock_load.return_value = EvoScientistConfig()

            # Mock all questionary calls — order matches the wizard's select
            # sequence: UI → Provider → Anthropic auth_mode → Model →
            # Workspace → Thinking → (channels skipped via empty checkbox).
            mock_q.select.return_value.ask.side_effect = [
                "tui",  # UI backend
                "anthropic",  # Provider
                "api_key",  # Anthropic auth mode (API key, not OAuth)
                "claude-sonnet-4-6",  # Model
                "max",  # Reasoning effort
                "skip",  # Auxiliary: Skip (single driver)
                "daemon",  # Workspace mode
                True,  # Show thinking
            ]
            mock_q.password.return_value.ask.side_effect = [
                "",  # Provider API key (keep current)
                "",  # Tavily key (keep current)
            ]
            mock_q.confirm.return_value.ask.side_effect = [
                True,  # Save config
            ]
            mock_q.text.return_value.ask.side_effect = [
                "",  # Workspace directory (empty = use cwd)
            ]
            mock_q.checkbox.return_value.ask.return_value = []  # Skills: skip

            result = run_onboard(skip_validation=True)

        assert result is True
        # Config is autosaved between phases + once at the end.
        mock_save.assert_called()
        # Verify the final saved config has the values we picked — guards
        # against silent shift bugs where a missing side_effect entry causes
        # downstream prompts to consume the wrong values.
        final_config = mock_save.call_args_list[-1].args[0]
        assert final_config.provider == "anthropic"
        assert final_config.model == "claude-sonnet-4-6"
        assert final_config.anthropic_auth_mode == "api_key"
        assert final_config.ui_backend == "tui"
        assert final_config.default_mode == "daemon"

    def test_auxiliary_model_enabled_collects_provider_and_key(self):
        """Enabling the auxiliary step stores its provider, model, and the
        chosen provider's API key (a different company than the main agent)."""
        from EvoScientist.config.onboard.wizard import run_onboard

        mock_q = MagicMock()
        with (
            _patch_all_questionary(mock_q),
            patch("EvoScientist.config.onboard.wizard.load_config") as mock_load,
            patch("EvoScientist.config.onboard.wizard.save_config") as mock_save,
            patch("EvoScientist.config.onboard.wizard.console"),
            patch("EvoScientist.config.onboard.steps.console"),
            patch("EvoScientist.config.onboard.channels.console"),
            patch("EvoScientist.config.onboard.helpers.console"),
            patch("EvoScientist.config.onboard.wizard._step_tinytex"),
        ):
            mock_load.return_value = EvoScientistConfig()

            mock_q.select.return_value.ask.side_effect = [
                "tui",  # UI backend
                "anthropic",  # Provider
                "api_key",  # Anthropic auth mode
                "claude-sonnet-4-6",  # Model
                "max",  # Reasoning effort
                "assemble",  # Auxiliary: Assemble
                "openai",  # Auxiliary provider (a different company)
                "api_key",  # Auxiliary OpenAI auth mode
                "gpt-6-luna",  # Auxiliary model
                "daemon",  # Workspace mode
                True,  # Show thinking
            ]
            mock_q.password.return_value.ask.side_effect = [
                "",  # Main provider API key (keep current)
                "sk-aux-openai",  # Auxiliary provider API key
                "",  # Tavily key (keep current)
            ]
            mock_q.confirm.return_value.ask.side_effect = [
                True,  # Save config
            ]
            mock_q.text.return_value.ask.side_effect = [
                "",  # Workspace directory
            ]
            mock_q.checkbox.return_value.ask.return_value = []  # Skills: skip

            result = run_onboard(skip_validation=True)

        assert result is True
        final_config = mock_save.call_args_list[-1].args[0]
        assert final_config.auxiliary_provider == "openai"
        assert final_config.auxiliary_model == "gpt-6-luna"
        assert final_config.openai_auth_mode == "api_key"
        # The auxiliary provider's key is stored in its per-provider field.
        assert final_config.openai_api_key == "sk-aux-openai"
        # Main agent is untouched.
        assert final_config.provider == "anthropic"
        assert final_config.model == "claude-sonnet-4-6"

    @pytest.mark.parametrize(
        ("provider", "connection"),
        [
            ("openai", {"openai_api_key": "sk-main-openai"}),
            # The user's own endpoint may have no key.
            ("custom-openai", {"custom_openai_base_url": "https://llm.test/v1"}),
        ],
    )
    def test_auxiliary_same_provider_reuses_main_credentials(
        self, provider, connection
    ):
        """Same-provider co-pilot should not imply separate credentials exist."""
        from EvoScientist.config.onboard.wizard import run_onboard

        mock_q = MagicMock()
        with (
            _patch_all_questionary(mock_q),
            patch("EvoScientist.config.onboard.wizard.load_config") as mock_load,
            patch("EvoScientist.config.onboard.wizard.save_config") as mock_save,
            patch("EvoScientist.config.onboard.wizard.console"),
            patch("EvoScientist.config.onboard.steps.console"),
            patch(
                "EvoScientist.config.onboard.steps.list_custom_openai_models",
                return_value=[],
            ),
        ):
            mock_load.return_value = EvoScientistConfig(
                provider=provider, model="gpt-6-luna", **connection
            )
            mock_q.select.return_value.ask.side_effect = [
                "assemble",  # Auxiliary: Assemble
                provider,  # Same provider as the main model
                "gpt-6-luna",  # Auxiliary model
            ]
            mock_q.confirm.return_value.ask.side_effect = [True]  # Save config

            result = run_onboard(
                skip_validation=True, only_sections={"auxiliary_model"}
            )

        assert result is True
        final_config = mock_save.call_args_list[-1].args[0]
        assert final_config.auxiliary_provider == provider
        assert final_config.auxiliary_model == "gpt-6-luna"
        for name, value in connection.items():
            assert getattr(final_config, name) == value
        mock_q.text.assert_not_called()
        mock_q.password.assert_not_called()
        assert mock_q.select.return_value.ask.call_count == 3

    def test_auxiliary_same_provider_prompts_when_shared_key_missing(self):
        """Same-provider reuse should not hide a missing shared API key."""
        from EvoScientist.config.onboard.wizard import run_onboard

        mock_q = MagicMock()
        with (
            _patch_all_questionary(mock_q),
            patch("EvoScientist.config.onboard.wizard.load_config") as mock_load,
            patch("EvoScientist.config.onboard.wizard.save_config") as mock_save,
            patch("EvoScientist.config.onboard.wizard.console"),
            patch("EvoScientist.config.onboard.steps.console"),
            patch("EvoScientist.config.onboard.helpers.console"),
            patch(
                "EvoScientist.ccproxy_manager.is_ccproxy_available", return_value=True
            ),
        ):
            mock_load.return_value = EvoScientistConfig(
                provider="openai",
                model="gpt-6-luna",
                openai_auth_mode="api_key",
                openai_api_key="",
            )
            mock_q.select.return_value.ask.side_effect = [
                "assemble",  # Auxiliary: Assemble
                "openai",  # Same provider as the main model
                "api_key",  # Shared OpenAI auth mode
                "gpt-6-luna",  # Auxiliary model
            ]
            mock_q.password.return_value.ask.side_effect = [
                "sk-shared-openai",
            ]
            mock_q.confirm.return_value.ask.side_effect = [True]  # Save config

            result = run_onboard(
                skip_validation=True, only_sections={"auxiliary_model"}
            )

        assert result is True
        final_config = mock_save.call_args_list[-1].args[0]
        assert final_config.auxiliary_provider == "openai"
        assert final_config.auxiliary_model == "gpt-6-luna"
        assert final_config.openai_auth_mode == "api_key"
        assert final_config.openai_api_key == "sk-shared-openai"
        mock_q.password.assert_called_once()
        assert mock_q.select.return_value.ask.call_count == 4

    def test_auxiliary_openai_oauth_skips_api_key(self):
        """Auxiliary OpenAI goes through the auth step and skips keys on OAuth."""
        from EvoScientist.config.onboard.wizard import run_onboard
        from EvoScientist.llm.chatgpt_oauth import ChatGPTLogin

        mock_q = MagicMock()
        with (
            _patch_all_questionary(mock_q),
            patch("EvoScientist.config.onboard.wizard.load_config") as mock_load,
            patch("EvoScientist.config.onboard.wizard.save_config") as mock_save,
            patch("EvoScientist.config.onboard.wizard.console"),
            patch("EvoScientist.config.onboard.steps.console"),
            patch("EvoScientist.config.onboard.helpers.console"),
            patch(
                "EvoScientist.llm.chatgpt_oauth.status",
                return_value=ChatGPTLogin(signed_in=False),
            ) as mock_status,
        ):
            mock_load.return_value = EvoScientistConfig()
            mock_q.select.return_value.ask.side_effect = [
                "assemble",  # Auxiliary: Assemble
                "openai",  # Auxiliary provider
                "oauth",  # OpenAI auth mode
                "gpt-6-luna",  # Auxiliary model
            ]
            mock_q.confirm.return_value.ask.side_effect = [
                False,  # Do not log in to ChatGPT now
                True,  # Save config
            ]

            result = run_onboard(
                skip_validation=True, only_sections={"auxiliary_model"}
            )

        assert result is True
        final_config = mock_save.call_args_list[-1].args[0]
        assert final_config.auxiliary_provider == "openai"
        assert final_config.auxiliary_model == "gpt-6-luna"
        assert final_config.openai_auth_mode == "oauth"
        assert final_config.openai_api_key == ""
        mock_q.password.assert_not_called()
        mock_status.assert_called_once_with()

    def test_auxiliary_reconfigure_clears_unused_openai_oauth(self):
        """Switching co-pilot away from OpenAI clears stale OpenAI OAuth mode."""
        from EvoScientist.config.onboard.wizard import run_onboard

        mock_q = MagicMock()
        with (
            _patch_all_questionary(mock_q),
            patch("EvoScientist.config.onboard.wizard.load_config") as mock_load,
            patch("EvoScientist.config.onboard.wizard.save_config") as mock_save,
            patch("EvoScientist.config.onboard.wizard.console"),
            patch("EvoScientist.config.onboard.steps.console"),
            patch("EvoScientist.config.onboard.helpers.console"),
        ):
            mock_load.return_value = EvoScientistConfig(
                provider="anthropic",
                model="claude-sonnet-4-6",
                anthropic_auth_mode="oauth",
                auxiliary_provider="openai",
                auxiliary_model="gpt-6-luna",
                openai_auth_mode="oauth",
            )
            mock_q.select.return_value.ask.side_effect = [
                "assemble",  # Auxiliary: Assemble
                "minimax",  # Auxiliary provider no longer uses OpenAI
                "global",  # MiniMax region
                "minimax-m2",  # Auxiliary model
            ]
            mock_q.password.return_value.ask.side_effect = [
                "sk-minimax",  # MiniMax API key
            ]
            mock_q.confirm.return_value.ask.side_effect = [True]  # Save config

            result = run_onboard(
                skip_validation=True, only_sections={"auxiliary_model"}
            )

        assert result is True
        final_config = mock_save.call_args_list[-1].args[0]
        assert final_config.auxiliary_provider == "minimax"
        assert final_config.openai_auth_mode == "api_key"
        assert final_config.anthropic_auth_mode == "oauth"

    @pytest.mark.parametrize(
        ("provider", "model", "example"),
        [
            ("custom-openai", "gpt-6-luna", "https://api.example.com/v1"),
            # The Anthropic SDK adds /v1 itself, so an address with it fails.
            ("custom-anthropic", "claude-haiku-5-5", "https://api.example.com"),
        ],
    )
    def test_auxiliary_custom_provider_collects_base_url(
        self, provider, model, example
    ):
        """Regression for the custom-provider fix: a custom auxiliary provider
        collects its base URL (provider -> base URL -> key -> model order)."""
        from EvoScientist.config.onboard.wizard import run_onboard

        mock_q = MagicMock()
        with (
            _patch_all_questionary(mock_q),
            patch("EvoScientist.config.onboard.wizard.load_config") as mock_load,
            patch("EvoScientist.config.onboard.wizard.save_config") as mock_save,
            patch("EvoScientist.config.onboard.wizard.console"),
            patch("EvoScientist.config.onboard.steps.console"),
            patch("EvoScientist.config.onboard.channels.console"),
            patch("EvoScientist.config.onboard.helpers.console"),
            patch(
                "EvoScientist.config.onboard.steps.list_custom_openai_models",
                return_value=[],
            ),
        ):
            mock_load.return_value = EvoScientistConfig()
            mock_q.select.return_value.ask.side_effect = [
                "assemble",  # Auxiliary: Assemble
                provider,  # Auxiliary provider
                model,  # Auxiliary model (from the provider's registry)
            ]
            mock_q.text.return_value.ask.side_effect = [
                "https://my-endpoint/v1",  # Auxiliary base URL (custom provider)
            ]
            mock_q.password.return_value.ask.side_effect = [
                "sk-aux-custom",  # Auxiliary provider API key
            ]
            mock_q.confirm.return_value.ask.side_effect = [True]  # Save

            result = run_onboard(
                skip_validation=True, only_sections={"auxiliary_model"}
            )

        assert result is True
        final_config = mock_save.call_args_list[-1].args[0]
        assert final_config.auxiliary_provider == provider
        assert final_config.auxiliary_model == model
        # Base URL must be collected for the custom auxiliary provider.
        prefix = provider.replace("-", "_")
        assert getattr(final_config, f"{prefix}_base_url") == "https://my-endpoint/v1"
        assert getattr(final_config, f"{prefix}_api_key") == "sk-aux-custom"
        shown = fragment_list_to_text(mock_q.text.call_args.kwargs["placeholder"])
        assert shown.split()[-1] == example

    def test_returns_false_on_cancel(self):
        """Test that run_onboard returns False when cancelled."""
        from EvoScientist.config.onboard.wizard import run_onboard

        mock_q = MagicMock()
        with (
            _patch_all_questionary(mock_q),
            patch("EvoScientist.config.onboard.wizard.load_config") as mock_load,
            patch("EvoScientist.config.onboard.wizard.console"),
            patch("EvoScientist.config.onboard.steps.console"),
            patch("EvoScientist.config.onboard.channels.console"),
            patch("EvoScientist.config.onboard.helpers.console"),
            patch("EvoScientist.config.onboard.wizard._step_tinytex"),
        ):
            mock_load.return_value = EvoScientistConfig()

            # First selection returns None (Ctrl+C)
            mock_q.select.return_value.ask.return_value = None

            result = run_onboard(skip_validation=True)

        assert result is False

    def test_reset_then_no_restores_pre_wizard_config(self, tmp_path):
        """Regression: Reset → No must restore the original user file,
        NOT overwrite it with ``EvoScientistConfig()`` defaults.

        Reproduces a bug where the snapshot was refreshed after Reset, so
        declining the save silently wiped the user's previous settings.
        Verifies the raw-bytes revert path introduced for CodeRabbit's
        "file absence on cancel" comment.
        """
        from EvoScientist.config.onboard.wizard import run_onboard
        from EvoScientist.config.settings import save_config

        config_file = tmp_path / "config.yaml"
        existing = EvoScientistConfig(
            provider="openai",
            model="gpt-5",
            openai_api_key="sk-existing",
            ui_backend="cli",
        )

        mock_q = MagicMock()
        with patch(
            "EvoScientist.config.settings.get_config_path", return_value=config_file
        ):
            save_config(existing)
            # Append a comment that ``save_config`` would strip on
            # re-serialization. The test then proves revert restored the
            # EXACT bytes (not just rewrote the snapshot via save_config
            # and got lucky because logical content matched).
            with config_file.open("ab") as f:
                f.write(b"\n# user manual comment - must survive revert\n")
            original_bytes = config_file.read_bytes()

            with (
                _patch_all_questionary(mock_q),
                patch(
                    "EvoScientist.config.onboard.wizard.get_config_path",
                    return_value=config_file,
                ),
                patch("EvoScientist.config.onboard.wizard.console"),
                patch("EvoScientist.config.onboard.steps.console"),
                patch("EvoScientist.config.onboard.channels.console"),
                patch("EvoScientist.config.onboard.helpers.console"),
                patch("EvoScientist.config.onboard.wizard._step_tinytex"),
            ):
                mock_q.select.return_value.ask.side_effect = [
                    "reset",  # Keep/Modify/Reset → Reset
                    "tui",
                    "anthropic",
                    "api_key",
                    "claude-sonnet-4-6",
                    "max",  # Reasoning effort
                    "skip",  # Auxiliary: Skip (single driver)
                    "daemon",
                    True,
                ]
                mock_q.password.return_value.ask.side_effect = ["", ""]
                mock_q.confirm.return_value.ask.side_effect = [
                    False,  # Save? = No
                ]
                mock_q.text.return_value.ask.side_effect = [""]
                mock_q.checkbox.return_value.ask.return_value = []

                result = run_onboard(skip_validation=True)

        assert result is False
        assert config_file.exists(), "file should still exist after revert"
        assert config_file.read_bytes() == original_bytes, (
            "revert must restore EXACT pre-wizard bytes, not autosaved state"
        )

    def test_revert_removes_file_when_none_existed(self, tmp_path):
        """Brand-new user (no config.yaml) declines the final save: the file
        created by autosaves should be deleted to match the original state.
        """
        from EvoScientist.config.onboard.wizard import run_onboard

        config_file = tmp_path / "config.yaml"
        assert not config_file.exists()

        mock_q = MagicMock()
        with (
            _patch_all_questionary(mock_q),
            patch(
                "EvoScientist.config.settings.get_config_path",
                return_value=config_file,
            ),
            patch(
                "EvoScientist.config.onboard.wizard.get_config_path",
                return_value=config_file,
            ),
            patch("EvoScientist.config.onboard.wizard.console"),
            patch("EvoScientist.config.onboard.steps.console"),
            patch("EvoScientist.config.onboard.channels.console"),
            patch("EvoScientist.config.onboard.helpers.console"),
            patch("EvoScientist.config.onboard.wizard._step_tinytex"),
        ):
            mock_q.select.return_value.ask.side_effect = [
                "tui",
                "anthropic",
                "api_key",
                "claude-sonnet-4-6",
                "max",  # Reasoning effort
                "skip",  # Auxiliary: Skip (single driver)
                "daemon",
                True,
            ]
            mock_q.password.return_value.ask.side_effect = ["", ""]
            mock_q.confirm.return_value.ask.side_effect = [
                False,  # Save? = No
            ]
            mock_q.text.return_value.ask.side_effect = [""]
            mock_q.checkbox.return_value.ask.return_value = []

            result = run_onboard(skip_validation=True)

        assert result is False
        assert not config_file.exists(), (
            "revert must delete file that was autosaved into existence "
            "during the wizard run"
        )

    def test_preset_tavily_key_rejected_by_validator_is_fatal(self):
        """``--tavily-key`` preset must be validated like ``--api-key``;
        a rejected key raises rather than silently saving."""
        import pytest

        from EvoScientist.config.onboard.prompter import NonInteractivePrompter
        from EvoScientist.config.onboard.wizard import run_onboard

        prompter = NonInteractivePrompter(answers={"tavily_key": "tvly-bad"})

        with (
            patch(
                "EvoScientist.config.onboard.wizard.load_config",
                return_value=EvoScientistConfig(),
            ),
            patch("EvoScientist.config.onboard.wizard.save_config"),
            patch("EvoScientist.config.onboard.wizard.console"),
            patch(
                "EvoScientist.config.onboard.validators.validate_tavily_key",
                return_value=(False, "Invalid API key"),
            ),
        ):
            with pytest.raises(RuntimeError, match="--tavily-key rejected"):
                run_onboard(
                    skip_validation=False,
                    prompter=prompter,
                    only_sections={"tavily"},
                )

    def test_preset_tavily_key_skips_validation_when_flagged(self):
        """``--skip-validation`` must bypass the preset tavily check."""
        from EvoScientist.config.onboard.prompter import NonInteractivePrompter
        from EvoScientist.config.onboard.wizard import run_onboard

        prompter = NonInteractivePrompter(answers={"tavily_key": "tvly-bad"})

        mock_q = MagicMock()
        with (
            _patch_all_questionary(mock_q),
            patch(
                "EvoScientist.config.onboard.wizard.load_config",
                return_value=EvoScientistConfig(),
            ),
            patch("EvoScientist.config.onboard.wizard.save_config"),
            patch("EvoScientist.config.onboard.wizard.console"),
            patch(
                "EvoScientist.config.onboard.validators.validate_tavily_key"
            ) as mock_validate,
        ):
            mock_q.confirm.return_value.ask.side_effect = [True]  # Save? = Yes
            run_onboard(
                skip_validation=True,
                prompter=prompter,
                only_sections={"tavily"},
            )
            mock_validate.assert_not_called()

    def test_unattended_run_insists_on_a_key_only_where_one_is_needed(
        self, monkeypatch, capsys
    ):
        from EvoScientist.config.onboard.prompter import NonInteractivePrompter
        from EvoScientist.config.onboard.wizard import run_onboard

        monkeypatch.setenv("CUSTOM_OPENAI_BASE_URL", "https://llm.test/v1")
        mock_q = MagicMock()

        def onboard(provider: str, **flags) -> EvoScientistConfig:
            answers = {"provider": provider, "model": "my-model", **flags}
            prompter = NonInteractivePrompter(answers, strict=True)
            run_onboard(skip_validation=True, prompter=prompter)
            return mock_save.call_args.args[0]

        with (
            _patch_all_questionary(mock_q),
            patch(
                "EvoScientist.config.onboard.wizard.load_config",
                side_effect=EvoScientistConfig,
            ),
            patch("EvoScientist.config.onboard.wizard.save_config") as mock_save,
            patch("EvoScientist.config.onboard.wizard.console"),
        ):
            assert onboard("custom-openai").provider == "custom-openai"
            assert "API Key: not set" in capsys.readouterr().out
            saved = onboard("custom-openai", api_key="sk-given")
            assert saved.custom_openai_api_key == "sk-given"
            monkeypatch.setenv("CUSTOM_OPENAI_API_KEY", "sk-env")
            onboard("custom-openai")
            assert "not set" not in capsys.readouterr().out
            with pytest.raises(RuntimeError, match="Pass --api-key"):
                onboard("openrouter")
        mock_q.password.assert_not_called()


class TestOnboardCliErrorPresentation:
    """The CLI must turn the wizard's non-interactive ``RuntimeError`` signals
    into a clean message + exit code 1, not a raw Python traceback."""

    def test_runtime_error_becomes_clean_typer_exit(self):
        import typer

        from EvoScientist.cli.commands import _run_onboard_cli

        with (
            patch(
                "EvoScientist.config.onboard.run_onboard",
                side_effect=RuntimeError("--tavily-key rejected by validator: nope"),
            ),
            patch("EvoScientist.cli.commands.console") as mock_console,
        ):
            with pytest.raises(typer.Exit) as exc_info:
                _run_onboard_cli(skip_validation=False)

        assert exc_info.value.exit_code == 1
        # The error message reaches the user via console, not a traceback.
        printed = " ".join(str(c.args[0]) for c in mock_console.print.call_args_list)
        assert "rejected by validator" in printed


# =============================================================================
# Test TinyTeX helpers
# =============================================================================


class TestCheckLatexComponents:
    """Tests for _check_latex_components()."""

    def test_all_available(self):
        """All three components found → all True."""
        from EvoScientist.config.onboard.helpers import _check_latex_components

        with (
            patch("EvoScientist.config.onboard.helpers.shutil") as mock_sh,
            patch("EvoScientist.config.onboard.helpers.subprocess") as mock_sp,
        ):
            mock_sh.which.return_value = "/usr/local/bin/cmd"
            mock_sp.TimeoutExpired = subprocess.TimeoutExpired
            mock_sp.run.return_value = Mock(returncode=0)
            result = _check_latex_components()
            assert result == {"pdflatex": True, "latexmk": True, "tlmgr": True}

    def test_only_pdflatex(self):
        """Only pdflatex available."""
        from EvoScientist.config.onboard.helpers import _check_latex_components

        with (
            patch("EvoScientist.config.onboard.helpers.shutil") as mock_sh,
            patch("EvoScientist.config.onboard.helpers.subprocess") as mock_sp,
        ):
            mock_sh.which.side_effect = lambda cmd: (
                "/usr/local/bin/pdflatex" if cmd == "pdflatex" else None
            )
            mock_sp.TimeoutExpired = subprocess.TimeoutExpired
            mock_sp.run.return_value = Mock(returncode=0)
            result = _check_latex_components()
            assert result == {
                "pdflatex": True,
                "latexmk": False,
                "tlmgr": False,
            }

    def test_none_available(self):
        """Nothing found → all False."""
        from EvoScientist.config.onboard.helpers import _check_latex_components

        with patch("EvoScientist.config.onboard.helpers.shutil") as mock_sh:
            mock_sh.which.return_value = None
            result = _check_latex_components()
            assert result == {
                "pdflatex": False,
                "latexmk": False,
                "tlmgr": False,
            }

    def test_found_component_needs_a_working_version(self):
        """A command on PATH counts only if its own ``--version`` exits 0 in time."""
        from EvoScientist.config.onboard.helpers import _check_latex_components

        def version(args, **kwargs):
            if args[0] == "/bin/pdflatex":
                raise subprocess.TimeoutExpired(args, 10)
            return Mock(returncode=1 if args[0] == "/bin/latexmk" else 0)

        with (
            patch("EvoScientist.config.onboard.helpers.shutil") as mock_sh,
            patch("EvoScientist.config.onboard.helpers.subprocess") as mock_sp,
        ):
            mock_sh.which.side_effect = lambda cmd: f"/bin/{cmd}"
            mock_sp.TimeoutExpired = subprocess.TimeoutExpired
            mock_sp.run.side_effect = version
            result = _check_latex_components()
        assert result == {"pdflatex": False, "latexmk": False, "tlmgr": True}


class TestAutoInstallLatexmk:
    """Tests for _auto_install_latexmk()."""

    def test_success(self):
        """tlmgr install latexmk succeeds."""
        from EvoScientist.config.onboard.helpers import _auto_install_latexmk

        with (
            patch("EvoScientist.config.onboard.helpers.shutil") as mock_sh,
            patch("EvoScientist.config.onboard.helpers.subprocess") as mock_sp,
            patch("EvoScientist.config.onboard.helpers.console") as mock_con,
        ):
            mock_sh.which.side_effect = lambda cmd: f"/usr/local/bin/{cmd}"
            mock_sp.run.return_value = Mock(returncode=0)
            mock_sp.TimeoutExpired = subprocess.TimeoutExpired
            _auto_install_latexmk()
            success_printed = any(
                "latexmk installed" in str(c) for c in mock_con.print.call_args_list
            )
            assert success_printed

    def test_tlmgr_not_found(self):
        """tlmgr not on PATH → does nothing."""
        from EvoScientist.config.onboard.helpers import _auto_install_latexmk

        with (
            patch("EvoScientist.config.onboard.helpers.shutil") as mock_sh,
            patch("EvoScientist.config.onboard.helpers.subprocess") as mock_sp,
            patch("EvoScientist.config.onboard.helpers.console"),
        ):
            mock_sh.which.return_value = None
            _auto_install_latexmk()
            mock_sp.run.assert_not_called()

    def test_install_fails(self):
        """tlmgr install returns nonzero → warns."""
        from EvoScientist.config.onboard.helpers import _auto_install_latexmk

        with (
            patch("EvoScientist.config.onboard.helpers.shutil") as mock_sh,
            patch("EvoScientist.config.onboard.helpers.subprocess") as mock_sp,
            patch("EvoScientist.config.onboard.helpers.console") as mock_con,
        ):
            mock_sh.which.side_effect = lambda cmd: (
                "/usr/local/bin/tlmgr" if cmd == "tlmgr" else None
            )
            mock_sp.run.return_value = Mock(returncode=1)
            mock_sp.TimeoutExpired = subprocess.TimeoutExpired
            _auto_install_latexmk()
            warn_printed = any(
                "Failed" in str(c) for c in mock_con.print.call_args_list
            )
            assert warn_printed


class TestDetectTinytexInstallMethod:
    """Tests for _detect_tinytex_install_method()."""

    def test_macos_with_curl(self):
        """macOS with curl → curl method."""
        from EvoScientist.config.onboard.helpers import _detect_tinytex_install_method

        with (
            patch("EvoScientist.config.onboard.helpers.sys") as mock_sys,
            patch("EvoScientist.config.onboard.helpers.shutil") as mock_sh,
        ):
            mock_sys.platform = "darwin"
            mock_sh.which.side_effect = lambda cmd: (
                "/usr/bin/curl" if cmd == "curl" else None
            )
            method, command = _detect_tinytex_install_method()
            assert method == "curl"
            assert "install-bin-unix.sh" in command

    def test_linux_wget_fallback(self):
        """Linux without curl, with wget → wget method."""
        from EvoScientist.config.onboard.helpers import _detect_tinytex_install_method

        with (
            patch("EvoScientist.config.onboard.helpers.sys") as mock_sys,
            patch("EvoScientist.config.onboard.helpers.shutil") as mock_sh,
        ):
            mock_sys.platform = "linux"
            mock_sh.which.side_effect = lambda cmd: (
                "/usr/bin/wget" if cmd == "wget" else None
            )
            method, command = _detect_tinytex_install_method()
            assert method == "wget"
            assert "install-bin-unix.sh" in command

    def test_windows_choco(self):
        """Windows with choco → choco method."""
        from EvoScientist.config.onboard.helpers import _detect_tinytex_install_method

        with (
            patch("EvoScientist.config.onboard.helpers.sys") as mock_sys,
            patch("EvoScientist.config.onboard.helpers.shutil") as mock_sh,
        ):
            mock_sys.platform = "win32"
            mock_sh.which.side_effect = lambda cmd: (
                "C:\\choco\\choco.exe" if cmd == "choco" else None
            )
            method, command = _detect_tinytex_install_method()
            assert method == "choco"
            assert "tinytex" in command

    def test_windows_scoop(self):
        """Windows with scoop (no choco) → scoop method."""
        from EvoScientist.config.onboard.helpers import _detect_tinytex_install_method

        with (
            patch("EvoScientist.config.onboard.helpers.sys") as mock_sys,
            patch("EvoScientist.config.onboard.helpers.shutil") as mock_sh,
        ):
            mock_sys.platform = "win32"
            mock_sh.which.side_effect = lambda cmd: (
                "C:\\scoop\\scoop.exe" if cmd == "scoop" else None
            )
            method, command = _detect_tinytex_install_method()
            assert method == "scoop"
            assert "tinytex" in command

    def test_no_tools(self):
        """No tools available → manual method."""
        from EvoScientist.config.onboard.helpers import _detect_tinytex_install_method

        with (
            patch("EvoScientist.config.onboard.helpers.sys") as mock_sys,
            patch("EvoScientist.config.onboard.helpers.shutil") as mock_sh,
        ):
            mock_sys.platform = "linux"
            mock_sh.which.return_value = None
            method, command = _detect_tinytex_install_method()
            assert method == "manual"
            assert "yihui.org" in command


class TestInstallTinytex:
    """Tests for _install_tinytex()."""

    def test_curl_install_success(self):
        """curl install succeeds → True."""
        from EvoScientist.config.onboard.helpers import _install_tinytex

        with patch("EvoScientist.config.onboard.helpers.subprocess") as mock_sp:
            mock_sp.run.return_value = Mock(returncode=0)
            mock_sp.TimeoutExpired = subprocess.TimeoutExpired
            assert _install_tinytex("curl", "curl -sL ... | sh") is True
            mock_sp.run.assert_called_once()
            # Verify shell=True was used for pipe commands
            _, kwargs = mock_sp.run.call_args
            assert kwargs.get("shell") is True

    def test_curl_install_timeout(self):
        """curl install times out → False."""
        from EvoScientist.config.onboard.helpers import _install_tinytex

        with (
            patch("EvoScientist.config.onboard.helpers.subprocess") as mock_sp,
            patch("EvoScientist.config.onboard.helpers.console"),
        ):
            mock_sp.run.side_effect = subprocess.TimeoutExpired("curl", 300)
            mock_sp.TimeoutExpired = subprocess.TimeoutExpired
            assert _install_tinytex("curl", "curl -sL ... | sh") is False

    def test_choco_install_success(self):
        """choco install succeeds → True."""
        from EvoScientist.config.onboard.helpers import _install_tinytex

        with (
            patch("EvoScientist.config.onboard.helpers.subprocess") as mock_sp,
            patch("EvoScientist.config.onboard.helpers.shutil") as mock_sh,
        ):
            mock_sh.which.return_value = "C:\\choco\\choco.exe"
            mock_sp.run.return_value = Mock(returncode=0)
            mock_sp.TimeoutExpired = subprocess.TimeoutExpired
            assert _install_tinytex("choco", "choco install tinytex -y") is True

    def test_manual_returns_false(self):
        """manual method → False immediately."""
        from EvoScientist.config.onboard.helpers import _install_tinytex

        assert _install_tinytex("manual", "https://yihui.org/tinytex/") is False


class TestStepTinytex:
    """Tests for _step_tinytex()."""

    def test_user_declines_prepare(self):
        """User says No to 'Prepare LaTeX environment?' → skipped."""
        from EvoScientist.config.onboard.steps import _step_tinytex

        with (
            patch("EvoScientist.config.onboard.steps.questionary") as mock_q,
            patch("EvoScientist.config.onboard.steps._print_step_skipped") as mock_ps,
            patch("EvoScientist.config.onboard.steps.console"),
        ):
            mock_q.select.return_value.ask.return_value = False
            _step_tinytex()
            mock_ps.assert_called_once_with("LaTeX", "skipped")

    def test_already_installed_all_components(self):
        """User says Yes, all components available → prints detailed status."""
        from EvoScientist.config.onboard.steps import _step_tinytex

        with (
            patch("EvoScientist.config.onboard.steps.questionary") as mock_q,
            patch(
                "EvoScientist.config.onboard.steps._check_latex_components",
                return_value={
                    "pdflatex": True,
                    "latexmk": True,
                    "tlmgr": True,
                },
            ),
            patch(
                "EvoScientist.config.onboard.steps._print_latex_status"
            ) as mock_status,
            patch("EvoScientist.config.onboard.steps.console"),
        ):
            mock_q.select.return_value.ask.return_value = True
            _step_tinytex()
            mock_status.assert_called_once()

    def test_already_installed_missing_latexmk(self):
        """pdflatex + tlmgr present but latexmk missing → auto-installs."""
        from EvoScientist.config.onboard.steps import _step_tinytex

        with (
            patch("EvoScientist.config.onboard.steps.questionary") as mock_q,
            patch(
                "EvoScientist.config.onboard.steps._check_latex_components",
                return_value={
                    "pdflatex": True,
                    "latexmk": False,
                    "tlmgr": True,
                },
            ),
            patch("EvoScientist.config.onboard.steps._print_latex_status"),
            patch(
                "EvoScientist.config.onboard.steps._auto_install_latexmk"
            ) as mock_auto,
            patch("EvoScientist.config.onboard.steps.console"),
        ):
            mock_q.select.return_value.ask.return_value = True
            _step_tinytex()
            mock_auto.assert_called_once()

    def test_user_installs_successfully(self):
        """Yes → not found → confirms install → succeeds → re-check passes."""
        from EvoScientist.config.onboard.steps import _step_tinytex

        all_false = {"pdflatex": False, "latexmk": False, "tlmgr": False}
        all_true = {"pdflatex": True, "latexmk": True, "tlmgr": True}
        with (
            patch(
                "EvoScientist.config.onboard.steps._check_latex_components",
                side_effect=[all_false, all_true],
            ),
            patch(
                "EvoScientist.config.onboard.steps._detect_tinytex_install_method",
                return_value=("curl", "curl ... | sh"),
            ),
            patch(
                "EvoScientist.config.onboard.steps._install_tinytex",
                return_value=True,
            ),
            patch("EvoScientist.config.onboard.steps.questionary") as mock_q,
            patch("EvoScientist.config.onboard.steps._print_step_result") as mock_pr,
            patch("EvoScientist.config.onboard.steps._print_latex_status"),
            patch("EvoScientist.config.onboard.steps.console"),
        ):
            mock_q.select.return_value.ask.return_value = True
            mock_q.confirm.return_value.ask.return_value = True
            _step_tinytex()
            mock_pr.assert_called_once_with("LaTeX", "TinyTeX installed")

    def test_user_declines_install(self):
        """Yes to prepare → not found → declines install → skipped."""
        from EvoScientist.config.onboard.steps import _step_tinytex

        all_false = {"pdflatex": False, "latexmk": False, "tlmgr": False}
        with (
            patch(
                "EvoScientist.config.onboard.steps._check_latex_components",
                return_value=all_false,
            ),
            patch(
                "EvoScientist.config.onboard.steps._detect_tinytex_install_method",
                return_value=("curl", "curl ... | sh"),
            ),
            patch("EvoScientist.config.onboard.steps.questionary") as mock_q,
            patch("EvoScientist.config.onboard.steps._print_step_skipped") as mock_ps,
            patch("EvoScientist.config.onboard.steps.console"),
        ):
            mock_q.select.return_value.ask.return_value = True
            mock_q.confirm.return_value.ask.return_value = False
            _step_tinytex()
            mock_ps.assert_called_once_with("LaTeX", "skipped")

    def test_install_fails(self):
        """Yes → not found → confirms install → install fails."""
        from EvoScientist.config.onboard.steps import _step_tinytex

        all_false = {"pdflatex": False, "latexmk": False, "tlmgr": False}
        with (
            patch(
                "EvoScientist.config.onboard.steps._check_latex_components",
                return_value=all_false,
            ),
            patch(
                "EvoScientist.config.onboard.steps._detect_tinytex_install_method",
                return_value=("curl", "curl ... | sh"),
            ),
            patch(
                "EvoScientist.config.onboard.steps._install_tinytex",
                return_value=False,
            ),
            patch("EvoScientist.config.onboard.steps.questionary") as mock_q,
            patch("EvoScientist.config.onboard.steps._print_step_result") as mock_pr,
            patch("EvoScientist.config.onboard.steps.console"),
        ):
            mock_q.select.return_value.ask.return_value = True
            mock_q.confirm.return_value.ask.return_value = True
            _step_tinytex()
            mock_pr.assert_called_once_with(
                "LaTeX", "installation failed", success=False
            )

    def test_installed_but_not_in_path(self):
        """Install succeeds but pdflatex not yet in PATH → warns user."""
        from EvoScientist.config.onboard.steps import _step_tinytex

        all_false = {"pdflatex": False, "latexmk": False, "tlmgr": False}
        with (
            patch(
                "EvoScientist.config.onboard.steps._check_latex_components",
                side_effect=[all_false, all_false],
            ),
            patch(
                "EvoScientist.config.onboard.steps._detect_tinytex_install_method",
                return_value=("curl", "curl ... | sh"),
            ),
            patch(
                "EvoScientist.config.onboard.steps._install_tinytex",
                return_value=True,
            ),
            patch("EvoScientist.config.onboard.steps.questionary") as mock_q,
            patch("EvoScientist.config.onboard.steps._print_step_result") as mock_pr,
            patch("EvoScientist.config.onboard.steps.console") as mock_con,
        ):
            mock_q.select.return_value.ask.return_value = True
            mock_q.confirm.return_value.ask.return_value = True
            _step_tinytex()
            path_warning_printed = any(
                "PATH" in str(call) for call in mock_con.print.call_args_list
            )
            assert path_warning_printed
            mock_pr.assert_called_once_with(
                "LaTeX", "installed (restart terminal for PATH)"
            )

    def test_manual_method(self):
        """Yes to prepare → not found → manual method → prints URL, no install prompt."""
        from EvoScientist.config.onboard.steps import _step_tinytex

        all_false = {"pdflatex": False, "latexmk": False, "tlmgr": False}
        with (
            patch(
                "EvoScientist.config.onboard.steps._check_latex_components",
                return_value=all_false,
            ),
            patch(
                "EvoScientist.config.onboard.steps._detect_tinytex_install_method",
                return_value=("manual", "https://yihui.org/tinytex/"),
            ),
            patch("EvoScientist.config.onboard.steps.questionary") as mock_q,
            patch("EvoScientist.config.onboard.steps._print_step_skipped") as mock_ps,
            patch("EvoScientist.config.onboard.steps.console"),
        ):
            mock_q.select.return_value.ask.return_value = True
            _step_tinytex()
            mock_ps.assert_called_once_with("LaTeX", "manual install needed")


class TestXiaomiTokenPlanRegion:
    def test_non_interactive_defaults_to_cn(self, monkeypatch):
        from EvoScientist.config.onboard.wizard import _configure_provider_base_url

        monkeypatch.delenv("MIMO_TOKEN_PLAN_BASE_URL", raising=False)
        config = EvoScientistConfig()
        _configure_provider_base_url(config, "xiaomi-token-plan", strict=True)

        assert (
            config.mimo_token_plan_base_url
            == "https://token-plan-cn.xiaomimimo.com/anthropic"
        )

    def test_non_interactive_blank_env_reaches_validator_as_default(self, monkeypatch):
        from EvoScientist.config.onboard.helpers import _provider_key_info
        from EvoScientist.config.onboard.wizard import _configure_provider_base_url

        monkeypatch.setenv("MIMO_TOKEN_PLAN_BASE_URL", "  ")
        config = EvoScientistConfig()
        _configure_provider_base_url(config, "xiaomi-token-plan", strict=True)
        with patch(
            "EvoScientist.config.provider_keys.check_xiaomi_key"
        ) as mock_validate:
            _provider_key_info(config, "xiaomi-token-plan")[2]("tp-key")

        default = "https://token-plan-cn.xiaomimimo.com/anthropic"
        assert config.mimo_token_plan_base_url == default
        assert mock_validate.call_args.kwargs["base_url"] == default

    def test_region_step_returns_selected_region(self):
        from EvoScientist.config.onboard.steps import _step_xiaomi_token_plan_region

        config = EvoScientistConfig(
            mimo_token_plan_base_url="https://token-plan-ams.xiaomimimo.com/anthropic"
        )
        with patch("questionary.select") as mock_select:
            mock_select.return_value.ask.return_value = "sgp"
            url = _step_xiaomi_token_plan_region(config)

        assert url == "https://token-plan-sgp.xiaomimimo.com/anthropic"
        assert mock_select.call_args.kwargs["default"] == "ams"


@pytest.mark.parametrize(
    ("provider", "validator", "field", "env", "default"),
    [
        (
            "minimax",
            "check_minimax_key",
            "minimax_base_url",
            "MINIMAX_BASE_URL",
            "https://api.minimaxi.com/anthropic",
        ),
        (
            "xiaomi-token-plan",
            "check_xiaomi_key",
            "mimo_token_plan_base_url",
            "MIMO_TOKEN_PLAN_BASE_URL",
            "https://token-plan-cn.xiaomimimo.com/anthropic",
        ),
    ],
)
def test_key_validator_ignores_blank_base_url(
    monkeypatch, provider, validator, field, env, default
):
    """Whitespace in either the saved config or the env var falls back to the default."""
    from EvoScientist.config.onboard.helpers import _provider_key_info

    monkeypatch.setenv(env, "  ")
    config = EvoScientistConfig(**{field: "  "})
    with patch(f"EvoScientist.config.provider_keys.{validator}") as mock_validate:
        _provider_key_info(config, provider)[2]("key")

    assert mock_validate.call_args.kwargs["base_url"] == default


class TestEnsureNpx:
    """_ensure_npx installs the private Node via ensure_node after confirmation."""

    def _run(self, *, npx_after: bool, confirm, ensure=None):
        from EvoScientist.config.onboard import helpers
        from EvoScientist.setup import node as setup_node

        checks = iter([False, npx_after])
        ensure = ensure or MagicMock()
        with (
            patch.object(helpers, "_check_npx", side_effect=lambda: next(checks)),
            patch.object(helpers.questionary, "confirm") as mock_confirm,
            patch.object(setup_node, "ensure_node", ensure),
            patch.object(setup_node, "activate_runtime") as mock_activate,
        ):
            mock_confirm.return_value.ask.return_value = confirm
            result = helpers._ensure_npx("test reason")
        return result, ensure, mock_activate

    def test_confirmed_install_makes_npx_available(self):
        result, ensure, activate = self._run(npx_after=True, confirm=True)
        assert result is True
        ensure.assert_called_once()
        assert callable(ensure.call_args.kwargs["progress"])
        activate.assert_called_once_with()

    def test_declined_install_does_nothing(self):
        result, ensure, activate = self._run(npx_after=False, confirm=False)
        assert result is False
        ensure.assert_not_called()
        activate.assert_not_called()

    def test_failed_install_returns_false(self):
        from EvoScientist.setup.protocol import StageError

        ensure = MagicMock(side_effect=StageError("download_failed", "offline"))
        result, _, activate = self._run(npx_after=False, confirm=True, ensure=ensure)
        assert result is False
        activate.assert_not_called()

    def test_cancelled_prompt_raises_keyboard_interrupt(self):
        with pytest.raises(KeyboardInterrupt):
            self._run(npx_after=False, confirm=None)


class TestMirrorIsNotAnOnboardingSetting:
    def test_config_with_only_the_mirror_set_is_a_fresh_config(self):
        from EvoScientist.config.onboard.wizard import _config_has_meaningful_settings

        assert not _config_has_meaningful_settings(EvoScientistConfig(mirror="cn"))
        assert _config_has_meaningful_settings(EvoScientistConfig(model="other"))

    def test_reset_keeps_the_mirror(self):
        from EvoScientist.config.onboard import wizard

        with patch.object(wizard.questionary, "select") as select:
            select.return_value.ask.return_value = "reset"
            _sections, config = wizard._open_existing_config_prompt(
                EvoScientistConfig(mirror="cn", model="other")
            )
        assert (config.mirror, config.model) == ("cn", EvoScientistConfig().model)
