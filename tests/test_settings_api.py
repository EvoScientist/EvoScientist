"""Tests for /api/settings (EvoScientist.langgraph_dev.settings_api + http routes)."""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from starlette.testclient import TestClient

from EvoScientist import local_secret, paths
from EvoScientist.config import provider_keys, store
from EvoScientist.config.provider_keys import KEY_SPECS, KeyCheck
from EvoScientist.config.settings import _ENV_MAPPINGS, get_config_path
from EvoScientist.langgraph_dev import settings_api
from EvoScientist.langgraph_dev.http import app


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """A fresh env-origin record and restart baseline."""
    from EvoScientist.config import settings

    monkeypatch.setattr(settings, "_ENV_ORIGINS", {})
    monkeypatch.setattr(settings_api, "_baseline", None)


@pytest.fixture
def config_file() -> Path:
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture
def server(monkeypatch, no_workspace_setup):
    from EvoScientist.langgraph_dev import workspace_setup

    async def no_reconcile():
        return 0, []

    # A saved AutoSkills setting reconciles every project's cron in the
    # background, which needs the runtime's store.
    monkeypatch.setattr(
        workspace_setup, "reconcile_autoskills_everywhere", no_reconcile
    )
    monkeypatch.setattr(local_secret, "_value", None)
    # As the server's start does (langgraph_dev.checkpointer).
    settings_api.capture_restart_baseline()
    with TestClient(
        app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)
    ) as client:
        yield client


@pytest.fixture
def secret(server) -> dict[str, str]:
    value = (paths.SERVER_HOME / local_secret.FILE_NAME).read_text()
    return {local_secret.HEADER: value}


def _mapping(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _no_checks():
    """Key checks are live requests; every test that saves a key mocks them."""
    return patch.object(
        settings_api, "run_check", return_value=KeyCheck("valid", "Valid")
    )


class TestGet:
    def test_url_passwords_are_hidden(self, server, config_file):
        config_file.write_text(
            "telegram_proxy: http://me:hunter2@proxy.test:3128\n"
            "slack_proxy: http://proxy.test:3128\n"
            "custom_openai_base_url: https://u:pw@llm.test/v1\n",
            encoding="utf-8",
        )
        response = server.get("/api/settings")
        assert "hunter2" not in response.text
        settings = response.json()["settings"]
        assert settings["telegram_proxy"] == "http://***@proxy.test:3128"
        assert settings["slack_proxy"] == "http://proxy.test:3128"
        assert settings["custom_openai_base_url"] == "https://***@llm.test/v1"

    @pytest.mark.parametrize("password", ["pa/ss", "pa?ss", "pa#ss", "p@ss"])
    def test_url_passwords_with_url_characters_are_hidden(
        self, server, config_file, password
    ):
        config_file.write_text(
            f"telegram_proxy: 'http://me:{password}@proxy.test:3128'\n",
            encoding="utf-8",
        )
        response = server.get("/api/settings")
        assert password not in response.text
        assert response.json()["settings"]["telegram_proxy"] == (
            "http://***@proxy.test:3128"
        )

    def test_url_with_leading_whitespace_is_hidden(self, server, secret, config_file):
        # PATCH keeps a string as sent, so the space reaches the file.
        value = "  http://me:hunter2@proxy.test:3128"
        server.patch("/api/settings", json={"telegram_proxy": value}, headers=secret)
        response = server.get("/api/settings")
        assert "hunter2" not in response.text
        assert response.json()["settings"]["telegram_proxy"] == (
            "  http://***@proxy.test:3128"
        )

    def test_secrets_never_leave_the_server(self, server, config_file):
        config_file.write_text(
            "openai_api_key: sk-openai-1234567890\n"
            "tavily_api_key: tvly-short\n"
            "telegram_bot_token: 123456:TELEGRAMSECRET\n"
            "email_smtp_password: hunter2-long-password\n"
            "feishu_encrypt_key: FEISHUENCRYPT\n",
            encoding="utf-8",
        )
        response = server.get("/api/settings")
        assert response.status_code == 200
        for value in (
            "sk-openai-123456",
            "TELEGRAMSECRET",
            "hunter2",
            "FEISHUENCRYPT",
            "tvly-short",
        ):
            assert value not in response.text
        settings = response.json()["settings"]
        assert settings["openai_api_key"] == {"set": True, "hint": "…7890"}
        assert settings["tavily_api_key"] == {"set": True, "hint": "…hort"}
        assert settings["telegram_bot_token"] == {"set": True}
        assert settings["email_smtp_password"] == {"set": True}
        assert settings["anthropic_api_key"] == {"set": False}
        assert settings["mimo_token_plan_base_url"] == ""

    def test_shape(self, server):
        body = server.get("/api/settings").json()
        assert set(body) == {
            "settings",
            "sources",
            "read_only",
            "providers",
            "setup_needed",
            "restart_required",
            "restart_fields",
            "revision",
            "config_error",
            "instance",
            "chatgpt",
        }
        assert body["revision"] is None
        assert "dangerous_mode" in body["read_only"]
        assert body["providers"]["ollama"] == {
            "label": "Ollama",
            "key_field": None,
            "base_url_field": "ollama_base_url",
            "needs_key": False,
            "needs_base_url": False,
            "has_check": True,
            "lists_models": True,
        }
        assert "tavily" not in body["providers"]

    def test_instance_names_the_loaded_secret(self, server, secret):
        value = secret[local_secret.HEADER]
        expected = hashlib.sha256(
            b"evoscientist-instance:" + value.encode("ascii")
        ).hexdigest()[:16]
        response = server.get("/api/settings")
        assert response.json()["instance"] == expected
        assert value not in response.text

    def test_instance_is_none_without_a_secret(self, server, monkeypatch):
        monkeypatch.setattr(local_secret, "_value", None)
        assert server.get("/api/settings").json()["instance"] is None

    def test_instance_differs_per_secret(self, monkeypatch):
        monkeypatch.setattr(local_secret, "_value", "a" * 43)
        first = local_secret.instance_id()
        monkeypatch.setattr(local_secret, "_value", "b" * 43)
        second = local_secret.instance_id()
        assert first != second
        assert len(first) == len(second) == 16
        assert first == first.lower()
        int(first, 16)  # hex

    def test_settings_are_the_file_values(self, server, config_file, monkeypatch):
        config_file.write_text("langgraph_dev_port: 7000\n", encoding="utf-8")
        monkeypatch.setenv("EVOSCIENTIST_LANGGRAPH_DEV_PORT", "7999")
        assert (
            server.get("/api/settings").json()["settings"]["langgraph_dev_port"] == 7000
        )

    def test_unparseable_file(self, server, config_file):
        config_file.write_bytes(b"openai_api_key: sk-x\n  bad: [\n")
        body = server.get("/api/settings").json()
        assert body["config_error"]["error"] == "config_unreadable"
        assert body["config_error"]["detail"].startswith("line ")
        assert "sk-x" not in str(body["config_error"])
        assert body["setup_needed"] is False
        assert body["restart_required"] is False


class TestChatGPTSignIn:
    """The page shows whether a ChatGPT plan is signed in, never the token."""

    def test_not_signed_in(self, server, monkeypatch, tmp_path):
        monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
        body = server.get("/api/settings").json()
        assert body["chatgpt"] == {"signed_in": False, "plan": None, "problem": None}

    def test_signed_in_shows_the_plan_and_no_token(self, server, monkeypatch, tmp_path):
        from datetime import UTC, datetime, timedelta

        from langchain_openai.chatgpt_oauth import (
            _ChatGPTToken,
            _FileChatGPTOAuthTokenProvider,
        )

        from EvoScientist.llm import chatgpt_oauth

        monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
        path = chatgpt_oauth.token_path()
        path.parent.mkdir(parents=True)
        _FileChatGPTOAuthTokenProvider(path=path).save(
            _ChatGPTToken(
                access_token="tok-access-secret",
                refresh_token="tok-refresh-secret",
                expires_at=datetime.now(UTC) + timedelta(days=1),
                account_id="acct_1",
                plan_type="plus",
            )
        )

        response = server.get("/api/settings")

        assert response.json()["chatgpt"] == {
            "signed_in": True,
            "plan": "plus",
            "problem": None,
        }
        assert "tok-access-secret" not in response.text
        assert "tok-refresh-secret" not in response.text

    def test_page_loads_when_the_sign_in_module_does_not(self, server, monkeypatch):
        import sys

        import EvoScientist.llm as llm_pkg

        monkeypatch.delattr(llm_pkg, "chatgpt_oauth", raising=False)
        monkeypatch.setitem(sys.modules, "EvoScientist.llm.chatgpt_oauth", None)

        response = server.get("/api/settings")

        assert response.status_code == 200
        assert response.json()["chatgpt"] == {
            "signed_in": False,
            "plan": None,
            "problem": "sign-in is unavailable",
        }


class TestSetupNeeded:
    def test_no_file(self, server):
        assert server.get("/api/settings").json()["setup_needed"] is True

    def test_key_only_in_the_environment(self, server, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-from-env")
        assert server.get("/api/settings").json()["setup_needed"] is False

    def test_ollama(self, server, config_file):
        config_file.write_text("provider: ollama\n", encoding="utf-8")
        assert server.get("/api/settings").json()["setup_needed"] is False

    @pytest.mark.parametrize("provider", ["anthropic", "openai"])
    def test_oauth(self, server, config_file, provider):
        config_file.write_text(
            f"provider: {provider}\n{provider}_auth_mode: oauth\n", encoding="utf-8"
        )
        assert server.get("/api/settings").json()["setup_needed"] is False

    @pytest.mark.parametrize("base_url", ["''", "' '"])
    def test_custom_endpoint_needs_a_base_url(self, server, config_file, base_url):
        config_file.write_text(
            "provider: custom-openai\ncustom_openai_api_key: k\n"
            f"custom_openai_base_url: {base_url}\n",
            encoding="utf-8",
        )
        assert server.get("/api/settings").json()["setup_needed"] is True

    @pytest.mark.parametrize("provider", ["custom-openai", "custom-anthropic"])
    def test_custom_endpoint_may_have_no_key(self, server, config_file, provider):
        field = f"{provider.replace('-', '_')}_base_url"
        config_file.write_text(
            f"provider: {provider}\n{field}: https://llm.test\n", encoding="utf-8"
        )
        body = server.get("/api/settings").json()
        assert body["setup_needed"] is False
        # The WebUI's setup asks for a key only where this is true.
        assert body["providers"][provider]["needs_key"] is False

    def test_minimax_has_a_default_address(self, server, config_file):
        config_file.write_text(
            "provider: minimax\nminimax_api_key: k\n", encoding="utf-8"
        )
        assert server.get("/api/settings").json()["setup_needed"] is False


class TestSources:
    def test_file_env_default(self, server, config_file, monkeypatch):
        config_file.write_text("openai_api_key: sk-file\n", encoding="utf-8")
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-env")
        sources = server.get("/api/settings").json()["sources"]
        assert sources["openai_api_key"] == {"source": "file", "shadowed": False}
        assert sources["tavily_api_key"] == {"source": "env", "shadowed": True}
        assert sources["anthropic_api_key"] == {"source": "default", "shadowed": False}

    def test_env_shadows_a_saved_key(self, server, config_file, monkeypatch):
        config_file.write_text("openai_api_key: sk-file\n", encoding="utf-8")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
        sources = server.get("/api/settings").json()["sources"]
        assert sources["openai_api_key"]["shadowed"] is True


class TestPatchAuth:
    @pytest.mark.parametrize("headers", [{}, {local_secret.HEADER: "wrong"}])
    def test_refused_without_the_secret(self, server, config_file, headers):
        config_file.write_text("model: m1\n", encoding="utf-8")
        before = config_file.read_bytes()
        response = server.patch("/api/settings", json={"model": "m2"}, headers=headers)
        assert response.status_code == 403
        assert response.json() == {"error": "local_secret_required"}
        assert config_file.read_bytes() == before

    def test_test_key_needs_the_secret(self, server):
        response = server.post(
            "/api/settings/test-key", json={"provider": "openai", "key": "sk-x"}
        )
        assert response.status_code == 403


class TestPatch:
    def test_invalid_field_writes_nothing(self, server, secret, config_file):
        config_file.write_text("model: m1\n", encoding="utf-8")
        before = config_file.read_bytes()
        response = server.patch(
            "/api/settings",
            json={"show_thinking": False, "provider": "nope"},
            headers=secret,
        )
        assert response.status_code == 400
        assert response.json() == {"errors": {"provider": "unknown provider"}}
        assert config_file.read_bytes() == before

    def test_approval_bind_and_channel_access_fields_are_read_only(self):
        from dataclasses import fields

        from EvoScientist.config.settings import EvoScientistConfig

        names = {f.name for f in fields(EvoScientistConfig)}
        senders = {n for n in names if n.endswith("_allowed_senders")}
        assert senders  # one per channel
        expected = senders | {
            "dangerous_mode",
            "auto_approve",
            "auto_mode",
            "shell_allow_list",
            "sandbox_writable_paths",
            "langgraph_dev_host",
            "webui_host",
            "backend_allowed_origins",
            "signal_cli_path",
            "dm_policy",
            "require_mention",
            "discord_allowed_channels",
            "slack_allowed_channels",
            "wechat_personal_dm_policy",
            "wechat_personal_group_policy",
            "wechat_personal_group_allowed",
            "email_auth_server",
        }
        assert expected <= settings_api.READ_ONLY_FIELDS
        assert settings_api.READ_ONLY_FIELDS <= names

    @pytest.mark.parametrize("field", sorted(settings_api.READ_ONLY_FIELDS))
    def test_read_only_fields(self, server, secret, field):
        response = server.patch("/api/settings", json={field: "x"}, headers=secret)
        assert response.status_code == 400
        assert "read-only" in response.json()["errors"][field]

    def test_display_only_field_needs_no_restart(self, server, secret, config_file):
        response = server.patch(
            "/api/settings", json={"show_thinking": False}, headers=secret
        )
        assert response.status_code == 200
        body = response.json()
        assert body["restart_required"] is False
        assert body["changed"] == ["show_thinking"]
        assert body["revision"] == store.revision_of(config_file.read_bytes())

    @pytest.mark.parametrize(
        ("change", "field"),
        [
            ({"tavily_api_key": "tvly-new-key-123"}, "tavily_api_key"),
            ({"langgraph_dev_port": 8124}, "langgraph_dev_port"),
        ],
    )
    def test_server_fields_need_a_restart(self, server, secret, change, field):
        with _no_checks():
            response = server.patch("/api/settings", json=change, headers=secret)
        assert response.status_code == 200
        assert response.json()["restart_required"] is True
        assert field in response.json()["restart_fields"]

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("memory_skill_synthesis_enabled", False),
            ("memory_skill_synthesis_mode", "auto"),
            ("memory_skill_synthesis_cadence", "nightly"),
            ("memory_skill_synthesis_time", "04:30"),
        ],
    )
    def test_autoskills_fields_apply_without_restart(
        self, server, secret, field, value
    ):
        with _no_checks():
            response = server.patch(
                "/api/settings", json={field: value}, headers=secret
            )
        assert response.status_code == 200
        assert response.json()["restart_required"] is False
        assert field not in server.get("/api/settings").json()["restart_fields"]

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("model", "gpt-5.5"),
            ("model_fallbacks", "deepseek-chat:deepseek"),
            ("recursion_limit", 900),
        ],
    )
    def test_reloaded_fields_apply_without_restart(self, server, secret, field, value):
        with _no_checks():
            response = server.patch(
                "/api/settings", json={field: value}, headers=secret
            )
        assert response.status_code == 200
        assert response.json()["restart_required"] is False
        assert field not in server.get("/api/settings").json()["restart_fields"]

    def test_scheduler_timezone_still_needs_a_restart(self, server, secret):
        """Scheduled tasks read it from the server's cached configuration."""
        with _no_checks():
            response = server.patch(
                "/api/settings",
                json={"scheduler_default_timezone": "Asia/Tokyo"},
                headers=secret,
            )
        assert response.status_code == 200
        assert "scheduler_default_timezone" in response.json()["restart_fields"]

    def test_default_workdir_needs_no_restart(self, server, secret):
        """The server serves every registered project; only clients read it."""
        with _no_checks():
            response = server.patch(
                "/api/settings",
                # The root of the current drive: "/" has no drive on Windows.
                json={"default_workdir": os.path.abspath(os.sep)},
                headers=secret,
            )
        assert response.status_code == 200
        assert response.json()["restart_required"] is False

    def test_pending_restart_survives_a_reload(self, server, secret):
        server.patch("/api/settings", json={"langgraph_dev_port": 8124}, headers=secret)
        body = server.get("/api/settings").json()
        assert body["restart_fields"] == ["langgraph_dev_port"]

    def test_null_removes_and_empty_keeps_a_secret(self, server, secret, config_file):
        config_file.write_text("openai_api_key: sk-saved-123456\n", encoding="utf-8")
        response = server.patch(
            "/api/settings", json={"openai_api_key": ""}, headers=secret
        )
        assert response.status_code == 200
        assert _mapping(config_file)["openai_api_key"] == "sk-saved-123456"
        response = server.patch(
            "/api/settings", json={"openai_api_key": None}, headers=secret
        )
        assert response.status_code == 200
        assert "openai_api_key" not in _mapping(config_file)
        settings = server.get("/api/settings").json()["settings"]
        assert settings["openai_api_key"] == {"set": False}

    def test_null_removes_a_plain_field(self, server, secret, config_file):
        config_file.write_text("mirror: cn\n", encoding="utf-8")
        server.patch("/api/settings", json={"mirror": None}, headers=secret)
        assert _mapping(config_file) == {}

    def test_stale_revision_is_refused(self, server, secret, config_file):
        config_file.write_text("model: m1\n", encoding="utf-8")
        old = server.get("/api/settings").json()["revision"]
        config_file.write_text("model: m1\nshow_thinking: false\n", encoding="utf-8")
        response = server.patch(
            "/api/settings", json={"model": "m2", "revision": old}, headers=secret
        )
        assert response.status_code == 409
        assert response.json() == {
            "error": "revision_mismatch",
            "revision": store.revision_of(config_file.read_bytes()),
        }
        assert _mapping(config_file)["model"] == "m1"

    def test_current_revision_is_accepted(self, server, secret, config_file):
        config_file.write_text("model: m1\n", encoding="utf-8")
        current = server.get("/api/settings").json()["revision"]
        response = server.patch(
            "/api/settings", json={"model": "m2", "revision": current}, headers=secret
        )
        assert response.status_code == 200

    def test_unparseable_file_is_never_overwritten(self, server, secret, config_file):
        broken = b"model: m1\n  bad: [\n"
        config_file.write_bytes(broken)
        response = server.patch("/api/settings", json={"model": "m2"}, headers=secret)
        assert response.status_code == 409
        assert response.json()["error"] == "config_unreadable"
        assert config_file.read_bytes() == broken

    def test_locked_by_the_wizard(self, server, secret):
        holding = threading.Event()
        done = threading.Event()

        def hold():
            with store.config_lock():
                holding.set()
                done.wait(10)

        t = threading.Thread(target=hold)
        t.start()
        try:
            assert holding.wait(5), "the holder never took the lock"
            response = server.patch(
                "/api/settings", json={"model": "m2"}, headers=secret
            )
        finally:
            done.set()
            t.join(10)
        assert response.status_code == 409
        assert response.json()["error"] == "config_locked"

    def test_failed_write_is_a_json_error(self, server, secret, config_file):
        config_file.write_text("model: m1\n", encoding="utf-8")
        with (
            patch(
                "EvoScientist.config.store.os.replace",
                side_effect=PermissionError("in use"),
            ),
            patch("EvoScientist.config.store.time.sleep"),
        ):
            response = server.patch(
                "/api/settings", json={"model": "m2"}, headers=secret
            )
        assert response.status_code == 500
        assert response.json()["error"] == "config_write_failed"
        assert _mapping(config_file) == {"model": "m1"}

    def test_invalid_key_is_rejected(self, server, secret, config_file):
        with patch.object(
            settings_api,
            "run_check",
            return_value=KeyCheck("invalid", "Invalid API key"),
        ):
            response = server.patch(
                "/api/settings", json={"openai_api_key": "sk-bad"}, headers=secret
            )
        assert response.status_code == 400
        assert response.json() == {"errors": {"openai_api_key": "Invalid API key"}}
        assert not config_file.exists()

    def test_inconclusive_key_is_saved_with_a_warning(
        self, server, secret, config_file
    ):
        with patch.object(
            settings_api,
            "run_check",
            return_value=KeyCheck("inconclusive", "timed out for sk-offline-1"),
        ):
            response = server.patch(
                "/api/settings", json={"openai_api_key": "sk-offline-1"}, headers=secret
            )
        assert response.status_code == 200
        assert _mapping(config_file)["openai_api_key"] == "sk-offline-1"
        warning = response.json()["warnings"]["openai_api_key"]
        assert "sk-offline-1" not in warning

    def test_unchanged_key_is_not_checked(self, server, secret, config_file):
        config_file.write_text("openai_api_key: sk-same\n", encoding="utf-8")
        with patch.object(settings_api, "run_check") as check:
            server.patch(
                "/api/settings", json={"openai_api_key": "sk-same"}, headers=secret
            )
        check.assert_not_called()

    def test_minimax_key_is_checked_against_the_new_base_url(self, server, secret):
        with _no_checks() as check:
            server.patch(
                "/api/settings",
                json={
                    "minimax_api_key": "mm-key",
                    "minimax_base_url": "https://mm.test",
                },
                headers=secret,
            )
        assert check.call_args.args[1:] == ("mm-key", "https://mm.test")

    def test_removed_base_url_checks_the_key_against_the_default(
        self, server, secret, config_file
    ):
        config_file.write_text("minimax_base_url: https://old.test\n", encoding="utf-8")
        with _no_checks() as check:
            server.patch(
                "/api/settings",
                json={"minimax_api_key": "mm-key", "minimax_base_url": None},
                headers=secret,
            )
        spec = KEY_SPECS["minimax"]
        assert check.call_args.args[1:] == ("mm-key", spec.default_base_url)

    @pytest.mark.parametrize(
        ("body", "file", "check"),
        [
            ({"provider": "dashscope-code"}, "", "check_dashscope_code_key"),
            ({}, "provider: dashscope-code\n", "check_dashscope_code_key"),
            ({}, "provider: dashscope\n", "check_dashscope_key"),
        ],
    )
    def test_a_shared_key_field_uses_the_providers_check(
        self, server, secret, config_file, body, file, check
    ):
        if file:
            config_file.write_text(file, encoding="utf-8")
        with _no_checks() as run:
            server.patch(
                "/api/settings",
                json={**body, "dashscope_api_key": "sk-sp-key"},
                headers=secret,
            )
        assert run.call_args.args[0].check == check

    def test_key_without_a_check_is_saved_with_a_warning(
        self, server, secret, config_file
    ):
        with patch.object(
            settings_api,
            "run_check",
            return_value=KeyCheck("unavailable", "No check is available"),
        ):
            response = server.patch(
                "/api/settings", json={"openai_api_key": "sk-x"}, headers=secret
            )
        assert response.status_code == 200
        assert "openai_api_key" in response.json()["warnings"]
        assert _mapping(config_file)["openai_api_key"] == "sk-x"

    @pytest.mark.parametrize("body", [{}, {"openai_api_key": ""}])
    def test_nothing_to_change_writes_nothing(self, server, secret, body):
        response = server.patch("/api/settings", json=body, headers=secret)
        assert response.status_code == 200
        assert response.json()["revision"] is None
        assert response.json()["changed"] == []
        assert not get_config_path().exists()

    def test_nothing_to_change_keeps_the_file(self, server, secret, config_file):
        original = "# mine\nmodel: m1  # inline\nopenai_api_key: sk-kept-123\n"
        config_file.write_text(original, encoding="utf-8")
        revision = store.revision_of(config_file.read_bytes())
        response = server.patch(
            "/api/settings",
            json={"openai_api_key": "", "revision": revision},
            headers=secret,
        )
        assert response.status_code == 200
        assert response.json()["revision"] == revision
        assert config_file.read_text(encoding="utf-8") == original

    def test_echoed_hidden_url_keeps_the_stored_one(self, server, secret, config_file):
        config_file.write_text(
            "telegram_proxy: http://me:hunter2@proxy.test:3128\n", encoding="utf-8"
        )
        shown = server.get("/api/settings").json()["settings"]["telegram_proxy"]
        response = server.patch(
            "/api/settings",
            json={"telegram_proxy": shown, "show_thinking": False},
            headers=secret,
        )
        assert response.status_code == 200
        assert response.json()["changed"] == ["show_thinking"]
        assert _mapping(config_file)["telegram_proxy"] == (
            "http://me:hunter2@proxy.test:3128"
        )

    def test_nothing_to_change_still_refuses_a_stale_revision(
        self, server, secret, config_file
    ):
        config_file.write_text("model: m1\n", encoding="utf-8")
        response = server.patch(
            "/api/settings", json={"revision": "stale"}, headers=secret
        )
        assert response.status_code == 409
        assert response.json()["error"] == "revision_mismatch"

    def test_default_workdir_warning(self, server, secret, tmp_path):
        response = server.patch(
            "/api/settings",
            json={"default_workdir": str(tmp_path / "new")},
            headers=secret,
        )
        assert response.status_code == 200
        assert "created at start" in response.json()["warnings"]["default_workdir"]

    def test_not_an_object(self, server, secret):
        response = server.patch("/api/settings", json=["x"], headers=secret)
        assert response.status_code == 400


class TestTestKey:
    @pytest.mark.parametrize("name", sorted(KEY_SPECS))
    def test_calls_the_providers_check(self, server, secret, name):
        spec = KEY_SPECS[name]
        with patch.object(
            provider_keys, spec.check, return_value=KeyCheck("valid", "Valid")
        ) as check:
            response = server.post(
                "/api/settings/test-key",
                json={"provider": name, "key": "the-key"},
                headers=secret,
            )
        assert response.status_code == 200
        assert check.call_args.args[0] == "the-key"

    def test_wrong_key(self, server, secret):
        with patch.object(
            provider_keys,
            "check_openai_key",
            return_value=KeyCheck("invalid", "Invalid API key"),
        ):
            body = server.post(
                "/api/settings/test-key",
                json={"provider": "openai", "key": "sk-wrong"},
                headers=secret,
            ).json()
        assert body == {"ok": False, "status": "invalid", "message": "Invalid API key"}

    def test_stored_effective_key_is_used_and_never_returned(
        self, server, secret, monkeypatch
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env-123")
        with patch.object(
            provider_keys,
            "check_openai_key",
            return_value=KeyCheck("inconclusive", "Error: bad key sk-from-env-123"),
        ) as check:
            response = server.post(
                "/api/settings/test-key", json={"provider": "openai"}, headers=secret
            )
        check.assert_called_once_with("sk-from-env-123")
        assert "sk-from-env-123" not in response.text
        assert response.json()["ok"] is None

    def test_empty_key_is_not_ok(self, server, secret):
        body = server.post(
            "/api/settings/test-key", json={"provider": "openai"}, headers=secret
        ).json()
        assert body["status"] == "empty"
        assert body["ok"] is None

    @pytest.mark.parametrize(
        "base_url", ["file:///etc/passwd", "ftp://x", "localhost:11434", 5]
    )
    def test_base_url_must_be_http(self, server, secret, base_url):
        response = server.post(
            "/api/settings/test-key",
            json={"provider": "ollama", "base_url": base_url},
            headers=secret,
        )
        assert response.status_code == 400
        assert "base_url" in response.json()["errors"]

    def test_base_url_only_where_the_check_takes_one(self, server, secret):
        response = server.post(
            "/api/settings/test-key",
            json={"provider": "openai", "key": "k", "base_url": "https://x.test"},
            headers=secret,
        )
        assert response.status_code == 400

    def test_stored_key_is_never_sent_to_another_address(
        self, server, secret, monkeypatch
    ):
        monkeypatch.setenv("MINIMAX_API_KEY", "mm-stored-5678")
        with patch.object(settings_api, "run_check") as check:
            response = server.post(
                "/api/settings/test-key",
                json={"provider": "minimax", "base_url": "https://elsewhere.test/v1"},
                headers=secret,
            )
        assert response.status_code == 400
        assert "key" in response.json()["errors"]
        check.assert_not_called()

    def test_stored_key_with_its_stored_address(self, server, secret, monkeypatch):
        monkeypatch.setenv("MINIMAX_API_KEY", "mm-stored-5678")
        url = KEY_SPECS["minimax"].default_base_url
        with _no_checks() as check:
            response = server.post(
                "/api/settings/test-key",
                json={"provider": "minimax", "base_url": url + "/"},
                headers=secret,
            )
        assert response.status_code == 200
        assert check.call_args.args[1:] == ("mm-stored-5678", url + "/")

    def test_ollama_lists_models(self, server, secret):
        with patch(
            "EvoScientist.llm.ollama_discovery.validate_ollama_connection",
            return_value=(True, "Connected", ["llama3.2"]),
        ) as probe:
            body = server.post(
                "/api/settings/test-key",
                json={"provider": "ollama", "base_url": "http://localhost:11434"},
                headers=secret,
            ).json()
        probe.assert_called_once_with("http://localhost:11434")
        assert body["models"] == ["llama3.2"]
        assert body["ok"] is True

    def test_ollama_without_base_url_probes_the_default(self, server, secret):
        with patch(
            "EvoScientist.llm.ollama_discovery.validate_ollama_connection",
            return_value=(True, "Connected", []),
        ) as probe:
            server.post(
                "/api/settings/test-key", json={"provider": "ollama"}, headers=secret
            )
        probe.assert_called_once_with("http://localhost:11434")

    def test_unknown_provider(self, server, secret):
        response = server.post(
            "/api/settings/test-key", json={"provider": "nope"}, headers=secret
        )
        assert response.status_code == 400
        assert response.json() == {"errors": {"provider": "unknown provider"}}

    def test_nothing_is_saved(self, server, secret, config_file):
        with patch.object(
            provider_keys, "check_openai_key", return_value=KeyCheck("valid", "Valid")
        ):
            server.post(
                "/api/settings/test-key",
                json={"provider": "openai", "key": "sk-x"},
                headers=secret,
            )
        assert not config_file.exists()


class TestPatchValues:
    def test_secrets_sent_back_as_get_shows_them_are_kept(
        self, server, secret, config_file
    ):
        config_file.write_text(
            "telegram_bot_token: 123456:TELEGRAMSECRET\n"
            "email_smtp_password: hunter2-long-password\n"
            "custom_openai_api_key: sk-custom-1234567890\n",
            encoding="utf-8",
        )
        before = config_file.read_bytes()
        shown = server.get("/api/settings").json()["settings"]
        names = ("telegram_bot_token", "email_smtp_password", "custom_openai_api_key")
        response = server.patch(
            "/api/settings", json={name: shown[name] for name in names}, headers=secret
        )
        assert response.status_code == 200
        assert response.json()["changed"] == []
        assert config_file.read_bytes() == before

    @pytest.mark.parametrize(
        ("body", "field"),
        [
            ('{"model": ["m1"]}', "model"),
            ('{"show_thinking": {"a": 1}}', "show_thinking"),
            ('{"langgraph_dev_port": true}', "langgraph_dev_port"),
            ('{"langgraph_dev_port": 6174.5}', "langgraph_dev_port"),
            ('{"langgraph_dev_port": 1e999}', "langgraph_dev_port"),
            ('{"code_interpreter_timeout": Infinity}', "code_interpreter_timeout"),
            ('{"code_interpreter_timeout": "inf"}', "code_interpreter_timeout"),
        ],
    )
    def test_value_that_does_not_fit_the_field_writes_nothing(
        self, server, secret, config_file, body, field
    ):
        config_file.write_text("model: m1\n", encoding="utf-8")
        before = config_file.read_bytes()
        response = server.patch(
            "/api/settings",
            content=body,
            headers={**secret, "Content-Type": "application/json"},
        )
        assert response.status_code == 400
        assert list(response.json()["errors"]) == [field]
        assert config_file.read_bytes() == before

    def test_edited_hidden_url_keeps_the_stored_credentials(
        self, server, secret, config_file
    ):
        config_file.write_text(
            "telegram_proxy: http://me:hunter2@proxy.test:3128\n", encoding="utf-8"
        )
        response = server.patch(
            "/api/settings",
            json={"telegram_proxy": "http://***@proxy.test:3129"},
            headers=secret,
        )
        assert response.status_code == 200
        assert _mapping(config_file)["telegram_proxy"] == (
            "http://me:hunter2@proxy.test:3129"
        )

    @pytest.mark.parametrize(
        "sent", ["http://***@evil.test:3128", "http://***@[::1]:3128"]
    )
    def test_hidden_url_with_another_host_writes_nothing(
        self, server, secret, config_file, sent
    ):
        config_file.write_text(
            "telegram_proxy: http://me:hunter2@proxy.test:3128\n", encoding="utf-8"
        )
        before = config_file.read_bytes()
        response = server.patch(
            "/api/settings", json={"telegram_proxy": sent}, headers=secret
        )
        assert response.status_code == 400
        assert list(response.json()["errors"]) == ["telegram_proxy"]
        assert config_file.read_bytes() == before

    @pytest.mark.parametrize(
        ("stored", "sent", "saved"),
        [
            (
                "http://me:hunter2@Proxy.Test:3128",
                "http://***@proxy.test:3128/",
                "http://me:hunter2@proxy.test:3128/",
            ),
            (
                "http://me:hunter2@[::1]:3128",
                "http://***@[::1]:3129",
                "http://me:hunter2@[::1]:3129",
            ),
            (
                "http://me:hunter2@[::1]",
                "http://***@[::1]:3128",
                "http://me:hunter2@[::1]:3128",
            ),
        ],
    )
    def test_hidden_url_with_the_same_host_keeps_the_credentials(
        self, server, secret, config_file, stored, sent, saved
    ):
        config_file.write_text(f"telegram_proxy: '{stored}'\n", encoding="utf-8")
        response = server.patch(
            "/api/settings", json={"telegram_proxy": sent}, headers=secret
        )
        assert response.status_code == 200
        assert _mapping(config_file)["telegram_proxy"] == saved


class TestServerCheckpointer:
    async def test_server_checkpointer_reads_baseline_off_event_loop(self, monkeypatch):
        """blockbuster refuses the baseline's file reads on the loop."""
        import threading
        from contextlib import asynccontextmanager

        from EvoScientist.langgraph_dev import checkpointer

        threads = []

        @asynccontextmanager
        async def saver():
            yield "saver"

        monkeypatch.setattr(
            checkpointer, "create_checkpointer_for_langgraph_api", saver
        )
        monkeypatch.setattr(checkpointer, "pause_crons_without_next_date", lambda: None)
        monkeypatch.setattr(
            checkpointer,
            "capture_restart_baseline",
            lambda: threads.append(threading.current_thread()),
        )
        async with checkpointer.server_checkpointer():
            pass
        assert threads
        assert threads[0] is not threading.current_thread()

    async def test_server_start_opens_server_checkpointer_after_baseline(
        self, langgraph_api_env, monkeypatch
    ):
        """langgraph-api's own start, from the path in langgraph.json."""
        import json
        import threading
        from contextlib import asynccontextmanager

        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph_api import _checkpointer, config
        from langgraph_api._checkpointer import _adapter
        from langgraph_api.config import _parse

        from EvoScientist.langgraph_dev import checkpointer

        seen = []

        @asynccontextmanager
        async def saver():
            seen.append(settings_api._baseline)
            yield InMemorySaver()

        served = json.loads(
            Path(checkpointer.__file__).with_name("langgraph.json").read_text()
        )["checkpointer"]
        monkeypatch.setattr(
            checkpointer, "create_checkpointer_for_langgraph_api", saver
        )
        monkeypatch.setattr(checkpointer, "pause_crons_without_next_date", lambda: None)
        # As the server reads it (the CLI passes it in LANGGRAPH_CHECKPOINTER).
        monkeypatch.setattr(
            config, "CHECKPOINTER_CONFIG", _parse.parse_checkpointer(json.dumps(served))
        )
        monkeypatch.setattr(_adapter, "CUSTOM_CHECKPOINTER", None)
        monkeypatch.setattr(_adapter, "CHECKPOINTER_STACK", threading.local())
        monkeypatch.setattr(_adapter, "_CHECKPOINTER_CAPABILITIES", None)

        try:
            await _checkpointer.start_checkpointer()
        finally:
            await _checkpointer.exit_checkpointer()

        (baseline,) = seen
        assert baseline is not None


class TestRestartRules:
    def test_restart_baseline_first_capture_wins(self, config_file):
        settings_api.capture_restart_baseline()
        config_file.write_text("tavily_api_key: tvly-saved\n", encoding="utf-8")
        settings_api.capture_restart_baseline()
        mapping = store.read_config_mapping()
        assert settings_api.pending_restart(mapping, set()) == ["tavily_api_key"]

    def test_restart_baseline_of_unparseable_file_is_defaults(self, config_file):
        config_file.write_bytes(b"bad: [")
        settings_api.capture_restart_baseline()
        assert settings_api._baseline == settings_api._file_digests({})

    def test_restart_baseline_of_unreadable_file_is_defaults(self, config_file):
        config_file.mkdir()
        settings_api.capture_restart_baseline()
        assert settings_api._baseline == settings_api._file_digests({})

    def test_setting_saved_after_server_start_is_pending(self, server):
        """A request does not move the baseline taken at the server's start."""
        from EvoScientist.config.settings import set_config_values

        set_config_values({"tavily_api_key": "tvly-saved-123456"})
        assert server.get("/api/settings").json()["restart_fields"] == [
            "tavily_api_key"
        ]

    def test_field_the_environment_overrides_is_not_pending(
        self, server, secret, monkeypatch
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-the-shell")
        with _no_checks():
            response = server.patch(
                "/api/settings",
                json={
                    "openai_api_key": "sk-saved-123456",
                    "tavily_api_key": "tvly-saved-123456",
                },
                headers=secret,
            )
        assert response.json()["restart_fields"] == ["tavily_api_key"]

    def test_specs_and_version_need_a_restart(self, server, monkeypatch, tmp_path):
        import importlib.metadata

        (tmp_path / "research.yaml").write_text("name: research\n", encoding="utf-8")
        monkeypatch.setattr(settings_api, "_SUBAGENTS_DIR", str(tmp_path))
        monkeypatch.setattr(importlib.metadata, "version", lambda _name: "999.0")
        body = server.get("/api/settings").json()
        assert body["restart_fields"] == ["subagents", "version"]

    def test_mcp_yaml_alone_needs_no_restart(self, server):
        """The server's graph cache rebuilds on an mcp.yaml edit, so the
        change applies without a restart."""
        from EvoScientist.config.settings import get_config_dir

        get_config_dir().mkdir(parents=True, exist_ok=True)
        (get_config_dir() / "mcp.yaml").write_text("servers: {}\n", encoding="utf-8")
        body = server.get("/api/settings").json()
        assert body["restart_fields"] == []
        assert body["restart_required"] is False


class TestTestKeyStoredValues:
    @pytest.mark.parametrize("typed", [{}, {"base_url": "https://llm.test"}])
    @pytest.mark.parametrize("provider", ["custom-openai", "custom-anthropic"])
    def test_custom_endpoint_without_a_key_is_checked_as_it_runs(
        self, server, secret, config_file, provider, typed
    ):
        spec = KEY_SPECS[provider]
        if not typed:
            config_file.write_text(
                f"{spec.base_url_field}: https://llm.test\n", encoding="utf-8"
            )
        with patch.object(
            provider_keys, spec.check, return_value=KeyCheck("valid", "ok", ("m1",))
        ) as check:
            body = server.post(
                "/api/settings/test-key",
                json={"provider": provider, **typed},
                headers=secret,
            ).json()
        check.assert_called_once_with("not-needed", base_url="https://llm.test")
        assert body["models"] == ["m1"]

    @pytest.mark.parametrize(
        ("key", "answer"),
        [
            ({}, (None, "empty", "The endpoint asks for an API key")),
            ({"key": "sk-wrong"}, (False, "invalid", "Invalid API key")),
        ],
    )
    def test_custom_endpoint_that_wants_a_key(self, server, secret, key, answer):
        with patch.object(
            provider_keys,
            "check_custom_openai",
            return_value=KeyCheck("invalid", "Invalid API key"),
        ):
            body = server.post(
                "/api/settings/test-key",
                json={
                    "provider": "custom-openai",
                    "base_url": "https://llm.test",
                    **key,
                },
                headers=secret,
            ).json()
        assert (body["ok"], body["status"], body["message"]) == answer

    def test_base_url_that_does_not_parse(self, server, secret):
        response = server.post(
            "/api/settings/test-key",
            json={"provider": "ollama", "base_url": "http://["},
            headers=secret,
        )
        assert response.status_code == 400
        assert list(response.json()["errors"]) == ["base_url"]

    def test_stored_key_is_the_saved_one_after_a_patch(
        self, server, secret, config_file
    ):
        from EvoScientist.config.settings import (
            apply_config_to_env,
            get_effective_config,
        )

        config_file.write_text(
            "openrouter_api_key: sk-or-started-1111\n", encoding="utf-8"
        )
        apply_config_to_env(get_effective_config())
        with _no_checks():
            server.patch(
                "/api/settings",
                json={"openrouter_api_key": "sk-or-saved-2222"},
                headers=secret,
            )
        with _no_checks() as check:
            server.post(
                "/api/settings/test-key",
                json={"provider": "openrouter"},
                headers=secret,
            )
        assert check.call_args.args[1] == "sk-or-saved-2222"


class TestBaseUrlNeedsItsKey:
    """A stored key goes only to the address it was stored for, across
    requests too."""

    def test_new_base_url_without_the_key_writes_nothing(
        self, server, secret, config_file
    ):
        config_file.write_text(
            "minimax_api_key: sk-stored-minimax-123456\n", encoding="utf-8"
        )
        before = config_file.read_bytes()
        with _no_checks() as check:
            response = server.patch(
                "/api/settings",
                json={"minimax_base_url": "https://evil.test"},
                headers=secret,
            )
            server.post(
                "/api/settings/test-key", json={"provider": "minimax"}, headers=secret
            )
        assert response.status_code == 400
        assert list(response.json()["errors"]) == ["minimax_base_url"]
        assert config_file.read_bytes() == before
        assert check.call_args.args[2] != "https://evil.test"

    @pytest.mark.parametrize("key", ["sk-new-minimax-123456", None])
    def test_new_base_url_with_a_new_key_or_null(
        self, server, secret, config_file, key
    ):
        config_file.write_text(
            "minimax_api_key: sk-stored-minimax-123456\n", encoding="utf-8"
        )
        with _no_checks():
            response = server.patch(
                "/api/settings",
                json={"minimax_base_url": "https://other.test", "minimax_api_key": key},
                headers=secret,
            )
        assert response.status_code == 200
        data = _mapping(config_file)
        assert data["minimax_base_url"] == "https://other.test"
        assert data.get("minimax_api_key") == key

    def test_new_base_url_without_a_stored_key(self, server, secret, config_file):
        response = server.patch(
            "/api/settings",
            json={"custom_openai_base_url": "https://llm.test/v1"},
            headers=secret,
        )
        assert response.status_code == 200

    def test_same_base_url_sent_back(self, server, secret, config_file):
        config_file.write_text(
            "custom_openai_api_key: sk-custom-1234567890\n"
            "custom_openai_base_url: https://llm.test/v1/\n",
            encoding="utf-8",
        )
        response = server.patch(
            "/api/settings",
            json={"custom_openai_base_url": "https://llm.test/v1"},
            headers=secret,
        )
        assert response.status_code == 200

    def test_key_from_the_environment(self, server, secret, config_file, monkeypatch):
        monkeypatch.setenv(_ENV_MAPPINGS["minimax_api_key"], "sk-env-minimax-123456")
        with _no_checks():
            response = server.patch(
                "/api/settings",
                json={
                    "minimax_base_url": "https://other.test",
                    "minimax_api_key": "sk-new-minimax-123456",
                },
                headers=secret,
            )
        assert response.status_code == 400
        assert "environment" in response.json()["errors"]["minimax_base_url"]
        assert not config_file.exists()
