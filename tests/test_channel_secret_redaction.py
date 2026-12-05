"""Channels register the secrets they know, so the log formatter can redact them.

Each test builds channels the way ``EvoSci serve`` does: from the settings
object, through the channel's registered factory.
"""

import dataclasses
import os
import re
from unittest.mock import AsyncMock, MagicMock

import pytest

from EvoScientist.channels.channel_manager import available_channels, create_channel
from EvoScientist.channels.logging_caps import redact_secrets
from EvoScientist.config.settings import EvoScientistConfig

CHANNELS = set(available_channels())
_SECRET_SUFFIX = re.compile(r"_(token|secret|password|key)$")
_WECHAT_BACKENDS = {
    "wechat_wecom_": "wecom",
    "wechat_mp_": "wechatmp",
    "wechat_personal_": "personal",
}


def _channel_settings(suffix: re.Pattern[str]) -> list[str]:
    return sorted(
        f.name
        for f in dataclasses.fields(EvoScientistConfig)
        if f.name.split("_", 1)[0] in CHANNELS and suffix.search(f.name)
    )


SECRET_SETTINGS = _channel_settings(_SECRET_SUFFIX)
PROXY_SETTINGS = _channel_settings(re.compile(r"_proxy$"))


def _build(setting: str, value: str):
    """Build the channel that *setting* configures, with *setting* = *value*."""
    kwargs = {setting: value}
    for prefix, backend in _WECHAT_BACKENDS.items():
        if setting.startswith(prefix):
            kwargs["wechat_backend"] = backend
    if setting.startswith("wechat_personal_"):
        kwargs["wechat_personal_account_id"] = "fake-account"
    return create_channel(setting.split("_", 1)[0], EvoScientistConfig(**kwargs))


@pytest.fixture(autouse=True)
def _no_env_proxies(monkeypatch):
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)


def test_settings_scan_finds_every_secret_the_issue_lists():
    """Guards the scan below against silently matching nothing."""
    assert {
        "telegram_bot_token",
        "discord_bot_token",
        "slack_bot_token",
        "slack_app_token",
        "feishu_app_secret",
        "feishu_verification_token",
        "feishu_encrypt_key",
        "qq_app_secret",
        "dingtalk_client_secret",
        "wechat_wecom_secret",
        "wechat_wecom_token",
        "wechat_wecom_encoding_aes_key",
        "wechat_mp_app_secret",
        "wechat_mp_token",
        "wechat_mp_encoding_aes_key",
        "wechat_personal_token",
        "email_imap_password",
        "email_smtp_password",
    } <= set(SECRET_SETTINGS)


@pytest.mark.parametrize("setting", SECRET_SETTINGS)
def test_configured_channel_secret_is_redacted(setting):
    """Every channel setting named like a credential is registered on build.

    A new ``<channel>_..._token``/``_secret``/``_password``/``_key`` setting
    fails here until its config field is declared with ``secret_field()``.
    """
    fake = f"fake-{setting}-value"
    channel = _build(setting, fake)

    assert redact_secrets(f"rejected {fake}.") == "rejected ***."
    assert fake not in repr(channel.config)


@pytest.mark.parametrize("setting", PROXY_SETTINGS)
def test_configured_channel_proxy_password_is_redacted(setting):
    fake = "fake-proxy-password"
    _build(setting, f"http://user:{fake}@proxy.invalid:3128")

    assert redact_secrets(f"407 for {fake}") == "407 for ***"


def test_environment_proxy_password_is_redacted(monkeypatch):
    monkeypatch.setenv("https_proxy", "http://user:fake-env-proxy-pass@proxy.invalid:1")
    _build("telegram_bot_token", "")

    assert redact_secrets("fake-env-proxy-pass") == "***"


def test_short_configured_secret_is_not_redacted():
    _build("wechat_wecom_token", "fake-short")

    assert redact_secrets("a fake-short b") == "a fake-short b"


# ── Secrets fetched at runtime ───────────────────────────────────────


async def test_token_mixin_registers_current_and_previous_token():
    channel = _build("dingtalk_client_secret", "fake-dingtalk-client-secret")
    tokens = iter([f"fake-access-token-{i}" for i in range(3)])
    channel._fetch_token = AsyncMock(side_effect=lambda: (next(tokens), 7200))

    for _ in range(3):
        await channel._refresh_token()

    assert redact_secrets("fake-access-token-1 fake-access-token-2") == "*** ***"
    # Retired, so refreshes cannot grow the registry.
    assert redact_secrets("fake-access-token-0") == "fake-access-token-0"


@pytest.mark.parametrize(
    "backend_setting", ["wechat_wecom_secret", "wechat_mp_app_secret"]
)
async def test_wechat_refresh_registers_access_token(backend_setting):
    channel = _build(backend_setting, "fake-wechat-app-secret")
    responses = []
    for i in range(3):
        response = MagicMock()
        response.json.return_value = {
            "errcode": 0,
            "access_token": f"fake-wechat-access-token-{i}",
            "expires_in": 7200,
        }
        responses.append(response)
    channel._http_client = MagicMock(get=AsyncMock(side_effect=responses))

    for _ in range(3):
        await channel._refresh_token()

    assert redact_secrets("token=fake-wechat-access-token-2") == "token=***"
    assert redact_secrets("token=fake-wechat-access-token-1") == "token=***"
    assert redact_secrets("fake-wechat-access-token-0") == "fake-wechat-access-token-0"


async def test_dingtalk_registers_connection_ticket():
    channel = _build("dingtalk_client_secret", "fake-dingtalk-client-secret")
    response = MagicMock()
    response.json.return_value = {
        "endpoint": "wss://gateway.invalid/connect",
        "ticket": "fake-ticket/with+chars",
    }
    channel._http_client = MagicMock(post=AsyncMock(return_value=response))

    url = await channel._get_ws_url()

    assert url == "wss://gateway.invalid/connect?ticket=fake-ticket%2Fwith%2Bchars"
    assert redact_secrets("ticket fake-ticket/with+chars") == "ticket ***"
    assert redact_secrets("/connect/fake-ticket%2Fwith%2Bchars") == "/connect/***"


async def test_dingtalk_ticket_in_failed_gateway_response_is_redacted():
    from EvoScientist.channels.base import ChannelError

    channel = _build("dingtalk_client_secret", "fake-dingtalk-client-secret")
    response = MagicMock()
    response.json.return_value = {"ticket": "fake-orphan-ticket-0001"}
    channel._http_client = MagicMock(post=AsyncMock(return_value=response))

    with pytest.raises(ChannelError) as raised:
        await channel._get_ws_url()

    assert "fake-orphan-ticket-0001" in str(raised.value)
    assert "fake-orphan-ticket-0001" not in redact_secrets(str(raised.value))


async def test_dingtalk_reconnects_do_not_grow_the_registry():
    """Every reconnect fetches a new ticket; only the last two are kept."""
    from EvoScientist.channels import logging_caps

    channel = _build("dingtalk_client_secret", "fake-dingtalk-client-secret")
    responses = []
    for i in range(50):
        response = MagicMock()
        response.json.return_value = {
            "endpoint": "wss://gateway.invalid/connect",
            "ticket": f"fake-reconnect-ticket-{i:03d}",
        }
        responses.append(response)
    channel._http_client = MagicMock(post=AsyncMock(side_effect=responses))

    await channel._get_ws_url()
    await channel._get_ws_url()
    size = len(logging_caps._registry._values)
    for _ in range(48):
        await channel._get_ws_url()

    assert len(logging_caps._registry._values) == size
    assert redact_secrets("fake-reconnect-ticket-049 fake-reconnect-ticket-048") == (
        "*** ***"
    )
    assert redact_secrets("fake-reconnect-ticket-047") == "fake-reconnect-ticket-047"


async def _refresh_with(channel, token: str) -> None:
    """Run the channel's own token refresh, with the network faked."""
    if channel.name == "wechat":
        response = MagicMock()
        response.json.return_value = {"errcode": 0, "access_token": token}
        channel._http_client = MagicMock(get=AsyncMock(return_value=response))
    else:
        channel._fetch_token = AsyncMock(return_value=(token, 7200))
    await channel._refresh_token()


@pytest.mark.parametrize(
    ("channel_type", "first_account", "second_account"),
    [
        (
            "dingtalk",
            {"dingtalk_client_id": "fake-a"},
            {"dingtalk_client_id": "fake-b"},
        ),
        ("feishu", {"feishu_app_id": "fake-a"}, {"feishu_app_id": "fake-b"}),
        (
            "wechat",
            {"wechat_backend": "wecom", "wechat_wecom_corp_id": "fake-a"},
            {"wechat_backend": "wecom", "wechat_wecom_corp_id": "fake-b"},
        ),
        (
            "wechat",
            {"wechat_backend": "wechatmp", "wechat_mp_app_id": "fake-a"},
            {"wechat_backend": "wechatmp", "wechat_mp_app_id": "fake-b"},
        ),
    ],
    ids=["dingtalk", "feishu", "wecom", "wechatmp"],
)
async def test_two_accounts_rotate_their_tokens_in_separate_slots(
    channel_type, first_account, second_account
):
    first = create_channel(channel_type, EvoScientistConfig(**first_account))
    second = create_channel(channel_type, EvoScientistConfig(**second_account))

    for i in range(2):
        await _refresh_with(first, f"fake-first-account-token-{i}")
    for i in range(3):
        await _refresh_with(second, f"fake-second-account-token-{i}")

    # The second account's refreshes do not retire the first account's tokens.
    assert redact_secrets("fake-first-account-token-0") == "***"
    assert redact_secrets("fake-second-account-token-0") == (
        "fake-second-account-token-0"
    )


def test_personal_wechat_registers_token_restored_from_saved_account(
    monkeypatch, tmp_path
):
    from EvoScientist.channels.wechat import personal

    monkeypatch.setattr(personal, "_account_dir", lambda: tmp_path)
    personal.save_account(
        "fake-account",
        token="fake-ilink-saved-token",
        base_url="https://ilink.invalid",
    )

    channel = _build("wechat_personal_token", "")

    assert channel._token == "fake-ilink-saved-token"
    assert redact_secrets("Bearer fake-ilink-saved-token") == "Bearer ***"
