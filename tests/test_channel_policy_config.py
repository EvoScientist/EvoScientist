"""Top-level ``require_mention`` / ``dm_policy`` reach every channel."""

import asyncio

import pytest

from EvoScientist.channels.base import RawIncoming
from EvoScientist.channels.bus.message_bus import MessageBus
from EvoScientist.channels.channel_manager import (
    ChannelManager,
    SharedWebhookServer,
    _ensure_channels_registered,
    available_channels,
    create_channel,
)
from EvoScientist.channels.middleware import (
    AllowListMiddleware,
    MentionGatingMiddleware,
)
from EvoScientist.config.settings import EvoScientistConfig

_ensure_channels_registered()


@pytest.mark.parametrize(
    ("name", "extra"),
    [(name, {}) for name in available_channels()]
    + [("wechat", {"wechat_backend": "wechatmp"})],
)
def test_channel_uses_configured_mention_and_dm_policy(name, extra):
    cfg = EvoScientistConfig(require_mention="off", dm_policy="open", **extra)
    ch = create_channel(name, cfg)

    assert ch.require_mention == "off"
    assert ch.dm_policy == "open"
    for mw in ch._inbound_middlewares:
        if isinstance(mw, MentionGatingMiddleware):
            assert mw.require_mention == "off"
        if isinstance(mw, AllowListMiddleware):
            assert mw.dm_policy == "open"


@pytest.mark.parametrize(
    ("name", "extra", "setting"),
    [(name, {"dm_policy": "pairing"}, "dm_policy") for name in available_channels()]
    + [
        ("wechat", {"wechat_backend": "wechatmp", "dm_policy": "pairing"}, "dm_policy"),
        (
            "wechat",
            {"wechat_backend": "personal", "wechat_personal_dm_policy": "pairing"},
            "wechat_personal_dm_policy",
        ),
        # Any spelling: read as allowlist with no allowed senders it would
        # admit everyone.
        ("telegram", {"dm_policy": " Pairing "}, "dm_policy"),
    ],
)
async def test_pairing_dm_policy_stops_the_channel(name, extra, setting):
    ch = create_channel(name, EvoScientistConfig(**extra))

    async def start():
        pytest.fail("a channel set to 'pairing' must not start")

    ch.start = start
    await ch.run()

    assert ch._running is False
    assert ch._startup_event.is_set()
    # The error names the setting to change and this channel's sender list.
    error = ch._startup_error
    assert error.startswith(f"{setting}:")
    senders = error.index(f"EvoSci config set {name}_allowed_senders <id1,id2>")
    assert senders < error.index(f"EvoSci config set {setting} allowlist")
    assert "no allowed senders admits everyone" in error


async def test_pairing_channel_publishes_no_shared_webhook_routes(
    monkeypatch, tmp_path
):
    published = []

    async def start(self, routes):
        published.extend(path for _, path, _ in routes)

    monkeypatch.setattr(SharedWebhookServer, "start", start)
    manager = ChannelManager(MessageBus(), media_dir=tmp_path, shared_webhook_port=9000)
    wechat = create_channel(
        "wechat", EvoScientistConfig(wechat_backend="wechatmp", dm_policy="pairing")
    )
    manager.register(wechat)
    manager.register(create_channel("feishu", EvoScientistConfig()))

    await manager._setup_shared_webhook()

    assert published == ["/webhook/event"]


def test_personal_wechat_keeps_its_own_dm_policy():
    cfg = EvoScientistConfig(
        wechat_backend="personal",
        dm_policy="allowlist",
        wechat_personal_dm_policy="open",
    )
    ch = create_channel("wechat", cfg)

    assert ch.dm_policy == "open"


@pytest.mark.parametrize("policy", ["open", "open ", "allowlist"])
async def test_personal_wechat_applies_its_allowed_senders(policy, caplog, monkeypatch):
    from EvoScientist.channels.wechat import personal

    messages = [
        {
            "from_user_id": sender,
            "item_list": [{"type": 1, "text_item": {"text": f"from {sender}"}}],
        }
        for sender in ("mallory@im.wechat", "alice@im.wechat")
    ]

    async def api_post(_session, *, endpoint, **_kwargs):
        if endpoint != personal.EP_GET_UPDATES:
            return {}
        if not messages:
            await asyncio.Event().wait()  # a long poll with nothing new
        return {"msgs": [messages.pop(0)]}

    monkeypatch.setattr(personal, "_api_post", api_post)
    cfg = EvoScientistConfig(
        wechat_backend="personal",
        wechat_personal_dm_policy=policy,
        wechat_allowed_senders="alice@im.wechat",
        wechat_personal_account_id="bot@im.bot",
        wechat_personal_token="token",
    )
    ch = create_channel("wechat", cfg)

    await ch.start()
    try:
        first = await asyncio.wait_for(anext(ch.receive()), 10)
    finally:
        await ch.stop()

    # The unlisted sender wrote first.
    assert first.sender_id == "alice@im.wechat"
    # The only place a user who listed a wrong ID can find the right one.
    assert "mallory@im.wechat" in caplog.text


async def test_require_mention_off_does_not_replay_group_messages():
    cfg = EvoScientistConfig(telegram_bot_token="1:a", require_mention="off")
    ch = create_channel("telegram", cfg)

    for i, text in enumerate(("first", "second", "third")):
        raw = RawIncoming(
            sender_id="u1",
            chat_id="g1",
            text=text,
            message_id=str(i),
            is_group=True,
            was_mentioned=text == "third",
        )
        msg = await ch._build_inbound_async(raw)
        assert msg.content == text


async def test_imessage_open_dm_policy_admits_unlisted_direct_messages():
    cfg = EvoScientistConfig(imessage_allowed_senders="+15550001111", dm_policy="open")
    ch = create_channel("imessage", cfg)

    dm = RawIncoming(sender_id="+15559999999", chat_id="5", text="hi", message_id="1")
    group = RawIncoming(
        sender_id="+15559999999",
        chat_id="6",
        text="hi",
        message_id="2",
        is_group=True,
    )
    assert await ch._build_inbound_async(dm) is not None
    assert await ch._build_inbound_async(group) is None


@pytest.mark.parametrize(
    ("name", "extra"),
    [
        ("telegram", {"telegram_allowed_senders": "123"}),
        ("imessage", {"imessage_allowed_senders": "+15550001111"}),
    ],
)
def test_open_dm_policy_with_allowed_senders_warns(name, extra, caplog):
    with caplog.at_level("WARNING"):
        create_channel(name, EvoScientistConfig(dm_policy="open", **extra))
    assert "allowed_senders is ignored for direct messages" in caplog.text

    caplog.clear()
    with caplog.at_level("WARNING"):
        create_channel(name, EvoScientistConfig(dm_policy="allowlist", **extra))
    assert "allowed_senders is ignored" not in caplog.text
