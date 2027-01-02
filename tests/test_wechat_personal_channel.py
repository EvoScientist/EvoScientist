"""Tests for the personal WeChat channel."""

import logging
from unittest.mock import AsyncMock

import pytest

from EvoScientist.channels.wechat import personal
from EvoScientist.channels.wechat.personal import (
    WeixinPersonalChannel,
    WeixinPersonalConfig,
)

LOGGER_NAME = "EvoScientist.channels.wechat.personal"


class _Clock:
    """Stand-in for the time module so tests set the elapsed time."""

    def __init__(self) -> None:
        self.now = 1_000_000.0

    def time(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _text_message(message_id: str, text: str = "1", *, chat: str = "dm") -> dict:
    message = {
        "from_user_id": "user@im.wechat",
        "to_user_id": "bot-account",
        "message_id": message_id,
        "msg_type": 1,
        "item_list": [{"type": 1, "text_item": {"text": text}}],
        "create_time": "1700000000",
    }
    if chat == "group":
        message["room_id"] = "room@chatroom"
    return message


def _make_channel(
    monkeypatch: pytest.MonkeyPatch, **config: str
) -> tuple[WeixinPersonalChannel, _Clock]:
    clock = _Clock()
    monkeypatch.setattr(personal, "time", clock)
    channel = WeixinPersonalChannel(
        WeixinPersonalConfig(account_id="bot-account", token="fake-token", **config)
    )
    channel._token_store = None
    channel._enqueue_raw = AsyncMock()  # type: ignore[method-assign]
    return channel, clock


async def _process(channel: WeixinPersonalChannel, message: dict) -> None:
    await channel._process_message(message)
    for task in list(channel._background_tasks):
        await task


def _record(caplog: pytest.LogCaptureFixture, text: str) -> logging.LogRecord:
    [record] = [r for r in caplog.records if text in r.getMessage()]
    return record


class TestWechatPersonalDedupe:
    async def test_repeated_text_inside_ten_seconds_is_dropped_and_logged(
        self, monkeypatch, caplog
    ):
        channel, clock = _make_channel(monkeypatch)
        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            await _process(channel, _text_message("msg-1", "continue"))
            clock.advance(9.0)
            await _process(channel, _text_message("msg-2", "continue"))

        assert channel._enqueue_raw.await_count == 1
        assert _record(caplog, "dropped repeated text").levelno == logging.DEBUG

    async def test_repeated_text_after_ten_seconds_is_delivered(self, monkeypatch):
        channel, clock = _make_channel(monkeypatch)
        await _process(channel, _text_message("msg-1", "1"))
        assert channel._enqueue_raw.await_count == 1

        # A real second "1" half a minute later must reach the agent.
        clock.advance(11.0)
        await _process(channel, _text_message("msg-2", "1"))
        assert channel._enqueue_raw.await_count == 2

    async def test_duplicate_message_id_dropped_inside_300_seconds(
        self, monkeypatch, caplog
    ):
        channel, clock = _make_channel(monkeypatch)
        await _process(channel, _text_message("msg-1", "1"))
        assert channel._enqueue_raw.await_count == 1

        # Past the text window but inside the message-id window.
        clock.advance(299.0)
        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            await _process(channel, _text_message("msg-1", "1"))

        assert channel._enqueue_raw.await_count == 1
        assert _record(caplog, "dropped duplicate message id").levelno == logging.DEBUG

    async def test_same_text_in_a_second_chat_is_delivered(self, monkeypatch):
        channel, clock = _make_channel(monkeypatch, group_policy="open")
        await _process(channel, _text_message("msg-1", "continue"))
        clock.advance(3.0)
        await _process(channel, _text_message("msg-2", "continue", chat="group"))

        assert channel._enqueue_raw.await_count == 2

    async def test_ignored_group_message_does_not_use_up_the_dm_window(
        self, monkeypatch
    ):
        channel, clock = _make_channel(monkeypatch)
        await _process(channel, _text_message("msg-1", "continue", chat="group"))
        assert channel._enqueue_raw.await_count == 0

        clock.advance(3.0)
        await _process(channel, _text_message("msg-2", "continue"))
        assert channel._enqueue_raw.await_count == 1
