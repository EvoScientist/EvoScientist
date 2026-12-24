"""Tests for the personal WeChat channel."""

import logging
from unittest.mock import AsyncMock

from EvoScientist.channels.wechat.personal import (
    MESSAGE_DEDUP_TTL_SECONDS,
    MESSAGE_TEXT_DEDUP_TTL_SECONDS,
    WeixinPersonalChannel,
    WeixinPersonalConfig,
)

LOGGER_NAME = "EvoScientist.channels.wechat.personal"


def _text_message(message_id: str, text: str = "1") -> dict:
    return {
        "from_user_id": "user@im.wechat",
        "to_user_id": "bot-account",
        "message_id": message_id,
        "msg_type": 1,
        "item_list": [{"type": 1, "text_item": {"text": text}}],
        "create_time": "1700000000",
    }


def _make_channel() -> WeixinPersonalChannel:
    channel = WeixinPersonalChannel(
        WeixinPersonalConfig(account_id="bot-account", token="fake-token")
    )
    channel._token_store = None
    channel._enqueue_raw = AsyncMock()  # type: ignore[method-assign]
    return channel


async def _process(channel: WeixinPersonalChannel, message: dict) -> None:
    await channel._process_message(message)
    for task in list(channel._background_tasks):
        await task


class TestWechatPersonalDedupe:
    async def test_repeated_text_after_short_window_is_delivered(self):
        channel = _make_channel()
        await _process(channel, _text_message("msg-1", "1"))
        assert channel._enqueue_raw.await_count == 1

        # Move the text entry back in time; the message id stays fresh.
        key = next(iter(channel._text_dedup._seen))
        channel._text_dedup._seen[key] -= MESSAGE_TEXT_DEDUP_TTL_SECONDS + 1

        await _process(channel, _text_message("msg-2", "1"))
        assert channel._enqueue_raw.await_count == 2

    async def test_repeated_text_inside_window_is_dropped_and_logged(self, caplog):
        channel = _make_channel()
        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            await _process(channel, _text_message("msg-1", "continue"))
            await _process(channel, _text_message("msg-2", "continue"))

        assert channel._enqueue_raw.await_count == 1
        assert "dropped repeated text" in caplog.text

    async def test_duplicate_message_id_still_dropped_after_text_window(self, caplog):
        channel = _make_channel()
        await _process(channel, _text_message("msg-1", "1"))
        assert channel._enqueue_raw.await_count == 1

        key = next(iter(channel._dedup._seen))
        channel._dedup._seen[key] -= MESSAGE_TEXT_DEDUP_TTL_SECONDS + 1
        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            await _process(channel, _text_message("msg-1", "1"))

        assert channel._enqueue_raw.await_count == 1
        assert "dropped duplicate message id" in caplog.text

    async def test_duplicate_message_id_still_dropped_after_ten_seconds(self):
        channel = _make_channel()
        await _process(channel, _text_message("msg-1", "1"))
        key = next(iter(channel._dedup._seen))
        channel._dedup._seen[key] -= MESSAGE_TEXT_DEDUP_TTL_SECONDS + 1

        await _process(channel, _text_message("msg-1", "1"))
        assert channel._enqueue_raw.await_count == 1

        channel._dedup._seen[key] -= MESSAGE_DEDUP_TTL_SECONDS + 1
        text_key = next(iter(channel._text_dedup._seen))
        channel._text_dedup._seen[text_key] -= MESSAGE_DEDUP_TTL_SECONDS + 1
        await _process(channel, _text_message("msg-1", "1"))
        assert channel._enqueue_raw.await_count == 2
