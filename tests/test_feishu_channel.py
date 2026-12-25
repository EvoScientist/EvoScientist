"""Tests for Feishu channel implementation."""

import asyncio
import json
import queue
import sys
from datetime import datetime
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from EvoScientist.channels.base import ChannelError, InboundMessage, OutboundMessage
from EvoScientist.channels.bus.message_bus import MessageBus
from EvoScientist.channels.feishu.channel import (
    FeishuChannel,
    FeishuConfig,
    _markdown_to_feishu_post,
    _parse_inline_elements,
    _parse_inline_text,
)
from EvoScientist.channels.retry import RetryConfig


class TestFeishuChannel:
    async def test_start_raises_without_app_id(self):
        config = FeishuConfig(app_id="", app_secret="test-secret")
        channel = FeishuChannel(config)
        with pytest.raises(ChannelError, match="app_id"):
            await channel.start()

    async def test_start_raises_without_app_secret(self):
        config = FeishuConfig(app_id="test-id", app_secret="")
        channel = FeishuChannel(config)
        with pytest.raises(ChannelError, match="app_secret"):
            await channel.start()

    async def test_stop_when_not_running(self):
        config = FeishuConfig(app_id="test-id", app_secret="test-secret")
        channel = FeishuChannel(config)
        await channel.stop()

    async def test_send_returns_false_without_client(self):
        config = FeishuConfig(app_id="test-id", app_secret="test-secret")
        channel = FeishuChannel(config)
        msg = OutboundMessage(
            channel="feishu",
            chat_id="oc_test",
            content="hello",
            metadata={"chat_id": "oc_test"},
        )
        result = await channel.send(msg)
        assert result is False

    def test_extract_post_text(self):
        content = {
            "zh_cn": {
                "title": "Test Title",
                "content": [
                    [
                        {"tag": "text", "text": "Hello "},
                        {"tag": "a", "text": "world", "href": "http://example.com"},
                    ],
                    [{"tag": "text", "text": "Second line"}],
                ],
            }
        }
        result = FeishuChannel._extract_post_text(content)
        assert "Test Title" in result
        assert "Hello world" in result
        assert "Second line" in result

    def test_extract_post_text_skips_at_mentions(self):
        content = {
            "zh_cn": {
                "content": [
                    [{"tag": "text", "text": "Hi "}, {"tag": "at", "user_id": "bot"}],
                ],
            }
        }
        result = FeishuChannel._extract_post_text(content)
        assert result == "Hi"
        assert FeishuChannel._extract_post_text({}) == ""

    def test_strip_mention_multiple(self):
        config = FeishuConfig()
        channel = FeishuChannel(config)
        channel._mention_names = ["@_user_1", "@_user_2"]
        result = channel._strip_mention("@_user_1 @_user_2 hello")
        assert result == "hello"

    def test_strip_mention_no_match(self):
        config = FeishuConfig()
        channel = FeishuChannel(config)
        channel._mention_names = []
        result = channel._strip_mention("hello world")
        assert result == "hello world"


class TestFeishuErrorPatterns:
    """Test non-retryable and rate-limit pattern detection."""

    def test_permission_denied_code_is_not_retried(self):
        channel = FeishuChannel(FeishuConfig())
        assert channel._extract_retry_after(Exception("error code 99991401")) is None

    def test_non_retryable_returns_none(self):
        config = FeishuConfig()
        channel = FeishuChannel(config)
        exc = Exception("error code 10003: invalid app_id")
        result = channel._extract_retry_after(exc)
        assert result is None

    @pytest.mark.parametrize(
        "message",
        ["error code 99991400", "rate limit exceeded", "\u9891\u7387\u9650\u5236"],
    )
    def test_each_rate_limit_pattern_gets_the_rate_limit_delay(self, message):
        channel = FeishuChannel(FeishuConfig())
        delay = channel._extract_retry_after(Exception(message))
        assert delay == channel._rate_limit_delay


class TestFeishuWebhookEvent:
    """Test _on_message parsing with mocked bus."""

    def _make_channel(self):
        config = FeishuConfig(app_id="test-app", app_secret="test-secret")
        channel = FeishuChannel(config)
        channel._running = True
        channel._http_client = MagicMock()
        channel._access_token = "fake-token"
        channel._token_expires = 9999999999
        channel._bot_open_id = "ou_bot"
        channel._enqueue_raw = AsyncMock()
        return channel

    @staticmethod
    def _group_event(text: str, mentions: list[dict]) -> dict:
        return {
            "sender": {
                "sender_id": {"open_id": "ou_sender"},
                "sender_type": "user",
            },
            "message": {
                "chat_id": "oc_group",
                "message_type": "text",
                "message_id": "msg_group",
                "chat_type": "group",
                "content": json.dumps({"text": text}),
                "create_time": "1700000000000",
                "mentions": mentions,
            },
        }

    async def test_text_message_v2(self):
        channel = self._make_channel()
        event = {
            "sender": {
                "sender_id": {"open_id": "ou_test123"},
                "sender_type": "user",
            },
            "message": {
                "chat_id": "oc_chat1",
                "message_type": "text",
                "message_id": "msg_1",
                "chat_type": "p2p",
                "content": json.dumps({"text": "hello feishu"}),
                "create_time": "1700000000000",
            },
        }
        await channel._on_message(event)
        channel._enqueue_raw.assert_called_once()
        raw = channel._enqueue_raw.call_args[0][0]
        assert raw.text == "hello feishu"
        assert raw.sender_id == "ou_test123"
        assert raw.chat_id == "oc_chat1"
        assert raw.is_group is False

    async def test_group_message_with_mention(self):
        channel = self._make_channel()
        event = {
            "sender": {
                "sender_id": {"open_id": "ou_sender"},
                "sender_type": "user",
            },
            "message": {
                "chat_id": "oc_group1",
                "message_type": "text",
                "message_id": "msg_2",
                "chat_type": "group",
                "content": json.dumps({"text": "@_user_1 do something"}),
                "create_time": "1700000000000",
                "mentions": [{"key": "@_user_1", "id": {"open_id": "ou_bot"}}],
            },
        }
        await channel._on_message(event)
        raw = channel._enqueue_raw.call_args[0][0]
        assert raw.is_group is True
        assert raw.was_mentioned is True
        assert channel._mention_names == ["@_user_1"]

    @pytest.mark.parametrize(
        ("text", "open_ids", "delivered"),
        [
            ("@_user_1 1", ["ou_bot"], ["1"]),
            ("@_user_1 hello", ["ou_alice"], []),
            ("@_user_2 ask @_user_1", ["ou_alice", "ou_bot"], ["ask @_user_1"]),
            (
                "@_user_1 ask @_user_10",
                ["ou_bot"] + ["ou_alice"] * 9,
                ["ask @_user_10"],
            ),
        ],
        ids=["bot", "someone-else", "both", "longer-placeholder"],
    )
    async def test_group_mention_reaches_the_agent(self, text, open_ids, delivered):
        channel = self._make_channel()
        del channel._enqueue_raw  # run the real inbound pipeline
        channel._http_client.post = AsyncMock()
        mentions = [
            {"key": f"@_user_{i}", "id": {"open_id": open_id}}
            for i, open_id in enumerate(open_ids, 1)
        ]
        await channel._on_message(self._group_event(text, mentions))
        received = []
        while not channel._queue.empty():
            received.append(channel._queue.get_nowait().content)
        assert received == delivered

    async def test_group_placeholder_is_not_kept_for_the_next_message(self):
        channel = self._make_channel()
        bot = {"key": "@_user_1", "id": {"open_id": "ou_bot"}}
        alice = {"key": "@_user_1", "id": {"open_id": "ou_alice"}}
        await channel._on_message(self._group_event("@_user_1 1", [bot]))
        await channel._on_message(self._group_event("@_user_1 hello", [alice]))
        assert channel._strip_mention("@_user_1 hello") == "@_user_1 hello"

    async def test_bot_open_id_is_read_once_from_bot_info(self):
        channel = self._make_channel()
        channel._bot_open_id = ""
        resp = MagicMock()
        resp.json.return_value = {"code": 0, "bot": {"open_id": "ou_bot"}}
        channel._http_client.get = AsyncMock(return_value=resp)
        bot = {"key": "@_user_1", "id": {"open_id": "ou_bot"}}
        for _ in range(2):
            await channel._on_message(self._group_event("@_user_1 1", [bot]))
        raw = channel._enqueue_raw.call_args[0][0]
        assert raw.was_mentioned is True
        assert channel._strip_mention(raw.text) == "1"
        channel._http_client.get.assert_awaited_once()
        assert channel._http_client.get.call_args[0][0].endswith(
            "/open-apis/bot/v3/info"
        )

    async def test_any_mention_counts_while_bot_open_id_is_unknown(self):
        channel = self._make_channel()
        channel._bot_open_id = ""
        channel._http_client.get = AsyncMock(side_effect=OSError("offline"))
        bot = {"key": "@_user_1", "id": {"open_id": "ou_bot"}}
        await channel._on_message(self._group_event("@_user_1 1", [bot]))
        raw = channel._enqueue_raw.call_args[0][0]
        assert raw.was_mentioned is True

    async def test_group_message_no_mention(self):
        channel = self._make_channel()
        event = {
            "sender": {
                "sender_id": {"open_id": "ou_sender"},
                "sender_type": "user",
            },
            "message": {
                "chat_id": "oc_group2",
                "message_type": "text",
                "message_id": "msg_3",
                "chat_type": "group",
                "content": json.dumps({"text": "just talking"}),
                "create_time": "1700000000000",
            },
        }
        await channel._on_message(event)
        raw = channel._enqueue_raw.call_args[0][0]
        assert raw.is_group is True
        assert raw.was_mentioned is False

    async def test_skips_bot_messages(self):
        channel = self._make_channel()
        event = {
            "sender": {
                "sender_id": {"open_id": "ou_bot"},
                "sender_type": "app",
            },
            "message": {
                "chat_id": "oc_chat",
                "message_type": "text",
                "message_id": "msg_bot",
                "content": json.dumps({"text": "bot reply"}),
            },
        }
        await channel._on_message(event)
        channel._enqueue_raw.assert_not_called()

    async def test_post_message(self):
        channel = self._make_channel()
        post_content = {
            "zh_cn": {
                "title": "Test",
                "content": [[{"tag": "text", "text": "Post body"}]],
            }
        }
        event = {
            "sender": {
                "sender_id": {"open_id": "ou_test"},
                "sender_type": "user",
            },
            "message": {
                "chat_id": "oc_chat",
                "message_type": "post",
                "message_id": "msg_post",
                "chat_type": "p2p",
                "content": json.dumps(post_content),
                "create_time": "1700000000000",
            },
        }
        await channel._on_message(event)
        raw = channel._enqueue_raw.call_args[0][0]
        assert "Test" in raw.text
        assert "Post body" in raw.text

    async def test_unsupported_msg_type_annotation(self):
        channel = self._make_channel()
        event = {
            "sender": {
                "sender_id": {"open_id": "ou_test"},
                "sender_type": "user",
            },
            "message": {
                "chat_id": "oc_chat",
                "message_type": "share_chat",
                "message_id": "msg_share",
                "chat_type": "p2p",
                "content": "{}",
                "create_time": "1700000000000",
            },
        }
        await channel._on_message(event)
        raw = channel._enqueue_raw.call_args[0][0]
        assert "share_chat" in raw.text


class TestFeishuSendChunk:
    """Test _send_chunk with mocked HTTP client."""

    async def test_send_chunk_post_format(self):
        config = FeishuConfig(app_id="test-app", app_secret="test-secret")
        channel = FeishuChannel(config)
        channel._access_token = "fake-token"
        channel._token_expires = 9999999999

        mock_response = MagicMock()
        mock_response.json.return_value = {"code": 0}
        channel._http_client = MagicMock()
        channel._http_client.post = AsyncMock(return_value=mock_response)

        await channel._send_chunk("oc_chat1", "formatted", "raw **text**", None, {})
        channel._http_client.post.assert_called()
        # Should try post format first
        call_args = channel._http_client.post.call_args
        body = call_args.kwargs.get("json") or call_args[1].get("json")
        assert body["receive_id"] == "oc_chat1"

    async def test_send_chunk_with_reply(self):
        config = FeishuConfig(app_id="test-app", app_secret="test-secret")
        channel = FeishuChannel(config)
        channel._access_token = "fake-token"
        channel._token_expires = 9999999999

        mock_response = MagicMock()
        mock_response.json.return_value = {"code": 0}
        channel._http_client = MagicMock()
        channel._http_client.post = AsyncMock(return_value=mock_response)

        await channel._send_chunk("oc_chat1", "reply", "reply text", "om_reply_id", {})
        # Should call the reply API endpoint
        first_call_url = channel._http_client.post.call_args_list[0][0][0]
        assert "reply" in first_call_url


class TestFeishuSendErrorCodes:
    """Feishu's error code decides whether a failed send falls back to a
    simpler form, and whether and when it is retried."""

    @staticmethod
    def _channel(codes):
        channel = FeishuChannel(
            FeishuConfig(app_id="test-app", app_secret="test-secret")
        )
        channel._access_token = "fake-token"
        channel._token_expires = 9999999999
        channel._retry_config = RetryConfig(attempts=2, jitter=0.0)
        responses = []
        for code in codes:
            response = MagicMock()
            response.json.return_value = {"code": code, "msg": "failed"}
            responses.append(response)
        channel._http_client = MagicMock()
        channel._http_client.post = AsyncMock(side_effect=responses)
        return channel

    @pytest.mark.parametrize(
        ("codes", "reply_to", "sent", "delays"),
        [
            # IP not allowed: plain text would fail too, so no fallback, no retry.
            ([99991401], None, False, []),
            # Rate limited: one post per attempt, retried after the rate-limit delay.
            ([99991400, 99991400], None, False, [FeishuChannel._rate_limit_delay]),
            # A rejected rich-text body: plain text goes through.
            ([230001, 0], None, True, []),
            # A rate-limited reply is retried as a reply, not posted outside the thread.
            ([99991400, 0], "om_1", True, [FeishuChannel._rate_limit_delay]),
        ],
    )
    async def test_error_code_decides_the_fallback_and_the_retry(
        self, monkeypatch, codes, reply_to, sent, delays
    ):
        channel = self._channel(codes)
        sleep = AsyncMock()
        monkeypatch.setattr(asyncio, "sleep", sleep)

        result = await channel.send(
            OutboundMessage(
                channel="feishu", chat_id="oc_1", content="hi", reply_to=reply_to
            )
        )

        assert result is sent
        posts = channel._http_client.post.await_args_list
        assert len(posts) == len(codes)
        assert [c.args[0] for c in sleep.await_args_list] == delays
        if reply_to:
            assert all(c.args[0].endswith(f"/{reply_to}/reply") for c in posts)

    @pytest.mark.parametrize(
        ("codes", "sent"),
        [
            # The caption fails after the file went: the file counts.
            ([0, 99991401], True),
            # The file fails: no caption is sent.
            ([99991401], False),
        ],
    )
    async def test_media_send_reports_the_file_not_the_caption(self, codes, sent):
        channel = self._channel(codes)
        channel._upload_feishu_resource = AsyncMock(return_value={"file_key": "f_1"})

        result = await channel.send_media("oc_1", "report.pdf", caption="the report")

        assert result is sent
        assert channel._http_client.post.await_count == len(codes)


class TestFeishuMarkdownConversion:
    def test_empty_text(self):
        assert _markdown_to_feishu_post("") is None
        assert _markdown_to_feishu_post("   ") is None

    def test_code_block(self):
        md = "```python\nprint('hello')\n```"
        result = _markdown_to_feishu_post(md)
        assert result is not None
        content = result["zh_cn"]["content"]
        found = False
        for para in content:
            for elem in para:
                if elem.get("tag") == "code_block":
                    found = True
                    assert elem["language"] == "python"
                    assert "print" in elem["text"]
        assert found

        result = _markdown_to_feishu_post("```\nsome code\n```")
        assert result is not None
        blocks = [
            elem
            for para in result["zh_cn"]["content"]
            for elem in para
            if elem.get("tag") == "code_block"
        ]
        assert [b["language"] for b in blocks] == ["plain"]

    def test_bold_text(self):
        elements = _parse_inline_text("**bold text**")
        assert any(
            e.get("style") == ["bold"] and e["text"] == "bold text" for e in elements
        )

    def test_inline_code(self):
        elements = _parse_inline_text("`code`")
        assert any(
            "code_block" in (e.get("style") or []) and e["text"] == "code"
            for e in elements
        )

    def test_link(self):
        elements = _parse_inline_text("[click](http://example.com)")
        assert any(e.get("tag") == "a" and e["text"] == "click" for e in elements)

    def test_link_url_with_parentheses(self):
        elements = _parse_inline_text(
            "[Python](https://en.wikipedia.org/wiki/Python_(programming_language))"
        )
        assert [(e["text"], e["href"]) for e in elements if e.get("tag") == "a"] == [
            ("Python", "https://en.wikipedia.org/wiki/Python_(programming_language)")
        ]
        assert not any(e.get("tag") == "text" for e in elements)

    def test_strikethrough(self):
        elements = _parse_inline_text("~~deleted~~")
        assert any(
            e.get("style") == ["strikethrough"] and e["text"] == "deleted"
            for e in elements
        )

    def test_italic(self):
        elements = _parse_inline_text("_italic text_")
        assert any(
            e.get("style") == ["italic"] and e["text"] == "italic text"
            for e in elements
        )

    def test_heading(self):
        elements = _parse_inline_elements("## My Heading")
        assert any(
            e.get("style") == ["bold"] and e["text"] == "My Heading" for e in elements
        )

    def test_blockquote(self):
        elements = _parse_inline_elements("> quoted text")
        # Should have ▎ prefix with italic style
        assert any(e.get("text") == "▎" for e in elements)
        assert any(e.get("text") == "quoted text" for e in elements)

    def test_unordered_list(self):
        elements = _parse_inline_elements("- list item")
        assert any(e.get("text") == "• " for e in elements)
        assert any(e.get("text") == "list item" for e in elements)

    def test_ordered_list(self):
        elements = _parse_inline_elements("3. third item")
        assert any(e.get("text") == "3. " for e in elements)
        assert any(e.get("text") == "third item" for e in elements)

    def test_multi_paragraph(self):
        md = "First paragraph\n\nSecond paragraph"
        result = _markdown_to_feishu_post(md)
        content = result["zh_cn"]["content"]
        assert len(content) == 2


class TestFeishuChannelRegistration:
    def test_feishu_registered(self):
        from EvoScientist.channels.channel_manager import available_channels

        channels = available_channels()
        assert "feishu" in channels


class TestFeishuProbe:
    async def test_missing_app_id(self):
        from EvoScientist.channels.feishu.probe import validate_feishu_credentials

        ok, msg = await validate_feishu_credentials("", "secret")
        assert ok is False
        assert "app_id" in msg

    async def test_missing_app_secret(self):
        from EvoScientist.channels.feishu.probe import validate_feishu_credentials

        ok, msg = await validate_feishu_credentials("id", "")
        assert ok is False
        assert "app_secret" in msg


class TestFeishuWebSocketMode:
    """Tests for WebSocket (长连接) subscription mode."""

    async def test_start_websocket_raises_without_lark_oapi(self):
        config = FeishuConfig(
            app_id="test-id",
            app_secret="test-secret",
            subscription_mode="websocket",
        )
        channel = FeishuChannel(config)
        # Temporarily hide lark_oapi if it's installed
        with patch.dict(sys.modules, {"lark_oapi": None}):
            with pytest.raises(ChannelError, match="lark-oapi"):
                await channel.start()

    async def test_invalid_subscription_mode_raises(self):
        config = FeishuConfig(
            app_id="test-id",
            app_secret="test-secret",
            subscription_mode="websockeet",
        )
        channel = FeishuChannel(config)
        with pytest.raises(ChannelError, match="Invalid feishu_subscription_mode"):
            await channel.start()

    async def test_on_lark_sdk_message_bridges_to_on_message(self):
        """Test that _on_lark_sdk_message enqueues event dict via queue."""
        config = FeishuConfig(app_id="test-app", app_secret="test-secret")
        channel = FeishuChannel(config)
        channel._running = True
        channel._http_client = MagicMock()
        channel._access_token = "fake-token"
        channel._token_expires = 9999999999
        channel._enqueue_raw = AsyncMock()
        channel._main_loop = asyncio.get_running_loop()
        channel._ws_event_queue = queue.Queue()

        # Call the SDK callback (sync, hands the event to the event loop)
        channel._on_lark_sdk_message(_sdk_event_data())
        await asyncio.sleep(0)

        # Verify event was queued
        assert not channel._ws_event_queue.empty()
        event_dict = channel._ws_event_queue.get_nowait()
        assert event_dict["sender"]["sender_id"]["open_id"] == "ou_test_ws"
        assert event_dict["message"]["chat_id"] == "oc_ws_chat"
        assert event_dict["message"]["content"] == json.dumps(
            {"text": "hello from websocket"}
        )

        # Verify the consumer processes it correctly
        await channel._on_message(event_dict)
        channel._enqueue_raw.assert_called_once()
        raw = channel._enqueue_raw.call_args[0][0]
        assert raw.text == "hello from websocket"
        assert raw.sender_id == "ou_test_ws"
        assert raw.is_group is False

    async def test_sdk_event_is_refused_when_stop_wins_the_race(self):
        """Checking acceptance and enqueueing happen in one loop callback."""
        config = FeishuConfig(app_id="test-app", app_secret="test-secret")
        channel = FeishuChannel(config)
        channel._main_loop = asyncio.get_running_loop()
        event_queue = queue.Queue()
        channel._ws_event_queue = event_queue

        channel._on_lark_sdk_message(_sdk_event_data("msg_race"))
        # stop() runs on the loop and refuses events before the callback.
        channel._ws_event_queue = None
        await asyncio.sleep(0)

        assert event_queue.empty()

    async def test_cleanup_websocket_mode(self):
        config = FeishuConfig(
            app_id="test-id",
            app_secret="test-secret",
            subscription_mode="websocket",
        )
        channel = FeishuChannel(config)
        mock_client = MagicMock()
        mock_client.aclose = AsyncMock()
        channel._http_client = mock_client
        channel._lark_ws_thread = MagicMock()
        channel._main_loop = MagicMock()
        channel._ws_event_queue = MagicMock()
        channel._ws_consumer_task = None
        channel._access_token = "fake-token"

        await channel._cleanup()

        mock_client.aclose.assert_called_once()
        assert channel._http_client is None
        assert channel._lark_ws_thread is None
        assert channel._main_loop is None
        assert channel._ws_event_queue is None
        assert channel._access_token is None


# ── Webhook signature bypass regression (issue #392) ──────────────


class _FakeFeishuRequest:
    """Minimal stand-in for aiohttp.web.Request for _handle_event tests."""

    def __init__(self, json_body):
        self._json = json_body

    async def json(self):
        return self._json


class TestFeishuWebhookSignatureBypass:
    """Regression tests for issue #392: when ``encrypt_key`` is configured,
    a plaintext POST (no ``encrypt`` field) must NOT reach the agent."""

    FORGED_V2_EVENT: ClassVar[dict] = {
        "schema": "2.0",
        "header": {"event_type": "im.message.receive_v1", "token": ""},
        "event": {
            "sender": {"sender_id": {"open_id": "attacker"}, "sender_type": "user"},
            "message": {
                "chat_id": "oc_chat",
                "message_type": "text",
                "message_id": "om_msg",
                "content": json.dumps({"text": "forged"}),
            },
        },
    }

    def _make_channel_with_encrypt_key(self) -> FeishuChannel:
        config = FeishuConfig(
            app_id="id",
            app_secret="secret",
            encrypt_key="my-encrypt-key",
        )
        channel = FeishuChannel(config)
        channel._ws_event_queue = queue.Queue()
        channel._running = True
        channel._http_client = MagicMock()
        channel._access_token = "fake-token"
        channel._token_expires = 9999999999
        channel._on_message = AsyncMock()  # type: ignore[assignment]
        return channel

    def _make_channel_without_encrypt_key(self) -> FeishuChannel:
        config = FeishuConfig(app_id="id", app_secret="secret")
        channel = FeishuChannel(config)
        channel._ws_event_queue = queue.Queue()
        channel._running = True
        channel._http_client = MagicMock()
        channel._access_token = "fake-token"
        channel._token_expires = 9999999999
        channel._on_message = AsyncMock()  # type: ignore[assignment]
        return channel

    async def test_plaintext_rejected_when_encrypt_key_configured(self):
        """Plaintext POST with no `encrypt` field → 403, agent not reached."""
        channel = self._make_channel_with_encrypt_key()
        resp = await channel._handle_event(_FakeFeishuRequest(self.FORGED_V2_EVENT))
        assert resp.status == 403
        assert channel._ws_event_queue.empty()
        channel._on_message.assert_not_called()

    async def test_non_dict_body_rejected_when_encrypt_key_configured(self):
        """Defensive: a non-dict JSON body (list/str/etc.) → 403."""
        channel = self._make_channel_with_encrypt_key()
        for junk in ([1, 2, 3], "string-body", 42):
            resp = await channel._handle_event(_FakeFeishuRequest(junk))
            assert resp.status == 403, f"body={junk!r} should be rejected"
        assert channel._ws_event_queue.empty()
        channel._on_message.assert_not_called()

    async def test_encrypted_body_decrypts_and_queues(self):
        """A valid encrypted body → 200, event queued for the consumer."""
        channel = self._make_channel_with_encrypt_key()
        decrypted_event = self.FORGED_V2_EVENT
        with patch.object(
            FeishuChannel, "_decrypt_event", return_value=decrypted_event
        ):
            resp = await channel._handle_event(
                _FakeFeishuRequest({"encrypt": "encrypted-blob"})
            )
        assert resp.status == 200
        queued = channel._ws_event_queue.get_nowait()
        assert queued["message"]["message_id"] == "om_msg"
        channel._on_message.assert_not_called()

    async def test_plaintext_accepted_when_encrypt_key_not_configured(self):
        """No-regression: plaintext mode keeps working when no encrypt_key."""
        channel = self._make_channel_without_encrypt_key()
        resp = await channel._handle_event(_FakeFeishuRequest(self.FORGED_V2_EVENT))
        assert resp.status == 200
        queued = channel._ws_event_queue.get_nowait()
        assert queued["message"]["message_id"] == "om_msg"
        channel._on_message.assert_not_called()


def _v2_envelope(message_id: str, text: str = "hi") -> dict:
    return {
        "schema": "2.0",
        "header": {"event_type": "im.message.receive_v1", "token": ""},
        "event": {
            "sender": {"sender_id": {"open_id": "ou_user"}, "sender_type": "user"},
            "message": {
                "chat_id": "oc_chat",
                "message_type": "text",
                "message_id": message_id,
                "chat_type": "p2p",
                "content": json.dumps({"text": text}),
                "create_time": "1700000000000",
            },
        },
    }


def _sdk_event_data(
    message_id: str = "msg_ws_1", text: str = "hello from websocket"
) -> MagicMock:
    """Minimal stand-in for a lark_oapi SDK event object."""
    mock_sender_id = MagicMock()
    mock_sender_id.open_id = "ou_test_ws"
    mock_sender_id.user_id = "user_ws"

    mock_sender = MagicMock()
    mock_sender.sender_id = mock_sender_id
    mock_sender.sender_type = "user"

    mock_msg = MagicMock()
    mock_msg.chat_id = "oc_ws_chat"
    mock_msg.message_type = "text"
    mock_msg.message_id = message_id
    mock_msg.chat_type = "p2p"
    mock_msg.content = json.dumps({"text": text})
    mock_msg.create_time = "1700000000000"
    mock_msg.mentions = None

    mock_event = MagicMock()
    mock_event.message = mock_msg
    mock_event.sender = mock_sender

    mock_data = MagicMock()
    mock_data.event = mock_event
    return mock_data


class TestFeishuWebhookEventQueue:
    """Regression tests for issue #1057: the webhook answers 200 at once
    and the consumer handles events one at a time, in arrival order."""

    async def test_webhook_answers_before_slow_message_is_processed(self):
        channel = FeishuChannel(
            FeishuConfig(app_id="test-app", app_secret="test-secret")
        )
        channel._running = True
        channel._http_client = MagicMock()
        channel._access_token = "fake-token"
        channel._token_expires = 9999999999
        started = asyncio.Event()
        release = asyncio.Event()
        processed: list[str] = []

        async def slow_on_message(event: dict) -> None:
            processed.append(event["message"]["message_id"])
            if len(processed) == 1:
                started.set()
                await release.wait()

        channel._ws_event_queue = queue.Queue()
        channel._on_message = slow_on_message  # type: ignore[method-assign]
        consumer = asyncio.create_task(
            channel._consume_ws_events(channel._ws_event_queue)
        )
        try:
            resp = await asyncio.wait_for(
                channel._handle_event(
                    _FakeFeishuRequest(_v2_envelope("om_first", "picture"))
                ),
                timeout=2.0,
            )
            assert resp.status == 200
            await asyncio.wait_for(started.wait(), timeout=2.0)

            resp = await asyncio.wait_for(
                channel._handle_event(
                    _FakeFeishuRequest(_v2_envelope("om_second", "question"))
                ),
                timeout=2.0,
            )
            assert resp.status == 200
            assert processed == ["om_first"]

            release.set()
            for _ in range(100):
                if len(processed) == 2:
                    break
                await asyncio.sleep(0.02)
            assert processed == ["om_first", "om_second"]
        finally:
            release.set()
            channel._running = False
            consumer.cancel()
            try:
                await consumer
            except asyncio.CancelledError:
                pass

    async def test_webhook_mode_starts_and_stops_consumer(self):
        channel = FeishuChannel(
            FeishuConfig(app_id="test-app", app_secret="test-secret")
        )
        with (
            patch.object(channel, "_start_webhook_server", new=AsyncMock()),
            patch.object(channel, "_refresh_token", new=AsyncMock()),
            patch.object(channel, "_ensure_bot_open_id", new=AsyncMock()),
        ):
            await channel._start_webhook_mode()
        try:
            assert channel._running is True
            assert channel._ws_consumer_task is not None
            assert not channel._ws_consumer_task.done()

            channel._on_message = AsyncMock()  # type: ignore[method-assign]
            resp = await channel._handle_event(
                _FakeFeishuRequest(_v2_envelope("om_started"))
            )
            assert resp.status == 200
            for _ in range(100):
                if channel._on_message.await_count:
                    break
                await asyncio.sleep(0.02)
            channel._on_message.assert_awaited_once()
        finally:
            with patch.object(channel, "_stop_webhook_server", new=AsyncMock()):
                await channel._cleanup()
        assert channel._ws_consumer_task is None

    async def test_webhook_returns_503_when_channel_is_not_accepting(self):
        channel = FeishuChannel(
            FeishuConfig(app_id="test-app", app_secret="test-secret")
        )
        channel._ws_event_queue = None
        channel._on_message = AsyncMock()  # type: ignore[method-assign]
        resp = await channel._handle_event(
            _FakeFeishuRequest(_v2_envelope("om_refused"))
        )
        assert resp.status == 503
        channel._on_message.assert_not_called()

    async def test_event_during_token_fetch_gets_retryable_status(self):
        channel = FeishuChannel(
            FeishuConfig(app_id="test-app", app_secret="test-secret")
        )
        channel._on_message = AsyncMock()  # type: ignore[method-assign]
        refresh_started = asyncio.Event()
        finish_refresh = asyncio.Event()

        async def slow_refresh() -> None:
            refresh_started.set()
            await finish_refresh.wait()

        with (
            patch.object(channel, "_start_webhook_server", new=AsyncMock()),
            patch.object(channel, "_refresh_token", new=slow_refresh),
            patch.object(channel, "_ensure_bot_open_id", new=AsyncMock()),
            patch.object(channel, "_stop_webhook_server", new=AsyncMock()),
        ):
            start = asyncio.create_task(channel._start_webhook_mode())
            try:
                await asyncio.wait_for(refresh_started.wait(), timeout=2.0)
                early = await channel._handle_event(
                    _FakeFeishuRequest(_v2_envelope("om_early"))
                )
                assert early.status == 503
                finish_refresh.set()
                await asyncio.wait_for(start, timeout=2.0)
                # Feishu resends the event after the 503.
                retry = await channel._handle_event(
                    _FakeFeishuRequest(_v2_envelope("om_early"))
                )
                assert retry.status == 200
                for _ in range(100):
                    if channel._on_message.await_count:
                        break
                    await asyncio.sleep(0.02)
                channel._on_message.assert_awaited_once()
            finally:
                finish_refresh.set()
                if not start.done():
                    try:
                        await asyncio.wait_for(start, timeout=2.0)
                    except Exception:
                        pass
                await channel._cleanup()

    async def test_failed_token_fetch_loses_no_acknowledged_event(self):
        channel = FeishuChannel(
            FeishuConfig(app_id="test-app", app_secret="test-secret")
        )
        channel._on_message = AsyncMock()  # type: ignore[method-assign]
        refresh_started = asyncio.Event()
        fail_refresh = asyncio.Event()
        fail = True

        async def refresh() -> None:
            refresh_started.set()
            await fail_refresh.wait()
            if fail:
                raise ChannelError("Feishu auth error: bad credentials")

        with (
            patch.object(channel, "_start_webhook_server", new=AsyncMock()),
            patch.object(channel, "_refresh_token", new=refresh),
            patch.object(channel, "_ensure_bot_open_id", new=AsyncMock()),
            patch.object(channel, "_stop_webhook_server", new=AsyncMock()),
        ):
            start = asyncio.create_task(channel.start())
            try:
                await asyncio.wait_for(refresh_started.wait(), timeout=2.0)
                early = await channel._handle_event(
                    _FakeFeishuRequest(_v2_envelope("om_early"))
                )
                assert early.status == 503
                fail_refresh.set()
                with pytest.raises(ChannelError):
                    await asyncio.wait_for(start, timeout=2.0)
                assert channel._ws_consumer_task is None
                assert channel._ws_event_queue is None
            finally:
                fail_refresh.set()
                if not start.done():
                    start.cancel()
                await channel.stop()

            # Feishu resends after the retryable answer once startup works.
            fail = False
            retry = asyncio.create_task(channel.start())
            try:
                await asyncio.wait_for(retry, timeout=2.0)
                resp = await channel._handle_event(
                    _FakeFeishuRequest(_v2_envelope("om_early"))
                )
                assert resp.status == 200
                for _ in range(100):
                    if channel._on_message.await_count:
                        break
                    await asyncio.sleep(0.02)
                channel._on_message.assert_awaited_once()
            finally:
                if not retry.done():
                    retry.cancel()
                await channel.stop()

    async def test_stop_finishes_events_accepted_before_shutdown(self):
        channel = FeishuChannel(
            FeishuConfig(app_id="test-app", app_secret="test-secret")
        )
        started = asyncio.Event()
        release = asyncio.Event()
        processed: list[str] = []

        async def on_message(event: dict) -> None:
            processed.append(event["message"]["message_id"])
            if len(processed) == 1:
                started.set()
                await release.wait()

        with (
            patch.object(channel, "_start_webhook_server", new=AsyncMock()),
            patch.object(channel, "_refresh_token", new=AsyncMock()),
            patch.object(channel, "_ensure_bot_open_id", new=AsyncMock()),
            patch.object(channel, "_stop_webhook_server", new=AsyncMock()),
        ):
            await channel._start_webhook_mode()
            channel._on_message = on_message  # type: ignore[method-assign]
            for mid in ("om_one", "om_two"):
                resp = await channel._handle_event(
                    _FakeFeishuRequest(_v2_envelope(mid))
                )
                assert resp.status == 200
            await asyncio.wait_for(started.wait(), timeout=2.0)

            # stop() clears _running before it calls _cleanup().
            channel._running = False
            cleanup = asyncio.create_task(channel._cleanup())
            await asyncio.sleep(0.05)
            refused = await channel._handle_event(
                _FakeFeishuRequest(_v2_envelope("om_three"))
            )
            assert refused.status == 503
            assert not cleanup.done()

            release.set()
            await asyncio.wait_for(cleanup, timeout=2.0)
        assert processed == ["om_one", "om_two"]
        assert channel._ws_consumer_task is None
        assert channel._ws_event_queue is None

    async def test_stop_refuses_events_while_waiting_before_cleanup(self):
        channel = FeishuChannel(
            FeishuConfig(app_id="test-app", app_secret="test-secret")
        )
        in_stop = asyncio.Event()
        release = asyncio.Event()

        async def slow_typing_stop() -> None:
            in_stop.set()
            await release.wait()

        with (
            patch.object(channel, "_start_webhook_server", new=AsyncMock()),
            patch.object(channel, "_refresh_token", new=AsyncMock()),
            patch.object(channel, "_ensure_bot_open_id", new=AsyncMock()),
            patch.object(channel, "_stop_webhook_server", new=AsyncMock()),
            patch.object(channel._typing_manager, "stop_all", new=slow_typing_stop),
        ):
            await channel._start_webhook_mode()
            channel._on_message = AsyncMock()  # type: ignore[method-assign]
            stop = asyncio.create_task(channel.stop())
            await asyncio.wait_for(in_stop.wait(), timeout=2.0)
            # _running is already False and the idle consumer has exited,
            # but _cleanup() has not run yet.
            await asyncio.sleep(0.1)
            refused = await channel._handle_event(
                _FakeFeishuRequest(_v2_envelope("om_late"))
            )
            assert refused.status == 503
            release.set()
            await asyncio.wait_for(stop, timeout=2.0)
        channel._on_message.assert_not_called()
        assert channel._ws_consumer_task is None

    async def test_stop_right_after_start_handles_accepted_event(self):
        channel = FeishuChannel(
            FeishuConfig(app_id="test-app", app_secret="test-secret")
        )
        with (
            patch.object(channel, "_start_webhook_server", new=AsyncMock()),
            patch.object(channel, "_refresh_token", new=AsyncMock()),
            patch.object(channel, "_ensure_bot_open_id", new=AsyncMock()),
            patch.object(channel, "_stop_webhook_server", new=AsyncMock()),
        ):
            await channel._start_webhook_mode()
            channel._on_message = AsyncMock()  # type: ignore[method-assign]
            resp = await channel._handle_event(
                _FakeFeishuRequest(_v2_envelope("om_pending"))
            )
            assert resp.status == 200
            # Call stop() directly, not via wait_for/create_task, so it begins
            # before the consumer task gets a turn to process the event.
            channel._on_message.assert_not_called()
            async with asyncio.timeout(2.0):
                await channel.stop()
        channel._on_message.assert_awaited_once()
        assert channel._ws_consumer_task is None

    async def test_reader_stays_active_while_accepted_events_drain(self):
        channel = FeishuChannel(
            FeishuConfig(app_id="test-app", app_secret="test-secret")
        )
        # A one-slot inbound queue makes the stall deterministic: the
        # consumer can only finish if the reader keeps taking messages.
        channel._queue = asyncio.Queue(maxsize=1)
        processed: list[str] = []

        async def on_message(event: dict) -> None:
            mid = event["message"]["message_id"]
            processed.append(mid)
            await channel._queue.put(
                InboundMessage(
                    channel="feishu",
                    sender_id="ou_user",
                    chat_id="oc_chat",
                    content=mid,
                    timestamp=datetime.now(),
                    message_id=mid,
                    metadata={},
                )
            )

        with (
            patch.object(channel, "_start_webhook_server", new=AsyncMock()),
            patch.object(channel, "_refresh_token", new=AsyncMock()),
            patch.object(channel, "_ensure_bot_open_id", new=AsyncMock()),
            patch.object(channel, "_stop_webhook_server", new=AsyncMock()),
        ):
            await channel._start_webhook_mode()
            channel._on_message = on_message  # type: ignore[method-assign]
            for mid in ("om_one", "om_two"):
                resp = await channel._handle_event(
                    _FakeFeishuRequest(_v2_envelope(mid))
                )
                assert resp.status == 200
            # ChannelManager clears _running before it awaits stop().
            channel._running = False
            stop = asyncio.create_task(channel.stop())
            received: list[str] = []
            try:
                async for msg in channel.receive():
                    received.append(msg.content)
                    if len(received) == 2:
                        break
                await asyncio.wait_for(stop, timeout=2.0)
            finally:
                if not stop.done():
                    stop.cancel()
        assert processed == ["om_one", "om_two"]
        assert received == ["om_one", "om_two"]
        assert channel._ws_consumer_task is None

    async def test_receive_drains_queued_messages_after_consumer_and_stop_flushes(self):
        channel = FeishuChannel(
            FeishuConfig(app_id="test-app", app_secret="test-secret")
        )
        channel._queue = asyncio.Queue(maxsize=1)
        bus = MessageBus()
        channel.set_bus(bus)
        # Long debounce so messages only reach the bus via the shutdown flush.
        channel.initial_debounce = 30.0
        channel.max_debounce = 30.0
        processed: list[str] = []

        async def on_message(event: dict) -> None:
            mid = event["message"]["message_id"]
            processed.append(mid)
            await channel._queue.put(
                InboundMessage(
                    channel="feishu",
                    sender_id=f"ou_{mid}",
                    chat_id="oc_chat",
                    content=mid,
                    timestamp=datetime.now(),
                    message_id=mid,
                    metadata={},
                )
            )

        with (
            patch.object(channel, "_start_webhook_server", new=AsyncMock()),
            patch.object(channel, "_refresh_token", new=AsyncMock()),
            patch.object(channel, "_ensure_bot_open_id", new=AsyncMock()),
            patch.object(channel, "_stop_webhook_server", new=AsyncMock()),
        ):
            await channel._start_webhook_mode()
            channel._on_message = on_message  # type: ignore[method-assign]
            for mid in ("om_one", "om_two"):
                resp = await channel._handle_event(
                    _FakeFeishuRequest(_v2_envelope(mid))
                )
                assert resp.status == 200
            channel._running = False
            stop = asyncio.create_task(channel.stop())
            received: list[str] = []
            async with asyncio.timeout(2.0):
                async for msg in channel.receive():
                    received.append(msg.content)
                    await channel.queue_message(msg)
                await stop
        assert processed == ["om_one", "om_two"]
        assert received == ["om_one", "om_two"]
        delivered = []
        while not bus.inbound.empty():
            delivered.append(bus.inbound.get_nowait().content)
        assert sorted(delivered) == ["om_one", "om_two"]
