"""Tests for Feishu channel implementation."""

import asyncio
import base64
import hashlib
import json
import queue
import sys
import threading
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from EvoScientist.channels.base import ChannelError, OutboundMessage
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

    async def test_start_refuses_webhook_without_verification(self):
        channel = FeishuChannel(FeishuConfig(app_id="id", app_secret="secret"))
        with pytest.raises(ChannelError, match="config set feishu_encrypt_key"):
            await channel.start()

    @pytest.mark.parametrize("key", ["encrypt_key", "verification_token"])
    async def test_start_accepts_webhook_with_either_key(self, key):
        channel = FeishuChannel(
            FeishuConfig(app_id="id", app_secret="secret", **{key: "k"})
        )
        channel._start_webhook_server = AsyncMock()  # type: ignore[method-assign]
        channel._refresh_token = AsyncMock()  # type: ignore[method-assign]
        await channel.start()
        assert channel._running is True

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
            "title": "Test Title",
            "content": [
                [
                    {"tag": "text", "text": "Hello "},
                    {"tag": "a", "text": "world", "href": "http://example.com"},
                ],
                [{"tag": "code_block", "language": "PYTHON", "text": "print(1)"}],
            ],
        }
        result = FeishuChannel._extract_post_text(content)
        assert result == "Test Title\nHello world\nprint(1)"

    def test_extract_post_text_keeps_mentions(self):
        content = {
            "title": "",
            "content": [
                [
                    {"tag": "text", "text": "ask "},
                    {"tag": "at", "user_id": "@_user_2", "user_name": "Alice"},
                    {"tag": "text", "text": " about it"},
                ],
                [{"tag": "text", "text": " "}],
            ],
        }
        result = FeishuChannel._extract_post_text(content)
        assert result == "ask @_user_2 about it"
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


_BOT = {"tag": "at", "user_id": "@_user_1"}
_ALICE = {"tag": "at", "user_id": "@_user_2"}
_CODE = "    if x:\n        return 1"
_CODE_BLOCK = {"tag": "code_block", "text": _CODE}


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

    def _post_event(self, chat_type: str, *paragraphs: list) -> dict:
        mentions = [
            {"key": "@_user_1", "id": {"open_id": "ou_bot"}},
            {"key": "@_user_2", "id": {"open_id": "ou_alice"}},
        ]
        event = self._group_event("", mentions)
        event["message"] |= {
            "chat_type": chat_type,
            "message_type": "post",
            "message_id": "msg_post",
            "content": json.dumps({"title": "", "content": paragraphs}),
        }
        return event

    @pytest.mark.parametrize(
        ("chat_type", "paragraphs", "expected"),
        [
            (
                "group",
                [[_BOT, {"tag": "text", "text": " ask "}, _ALICE], [_CODE_BLOCK]],
                f"ask @_user_2\n{_CODE}",
            ),
            ("group", [[_BOT], [_CODE_BLOCK]], _CODE),
            ("group", [[_CODE_BLOCK], [_BOT]], _CODE),
            (
                "group",
                [[{"tag": "text", "text": "a"}, _BOT, {"tag": "text", "text": " b"}]],
                "a b",
            ),
            ("p2p", [[_CODE_BLOCK]], _CODE),
        ],
        ids=["mention-and-text", "mention-first", "mention-last", "inline", "direct"],
    )
    async def test_post_keeps_its_spacing(self, chat_type, paragraphs, expected):
        channel = self._make_channel()
        del channel._enqueue_raw  # run the real inbound pipeline
        channel._http_client.post = AsyncMock()
        await channel._on_message(self._post_event(chat_type, *paragraphs))
        assert channel._queue.get_nowait().content == expected

    async def test_message_during_a_download_keeps_the_mention_keys_apart(self):
        channel = self._make_channel()
        del channel._enqueue_raw  # run the real inbound pipeline
        channel._http_client.post = AsyncMock()

        async def download(*args):
            await channel._on_message(self._group_event("no mention", []))

        channel._download_media = download
        text = {"tag": "text", "text": " what is this?"}
        await channel._on_message(
            self._post_event("group", [_BOT, text], [{"tag": "img"}])
        )
        assert channel._queue.get_nowait().content.startswith("what is this?")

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

    @pytest.mark.parametrize(
        ("include_attachments", "status", "token_error", "annotation"),
        [
            (True, 200, None, "[attachment: {path}]"),
            (True, 404, None, "[image message - download failed]"),
            (
                True,
                200,
                ChannelError("no token"),
                "[image message - download failed]",
            ),
            (False, 200, None, "[image message]"),
        ],
        ids=["downloaded", "download-failed", "no-token", "attachments-off"],
    )
    async def test_post_message(
        self,
        tmp_path,
        monkeypatch,
        include_attachments,
        status,
        token_error,
        annotation,
    ):
        channel = self._make_channel()
        channel.config.include_attachments = include_attachments
        path = tmp_path / "plot.png"
        monkeypatch.setattr(channel, "_media_path", lambda name: path)
        channel._http_client.get = AsyncMock(
            return_value=MagicMock(status_code=status, headers={}, content=b"png")
        )
        channel._ensure_token = AsyncMock(side_effect=token_error)
        post_content = {
            "title": "Test",
            "content": [
                [{"tag": "text", "text": "Post body"}],
                [{"tag": "img", "image_key": "img_1"}],
            ],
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
        assert raw.text == "Test\nPost body"
        assert raw.content_annotations == [annotation.format(path=path)]
        downloaded = annotation.startswith("[attachment")
        assert raw.media_files == ([str(path)] if downloaded else [])
        assert path.exists() == downloaded

    async def test_post_with_only_a_video_is_annotated(self):
        channel = self._make_channel()
        event = self._group_event("", [])
        event["message"] |= {
            "chat_type": "p2p",
            "message_type": "post",
            "content": json.dumps(
                {"title": "", "content": [[{"tag": "media", "file_key": "file_1"}]]}
            ),
        }
        await channel._on_message(event)
        raw = channel._enqueue_raw.call_args[0][0]
        assert raw.content_annotations == ["[media message]"]
        channel._http_client.get.assert_not_called()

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
            # A different message format or a new message cannot restore access.
            ([230002], "om_1", False, []),
            ([230006], None, False, []),
            ([230013], None, False, []),
            ([230018], "om_1", False, []),
            ([230027], None, False, []),
            ([230035], "om_1", False, []),
            ([230053], None, False, []),
            ([232009], "om_1", False, []),
            # Rate limited: one post per attempt, retried after the rate-limit delay.
            ([99991400, 99991400], None, False, [FeishuChannel._rate_limit_delay]),
            # A rejected rich-text body: plain text goes through.
            ([230001, 0], None, True, []),
            # A rate-limited reply is retried as a reply, not posted outside the thread.
            ([99991400, 0], "om_1", True, [FeishuChannel._rate_limit_delay]),
            ([230020, 0], "om_1", True, [FeishuChannel._rate_limit_delay]),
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

    @pytest.mark.parametrize("reply_to", [None, "om_1"])
    async def test_a_rejected_token_is_renewed_for_the_retry(
        self, monkeypatch, reply_to
    ):
        channel = self._channel([99991663, 0])
        channel._fetch_token = AsyncMock(return_value=("new-token", 7200))
        monkeypatch.setattr(asyncio, "sleep", AsyncMock())

        result = await channel.send(
            OutboundMessage(
                channel="feishu", chat_id="oc_1", content="hi", reply_to=reply_to
            )
        )

        assert result is True
        posts = channel._http_client.post.await_args_list
        assert [c.kwargs["headers"]["Authorization"] for c in posts] == [
            "Bearer fake-token",
            "Bearer new-token",
        ]
        # The retry sends the same form; no fallback goes out with the old token.
        assert posts[0].args == posts[1].args
        assert posts[0].kwargs["json"] == posts[1].kwargs["json"]

    async def test_a_token_rejected_every_time_stops_after_the_retries(
        self, monkeypatch
    ):
        channel = self._channel([99991663, 99991663])
        channel._fetch_token = AsyncMock(return_value=("new-token", 7200))
        monkeypatch.setattr(asyncio, "sleep", AsyncMock())

        result = await channel.send(
            OutboundMessage(channel="feishu", chat_id="oc_1", content="hi")
        )

        assert result is False
        assert channel._http_client.post.await_count == 2
        channel._fetch_token.assert_awaited_once()

    async def test_a_late_rejection_of_an_old_token_keeps_the_new_one(self):
        channel = self._channel([99991663])

        with pytest.raises(RuntimeError, match="99991663"):
            await channel._feishu_send("url", {}, {"Authorization": "Bearer old-token"})

        channel._fetch_token = AsyncMock()
        assert await channel._ensure_token() == "fake-token"
        channel._fetch_token.assert_not_awaited()

    async def test_an_upload_with_a_rejected_token_renews_it(self, tmp_path):
        channel = self._channel([99991663])
        channel._fetch_token = AsyncMock(return_value=("new-token", 7200))
        file = tmp_path / "report.pdf"
        file.write_bytes(b"report")

        assert await channel.send_media("oc_1", str(file)) is False
        assert await channel._ensure_token() == "new-token"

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

    def test_underscores_inside_words_are_not_italic(self):
        text = "Saved results_v2.csv, coef_ and _run_id, code in "
        url = "https://x.example/my_repo"
        assert _parse_inline_text(f"{text}[repo]({url}).") == [
            {"tag": "text", "text": text},
            {"tag": "a", "text": "repo", "href": url},
            {"tag": "text", "text": "."},
        ]

    def test_italic_does_not_swallow_a_link(self):
        url = "https://x.example/Python_(language)"
        assert {"tag": "a", "text": "Python", "href": url} in _parse_inline_text(
            f"_Source: [Python]({url})_"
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

    async def test_websocket_connection_is_requested_from_feishu_domain(self, caplog):
        pytest.importorskip("lark_oapi")
        from lark_oapi.ws.exception import ClientException

        channel = FeishuChannel(
            FeishuConfig(
                app_id="test-id",
                app_secret="test-secret",
                subscription_mode="websocket",
                feishu_domain="https://open.larksuite.com",
            )
        )
        channel._bot_open_id = "ou_bot"
        asked: list[str] = []

        def refuse(url, **_kwargs):
            asked.append(url)
            # The SDK gives up on a ClientException instead of reconnecting.
            raise ClientException(1, "offline test")

        with (
            patch.object(channel, "_refresh_token", AsyncMock()),
            patch("lark_oapi.ws.client.requests.post", side_effect=refuse),
            caplog.at_level("ERROR"),
        ):
            await channel.start()
            await asyncio.to_thread(channel._lark_ws_thread.join, 5)
        await channel.stop()

        assert len(asked) == 1
        assert asked[0].startswith("https://open.larksuite.com/")
        assert "feishu_domain (https://open.larksuite.com)" in caplog.text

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
        channel._ws_event_queue = queue.Queue()

        # Build a mock SDK event object matching lark_oapi structure
        mock_sender_id = MagicMock()
        mock_sender_id.open_id = "ou_test_ws"
        mock_sender_id.user_id = "user_ws"

        mock_sender = MagicMock()
        mock_sender.sender_id = mock_sender_id
        mock_sender.sender_type = "user"

        mock_msg = MagicMock()
        mock_msg.chat_id = "oc_ws_chat"
        mock_msg.message_type = "text"
        mock_msg.message_id = "msg_ws_1"
        mock_msg.chat_type = "p2p"
        mock_msg.content = json.dumps({"text": "hello from websocket"})
        mock_msg.create_time = "1700000000000"
        mock_msg.mentions = None

        mock_event = MagicMock()
        mock_event.message = mock_msg
        mock_event.sender = mock_sender

        mock_data = MagicMock()
        mock_data.event = mock_event

        # Call the SDK callback (sync, puts on queue)
        channel._on_lark_sdk_message(mock_data)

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

    @pytest.fixture
    async def sdk(self, monkeypatch):
        """The real SDK client, connecting to a local server that lists its connections."""
        client = pytest.importorskip("lark_oapi.ws.client")
        from websockets import serve

        connections: list = []

        async def handler(connection):
            connections.append(connection)
            await connection.wait_closed()

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            url = f"ws://127.0.0.1:{port}/?device_id=1&service_id=1"
            get_url = MagicMock(return_value=url)
            monkeypatch.setattr(client.Client, "_get_conn_url", lambda _self: get_url())
            yield SimpleNamespace(get_url=get_url, connections=connections)

    @staticmethod
    async def _start_websocket_channel() -> FeishuChannel:
        channel = FeishuChannel(
            FeishuConfig(
                app_id="test-id",
                app_secret="test-secret",
                subscription_mode="websocket",
            )
        )
        with (
            patch.object(channel, "_refresh_token", AsyncMock()),
            patch.object(channel, "_ensure_bot_open_id", AsyncMock()),
        ):
            await channel.start()
        return channel

    async def test_stop_closes_the_websocket_connection(self, sdk):
        channel = await self._start_websocket_channel()
        thread = channel._lark_ws_thread
        try:
            async with asyncio.timeout(10):
                while not sdk.connections:
                    await asyncio.sleep(0.01)
        finally:
            await channel.stop()

        assert not thread.is_alive()
        async with asyncio.timeout(5):
            await sdk.connections[0].wait_closed()
        assert sdk.connections[0].close_code == 1000
        assert sdk.get_url.call_count == 1

    async def test_stop_during_a_failing_connect_does_not_reconnect(self, sdk):
        asked, answer = threading.Event(), threading.Event()

        def fail(*_args):
            asked.set()
            answer.wait(10)
            raise RuntimeError("offline test")

        sdk.get_url.side_effect = fail
        channel = await self._start_websocket_channel()
        thread = channel._lark_ws_thread
        connecting = await asyncio.to_thread(asked.wait, 10)

        # The request fails while the channel is stopping.
        asyncio.get_running_loop().call_later(0.1, answer.set)
        await channel.stop()

        assert connecting
        assert not thread.is_alive()
        assert sdk.get_url.call_count == 1


# ── Webhook signature bypass regression (issue #392) ──────────────


class _FakeFeishuRequest:
    """Minimal stand-in for aiohttp.web.Request for _handle_event tests."""

    def __init__(self, json_body, encrypt_key=None):
        self._body = json.dumps(json_body, indent=1).encode()
        self.headers = {}
        if encrypt_key:
            signed = f"1n{encrypt_key}".encode() + self._body
            self.headers = {
                "X-Lark-Request-Timestamp": "1",
                "X-Lark-Request-Nonce": "n",
                "X-Lark-Signature": hashlib.sha256(signed).hexdigest(),
            }

    async def read(self):
        return self._body

    async def json(self):
        return json.loads(self._body)


def _encrypted(event: dict, encrypt_key: str) -> dict:
    """The body Feishu sends for *event* when the app has an Encrypt Key."""
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    data = json.dumps(event).encode()
    pad = 16 - len(data) % 16
    key, iv = hashlib.sha256(encrypt_key.encode()).digest(), b"i" * 16
    aes = Cipher(algorithms.AES(key), modes.CBC(iv)).encryptor()
    blob = iv + aes.update(data + bytes([pad]) * pad) + aes.finalize()
    return {"encrypt": base64.b64encode(blob).decode()}


class TestFeishuWebhookSignatureBypass:
    """Regression tests for issue #392: when ``encrypt_key`` is configured,
    a plaintext POST (no ``encrypt`` field) must NOT reach the agent."""

    FORGED_V2_EVENT: ClassVar[dict] = {
        "schema": "2.0",
        "header": {"event_type": "im.message.receive_v1", "token": "any"},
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

    def _make_channel_with_encrypt_key(
        self, verification_token: str = ""
    ) -> FeishuChannel:
        config = FeishuConfig(
            app_id="id",
            app_secret="secret",
            encrypt_key="my-encrypt-key",
            verification_token=verification_token,
        )
        channel = FeishuChannel(config)
        channel._ws_event_queue = queue.Queue()
        channel._running = True
        channel._http_client = MagicMock()
        channel._access_token = "fake-token"
        channel._token_expires = 9999999999
        channel._on_message = AsyncMock()  # type: ignore[assignment]
        return channel

    def _make_channel_without_encrypt_key(
        self, verification_token: str = ""
    ) -> FeishuChannel:
        config = FeishuConfig(
            app_id="id", app_secret="secret", verification_token=verification_token
        )
        channel = FeishuChannel(config)
        channel._ws_event_queue = queue.Queue()
        channel._running = True
        channel._http_client = MagicMock()
        channel._access_token = "fake-token"
        channel._token_expires = 9999999999
        channel._on_message = AsyncMock()  # type: ignore[assignment]
        return channel

    async def _push(self, channel: FeishuChannel, *request):
        """Push an event, then let the consumer handle it if it was accepted."""
        resp = await channel._handle_event(_FakeFeishuRequest(*request))
        consumer = asyncio.create_task(channel._consume_ws_events())
        while not channel._ws_event_queue.empty():
            await asyncio.sleep(0)
        consumer.cancel()
        return resp

    async def test_plaintext_rejected_when_encrypt_key_configured(self):
        """Plaintext POST with no `encrypt` field → 403, agent not reached."""
        channel = self._make_channel_with_encrypt_key()
        resp = await self._push(channel, self.FORGED_V2_EVENT)
        assert resp.status == 403
        channel._on_message.assert_not_called()

    async def test_non_dict_body_rejected_when_encrypt_key_configured(self):
        """Defensive: a non-dict JSON body (list/str/etc.) → 403."""
        channel = self._make_channel_with_encrypt_key()
        for junk in ([1, 2, 3], "string-body", 42):
            resp = await self._push(channel, junk)
            assert resp.status == 403, f"body={junk!r} should be rejected"
        channel._on_message.assert_not_called()

    @pytest.mark.parametrize(
        ("event", "token", "signed_with", "status"),
        [
            (FORGED_V2_EVENT, "", "my-encrypt-key", 200),
            (FORGED_V2_EVENT, "any", "my-encrypt-key", 200),
            (FORGED_V2_EVENT, "other", "my-encrypt-key", 403),
            (FORGED_V2_EVENT, "", "other-key", 403),
            (FORGED_V2_EVENT, "", None, 403),
            # Feishu does not sign the URL check.
            ({"type": "url_verification", "challenge": "c"}, "", None, 200),
        ],
    )
    async def test_encrypted_body_needs_a_matching_signature_and_token(
        self, event, token, signed_with, status
    ):
        channel = self._make_channel_with_encrypt_key(token)
        body = _encrypted(event, "my-encrypt-key")
        resp = await self._push(channel, body, signed_with)
        assert resp.status == status
        if "challenge" in event:
            assert resp.text == '{"challenge": "c"}'
        elif status == 200:
            channel._on_message.assert_awaited_once_with(event["event"])
        if status != 200 or "challenge" in event:
            channel._on_message.assert_not_called()

    @pytest.mark.parametrize(
        ("configured", "sent", "status"),
        [("tok", "tok", 200), ("tok", "other", 403), ("", "", 403)],
        ids=["matching token", "wrong token", "nothing to check against"],
    )
    async def test_plaintext_needs_a_matching_verification_token(
        self, configured, sent, status
    ):
        """A shared webhook server serves the route even if start() refused
        the config, so the handler refuses too."""
        channel = self._make_channel_without_encrypt_key(configured)
        event = {
            **self.FORGED_V2_EVENT,
            "header": {**self.FORGED_V2_EVENT["header"], "token": sent},
        }
        resp = await self._push(channel, event)
        assert resp.status == status
        assert channel._on_message.await_count == (status == 200)
        challenge = {"type": "url_verification", "challenge": "c", "token": sent}
        resp = await channel._handle_event(_FakeFeishuRequest(challenge))
        assert resp.status == status
        assert (resp.text == '{"challenge": "c"}') == (status == 200)

    async def test_answers_before_the_download_and_keeps_the_order(self):
        """Feishu pushes an event again when the answer takes over 3 seconds."""
        channel = FeishuChannel(
            FeishuConfig(app_id="id", app_secret="secret", verification_token="any")
        )
        downloading, downloaded = asyncio.Event(), asyncio.Event()
        both_handled = asyncio.Event()
        handled = []

        async def on_message(event):
            message_id = event["message"]["message_id"]
            if message_id == "picture":
                downloading.set()
                await downloaded.wait()
            handled.append(message_id)
            if len(handled) == 2:
                both_handled.set()

        async def push(message_id):
            event = {"message": {"message_id": message_id}}
            request = _FakeFeishuRequest({**self.FORGED_V2_EVENT, "event": event})
            return (await channel._handle_event(request)).status

        async def refresh_token():
            # The start may still fail, so Feishu has to push it again.
            assert await push("early") == 503

        channel._on_message = on_message
        with (
            patch.object(channel, "_start_webhook_server", AsyncMock()),
            patch.object(channel, "_refresh_token", refresh_token),
            patch.object(channel, "_ensure_bot_open_id", AsyncMock()),
        ):
            await channel.start()
        async with asyncio.timeout(5):
            assert await push("picture") == 200
            assert await push("question") == 200
            await downloading.wait()
            downloaded.set()
            await both_handled.wait()
        assert handled == ["picture", "question"]
        await channel.stop()
        assert await push("late") == 503
