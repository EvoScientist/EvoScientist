"""Tests for Slack channel implementation."""

import importlib.util
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from EvoScientist.channels.base import ChannelError
from EvoScientist.channels.slack.channel import SlackChannel, SlackConfig


class TestSlackChannel:
    async def test_start_raises_without_bot_token(self):
        config = SlackConfig(bot_token="", app_token="xapp-test")
        channel = SlackChannel(config)
        with pytest.raises(ChannelError, match="bot token"):
            await channel.start()

    async def test_start_raises_without_app_token(self):
        config = SlackConfig(bot_token="xoxb-test", app_token="")
        channel = SlackChannel(config)
        with pytest.raises(ChannelError, match="app token"):
            await channel.start()

    async def test_stop_when_not_running(self):
        config = SlackConfig(bot_token="xoxb-test", app_token="xapp-test")
        channel = SlackChannel(config)
        await channel.stop()

    async def test_send_returns_false_without_client(self):
        from EvoScientist.channels.base import OutboundMessage

        config = SlackConfig(bot_token="xoxb-test", app_token="xapp-test")
        channel = SlackChannel(config)
        msg = OutboundMessage(
            channel="slack",
            chat_id="C123",
            content="hello",
            metadata={"chat_id": "C123"},
        )
        result = await channel.send(msg)
        assert result is False


class TestSlackChannelRegistration:
    def test_slack_registered(self):
        from EvoScientist.channels.channel_manager import available_channels

        channels = available_channels()
        assert "slack" in channels


@pytest.mark.skipif(
    importlib.util.find_spec("slack_sdk") is None,
    reason="slack-sdk not installed",
)
class TestSlackRetryErrorExtraction:
    """Test Slack-specific status code and SDK error code extraction."""

    @pytest.mark.parametrize("error_code", ["invalid_auth", "token_expired"])
    def test_extract_slack_auth_error_not_retryable(self, error_code):
        from slack_sdk.errors import SlackApiError
        from slack_sdk.web.slack_response import SlackResponse

        ch = SlackChannel(SlackConfig(bot_token="xoxb-test", app_token="xapp-test"))
        resp = SlackResponse(
            client=None,
            http_verb="POST",
            api_url="https://slack.com/api/chat.postMessage",
            req_args={},
            data={"ok": False, "error": error_code},
            headers={},
            status_code=200,
        )
        exc = SlackApiError("The request to the Slack API failed.", response=resp)
        assert ch._extract_sdk_error_code(exc) == error_code
        assert ch._extract_retry_after(exc) is None

    def test_extract_slack_status_code_401_not_retryable(self):
        from slack_sdk.errors import SlackApiError
        from slack_sdk.web.slack_response import SlackResponse

        ch = SlackChannel(SlackConfig(bot_token="xoxb-test", app_token="xapp-test"))
        resp = SlackResponse(
            client=None,
            http_verb="POST",
            api_url="https://slack.com/api/chat.postMessage",
            req_args={},
            data={"ok": False, "error": "unknown_custom"},
            headers={},
            status_code=401,
        )
        exc = SlackApiError("Unauthorized", response=resp)
        assert ch._extract_status_code(exc) == 401
        assert ch._extract_retry_after(exc) is None

    def test_extract_slack_status_code_500_is_retryable(self):
        from slack_sdk.errors import SlackApiError
        from slack_sdk.web.slack_response import SlackResponse

        ch = SlackChannel(SlackConfig(bot_token="xoxb-test", app_token="xapp-test"))
        resp = SlackResponse(
            client=None,
            http_verb="POST",
            api_url="https://slack.com/api/chat.postMessage",
            req_args={},
            data={"ok": False, "error": "internal_error"},
            headers={},
            status_code=500,
        )
        exc = SlackApiError("Internal Server Error", response=resp)
        assert ch._extract_status_code(exc) == 500
        assert ch._extract_retry_after(exc) == 1.0

    def test_slack_channel_fallback_to_httpx(self):
        import httpx

        ch = SlackChannel(SlackConfig(bot_token="xoxb-test", app_token="xapp-test"))
        exc = httpx.HTTPStatusError(
            "unauthorized",
            request=httpx.Request("POST", "https://example.invalid"),
            response=httpx.Response(401),
        )
        assert ch._extract_status_code(exc) == 401
        assert ch._extract_retry_after(exc) is None

    def test_slack_ratelimited_uses_retry_after_header(self):
        from slack_sdk.errors import SlackApiError
        from slack_sdk.web.slack_response import SlackResponse

        ch = SlackChannel(SlackConfig(bot_token="xoxb-test", app_token="xapp-test"))
        resp = SlackResponse(
            client=None,
            http_verb="POST",
            api_url="https://slack.com/api/chat.postMessage",
            req_args={},
            data={"ok": False, "error": "ratelimited"},
            headers={"Retry-After": "30"},
            status_code=429,
        )
        exc = SlackApiError("ratelimited", response=resp)
        assert ch._extract_retry_delay(exc) == 30.0
        assert ch._extract_retry_after(exc) == 30.0

    def test_slack_malformed_retry_after_falls_through(self):
        from slack_sdk.errors import SlackApiError
        from slack_sdk.web.slack_response import SlackResponse

        ch = SlackChannel(SlackConfig(bot_token="xoxb-test", app_token="xapp-test"))
        resp = SlackResponse(
            client=None,
            http_verb="POST",
            api_url="https://slack.com/api/chat.postMessage",
            req_args={},
            data={"ok": False, "error": "ratelimited"},
            headers={"Retry-After": "soon"},
            status_code=429,
        )
        exc = SlackApiError("ratelimited", response=resp)
        assert ch._extract_retry_delay(exc) is None
        assert ch._extract_retry_after(exc) == ch._rate_limit_delay


@pytest.mark.skipif(
    importlib.util.find_spec("slack_sdk") is None
    or importlib.util.find_spec("aiohttp") is None,
    reason="slack_sdk or aiohttp not installed",
)
@pytest.mark.parametrize(
    "event_types", [("message", "app_mention"), ("app_mention", "message")]
)
async def test_channel_mention_is_answered_once_in_either_event_order(
    monkeypatch, event_types
):
    web_client = AsyncMock()
    web_client.auth_test.return_value = {"user_id": "UBOT"}
    socket_client = AsyncMock(socket_mode_request_listeners=[])
    monkeypatch.setattr(
        "slack_sdk.web.async_client.AsyncWebClient", lambda **_: web_client
    )
    monkeypatch.setattr(
        "slack_sdk.socket_mode.aiohttp.SocketModeClient", lambda **_: socket_client
    )
    channel = SlackChannel(SlackConfig(bot_token="xoxb-test", app_token="xapp-test"))
    await channel.start()

    async def deliver(event_type, ts, text):
        event = {"type": event_type, "ts": ts, "text": text, "user": "U1"}
        event |= {"channel": "C1", "channel_type": "channel"}
        request = SimpleNamespace(
            type="events_api", envelope_id=ts, payload={"event": event}
        )
        for listener in socket_client.socket_mode_request_listeners:
            await listener(socket_client, request)

    await deliver("message", "1.0", "<@UOTHER> not for the bot")
    for event_type in event_types:
        await deliver(event_type, "2.0", "<@UBOT> plot the loss")
    await deliver("app_mention", "3.0", "<@UBOT> next")

    received = channel.receive()
    assert (await anext(received)).content == "plot the loss"
    assert (await anext(received)).content == "next"
    await channel.stop()


@pytest.mark.skipif(
    importlib.util.find_spec("slack_sdk") is None
    or importlib.util.find_spec("aiohttp") is None,
    reason="slack_sdk or aiohttp not installed",
)
class TestSlackRetryWithRawClientResponse:
    """slack_sdk wraps the raw aiohttp response in SlackApiError when a
    JSON-declared body fails to parse; the retry path must survive that."""

    async def test_malformed_json_body_is_retried_and_surfaces_sdk_error(
        self, monkeypatch
    ):
        import aiohttp
        from aiohttp import web
        from slack_sdk.errors import SlackApiError
        from slack_sdk.web.async_client import AsyncWebClient

        from EvoScientist.channels.retry import RetryConfig

        for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            monkeypatch.delenv(var, raising=False)

        calls = 0

        async def handler(request):
            nonlocal calls
            calls += 1
            return web.Response(
                status=200, text="<<not json>>", content_type="application/json"
            )

        app = web.Application()
        app.router.add_post("/api/chat.postMessage", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            port = runner.addresses[0][1]
            client = AsyncWebClient(
                token="xoxb-test",
                base_url=f"http://127.0.0.1:{port}/api/",
                retry_handlers=[],
            )
            ch = SlackChannel(SlackConfig(bot_token="xoxb-test", app_token="xapp-test"))
            ch._retry_config = RetryConfig(
                attempts=3, min_delay_s=0.01, max_delay_s=0.02, jitter=0.0
            )
            with pytest.raises(SlackApiError) as excinfo:
                await ch._send_with_retry(
                    lambda: client.chat_postMessage(channel="C1", text="hi")
                )
            assert isinstance(excinfo.value.response, aiohttp.ClientResponse)
            assert calls == 3
        finally:
            await runner.cleanup()


@pytest.mark.skipif(
    importlib.util.find_spec("slack_sdk") is None
    or importlib.util.find_spec("aiohttp") is None,
    reason="slack_sdk or aiohttp not installed",
)
class TestSlackMessageSubtypes:
    @staticmethod
    async def _start(monkeypatch, config=None):
        web_client = AsyncMock()
        web_client.auth_test.return_value = {"user_id": "UBOT"}
        socket_client = AsyncMock(socket_mode_request_listeners=[])
        monkeypatch.setattr(
            "slack_sdk.web.async_client.AsyncWebClient", lambda **_: web_client
        )
        monkeypatch.setattr(
            "slack_sdk.socket_mode.aiohttp.SocketModeClient", lambda **_: socket_client
        )
        channel = SlackChannel(
            config or SlackConfig(bot_token="xoxb-test", app_token="xapp-test")
        )
        await channel.start()
        return channel, socket_client

    @staticmethod
    async def _deliver(socket_client, event):
        request = SimpleNamespace(
            type="events_api", envelope_id=event["ts"], payload={"event": event}
        )
        for listener in socket_client.socket_mode_request_listeners:
            await listener(socket_client, request)

    async def test_dm_file_share_is_queued_with_text_and_file(self, monkeypatch):
        channel, socket_client = await self._start(monkeypatch)
        channel._download_attachment = AsyncMock(
            return_value=("/tmp/doc.pdf", "[file: /tmp/doc.pdf]")
        )
        await self._deliver(
            socket_client,
            {
                "type": "message",
                "subtype": "file_share",
                "channel_type": "im",
                "channel": "D1",
                "user": "U1",
                "ts": "1.0",
                "text": "summarize this",
                "files": [
                    {
                        "id": "F1",
                        "name": "doc.pdf",
                        "size": 10,
                        "url_private_download": "https://files.slack.com/doc",
                    }
                ],
            },
        )
        msg = await anext(channel.receive())
        assert msg.content.splitlines() == [
            "summarize this",
            "[file: /tmp/doc.pdf]",
        ]
        assert msg.media == ["/tmp/doc.pdf"]
        channel._download_attachment.assert_awaited_once()
        await channel.stop()

    async def test_disallowed_dm_sender_is_dropped_before_download(self, monkeypatch):
        config = SlackConfig(
            bot_token="xoxb-test",
            app_token="xapp-test",
            allowed_senders={"UOK"},
            dm_policy="allowlist",
        )
        channel, socket_client = await self._start(monkeypatch, config)
        channel._download_attachment = AsyncMock()
        await self._deliver(
            socket_client,
            {
                "type": "message",
                "subtype": "file_share",
                "channel_type": "im",
                "channel": "D1",
                "user": "UOTHER",
                "ts": "2.0",
                "text": "hi",
                "files": [
                    {
                        "id": "F1",
                        "name": "secret.pdf",
                        "size": 10,
                        "url_private_download": "https://files.slack.com/secret",
                    }
                ],
            },
        )
        channel._download_attachment.assert_not_awaited()
        assert channel._queue.empty()
        await channel.stop()

    @pytest.mark.parametrize(
        ("require_mention", "expect_queued"),
        [("group", False), ("off", True)],
    )
    async def test_channel_file_share_follows_require_mention(
        self, monkeypatch, require_mention, expect_queued
    ):
        config = SlackConfig(
            bot_token="xoxb-test",
            app_token="xapp-test",
            require_mention=require_mention,
        )
        channel, socket_client = await self._start(monkeypatch, config)
        channel._download_attachment = AsyncMock(return_value=(None, None))
        await self._deliver(
            socket_client,
            {
                "type": "message",
                "subtype": "file_share",
                "channel_type": "channel",
                "channel": "C1",
                "user": "U1",
                "ts": "3.0",
                "text": "file in channel",
                "files": [
                    {
                        "id": "F1",
                        "name": "doc.pdf",
                        "size": 10,
                        "url_private_download": "https://files.slack.com/doc",
                    }
                ],
            },
        )
        assert channel._queue.empty() is not expect_queued
        await channel.stop()
