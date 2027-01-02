"""Tests for Slack channel implementation."""

import asyncio
import gc
import importlib.util
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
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


PROXY = "http://proxy.example:3128"


@pytest.fixture
async def slack(monkeypatch, tmp_path):
    """A started channel on stand-ins for the two slack_sdk clients."""
    pytest.importorskip("aiohttp")
    pytest.importorskip("slack_sdk")
    web_client = AsyncMock()
    web_client.auth_test.return_value = {"user_id": "UBOT"}
    socket_client = AsyncMock(socket_mode_request_listeners=[])
    client_options = []

    def stand_in(client):
        return lambda **options: client_options.append(options) or client

    monkeypatch.setattr(
        "slack_sdk.web.async_client.AsyncWebClient", stand_in(web_client)
    )
    monkeypatch.setattr(
        "slack_sdk.socket_mode.aiohttp.SocketModeClient", stand_in(socket_client)
    )
    channel = SlackChannel(
        SlackConfig(bot_token="xoxb-test", app_token="xapp-test", proxy=PROXY)
    )
    channel.set_media_dir(tmp_path)
    await channel.start()

    async def deliver(event_type, ts, text, **fields):
        event = {"type": event_type, "ts": ts, "text": text, "user": "U1"}
        event |= {"channel": "C1", "channel_type": "channel"} | fields
        request = SimpleNamespace(
            type="events_api", envelope_id=ts, payload={"event": event}
        )
        for listener in socket_client.socket_mode_request_listeners:
            await listener(socket_client, request)

    yield SimpleNamespace(
        channel=channel,
        web_client=web_client,
        client_options=client_options,
        deliver=deliver,
        received=channel.receive(),
    )
    await channel.stop()


@pytest.mark.parametrize(
    "event_types", [("message", "app_mention"), ("app_mention", "message")]
)
async def test_channel_mention_is_answered_once_in_either_event_order(
    slack, event_types
):
    await slack.deliver("message", "1.0", "<@UOTHER> not for the bot")
    for event_type in event_types:
        await slack.deliver(event_type, "2.0", "<@UBOT> plot the loss")
    await slack.deliver("app_mention", "3.0", "<@UBOT> next")

    assert (await anext(slack.received)).content == "plot the loss"
    assert (await anext(slack.received)).content == "next"


async def test_only_files_stored_on_slack_are_downloaded(slack, monkeypatch):
    requested = []

    def respond(request):
        requested.append((str(request.url), request.headers.get("Authorization")))
        return httpx.Response(200, content=b"png")

    client = partial(httpx.AsyncClient, transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **_: client())
    upload = "https://files.slack.com/files-pri/T1-F1/plot.png"
    link = "https://files.slack.com.example.org/d/F2"
    files = [
        {
            "id": "F1",
            # Windows refuses each of these in a name.
            "name": 'a/b\\c:d*e?f"g<h>i|j\nk.png',
            "url_private": "https://files.slack.com/files-pri/T1-F1/view",
            "url_private_download": upload,
        },
        {"id": "F2", "name": "notes", "url_private": link},
        # Shared through Slack Connect: no name and no address.
        {"id": "F3", "name": None, "file_access": "check_file_info"},
    ]
    await slack.deliver("app_mention", "1.0", "<@UBOT> compare", files=files)

    message = await anext(slack.received)
    [saved] = map(Path, message.media)
    assert saved.name == "slack_F1_a_b_c_d_e_f_g_h_i_j_k.png"
    assert saved.read_bytes() == b"png"
    assert f"notes - not downloaded: {link}" in message.content
    assert "unknown - not downloaded: no link" in message.content
    assert requested == [(upload, "Bearer xoxb-test")]


async def test_editing_a_mention_does_not_answer_it_again(slack):
    # Dedup no longer knows the post, as after a restart.
    await slack.deliver("app_mention", "1.0", "<@UBOT> plot it", edited={"ts": "2.0"})
    await slack.deliver("app_mention", "3.0", "<@UBOT> next")

    assert (await anext(slack.received)).content == "next"


async def test_proxy_carries_both_slack_connections(slack):
    assert [options.get("proxy") for options in slack.client_options] == [PROXY] * 2


@pytest.mark.parametrize("ticks", [1, 50], ids=["quick turn", "long turn"])
async def test_typing_hint_is_posted_once_and_deleted(slack, monkeypatch, ticks):
    # A hint that repeats would do so at once.
    monkeypatch.setattr(slack.channel._typing_manager, "_interval", 0)
    posted, shown = [], set()

    async def post(*, channel, text):
        posted.append((channel, text))
        ts = f"9.{len(posted)}"
        shown.add((channel, ts))
        # Slack shows a post before the client has its answer.
        for _ in range(5):
            await asyncio.sleep(0)
        return {"ts": ts}

    slack.web_client.chat_postMessage.side_effect = post
    slack.web_client.chat_delete.side_effect = lambda *, channel, ts: shown.remove(
        (channel, ts)
    )

    # Two messages in one chat and one in another, at the same time; then again.
    for hook in (slack.channel.start_typing, slack.channel.stop_typing) * 2:
        for chat_id in ("C1", "C1", "D1"):
            await hook(chat_id)
            for _ in range(ticks):
                await asyncio.sleep(0)

    assert sorted(posted) == [("C1", "\u2026")] * 2 + [("D1", "\u2026")] * 2
    assert not shown


async def no_answer(**_):
    await asyncio.Event().wait()


@pytest.mark.parametrize("method", ["chat_postMessage", "chat_delete"])
@pytest.mark.parametrize(
    "answer", [RuntimeError("refused"), no_answer], ids=["refused", "no answer"]
)
async def test_failed_typing_hint_does_not_hold_the_turn(
    slack, monkeypatch, method, answer
):
    unhandled = []
    asyncio.get_running_loop().set_exception_handler(
        lambda _, context: unhandled.append(context)
    )
    call = getattr(slack.web_client, method)
    call.side_effect = answer
    with monkeypatch.context() as patch:
        patch.setattr("EvoScientist.channels.slack.channel._HINT_TIMEOUT", 0.1)
        await slack.channel.start_typing("C1")
        await slack.channel.stop_typing("C1")

    # The chat's next hint works again.
    call.side_effect = None
    slack.web_client.chat_postMessage.return_value = {"ts": "2.0"}
    await slack.channel.start_typing("C1")
    await slack.channel.stop_typing("C1")
    slack.web_client.chat_delete.assert_awaited_with(channel="C1", ts="2.0")
    # asyncio reports a failure that nobody handled once its task is collected.
    gc.collect()
    assert not unhandled


@pytest.mark.parametrize("late", ["chat_postMessage", "chat_delete"])
async def test_typing_hint_goes_however_late_slack_answers(slack, monkeypatch, late):
    monkeypatch.setattr("EvoScientist.channels.slack.channel._HINT_TIMEOUT", 0)
    answer, answered = asyncio.Event(), []

    def reply(method):
        async def call(**_):
            if method == late:
                await answer.wait()
            answered.append(method)
            return {"ts": "1.0"}

        return call

    for method in ("chat_postMessage", "chat_delete"):
        getattr(slack.web_client, method).side_effect = reply(method)
    await slack.channel.start_typing("C1")
    await slack.channel.stop_typing("C1")
    assert late not in answered

    answer.set()
    for _ in range(10):
        await asyncio.sleep(0)
    assert answered == ["chat_postMessage", "chat_delete"]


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

    @pytest.mark.parametrize(
        ("chat", "sender", "settings", "queued"),
        [
            (
                "D1",
                "U1",
                {"allowed_senders": {"U1"}, "allowed_channels": {"D1"}},
                True,
            ),
            ("D1", "U1", {"allowed_senders": {"UOK"}}, False),
            ("D1", "U1", {"allowed_senders": {"UOK"}, "dm_policy": "open"}, True),
            ("C1", "U1", {}, False),
            ("C1", "U1", {"require_mention": "off"}, True),
            (
                "C1",
                "U1",
                {"require_mention": "off", "allowed_channels": {"COK"}},
                False,
            ),
            (
                "C1",
                "U1",
                {
                    "require_mention": "off",
                    "allowed_senders": {"UOK"},
                    "dm_policy": "open",
                },
                False,
            ),
            ("C1", "UBOT", {"require_mention": "off"}, False),
        ],
    )
    async def test_file_is_downloaded_only_when_the_message_is_queued(
        self, monkeypatch, chat, sender, settings, queued
    ):
        config = SlackConfig(bot_token="xoxb-test", app_token="xapp-test", **settings)
        channel, socket_client = await self._start(monkeypatch, config)
        channel._download_attachment = AsyncMock(return_value=(None, None))
        await self._deliver(
            socket_client,
            {
                "type": "message",
                "subtype": "file_share",
                "channel_type": "im" if chat == "D1" else "channel",
                "channel": chat,
                "user": sender,
                "ts": "2.0",
                "text": "a file, no mention",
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
        assert channel._queue.empty() is not queued
        assert channel._download_attachment.await_count == int(queued)
        await channel.stop()

    @pytest.mark.parametrize(
        "event_types", [("message", "app_mention"), ("app_mention", "message")]
    )
    async def test_mentioned_file_is_downloaded_once_for_both_events(
        self, monkeypatch, event_types
    ):
        config = SlackConfig(
            bot_token="xoxb-test", app_token="xapp-test", require_mention="off"
        )
        channel, socket_client = await self._start(monkeypatch, config)
        channel._download_attachment = AsyncMock(return_value=(None, None))
        for event_type in event_types:
            await self._deliver(
                socket_client,
                {
                    "type": event_type,
                    "subtype": "file_share" if event_type == "message" else None,
                    "channel_type": "channel",
                    "channel": "C1",
                    "user": "U1",
                    "ts": "4.0",
                    "text": "<@UBOT> look",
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
        assert channel._download_attachment.await_count == 1
        assert channel._queue.qsize() == 1
        await channel.stop()
