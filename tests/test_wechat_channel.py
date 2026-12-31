"""Tests for WeChat channel implementation."""

import asyncio
import hashlib
import time
import xml.etree.ElementTree as ET
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from EvoScientist.channels.base import ChannelError, OutboundMessage
from EvoScientist.channels.wechat.channel import (
    WeChatChannel,
    WeChatMPConfig,
    WeComConfig,
    _strip_markdown,
)
from EvoScientist.channels.wechat.crypto import (
    WeChatCrypto,
    _pkcs7_pad,
    _pkcs7_unpad,
    parse_xml,
)


@pytest.fixture
def mp_channel():
    """An Official Account channel that is ready to send, with the API mocked."""
    channel = WeChatChannel(WeChatMPConfig(), backend="wechatmp")
    channel._http_client = MagicMock()
    channel._access_token = "token"
    channel._token_expires = float("inf")
    channel._post_api = AsyncMock()  # type: ignore[method-assign]
    return channel


# ── Channel init / lifecycle tests ────────────────────────────────


class TestWeChatChannelInit:
    async def test_start_refuses_without_an_aes_package(self):
        config = WeComConfig(
            corp_id="c", agent_id="1", secret="s", token="t", encoding_aes_key="a" * 43
        )
        channel = WeChatChannel(config, backend="wecom")
        with (
            patch("EvoScientist.channels.wechat.crypto._HAS_PYCRYPTO", False),
            patch.dict("sys.modules", {"pyaes": None}),
            pytest.raises(ChannelError, match="pip install pycryptodome"),
        ):
            await channel.start()
        # The refused channel must not confirm its callback URL either.
        plain = hashlib.sha1("".join(sorted(["t", "1", "n"])).encode()).hexdigest()
        query = {"signature": plain, "timestamp": "1", "nonce": "n", "echostr": "e"}
        resp = await channel._handle_verify(_FakeWeChatRequest("", query=query))
        assert resp.status == 403

    async def test_start_raises_without_corp_id(self):
        config = WeComConfig(corp_id="", agent_id="1", secret="s")
        channel = WeChatChannel(config, backend="wecom")
        with pytest.raises(ChannelError, match="corp_id"):
            await channel.start()

    async def test_start_raises_without_secret(self):
        config = WeComConfig(corp_id="corp", agent_id="1", secret="")
        channel = WeChatChannel(config, backend="wecom")
        with pytest.raises(ChannelError, match="secret"):
            await channel.start()

    async def test_start_raises_without_agent_id(self):
        config = WeComConfig(corp_id="corp", agent_id="", secret="s")
        channel = WeChatChannel(config, backend="wecom")
        with pytest.raises(ChannelError, match="agent_id"):
            await channel.start()

    async def test_start_raises_mp_without_app_id(self):
        config = WeChatMPConfig(app_id="", app_secret="s")
        channel = WeChatChannel(config, backend="wechatmp")
        with pytest.raises(ChannelError, match="app_id"):
            await channel.start()

    @pytest.mark.parametrize(
        ("backend", "config", "setting"),
        [
            (
                "wecom",
                WeComConfig(corp_id="c", agent_id="1", secret="s"),
                "wechat_wecom_token",
            ),
            (
                "wechatmp",
                WeChatMPConfig(app_id="a", app_secret="s"),
                "wechat_mp_token",
            ),
        ],
    )
    @pytest.mark.parametrize("keys", [{}, {"token": "t"}, {"encoding_aes_key": "k"}])
    async def test_start_refuses_unverifiable_messages(
        self, backend, config, setting, keys
    ):
        channel = WeChatChannel(replace(config, **keys), backend=backend)
        with pytest.raises(ChannelError, match=f"config set {setting}"):
            await channel.start()

    async def test_start_refuses_a_mistyped_aes_key(self):
        config = WeComConfig(
            corp_id="c", agent_id="1", secret="s", token="t", encoding_aes_key="a" * 42
        )
        channel = WeChatChannel(config, backend="wecom")
        with pytest.raises(ChannelError, match="must be 43 characters long, not 42"):
            await channel.start()

    async def test_stop_when_not_running(self):
        config = WeComConfig(corp_id="c", agent_id="1", secret="s")
        channel = WeChatChannel(config, backend="wecom")
        await channel.stop()  # Should not raise

    async def test_send_returns_false_without_client(self):
        config = WeComConfig(corp_id="c", agent_id="1", secret="s")
        channel = WeChatChannel(config, backend="wecom")
        msg = OutboundMessage(
            channel="wechat",
            chat_id="user1",
            content="hello",
            metadata={"chat_id": "user1"},
        )
        result = await channel.send(msg)
        assert result is False

    async def test_send_skips_text_that_strips_to_nothing(self, mp_channel):
        for content in ("```python\n```", "```python\nprint(1)\n```"):
            msg = OutboundMessage(channel="wechat", chat_id="openid", content=content)
            assert await mp_channel.send(msg) is True
        mp_channel._post_api.assert_awaited_once()
        assert mp_channel._post_api.await_args.args[1]["text"]["content"] == "print(1)"

    async def test_send_media_skips_caption_that_strips_to_nothing(self, mp_channel):
        mp_channel._upload_media = AsyncMock(return_value="media")  # type: ignore[method-assign]

        assert await mp_channel.send_media("openid", "a.png", "```python\n```") is True
        mp_channel._post_api.assert_awaited_once()

        mp_channel._post_api.reset_mock()
        assert await mp_channel.send_media("openid", "a.png", "**look**") is True
        assert mp_channel._post_api.await_count == 2
        assert mp_channel._post_api.await_args.args[1]["text"]["content"] == "look"


# ── Markdown stripping tests ──────────────────────────────────────


class TestStripMarkdown:
    @pytest.mark.parametrize(
        ("text", "expected", "strip"),
        [
            pytest.param("hello world", "hello world", False, id="plain"),
            pytest.param("**bold**", "bold", False, id="bold"),
            pytest.param("_italic_", "italic", False, id="italic"),
            pytest.param("`code`", "code", False, id="code"),
            pytest.param(
                "[text](https://example.com)",
                "text(https://example.com)",
                False,
                id="link",
            ),
            pytest.param("## Title", "Title", True, id="heading"),
            pytest.param("- item1\n- item2", "• item1\n• item2", False, id="list"),
            pytest.param("~~deleted~~", "deleted", False, id="strikethrough"),
        ],
    )
    def test_strip_markdown_converts_each_rule(self, text, expected, strip):
        result = _strip_markdown(text)
        assert (result.strip() if strip else result) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("Run:\n```sh\nls\n```  \nok", "Run:\nls\nok", id="language"),
            pytest.param("```\n  a()\nb()  \n```", "  a()\nb()  ", id="spaces"),
            pytest.param(
                "1. Do:\n   ```py\n     x\n   ```", "1. Do:\n     x", id="list"
            ),
            pytest.param('```py\nf("```")\n```', 'f("```")', id="backticks"),
            pytest.param("```py\nx\n````\n```sh\nls\n```", "x\nls", id="longer"),
            pytest.param("````md\n```\nx\n````", "```\nx", id="shorter"),
            pytest.param("```py\nx```\n```sh\nls\n```", "x\nls", id="closer-on-code"),
            pytest.param(
                "```py\r\nx\r\n```  \r\nok\r\n```sh\r\nls\r\n```\r\n",
                "x\r\nok\r\nls\r\n",
                id="crlf",
            ),
            pytest.param("Run ```py\nx\n```\nok", "Run x\nok", id="mid-line"),
            pytest.param(
                "Run ``` make ```\n  ```ls``` ok\n```sh\npwd\n```",
                "Run make\n  ls ok\npwd",
                id="one-line",
            ),
        ],
    )
    def test_strip_markdown_removes_code_fences(self, text, expected):
        assert _strip_markdown(text) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param(
                "**Run** `a**2` or `f(_b_)`:\n```sh\n# a\n- b\n```\n- ok",
                "Run a**2 or f(_b_):\n# a\n- b\n• ok",
                id="fence",
            ),
            pytest.param(
                "Run ```a**2 + b**2```", "Run a**2 + b**2", id="one-line-fence"
            ),
            pytest.param("- `a**2 + b**2`", "• a**2 + b**2", id="inline"),
            pytest.param("``a `_b_` ``", "a `_b_` ", id="double-backtick"),
            pytest.param(
                "The ` key\n- **Run** `f(_a_)`",
                "The ` key\n• Run f(_a_)",
                id="stray-backtick",
            ),
            pytest.param(
                "The ` key: ```f(_a_)``` or `f(_b_)`",
                "The ` key: f(_a_) or f(_b_)",
                id="stray-backtick-before-fence",
            ),
        ],
    )
    async def test_send_keeps_code_unchanged(self, mp_channel, text, expected):
        msg = OutboundMessage(channel="wechat", chat_id="openid", content=text)
        assert await mp_channel.send(msg) is True
        assert mp_channel._post_api.await_args.args[1]["text"]["content"] == expected


# ── XML parsing tests ─────────────────────────────────────────────


class TestParseXml:
    def test_basic_text_message(self):
        xml = (
            "<xml>"
            "<MsgType><![CDATA[text]]></MsgType>"
            "<Content><![CDATA[hello]]></Content>"
            "<FromUserName><![CDATA[user123]]></FromUserName>"
            "<ToUserName><![CDATA[bot]]></ToUserName>"
            "<MsgId>1234</MsgId>"
            "<CreateTime>1700000000</CreateTime>"
            "</xml>"
        )
        data = parse_xml(xml)
        assert data["MsgType"] == "text"
        assert data["Content"] == "hello"
        assert data["FromUserName"] == "user123"
        assert data["MsgId"] == "1234"


# ── Crypto tests ──────────────────────────────────────────────────


class TestPKCS7:
    def test_pad_unpad_roundtrip(self):
        data = b"hello"
        padded = _pkcs7_pad(data)
        assert len(padded) % 32 == 0
        assert _pkcs7_unpad(padded) == data

    def test_pad_block_aligned(self):
        data = b"x" * 32
        padded = _pkcs7_pad(data)
        assert len(padded) == 64  # full padding block added
        assert _pkcs7_unpad(padded) == data


class TestWeChatCrypto:
    """Test the encryption/decryption roundtrip.

    Uses a deterministic 43-char EncodingAESKey.
    """

    # Skip encryption tests when no crypto backend is available
    _has_crypto = False
    try:
        from Crypto.Cipher import AES as _aes

        _has_crypto = True
    except ImportError:
        try:
            import pyaes as _pyaes

            _has_crypto = True
        except ImportError:
            pass
    pytestmark = pytest.mark.skipif(
        not _has_crypto,
        reason="pycryptodome or pyaes required for encryption tests",
    )

    @pytest.fixture
    def crypto(self):
        # 43 base64 chars → 32 bytes AES key
        key = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFG"
        return WeChatCrypto(
            token="test_token",
            encoding_aes_key=key,
            app_id="wx_test_app",
        )

    def test_encrypt_decrypt_roundtrip(self, crypto):
        msg = "<xml><Content>Hello WeChat!</Content></xml>"
        encrypted = crypto.encrypt(msg)
        decrypted, app_id = crypto.decrypt(encrypted)
        assert decrypted == msg
        assert app_id == "wx_test_app"

    def test_verify_signature(self, crypto):
        timestamp = "1609459200"
        nonce = "abc123"
        parts = sorted([crypto.token, timestamp, nonce])
        expected = hashlib.sha1("".join(parts).encode()).hexdigest()
        assert crypto.verify_signature(expected, timestamp, nonce)
        assert not crypto.verify_signature("wrong", timestamp, nonce)

    def test_verify_signature_with_encrypt(self, crypto):
        timestamp = "1609459200"
        nonce = "abc123"
        encrypt = "some_encrypted_data"
        parts = sorted([crypto.token, timestamp, nonce, encrypt])
        expected = hashlib.sha1("".join(parts).encode()).hexdigest()
        assert crypto.verify_signature(expected, timestamp, nonce, encrypt)

    def test_generate_signature(self, crypto):
        encrypt = "test_encrypted"
        timestamp = "1609459200"
        nonce = "abc"
        sig = crypto.generate_signature(encrypt, timestamp, nonce)
        parts = sorted([crypto.token, timestamp, nonce, encrypt])
        expected = hashlib.sha1("".join(parts).encode()).hexdigest()
        assert sig == expected

    def test_wrap_encrypted_reply(self, crypto):
        msg = "<xml><Content>Reply</Content></xml>"
        xml_reply = crypto.wrap_encrypted_reply(msg)
        assert "<Encrypt>" in xml_reply
        assert "<MsgSignature>" in xml_reply
        assert "<TimeStamp>" in xml_reply
        assert "<Nonce>" in xml_reply

        # Parse and verify the encrypted content decrypts back
        root = ET.fromstring(xml_reply)
        encrypt = root.find("Encrypt").text
        decrypted, _app_id = crypto.decrypt(encrypt)
        assert decrypted == msg


# ── Message processing tests ──────────────────────────────────────


class TestMessageProcessing:
    """Test the _process_message method with various XML payloads."""

    def _make_channel(self):
        config = WeComConfig(
            corp_id="corp",
            agent_id="1",
            secret="s",
        )
        return WeChatChannel(config, backend="wecom")

    async def test_text_message_queued(self):
        channel = self._make_channel()

        await channel._process_message(
            {
                "MsgType": "text",
                "Content": "Hello!",
                "FromUserName": "user1",
                "ToUserName": "bot",
                "MsgId": "100",
                "CreateTime": str(int(time.time())),
            }
        )
        # Check message was enqueued
        assert not channel._queue.empty()
        msg = await asyncio.wait_for(channel._queue.get(), timeout=1.0)
        assert msg.content == "Hello!"
        assert msg.sender_id == "user1"
        assert msg.channel == "wechat"

    async def test_location_message(self):
        channel = self._make_channel()

        await channel._process_message(
            {
                "MsgType": "location",
                "Location_X": "39.9",
                "Location_Y": "116.4",
                "Label": "Beijing",
                "FromUserName": "user1",
                "ToUserName": "bot",
                "MsgId": "101",
                "CreateTime": str(int(time.time())),
            }
        )
        msg = await asyncio.wait_for(channel._queue.get(), timeout=1.0)
        assert "Beijing" in msg.content
        assert "39.9" in msg.content

    async def test_voice_recognition(self):
        channel = self._make_channel()

        await channel._process_message(
            {
                "MsgType": "voice",
                "Recognition": "你好世界",
                "FromUserName": "user1",
                "ToUserName": "bot",
                "MsgId": "102",
                "CreateTime": str(int(time.time())),
            }
        )
        msg = await asyncio.wait_for(channel._queue.get(), timeout=1.0)
        assert "你好世界" in msg.content

    async def test_link_message(self):
        channel = self._make_channel()

        await channel._process_message(
            {
                "MsgType": "link",
                "Title": "Test Link",
                "Description": "A description",
                "Url": "https://example.com",
                "FromUserName": "user1",
                "ToUserName": "bot",
                "MsgId": "103",
                "CreateTime": str(int(time.time())),
            }
        )
        msg = await asyncio.wait_for(channel._queue.get(), timeout=1.0)
        assert "Test Link" in msg.content
        assert "https://example.com" in msg.content

    async def test_subscribe_event(self):
        channel = self._make_channel()

        await channel._process_message(
            {
                "MsgType": "event",
                "Event": "subscribe",
                "FromUserName": "user1",
                "ToUserName": "bot",
                "MsgId": "",
                "CreateTime": str(int(time.time())),
            }
        )
        msg = await asyncio.wait_for(channel._queue.get(), timeout=1.0)
        assert "关注" in msg.content

    async def test_unsubscribe_ignored(self):
        channel = self._make_channel()

        await channel._process_message(
            {
                "MsgType": "event",
                "Event": "unsubscribe",
                "FromUserName": "user1",
                "ToUserName": "bot",
                "MsgId": "",
                "CreateTime": str(int(time.time())),
            }
        )
        assert channel._queue.empty()

    async def test_empty_message_ignored(self):
        channel = self._make_channel()

        await channel._process_message(
            {
                "MsgType": "text",
                "Content": "",
                "FromUserName": "",
                "ToUserName": "bot",
            }
        )
        assert channel._queue.empty()


# ── Webhook signature bypass regression (issue #392) ──────────────


class _FakeWeChatRequest:
    """Minimal stand-in for aiohttp.web.Request for _handle_message tests."""

    def __init__(self, text_body: str, query: dict | None = None):
        self._text = text_body
        self.query = query or {}

    async def text(self) -> str:
        return self._text


class TestWebhookSignatureBypass:
    """Regression tests for issue #392: when encryption is configured, an
    unsigned POST must NOT reach the agent — verify before branching, not
    inside the branch the request controls."""

    PLAINTEXT_FORGED_XML = (
        "<xml><MsgType><![CDATA[text]]></MsgType>"
        "<Content><![CDATA[forged]]></Content>"
        "<FromUserName><![CDATA[attacker]]></FromUserName></xml>"
    )

    def _make_channel_with_crypto(self) -> WeChatChannel:
        """Channel whose `_crypto` is set, mimicking what start() does when
        encoding_aes_key + token are configured. We set _crypto directly to
        avoid the network roundtrip in start()."""
        config = WeComConfig(
            corp_id="corp",
            agent_id="1",
            secret="s",
            token="t",
            encoding_aes_key="a" * 43,
        )
        channel = WeChatChannel(config, backend="wecom")
        channel._crypto = MagicMock()
        channel._crypto.verify_signature.return_value = (
            False  # default: signature won't match
        )
        channel._safe_process_message = AsyncMock()  # type: ignore[assignment]
        return channel

    async def test_plaintext_rejected_when_crypto_configured(self):
        """An unsigned POST on an encryption-configured channel must 403."""
        channel = self._make_channel_with_crypto()
        resp = await channel._handle_message(
            _FakeWeChatRequest(self.PLAINTEXT_FORGED_XML)
        )
        assert resp.status == 403
        channel._safe_process_message.assert_not_called()

    async def test_missing_encrypt_rejected_even_with_crypto_present(self):
        """Even if the body has other XML, no <Encrypt> + crypto set → 403."""
        channel = self._make_channel_with_crypto()
        body = "<xml><MsgType><![CDATA[text]]></MsgType></xml>"
        resp = await channel._handle_message(_FakeWeChatRequest(body))
        assert resp.status == 403
        channel._safe_process_message.assert_not_called()

    async def test_invalid_signature_rejected(self):
        """Encrypted body with wrong signature → 403 (no behavior change)."""
        channel = self._make_channel_with_crypto()
        body = "<xml><Encrypt><![CDATA[encrypted-blob]]></Encrypt></xml>"
        # crypto.verify_signature returns False by default in _make_channel_with_crypto
        resp = await channel._handle_message(
            _FakeWeChatRequest(
                body,
                query={
                    "msg_signature": "wrong",
                    "timestamp": "1",
                    "nonce": "n",
                },
            )
        )
        assert resp.status == 403
        channel._safe_process_message.assert_not_called()

    @pytest.mark.parametrize(
        ("backend", "config"),
        [
            ("wecom", WeComConfig(corp_id="corp", agent_id="1", secret="s")),
            ("wechatmp", WeChatMPConfig(app_id="corp", app_secret="s")),
        ],
    )
    async def test_started_channel_processes_a_signed_message(self, backend, config):
        pytest.importorskip("Crypto")
        config = replace(config, token="t", encoding_aes_key="a" * 43)
        channel = WeChatChannel(config, backend=backend)
        channel._shared_webhook_server = True  # no server of its own
        channel._refresh_token = AsyncMock()  # type: ignore[method-assign]
        channel._safe_process_message = AsyncMock()  # type: ignore[assignment]
        await channel.start()
        encrypt = WeChatCrypto("t", "a" * 43, "corp").encrypt(self.PLAINTEXT_FORGED_XML)
        signature = hashlib.sha1("".join(sorted(["t", "1", "n", encrypt])).encode())
        resp = await channel._handle_message(
            _FakeWeChatRequest(
                f"<xml><Encrypt><![CDATA[{encrypt}]]></Encrypt></xml>",
                query={
                    "msg_signature": signature.hexdigest(),
                    "timestamp": "1",
                    "nonce": "n",
                },
            )
        )
        assert resp.status == 200
        channel._safe_process_message.assert_called_once()
        assert channel._safe_process_message.call_args.args[0]["Content"] == "forged"

        # The same channel confirms its callback URL: WeCom signs an encrypted
        # echo, an Official Account signs only the token, timestamp and nonce.
        echo = WeChatCrypto("t", "a" * 43, "corp").encrypt("echo")
        signed = hashlib.sha1("".join(sorted(["t", "1", "n", echo])).encode())
        plain = hashlib.sha1("".join(sorted(["t", "1", "n"])).encode())
        for query, status in (
            ({"msg_signature": signed.hexdigest(), "echostr": echo}, 200),
            ({"msg_signature": "wrong", "echostr": echo}, 403),
            ({"signature": plain.hexdigest(), "echostr": "echo"}, 200),
            ({"signature": "wrong", "echostr": "echo"}, 403),
        ):
            query |= {"timestamp": "1", "nonce": "n"}
            resp = await channel._handle_verify(_FakeWeChatRequest("", query=query))
            assert (resp.status, resp.text == "echo") == (status, status == 200)
        await channel._cleanup()

    async def test_message_rejected_before_the_channel_starts(self):
        """A shared webhook server serves the route even if start() never ran
        or refused the config."""
        config = WeComConfig(corp_id="corp", agent_id="1", secret="s")
        channel = WeChatChannel(config, backend="wecom")
        channel._safe_process_message = AsyncMock()  # type: ignore[assignment]
        resp = await channel._handle_message(
            _FakeWeChatRequest("<xml><Encrypt>x</Encrypt></xml>")
        )
        assert resp.status == 403
        channel._safe_process_message.assert_not_called()
        # Nor may it confirm the callback URL.
        query = {"signature": "s", "timestamp": "1", "nonce": "n", "echostr": "e"}
        resp = await channel._handle_verify(_FakeWeChatRequest("", query=query))
        assert resp.status == 403


# ── Registration test ─────────────────────────────────────────────


class TestChannelRegistration:
    def test_wechat_registered(self):
        from EvoScientist.channels.channel_manager import available_channels

        channels = available_channels()
        assert "wechat" in channels
