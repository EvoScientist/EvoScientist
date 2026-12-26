"""Regression tests for EmailChannel robustness (Issue #1080)."""

from email.message import EmailMessage
from unittest.mock import MagicMock, Mock

from EvoScientist.channels.email.channel import EmailChannel, EmailConfig


def _make_channel(tmp_path, monkeypatch, **config_kwargs):
    channel = EmailChannel(EmailConfig(**config_kwargs))
    channel.set_media_dir(tmp_path)
    monkeypatch.setattr(channel, "_reconnect_imap", lambda: None)
    channel._imap = Mock()
    channel._imap.search.return_value = ("OK", [b"1"])
    channel._imap.store.return_value = ("OK", [])
    return channel


def test_allowed_senders_matches_case_insensitively(tmp_path, monkeypatch):
    channel = _make_channel(
        tmp_path, monkeypatch, allowed_senders={"alice@lab.example"}
    )
    assert channel.is_allowed("Alice@Lab.Example")
    assert channel.is_allowed("ALICE@LAB.EXAMPLE")
    assert not channel.is_allowed("bob@lab.example")

    msg = EmailMessage()
    msg["From"] = "Alice@Lab.Example"
    msg["Subject"] = "Hello"
    msg.set_content("ping")
    channel._imap.fetch.return_value = ("OK", [(b"1 (RFC822)", msg.as_bytes())])

    results = channel._fetch_unseen()
    assert len(results) == 1
    assert results[0]["from_addr"] == "alice@lab.example"


def test_fetch_unseen_skips_non_tuple_imap_items(tmp_path, monkeypatch):
    channel = _make_channel(tmp_path, monkeypatch)
    msg = EmailMessage()
    msg["From"] = "alice@lab.example"
    msg["Subject"] = "Status update"
    msg.set_content("body text")

    # Simulate an unsolicited bytes/flag line preceding the actual RFC822 tuple
    channel._imap.fetch.return_value = (
        "OK",
        [b"1 (FLAGS (\\Seen))", (b"1 (RFC822)", msg.as_bytes()), b")"],
    )

    results = channel._fetch_unseen()
    assert len(results) == 1
    assert results[0]["body"] == "body text"


def test_decode_payload_falls_back_to_utf8_on_unknown_charset():
    raw = (
        b"From: alice@lab.example\r\n"
        b"Subject: Hebrew test\r\n"
        b"Content-Type: text/plain; charset=iso-8859-8-i\r\n"
        b"\r\n"
        b"hello world"
    )
    msg = __import__("email").message_from_bytes(raw)
    assert EmailChannel._decode_payload(msg) == "hello world"


def test_auto_submitted_outgoing_and_incoming_loop_prevention(tmp_path, monkeypatch):
    channel = _make_channel(
        tmp_path,
        monkeypatch,
        smtp_host="smtp.example.com",
        smtp_username="bot@lab.example",
        from_address="bot@lab.example",
    )

    # Incoming mail with Auto-Submitted: auto-replied must be skipped
    incoming = EmailMessage()
    incoming["From"] = "bot@lab.example"
    incoming["Subject"] = "Re: Test"
    incoming["Auto-Submitted"] = "auto-replied"
    incoming.set_content("previous reply")
    channel._imap.fetch.return_value = ("OK", [(b"1 (RFC822)", incoming.as_bytes())])

    results = channel._fetch_unseen()
    assert results == []
    channel._imap.store.assert_called_once_with(b"1", "+FLAGS", "\\Seen")

    # Outgoing mail must carry Auto-Submitted: auto-replied
    sent_payloads: list[str] = []
    fake_smtp = MagicMock()
    fake_smtp.sendmail.side_effect = lambda _from, _to, data: sent_payloads.append(data)
    fake_cm = MagicMock()
    fake_cm.__enter__.return_value = fake_smtp
    fake_cm.__exit__.return_value = False
    monkeypatch.setattr(channel, "_smtp_connect", lambda: fake_cm)

    channel._smtp_send("alice@lab.example", "plain reply", {"subject": "Hi"})
    channel._smtp_send_html(
        "alice@lab.example", "<p>html reply</p>", "plain reply", {"subject": "Hi"}
    )

    assert len(sent_payloads) == 2
    for payload in sent_payloads:
        parsed = __import__("email").message_from_string(payload)
        assert parsed.get("Auto-Submitted") == "auto-replied"
