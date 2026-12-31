"""The email channel only acts on mail whose sender the mail server verified."""

import asyncio
from unittest.mock import patch

import pytest

from EvoScientist.channels.email.channel import EmailChannel, EmailConfig

GMAIL = "Authentication-Results: mx.google.com;"
DMARC = f"{GMAIL} dmarc=pass (p=REJECT sp=REJECT dis=NONE) header.from=example.com"


class FakeImap:
    """A mailbox whose message is unread for *polls* polls. ``polled`` is called
    once the last of them is over."""

    def __init__(self, message: str, polled, polls: int):
        self.message = message.encode()
        self.unread = [b"1"] * polls
        self.polled = polled

    def login(self, *_args):
        pass

    def select(self, *_args):
        pass

    def noop(self):
        pass

    def close(self):
        pass

    def logout(self):
        pass

    def search(self, *_args):
        if not self.unread:
            self.polled()
        return "OK", [self.unread.pop() if self.unread else b""]

    def fetch(self, *_args):
        return "OK", [(b"", self.message)]

    def store(self, *_args):
        return "OK", []

    def uid(self, command: str, *args):
        cmd = command.upper()
        if cmd == "SEARCH":
            return self.search(*args)
        if cmd == "FETCH":
            return self.fetch(*args)
        if cmd == "STORE":
            return self.store(*args)
        raise AssertionError(f"Unexpected UID command: {command}")


async def _run(channel: EmailChannel, message: str, *, polls: int = 1) -> str | None:
    """Start *channel* on a mailbox holding *message*: the sender it delivers
    the message from, or None when it ignores the message."""
    loop = asyncio.get_running_loop()
    polled = asyncio.Event()
    imap = FakeImap(message, lambda: loop.call_soon_threadsafe(polled.set), polls)
    channel.config.poll_interval = 0.01
    with patch("imaplib.IMAP4_SSL", return_value=imap):
        await channel.start()
        await asyncio.wait_for(polled.wait(), 10)
        # A delivered message is queued by now, so a few turns of the loop
        # are enough to receive it.
        delivery = asyncio.ensure_future(anext(channel.receive()))
        for _ in range(20):
            await asyncio.sleep(0)
        delivered = delivery.result().sender_id if delivery.done() else None
        delivery.cancel()
        await channel.stop()
        return delivered


async def _accepts(headers: list[str], *, sender="a@example.com", **config) -> bool:
    """Whether an email with these headers reaches the agent."""
    config = {
        "imap_host": "imap.gmail.com",
        "imap_username": "u",
        "allowed_senders": {"a@example.com"},
        **config,
    }
    lines = [*headers, f"From: {sender}", "Subject: hi", "", "run it"]
    delivered = await _run(EmailChannel(EmailConfig(**config)), "\r\n".join(lines))
    assert delivered in (sender, None)
    return delivered is not None


@pytest.mark.parametrize(
    "header",
    [
        DMARC,
        f'{GMAIL}\r\n dkim=pass header.i=@example.com header.b="a/b+c";\r\n spf=none',
        f"{GMAIL} dkim=pass header.d=other.net; dkim=pass header.d=example.com",
        f"{GMAIL} dmarc=temperror; dkim=pass header.d=example.com",
        f"{GMAIL} dmarc=none header.from=example.com; dkim=pass header.d=example.com",
    ],
    ids=[
        "dmarc",
        "dkim, folded",
        "second dkim",
        "dmarc lookup failed",
        "dkim without a dmarc policy",
    ],
)
async def test_verified_sender_is_accepted(header):
    assert await _accepts([header])


@pytest.mark.parametrize("header", [DMARC, f"{GMAIL} dkim=pass header.i=@example.com"])
async def test_a_check_of_the_parent_domain_is_accepted(header):
    for sender, accepted in (("a@Mail.Example.com", True), ("a@notexample.com", False)):
        config = {"sender": sender, "allowed_senders": {sender}}
        assert await _accepts([header], **config) is accepted


@pytest.mark.parametrize(
    "rest",
    [
        "From: Älice <a@example.com>\r\n\r\nrun it",
        'From: "Alice\r\n Example" <a@example.com>\r\n\r\nrun it',
        "From: a@example.com\r\nSubject: run it\r\n",
    ],
    ids=["unencoded name", "folded name", "headers only"],
)
async def test_unusual_mail_from_a_verified_sender_is_accepted(rest):
    config = {"imap_host": "imap.gmail.com", "imap_username": "u"}
    channel = EmailChannel(EmailConfig(allowed_senders={"a@example.com"}, **config))
    assert await _run(channel, f"{DMARC}\r\n{rest}") == "a@example.com"


@pytest.mark.parametrize(
    ("value", "trusted"),
    [
        ("off", None),
        ("on", "mx.google.com"),
        ("'on'", "mx.google.com"),
        ("mx.example.org", "mx.example.org"),
    ],
)
async def test_email_auth_server_in_config_yaml(value, trusted):
    import yaml

    from EvoScientist.channels.email import create_from_config
    from EvoScientist.config.settings import EvoScientistConfig

    settings = yaml.safe_load(f"email_auth_server: {value}")
    config = EvoScientistConfig(
        email_imap_host="imap.gmail.com",
        email_imap_username="u",
        email_allowed_senders="a@example.com",
        **settings,
    )
    for server in ("mx.google.com", "mx.example.org"):
        header = DMARC.replace("mx.google.com", server)
        message = f"{header}\r\nFrom: a@example.com\r\n\r\nrun it"
        delivered = await _run(create_from_config(config), message)
        assert bool(delivered) is (trusted in (None, server))


@pytest.mark.parametrize("value", ["on", True])
async def test_on_for_an_unknown_provider_accepts_nobody(value):
    config = {"imap_host": "mail.example.org", "auth_server": value}
    header = DMARC.replace("mx.google.com", str(value).lower())
    assert not await _accepts([header], **config)


@pytest.mark.parametrize(
    "headers",
    [
        [],
        [f"{GMAIL} dmarc=fail header.from=example.com; dkim=pass header.d=example.com"],
        [f"{GMAIL} dmarc=pass header.from=evil.net"],
        [f"{GMAIL} dkim=pass header.d=evil.net"],
        [f"{GMAIL} dkim=pass header.d=mail.example.com"],
        [f"{GMAIL} dkim=pass header.d=com"],
        [f"{GMAIL} dkim=fail header.d=example.com"],
        [f"{GMAIL} spf=pass smtp.mailfrom=example.com"],
        [f"{GMAIL} dara=pass header.i=@example.com"],
        [DMARC.replace("mx.google.com", "mx.evil.net")],
        [f"{GMAIL} spf=none", DMARC],
        [f"{GMAIL} spf=none (x; dmarc=pass header.from=example.com ;)"],
        [f'{GMAIL} spf=none reason="x; dmarc=pass header.from=example.com ;"'],
        [
            f'{GMAIL} spf=pass smtp.mailfrom="x" ; dmarc=pass'
            ' header.from=example.com ; ""@e.net'
        ],
        # An escaped quote: the quoted text ends later than it seems to.
        [
            f'{GMAIL} dkim=pass header.d=evil.net header.s="x\\" header.d=example.com'
            ' \\"y"'
        ],
        # The sender's first line, folded into the server's header.
        [f"{GMAIL}\r\n       spf=pass\r\n X-A:; dmarc=pass header.from=example.com"],
        [f"{DMARC}; dmarc=fail header.from=example.com"],
        [DMARC, "From: a@example.com"],
        [DMARC, "Subject: not the signed one"],
        # One more header for the server, the start of the text for Python.
        [DMARC, "From: a@example.com", "X-Note : not signed"],
        [DMARC, "From: a@example.com", "X-Note: x\rnot signed"],
        [DMARC, "From: a@example.com", "X-Note: x\nnot signed"],
        [DMARC.replace("=example.com", "=com")],
    ],
    ids=[
        "no header",
        "dmarc fails",
        "dmarc for another domain",
        "signed by another domain",
        "signed by a subdomain",
        "signed by a top-level domain",
        "bad signature",
        "only spf",
        "another method",
        "another server",
        "forged header below",
        "result in a comment",
        "result in a quoted value",
        "result in a quoted address",
        "domain after an escaped quote",
        "sender's line folded into the header",
        "two dmarc results",
        "two senders",
        "two subjects",
        "space before a header's colon",
        "stray CR in a header",
        "stray LF in a header",
        "dmarc for a top-level domain",
    ],
)
async def test_unverified_sender_is_ignored(headers, caplog, monkeypatch):
    stored = []
    monkeypatch.setattr(FakeImap, "store", lambda _s, *a: stored.append(a[1:]))
    assert not await _accepts(headers)
    assert "a@example.com" in caplog.text
    assert stored == [("+FLAGS", "\\Seen")]


async def test_refused_mail_left_unread_is_reported_once(caplog):
    config = {"imap_host": "imap.gmail.com", "imap_username": "u", "mark_seen": False}
    channel = EmailChannel(EmailConfig(allowed_senders={"a@example.com"}, **config))
    message = "Message-ID: <1@x>\r\nFrom: a@example.com\r\n\r\nrun it"
    assert await _run(channel, message, polls=2) is None
    assert caplog.text.count("Email from a@example.com ignored") == 1


async def test_attachments_from_outside_the_list_are_not_saved(tmp_path):
    """The server verified this sender: only the allow list refuses it."""
    from email.message import EmailMessage
    from email.policy import SMTP

    mail = EmailMessage(policy=SMTP)
    mail["Authentication-Results"] = "mx.google.com; dmarc=pass header.from=evil.net"
    mail["From"] = "b@evil.net"
    mail.set_content("hi")
    mail.add_attachment(b"x", maintype="application", subtype="pdf", filename="x.pdf")
    config = {"imap_host": "imap.gmail.com", "imap_username": "u"}
    channel = EmailChannel(EmailConfig(allowed_senders={"a@example.com"}, **config))
    channel.set_media_dir(tmp_path)
    assert await _run(channel, mail.as_string()) is None
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("config", [{}, {"auth_server": "off"}])
@pytest.mark.parametrize(
    ("domain", "sender"),
    [
        ("evil.net", '"x|a@example.com|y"@evil.net'),
        ("example.com", '"a@example.com\r\n x" <b@example.com>'),
    ],
)
async def test_allowed_address_quoted_into_another_sender_is_ignored(
    domain, sender, config
):
    """The server did verify this sender: it is someone else at *domain*."""
    header = f"{GMAIL} dmarc=pass header.from={domain}"
    assert not await _accepts([header], sender=sender, **config)


@pytest.mark.parametrize(
    "config",
    [
        {"auth_server": "off"},
        {"allowed_senders": None},
        {"dm_policy": "open"},
        {"imap_host": "mail.example.org"},
    ],
    ids=["turned off", "no allow list", "open to anyone", "unknown provider"],
)
async def test_sender_is_not_checked(config):
    assert await _accepts([], **config)


async def test_named_server_is_checked_for_other_providers():
    config = {"imap_host": "mail.example.org", "auth_server": "MX.example.org"}
    assert await _accepts([DMARC.replace("mx.google.com", "mx.example.org")], **config)
    assert not await _accepts([DMARC], **config)


@pytest.mark.parametrize(
    ("config", "warned"),
    [
        ({"imap_host": "mail.example.org"}, True),
        ({"imap_host": "imap.gmail.com"}, False),
        ({"imap_host": "imap.gmail.com", "auth_server": "off"}, True),
        ({"imap_host": "mail.example.org", "allowed_senders": None}, False),
    ],
)
async def test_start_warns_when_the_allow_list_can_be_forged(caplog, config, warned):
    config = {"imap_username": "u", "allowed_senders": {"a@b.c"}, **config}
    await _run(EmailChannel(EmailConfig(**config)), "From: x@y.z\r\n\r\nhi")
    assert ("email_auth_server" in caplog.text) is warned
