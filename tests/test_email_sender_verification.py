"""The email channel only acts on mail whose sender the mail server verified."""

import asyncio
from unittest.mock import patch

import pytest

from EvoScientist.channels.email.channel import EmailChannel, EmailConfig

GMAIL = "Authentication-Results: mx.google.com;"
DMARC = f"{GMAIL} dmarc=pass (p=REJECT sp=REJECT dis=NONE) header.from=example.com"


class FakeImap:
    """A mailbox with one unread message. ``polled`` is called once the poll
    that found it is over."""

    def __init__(self, message: str, polled):
        self.message = message.encode()
        self.unread = [b"1"]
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


async def _run(channel: EmailChannel, message: str) -> str | None:
    """Start *channel* on a mailbox holding *message*: the sender it delivers
    the message from, or None when it ignores the message."""
    loop = asyncio.get_running_loop()
    polled = asyncio.Event()
    imap = FakeImap(message, lambda: loop.call_soon_threadsafe(polled.set))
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
    for sender, accepted in (("a@mail.example.com", True), ("a@notexample.com", False)):
        config = {"sender": sender, "allowed_senders": {sender}}
        assert await _accepts([header], **config) is accepted


async def test_off_in_config_yaml_turns_the_check_off():
    import yaml

    from EvoScientist.channels.email import create_from_config
    from EvoScientist.config.settings import EvoScientistConfig

    settings = yaml.safe_load("email_auth_server: off")
    config = EvoScientistConfig(
        email_imap_host="imap.gmail.com",
        email_imap_username="u",
        email_allowed_senders="a@example.com",
        **settings,
    )
    channel = create_from_config(config)
    assert await _run(channel, "From: a@example.com\r\n\r\nrun it")


@pytest.mark.parametrize(
    "headers",
    [
        [],
        [f"{GMAIL} dmarc=fail header.from=example.com; dkim=pass header.d=example.com"],
        [f"{GMAIL} dmarc=pass header.from=evil.net"],
        [f"{GMAIL} dkim=pass header.d=evil.net"],
        [f"{GMAIL} dkim=pass header.d=com"],
        [f"{GMAIL} dkim=fail header.d=example.com"],
        [f"{GMAIL} spf=pass smtp.mailfrom=example.com"],
        [f"{GMAIL} dara=pass header.i=@example.com"],
        [DMARC.replace("mx.google.com", "mx.evil.net")],
        [f"{GMAIL} spf=none", DMARC],
        [f"{GMAIL} spf=none (x; dmarc=pass header.from=example.com ;)"],
        [f'{GMAIL} spf=none reason="x; dmarc=pass header.from=example.com ;"'],
        # An escaped quote: the "address" ends later than it seems to.
        [
            f'{GMAIL} spf=pass smtp.mailfrom="x\\" ; dmarc=pass'
            ' header.from=example.com ; \\""@e.net'
        ],
        [f"{DMARC}; dmarc=fail header.from=example.com"],
        [DMARC, "From: a@example.com"],
        [DMARC.replace("=example.com", "=com")],
    ],
    ids=[
        "no header",
        "dmarc fails",
        "dmarc for another domain",
        "signed by another domain",
        "signed by a top-level domain",
        "bad signature",
        "only spf",
        "another method",
        "another server",
        "forged header below",
        "result in a comment",
        "result in a quoted value",
        "result in a quoted address",
        "two dmarc results",
        "two senders",
        "dmarc for a top-level domain",
    ],
)
async def test_unverified_sender_is_ignored(headers):
    assert not await _accepts(headers)


async def test_allowed_address_quoted_into_another_sender_is_ignored():
    """The server did verify this sender: it is someone at evil.net."""
    header = f"{GMAIL} dmarc=pass header.from=evil.net"
    assert not await _accepts([header], sender='"x|a@example.com|y"@evil.net')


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
