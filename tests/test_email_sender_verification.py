"""The email channel only acts on mail whose sender the mail server verified."""

import pytest

from EvoScientist.channels.email.channel import EmailChannel, EmailConfig

GMAIL = "Authentication-Results: mx.google.com;"
DMARC = f"{GMAIL} dmarc=pass (p=REJECT sp=REJECT dis=NONE) header.from=example.com"


class FakeImap:
    def __init__(self, message: str):
        self.message = message.encode()

    def noop(self):
        return "OK", []

    def search(self, *_args):
        return "OK", [b"1"]

    def fetch(self, *_args):
        return "OK", [(b"", self.message)]

    def store(self, *_args):
        return "OK", []


def _accepts(headers: list[str], *, sender="a@example.com", **config) -> bool:
    """Whether a poll hands on an email with these headers."""
    config = {
        "imap_host": "imap.gmail.com",
        "allowed_senders": {"a@example.com"},
        **config,
    }
    channel = EmailChannel(EmailConfig(**config))
    lines = [*headers, f"From: {sender}", "Subject: hi", "", "run it"]
    channel._imap = FakeImap("\r\n".join(lines))
    return bool(channel._fetch_unseen())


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
def test_verified_sender_is_accepted(header):
    assert _accepts([header])


@pytest.mark.parametrize("header", [DMARC, f"{GMAIL} dkim=pass header.i=@example.com"])
def test_a_check_of_the_parent_domain_is_accepted(header):
    assert _accepts([header], sender="a@mail.example.com")
    assert not _accepts([header], sender="a@notexample.com")


def test_off_in_config_yaml_turns_the_check_off():
    import yaml

    from EvoScientist.channels.email import create_from_config
    from EvoScientist.config.settings import EvoScientistConfig

    settings = yaml.safe_load("email_auth_server: off")
    config = EvoScientistConfig(
        email_imap_host="imap.gmail.com",
        email_allowed_senders="a@example.com",
        **settings,
    )
    channel = create_from_config(config)
    channel._imap = FakeImap("From: a@example.com\r\n\r\nrun it")
    assert channel._fetch_unseen()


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
        [DMARC.replace("mx.google.com", "mx.evil.net")],
        [f"{GMAIL} spf=none", DMARC],
        [f"{GMAIL} spf=none (x; dmarc=pass header.from=example.com ;)"],
        # An escaped quote: the "address" ends later than it seems to.
        [
            f'{GMAIL} spf=pass smtp.mailfrom="x\\" ; dmarc=pass'
            ' header.from=example.com ; \\""@e.net'
        ],
        [f"{DMARC}; dmarc=fail header.from=example.com"],
        [DMARC, "From: b@example.com"],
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
        "another server",
        "forged header below",
        "result in a comment",
        "result in a quoted address",
        "two dmarc results",
        "two senders",
        "dmarc for a top-level domain",
    ],
)
def test_unverified_sender_is_ignored(headers):
    assert not _accepts(headers)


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
def test_sender_is_not_checked(config):
    assert _accepts([], **config)


def test_named_server_is_checked_for_other_providers():
    config = {"imap_host": "mail.example.org", "auth_server": "MX.example.org"}
    assert _accepts([DMARC.replace("mx.google.com", "mx.example.org")], **config)
    assert not _accepts([DMARC], **config)


@pytest.mark.parametrize(
    ("config", "warned"),
    [
        ({"imap_host": "mail.example.org"}, True),
        ({"imap_host": "imap.gmail.com"}, False),
        ({"imap_host": "imap.gmail.com", "auth_server": "off"}, True),
        ({"imap_host": "mail.example.org", "allowed_senders": None}, False),
    ],
)
async def test_start_warns_when_the_allow_list_can_be_forged(
    monkeypatch, caplog, config, warned
):
    channel = EmailChannel(
        EmailConfig(**{"imap_username": "u", "allowed_senders": {"a@b.c"}, **config})
    )

    async def no_polling():
        pass

    monkeypatch.setattr(channel, "_connect_imap", lambda: None)
    monkeypatch.setattr(channel, "_start_polling", no_polling)
    await channel.start()
    assert ("email_auth_server" in caplog.text) is warned
