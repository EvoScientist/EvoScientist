"""Tests for the credential-logging caps, URL scrubbing and secret redaction."""

import io
import logging
import sys
import threading
from unittest.mock import MagicMock
from urllib.parse import quote, quote_plus

import pytest

from EvoScientist.channels import logging_caps
from EvoScientist.channels.logging_caps import (
    PROXY_ENV_VARS,
    SECRET_MIN_LEN,
    RedactingFormatter,
    redact_root_handlers,
    redact_secrets,
    register_proxy_secrets,
    register_secret,
    scrub_url_secrets,
)


def test_scrub_url_secrets_hides_query_and_userinfo():
    text = scrub_url_secrets(
        "timeout to wss://gw.example.com/connect?ticket=t-secret "
        "via http://user:p@ss-secret@proxy:3128"
    )

    assert "t-secret" not in text
    assert "ss-secret" not in text
    assert "wss://gw.example.com/connect?***" in text
    assert "http://***@proxy:3128" in text


def test_scrub_url_secrets_hides_query_past_a_comma():
    text = scrub_url_secrets("GET https://api/x?fields=a,b&access_token=t-secret")

    assert "t-secret" not in text


def test_scrub_url_secrets_keeps_closing_quote():
    assert scrub_url_secrets("url='wss://gw/c?ticket=x')").endswith("?***')")


def test_redacting_formatter_scrubs_traceback_text():
    try:
        raise TimeoutError("Connection timeout to host wss://gw/c?ticket=t-secret")
    except TimeoutError:
        exc_info = sys.exc_info()
    record = logging.LogRecord(
        "lib", logging.ERROR, __file__, 1, "Failed to connect", None, exc_info
    )

    text = RedactingFormatter().format(record)

    assert "Traceback" in text
    assert "t-secret" not in text


def test_redact_root_handlers_keeps_existing_format(monkeypatch):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    monkeypatch.setattr(logging.getLogger(), "handlers", [handler])

    redact_root_handlers()
    redact_root_handlers()
    logging.getLogger("lib").error("GET https://api/x?access_token=a-secret")

    assert stream.getvalue().startswith("[ERROR] GET https://api/x?***")
    assert "a-secret" not in stream.getvalue()
    assert not isinstance(handler.formatter._inner, RedactingFormatter)


# ── Registered secrets (#899) ────────────────────────────────────────

# Obviously fake. The ":", "+" and "/" make its URL-encoded forms differ.
FAKE_TOKEN = "123456:FAKE-bot-token+for/tests"


def _redacting_root(monkeypatch) -> io.StringIO:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    monkeypatch.setattr(logging.getLogger(), "handlers", [handler])
    redact_root_handlers()
    return stream


def test_registered_secret_is_redacted_from_message(monkeypatch):
    stream = _redacting_root(monkeypatch)
    register_secret(FAKE_TOKEN)

    logging.getLogger("lib").error(f"GET https://api.example/bot{FAKE_TOKEN}/getMe")

    assert stream.getvalue() == "[ERROR] GET https://api.example/bot***/getMe\n"


def test_registered_secret_is_redacted_from_args(monkeypatch):
    stream = _redacting_root(monkeypatch)
    register_secret(FAKE_TOKEN)

    logging.getLogger("lib").error("headers: %r", {"Authorization": FAKE_TOKEN})

    assert stream.getvalue() == "[ERROR] headers: {'Authorization': '***'}\n"


def test_registered_secret_is_redacted_from_exception_text(monkeypatch):
    stream = _redacting_root(monkeypatch)
    register_secret(FAKE_TOKEN)

    try:
        raise RuntimeError(f"The token `{FAKE_TOKEN}` was rejected by the server.")
    except RuntimeError:
        logging.getLogger("lib").exception("Channel telegram error")

    text = stream.getvalue()
    assert "Traceback" in text
    assert "RuntimeError: The token `***` was rejected by the server." in text
    assert "FAKE-bot-token" not in text


@pytest.mark.parametrize(
    "encode",
    [quote_plus, lambda v: quote(v, safe=""), quote],
    ids=["quote_plus", "quote_safe_none", "quote"],
)
def test_registered_secret_is_redacted_when_url_encoded(monkeypatch, encode):
    stream = _redacting_root(monkeypatch)
    register_secret(FAKE_TOKEN)
    encoded = encode(FAKE_TOKEN)
    assert encoded != FAKE_TOKEN

    logging.getLogger("lib").error(f"GET https://api.example/path/{encoded}/x")

    assert stream.getvalue() == "[ERROR] GET https://api.example/path/***/x\n"


@pytest.mark.parametrize(
    ("value", "redacted"),
    [("fake-secret", False), ("fake-secret!", True)],
    ids=["11-chars", "12-chars"],
)
def test_secret_shorter_than_minimum_is_not_registered(value, redacted):
    assert len(value) in (SECRET_MIN_LEN - 1, SECRET_MIN_LEN)
    register_secret(value)

    assert (redact_secrets(f"value {value} end") == "value *** end") is redacted


def test_secret_registered_after_logging_setup_is_redacted(monkeypatch):
    stream = _redacting_root(monkeypatch)
    log = logging.getLogger("lib")
    log.error("before %s", FAKE_TOKEN)

    register_secret(FAKE_TOKEN)
    log.error("after %s", FAKE_TOKEN)

    assert stream.getvalue().splitlines() == [
        f"[ERROR] before {FAKE_TOKEN}",
        "[ERROR] after ***",
    ]


def test_secret_registered_after_redaction_started_is_redacted():
    """A config secret is in use when a token refresh registers a new token."""
    register_secret("fake-config-secret")
    assert redact_secrets("fake-config-secret") == "***"

    register_secret("fake-refreshed-access-token")

    assert redact_secrets("fake-refreshed-access-token fake-config-secret") == (
        "*** ***"
    )


def test_secret_containing_another_is_redacted_whole():
    register_secret("fake-token-abcdef")
    register_secret("fake-token-abcdef-0123456789")

    assert redact_secrets("a fake-token-abcdef-0123456789 b") == "a *** b"
    assert redact_secrets("a fake-token-abcdef b") == "a *** b"


def test_secret_with_regex_metacharacters_matches_literally():
    register_secret("fake.token*(x)?[y]+")

    assert redact_secrets("k=fake.token*(x)?[y]+") == "k=***"
    assert redact_secrets("k=fakeXtokenxxxy") == "k=fakeXtokenxxxy"


@pytest.mark.parametrize("value", [None, "", b"fake-bytes-secret-value", 1234567890123])
def test_register_secret_ignores_non_strings_and_empty(value):
    register_secret(value)

    assert redact_secrets("fake-bytes-secret-value 1234567890123") == (
        "fake-bytes-secret-value 1234567890123"
    )


def test_concurrent_registration_loses_no_secret():
    secrets = [f"fake-thread-secret-{i:04d}" for i in range(400)]
    barrier = threading.Barrier(9)
    errors: list[BaseException] = []

    def register(chunk: list[str]) -> None:
        barrier.wait()
        for value in chunk:
            register_secret(value)

    def read() -> None:
        barrier.wait()
        try:
            for _ in range(200):
                redact_secrets(" ".join(secrets[:50]))
        except BaseException as e:  # surfaced by the assertion below
            errors.append(e)

    threads = [
        threading.Thread(target=register, args=(secrets[i::8],)) for i in range(8)
    ]
    threads.append(threading.Thread(target=read))
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors
    assert not any(t.is_alive() for t in threads)
    assert redact_secrets(" ".join(secrets)) == " ".join(["***"] * len(secrets))


def test_proxy_password_is_registered_raw_and_decoded():
    register_proxy_secrets("http://user:fake-proxy-pass%40word@proxy.invalid:3128")

    assert redact_secrets("fake-proxy-pass%40word") == "***"
    assert redact_secrets("fake-proxy-pass@word") == "***"


def test_proxy_password_from_environment_is_registered(monkeypatch):
    for name in PROXY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(
        "HTTPS_PROXY", "http://user:fake-env-proxy-pass@proxy.invalid:3128"
    )

    register_proxy_secrets(None)

    assert redact_secrets("auth fake-env-proxy-pass") == "auth ***"


@pytest.mark.parametrize(
    "proxy",
    [
        "http://[::1",
        "http://proxy.invalid:3128",
        "",
        b"http://user:fake-proxy-password@proxy.invalid:1",
        MagicMock(),
    ],
    ids=["malformed", "no-password", "empty", "bytes", "mock-config-attr"],
)
def test_proxy_without_password_or_malformed_is_ignored(monkeypatch, proxy):
    for name in PROXY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)

    register_proxy_secrets(proxy)

    assert logging_caps._registry._values == frozenset()
