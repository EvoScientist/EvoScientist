"""Tests for the credential-logging caps, URL scrubbing and secret redaction."""

import io
import logging
import os
import sys
import threading
import time
from unittest.mock import MagicMock
from urllib.parse import quote, quote_plus

import pytest

from EvoScientist.channels import logging_caps
from EvoScientist.channels.logging_caps import (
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


def test_rotating_slot_keeps_current_and_previous_only():
    """A reconnect loop must not grow the registry (a ticket every 5 s)."""
    register_secret("fake-config-secret")
    register_secret("fake-ticket-000000", slot="dingtalk:ticket")
    register_secret("fake-ticket-000001", slot="dingtalk:ticket")
    size = len(logging_caps._registry._values)

    for i in range(2, 1000):
        register_secret(f"fake-ticket-{i:06d}", slot="dingtalk:ticket")
        redact_secrets("a log line")

    assert len(logging_caps._registry._values) == size
    assert redact_secrets("fake-ticket-000999 fake-ticket-000998") == "*** ***"
    assert redact_secrets("fake-ticket-000997") == "fake-ticket-000997"
    assert redact_secrets("fake-ticket-000000") == "fake-ticket-000000"
    assert redact_secrets("fake-config-secret") == "***"


def test_slots_rotate_independently():
    register_secret("fake-dingtalk-token-1", slot="dingtalk:access_token")
    register_secret("fake-feishu-token-01", slot="feishu:access_token")
    register_secret("fake-feishu-token-02", slot="feishu:access_token")
    register_secret("fake-feishu-token-03", slot="feishu:access_token")

    assert redact_secrets("fake-dingtalk-token-1") == "***"
    assert redact_secrets("fake-feishu-token-01") == "fake-feishu-token-01"


def test_reregistering_current_slot_value_keeps_previous():
    register_secret("fake-access-token-a", slot="wechat:access_token")
    register_secret("fake-access-token-b", slot="wechat:access_token")
    register_secret("fake-access-token-b", slot="wechat:access_token")

    assert redact_secrets("fake-access-token-a fake-access-token-b") == "*** ***"


def test_slot_value_that_is_also_configured_stays_after_rotation():
    register_secret("fake-shared-secret-value")
    register_secret("fake-shared-secret-value", slot="x:access_token")
    register_secret("fake-next-token-value-1", slot="x:access_token")
    register_secret("fake-next-token-value-2", slot="x:access_token")

    assert redact_secrets("fake-shared-secret-value") == "***"


@pytest.mark.parametrize(
    "logged",
    [
        "tok%2fwith%3acolon-12345",
        "tok%2Fwith%3acolon-12345",
        "tok%2fwith%3Acolon-12345",
        "tok\\/with:colon-12345",
    ],
    ids=["lowercase-escapes", "mixed-1", "mixed-2", "json-escaped-slash"],
)
def test_secret_is_redacted_in_lowercase_percent_and_json_forms(logged):
    register_secret("tok/with:colon-12345")

    assert redact_secrets(f"url={logged}&x=1") == "url=***&x=1"


def test_secret_is_redacted_in_yarl_query_encoding():
    """yarl (aiohttp) leaves ":", "/" and "@" raw in a query but escapes "+"."""
    from yarl import URL

    secret = "fake:secret/with+pl=us@x"
    register_secret(secret)
    url = str(URL("https://api.invalid/token").with_query({"client_secret": secret}))
    body = url.split("?", 1)[1]
    assert body == "client_secret=fake:secret/with%2Bpl%3Dus@x"

    assert redact_secrets(f"POST body {body}") == "POST body client_secret=***"


@pytest.mark.parametrize(
    "logged",
    [
        "fake%3asecret/with%2Bpl=us%40x tail",
        "fake:secret%2fwith+pl%3Dus@x tail",
        "fake:secret\\/with+pl=us@x tail",
    ],
    ids=["mixed-escapes", "mixed-hex-case", "json-slash"],
)
def test_secret_is_redacted_in_mixed_encodings(logged):
    register_secret("fake:secret/with+pl=us@x")

    assert redact_secrets(logged) == "*** tail"


def test_space_matches_plus_and_quotes_match_json_escapes():
    register_secret('fake "quoted" pass\\word')

    assert redact_secrets("fake+%22quoted%22+pass%5Cword") == "***"
    assert redact_secrets('fake \\"quoted\\" pass\\\\word') == "***"


def test_percent_escape_case_folding_does_not_widen_other_characters():
    register_secret("Tok/With-Upper-12345")

    assert redact_secrets("tok/with-upper-12345") == "tok/with-upper-12345"
    assert redact_secrets("Tok%2fWith-Upper-12345") == "***"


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
    tickets = [f"fake-rotating-ticket-{i:04d}" for i in range(300)]
    barrier = threading.Barrier(10)
    errors: list[BaseException] = []

    def register(chunk: list[str]) -> None:
        barrier.wait()
        for value in chunk:
            register_secret(value)

    def rotate() -> None:
        barrier.wait()
        for ticket in tickets:
            register_secret(ticket, slot="fake:ticket")

    def read() -> None:
        barrier.wait()
        try:
            for _ in range(200):
                redact_secrets(" ".join(secrets[:50] + tickets[:50]))
        except BaseException as e:  # surfaced by the assertion below
            errors.append(e)

    threads = [
        threading.Thread(target=register, args=(secrets[i::8],)) for i in range(8)
    ]
    threads.append(threading.Thread(target=rotate))
    threads.append(threading.Thread(target=read))
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors
    assert not any(t.is_alive() for t in threads)
    assert redact_secrets(" ".join(secrets)) == " ".join(["***"] * len(secrets))
    # Rotation retired every ticket but the last two, even though readers
    # compiled patterns while it ran.
    assert redact_secrets(" ".join(tickets[-2:])) == "*** ***"
    assert redact_secrets(tickets[-3]) == tickets[-3]


def test_proxy_password_is_registered_raw_and_decoded():
    register_proxy_secrets("http://user:fake-proxy-pass%40word@proxy.invalid:3128")

    assert redact_secrets("fake-proxy-pass%40word") == "***"
    assert redact_secrets("fake-proxy-pass@word") == "***"


def _clear_env_proxies(monkeypatch) -> None:
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)


@pytest.mark.parametrize("name", ["HTTPS_PROXY", "wss_proxy", "Socks_Proxy"])
def test_proxy_password_from_environment_is_registered(monkeypatch, name):
    """Any <scheme>_proxy in any case, as httpx and websockets read them."""
    _clear_env_proxies(monkeypatch)
    monkeypatch.setenv(name, "http://user:fake-env-proxy-pass@proxy.invalid:3128")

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
    monkeypatch.setattr(logging_caps, "getproxies", dict)

    register_proxy_secrets(proxy)

    assert logging_caps._registry._values == frozenset()


class _YieldingSet(frozenset):
    """Gives up the GIL in the middle of a registry update.

    That is where an unlocked writer would read the old set, lose the CPU,
    and then overwrite another thread's addition.
    """

    def __or__(self, other):
        time.sleep(0.0001)
        return _YieldingSet(frozenset.__or__(self, other))


def test_concurrent_adds_are_serialised_by_the_lock(monkeypatch):
    registry = logging_caps._SecretRegistry()
    registry._permanent = _YieldingSet()
    monkeypatch.setattr(logging_caps, "_registry", registry)
    values = [f"fake-lock-secret-{i:04d}" for i in range(400)]
    barrier = threading.Barrier(8)

    def register(chunk: list[str]) -> None:
        barrier.wait()
        for value in chunk:
            register_secret(value)

    threads = [
        threading.Thread(target=register, args=(values[i::8],)) for i in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not any(t.is_alive() for t in threads)
    assert set(values) <= registry._values


def test_redaction_reentered_while_compiling_does_not_deadlock(monkeypatch):
    """A finalizer that logs during a compile re-enters the formatter.

    Garbage collection can run inside ``re.compile`` and call ``__del__`` of
    an unclosed asyncio task or aiohttp session, which logs on the same
    thread. That nested redaction must complete, not wait on the outer one.
    """
    register_secret("fake-config-secret-1")
    redact_secrets("warm up")
    real_secret_pattern = logging_caps._secret_pattern
    nested: list[str] = []

    def secret_pattern_with_finalizer(value: str) -> str:
        if not nested:
            nested.append("")
            nested[0] = redact_secrets("Task was destroyed: fake-config-secret-1")
        return real_secret_pattern(value)

    monkeypatch.setattr(logging_caps, "_secret_pattern", secret_pattern_with_finalizer)
    register_secret("fake-rotated-token-1", slot="x:access_token")
    outer: list[str] = []
    thread = threading.Thread(
        target=lambda: outer.append(redact_secrets("fake-rotated-token-1")),
        daemon=True,
    )

    thread.start()
    thread.join(timeout=10)

    assert not thread.is_alive(), "nested redaction deadlocked"
    assert nested == ["Task was destroyed: ***"]
    assert outer == ["***"]


def test_scheme_less_proxy_password_is_registered(monkeypatch):
    """httpx reads "user:pass@host:port" as an http:// proxy."""
    _clear_env_proxies(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "user:fake-pw-secret-123456@proxy.invalid:3128")

    register_proxy_secrets(None)

    assert redact_secrets("auth fake-pw-secret-123456") == "auth ***"


def test_secret_in_python_repr_with_both_quote_types_is_redacted():
    secret = "fake'quote\"and\\slash-secret"
    register_secret(secret)

    logged = repr({"token": secret})
    assert "\\'" in logged
    assert "\\\\" in logged

    assert redact_secrets(logged) == "{'token': '***'}"


def test_backslash_has_no_overlapping_alternatives():
    """A raw and a doubled backslash overlap. Offering both at every backslash
    of a secret backtracks exponentially, so the doubled form lives in a
    separate whole-secret alternative instead."""
    assert logging_caps._encoded_char("\\") == r"(?:\\|%(?i:5C))"
    secret = "ab" + "\\" * 12 + "cdef"
    register_secret(secret)

    assert redact_secrets("ab" + "\\" * 24) == "ab" + "\\" * 24
    assert redact_secrets(f"x {secret} y") == "x *** y"
    assert redact_secrets(repr(secret)) == "'***'"


def test_secret_with_undecodable_byte_from_environment_keeps_redaction_working(
    monkeypatch,
):
    """A non-UTF-8 byte in HTTPS_PROXY reaches Python as a lone surrogate."""
    _clear_env_proxies(monkeypatch)
    monkeypatch.setenv(
        "HTTPS_PROXY", "http://user:fake-p\udce9ss-word-1@proxy.invalid:1"
    )
    register_secret("FAKESUPERSECRETVALUE123")

    register_proxy_secrets(None)

    assert redact_secrets("after: token=FAKESUPERSECRETVALUE123") == "after: token=***"
    assert redact_secrets("fake-p\udce9ss-word-1") == "***"
    assert redact_secrets("fake-p%E9ss-word-1") == "***"


def test_secret_whose_pattern_cannot_be_built_is_still_redacted_raw(monkeypatch):
    real_secret_pattern = logging_caps._secret_pattern

    def failing_for_one(value: str) -> str:
        if value == "fake:unbuildable-secret":
            raise ValueError("simulated build failure")
        return real_secret_pattern(value)

    monkeypatch.setattr(logging_caps, "_secret_pattern", failing_for_one)
    register_secret("fake:other-secret-value")
    register_secret("fake:unbuildable-secret")

    assert redact_secrets("a fake:unbuildable-secret b") == "a *** b"
    assert redact_secrets("a fake%3Aother-secret-value b") == "a *** b"


def test_failed_compile_keeps_the_last_good_pattern_and_url_scrub(monkeypatch):
    register_secret("fake-earlier-secret-1")
    assert redact_secrets("fake-earlier-secret-1") == "***"
    monkeypatch.setattr(logging_caps, "_secret_pattern", lambda value: "(")
    register_secret("fake-later-secret-22")

    text = redact_secrets("fake-earlier-secret-1 GET https://api.invalid/x?k=v")

    assert text == "*** GET https://api.invalid/x?***"


def test_formatter_never_prints_the_raw_record_when_a_build_fails(monkeypatch):
    stream = _redacting_root(monkeypatch)
    register_secret("FAKESUPERSECRETVALUE123")
    redact_secrets("warm up")
    monkeypatch.setattr(logging_caps, "_secret_pattern", lambda value: "(")
    register_secret("fake-later-secret-22")

    logging.getLogger("lib").error("after: token=FAKESUPERSECRETVALUE123")

    assert stream.getvalue() == "[ERROR] after: token=***\n"
