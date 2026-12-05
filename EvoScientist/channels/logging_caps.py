"""Shared caps for loggers whose output can carry channel credentials.

HTTP request URLs can embed channel credentials: Telegram's Bot API puts the
bot token in the URL path, and DingTalk/WeCom send access_token as a query
parameter. ``httpx`` logs every request URL at INFO and ``python-telegram-bot``
logs its API URL at DEBUG. Feishu's long connection goes through ``websockets``,
which logs the handshake request path, query string included, at DEBUG.
``slack_sdk`` logs every Web API response body at DEBUG, and the Socket Mode
connection URL in it carries a ticket; it also logs a proxy URL it reads from
the environment. These loggers are capped above the level at which they print
those URLs.

Caps cannot reach ERROR records or tracebacks whose exception text quotes a
URL, such as a connect timeout to a ticketed WebSocket URL. The root handlers
therefore also scrub the userinfo and query of every URL they write.

Secrets outside a URL's query or userinfo, such as a token in a Bot API path or
echoed back in a library's exception text, are caught by value instead: the
channels register the secrets they know with ``register_secret()``, and the
root handlers replace every registered value they write.
"""

import logging
import re
import string
import threading
from urllib.parse import unquote, urlsplit
from urllib.request import getproxies

# Logger name -> cap level. The cap sits above the level at which the logger
# prints the credential-bearing URL, which keeps the URL out of the log.
CREDENTIAL_URL_LOGGERS: dict[str, int] = {
    "httpx": logging.WARNING,
    "httpcore": logging.WARNING,
    "telegram": logging.INFO,
    "websockets": logging.INFO,
    "slack_sdk": logging.INFO,
}


def quiet_credential_url_loggers() -> None:
    """Cap the loggers that print credential-bearing HTTP URLs."""
    for name, level in CREDENTIAL_URL_LOGGERS.items():
        logging.getLogger(name).setLevel(level)


# Everything between the scheme and the last "@" of the authority: a proxy
# password written with a raw "@" still ends up inside the match.
_URL_USERINFO_RE = re.compile(r"(://)[^\s/?#]*@")
# The query, up to whitespace or a quote, so a URL quoted inside an exception
# message keeps its closing quote. Commas and brackets are valid inside a query.
# The query is optional so that a URL without one is consumed in one step:
# requiring it rescans a long run of text once per "://" in it.
_URL_QUERY_RE = re.compile(r"(://[^\s?#]*)(\?[^\s'\"]*)?")


def scrub_url_secrets(text: str) -> str:
    """*text* with the userinfo and query of every URL replaced by ``***``.

    Proxy URLs carry a password in their userinfo, and connection tickets and
    access tokens ride in query strings.
    """
    if "://" not in text:
        return text
    text = _URL_USERINFO_RE.sub(r"\1***@", text)
    return _URL_QUERY_RE.sub(lambda m: m[1] + ("?***" if m[2] else ""), text)


# Shorter values are left alone so a short secret cannot blank out ordinary
# words. The same floor as ``_API_KEY_MIN_LEN`` in ``llm/errors.py``.
SECRET_MIN_LEN = 12

# A rotating secret keeps its current and previous value: a token that was
# just replaced can still be valid and in flight.
_SLOT_DEPTH = 2

# RFC 3986 unreserved characters: no URL encoder escapes them.
_UNRESERVED = frozenset(string.ascii_letters + string.digits + "-._~")
# Inside a JSON string or a Python repr, a backslash is always doubled; a
# quote or "/" may or may not carry a backslash, depending on the encoder.
_STRING_ESCAPES = {"\\": r"\\\\", '"': r'\\?"', "'": r"\\?'", "/": r"\\?/"}


def _encoded_char(char: str) -> str:
    """Match *char* raw, percent-encoded, or escaped inside a string literal.

    Encoders disagree on which reserved characters they escape and on the
    case of the hex digits (``%2f``/``%2F``), so every reserved character
    matches either itself or its percent-encoded UTF-8 bytes. One value can
    then mix encodings, as yarl's query encoding does. A quote or "/" may
    also carry a JSON or repr backslash. The alternatives for one character
    all start with different characters, so matching never backtracks badly.
    """
    if char in _UNRESERVED:
        return re.escape(char)
    try:
        # An undecodable byte read from the environment arrives as a
        # surrogate escape; in a URL it appears as that original byte.
        data = char.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:
        data = char.encode("utf-8", "surrogatepass")
    encoded = "".join(f"%(?i:{byte:02X})" for byte in data)
    alternatives = [re.escape(char), encoded]
    if char == " ":
        alternatives.append(r"\+")
    if char in "\"'/":
        alternatives.append(r"\\" + re.escape(char))
    return f"(?:{'|'.join(alternatives)})"


def _secret_pattern(value: str) -> str:
    """Match *value* URL-encoded, or escaped inside a JSON string or repr.

    A string literal doubles a backslash. That form is a second, separate
    alternative rather than one more choice per character: a raw backslash
    and a doubled one overlap, and offering both at every backslash
    backtracks exponentially.
    """
    pattern = "".join(map(_encoded_char, value))
    if "\\" in value:
        escaped = "".join(_STRING_ESCAPES.get(c) or re.escape(c) for c in value)
        pattern = f"{pattern}|{escaped}"
    return pattern


def _compile(
    values: frozenset[str], last_good: re.Pattern[str] | None
) -> re.Pattern[str] | None:
    """The pattern for *values*; never raises, never redacts less than before.

    It runs inside the log formatter, where an exception would make logging
    print the unredacted record to stderr.
    """
    if not values:
        return None
    parts = []
    # Longest first, so a secret that contains another is replaced whole.
    for value in sorted(values, key=len, reverse=True):
        try:
            parts.append(_secret_pattern(value))
        except Exception:  # keep at least the raw value
            parts.append(re.escape(value))
    try:
        return re.compile("|".join(parts))
    except Exception:
        return last_good


class _SecretRegistry:
    """Secret values to replace with ``***``, usable from any thread.

    Values without a slot (configured credentials) are kept for the life of
    the process. Values registered under a slot (tokens and tickets that
    rotate) replace older values in that slot, so the number of values stays
    bounded however often they rotate.

    Writers replace the value set under the lock and never log. Readers never
    take the lock: a finalizer that logs while a pattern compiles re-enters
    the formatter on the same thread, and must not wait on itself. A reader
    compiles a new pattern when the values changed and stores it with the
    values it was built from. A pair stored late, after a newer one, only
    costs one more compile, since it no longer matches the current values.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._permanent: frozenset[str] = frozenset()
        self._slots: dict[str, tuple[str, ...]] = {}
        self._values: frozenset[str] = frozenset()
        self._compiled: tuple[frozenset[str], re.Pattern[str] | None] = (
            self._values,
            None,
        )

    def add(self, value: str, slot: str | None = None) -> None:
        with self._lock:
            if slot is None:
                if value in self._permanent:
                    return
                self._permanent = self._permanent | {value}
            else:
                history = self._slots.get(slot, ())
                if history[-1:] == (value,):
                    return
                kept = tuple(v for v in history if v != value)
                self._slots[slot] = (*kept, value)[-_SLOT_DEPTH:]
            self._values = self._permanent.union(*self._slots.values())

    def _pattern(self) -> re.Pattern[str] | None:
        values = self._values
        compiled_for, pattern = self._compiled
        if compiled_for is not values:
            pattern = _compile(values, pattern)
            self._compiled = (values, pattern)
        return pattern

    def redact(self, text: str) -> str:
        pattern = self._pattern()
        return text if pattern is None else pattern.sub("***", text)


_registry = _SecretRegistry()


def register_secret(value: object, *, slot: str | None = None) -> None:
    """Replace *value* with ``***`` in everything the root handlers write.

    The value is matched raw, percent-encoded in any mix of escapes and hex
    case, with ``+`` for a space, and escaped inside a JSON string or a
    Python repr. Values that are not strings or are shorter than
    ``SECRET_MIN_LEN`` are ignored. The formatter reads the registry when it
    formats a record, so a secret registered after logging is set up is
    still redacted.

    Pass *slot* for a secret that rotates, such as an access token or a
    connection ticket: a new value in a slot retires all but the previous one.
    """
    if isinstance(value, str) and len(value) >= SECRET_MIN_LEN:
        _registry.add(value, slot)


def register_proxy_secrets(proxy: str | None = None) -> None:
    """Register the password of *proxy* and of the proxies in the environment.

    ``getproxies()`` is what httpx and websockets read: every ``<scheme>_proxy``
    variable in any case, and the system settings on macOS and Windows.
    """
    for url in (proxy, *getproxies().values()):
        if not url or not isinstance(url, str):
            continue
        # httpx reads "user:pass@host:port" as an http:// proxy; urlsplit
        # would take "user" for the scheme and find no password.
        if "://" not in url:
            url = f"http://{url}"
        try:
            password = urlsplit(url).password
        except ValueError:  # a malformed proxy URL must not stop the channel
            continue
        if password:
            register_secret(password)
            register_secret(unquote(password))


def redact_secrets(text: str) -> str:
    """*text* with registered secrets and URL credentials replaced by ``***``."""
    return scrub_url_secrets(_registry.redact(text))


class RedactingFormatter(logging.Formatter):
    """Format with *inner*, then redact secrets from the whole text.

    Working on the formatted string covers the message, its arguments and the
    traceback, including exception text that third-party libraries build.
    """

    def __init__(self, inner: logging.Formatter | None = None) -> None:
        super().__init__()
        self._inner = inner

    def format(self, record: logging.LogRecord) -> str:
        if self._inner is not None:
            text = self._inner.format(record)
        else:
            text = super().format(record)
        return redact_secrets(text)


def redact_root_handlers() -> None:
    """Redact secrets from everything the root logger's handlers write."""
    for handler in logging.getLogger().handlers:
        if not isinstance(handler.formatter, RedactingFormatter):
            handler.setFormatter(RedactingFormatter(handler.formatter))
