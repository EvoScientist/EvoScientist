"""IMAP connection timeout and recovery tests for EmailChannel (#1079)."""

from __future__ import annotations

import asyncio
import imaplib
import socket
import threading
from email.message import EmailMessage
from pathlib import Path
from unittest.mock import Mock

import pytest

from EvoScientist.channels.base import ChannelError
from EvoScientist.channels.email.channel import EmailChannel, EmailConfig


def _sample_rfc822(body: str, msg_id: str = "<msg-1@example.com>") -> bytes:
    msg = EmailMessage()
    msg["From"] = "alice@example.com"
    msg["To"] = "bot@example.com"
    msg["Subject"] = "Ping"
    msg["Message-ID"] = msg_id
    msg.set_content(body)
    return msg.as_bytes()


class _LocalIMAPServer:
    """Minimal real TCP IMAP server for offline reconnect/timeout testing."""

    def __init__(self, handlers):
        self._handlers = list(handlers)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self.host, self.port = self._sock.getsockname()
        self.connections = 0
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            idx = self.connections
            self.connections += 1
            handler = self._handlers[idx] if idx < len(self._handlers) else None
            if handler is None:
                conn.close()
                continue
            t = threading.Thread(
                target=self._run_handler, args=(handler, conn), daemon=True
            )
            self._threads.append(t)
            t.start()

    def _run_handler(self, handler, conn: socket.socket) -> None:
        try:
            handler(conn, self._stop)
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._accept_thread.join(timeout=2)
        for t in self._threads:
            t.join(timeout=2)


def _readline(conn: socket.socket) -> str:
    buf = bytearray()
    while not buf.endswith(b"\n"):
        chunk = conn.recv(1)
        if not chunk:
            return ""
        buf.extend(chunk)
    return buf.decode("ascii", errors="replace").strip()


def _serve_session(
    conn: socket.socket,
    stop: threading.Event,
    *,
    fail_login: bool = False,
    fail_select: bool = False,
    silent_on_noop: bool = False,
    silent_on_search: bool = False,
    silent_on_store: bool = False,
    drop_after_first_search: bool = False,
    message_body: str | None = None,
    raw_message: bytes | None = None,
    on_login: tuple[threading.Event, threading.Event] | None = None,
    commands_seen: list[str] | None = None,
) -> None:
    conn.settimeout(2.0)
    conn.sendall(b"* OK local fake IMAP ready\r\n")
    state = "NONAUTH"
    searches = 0
    while not stop.is_set():
        try:
            line = _readline(conn)
        except OSError:
            return
        if not line:
            return
        parts = line.split(None, 2)
        tag = parts[0]
        cmd = parts[1].upper() if len(parts) > 1 else ""
        if commands_seen is not None:
            commands_seen.append(cmd)

        if cmd == "CAPABILITY":
            conn.sendall(b"* CAPABILITY IMAP4rev1\r\n")
            conn.sendall(f"{tag} OK CAPABILITY completed\r\n".encode())
        elif cmd == "LOGIN":
            if on_login is not None:
                entered, release = on_login
                entered.set()
                release.wait(timeout=5.0)
            if fail_login:
                conn.sendall(f"{tag} NO Authentication temporarily failed\r\n".encode())
            else:
                state = "AUTH"
                conn.sendall(f"{tag} OK LOGIN completed\r\n".encode())
        elif cmd == "SELECT":
            if state != "AUTH" and state != "SELECTED":
                conn.sendall(f"{tag} BAD SELECT illegal in state {state}\r\n".encode())
            elif fail_select:
                conn.sendall(f"{tag} NO Mailbox unavailable\r\n".encode())
            else:
                state = "SELECTED"
                conn.sendall(b"* 1 EXISTS\r\n")
                conn.sendall(f"{tag} OK [READ-WRITE] SELECT completed\r\n".encode())
        elif cmd == "NOOP":
            if silent_on_noop:
                stop.wait(timeout=5.0)
                return
            conn.sendall(f"{tag} OK NOOP completed\r\n".encode())
        elif cmd == "SEARCH":
            if state != "SELECTED":
                conn.sendall(
                    f"{tag} BAD command SEARCH illegal in state {state}, only allowed in states SELECTED\r\n".encode()
                )
                continue
            if silent_on_search:
                stop.wait(timeout=5.0)
                return
            searches += 1
            ids = (
                b" 1" if (message_body is not None or raw_message is not None) else b""
            )
            conn.sendall(b"* SEARCH" + ids + b"\r\n")
            conn.sendall(f"{tag} OK SEARCH completed\r\n".encode())
            if drop_after_first_search and searches == 1:
                return
        elif cmd == "FETCH":
            raw = (
                raw_message
                if raw_message is not None
                else _sample_rfc822(message_body or "empty")
            )
            conn.sendall(
                f"* 1 FETCH (RFC822 {{{len(raw)}}}\r\n".encode()
                + raw
                + b")\r\n"
                + f"{tag} OK FETCH completed\r\n".encode()
            )
        elif cmd == "STORE":
            if silent_on_store:
                stop.wait(timeout=5.0)
                return
            conn.sendall(f"{tag} OK STORE completed\r\n".encode())
        elif cmd == "LOGOUT":
            conn.sendall(b"* BYE logging out\r\n")
            conn.sendall(f"{tag} OK LOGOUT completed\r\n".encode())
            return
        else:
            conn.sendall(f"{tag} OK {cmd} completed\r\n".encode())


@pytest.mark.parametrize("use_ssl", [True, False])
def test_connect_imap_passes_30s_timeout(monkeypatch, use_ssl):
    captured = {}

    class DummyIMAP:
        def __init__(self, host, port, **kwargs):
            captured["host"] = host
            captured["port"] = port
            captured["kwargs"] = kwargs

        def login(self, user, password):
            return ("OK", [b"logged in"])

        def select(self, mailbox):
            return ("OK", [b"1"])

    attr = "IMAP4_SSL" if use_ssl else "IMAP4"
    monkeypatch.setattr(imaplib, attr, DummyIMAP)

    ch = EmailChannel(
        EmailConfig(
            imap_host="imap.example.com",
            imap_port=993 if use_ssl else 143,
            imap_username="bot@example.com",
            imap_password="secret",
            imap_use_ssl=use_ssl,
        )
    )
    ch._connect_imap()

    assert captured["kwargs"]["timeout"] == 30


def test_imap_recovers_after_drop_and_single_login_failure():
    """After a dropped connection and one failed login, _imap must be cleared
    so the next poll reconnects instead of getting stuck in NONAUTH."""
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(c, s, drop_after_first_search=True),
            lambda c, s: _serve_session(c, s, fail_login=True),
            lambda c, s: _serve_session(c, s, message_body="hello after retry"),
        ]
    )
    try:
        ch = EmailChannel(
            EmailConfig(
                imap_host=server.host,
                imap_port=server.port,
                imap_username="bot@example.com",
                imap_password="secret",
                imap_use_ssl=False,
            )
        )
        ch._connect_imap()
        assert ch._fetch_unseen() == []

        # Server dropped conn 1; conn 2 refuses login once (leaving conn 2 in NONAUTH).
        with pytest.raises(ChannelError, match="IMAP failed"):
            ch._fetch_unseen()
        assert ch._imap is None

        # Next poll must open conn 3, authenticate, select INBOX, and deliver the email.
        msgs = ch._fetch_unseen()
        assert len(msgs) == 1
        assert msgs[0]["body"].strip() == "hello after retry"
        assert server.connections == 3
    finally:
        server.close()


@pytest.mark.timeout(5)
def test_imap_recovers_when_open_connection_goes_silent(monkeypatch):
    """A silent IMAP connection must time out, close, and reconnect on the next poll."""
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(c, s, silent_on_noop=True),
            lambda c, s: _serve_session(c, s, message_body="recovered from silence"),
        ]
    )
    try:
        monkeypatch.setattr(EmailChannel, "_imap_timeout", 0.3)
        ch = EmailChannel(
            EmailConfig(
                imap_host=server.host,
                imap_port=server.port,
                imap_username="bot@example.com",
                imap_password="secret",
                imap_use_ssl=False,
            )
        )
        ch._connect_imap()
        assert ch._imap is not None
        assert ch._imap.sock.gettimeout() == pytest.approx(0.3)

        # Conn 1 hangs on NOOP -> times out -> discards conn 1 -> reconnects on conn 2.
        msgs = ch._fetch_unseen()
        assert len(msgs) == 1
        assert msgs[0]["body"].strip() == "recovered from silence"
        assert server.connections == 2
    finally:
        server.close()


def test_imap_select_failure_clears_connection():
    """A non-OK SELECT must not leave an unselected connection cached in _imap."""
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(c, s, fail_select=True),
            lambda c, s: _serve_session(c, s, message_body="after select recovery"),
        ]
    )
    try:
        ch = EmailChannel(
            EmailConfig(
                imap_host=server.host,
                imap_port=server.port,
                imap_username="bot@example.com",
                imap_password="secret",
                imap_use_ssl=False,
            )
        )
        with pytest.raises(ChannelError, match="IMAP failed"):
            ch._connect_imap()
        assert ch._imap is None

        msgs = ch._fetch_unseen()
        assert len(msgs) == 1
        assert msgs[0]["body"].strip() == "after select recovery"
    finally:
        server.close()


@pytest.mark.timeout(5)
def test_imap_mid_fetch_timeout_discards_broken_connection(monkeypatch):
    """If SEARCH times out on a silent connection, _fetch_unseen discards _imap
    so the next poll reconnects immediately."""
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(c, s, silent_on_search=True),
            lambda c, s: _serve_session(c, s, message_body="after search timeout"),
        ]
    )
    try:
        monkeypatch.setattr(EmailChannel, "_imap_timeout", 0.3)
        ch = EmailChannel(
            EmailConfig(
                imap_host=server.host,
                imap_port=server.port,
                imap_username="bot@example.com",
                imap_password="secret",
                imap_use_ssl=False,
            )
        )
        ch._connect_imap()
        assert ch._fetch_unseen() == []
        assert ch._imap is None

        msgs = ch._fetch_unseen()
        assert len(msgs) == 1
        assert msgs[0]["body"].strip() == "after search timeout"
        assert server.connections == 2
    finally:
        server.close()


def test_connect_imap_shuts_down_failed_socket(monkeypatch):
    """Failed login closes the local socket without hanging on network logout."""
    fake_conn = Mock()
    fake_conn.login.side_effect = imaplib.IMAP4.error("bad credentials")
    monkeypatch.setattr(imaplib, "IMAP4", lambda *args, **kwargs: fake_conn)

    ch = EmailChannel(
        EmailConfig(
            imap_host="imap.example.com",
            imap_port=143,
            imap_username="bot@example.com",
            imap_password="wrong",
            imap_use_ssl=False,
        )
    )
    with pytest.raises(ChannelError, match="IMAP failed"):
        ch._connect_imap()

    assert ch._imap is None
    fake_conn.shutdown.assert_called_once()


def _sample_with_attachment() -> bytes:
    msg = EmailMessage()
    msg["From"] = "alice@example.com"
    msg["To"] = "bot@example.com"
    msg["Subject"] = "With File"
    msg["Message-ID"] = "<att-1@example.com>"
    msg.set_content("see attached")
    msg.add_attachment(
        b"file-bytes",
        maintype="application",
        subtype="octet-stream",
        filename="report.bin",
    )
    return msg.as_bytes()


def test_stop_during_reconnect_does_not_publish_or_mark_seen(monkeypatch):
    """Stopping while a poll worker is mid-LOGIN must not install _imap or mark mail seen."""
    login_entered = threading.Event()
    release_login = threading.Event()
    conn2_commands: list[str] = []

    def conn1_drop_on_noop(c, s):
        c.settimeout(2.0)
        c.sendall(b"* OK ready\r\n")
        while not s.is_set():
            try:
                line = _readline(c)
            except OSError:
                return
            if not line:
                return
            parts = line.split(None, 2)
            tag, cmd = parts[0], parts[1].upper()
            if cmd == "CAPABILITY":
                c.sendall(b"* CAPABILITY IMAP4rev1\r\n")
                c.sendall(f"{tag} OK CAPABILITY completed\r\n".encode())
            elif cmd == "LOGIN":
                c.sendall(f"{tag} OK LOGIN completed\r\n".encode())
            elif cmd == "SELECT":
                c.sendall(b"* 1 EXISTS\r\n")
                c.sendall(f"{tag} OK SELECT completed\r\n".encode())
            elif cmd == "NOOP":
                return  # force reconnect on first poll

    server = _LocalIMAPServer(
        [
            conn1_drop_on_noop,
            lambda c, s: _serve_session(
                c,
                s,
                message_body="must not be consumed after stop",
                on_login=(login_entered, release_login),
                commands_seen=conn2_commands,
            ),
        ]
    )

    async def _run():
        ch = EmailChannel(
            EmailConfig(
                imap_host=server.host,
                imap_port=server.port,
                imap_username="bot@example.com",
                imap_password="secret",
                imap_use_ssl=False,
                poll_interval=0.05,
                mark_seen=True,
            )
        )
        await ch.start()
        assert await asyncio.to_thread(login_entered.wait, 3.0)
        await ch.stop()
        release_login.set()
        # Give any stray executor worker a moment to finish if not invalidated.
        await asyncio.sleep(0.15)
        assert ch._imap is None

    try:
        monkeypatch.setattr(EmailChannel, "_imap_timeout", 2.0)
        asyncio.run(_run())
        assert "SEARCH" not in conn2_commands
        assert "STORE" not in conn2_commands
    finally:
        release_login.set()
        server.close()


def test_store_seen_timeout_still_returns_fetched_message_and_discards_conn(
    monkeypatch,
):
    """A timeout on STORE \\Seen must still return the fetched message and discard _imap."""
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(
                c,
                s,
                message_body="important payload",
                silent_on_store=True,
            ),
            lambda c, s: _serve_session(c, s, message_body="next poll ok"),
        ]
    )
    try:
        monkeypatch.setattr(EmailChannel, "_imap_timeout", 0.3)
        ch = EmailChannel(
            EmailConfig(
                imap_host=server.host,
                imap_port=server.port,
                imap_username="bot@example.com",
                imap_password="secret",
                imap_use_ssl=False,
                mark_seen=True,
            )
        )
        ch._connect_imap()
        msgs = ch._fetch_unseen()
        assert len(msgs) == 1
        assert msgs[0]["body"].strip() == "important payload"
        assert ch._imap is None

        # Next poll must reconnect cleanly.
        msgs2 = ch._fetch_unseen()
        assert len(msgs2) == 1
        assert msgs2[0]["body"].strip() == "next poll ok"
        assert server.connections == 2
    finally:
        server.close()


def test_local_attachment_write_error_keeps_imap_session_and_unseen(
    tmp_path, monkeypatch
):
    """Local disk OSError writing an attachment must not drop the IMAP session or mark \\Seen."""
    commands_seen: list[str] = []
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(
                c,
                s,
                raw_message=_sample_with_attachment(),
                commands_seen=commands_seen,
            ),
        ]
    )
    try:
        ch = EmailChannel(
            EmailConfig(
                imap_host=server.host,
                imap_port=server.port,
                imap_username="bot@example.com",
                imap_password="secret",
                imap_use_ssl=False,
                mark_seen=True,
            )
        )
        ch.set_media_dir(tmp_path)
        ch._connect_imap()
        first_conn = ch._imap

        def _fail_write(self, data):
            raise PermissionError("disk full")

        monkeypatch.setattr(Path, "write_bytes", _fail_write)
        assert ch._fetch_unseen() == []
        assert ch._imap is first_conn
        assert "STORE" not in commands_seen
        assert server.connections == 1
    finally:
        server.close()
