"""IMAP connection timeout and recovery tests for EmailChannel (#1079)."""

from __future__ import annotations

import asyncio
import imaplib
import socket
import threading
from email.message import EmailMessage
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
    drop_after_first_search: bool = False,
    message_body: str | None = None,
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
        if cmd == "UID" and len(parts) > 2:
            sub = parts[2].split(None, 1)
            cmd = sub[0].upper()

        if cmd == "CAPABILITY":
            conn.sendall(b"* CAPABILITY IMAP4rev1\r\n")
            conn.sendall(f"{tag} OK CAPABILITY completed\r\n".encode())
        elif cmd == "LOGIN":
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
            ids = b" 1" if message_body is not None else b""
            conn.sendall(b"* SEARCH" + ids + b"\r\n")
            conn.sendall(f"{tag} OK SEARCH completed\r\n".encode())
            if drop_after_first_search and searches == 1:
                return
        elif cmd == "FETCH":
            raw = _sample_rfc822(message_body or "empty")
            conn.sendall(
                f"* 1 FETCH (RFC822 {{{len(raw)}}}\r\n".encode()
                + raw
                + b")\r\n"
                + f"{tag} OK FETCH completed\r\n".encode()
            )
        elif cmd == "STORE":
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


def test_stop_during_connect_discards_stale_connection(monkeypatch):
    """If stop/_cleanup runs while start() is connecting, the stale connection is discarded."""
    entered_login = threading.Event()
    release_login = threading.Event()

    fake_conn = Mock()
    fake_conn.sock = Mock()

    def _slow_login(_user, _pw):
        entered_login.set()
        release_login.wait(timeout=2)
        return "OK", [b"logged in"]

    fake_conn.login.side_effect = _slow_login
    fake_conn.select.return_value = ("OK", [b"1"])
    monkeypatch.setattr(imaplib, "IMAP4", lambda *args, **kwargs: fake_conn)

    ch = EmailChannel(
        EmailConfig(
            imap_host="imap.example.com",
            imap_port=143,
            imap_username="bot@example.com",
            imap_password="secret",
            imap_use_ssl=False,
        )
    )

    async def _run():
        gen = ch._imap_generation
        loop = asyncio.get_running_loop()
        connect_task = loop.run_in_executor(None, ch._connect_imap_for, gen)
        assert await asyncio.to_thread(entered_login.wait, 2)
        await ch._cleanup()
        release_login.set()
        await connect_task

    asyncio.run(_run())
    assert ch._imap is None
    assert ch._pending_imap is None
    fake_conn.shutdown.assert_called()


def test_stop_during_poll_skips_stale_delivery(monkeypatch):
    """If _cleanup runs while a poll is in flight, stale fetched messages are not delivered."""
    entered_fetch = threading.Event()
    release_fetch = threading.Event()
    delivered: list[dict] = []

    ch = EmailChannel(
        EmailConfig(
            imap_host="imap.example.com",
            imap_port=143,
            imap_username="bot@example.com",
            imap_password="secret",
            imap_use_ssl=False,
        )
    )

    def _slow_fetch(_gen):
        entered_fetch.set()
        release_fetch.wait(timeout=2)
        return [{"from_addr": "alice@example.com", "body": "stale"}]

    async def _record(m):
        delivered.append(m)

    monkeypatch.setattr(ch, "_fetch_unseen", _slow_fetch)
    monkeypatch.setattr(ch, "_process_email", _record)

    async def _run():
        poll_task = asyncio.create_task(ch._poll_once())
        assert await asyncio.to_thread(entered_fetch.wait, 2)
        await ch._cleanup()
        release_fetch.set()
        await poll_task

    asyncio.run(_run())
    assert delivered == []
    assert ch._imap is None


def _serve_uid_mailbox(
    conn: socket.socket,
    stop: threading.Event,
    *,
    mailbox: dict,
    drop_fetch: bool = False,
) -> None:
    r"""Fake IMAP server that marks mail \Seen on UID FETCH and can drop mid-body."""
    conn.settimeout(2.0)
    conn.sendall(b"* OK local fake IMAP ready\r\n")
    while not stop.is_set():
        try:
            line = _readline(conn)
        except OSError:
            return
        if not line:
            return
        parts = line.split(None, 3)
        tag = parts[0]
        cmd = parts[1].upper() if len(parts) > 1 else ""
        if cmd == "CAPABILITY":
            conn.sendall(b"* CAPABILITY IMAP4rev1\r\n")
            conn.sendall(f"{tag} OK CAPABILITY completed\r\n".encode())
        elif cmd == "LOGIN":
            conn.sendall(f"{tag} OK LOGIN completed\r\n".encode())
        elif cmd == "SELECT":
            conn.sendall(f"* {len(mailbox['messages'])} EXISTS\r\n".encode())
            conn.sendall(f"{tag} OK [READ-WRITE] SELECT completed\r\n".encode())
        elif cmd == "NOOP":
            conn.sendall(f"{tag} OK NOOP completed\r\n".encode())
        elif cmd == "UID" and len(parts) >= 3:
            subcmd = parts[2].upper()
            arg = parts[3] if len(parts) > 3 else ""
            if subcmd == "SEARCH":
                unseen = [
                    str(uid)
                    for uid in sorted(mailbox["messages"])
                    if uid not in mailbox["seen"]
                ]
                ids = (" " + " ".join(unseen)).encode() if unseen else b""
                conn.sendall(b"* SEARCH" + ids + b"\r\n")
                conn.sendall(f"{tag} OK UID SEARCH completed\r\n".encode())
            elif subcmd == "FETCH":
                uid = int(arg.split()[0])
                mailbox["fetch_attempts"].append(uid)
                # Server marks the mail as \Seen when FETCH (RFC822) starts.
                mailbox["seen"].add(uid)
                raw = mailbox["messages"][uid]
                if drop_fetch:
                    # Send header + half of the literal, then close the socket.
                    conn.sendall(
                        f"* 1 FETCH (UID {uid} RFC822 {{{len(raw)}}}\r\n".encode()
                        + raw[: len(raw) // 2]
                    )
                    return
                conn.sendall(
                    b"* 2 FETCH (FLAGS (\\Seen))\r\n"
                    + f"* 1 FETCH (UID {uid} RFC822 {{{len(raw)}}}\r\n".encode()
                    + raw
                    + b")\r\n"
                    + f"{tag} OK UID FETCH completed\r\n".encode()
                )
            elif subcmd == "STORE":
                uid = int(arg.split()[0])
                mailbox["seen"].add(uid)
                conn.sendall(f"{tag} OK UID STORE completed\r\n".encode())
        elif cmd == "LOGOUT":
            conn.sendall(b"* BYE logging out\r\n")
            conn.sendall(f"{tag} OK LOGOUT completed\r\n".encode())
            return
        else:
            conn.sendall(f"{tag} OK {cmd} completed\r\n".encode())


def test_interrupted_fetch_retried_by_uid_even_when_marked_seen():
    r"""If the connection drops mid-FETCH after the server marks the mail \Seen,
    the next poll retries that UID and delivers the mail."""
    mailbox = {
        "messages": {42: _sample_rfc822("do not lose me", "<uid-42@example.com>")},
        "seen": set(),
        "fetch_attempts": [],
    }
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_uid_mailbox(c, s, mailbox=mailbox, drop_fetch=True),
            lambda c, s: _serve_uid_mailbox(c, s, mailbox=mailbox, drop_fetch=False),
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

        # Poll 1: server marks UID 42 as \Seen, sends half of RFC822, drops connection.
        assert ch._fetch_unseen() == []
        assert 42 in mailbox["seen"]
        assert mailbox["fetch_attempts"] == [42]

        # Poll 2: UID SEARCH UNSEEN is empty, but UID 42 is retried and delivered.
        msgs = ch._fetch_unseen()
        assert len(msgs) == 1
        assert "do not lose me" in msgs[0]["body"]
        assert mailbox["fetch_attempts"] == [42, 42]

        # Poll 3: already delivered and cleared from retry queue; not fetched again.
        assert ch._fetch_unseen() == []
        assert mailbox["fetch_attempts"] == [42, 42]
    finally:
        server.close()


def test_interrupted_fetch_stops_after_three_retries():
    """A mail whose FETCH keeps failing is retried at most three more times."""
    mailbox = {
        "messages": {99: _sample_rfc822("always drops", "<uid-99@example.com>")},
        "seen": set(),
        "fetch_attempts": [],
    }
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_uid_mailbox(c, s, mailbox=mailbox, drop_fetch=True)
            for _ in range(5)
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

        # Initial poll + 3 retries = 4 FETCH attempts total.
        for _ in range(4):
            assert ch._fetch_unseen() == []
        assert mailbox["fetch_attempts"] == [99, 99, 99, 99]

        # Poll 5: retry budget exhausted, no more FETCH attempts for UID 99.
        assert ch._fetch_unseen() == []
        assert mailbox["fetch_attempts"] == [99, 99, 99, 99]
    finally:
        server.close()


def test_failed_store_after_fetch_does_not_redeliver(monkeypatch):
    """If UID STORE fails after UID FETCH succeeded, the mail is returned once
    and is not queued for retry."""
    ch = EmailChannel(EmailConfig(mark_seen=True))
    monkeypatch.setattr(ch, "_reconnect_imap", lambda: None)
    raw = _sample_rfc822("delivered once", "<once@example.com>")
    conn = Mock()

    def _uid(cmd, *args):
        cmd_u = cmd.upper()
        if cmd_u == "SEARCH":
            return ("OK", [b"7"])
        if cmd_u == "FETCH":
            return ("OK", [(b"1 (UID 7 RFC822)", raw)])
        if cmd_u == "STORE":
            raise imaplib.IMAP4.error("store failed")
        raise AssertionError(f"Unexpected UID command: {cmd}")

    conn.uid.side_effect = _uid
    ch._imap = conn

    msgs = ch._fetch_unseen()
    assert len(msgs) == 1
    assert "delivered once" in msgs[0]["body"]
    assert ch._retry_uids == {}
