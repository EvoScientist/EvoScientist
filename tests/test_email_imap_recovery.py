"""IMAP connection timeout and recovery tests for EmailChannel (#1079)."""

from __future__ import annotations

import asyncio
import imaplib
import socket
import threading
import time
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
    raw_messages: dict[str, bytes] | None = None,
    mailbox_provider=None,
    uidvalidity: str = "1",
    on_login: tuple[threading.Event, threading.Event] | None = None,
    on_search: tuple[threading.Event, threading.Event] | None = None,
    on_fetch: tuple[threading.Event, threading.Event] | None = None,
    commands_seen: list[str] | None = None,
    stored_ids: list[str] | None = None,
    seen_ids: list[str] | None = None,
) -> None:
    conn.settimeout(2.0)
    conn.sendall(b"* OK local fake IMAP ready\r\n")
    state = "NONAUTH"
    searches = 0
    server_seen: set[str] = set()

    def _current_entries() -> list[tuple[str, str, bytes]]:
        """Return [(seq_str, uid_str, raw_bytes), ...] for the current mailbox."""
        if mailbox_provider is not None:
            raw_list = mailbox_provider()
            return [
                (str(idx), str(uid), body)
                for idx, (uid, body) in enumerate(raw_list, start=1)
            ]
        if raw_messages is not None:
            return [
                (str(idx), str(uid), body)
                for idx, (uid, body) in enumerate(raw_messages.items(), start=1)
            ]
        if message_body is not None or raw_message is not None:
            raw = (
                raw_message
                if raw_message is not None
                else _sample_rfc822(message_body or "empty")
            )
            return [("1", "1", raw)]
        return []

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
        arg = parts[2] if len(parts) > 2 else ""
        is_uid = False
        if cmd == "UID" and arg:
            sub = arg.split(None, 1)
            cmd = sub[0].upper()
            arg = sub[1] if len(sub) > 1 else ""
            is_uid = True
        if commands_seen is not None:
            commands_seen.append(f"UID {cmd}" if is_uid else cmd)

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
                conn.sendall(
                    f"* OK [UIDVALIDITY {uidvalidity}] UIDs valid\r\n".encode()
                )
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
            if on_search is not None:
                entered, release = on_search
                entered.set()
                release.wait(timeout=5.0)
            if silent_on_search:
                stop.wait(timeout=5.0)
                return
            searches += 1
            entries = _current_entries()
            unseen = [
                (uid if is_uid else seq)
                for seq, uid, _ in entries
                if uid not in server_seen
            ]
            ids = (" " + " ".join(unseen)).encode() if unseen else b""
            conn.sendall(b"* SEARCH" + ids + b"\r\n")
            conn.sendall(f"{tag} OK SEARCH completed\r\n".encode())
            if drop_after_first_search and searches == 1:
                return
        elif cmd == "FETCH":
            fetch_args = arg
            target = fetch_args.split()[0] if fetch_args else "1"
            if on_fetch is not None and target == "2":
                entered, release = on_fetch
                entered.set()
                release.wait(timeout=5.0)
            entries = _current_entries()
            match = next(
                (e for e in entries if (e[1] if is_uid else e[0]) == target),
                None,
            )
            if match is None:
                conn.sendall(f"{tag} OK FETCH completed\r\n".encode())
                continue
            seq, uid, raw = match
            if "PEEK" not in fetch_args.upper():
                server_seen.add(uid)
                if seen_ids is not None and uid not in seen_ids:
                    seen_ids.append(uid)
            uid_prefix = f"UID {uid} " if is_uid else ""
            conn.sendall(
                f"* {seq} FETCH ({uid_prefix}BODY[] {{{len(raw)}}}\r\n".encode()
                + raw
                + b")\r\n"
                + f"{tag} OK FETCH completed\r\n".encode()
            )
        elif cmd == "STORE":
            if arg:
                target = arg.split()[0]
                entries = _current_entries()
                match = next(
                    (e for e in entries if (e[1] if is_uid else e[0]) == target),
                    None,
                )
                uid = match[1] if match is not None else target
                if stored_ids is not None:
                    stored_ids.append(uid)
                if "\\SEEN" in arg.upper():
                    server_seen.add(uid)
                    if seen_ids is not None and uid not in seen_ids:
                        seen_ids.append(uid)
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


def test_cleanup_does_not_block_event_loop_while_pending_login_waits(monkeypatch):
    """Stopping while a pending connection blocks in LOGIN must return promptly
    without waiting for the socket timeout on the event loop."""
    login_entered = threading.Event()
    release_login = threading.Event()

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
                return

    server = _LocalIMAPServer(
        [
            conn1_drop_on_noop,
            lambda c, s: _serve_session(
                c,
                s,
                on_login=(login_entered, release_login),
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
            )
        )
        await ch.start()
        assert await asyncio.to_thread(login_entered.wait, 3.0)
        t0 = time.monotonic()
        await ch.stop()
        elapsed = time.monotonic() - t0
        assert elapsed < 0.8, f"stop() blocked event loop for {elapsed:.2f}s"

    try:
        monkeypatch.setattr(EmailChannel, "_imap_timeout", 2.0)
        asyncio.run(_run())
    finally:
        release_login.set()
        server.close()


def test_failed_constructor_after_restart_does_not_discard_new_connection(monkeypatch):
    """A stale IMAP constructor failure (conn is None) must not discard a newly
    installed connection after stop/restart."""
    ctor_entered = threading.Event()
    release_ctor = threading.Event()

    def _failing_imap(*args, **kwargs):
        ctor_entered.set()
        release_ctor.wait(timeout=3.0)
        raise OSError("timed out connecting")

    monkeypatch.setattr(imaplib, "IMAP4", _failing_imap)

    ch = EmailChannel(
        EmailConfig(
            imap_host="imap.example.com",
            imap_port=143,
            imap_username="bot@example.com",
            imap_password="secret",
            imap_use_ssl=False,
        )
    )
    gen0 = ch._imap_generation
    worker = threading.Thread(target=ch._connect_imap_for, args=(gen0,), daemon=True)
    worker.start()
    assert ctor_entered.wait(timeout=3.0)

    # Simulate stop (bump generation) + restart installing a brand-new connection.
    new_conn = Mock()
    with ch._imap_lock:
        ch._imap_generation += 1
        ch._imap = new_conn

    release_ctor.set()
    worker.join(timeout=3.0)

    assert ch._imap is new_conn
    new_conn.shutdown.assert_not_called()


def test_stop_during_poll_once_never_marks_undelivered_messages_seen(monkeypatch):
    """If stop() cancels _poll_once() while fetching messages, none of the
    undelivered messages may be marked \\Seen."""
    fetch_entered = threading.Event()
    release_fetch = threading.Event()
    stored_ids: list[str] = []
    seen_ids: list[str] = []

    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(
                c,
                s,
                raw_messages={
                    "1": _sample_rfc822("first body", "<m1@example.com>"),
                    "2": _sample_rfc822("second body", "<m2@example.com>"),
                },
                on_fetch=(fetch_entered, release_fetch),
                stored_ids=stored_ids,
                seen_ids=seen_ids,
            )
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
        assert await asyncio.to_thread(fetch_entered.wait, 3.0)
        await ch.stop()
        release_fetch.set()
        await asyncio.sleep(0.15)
        assert ch._queue.empty()

    try:
        monkeypatch.setattr(EmailChannel, "_imap_timeout", 2.0)
        asyncio.run(_run())
        assert stored_ids == []
        assert seen_ids == []
    finally:
        release_fetch.set()
        server.close()


def test_local_attachment_write_error_skips_only_failing_message_and_fetches_later_mail(
    tmp_path, monkeypatch
):
    """An attachment write error on message 1 must not abort fetching message 2
    or drop the healthy IMAP session."""
    stored_ids: list[str] = []
    seen_ids: list[str] = []
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(
                c,
                s,
                raw_messages={
                    "1": _sample_with_attachment(),
                    "2": _sample_rfc822("second mail ok", "<m2@example.com>"),
                },
                stored_ids=stored_ids,
                seen_ids=seen_ids,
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
        msgs = ch._fetch_unseen()
        assert len(msgs) == 1
        assert msgs[0]["body"].strip() == "second mail ok"
        assert ch._imap is first_conn
        assert stored_ids == ["2"]
        assert seen_ids == ["2"]
        assert server.connections == 1
    finally:
        server.close()


def test_mark_seen_false_advances_past_20_unread_messages_without_marking_seen():
    """With 21 unread messages and mark_seen=False, repeated polls must deliver
    all 21 (including message 1) without setting \\Seen on the server."""
    seen_ids: list[str] = []
    raw_messages = {
        str(i): _sample_rfc822(f"msg-{i}", f"<m{i}@example.com>") for i in range(1, 22)
    }
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(
                c,
                s,
                raw_messages=raw_messages,
                seen_ids=seen_ids,
            )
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
                mark_seen=False,
            )
        )
        delivered: list[str] = []

        async def _capture(m: dict) -> None:
            delivered.append(m["body"].strip())

        ch._process_email = _capture  # type: ignore[method-assign]
        ch._connect_imap()
        await ch._poll_once()
        await ch._poll_once()
        await ch._poll_once()
        return delivered

    try:
        delivered = asyncio.run(_run())
        assert len(delivered) == 21
        assert "msg-1" in delivered
        assert set(delivered) == {f"msg-{i}" for i in range(1, 22)}
        assert seen_ids == []
    finally:
        server.close()


def test_unknown_charset_does_not_abort_batch():
    """An email declaring an unknown charset must not abort fetching later mail."""
    bad_charset_raw = (
        b"From: alice@example.com\r\n"
        b"To: bot@example.com\r\n"
        b"Subject: Bad Charset\r\n"
        b"Message-ID: <bad-charset@example.com>\r\n"
        b'Content-Type: text/plain; charset="x-unknown-encoding"\r\n'
        b"\r\n"
        b"hello with unknown charset\r\n"
    )
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(
                c,
                s,
                raw_messages={
                    "1": bad_charset_raw,
                    "2": _sample_rfc822("second valid mail", "<m2@example.com>"),
                },
            )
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
        ch._connect_imap()
        msgs = ch._fetch_unseen()
        bodies = [m["body"].strip() for m in msgs]
        assert "second valid mail" in bodies
        assert "hello with unknown charset" in bodies
    finally:
        server.close()


def test_mark_seen_false_delivers_new_mail_after_expunge_and_respects_uidvalidity():
    """With mark_seen=False, tracking UIDs (scoped by UIDVALIDITY) delivers a new
    message that reuses sequence number 1 after an expunge, preserves progress
    across ordinary reconnects, and resets progress if UIDVALIDITY changes."""
    mailbox: list[tuple[str, bytes]] = [
        ("101", _sample_rfc822("message A", "<a@example.com>")),
    ]
    seen_ids: list[str] = []
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(
                c,
                s,
                mailbox_provider=lambda: list(mailbox),
                uidvalidity="1",
                seen_ids=seen_ids,
            ),
            lambda c, s: _serve_session(
                c,
                s,
                mailbox_provider=lambda: list(mailbox),
                uidvalidity="1",
                seen_ids=seen_ids,
            ),
            lambda c, s: _serve_session(
                c,
                s,
                mailbox_provider=lambda: list(mailbox),
                uidvalidity="2",
                seen_ids=seen_ids,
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
                mark_seen=False,
            )
        )
        delivered: list[str] = []

        async def _capture(m: dict) -> None:
            delivered.append(m["body"].strip())

        ch._process_email = _capture  # type: ignore[method-assign]
        ch._connect_imap()

        # Poll 1: delivers message A (seq 1, UID 101).
        await ch._poll_once()
        assert delivered == ["message A"]

        # Another client expunges message A and message B arrives at seq 1 (UID 102).
        mailbox[:] = [("102", _sample_rfc822("message B", "<b@example.com>"))]
        await ch._poll_once()
        assert delivered == ["message A", "message B"]

        # Ordinary reconnect with same UIDVALIDITY=1 preserves progress (no duplicate).
        ch._discard_imap()
        await ch._poll_once()
        assert delivered == ["message A", "message B"]

        # Reconnect with new UIDVALIDITY=2 resets cache even if UID 102 is reused.
        mailbox[:] = [("102", _sample_rfc822("message C", "<c@example.com>"))]
        ch._discard_imap()
        await ch._poll_once()
        assert delivered == ["message A", "message B", "message C"]
        assert seen_ids == []

    try:
        asyncio.run(_run())
    finally:
        server.close()


def test_stop_interrupts_active_socket_blocked_in_search(monkeypatch):
    """stop() must interrupt an active IMAP socket blocked in SEARCH instead of
    waiting for the full socket timeout."""
    search_entered = threading.Event()
    release_search = threading.Event()
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(
                c,
                s,
                silent_on_search=True,
                on_search=(search_entered, release_search),
            )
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
            )
        )
        await ch.start()
        assert await asyncio.to_thread(search_entered.wait, 3.0)
        t0 = time.monotonic()
        await ch.stop()
        elapsed = time.monotonic() - t0
        assert elapsed < 0.8, f"stop() waited {elapsed:.2f}s for active SEARCH"

    try:
        monkeypatch.setattr(EmailChannel, "_imap_timeout", 2.0)
        asyncio.run(_run())
    finally:
        release_search.set()
        server.close()


def test_stale_poll_worker_does_not_prune_new_generation_processed_ids():
    """A stale poll worker from generation N must not prune IDs recorded by a
    restarted generation N+1 when mark_seen=False."""
    search_entered = threading.Event()
    release_search = threading.Event()
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(
                c,
                s,
                raw_messages={"101": _sample_rfc822("old", "<old@example.com>")},
                on_search=(search_entered, release_search),
            )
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
                mark_seen=False,
            )
        )
        ch._connect_imap()
        gen0 = ch._imap_generation
        worker = threading.Thread(
            target=ch._fetch_unseen_for_poll, args=(gen0,), daemon=True
        )
        worker.start()
        assert search_entered.wait(timeout=3.0)

        # Simulate stop + restart recording a new generation's processed UID.
        with ch._imap_lock:
            ch._imap_generation += 1
            ch._processed_unseen_mids.add(b"999")

        release_search.set()
        worker.join(timeout=3.0)
        assert b"999" in ch._processed_unseen_mids
    finally:
        release_search.set()
        server.close()


def _attachment_rfc822(body: str, msg_id: str, filename: str = "file.bin") -> bytes:
    msg = EmailMessage()
    msg["From"] = "alice@example.com"
    msg["To"] = "bot@example.com"
    msg["Subject"] = f"Subject {msg_id}"
    msg["Message-ID"] = msg_id
    msg.set_content(body)
    msg.add_attachment(
        b"payload-bytes",
        maintype="application",
        subtype="octet-stream",
        filename=filename,
    )
    return msg.as_bytes()


def test_mark_seen_true_rotates_past_20_failing_attachments_to_deliver_older_mail(
    monkeypatch, tmp_path
):
    """With mark_seen=True, 21 unread messages, and persistent attachment-write
    failures on messages 2-21, a subsequent poll must rotate past the failing
    window so valid text-only message 1 is fetched and marked Seen while the
    failing messages stay unread and retryable once storage recovers."""
    raw_messages: dict[str, bytes] = {
        "1": _sample_rfc822("valid-oldest", "<msg-1@example.com>")
    }
    for i in range(2, 22):
        raw_messages[str(i)] = _attachment_rfc822(
            f"attach-{i}", f"<msg-{i}@example.com>", f"f{i}.bin"
        )

    seen_ids: list[str] = []
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(
                c,
                s,
                raw_messages=raw_messages,
                seen_ids=seen_ids,
            )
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
        ch._media_path = lambda name: tmp_path / name

        orig_write_bytes = Path.write_bytes
        disk_broken = [True]

        def flaky_write_bytes(self: Path, data: bytes) -> int:
            if disk_broken[0]:
                raise OSError("disk full")
            return orig_write_bytes(self, data)

        monkeypatch.setattr(Path, "write_bytes", flaky_write_bytes)

        published: list[str] = []

        async def _record(m: dict) -> None:
            published.append(m["body"].strip())

        ch._process_email = _record  # type: ignore[method-assign]

        async def _run() -> None:
            ch._connect_imap()
            try:
                # Poll 1 attempts newest 20 (messages 2..21), all fail attachment writes.
                await ch._poll_once()
                assert published == []
                assert seen_ids == []

                # Poll 2 rotates past the 20 failed messages and delivers valid message 1.
                await ch._poll_once()
                assert published == ["valid-oldest"]
                assert seen_ids == ["1"]

                # Storage recovers: Poll 3 retries all 20 previously failed messages.
                disk_broken[0] = False
                await ch._poll_once()
                assert len(published) == 21
                assert len(seen_ids) == 21
            finally:
                await ch._cleanup()

        asyncio.run(_run())
    finally:
        server.close()


def test_failed_messages_rotate_in_bounded_batches_when_over_20_fail(
    monkeypatch, tmp_path
):
    """When more than 20 messages fail persistently, retries remain bounded to
    20 per poll and rotate fairly across all deferred messages."""
    raw_messages: dict[str, bytes] = {
        "1": _sample_rfc822("valid-msg-1", "<msg-1@example.com>")
    }
    for i in range(2, 27):
        raw_messages[str(i)] = _attachment_rfc822(
            f"attach-{i}", f"<msg-{i}@example.com>", f"f{i}.bin"
        )

    commands_seen: list[str] = []
    seen_ids: list[str] = []
    server = _LocalIMAPServer(
        [
            lambda c, s: _serve_session(
                c,
                s,
                raw_messages=raw_messages,
                commands_seen=commands_seen,
                seen_ids=seen_ids,
            )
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
        ch._media_path = lambda name: tmp_path / name

        orig_write_bytes = Path.write_bytes
        disk_broken = [True]

        def flaky_write_bytes(self: Path, data: bytes) -> int:
            if disk_broken[0]:
                raise OSError("disk full")
            return orig_write_bytes(self, data)

        monkeypatch.setattr(Path, "write_bytes", flaky_write_bytes)

        published: list[str] = []

        async def _record(m: dict) -> None:
            published.append(m["body"].strip())

        ch._process_email = _record  # type: ignore[method-assign]

        async def _run() -> None:
            ch._connect_imap()
            try:
                # Poll 1: fetches newest 20 (7..26), all fail.
                commands_seen.clear()
                await ch._poll_once()
                assert commands_seen.count("FETCH") == 20
                assert published == []

                # Poll 2: fetches fresh 1..6 + 14 deferred (bounded to 20); msg 1 succeeds.
                commands_seen.clear()
                await ch._poll_once()
                assert commands_seen.count("FETCH") == 20
                assert published == ["valid-msg-1"]
                assert seen_ids == ["1"]

                # Storage recovers: Poll 3 & Poll 4 drain the remaining 25 in bounded batches.
                disk_broken[0] = False
                commands_seen.clear()
                await ch._poll_once()
                assert commands_seen.count("FETCH") == 20
                assert len(published) == 21

                commands_seen.clear()
                await ch._poll_once()
                assert commands_seen.count("FETCH") == 5
                assert len(published) == 26
                assert len(seen_ids) == 26
            finally:
                await ch._cleanup()

        asyncio.run(_run())
    finally:
        server.close()
