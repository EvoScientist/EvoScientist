"""Email channel implementation using IMAP + SMTP."""

import asyncio
import contextlib
import email as email_lib
import email.utils
import html
import imaplib
import logging
import re
import smtplib
import socket
import ssl
import threading
from dataclasses import dataclass
from datetime import datetime
from email import encoders
from email.header import decode_header, make_header
from email.message import EmailMessage
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import getaddresses, parseaddr
from pathlib import Path

from ...message_meta import leading_skill_slashes
from ..base import Channel, ChannelError, RawIncoming, attachment_filename
from ..capabilities import EMAIL as EMAIL_CAPS
from ..config import BaseChannelConfig, secret_field
from ..mixins import PollingMixin

logger = logging.getLogger(__name__)


def _decode_hdr(raw: str) -> str:
    try:
        return str(make_header(decode_header(raw))) if raw else ""
    except Exception:
        return raw or ""


_BLOCKQUOTE = re.compile(
    r"<blockquote\b[^>]*>.*?</blockquote>", re.IGNORECASE | re.DOTALL
)
_BLOCKQUOTE_OPEN = re.compile(r"<blockquote\b[^>]*>.*", re.IGNORECASE | re.DOTALL)


def _drop_blockquotes(text: str) -> str:
    """Remove quoted HTML blocks. Nested quotes are removed from the inside out."""
    previous = None
    while previous != text:
        previous = text
        text = _BLOCKQUOTE.sub("\n", text)
    return _BLOCKQUOTE_OPEN.sub("\n", text)


def _strip_html(text: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    # Keep the quoted text. A new mail can ask the agent to read it.
    # The line breaks let typed_reply find the attribution above that quote.
    text = re.sub(
        r"</?(?:p|div|blockquote|li|tr|h[1-6])\b[^>]*>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(text).strip()


# A reply client puts the earlier mail under the typed answer. These are
# the lines that start that quote.
_QUOTE_START = re.compile(
    r"^(?:"
    r">"
    r"|On .+(?:wrote|写道)[:：]\s*$"
    r"|在 .+写道[:：]\s*$"
    r"|-+\s*Original Message\s*-+\s*$"
    r"|_{5,}\s*$"
    r")",
    re.IGNORECASE,
)
_ON_ATTRIBUTION = re.compile(r"^On .+(?:wrote|写道)[:：]\s*$", re.IGNORECASE)
_ON_ATTRIBUTION_START = re.compile(r"^On\b", re.IGNORECASE)
# Gmail in Chinese writes the date after 于. French clients use "a écrit".
_OTHER_ATTRIBUTION = re.compile(
    r"^(?:.+于.+写道[:：]|Le .+ a écrit\s*:)\s*$",
    re.IGNORECASE,
)
_FROM_LINE = re.compile(r"^From:\s*\S", re.IGNORECASE)
_SENT_OR_DATE = re.compile(r"^(?:Sent|Date):\s*\S", re.IGNORECASE)
# A wrapped attribution still names a date, a time, or an address.
_ATTRIBUTION_DETAIL = re.compile(
    r"@|<[^>\s]+@[^>\s]+>|\b(?:19|20)\d{2}\b|\b\d{1,2}:\d{2}\b"
)
# Phone clients put this footer under the typed answer. A longer sentence
# that only starts with the same words is left in the reply.
_MOBILE_FOOTER = re.compile(
    r"^Sent from my (?:iPhone|iPad|iPod|Galaxy|Android|Huawei|Pixel|phone)\b.*$",
    re.IGNORECASE,
)


def _quote_line_count(lines: list[str], index: int) -> int:
    """How many lines the quoted mail occupies from *index*, or 0."""
    line = lines[index].strip()
    if _QUOTE_START.match(line):
        return 1
    # Outlook quotes the earlier mail with a From line and then Sent or Date.
    # A typed sentence that only starts with From is left in the reply.
    if (
        _FROM_LINE.match(line)
        and index + 1 < len(lines)
        and _SENT_OR_DATE.match(lines[index + 1].strip())
    ):
        return 1
    if _OTHER_ATTRIBUTION.match(line) and _ATTRIBUTION_DETAIL.search(line):
        return 1
    if not _ON_ATTRIBUTION_START.match(line):
        return 0
    joined = line
    # Gmail and similar clients wrap a long attribution onto the next line.
    for extra in (1, 2):
        nxt = index + extra
        if nxt >= len(lines):
            break
        joined = f"{joined} {lines[nxt].strip()}"
        if _ON_ATTRIBUTION.match(joined) and _ATTRIBUTION_DETAIL.search(joined):
            return extra + 1
    return 0


def typed_reply(body: str) -> str:
    """The text a sender typed above the quoted mail."""
    lines = body.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    kept: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        # The signature delimiter is "-- " before the line is trimmed.
        if line.rstrip() == "--" or _MOBILE_FOOTER.match(line.strip()):
            break
        if _quote_line_count(lines, index):
            break
        kept.append(line)
        index += 1
    return "\n".join(kept).strip()


# The name each provider's mail servers put at the start of their
# ``Authentication-Results`` header, by IMAP host.
_AUTH_SERVERS = {
    "imap.gmail.com": "mx.google.com",
    "imap.googlemail.com": "mx.google.com",
}


def _parse_auth_results(header: str) -> tuple[str, list[tuple[str, str, dict]]]:
    """An ``Authentication-Results`` header as the server that wrote it and its
    ``(method, result, properties)`` entries."""
    text = re.sub(r'"[^"]*"', "quoted", header)
    while (stripped := re.sub(r"\([^()]*\)", " ", text)) != text:
        text = stripped
    server, *entries = text.lower().split(";")
    checks = []
    for entry in entries:
        pairs = [token.partition("=")[::2] for token in entry.split()]
        if pairs:
            checks.append((*pairs[0], dict(pairs[1:])))
    return (server.split() or [""])[0], checks


def _covers(verified: str, domain: str) -> bool:
    """Whether *verified* is *domain* or a parent of it, but no bare ``com``."""
    return "." in verified and f".{domain}".endswith(f".{verified}")


def _one_line(header) -> str:
    """*header* without its line breaks: Python takes one in a quoted name for the
    closing quote, and can then read an address in that name as the sender's."""
    return re.sub(r"[\r\n]", "", str(header))


def _sender_verified(msg, auth_server: str) -> bool:
    """Whether the receiving mail server *auth_server* vouches that *msg* comes
    from the domain in its ``From`` header, which anyone can write."""
    senders = getaddresses([_one_line(v) for v in msg.get_all("From", [])])
    results = msg.get_all("Authentication-Results", [])
    if len(senders) != 1 or len(msg.get_all("Subject", [])) > 1 or not results:
        return False
    # Servers add their header on top; the sender can have written lower ones.
    header = str(results[0])
    # A quoted address or an escape is the sender's text, and could imitate a
    # result.
    if '"@' in header or "\\" in header:
        return False
    server, checks = _parse_auth_results(header)
    if server != auth_server.lower():
        return False
    # Gmail breaks its lines after a ";" only: any other break is the sender's
    # first line, which started with a space.
    if server == "mx.google.com" and re.search(r"[^;\s]\s*\n", header):
        return False
    domain = senders[0][1].rpartition("@")[2].lower()
    dmarc = [c for c in checks if c[0] == "dmarc" and c[1] in ("pass", "fail")]
    if dmarc:
        _, result, props = dmarc[0]
        # rspamd names the domain that has the DMARC record, often a parent.
        return (
            len(dmarc) == 1
            and result == "pass"
            and _covers(props.get("header.from", ""), domain)
        )
    # No DMARC verdict: a signature by the sender's domain will do.
    return any(
        method == "dkim"
        and result == "pass"
        and _covers(
            props.get("header.d") or props.get("header.i", "").rpartition("@")[2],
            domain,
        )
        for method, result, props in checks
    )


@dataclass
class EmailConfig(BaseChannelConfig):
    imap_host: str = ""
    imap_port: int = 993
    imap_username: str = ""
    imap_password: str = secret_field()
    imap_mailbox: str = "INBOX"
    imap_use_ssl: bool = True
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = secret_field()
    smtp_starttls: bool = (
        True  # True=STARTTLS (port 587), False=implicit SSL (port 465)
    )
    from_address: str = ""
    poll_interval: int = 30
    mark_seen: bool = True
    max_body_chars: int = 12000
    subject_prefix: str = "Re: "
    auth_server: str = ""
    text_chunk_limit: int = 4096


class EmailChannel(Channel, PollingMixin):
    """Email channel using IMAP polling + SMTP."""

    name = "email"

    capabilities = EMAIL_CAPS
    _non_retryable_patterns = (
        *Channel._non_retryable_patterns,
        "auth",
        "login",
        "credential",
    )

    _imap_timeout: float = 30

    def __init__(self, config: EmailConfig):
        super().__init__(config)
        self._imap: imaplib.IMAP4_SSL | imaplib.IMAP4 | None = None
        self._imap_lock = threading.Lock()
        self._imap_generation: int = 0
        self._pending_imap: imaplib.IMAP4_SSL | imaplib.IMAP4 | None = None
        self._worker_state = threading.local()
        self._refused: set[str] = set()

    async def start(self) -> None:
        cfg = self.config
        if not cfg.imap_host or not cfg.imap_username:
            raise ChannelError("Email imap_host and imap_username are required")
        gen = self._imap_generation
        if self._restricts_senders() and not self._auth_server():
            logger.warning(
                "Email: the sender's address is not verified, so a forged From "
                "header passes email_allowed_senders. To check it, see "
                "email_auth_server in https://github.com/EvoScientist/EvoScientist"
                "/blob/main/EvoScientist/channels/README.md#email-imap--smtp"
            )
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._connect_imap_for, gen)
        if self._imap_generation != gen:
            return
        self._running = True
        logger.info(
            f"Email channel started (IMAP: {cfg.imap_host}, poll {cfg.poll_interval}s)"
        )
        await self._start_polling()

    def _restricts_senders(self) -> bool:
        return bool(self.config.allowed_senders) and self.dm_policy != "open"

    def _auth_server(self) -> str:
        """The mail server whose sender check is trusted; empty for no check."""
        # YAML reads an unquoted ``off`` as false and ``on`` as true.
        name = str(self.config.auth_server).strip().lower()
        if name in ("off", "false"):
            return ""
        known = _AUTH_SERVERS.get(self.config.imap_host.strip().lower(), "")
        if name in ("on", "true"):
            # No header can match this text, so all mail is refused.
            return known or "an unknown server (name it in email_auth_server)"
        return name or known

    async def _cleanup(self) -> None:
        with self._imap_lock:
            self._imap_generation += 1
            active, self._imap = self._imap, None
            pending, self._pending_imap = self._pending_imap, None
        if pending is not None and pending is not active:
            self._interrupt_imap_socket(pending)
        if active is not None:
            self._interrupt_imap_socket(active)
        await self._stop_polling()
        if active is not None:
            loop = asyncio.get_running_loop()
            loop.run_in_executor(None, self._discard_imap, active)
        logger.info("Email channel stopped")

    @staticmethod
    def _interrupt_imap_socket(
        conn: imaplib.IMAP4_SSL | imaplib.IMAP4 | None,
    ) -> None:
        if conn is None:
            return
        sock = getattr(conn, "sock", None)
        if sock is not None:
            with contextlib.suppress(Exception):
                # SSLSocket.shutdown() drops TLS first, while a login may be on its way.
                socket.socket.shutdown(sock, socket.SHUT_RDWR)
            with contextlib.suppress(Exception):
                sock.close()

    def _discard_imap(
        self, conn: imaplib.IMAP4_SSL | imaplib.IMAP4 | None = None
    ) -> None:
        with self._imap_lock:
            target = conn if conn is not None else self._imap
            if target is self._imap:
                self._imap = None
            if target is self._pending_imap:
                self._pending_imap = None
        if target is not None:
            self._interrupt_imap_socket(target)
            try:
                target.shutdown()
            except Exception:
                pass

    def _connect_imap_for(self, generation: int) -> None:
        prev = getattr(self._worker_state, "generation", None)
        self._worker_state.generation = generation
        try:
            self._connect_imap()
        finally:
            self._worker_state.generation = prev

    def _connect_imap(self) -> None:
        cfg = self.config
        gen = getattr(self._worker_state, "generation", None)
        with self._imap_lock:
            if gen is None:
                gen = self._imap_generation
            elif self._imap_generation != gen:
                return
        conn: imaplib.IMAP4_SSL | imaplib.IMAP4 | None = None
        try:
            if cfg.imap_use_ssl:
                conn = imaplib.IMAP4_SSL(
                    cfg.imap_host,
                    cfg.imap_port,
                    ssl_context=ssl.create_default_context(),
                    timeout=self._imap_timeout,
                )
            else:
                conn = imaplib.IMAP4(
                    cfg.imap_host,
                    cfg.imap_port,
                    timeout=self._imap_timeout,
                )
            with self._imap_lock:
                if self._imap_generation != gen:
                    stale = True
                else:
                    self._pending_imap = conn
                    stale = False
            if stale:
                self._discard_imap(conn)
                return
            conn.login(cfg.imap_username, cfg.imap_password)
            select_res = conn.select(cfg.imap_mailbox)
            if isinstance(select_res, tuple) and select_res and select_res[0] != "OK":
                raise imaplib.IMAP4.error(
                    f"SELECT {cfg.imap_mailbox} failed: {select_res[1:]}"
                )
            with self._imap_lock:
                if self._pending_imap is conn:
                    self._pending_imap = None
                if self._imap_generation != gen:
                    stale = True
                else:
                    self._imap = conn
                    stale = False
            if stale:
                self._discard_imap(conn)
        except Exception as e:
            with self._imap_lock:
                was_stopped = self._imap_generation != gen
                if self._pending_imap is conn:
                    self._pending_imap = None
                if self._imap is conn:
                    self._imap = None
            if conn is not None:
                self._discard_imap(conn)
            if was_stopped:
                return
            raise ChannelError(f"IMAP failed: {e}") from e

    def _reconnect_imap(self) -> None:
        gen = getattr(self._worker_state, "generation", None)
        with self._imap_lock:
            if gen is not None and self._imap_generation != gen:
                return
            conn = self._imap
        if conn is not None:
            try:
                noop_res = conn.noop()
                if noop_res is None or (
                    isinstance(noop_res, tuple) and noop_res and noop_res[0] == "OK"
                ):
                    return
            except Exception:
                pass
            self._discard_imap(conn)
        self._connect_imap()

    async def _poll_once(self) -> None:
        gen = self._imap_generation
        loop = asyncio.get_running_loop()
        messages = await loop.run_in_executor(None, self._fetch_unseen, gen)
        if self._imap_generation != gen:
            return
        for m in messages:
            await self._process_email(m)

    def _fetch_unseen(self, generation: int | None = None) -> list[dict]:
        with self._imap_lock:
            gen = self._imap_generation if generation is None else generation
            if self._imap_generation != gen:
                return []
        prev_gen = getattr(self._worker_state, "generation", None)
        self._worker_state.generation = gen
        try:
            self._reconnect_imap()
            with self._imap_lock:
                if self._imap_generation != gen or self._imap is None:
                    return []
                conn = self._imap
            results = []
            try:
                st, data = conn.search(None, "UNSEEN")
                if st != "OK":
                    return []
                for mid in data[0].split()[-20:]:
                    if self._imap_generation != gen:
                        break
                    st, msg_data = conn.fetch(mid, "(RFC822)")
                    if st != "OK":
                        continue
                    raw = msg_data[0][1]
                    msg = email_lib.message_from_bytes(raw)
                    from_name, from_addr = parseaddr(_one_line(msg.get("From", "")))
                    if self._restricts_senders():
                        auth_server = self._auth_server()
                        listed = from_addr in self.config.allowed_senders
                        # A server can read ``X-Note : hi``, or a stray CR or LF, as part
                        # of a header that nobody signed. For Python, the text starts there.
                        plain = re.match(
                            rb"(([!-9;-~]+:|[ \t])[^\r\n]*\r\n)++(\r\n|\Z)", raw
                        )
                        accepted = listed and (
                            not auth_server
                            or (plain and _sender_verified(msg, auth_server))
                        )
                        # Refused mail that stays unread comes back at every poll.
                        key = str(msg.get("Message-ID") or mid)
                        if listed and not accepted and key not in self._refused:
                            self._refused.add(key)
                            logger.warning(
                                f"Email from {from_addr} ignored: no result from "
                                f"{auth_server} verifies its sender. If that address "
                                "really sent it, set up DKIM or DMARC for its domain, or "
                                "turn the check off with `EvoSci config set "
                                "email_auth_server off` and restart. Then have the email "
                                "sent again."
                            )
                        if not accepted:
                            self._trace_event(
                                "inbound_refused",
                                sender_id=from_addr,
                                listed=listed,
                            )
                            if self.config.mark_seen:
                                conn.store(mid, "+FLAGS", "\\Seen")
                            continue
                    body = self._extract_body(msg)
                    reply_source = self._extract_reply_source(msg)
                    if len(body) > self.config.max_body_chars:
                        body = body[: self.config.max_body_chars] + "\n[...truncated]"
                    if len(reply_source) > self.config.max_body_chars:
                        reply_source = (
                            reply_source[: self.config.max_body_chars]
                            + "\n[...truncated]"
                        )
                    # Extract attachments and inline images
                    attachments = []
                    if msg.is_multipart():
                        for index, part in enumerate(msg.walk()):
                            content_disp = part.get("Content-Disposition") or ""
                            content_type = part.get_content_type() or ""
                            is_attachment = "attachment" in content_disp.lower()
                            is_inline_image = (
                                "inline" in content_disp.lower()
                                and content_type.startswith("image/")
                            )
                            # Also detect non-text parts with a filename but no
                            # Content-Disposition header (common for PDFs, docs,
                            # etc. sent by some email clients).
                            is_named_file = (
                                not is_attachment
                                and not is_inline_image
                                and part.get_filename()
                                and not content_type.startswith("multipart/")
                                and not content_type.startswith("text/")
                            )
                            if is_attachment or is_inline_image or is_named_file:
                                filename = part.get_filename() or "attachment"
                                filename = _decode_hdr(filename)
                                payload_data = part.get_payload(decode=True)
                                if payload_data:
                                    from ..base import MAX_ATTACHMENT_BYTES

                                    if len(payload_data) > MAX_ATTACHMENT_BYTES:
                                        attachments.append(
                                            {
                                                "annotation": f"[attachment: {filename} - too large ({len(payload_data)} bytes)]"
                                            }
                                        )
                                    else:
                                        local_path = self._media_path(
                                            f"email_{attachment_filename(filename, msg.get('Message-ID') or '', index)}"
                                        )
                                        local_path.write_bytes(payload_data)
                                        label = (
                                            "inline-image"
                                            if is_inline_image
                                            else "attachment"
                                        )
                                        attachments.append(
                                            {
                                                "path": str(local_path),
                                                "annotation": f"[{label}: {local_path}]",
                                            }
                                        )
                    if self._imap_generation != gen:
                        break
                    results.append(
                        {
                            "from_addr": from_addr,
                            "from_name": _decode_hdr(from_name),
                            "subject": _decode_hdr(msg.get("Subject", "")),
                            "body": body,
                            "reply_source": reply_source,
                            "message_id": msg.get("Message-ID", ""),
                            "date": msg.get("Date", ""),
                            "references": msg.get("References", ""),
                            "attachments": attachments,
                        }
                    )
                    if self.config.mark_seen:
                        conn.store(mid, "+FLAGS", "\\Seen")
            except (OSError, EOFError, imaplib.IMAP4.error) as e:
                logger.error(f"IMAP fetch: {e}")
                self._discard_imap(conn)
            except Exception as e:
                logger.error(f"IMAP fetch: {e}")
            return results
        finally:
            self._worker_state.generation = prev_gen

    def _extract_reply_source(self, msg) -> str:
        """HTML with quoted blocks removed. Plain text is unchanged."""
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    return self._decode_payload(part)
            for part in msg.walk():
                if part.get_content_type() == "text/html":
                    return _strip_html(_drop_blockquotes(self._decode_payload(part)))
            return "[no text content]"
        text = self._decode_payload(msg)
        if msg.get_content_type() == "text/html":
            return _strip_html(_drop_blockquotes(text))
        return text

    def _extract_body(self, msg) -> str:
        if msg.is_multipart():
            for part in msg.walk():
                ct = part.get_content_type()
                if ct == "text/plain":
                    return self._decode_payload(part)
            for part in msg.walk():
                if part.get_content_type() == "text/html":
                    return _strip_html(self._decode_payload(part))
            return "[no text content]"
        text = self._decode_payload(msg)
        return _strip_html(text) if msg.get_content_type() == "text/html" else text

    @staticmethod
    def _decode_payload(part) -> str:
        payload = part.get_payload(decode=True)
        if not payload:
            return ""
        charset = part.get_content_charset() or "utf-8"
        try:
            return payload.decode(charset, errors="replace")
        except LookupError:
            return payload.decode("utf-8", errors="replace")

    async def _process_email(self, m: dict) -> None:
        subject = m["subject"]
        body = m["body"]
        reply_source = (
            m["reply_source"] if isinstance(m.get("reply_source"), str) else body
        )
        reply = typed_reply(reply_source)
        text = f"[邮件] 主题: {subject}\n\n{body}" if subject else body
        # Skill pinning reads the leading /name. Keep the subject after it.
        # Only those tokens move forward, so the typed instruction stays once.
        prefix = leading_skill_slashes(reply)
        if prefix and not text.lstrip().startswith("/"):
            text = f"{prefix}\n\n{text}"
        try:
            ts = email_lib.utils.parsedate_to_datetime(m["date"])
        except Exception:
            ts = datetime.now()
        # Process attachments
        media_paths: list[str] = []
        annotations: list[str] = []
        for att in m.get("attachments", []):
            if att.get("path"):
                media_paths.append(att["path"])
            if att.get("annotation"):
                annotations.append(att["annotation"])
        await self._enqueue_raw(
            RawIncoming(
                sender_id=m["from_addr"],
                chat_id=m["from_addr"],
                text=text,
                timestamp=ts,
                message_id=m["message_id"],
                media_files=media_paths,
                content_annotations=annotations,
                metadata={
                    "chat_id": m["from_addr"],
                    "subject": subject,
                    "original_message_id": m["message_id"],
                    "references": m["references"],
                    "backend": "email",
                    # Answers and commands are read from this, not from the
                    # subject line or the quoted mail under it.
                    "reply_text": reply,
                },
            )
        )

    # ── Send ──────────────────────────────────────────────────────

    def _is_ready(self) -> bool:
        return bool(self.config.smtp_host)

    @contextlib.contextmanager
    def _smtp_connect(self):
        """Open an SMTP connection as a context manager.

        Ensures the connection is closed even if login or send raises.
        Uses STARTTLS (port 587) when smtp_starttls=True, otherwise
        implicit SSL (port 465).
        """
        cfg = self.config
        srv = None
        try:
            if cfg.smtp_starttls:
                srv = smtplib.SMTP(cfg.smtp_host, cfg.smtp_port, timeout=30)
                srv.starttls()
            else:
                srv = smtplib.SMTP_SSL(
                    cfg.smtp_host,
                    cfg.smtp_port,
                    context=ssl.create_default_context(),
                    timeout=30,
                )
            srv.login(cfg.smtp_username, cfg.smtp_password)
            yield srv
        finally:
            if srv is not None:
                try:
                    srv.quit()
                except Exception:
                    try:
                        srv.close()
                    except Exception:
                        pass

    async def _send_chunk(self, chat_id, formatted_text, raw_text, reply_to, metadata):
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(
                None,
                self._smtp_send_html,
                chat_id,
                formatted_text,
                raw_text,
                metadata or {},
            )
        except Exception as e:
            err_str = str(e).lower()
            # Only fall back to plain text for format-related errors, not server rejections
            if any(
                code in err_str for code in ("550", "553", "554", "auth", "rejected")
            ):
                raise
            logger.warning(f"HTML email failed ({e}), falling back to plain text")
            await loop.run_in_executor(
                None,
                self._smtp_send,
                chat_id,
                raw_text,
                metadata or {},
            )

    def _smtp_send(self, to: str, content: str, meta: dict) -> None:
        cfg = self.config
        from_addr = cfg.from_address or cfg.smtp_username
        logger.debug(f"SMTP plain send: from={from_addr} to={to}")
        msg = EmailMessage()
        orig_subj = meta.get("subject", "")
        msg["Subject"] = (
            f"{cfg.subject_prefix}{orig_subj}"
            if orig_subj and not orig_subj.lower().startswith("re:")
            else (orig_subj or "EvoScientist Reply")
        )
        msg["From"] = from_addr
        msg["To"] = to
        orig_id = meta.get("original_message_id", "")
        if orig_id:
            msg["In-Reply-To"] = orig_id
            msg["References"] = f"{meta.get('references', '')} {orig_id}".strip()
        msg.set_content(content)
        try:
            with self._smtp_connect() as srv:
                srv.sendmail(from_addr, [to], msg.as_string())
        except Exception as e:
            logger.error(f"SMTP send failed: from={from_addr} to={to}")
            raise RuntimeError("SMTP send failed") from e

    def _smtp_send_html(
        self, to: str, html_content: str, plain_content: str, meta: dict
    ) -> None:
        """Send an email with both HTML and plain-text parts."""
        cfg = self.config
        from_addr = cfg.from_address or cfg.smtp_username
        logger.debug(f"SMTP HTML send: from={from_addr} to={to}")
        msg = MIMEMultipart("alternative")
        orig_subj = meta.get("subject", "")
        msg["Subject"] = (
            f"{cfg.subject_prefix}{orig_subj}"
            if orig_subj and not orig_subj.lower().startswith("re:")
            else (orig_subj or "EvoScientist Reply")
        )
        msg["From"] = from_addr
        msg["To"] = to
        orig_id = meta.get("original_message_id", "")
        if orig_id:
            msg["In-Reply-To"] = orig_id
            msg["References"] = f"{meta.get('references', '')} {orig_id}".strip()
        msg.attach(MIMEText(plain_content, "plain", "utf-8"))
        msg.attach(MIMEText(html_content, "html", "utf-8"))
        try:
            with self._smtp_connect() as srv:
                srv.sendmail(from_addr, [to], msg.as_string())
        except Exception as e:
            logger.error(f"SMTP HTML send failed: from={from_addr} to={to}")
            raise RuntimeError("SMTP HTML send failed") from e

    # ── Media send (email attachment) ─────────────────────────────

    async def _send_media_impl(
        self,
        recipient: str,
        file_path: str,
        caption: str = "",
        metadata: dict | None = None,
    ) -> bool:
        """Send a file as an email attachment via SMTP."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None,
            self._smtp_send_attachment,
            recipient,
            file_path,
            caption,
            metadata or {},
        )
        return True

    def _smtp_send_attachment(
        self, to: str, file_path: str, caption: str, meta: dict
    ) -> None:
        """Send an email with a file attachment."""
        cfg = self.config
        from_addr = cfg.from_address or cfg.smtp_username
        logger.debug(f"SMTP attachment send: from={from_addr} to={to} file={file_path}")
        msg = MIMEMultipart()
        orig_subj = meta.get("subject", "")
        msg["Subject"] = (
            f"{cfg.subject_prefix}{orig_subj}"
            if orig_subj and not orig_subj.lower().startswith("re:")
            else (orig_subj or "EvoScientist Reply")
        )
        msg["From"] = from_addr
        msg["To"] = to
        orig_id = meta.get("original_message_id", "")
        if orig_id:
            msg["In-Reply-To"] = orig_id
            msg["References"] = f"{meta.get('references', '')} {orig_id}".strip()

        # Text body
        if caption:
            msg.attach(MIMEText(caption, "plain", "utf-8"))

        # Attachment
        path = Path(file_path)
        part = MIMEBase("application", "octet-stream")
        part.set_payload(path.read_bytes())
        encoders.encode_base64(part)
        part.add_header("Content-Disposition", f"attachment; filename={path.name}")
        msg.attach(part)

        try:
            with self._smtp_connect() as srv:
                srv.sendmail(from_addr, [to], msg.as_string())
        except Exception as e:
            logger.error(f"SMTP attachment send failed: from={from_addr} to={to}")
            raise RuntimeError("SMTP attachment send failed") from e
