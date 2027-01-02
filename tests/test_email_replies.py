"""Email replies act as approval/question answers and slash commands (#1155)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from email.message import EmailMessage
from email.policy import SMTP
from unittest.mock import patch

import pytest

from EvoScientist.channels.bus.message_bus import MessageBus
from EvoScientist.channels.channel_manager import ChannelManager
from EvoScientist.channels.email.channel import EmailChannel, EmailConfig
from EvoScientist.channels.interaction import APPROVED_FEEDBACK
from EvoScientist.cli import channel as channel_mod
from EvoScientist.cli.channel import ChannelMessage, dispatch_channel_slash_command
from EvoScientist.paths import SessionDirs, Workspace
from tests.fakes.common import BusLoopThread, FakeGraphGateway, no_config_rule


def _reset_bridge_state() -> None:
    channel_mod._reply_registry.clear()
    channel_mod._approval_policy.clear_sessions()
    while not channel_mod._message_queue.empty():
        channel_mod._message_queue.get_nowait()
    with channel_mod._response_lock:
        channel_mod._pending_responses.clear()
    with channel_mod._channel_request_lock:
        channel_mod._channel_requests.clear()
        channel_mod._session_requests.clear()
        channel_mod._cancelled_channel_messages.clear()


@pytest.fixture(autouse=True)
def _clean_state():
    _reset_bridge_state()
    yield
    _reset_bridge_state()


class _FakeMailbox:
    """Thread-safe in-memory IMAP mailbox delivering RFC822 messages."""

    def __init__(self) -> None:
        self._messages: dict[bytes, bytes] = {}
        self._unseen: list[bytes] = []
        self._next_id = 1

    def deliver(self, raw: bytes) -> None:
        mid = str(self._next_id).encode()
        self._next_id += 1
        self._messages[mid] = raw
        self._unseen.append(mid)

    def login(self, *_args):
        return "OK", [b"logged in"]

    def select(self, *_args):
        return "OK", [b"1"]

    def noop(self):
        return "OK", [b""]

    def shutdown(self):
        pass

    def search(self, *_args):
        ids = b" ".join(self._unseen)
        return "OK", [ids]

    def fetch(self, mid, *_args):
        return "OK", [(b"1 (RFC822)", self._messages[mid])]

    def store(self, mid, _op, flags):
        if "\\Seen" in flags and mid in self._unseen:
            self._unseen.remove(mid)
        return "OK", []


def _build_email(
    body: str,
    *,
    subject: str = "Re: EvoScientist Reply",
    sender: str = "alice@example.com",
    html_only: bool = False,
    in_reply_to: str = "<bot-1@example.com>",
    message_id: str | None = None,
) -> bytes:
    msg = EmailMessage(policy=SMTP)
    msg["From"] = sender
    msg["To"] = "bot@example.com"
    if subject:
        msg["Subject"] = subject
    if message_id:
        msg["Message-ID"] = message_id
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = in_reply_to
    if html_only:
        msg.set_content(body, subtype="html")
    elif body:
        msg.set_content(body)
    return msg.as_bytes()


@asynccontextmanager
async def _running_email_bus(tmp_path):
    mailbox = _FakeMailbox()
    bus = MessageBus()
    manager = ChannelManager(bus, media_dir=tmp_path, health_port=0)
    channel = EmailChannel(
        EmailConfig(
            imap_host="mail.example.org",
            imap_username="bot@example.com",
            smtp_host="mail.example.org",
            poll_interval=0.01,
        )
    )
    channel.initial_debounce = 0
    manager.register(channel)

    with patch("imaplib.IMAP4_SSL", return_value=mailbox):
        ch_task = asyncio.create_task(channel.run())
        consumer_task = asyncio.create_task(
            channel_mod._bus_inbound_consumer(bus, manager)
        )
        try:
            yield mailbox, bus
        finally:
            channel._running = False
            await channel.stop()
            ch_task.cancel()
            consumer_task.cancel()
            await asyncio.gather(ch_task, consumer_task, return_exceptions=True)


async def _next_queued_message(timeout: float = 3.0) -> ChannelMessage:
    return await asyncio.wait_for(
        asyncio.to_thread(channel_mod._message_queue.get, True, timeout),
        timeout=timeout + 0.5,
    )


@pytest.mark.parametrize(
    ("subject", "body", "html_only"),
    [
        (
            "Re: EvoScientist Reply",
            "1\n\nOn Sat, Jan 2, 2027 at 2:10 PM <bot@example.com> wrote:\n"
            "> Approval Required\n> Reply 1 to approve",
            False,
        ),
        (
            "Re: EvoScientist Reply",
            "1\n\nOn Sat, Jan 2, 2027 at 2:10 PM EvoScientist Research Assistant <\n"
            "bot@example.com> wrote:\n> Approval Required",
            False,
        ),
        (
            "Re: EvoScientist Reply",
            "1\n\nOn Jan 2, 2027, at 2:10 PM, bot@example.com wrote:\n\n"
            "> Approval Required",
            False,
        ),
        (
            "Re: EvoScientist Reply",
            "1\n\n-----Original Message-----\nFrom: bot@example.com\n"
            "Sent: Saturday, January 2, 2027 2:10 PM\nTo: alice@example.com\n"
            "Subject: EvoScientist Reply\n\nApproval Required",
            False,
        ),
        (
            "Re: EvoScientist Reply",
            "1\n\n________________________________\nFrom: bot@example.com\n"
            "Sent: Saturday, January 2, 2027 2:10 PM\nTo: alice@example.com\n"
            "Subject: EvoScientist Reply\n\nApproval Required",
            False,
        ),
        (
            "Re: EvoScientist Reply",
            "1\n\n2027年1月2日 14:10 <bot@example.com> 写道：\n> Approval Required",
            False,
        ),
        (
            "Re: EvoScientist Reply",
            "<html><head><style>p{margin:0}</style></head><body>"
            "<div>1</div><div class='gmail_quote'>"
            "<div>On Sat, Jan 2, 2027 at 2:10 PM &lt;bot@example.com&gt; wrote:</div>"
            "<blockquote><div>Approval Required</div></blockquote></div></body></html>",
            True,
        ),
        (
            "Approve command",
            "1",
            False,
        ),
        (
            "Re: Long report",
            "1\n\nOn Sat, Jan 2, 2027 at 2:10 PM <bot@example.com> wrote:\n"
            + "> "
            + ("x" * 13000),
            False,
        ),
    ],
    ids=[
        "gmail-quote",
        "wrapped-attribution",
        "apple-mail-blank-line",
        "outlook-divider",
        "outlook-headers",
        "chinese-attribution",
        "html-blockquote",
        "arbitrary-subject",
        "over-max-body-chars-quote",
    ],
)
def test_email_reply_resolves_approval(tmp_path, monkeypatch, subject, body, html_only):
    no_config_rule(monkeypatch)
    mailbox = _FakeMailbox()

    with patch("imaplib.IMAP4_SSL", return_value=mailbox), BusLoopThread() as loop:
        bus = MessageBus()
        manager = ChannelManager(bus, media_dir=tmp_path, health_port=0)
        channel = EmailChannel(
            EmailConfig(
                imap_host="mail.example.org",
                imap_username="bot@example.com",
                smtp_host="mail.example.org",
                poll_interval=0.01,
            )
        )
        channel.initial_debounce = 0
        manager.register(channel)
        monkeypatch.setattr(channel_mod, "_bus_loop", loop)
        monkeypatch.setattr(channel_mod, "_manager", manager)

        ch_fut = asyncio.run_coroutine_threadsafe(channel.run(), loop)
        con_fut = asyncio.run_coroutine_threadsafe(
            channel_mod._bus_inbound_consumer(bus, manager), loop
        )
        try:
            origin = ChannelMessage(
                msg_id="turn-1",
                content="clean temp",
                sender="alice@example.com",
                channel_type="email",
                chat_id="alice@example.com",
                bus_ref=bus,
            )

            async def _deliver_when_prompted():
                prompt = await asyncio.wait_for(bus.consume_outbound(), timeout=3.0)
                assert "Approval" in prompt.content
                mailbox.deliver(
                    _build_email(
                        body,
                        subject=subject,
                        html_only=html_only,
                        in_reply_to="<bot-1@example.com>"
                        if subject.startswith("Re:")
                        else "",
                    )
                )
                feedback = await asyncio.wait_for(bus.consume_outbound(), timeout=3.0)
                return feedback.content

            deliver_fut = asyncio.run_coroutine_threadsafe(
                _deliver_when_prompted(), loop
            )
            outcome = channel_mod.channel_hitl_prompt(
                [{"name": "execute", "args": {"command": "rm -f tmp.log"}}],
                origin,
            )
            assert outcome.decisions == [{"type": "approve"}]
            assert deliver_fut.result(timeout=5.0) == APPROVED_FEEDBACK
        finally:
            channel._running = False
            asyncio.run_coroutine_threadsafe(channel.stop(), loop).result(timeout=3.0)
            ch_fut.cancel()
            con_fut.cancel()


def test_email_reply_answers_multiple_choice_question(tmp_path, monkeypatch):
    mailbox = _FakeMailbox()

    with patch("imaplib.IMAP4_SSL", return_value=mailbox), BusLoopThread() as loop:
        bus = MessageBus()
        manager = ChannelManager(bus, media_dir=tmp_path, health_port=0)
        channel = EmailChannel(
            EmailConfig(
                imap_host="mail.example.org",
                imap_username="bot@example.com",
                smtp_host="mail.example.org",
                poll_interval=0.01,
            )
        )
        channel.initial_debounce = 0
        manager.register(channel)
        monkeypatch.setattr(channel_mod, "_bus_loop", loop)
        monkeypatch.setattr(channel_mod, "_manager", manager)

        ch_fut = asyncio.run_coroutine_threadsafe(channel.run(), loop)
        con_fut = asyncio.run_coroutine_threadsafe(
            channel_mod._bus_inbound_consumer(bus, manager), loop
        )
        try:
            origin = ChannelMessage(
                msg_id="turn-q",
                content="normalize counts",
                sender="alice@example.com",
                channel_type="email",
                chat_id="alice@example.com",
                bus_ref=bus,
            )

            async def _deliver_choice():
                await asyncio.wait_for(bus.consume_outbound(), timeout=3.0)
                mailbox.deliver(
                    _build_email(
                        "B\n\nOn Sat, Jan 2, 2027 at 2:12 PM <bot@example.com> wrote:\n"
                        "> A. TPM\n> B. DESeq2",
                        subject="Re: Normalize counts",
                    )
                )

            deliver_fut = asyncio.run_coroutine_threadsafe(_deliver_choice(), loop)
            result = channel_mod.channel_ask_user_prompt(
                {
                    "questions": [
                        {
                            "question": "Which method?",
                            "type": "multiple_choice",
                            "choices": ["TPM", "DESeq2"],
                        }
                    ]
                },
                origin,
            )
            deliver_fut.result(timeout=5.0)
            assert result == {"answers": ["DESeq2"], "status": "answered"}
        finally:
            channel._running = False
            asyncio.run_coroutine_threadsafe(channel.stop(), loop).result(timeout=3.0)
            ch_fut.cancel()
            con_fut.cancel()


async def test_email_reply_stops_active_turn(tmp_path, monkeypatch):
    cancelled_scopes: list[str | None] = []
    monkeypatch.setattr(
        "EvoScientist.stream.display.request_stream_cancel",
        cancelled_scopes.append,
    )

    async with _running_email_bus(tmp_path) as (mailbox, bus):
        mailbox.deliver(
            _build_email(
                "Run the full simulation",
                subject="Simulation",
                in_reply_to="",
                message_id="<m1@example.com>",
            )
        )
        active_msg = await _next_queued_message()
        assert channel_mod._claim_or_complete_channel_request(active_msg) is True

        mailbox.deliver(
            _build_email(
                "/stop\n\nOn Sat, Jan 2, 2027 at 2:15 PM <alice@example.com> wrote:\n"
                "> Run the full simulation",
                subject="Re: Simulation",
                message_id="<m2@example.com>",
            )
        )

        notice = await asyncio.wait_for(bus.consume_outbound(), timeout=3.0)
        assert notice.content == "Stop requested."
        assert cancelled_scopes == [
            f"channel:email:alice@example.com:{active_msg.msg_id}"
        ]
        assert channel_mod._message_queue.empty()
        channel_mod._complete_channel_request(active_msg.msg_id)


@pytest.mark.parametrize("subject", ["Re: Earlier task", "Start fresh"])
async def test_email_reply_dispatches_slash_command(tmp_path, subject):
    started_new: list[bool] = []

    async def _on_new() -> None:
        started_new.append(True)

    async with _running_email_bus(tmp_path) as (mailbox, _bus):
        mailbox.deliver(
            _build_email(
                "/new\n\nOn Sat, Jan 2, 2027 at 2:15 PM <bot@example.com> wrote:\n"
                "> Finished task.",
                subject=subject,
            )
        )
        queued = await _next_queued_message()
        handled = await dispatch_channel_slash_command(
            queued,
            agent=None,
            thread_id="t-1",
            dirs=SessionDirs(Workspace(tmp_path)),
            checkpointer=None,
            append_system=lambda *_a, **_k: None,
            start_new_session_cb=_on_new,
            graph_gateway=FakeGraphGateway(),
        )
        assert handled is True
        assert started_new == [True]
        channel_mod._pop_channel_response(queued.msg_id, cancel_pending=True)


@pytest.mark.parametrize(
    ("subject", "body", "in_reply_to", "expected"),
    [
        (
            "Summarize paper",
            "Focus on section 3.",
            "",
            "[邮件] 主题: Summarize paper\n\nFocus on section 3.",
        ),
        (
            "Summarize paper",
            "",
            "",
            "[邮件] 主题: Summarize paper",
        ),
        (
            "Re: Draft review",
            "Check this claim:\n> Loss drops by 20%\n\nIs it sound?\n\n"
            "On Sat, Jan 2, 2027 at 2:10 PM <bot@example.com> wrote:\n"
            "> Send the draft.",
            "<bot-1@example.com>",
            "[邮件] 主题: Re: Draft review\n\n"
            "Check this claim:\n> Loss drops by 20%\n\nIs it sound?",
        ),
    ],
    ids=["new-task-with-subject", "subject-only", "inline-quote-kept"],
)
async def test_new_work_email_keeps_subject_without_trailing_quote(
    tmp_path, subject, body, in_reply_to, expected
):
    async with _running_email_bus(tmp_path) as (mailbox, _bus):
        # An empty reply carrying only quoted mail must not start a turn.
        mailbox.deliver(
            _build_email(
                "On Sat, Jan 2, 2027 at 2:10 PM <bot@example.com> wrote:\n> Earlier",
                subject="Re: Ignored empty reply",
                message_id="<empty@example.com>",
            )
        )
        mailbox.deliver(
            _build_email(
                body,
                subject=subject,
                in_reply_to=in_reply_to,
                message_id="<work@example.com>",
            )
        )
        queued = await _next_queued_message()
        assert queued.content == expected
        channel_mod._pop_channel_response(queued.msg_id, cancel_pending=True)
