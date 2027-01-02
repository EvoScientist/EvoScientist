"""Email replies are read from the text above the quoted mail.

A mail program puts a subject on the reply and usually quotes the earlier
message under what the sender typed. Approvals, choices, ``/stop`` and
``/new`` have to use that typed text. A mail that starts new work still
reaches the agent with its subject.
"""

import asyncio

import pytest

from EvoScientist.channels.bus.events import InboundMessage
from EvoScientist.channels.bus.message_bus import MessageBus
from EvoScientist.channels.channel_manager import ChannelManager
from EvoScientist.channels.email.channel import EmailChannel, EmailConfig
from EvoScientist.cli import channel as channel_mod
from tests.fakes.common import QueueFakeChannel

QUOTE = (
    "\n\nOn Sat, 2 Jan 2027 at 13:45, Bot <bot@example.com> wrote:\n"
    "> Approval required\n"
    "> Reply: 1=Approve, 2=Reject, 3=Approve all\n"
)
WRAPPED_QUOTE = (
    "\n\nOn Sat, 2 Jan 2027 at 13:45, EvoScientist Research Assistant <\n"
    "assistant@example.com> wrote:\n"
    "> Approval required\n"
    "> Reply: 1=Approve, 2=Reject, 3=Approve all\n"
)


async def _inbound(body: str, subject: str) -> InboundMessage:
    channel = EmailChannel(
        EmailConfig(imap_host="imap.example.com", imap_username="bot@example.com")
    )
    channel._running = True
    await channel._process_email(
        {
            "subject": subject,
            "body": body,
            "date": "Sat, 02 Jan 2027 13:45:00 +0000",
            "from_addr": "a@example.com",
            "message_id": "<reply@example.com>",
            "references": "",
        }
    )
    return await asyncio.wait_for(anext(channel.receive()), 2)


def _reset_bridge() -> None:
    channel_mod._reply_registry.clear()
    while not channel_mod._message_queue.empty():
        channel_mod._message_queue.get_nowait()


@pytest.fixture(autouse=True)
def _clean_bridge():
    _reset_bridge()
    yield
    _reset_bridge()


async def test_new_mail_still_gives_the_agent_the_subject():
    msg = await _inbound("please summarize the paper", "Weekly notes")
    assert "Weekly notes" in msg.agent_content
    assert "please summarize the paper" in msg.agent_content


@pytest.mark.parametrize(
    "body",
    [
        "1",
        "1" + QUOTE,
        "1" + WRAPPED_QUOTE,
        "1\n\n________________________________\nFrom: Bot\nSent: Saturday\n",
    ],
    ids=["subject only", "quoted reply", "wrapped quote", "outlook quote"],
)
async def test_approval_reply_reaches_the_waiting_prompt(body, tmp_path):
    from EvoScientist.cli.channel import _bus_inbound_consumer

    msg = await _inbound(body, "Re: Approval required")
    bus = MessageBus()
    manager = ChannelManager(bus, media_dir=tmp_path)
    manager.register(QueueFakeChannel())

    reply_fut = asyncio.ensure_future(
        channel_mod._reply_registry.wait_event("email:a@example.com", timeout=5.0)
    )
    await asyncio.sleep(0.01)
    consumer = asyncio.create_task(_bus_inbound_consumer(bus, manager))
    try:
        await bus.publish_inbound(msg)
        got = await asyncio.wait_for(reply_fut, timeout=2.0)
        assert got.content.strip() == "1"
        await asyncio.sleep(0.05)
        assert channel_mod._message_queue.empty()
    finally:
        consumer.cancel()
        try:
            await consumer
        except asyncio.CancelledError:
            pass


async def test_choice_reply_reaches_the_waiting_prompt(tmp_path):
    from EvoScientist.cli.channel import _bus_inbound_consumer

    msg = await _inbound("B" + QUOTE, "Re: Quick check-in")
    bus = MessageBus()
    manager = ChannelManager(bus, media_dir=tmp_path)
    manager.register(QueueFakeChannel())

    reply_fut = asyncio.ensure_future(
        channel_mod._reply_registry.wait_event("email:a@example.com", timeout=5.0)
    )
    await asyncio.sleep(0.01)
    consumer = asyncio.create_task(_bus_inbound_consumer(bus, manager))
    try:
        await bus.publish_inbound(msg)
        got = await asyncio.wait_for(reply_fut, timeout=2.0)
        assert got.content.strip() == "B"
    finally:
        consumer.cancel()
        try:
            await consumer
        except asyncio.CancelledError:
            pass


async def test_wrapped_stop_reply_is_not_held_by_debounce():
    msg = await _inbound("/stop" + WRAPPED_QUOTE, "Re: Working")
    channel = EmailChannel(
        EmailConfig(imap_host="imap.example.com", imap_username="bot@example.com")
    )
    bus = MessageBus()
    channel.set_bus(bus)
    await channel.queue_message(msg)
    published = await asyncio.wait_for(bus.consume_inbound(), timeout=0.5)
    assert published.control_text.strip() == "/stop"


async def test_stop_reply_is_not_held_by_debounce():
    msg = await _inbound("/stop" + QUOTE, "Re: Working")
    channel = EmailChannel(
        EmailConfig(imap_host="imap.example.com", imap_username="bot@example.com")
    )
    bus = MessageBus()
    channel.set_bus(bus)
    await channel.queue_message(msg)
    published = await asyncio.wait_for(bus.consume_inbound(), timeout=0.5)
    assert published.control_text.strip() == "/stop"


async def test_stop_reply_stops_the_turn(tmp_path):
    from EvoScientist.cli.channel import _bus_inbound_consumer

    msg = await _inbound("/stop" + QUOTE, "Re: Working")
    bus = MessageBus()
    manager = ChannelManager(bus, media_dir=tmp_path)
    manager.register(QueueFakeChannel())

    consumer = asyncio.create_task(_bus_inbound_consumer(bus, manager))
    try:
        await bus.publish_inbound(msg)
        outbound = await asyncio.wait_for(bus.consume_outbound(), timeout=2.0)
        assert outbound.content in ("Stopped.", "Stop requested.")
        assert channel_mod._message_queue.empty()
    finally:
        consumer.cancel()
        try:
            await consumer
        except asyncio.CancelledError:
            pass


async def test_new_command_reply_is_queued_as_the_command(tmp_path):
    from EvoScientist.cli.channel import _bus_inbound_consumer

    msg = await _inbound("/new" + QUOTE, "Re: Working")
    bus = MessageBus()
    manager = ChannelManager(bus, media_dir=tmp_path)
    manager.register(QueueFakeChannel())

    consumer = asyncio.create_task(_bus_inbound_consumer(bus, manager))
    try:
        await bus.publish_inbound(msg)
        queued = None
        for _ in range(40):
            with channel_mod._message_queue.mutex:
                queued = (
                    channel_mod._message_queue.queue[0]
                    if channel_mod._message_queue.queue
                    else None
                )
            if queued is not None:
                break
            await asyncio.sleep(0.02)
        assert queued is not None
        assert queued.content.strip() == "/new"
    finally:
        consumer.cancel()
        try:
            await consumer
        except asyncio.CancelledError:
            pass


async def test_consumer_reads_an_email_approval_reply(tmp_path):
    from unittest.mock import MagicMock

    from EvoScientist.channels.consumer import InboundConsumer
    from EvoScientist.paths import Workspace
    from tests.fakes.common import FakeGraphGateway, StubChannel

    msg = await _inbound("1" + QUOTE, "Re: Approval required")
    bus = MessageBus()
    manager = ChannelManager(bus, media_dir=tmp_path)
    manager.register(StubChannel())
    consumer = InboundConsumer(
        bus=bus,
        manager=manager,
        agent=MagicMock(),
        thread_id="",
        workspace=Workspace("/tmp/channel-project"),
        graph_gateway=FakeGraphGateway(),
        max_concurrent=2,
        max_pending=10,
        inference_timeout=2.0,
        drain_timeout=1.0,
    )
    reply_fut = asyncio.ensure_future(
        consumer._reply_registry.wait_event(msg.session_key, timeout=5.0)
    )
    await asyncio.sleep(0.01)
    task = asyncio.create_task(consumer.run())
    try:
        await bus.publish_inbound(msg)
        got = await asyncio.wait_for(reply_fut, timeout=2.0)
        assert got.content.strip() == "1"
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


def test_typed_reply_keeps_a_sentence_that_starts_with_on():
    from EvoScientist.channels.email.channel import typed_reply

    body = "On Tuesday I will send the draft.\nPlease wait until then."
    assert typed_reply(body) == body


def test_signed_approval_and_stop_drop_the_signature():
    from EvoScientist.channels.email.channel import typed_reply

    quote = (
        "\n\nOn Sat, 2 Jan 2027 at 13:45, Bot <bot@example.com> wrote:\n> Approve?\n"
    )
    assert typed_reply("1\n\nSent from my iPhone" + quote) == "1"
    assert typed_reply("/stop\n\n-- \nRaj" + quote) == "/stop"
    assert typed_reply("Sent from my office yesterday.") == (
        "Sent from my office yesterday."
    )


def test_html_mail_keeps_a_quoted_passage_for_the_agent():
    from email.message import EmailMessage

    mail = EmailMessage()
    mail.set_content(
        "Please summarize:<blockquote>42 participants</blockquote>",
        subtype="html",
    )
    channel = EmailChannel(
        EmailConfig(imap_host="imap.example.com", imap_username="bot@example.com")
    )
    assert "42 participants" in channel._extract_body(mail)


def test_html_only_reply_keeps_the_typed_answer():
    from email.message import EmailMessage

    from EvoScientist.channels.email.channel import typed_reply

    mail = EmailMessage()
    mail.set_content(
        "<div>1</div><div><div>On Mon, X wrote:<br></div>"
        "<blockquote>Approve?</blockquote></div>",
        subtype="html",
    )
    channel = EmailChannel(
        EmailConfig(imap_host="imap.example.com", imap_username="bot@example.com")
    )
    assert typed_reply(channel._extract_body(mail)) == "1"


async def test_voice_transcript_can_answer_when_the_body_is_empty():
    from unittest.mock import AsyncMock, patch

    channel = EmailChannel(
        EmailConfig(imap_host="imap.example.com", imap_username="bot@example.com")
    )
    channel._stt_enabled = True
    channel._stt_language = ""
    channel._stt_model = ""
    channel._stt_device = "cpu"
    channel._stt_compute_type = "int8"
    channel._running = True
    with (
        patch(
            "EvoScientist.stt.transcribe_file",
            new=AsyncMock(return_value="1"),
        ),
        patch("EvoScientist.stt.is_audio_file", return_value=True),
    ):
        await channel._process_email(
            {
                "subject": "",
                "body": "",
                "date": "Sat, 02 Jan 2027 13:45:00 +0000",
                "from_addr": "a@example.com",
                "message_id": "<voice@example.com>",
                "references": "",
                "attachments": [{"path": "/tmp/voice.ogg"}],
            }
        )
    msg = await asyncio.wait_for(anext(channel.receive()), 2)
    assert msg.control_text.strip() == "1"


async def test_debounced_replies_keep_the_later_answer():
    first = await _inbound("1" + QUOTE, "Re: Approval required")
    second = await _inbound("2" + QUOTE, "Re: Approval required")
    channel = EmailChannel(
        EmailConfig(imap_host="imap.example.com", imap_username="bot@example.com")
    )
    channel.initial_debounce = 0.05
    bus = MessageBus()
    channel.set_bus(bus)
    await channel.queue_message(first)
    await channel.queue_message(second)

    published = [
        await asyncio.wait_for(bus.consume_inbound(), timeout=1.0),
        await asyncio.wait_for(bus.consume_inbound(), timeout=1.0),
    ]
    assert [msg.control_text.strip() for msg in published] == ["1", "2"]


async def test_skill_slash_keeps_the_subject_for_the_agent(tmp_path):
    from EvoScientist.cli.channel import _bus_inbound_consumer

    msg = await _inbound("/paper-writing draft the intro", "Weekly notes")
    bus = MessageBus()
    manager = ChannelManager(bus, media_dir=tmp_path)
    manager.register(QueueFakeChannel())

    consumer = asyncio.create_task(_bus_inbound_consumer(bus, manager))
    try:
        await bus.publish_inbound(msg)
        queued = await asyncio.wait_for(
            asyncio.to_thread(channel_mod._message_queue.get, True, 2.0),
            timeout=2.0,
        )
        from EvoScientist.message_meta import parse_skill_slashes

        assert queued.content.strip() == "/paper-writing draft the intro"
        assert "Weekly notes" in queued.agent_text
        assert "/paper-writing draft the intro" in queued.agent_text
        assert parse_skill_slashes(queued.agent_text) == ["paper-writing"]
        assert parse_skill_slashes(msg.agent_content) == ["paper-writing"]
        assert queued.agent_text.count("draft the intro") == 1
    finally:
        consumer.cancel()
        try:
            await consumer
        except asyncio.CancelledError:
            pass


def test_html_quote_without_an_attribution_is_not_the_answer():
    from email.message import EmailMessage

    from EvoScientist.channels.email.channel import typed_reply

    mail = EmailMessage()
    mail.set_content(
        "<div>1</div><blockquote>Approve?</blockquote>",
        subtype="html",
    )
    channel = EmailChannel(
        EmailConfig(imap_host="imap.example.com", imap_username="bot@example.com")
    )
    body = channel._extract_body(mail)
    assert "Approve?" in body
    assert typed_reply(channel._extract_reply_source(mail)) == "1"

    quoted = EmailMessage()
    quoted.set_content('<blockquote type="cite">1</blockquote>', subtype="html")
    assert typed_reply(channel._extract_reply_source(quoted)) == ""


@pytest.mark.parametrize(
    "header",
    [
        "Name <a@example.com> 于2026年1月5日周一 10:00写道：",
        "From: Bot <bot@example.com>\nSent: Saturday, January 2, 2027 1:45 PM",
        "From: Bot <bot@example.com>\nDate: Saturday, January 2, 2027",
        "Le sam. 2 janv. 2027 à 13:45, Bot <bot@example.com> a écrit :",
    ],
    ids=["chinese yu", "outlook sent", "outlook date", "french"],
)
def test_typed_reply_stops_at_other_quote_headers(header):
    from EvoScientist.channels.email.channel import typed_reply

    body = "1\n\n" + header + "\n> Approve?\n"
    assert typed_reply(body) == "1"


def test_typed_reply_keeps_a_sentence_that_starts_with_from():
    from EvoScientist.channels.email.channel import typed_reply

    body = "From: the notes I sent yesterday, please use option 1"
    assert typed_reply(body) == body
