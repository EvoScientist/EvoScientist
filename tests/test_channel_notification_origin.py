"""Tests for the per-thread channel-origin registry used by the async-notifier
push-back path."""

from __future__ import annotations

import asyncio
import threading
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from EvoScientist.cli import channel as channel_cli
from EvoScientist.cli.channel import ChannelMessage


@pytest.fixture(autouse=True)
def _restore_channel_globals():
    """Restore bus globals + the origin registry between tests."""
    original = {
        "_manager": channel_cli._manager,
        "_bus_loop": channel_cli._bus_loop,
        "_bus_thread": channel_cli._bus_thread,
    }
    with channel_cli._thread_channel_origins_lock:
        original_origins = dict(channel_cli._thread_channel_origins)
        channel_cli._thread_channel_origins.clear()
    yield
    channel_cli._manager = original["_manager"]
    channel_cli._bus_loop = original["_bus_loop"]
    channel_cli._bus_thread = original["_bus_thread"]
    with channel_cli._thread_channel_origins_lock:
        channel_cli._thread_channel_origins.clear()
        channel_cli._thread_channel_origins.update(original_origins)


def _make_msg(
    *,
    channel_type: str = "imessage",
    chat_id: str = "+15551234567",
    metadata: dict | None = None,
) -> ChannelMessage:
    return ChannelMessage(
        msg_id="msg-1",
        content="hi",
        sender="alice",
        channel_type=channel_type,
        metadata=metadata if metadata is not None else {"foo": "bar"},
        chat_id=chat_id,
    )


def _install_fake_bus(
    monkeypatch,
) -> tuple[asyncio.AbstractEventLoop, MagicMock, threading.Thread]:
    """Spin up a real asyncio loop on a background thread + a stub bus.

    Returns (loop, publish_outbound_mock, thread). The caller is responsible
    for stopping the loop at the end of the test.
    """
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _runner():
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    ready.wait(timeout=2)

    publish_outbound = MagicMock()

    async def _publish_outbound(msg):
        publish_outbound(msg)

    bus = MagicMock()
    bus.publish_outbound = _publish_outbound
    manager = MagicMock()
    manager.bus = bus

    monkeypatch.setattr(channel_cli, "_bus_loop", loop)
    monkeypatch.setattr(channel_cli, "_manager", manager)
    return loop, publish_outbound, thread


def _stop_loop(loop: asyncio.AbstractEventLoop, thread: threading.Thread) -> None:
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=2)
    loop.close()


def _wait_for_publish(
    mock: MagicMock, *, expected: int = 1, timeout: float = 2.0
) -> None:
    """Block until ``mock`` has been called ``expected`` times (or timeout)."""
    import time

    deadline = time.time() + timeout
    while mock.call_count < expected and time.time() < deadline:
        time.sleep(0.01)


def test_remember_and_publish_roundtrip(monkeypatch):
    loop, publish_outbound, thread = _install_fake_bus(monkeypatch)
    try:
        msg = _make_msg(metadata={"thread_root": "root-1"})
        channel_cli.remember_channel_origin("tid-1", msg)

        assert channel_cli.publish_to_channel_origin("tid-1", "hello") is True
        _wait_for_publish(publish_outbound)

        publish_outbound.assert_called_once()
        sent = publish_outbound.call_args.args[0]
        assert sent.channel == "imessage"
        assert sent.chat_id == "+15551234567"
        assert sent.content == "hello"
        assert sent.metadata == {"thread_root": "root-1"}
        assert sent.reply_to is None
        # record_message runs right after publish_outbound inside the same
        # coroutine; sync on it before asserting.
        _wait_for_publish(channel_cli._manager.record_message)
        channel_cli._manager.record_message.assert_called_once_with("imessage", "sent")
    finally:
        _stop_loop(loop, thread)


def _file_events(tool, path):
    return [
        {"type": "tool_call", "name": tool, "id": path, "args": {"file_path": path}},
        {"type": "tool_result", "name": tool, "id": path, "success": True},
    ]


@pytest.mark.parametrize(
    "response", ["Plot ready", ""], ids=["with-text", "media-only"]
)
def test_serve_attaches_async_plot_to_the_parent_reply(
    monkeypatch, workspace, response
):
    from EvoScientist.cli import async_notifier
    from EvoScientist.cli.commands import _serve_drain_notifications
    from EvoScientist.paths import SessionDirs
    from EvoScientist.runtime import AsyncRuntime
    from tests.fakes.serve import runtime_state

    plot = workspace.root / "plot.png"
    plot.write_bytes(b"plot")
    report = workspace.root / "report.pdf"
    report.write_bytes(b"report")
    chart = workspace.root / "retained.svg"
    chart.write_bytes(b"retained")
    note = workspace.root / "parent.pdf"
    note.write_bytes(b"parent")
    original = workspace.root / "input.png"
    original.write_bytes(b"input")

    async def parent(request):
        # The parent also lists a sibling, suppressing its later notification.
        gateway.state_values["async_tasks"]["writer"] = {
            "run_id": "second",
            "status": "success",
            "last_updated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        for event in (
            _file_events("read_file", "/retained.svg")
            + _file_events("write_file", "/parent.pdf")
            + _file_events("read_file", "/input.png")
        ):
            yield event
        # A later child read must not replace either pending snapshot.
        chart.write_bytes(b"changed")
        note.write_bytes(b"changed")
        yield {"type": "done", "response": response}

    async def writes(task_id, run_id):
        path = {("child", "run"): "/plot.png", ("writer", "second"): "/report.pdf"}
        return (
            _file_events("read_file", "parent.pdf")
            + _file_events("read_file", "/input.png")
            + _file_events("write_file", path[task_id, run_id])
        )

    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    loop, publish, thread = _install_fake_bus(monkeypatch)
    try:
        with AsyncRuntime(thread_name="test-plot") as runtime:
            state = runtime_state(dirs=SessionDirs(workspace), async_runtime=runtime)
            gateway = state.runtime_gateways.graph_gateway
            gateway.stream = parent
            gateway.state_values = {"async_tasks": {"child": {"run_id": "run"}}}
            monkeypatch.setattr(gateway, "get_run_events", writes)
            msg = _make_msg(metadata={"thread_root": "root-1"})
            msg.media = [str(original)]
            channel_cli.remember_channel_origin(state.thread_id, msg)
            async_notifier.enqueue_task_notification(
                async_notifier.AsyncTaskNotification(
                    "child",
                    "data-analysis-agent",
                    "success",
                    "",
                    origin_cli_thread_id=state.thread_id,
                    run_id="run",
                )
            )
            _serve_drain_notifications(
                runtime_state=state, model=None, show_thinking=False
            )
        _wait_for_publish(publish)
        publish.assert_called_once()
        sent = publish.call_args.args[0]
        assert (sent.channel, sent.chat_id) == (msg.channel_type, msg.chat_id)
        assert sent.metadata == msg.metadata
        assert sent.content == response

        try:
            assert [p.source for p in sent.media] == [
                str(chart.resolve()),
                str(note.resolve()),
                str(plot.resolve()),
                str(report.resolve()),
            ]
            assert [type(plot)(p).read_bytes() for p in sent.media] == [
                b"retained",
                b"parent",
                b"plot",
                b"report",
            ]
        finally:
            for p in sent.media:
                p.delete()
    finally:
        _stop_loop(loop, thread)


def test_origin_remembers_sender_distinct_from_chat_id():
    """The origin stores the human-readable sender separately from chat_id, so
    the notifier closer can show the same handle a normal turn shows.

    Regression: iMessage exposes an internal chat id (e.g. "1") as chat_id
    while the handle (phone number) lives on sender. The closer must display
    sender, not chat_id, or the user sees a confusing "Replied to 1".
    """
    channel_cli.remember_channel_origin(
        "tid-sender",
        _make_msg(chat_id="1"),  # iMessage-style internal chat id
    )
    origin = channel_cli.get_channel_origin("tid-sender")
    assert origin is not None
    assert origin.chat_id == "1"  # routing id preserved
    assert origin.sender == "alice"  # human handle preserved for display
    assert channel_cli.get_channel_origin("never-registered") is None
    assert channel_cli.get_channel_origin(None) is None


@pytest.mark.parametrize("failed", [True, False], ids=["failed", "removed"])
def test_a_stopped_channels_chat_is_not_asked(monkeypatch, failed):
    """Its approval would run out unseen; the terminal asks instead. A channel
    that failed stays registered."""
    channel = SimpleNamespace(_running=True)
    channels = {"imessage": channel}
    manager = SimpleNamespace(bus=object(), get_channel=channels.get)
    monkeypatch.setattr(channel_cli, "_manager", manager)
    channel_cli.restore_channel_origin(
        "tid-stop", channel_type="imessage", chat_id="1", sender="u", metadata=None
    )
    try:
        with channel_cli.origin_prompt_options("tid-stop") as options:
            assert options
        if failed:
            channel._running = False
        else:
            channels.clear()
        with channel_cli.origin_prompt_options("tid-stop") as options:
            assert options == {}
    finally:
        channel_cli.forget_channel_origin("tid-stop")


def test_publish_returns_false_when_bus_down(monkeypatch):
    monkeypatch.setattr(channel_cli, "_bus_loop", None)
    monkeypatch.setattr(channel_cli, "_manager", None)

    channel_cli.remember_channel_origin("tid-2", _make_msg())
    assert channel_cli.publish_to_channel_origin("tid-2", "hi") is False


def test_publish_returns_false_for_empty_content_without_media(monkeypatch):
    loop, publish_outbound, thread = _install_fake_bus(monkeypatch)
    try:
        channel_cli.remember_channel_origin("tid-3", _make_msg())
        assert channel_cli.publish_to_channel_origin("tid-3", "") is False
        assert channel_cli.publish_to_channel_origin("tid-3", "   \n  ") is False
        publish_outbound.assert_not_called()
    finally:
        _stop_loop(loop, thread)


def test_whitespace_with_media_sends_no_text(monkeypatch):
    loop, publish, thread = _install_fake_bus(monkeypatch)
    try:
        channel_cli.remember_channel_origin("tid-3", _make_msg())
        assert channel_cli.publish_to_channel_origin(
            "tid-3", " \n ", media=["plot.png"]
        )
        _wait_for_publish(publish)
        publish.assert_called_once()
        sent = publish.call_args.args[0]
        assert sent.content == ""
        assert sent.media == ["plot.png"]
    finally:
        _stop_loop(loop, thread)


def test_forget_origin(monkeypatch):
    loop, publish_outbound, thread = _install_fake_bus(monkeypatch)
    try:
        channel_cli.remember_channel_origin("tid-4", _make_msg())
        channel_cli.forget_channel_origin("tid-4")
        assert channel_cli.publish_to_channel_origin("tid-4", "hi") is False
        publish_outbound.assert_not_called()
    finally:
        _stop_loop(loop, thread)


def test_remember_overwrites_same_thread(monkeypatch):
    loop, publish_outbound, thread = _install_fake_bus(monkeypatch)
    try:
        channel_cli.remember_channel_origin(
            "tid-5", _make_msg(channel_type="telegram", chat_id="111")
        )
        channel_cli.remember_channel_origin(
            "tid-5", _make_msg(channel_type="imessage", chat_id="222")
        )
        assert channel_cli.publish_to_channel_origin("tid-5", "hi") is True
        _wait_for_publish(publish_outbound)
        sent = publish_outbound.call_args.args[0]
        assert sent.channel == "imessage"
        assert sent.chat_id == "222"
    finally:
        _stop_loop(loop, thread)


def test_publish_swallows_bus_error(monkeypatch, caplog):
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _runner():
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    ready.wait(timeout=2)

    async def _boom(_msg):
        raise RuntimeError("bus dead")

    bus = MagicMock()
    bus.publish_outbound = _boom
    manager = MagicMock()
    manager.bus = bus
    monkeypatch.setattr(channel_cli, "_bus_loop", loop)
    monkeypatch.setattr(channel_cli, "_manager", manager)

    channel_cli.remember_channel_origin("tid-6", _make_msg())
    try:
        with caplog.at_level("WARNING", logger="EvoScientist.cli.channel"):
            # The publish is scheduled (returns True); the coroutine raises
            # asynchronously and the done-callback logs the failure.
            assert channel_cli.publish_to_channel_origin("tid-6", "hi") is True
            # Give the bus thread a moment to run the coroutine + callback.
            import time

            deadline = time.time() + 2.0
            while (
                not any(
                    "Async notification publish" in r.message for r in caplog.records
                )
                and time.time() < deadline
            ):
                time.sleep(0.01)
        assert any("Async notification publish" in r.message for r in caplog.records)
    finally:
        _stop_loop(loop, thread)


def test_remember_with_falsy_thread_id_noop(monkeypatch):
    """Defensive: a falsy thread_id must not pollute the registry."""
    msg = _make_msg()
    channel_cli.remember_channel_origin(None, msg)
    channel_cli.remember_channel_origin("", msg)
    with channel_cli._thread_channel_origins_lock:
        assert channel_cli._thread_channel_origins == {}


@pytest.mark.parametrize("published", [True, False])
def test_unsent_reply_releases_its_copy(monkeypatch, workspace, published):
    from pathlib import Path

    from EvoScientist.stream import display

    original = workspace.root / "figure.png"
    original.write_bytes(b"original")
    channel_cli.remember_channel_origin("pin", _make_msg())
    reply = channel_cli.NotificationReply("pin")
    monkeypatch.setattr(channel_cli, "_bus_loop", None)
    copy = display._snapshot_media_file(str(original))
    path = Path(str(copy))
    reply.on_media(copy)
    del copy
    if published:
        assert not reply.publish("report")
    assert path.exists()
    del reply
    assert not path.exists()
    assert original.read_bytes() == b"original"


def test_a_late_file_does_not_join_a_sent_reply(monkeypatch):
    sent = []
    monkeypatch.setattr(
        channel_cli,
        "publish_to_channel_origin",
        lambda *_args, media, **_kwargs: sent.append(media) or True,
    )
    channel_cli.remember_channel_origin("pin", _make_msg())
    reply = channel_cli.NotificationReply("pin")
    reply.on_media("figure.png")
    assert reply.publish("report")
    reply.on_media("late.png")
    assert sent == [["figure.png"]]


@pytest.mark.parametrize("warns", [True, False], ids=["missing", "unfinished"])
async def test_only_a_missing_child_history_warns(caplog, warns):
    from unittest.mock import AsyncMock

    from EvoScientist.gateway.server import async_run_events

    draft = {"messages": [{"type": "ai", "content": "draft", "id": "a"}]}
    history = [[{"values": {"messages": []}}], [{"next": ["model"], "values": draft}]]
    client = MagicMock()
    client.threads.get_history = AsyncMock(side_effect=[[]] if warns else history)
    assert await async_run_events(client, "child-thread", "child-run") == []
    assert ("child-run on thread child-thread" in caplog.text) is warns


@pytest.mark.parametrize("copy_failed", [False, True])
async def test_rich_notification_sends_child_plot(monkeypatch, workspace, copy_failed):
    import queue
    from contextlib import asynccontextmanager, nullcontext
    from pathlib import Path
    from unittest.mock import AsyncMock

    from EvoScientist.cli import async_notifier
    from EvoScientist.cli import interactive as interactive_mod
    from EvoScientist.config import EvoScientistConfig
    from EvoScientist.gateway import RuntimeGateways
    from EvoScientist.paths import SessionDirs
    from tests.fakes.common import FakeGraphGateway

    done = asyncio.Event()
    received = []
    agent = object()
    loader = MagicMock(agent=agent, await_ready=AsyncMock(return_value=agent))

    async def parent(_request):
        for event in _file_events("read_file", "/retained.svg"):
            yield event
        yield {"type": "text", "content": "complete"}
        yield {"type": "done", "response": "complete"}

    tasks = {"async_tasks": {"child": {"run_id": "run", "status": "running"}}}
    gateway = FakeGraphGateway(stream=parent, state_values=tasks)
    (workspace.root / "retained.svg").write_bytes(b"retained")
    (workspace.root / "figure.png").write_bytes(b"original")

    async def history(*_args):
        if copy_failed:
            # The parent's attachment is already queued. Only the child's copy fails.
            monkeypatch.setattr(
                "EvoScientist.stream.display._snapshot_media_file", lambda _: None
            )
        return _file_events("read_file", "/figure.png")

    def publish(tid, content, *, media=None, origin=None):
        origin = origin or channel_cli.get_channel_origin(tid)
        try:
            received.append(
                (
                    origin.chat_id,
                    content,
                    [Path(path).read_bytes() for path in media or []],
                )
            )
        finally:
            for path in media or []:
                path.delete()
        return True

    async def consume(*, run_message, current_thread_id, **_kwargs):
        tid = current_thread_id or "rich-case"
        announced = {"notified_async_runs": {"run": "child"}}
        channel_cli.remember_channel_origin(tid, _make_msg(chat_id="recipient"))
        notice = async_notifier.AsyncTaskNotification(
            "child", "worker", "success", "", origin_cli_thread_id=tid, run_id="run"
        )
        try:
            if current_thread_id is None:
                await run_message("report", [notice], _tid=tid, **announced)
            else:
                await run_message("report", [notice], **announced)
        finally:
            done.set()

    monkeypatch.setattr(gateway, "get_run_events", history)
    monkeypatch.setattr(
        async_notifier, "has_pending_notifications", lambda *_: not done.is_set()
    )
    monkeypatch.setattr(async_notifier, "consume_notifications", consume)
    monkeypatch.setattr(channel_cli, "publish_to_channel_origin", publish)

    @asynccontextmanager
    async def checkpointer():
        yield None

    async def prompt(*_args, **_kwargs):
        await asyncio.wait_for(done.wait(), timeout=10)
        raise EOFError

    monkeypatch.setattr(interactive_mod, "_message_queue", queue.Queue())
    monkeypatch.setattr(interactive_mod, "get_checkpointer", checkpointer)
    monkeypatch.setattr(
        interactive_mod,
        "PromptSession",
        MagicMock(return_value=MagicMock(prompt_async=prompt)),
    )
    monkeypatch.setattr(interactive_mod, "patch_stdout", lambda **_kw: nullcontext())
    monkeypatch.setattr(
        interactive_mod, "BackgroundAgentLoader", MagicMock(return_value=loader)
    )
    monkeypatch.setattr(
        interactive_mod,
        "create_runtime_gateways_for_config",
        lambda *_args, **_kwargs: RuntimeGateways(
            thread_store=gateway.thread_store, graph_gateway=gateway
        ),
    )
    monkeypatch.setattr(
        interactive_mod,
        "build_session_status_snapshot",
        AsyncMock(
            return_value=interactive_mod.make_empty_status_snapshot("test-model")
        ),
    )
    monkeypatch.setattr("EvoScientist.config.load_config", lambda: None)
    monkeypatch.setattr(
        "EvoScientist.cli.commands._pending_skill_proposals_message", lambda _root: None
    )
    await asyncio.to_thread(
        interactive_mod.cmd_interactive,
        dirs=SessionDirs(workspace),
        config=EvoScientistConfig(),
        show_thinking=False,
        channel_send_thinking=False,
    )
    if copy_failed:
        assert received == [
            (
                "recipient",
                "complete\n\nAn attachment was not sent because it could not be copied.",
                [b"retained"],
            )
        ]
    else:
        assert received == [("recipient", "complete", [b"retained", b"original"])]
