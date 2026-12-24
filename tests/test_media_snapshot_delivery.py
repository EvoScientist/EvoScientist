"""Media sent to a chat is the file as it was when the tool result arrived (#779)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from EvoScientist.stream import display


def _result_event(state: display.StreamState, path: str) -> dict:
    state.handle_event(
        {
            "type": "tool_call",
            "id": "tc1",
            "name": "write_file",
            "args": {"file_path": path},
        }
    )
    result = {
        "type": "tool_result",
        "id": "tc1",
        "name": "write_file",
        "content": "ok",
        "success": True,
    }
    state.handle_event(result)
    return result


def test_snapshot_is_sent_and_cleanup_removes_it(tmp_path):
    original = tmp_path / "fig.png"
    original.write_bytes(b"original")
    state = display.StreamState()
    result = _result_event(state, str(original))
    sent: list[str] = []

    display.forward_media_result(state, result, set(), sent.append, tmp_path)
    assert len(sent) == 1
    snapshot = Path(sent[0])
    assert snapshot != original
    assert snapshot.name == "fig.png"
    assert snapshot.read_bytes() == b"original"

    # A later write or delete in the same turn cannot change what is delivered.
    original.write_bytes(b"changed")
    assert snapshot.read_bytes() == b"original"
    original.unlink()
    assert snapshot.read_bytes() == b"original"

    display.release_media_snapshot(sent[0])
    assert not snapshot.exists()


@pytest.mark.parametrize(
    "outcome", ["sent", "refused", "error", "unready", "cancelled"]
)
async def test_standalone_releases_sent_snapshots(tmp_path, monkeypatch, outcome):
    """The standalone runner bypasses ChannelManager when sending snapshots."""
    from EvoScientist.channels.bus.events import OutboundMessage
    from EvoScientist.channels.standalone import _deliver_outbound
    from tests.fakes.common import StubChannel

    source = tmp_path / "plot.svg"
    source.write_bytes(b"first")
    state = display.StreamState()
    event = _result_event(state, str(source))
    copies = []
    display.forward_media_result(state, event, set(), copies.append, tmp_path)
    (snapshot,) = copies
    copy = Path(snapshot)
    channel = StubChannel()
    seen = []

    async def receive(recipient, file_path, caption="", metadata=None):
        seen.append(Path(file_path).read_bytes())
        if outcome == "error":
            raise OSError("delivery failed")
        if outcome == "cancelled":
            raise asyncio.CancelledError
        return outcome == "sent"

    try:
        assert copy != source
        source.write_bytes(b"second")
        monkeypatch.setattr(channel, "_send_media_impl", receive)
        if outcome == "unready":
            monkeypatch.setattr(channel, "_is_ready", lambda: False)
        msg = OutboundMessage(channel="stub", chat_id="local", content="", media=copies)
        if outcome == "sent":
            await _deliver_outbound(channel, msg)
        elif outcome == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await _deliver_outbound(channel, msg)
        else:
            with pytest.raises(RuntimeError, match="send_media"):
                await _deliver_outbound(channel, msg)
        assert seen == ([] if outcome == "unready" else [b"first"])
        assert source.read_bytes() == b"second"
        assert not copy.exists()
        assert not copy.parent.exists()
    finally:
        display.release_media_snapshot(snapshot)


async def test_channel_preserves_ordinary_file(tmp_path):
    from tests.fakes.common import StubChannel

    source = tmp_path / "keep.svg"
    source.write_bytes(b"original")
    await StubChannel().send_media("local", str(source))
    assert source.read_bytes() == b"original"


@pytest.mark.parametrize("failure", ["tempdir", "copy"])
def test_copy_failure_does_not_abort_or_mark_as_sent(
    tmp_path, monkeypatch, caplog, failure
):
    src = tmp_path / "chart.png"
    src.write_bytes(b"original")
    state = display.StreamState()
    event = _result_event(state, str(src))
    root = display._snapshot_parent()
    before = set(root.iterdir())

    def fail(*args, **kwargs):
        if failure == "copy":
            args[1].write_bytes(b"partial")
        raise OSError("out of space")

    seen = set()
    queued = []
    with monkeypatch.context() as m:
        if failure == "copy":
            m.setattr(display.shutil, "copyfile", fail)
        else:
            m.setattr(display.tempfile, "mkdtemp", fail)
        display.forward_media_result(state, event, seen, queued.append, tmp_path)
    assert not queued
    assert not seen
    assert set(root.iterdir()) == before
    assert "Could not copy media file" in caplog.text
    assert src.read_bytes() == b"original"
    assert state.with_media_notice("") == (
        "An attachment was not sent because it could not be copied."
    )

    # A successful retry in this turn must clear the warning.
    display.forward_media_result(state, event, seen, queued.append, tmp_path)
    (copy,) = queued
    try:
        assert state.with_media_notice("done") == "done"
    finally:
        display.release_media_snapshot(copy)


def test_one_notice_for_remaining_failures_after_retry(tmp_path, monkeypatch):
    state = display.StreamState()
    seen = set()
    queued = []
    with monkeypatch.context() as m:
        m.setattr(display, "_snapshot_media_file", lambda _path: None)
        for name in ("private.png", "other.png", "private.png"):
            (tmp_path / name).write_bytes(b"data")
            event = _result_event(state, "/" + name)
            display.forward_media_result(state, event, seen, queued.append, tmp_path)
    assert not queued
    assert state.with_media_notice("done") == (
        "done\n\nSome attachments were not sent because they could not be copied."
    )

    # Different spellings of the same file should clear the same failure.
    retry = _result_event(state, "private.png")
    display.forward_media_result(state, retry, seen, queued.append, tmp_path)
    (copy,) = queued
    try:
        assert state.with_media_notice("done") == (
            "done\n\nAn attachment was not sent because it could not be copied."
        )
    finally:
        display.release_media_snapshot(copy)


def test_snapshot_left_in_queue_is_deleted_on_exit(tmp_path, monkeypatch):
    import atexit

    callbacks = []
    src = tmp_path / "chart.svg"
    src.write_text("chart")
    with monkeypatch.context() as m:
        m.setattr(display, "_snapshot_root", None)
        m.setattr(atexit, "register", callbacks.append)
        copy = display._snapshot_media_file(str(src))
    assert copy is not None
    assert Path(copy).exists()
    (cleanup,) = callbacks
    cleanup()
    assert not Path(copy).parent.parent.exists()
    assert src.read_text() == "chart"


async def test_standalone_releases_unstarted_files(tmp_path, monkeypatch):
    from EvoScientist.channels.bus.events import OutboundMessage
    from EvoScientist.channels.standalone import _deliver_outbound
    from tests.fakes.common import StubChannel

    src = tmp_path / "a.svg"
    src.write_bytes(b"original")
    copies = [display._snapshot_media_file(str(src)) for _ in range(2)]
    channel = StubChannel()
    monkeypatch.setattr(channel, "_is_ready", lambda: False)
    msg = OutboundMessage(channel="stub", chat_id="local", content="", media=copies)
    with pytest.raises(RuntimeError, match="send_media"):
        await _deliver_outbound(channel, msg)
    assert all(not Path(c).exists() for c in copies)
    assert src.read_bytes() == b"original"


@pytest.mark.parametrize("cancel", [False, True])
async def test_email_worker_keeps_snapshot_until_done(tmp_path, monkeypatch, cancel):
    import threading

    from EvoScientist.channels.email.channel import EmailChannel, EmailConfig

    channel = EmailChannel(EmailConfig(smtp_host="offline.invalid"))
    src = tmp_path / "plot.svg"
    src.write_bytes(b"first")
    copy = display._snapshot_media_file(str(src))
    assert copy is not None
    src.write_bytes(b"second")
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    resume = threading.Event()
    seen = []

    def send(_recipient, path, _caption, _meta):
        loop.call_soon_threadsafe(started.set)
        assert resume.wait(5)
        seen.append(Path(path).read_bytes())

    monkeypatch.setattr(channel, "_smtp_send_attachment", send)
    task = asyncio.create_task(channel.send_media("local", copy))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert Path(copy).is_file()
    finally:
        resume.set()
    if not cancel:
        assert await task
    async with asyncio.timeout(5):
        while Path(copy).exists():
            await asyncio.sleep(0.01)
    assert seen == [b"first"]
    assert src.read_bytes() == b"second"


@pytest.mark.parametrize("shutdown", [False, True])
async def test_unregistered_channel_releases_queued_copy(tmp_path, shutdown):
    from EvoScientist.channels.bus.events import OutboundMessage
    from EvoScientist.channels.bus.message_bus import MessageBus
    from EvoScientist.channels.channel_manager import ChannelManager

    bus = MessageBus()
    manager = ChannelManager(bus, media_dir=tmp_path)
    src = tmp_path / "plot.svg"
    src.write_bytes(b"first")
    copy = display._snapshot_media_file(str(src))
    assert copy is not None
    await bus.publish_outbound(
        OutboundMessage(
            channel="gone", chat_id="local", content="", media=[copy, str(src)]
        )
    )
    if shutdown:
        await manager.stop_all()
    else:
        task = asyncio.create_task(manager._dispatch_outbound())
        try:
            async with asyncio.timeout(3):
                while Path(copy).exists():
                    await asyncio.sleep(0.01)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert not Path(copy).exists()
    assert src.read_bytes() == b"first"
