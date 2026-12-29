"""Media sent to a chat is the file as it was when the tool result arrived (#779)."""

from __future__ import annotations

import asyncio
import gc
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


def _forward(source: Path, send) -> None:
    state = display.StreamState()
    result = _result_event(state, str(source))
    display.forward_media_result(state, result, set(), send, source.parent)


@pytest.mark.parametrize(
    "outcome", ["sent", "deleted", "refused", "error", "unready", "cancelled"]
)
async def test_standalone_delivers_original_and_releases_copy(
    tmp_path, monkeypatch, outcome
):
    from EvoScientist.channels.bus.events import OutboundMessage
    from EvoScientist.channels.standalone import _deliver_outbound
    from tests.fakes.common import StubChannel

    source = tmp_path / "plot.svg"
    source.write_bytes(b"first")
    copies = []
    _forward(source, copies.append)
    copy = Path(str(copies[0]))
    assert copy != source
    assert copy.name == source.name
    if outcome == "deleted":
        source.unlink()
    else:
        source.write_bytes(b"second")
    channel = StubChannel()
    seen = []

    async def receive(recipient, file_path, caption="", metadata=None):
        seen.append(Path(file_path).read_bytes())
        if outcome == "error":
            raise OSError("delivery failed")
        if outcome == "cancelled":
            raise asyncio.CancelledError
        return outcome in {"sent", "deleted"}

    monkeypatch.setattr(channel, "_send_media_impl", receive)
    if outcome == "unready":
        monkeypatch.setattr(channel, "_is_ready", lambda: False)
    msg = OutboundMessage(channel="stub", chat_id="local", content="", media=copies)
    if outcome in {"sent", "deleted"}:
        await _deliver_outbound(channel, msg)
        assert not copy.exists()
    elif outcome == "cancelled":
        with pytest.raises(asyncio.CancelledError):
            await _deliver_outbound(channel, msg)
    else:
        with pytest.raises(RuntimeError, match="send_media"):
            await _deliver_outbound(channel, msg)
    assert seen == ([] if outcome == "unready" else [b"first"])
    if outcome != "deleted":
        assert source.read_bytes() == b"second"
    del msg, copies
    gc.collect()
    assert not copy.parent.exists()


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
    root = tmp_path / "copies"
    root.mkdir()
    monkeypatch.setattr(display.tempfile, "tempdir", str(root))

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
    assert not list(root.iterdir())
    assert "Could not copy media file" in caplog.text
    assert src.read_bytes() == b"original"
    assert state.with_media_notice("") == (
        "An attachment was not sent because it could not be copied."
    )

    # A successful retry in this turn must clear the warning.
    display.forward_media_result(state, event, seen, queued.append, tmp_path)
    assert len(queued) == 1
    assert state.with_media_notice("done") == "done"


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
    assert len(queued) == 1
    assert state.with_media_notice("done") == (
        "done\n\nAn attachment was not sent because it could not be copied."
    )


@pytest.mark.parametrize("queued", [True, False])
def test_discarded_send_releases_copy(tmp_path, queued):
    import logging

    from EvoScientist.channels.bus.events import OutboundMessage
    from EvoScientist.cli.channel_sends import PendingChannelSends
    from tests.fakes.common import StubChannel

    source = tmp_path / "plot.svg"
    source.write_bytes(b"first")
    copies = []
    _forward(source, copies.append)
    copy = Path(str(copies[0]))
    if queued:
        msg = OutboundMessage("stub", "local", "", media=[copies.pop()])
        assert copy.read_bytes() == b"first"
        del msg
    else:
        sends = PendingChannelSends(None, logging.getLogger(__name__))
        sends.submit(StubChannel().send_media("local", copies.pop()), "Media")
    gc.collect()
    assert not copy.parent.exists()
    assert source.read_bytes() == b"first"


async def test_cancelled_email_keeps_copy_while_worker_reads(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from EvoScientist.channels.email.channel import EmailChannel, EmailConfig

    channel = EmailChannel(EmailConfig(smtp_host="offline.invalid"))
    source = tmp_path / "plot.svg"
    source.write_bytes(b"first")
    copies = []
    _forward(source, copies.append)
    copy = Path(str(copies[0]))
    source.write_bytes(b"second")
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    resume = threading.Event()
    seen = []

    def send(_recipient, path, _caption, _meta):
        loop.call_soon_threadsafe(started.set)
        assert resume.wait(5)
        seen.append(Path(path).read_bytes())

    monkeypatch.setattr(channel, "_smtp_send_attachment", send)
    with ThreadPoolExecutor(max_workers=1) as worker:
        run = loop.run_in_executor
        monkeypatch.setattr(
            loop, "run_in_executor", lambda _, fn, *a: run(worker, fn, *a)
        )
        task = asyncio.create_task(channel.send_media("local", copies.pop()))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            del task
            await asyncio.sleep(0)
            gc.collect()
            assert copy.is_file()
        finally:
            resume.set()
    gc.collect()
    assert not copy.parent.exists()
    assert seen == [b"first"]
    assert source.read_bytes() == b"second"


@pytest.mark.parametrize("end", ["timeout", "cancel", "disconnect"])
async def test_imessage_keeps_copy_until_reply_or_disconnect(tmp_path, end):
    """A queued imsg send can open the file after the caller stops waiting."""
    import json
    from functools import partial
    from unittest.mock import AsyncMock, Mock

    from EvoScientist.channels.imessage.channel_rpc import IMessageChannelRpc
    from EvoScientist.channels.imessage.rpc_client import ImsgRpcClient

    client = ImsgRpcClient()
    lines = asyncio.Queue()
    client._process = Mock(stdin=Mock(write=lines.put_nowait, drain=AsyncMock()))
    if end != "cancel":
        client.request = partial(client.request, timeout=0)
    channel = IMessageChannelRpc()
    channel._client = client

    source = tmp_path / "plot.svg"
    source.write_bytes(b"first")
    copies = []
    _forward(source, copies.append)
    send = asyncio.create_task(channel.send_media("+15555550100", copies.pop()))
    request = json.loads(await asyncio.wait_for(lines.get(), timeout=2))
    if end == "cancel":
        send.cancel()
        with pytest.raises(asyncio.CancelledError):
            await send
    else:
        assert not await send

    del send
    await asyncio.sleep(0)  # Drop the cancelled task and its traceback.
    source.write_bytes(b"second")
    copy = Path(request["params"]["file"])
    gc.collect()
    assert copy.read_bytes() == b"first"
    if end == "disconnect":
        client._process.stdout = asyncio.StreamReader()
        client._process.stdout.feed_eof()
        await client._read_loop()
    else:
        client._handle_line(json.dumps({"id": request["id"], "result": {"ok": True}}))
    gc.collect()
    assert not copy.parent.exists()
    assert source.read_bytes() == b"second"
