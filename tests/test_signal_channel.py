"""Signal channel: a stop while a reply is in flight must not cancel the sender."""

from __future__ import annotations

import asyncio
import gc

import pytest

from EvoScientist.channels.bus.events import OutboundMessage
from EvoScientist.channels.signal.channel import SignalChannel, SignalConfig


class _FakeWriter:
    """Writer of the JSON RPC socket: accepts a request and never answers it."""

    def __init__(self) -> None:
        self.closed = False

    def write(self, data: bytes) -> None:
        pass

    async def drain(self) -> None:
        pass

    def is_closing(self) -> bool:
        return self.closed

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        pass


def _sending_channel() -> tuple[SignalChannel, asyncio.Task]:
    channel = SignalChannel(SignalConfig(phone_number="+15550001"))
    channel._writer = _FakeWriter()
    channel._running = True
    message = OutboundMessage(channel="signal", chat_id="+15550002", content="hello")
    return channel, asyncio.create_task(channel.send(message))


@pytest.mark.asyncio
async def test_stop_does_not_cancel_an_in_flight_send() -> None:
    """Stopping the channel ends the wait for the RPC with an error, so the
    caller's task keeps running: a CancelledError from here would stop the
    outbound dispatcher that serves every channel (#1067)."""
    channel, send_task = _sending_channel()
    for _ in range(100):
        if channel._pending_rpcs:
            break
        await asyncio.sleep(0)
    assert channel._pending_rpcs, "the send did not reach the RPC call"

    await channel.stop()

    # The send reports the failure, and the task is not cancelled.
    assert await send_task is False
    assert not send_task.cancelled()


class _FailingWriteWriter(_FakeWriter):
    """Writer that fails as soon as a request is written to it."""

    def write(self, data: bytes) -> None:
        raise ConnectionError("signal-cli socket closed")


class _StallingDrainWriter(_FakeWriter):
    """Writer that holds drain() until released, then fails as a closed socket does."""

    def __init__(self) -> None:
        super().__init__()
        self.in_drain = asyncio.Event()
        self.release = asyncio.Event()

    async def drain(self) -> None:
        self.in_drain.set()
        await self.release.wait()
        raise ConnectionError("signal-cli socket closed")


@pytest.mark.asyncio
async def test_failed_write_leaves_no_pending_rpc() -> None:
    """A call whose write fails must not leave its future registered."""
    channel = SignalChannel(SignalConfig(phone_number="+15550001"))
    channel._writer = _FailingWriteWriter()

    with pytest.raises(ConnectionError):
        await channel._rpc_call("send", {"message": "hi"})

    assert channel._pending_rpcs == {}


@pytest.mark.asyncio
async def test_stop_before_the_response_wait_leaves_no_unretrieved_error() -> None:
    """Stop ends the pending future while the caller is still in drain(). If
    drain() then fails, the call never awaits the future: its error must still
    be retrieved, or asyncio logs 'Future exception was never retrieved'."""
    loop = asyncio.get_running_loop()
    seen: list[dict] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: seen.append(context))
    try:
        channel = SignalChannel(SignalConfig(phone_number="+15550001"))
        writer = _StallingDrainWriter()
        channel._writer = writer
        channel._running = True
        call = asyncio.create_task(channel._rpc_call("send", {"message": "hi"}))
        await writer.in_drain.wait()
        assert channel._pending_rpcs

        await channel.stop()
        writer.release.set()
        try:
            await call
        except ConnectionError:
            pass
        assert channel._pending_rpcs == {}
        del call

        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)

    assert [c for c in seen if "never retrieved" in c.get("message", "")] == []
