"""Signal channel: a stop while a reply is in flight must not cancel the sender."""

from __future__ import annotations

import asyncio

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
