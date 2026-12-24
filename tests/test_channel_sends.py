"""Behavioral tests for channel sends crossing frontend event loops."""

from __future__ import annotations

import asyncio
import logging
import threading

import pytest

from EvoScientist.cli.channel_sends import PendingChannelSends
from EvoScientist.runtime import AsyncRuntime


@pytest.mark.asyncio
async def test_pending_send_does_not_stall_owned_runtime() -> None:
    """A blocked channel transport must not block unrelated runtime work."""
    bus_loop = asyncio.get_running_loop()
    send_started = asyncio.Event()
    release_send = asyncio.Event()
    runtime_progressed = threading.Event()
    sends = PendingChannelSends(bus_loop, logging.getLogger(__name__))

    async def _blocked_send() -> None:
        send_started.set()
        await release_send.wait()

    async def _stream_callback_and_probe() -> None:
        sends.submit(_blocked_send(), "Thinking")
        await asyncio.sleep(0)
        runtime_progressed.set()

    with AsyncRuntime(thread_name="test-channel-send-runtime") as runtime:
        callback = runtime.submit(_stream_callback_and_probe)
        await asyncio.wait_for(send_started.wait(), timeout=1)
        assert runtime_progressed.wait(timeout=1)
        callback.result(timeout=1)

        settle = asyncio.create_task(sends.settle_async())
        await asyncio.sleep(0)
        assert not settle.done()

        release_send.set()
        await asyncio.wait_for(settle, timeout=1)


@pytest.mark.asyncio
async def test_async_settlement_waits_for_every_scheduled_send() -> None:
    """The channel response can wait for all callback delivery off-loop."""
    first_started = asyncio.Event()
    first_release = asyncio.Event()
    events: list[str] = []
    sends = PendingChannelSends(asyncio.get_running_loop(), logging.getLogger(__name__))

    async def _first() -> None:
        events.append("first-started")
        first_started.set()
        await first_release.wait()
        events.append("first-finished")

    async def _second() -> None:
        events.append("second-finished")

    sends.submit(_first(), "First")
    sends.submit(_second(), "Second")

    settle = asyncio.create_task(sends.settle_async())
    await asyncio.wait_for(first_started.wait(), timeout=1)
    assert not settle.done()
    assert events == ["first-started"]

    first_release.set()
    await asyncio.wait_for(settle, timeout=1)

    assert events == ["first-started", "first-finished", "second-finished"]


@pytest.mark.parametrize("mode", ["missing", "closed", "waiting", "started"])
async def test_on_discard_only_for_unstarted_sends(mode):
    from unittest.mock import Mock

    loop = None if mode == "missing" else asyncio.get_running_loop()
    if mode == "closed":
        loop = asyncio.new_event_loop()
        loop.close()
    sends = PendingChannelSends(loop, logging.getLogger(__name__))
    discard = Mock()
    blocker = asyncio.Event()
    started = asyncio.Event()

    async def send():
        started.set()
        await blocker.wait()

    if mode == "waiting":
        sends.submit(blocker.wait(), "Thinking")
    sends.submit(send(), "Media", on_discard=discard)
    if mode in ("waiting", "started"):
        settle = asyncio.create_task(sends.settle_async())
        if mode == "started":
            await asyncio.wait_for(started.wait(), timeout=2)
        else:
            await asyncio.sleep(0)
        settle.cancel()
        with pytest.raises(asyncio.CancelledError):
            await settle
        async with asyncio.timeout(2):
            while mode == "waiting" and not discard.called:
                await asyncio.sleep(0)
    if mode == "started":
        discard.assert_not_called()
    else:
        assert not started.is_set()
        discard.assert_called_once_with()
