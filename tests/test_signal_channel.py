"""Tests for Signal channel implementation."""

import asyncio
import json

import pytest

from EvoScientist.channels.bus.events import OutboundMessage
from EvoScientist.channels.signal.channel import (
    SignalChannel,
    SignalConfig,
    SignalRPCError,
)


def _receive_notification(index: int) -> dict:
    timestamp = 1700000000000 + index
    return {
        "jsonrpc": "2.0",
        "method": "receive",
        "params": {
            "envelope": {
                "source": "+15559990000",
                "sourceNumber": "+15559990000",
                "sourceName": "Test",
                "timestamp": timestamp,
                "dataMessage": {
                    "message": f"hello {index}",
                    "timestamp": timestamp,
                },
            }
        },
    }


class TestSignalChannelAckReaction:
    async def test_messages_are_queued_without_waiting_for_ack_rpc(self, monkeypatch):
        """A fake signal-cli that answers at once must not delay queuing."""
        rpc_methods: list[str] = []
        clients: list[asyncio.StreamWriter] = []

        async def handle_client(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            clients.append(writer)
            while True:
                line = await reader.readline()
                if not line:
                    break
                request = json.loads(line)
                if "id" not in request:
                    continue
                rpc_methods.append(request["method"])
                response = {"jsonrpc": "2.0", "id": request["id"], "result": {}}
                writer.write((json.dumps(response) + "\n").encode())
                await writer.drain()

        server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        channel = SignalChannel(
            SignalConfig(phone_number="+15550001111", rpc_port=port)
        )

        # Bypass localhost resolution so the fake server is reached even
        # where "localhost" resolves to ::1 first and the probe would time out.
        async def _no_daemon() -> None:
            return None

        async def _connect_direct() -> None:
            channel._reader, channel._writer = await asyncio.open_connection(
                "127.0.0.1", port
            )

        monkeypatch.setattr(channel, "_ensure_daemon", _no_daemon)
        monkeypatch.setattr(channel, "_connect", _connect_direct)
        await channel.start()
        try:
            assert clients, "channel did not connect to the fake signal-cli"
            for index in range(2):
                note = _receive_notification(index)
                clients[0].write((json.dumps(note) + "\n").encode())
                await clients[0].drain()

            queued = [
                await asyncio.wait_for(channel._queue.get(), timeout=2.0)
                for _ in range(2)
            ]
            assert [msg.content for msg in queued] == ["hello 0", "hello 1"]

            for _ in range(50):
                if rpc_methods.count("sendReaction") == 2:
                    break
                await asyncio.sleep(0.02)
            assert rpc_methods.count("sendReaction") == 2
        finally:
            await channel.stop()
            for writer in clients:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
            server.close()


class _StalledWriter:
    """Socket writer whose drain never finishes, as when the peer stops reading."""

    def __init__(self) -> None:
        self.writes: list[bytes] = []
        self.closed = False
        self.drain_started = asyncio.Event()

    def write(self, data: bytes) -> None:
        self.writes.append(data)

    async def drain(self) -> None:
        self.drain_started.set()
        await asyncio.Event().wait()

    def is_closing(self) -> bool:
        return self.closed

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        return None


class _FailingWriter(_StalledWriter):
    async def drain(self) -> None:
        raise ConnectionResetError("socket closed")


class _TrackingWriter(_StalledWriter):
    def __init__(self) -> None:
        super().__init__()
        self.channel: SignalChannel | None = None
        self.pending_tasks_at_close: list[asyncio.Task] = []

    def close(self) -> None:
        if self.channel is not None:
            self.pending_tasks_at_close = [
                task for task in self.channel._background_tasks if not task.done()
            ]
        super().close()


async def test_rpc_call_times_out_during_drain_and_clears_pending():
    channel = SignalChannel(SignalConfig(phone_number="+15550001111"))
    writer = _StalledWriter()
    channel._writer = writer

    with pytest.raises(SignalRPCError):
        await asyncio.wait_for(
            channel._rpc_call("sendReaction", {"emoji": "eyes"}, timeout=0.05),
            timeout=1.0,
        )

    assert len(writer.writes) == 1
    assert channel._pending_rpcs == {}


async def test_rpc_call_drops_pending_future_when_drain_fails():
    channel = SignalChannel(SignalConfig(phone_number="+15550001111"))
    channel._writer = _FailingWriter()

    with pytest.raises(SignalRPCError) as exc_info:
        await channel._rpc_call("sendReaction", {})

    assert isinstance(exc_info.value.__cause__, ConnectionResetError)
    assert channel._pending_rpcs == {}


async def test_rpc_call_drops_pending_future_when_cancelled():
    channel = SignalChannel(SignalConfig(phone_number="+15550001111"))
    writer = _StalledWriter()
    channel._writer = writer

    task = asyncio.create_task(channel._rpc_call("sendReaction", {}))
    await writer.drain_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert channel._pending_rpcs == {}


async def test_cleanup_cancels_ack_tasks_before_closing_writer():
    channel = SignalChannel(SignalConfig(phone_number="+15550001111"))
    writer = _TrackingWriter()
    writer.channel = channel
    channel._writer = writer
    channel._cache_msg_sender("1700000000000", "+15559990000")

    await channel._send_ack_reaction("+15559990000", "1700000000000")
    await writer.drain_started.wait()
    tasks = list(channel._background_tasks)
    assert len(tasks) == 1

    await channel._cleanup()

    assert tasks[0].done()
    assert writer.pending_tasks_at_close == []
    assert writer.closed
    assert channel._background_tasks == set()


def _outbound(content: str = "hi") -> OutboundMessage:
    return OutboundMessage(channel="signal", chat_id="+15559990000", content=content)


def test_rpc_failure_is_not_retried():
    channel = SignalChannel(SignalConfig(phone_number="+15550001111"))

    assert channel._extract_retry_after(SignalRPCError("timed out")) is None


async def test_send_reports_timed_out_drain_as_failure_without_retry():
    channel = SignalChannel(SignalConfig(phone_number="+15550001111"))
    channel._rpc_timeout = 0.05
    writer = _StalledWriter()
    channel._writer = writer

    sent = await channel.send(_outbound())

    assert sent is False
    assert len(writer.writes) == 1
    assert channel._pending_rpcs == {}


async def test_send_reports_failed_drain_as_failure_without_retry():
    channel = SignalChannel(SignalConfig(phone_number="+15550001111"))
    writer = _FailingWriter()
    channel._writer = writer

    sent = await channel.send(_outbound())

    assert sent is False
    assert len(writer.writes) == 1


async def test_send_media_reports_timed_out_drain_as_failure():
    channel = SignalChannel(SignalConfig(phone_number="+15550001111"))
    channel._rpc_timeout = 0.05
    writer = _StalledWriter()
    channel._writer = writer

    sent = await channel.send_media("+15559990000", "photo.jpg")

    assert sent is False
    assert len(writer.writes) == 1


async def test_typing_and_ack_reactions_stay_best_effort():
    channel = SignalChannel(SignalConfig(phone_number="+15550001111"))
    channel._rpc_timeout = 0.05
    writer = _StalledWriter()
    channel._writer = writer
    channel._cache_msg_sender("1700000000000", "+15559990000")

    await channel._send_typing_action("+15559990000")
    await channel._send_ack_reaction("+15559990000", "1700000000000")
    tasks = list(channel._background_tasks)
    assert len(tasks) == 1
    await asyncio.gather(*tasks)
    await channel._remove_ack_reaction("+15559990000", "1700000000000")

    assert len(writer.writes) == 3
    assert channel._pending_rpcs == {}


async def test_rpc_error_response_fails_send_without_retry(monkeypatch):
    requests: list[dict] = []
    clients: list[asyncio.StreamWriter] = []

    async def handle_client(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        clients.append(writer)
        while True:
            line = await reader.readline()
            if not line:
                break
            request = json.loads(line)
            if "id" not in request:
                continue
            requests.append(request)
            response = {
                "jsonrpc": "2.0",
                "id": request["id"],
                "error": {"code": -1, "message": "Failed to send"},
            }
            writer.write((json.dumps(response) + "\n").encode())
            await writer.drain()

    server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    channel = SignalChannel(SignalConfig(phone_number="+15550001111", rpc_port=port))

    async def _no_daemon() -> None:
        return None

    async def _connect_direct() -> None:
        channel._reader, channel._writer = await asyncio.open_connection(
            "127.0.0.1", port
        )

    monkeypatch.setattr(channel, "_ensure_daemon", _no_daemon)
    monkeypatch.setattr(channel, "_connect", _connect_direct)
    await channel.start()
    try:
        sent = await channel.send(_outbound())
        assert sent is False
        assert len(requests) == 1
        assert channel._pending_rpcs == {}
    finally:
        await channel.stop()
        for writer in clients:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
        server.close()
