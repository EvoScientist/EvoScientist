"""Tests for Signal channel implementation."""

import asyncio
import json

import pytest

from EvoScientist.channels.signal.channel import SignalChannel, SignalConfig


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
            # start() can return before the server has accepted the connection.
            for _ in range(200):
                if clients:
                    break
                await asyncio.sleep(0.01)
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

    result = await asyncio.wait_for(
        channel._rpc_call("sendReaction", {"emoji": "eyes"}, timeout=0.05),
        timeout=1.0,
    )

    assert result is None
    assert len(writer.writes) == 1
    assert channel._pending_rpcs == {}


async def test_rpc_call_drops_pending_future_when_drain_fails():
    channel = SignalChannel(SignalConfig(phone_number="+15550001111"))
    channel._writer = _FailingWriter()

    with pytest.raises(ConnectionResetError):
        await channel._rpc_call("sendReaction", {})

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

    assert tasks[0].cancelled()
    assert writer.pending_tasks_at_close == []
    assert writer.closed
    assert channel._background_tasks == set()
