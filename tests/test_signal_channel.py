"""Tests for Signal channel implementation."""

import asyncio
import json
from functools import partial

import pytest

from EvoScientist.channels.bus.events import OutboundMessage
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
    @pytest.mark.parametrize("answers_reactions", [True, False])
    async def test_ack_reaction_does_not_delay_messages_or_stop(
        self, monkeypatch, answers_reactions
    ):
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
                if request["method"] == "sendReaction" and not answers_reactions:
                    continue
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

            messages = channel.receive()
            received = [
                await asyncio.wait_for(anext(messages), timeout=2.0) for _ in range(2)
            ]
            assert [msg.content for msg in received] == ["hello 0", "hello 1"]

            for _ in range(50):
                if rpc_methods.count("sendReaction") == 2:
                    break
                await asyncio.sleep(0.02)
            assert rpc_methods.count("sendReaction") == 2
        finally:
            await asyncio.wait_for(channel.stop(), timeout=2.0)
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

    def write(self, data: bytes) -> None:
        self.writes.append(data)

    async def drain(self) -> None:
        await asyncio.Event().wait()

    def is_closing(self) -> bool:
        return False


async def test_send_returns_when_signal_cli_stops_reading(monkeypatch):
    channel = SignalChannel(SignalConfig(phone_number="+15550001111"))
    writer = _StalledWriter()
    channel._writer = writer
    monkeypatch.setattr(channel, "_rpc_call", partial(channel._rpc_call, timeout=0.05))

    await asyncio.wait_for(
        channel.send(
            OutboundMessage(channel="signal", chat_id="+15559990000", content="hi")
        ),
        timeout=2.0,
    )

    assert len(writer.writes) == 1


class _SilentWriter(_StalledWriter):
    """Socket writer to a signal-cli that takes requests and never answers."""

    async def drain(self) -> None:
        pass

    def close(self) -> None:
        pass

    async def wait_closed(self) -> None:
        pass


async def _send_waiting_for_signal_cli() -> tuple[SignalChannel, asyncio.Task]:
    channel = SignalChannel(SignalConfig(phone_number="+15550001111"))
    channel._writer = _SilentWriter()
    send = asyncio.create_task(
        channel.send(
            OutboundMessage(channel="signal", chat_id="+15559990000", content="hi")
        )
    )
    async with asyncio.timeout(2.0):
        while not channel._writer.writes:
            await asyncio.sleep(0)
    return channel, send


async def test_stop_fails_a_waiting_send_instead_of_cancelling_it():
    channel, send = await _send_waiting_for_signal_cli()

    await channel.stop()

    assert await asyncio.wait_for(send, timeout=2.0) is False


async def test_a_send_cancelled_right_after_stop_ends_as_cancelled():
    """The standalone runner stops the channel, then cancels its dispatcher."""
    channel, send = await _send_waiting_for_signal_cli()

    await channel.stop()
    send.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(send, timeout=2.0)
