"""Tests for Signal channel implementation."""

import asyncio
import json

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
