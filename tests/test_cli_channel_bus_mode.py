"""Tests for channel bus-mode thinking propagation."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from EvoScientist.channels.bus.message_bus import MessageBus
from EvoScientist.channels.channel_manager import ChannelManager
from EvoScientist.cli import channel as channel_cli
from tests.fakes.common import StubChannel, no_config_rule


@pytest.fixture(autouse=True)
def _restore_channel_globals():
    """Restore the bus-mode globals after each test."""
    original = {
        "_manager": channel_cli._manager,
        "_bus_loop": channel_cli._bus_loop,
        "_bus_thread": channel_cli._bus_thread,
    }
    yield
    channel_cli._manager = original["_manager"]
    channel_cli._bus_loop = original["_bus_loop"]
    channel_cli._bus_thread = original["_bus_thread"]


def test_auto_start_channel_passes_send_thinking(monkeypatch, tmp_path):
    from EvoScientist.commands.base import ChannelRuntime

    captured = {}

    def _fake_start(config, agent, thread_id, *, media_dir, send_thinking=None):
        captured["media_dir"] = media_dir
        captured["send_thinking"] = send_thinking
        captured["thread_id"] = thread_id
        captured["agent"] = agent
        return [("telegram", True, "connected (bus)")]

    monkeypatch.setattr(channel_cli, "_start_channels_bus_mode", _fake_start)
    monkeypatch.setattr(channel_cli, "_print_channel_panel", lambda _rows: None)

    config = SimpleNamespace(channel_enabled="telegram")
    agent = object()
    runtime = ChannelRuntime()
    channel_cli._auto_start_channel(
        agent,
        "thread-1",
        config,
        media_dir=tmp_path,
        send_thinking=False,
        runtime=runtime,
    )

    assert captured["media_dir"] == tmp_path
    assert captured["send_thinking"] is False
    assert captured["thread_id"] == "thread-1"
    assert captured["agent"] is agent
    assert runtime.agent is agent
    assert runtime.thread_id == "thread-1"


def test_auto_start_channel_reports_startup_failure(monkeypatch, tmp_path):
    from EvoScientist.commands.base import ChannelRuntime

    rows = [("telegram", False, "failed: dependency missing")]
    rendered = []
    monkeypatch.setattr(
        channel_cli,
        "_start_channels_bus_mode",
        lambda *_args, **_kwargs: rows,
    )
    monkeypatch.setattr(channel_cli, "_print_channel_panel", rendered.append)
    runtime = ChannelRuntime()

    result = channel_cli._auto_start_channel(
        object(),
        "thread-1",
        SimpleNamespace(channel_enabled="telegram"),
        media_dir=tmp_path,
        runtime=runtime,
    )

    assert result == rows
    assert rendered == [rows]
    assert runtime.agent is None
    assert runtime.thread_id is None


def test_auto_start_channel_binds_runtime_while_starting(monkeypatch, tmp_path):
    from EvoScientist.channels.channel_manager import CHANNEL_STARTUP_PENDING_DETAIL
    from EvoScientist.commands.base import ChannelRuntime

    rows = [("telegram", False, CHANNEL_STARTUP_PENDING_DETAIL)]
    monkeypatch.setattr(
        channel_cli,
        "_start_channels_bus_mode",
        lambda *_args, **_kwargs: rows,
    )
    monkeypatch.setattr(channel_cli, "_print_channel_panel", lambda _rows: None)
    agent = object()
    runtime = ChannelRuntime()

    result = channel_cli._auto_start_channel(
        agent,
        "thread-1",
        SimpleNamespace(channel_enabled="telegram"),
        media_dir=tmp_path,
        runtime=runtime,
    )

    assert result == rows
    assert runtime.agent is agent
    assert runtime.thread_id == "thread-1"


def test_get_channel_startup_results_without_manager():
    channel_cli._manager = None

    assert channel_cli.get_channel_startup_results() == []


def test_stopping_the_channels_ends_an_approval_that_waits(monkeypatch, tmp_path):
    """The turn that asked held serve's exit until the prompt timed out."""
    asked = threading.Event()

    class Chat(StubChannel):
        async def _send_chunk(self, *args):
            asked.set()

    manager = ChannelManager(MessageBus(), media_dir=tmp_path, health_port=0)
    manager.register(Chat())
    monkeypatch.setattr(ChannelManager, "from_config", lambda *_, **__: manager)
    no_config_rule(monkeypatch)
    msg = channel_cli.ChannelMessage(
        msg_id="m1",
        content="",
        sender="u1",
        channel_type="stub",
        chat_id="c1",
        bus_ref=manager.bus,
    )
    outcomes = []
    turn = threading.Thread(
        target=lambda: outcomes.append(
            channel_cli.channel_hitl_prompt([{"name": "execute"}], msg)
        ),
        daemon=True,
    )

    channel_cli._start_channels_bus_mode(
        SimpleNamespace(), None, "tid", media_dir=tmp_path
    )
    try:
        turn.start()
        assert asked.wait(timeout=5)
    finally:
        channel_cli._channels_stop()
    turn.join(timeout=5)

    assert [outcome.decisions for outcome in outcomes] == [None]
