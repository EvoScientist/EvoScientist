"""Tests for the /channel command (ChannelCommand)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from EvoScientist.paths import SessionDirs
from tests.fakes.common import TEST_WORKSPACE


def _ctx(workspace=TEST_WORKSPACE):
    from EvoScientist.commands.base import ChannelRuntime, CommandContext

    ui = MagicMock()
    ui.supports_interactive = True
    runtime = ChannelRuntime()
    ctx = CommandContext(
        agent=object(),
        thread_id="tid-42",
        ui=ui,
        channel_runtime=runtime,
        dirs=SessionDirs(workspace),
    )
    return ctx, ui


class TestNeedsAgent:
    """status + stop must not require the agent (recovery from broken load)."""

    @pytest.mark.parametrize("subcmd", ["status", "stop"])
    def test_status_and_stop_do_not_need_agent(self, subcmd):
        from EvoScientist.commands.implementation.channel import ChannelCommand

        assert ChannelCommand().needs_agent([subcmd]) is False

    def test_start_subcommand_needs_agent(self):
        from EvoScientist.commands.implementation.channel import ChannelCommand

        assert ChannelCommand().needs_agent(["telegram"]) is True

    def test_no_args_needs_agent(self):
        from EvoScientist.commands.implementation.channel import ChannelCommand

        # no subcmd → falls through to start flow, needs agent
        assert ChannelCommand().needs_agent([]) is True


class TestStartPath:
    """Start flow must propagate agent/thread_id globals."""

    async def test_start_propagates_send_thinking(self, workspace):
        """send_thinking flag must reach _start_channels_bus_mode."""
        from EvoScientist.commands.implementation.channel import ChannelCommand

        ctx, _ui = _ctx(workspace)
        config = SimpleNamespace(
            channel_enabled="telegram",
            channel_send_thinking=False,
        )
        captured = {}

        def _fake_start(cfg, agent, thread_id, *, media_dir, send_thinking=None):
            captured["agent"] = agent
            captured["thread_id"] = thread_id
            captured["media_dir"] = media_dir
            captured["send_thinking"] = send_thinking

        with (
            patch(
                "EvoScientist.cli.channel._channels_is_running",
                return_value=False,
            ),
            patch(
                "EvoScientist.cli.channel._start_channels_bus_mode",
                _fake_start,
            ),
            patch(
                "EvoScientist.config.load_config",
                return_value=config,
            ),
        ):
            await ChannelCommand().execute(ctx, ["telegram"])
        assert captured["agent"] is ctx.agent
        assert captured["thread_id"] == "tid-42"
        assert captured["media_dir"] == workspace.media_dir
        assert captured["send_thinking"] is False
        assert ctx.channel_runtime.agent is ctx.agent
        assert ctx.channel_runtime.thread_id == "tid-42"


class TestAddToRunningPath:
    async def test_add_to_running_propagates_send_thinking(self):
        """Adding to a running bus must honor config.channel_send_thinking."""
        from EvoScientist.commands.implementation.channel import ChannelCommand

        ctx, _ui = _ctx()
        config = SimpleNamespace(
            channel_enabled="telegram",
            channel_send_thinking=True,
        )
        captured = {}

        def _fake_add(channel_type, cfg, *, send_thinking=None):
            captured["channel_type"] = channel_type
            captured["send_thinking"] = send_thinking

        with (
            patch(
                "EvoScientist.cli.channel._channels_is_running",
                return_value=True,
            ),
            patch(
                "EvoScientist.cli.channel._add_channel_to_running_bus",
                _fake_add,
            ),
            patch(
                "EvoScientist.config.load_config",
                return_value=config,
            ),
        ):
            await ChannelCommand().execute(ctx, ["discord"])
        assert captured["channel_type"] == "discord"
        assert captured["send_thinking"] is True
        assert ctx.channel_runtime.agent is ctx.agent
        assert ctx.channel_runtime.thread_id == "tid-42"


class TestStatusPath:
    async def test_status_without_running_channels(self):
        from EvoScientist.commands.implementation.channel import ChannelCommand

        ctx, ui = _ctx()
        config = SimpleNamespace(channel_enabled="", channel_send_thinking=False)
        with (
            patch(
                "EvoScientist.cli.channel._channels_is_running",
                return_value=False,
            ),
            patch(
                "EvoScientist.cli.channel._channels_running_list",
                return_value=[],
            ),
            patch(
                "EvoScientist.config.load_config",
                return_value=config,
            ),
        ):
            await ChannelCommand().execute(ctx, ["status"])
        msgs = [c.args[0] for c in ui.append_system.call_args_list]
        assert any("No messaging channels" in m for m in msgs)
