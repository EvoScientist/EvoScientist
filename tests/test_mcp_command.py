"""Tests for the /mcp command (MCPCommand subcommand dispatch)."""

from unittest.mock import MagicMock, patch

from EvoScientist.paths import SessionDirs
from tests.fakes.common import TEST_WORKSPACE


def _ctx():
    from EvoScientist.commands.base import CommandContext

    ui = MagicMock()
    ui.supports_interactive = True
    return CommandContext(
        dirs=SessionDirs(TEST_WORKSPACE), agent=None, thread_id="tid", ui=ui
    ), ui


class TestMCPCommandDispatch:
    async def test_no_args_lists(self):
        from EvoScientist.commands.implementation.mcp import MCPCommand

        ctx, ui = _ctx()
        with patch("EvoScientist.mcp.load_mcp_config", return_value={}):
            await MCPCommand().execute(ctx, [])
        msgs = [c.args[0] for c in ui.append_system.call_args_list]
        assert any("No MCP servers configured" in m for m in msgs)

    async def test_list_subcommand(self):
        from EvoScientist.commands.implementation.mcp import MCPCommand

        ctx, ui = _ctx()
        cfg = {
            "srv1": {"transport": "stdio", "tools": ["foo"], "expose_to": ["main"]},
        }
        with patch("EvoScientist.mcp.load_mcp_config", return_value=cfg):
            await MCPCommand().execute(ctx, ["list"])
        ui.mount_renderable.assert_called_once()

    async def test_add_subcommand_dispatches(self):
        from EvoScientist.commands.implementation.mcp import MCPCommand

        ctx, _ui = _ctx()
        with (
            patch(
                "EvoScientist.mcp.parse_mcp_add_args",
                return_value={"name": "srv1"},
            ),
            patch(
                "EvoScientist.mcp.add_mcp_server",
                return_value={"transport": "stdio"},
            ) as add_mock,
        ):
            await MCPCommand().execute(ctx, ["add", "srv1", "python"])
        add_mock.assert_called_once()

    async def test_edit_subcommand_dispatches(self):
        from EvoScientist.commands.implementation.mcp import MCPCommand

        ctx, _ui = _ctx()
        with (
            patch(
                "EvoScientist.mcp.parse_mcp_edit_args",
                return_value=("srv1", {"tools": ["bar"]}),
            ),
            patch(
                "EvoScientist.mcp.edit_mcp_server",
            ) as edit_mock,
        ):
            await MCPCommand().execute(ctx, ["edit", "srv1", "--tools", "bar"])
        edit_mock.assert_called_once_with("srv1", tools=["bar"])

    async def test_remove_subcommand_success(self):
        from EvoScientist.commands.implementation.mcp import MCPCommand

        ctx, ui = _ctx()
        with patch("EvoScientist.mcp.remove_mcp_server", return_value=True):
            await MCPCommand().execute(ctx, ["remove", "srv1"])
        msgs = [c.args[0] for c in ui.append_system.call_args_list]
        assert any("Removed MCP server: srv1" in m for m in msgs)

    async def test_remove_subcommand_not_found(self):
        from EvoScientist.commands.implementation.mcp import MCPCommand

        ctx, ui = _ctx()
        with patch("EvoScientist.mcp.remove_mcp_server", return_value=False):
            await MCPCommand().execute(ctx, ["remove", "missing"])
        msgs = [c.args[0] for c in ui.append_system.call_args_list]
        assert any("Server not found" in m for m in msgs)

    async def test_install_without_git_prints_the_git_message(self, no_git):
        """/mcp install runs the real install command."""
        from unittest.mock import AsyncMock

        from EvoScientist.commands.implementation.mcp import MCPCommand
        from EvoScientist.mcp.registry import _MARKETPLACE_CACHE

        _MARKETPLACE_CACHE.clear()
        ctx, ui = _ctx()
        ui.flush = AsyncMock()
        await MCPCommand().execute(ctx, ["install"])
        msgs = [c.args[0] for c in ui.append_system.call_args_list]
        assert any(
            m.startswith("Failed to fetch server index: git was not found on PATH.")
            for m in msgs
        )

    async def test_install_with_name_configures_that_server(
        self, tmp_path, monkeypatch
    ):
        from unittest.mock import AsyncMock

        import yaml

        from EvoScientist.commands.implementation.mcp import MCPCommand
        from EvoScientist.mcp.registry import MCPServerEntry

        cfg_file = tmp_path / "mcp.yaml"
        monkeypatch.setattr("EvoScientist.mcp.client.USER_CONFIG_DIR", tmp_path)
        monkeypatch.setattr("EvoScientist.mcp.client.USER_MCP_CONFIG", cfg_file)
        index = [
            MCPServerEntry(name=name, transport="http", url=f"https://{name}.test")
            for name in ("foo", "bar")
        ]
        monkeypatch.setattr(
            "EvoScientist.mcp.registry.fetch_marketplace_index", lambda: index
        )
        ctx, ui = _ctx()
        ui.flush = AsyncMock()
        ui.wait_for_mcp_browse = AsyncMock(return_value=None)
        await MCPCommand().execute(ctx, ["install", "foo"])
        saved = yaml.safe_load(cfg_file.read_text())
        assert saved == {"foo": {"transport": "http", "url": "https://foo.test"}}

    async def test_unknown_subcommand_prints_help(self):
        from EvoScientist.commands.implementation.mcp import MCPCommand

        ctx, ui = _ctx()
        await MCPCommand().execute(ctx, ["bogus"])
        msgs = [c.args[0] for c in ui.append_system.call_args_list]
        assert any("MCP commands:" in m for m in msgs)
