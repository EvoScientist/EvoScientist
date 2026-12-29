"""Tests for the /mcp command (MCPCommand subcommand dispatch)."""

import io
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console

from EvoScientist.paths import SessionDirs
from tests.fakes.common import TEST_WORKSPACE, plain, printed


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

    @pytest.mark.parametrize("view", ["list", "config"])
    async def test_views_show_square_brackets(self, view):
        """A tool filter may hold a pattern such as "read_[a-z]*"."""
        from typer.testing import CliRunner

        from EvoScientist.cli import app
        from EvoScientist.commands.implementation.mcp import MCPCommand

        ctx, ui = _ctx()
        cfg = {
            "srv[a]": {"transport": "stdio", "tools": ["read_[a-z]*"]},
            "srv2": {"transport": "stdio"},
        }
        path = Path("cfg [a]/mcp.yaml")
        with (
            patch("EvoScientist.mcp.load_mcp_config", return_value=cfg),
            patch("EvoScientist.mcp.client.USER_MCP_CONFIG", path),
        ):
            await MCPCommand().execute(ctx, [view])
            output = CliRunner().invoke(app, ["mcp", view]).output
        assert f"Config file: {path}" in plain(output)
        tables = [printed(c.args[0]) for c in ui.mount_renderable.call_args_list]
        for shown in ("".join(tables), plain(output)):
            assert shown.count("srv[a]") == 1
            assert "read_[a-z]*" in shown
            assert "(all)" in shown
            assert "[dim]" not in shown

    @pytest.mark.parametrize("view", ["list", "config"])
    def test_empty_cli_views_show_how_to_add_a_server(self, view):
        from typer.testing import CliRunner

        from EvoScientist.cli import app

        output = CliRunner().invoke(app, ["mcp", view]).output
        assert "mcp add <name> <command-or-url> [args...]" in plain(output)

    @pytest.mark.parametrize(
        ("command", "shown"),
        [
            ("add new[/s] echo", "Added MCP server: new[/s] (stdio)"),
            ("add new[/s] echo -T [/x]", "Unknown transport '[/x]'"),
            (
                "edit srv[/s] --tools read_[a-z]*",
                "Updated MCP server: srv[/s] tools: ['read_[a-z]*']",
            ),
            ("edit srv[/s] --transport [/x]", "Unknown transport '[/x]'"),
            ("edit gone[/s] -t none", "MCP server 'gone[/s]' not found"),
            ("remove srv[/s]", "Removed MCP server: srv[/s]"),
            ("remove gone[/s]", "Server not found: gone[/s]"),
            ("config gone[/s]", "Server not found: gone[/s]"),
            ("config", "Skipped bad[/s]: it has no settings Skipped 12306:"),
            ("list", "Skipped bad[/s]: it has no settings Skipped 12306:"),
        ],
    )
    def test_cli_messages_show_square_brackets(
        self, monkeypatch, tmp_path, command, shown
    ):
        from typer.testing import CliRunner

        from EvoScientist.cli import app

        cfg = tmp_path / "mcp.yaml"
        # YAML reads an unquoted 12306 as a number.
        cfg.write_text("srv[/s]: {transport: stdio, command: echo}\nbad[/s]:\n12306:\n")
        monkeypatch.setattr("EvoScientist.mcp.client.USER_MCP_CONFIG", cfg)
        output = CliRunner().invoke(app, ["mcp", *command.split()]).output
        assert shown in plain(output)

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

    async def test_add_writes_off_the_event_loop(self):
        from EvoScientist.commands.implementation.mcp import MCPCommand

        threads = []

        def add_mcp_server(**kwargs):
            threads.append(threading.current_thread())
            return {"transport": kwargs["transport"]}

        ctx, _ui = _ctx()
        with patch("EvoScientist.mcp.add_mcp_server", add_mcp_server):
            await MCPCommand().execute(ctx, ["add", "fs", "npx"])
        assert len(threads) == 1
        assert threads[0] is not threading.current_thread()

    async def test_edit_writes_off_the_event_loop(self):
        from EvoScientist.commands.implementation.mcp import MCPCommand

        threads = []

        def edit_mcp_server(_name, **_fields):
            threads.append(threading.current_thread())

        ctx, _ui = _ctx()
        with patch("EvoScientist.mcp.edit_mcp_server", edit_mcp_server):
            await MCPCommand().execute(ctx, ["edit", "fs", "--command", "npx"])
        assert len(threads) == 1
        assert threads[0] is not threading.current_thread()

    @pytest.mark.parametrize(
        "args", [["install", "fs"], ["install"]], ids=["by-name", "browse"]
    )
    async def test_install_writes_off_the_event_loop(self, args):
        from unittest.mock import AsyncMock

        from EvoScientist.commands.implementation.mcp import MCPCommand

        entry = MagicMock()
        entry.name = "fs"
        threads = []
        ui_threads = set()

        def install_mcp_server(entry, *, print_fn):
            threads.append(threading.current_thread())
            print_fn(f"  Requires {entry.name}_KEY", "yellow")
            return True

        ctx, ui = _ctx()
        ui.flush = AsyncMock()
        ui.wait_for_mcp_browse = AsyncMock(return_value=[entry])
        ui.append_system.side_effect = lambda *_a, **_k: ui_threads.add(
            threading.current_thread()
        )
        with (
            patch(
                "EvoScientist.mcp.registry.fetch_marketplace_index",
                return_value=[entry],
            ),
            patch("EvoScientist.mcp.registry.get_installed_names", return_value=set()),
            patch("EvoScientist.mcp.registry.install_mcp_server", install_mcp_server),
        ):
            await MCPCommand().execute(ctx, args)
        assert len(threads) == 1
        assert threads[0] is not threading.current_thread()
        assert ui_threads == {threading.current_thread()}
        texts = [c.args[0] for c in ui.append_system.call_args_list]
        assert texts[1] == "  Requires fs_KEY"


class TestSkippedEntry:
    """An mcp.yaml entry the loader skips stays visible, with the reason."""

    GOOD = "good:\n  transport: stdio\n  command: echo\n"
    SKIPPED = "newsrv:\n  transport: stdio\n  command:\n"

    @pytest.fixture(params=[True, False], ids=["with-good", "only-skipped"])
    def mcp_yaml(self, request, monkeypatch, tmp_path):
        cfg = tmp_path / "mcp.yaml"
        cfg.write_text((self.GOOD if request.param else "") + self.SKIPPED)
        monkeypatch.setattr("EvoScientist.mcp.client.USER_MCP_CONFIG", cfg)
        return cfg

    @pytest.mark.parametrize(
        "args", [["list"], ["config"], ["config", "newsrv"]], ids="-".join
    )
    async def test_slash_views_name_it(self, mcp_yaml, args):
        from EvoScientist.commands.implementation.mcp import MCPCommand

        ctx, ui = _ctx()
        await MCPCommand().execute(ctx, args)
        msgs = [c.args[0] for c in ui.append_system.call_args_list]
        assert "Skipped newsrv: command has no value" in msgs
        assert not any("not found" in m or "No MCP" in m for m in msgs)
        shows_good = "good" in mcp_yaml.read_text() and "newsrv" not in args
        assert ui.mount_renderable.called is shows_good

    @pytest.mark.parametrize("view", ["list", "config"])
    def test_cli_views_name_it(self, mcp_yaml, monkeypatch, view):
        from EvoScientist.cli import mcp_ui

        out = io.StringIO()
        console = Console(file=out, width=200, color_system=None)
        monkeypatch.setattr(mcp_ui, "console", console)
        if view == "list":
            mcp_ui._mcp_list_servers()
        else:
            assert mcp_ui._show_mcp_config("newsrv") == "ok"
        assert "Skipped newsrv: command has no value" in out.getvalue()
        assert "not found" not in out.getvalue()
        assert "No MCP" not in out.getvalue()
        shows_good = "good" in mcp_yaml.read_text() and view == "list"
        assert ("MCP Servers" in out.getvalue()) is shows_good

    def test_completion_offers_it(self, monkeypatch, tmp_path):
        from EvoScientist.commands.implementation.mcp import MCPCommand

        cfg = tmp_path / "mcp.yaml"
        cfg.write_text(self.GOOD + self.SKIPPED + "12306:\n")
        monkeypatch.setattr("EvoScientist.mcp.client.USER_MCP_CONFIG", cfg)
        names = [n for n, _ in MCPCommand().get_completions(["edit", ""])]
        assert names == ["good", "newsrv"]
