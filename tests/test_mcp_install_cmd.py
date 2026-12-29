"""Tests for EvoScientist.cli.mcp_install_cmd (the shell command ``EvoSci mcp install``)."""

import io
from unittest.mock import patch

import pytest
from rich.console import Console

from tests.fakes.common import plain


class TestEvoSciMcpInstall:
    def test_missing_git_prints_the_git_message(self, no_git):
        from EvoScientist.cli.mcp_install_cmd import _cmd_install_mcp
        from EvoScientist.mcp.registry import _MARKETPLACE_CACHE

        _MARKETPLACE_CACHE.clear()
        out = io.StringIO()
        with patch(
            "EvoScientist.cli.mcp_install_cmd.console",
            Console(file=out, width=500, color_system=None),
        ):
            _cmd_install_mcp("")

        assert "Failed to fetch server index: git was not found on PATH." in (
            out.getvalue()
        )

    @pytest.mark.parametrize(
        ("args", "shown"),
        [
            ("offline", "Failed to fetch server index: no route [/s]"),
            ("[/s]", "No server or tag found matching: [/s]"),
            pytest.param("srv", "Installing tool[cli]...", id="by name"),
            pytest.param("", "Installing tool[cli]...", id="from the list"),
        ],
    )
    def test_messages_show_square_brackets(self, monkeypatch, capsys, args, shown):
        from EvoScientist.cli import mcp_install_cmd
        from EvoScientist.mcp import registry

        entry = registry.MCPServerEntry(name="srv", pip_package="tool[cli]")

        def index():
            if args == "offline":
                raise RuntimeError("no route [/s]")
            return [entry]

        monkeypatch.setattr(mcp_install_cmd, "fetch_marketplace_index", index)
        monkeypatch.setattr(
            mcp_install_cmd, "_browse_and_select", lambda *_a, **_kw: [entry]
        )
        monkeypatch.setattr(registry, "install_library", lambda _package: False)

        mcp_install_cmd._cmd_install_mcp(args)

        assert shown in plain(capsys.readouterr().out)
