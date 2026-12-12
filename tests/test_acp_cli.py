"""Exercise the registered ACP CLI command without opening a server or stdio transport."""

from unittest.mock import AsyncMock

from typer.testing import CliRunner

from EvoScientist.cli.commands import app
from EvoScientist.config.settings import EvoScientistConfig
from EvoScientist.stream.console import console


def test_acp_command_serves_effective_config_with_diagnostics_on_stderr(monkeypatch):
    config = EvoScientistConfig()
    monkeypatch.setattr("EvoScientist.config.get_effective_config", lambda: config)
    monkeypatch.setattr("EvoScientist.config.apply_config_to_env", lambda _: None)
    monkeypatch.setattr(console, "stderr", False)
    monkeypatch.setattr(console, "_file", None)
    monkeypatch.setattr(
        "EvoScientist.EvoScientist._ensure_config",
        lambda _: console.print("startup diagnostic"),
    )
    serve = AsyncMock()
    monkeypatch.setattr("EvoScientist.cli.acp_cmd._serve", serve)

    result = CliRunner().invoke(app, ["acp"], catch_exceptions=False)

    assert result.exit_code == 0
    assert result.stdout == ""
    assert "startup diagnostic" in result.stderr
    serve.assert_awaited_once_with(config)
