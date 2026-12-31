"""The consent for runs that never pause for a person to run commands
without a sandbox: ``allow_unattended_without_sandbox``."""

from __future__ import annotations

import io
import logging
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from EvoScientist.cli.commands import config_app
from EvoScientist.config.store import read_config_mapping

KEY = "allow_unattended_without_sandbox"


@pytest.fixture
def config_file():
    from EvoScientist.config.settings import get_config_path

    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    yield path
    path.unlink(missing_ok=True)


def _config(*args: str) -> tuple[int, str]:
    """Run ``EvoSci config <args>``; its exit code and what it printed."""
    # The module's rich console is bound at import; render what it was given.
    with patch("EvoScientist.cli.commands.console.print") as printed:
        result = CliRunner().invoke(config_app, list(args))
    out = io.StringIO()
    render = Console(file=out, width=300)
    for call in printed.call_args_list:
        render.print(*call.args)
    return result.exit_code, out.getvalue()


@pytest.mark.parametrize(
    ("given", "stored"),
    [("true", True), ("FALSE", False), ("maybe", None), ("1", None), ("no", None)],
)
def test_config_set_takes_only_true_or_false(config_file, given, stored):
    code, text = _config("set", KEY, given)

    if stored is None:
        assert code == 1
        assert "expected true or false" in text
        assert KEY not in read_config_mapping()
    else:
        assert code == 0, text
        assert read_config_mapping()[KEY] is stored


@pytest.mark.parametrize("command", ["get", "list"])
@pytest.mark.parametrize(
    ("line", "shown", "warned"),
    [
        ("", "not answered", False),
        (f"{KEY}: null\n", "not answered", False),
        (f"{KEY}: true\n", "true", False),
        (f"{KEY}: false\n", "false", False),
        # Typed by hand: only a real boolean is an answer.
        (f'{KEY}: "false"\n', "not answered", True),
        (f"{KEY}: 1\n", "not answered", True),
    ],
)
def test_config_shows_the_answer(config_file, caplog, command, line, shown, warned):
    config_file.write_text(line, encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="EvoScientist.config.settings"):
        code, text = _config(*(["get", KEY] if command == "get" else ["list"]))

    assert code == 0, text
    row = next(r for r in text.splitlines() if KEY in r)
    assert row.split(KEY, 1)[1].strip(" :│|") == shown
    assert (f"config set {KEY} true" in caplog.text) is warned
