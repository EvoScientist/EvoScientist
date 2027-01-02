"""The dispatcher's argument split must not eat Windows path separators.

``/mcp add`` and ``/schedule add`` take free text: a command line, an
environment value, a prompt, a rubric. POSIX shell splitting treats ``\\``
as an escape character, so a Windows path arrives without its separators and
is saved that way, and the same happens to regex and LaTeX escapes in a
prompt. Both surfaces read their arguments through the shared dispatcher,
so the split is covered there.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from EvoScientist.commands.base import CommandContext
from EvoScientist.commands.manager import manager
from EvoScientist.paths import SessionDirs, Workspace


def _ctx(tmp_path):
    ui = MagicMock()
    ui.flush = AsyncMock()  # the manager awaits it after every command
    return CommandContext(
        agent=None, thread_id="tid", ui=ui, dirs=SessionDirs(Workspace(tmp_path))
    )


@pytest.fixture
def windows(monkeypatch):
    """Run the split as it would run on native Windows."""
    monkeypatch.setattr("sys.platform", "win32")


@pytest.fixture
def posix(monkeypatch):
    monkeypatch.setattr("sys.platform", "linux")


class TestMCPAddKeepsBackslashes:
    async def test_windows_command_and_env_survive_the_dispatch(
        self, tmp_path, windows
    ):
        ctx = _ctx(tmp_path)
        with patch(
            "EvoScientist.mcp.add_mcp_server",
            return_value={"transport": "stdio"},
        ) as add:
            await manager.execute(
                r"/mcp add demo D:\tools\server.exe D:\samples\demo"
                r" --env DATA=D:\samples\demo",
                ctx,
            )
        assert add.call_args.kwargs["command"] == r"D:\tools\server.exe"
        assert add.call_args.kwargs["args"] == [r"D:\samples\demo"]
        assert add.call_args.kwargs["env"] == {"DATA": r"D:\samples\demo"}

    async def test_windows_edit_keeps_the_new_command(self, tmp_path, windows):
        ctx = _ctx(tmp_path)
        with patch("EvoScientist.mcp.edit_mcp_server", return_value=True) as edit:
            await manager.execute(r"/mcp edit demo --command D:\tools\updated.exe", ctx)
        assert edit.call_args.kwargs["command"] == r"D:\tools\updated.exe"

    @pytest.mark.parametrize(
        ("spelling", "expected"),
        [
            (r'"C:\Program Files\server.exe"', r"C:\Program Files\server.exe"),
            (r"\\server\share\server.exe", r"\\server\share\server.exe"),
        ],
    )
    async def test_quoted_and_unc_paths_keep_every_separator(
        self, tmp_path, windows, spelling, expected
    ):
        ctx = _ctx(tmp_path)
        with patch(
            "EvoScientist.mcp.add_mcp_server",
            return_value={"transport": "stdio"},
        ) as add:
            await manager.execute(f"/mcp add demo {spelling}", ctx)
        assert add.call_args.kwargs["command"] == expected

    async def test_escaped_quotes_stay_inside_a_json_argument(self, tmp_path, windows):
        """A JSON value needs ``\\"`` to survive as a quote, not end the token."""
        ctx = _ctx(tmp_path)
        with patch(
            "EvoScientist.mcp.add_mcp_server",
            return_value={"transport": "stdio"},
        ) as add:
            await manager.execute(
                r'/mcp add demo server "{\"key\": \"two words\"}"', ctx
            )
        assert add.call_args.kwargs["args"] == ['{"key": "two words"}']

    async def test_quoted_path_ending_in_a_separator(self, tmp_path, windows):
        ctx = _ctx(tmp_path)
        with patch(
            "EvoScientist.mcp.add_mcp_server",
            return_value={"transport": "stdio"},
        ) as add:
            await manager.execute(r'/mcp add demo "C:\My Skills\demo\"', ctx)
        assert add.call_args.kwargs["command"] == "C:\\My Skills\\demo\\"

    @pytest.mark.parametrize("quote", ['"', "'"])
    async def test_a_later_option_does_not_change_how_a_path_closes(
        self, tmp_path, windows, quote
    ):
        """Only the character right after the pair decides, not a later quote."""
        ctx = _ctx(tmp_path)
        with patch(
            "EvoScientist.mcp.add_mcp_server",
            return_value={"transport": "stdio"},
        ) as add:
            await manager.execute(
                f"/mcp add demo server {quote}C:\\My Data\\{quote}"
                f" --env {quote}MODE=test{quote}",
                ctx,
            )
        assert add.call_args.kwargs["args"] == ["C:\\My Data\\"]
        assert add.call_args.kwargs["env"] == {"MODE": "test"}


class TestScheduleKeepsBackslashes:
    async def test_prompt_and_rubric_reach_the_scheduler_as_typed(
        self, tmp_path, windows
    ):
        ctx = _ctx(tmp_path)
        ctx.config = MagicMock(enable_scheduler=True)
        created: dict = {}

        def _create(**kwargs):
            created.update(kwargs)
            return {"cron_id": "cron-1"}

        with (
            patch("EvoScientist.cron.schedule.is_available", return_value=True),
            patch("EvoScientist.cron.schedule.create_schedule", side_effect=_create),
        ):
            await manager.execute(
                r"/schedule add 0 9 * * * Read D:\samples\demo"
                r" --rubric Check \alpha+\beta",
                ctx,
            )
        assert created["prompt"] == r"Read D:\samples\demo"
        assert created["rubric"] == r"Check \alpha+\beta"


class TestPOSIXInputIsUnchanged:
    async def test_backslash_still_escapes_outside_windows(self, tmp_path, posix):
        """A POSIX shell user's escaped space must keep working."""
        ctx = _ctx(tmp_path)
        with patch(
            "EvoScientist.mcp.add_mcp_server",
            return_value={"transport": "stdio"},
        ) as add:
            await manager.execute(r"/mcp add demo ./my\ tools/server", ctx)
        assert add.call_args.kwargs["command"] == "./my tools/server"
