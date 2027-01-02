"""Tests for the Rich CLI CommandUI adapter."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage
from rich.console import Console
from rich.table import Table

from tests.fakes.common import (
    FakeGraphGateway,
    FakeThreadStore,
    plain,
    status_snapshot,
)


def _make_ui(**kwargs):
    """Build a RichCLICommandUI backed by a MagicMock console."""
    from EvoScientist.cli.rich_command_ui import RichCLICommandUI

    console = MagicMock(spec=Console)
    ui = RichCLICommandUI(console, **kwargs)
    return ui, console


def _model_names(table: Table) -> list[str]:
    """The Name column of the model table, as rendered."""
    return [str(cell) for cell in table.columns[0].cells]


class TestBasicIO:
    """Core CommandUI methods used by /model path."""

    def test_supports_interactive_true(self):
        ui, _ = _make_ui()
        assert ui.supports_interactive is True

    def test_append_system_forwards_style(self):
        ui, console = _make_ui()
        ui.append_system("hello", style="green")
        assert console.print.call_args.kwargs["style"] == "green"
        ui.append_system("info")
        assert console.print.call_args.kwargs["style"] == "dim"

    async def test_text_is_shown_as_it_is(self, capsys):
        from EvoScientist.cli.rich_command_ui import RichCLICommandUI
        from EvoScientist.stream.console import console

        ui = RichCLICommandUI(console)
        ui.append_system("filter a:x:b :key: [a-z]")
        await ui.wait_for_model_pick([("qwen[fast]", "qwen", "custom")], None, None)
        shown = plain(capsys.readouterr().out)
        assert "filter a:x:b :key: [a-z]" in shown
        assert "qwen[fast]" in shown
        assert "/model <name> [provider] [--save]" in shown

    def test_mount_renderable_preserves_type(self):
        ui, console = _make_ui()
        table = Table(title="demo")
        ui.mount_renderable(table)
        console.print.assert_called_once_with(table)


class TestWaitForModelPick:
    """CLI model picker fallback: print table + return None."""

    async def test_prints_table_with_current_model_marker(self):
        ui, console = _make_ui()
        entries = [
            ("claude-sonnet-4-6", "anthropic/claude-sonnet", "anthropic"),
            ("gpt-4o", "openai/gpt-4o", "openai"),
            ("claude-sonnet-4-6", "openrouter/claude-sonnet", "openrouter"),
        ]
        result = await ui.wait_for_model_pick(
            entries,
            current_model="claude-sonnet-4-6",
            current_provider="anthropic",
        )
        assert result is None
        # First call renders the Table (Rich renderable), second prints usage.
        assert console.print.call_count == 2
        first_arg = console.print.call_args_list[0].args[0]
        assert isinstance(first_arg, Table)
        # Only the row whose name and provider both match is marked.
        assert _model_names(first_arg) == [
            "claude-sonnet-4-6 *",
            "gpt-4o",
            "claude-sonnet-4-6",
        ]

        usage_arg = console.print.call_args_list[1].args[0]
        assert "Usage: /model" in usage_arg
        assert "--save" in usage_arg

    @pytest.mark.parametrize(
        ("entries", "names"),
        [
            (
                [("claude-sonnet-4-6", "anthropic/claude-sonnet", "anthropic")],
                ["claude-sonnet-4-6"],
            ),
            ([], []),
        ],
        ids=["one-entry", "no-entries"],
    )
    async def test_no_current_model_no_marker(self, entries, names):
        ui, console = _make_ui()
        await ui.wait_for_model_pick(
            entries,
            current_model=None,
            current_provider=None,
        )
        # Header table + usage hint are printed even with no entries.
        assert console.print.call_count == 2
        assert _model_names(console.print.call_args_list[0].args[0]) == names


class TestPhaseAMigrated:
    """Phase A migration: quit, clear, thread-pick fallback, and compact status.

    These replaced the original ``NotImplementedError`` stubs once the
    corresponding commands were migrated through the shared CommandManager
    dispatch block in ``interactive.py``.
    """

    def test_request_quit_fires_callback(self):
        called = []
        ui, _ = _make_ui(on_request_quit=lambda: called.append("q"))
        ui.request_quit()
        assert called == ["q"]

    def test_request_quit_without_callback_is_noop(self):
        ui, console = _make_ui()
        ui.request_quit()
        console.clear.assert_not_called()
        console.print.assert_not_called()

    def test_force_quit_fires_callback(self):
        called = []
        ui, _ = _make_ui(on_force_quit=lambda: called.append("fq"))
        ui.force_quit()
        assert called == ["fq"]

    def test_clear_chat_fires_callback(self):
        called = []
        ui, console = _make_ui(on_clear_chat=lambda: called.append("cls"))
        ui.clear_chat()
        assert called == ["cls"]
        # Callback owns clearing — adapter should not also clear
        console.clear.assert_not_called()

    def test_clear_chat_default_falls_back_to_console_clear(self):
        ui, console = _make_ui()
        ui.clear_chat()
        console.clear.assert_called_once()

    def test_update_status_after_compact_fires_callback(self):
        received = []
        ui, _ = _make_ui(on_status_after_compact=received.append)
        ui.update_status_after_compact(1234)
        assert received == [1234]

    def test_update_status_after_compact_without_callback_is_noop(self):
        ui, console = _make_ui()
        # Does not raise; does not print.
        ui.update_status_after_compact(500)
        console.print.assert_not_called()


class TestWaitForThreadPick:
    """Phase B questionary picker — ported from the pre-migration
    ``_cmd_resume`` implementation in ``interactive.py``."""

    def _fake_prompt(self, selected):
        """Build a stub matching ``questionary.select(...)`` return."""
        from unittest.mock import AsyncMock

        prompt = MagicMock()
        # The adapter uses ``ask_async`` (questionary >= 2.0.1) so we
        # must stub the async variant.  Keep ``ask`` around in case
        # other code paths still call it.
        prompt.ask_async = AsyncMock(return_value=selected)
        prompt.ask.return_value = selected
        prompt.application.layout.find_all_windows.return_value = []
        return prompt

    def _threads(self):
        return [
            {
                "thread_id": "abc123",
                "preview": "hello",
                "message_count": 3,
                "model": "claude",
                "updated_at": None,
                "workspace_dir": "/w",
            },
            {
                "thread_id": "def456",
                "preview": "x" * 60,  # triggers truncation path
                "message_count": 0,
                "model": None,
                "updated_at": None,
                "workspace_dir": "/w",
            },
        ]

    async def test_returns_selected_thread_id(self, monkeypatch):
        ui, _ = _make_ui()
        prompt = self._fake_prompt("def456")
        called = {}

        def fake_select(title, choices, style):
            called["title"] = title
            called["choices"] = choices
            return prompt

        monkeypatch.setattr("questionary.select", fake_select)
        result = await ui.wait_for_thread_pick(self._threads(), "abc123", "pick:")
        assert result == "def456"
        assert called["title"] == "pick:"
        # _build_items prepends a workspace header — choices has headers +
        # thread Choice entries.
        assert len(called["choices"]) >= 2

    async def test_current_thread_marker_in_label(self, monkeypatch):
        ui, _ = _make_ui()
        prompt = self._fake_prompt(None)
        captured_choices: list = []

        def fake_select(title, choices, style):
            captured_choices.extend(choices)
            return prompt

        monkeypatch.setattr("questionary.select", fake_select)
        await ui.wait_for_thread_pick(self._threads(), "abc123", "pick:")
        # At least one Choice title contains "abc123 *" (current marker)
        choice_titles = [getattr(c, "title", "") for c in captured_choices]
        assert any("abc123 *" in t for t in choice_titles)


class TestCompactIndicator:
    """start/stop_compacting_indicator duck-typed by CompactCommand."""

    def test_indicator_pair_wraps_console_status(self):
        ui, console = _make_ui()
        # Simulate a context manager returned by console.status()
        status_cm = MagicMock()
        console.status.return_value = status_cm
        ui.start_compacting_indicator()
        console.status.assert_called_once()
        status_cm.__enter__.assert_called_once()
        ui.stop_compacting_indicator()
        status_cm.__exit__.assert_called_once_with(None, None, None)

    def test_stop_without_start_is_noop(self):
        ui, console = _make_ui()
        # Should not raise even if start was never called.
        ui.stop_compacting_indicator()
        console.status.assert_not_called()


class TestPhaseBMigrated:
    """Session lifecycle callbacks (start/resume) filled in Phase B."""

    async def test_start_new_session_fires_callback(self):
        from unittest.mock import AsyncMock

        cb = AsyncMock()
        ui, _ = _make_ui(on_start_new_session=cb)
        await ui.start_new_session()
        cb.assert_awaited_once()

    async def test_start_new_session_without_callback_is_noop(self):
        ui, console = _make_ui()
        await ui.start_new_session()
        console.print.assert_not_called()

    async def test_handle_session_resume_awaits_callback(self):
        from unittest.mock import AsyncMock

        cb = AsyncMock()
        ui, _ = _make_ui(on_handle_session_resume=cb)
        await ui.handle_session_resume("tid-x", "/workspace")
        cb.assert_awaited_once_with("tid-x", "/workspace")
        cb.reset_mock()
        await ui.handle_session_resume("tid-x")
        cb.assert_awaited_once_with("tid-x", None)

    async def test_handle_session_resume_without_callback_is_noop(self):
        ui, _ = _make_ui()
        # Should not raise
        await ui.handle_session_resume("tid-x")


class TestPhaseCMigrated:
    """Skill/MCP browse pickers delegate to questionary helpers via
    ``asyncio.to_thread`` since questionary blocks the event loop."""

    async def test_skill_browse_delegates_to_picker(self, monkeypatch):
        from unittest.mock import MagicMock

        picker = MagicMock(return_value=["skill-a", "skill-b"])
        monkeypatch.setattr(
            "EvoScientist.cli.skills_cmd._pick_skills_interactive",
            picker,
        )
        ui, _ = _make_ui()
        result = await ui.wait_for_skill_browse([{"name": "a"}], {"installed"}, "core")
        assert result == ["skill-a", "skill-b"]
        picker.assert_called_once_with([{"name": "a"}], {"installed"}, "core")

    async def test_mcp_browse_delegates_to_picker(self, monkeypatch):
        from unittest.mock import MagicMock

        sentinel_entries = [MagicMock(name="entry1"), MagicMock(name="entry2")]
        picker = MagicMock(return_value=sentinel_entries)
        monkeypatch.setattr(
            "EvoScientist.cli.mcp_install_cmd._browse_and_select",
            picker,
        )
        ui, _ = _make_ui()
        result = await ui.wait_for_mcp_browse([MagicMock()], {"configured"}, "")
        assert result is sentinel_entries
        picker.assert_called_once()


@pytest.mark.parametrize(
    ("launcher", "line", "count"),
    [
        # The tests' own sandbox: off, no launcher.
        (None, "Sandbox: off.", 1),
        ("landlock", "Sandbox: commands run under Landlock. Not protected: x/.", 1),
        ("bubblewrap", "Sandbox: commands run under bubblewrap.", 0),
    ],
)
def test_the_sandbox_is_a_badge_and_once_a_line_when_it_says_more(
    monkeypatch, tmp_path, capsys, launcher, line, count
):
    """The toolbar shows the sandbox once the agent is loaded, and a line that
    says more than the badge (off, or a caveat) is printed once, not again
    after ``/new`` loads the agent again."""
    from EvoScientist.cli import interactive
    from EvoScientist.cli._agent_loader import BackgroundAgentLoader
    from EvoScientist.config import EvoScientistConfig
    from EvoScientist.gateway import RuntimeGateways
    from EvoScientist.paths import SessionDirs, Workspace
    from EvoScientist.sandbox.message import View

    if launcher is not None:
        monkeypatch.setattr(
            "EvoScientist.cli.sandbox_notice.session_view",
            lambda *_a, **_k: View(launcher, None, line),
        )
    monkeypatch.chdir(tmp_path)
    store = FakeThreadStore(resolved_thread_id="tid", messages=[])
    lines = ["/new"]
    badges: list = []
    loaded: list = []  # each finished load, after its callback ran

    class CountedLoader(BackgroundAgentLoader):
        def __init__(self, *args, on_success, **kwargs):
            def counted(agent):
                on_success(agent)
                loaded.append(agent)

            super().__init__(*args, on_success=counted, **kwargs)

    async def typed(*_a, bottom_toolbar, **_kw):
        # Until this prompt's load (the first one, then the one /new starts)
        # has decided the sandbox: the badge reads the same both times.
        wanted = 2 - len(lines)
        for _ in range(500):
            if len(loaded) >= wanted:
                break
            await asyncio.sleep(0.01)
        fragments = bottom_toolbar()
        badges.append([f for f in fragments if f[1].startswith("sandbox:")])
        if lines:
            return lines.pop(0)
        raise EOFError

    def gateways(*_a, **_kw):
        gateway = FakeGraphGateway(thread_store=store)
        return RuntimeGateways(graph_gateway=gateway, thread_store=store)

    for name, fake in {
        "PromptSession": lambda **_kw: SimpleNamespace(prompt_async=typed),
        "patch_stdout": lambda **_kw: nullcontext(),
        "get_checkpointer": nullcontext,
        "_load_agent": lambda **_kw: object(),
        "create_runtime_gateways_for_config": gateways,
        "build_session_status_snapshot": AsyncMock(return_value=status_snapshot()),
        "BackgroundAgentLoader": CountedLoader,
    }.items():
        monkeypatch.setattr(interactive, name, fake)
    interactive.cmd_interactive(
        dirs=SessionDirs(Workspace(tmp_path)), config=EvoScientistConfig()
    )

    shown = plain(capsys.readouterr().out)
    assert len(loaded) == 2
    assert [b[1] for b in badges[-1]] == [f"sandbox: {launcher or 'off'}"]
    assert shown.count(line) == count
    assert ("From v0.5.0" in shown) is (launcher is None)


def test_a_session_shows_square_brackets(monkeypatch, tmp_path, capsys):
    from EvoScientist.cli import channel, interactive
    from EvoScientist.config import EvoScientistConfig
    from EvoScientist.gateway import RuntimeGateways
    from EvoScientist.paths import SessionDirs, Workspace

    root = tmp_path / "proj [old]"
    root.mkdir()
    monkeypatch.chdir(root)
    thinking = {"type": "thinking", "thinking": "dir [/s] in [a-z]*"}
    store = FakeThreadStore(
        resolved_thread_id="tid", messages=[AIMessage(content=[thinking])]
    )
    lines = ["/new", "/resume tid"]

    async def typed(*_a, **_kw):
        if lines:
            return lines.pop(0)
        chat = channel.ChannelMessage("m", "/mcp add", "u1", "telegram", chat_id="c1")
        await asyncio.wait([channel._enqueue_channel_message(chat)], timeout=10)
        channel._pop_channel_response("m")
        channel.forget_channel_origin("tid")
        raise EOFError

    def load_agent(*, on_mcp_progress, **_kw):
        # YAML reads an unquoted 12306 as a number.
        for name in ("srv[a]", 12306):
            on_mcp_progress("success", name, "2")
            on_mcp_progress("error", name, "no answer")
        return object()

    def gateways(*_a, events, **_kw):
        events.emit_fallback_notice("Primary model failed: [type=missing]")
        gateway = FakeGraphGateway(thread_store=store)
        return RuntimeGateways(graph_gateway=gateway, thread_store=store)

    for name, fake in {
        "PromptSession": lambda **_kw: SimpleNamespace(prompt_async=typed),
        "patch_stdout": lambda **_kw: nullcontext(),
        "get_checkpointer": nullcontext,
        "_load_agent": load_agent,
        "create_runtime_gateways_for_config": gateways,
        "build_session_status_snapshot": AsyncMock(return_value=status_snapshot()),
    }.items():
        monkeypatch.setattr(interactive, name, fake)
    interactive.cmd_interactive(
        dirs=SessionDirs(Workspace(root)), config=EvoScientistConfig()
    )
    shown = plain(capsys.readouterr().out)
    assert shown.count("Workspace: proj [old]") == 2
    assert "dir [/s] in [a-z]*" in shown
    for name in ("srv[a]", "12306"):
        assert f"MCP {name} (2 tools)" in shown
        assert f"MCP {name} failed: no answer" in shown
    assert "Primary model failed: [type=missing]" in shown
    assert "Usage: /mcp add <name> <command-or-url> [args...]" in shown
