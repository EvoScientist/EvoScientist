"""Copying selected text in the TUI, through the real app."""

import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("textual")

from textual.widgets import Static

from tests.fakes.tui import capture_app


async def test_a_selection_with_half_an_emoji_is_copied(monkeypatch, workspace):
    """An error here would end the TUI."""
    copied = []
    pyperclip = SimpleNamespace(copy=lambda text: copied.append(text.encode()))
    monkeypatch.setitem(sys.modules, "pyperclip", pyperclip)
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        line = Static("half \ud83d")
        await app.query_one("#chat").mount(line)
        await pilot.pause()
        await pilot.mouse_down(line, offset=(0, 0))
        await pilot.hover(line, offset=(8, 0))
        await pilot.mouse_up(line, offset=(8, 0))
        assert copied == ["half \ufffd".encode()]

        await pilot.press("super+c")
        assert app.clipboard == "half \ufffd"
