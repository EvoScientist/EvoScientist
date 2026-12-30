"""The mouse over an answer, through the real app. An error here would end the TUI."""

import asyncio

import pytest

pytest.importorskip("textual")

from textual.widgets import Markdown, Tooltip

from tests.fakes.tui import capture_app


async def test_a_drag_on_text_just_replaced_is_harmless(monkeypatch, workspace):
    """An answer's text is replaced as it grows, and until the next layout the
    mouse is still over the old one."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        chat, answer = app.query_one("#chat"), Markdown()
        await chat.mount(answer)
        await answer.update("```\n" + "code\n" * 100 + "```")
        chat.scroll_end(animate=False)  # the block begins above the screen
        await pilot.mouse_down(chat, offset=(9, 9))
        with app.batch_update():  # holds the layout
            await answer.update("rewritten")
            await pilot.hover(chat, offset=(9, 19))
            await pilot.mouse_up(chat, offset=(9, 19))
            await pilot.mouse_down(chat, offset=(9, 19))
        await pilot.mouse_up(chat, offset=(9, 19))

        await pilot.mouse_down(answer, offset=(2, 0))
        await pilot.hover(answer, offset=(19, 0))
        assert app.screen.get_selected_text() == "rewritten"
        # A drag can also leave the window.
        assert app.screen.get_widget_and_offset_at(0, 40) == (None, None)


async def test_a_table_cell_that_looks_like_markup(monkeypatch, workspace):
    """Textual shows a cell's text as its tooltip, and would read it as markup."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40), tooltips=True) as pilot:
        answer = Markdown()
        await app.query_one("#chat").mount(answer)
        await answer.update("| option |\n|---|\n| `dir [/s]` |")
        await pilot.hover(answer.query(".cell").last())
        tooltip = app.screen.query_one(Tooltip)
        async with asyncio.timeout(10):
            while not tooltip.display:
                await asyncio.sleep(0.01)
        assert str(tooltip.render()) == "dir [/s]"
