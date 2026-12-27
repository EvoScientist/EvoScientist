"""The mouse over an answer, through the real app. An error here would end the TUI."""

import pytest

pytest.importorskip("textual")

from textual.widgets import Markdown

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
