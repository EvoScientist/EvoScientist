"""The screen of the TUI."""

from __future__ import annotations

from contextlib import suppress

from textual.errors import NoWidget
from textual.geometry import Offset
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Tooltip


class ChatScreen(Screen):
    """A screen that keeps the mouse over an answer from ending the app."""

    def on_mount(self) -> None:
        # A table cell's tooltip is its text. Read as markup, "[/path]" would raise.
        self.query(Tooltip).remove()
        self.mount(Tooltip(markup=False))

    def get_widget_and_offset_at(
        self, x: int, y: int
    ) -> tuple[Widget | None, Offset | None]:
        # An answer's blocks are replaced as it grows. Until the next layout the removed
        # ones are still found here, and a selection starting or ending there can raise.
        with suppress(NoWidget):
            if not self.get_widget_at(x, y)[0].is_attached:
                return None, None
        return super().get_widget_and_offset_at(x, y)
