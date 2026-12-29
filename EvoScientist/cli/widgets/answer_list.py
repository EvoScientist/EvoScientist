"""Shared base of the TUI's approval and question."""

from __future__ import annotations

from typing import Any, ClassVar

from textual import events
from textual.binding import Binding, BindingType
from textual.widget import Widget
from textual.widgets import Static, TextArea

from .chat_input import ChatTextArea


class AnswerList(Widget):
    """A list of answers that leaves what is typed to the input.

    It has the keyboard from ``open(draft=...)`` until ``wait()``.
    """

    can_focus = True

    BINDINGS: ClassVar[list[BindingType]] = [
        # The app's own has no priority, so an Enter right after it would overtake it.
        Binding("ctrl+v", "paste", "Paste", show=False, priority=True),
    ]

    DEFAULT_CSS = """
    AnswerList .answer-help {
        height: 1;
        color: $text-muted;
        text-style: italic;
    }
    """

    # The input's keys go on with a draft, except those the list, the chat or the
    # app needs.
    _DRAFT_KEYS: ClassVar[frozenset[str]] = frozenset(
        b.key
        for b in Binding.make_bindings([*TextArea.BINDINGS, *ChatTextArea.BINDINGS])
    ) - {"up", "down", "pageup", "pagedown", "ctrl+c", "super+c", "ctrl+v"}

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(disabled=True, **kwargs)  # until open()
        self._selected = 0  # Below zero, no answer is picked.
        self._draft = False
        self._help = Static(classes="answer-help")

    def takes(self, event: events.Key | events.Paste) -> bool:
        """Whether the event is for the list and not text for the input."""
        if isinstance(event, events.Paste):
            return False
        if event.key == "enter":
            return self._selected >= 0
        if self._draft:
            return not (event.is_printable or event.key in self._DRAFT_KEYS)
        return not event.is_printable or any(event.key == b.key for b in self.BINDINGS)

    def action_paste(self) -> None:
        self.app.action_paste_clipboard()

    def _move(self, step: int, count: int) -> None:
        """Pick the next of *count* answers. From none it is the second one: the key can
        be meant for the draft, and an approval's last answer is for the session."""
        self._selected = 1 if self._selected < 0 else (self._selected + step) % count

    def _take_keyboard(self, field: Widget | None = None) -> None:
        """Get the focus, or give it to a text *field*, with the answers on screen."""
        if self.disabled:  # shown, but not open yet
            return
        self.parent.anchor()
        # Not focus(), which waits: the next key would be lost, or go to the last
        # question. Not scrolled to, which shows the start of a long dialog.
        self.screen.set_focus(field or self, scroll_visible=False)

    def wait(self) -> None:
        """Leave the keyboard to the input until ``open()``."""
        self.disabled = True
        self._help.update("Waits until you stop typing")
