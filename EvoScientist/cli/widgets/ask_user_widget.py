"""Interactive ask_user widget for Textual TUI.

Shows one question at a time with a progress indicator.  Keyboard-driven
like ApprovalWidget: all bindings on the top-level widget, compact layout.

The main ``#prompt`` Input should be **disabled** while this widget is open,
so that it cannot steal the focus.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from rich.markup import escape as escape_markup
from textual.binding import Binding, BindingType
from textual.message import Message
from textual.widgets import Input, Static

from .answer_list import AnswerList

if TYPE_CHECKING:
    from textual import events
    from textual.app import ComposeResult

logger = logging.getLogger(__name__)

OTHER_CHOICE_LABEL = "Other (type your answer)"
_CURSOR = "▸"


class AskUserWidget(AnswerList):
    """Interactive widget for asking the user questions one at a time.

    Extends Widget (not Container) to avoid built-in scroll behavior
    that captures arrow keys.  Same pattern as ApprovalWidget.
    """

    can_focus_children = True  # needed for text Input

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "move_up", "Up", show=False),
        Binding("down", "move_down", "Down", show=False),
        # The app's arrow keys have priority, and would overtake this without it.
        Binding("enter", "confirm", "Confirm", show=False, priority=True),
        Binding("escape", "cancel", "Cancel", show=False),
    ]

    DEFAULT_CSS = """
    AskUserWidget {
        height: auto;
        margin: 1 0;
        padding: 0 1;
        background: $surface;
        border: solid $success;
    }
    AskUserWidget .ask-title {
        height: 1;
        text-style: bold;
        color: $success;
    }
    AskUserWidget .ask-question-text {
        height: auto;
        margin: 0 0 0 1;
        text-style: bold;
    }
    AskUserWidget .ask-choice {
        height: 1;
        padding: 0 2;
        margin: 0;
    }
    AskUserWidget .ask-choice-selected {
        background: $primary;
        text-style: bold;
    }
    AskUserWidget .ask-text-input {
        height: auto;
        margin: 0 2;
    }
    """

    class Answered(Message):
        """Posted when the user submits all answers."""

        def __init__(self, answers: list[str]) -> None:
            super().__init__()
            self.answers = answers

    class Cancelled(Message):
        """Posted when the user cancels the ask_user prompt."""

        def __init__(self) -> None:
            super().__init__()

    def __init__(
        self,
        questions: list[dict],
        id: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(id=id or "ask-user-widget", **kwargs)
        self._questions = questions
        self._answers: list[str] = []
        self._current_index = 0
        self._future: asyncio.Future | None = None
        self._submitted = False

        # Current question state
        self._q_type: Literal["text", "multiple_choice"] = "text"
        self._choices: list[dict] = []
        self._required: bool = True
        self._is_other: bool = False

        # Widgets (composed once, updated per question)
        self._title_w: Static | None = None
        self._question_w: Static | None = None
        self._choice_widgets: list[Static] = []
        self._text_input: Input | None = None
        self._other_input: Input | None = None

    def set_future(self, future: asyncio.Future) -> None:
        """Set the future to resolve when user answers."""
        self._future = future

    def compose(self) -> ComposeResult:
        total = len(self._questions)
        if total == 1:
            title = ">>> Quick check-in from EvoScientist <<<"
        else:
            title = f">>> Question 1/{total} — Quick check-in from EvoScientist <<<"

        self._title_w = Static(title, classes="ask-title")
        yield self._title_w

        self._question_w = Static("", classes="ask-question-text")
        yield self._question_w

        # Pre-create max choice slots (choices + Other = up to ~10)
        # Unused slots stay hidden.
        self._choice_widgets = []
        for _ in range(12):
            cw = Static("", classes="ask-choice")
            cw.display = False
            self._choice_widgets.append(cw)
            yield cw

        self._text_input = Input(
            placeholder="Type your answer...",
            classes="ask-text-input",
        )
        self._text_input.display = False
        yield self._text_input

        self._other_input = Input(
            placeholder="Type your answer...",
            classes="ask-text-input",
        )
        self._other_input.display = False
        yield self._other_input

        yield self._help

    async def on_mount(self) -> None:
        self._show_question(0)
        self.wait()

    def open(self, *, draft: bool) -> None:
        """Take the keyboard. With a *draft* in the input, letters still go there
        from a list of choices, and so does Enter until an arrow key has picked one."""
        self._draft = draft
        self.disabled = False
        self._show_question(self._current_index)

    # ------------------------------------------------------------------
    # Show a question
    # ------------------------------------------------------------------

    def _show_question(self, index: int) -> None:
        """Populate widgets for question at *index*."""
        q = self._questions[index]
        q_text = q.get("question", "")
        q_type = q.get("type", "text")
        self._choices = q.get("choices", [])
        self._required = q.get("required", True)
        self._q_type = "multiple_choice" if q_type == "multiple_choice" else "text"
        self._is_other = False

        # Title
        total = len(self._questions)
        if self._title_w:
            if total == 1:
                self._title_w.update(">>> Quick check-in from EvoScientist <<<")
            else:
                self._title_w.update(
                    f">>> Question {index + 1}/{total}"
                    " — Quick check-in from EvoScientist <<<"
                )

        # Question text
        suffix = (
            " [dim](required)[/dim]" if self._required else " [dim](optional)[/dim]"
        )
        if self._question_w:
            self._question_w.update(
                f"[bold]{index + 1}. {escape_markup(q_text)}[/bold]{suffix}"
            )

        # Reset all choice slots
        for cw in self._choice_widgets:
            cw.display = False
            cw.remove_class("ask-choice-selected")

        if self._text_input:
            self._text_input.display = False
            self._text_input.value = ""
        if self._other_input:
            self._other_input.display = False
            self._other_input.value = ""

        if self._q_type == "multiple_choice" and self._choices:
            # Show choice options + Other
            total_opts = len(self._choices) + 1
            for cw in self._choice_widgets[:total_opts]:
                cw.display = True
            self._selected = -1 if self._draft else 0
            self._update_choices()

            # Help text
            self._help.update(
                "↑/↓ then Enter to answer · Esc cancel · other keys go to your message"
                if self._draft
                else "↑/↓ select · Enter confirm · Esc cancel"
            )
            # Not focus(), which waits: the next key would go to the last question.
            self.screen.set_focus(self)
        elif self._text_input:
            self._open_field(self._text_input)

    def _open_field(self, field: Input) -> None:
        field.display = True
        self.screen.set_focus(field)
        self._help.update("Enter confirm · Esc cancel")

    # ------------------------------------------------------------------
    # Key bindings
    # ------------------------------------------------------------------

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        # A text field has its own. Its Enter waits for the letters before it.
        return self.screen.focused is self or action not in ("confirm", "paste")

    def action_move_up(self) -> None:
        if self._q_type != "multiple_choice":
            return
        if self._is_other and self._other_input and self._other_input.has_focus:
            # Jump back from Other input to choice list
            self._is_other = False
            if self._other_input:
                self._other_input.display = False
            self._selected = len(self._choices)  # stay on Other option
            self._update_choices()
            self.focus()
            return
        self._move(-1, len(self._choices) + 1)  # choices + Other
        self._update_choices()

    def action_move_down(self) -> None:
        if self._q_type != "multiple_choice":
            return
        self._move(1, len(self._choices) + 1)
        self._update_choices()

    def action_confirm(self) -> None:
        if self._q_type == "multiple_choice":
            is_other = self._selected == len(self._choices)
            if is_other and not self._is_other:
                # Show Other text input
                self._is_other = True
                if self._other_input:
                    self._open_field(self._other_input)
                return
            if is_other and self._is_other:
                # Submit Other answer
                answer = self._other_input.value if self._other_input else ""
                if answer.strip() or not self._required:
                    self._advance(answer)
                return
            # Regular choice
            if 0 <= self._selected < len(self._choices):
                answer = self._choices[self._selected].get("value", "")
                self._advance(answer)
        else:
            # Text question — Enter on widget (not Input) acts as confirm
            answer = self._text_input.value if self._text_input else ""
            if answer.strip() or not self._required:
                self._advance(answer)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Handle Enter in text Input widgets."""
        event.stop()
        if event.input is self._text_input:
            answer = self._text_input.value if self._text_input else ""
            if answer.strip() or not self._required:
                self._advance(answer)
        elif event.input is self._other_input:
            answer = self._other_input.value if self._other_input else ""
            if answer.strip() or not self._required:
                self._advance(answer)

    def action_cancel(self) -> None:
        if self._submitted:
            return
        self._submitted = True
        if self._future and not self._future.done():
            self._future.set_result({"type": "cancelled"})
        self.post_message(self.Cancelled())

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _update_choices(self) -> None:
        """Update choice display to reflect current selection."""
        total_opts = len(self._choices) + 1
        for i in range(total_opts):
            if i >= len(self._choice_widgets):
                break
            if i < len(self._choices):
                label = escape_markup(self._choices[i].get("value", ""))
            else:
                label = OTHER_CHOICE_LABEL
            cursor = f"{_CURSOR} " if i == self._selected else "  "
            self._choice_widgets[i].update(f"{cursor}{label}")
            self._choice_widgets[i].remove_class("ask-choice-selected")
            if i == self._selected:
                self._choice_widgets[i].add_class("ask-choice-selected")

    def _advance(self, answer: str) -> None:
        """Record answer, show next question or submit."""
        self._answers.append(answer)
        self._current_index += 1

        if self._current_index >= len(self._questions):
            self._submit()
            return

        self._show_question(self._current_index)

    def _submit(self) -> None:
        if self._submitted:
            return
        self._submitted = True
        if self._future and not self._future.done():
            self._future.set_result({"type": "answered", "answers": self._answers})
        self.post_message(self.Answered(self._answers))

    # Neither a click nor Shift+Tab takes the keyboard from an open text field: what
    # is typed next is for the answer, not for the input.
    def focus_on_click(self) -> bool:
        return self._q_type == "multiple_choice" and not self._is_other

    def on_key(self, event: events.Key) -> None:
        if event.key == "shift+tab" and self.screen.focused is not self:
            event.stop()

    def on_blur(self, event: events.Blur) -> None:
        """Prevent blur from propagating and dismissing the widget."""
        event.stop()
