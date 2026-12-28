"""Textual widget for HITL (Human-in-the-Loop) approval prompts.

Follows DeepAgents CLI pattern: keyboard-driven menu with Static text options,
not Button widgets. Compact height: auto layout.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from rich.text import Text
from textual.binding import Binding, BindingType
from textual.containers import Container  # type: ignore[import-untyped]
from textual.message import Message  # type: ignore[import-untyped]
from textual.widgets import Static  # type: ignore[import-untyped]

from ...backends import asks_a_person, shown_extra_write_paths
from ...stream.utils import approval_target
from .answer_list import AnswerList

if TYPE_CHECKING:
    from textual import events
    from textual.app import ComposeResult


class ApprovalWidget(AnswerList):
    """Widget that displays pending tool approvals and collects user decisions.

    Keyboard-driven: y/n or 1/2 quick keys, a/3 or arrow keys to navigate,
    Enter to confirm. Posts ``ApprovalWidget.Decided`` when user chooses.
    """

    can_focus_children = False

    DEFAULT_CSS = """
    ApprovalWidget {
        height: auto;
        margin: 1 0;
        padding: 0 1;
        background: $surface;
        border: solid $warning;
    }
    ApprovalWidget .approval-title {
        height: 1;
        text-style: bold;
        color: $warning;
    }
    ApprovalWidget .approval-command {
        height: auto;
        margin: 0 0 0 2;
    }
    ApprovalWidget .approval-path {
        height: auto;
        margin: 0 0 0 4;
    }
    ApprovalWidget .approval-note {
        height: auto;
        color: $text-muted;
        text-style: italic;
    }
    ApprovalWidget .approval-options {
        height: auto;
    }
    ApprovalWidget .approval-option {
        height: 1;
        padding: 0 1;
    }
    ApprovalWidget .approval-option-selected {
        background: $primary;
        text-style: bold;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "move_up", "Up", show=False),
        Binding("down", "move_down", "Down", show=False),
        # The app's arrow keys have priority, and would overtake these without it.
        Binding("enter", "select", "Select", show=False, priority=True),
        Binding("1", "select_approve", "Approve", show=False, priority=True),
        Binding("y", "select_approve", "Approve", show=False, priority=True),
        Binding("2", "select_reject", "Reject", show=False, priority=True),
        Binding("n", "select_reject", "Reject", show=False, priority=True),
        Binding("3", "pick_auto", "Auto-approve", show=False, priority=True),
        Binding("a", "pick_auto", "Auto-approve", show=False, priority=True),
        Binding("escape", "select_reject", "Reject", show=False),
    ]

    class Decided(Message):
        """Posted when the user approves, rejects, or auto-approves."""

        def __init__(
            self,
            decisions: list[dict[str, Any]] | None,
            auto_approve_session: bool = False,
        ) -> None:
            super().__init__()
            self.decisions = decisions
            self.auto_approve_session = auto_approve_session

    def __init__(self, action_requests: list, **kwargs) -> None:
        super().__init__(**kwargs)
        self._action_requests = action_requests
        self._option_widgets: list[Static] = []

    def compose(self) -> ComposeResult:
        self._option_widgets = []
        count = len(self._action_requests)
        if count == 1:
            name = self._action_requests[0].get("name", "")
            title = f">>> {name} Requires Approval <<<"
        else:
            title = f">>> {count} Tool Calls Require Approval <<<"
        yield Static(title, classes="approval-title")

        for i, req in enumerate(self._action_requests, 1):
            name = req.get("name", "")
            target = approval_target(name, req.get("args"))
            if count > 1:
                target = f"{i}. {name}: {target}"
            yield Static(
                Text(target or name, style="bold #f59e0b"), classes="approval-command"
            )
            for path in shown_extra_write_paths(req):
                yield Static(Text(f"extra write path: {path}"), classes="approval-path")
        if asks_a_person(self._action_requests):
            yield Static(
                "Auto-approve for this session approves this card too; later "
                "calls with extra write paths still ask.",
                classes="approval-note",
            )

        # Options as Static text (not buttons)
        with Container(classes="approval-options"):
            for _ in range(3):
                widget = Static("", classes="approval-option")
                self._option_widgets.append(widget)
                yield widget

        yield self._help

    def open(self, *, draft: bool) -> None:
        """Take the keyboard. With a *draft* in the input, letters still go there,
        and so does Enter until an arrow key has picked an answer."""
        self._pick(-1 if draft else 0, draft=draft)
        self.disabled = False
        self._take_keyboard()

    def _pick(self, option: int, *, draft: bool) -> None:
        self._selected = option
        self._draft = draft
        self._update_options()
        self._help.update(
            "↑/↓ then Enter to answer · Esc reject · other keys go to your message"
            if draft
            else "↑/↓/a navigate · Enter select · y/n · Esc reject · PgUp/PgDn scroll"
        )

    def _update_options(self) -> None:
        n = len(self._action_requests)
        all_n = f" all {n}" if n != 1 else ""
        options = [
            (f"1. Approve{all_n}", "y"),
            (f"2. Reject{all_n}", "n"),
            ("3. Auto-approve for this session", "a"),
        ]

        for i, ((text, key), widget) in enumerate(
            zip(options, self._option_widgets, strict=True)
        ):
            cursor = "▸ " if i == self._selected else "  "
            widget.update(f"{cursor}{text}" + ("" if self._draft else f" ({key})"))
            widget.remove_class("approval-option-selected")
            if i == self._selected:
                widget.add_class("approval-option-selected")

    def action_move_up(self) -> None:
        self._move(-1, 3)
        self._update_options()

    def action_move_down(self) -> None:
        self._move(1, 3)
        self._update_options()

    def action_select(self) -> None:
        self._handle_selection(self._selected)

    def action_select_approve(self) -> None:
        self._selected = 0
        self._update_options()
        self._handle_selection(0)

    def action_select_reject(self) -> None:
        self._selected = 1
        self._update_options()
        self._handle_selection(1)

    def action_pick_auto(self) -> None:
        """Leave it to Enter: it lasts for the session, and the key can be the start
        of a message."""
        self._pick(2, draft=True)

    def _handle_selection(self, option: int) -> None:
        n = len(self._action_requests) or 1
        if option == 0:
            self.post_message(self.Decided([{"type": "approve"} for _ in range(n)]))
        elif option == 2:
            self.post_message(
                self.Decided(
                    [{"type": "approve"} for _ in range(n)],
                    auto_approve_session=True,
                )
            )
        else:
            self.post_message(self.Decided(None))

    def on_blur(self, event: events.Blur) -> None:
        """Re-focus to keep focus trapped until decision is made."""
        # Not scrolled: a long card's options would leave the screen.
        self.call_after_refresh(self.focus, scroll_visible=False)
