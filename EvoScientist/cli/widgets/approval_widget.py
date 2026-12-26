"""Textual widget for HITL (Human-in-the-Loop) approval prompts.

Follows DeepAgents CLI pattern: keyboard-driven menu with Static text options,
not Button widgets. Compact height: auto layout.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from textual import events
from textual.binding import Binding, BindingType
from textual.containers import Container  # type: ignore[import-untyped]
from textual.message import Message  # type: ignore[import-untyped]
from textual.widget import Widget  # type: ignore[import-untyped]
from textual.widgets import Static, TextArea  # type: ignore[import-untyped]

from .chat_input import ChatTextArea

if TYPE_CHECKING:
    from textual.app import ComposeResult

# Max length for truncated shell command display
_COMMAND_TRUNCATE_LENGTH: int = 120


class ApprovalWidget(Widget):
    """Widget that displays pending tool approvals and collects user decisions.

    Keyboard-driven: y/n or 1/2 quick keys, a/3 or arrow keys to navigate,
    Enter to confirm. Posts ``ApprovalWidget.Decided`` when user chooses.
    """

    can_focus = True
    can_focus_children = False

    DEFAULT_CSS = """
    ApprovalWidget {
        height: auto;
        max-height: 12;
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
        height: 1;
        margin: 0 0 0 2;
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
    ApprovalWidget .approval-help {
        height: 1;
        color: $text-muted;
        text-style: italic;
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
    _BOUND: ClassVar[frozenset[str]] = frozenset(b.key for b in BINDINGS)
    # The input's keys go on with a draft, except those the chat or the app needs.
    _DRAFT_KEYS: ClassVar[frozenset[str]] = (
        frozenset(
            b.key
            for b in Binding.make_bindings([*TextArea.BINDINGS, *ChatTextArea.BINDINGS])
        )
        - _BOUND
        - {"pageup", "pagedown", "ctrl+c", "super+c", "ctrl+v"}
    )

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
        super().__init__(disabled=True, **kwargs)  # until open()
        self._action_requests = action_requests
        self._selected = 0
        self._draft = False
        self._option_widgets: list[Static] = []

    @staticmethod
    def _extract_command(args: dict) -> str:
        """Pull the display-worthy target out of a tool's args dict.

        Checks `command`/`path` first, then deepagents 0.7.0's `delete`
        tool key `file_path` — without it, `delete` shows no target.
        """
        return args.get("command", args.get("path", args.get("file_path", "")))

    def compose(self) -> ComposeResult:
        self._option_widgets = []
        count = len(self._action_requests)
        if count == 1:
            name = self._action_requests[0].get("name", "")
            title = f">>> {name} Requires Approval <<<"
        else:
            title = f">>> {count} Tool Calls Require Approval <<<"
        yield Static(title, classes="approval-title")

        # Show each action request as a compact line
        for req in self._action_requests:
            name = req.get("name", "")
            args = req.get("args", {})
            command = self._extract_command(args) if isinstance(args, dict) else ""
            if command:
                cmd_str = str(command)
                if len(cmd_str) > _COMMAND_TRUNCATE_LENGTH:
                    cmd_str = cmd_str[:_COMMAND_TRUNCATE_LENGTH] + "..."
                label = f"[bold #f59e0b]{cmd_str}[/bold #f59e0b]"
            else:
                label = f"[bold]{name}[/bold]"
            yield Static(label, classes="approval-command")

        # Options as Static text (not buttons)
        with Container(classes="approval-options"):
            for _ in range(3):
                widget = Static("", classes="approval-option")
                self._option_widgets.append(widget)
                yield widget

        yield Static(classes="approval-help")

    def open(self, *, draft: bool) -> None:
        """Take the keyboard. With a *draft* in the input, letters still go there,
        and so does Enter until an arrow key has picked an answer."""
        # Nothing is picked over a draft, but Down goes to "Reject" either way.
        self._pick(-3 if draft else 0, draft=draft)
        self.disabled = False
        # Not focus(), which waits: a key would find neither this nor the input.
        self.screen.set_focus(self)

    def _pick(self, option: int, *, draft: bool) -> None:
        self._selected = option
        self._draft = draft
        self._update_options()
        self.query_one(".approval-help", Static).update(
            "↑/↓ then Enter to answer · Esc reject · other keys go to your message"
            if draft
            else "↑/↓/a navigate · Enter select · y/n quick keys · Esc reject"
        )

    def takes(self, event: events.Key | events.Paste) -> bool:
        """Whether the event is for the approval and not text for the input."""
        if isinstance(event, events.Paste):
            return False
        if event.key == "enter":
            return self._selected >= 0
        if self._draft:
            return not (event.is_printable or event.key in self._DRAFT_KEYS)
        return not event.is_printable or event.key in self._BOUND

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
        self._selected = (self._selected - 1) % 3
        self._update_options()

    def action_move_down(self) -> None:
        self._selected = (self._selected + 1) % 3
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
        self.call_after_refresh(self.focus)
