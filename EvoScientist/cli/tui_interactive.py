"""Full-screen Textual interactive TUI for EvoScientist.

Widget-based rendering: each message/tool/sub-agent is an independent widget
mounted into a VerticalScroll container.  No timer-based Group rebuilds.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import random
import sys
import threading
import time
from collections.abc import Callable, Coroutine
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from rich.console import Group
from rich.text import Text

import EvoScientist.cli.channel as _ch_mod
from EvoScientist.cli.widgets.thread_selector import ThreadPickerWidget

from ..channels.hitl_budget import (
    HITL_BUDGET_STOP_NOTICE,
    channel_response_with_budget_stop,
    hitl_budget_stop,
    hitl_completed_round_cap_reached,
    hitl_pause_unresolved,
)
from ..commands import Command, CommandContext
from ..commands import manager as cmd_manager
from ..gateway import (
    GraphGateway,
    GraphTarget,
    PauseNotClosedError,
    RunRequest,
    RuntimeGateways,
    ThreadBusyError,
    create_runtime_gateways_for_config,
)
from ..message_meta import encodable
from ..paths import DATA_DIR, SessionDirs, Workspace
from ..rubric_session import (
    acknowledge_applied,
    merge_configurable_extra,
    thread_run_extra,
)
from ..sessions import get_checkpointer
from ..stream.state import ResearchPhase, StreamState
from ..stream.utils import TYPING_PAUSE
from ._agent_loader import BackgroundAgentLoader, MCPProgressTracker
from ._constants import (
    DANGEROUS_BANNER_LABEL,
    DANGEROUS_BANNER_MESSAGE,
    LOGO_GRADIENT,
    LOGO_LINES,
    WELCOME_SLOGANS,
    build_metadata,
)
from .async_notifier import (
    AsyncTasksState,
    consume_notifications,
    enqueue_bg_process_completions_from_state,
    enqueue_bg_process_completions_from_state_throttled,
    enqueue_completions_from_state,
    enqueue_completions_from_state_throttled,
    enqueue_task_notification,
    has_pending_notifications,
    read_async_tasks_from_gateway,
    read_bg_processes_from_gateway,
    release_async_notification_reservations,
)
from .channel import (
    ChannelMessage,
    _auto_start_channel,
    _channels_is_running,
    _channels_stop,
    _message_queue,
    _set_channel_response,
    dispatch_channel_slash_command,
    get_channel_startup_results,
)
from .file_mentions import complete_file_mention, resolve_file_mentions
from .history_suggester import HistorySuggester
from .status_bar import (
    STATUS_BAR_BG,
    STATUS_DIM,
    STATUS_GOOD,
    STATUS_HINT_BUSY,
    STATUS_HINT_IDLE,
    STATUS_HINT_WRITING,
    apply_assistant_text_to_snapshot,
    apply_user_text_to_snapshot,
    build_session_status_snapshot,
    build_status_text,
    format_duration_compact,
    make_empty_status_snapshot,
    make_usage_status_snapshot,
)

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from ..backends import ParkedCloseReason
    from ..runtime import AsyncRuntime
    from ..stream.display import ReceivedFiles

_channel_logger = logging.getLogger(__name__)

# How long an approval widget waits for the user before the approval counts
# as unanswered.
_APPROVAL_WIDGET_TIMEOUT = 300.0


def _shorten_path(path: str) -> str:
    """Shorten absolute path to a cwd-relative form (consistent with Rich CLI)."""
    if not path:
        return path
    from .agent import _shorten_path as _sp

    return _sp(path)


def _agent_shell_notices(backend: str | None = None) -> list[str]:
    """The server's ccproxy missing, the server's drift warnings, a server
    unavailable for this project, one reachable from other machines and where
    a ``--dangerous`` flag applies (for turns on *backend*), when they apply.

    They also go to the terminal, which Textual hides while the app runs, so
    the TUI shows them as notifications. The agent shell's setup hint is
    logged when the agent is built, and the TUI shows logged warnings.
    """
    from ..langgraph_dev import manager as lg_manager
    from ..langgraph_dev.registration import exposure_messages
    from .commands import dangerous_flag_note

    unavailable = None
    if lg_manager.SERVER_UNAVAILABLE:
        unavailable = " ".join(
            m
            for m in (
                lg_manager.SERVER_UNAVAILABLE_MESSAGE,
                lg_manager.SERVER_UNAVAILABLE_REASON,
            )
            if m
        )
    drift = (
        lg_manager.CONFIG_DRIFT_MESSAGE
        if lg_manager.CONFIG_DRIFT_SINCE_LAUNCH
        else None
    )
    older = lg_manager.OLDER_SERVER
    notices = [
        lg_manager.CCPROXY_MISSING,
        older,
        drift,
        lg_manager.AGENT_SHELL_DRIFT,
        unavailable,
        dangerous_flag_note(backend),
    ]
    exposure = exposure_messages(lg_manager.SERVER_EXPOSURE)
    return [n for n in notices if n is not None] + exposure


async def _auto_start_channel_in_worker(
    agent: Any,
    thread_id: str,
    config: Any,
    *,
    media_dir: Path,
    send_thinking: bool,
    runtime: Any,
    stop_requested: threading.Event,
) -> list[tuple[str, bool, str]]:
    """Run blocking channel startup without occupying the TUI event loop."""

    def _start() -> list[tuple[str, bool, str]]:
        try:
            return _auto_start_channel(
                agent,
                thread_id,
                config,
                media_dir=media_dir,
                send_thinking=send_thinking,
                runtime=runtime,
            )
        finally:
            if stop_requested.is_set():
                _channels_stop(runtime=runtime)

    worker = asyncio.create_task(asyncio.to_thread(_start))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        stop_requested.set()
        try:
            await worker
        except Exception:
            _channel_logger.debug(
                "Channel startup worker failed during cancellation",
                exc_info=True,
            )
        raise


def _build_welcome_banner(
    *,
    thread_id: str,
    workspace_dir: str | None,
    mode: str | None,
    model: str | None,
    provider: str | None,
    ui_backend: str | None = None,
    channels: list[tuple[str, bool, str]] | None = None,
) -> Any:
    """Build CLI-matching welcome banner with logo, info line, and channels.

    Args:
        channels: List of (name, ok, detail) tuples for the channels panel.
    """
    banner = Text()
    for line, color in zip(LOGO_LINES, LOGO_GRADIENT, strict=False):
        banner.append(f"{line}\n", style=f"bold {color}")

    # Info line — matches CLI print_banner format
    info = Text()
    parts: list[tuple[str, str]] = []
    if model:
        parts.append(("Model: ", model))
    if provider:
        parts.append(("Provider: ", provider))
    if mode:
        parts.append(("Mode: ", mode))
    if ui_backend:
        parts.append(("UI: ", ui_backend))
    if parts:
        info.append("  ", style="dim")
        for i, (label, value) in enumerate(parts):
            if i > 0:
                info.append("  ", style="dim")
            info.append(label, style="dim")
            info.append(value, style="magenta")
    # Directory line
    import os

    effective_dir = workspace_dir or os.getcwd()
    home = os.path.expanduser("~")
    dir_display = (
        effective_dir.replace(home, "~", 1)
        if effective_dir.startswith(home)
        else effective_dir
    )
    info.append("\n  ", style="dim")
    info.append("Directory: ", style="dim")
    info.append(dir_display, style="magenta")
    _nl_key = "Option+Enter" if sys.platform == "darwin" else "Ctrl+J"
    info.append("\n  Enter ", style="#ffe082")
    info.append("send", style="#ffe082 bold")
    info.append(f" \u2022 {_nl_key} ", style="#ffe082")
    info.append("newline", style="#ffe082 bold")
    info.append(" \u2022 Type ", style="#ffe082")
    info.append("/", style="#ffe082 bold")
    info.append(" for commands", style="#ffe082")
    info.append(" \u2022 ", style="#ffe082")
    info.append("@ files", style="#ffe082 bold")
    info.append(" \u2022 Ctrl+C ", style="#ffe082")
    info.append("interrupt", style="#ffe082 bold")
    try:
        from ..config import get_effective_config

        if get_effective_config().dangerous_mode:
            info.append(
                f"\n  \u26a0 {DANGEROUS_BANNER_LABEL}", style="bold white on red"
            )
            info.append(f"  {DANGEROUS_BANNER_MESSAGE}", style="bold red")
    except Exception:
        pass
    banner.append_text(info)

    slogan = Text(f"\n  {random.choice(WELCOME_SLOGANS)}", style="dim italic")

    # Channels panel
    if channels:
        from rich.panel import Panel

        lines: list[Text] = []
        all_ok = True
        for name, ok, detail in channels:
            line = Text()
            if ok:
                line.append("\u25cf ", style="green")
                line.append(name, style="bold")
            else:
                line.append("\u25cb ", style="dim")
                line.append(name, style="bold dim")
                all_ok = False
            if detail:
                line.append(f"  {detail}", style="dim")
            lines.append(line)
        body = Text("\n").join(lines)
        border = "green" if all_ok else "dim"
        panel = Panel(
            body, title="[bold]Channels[/bold]", border_style=border, expand=False
        )
        return Group(banner, Text(""), panel, slogan)

    # No channels — append slogan directly to banner
    banner.append_text(slogan)
    return banner


def _is_final_response(state: StreamState) -> bool:
    """Check if all tools are done and no sub-agents are active."""
    n_done, n_visible = state.visible_tool_counts()
    has_pending = n_visible > n_done
    any_active_sa = any(sa.is_active for sa in state.subagents)
    return not has_pending and not any_active_sa and not state.is_processing


_SUMMARY_CONTINUATION_EVENTS = {
    "summarization_start",
    "summarization",
    "usage_stats",
}


async def _sync_tui_command_completion(
    app: Any,
    ctx: CommandContext,
    original_agent: Any,
    cmd: Command,
) -> None:
    """Adopt successful command-side state changes back into the TUI app."""
    if app._exiting:
        return

    agent_swapped = ctx.agent is not None and ctx.agent is not original_agent
    if agent_swapped:
        from ..EvoScientist import _ensure_config

        app._agent_loader.adopt(ctx.agent)
        cfg = _ensure_config()
        update_model = getattr(app, "update_status_after_model_change", None)
        if callable(update_model):
            update_model(cfg.model, cfg.provider)
        app._schedule_channel_start()

    # Rebind the runtime whenever the agent OR thread_id may have moved
    # — ``/new`` and ``/resume`` rotate ``app._conversation_tid``
    # without swapping the agent, and the bus expects both to stay in
    # sync (matches the serve-mode hook contract).
    if _channels_is_running():
        runtime_agent = ctx.agent if ctx.agent is not None else app._agent_loader.agent
        if runtime_agent is not None:
            app._channel_runtime.bind(runtime_agent, app._conversation_tid)

    await app._refresh_status_snapshot(reset_streaming_text=True)


def _should_finalize_active_summarization(event_type: str) -> bool:
    """Return whether an active summary panel should stop for this event."""
    return bool(event_type) and event_type not in _SUMMARY_CONTINUATION_EVENTS


def _response_after_narration(response_text: str, narrated_response_end: int) -> str:
    """Return the response suffix that has not already been shown inline."""
    return response_text[max(0, narrated_response_end) :]


def _strip_trailing_placeholder_ellipsis(text: str) -> str:
    """Remove the standalone streaming placeholder suffix from final TUI text."""
    clean = text.strip()
    while clean.endswith("\n...") or clean.rstrip() == "...":
        clean = clean.rstrip().removesuffix("...").rstrip()
    return clean


def _stopped_response_after_narration(
    previous_text: str,
    narrated_response_end: int,
) -> tuple[str, str, str]:
    """Return display-current, display-stopped, and full stopped response text."""
    from ..stream.display import build_stopped_response_text

    display_previous = _response_after_narration(previous_text, narrated_response_end)
    display_current, display_stopped = build_stopped_response_text(display_previous)
    _, full_stopped = build_stopped_response_text(previous_text)
    return display_current, display_stopped, full_stopped


# (kind, payload, item_index): kind is "header"/"sep"/"item"; payload is the
# category name for headers or the candidate for items; item_index is the
# candidate's position in the source list (-1 for non-item rows).
_CompletionRow = tuple[str, Any, int]


def _build_completion_rows(items: list[Any]) -> list[_CompletionRow]:
    """Flatten completion candidates into render rows with category headers."""
    rows: list[_CompletionRow] = []
    last_cat = ""
    for i, candidate in enumerate(items):
        cat = getattr(candidate, "category", "")
        if cat and cat != last_cat:
            if last_cat:
                rows.append(("sep", "", -1))
            rows.append(("header", cat, -1))
            last_cat = cat
        rows.append(("item", candidate, i))
    return rows


def _window_completion_rows(
    rows: list[_CompletionRow],
    selected: int,
    max_rows: int,
) -> tuple[list[_CompletionRow], int, int]:
    """Slice *rows* to a window of at most *max_rows* total display lines.

    The window always contains the selected item (top of the list when
    nothing is selected) and reserves one line per overflow indicator.
    Returns ``(visible_rows, hidden_items_above, hidden_items_below)``.
    """
    max_rows = max(max_rows, 5)
    if len(rows) <= max_rows:
        return list(rows), 0, 0

    sel_row = 0
    if selected >= 0:
        for r, (kind, _payload, idx) in enumerate(rows):
            if kind == "item" and idx == selected:
                sel_row = r
                break

    # Center the selection; centering keeps it clear of the indicator
    # lines that replace the window's edge rows when content is clipped.
    start = min(max(sel_row - max_rows // 2, 0), len(rows) - max_rows)
    end = start + max_rows
    content_start = start + (1 if start > 0 else 0)
    content_end = end - (1 if end < len(rows) else 0)

    above = sum(1 for kind, _p, _i in rows[:content_start] if kind == "item")
    below = sum(1 for kind, _p, _i in rows[content_end:] if kind == "item")
    return rows[content_start:content_end], above, below


def _render_completion_text(items: list[Any], selected: int, max_rows: int) -> Text:
    """Render the completion popup content bounded to *max_rows* lines."""
    rows = _build_completion_rows(items)
    visible, above, below = _window_completion_rows(rows, selected, max_rows)

    # Blank separator lines are cosmetic — drop them at the window edges.
    while visible and visible[0][0] == "sep":
        visible = visible[1:]
    while visible and visible[-1][0] == "sep":
        visible = visible[:-1]

    lines: list[Text] = []
    if above:
        lines.append(Text(f"   ↑ {above} more", style="dim italic"))
    for kind, payload, idx in visible:
        if kind == "sep":
            lines.append(Text())
        elif kind == "header":
            lines.append(Text(f" {payload}", style="bold #6b7280"))
        elif idx == selected:
            lines.append(
                Text.assemble(
                    ("  ▸ ", "bold"),
                    (f"{payload.text:<28}", "bold"),
                    (payload.description, "bold"),
                )
            )
        else:
            lines.append(
                Text.assemble(
                    ("    ", "#888888"),
                    (f"{payload.text:<28}", "#888888"),
                    (payload.description, "#888888"),
                )
            )
    if below:
        lines.append(Text(f"   ↓ {below} more", style="dim italic"))
    return Text("\n").join(lines)


# Hard cap on popup lines so the popup never dwarfs the chat area
# (mainstream CLI behavior); matches the pre-#354 max-height.
_COMPLETION_MAX_VISIBLE_ROWS = 15
# Rows kept free for the input row, status bar and a slice of chat. On
# terminals shorter than ~17 rows the 5-row floor wins over this
# reservation — a smaller popup would be unusable.
_COMPLETION_RESERVED_ROWS = 12


def _completion_row_budget(height: int) -> int:
    """Popup line budget for a terminal of *height* rows."""
    if height <= 0:
        return _COMPLETION_MAX_VISIBLE_ROWS
    return max(5, min(height - _COMPLETION_RESERVED_ROWS, _COMPLETION_MAX_VISIBLE_ROWS))


# Textual converts rich Text to Content and drops rich no_wrap/overflow
# attributes, so line cropping must be enforced here in CSS.
_COMPLETIONS_CSS = """
#completions {
    display: none;
    height: auto;
    background: #1e1f26;
    padding: 0 1;
    border-bottom: solid #0284c7;
    text-wrap: nowrap;
    text-overflow: ellipsis;
}
"""


def _normalize_chat_scroll(container: Any) -> None:
    """Repair the chat scroll state after the popup resized the viewport.

    Textual's compositor recomputes ``scroll_y`` for anchored containers
    bypassing the validator, so when the popup hides and the content fits
    again, ``scroll_y`` can go negative — the scrollbar then renders as if
    scrolled to the bottom while the content sits at the top (issue #301
    family). Runs after refresh so sizes are current.
    """
    # force=True: with the content fitting, the scrollbar is hidden and
    # allow_vertical_scroll is False — an unforced scroll_home would
    # silently no-op and leave the negative scroll_y in place.
    if container.is_anchored:
        if container.max_scroll_y <= 0:
            container.anchor(False)
            container.scroll_home(animate=False, immediate=True, force=True)
    elif container.scroll_y < 0:
        container.scroll_home(animate=False, immediate=True, force=True)
    # Resync the scrollbar thumb: watch_scroll_y skips the update while
    # the scrollbar is hidden (or when the compositor wrote scroll_y via
    # set_reactive), so a stale position survives until the scrollbar
    # reappears — rendering as "scrolled to bottom" at the top.
    scrollbar = getattr(container, "vertical_scrollbar", None)
    if scrollbar is not None and scrollbar.position != container.scroll_y:
        scrollbar.position = container.scroll_y


def _session_auto_approve_decisions(action_requests: list) -> list[dict]:
    """TUI session "approve all": an explicit human opt-in, so blanket-approve
    everything (dangerous set included), matching the Rich CLI and channel."""
    return [{"type": "approve"} for _ in action_requests]


def run_textual_interactive(
    *,
    show_thinking: bool,
    channel_send_thinking: bool = True,
    dirs: SessionDirs,
    mode: str | None,
    model: str | None,
    provider: str | None,
    run_name: str | None,
    thread_id: str | None,
    load_agent: Callable[..., Any],
    create_run_dir: Callable[[Workspace, str | None], Path],
    config: Any | None = None,
    async_runtime: AsyncRuntime | None = None,
) -> None:
    """Run full-screen Textual interactive chat loop.

    ``dirs`` holds the session's workspace (skills, experts, memory) and, in
    ``--mode=run``, the run folder the agent works in; ``/new`` then moves
    to a fresh run folder from ``create_run_dir``.
    """
    if config is None:
        from ..config import get_effective_config

        config = get_effective_config()

    # One frontend event sink for the whole TUI session — injected into the
    # agent's middleware (write side) and the local gateway's streaming path
    # (read side). The fallback-notice display is bound to the App's
    # _append_system once the App exists (on_mount); tool-selection needs no
    # display hook (its widget is mounted from the stream event).
    from ..config import GatewaySurface, resolve_gateway_backend
    from ..stream.sink import SessionEventSink

    gateway_backend = resolve_gateway_backend(config, GatewaySurface.TUI)

    event_sink = SessionEventSink()
    runtime_gateways = create_runtime_gateways_for_config(
        config, backend=gateway_backend, events=event_sink
    )
    graph_gateway = runtime_gateways.graph_gateway

    try:
        from textual.app import App, ComposeResult
        from textual.binding import Binding
        from textual.containers import Container, Horizontal, VerticalScroll
        from textual.css.query import NoMatches
        from textual.events import Event, Key, MouseUp, Paste
        from textual.widget import Widget
        from textual.widgets import Static

        from .clipboard import copy_selection_to_clipboard, get_clipboard_text
        from .widgets import (
            AssistantMessage,
            ChatScreen,
            CompactingWidget,
            LoadingWidget,
            MCPLoaderWidget,
            PanelWidget,
            SubAgentWidget,
            SummarizationWidget,
            SystemMessage,
            ThinkingWidget,
            TodoWidget,
            ToolCallWidget,
            UsageWidget,
            UserMessage,
        )
        from .widgets.chat_input import ChatTextArea
    except Exception as e:  # pragma: no cover - runtime fallback path
        raise RuntimeError(
            "Textual TUI backend requires 'textual'. Run: pip install textual"
        ) from e

    class EvoTextualInteractiveApp(App[None]):  # type: ignore[type-arg]
        """Deep-Agents-style full-screen TUI with independent widget rendering."""

        @property
        def supports_interactive(self) -> bool:
            return True

        CSS = (
            """
        Screen {
            layout: vertical;
            background: #16161a;
            color: #d1d5db;
        }
        #chat {
            height: 1fr;
            padding: 1 2;
            background: #16161a;
        }
        #welcome {
            height: auto;
            margin-bottom: 1;
        }
        #input-shell {
            height: auto;
            padding: 0 2 0 2;
            background: #16161a;
        }
        #input-row {
            height: auto;
            min-height: 3;
            max-height: 10;
            border: solid #0284c7;
            border-title-color: $warning;
            background: #1e1f26;
            padding: 0 1;
        }
        #input-cursor {
            width: 2;
            content-align: center middle;
            color: #0284c7;
            text-style: bold;
        }
        #prompt {
            width: 1fr;
            min-height: 1;
            max-height: 8;
            border: none;
            background: transparent;
            color: #e5e7eb;
        }
        #prompt:focus {
            border: none;
        }
        #queued-message {
            display: none;
            height: auto;
            background: #1e1f26;
            padding: 0 2;
            color: #9ca3af;
            text-wrap: nowrap;
            text-overflow: ellipsis;
        }
        """
            + _COMPLETIONS_CSS
            + """
        #status {
            height: 1;
            min-height: 1;
            background: #171a20;
            color: #cbd5e1;
            padding: 0 1;
        }
        """
        )
        BINDINGS: ClassVar[list[Binding]] = [
            Binding("ctrl+c", "request_quit", "Quit", show=False, priority=True),
            Binding("ctrl+v", "paste_clipboard", "Paste", show=False),
            Binding("tab", "tab_complete", show=False, priority=True),
            Binding("up", "edit_queued", show=False, priority=True),
            Binding("down", "down_delegate", show=False, priority=True),
            Binding("escape", "cancel_queued", show=False, priority=True),
        ]

        def __init__(
            self,
            *,
            thread_id_value: str,
            dirs: SessionDirs,
            checkpointer: Any,
            runtime_gateways: RuntimeGateways,
            channel_send_thinking_value: bool = True,
            resumed: bool = False,
            resume_warning: str = "",
        ) -> None:
            super().__init__()
            self._progress_tracker = MCPProgressTracker()
            self._agent_loader = BackgroundAgentLoader(
                load_agent,
                on_progress=self._on_mcp_progress,
                on_success=self._on_agent_load_success,
                on_failure=self._on_agent_load_failure,
            )
            self._mcp_loader_widget: Any = None
            self._conversation_tid = thread_id_value
            self._dirs = dirs
            self._checkpointer = checkpointer
            self._runtime_gateways = runtime_gateways
            self._channel_send_thinking = channel_send_thinking_value
            self._resumed = resumed
            self._resume_warning = resume_warning
            self._channel_timer: Any = None
            self._channel_start_task: asyncio.Task[None] | None = None
            self._channel_start_results: list[tuple[str, bool, str]] = []
            self._channel_start_stop = threading.Event()
            self._channel_autostart_done = False
            self._busy = False
            self._notification_consuming: bool = (
                False  # prevent overlapping consume coroutines
            )
            self._idle_reader_inflight: bool = (
                False  # prevent overlapping throttled idle state reads
            )
            # At most one channel message is off the queue and not yet started:
            # scheduled by the poll, or held because the app was taken before
            # its turn began. A held message goes before the queue.
            self._channel_turn_scheduled = False
            self._held_channel_msg: ChannelMessage | None = None
            self._run_task: Any = None  # asyncio.Task for the current turn
            self._channel_cancel_scope: str | None = None
            self._stop_channel_prompt: Callable[[], None] | None = None
            self._queued_messages: list[
                str
            ] = []  # queued messages to send after current turn
            # Status-bar badge per thread: which acceptance checklists it holds.
            self._rubric_badges: dict[str, str | None] = {}
            self._comp_items: list = []
            self._comp_index: int = -1
            self._comp_last_height: int = 0
            self._comp_base: str = ""
            self._hitl_auto_approve: bool = False
            self._approval_future: asyncio.Future | None = None
            self._approval_timed_out = False
            self._ask_user_future: asyncio.Future | None = None
            self._last_typed = float("-inf")
            self._picker_future: asyncio.Future | None = None
            self._browser_future: asyncio.Future | None = None
            self._mcp_browser_future: asyncio.Future | None = None
            self._model_picker_future: asyncio.Future | None = None
            self._history_suggester = HistorySuggester(DATA_DIR / "history")
            self._history_index: int = -1  # -1 = not browsing history
            self._history_saved_input: str = ""  # saved current input before browsing
            self._background_tasks: set[asyncio.Task] = set()
            # Token of the slash command that owns the app; Ctrl+C clears
            # it, and a command that lost it starts nothing when it ends.
            self._active_command: object | None = None
            # The token of a command that is waiting for the agent to load.
            self._command_awaiting_agent: object | None = None
            from ..commands.base import ChannelRuntime

            self._channel_runtime = ChannelRuntime()
            self._quit_pending: bool = False
            self._exiting: bool = False
            self._current_model: str | None = model
            self._current_provider: str | None = provider
            self._status_started_at = datetime.now()
            self._status_base_snapshot = make_empty_status_snapshot(self._current_model)
            self._status_snapshot = self._status_base_snapshot
            self._status_streaming_text = ""
            self._status_last_input_tokens: int | None = None
            self._status_phase: ResearchPhase = ResearchPhase.IDLE
            self._turn_started_at: datetime | None = None
            self._compacting_widget: CompactingWidget | None = None
            self._chat_following: bool = True
            self._new_content_below: bool = False
            # The size of a pinned chat when its content came to fit.
            self._pinned_size: Any = None

        # ── Background agent / MCP loading ───────────────────

        def _on_mcp_progress(self, event: str, server: str, detail: str) -> None:
            """Bridge worker-thread progress events to the Textual loop."""
            if event not in {"start", "success", "error"}:
                return
            try:
                self.call_from_thread(self._apply_mcp_progress, event, server, detail)
            except Exception:
                pass

        def _apply_mcp_progress(self, event: str, server: str, detail: str) -> None:
            """Update tracker + widget on the Textual thread."""
            state = self._progress_tracker.record(event, server, detail)
            if state is None:
                return
            widget = self._mcp_loader_widget
            if widget is None or widget.dismissed:
                self._mcp_loader_widget = None
                return
            widget.update_server(server, state, detail)

        def _on_agent_load_success(self, agent: Any) -> None:
            if _channels_is_running():
                self._channel_runtime.bind(agent, self._conversation_tid)
            self._finish_loader_widget()
            self._render_status()
            # The start-up refresh ran without an agent: read the thread's
            # checklists now that state can be read (the badge only; a turn
            # may already be building the rest of the status bar).
            task = asyncio.ensure_future(self._refresh_rubric_badge())
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
            self._schedule_channel_start()

        def _on_agent_load_failure(self, exc: BaseException) -> None:
            self._append_system(f"Agent failed to load: {exc}", style="red")
            self._finish_loader_widget()

        def _start_background_agent_load(self, dirs: SessionDirs) -> None:
            self._progress_tracker.prime()
            self._mount_mcp_loader_widget()
            self._agent_loader.start(
                workspace=dirs.workspace,
                work_dir=str(dirs.work_dir),
                checkpointer=self._checkpointer,
                events=self._runtime_gateways.graph_gateway.events,
            )

        def _mount_mcp_loader_widget(self) -> None:
            if not self._progress_tracker.progress:
                return
            if self._mcp_loader_widget is not None:
                try:
                    self._mcp_loader_widget.remove()
                except Exception:
                    pass
                self._mcp_loader_widget = None
            widget = MCPLoaderWidget(list(self._progress_tracker.progress.keys()))
            try:
                shell = self.query_one("#input-shell", Container)
                children = list(shell.children)
                if children:
                    shell.mount(widget, before=children[0])
                else:
                    shell.mount(widget)
            except Exception:
                # Compose hasn't happened yet — the mount will be retried
                # from ``on_mount`` once the DOM is ready.
                return
            self._mcp_loader_widget = widget

        def _finish_loader_widget(self) -> None:
            """Call ``mark_finished`` and clear the ref if self-dismissed."""
            widget = self._mcp_loader_widget
            if widget is None:
                return
            try:
                widget.mark_finished()
            except Exception:
                pass
            if widget.dismissed:
                self._mcp_loader_widget = None

        async def _await_agent_ready(self) -> CompiledStateGraph:
            """Await the agent load, auto-retrying on cold-start or failure."""
            if self._agent_loader.needs_restart:
                self._start_background_agent_load(self._dirs)
            return await self._agent_loader.await_ready()

        def _graph_gateway(self) -> GraphGateway:
            return self._runtime_gateways.graph_gateway

        # ── CommandUI implementation ─────────────────────────

        def append_system(self, text: str, style: str = "dim") -> None:
            self._append_system(text, style)

        def mount_renderable(self, renderable: Any) -> None:
            self._mount_renderable(renderable)

        async def start_compacting_indicator(self) -> None:
            await self._start_compacting_indicator()

        async def stop_compacting_indicator(self) -> None:
            await self._stop_compacting_indicator()

        async def wait_for_thread_pick(
            self, threads: list[dict], current_thread: str, title: str
        ) -> str | None:
            from .widgets.thread_selector import ThreadPickerWidget

            container = self.query_one("#chat", VerticalScroll)
            picker = ThreadPickerWidget(
                threads,
                current_thread=current_thread,
                title=title,
            )
            await container.mount(picker)
            self._anchor_chat(container)
            picker.focus()

            return await self._wait_for_thread_pick(picker)

        async def wait_for_skill_browse(
            self, index: list[dict], installed_names: set[str], pre_filter_tag: str
        ) -> list[str] | None:
            from .widgets.skill_browser import SkillBrowserWidget

            container = self.query_one("#chat", VerticalScroll)
            browser = SkillBrowserWidget(
                index,
                installed_names,
                pre_filter_tag=pre_filter_tag,
            )
            await container.mount(browser)
            self._anchor_chat(container)
            browser.focus()

            return await self._wait_for_skill_browse(browser)

        async def wait_for_mcp_browse(
            self, servers: list, installed_names: set[str], pre_filter_tag: str
        ) -> list | None:
            from .widgets.mcp_browser import MCPBrowserWidget

            container = self.query_one("#chat", VerticalScroll)
            browser = MCPBrowserWidget(
                servers,
                installed_names,
                pre_filter_tag=pre_filter_tag,
            )
            await container.mount(browser)
            self._anchor_chat(container)
            browser.focus()

            return await self._wait_for_mcp_browse(browser)

        async def wait_for_model_pick(
            self,
            entries: list[tuple[str, str, str]],
            current_model: str | None,
            current_provider: str | None,
        ) -> tuple[str, str] | None:
            from .widgets.model_picker import ModelPickerWidget

            container = self.query_one("#chat", VerticalScroll)
            picker = ModelPickerWidget(
                entries,
                current_model=current_model,
                current_provider=current_provider,
            )
            await container.mount(picker)
            self._anchor_chat(container)
            picker.focus()

            return await self._wait_for_model_pick(picker)

        def clear_chat(self) -> None:
            container = self.query_one("#chat", VerticalScroll)
            welcome = self.query_one("#welcome", Static)
            for child in list(container.children):
                if child is not welcome:
                    child.remove()
            # Issue #301: unconditionally release the anchor and pin to the
            # top after wiping. The children removed above are laid out
            # asynchronously, so a ``max_scroll_y`` check at this moment is
            # stale — relying on it (via ``_anchor_chat``) can re-engage the
            # anchor and let Textual's compositor push ``scroll_y`` negative
            # once the new (smaller) content lays out. Always reset.
            self._release_anchor_and_pin_top(container)
            self._pinned_size = None
            self._chat_following = True
            self._new_content_below = False

        def request_quit(self) -> None:
            self.action_request_quit()

        async def _sync_server_to(self, dirs: SessionDirs, *, message: str) -> bool:
            """Register *dirs*' project with the background agent server
            before switching.

            Runs ``_register_or_keep_session`` behind a live timer widget
            (like /compact) showing *message*, so the Textual event loop keeps
            refreshing the UI during the wait (a start, then the project's
            registration).

            Raises ``ServerUnusableError`` when the server cannot be used for
            *dirs*, so the caller leaves the session as
            it is and command UIs (including channels) report the failure.
            Returns False when the server does not serve the project: the session can
            continue locally, but background work may be unavailable.
            """
            from .commands import _register_or_keep_session
            from .widgets.workspace_sync_widget import WorkspaceSyncWidget

            if dirs.workspace == self._dirs.workspace:
                return True
            sync_widget = WorkspaceSyncWidget(message)
            container = self.query_one("#chat", VerticalScroll)
            await container.mount(sync_widget)
            container.scroll_end(animate=False)
            try:
                return await _register_or_keep_session(
                    config,
                    target=dirs,
                    current=self._dirs,
                    backend=gateway_backend,
                )
            finally:
                await sync_widget.cleanup()

        async def start_new_session(self) -> None:
            # ``--mode=run`` starts every session in a fresh run folder of the
            # current workspace; daemon mode works in its root.
            ws = self._dirs.workspace
            new_dirs = SessionDirs(
                ws, create_run_dir(ws, run_name) if mode == "run" else None
            )

            # Clear all widgets except #welcome
            self.clear_chat()

            _ch_mod.forget_channel_origin(self._conversation_tid)
            self._dirs = new_dirs
            self._conversation_tid = (
                await self._runtime_gateways.graph_gateway.create_thread(
                    GraphTarget(**self._dirs.metadata())
                )
            )
            # Background reload: next user message awaits it.
            self._start_background_agent_load(self._dirs)
            self._status_started_at = datetime.now()
            self._status_base_snapshot = make_empty_status_snapshot(self._current_model)
            self._status_snapshot = self._status_base_snapshot
            self._status_streaming_text = ""
            self._status_last_input_tokens = None
            self._render_welcome()
            self._render_status()
            refresh_task = asyncio.create_task(self._refresh_status_snapshot())
            self._background_tasks.add(refresh_task)
            refresh_task.add_done_callback(self._background_tasks.discard)
            self.append_system(f"New session: {self._conversation_tid}", style="green")
            self._append_pending_skill_proposals_notice()

        async def handle_session_resume(
            self, thread_id: str, dirs: SessionDirs | None = None
        ) -> None:
            if dirs is not None:
                # ``self._dirs`` changes only after the sync succeeds, so a
                # refused sync leaves the session in its current folders.
                if not await self._sync_server_to(
                    dirs,
                    message="Registering the resumed project with the background agent server",
                ):
                    self.append_system(
                        "The background agent server is unavailable for this "
                        "project; resumed the session, but async subagents and EvoMemory workers "
                        "may be unavailable.",
                        style="yellow",
                    )
                self._dirs = dirs
                _ch_mod._set_channels_media_dir(dirs.workspace.media_dir)

            if thread_id != self._conversation_tid:
                # Only drop the origin on a real thread change — resuming the
                # already-active thread must keep its live origin so a later
                # async-notifier turn still forwards to the channel.
                _ch_mod.forget_channel_origin(self._conversation_tid)
            self._conversation_tid = thread_id
            # Background reload: history renders immediately; next turn awaits.
            self._start_background_agent_load(self._dirs)
            self._status_started_at = datetime.now()
            self._status_base_snapshot = make_empty_status_snapshot(self._current_model)
            self._status_snapshot = self._status_base_snapshot
            self._status_streaming_text = ""
            self._status_last_input_tokens = None
            self._render_welcome()
            await self._refresh_status_snapshot()
            self._render_status()
            self.append_system(f"Resumed session: {thread_id}", style="green")
            await self._render_history(thread_id)
            self._append_pending_skill_proposals_notice()

        async def flush(self) -> None:
            """No-op for TUI, messages are already delivered incrementally."""
            pass

        # ── Layout ─────────────────────────────────────────────

        def get_default_screen(self) -> ChatScreen:
            return ChatScreen()

        def compose(self) -> ComposeResult:
            with VerticalScroll(id="chat"):
                yield Static("", id="welcome")
                # Widgets are mounted directly here by _stream_with_widgets,
                # _append_system, _mount_renderable, etc.

            with Container(id="input-shell"):
                yield Static("", id="queued-message")
                yield Static("", id="completions")
                with Horizontal(id="input-row"):
                    yield Static(">", id="input-cursor")
                    yield ChatTextArea(
                        placeholder="Type message (/ for commands)",
                        id="prompt",
                    )

            yield Static("", id="status")

        def on_mount(self) -> None:
            # Bind the session sink's fallback-notice display so model-fallback
            # messages appear as SystemMessage widgets in the chat container.
            # ``event_sink`` is the concrete SessionEventSink created by the
            # enclosing factory — the same instance the gateway carries.
            event_sink.set_fallback_display(
                lambda text, style: self._append_system(text, style)
            )

            chat = self.query_one("#chat", VerticalScroll)
            self.watch(chat, "show_vertical_scrollbar", self._on_chat_overflow)

            self._render_welcome()
            self._render_status()
            self.set_interval(1.0, self._render_status)
            # Kick off agent construction in the background so the TUI
            # appears instantly; MCP progress shows up in the status bar.
            if self._agent_loader.agent is None and self._agent_loader.task is None:
                self._start_background_agent_load(self._dirs)
            refresh_task = asyncio.create_task(self._refresh_status_snapshot())
            self._background_tasks.add(refresh_task)
            refresh_task.add_done_callback(self._background_tasks.discard)
            prompt = self.query_one("#prompt", ChatTextArea)
            prompt.before_submit = self._handle_completion_enter
            prompt.focus()
            # Show resume status
            if self._resume_warning:
                self._append_system(self._resume_warning, style="yellow")
                self._append_pending_skill_proposals_notice()
            elif self._resumed:
                self._append_system(
                    f"Resumed session: {self._conversation_tid}",
                    style="green",
                )
                self.call_later(
                    lambda: asyncio.ensure_future(
                        self._render_history_then_pending_notice(self._conversation_tid)
                    )
                )
            else:
                self._append_pending_skill_proposals_notice()
            # Startup notifications
            self.notify(
                "EvoScientist is your research buddy.\n"
                "Tell it about your taste before cooking some meal!",
                severity="warning",
                timeout=10,
            )
            self.run_worker(
                self._check_for_updates, exclusive=True, group="update-check"
            )
            self.run_worker(
                self._check_agent_shell, exclusive=True, group="agent-shell"
            )

            # Poll queues once the initial agent load has settled.
            async def _deferred_start_channels():
                """Start queue polling when the initial load settles."""
                try:
                    await self._await_agent_ready()
                except Exception:
                    _channel_logger.debug(
                        "Skipping channel auto-start because agent load failed",
                        exc_info=True,
                    )
                finally:
                    if (
                        not self._exiting
                        and not self._channel_start_stop.is_set()
                        and self._channel_timer is None
                    ):
                        self._channel_timer = self.set_interval(
                            0.1,
                            self._poll_channel_queue,
                        )

            ch_task = asyncio.create_task(_deferred_start_channels())
            self._background_tasks.add(ch_task)
            ch_task.add_done_callback(self._background_tasks.discard)

        def on_resize(self, event: Any) -> None:
            """Re-window the completion popup for the new terminal height."""
            try:
                comp_widget = self.query_one("#completions", Static)
            except Exception:
                return
            if comp_widget.display and self._comp_items:
                # Deferred: this handler can run before the base App
                # handler updates self.size with the new dimensions.
                self.call_after_refresh(self._render_completions)

        # ── Update check ──────────────────────────────────────

        async def _check_for_updates(self) -> None:
            """Check PyPI for a newer EvoScientist version and notify."""
            try:
                from ..update_check import _installed_version, is_update_available

                available, latest = await asyncio.to_thread(is_update_available)
                if available:
                    current = _installed_version()
                    self.notify(
                        f"Update available: v{latest} (current: v{current}).\n"
                        "Run: EvoSci update",
                        severity="information",
                        timeout=15,
                    )
            except Exception:
                _channel_logger.debug("Background update check failed", exc_info=True)

        async def _check_agent_shell(self) -> None:
            """Notify the notices from :func:`_agent_shell_notices`."""
            try:
                notices = await asyncio.to_thread(_agent_shell_notices, gateway_backend)
                for message in notices:
                    # Paths may contain "[", which markup would eat.
                    self.notify(message, severity="warning", timeout=20, markup=False)
            except Exception:
                _channel_logger.debug("Agent shell check failed", exc_info=True)

        # ── Channel integration ────────────────────────────────

        def _schedule_channel_start(self) -> None:
            """Start channels in the background for a newly available agent."""
            if self._exiting or self._channel_start_stop.is_set():
                return
            if (
                self._channel_start_task is not None
                and not self._channel_start_task.done()
            ):
                return
            task = asyncio.create_task(self._start_channels())
            self._channel_start_task = task
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

        async def _start_channels(self) -> None:
            """Auto-start channels if enabled in config."""
            # Once per session, and only after an agent exists. The flag
            # flips before the attempt, so a failed start is not retried
            # and /channel stop is not undone by /new, /resume, or /model.
            if self._channel_autostart_done:
                return
            try:
                if self._exiting or self._agent_loader.agent is None:
                    return
                self._channel_autostart_done = True
                from ..config import load_config

                cfg = await asyncio.to_thread(load_config)
                if cfg and cfg.channel_enabled and not _channels_is_running():
                    results = await _auto_start_channel_in_worker(
                        self._agent_loader.agent,
                        self._conversation_tid,
                        cfg,
                        media_dir=self._dirs.workspace.media_dir,
                        send_thinking=self._channel_send_thinking,
                        runtime=self._channel_runtime,
                        stop_requested=self._channel_start_stop,
                    )
                    if self._exiting:
                        return
                    current_agent = self._agent_loader.agent
                    if current_agent is not None and _channels_is_running():
                        self._channel_runtime.bind(
                            current_agent,
                            self._conversation_tid,
                        )
                    self._channel_start_results = results
                    self._render_welcome()
            except asyncio.CancelledError:
                self._channel_start_stop.set()
                raise
            except Exception as e:
                _channel_logger.debug(f"Channel auto-start failed: {e}")

        def _poll_channel_queue(self) -> None:
            """Poll the channel + notification queues (every 100ms)."""
            if self._channel_turn_scheduled:
                # That turn has not started yet: nothing goes before it.
                return
            # A held message goes first. While the app is taken nothing comes
            # off the queue, so the messages on it keep their order.
            msg = self._held_channel_msg
            if msg is None and not self._busy:
                try:
                    msg = _message_queue.get_nowait()
                except queue.Empty:
                    msg = None
            if msg is not None:
                if self._busy:
                    return
                self._held_channel_msg = None
                self._channel_turn_scheduled = True
                self.call_later(self._start_channel_turn, msg)
                return

            # Throttled idle state read so a completion surfaces while the user
            # sits idle; the next tick's has_pending check drains what it
            # enqueues. Guarded so overlapping ticks don't stack reads.
            if not self._busy and not self._idle_reader_inflight:
                self._idle_reader_inflight = True
                self.call_later(
                    lambda: asyncio.ensure_future(self._idle_reader_tick_tui())
                )

            # Notification path (only when idle, NOT already consuming, and with
            # the agent loaded, so a notifier turn does not restart a cancelled load).
            # _notification_consuming is set synchronously at the schedule point
            # so that the next poll tick cannot schedule a second consumer before
            # the first one has a chance to run (fixes overlapping-turn bug).
            if (
                has_pending_notifications(self._conversation_tid)
                and not self._busy
                and not self._notification_consuming
                and self._agent_loader.agent is not None
            ):
                self._notification_consuming = True
                self.call_later(
                    lambda: asyncio.ensure_future(self._consume_notifications_tui())
                )

        def _start_channel_turn(self, msg: ChannelMessage) -> None:
            # Returning the task would make Textual await it on the message pump.
            task = asyncio.create_task(self._process_channel_message(msg))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

        async def _consume_notifications_tui(self) -> None:
            """Drain the notification queue and inject a synthetic agent turn.

            Wraps the consume call in a swallowing try/except (Fix #4) so an
            exception inside dedup/inject doesn't bubble out of the
            ``asyncio.ensure_future(...)`` scheduled by ``_poll_channel_queue``
            and silently kill notification + channel dispatch.
            """
            target_tid = self._conversation_tid

            async def _read_bg_processes() -> dict[str, dict] | None:
                return await read_bg_processes_from_gateway(
                    self._graph_gateway(),
                    GraphTarget(
                        local_graph=self._agent_loader.agent,
                        **self._dirs.metadata(),
                    ),
                    target_tid,
                )

            try:
                if self._busy:
                    # The poll found the app free, but input handled since then
                    # took it. The notifications stay queued for a later poll.
                    return
                try:
                    await consume_notifications(
                        run_message=partial(
                            self._inject_notification_tui, target_thread_id=target_tid
                        ),
                        read_async_tasks_state=lambda: self._read_async_tasks_tui(
                            target_tid
                        ),
                        current_thread_id=target_tid,
                        read_bg_processes_state=_read_bg_processes,
                    )
                except Exception:
                    import logging

                    logging.getLogger(__name__).warning(
                        "async-notifier consume failed (TUI)", exc_info=True
                    )
            finally:
                # Clear the guard flag regardless of success or exception so
                # future notifications can schedule a new consume coroutine.
                self._notification_consuming = False

        async def _idle_reader_tick_tui(self) -> None:
            """Throttled idle-tick state reader (preserves idle auto-notify).

            Best-effort: an exception here must not bubble out of the
            ``asyncio.ensure_future(...)`` scheduled by ``_poll_channel_queue``
            or it would silently kill the poller.
            """
            try:
                agent = self._agent_loader.agent
                tid = self._conversation_tid
                if agent is not None and tid:
                    target = GraphTarget(
                        local_graph=agent,
                        **self._dirs.metadata(),
                    )
                    await enqueue_completions_from_state_throttled(
                        self._graph_gateway(), target, tid
                    )
                    await enqueue_bg_process_completions_from_state_throttled(
                        self._graph_gateway(), target, tid
                    )
            except Exception:
                import logging

                logging.getLogger(__name__).warning(
                    "async-notifier idle reader failed (TUI)", exc_info=True
                )
            finally:
                self._idle_reader_inflight = False

        async def _inject_notification_tui(
            self,
            text: str,
            notifs: list,
            *,
            target_thread_id: str | None = None,
            bg_processes: dict[str, dict] | None = None,
            notified_async_runs: dict[str, str] | None = None,
        ) -> None:
            """Run a synthetic user turn for the batched async-task notification.

            Renders one compact tool-result-style line per task (matching the
            Rich CLI aesthetic) instead of a single breadcrumb. The LLM still
            receives the full ``format_batch_message`` text; only the visual
            representation changes.

            Args:
                text: Full structured LLM message from ``format_batch_message``.
                notifs: Survivor notification list for per-task visual rendering.
                target_thread_id: Pinned thread id for the synthetic turn —
                    forwarded to ``_run_turn`` so a mid-consume ``/new`` cannot
                    misroute the notification into a different thread.
            """
            from EvoScientist.cli.async_notifier import format_notification_lines

            # A thread still busy with an earlier run would refuse the turn,
            # and input handled during the awaits so far may have taken the
            # app: keep the notifications for a later poll. Nothing below
            # awaits before ``_own_app``.
            if (
                not await self._graph_gateway().wait_until_idle(
                    GraphTarget(**self._dirs.metadata()),
                    target_thread_id or self._conversation_tid,
                    timeout=0,
                )
                or self._busy
            ):
                for notification in notifs:
                    enqueue_task_notification(notification)
                return

            for line_text, line_style in format_notification_lines(notifs):
                self._append_system(line_text, style=line_style)
            # Fire-and-forget the turn as an INDEPENDENT task — matches the
            # keyboard input path (line ~2113). Queue-triggered turns that
            # `await _run_turn` from inside a nested call_later chain don't
            # get viewport-follow during streaming (only after completion).
            effective_tid = target_thread_id or self._conversation_tid
            from ..stream.display import is_stream_cancel_requested

            sent = False
            stopped = False
            refused = False

            def mark_sent() -> None:
                nonlocal sent
                sent = True

            def mark_refused() -> None:
                nonlocal refused
                refused = True

            async def _run_and_publish() -> None:
                nonlocal stopped
                response = await self._run_turn(
                    text,
                    skip_user_message=True,
                    resolve_mentions=False,
                    thread_id_override=target_thread_id,
                    # A notifier turn only finishes a grading the thread deferred.
                    rubric_mode="followup",
                    on_request_sent=mark_sent,
                    on_request_refused=mark_refused,
                    bg_processes=bg_processes,
                    notified_async_runs=notified_async_runs,
                    chat=_ch_mod.channel_origin_message(effective_tid),
                )
                # Read here, not in the done-callback: a turn started from the
                # queue clears the stop flag before that callback runs.
                stopped = is_stream_cancel_requested()
                if refused:
                    # Retried with the requeued batch; the answer comes then.
                    return
                if sent and stopped:
                    response = response or "Interrupted by user"
                if _ch_mod.publish_to_channel_origin(effective_tid, response or ""):
                    # Mirror a normal channel turn's closing "Replied to" line
                    # so the forwarded notification reads as terminated.
                    _origin = _ch_mod.get_channel_origin(effective_tid)
                    if _origin is not None:
                        self._append_system(
                            f"[{_origin.channel_type}: Replied to "
                            f"{_origin.sender or _origin.chat_id}]",
                            style="dim",
                        )

            # Taken in this step, so the next poll tick does not re-enter.
            self._own_app(_run_and_publish())

            def finish_notification_turn(task: asyncio.Future) -> None:
                if refused or (not sent and (task.cancelled() or stopped)):
                    for notification in notifs:
                        enqueue_task_notification(notification)
                else:
                    # Starting the stream does not guarantee the input committed.
                    release_async_notification_reservations(
                        notified_async_runs, effective_tid
                    )

            self._run_task.add_done_callback(finish_notification_turn)

        async def _read_async_tasks_tui(self, target_thread_id: str) -> AsyncTasksState:
            """Read async_tasks from agent state for dedup, against a frozen tid.

            ``target_thread_id`` is captured by ``_consume_notifications_tui`` at
            the start of the consume call so a mid-consume thread switch cannot
            make us read the wrong thread's state.
            """
            try:
                registry = await read_async_tasks_from_gateway(
                    self._graph_gateway(),
                    GraphTarget(
                        local_graph=self._agent_loader.agent,
                        **self._dirs.metadata(),
                    ),
                    target_thread_id,
                )
                return registry or {}
            except Exception:
                return {}

        async def _on_channel_cmd_completed(
            self,
            ctx: CommandContext,
            original_agent: Any,
            cmd: Command,
        ) -> None:
            await _sync_tui_command_completion(self, ctx, original_agent, cmd)

        # ── Widget helpers ─────────────────────────────────────

        def _anchor_chat(self, container: VerticalScroll | None = None) -> None:
            """Re-engage the scroll anchor so the viewport pins to the bottom.

            Only engages the anchor when the chat content actually overflows
            the viewport. Textual's compositor (see ``textual._compositor``)
            recomputes ``scroll_y`` for anchored widgets via ``set_reactive``
            — which bypasses the validator — so when anchored content is
            shorter than the viewport, ``scroll_y`` goes negative and the
            welcome banner drops below the visible region (issue #301).
            When content fits, we instead release any prior anchor and pin
            the viewport to the top.
            """
            if container is None:
                container = self.query_one("#chat", VerticalScroll)
            if container.max_scroll_y > 0:
                container.anchor()
            else:
                self._release_anchor_and_pin_top(container)

        def _on_chat_overflow(self, overflows: bool) -> None:
            """Unpin a chat while it fits, until another window size makes it overflow."""
            chat = self.query_one("#chat", VerticalScroll)
            size = chat.container_size
            if not overflows:
                self._pinned_size = size if chat.is_anchored else None
                self._release_anchor_and_pin_top(chat)
            elif self._pinned_size not in (None, size):
                chat.anchor()

        def _release_anchor_and_pin_top(self, container: VerticalScroll) -> None:
            """Release any active anchor and force the viewport to the top.

            See ``_anchor_chat`` for why this is needed: Textual's compositor
            bypasses ``validate_scroll_y`` for anchored widgets, so a leftover
            anchor with content shorter than the viewport lets ``scroll_y``
            go negative and pushes the welcome banner out of view (issue #301).
            """
            container.anchor(False)
            # force=True: with content fitting, the scrollbar is hidden and
            # allow_vertical_scroll is False — unforced scroll_home no-ops.
            container.scroll_home(animate=False, immediate=True, force=True)

        def _append_system(self, text: str, style: str = "dim") -> None:
            """Mount a SystemMessage widget into #chat."""
            container = self.query_one("#chat", VerticalScroll)
            container.mount(SystemMessage(text, msg_style=style))

        def _mount_renderable(self, renderable: Any) -> None:
            """Mount a Rich renderable (e.g. Table) as a Static widget."""
            container = self.query_one("#chat", VerticalScroll)
            try:
                from .commands import CompactSummaryRenderable
                from .widgets.compact_summary_widget import CompactSummaryWidget
            except Exception:
                CompactSummaryRenderable = None  # type: ignore[assignment]

            if CompactSummaryRenderable is not None and isinstance(
                renderable, CompactSummaryRenderable
            ):
                container.mount(CompactSummaryWidget(renderable.summary_text))
            else:
                container.mount(Static(renderable))

        async def _start_compacting_indicator(self) -> None:
            """Show a transient timer widget while /compact is running."""
            await self._stop_compacting_indicator()
            container = self.query_one("#chat", VerticalScroll)
            widget = CompactingWidget()
            self._compacting_widget = widget
            await container.mount(widget)

        async def _stop_compacting_indicator(self) -> None:
            """Remove the transient /compact progress widget, if present."""
            widget = self._compacting_widget
            self._compacting_widget = None
            if widget is not None:
                try:
                    await widget.cleanup()
                except Exception:
                    try:
                        await widget.remove()
                    except Exception:
                        pass

        async def on_event(self, event: Event) -> None:
            # Every key counts, also one that only moves through the completions,
            # but not one that answers a dialog.
            if (
                isinstance(event, (Key, Paste))
                and self._approval_future is None
                and self._ask_user_future is None
            ):
                self._last_typed = time.monotonic()
            await super().on_event(event)

        async def _wait_for_typing_pause(self, dialog: str) -> None:
            """Hold *dialog* back while the user types: a key meant for the
            input would answer it."""
            row = self.query_one("#input-row")
            row.border_title = f"{dialog} is waiting. It opens when you stop typing."
            try:
                while time.monotonic() - self._last_typed < TYPING_PAUSE:
                    await asyncio.sleep(0.1)
            finally:
                row.border_title = None
            # The list would take the arrow keys, Tab and Escape from the dialog.
            self._hide_completions()

        async def _wait_for_approval(self, approval_widget) -> Any:
            """Wait for user to interact with an ApprovalWidget.

            Returns the ``ApprovalWidget.Decided`` message, or ``None`` when
            the wait ran out or Ctrl+C answered it (``action_request_quit``).
            ``_approval_timed_out`` tells the two apart: Ctrl+C on the widget
            is a refusal, a timeout is not.
            """
            self._approval_future = asyncio.get_running_loop().create_future()
            self._approval_timed_out = False
            # The widget has the keyboard, so it must be on screen.
            chat = self.query_one("#chat", VerticalScroll)
            self.call_after_refresh(chat.scroll_end, animate=False)
            try:
                return await asyncio.wait_for(
                    self._approval_future, timeout=_APPROVAL_WIDGET_TIMEOUT
                )
            except TimeoutError:
                self._approval_timed_out = True
                return None
            finally:
                self._approval_future = None

        def on_approval_widget_decided(self, event) -> None:  # type: ignore[override]
            """Handle ApprovalWidget.Decided message."""
            if self._approval_future and not self._approval_future.done():
                self._approval_future.set_result(event)

        async def _wait_for_ask_user(self, ask_w) -> dict:
            """Wait for the interactive ask_user widget to resolve via Future.

            Returns ``{"answers": [...], "status": "answered"}``
            or ``{"status": "cancelled"}``.
            """
            loop = asyncio.get_running_loop()
            self._ask_user_future = loop.create_future()
            ask_w.set_future(self._ask_user_future)

            try:
                result = await asyncio.wait_for(self._ask_user_future, timeout=300)
            except (TimeoutError, asyncio.CancelledError):
                ask_w.action_cancel()
                return {"status": "cancelled"}
            finally:
                self._ask_user_future = None

            if not isinstance(result, dict):
                return {"status": "cancelled"}

            result_type = result.get("type", "")
            if result_type == "answered":
                return {"answers": result.get("answers", []), "status": "answered"}
            return {"status": "cancelled"}

        async def _wait_for_thread_pick(
            self, picker_widget: ThreadPickerWidget
        ) -> str | None:
            """Wait for user to pick a thread from ThreadPickerWidget.

            Returns the selected thread_id, or ``None`` on cancel/timeout.
            """
            self._picker_future = asyncio.get_running_loop().create_future()
            try:
                return await asyncio.wait_for(self._picker_future, timeout=120)
            except (TimeoutError, asyncio.CancelledError):
                return None
            finally:
                self._picker_future = None
                try:
                    picker_widget.remove()
                except Exception:
                    pass
                self.query_one("#prompt", ChatTextArea).focus()

        def on_thread_picker_widget_picked(self, event) -> None:  # type: ignore[override]
            """Handle ThreadPickerWidget.Picked message."""
            if self._picker_future and not self._picker_future.done():
                self._picker_future.set_result(event.thread_id)

        def on_thread_picker_widget_cancelled(self, event) -> None:  # type: ignore[override]
            """Handle ThreadPickerWidget.Cancelled message."""
            if self._picker_future and not self._picker_future.done():
                self._picker_future.set_result(None)

        async def _wait_for_skill_browse(self, browser_widget) -> list[str] | None:
            """Wait for user to complete skill browsing.

            Returns list of install sources, or None on cancel/timeout.
            """
            self._browser_future = asyncio.get_running_loop().create_future()
            try:
                return await asyncio.wait_for(self._browser_future, timeout=300)
            except (TimeoutError, asyncio.CancelledError):
                return None
            finally:
                self._browser_future = None
                try:
                    browser_widget.remove()
                except Exception:
                    pass
                self.query_one("#prompt", ChatTextArea).focus()

        def on_skill_browser_widget_confirmed(self, event) -> None:  # type: ignore[override]
            """Handle SkillBrowserWidget.Confirmed message."""
            if self._browser_future and not self._browser_future.done():
                self._browser_future.set_result(event.install_sources)

        def on_skill_browser_widget_cancelled(self, event) -> None:  # type: ignore[override]
            """Handle SkillBrowserWidget.Cancelled message."""
            if self._browser_future and not self._browser_future.done():
                self._browser_future.set_result(None)

        # ── MCP browser ───────────────────────────────────────

        async def _wait_for_mcp_browse(self, browser_widget) -> list | None:
            """Wait for user to complete MCP server browsing."""
            self._mcp_browser_future = asyncio.get_running_loop().create_future()
            try:
                return await asyncio.wait_for(self._mcp_browser_future, timeout=300)
            except (TimeoutError, asyncio.CancelledError):
                return None
            finally:
                self._mcp_browser_future = None
                try:
                    browser_widget.remove()
                except Exception:
                    pass
                self.query_one("#prompt", ChatTextArea).focus()

        def on_mcpbrowser_widget_confirmed(self, event) -> None:  # type: ignore[override]
            """Handle MCPBrowserWidget.Confirmed message."""
            if self._mcp_browser_future and not self._mcp_browser_future.done():
                self._mcp_browser_future.set_result(event.entries)

        def on_mcpbrowser_widget_cancelled(self, event) -> None:  # type: ignore[override]
            """Handle MCPBrowserWidget.Cancelled message."""
            if self._mcp_browser_future and not self._mcp_browser_future.done():
                self._mcp_browser_future.set_result(None)

        async def _wait_for_model_pick(self, picker_widget) -> tuple[str, str] | None:
            """Wait for user to pick a model from ModelPickerWidget.

            Returns ``(name, provider)`` or ``None`` on cancel/timeout.
            """
            self._model_picker_future = asyncio.get_running_loop().create_future()
            try:
                return await asyncio.wait_for(self._model_picker_future, timeout=120)
            except (TimeoutError, asyncio.CancelledError):
                return None
            finally:
                self._model_picker_future = None
                try:
                    picker_widget.remove()
                except Exception:
                    _channel_logger.debug("model picker cleanup failed", exc_info=True)
                self.query_one("#prompt", ChatTextArea).focus()

        def on_model_picker_widget_picked(self, event) -> None:  # type: ignore[override]
            """Handle ModelPickerWidget.Picked message."""
            if self._model_picker_future and not self._model_picker_future.done():
                self._model_picker_future.set_result((event.name, event.provider))

        def on_model_picker_widget_cancelled(self, event) -> None:  # type: ignore[override]
            """Handle ModelPickerWidget.Cancelled message."""
            if self._model_picker_future and not self._model_picker_future.done():
                self._model_picker_future.set_result(None)

        # ── Streaming core ─────────────────────────────────────

        async def _stream_with_widgets(
            self,
            user_text: str,
            *,
            display_text: str | None = None,
            on_thinking_cb: Callable[[str], None] | None = None,
            on_todo_cb: Callable[[list[dict]], None] | None = None,
            on_media_cb: Callable[[str], None] | None = None,
            received_files: ReceivedFiles | None = None,
            skip_user_message: bool = False,
            file_warnings: list[str] | None = None,
            channel_hitl_fn: Callable[..., Any] | None = None,
            channel_ask_user_fn: Callable[[dict], dict] | None = None,
            cancel_scope: str | None = None,
            thread_id_override: str | None = None,
            rubric_mode: str | None = "thread",
            approve_all_at_start: bool = False,
            goal_request: dict[str, Any] | None = None,
            bg_processes: dict[str, dict] | None = None,
            notified_async_runs: dict[str, str] | None = None,
            on_request_sent: Callable[[], None] | None = None,
            on_request_refused: Callable[[], None] | None = None,
        ) -> str:
            """Stream agent events and mount widgets.  Returns response text.

            Shared by ``_run_turn`` (interactive) and
            ``_process_channel_message`` (channel).

            Args:
                display_text: Text to show in UserMessage widget. When
                    ``None`` (default), falls back to *user_text*.  This
                    allows callers to show the original user input while
                    sending the resolved (e.g. @file-expanded) text to
                    the agent.
                skip_user_message: If True, don't mount UserMessage (caller
                    already mounted it — e.g. channel messages with labels).
                approve_all_at_start: The channel this turn came from already
                    has an "approve all" grant in force.
                channel_hitl_fn: Optional channel-based HITL approval function.
                    When provided (channel messages), this is called instead
                    of mounting the ApprovalWidget. It receives
                    ``(action_requests, human_budget_exhausted=...)`` and
                    returns an :class:`ApprovalOutcome`.
                channel_ask_user_fn: Optional channel-based ask_user function.
                    When provided (channel messages), this is called instead
                    of mounting the AskUserWidget.
            """
            from ..EvoScientist import file_tool_routes
            from ..gateway.runtime import sandbox_dangerous_mode
            from ..stream.display import (
                forward_media_result,
                is_stream_cancel_requested,
                iter_with_stream_cancel,
            )

            container = self.query_one("#chat", VerticalScroll)
            self._chat_following = True
            self._new_content_below = False

            # 1. Mount user message + loading spinner
            if not skip_user_message:
                shown = display_text or user_text
                await container.mount(UserMessage(shown))
                if shown.lstrip().startswith("/"):
                    from ..commands.skill_slash import skill_slash_names
                    from ..message_meta import skill_label

                    for name in skill_slash_names(shown, self._dirs.workspace):
                        await container.mount(
                            SystemMessage(skill_label(name), msg_style="dim")
                        )
            # Mount file warnings after user message so they appear in the
            # correct position (between user input and model response).
            for w in file_warnings or []:
                self._append_system(f"⚠ {w}", style="yellow")
            # The wait runs before the spinner mounts, so an error or a stop
            # here has no spinner to leave behind.
            agent = await self._await_agent_ready()
            loading = LoadingWidget()
            await container.mount(loading)
            container.scroll_end(animate=False)

            # 2. Event-driven widget rendering
            state = StreamState()
            loading_removed = False
            thinking_w: ThinkingWidget | None = None
            summarization_w: SummarizationWidget | None = None
            todo_w: TodoWidget | None = None
            tool_widgets: dict[str, ToolCallWidget] = {}
            subagent_widgets: dict[str, SubAgentWidget] = {}
            # Sub-agents left running at a pause another agent raised, by ``task`` call.
            detached_boxes: dict[str, SubAgentWidget] = {}
            panel_widgets: dict[str, PanelWidget] = {}

            @dataclass
            class _ResponseDisplayState:
                assistant: AssistantMessage | None = None
                narration: AssistantMessage | None = None
                assistant_start: int = 0
                narrated_end: int = 0
                # Finished narration widgets with the response offset each
                # ends at, so a discarded attempt's narration can be removed.
                narration_log: list[tuple[int, AssistantMessage]] = field(
                    default_factory=list
                )

            response_display = _ResponseDisplayState()

            # Transient indicator widgets (auto-removed on state transitions)
            processing_w: Static | None = None  # "Analyzing results..."
            drafting_w: SystemMessage | None = None  # goal criteria being drafted

            # Tool collapsing (matches CLI MAX_VISIBLE_TOOLS)
            _MAX_VISIBLE_TOOLS = 4
            completed_tool_order: list[str] = []  # tool_ids in completion order
            collapse_summary_w: Static | None = None

            _thinking_sent = False
            _todo_sent = False
            _media_sent: set[str] = set()
            # Media paths resolve as the sandbox resolves them.
            _media_dangerous = on_media_cb is not None and sandbox_dangerous_mode(
                self._runtime_gateways.graph_gateway, config
            )
            _media_routes = file_tool_routes(self._dirs.workspace)
            _MIN_THINKING_LEN = 200

            metadata = build_metadata(self._dirs, self._current_model)
            response = ""

            async def _remove_w(w: Widget | None) -> None:
                """Safely remove a transient indicator widget."""
                if w is not None:
                    try:
                        await w.remove()
                    except Exception:
                        pass

            async def _restart_loading() -> None:
                """A fresh spinner at the end of the chat: work goes on.
                The caller has removed the previous one."""
                nonlocal loading, loading_removed
                loading = LoadingWidget()
                loading_removed = False
                await container.mount(loading)

            async def _mount_or_update_narration(text: str) -> None:
                """Show the current between-tool text segment inline."""
                content = text.strip()
                if not content:
                    return
                if response_display.narration is None:
                    response_display.narration = AssistantMessage(content)
                    await container.mount(response_display.narration)
                else:
                    response_display.narration._content = content
                    await response_display.narration.stop_stream()
                response_display.narrated_end = len(state.response_text)

            async def _convert_assistant_to_narration() -> None:
                """Turn a provisional answer into inline narration before a tool."""
                if response_display.assistant is None:
                    return
                content = response_display.assistant._content
                if content.strip():
                    narration = AssistantMessage(content.strip())
                    try:
                        await container.mount(
                            narration, before=response_display.assistant
                        )
                    except Exception:
                        await container.mount(narration)
                    response_display.narration_log.append(
                        (response_display.assistant_start + len(content), narration)
                    )
                    response_display.narrated_end = max(
                        response_display.narrated_end,
                        response_display.assistant_start + len(content),
                    )
                try:
                    await response_display.assistant.remove()
                except Exception:
                    pass
                response_display.assistant = None
                response_display.assistant_start = len(state.response_text)
                response_display.narration = None

            async def _preserve_active_narration() -> None:
                """Finalize inline narration without removing it from the transcript."""
                if response_display.narration is not None:
                    await response_display.narration.stop_stream()
                    response_display.narration_log.append(
                        (response_display.narrated_end, response_display.narration)
                    )
                    response_display.narration = None

            async def _mark_cancelled_response() -> str:
                previous_text = state.response_text or ""
                current, final_segment, final_text = _stopped_response_after_narration(
                    previous_text,
                    response_display.narrated_end,
                )

                state.response_text = final_text
                self._set_status_streaming_text(final_segment)

                await _preserve_active_narration()
                _expand_completed_tools()

                if response_display.assistant is None:
                    if final_segment:
                        response_display.assistant_start = len(final_text) - len(
                            final_segment
                        )
                        response_display.assistant = AssistantMessage(final_segment)
                        await container.mount(response_display.assistant)
                else:
                    if response_display.assistant._content != current:
                        response_display.assistant._content = final_segment
                        await response_display.assistant.stop_stream()
                    else:
                        suffix = final_segment[len(current) :]
                        if suffix:
                            await response_display.assistant.append_content(suffix)

                return final_text

            def _finalize_active_summarization() -> None:
                """Stop the active summary timer once the stream moves on."""
                if summarization_w is not None and summarization_w._is_active:
                    summarization_w.finalize()

            async def _collapse_completed_tools() -> None:
                """Hide older completed tool widgets; show summary line."""
                nonlocal collapse_summary_w
                completed = [
                    (tid, tool_widgets[tid])
                    for tid in completed_tool_order
                    if tid in tool_widgets
                ]
                n = len(completed)
                if n <= _MAX_VISIBLE_TOOLS:
                    if collapse_summary_w is not None:
                        collapse_summary_w.display = False
                    return

                to_hide = n - _MAX_VISIBLE_TOOLS
                ok_count = 0
                fail_count = 0
                for i, (_, tw) in enumerate(completed):
                    if i < to_hide:
                        tw.display = False
                        if tw._status == "success":
                            ok_count += 1
                        else:
                            fail_count += 1
                    else:
                        tw.display = True

                summary = Text()
                summary.append(f"\u2713 {ok_count} completed", style="dim green")
                if fail_count > 0:
                    summary.append(f" | {fail_count} failed", style="dim red")

                if collapse_summary_w is None:
                    collapse_summary_w = Static(summary)
                    # Position before first visible tool widget
                    first_visible = None
                    for _, tw in completed[to_hide:]:
                        if tw.display:
                            first_visible = tw
                            break
                    if first_visible:
                        await container.mount(collapse_summary_w, before=first_visible)
                    else:
                        await container.mount(collapse_summary_w)
                else:
                    collapse_summary_w.update(summary)
                    collapse_summary_w.display = True

            def _expand_completed_tools() -> None:
                """Show every completed tool once the turn reaches a final state."""
                if collapse_summary_w is not None:
                    collapse_summary_w.display = False
                for tw in tool_widgets.values():
                    tw.display = True

            def _get_sa_widget(
                instance_id: str,
                name: str = "",
                description: str = "",
            ) -> SubAgentWidget | None:
                if instance_id in subagent_widgets:
                    w = subagent_widgets[instance_id]
                    if name and w._sa_name != name:
                        w.update_name(name, description or w._description)
                    if description and not w._description:
                        w.update_name(w._sa_name, description)
                    return w
                return None

            _stream_input: Any = user_text  # str or Command for HITL resume
            graph_gateway = self._graph_gateway()

            async def _close_ended_pause(
                reason: ParkedCloseReason, *, stopped: bool = False
            ) -> None:
                """Close the pause the turn ends at; mark what still runs rejected.

                A stopped turn does not wait for a paused run that is still
                busy: this turn's stop cancels its runs, while on quit the
                next message that finds the thread idle closes it.
                A decline or an unanswered pause is closed by a run queued
                behind the paused one, and the turn waits for it: the other
                tasks of the step finish first, then the sub-agents left
                running show their results. A stop during that wait (Ctrl+C)
                cancels them. A channel turn leaves the close to the server
                and ends at once; a chat ``/stop`` that lands before the
                busy notice cancels them.
                """
                from ..backends import (
                    QUEUED_CLOSE_NOTICE,
                    QUEUED_CLOSE_REASONS,
                    REJECT_WAIT_NOTICE,
                    close_parked_checkpoint,
                    queue_pause_close,
                    stop_thread_runs,
                )
                from ..stream.replay import late_results

                _tid = thread_id_override or self._conversation_tid
                _target = GraphTarget(local_graph=agent, **self._dirs.metadata())
                queued = reason in QUEUED_CLOSE_REASONS and not stopped
                _channel_turn = (
                    channel_hitl_fn is not None or channel_ask_user_fn is not None
                )

                async def _stop_runs() -> None:
                    # This also cancels the sub-agents left running at the pause.
                    for sa_w in detached_boxes.values():
                        sa_w.finalize()
                    detached_boxes.clear()
                    await stop_thread_runs(graph_gateway, _target, _tid)

                async def _show_wait_notice() -> None:
                    self._append_system(REJECT_WAIT_NOTICE, style="yellow")

                async def _tell_chat() -> None:
                    if is_stream_cancel_requested(cancel_scope):
                        await _stop_runs()
                        return
                    self._append_system(QUEUED_CLOSE_NOTICE, style="yellow")
                    _ch_mod.publish_to_channel_origin(_tid, QUEUED_CLOSE_NOTICE)

                # A pseudo id (no LangGraph id) leaves nothing to match: no guard.
                _ids = list(_pause_ids)
                _guard = _ids if _ids and all(map(is_interrupt_id, _ids)) else None
                # Once the close has run, a cancel stops only the results
                # read: the thread may already run another client's turn.
                _closed = False
                try:
                    if queued and _channel_turn:
                        await queue_pause_close(
                            graph_gateway,
                            _target,
                            _tid,
                            reason=reason,
                            interrupt_ids=_guard,
                            on_busy=_tell_chat,
                        )
                        return
                    await close_parked_checkpoint(
                        graph_gateway,
                        _target,
                        _tid,
                        reason=reason,
                        wait_seconds=0 if stopped else None,
                        on_busy=_show_wait_notice if queued else None,
                        interrupt_ids=_guard if queued else None,
                        queued=queued,
                    )
                    _closed = True
                    if queued and detached_boxes:
                        for event in await late_results(
                            graph_gateway, _target, _tid, set(detached_boxes)
                        ):
                            if event["type"] != "tool_result":
                                continue
                            sa_w = detached_boxes.pop(event["id"], None)
                            if sa_w is not None:
                                sa_w.finish_detached(event.get("success", True))
                except asyncio.CancelledError:
                    # Only this turn's stop (Ctrl+C sets the scope of the turn
                    # it cancels) cancels the other tasks; on quit the pause is
                    # left for the next message.
                    if (
                        queued
                        and not _closed
                        and is_stream_cancel_requested(cancel_scope)
                    ):
                        await _stop_runs()
                    raise
                except Exception as exc:
                    # Read at the failure, not from *stopped*: quit sets no
                    # stop, and a chat's /stop may land after the close began.
                    if (
                        isinstance(exc, ThreadBusyError)
                        and reason in ("rejected", "stopped")
                        and is_stream_cancel_requested(cancel_scope)
                    ):
                        await _stop_runs()
                    # The close logged why (a close run on the server logs it there);
                    # the turn ends either way.
                    _channel_logger.debug(
                        "Parked HITL checkpoint close failed on thread %s",
                        _tid,
                        exc_info=True,
                    )
                finally:
                    # Also when a second Ctrl+C cancels the close itself.
                    state.pending_interrupt = None
                    state.pending_ask_user = None
                    for tw in tool_widgets.values():
                        if tw._status == "running":
                            tw.set_rejected()

            # Set when Ctrl+C cancels the turn task itself.
            _turn_cancelled = False
            # Sub-agents at a pause in this round of the stream.
            _paused_boxes: set[str] = set()
            # The interrupt ids of this round's pauses: a queued close leaves
            # a thread another client moved on (``queue_close``).
            _pause_ids: list[Any] = []

            _hitl_round = 0
            _human_rounds = 0
            # Set when the round budget is spent before the next prompt or
            # auto-resume is built, so a decision is never computed and then
            # dropped by the loop condition (issue #469).
            _hitl_budget_exhausted = False
            # A pause was stored but no resume was built. Close it without
            # the budget-stop notice (that notice is only for a spent cap).
            _hitl_unresolved = False
            # Why the turn ends at a pause: "rejected" or "unanswered" once
            # an approval was declined, "stopped" once a stop withdrew a
            # question. From then on later pauses of the same
            # stream are not handled; work that is still running finishes,
            # then the parked checkpoint is closed with this reason.
            _hitl_declined: ParkedCloseReason | None = None

            def _ended_by_stop() -> ParkedCloseReason | None:
                """How a stop closes the pause it leaves open: it refuses an
                approval, and withdraws a question with whatever is held
                beside it. A stop at an approval prompt records its refusal
                there."""
                if state.pending_ask_user is not None:
                    return "stopped"
                if state.pending_interrupt is not None:
                    return "rejected"
                return None

            # Which calls carry the session grant: see ``_hitl_when``. Decided
            # where each answer is built, never from the flag at a round's top.
            from ..backends import approve_all_configurable_extra, is_interrupt_id

            _turn_granted = approve_all_at_start
            _approve_all_carry = _turn_granted or self._hitl_auto_approve
            # Answers to this stream's pauses, by interrupt id. The stream is
            # read to its end and they go out as one resume: a resume re-runs
            # every task still running, so sending it earlier runs an approved
            # sibling command twice (#629).
            _answers: dict[str, Any] = {}
            # Whether every held answer may carry the session grant.
            _answers_carry = True

            def _hold(interrupt_id: Any, answer: Any, carry: bool) -> None:
                nonlocal _answers_carry, _hitl_resuming
                _answers[interrupt_id] = answer
                _answers_carry = _answers_carry and carry
                _hitl_resuming = True

            def _cannot_hold(interrupt_id: Any) -> bool:
                """A pause already answered, or one that cannot join the held
                answers in one resume: it stays parked and comes back after it."""
                if not _answers:
                    return False
                return interrupt_id in _answers or not (
                    is_interrupt_id(interrupt_id)
                    and all(map(is_interrupt_id, _answers))
                )

            while True:
                if is_stream_cancel_requested(cancel_scope):
                    # A stop before the turn's first stream never enters
                    # the try/finally that removes the spinner, so it goes
                    # with the turn here.
                    if not loading_removed:
                        try:
                            await loading.cleanup()
                        except Exception:
                            pass
                        loading_removed = True
                    response = await _mark_cancelled_response()
                    break
                # Loop-level total cap on the *completed* round count,
                # before pending is cleared. Pause branches already refuse
                # before they prompt; this catches a round that stored a
                # pending (empty ask_user, swallowed handle_event error)
                # without building a resume, which would otherwise replay
                # the same ``_stream_input`` with no bound (issue #469).
                if hitl_completed_round_cap_reached(_hitl_round):
                    _hitl_budget_exhausted = True
                    break
                state.pending_interrupt = None
                state.pending_ask_user = None
                _hitl_resuming = False
                _hitl_unresolved = False
                _answers.clear()
                _answers_carry = True
                # A resumed stream says again which sub-agents are at a pause.
                _paused_boxes.clear()
                _pause_ids.clear()
                # Reset per-round widgets so resumed streams get fresh ones
                if _hitl_round > 0:
                    thinking_w = None
                    summarization_w = None
                    _todo_sent = False
                _hitl_round += 1
                events = None
                try:
                    _anchor_engaged = False
                    _active_teams = list(self._channel_runtime.active_teams)
                    _configurable_extra = merge_configurable_extra(
                        {"active_teams": _active_teams} if _active_teams else None,
                        self._rubric_configurable_extra(
                            thread_id_override or self._conversation_tid, rubric_mode
                        ),
                        approve_all_configurable_extra(_approve_all_carry),
                    )
                    events = iter_with_stream_cancel(
                        graph_gateway.stream_events(
                            RunRequest(
                                message=_stream_input,
                                thread_id=(
                                    thread_id_override or self._conversation_tid
                                ),
                                metadata=metadata,
                                target=GraphTarget(
                                    local_graph=agent,
                                    **self._dirs.metadata(),
                                ),
                                configurable_extra=_configurable_extra,
                                # Read only with the turn's first input; a
                                # resume ignores it.
                                goal_request=goal_request,
                                bg_processes=bg_processes,
                                notified_async_runs=notified_async_runs,
                            )
                        ),
                        cancel_scope,
                    )
                    if on_request_sent is not None:
                        on_request_sent()
                    async for event in events:
                        if is_stream_cancel_requested(cancel_scope):
                            response = await _mark_cancelled_response()
                            break
                        if container.max_scroll_y > 0:
                            at_end = container.is_vertical_scroll_end
                            if not _anchor_engaged:
                                _anchor_engaged = True
                                if at_end:
                                    container.anchor()
                                else:
                                    self._chat_following = False
                                    self._new_content_below = True
                            elif self._chat_following and not at_end:
                                self._chat_following = False
                                self._new_content_below = True
                            elif not self._chat_following and at_end:
                                container.anchor()
                                self._chat_following = True
                                self._new_content_below = False
                        event_type = state.handle_event(event)

                        new_phase = state.compute_phase()
                        if new_phase != self._status_phase:
                            self._status_phase = new_phase
                            self._render_status()

                        if event_type == "usage_stats":
                            self._set_status_usage_baseline(state.last_input_tokens)

                        if _should_finalize_active_summarization(event_type):
                            _finalize_active_summarization()

                        # -- Channel callbacks (thinking, todo, media) --
                        if (
                            on_thinking_cb
                            and not _thinking_sent
                            and state.thinking_text
                            and event_type != "thinking"
                            and len(state.thinking_text) >= _MIN_THINKING_LEN
                        ):
                            on_thinking_cb(state.thinking_text.rstrip())
                            _thinking_sent = True

                        if (
                            on_todo_cb
                            and not _todo_sent
                            and event_type == "tool_result"
                            and event.get("name") == "write_todos"
                            and event.get("success", True)
                            and state.todo_items
                        ):
                            if (
                                on_thinking_cb
                                and not _thinking_sent
                                and state.thinking_text
                                and len(state.thinking_text) >= _MIN_THINKING_LEN
                            ):
                                on_thinking_cb(state.thinking_text.rstrip())
                                _thinking_sent = True
                            on_todo_cb(state.todo_items)
                            _todo_sent = True

                        if on_media_cb:
                            forward_media_result(
                                state,
                                event,
                                _media_sent,
                                on_media_cb,
                                str(self._dirs.work_dir),
                                media_dir=self._dirs.sandbox_media_dir,
                                dangerous=_media_dangerous,
                                routes=_media_routes,
                                received_files=received_files,
                            )

                        # -- Remove loading spinner on first content event --
                        if not loading_removed and event_type in (
                            "thinking",
                            "text",
                            "tool_call",
                            "summarization_start",
                            "summarization",
                        ):
                            await loading.cleanup()
                            loading_removed = True

                        # -- Widget dispatch --
                        if event_type == "thinking":
                            if thinking_w is None:
                                thinking_w = ThinkingWidget(show_thinking=show_thinking)
                                await container.mount(thinking_w)
                            thinking_w.append_text(event.get("content", ""))

                        elif event_type == "summarization_start":
                            if (
                                summarization_w is not None
                                and not summarization_w._is_active
                            ):
                                summarization_w = None
                            if summarization_w is None:
                                summarization_w = SummarizationWidget()
                                await container.mount(summarization_w)

                        elif event_type == "summarization":
                            content = event.get("content", "")
                            if (
                                summarization_w is not None
                                and not summarization_w._is_active
                            ):
                                summarization_w = None
                            if summarization_w is None:
                                summarization_w = SummarizationWidget()
                                await container.mount(summarization_w)
                            if content:
                                summarization_w.append_text(content)

                        elif event_type == "tool_selection":
                            tools = event.get("tools", [])
                            if tools:
                                from .widgets.tool_selection_widget import (
                                    ToolSelectionWidget,
                                )

                                await container.mount(ToolSelectionWidget(tools))

                        elif event_type == "text":
                            chunk = event.get("content", "")
                            if thinking_w is not None and thinking_w._is_active:
                                thinking_w.finalize()
                            # Clear processing indicator
                            await _remove_w(processing_w)
                            processing_w = None

                            if not _is_final_response(state):
                                await _mount_or_update_narration(state.latest_text)
                                self._set_status_streaming_text(state.latest_text)
                            else:
                                # Stream final response incrementally (both
                                # text-only replies and post-tool responses).
                                await _preserve_active_narration()
                                if response_display.assistant is None:
                                    response_display.assistant_start = max(
                                        response_display.narrated_end,
                                        len(state.response_text) - len(chunk),
                                    )
                                    response_display.assistant = AssistantMessage(
                                        state.response_text[
                                            response_display.assistant_start :
                                        ]
                                    )
                                    await container.mount(response_display.assistant)
                                else:
                                    await response_display.assistant.append_content(
                                        chunk
                                    )
                                self._set_status_streaming_text(
                                    response_display.assistant._content
                                )

                        elif event_type == "tool_call":
                            tool_name = event.get("name", "unknown")
                            tool_id = event["id"]
                            tool_args = event.get("args", {})
                            # Finalize thinking if still active
                            if thinking_w is not None and thinking_w._is_active:
                                thinking_w.finalize()
                            # Clear transient indicators
                            await _preserve_active_narration()
                            await _remove_w(processing_w)
                            processing_w = None
                            existing_tool = bool(tool_id and tool_id in tool_widgets)
                            if response_display.assistant is not None and (
                                tool_name == "task" or not existing_tool
                            ):
                                await _convert_assistant_to_narration()
                            # Task tools are handled by SubAgentWidget.
                            if tool_name != "task":
                                if existing_tool:
                                    # Re-emitted with updated args — update in place
                                    existing = tool_widgets[tool_id]
                                    existing._tool_name = tool_name
                                    existing._tool_args = tool_args
                                    try:
                                        existing._render_header()
                                    except Exception:
                                        pass
                                else:
                                    w = ToolCallWidget(tool_name, tool_args, tool_id)
                                    await container.mount(w)
                                    tool_widgets[tool_id] = w

                        elif event_type == "tool_result":
                            result_name = event.get("name", "unknown")
                            result_content = event.get("content", "")
                            result_success = event.get("success", True)
                            matched_tid = event["id"]
                            detached_w = detached_boxes.pop(matched_tid, None)
                            if detached_w is not None:
                                detached_w.finish_detached(result_success)
                            tw = tool_widgets.get(matched_tid)
                            if tw is not None and tw._status == "running":
                                if result_success:
                                    tw.set_success(result_content)
                                else:
                                    tw.set_error(result_content)
                            # Track completion order for collapsing
                            if (
                                tw is not None
                                and matched_tid not in completed_tool_order
                            ):
                                completed_tool_order.append(matched_tid)
                                await _collapse_completed_tools()
                            # Update todo from results; the first Task List
                            # panel goes above its call.
                            if result_name in ("write_todos", "read_todos") and (
                                state.todo_items or todo_w is not None
                            ):
                                if todo_w is None:
                                    todo_w = TodoWidget(state.todo_items)
                                    if tw is not None:
                                        await container.mount(todo_w, before=tw)
                                    else:
                                        await container.mount(todo_w)
                                else:
                                    todo_w.update_items(state.todo_items)
                            # Show "Analyzing results..." if all tools done, no text yet
                            if (
                                _is_final_response(state)
                                and not state.response_text
                                and processing_w is None
                            ):
                                processing_w = Static(
                                    Text("\u25cf Analyzing results...", style="cyan"),
                                )
                                await container.mount(processing_w)

                        elif event_type == "subagent_start":
                            sa_name = event["name"]
                            sa_desc = event.get("description", "")
                            instance_id = event["instance_id"]
                            existing = _get_sa_widget(instance_id, sa_name, sa_desc)
                            if existing is None:
                                sa_w = SubAgentWidget(sa_name, sa_desc)
                                await container.mount(sa_w)
                                subagent_widgets[instance_id] = sa_w
                            else:
                                # A resumed round announces the sub-agents
                                # that go on after the pause.
                                existing.reopen()

                        elif event_type == "subagent_tool_call":
                            instance_id = event["instance_id"]
                            sa_w = _get_sa_widget(
                                instance_id, event.get("subagent", "")
                            )
                            if sa_w is None:
                                continue
                            await sa_w.add_tool_call(
                                event.get("name", "unknown"),
                                event.get("args", {}),
                                event["id"],
                            )

                        elif event_type == "subagent_tool_result":
                            instance_id = event["instance_id"]
                            sa_w = _get_sa_widget(
                                instance_id, event.get("subagent", "")
                            )
                            if sa_w is not None:
                                sa_w.complete_tool(
                                    event.get("name", "unknown"),
                                    event.get("content", ""),
                                    event.get("success", True),
                                    event["id"],
                                )

                        elif event_type == "subagent_end":
                            instance_id = event["instance_id"]
                            sa_w = _get_sa_widget(instance_id, event.get("name", ""))
                            # A sub-agent that stopped at a pause has not
                            # ended; the end of the round settles its box.
                            if event.get("paused"):
                                _paused_boxes.add(instance_id)
                            elif event.get("detached"):
                                if sa_w is not None:
                                    sa_w.detach()
                                    detached_boxes[event["tool_call_id"]] = sa_w
                            elif sa_w is not None:
                                # After a decline an end with open calls is
                                # a pause the stream could not mark as one.
                                sa_w.finalize(rejected=_hitl_declined is not None)

                        elif event_type == "goal_state":
                            from ..stream.display import goal_event_lines

                            change = event.get("change")
                            await _remove_w(drafting_w)
                            drafting_w = None
                            if not loading_removed:
                                await loading.cleanup()
                                loading_removed = True
                            lines = goal_event_lines(event)
                            if change == "drafting":
                                # Replaced by whatever ends the draft.
                                drafting_w = SystemMessage(
                                    lines[0][0], msg_style=lines[0][1]
                                )
                                await container.mount(drafting_w)
                            else:
                                for line_text, line_style in lines:
                                    await container.mount(
                                        SystemMessage(line_text, msg_style=line_style)
                                    )
                            # The graph added this message to the thread; show
                            # it once, as the user's, above the work it starts.
                            added = str(event.get("message") or "")
                            if added:
                                await container.mount(UserMessage(added))
                            # Below the lines; the next content or the end of
                            # the stream takes it away.
                            await _restart_loading()

                        elif event_type == "rubric_evaluation_start":
                            passes = int(event.get("iteration") or 0) + 1
                            if not loading_removed:
                                await loading.cleanup()
                                loading_removed = True
                            await container.mount(
                                SystemMessage(
                                    f"rubric: checking acceptance criteria (pass {passes})",
                                    msg_style="dim",
                                )
                            )
                            # The grader's own work is not shown; the verdict
                            # or the end of the stream takes the spinner away.
                            await _restart_loading()

                        elif event_type == "rubric_evaluation":
                            from ..stream.display import rubric_result_lines

                            if not loading_removed:
                                await loading.cleanup()
                                loading_removed = True
                            if event.get("result") == "needs_revision":
                                # The revision must land below its verdict, and
                                # the draft must not come back as narration.
                                await _convert_assistant_to_narration()
                                state.latest_text = ""
                            for line_text, line_style in rubric_result_lines(event):
                                await container.mount(
                                    SystemMessage(line_text, msg_style=line_style)
                                )

                        elif event_type in ("model_retry", "model_output_discarded"):
                            # state already rolled back; mirror it in the widgets.
                            discarded = event.get("discarded") or {}
                            instance_id = event.get("instance_id") or ""
                            ids = [str(i) for i in discarded.get("tool_call_ids") or []]
                            sa_w = None
                            if instance_id:
                                sa_w = _get_sa_widget(instance_id, "")
                                if sa_w is not None and ids:
                                    await sa_w.discard_tool_calls(ids)
                            else:
                                if int(discarded.get("text_chars") or 0):
                                    if response_display.assistant is not None:
                                        await _remove_w(response_display.assistant)
                                        response_display.assistant = None
                                    if response_display.narration is not None:
                                        if state.latest_text.strip():
                                            await _mount_or_update_narration(
                                                state.latest_text
                                            )
                                        else:
                                            await _remove_w(response_display.narration)
                                            response_display.narration = None
                                    kept_len = len(state.response_text)
                                    for end, widget in list(
                                        response_display.narration_log
                                    ):
                                        if end > kept_len:
                                            await _remove_w(widget)
                                            response_display.narration_log.remove(
                                                (end, widget)
                                            )
                                    response_display.narrated_end = min(
                                        response_display.narrated_end, kept_len
                                    )
                                    response_display.assistant_start = min(
                                        response_display.assistant_start, kept_len
                                    )
                                    self._set_status_streaming_text(state.latest_text)
                                if thinking_w is not None:
                                    thinking_w.truncate(
                                        int(discarded.get("thinking_chars") or 0)
                                    )
                                for tool_id in ids:
                                    tw = tool_widgets.pop(tool_id, None)
                                    if tw is not None:
                                        await _remove_w(tw)
                            if event_type == "model_retry":
                                from ..stream.display import model_retry_text

                                notice = SystemMessage(
                                    model_retry_text(event), msg_style="yellow"
                                )
                                await container.mount(notice)
                                # A spinner that is up stays the last line.
                                if loading.parent is container:
                                    container.move_child(loading, after=notice)
                        elif event_type == "rubric_evaluation_deferred":
                            from ..stream.display import rubric_deferred_text

                            await container.mount(
                                SystemMessage(
                                    rubric_deferred_text(
                                        int(event.get("tasks") or 0),
                                        int(event.get("processes") or 0),
                                    ),
                                    msg_style="yellow",
                                )
                            )

                        elif event_type == "panel_dispatch_start":
                            eval_id = event.get("eval_id", "") or "_unbatched"
                            panel_w = panel_widgets.get(eval_id)
                            if panel_w is None:
                                panel_w = PanelWidget(eval_id)
                                # Register before awaiting mount: a cancel
                                # during the await would otherwise orphan a
                                # ticking panel outside the cleanup loop.
                                panel_widgets[eval_id] = panel_w
                                await container.mount(panel_w)
                            await panel_w.start_dispatch(
                                event["id"],
                                event.get("subagent_type", ""),
                                event.get("label", "") or event.get("description", ""),
                            )

                        elif event_type == "panel_dispatch_complete":
                            eval_id = event.get("eval_id", "") or "_unbatched"
                            panel_w = panel_widgets.get(eval_id)
                            if panel_w is not None:
                                panel_w.complete_dispatch(
                                    event["id"], int(event.get("duration_ms", 0))
                                )

                        elif event_type == "panel_dispatch_error":
                            eval_id = event.get("eval_id", "") or "_unbatched"
                            panel_w = panel_widgets.get(eval_id)
                            if panel_w is not None:
                                panel_w.fail_dispatch(
                                    event["id"],
                                    int(event.get("duration_ms", 0)),
                                    event.get("error", ""),
                                )

                        elif event_type == "ask_user":
                            _pause_ids.append(event.get("interrupt_id"))
                            if (
                                _hitl_declined is not None
                                or _hitl_budget_exhausted
                                or _cannot_hold(event.get("interrupt_id"))
                            ):
                                continue
                            questions = event.get("questions", [])
                            if questions:
                                # Budget refusal must precede the prompt:
                                # the 50th answer was already given; this
                                # pending is the one we refuse (issue #469).
                                # The stream is still read to its end.
                                if hitl_budget_stop(
                                    human_rounds=_human_rounds,
                                    total_rounds=_hitl_round,
                                    needs_human=True,
                                ):
                                    _hitl_budget_exhausted = True
                                    continue
                                _human_rounds += 1  # ask_user always prompts a human
                                # Channel messages: use channel-based text prompt
                                if channel_ask_user_fn is not None:
                                    self._append_system(
                                        "Waiting for channel user input...",
                                        style="dim italic",
                                    )
                                    _ask_fn = channel_ask_user_fn
                                    result = await asyncio.to_thread(
                                        lambda f=_ask_fn, e=event: f(e),
                                    )
                                else:
                                    # Interactive TUI: display widget, collect via arrow keys
                                    from .widgets.ask_user_widget import AskUserWidget

                                    await self._wait_for_typing_pause("A question")
                                    _prompt = self.query_one("#prompt", ChatTextArea)
                                    _prompt.disabled = True
                                    ask_w = AskUserWidget(questions)
                                    try:
                                        await _remove_w(drafting_w)
                                        drafting_w = None
                                        if not loading_removed:
                                            await loading.cleanup()
                                            loading_removed = True
                                        await container.mount(ask_w)
                                        self.call_after_refresh(ask_w.focus_active)
                                        # The question can be a turn's first
                                        # content, when nothing follows the chat yet.
                                        self.call_after_refresh(
                                            container.scroll_end, animate=False
                                        )
                                        result = await self._wait_for_ask_user(ask_w)
                                        await ask_w.remove()
                                    finally:
                                        # Also when Ctrl+C cuts the mount or the
                                        # removal: no widget is left, the input is back.
                                        if ask_w.is_attached:
                                            ask_w.remove()
                                        _prompt.disabled = False
                                        _prompt.focus()
                                if is_stream_cancel_requested(cancel_scope):
                                    response = await _mark_cancelled_response()
                                    break
                                _hold(
                                    event.get("interrupt_id"),
                                    result,
                                    _turn_granted or self._hitl_auto_approve,
                                )

                        elif event_type == "interrupt":
                            _pause_ids.append(event.get("interrupt_id"))
                            action_reqs = event.get("action_requests", [])
                            # The sub-agent that asks is at a pause; its paused
                            # end usually comes after the approval.
                            _paused_boxes.update(
                                box_id
                                for box_id, sa_w in subagent_widgets.items()
                                if sa_w.asks(action_reqs)
                            )
                            # Before the budget checks and the automatic
                            # answers: after a decline no later pause is answered.
                            interrupt_id = event.get("interrupt_id")
                            if (
                                _hitl_declined is not None
                                or _hitl_budget_exhausted
                                or _cannot_hold(interrupt_id)
                            ):
                                continue

                            # HITL: session "approve all" blanket-approves.
                            # The human budget does not apply; the total cap
                            # does, and it is checked before an answer is held
                            # so the loop cannot exit holding an unsent one.
                            # Only an answer produced by the grant carries it.
                            if self._hitl_auto_approve:
                                if hitl_budget_stop(
                                    human_rounds=_human_rounds,
                                    total_rounds=_hitl_round,
                                    needs_human=False,
                                ):
                                    _hitl_budget_exhausted = True
                                    continue
                                decisions = _session_auto_approve_decisions(action_reqs)
                                _hold(interrupt_id, {"decisions": decisions}, True)
                                continue

                            # Channel messages: use channel-based text approval.
                            # The bridge owns the channel session grant, so it
                            # applies the human budget after that fast path and
                            # reports whether it prompted.
                            if channel_hitl_fn is not None:
                                self._append_system(
                                    "Waiting for channel user approval...",
                                    style="dim italic",
                                )
                                try:
                                    outcome = await asyncio.to_thread(
                                        channel_hitl_fn,
                                        action_reqs,
                                        human_budget_exhausted=hitl_budget_stop(
                                            human_rounds=_human_rounds,
                                            total_rounds=_hitl_round,
                                            needs_human=True,
                                        ),
                                    )
                                except asyncio.CancelledError:
                                    _hitl_declined = "rejected"
                                    raise
                                if outcome.budget_exhausted:
                                    _hitl_budget_exhausted = True
                                    continue
                                if outcome.prompted:
                                    _human_rounds += 1
                                decisions = outcome.decisions
                                if is_stream_cancel_requested(cancel_scope):
                                    # A stop while the approval was open is a
                                    # refusal, whatever came back with it.
                                    _hitl_declined = "rejected"
                                    state.pending_interrupt = None
                                    response = await _mark_cancelled_response()
                                    break
                                if decisions is not None:
                                    from ..backends import answer_keeps_grant

                                    _turn_granted = (
                                        _turn_granted or outcome.grant_in_force
                                    )
                                    _hold(
                                        interrupt_id,
                                        {"decisions": decisions},
                                        answer_keeps_grant(
                                            outcome.session_granted, decisions
                                        ),
                                    )
                                else:
                                    # Tools still running may be siblings that
                                    # finish; they are marked when the stream ends.
                                    _hitl_declined = (
                                        "rejected" if outcome.rejected else "unanswered"
                                    )
                                    state.pending_interrupt = None
                                    self._append_system(
                                        "Tool execution rejected by channel user."
                                        if outcome.rejected
                                        else "Channel approval left unanswered.",
                                        style="yellow",
                                    )
                                continue

                            # Config-rule fast path (shared with CLI display):
                            # an allow-listed / auto-approvable command resolves
                            # without mounting the widget, closing the
                            # shell_allow_list gap on the attended TUI. Returns
                            # None when a human decision is genuinely needed.
                            from ..channels.interaction import (
                                config_policy_snapshot,
                            )

                            # Keep the rejections so a human "approve all" on the
                            # widget cannot override a policy REJECT in a mixed
                            # batch (parity with the Rich CLI resolver).
                            _cfg_decisions, _cfg_rejections = config_policy_snapshot(
                                action_reqs
                            )
                            if _cfg_decisions is not None:
                                if hitl_budget_stop(
                                    human_rounds=_human_rounds,
                                    total_rounds=_hitl_round,
                                    needs_human=False,
                                ):
                                    _hitl_budget_exhausted = True
                                    continue
                                # A config-level rejection (e.g. auto_approve
                                # refusing a dangerous command) must be visible
                                # before the silent resume - otherwise the
                                # spinner just turns into a rejection with no
                                # indication of who rejected it or why.
                                for _d in _cfg_decisions:
                                    if _d.get("type") == "reject":
                                        self._append_system(
                                            f"Auto-rejected: {_d.get('message', '')}",
                                            style="yellow",
                                        )
                                        break
                                _hold(
                                    interrupt_id, {"decisions": _cfg_decisions}, False
                                )
                                continue

                            # Refuse BEFORE mounting the approval widget, so
                            # the user's choice cannot be collected and then
                            # discarded (issue #469).
                            if hitl_budget_stop(
                                human_rounds=_human_rounds,
                                total_rounds=_hitl_round,
                                needs_human=True,
                            ):
                                _hitl_budget_exhausted = True
                                continue
                            # Interactive TUI: mount approval widget
                            # Disable main prompt so it can't steal focus
                            _human_rounds += 1  # a human answers the widget
                            await self._wait_for_typing_pause("An approval")
                            _prompt = self.query_one("#prompt", ChatTextArea)
                            _prompt.disabled = True
                            from .widgets.approval_widget import ApprovalWidget

                            approval_w = ApprovalWidget(action_reqs)
                            try:
                                await container.mount(approval_w)
                                # It takes the keyboard, so its options must
                                # be on screen.
                                self._chat_following = True
                                self._new_content_below = False
                                self.call_after_refresh(self._anchor_chat, container)
                                decided_event = await self._wait_for_approval(
                                    approval_w
                                )
                                _approved = bool(
                                    decided_event
                                    and decided_event.decisions is not None
                                )
                                if not _approved:
                                    # On record before the next await. Only a wait
                                    # that ran out is "unanswered"; Ctrl+C refuses.
                                    _hitl_declined = (
                                        "unanswered"
                                        if decided_event is None
                                        and self._approval_timed_out
                                        else "rejected"
                                    )
                                await approval_w.remove()
                            finally:
                                # Also when Ctrl+C cuts the mount or the
                                # removal: no widget is left, the input is back.
                                if approval_w.is_attached:
                                    approval_w.remove()
                                _prompt.disabled = False
                                _prompt.focus()
                            if _approved:
                                # A stop that came with the choice refuses
                                # the approval, so it grants nothing either.
                                if (
                                    decided_event.auto_approve_session
                                    and not is_stream_cancel_requested(cancel_scope)
                                ):
                                    self._hitl_auto_approve = True
                                from ..channels.interaction import (
                                    decisions_after_human_approval,
                                )

                                _human = decided_event.decisions
                                if all(_d.get("type") == "approve" for _d in _human):
                                    # An approve-all keeps the policy's REJECTs.
                                    _human = decisions_after_human_approval(
                                        action_reqs, _cfg_rejections
                                    )
                                _hold(interrupt_id, {"decisions": _human}, False)
                            else:
                                # Tools still running may be siblings that
                                # finish; they are marked when the stream ends.
                                state.pending_interrupt = None
                                self._append_system(
                                    "Tool execution rejected."
                                    if _hitl_declined == "rejected"
                                    else "Approval left unanswered.",
                                    style="yellow",
                                )
                                # Ctrl+C on the widget also stops the turn.
                                if is_stream_cancel_requested(cancel_scope):
                                    response = await _mark_cancelled_response()
                                    break

                        elif event_type == "done":
                            # The run stopped at answered pauses; the turn's
                            # answer and usage come with the resumed run's end.
                            if _hitl_resuming:
                                continue
                            # Clean up transient indicators
                            await _preserve_active_narration()
                            await _remove_w(processing_w)
                            processing_w = None
                            _expand_completed_tools()
                            # Mount final response
                            final_response_text = _response_after_narration(
                                state.response_text,
                                response_display.narrated_end,
                            )
                            clean = _strip_trailing_placeholder_ellipsis(
                                final_response_text
                            )
                            if clean:
                                response_display.assistant_start = len(
                                    state.response_text
                                ) - len(final_response_text)
                                if response_display.assistant is None:
                                    response_display.assistant = AssistantMessage(clean)
                                    await container.mount(response_display.assistant)
                                elif response_display.assistant._content != clean:
                                    response_display.assistant._content = clean
                                    await response_display.assistant.stop_stream()
                            elif response_display.assistant is not None:
                                try:
                                    await response_display.assistant.remove()
                                except Exception:
                                    pass
                                response_display.assistant = None
                            # Mount token usage stats with elapsed time
                            if state.total_input_tokens or state.total_output_tokens:
                                elapsed = None
                                if self._turn_started_at:
                                    elapsed = format_duration_compact(
                                        self._turn_started_at
                                    )
                                await container.mount(
                                    UsageWidget(
                                        state.total_input_tokens,
                                        state.total_output_tokens,
                                        elapsed=elapsed,
                                    )
                                )

                        elif event_type == "error":
                            error_msg = event.get("message", "Unknown error")
                            self._append_system(f"Error: {error_msg}", style="red")

                    response = (state.response_text or "").strip()

                except asyncio.CancelledError:
                    # Ctrl+C cancellation: preserve streamed text before the outer
                    # turn handler appends its interruption notice.
                    _turn_cancelled = True
                    await _mark_cancelled_response()
                    raise
                except Exception as exc:
                    if (
                        isinstance(exc, ThreadBusyError)
                        and on_request_refused is not None
                    ):
                        on_request_refused()
                    error_msg = str(exc)
                    response = f"Error: {exc}"
                    if isinstance(exc, (ThreadBusyError, PauseNotClosedError)):
                        # An expected refusal, not a failure: returned (to a
                        # channel too) in its own wording; the server's error
                        # event already showed it.
                        response = error_msg
                    elif (
                        "authentication" in error_msg.lower()
                        or "api_key" in error_msg.lower()
                    ):
                        self._append_system(
                            "Error: API key not configured.",
                            style="red",
                        )
                        self._append_system(
                            "Run EvoSci onboard to set up your API key.",
                            style="dim",
                        )
                    else:
                        self._append_system(f"Error: {exc}", style="red")
                    # A failed stream resumes nothing: its pause is closed.
                    _answers.clear()
                    _hitl_resuming = False
                finally:
                    # Three steps, so that a Ctrl+C or an error in one of the
                    # waits still leaves every row settled and a decline closed.
                    _cleaned_up = False
                    try:
                        try:
                            # A stop leaves the loop early.
                            # Close the iterator here, in the turn task and its
                            # ContextVar context, instead of leaving cleanup to
                            # the event loop's async-generator finalizer
                            # (issue #595).
                            if events is not None:
                                await events.aclose()
                            # Clean up loading widget if it wasn't removed yet
                            if not loading_removed:
                                try:
                                    await loading.cleanup()
                                except Exception:
                                    pass
                                loading_removed = True
                            # Clean up transient indicators. Inline narration is
                            # transcript content, so finalize it without removing
                            # the widget.
                            await _preserve_active_narration()
                            await _remove_w(processing_w)
                            await _remove_w(drafting_w)
                            drafting_w = None
                        except asyncio.CancelledError:
                            _turn_cancelled = True
                            raise
                        finally:
                            # A stop that leaves a pause open ends the turn there.
                            _stopped = _turn_cancelled or is_stream_cancel_requested(
                                cancel_scope
                            )
                            if _stopped and _hitl_declined is None:
                                _hitl_declined = _ended_by_stop()
                            # A pause with no resume is closed after the loop.
                            # Mark it here, before widgets, so they stay
                            # "running" for the rejected mark instead of
                            # "interrupted".
                            if (
                                not is_stream_cancel_requested(cancel_scope)
                                and not _hitl_resuming
                                and not _hitl_budget_exhausted
                                and hitl_pause_unresolved(
                                    resuming=False,
                                    pending=(
                                        state.pending_interrupt is not None
                                        or state.pending_ask_user is not None
                                    ),
                                )
                            ):
                                _hitl_unresolved = True
                            # Held answers are resumed even after a later
                            # decline or a spent budget; a stop resumes nothing.
                            _will_resume = _hitl_resuming and not _stopped
                            # A withdrawn question rejects nothing: what still
                            # ran reads interrupted.
                            _withdrawn = _hitl_declined == "stopped"
                            _ends_at_pause = not (_will_resume or _withdrawn) and (
                                _hitl_budget_exhausted
                                or _hitl_unresolved
                                or _hitl_declined is not None
                            )
                            # A stop cut what ran beside a sub-agent's pause:
                            # other boxes and our own calls read interrupted.
                            _cut_beside = (
                                _ends_at_pause and _stopped and bool(_paused_boxes)
                            )
                            # Mark any still-running tool widgets as interrupted
                            # (skip if HITL approved — tools will continue next
                            # round; at a pause they wait for the rejected mark
                            # of the close)
                            if _cut_beside or not (_will_resume or _ends_at_pause):
                                _expand_completed_tools()
                                for tw in tool_widgets.values():
                                    if tw._status == "running":
                                        try:
                                            tw.set_interrupted()
                                        except Exception:
                                            pass
                            # Finalize any still-active sub-agents; a resumed
                            # round re-opens the ones that go on. Calls left
                            # without a result read as the main agent's: rejected
                            # at a pause.
                            for _box_id, sa_w in subagent_widgets.items():
                                if sa_w._is_active:
                                    try:
                                        sa_w.finalize(
                                            rejected=_ends_at_pause
                                            and (
                                                not _cut_beside
                                                or _box_id in _paused_boxes
                                            )
                                        )
                                    except Exception:
                                        pass
                            # Finalize any still-running panel dispatches so
                            # their per-row spinner timers stop instead of ticking
                            # forever.
                            for panel_w in panel_widgets.values():
                                try:
                                    panel_w.finalize_running()
                                except Exception:
                                    pass
                            # Finalize thinking widget
                            if thinking_w is not None and thinking_w._is_active:
                                try:
                                    thinking_w.finalize()
                                except Exception:
                                    pass
                        try:
                            # Finalize assistant message stream
                            if response_display.assistant is not None:
                                await response_display.assistant.stop_stream()
                        except asyncio.CancelledError:
                            _turn_cancelled = True
                            raise
                        # Flush remaining thinking callback
                        if (
                            on_thinking_cb
                            and not _thinking_sent
                            and state.thinking_text
                            and len(state.thinking_text) >= _MIN_THINKING_LEN
                        ):
                            on_thinking_cb(state.thinking_text.rstrip())
                        # Re-anchor so final content is visible, but only
                        # if the user hasn't scrolled away.
                        if self._chat_following:
                            self._anchor_chat(container)
                            # A dialog that just closed still counted as content.
                            self.call_after_refresh(_normalize_chat_scroll, container)
                        self._new_content_below = False
                        _cleaned_up = True
                    finally:
                        # A cancelled turn, or one whose cleanup failed, closes its
                        # decline here; a stop that left a pause open is one.
                        if _turn_cancelled or not _cleaned_up:
                            if (
                                _turn_cancelled
                                or is_stream_cancel_requested(cancel_scope)
                            ) and _hitl_declined is None:
                                _hitl_declined = _ended_by_stop()
                            if _hitl_declined is not None:
                                await _close_ended_pause(
                                    _hitl_declined,
                                    stopped=_turn_cancelled
                                    or is_stream_cancel_requested(cancel_scope),
                                )

                # HITL / ask_user: if interrupt was handled, loop back to resume stream
                if is_stream_cancel_requested(cancel_scope):
                    response = await _mark_cancelled_response()
                    break
                if _answers:
                    # The run has stopped: one resume answers every held
                    # pause. A pause left out (declined, refused by the
                    # budget) stays parked and is closed once this run ends.
                    from ..backends import build_combined_resume, resume_declines

                    _stream_input = build_combined_resume(_answers)
                    _approve_all_carry = _answers_carry and not resume_declines(
                        _stream_input
                    )
                    continue
                if _hitl_budget_exhausted or _hitl_declined is not None:
                    # A pending was refused before a prompt or resume was
                    # built, or the user declined. The close below ends the
                    # checkpoint without another model step.
                    break
                if state.pending_interrupt is None and state.pending_ask_user is None:
                    break  # normal completion or rejection — exit HITL loop
                if hitl_pause_unresolved(
                    resuming=_hitl_resuming,
                    pending=True,
                ):
                    # Empty ask_user, or an error after handle_event stored
                    # the pause. Replaying ``_stream_input`` would resend the
                    # same user message; close the checkpoint instead.
                    _hitl_unresolved = True
                    break

            _close_target = GraphTarget(local_graph=agent, **self._dirs.metadata())
            _close_tid = thread_id_override or self._conversation_tid

            # The turn ends at a pause nobody will answer: the round budget
            # is spent, the user declined or stopped, or the pause could not
            # be resolved. Close the parked checkpoint without resuming the
            # agent. The finally above left our own calls "running" so they
            # show rejected here, except those a stop cut. A stop records its
            # reason in ``_hitl_declined``, unless the user had already
            # declined: the decline is recorded.
            _pause_left = (
                state.pending_interrupt is not None
                or state.pending_ask_user is not None
            )
            if _hitl_declined is not None or (
                _pause_left and not is_stream_cancel_requested(cancel_scope)
            ):
                await _close_ended_pause(
                    "round_limit"
                    if _hitl_budget_exhausted
                    else (_hitl_declined or "unanswered"),
                    stopped=is_stream_cancel_requested(cancel_scope),
                )
                if _hitl_declined is not None:
                    _expand_completed_tools()
                # Only a spent budget gets the notice.
                if _hitl_budget_exhausted:
                    self._append_system(
                        HITL_BUDGET_STOP_NOTICE,
                        style="yellow",
                    )
                    # Channel users never see ``_append_system``. Fold the
                    # notice into the returned response so
                    # ``_process_channel_message`` sends it (approval,
                    # ask_user, and total-cap stops).
                    if channel_hitl_fn is not None or channel_ask_user_fn is not None:
                        response = channel_response_with_budget_stop(response)

            # On stream close, enqueue any async-task + bg-process completions from
            # thread state; the notification poller drains + injects. Best-effort —
            # never blocks turn return on a read failure.
            await enqueue_completions_from_state(
                graph_gateway, _close_target, _close_tid
            )
            await enqueue_bg_process_completions_from_state(
                graph_gateway, _close_target, _close_tid
            )
            await self._acknowledge_rubric(_close_tid)
            return response

        async def _run_turn(
            self,
            user_text: str,
            *,
            skip_user_message: bool = False,
            resolve_mentions: bool = True,
            thread_id_override: str | None = None,
            rubric_mode: str | None = "thread",
            goal_request: dict[str, Any] | None = None,
            bg_processes: dict[str, dict] | None = None,
            notified_async_runs: dict[str, str] | None = None,
            on_request_sent: Callable[[], None] | None = None,
            on_request_refused: Callable[[], None] | None = None,
            chat: ChannelMessage | None = None,
        ) -> str:
            """Handle a user turn: stream agent response with widgets.

            Returns the final response text from ``_stream_with_widgets`` so
            callers (notably the async-notifier path) can forward it onward —
            e.g. push it back to the originating channel. Returns ``""`` if
            the turn was cancelled or the agent failed to load.

            Args:
                user_text: The user's message text.
                skip_user_message: If True, suppress the UserMessage widget echo
                    (caller has already displayed a visual representation of the
                    input — e.g. async-notifier per-task lines).
                resolve_mentions: If False, skip ``@file`` mention expansion.
                    Used by synthetic notifier turns whose payload is a fixed
                    JSON template — keeps the TUI path consistent with the
                    Rich CLI notifier path which never expands mentions.
                thread_id_override: Pin the agent stream to this thread instead
                    of the live ``self._conversation_tid``. Used by the async
                    notifier path so a mid-consume ``/new`` cannot redirect a
                    notification meant for thread A into thread B. Falls back
                    to the live tid when ``None``.
                goal_request: A ``/goal`` request; the run then carries it
                    and no message (*user_text* is empty).
                on_request_sent: Called immediately before gateway iteration,
                    so a notifier can distinguish an unsent interrupted turn.
                on_request_refused: Called when the gateway refused the turn
                    because the thread is still busy, so a notifier can retry.
                chat: The chat that answers the turn's approvals and questions,
                    in place of the widgets.
            """
            response = ""
            load_failed = False
            chat_prompts: dict[str, Any] = {}
            stoppable: AbstractContextManager[None] = nullcontext()
            if chat is not None:
                stoppable = _ch_mod.chat_can_stop_turn(chat)
                ask = {"msg": chat, "stop": threading.Event()}
                self._stop_channel_prompt = partial(
                    _ch_mod.stop_channel_interaction, **ask
                )
                chat_prompts = {
                    "channel_hitl_fn": partial(_ch_mod.channel_hitl_prompt, **ask),
                    "channel_ask_user_fn": partial(
                        _ch_mod.channel_ask_user_prompt, **ask
                    ),
                    "approve_all_at_start": _ch_mod.channel_session_granted(chat),
                }
            try:
                # Foreground turns share the legacy default scope. Reset it at
                # the turn boundary; scoped channel stop requests remain armed.
                from ..stream.display import clear_stream_cancel

                clear_stream_cancel()
                self._busy = True
                self._turn_started_at = datetime.now()
                self._status_phase = ResearchPhase.THINKING
                self._render_status()

                # Resolve @file mentions — inject file contents before sending to agent.
                # Use self._dirs (current session) not a startup-captured
                # folder, which becomes stale after /new or /resume.
                if resolve_mentions:
                    _, message_to_send, file_warnings = await asyncio.to_thread(
                        resolve_file_mentions, user_text, str(self._dirs.work_dir)
                    )
                else:
                    message_to_send = user_text
                    file_warnings = []
                await self._refresh_status_snapshot(message_to_send)

                # Block the turn on MCP tools finishing, if still in flight.
                # ``_on_agent_load_failure`` is the sole reporter for load
                # errors; callers just return so the send is dropped.
                try:
                    await self._await_agent_ready()
                except Exception:
                    load_failed = True
                    return ""

                with stoppable:
                    response = await self._stream_with_widgets(
                        message_to_send,
                        display_text=user_text,
                        file_warnings=file_warnings,
                        skip_user_message=skip_user_message,
                        thread_id_override=thread_id_override,
                        rubric_mode=rubric_mode,
                        goal_request=goal_request,
                        bg_processes=bg_processes,
                        notified_async_runs=notified_async_runs,
                        on_request_sent=on_request_sent,
                        on_request_refused=on_request_refused,
                        **chat_prompts,
                    )
            except asyncio.CancelledError:
                if self._stop_channel_prompt is not None:
                    # As in ``_process_channel_message``: closing the app must
                    # not wait for the chat's answer.
                    self._stop_channel_prompt()
                self._append_system("\nInterrupted by user", style="dim italic #ffe082")
            finally:
                self._status_phase = ResearchPhase.IDLE
                try:
                    await self._refresh_status_snapshot(reset_streaming_text=True)
                finally:
                    # Kept until here: Ctrl+C must still find this turn, and
                    # nothing else may take the app before its queue is sent.
                    self._run_task = None
                    self._stop_channel_prompt = None
                    self._busy = False
                    # Ctrl+C empties the queue, so after a stop this sends what
                    # was entered since; a failed load would be retried per entry.
                    if not load_failed:
                        self._drain_queue()
                self._render_status()
                self.query_one("#prompt", ChatTextArea).focus()

            return response

        async def _process_channel_message(self, msg: ChannelMessage) -> None:
            """Process a channel message: stream agent response and reply.

            Display order (matches Rich CLI):
              > message content
              [channel: Received from sender]
              (streaming response)
              [channel: Replied to sender]
            """
            # This message is dealt with below, so the poll may take the next.
            self._channel_turn_scheduled = False
            if self._busy:
                # The poll found the app free, but input handled since then
                # took it. Held for a poll that finds it free, ahead of any
                # message that arrived since.
                self._held_channel_msg = msg
                return
            if not _ch_mod._claim_or_complete_channel_request(msg):
                return
            _ch_mod.remember_channel_origin(self._conversation_tid, msg)
            prompt_stop = threading.Event()
            try:
                # Taken in the step that checked it: nothing ran in between.
                self._busy = True
                self._run_task = asyncio.current_task()
                self._channel_cancel_scope = _ch_mod._channel_message_cancel_scope(msg)
                self._stop_channel_prompt = lambda: _ch_mod.stop_channel_interaction(
                    msg, prompt_stop
                )
                self._turn_started_at = datetime.now()
                self._status_phase = ResearchPhase.THINKING
                await self._refresh_status_snapshot(msg.content)
                self._render_status()

                # Mount user message first, then "Received" label
                container = self.query_one("#chat", VerticalScroll)
                await container.mount(UserMessage(msg.content))
                self._append_system(
                    f"[{msg.channel_type}: Received from {msg.sender}]",
                    style="dim",
                )

                # Build channel callbacks (fire-and-forget to avoid blocking UI)
                def _send_to_channel(coro, label: str) -> None:
                    loop = _ch_mod._bus_loop
                    if not loop:
                        return
                    future = asyncio.run_coroutine_threadsafe(coro, loop)
                    future.add_done_callback(
                        lambda f: (
                            _channel_logger.debug(
                                f"{label} send failed: {f.exception()}"
                            )
                            if not f.cancelled() and f.exception()
                            else None
                        )
                    )

                def _send_thinking(thinking: str) -> None:
                    ch = msg.channel_ref
                    if ch and ch.send_thinking:
                        _send_to_channel(
                            ch.send_thinking_message(
                                sender=msg.chat_id,
                                thinking=thinking,
                                metadata=msg.metadata,
                            ),
                            "Thinking",
                        )

                def _send_todo(items: list[dict]) -> None:
                    from ..channels.consumer import _format_todo_list

                    if msg.channel_ref:
                        _send_to_channel(
                            msg.channel_ref.send_todo_message(
                                sender=msg.chat_id,
                                content=_format_todo_list(items),
                                metadata=msg.metadata,
                            ),
                            "Todo",
                        )

                def _send_media(file_path: str) -> None:
                    if msg.channel_ref:
                        _send_to_channel(
                            msg.channel_ref.send_media(
                                recipient=msg.chat_id,
                                file_path=file_path,
                                metadata=msg.metadata,
                            ),
                            "Media",
                        )

                def _channel_hitl_prompt(action_requests: list, **kwargs):
                    """Send HITL approval prompt to channel user and wait for reply.

                    This runs in a thread (called via asyncio.to_thread) so it can
                    block without freezing the Textual event loop.
                    """
                    return _ch_mod.channel_hitl_prompt(
                        action_requests, msg, stop=prompt_stop, **kwargs
                    )

                from ..stream.display import received_media_state

                received_files = received_media_state(msg.media)

                def _channel_ask_user(ask_user_data: dict) -> dict:
                    """Send ask_user questions to channel user and wait for reply.

                    This runs in a thread (called via asyncio.to_thread) so it can
                    block without freezing the Textual event loop.
                    """
                    return _ch_mod.channel_ask_user_prompt(
                        ask_user_data,
                        msg,
                        received_files=received_files,
                        stop=prompt_stop,
                    )

                # Handle slash commands from channel via the shared
                # dispatcher (same path Rich CLI and headless serve use).
                # Returns True when the command was handled (or errored)
                # and we must NOT fall through to agent streaming.
                _slash_handled = await dispatch_channel_slash_command(
                    msg,
                    agent=None,  # resolved via await_agent_ready on demand
                    thread_id=self._conversation_tid,
                    dirs=self._dirs,
                    checkpointer=self._checkpointer,
                    append_system=self._append_system,
                    start_new_session_cb=self.start_new_session,
                    handle_session_resume_cb=self.handle_session_resume,
                    await_agent_ready=self._await_agent_ready,
                    on_cmd_completed=self._on_channel_cmd_completed,
                    channel_runtime=self._channel_runtime,
                    graph_gateway=self._runtime_gateways.graph_gateway,
                    async_runtime=async_runtime,
                )
                if _slash_handled:
                    # A channel-issued /new or /resume rotates the thread in
                    # the dispatch above; re-bind the now-current thread to
                    # this channel so async-notifier turns on it still forward.
                    _ch_mod.remember_channel_origin(self._conversation_tid, msg)
                    return  # outer finally handles _busy / widget cleanup

                # Non-slash message — streams through the agent, so wait
                # for readiness now.
                try:
                    await self._await_agent_ready()
                except Exception as exc:
                    _set_channel_response(msg.msg_id, f"Error: {exc}")
                    return

                response = ""
                try:
                    response = await self._stream_with_widgets(
                        msg.agent_text,
                        on_thinking_cb=_send_thinking
                        if self._channel_send_thinking
                        else None,
                        on_todo_cb=_send_todo,
                        on_media_cb=_send_media,
                        received_files=received_files,
                        skip_user_message=True,
                        channel_hitl_fn=_channel_hitl_prompt,
                        channel_ask_user_fn=_channel_ask_user,
                        cancel_scope=self._channel_cancel_scope,
                        approve_all_at_start=_ch_mod.channel_session_granted(msg),
                    )
                except Exception as exc:
                    response = f"Error: {exc}"
                    self._append_system(f"Error: {exc}", style="red")

                _set_channel_response(msg.msg_id, response)
                self._append_system(
                    f"[{msg.channel_type}: Replied to {msg.sender}]",
                    style="dim",
                )

            except asyncio.CancelledError:
                # Ctrl+C has ended the prompt already; closing the app has not,
                # and its thread would hold the exit until the prompt times out.
                _ch_mod.stop_channel_interaction(msg, prompt_stop)
                _set_channel_response(msg.msg_id, "Interrupted by user")
                self._append_system("\nInterrupted by user", style="dim italic #ffe082")
            finally:
                self._status_phase = ResearchPhase.IDLE
                try:
                    await self._refresh_status_snapshot(reset_streaming_text=True)
                finally:
                    _ch_mod._complete_channel_request(msg.msg_id)
                    self._channel_cancel_scope = None
                    self._stop_channel_prompt = None
                    self._run_task = None
                    self._busy = False
                    self._drain_queue()
                self._render_status()

        # ── Clipboard (copy on mouse select) ─────────────────

        def on_mouse_up(self, event: MouseUp) -> None:
            """Copy mouse-selected text to clipboard on release."""
            copy_selection_to_clipboard(self)

        def copy_to_clipboard(self, text: str) -> None:
            """Textual's own copy shortcut (Cmd+C in some terminals) calls this too."""
            super().copy_to_clipboard(encodable(text))

        # ── Input handling ─────────────────────────────────────

        async def on_chat_text_area_submitted(
            self, event: ChatTextArea.Submitted
        ) -> None:
            text = event.value.strip()
            prompt = self.query_one("#prompt", ChatTextArea)
            prompt.value = ""
            self._quit_pending = False
            self._history_index = -1
            self._history_saved_input = ""

            if not text:
                return

            if self._busy:
                # Queue the message to send after current turn finishes
                self._queued_messages.append(text)
                self._render_queue_indicator()
                return

            self._dispatch_input(text)

        def _dispatch_input(self, text: str) -> None:
            """Start the command or the turn for *text*: what Enter does, and
            what queued input goes through once the app is free again."""
            if text.startswith("/") and not self._names_skill(text):
                self._hide_completions()
                # Taken in this step, before the task runs: the queue poll
                # starts a turn whenever the app is free, and Ctrl+C looks here.
                self._busy = True
                token = object()
                self._active_command = token
                # Launch as independent task to free the message pump.
                # Commands like /resume mount interactive widgets that need
                # the pump to process key events and message bubbling.
                _task = asyncio.create_task(self._handle_command(text, token))
                self._background_tasks.add(_task)
                _task.add_done_callback(self._background_tasks.discard)
                return

            self._history_suggester.append_entry(text)
            self._start_turn(text)

        def _start_turn(self, text: str, **kwargs: Any) -> None:
            """Schedule a turn the user asked for here; it owns the app from this
            step on."""
            _ch_mod.ask_at_terminal(self._conversation_tid)
            self._own_app(self._run_turn(text, **kwargs))

        def _own_app(self, turn: Coroutine[Any, Any, Any]) -> None:
            """Hand the app to *turn*, a coroutine that runs ``_run_turn``."""
            self._busy = True
            task = asyncio.ensure_future(turn)
            self._run_task = task
            task.add_done_callback(self._release_unstarted_turn)

        def _release_unstarted_turn(self, task: asyncio.Future) -> None:
            # A turn cancelled before its first step never reaches its own
            # cleanup; one that ran has already let go of the handle.
            if self._run_task is task:
                self._run_task = None
                self._busy = False
                self._drain_queue()

        def _drain_queue(self) -> None:
            """Send the next queued input (FIFO) through the submit path."""
            if not self._queued_messages or self._exiting:
                return
            next_msg = self._queued_messages.pop(0)
            self._render_queue_indicator()
            self._dispatch_input(next_msg)

        def _build_file_candidates(self, text: str) -> list:
            """Build CompletionCandidate list for @file mentions."""
            import re as _re

            from ..commands._completion_engine import CompletionCandidate

            candidates = complete_file_mention(text, str(self._dirs.work_dir))
            if not candidates:
                return []
            m = _re.search(r'@"[^"\n]*$|@[^\s"\']*$', text)
            start = m.start() if m else len(text)
            return [
                CompletionCandidate(
                    text=path if path.startswith("@") else f"@{path}",
                    description=type_hint,
                    replace_start=start,
                    replace_end=len(text),
                )
                for path, type_hint in candidates
            ]

        def on_text_area_changed(self, event: ChatTextArea.Changed) -> None:

            text = event.text_area.text
            comp_widget = self.query_one("#completions", Static)

            # Slash-command completions take priority over @file
            if text.startswith("/"):
                from ..commands._completion_engine import compute_completions

                result = compute_completions(
                    text, len(text), workspace=self._dirs.workspace
                )
                if result.kind == "empty" or not result.candidates:
                    self._hide_completions()
                    return

                self._comp_items = result.candidates
                self._comp_index = -1
                c0 = result.candidates[0]
                self._comp_base = text[: c0.replace_start]
                self._render_completions()
                comp_widget.display = True
                return

            # @file mention completion (only for non-command input)
            if "@" in text:
                file_items = self._build_file_candidates(text)
                if file_items:
                    self._comp_items = file_items
                    self._comp_index = -1
                    self._render_completions()
                    comp_widget.display = True
                    return

            self._hide_completions()

        def _render_queue_indicator(self) -> None:
            """Render the queued messages indicator above the input."""
            queued_w = self.query_one("#queued-message", Static)
            if not self._queued_messages:
                queued_w.display = False
                return
            parts: list[tuple[str, str]] = []
            for msg in self._queued_messages:
                msg = " ".join(msg.split())
                preview = msg if len(msg) <= 60 else msg[:57] + "\u2026"
                parts.append(("\u276f ", "bold"))
                parts.append((preview, ""))
                parts.append(("\n", ""))
            parts.append(
                ("  [press up to edit last \u00b7 esc to cancel last]", "dim italic")
            )
            queued_w.update(Text.assemble(*parts))
            queued_w.display = True

        def action_cancel_queued(self) -> None:
            """Cancel the last queued message on Esc."""
            comp_widget = self.query_one("#completions", Static)
            if comp_widget.display:
                self._hide_completions()
                return
            # Cancel ask_user if active (widget handles Escape internally,
            # but this is a safety fallback)
            if self._ask_user_future and not self._ask_user_future.done():
                try:
                    from .widgets.ask_user_widget import AskUserWidget

                    ask_w = self.query_one(AskUserWidget)
                    ask_w.action_cancel()
                except Exception:
                    # Force-resolve the future
                    self._ask_user_future.set_result({"type": "cancelled"})
                return
            # Delegate to focused interactive widget
            focused = self.focused
            if focused is not None:
                from .widgets.approval_widget import ApprovalWidget
                from .widgets.mcp_browser import MCPBrowserWidget
                from .widgets.model_picker import ModelPickerWidget
                from .widgets.skill_browser import SkillBrowserWidget
                from .widgets.thread_selector import ThreadPickerWidget

                if isinstance(focused, ApprovalWidget):
                    focused.action_select_reject()
                    return
                if isinstance(focused, ThreadPickerWidget):
                    focused.action_cancel()
                    return
                if isinstance(focused, SkillBrowserWidget):
                    focused.action_cancel()
                    return
                if isinstance(focused, MCPBrowserWidget):
                    focused.action_cancel()
                    return
                # ModelPickerWidget: when in "Custom Ollama" input mode, its
                # child Input widget owns focus, so ``focused`` isn't the
                # picker itself. Walk the parent chain to find it, then let
                # the widget's own action_cancel decide whether to close the
                # picker (list mode) or just exit input mode.
                picker: ModelPickerWidget | None = None
                if isinstance(focused, ModelPickerWidget):
                    picker = focused
                else:
                    node = focused.parent
                    while node is not None and not isinstance(node, ModelPickerWidget):
                        node = node.parent
                    picker = node
                if picker is not None:
                    prev_mode = getattr(picker, "_mode", "list")
                    picker.action_cancel()
                    # In list mode action_cancel posted Cancelled; resolve the
                    # future immediately to avoid a frame of lag. In input
                    # mode action_cancel flipped back to list — keep picker
                    # open, do NOT close the future.
                    if prev_mode == "list":
                        if (
                            self._model_picker_future
                            and not self._model_picker_future.done()
                        ):
                            self._model_picker_future.set_result(None)
                    return
            if self._queued_messages:
                self._queued_messages.pop()
                self._render_queue_indicator()

        def action_edit_queued(self) -> None:
            """Pop the last queued message back into input for editing."""
            # Handle completion list selection (up key)
            comp_widget = self.query_one("#completions", Static)
            if comp_widget.display and self._comp_items:
                n = len(self._comp_items)
                if self._comp_index <= 0:
                    self._comp_index = n - 1
                else:
                    self._comp_index -= 1
                self._render_completions()
                return

            # Skip if an interactive picker widget has focus
            focused = self.focused
            if focused is not None:
                from .widgets.approval_widget import ApprovalWidget
                from .widgets.ask_user_widget import AskUserWidget
                from .widgets.mcp_browser import MCPBrowserWidget
                from .widgets.model_picker import ModelPickerWidget
                from .widgets.skill_browser import SkillBrowserWidget
                from .widgets.thread_selector import ThreadPickerWidget

                if isinstance(focused, ApprovalWidget):
                    focused.action_move_up()
                    return
                if isinstance(focused, AskUserWidget):
                    focused.action_move_up()
                    return
                if isinstance(focused, ThreadPickerWidget):
                    focused.action_move_up()
                    return
                if isinstance(focused, SkillBrowserWidget):
                    focused.action_move_up()
                    return
                if isinstance(focused, MCPBrowserWidget):
                    focused.action_move_up()
                    return
                # ModelPickerWidget: Up from the Custom Ollama Input child
                # must reach the picker (to exit input mode). See the Esc
                # handler above for the parent-walk rationale.
                picker_up: ModelPickerWidget | None = None
                if isinstance(focused, ModelPickerWidget):
                    picker_up = focused
                else:
                    node = focused.parent
                    while node is not None and not isinstance(node, ModelPickerWidget):
                        node = node.parent
                    picker_up = node
                if picker_up is not None:
                    picker_up.action_move_up()
                    return
            if self._queued_messages:
                last = self._queued_messages.pop()
                prompt = self.query_one("#prompt", ChatTextArea)
                prompt.value = last
                prompt.focus()
                self._render_queue_indicator()
                return

            # History browsing (up key)
            entries = self._history_suggester._entries
            if not entries:
                return
            prompt = self.query_one("#prompt", ChatTextArea)
            if self._history_index == -1:
                # Save current input before entering history
                self._history_saved_input = prompt.value
            if self._history_index + 1 < len(entries):
                self._history_index += 1
                prompt.value = entries[self._history_index]
                prompt.focus()

        def action_down_delegate(self) -> None:
            """Delegate down key to focused interactive widget."""
            # Handle completion list selection (down key)
            comp_widget = self.query_one("#completions", Static)
            if comp_widget.display and self._comp_items:
                self._comp_index = (self._comp_index + 1) % len(self._comp_items)
                self._render_completions()
                return

            focused = self.focused
            if focused is not None:
                from .widgets.approval_widget import ApprovalWidget
                from .widgets.ask_user_widget import AskUserWidget
                from .widgets.mcp_browser import MCPBrowserWidget
                from .widgets.model_picker import ModelPickerWidget
                from .widgets.skill_browser import SkillBrowserWidget
                from .widgets.thread_selector import ThreadPickerWidget

                if isinstance(focused, ApprovalWidget):
                    focused.action_move_down()
                    return
                if isinstance(focused, AskUserWidget):
                    focused.action_move_down()
                    return
                if isinstance(focused, ThreadPickerWidget):
                    focused.action_move_down()
                    return
                if isinstance(focused, SkillBrowserWidget):
                    focused.action_move_down()
                    return
                if isinstance(focused, MCPBrowserWidget):
                    focused.action_move_down()
                    return
                # Same parent-walk rationale as action_edit_queued / cancel.
                picker_down: ModelPickerWidget | None = None
                if isinstance(focused, ModelPickerWidget):
                    picker_down = focused
                else:
                    node = focused.parent
                    while node is not None and not isinstance(node, ModelPickerWidget):
                        node = node.parent
                    picker_down = node
                if picker_down is not None:
                    picker_down.action_move_down()
                    return

            # History browsing (down key)
            if self._history_index >= 0:
                prompt = self.query_one("#prompt", ChatTextArea)
                self._history_index -= 1
                if self._history_index == -1:
                    # Back to saved input
                    prompt.value = self._history_saved_input
                else:
                    prompt.value = self._history_suggester._entries[self._history_index]
                prompt.focus()

        def action_paste_clipboard(self) -> None:
            """Paste text from system clipboard into the input field."""
            text = get_clipboard_text()
            if not text:
                self.notify(
                    "Clipboard is empty or unavailable",
                    severity="warning",
                    timeout=2,
                )
                return

            prompt = self.query_one("#prompt", ChatTextArea)
            prompt.insert(text)
            prompt.focus()

        def action_tab_complete(self) -> None:
            """Handle TAB: apply highlighted completion, or trigger if not visible."""
            comp_widget = self.query_one("#completions", Static)
            if not (comp_widget.display and self._comp_items):
                # Try to trigger completions from current input
                prompt = self.query_one("#prompt", ChatTextArea)
                if prompt.disabled:
                    return
                prompt.focus()
                text = prompt.value
                if text.startswith("/"):
                    from ..commands._completion_engine import compute_completions

                    result = compute_completions(
                        text, len(text), workspace=self._dirs.workspace
                    )
                    if result.kind != "empty" and result.candidates:
                        self._comp_items = result.candidates
                        self._comp_index = -1
                        self._comp_base = text[: result.candidates[0].replace_start]
                        self._render_completions()
                        comp_widget.display = True
                elif "@" in text:
                    file_items = self._build_file_candidates(text)
                    if file_items:
                        self._comp_items = file_items
                        self._comp_index = -1
                        self._render_completions()
                        comp_widget.display = True
                return
            if self._comp_index < 0:
                self._comp_index = 0
            self._render_completions()
            self._apply_selected_completion()
            selected = self._comp_items[self._comp_index]
            is_file_dir = selected.text.startswith("@") and selected.text.rstrip(
                '"'
            ).endswith("/")
            if is_file_dir:
                return
            if selected.text.startswith("@"):
                self._hide_completions()

        def _handle_completion_enter(self) -> bool:
            """Called by ChatTextArea before submitting on Enter.

            If a completion is active and an item is selected, apply it
            and suppress the submit.  If the list is visible but nothing
            is selected (index == -1), select the first item instead of
            submitting the raw prefix.

            Returns:
                True to suppress submit, False to allow it.
            """
            comp_widget = self.query_one("#completions", Static)
            if not (comp_widget.display and self._comp_items):
                return False

            if self._comp_index < 0:
                self._comp_index = 0

            selected = self._comp_items[self._comp_index]
            is_file_dir = selected.text.startswith("@") and selected.text.rstrip(
                '"'
            ).endswith("/")
            with self.prevent(ChatTextArea.Changed):
                self._apply_selected_completion()
            if not is_file_dir:
                self._hide_completions()
            return True

        def _apply_selected_completion(self) -> None:
            """Apply the currently selected completion to the input field.

            Callers are responsible for suppressing or allowing Changed
            events (e.g. ``self.prevent(ChatTextArea.Changed)`` around
            the call when the popup should stay hidden).
            """
            if self._comp_index < 0 or self._comp_index >= len(self._comp_items):
                return
            candidate = self._comp_items[self._comp_index]
            prompt = self.query_one("#prompt", ChatTextArea)

            if candidate.text.startswith("@"):
                import re as _re

                is_dir = candidate.text.rstrip('"').endswith("/")
                suffix = "" if is_dir else " "
                current = prompt.value
                m = _re.search(r'@"[^"\n]*$|@[^\s"\']*$', current)
                if m:
                    new_val = current[: m.start()] + candidate.text + suffix
                else:
                    new_val = current + candidate.text + suffix
                prompt.value = new_val
            else:
                prompt.value = self._comp_base + candidate.text + " "

        def _hide_completions(self) -> None:
            self._comp_items = []
            self._comp_index = -1
            self._comp_last_height = 0
            comp_widget = self.query_one("#completions", Static)
            was_visible = comp_widget.display
            comp_widget.display = False
            # Called on every ordinary input change — only a popup that was
            # actually visible changed the chat viewport.
            if was_visible:
                self.call_after_refresh(self._normalize_chat_after_popup)

        def _completion_max_rows(self) -> int:
            return _completion_row_budget(int(getattr(self.size, "height", 0) or 0))

        def _render_completions(self) -> None:
            comp_text = _render_completion_text(
                self._comp_items, self._comp_index, self._completion_max_rows()
            )
            self.query_one("#completions", Static).update(comp_text)
            # Selection-only navigation keeps the height — skip the (cheap
            # but per-keystroke) normalize unless the viewport can change.
            n_lines = len(comp_text.plain.splitlines()) if comp_text.plain else 0
            if n_lines != self._comp_last_height:
                self._comp_last_height = n_lines
                self.call_after_refresh(self._normalize_chat_after_popup)

        def _normalize_chat_after_popup(self) -> None:
            try:
                container = self.query_one("#chat", VerticalScroll)
            except Exception:
                return
            _normalize_chat_scroll(container)

        # ── Slash commands ─────────────────────────────────────

        def _names_skill(self, text: str) -> bool:
            """True for ``/skill-name`` input that should reach the agent."""
            from ..commands.skill_slash import skill_slash_names

            return bool(skill_slash_names(text, self._dirs.workspace))

        async def _handle_command(self, command: str, token: object) -> None:
            """Run one slash command; *token* is the ownership its dispatcher took."""
            if self._active_command is not token:
                # Ctrl+C released the app before this command took a step.
                return
            # Echo the command so the user sees what they ran
            self._append_system(command.strip(), style="cyan")

            # Block new user input while the command runs (important for slow
            # commands like /compact that call an LLM internally).
            prompt_widget = self.query_one("#prompt", ChatTextArea)
            self._busy = True
            prompt_widget.disabled = True
            self._render_status()
            goal_request: dict[str, Any] | None = None
            load_failed = False

            try:
                # Only gate on agent readiness for commands that need it —
                # recovery commands like ``/mcp add`` must run even when
                # ``_await_agent_ready`` would hang on a broken MCP load.
                parsed = cmd_manager.resolve(command)
                cmd = None
                cmd_args: list[str] = []
                # An already-loaded agent is handed over without waiting; only
                # commands that need one block on the load.
                agent = self._agent_loader.agent
                if parsed is not None:
                    cmd, cmd_args = parsed
                if cmd is not None and cmd.needs_agent(cmd_args):
                    self._command_awaiting_agent = token
                    try:
                        agent = await self._await_agent_ready()
                    except Exception:
                        # ``_on_agent_load_failure`` already surfaced the error.
                        load_failed = True
                        return
                    finally:
                        if self._command_awaiting_agent is token:
                            self._command_awaiting_agent = None
                    if self._active_command is not token:
                        # Ctrl+C released the app while the agent loaded.
                        return
                ctx = CommandContext(
                    agent=agent,
                    thread_id=self._conversation_tid,
                    ui=self,
                    dirs=self._dirs,
                    checkpointer=self._checkpointer,
                    input_tokens_hint=self._status_last_input_tokens,
                    channel_runtime=self._channel_runtime,
                    graph_gateway=self._runtime_gateways.graph_gateway,
                    async_runtime=async_runtime,
                )

                if await cmd_manager.execute(command, ctx):
                    if cmd is None:
                        return
                    # Compared with the agent the command was handed: /new and
                    # /resume restart the load, which empties the loader.
                    await _sync_tui_command_completion(self, ctx, agent, cmd)
                    goal_request = ctx.goal_request
                    return

                self._append_system(f"Unknown command: {command}", style="yellow")
                self._render_status()
            finally:
                owner = self._active_command is token
                turn = self._run_task is not None and not self._run_task.done()
                asking = (
                    self._ask_user_future is not None
                    or self._approval_future is not None
                )
                # A command that lost its token gives the input back unless a
                # command or an open question holds it off.
                if not self._exiting and (
                    owner or ((not self._busy or turn) and not asking)
                ):
                    prompt_widget.disabled = False
                    prompt_widget.focus()
                if owner:
                    self._active_command = None
                    if goal_request is not None and not self._exiting:
                        # Scheduled in this same step: the app stays taken.
                        self._start_turn(
                            "",
                            skip_user_message=True,
                            resolve_mentions=False,
                            goal_request=goal_request,
                        )
                    else:
                        self._busy = False
                        # A failed load would be retried per entry, as in _run_turn.
                        if not load_failed:
                            self._drain_queue()

        async def _render_history(self, thread_id_value: str) -> None:
            """Render conversation history from a saved thread, as a live
            turn shows it: messages, thinking panels and tool calls with
            their results. Sub-agent work inside a ``task`` is not stored.
            """
            messages = await self._runtime_gateways.graph_gateway.get_thread_messages(
                thread_id_value
            )
            if not messages:
                return

            from ..stream.replay import history_events

            HISTORY_WINDOW = 50
            TOOLS_PER_TURN = 10
            # Older turns show a line for their calls and no thinking: each
            # widget costs layout.
            FULL_TURNS = 5
            container = self.query_one("#chat", VerticalScroll)

            events = await asyncio.to_thread(history_events, messages)
            # The window counts user and assistant messages and summaries; the
            # thinking and tool calls between them come along.
            shown = [
                i
                for i, event in enumerate(events)
                if event["type"] in ("user_message", "summarization", "text")
            ]
            if len(shown) > HISTORY_WINDOW:
                start = shown[-HISTORY_WINDOW]
                while start > 0 and events[start - 1]["type"] == "thinking":
                    start -= 1
                events = events[start:]
                await container.mount(
                    SystemMessage(
                        f"── ... {len(shown) - HISTORY_WINDOW} earlier messages ──",
                        msg_style="dim",
                    )
                )
            else:
                await container.mount(
                    SystemMessage("── Conversation history ──", msg_style="dim")
                )

            # One of the last FULL_TURNS turns shows its last TOOLS_PER_TURN
            # calls, an older one none; a line stands in for the rest, at the
            # first of them.
            turns: list[list[int]] = [[]]
            turn_starts = [0]
            for i, event in enumerate(events):
                # A harness label (a pinned skill, rubric feedback) is no turn.
                if event["type"] == "summarization" or (
                    event["type"] == "user_message" and not event.get("label")
                ):
                    turns.append([])
                    turn_starts.append(i)
                elif event["type"] == "tool_call":
                    turns[-1].append(i)
            recent_start = turn_starts[max(0, len(turns) - FULL_TURNS)]
            hidden: set[int] = set()
            hidden_lines: dict[int, str] = {}
            for n, calls in enumerate(turns):
                kept = TOOLS_PER_TURN if n >= len(turns) - FULL_TURNS else 0
                extra = calls[: max(0, len(calls) - kept)]
                if extra:
                    hidden.update(extra)
                    which = "earlier tool calls" if kept else "tool calls"
                    hidden_lines[extra[0]] = f"  ... {len(extra)} {which}"

            tool_widgets: dict[str, ToolCallWidget] = {}
            with self.app.batch_update():
                for i, event in enumerate(events):
                    event_type = event["type"]
                    if event_type == "user_message":
                        if event.get("label"):
                            await container.mount(
                                SystemMessage(event["label"], msg_style="dim")
                            )
                        else:
                            await container.mount(UserMessage(event["content"]))
                    elif event_type == "thinking":
                        if show_thinking and i >= recent_start:
                            w = ThinkingWidget(show_thinking=True)
                            await container.mount(w)
                            w.append_text(event["content"])
                            w.finalize()
                    elif event_type == "summarization":
                        sw = SummarizationWidget()
                        await container.mount(sw)
                        sw.append_text(event["content"])
                        sw.finalize()
                    elif event_type == "text":
                        await container.mount(
                            AssistantMessage(event["content"].strip())
                        )
                    elif event_type == "tool_call":
                        if i in hidden_lines:
                            await container.mount(
                                SystemMessage(hidden_lines[i], msg_style="dim")
                            )
                        # Some providers number call ids per message, so an id
                        # can come back; the earlier call got no result.
                        earlier = tool_widgets.pop(event["id"], None)
                        if earlier is not None:
                            earlier.set_interrupted()
                        if i in hidden:
                            continue
                        tw = ToolCallWidget(event["name"], event["args"], event["id"])
                        await container.mount(tw)
                        tool_widgets[event["id"]] = tw
                    elif event_type == "tool_result":
                        tw = tool_widgets.pop(event["id"], None)
                        if tw is None:
                            continue
                        ended = event.get("ended")
                        if ended == "rejected":
                            tw.set_rejected()
                        elif ended == "interrupted":
                            tw.set_interrupted()
                        elif event["success"]:
                            tw.set_success(event["content"])
                        else:
                            tw.set_error(event["content"])
            # Calls with no result recorded.
            for tw in tool_widgets.values():
                tw.set_interrupted()

            await container.mount(
                SystemMessage("── End of history ──", msg_style="dim")
            )
            # Anchor so the viewport pins to the bottom as Markdown-heavy
            # AssistantMessages finish their async layout reflows.
            self._anchor_chat(container)

        # ── Quit handling ──────────────────────────────────────

        def _arm_quit_pending(self, shortcut: str) -> None:
            """Set the pending-quit flag and show a matching hint."""
            self._quit_pending = True
            quit_timeout = 3  # seconds
            self.notify(f"Press {shortcut} again to quit", timeout=quit_timeout)
            self.set_timer(
                quit_timeout,
                lambda: setattr(self, "_quit_pending", False),
            )

        def force_quit(self) -> None:
            """Exit immediately without double-press confirmation (used by /exit command)."""
            self._do_exit()

        def _do_exit(self) -> None:
            """Clean up channels, unregister callbacks, and exit."""
            self._exiting = True
            self._channel_start_stop.set()
            event_sink.set_fallback_display(None)
            if self._channel_timer is not None:
                self._channel_timer.stop()
                self._channel_timer = None
            self._channel_start_results.clear()
            if _channels_is_running():
                try:
                    _channels_stop(runtime=self._channel_runtime)
                except Exception:
                    pass
            self.exit()

        def action_request_quit(self) -> None:
            if self._busy:
                self._quit_pending = False
                # Clear all queued messages on interrupt
                if self._queued_messages:
                    self._queued_messages.clear()
                    self._render_queue_indicator()
                if self._run_task is not None and not self._run_task.done():
                    from ..stream.display import request_stream_cancel

                    if self._stop_channel_prompt is not None:
                        self._stop_channel_prompt()
                    request_stream_cancel(self._channel_cancel_scope)
                    approval = self._approval_future
                    if approval is None:
                        self._run_task.cancel()
                    elif not approval.done():
                        # Ctrl+C on an open approval refuses it. The turn then
                        # ends on the stop flag, in a task nobody cancelled;
                        # so does one that finds the approval answered.
                        approval.set_result(None)
                else:
                    # Busy without a live turn: a slash command loses the
                    # app (it starts no run), and so does a finished handle.
                    loading = (
                        self._active_command is not None
                        and self._command_awaiting_agent is self._active_command
                    )
                    self._run_task = None
                    self._active_command = None
                    self._busy = False
                    prompt = self.query_one("#prompt", ChatTextArea)
                    if loading:
                        # A command's agent load may never end; past it, the
                        # command's own widget may still need the input off.
                        prompt.disabled = False
                    prompt.focus()
                    self._render_status()
                    self._append_system(
                        "\nInterrupted by user", style="dim italic #ffe082"
                    )
                return
            # Double Ctrl+C to quit
            if self._quit_pending:
                self._do_exit()
            else:
                self._arm_quit_pending("Ctrl+C")

        # ── Banner & status ────────────────────────────────────

        async def _refresh_status_snapshot(
            self,
            pending_user_text: str | None = None,
            *,
            reset_streaming_text: bool = True,
        ) -> None:
            """Recompute persistent status metrics for the active thread."""
            pending = (pending_user_text or "").strip()
            if pending:
                if self._status_last_input_tokens is not None:
                    self._status_base_snapshot = apply_user_text_to_snapshot(
                        make_usage_status_snapshot(
                            self._status_last_input_tokens,
                            model_name=self._current_model,
                        ),
                        pending,
                    )
                else:
                    self._status_base_snapshot = await build_session_status_snapshot(
                        self._conversation_tid,
                        model_name=self._current_model,
                        pending_user_text=pending,
                        graph_gateway=self._runtime_gateways.graph_gateway,
                    )
            elif self._status_last_input_tokens is not None:
                self._status_base_snapshot = make_usage_status_snapshot(
                    self._status_last_input_tokens,
                    model_name=self._current_model,
                )
            else:
                self._status_base_snapshot = await build_session_status_snapshot(
                    self._conversation_tid,
                    model_name=self._current_model,
                    graph_gateway=self._runtime_gateways.graph_gateway,
                )
            if reset_streaming_text:
                self._status_streaming_text = ""
            self._rebuild_status_snapshot()
            await self._acknowledge_rubric(self._conversation_tid)

        def _rubric_configurable_extra(
            self, thread_id: str | None, mode: str | None
        ) -> dict[str, Any] | None:
            """The run marker and pending ``/rubric`` operations for *thread_id*."""
            return thread_run_extra(
                self._channel_runtime.rubric,
                self._runtime_gateways.graph_gateway,
                thread_id=thread_id,
                current_thread_id=self._conversation_tid,
                mode=mode,
            )

        async def _refresh_rubric_badge(self) -> None:
            await self._acknowledge_rubric(self._conversation_tid)
            self._render_status()

        async def _acknowledge_rubric(self, thread_id: str | None) -> None:
            """Drop operations the thread applied; refresh its status-bar badge."""
            await acknowledge_applied(
                self._channel_runtime.rubric,
                self._rubric_badges,
                self._runtime_gateways.graph_gateway,
                agent=self._agent_loader.agent,
                dirs=self._dirs,
                thread_id=thread_id,
            )

        def _set_status_usage_baseline(self, input_tokens: int) -> None:
            """Promote the latest real prompt usage into the status-bar base."""
            if input_tokens <= 0:
                return
            self._status_last_input_tokens = input_tokens
            self._status_base_snapshot = make_usage_status_snapshot(
                input_tokens,
                model_name=self._current_model,
            )
            self._rebuild_status_snapshot()

        def update_status_after_compact(self, tokens_after: int) -> None:
            """Update the status bar immediately after a successful /compact.

            Called by CompactCommand so the bar reflects the reduced context
            without waiting for the next LLM call.
            """
            if tokens_after <= 0:
                return
            self._status_last_input_tokens = tokens_after
            self._status_base_snapshot = make_usage_status_snapshot(
                tokens_after,
                model_name=self._current_model,
            )
            self._rebuild_status_snapshot()

        def update_status_after_model_change(
            self, new_model: str, new_provider: str | None = None
        ) -> None:
            """Update the status bar and welcome banner after /model switches the LLM."""
            self._current_model = new_model
            if new_provider is not None:
                self._current_provider = new_provider
            self._status_base_snapshot = make_empty_status_snapshot(new_model)
            self._rebuild_status_snapshot()
            self._render_welcome()

        def _set_status_streaming_text(self, text: str | None) -> None:
            """Update in-flight assistant text shown in the context bar."""
            new_text = text or ""
            if new_text == self._status_streaming_text:
                return
            self._status_streaming_text = new_text
            self._rebuild_status_snapshot()

        def _rebuild_status_snapshot(self) -> None:
            """Compose the displayed snapshot from base state + live overlay."""
            self._status_snapshot = apply_assistant_text_to_snapshot(
                self._status_base_snapshot,
                self._status_streaming_text,
            )
            self._render_status()

        def _render_welcome(self) -> None:
            channels_info: list[tuple[str, bool, str]] | None = None
            try:
                current = get_channel_startup_results()
                if current:
                    self._channel_start_results = current
                if self._channel_start_results:
                    channels_info = self._channel_start_results
                else:
                    from ..config import load_config

                    cfg = load_config()
                    if cfg and cfg.channel_enabled:
                        types = [
                            t.strip()
                            for t in cfg.channel_enabled.split(",")
                            if t.strip()
                        ]
                        if types:
                            channels_info = [(ct, False, "configured") for ct in types]
            except Exception:
                pass

            welcome = self.query_one("#welcome", Static)
            welcome.update(
                _build_welcome_banner(
                    thread_id=self._conversation_tid,
                    workspace_dir=str(self._dirs.work_dir),
                    mode=mode,
                    model=self._current_model,
                    provider=self._current_provider,
                    ui_backend="tui",
                    channels=channels_info,
                )
            )

        async def _render_history_then_pending_notice(self, thread_id: str) -> None:
            await self._render_history(thread_id)
            self._append_pending_skill_proposals_notice()

        def _append_pending_skill_proposals_notice(self) -> None:
            from .commands import _pending_skill_proposals_message

            message = _pending_skill_proposals_message(self._dirs.workspace.root)
            if message:
                self._append_system(message, style="yellow")

        def _render_status(self) -> None:
            try:
                status = self.query_one("#status", Static)
            except NoMatches:
                # The 1 s refresh can fire while the app is being torn down.
                return
            width = (
                getattr(status.size, "width", 0)
                or getattr(status.content_region, "width", 0)
                or getattr(self.screen.size, "width", 0)
                or 80
            )
            # MCP load progress lives in the dedicated MCPLoaderWidget
            # above the input bar — no need to duplicate it here.
            if self._busy:
                hint_label, hint_style = self._phase_hint_label()
            else:
                hint_label = "/help for commands"
                hint_style = f"on {STATUS_BAR_BG} {STATUS_HINT_IDLE}"

            hint = Text.assemble(
                (hint_label, hint_style),
            )
            if (
                self._busy
                and self._status_phase != ResearchPhase.THINKING
                and self._new_content_below
            ):
                hint.append(" │ ", style=f"on {STATUS_BAR_BG} {STATUS_DIM}")
                hint.append(
                    "↓ New content below",
                    style=f"on {STATUS_BAR_BG} {STATUS_GOOD} bold",
                )
            hint.append(" │ ", style=f"on {STATUS_BAR_BG} {STATUS_DIM}")
            remaining_width = max(1, width - len(hint.plain))
            metrics = build_status_text(
                self._status_snapshot,
                self._status_started_at,
                remaining_width,
                rubric_badge=self._rubric_badges.get(self._conversation_tid),
            )
            line = Text(no_wrap=True, overflow="crop")
            line.append_text(hint)
            line.append_text(metrics)
            status.update(line)

        def _phase_hint_label(self) -> tuple[str, str]:
            """Return (label, style) for the current research phase."""
            phase = self._status_phase
            busy_style = f"on {STATUS_BAR_BG} {STATUS_HINT_BUSY} bold"
            elapsed = ""
            if self._turn_started_at:
                elapsed = f" ({format_duration_compact(self._turn_started_at)})"

            match phase:
                case ResearchPhase.THINKING:
                    return f"Thinking...{elapsed}", busy_style
                case ResearchPhase.RESEARCHING:
                    return f"Researching...{elapsed}", busy_style
                case ResearchPhase.WRITING:
                    return (
                        f"Writing report...{elapsed}",
                        f"on {STATUS_BAR_BG} {STATUS_HINT_WRITING} bold",
                    )
                case _:
                    # Fallback for busy state with no specific phase (e.g. slash commands)
                    return f"Working...{elapsed}", busy_style

    # ── Entry point ─────────────────────────────────────────

    async def _amain() -> None:
        async with get_checkpointer() as checkpointer:
            effective_dirs = dirs
            effective_thread_id: str | None = None
            resumed = False
            resume_warning = ""
            if thread_id:
                resolution = await graph_gateway.resolve_thread(thread_id)
                if resolution.thread_id:
                    meta = (
                        await graph_gateway.get_thread_metadata(resolution.thread_id)
                        or {}
                    )
                    stored = SessionDirs.from_stored(
                        meta.get("workspace_dir"), meta.get("run_dir")
                    )
                    refusal: str | None = None
                    if stored is not None:
                        effective_dirs = stored
                        # Register the resumed project with the background
                        # agent server BEFORE the Textual app takes over the
                        # terminal, so background workers and deployed
                        # sub-agents work there.
                        from ..langgraph_dev.registration import (
                            ServerUnusableError,
                        )
                        from .commands import _register_or_keep_session

                        try:
                            if not await _register_or_keep_session(
                                config,
                                target=stored,
                                current=dirs,
                                backend=gateway_backend,
                            ):
                                resume_warning = (
                                    "The background agent server is unavailable "
                                    "for this project; resumed the session, but async subagents "
                                    "and EvoMemory workers may be unavailable."
                                )
                        except (ServerUnusableError, OSError) as exc:
                            refusal = str(exc)
                    if refusal is not None:
                        # Fall through to the ``effective_thread_id is None``
                        # branch below, which generates a fresh thread in the
                        # original launch workspace: the requested
                        # ``--thread-id`` resume is what we refuse.
                        effective_dirs = dirs
                        resume_warning = (
                            f"Resume of thread '{thread_id}' refused: {refusal} "
                            "Starting a new session."
                        )
                    else:
                        effective_thread_id = resolution.thread_id
                        resumed = True
                        if effective_dirs != dirs:
                            # The thread works in its own folders, so the run
                            # folder made at startup stays unused.
                            from .agent import _remove_unused_run_dir

                            _remove_unused_run_dir(dirs.run_dir)
                elif resolution.matches:
                    resume_warning = (
                        f"Thread prefix '{thread_id}' is ambiguous "
                        f"({', '.join(resolution.matches)}). Starting new session."
                    )
                else:
                    resume_warning = (
                        f"Thread '{thread_id}' not found. Starting new session."
                    )
            if not effective_thread_id:
                effective_thread_id = await graph_gateway.create_thread(
                    GraphTarget(**effective_dirs.metadata())
                )

            # The TUI opens instantly and starts MCP loading in the
            # background; ``on_mount`` in the app kicks off the real
            # ``load_agent`` call and awaits it before the first turn.
            app = EvoTextualInteractiveApp(
                thread_id_value=effective_thread_id,
                dirs=effective_dirs,
                checkpointer=checkpointer,
                runtime_gateways=runtime_gateways,
                channel_send_thinking_value=channel_send_thinking,
                resumed=resumed,
                resume_warning=resume_warning,
            )
            from .tui_logging import tui_warning_notifications

            try:
                # Around run_async: only after _shutdown closes the driver is the
                # alternate screen surely left, and buffered records print after that.
                with tui_warning_notifications(app):
                    await app.run_async()
            finally:
                from .resume_hint import print_resume_hint

                # Best-effort resume hint — guarded so failures here (e.g.
                # DB teardown race during abnormal shutdown) cannot shadow
                # the original run_async traceback.
                exit_tid = getattr(app, "_conversation_tid", None)
                hint_tid: str | None = None
                if exit_tid:
                    try:
                        if await graph_gateway.thread_exists(exit_tid):
                            hint_tid = exit_tid
                    except Exception:
                        _channel_logger.debug(
                            "resume-hint thread_exists lookup failed",
                            exc_info=True,
                        )
                try:
                    print_resume_hint(hint_tid)
                except Exception:
                    _channel_logger.debug("print_resume_hint failed", exc_info=True)

    asyncio.run(_amain())
