"""Rich display functions for streaming CLI output.

Contains all rendering logic: tool call lines, sub-agent sections,
todo panels, streaming display layout, and final results display.
Also provides the shared console and formatter globals.
"""

import asyncio
import concurrent.futures
import inspect
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar

from rich.console import Group  # type: ignore[import-untyped]
from rich.live import Live  # type: ignore[import-untyped]
from rich.markdown import Markdown  # type: ignore[import-untyped]
from rich.panel import Panel  # type: ignore[import-untyped]
from rich.spinner import Spinner  # type: ignore[import-untyped]
from rich.text import Text  # type: ignore[import-untyped]

from ..cancellation import bind_cancel_event
from ..gateway import GraphGateway, GraphRunInput, GraphTarget, RunRequest, TurnPause
from ..runtime import AsyncRuntime, RuntimeHandle
from .console import console
from .diff_format import build_edit_diff, diff_text
from .formatter import ToolResultFormatter
from .state import (
    StreamState,
    SubAgentState,
    _build_todo_stats,
    _parse_todo_items,
)
from .utils import (
    EXECUTE_STATUS,
    TYPING_PAUSE,
    DisplayLimits,
    ToolStatus,
    _tool_path_arg,
    approval_target,
    failure_summary,
    format_tool_compact,
    format_tool_compact_with_result,
    is_success,
)

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from ..backends import ParkedCloseReason
    from ..channels.interaction import ApprovalOutcome

# ---------------------------------------------------------------------------
# Shared globals
# ---------------------------------------------------------------------------

# Media file extensions that should trigger on_file_write callback
_MEDIA_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bmp",
    ".svg",
    ".pdf",
    ".mp3",
    ".wav",
    ".mp4",
}

# File tool results that may name a media file to send to the channel.
_MEDIA_TOOLS = ("write_file", "read_file")
_MEDIA_RESULT_EVENTS = ("tool_result", "subagent_tool_result")


class MediaSnapshot(str):
    """An attachment copy kept alive by the senders that still need its path.

    A completed send deletes it immediately. If a send never starts or stops
    waiting, the last reference (or process exit) releases the copy instead.
    """

    source: str
    delete: weakref.finalize


def _snapshot_media_file(path: str) -> MediaSnapshot | None:
    """Keep the original filename in a separate directory per delivery."""
    folder = None
    try:
        folder = tempfile.mkdtemp(prefix="evosci-media-")
        copy = shutil.copyfile(path, Path(folder, Path(path).name))
    except OSError:
        _logger.warning(
            "Could not copy media file %s for delivery", path, exc_info=True
        )
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)
        return None

    snapshot = MediaSnapshot(str(copy))
    snapshot.source = path
    snapshot.delete = weakref.finalize(
        snapshot, shutil.rmtree, folder, ignore_errors=True
    )
    return snapshot


_T = TypeVar("_T")
_QuestionRunner = Callable[[Any], Any]


def tool_result_file_path(state: StreamState, event: dict[str, Any]) -> str:
    """The path named by the file tool call a tool result event answers.

    One model step can hold several calls of a tool, so the call is found
    by the result's id.
    """
    call_id = event.get("id")
    if not call_id:
        return ""
    for tc in _result_tool_calls(state, event):
        if tc.get("id") == call_id:
            return _tool_path_arg(tc.get("args"))
    return ""


def _result_tool_calls(state: StreamState, event: dict[str, Any]) -> list[dict]:
    """The tool calls of the agent a result event belongs to.

    A sub-agent's calls live on its own state, found by ``instance_id``.
    """
    if event.get("type") != "subagent_tool_result":
        return state.tool_calls
    instance_id = event.get("instance_id")
    for sa in state.subagents:
        if sa.instance_id == instance_id:
            return sa.tool_calls
    return []


def resolve_media_path(
    path: str,
    work_dir: str | Path | None,
    *,
    media_dir: str | Path | None = None,
    routes: dict[str, Any] | None = None,
    dangerous: bool = False,
    tool_name: str | None = None,
) -> str:
    """The file on disk a file tool's *path* names, or ``""`` if there is none.

    The path is mapped as the sandbox maps it (see
    :func:`~EvoScientist.backends.sandbox_file_path`), so only a file inside
    ``work_dir`` or ``media_dir`` is found. In dangerous mode a host path is
    the real file it names. A path under one of the agent's *routes* names
    that route's tier file instead.
    """
    if work_dir is None:
        return ""
    from ..backends import sandbox_file_path

    real_path = sandbox_file_path(
        path,
        work_dir,
        media_dir=media_dir,
        dangerous=dangerous,
        routes=routes,
        tool_name=tool_name,
    )
    return str(real_path) if real_path is not None and real_path.is_file() else ""


def _file_state(path: str | Path) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Which file *path* names (device, inode) and its size and modification time.

    ``None`` when there is no file, or when its filesystem gives no inode number.
    """
    try:
        status = os.stat(path)
    except (OSError, ValueError):
        return None
    if not status.st_ino:
        return None
    return (status.st_dev, status.st_ino), (status.st_size, status.st_mtime_ns)


ReceivedFiles: TypeAlias = dict[tuple[int, int], tuple[int, int]]
"""A turn's received files: file id ``(device, inode)`` -> ``(size, mtime_ns)``."""


def received_media_state(
    received_media: Iterable[str] | None,
) -> ReceivedFiles:
    """The received files as they are when recorded for the current turn.

    Keyed by the file itself, so a read matches however the agent spells it.
    """
    return dict(filter(None, map(_file_state, received_media or ())))


def record_received_media(
    received_files: ReceivedFiles | None,
    media: Iterable[str] | None,
) -> None:
    """Add files the user sent mid-turn to the turn's received files."""
    if received_files is not None:
        received_files.update(received_media_state(media))


def forward_media_result(
    state: StreamState,
    event: dict[str, Any],
    media_sent: set[str],
    send_fn: Callable[[str], Any],
    work_dir: str | Path | None,
    *,
    media_dir: str | Path | None = None,
    routes: dict[str, Any] | None = None,
    dangerous: bool = False,
    received_files: ReceivedFiles | None = None,
) -> None:
    """Send the media file a successful file tool result names to the channel.

    Covers ``write_file`` and ``read_file`` results of the main agent and of
    sub-agents; *state* must already hold the event. Each path is sent once
    per turn, tracked in *media_sent*. Every channel surface (the Rich loop,
    the TUI, the standalone runner) forwards through this function, so they
    all resolve paths the same way: as the agent's backend does, with *routes*
    in front of the sandbox rooted at *work_dir* with *media_dir*, in
    dangerous mode when *dangerous* is set.

    A file in *received_files* (:func:`received_media_state`) came from the
    user during this turn; a read of it is not sent back while it is
    still as it arrived.
    """
    if (
        event.get("type") not in _MEDIA_RESULT_EVENTS
        or event.get("name") not in _MEDIA_TOOLS
        or not event.get("success")
    ):
        return
    path = tool_result_file_path(state, event)
    if not path:
        return
    if os.path.splitext(path)[1].lower() not in _MEDIA_EXTENSIONS:
        return
    real_path = resolve_media_path(
        path,
        work_dir,
        media_dir=media_dir,
        dangerous=dangerous,
        routes=routes,
        tool_name=event.get("name"),
    )
    if not real_path or real_path in media_sent:
        return
    if event.get("name") == "read_file" and received_files:
        state_now = _file_state(real_path)
        if state_now and received_files.get(state_now[0]) == state_now[1]:
            return
    snapshot = _snapshot_media_file(real_path)
    if snapshot is None:
        state.failed_media_copies.add(real_path)
        return
    state.failed_media_copies.discard(real_path)
    media_sent.add(real_path)
    send_fn(snapshot)


async def forward_async_writes(
    gateway: GraphGateway,
    target: GraphTarget,
    thread_id: str,
    media_sent: set[str],
    send_fn: Callable[[str], Any],
    work_dir: str | Path | None,
    *,
    since: str,
    announced: dict[str, str] | None,
    media_dir: str | Path | None,
    routes: dict[str, Any] | None,
    received_files: ReceivedFiles | None,
    failed_media_copies: set[str],
) -> None:
    """Forward media opened or written by the sub-agent runs this turn reports.

    See :func:`~EvoScientist.cli.async_notifier.runs_reported_by_turn` for
    *since* and *announced*. The runs used the server's sandbox.
    """
    from ..cli.async_notifier import runs_reported_by_turn

    runs = await runs_reported_by_turn(
        gateway, target, thread_id, since=since, announced=announced
    )
    for task_id, run_id in runs.items():
        try:
            events = await gateway.get_run_events(task_id, run_id)
        except Exception:
            _logger.warning(
                "Could not read async run %s for media", run_id, exc_info=True
            )
            continue
        child = StreamState()
        child.failed_media_copies = failed_media_copies
        for event in events:
            if event.get("name") not in _MEDIA_TOOLS:
                continue
            child.handle_event(event)
            forward_media_result(
                child,
                event,
                media_sent,
                send_fn,
                work_dir,
                media_dir=media_dir,
                routes=routes,
                received_files=received_files,
            )


class _ApprovalUnanswered(Exception):
    """The approval prompt could not be read (no terminal), so nobody declined."""


class _StreamPromptCancelled(Exception):
    """Internal control flow for an owned terminal prompt cancellation."""


def _update_final_live_frame(
    live: Any,
    final_display: Any,
    stream_handle: RuntimeHandle[Any] | None,
) -> None:
    """Render the final frame unless this owned stream was cancelled."""
    if stream_handle is not None and stream_handle.cancelled():
        return
    live.update(final_display)
    live.refresh()


def _graph_target_for_local_agent(
    agent: "CompiledStateGraph | None",
    metadata: dict[str, object] | None = None,
) -> GraphTarget:
    folders: dict[str, str] = {}
    if metadata is not None:
        for key in ("workspace_dir", "run_dir"):
            value = metadata.get(key)
            if isinstance(value, str) and value:
                folders[key] = value
    return GraphTarget(local_graph=agent, **folders)


# LLM output sometimes omits the CommonMark-required space after `#` (e.g.
# "###文件系统"), which makes Rich render the line as raw text. The lookahead
# `(?=[^ \t#\r\n])` requires a real non-excluded next char, so the helper is
# idempotent and leaves bare `#` at EOS / CRLF boundaries alone.
_HEADING_FIX_RE = re.compile(r"^(#{1,6})(?=[^ \t#\r\n])", flags=re.MULTILINE)


def _fix_markdown_heading_spacing(text: str) -> str:
    """Insert a space after `#`+ ATX heading markers missing one.

    Apply to a display copy only — never write the result back into the
    streaming buffer. Known limitation: `###define` at column zero inside
    a fenced code block still gets a space (context-free regex).
    """
    return _HEADING_FIX_RE.sub(r"\1 ", text)


def _split_response_for_display(
    response_text: str,
    narrated_response_end: int,
) -> tuple[str, str]:
    """Split cumulative response text into narrated prefix and answer suffix."""
    boundary = max(0, min(len(response_text), narrated_response_end))
    return response_text[:boundary], response_text[boundary:]


def _clean_response_text(text: str) -> str:
    """Trim a streamed response copy for display."""
    clean = text.strip()
    while clean.endswith("\n...") or clean.rstrip() == "...":
        clean = clean.rstrip().removesuffix("...").rstrip()
    return clean


def _response_markdown_for_display(
    text: str,
    *,
    response_markdown: Any = None,
    full_response_text: str = "",
) -> Any | None:
    """Build Markdown for the answer text, reusing the full-response cache if valid."""
    clean = _clean_response_text(text)
    if not clean:
        return None
    if response_markdown is not None and text == full_response_text:
        return response_markdown
    return Markdown(_fix_markdown_heading_spacing(clean))


formatter = ToolResultFormatter()


class _StreamCancelEvent(threading.Event):
    # Count requests so a parked-turn close can ignore stops made before it
    # began and still honor one made while it runs.
    request_count: int = 0


# Stream-cancel events keyed by logical stream scope. Channel messages pass a
# per-message scope so `/stop` only affects that message's run; scope-less
# callers retain the legacy process-wide default event.
_DEFAULT_STREAM_CANCEL_SCOPE = "__default__"
# Serve signal handlers may request cancellation while the main thread is in a
# scoped cancellation lookup.  Re-entrancy prevents the Python signal callback
# from deadlocking if it interrupts one of these short registry sections.
_stream_cancel_lock = threading.RLock()
_stream_cancel_events: dict[str, _StreamCancelEvent] = {
    _DEFAULT_STREAM_CANCEL_SCOPE: _StreamCancelEvent()
}
# The flag remains useful for cancellation requested before a stream starts and
# at synchronous HITL boundaries.  Active Rich streams additionally register
# their owned-runtime handle, and the TUI's a handle that wakes its turn, so a
# request can interrupt a blocked ``__anext__`` immediately instead of waiting
# for the model to emit another event.
_stream_cancel_handles: dict[str, set[RuntimeHandle[Any]]] = {}


def _stream_cancel_scope_key(cancel_scope: str | None) -> str:
    return cancel_scope or _DEFAULT_STREAM_CANCEL_SCOPE


def _get_stream_cancel_event(
    cancel_scope: str | None,
    *,
    create: bool = False,
) -> _StreamCancelEvent | None:
    scope_key = _stream_cancel_scope_key(cancel_scope)
    with _stream_cancel_lock:
        event = _stream_cancel_events.get(scope_key)
        if event is None and create:
            event = _StreamCancelEvent()
            _stream_cancel_events[scope_key] = event
        return event


def request_stream_cancel(cancel_scope: str | None = None) -> bool:
    """Signal a stream and directly cancel any active owned coroutine."""
    scope_key = _stream_cancel_scope_key(cancel_scope)
    with _stream_cancel_lock:
        event = _stream_cancel_events.get(scope_key)
        if event is None:
            event = _StreamCancelEvent()
            _stream_cancel_events[scope_key] = event
        already_requested = event.is_set()
        event.request_count += 1
        event.set()
        handles = tuple(_stream_cancel_handles.get(scope_key, ()))

    # Future.cancel() is thread-safe.  Do it outside the registry lock because
    # cancellation callbacks may settle quickly and unregister the handle.
    for handle in handles:
        handle.cancel()
    # Sync tools may remain active in an executor after their awaiting graph
    # task is cancelled, so stop their owned subprocesses explicitly.
    from ..backends import cancel_active_shell_processes

    cancel_active_shell_processes(event)
    return not already_requested


def _register_stream_cancel_handle(
    cancel_scope: str | None,
    handle: RuntimeHandle[Any],
    *,
    ignored_request: int | None = None,
) -> None:
    """Register an active owned task, honoring a pre-start stop request.

    A pending stop is not honored while the scope's stop count still equals
    *ignored_request*.
    """
    scope_key = _stream_cancel_scope_key(cancel_scope)
    with _stream_cancel_lock:
        handles = _stream_cancel_handles.setdefault(scope_key, set())
        handles.add(handle)
        event = _stream_cancel_events.get(scope_key)
        cancel_now = (
            event is not None
            and event.is_set()
            and event.request_count != ignored_request
        )
    if cancel_now:
        handle.cancel()


def _unregister_stream_cancel_handle(
    cancel_scope: str | None,
    handle: RuntimeHandle[Any],
) -> None:
    scope_key = _stream_cancel_scope_key(cancel_scope)
    with _stream_cancel_lock:
        handles = _stream_cancel_handles.get(scope_key)
        if handles is None:
            return
        handles.discard(handle)
        if not handles:
            _stream_cancel_handles.pop(scope_key, None)


_TYPING = object()  # Ends a question without an answer.

_EDITING_KEYS = (  # c-h is Backspace.
    "c-h delete left right home end c-left c-right c-a c-b c-e c-f c-k c-u c-w".split()
)


def _is_text(press: Any) -> bool:
    from prompt_toolkit.keys import Keys

    return press.key == Keys.BracketedPaste or not isinstance(press.key, Keys)


def _edits(press: Any) -> bool:
    """Whether *press* goes on with a line of text, and does not send it."""
    return _is_text(press) or press.key in _EDITING_KEYS


def _give_way_to_typing(question: Any, typed: list[Any]) -> Any:
    """Make a list of choices end with ``_TYPING`` at a key that is text, or goes on
    with a draft in *typed*, and leave the key unread.

    Returns the list, or None if *question* asks for text.
    """
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.key_binding import KeyBindings, merge_key_bindings
    from prompt_toolkit.keys import Keys
    from questionary.prompts.common import InquirerControl

    app = question.application
    controls = app.layout.find_all_controls()
    choices = next((c for c in controls if isinstance(c, InquirerControl)), None)
    if choices is None:
        return None
    bindings = KeyBindings()
    draft = Condition(lambda: _ends_unfinished(typed))
    nothing_picked = Condition(lambda: choices.pointed_at < 0)

    def _typed(event: Any) -> None:
        event.key_processor.feed_multiple(event.key_sequence, first=True)
        event.app.erase_when_done = True
        event.app.exit(result=_TYPING)

    @bindings.add(Keys.Any)
    def _unbound(event: Any) -> None:
        if _is_text(event.key_sequence[0]):  # Shift+PageUp, for one, is not.
            _typed(event)

    bindings.add(Keys.BracketedPaste)(_typed)
    # Eager, because questionary's own bindings of j, k and Enter are.
    for key in ("j", "k"):
        bindings.add(key, eager=True)(_typed)
    bindings.add("enter", eager=True, filter=nothing_picked)(_typed)

    @bindings.add("up", eager=True, filter=nothing_picked)
    @bindings.add("c-p", eager=True, filter=nothing_picked)
    def _to_second(event: Any) -> None:
        # The key can be meant for the draft, and an approval's last choice is for
        # the whole session.
        choices.pointed_at = 1

    for key in _EDITING_KEYS:
        bindings.add(key, eager=True, filter=draft)(_typed)

    @bindings.add("escape", Keys.Any, eager=True)
    def _after_escape(event: Any) -> None:
        press = event.key_sequence[1]
        # Alt+Enter is a new line, and Alt with one of these can edit a draft. But
        # a lone Escape must not take the next key with it.
        if press.key == Keys.ControlM or (draft() and _edits(press)):
            _typed(event)
        else:
            event.key_processor.feed(press, first=True)

    app.key_bindings = merge_key_bindings([app.key_bindings, bindings])
    return choices


@contextmanager
def _pastes_stay_whole() -> Iterator[None]:
    """Have the terminal mark a paste. Else each of its lines is a message."""
    from prompt_toolkit.application import get_app_session

    output = get_app_session().output
    output.enable_bracketed_paste()
    output.flush()
    try:
        yield
    finally:
        output.disable_bracketed_paste()
        output.flush()


async def _typing_stopped(terminal: Any, typed: list[Any]) -> bool:
    """Move what is typed to *typed* until nobody types. False at Ctrl+C."""
    from prompt_toolkit.input.typeahead import get_typeahead
    from prompt_toolkit.keys import Keys

    opens_at = 0.0
    with terminal.raw_mode(), _pastes_stay_whole():
        while True:
            keys = get_typeahead(terminal) + terminal.read_keys()
            if any(press.key == Keys.ControlC for press in keys):
                return False
            # Flushed but not kept: a lone Escape would join the next key.
            if keys or terminal.flush_keys():
                if not opens_at:
                    console.print(
                        "[dim]  The question opens when you stop typing.[/dim]"
                    )
                opens_at = time.monotonic() + TYPING_PAUSE
                typed += keys
            elif time.monotonic() >= opens_at:
                return True
            await asyncio.sleep(0.1)


def _ends_unfinished(typed: list[Any]) -> bool:
    """Whether *typed* ends in a line that still needs its Enter."""
    from prompt_toolkit.keys import Keys

    unfinished = taken = False
    for press in typed:
        if press.key in (Keys.ControlM, Keys.ControlJ):
            unfinished = taken
        elif _is_text(press):
            unfinished = True
        # An Enter right after one of these does not send the line.
        taken = press.key in (Keys.Escape, Keys.ControlQ, Keys.ControlSquareClose)
    return unfinished


async def _ask_when_typing_stops(question: Any, typed: list[Any]) -> Any:
    """Ask *question* once nobody types, and again when somebody has typed on.

    What was typed is not an answer: it moves to *typed*.
    """
    from prompt_toolkit.application import get_app_session
    from prompt_toolkit.input.typeahead import get_typeahead, store_typeahead
    from prompt_toolkit.keys import Keys

    if sys.stdin is None or not sys.stdin.isatty():
        return await question.ask_async()  # Piped input is meant for the question.

    terminal = get_app_session().input
    choices = _give_way_to_typing(question, typed)
    answer = _TYPING
    while answer is _TYPING:
        if not await _typing_stopped(terminal, typed):
            return None
        if choices is not None:
            # An unfinished line gets the next Enter, unless an arrow key picks a
            # choice: from none, Up and Down go to the second one.
            choices.pointed_at = -choices.choice_count if _ends_unfinished(typed) else 0
        question.application.erase_when_done = False
        answer = await question.ask_async()

    keys = get_typeahead(terminal)  # Read together with the answer.
    if any(press.key == Keys.ControlC for press in keys):
        return None
    store_typeahead(terminal, keys)
    return answer


def _run_owned_questionary_prompt(
    question: Any,
    typed: list[Any],
    *,
    runtime: AsyncRuntime,
    cancel_scope: str | None,
) -> Any:
    """Run a terminal prompt as owned async work so stop can cancel it.

    A turn that a background task starts can ask while the input prompt is
    open. The input prompt then steps aside until the question is answered:
    two prompts reading the terminal would each get some of the keys.
    """
    from prompt_toolkit.application import (  # type: ignore[import-untyped]
        get_app_or_none,
        in_terminal,
    )
    from prompt_toolkit.input.typeahead import get_typeahead
    from prompt_toolkit.key_binding.key_processor import KeyPress
    from prompt_toolkit.keys import Keys

    prompt_handle: RuntimeHandle[Any] | None = None

    async def _wait_for_typing_pause(input_prompt: Any) -> None:
        # Only the input prompt sees the keys it reads. Half-typed text counts
        # as typing: its last key may be older than this wait.
        last_key = time.monotonic() if input_prompt.current_buffer.text else 0.0

        def _saw_key(_: Any) -> None:
            nonlocal last_key
            last_key = time.monotonic()

        input_prompt.key_processor.before_key_press += _saw_key
        try:
            # patch_stdout prints late, and the command to approve has to show first.
            await asyncio.sleep(0.4)
            if last_key:
                console.print("[dim]  The question opens when you stop typing.[/dim]")
            while time.monotonic() - last_key < TYPING_PAUSE:
                await asyncio.sleep(0.1)
        finally:
            input_prompt.key_processor.before_key_press -= _saw_key

    async def _ask_over_input_prompt(input_prompt: Any) -> Any:
        # What is typed goes on with the line in the input prompt.
        line = input_prompt.current_buffer.text
        ahead = [KeyPress(char) for char in line[-1:]]
        start = len(ahead)
        async with in_terminal():
            answer = await _ask_when_typing_stops(question, ahead)
        # Read together with the answer. A second Enter would send the line.
        ahead.extend(filter(_edits, get_typeahead(input_prompt.input)))
        # A picker and a yes/no question bind every key. They would take what was
        # typed for an answer, so it is dropped.
        takes_text = not input_prompt.key_bindings.get_bindings_for_keys((Keys.Any,))
        if takes_text and answer is not None:
            # The input prompt runs already, so it does not look at the typeahead.
            input_prompt.key_processor.feed_multiple(ahead[start:])
            input_prompt.key_processor.process_keys()
        return answer

    async def _ask() -> Any:
        # Submitting a line or closing a picker can change which prompt is open.
        while (input_prompt := get_app_or_none()) is not None:
            await _wait_for_typing_pause(input_prompt)
            if get_app_or_none() is input_prompt:
                # The input prompt can only step aside on its own loop.
                return await asyncio.wrap_future(
                    asyncio.run_coroutine_threadsafe(
                        _ask_over_input_prompt(input_prompt), input_prompt.loop
                    )
                )
        return await _ask_when_typing_stops(question, typed)

    def _register(handle: RuntimeHandle[Any]) -> None:
        nonlocal prompt_handle
        prompt_handle = handle
        _register_stream_cancel_handle(cancel_scope, handle)

    try:
        return runtime.run_sync(_ask, on_submitted=_register)
    except concurrent.futures.CancelledError as exc:
        if is_stream_cancel_requested(cancel_scope):
            raise _StreamPromptCancelled from exc
        raise
    finally:
        if prompt_handle is not None:
            _unregister_stream_cancel_handle(cancel_scope, prompt_handle)


def is_stream_cancel_requested(cancel_scope: str | None = None) -> bool:
    event = _get_stream_cancel_event(cancel_scope)
    return event.is_set() if event is not None else False


def _stream_cancel_request_count(cancel_scope: str | None) -> int | None:
    """How many stops a scope has seen, for telling earlier stops from later ones."""
    event = _get_stream_cancel_event(cancel_scope)
    return event.request_count if event is not None else None


def clear_stream_cancel(cancel_scope: str | None = None) -> None:
    """Clear a scope's stop signal without dropping the scope entry."""
    event = _get_stream_cancel_event(cancel_scope)
    if event is not None:
        event.clear()


@contextmanager
def bind_stream_cancel(cancel_scope: str | None = None) -> Iterator[None]:
    """Bind a stream's stop event for cancellation-aware blocking tools."""
    event = _get_stream_cancel_event(cancel_scope, create=True)
    assert event is not None
    with bind_cancel_event(event):
        yield


async def iter_with_stream_cancel(
    events: AsyncIterator[_T],
    cancel_scope: str | None = None,
) -> AsyncIterator[_T]:
    """Iterate graph events with the matching blocking-tool cancel context.

    A stop also ends a wait for the next event, without cancelling the caller.
    """
    iterator = aiter(events)
    loop = asyncio.get_running_loop()
    waiting: asyncio.Task[Any] | None = None
    already_cancelling = 0
    woken = False

    def _wake() -> None:
        nonlocal woken
        if waiting is None:
            return
        if waiting.cancelling() == already_cancelling:
            woken = True
            waiting.cancel()
        else:
            # Ctrl+C, whose cleanup must not be cut, or a timeout in the source,
            # which passes: look again.
            loop.call_later(0.05, _wake)

    stop: RuntimeHandle[None] = RuntimeHandle(name="stream-stop")
    stop.add_done_callback(lambda _: loop.call_soon_threadsafe(_wake))
    _register_stream_cancel_handle(cancel_scope, stop)
    try:
        while not stop.cancelled():
            task = asyncio.current_task()
            assert task is not None
            already_cancelling = task.cancelling()
            waiting = task
            try:
                # ContextVar tokens cannot safely straddle ``yield``: async
                # generator finalization may run in a different task/context.
                # The cancellation binding is only needed while requesting the
                # next graph event, which includes any nested tool execution.
                with bind_stream_cancel(cancel_scope):
                    event = await anext(iterator)
            except StopAsyncIteration:
                return
            except asyncio.CancelledError:
                if not woken or task.cancelling() > already_cancelling + 1:
                    raise
                return
            finally:
                waiting = None
                if woken:
                    task.uncancel()
            yield event
    finally:
        _unregister_stream_cancel_handle(cancel_scope, stop)
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            with bind_stream_cancel(cancel_scope):
                await aclose()


def discard_stream_cancel(cancel_scope: str | None = None) -> None:
    """Drop a scope's stop signal after the owning request is fully done."""
    scope_key = _stream_cancel_scope_key(cancel_scope)
    with _stream_cancel_lock:
        if scope_key == _DEFAULT_STREAM_CANCEL_SCOPE:
            _stream_cancel_events[scope_key].clear()
        else:
            _stream_cancel_events.pop(scope_key, None)


def build_stopped_response_text(previous_text: str | None) -> tuple[str, str]:
    """Normalize a cancelled response and return `(trimmed_previous, final_text)`."""
    marker = "[Stopped.]"
    current = (previous_text or "").rstrip()
    if not current:
        final_text = marker
    elif current.endswith(marker):
        final_text = current
    else:
        final_text = f"{current}\n{marker}"
    return current, final_text


# ---------------------------------------------------------------------------
# Todo formatting
# ---------------------------------------------------------------------------


def _format_single_todo(item: dict) -> Text:
    """Format a single todo item with status symbol."""
    status = str(item.get("status", "todo")).lower()
    content_text = str(item.get("content", item.get("task", item.get("title", ""))))

    if status in ("done", "completed", "complete"):
        symbol = "\u2713"
        label = "done  "
        style = "green dim"
    elif status in ("active", "in_progress", "in-progress", "working"):
        symbol = "\u25cf"
        label = "active"
        style = "yellow"
    else:
        symbol = "\u25cb"
        label = "todo  "
        style = "dim"

    line = Text()
    line.append(f"    {symbol} ", style=style)
    line.append(label, style=style)
    line.append(" ", style="dim")
    # Truncate long content
    if len(content_text) > 60:
        content_text = content_text[:57] + "\u2026"
    line.append(content_text, style=style)
    return line


# ---------------------------------------------------------------------------
# Tool result formatting
# ---------------------------------------------------------------------------


def _result_succeeded(tr: dict) -> bool:
    """The decoder's verdict; a result that has none is judged from its text."""
    success = tr.get("success")
    if isinstance(success, bool):
        return success
    return is_success(tr.get("content", ""))


def format_tool_result_compact(
    _name: str,
    content: str,
    max_lines: int = 5,
    tool_args: dict | None = None,
    success: bool | None = None,
) -> list:
    """Format tool result as tree output.

    ``success`` (the stream's verdict) overrides the text check. A successful write_todos
    shows its checklist and edit_file its diff; a long failure shows its first and last lines.
    """
    elements = []
    ok = is_success(content) if success is None else success

    if not content.strip():
        elements.append(Text("  \u2514 (empty)", style="dim"))
        return elements

    # Special handling for edit_file: show diff
    if _name == "edit_file" and tool_args and ok:
        old_str = tool_args.get("old_string", "")
        new_str = tool_args.get("new_string", "")
        path = tool_args.get("path", tool_args.get("file_path", ""))
        if old_str and new_str and old_str != new_str:
            diff_markup = build_edit_diff(path, old_str, new_str)
            if diff_markup:
                elements.append(diff_text(diff_markup))
                return elements

    # Special handling for write_todos (a failed call shows its error instead)
    if _name == "write_todos" and ok:
        items = _parse_todo_items(content)
        if items:
            stats = _build_todo_stats(items)
            stats_line = Text()
            stats_line.append("  \u2514 ", style="dim")
            stats_line.append(stats, style="dim")
            elements.append(stats_line)
            elements.append(Text("", style="dim"))  # blank line

            max_preview = 4
            for item in items[:max_preview]:
                elements.append(_format_single_todo(item))

            remaining = len(items) - max_preview
            if remaining > 0:
                elements.append(Text(f"    ... {remaining} more", style="dim italic"))

            return elements

    lines = content.strip().split("\n")
    total_lines = len(lines)
    remaining = total_lines - max_lines
    style = "dim" if ok else "red dim"

    # A long failure shows its end too: a command reports there how it ended.
    tail = max_lines - max_lines // 2 if not ok and remaining > 0 else 0
    rows: list[str | None] = [*lines[: max_lines - tail]]
    if remaining > 0:
        # Blank lines, and the sandbox's exit code that repeats deepagents' status line,
        # would crowd out the reason above them.
        end = [line for line in lines[max_lines - tail :] if line.strip()]
        end = [
            line
            for line, after in zip(end, [*end[1:], ""], strict=True)
            if not (line.startswith("Exit code: ") and after.startswith(EXECUTE_STATUS))
        ]
        end = end[-tail:] if tail else []
        remaining = total_lines - len(rows) - len(end)
        rows += [None, *end]
    for i, line in enumerate(rows):
        if line is None:
            elements.append(Text(f"    ... +{remaining} lines", style="dim italic"))
            continue
        prefix = "\u2514" if i == 0 else " "
        if len(line) > 80:
            line = line[:77] + "\u2026"
        elements.append(Text(f"  {prefix} {line}", style=style))

    return elements


# ---------------------------------------------------------------------------
# Tool call line rendering
# ---------------------------------------------------------------------------


def _render_tool_call_line(tc: dict, tr: dict | None) -> Text:
    """Render a single tool call line with status indicator."""
    is_task = tc.get("name", "").lower() == "task"

    if tr is not None:
        if _result_succeeded(tr):
            style = "bold green"
            indicator = "\u2713" if is_task else ToolStatus.SUCCESS.value
        else:
            style = "bold red"
            indicator = "\u2717" if is_task else ToolStatus.ERROR.value
    else:
        style = "bold yellow" if not is_task else "bold cyan"
        indicator = "\u25b6" if is_task else ToolStatus.RUNNING.value

    tool_compact = format_tool_compact_with_result(
        tc["name"],
        tc.get("args"),
        tr.get("content", "") if tr is not None else "",
    )

    tool_text = Text()
    tool_text.append(f"{indicator} ", style=style)
    tool_text.append(tool_compact, style=style)
    return tool_text


def _tool_result_for_call(
    tool_results: list,
    tool_call: dict,
) -> dict | None:
    """Match root tool results by DeepAgents tool_call_id."""
    tool_id = tool_call["id"]
    return next(
        (result for result in tool_results if result["id"] == tool_id),
        None,
    )


# ---------------------------------------------------------------------------
# Sub-agent section rendering
# ---------------------------------------------------------------------------


def _render_subagent_section(sa: "SubAgentState", compact: bool = False) -> list:
    """Render a sub-agent's activity as a bordered section.

    Args:
        sa: Sub-agent state to render
        compact: If True, render minimal 1-line summary (completed sub-agents)

    Header uses "Cooking with {name}" style matching task tool format.
    Active sub-agents show bordered tool list; completed ones collapse to 1 line.
    """
    elements = []
    BORDER = "dim cyan" if sa.is_active else "dim"

    # Filter out tool calls with empty names
    valid_calls = [tc for tc in sa.tool_calls if tc.get("name")]

    # Split into completed and pending
    completed = []
    pending = []
    for tc in valid_calls:
        tr = sa.get_result_for(tc)
        if tr is not None:
            completed.append((tc, tr))
        else:
            pending.append(tc)

    # Build display name
    display_name = f"Cooking with {sa.name}"
    if sa.description:
        desc = sa.description.split("\n")[0].strip()
        desc = desc[:50] + "\u2026" if len(desc) > 50 else desc
        display_name += f" \u2014 {desc}"

    # --- Compact mode: 1-line summary for completed sub-agents ---
    if compact:
        line = Text()
        if sa.detached:
            line.append("\u25b6 ", style="cyan")
            line.append(display_name, style="cyan")
            line.append(" (continues in the background)", style="dim")
        elif sa.cut:
            line.append("\u2717 ", style="red")
            line.append(display_name, style="red dim")
            line.append(" (did not finish)", style="dim")
        elif not sa.is_active:
            line.append("\u2713 ", style="green")
            line.append(display_name, style="green dim")
            total = len(valid_calls)
            line.append(f" ({total} tools)", style="dim")
        else:
            line.append("\u25b6 ", style="cyan")
            line.append(display_name, style="bold cyan")
        elements.append(line)
        return elements

    # --- Full mode: bordered section for Live streaming ---
    MAX_SA_VISIBLE = 3  # max completed tools shown
    MAX_SA_RUNNING = 2  # max running tools shown

    # Header
    header = Text()
    header.append("\u250c ", style=BORDER)
    if sa.is_active:
        header.append(f"\u25b6 {display_name}", style="bold cyan")
    else:
        header.append(f"\u2713 {display_name}", style="bold green")
    elements.append(header)

    # Completed tools — collapse older ones into a summary
    slots = max(0, MAX_SA_VISIBLE - len(pending))
    hidden = (
        completed[:-slots]
        if slots and len(completed) > slots
        else (completed if not slots else [])
    )
    visible = completed[-slots:] if slots else []

    if hidden:
        ok = sum(1 for _, tr in hidden if tr.get("success", True))
        fail = len(hidden) - ok
        summary = Text("\u2502 ", style=BORDER)
        summary.append(f"\u2713 {ok} completed", style="dim green")
        if fail > 0:
            summary.append(f" | {fail} failed", style="dim red")
        elements.append(summary)

    for tc, tr in visible:
        tc_line = Text("\u2502 ", style=BORDER)
        tc_name = format_tool_compact(tc["name"], tc.get("args"))
        if tr.get("success", True):
            tc_line.append(f"\u2713 {tc_name}", style="green")
        else:
            tc_line.append(f"\u2717 {tc_name}", style="red")
            reason = failure_summary(tc["name"], tr.get("content", ""))[:70]
            if reason:
                err_line = Text("\u2502   ", style=BORDER)
                err_line.append(f"\u2514 {reason}", style="red dim")
                elements.append(tc_line)
                elements.append(err_line)
                continue
        elements.append(tc_line)

    # Pending/running tools — limit visible
    hidden_running = len(pending) - MAX_SA_RUNNING
    if hidden_running > 0:
        run_summary = Text("\u2502 ", style=BORDER)
        run_summary.append(
            f"\u25cf {hidden_running} more running...", style="dim yellow"
        )
        elements.append(run_summary)
        pending = pending[-MAX_SA_RUNNING:]

    for tc in pending:
        tc_line = Text("\u2502 ", style=BORDER)
        tc_name = format_tool_compact(tc["name"], tc.get("args"))
        tc_line.append(f"\u25cf {tc_name}", style="bold yellow")
        elements.append(tc_line)
        spinner_line = Text("\u2502   ", style=BORDER)
        spinner_line.append("\u21bb running...", style="yellow dim")
        elements.append(spinner_line)

    # Footer
    if not sa.is_active:
        total = len(valid_calls)
        footer = Text(f"\u2514 done ({total} tools)", style="dim green")
        elements.append(footer)
    elif valid_calls:
        footer = Text("\u2514 running...", style="dim cyan")
        elements.append(footer)

    return elements


# ---------------------------------------------------------------------------
# Todo panel
# ---------------------------------------------------------------------------


def _render_todo_panel(todo_items: list[dict]) -> Panel:
    """Render a bordered Task List panel from todo items.

    Matches the style: cyan border, status icons per item.
    """
    lines = Text()
    for i, item in enumerate(todo_items):
        if i > 0:
            lines.append("\n")
        status = str(item.get("status", "todo")).lower()
        content_text = str(item.get("content", item.get("task", item.get("title", ""))))

        if status in ("done", "completed", "complete"):
            symbol = "\u2713"  # checkmark
            style = "green dim"
        elif status in ("active", "in_progress", "in-progress", "working"):
            symbol = "\u23f3"  # hourglass
            style = "yellow"
        else:
            symbol = "\u25a1"  # empty square
            style = "dim"

        lines.append(f"{symbol} ", style=style)
        lines.append(content_text, style=style)

    return Panel(
        lines,
        title="Task List",
        title_align="center",
        border_style="cyan",
        padding=(0, 1),
    )


# ---------------------------------------------------------------------------
# Streaming display layout
# ---------------------------------------------------------------------------


_RUBRIC_RESULT_LINES = {
    "satisfied": ("Acceptance criteria satisfied", "green"),
    "needs_revision": ("Acceptance criteria not yet satisfied", "yellow"),
    "max_iterations_reached": (
        "Acceptance criteria not satisfied (pass limit reached)",
        "yellow",
    ),
    "failed": ("Rubric cannot be evaluated", "red"),
    "grader_error": ("Acceptance criteria check failed", "red"),
}


_GOAL_LINES: dict[str, tuple[str, str]] = {
    "drafting": ("Drafting acceptance criteria...", "dim"),
    "accepted": ("Goal accepted.", "green"),
    "amended": ("Goal amended.", "green"),
    "cancelled": ("Goal proposal cancelled.", "yellow"),
    "failed": ("Goal request failed", "red"),
    "paused": ("Goal paused.", "yellow"),
    "resumed": ("Goal resumed.", "green"),
    "cleared": ("Goal cleared.", "yellow"),
    "ignored": ("Nothing was changed", "yellow"),
    "blocked": ("Goal blocked", "yellow"),
    "unblocked": ("Goal unblocked.", "dim"),
    "unmet": (
        "The goal stays active: send a message to continue, "
        "/goal amend to change it, /goal clear to drop it.",
        "dim",
    ),
    "complete": ("Goal complete.", "green"),
}
# A draft adopted with nobody to review it: the user reads what was accepted
# for them as a warning.
_GOAL_UNREVIEWED_LINES: dict[str, str] = {
    "accepted": "Goal accepted without review (auto mode).",
    "amended": "Goal amended without review (auto mode).",
}
# Changes whose note is the point of the line.
_GOAL_NOTE_AFTER_COLON = frozenset({"failed", "ignored", "blocked"})
# A note can be 4,000 characters; a status line shows its start.
_GOAL_NOTE_SHOWN = 240


def goal_event_lines(event: dict) -> list[tuple[str, str]]:
    """``(text, style)`` lines for one goal event; shared by the Rich CLI and the TUI."""
    change = str(event.get("change") or "")
    label, style = _GOAL_LINES.get(change, (f"Goal: {change}", "dim"))
    note = " ".join(str(event.get("note") or "").split())
    if len(note) > _GOAL_NOTE_SHOWN:
        # ``/goal`` shows the whole note.
        note = note[: _GOAL_NOTE_SHOWN - 3].rstrip() + "..."
    if note and change in _GOAL_NOTE_AFTER_COLON:
        label = f"{label}: {note}"
    elif note and change in ("complete", "cleared"):
        label = f"{label} {note}"
    elif change in _GOAL_NOTE_AFTER_COLON:
        label = f"{label}."
    detail = "dim"
    if event.get("unreviewed") and change in _GOAL_UNREVIEWED_LINES:
        label, style, detail = _GOAL_UNREVIEWED_LINES[change], "yellow", "yellow"
    lines = [(label, style)]
    if change in ("accepted", "amended"):
        if change == "amended" and event.get("objective"):
            lines.append((f"  {event['objective']}", detail))
        lines.extend(
            (f"  {line}", detail)
            for line in str(event.get("criteria") or "").splitlines()
            if line.strip()
        )
    return lines


# Changes that follow the grader's verdict; the others open the turn.
_GOAL_CLOSING_CHANGES = frozenset({"unmet", "complete"})


def visible_goal_events(goal_events: list, *, closing: bool) -> list:
    """This turn's goal events for one side of the verdict lines.

    ``drafting`` is shown only while it is the latest event: the next one
    says how the draft ended.
    """
    last = len(goal_events) - 1
    return [
        event
        for index, event in enumerate(goal_events)
        if (event.get("change") in _GOAL_CLOSING_CHANGES) is closing
        and (event.get("change") != "drafting" or index == last)
    ]


def _render_goal_lines(goal_events: list, *, closing: bool) -> list:
    """Lines for this turn's goal events, as plain ``Text`` (never markup)."""
    return [
        Text(text, style=style)
        for event in visible_goal_events(goal_events, closing=closing)
        for text, style in goal_event_lines(event)
    ]


def rubric_deferred_text(tasks: int, processes: int) -> str:
    """One line saying what grading waits for; shared by the Rich CLI and the TUI."""
    parts: list[str] = []
    if tasks:
        parts.append(f"{tasks} background task{'s' if tasks != 1 else ''}")
    if processes:
        noun = "process" if tasks else "background process"
        parts.append(f"{processes} {noun}{'es' if processes != 1 else ''}")
    what = " and ".join(parts) if parts else "background work"
    return f"Acceptance check deferred: {what} still running"


def model_retry_text(event: dict) -> str:
    """One line per retry; shared by the Rich CLI and the TUI."""
    wait = float(event.get("wait_seconds") or 0.0)
    wait_text = f"{wait:.0f}" if wait >= 1 else f"{wait:.1f}"
    # A sub-agent's or the grader's retry is named; the main agent's is not.
    who = str(event.get("subagent") or "")
    return (
        f"{who + ': ' if who else ''}"
        f"Model request failed ({event.get('reason') or 'transient error'}); "
        f"retrying in {wait_text} s (attempt {event.get('attempt') or '?'})"
    )


def _render_model_retry_lines(retries: list) -> list:
    return [Text(model_retry_text(event), style="yellow") for event in retries]


def rubric_result_lines(evaluation: dict) -> list[tuple[str, str]]:
    """``(text, style)`` lines for one grading pass; shared by the Rich CLI and the TUI."""
    result = str(evaluation.get("result") or "")
    label, style = _RUBRIC_RESULT_LINES.get(
        result, ("Acceptance criteria check ended", "yellow")
    )
    explanation = str(evaluation.get("explanation") or "").strip()
    if explanation and result != "satisfied":
        label = f"{label}: {explanation}"
    lines = [(label, style)]
    if result in ("needs_revision", "max_iterations_reached"):
        for criterion in evaluation.get("criteria") or []:
            if not isinstance(criterion, dict) or criterion.get("passed", True):
                continue
            name = str(criterion.get("name") or "criterion")
            gap = str(criterion.get("gap") or "").strip()
            lines.append((f"  - {name}: {gap}" if gap else f"  - {name}", style))
    return lines


def _render_rubric_lines(
    evaluations: list, checking: bool, deferred: dict | None = None
) -> list:
    """Lines for the grading passes so far, as plain ``Text`` (never markup)."""
    lines: list = []
    for evaluation in evaluations:
        for text, style in rubric_result_lines(evaluation):
            lines.append(Text(text, style=style))
    if deferred:
        lines.append(
            Text(
                rubric_deferred_text(
                    int(deferred.get("tasks") or 0),
                    int(deferred.get("processes") or 0),
                ),
                style="yellow",
            )
        )
    if checking:
        lines.append(
            Spinner("dots", text=" Checking acceptance criteria...", style="cyan")
        )
    return lines


def create_streaming_display(
    thinking_text: str = "",
    response_text: str = "",
    latest_text: str = "",
    tool_calls: list | None = None,
    tool_results: list | None = None,
    is_thinking: bool = False,
    is_responding: bool = False,
    is_waiting: bool = False,
    is_processing: bool = False,
    show_thinking: bool = True,
    subagents: list | None = None,
    todo_items: list | None = None,
    is_final: bool = False,
    final_show_thinking: bool = False,
    final_thinking_max_length: int = DisplayLimits.THINKING_FINAL,
    response_markdown: Any = None,
    narrated_response_end: int = 0,
    narration_segments: list[tuple[int, str]] | None = None,
    total_input_tokens: int = 0,
    total_output_tokens: int = 0,
    summarization_text: str = "",
    is_summarizing: bool = False,
    status_footer: Any | None = None,
    rubric_evaluations: list | None = None,
    rubric_checking: bool = False,
    rubric_deferred: dict | None = None,
    model_retries: list | None = None,
    goal_events: list | None = None,
) -> Any:
    """Create Rich display layout for streaming output.

    Returns:
        Rich Group for Live display
    """
    elements = []
    tool_calls = tool_calls or []
    tool_results = tool_results or []
    subagents = subagents or []

    # Initial waiting state
    if is_waiting and not thinking_text and not response_text and not tool_calls:
        elements.append(Spinner("dots", text=" Thinking...", style="cyan"))
        if status_footer is not None:
            elements.append(status_footer)
        return Group(*elements)

    # Thinking panel
    # ``final_show_thinking`` controls the final-frame layout, but it must
    # never override the caller's user-level visibility setting.
    _show_thinking = show_thinking and (final_show_thinking if is_final else True)
    if _show_thinking and thinking_text:
        thinking_title = "Thinking"
        display_thinking = thinking_text.rstrip()
        if is_final:
            # Final frame: middle-elision truncation
            if len(display_thinking) > final_thinking_max_length:
                half = final_thinking_max_length // 2
                display_thinking = (
                    display_thinking[:half]
                    + "\n\n... (truncated) ...\n\n"
                    + display_thinking[-half:]
                )
        else:
            if is_thinking:
                thinking_title += " ..."
            if len(display_thinking) > DisplayLimits.THINKING_STREAM:
                display_thinking = (
                    "..." + display_thinking[-DisplayLimits.THINKING_STREAM :]
                )
        elements.append(
            Panel(
                Text(display_thinking, style="dim"),
                title=thinking_title,
                border_style="blue",
                padding=(0, 1),
            )
        )

    # Summarization panel (context was compressed by LangGraph middleware)
    if is_summarizing and not summarization_text:
        elements.append(
            Panel(
                Text("Summarizing...", style="dim italic"),
                title="Context Summarizing...",
                border_style="#f59e0b",
                padding=(0, 1),
            )
        )
    elif summarization_text:
        summary_display = summarization_text.rstrip()
        n = len(summary_display)
        char_label = f"{n / 1000:.1f}k chars" if n >= 1000 else f"{n:,} chars"
        if n > 300:
            summary_display = summary_display[:300] + " ..."
        title = (
            f"Context Summarizing... ({char_label})"
            if is_summarizing
            else f"Context Summarized ({char_label})"
        )
        elements.append(
            Panel(
                Text(summary_display, style="dim italic"),
                title=title,
                border_style="#f59e0b",
                padding=(0, 1),
            )
        )

    # Response text handling: keep the final answer behind pending tool calls.
    _n_tools = len(tool_calls)
    _n_done = min(len(tool_results), _n_tools)
    has_pending_tools = _n_tools > _n_done
    any_active_subagent = any(sa.is_active for sa in subagents)
    is_processing_blocking = is_processing
    all_done = (
        not has_pending_tools and not any_active_subagent and not is_processing_blocking
    )
    _, answer_text = _split_response_for_display(
        response_text,
        narrated_response_end,
    )
    narration_by_tool: dict[int, list[str]] = {}
    for tool_index, text in narration_segments or []:
        if text.strip():
            narration_by_tool.setdefault(tool_index, []).append(text)

    def _append_narration_before_tool(tool_index: int) -> None:
        for text in narration_by_tool.get(tool_index, []):
            narration_markdown = _response_markdown_for_display(text)
            if narration_markdown is not None:
                elements.append(Text(""))  # blank separator
                elements.append(narration_markdown)

    def _find_task_subagent(tc: dict, shown_sa_ids: set[str]) -> SubAgentState | None:
        tool_id = tc["id"]
        for sa in subagents:
            if sa.instance_id in shown_sa_ids:
                continue
            if sa.parent_tool_call_id == tool_id:
                return sa
        return None

    def _append_task_entry(
        tool_index: int,
        tc: dict,
        tr: dict | None,
        *,
        shown_sa_ids: set[str],
        compact: bool,
    ) -> None:
        _append_narration_before_tool(tool_index)
        elements.append(_render_tool_call_line(tc, tr))
        matched_sa = _find_task_subagent(tc, shown_sa_ids)
        if matched_sa is not None:
            shown_sa_ids.add(matched_sa.instance_id)
            elements.extend(_render_subagent_section(matched_sa, compact=compact))

    # Tool calls and results paired display
    # Collapse older completed tools to prevent overflow in Live mode
    # Task tool calls are ALWAYS visible (they represent sub-agent delegations)
    MAX_VISIBLE_TOOLS = 4
    MAX_VISIBLE_RUNNING = 3
    shown_sa_ids: set[str] = set()

    if tool_calls:
        # Split into categories
        completed_regular = []  # completed non-task tools
        task_tools = []  # task tools (always visible)
        running_regular = []  # running non-task tools

        for i, tc in enumerate(tool_calls):
            tr = _tool_result_for_call(tool_results, tc)
            has_result = tr is not None
            is_task = tc.get("name") == "task"

            if is_task:
                task_tools.append((i, tc, tr))
            elif has_result:
                completed_regular.append((i, tc, tr))
            else:
                running_regular.append((i, tc, None))

        if is_final:
            # Final frame: show ALL tools expanded, no spinners, no collapsing
            for tool_index, tc, tr in sorted(
                completed_regular + running_regular + task_tools,
                key=lambda item: item[0],
            ):
                if tc.get("name") == "task":
                    _append_task_entry(
                        tool_index,
                        tc,
                        tr,
                        shown_sa_ids=shown_sa_ids,
                        compact=True,
                    )
                    continue

                _append_narration_before_tool(tool_index)
                elements.append(_render_tool_call_line(tc, tr))
                content = tr.get("content", "") if tr else ""
                if tr and (not _result_succeeded(tr) or tc.get("name") == "edit_file"):
                    result_elements = format_tool_result_compact(
                        tr["name"],
                        content,
                        max_lines=10,
                        tool_args=tc.get("args"),
                        success=_result_succeeded(tr),
                    )
                    elements.extend(result_elements)

            # Render any sub-agents not already shown via task tool calls
            for sa in subagents:
                if sa.instance_id not in shown_sa_ids and (
                    sa.tool_calls or sa.is_active
                ):
                    elements.extend(_render_subagent_section(sa, compact=True))

        else:
            # Streaming mode: collapse older tools, show spinners
            # --- Completed regular tools (collapsible) ---
            slots = max(0, MAX_VISIBLE_TOOLS - len(running_regular))
            hidden = (
                completed_regular[:-slots]
                if slots and len(completed_regular) > slots
                else (completed_regular if not slots else [])
            )
            visible = completed_regular[-slots:] if slots else []

            if hidden:
                for tool_index, _, _ in hidden:
                    _append_narration_before_tool(tool_index)
                ok = sum(1 for _, _, tr in hidden if _result_succeeded(tr))
                fail = len(hidden) - ok
                summary = Text()
                summary.append(f"\u2713 {ok} completed", style="dim green")
                if fail > 0:
                    summary.append(f" | {fail} failed", style="dim red")
                elements.append(summary)

            # --- Running regular tools (limit visible) ---
            hidden_running = len(running_regular) - MAX_VISIBLE_RUNNING
            if hidden_running > 0:
                hidden_running_tools = running_regular[:-MAX_VISIBLE_RUNNING]
                for tool_index, _, _ in hidden_running_tools:
                    _append_narration_before_tool(tool_index)
                summary = Text()
                summary.append(
                    f"\u25cf {hidden_running} more running...", style="dim yellow"
                )
                elements.append(summary)
                running_regular = running_regular[-MAX_VISIBLE_RUNNING:]

            for tool_index, tc, tr in sorted(
                visible + running_regular + task_tools,
                key=lambda item: item[0],
            ):
                if tc.get("name") == "task":
                    matched_sa = _find_task_subagent(tc, shown_sa_ids)
                    _append_task_entry(
                        tool_index,
                        tc,
                        tr,
                        shown_sa_ids=shown_sa_ids,
                        compact=not matched_sa.is_active if matched_sa else True,
                    )
                    continue

                _append_narration_before_tool(tool_index)
                elements.append(_render_tool_call_line(tc, tr))
                if tr is None:
                    elements.append(Spinner("dots", text=" Running...", style="yellow"))
                    continue

                content = tr.get("content", "")
                if not _result_succeeded(tr) or tc.get("name") == "edit_file":
                    result_elements = format_tool_result_compact(
                        tr["name"],
                        content,
                        max_lines=5,
                        tool_args=tc.get("args"),
                        success=_result_succeeded(tr),
                    )
                    elements.extend(result_elements)

            # Remaining sub-agent sections are rendered below.

    retry_lines = _render_model_retry_lines(model_retries or [])
    if retry_lines:
        elements.append(Text(""))  # blank separator
        elements.extend(retry_lines)

    goal_lines = _render_goal_lines(goal_events or [], closing=False)
    if goal_lines:
        if elements:
            elements.append(Text(""))  # blank separator
        elements.extend(goal_lines)

    rubric_lines = _render_rubric_lines(
        rubric_evaluations or [], rubric_checking and not is_final, rubric_deferred
    )
    if rubric_lines:
        elements.append(Text(""))  # blank separator
        elements.extend(rubric_lines)

    # What the verdict did to the goal reads after the verdict.
    elements.extend(_render_goal_lines(goal_events or [], closing=True))

    if is_final:
        # Final frame: render todo panel + response (tools/subagents handled above).
        # Skip narration, spinners — but KEEP response so it persists on screen
        # when Live exits (transient=False).
        todo_items = todo_items or []
        if todo_items:
            elements.append(Text(""))  # blank separator
            elements.append(_render_todo_panel(todo_items))

        answer_markdown = _response_markdown_for_display(
            answer_text,
            response_markdown=response_markdown,
            full_response_text=response_text,
        )
        if answer_markdown is not None:
            elements.append(Text(""))  # blank separator
            elements.append(answer_markdown)

        # Token usage stats (right-aligned)
        if total_input_tokens or total_output_tokens:
            stats = Text(justify="right")
            stats.append("[", style="dim italic")
            stats.append("Usage: ", style="dim italic")
            stats.append(f"{total_input_tokens:,}", style="cyan italic")
            stats.append(" in · ", style="dim italic")
            stats.append(f"{total_output_tokens:,}", style="green italic")
            stats.append(" out", style="dim italic")
            stats.append("]", style="dim italic")
            elements.append(stats)
    else:
        # Task List panel (persistent, updates on write_todos / read_todos)
        todo_items = todo_items or []
        if todo_items:
            elements.append(Text(""))  # blank separator
            elements.append(_render_todo_panel(todo_items))

        # Sub-agent activity sections
        # Active: full bordered view; Completed: compact 1-line summary
        for sa in subagents:
            if sa.instance_id not in shown_sa_ids and (sa.tool_calls or sa.is_active):
                elements.extend(_render_subagent_section(sa, compact=not sa.is_active))

        # Processing state after tool execution
        if is_processing and not is_thinking and not is_responding:
            # Check if any sub-agent is active
            any_active = any(sa.is_active for sa in subagents)
            if not any_active:
                elements.append(
                    Spinner("dots", text=" Analyzing results...", style="cyan")
                )

        # Stream response in real-time as tokens arrive (all tools done)
        if response_text and all_done:
            answer_markdown = _response_markdown_for_display(
                answer_text,
                response_markdown=response_markdown,
                full_response_text=response_text,
            )
            if answer_markdown is not None:
                elements.append(Text(""))  # blank separator
                elements.append(answer_markdown)

    # A turn can end with nothing to show (a /goal request that changed
    # nothing visible); the final frame stays on screen, so no spinner there.
    if not elements and not is_final:
        elements.append(Spinner("dots", text=" Processing...", style="cyan"))
    if status_footer is not None:
        elements.append(status_footer)

    return Group(*elements)


def resolve_final_status_footer(
    interactive: bool,
    status_footer_builder: Callable[[], Any] | None,
) -> Any | None:
    """Resolve the footer to keep in the last Live frame.

    Interactive CLI sessions redraw prompt_toolkit's own bottom toolbar as soon
    as Rich Live exits, so keeping the Rich footer in that final frame causes a
    duplicate status bar.
    """
    if interactive:
        return None
    return status_footer_builder() if status_footer_builder else None


# ---------------------------------------------------------------------------
# Final results display
# ---------------------------------------------------------------------------


def display_final_results(
    state: StreamState,
    thinking_max_length: int = DisplayLimits.THINKING_FINAL,
    show_thinking: bool = True,
    show_tools: bool = True,
) -> None:
    """Display final results after streaming completes."""
    if show_thinking and state.thinking_text:
        display_thinking = state.thinking_text.rstrip()
        if len(display_thinking) > thinking_max_length:
            half = thinking_max_length // 2
            display_thinking = (
                display_thinking[:half]
                + "\n\n... (truncated) ...\n\n"
                + display_thinking[-half:]
            )
        console.print(
            Panel(
                Text(display_thinking, style="dim"),
                title="Thinking",
                border_style="blue",
            )
        )

    if state.summarization_text:
        summary_display = state.summarization_text.rstrip()
        if len(summary_display) > 500:
            summary_display = summary_display[:500] + " ..."
        console.print(
            Panel(
                Text(summary_display, style="dim italic"),
                title="Context Summarized",
                border_style="#f59e0b",
            )
        )

    if show_tools and state.tool_calls:
        shown_sa_ids: set[str] = set()

        for tc in state.tool_calls:
            tr = _tool_result_for_call(state.tool_results, tc)
            has_result = tr is not None
            content = tr.get("content", "") if tr is not None else ""
            tool_name = tc.get("name", "")
            is_task = tool_name.lower() == "task"

            # Task tools: show delegation line + compact sub-agent summary
            if is_task:
                console.print(_render_tool_call_line(tc, tr))
                matched_sa = None
                for sa in state.subagents:
                    if sa.parent_tool_call_id == tc["id"]:
                        matched_sa = sa
                        break
                if matched_sa:
                    shown_sa_ids.add(matched_sa.instance_id)
                    for elem in _render_subagent_section(matched_sa, compact=True):
                        console.print(elem)
                continue

            # Regular tools: show tool call line + result
            console.print(_render_tool_call_line(tc, tr))
            if has_result and tr is not None:
                result_elements = format_tool_result_compact(
                    tr["name"],
                    content,
                    max_lines=10,
                    tool_args=tc.get("args"),
                    success=_result_succeeded(tr),
                )
                for elem in result_elements:
                    console.print(elem)

        # Render any sub-agents not already shown via task tool calls
        for sa in state.subagents:
            if sa.instance_id not in shown_sa_ids and (sa.tool_calls or sa.is_active):
                for elem in _render_subagent_section(sa, compact=True):
                    console.print(elem)

        console.print()

    # Task List panel in final output
    if state.todo_items:
        console.print(_render_todo_panel(state.todo_items))
        console.print()

    if state.response_text:
        # Strip trailing standalone "..." lines
        clean_response = state.response_text.strip()
        while clean_response.endswith("\n...") or clean_response.rstrip() == "...":
            clean_response = clean_response.rstrip().removesuffix("...").rstrip()
        console.print()
        console.print(
            Markdown(
                _fix_markdown_heading_spacing(clean_response or state.response_text)
            )
        )

    # Token usage stats (right-aligned)
    if state.total_input_tokens or state.total_output_tokens:
        stats = Text(justify="right")
        stats.append("[", style="dim italic")
        stats.append("Usage: ", style="dim italic")
        stats.append(f"{state.total_input_tokens:,}", style="cyan italic")
        stats.append(" in · ", style="dim italic")
        stats.append(f"{state.total_output_tokens:,}", style="green italic")
        stats.append(" out", style="dim italic")
        stats.append("]", style="dim italic")
        console.print(stats)


# ---------------------------------------------------------------------------
# HITL (Human-in-the-Loop) approval helpers
# ---------------------------------------------------------------------------

_logger = logging.getLogger(__name__)
_session_auto_approve = False


@dataclass(frozen=True)
class _HitlResolution:
    """Result of :func:`_resolve_hitl_approval`.

    ``decisions`` is the resume payload (``None`` when rejected or when the
    human budget is spent). ``human_prompted`` says whether a human was
    asked this round. ``budget_exhausted`` is set only when a human prompt
    was skipped because the human-round budget was already spent; auto
    fast paths never set it (issue #469). ``session_granted`` is True only
    when the decisions came from a session "approve all" already in force;
    ``grant_in_force`` also covers the channel reply that grants. ``rejected``
    is True when a human declined; a decline without it was left unanswered.
    """

    decisions: list[dict] | None
    human_prompted: bool
    budget_exhausted: bool = False
    session_granted: bool = False
    grant_in_force: bool = False
    rejected: bool = False


def _resolve_hitl_approval(
    interrupt_data: dict,
    prompt_fn: Callable[[list], list[dict] | None] | None = None,
    *,
    outcome_fn: Callable[[list, bool], "ApprovalOutcome"] | None = None,
    question_runner: _QuestionRunner | None = None,
    human_budget_exhausted: bool = False,
) -> _HitlResolution:
    """Resolve HITL approval for an interrupt.

    Returns a :class:`_HitlResolution` carrying the decisions (``None`` if
    rejected) and whether a human was prompted. Auto-approves based on
    config and session state.

    Args:
        interrupt_data: The interrupt event data.
        prompt_fn: Optional custom prompt function (e.g. channel-based).
            If provided and manual approval is needed, this is called
            instead of the default CLI ``input()`` prompt.
    """
    global _session_auto_approve

    from ..channels.interaction import (
        config_policy_snapshot,
        decisions_after_human_approval,
    )

    action_requests = interrupt_data.get("action_requests", [])
    if not action_requests:
        return _HitlResolution([{"type": "approve"}], human_prompted=False)

    # Session "approve all" is an explicit human opt-in → blanket-approve
    # everything (dangerous set included), unlike unattended auto_approve below.
    # Read here, before any prompt: the prompt is where the grant gets set.
    # The grant does not cover a card with extra_write_paths.
    from ..backends import asks_a_person

    if _session_auto_approve and not asks_a_person(action_requests):
        return _HitlResolution(
            [{"type": "approve"} for _ in action_requests],
            human_prompted=False,
            session_granted=True,
            grant_in_force=True,
        )

    # Config-rule fast path (shared with the TUI). Returns full decisions when
    # config clears every request, or None when a human decision is needed;
    # the rejections are kept so a human "approve all" cannot override a policy
    # REJECT in a mixed batch.
    decisions, rejections = config_policy_snapshot(action_requests)
    if decisions is not None:
        return _HitlResolution(decisions, human_prompted=False)

    # A channel bridge owns a further fast path (its session grant), so it
    # gets the budget flag and reports whether it actually prompted.
    if outcome_fn is not None:
        outcome = outcome_fn(action_requests, human_budget_exhausted)
        if outcome.budget_exhausted:
            return _HitlResolution(None, human_prompted=False, budget_exhausted=True)
        return _HitlResolution(
            outcome.decisions,
            human_prompted=outcome.prompted,
            session_granted=outcome.session_granted,
            grant_in_force=outcome.grant_in_force,
            rejected=outcome.rejected,
        )

    # After the auto fast paths: a spent human budget must not prompt, but
    # it also must not have blocked the session grant / allow-list above.
    if human_budget_exhausted:
        return _HitlResolution(None, human_prompted=False, budget_exhausted=True)

    try:
        human = (
            prompt_fn(action_requests)
            if prompt_fn is not None
            else _prompt_hitl_approval(action_requests, question_runner=question_runner)
        )
    except _ApprovalUnanswered:
        return _HitlResolution(None, human_prompted=True)
    if human is None or any(d.get("type") != "approve" for d in human):
        return _HitlResolution(human, human_prompted=True, rejected=human is None)
    return _HitlResolution(
        decisions_after_human_approval(action_requests, rejections),
        human_prompted=True,
    )


def _prompt_hitl_approval(
    action_requests: list,
    *,
    question_runner: _QuestionRunner | None = None,
) -> list[dict] | None:
    """Display approval prompt and get user decision.

    Returns list of decisions if approved, None if rejected. Ctrl+C raises
    ``_StreamPromptCancelled``: the turn stops at the approval.

    Uses ``questionary.select()`` for arrow-key navigation, matching the
    style used by ``_resolve_ask_user_prompt``. Imports are lazy so the
    auto-approve / shell-allow-list fast paths in ``_resolve_hitl_approval``
    don't pay for them.
    """
    global _session_auto_approve

    import questionary  # type: ignore[import-untyped]

    from ..backends import asks_a_person, shown_extra_write_paths
    from ..cli.widgets.thread_selector import PICKER_STYLE as _PICKER_STYLE

    console.print()
    panel_text = Text()
    for i, req in enumerate(action_requests):
        name = req.get("name", "")
        target = approval_target(name, req.get("args"))
        desc = f"{name}: {target}" if target else name
        if panel_text.plain:
            panel_text.append("\n")
        panel_text.append(f"  {i + 1}. {desc}", style="yellow")
        for path in shown_extra_write_paths(req):
            panel_text.append(f"\n       extra write path: {path}", style="yellow")
    if asks_a_person(action_requests):
        panel_text.append(
            '\n  "Approve all (session)" approves this card too; later calls with '
            "extra write paths still ask.",
            style="dim",
        )

    console.print(
        Panel(
            panel_text,
            title="Approval Required",
            border_style="yellow",
            padding=(0, 1),
        )
    )

    n = len(action_requests)
    if n <= 1:
        approve_label = "Approve"
        reject_label = "Reject"
    else:
        approve_label = f"Approve all {n}"
        reject_label = f"Reject all {n}"
    auto_label = "Approve all (session)"

    try:
        question = questionary.select(
            "Approval required",
            choices=[approve_label, reject_label, auto_label],
            style=_PICKER_STYLE,
        )
        selected = (
            question_runner(question) if question_runner is not None else question.ask()
        )
    except EOFError:
        # No terminal to read from: nobody declined.
        console.print("[dim]  Left unanswered.[/dim]")
        raise _ApprovalUnanswered from None
    except KeyboardInterrupt:
        raise _StreamPromptCancelled from None

    if selected is None:  # Ctrl+C inside questionary
        # A stop, as Ctrl+C on the TUI's approval is; Reject is the decline.
        raise _StreamPromptCancelled

    if selected == approve_label:
        return [{"type": "approve"} for _ in action_requests]
    if selected == auto_label:
        _session_auto_approve = True
        return [{"type": "approve"} for _ in action_requests]
    console.print("[dim]  Rejected.[/dim]")
    return None


def _resolve_ask_user_prompt(
    ask_user_data: dict,
    *,
    question_runner: _QuestionRunner | None = None,
) -> dict:
    """Interactive console Q&A for ask_user events.

    Presents multiple-choice questions with arrow-key navigation via
    ``questionary.select()`` and free-text questions via
    ``questionary.text()`` with required-field validation.  Matches the
    questionary style used throughout the rest of the CLI.  Ctrl+C raises
    ``_StreamPromptCancelled``: the turn stops at the question.
    """
    import questionary  # type: ignore[import-untyped]

    from ..cli.widgets.thread_selector import PICKER_STYLE as _PICKER_STYLE

    questions = ask_user_data.get("questions", [])
    if not questions:
        return {"answers": [], "status": "answered"}

    total = len(questions)
    console.print()
    console.print(
        Panel(
            Text("Quick check-in from EvoScientist", style="bold"),
            border_style="cyan",
            padding=(0, 1),
        )
    )
    console.print()

    answers: list[str] = []
    try:
        for i, q in enumerate(questions):
            q_text = q.get("question", "")
            q_type = q.get("type", "text")
            required = q.get("required", True)
            optional_suffix = " (optional)" if not required else ""
            # The prompt is redrawn in place and silently cut when it is
            # taller than the terminal, so a long question is printed above
            # it and only its last line stays in the prompt.
            body, _, last_line = str(q_text).rstrip().rpartition("\n")
            if body:
                console.print(Text(body))
            prompt_text = f"({i + 1}/{total}) {last_line}{optional_suffix}"

            def _make_validator(is_required: bool):
                def _validate(v: str) -> bool | str:
                    if is_required and not v.strip():
                        return "This field is required."
                    return True

                return _validate

            if q_type == "multiple_choice":
                choices = q.get("choices", [])
                choice_labels = [c.get("value", str(c)) for c in choices]
                skip_label = "Skip"
                if not required:
                    choice_labels.append(skip_label)
                other_label = "Other (type your answer)"
                choice_labels.append(other_label)

                question = questionary.select(
                    prompt_text,
                    choices=choice_labels,
                    style=_PICKER_STYLE,
                )
                selected = (
                    question_runner(question)
                    if question_runner is not None
                    else question.ask()
                )

                if selected is None:  # Ctrl+C
                    raise KeyboardInterrupt

                if selected == skip_label:
                    answers.append("")
                    console.print()
                    continue

                if selected == other_label:
                    question = questionary.text(
                        "Your answer:",
                        validate=_make_validator(required),
                        style=_PICKER_STYLE,
                    )
                    selected = (
                        question_runner(question)
                        if question_runner is not None
                        else question.ask()
                    )
                    if selected is None:
                        raise KeyboardInterrupt

                answers.append(selected)

            else:
                question = questionary.text(
                    prompt_text,
                    validate=_make_validator(required),
                    style=_PICKER_STYLE,
                )
                answer = (
                    question_runner(question)
                    if question_runner is not None
                    else question.ask()
                )

                if answer is None:  # Ctrl+C
                    raise KeyboardInterrupt

                answers.append(answer)

            console.print()

    except EOFError:
        console.print("[dim]  Cancelled.[/dim]")
        return {"status": "cancelled"}
    except KeyboardInterrupt:
        raise _StreamPromptCancelled from None

    return {"answers": answers, "status": "answered"}


def _run_streaming(
    agent: "CompiledStateGraph | None",
    message: GraphRunInput,
    thread_id: str,
    show_thinking: bool,
    interactive: bool,
    on_thinking: Callable[[str], None] | None = None,
    on_todo: Callable[[list[dict]], None] | None = None,
    on_file_write: Callable[[str], None] | None = None,
    work_dir: str | Path | None = None,
    media_dir: str | Path | None = None,
    routes: dict[str, Any] | None = None,
    dangerous: bool = False,
    on_stream_event: Callable[[str, Any], Any] | None = None,
    status_footer_builder: Callable[[], Any] | None = None,
    metadata: dict[str, object] | None = None,
    configurable_extra: dict[str, Any] | None = None,
    hitl_prompt_fn: Callable[[list], list[dict] | None] | None = None,
    ask_user_prompt_fn: Callable[[dict], dict] | None = None,
    cancel_scope: str | None = None,
    *,
    hitl_outcome_fn: Callable[[list, bool], "ApprovalOutcome"] | None = None,
    queue_close_only: bool = False,
    gateway: GraphGateway,
    received_files: ReceivedFiles | None = None,
    runtime: AsyncRuntime | None = None,
    rubric: str | None = None,
    approve_all_at_start: bool = False,
    bg_processes: dict[str, dict] | None = None,
    notified_async_runs: dict[str, str] | None = None,
    goal_request: dict[str, Any] | None = None,
    _state: StreamState | None = None,
    _media_sent: set[str] | None = None,
    _sent_thinking_text: str | None = None,
) -> str:
    """Run async streaming and render with Rich Live display.

    Bridges the async stream_agent_events() into synchronous Rich Live rendering.

    Args:
        agent: Compiled agent graph; None when the langgraph server runs it
        message: User message
        thread_id: Thread ID
        show_thinking: Whether to show thinking panel
        interactive: If True, use simplified final display (no panel)
        on_thinking: Optional sync callback receiving full thinking text.
            Called when thinking ends (transitions to tool/text) and
            accumulated thinking >= 200 chars. Uses content-based
            deduplication across resume/HITL cycles so the same thinking
            is not replayed, but genuinely new thinking is still sent.
        on_todo: Optional sync callback receiving todo items list.
            Called at most once per round, at the first successful
            write_todos result that leaves a non-empty list.
        on_file_write: Optional sync callback receiving the path of a temporary copy
            when the agent or a sub-agent writes or reads a media file
            (image/pdf/audio/video) via write_file or read_file.
        work_dir: The folder the agent works in; virtual paths in tool calls
            resolve against it before ``on_file_write`` is called (see
            :func:`resolve_media_path`).
        media_dir: The workspace's media folder when the sandbox is told about
            it (``SessionDirs.sandbox_media_dir``); files there are sent too.
        dangerous: The sandbox runs in dangerous mode, so host paths in tool
            calls name real files anywhere.
        routes: The agent's file tool routes (``file_tool_routes``), so a
            path under ``/skills/`` or ``/memories/`` names that tier's file.
        received_files: The files that came from the user during this turn
            (:func:`received_media_state`); a read of one is not sent back
            while it is unchanged.
        metadata: Optional metadata dict forwarded to ``stream_agent_events``
            for LangGraph checkpoint persistence.
        gateway: Graph/thread gateway supplied by the active runtime.
        approve_all_at_start: The channel this turn came from already holds an
            "approve all" grant, so the turn's first call carries it.

    Returns:
        The final response text.
    """
    if runtime is None:
        with AsyncRuntime(thread_name="evosci-stream-runtime") as owned_runtime:
            return _run_streaming(
                agent=agent,
                message=message,
                thread_id=thread_id,
                show_thinking=show_thinking,
                interactive=interactive,
                on_thinking=on_thinking,
                on_todo=on_todo,
                on_file_write=on_file_write,
                work_dir=work_dir,
                media_dir=media_dir,
                routes=routes,
                dangerous=dangerous,
                on_stream_event=on_stream_event,
                status_footer_builder=status_footer_builder,
                metadata=metadata,
                configurable_extra=configurable_extra,
                hitl_prompt_fn=hitl_prompt_fn,
                ask_user_prompt_fn=ask_user_prompt_fn,
                cancel_scope=cancel_scope,
                hitl_outcome_fn=hitl_outcome_fn,
                queue_close_only=queue_close_only,
                gateway=gateway,
                received_files=received_files,
                runtime=owned_runtime,
                rubric=rubric,
                approve_all_at_start=approve_all_at_start,
                goal_request=goal_request,
                bg_processes=bg_processes,
                notified_async_runs=notified_async_runs,
                _state=_state,
                _media_sent=_media_sent,
                _sent_thinking_text=_sent_thinking_text,
            )

    # Scope-less callers keep the legacy single-event semantics. Scoped
    # callers use unique per-request scopes, so pre-start `/stop` must
    # remain armed until this run consumes it.
    if _state is None and cancel_scope is None:
        clear_stream_cancel()

    state = _state if _state is not None else StreamState()
    if _media_sent is None:
        _media_sent = set()
    turn_started = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    _MIN_THINKING_LEN = 200
    typed: list[Any] = []  # Keys for the next input prompt, unless the turn is stopped.

    stop_unconfirmed = threading.Event()
    turn_pause = TurnPause()

    def _stopped_response() -> str:
        _, final_text = build_stopped_response_text(state.response_text)
        state.response_text = final_text
        return state.with_media_notice(final_text)

    from ..backends import approve_all_configurable_extra
    from ..rubric_session import merge_configurable_extra

    # Which calls carry the session grant: see ``_hitl_when``. Decided where
    # each answer is built, never from the flag at a round's top.
    turn_granted = approve_all_at_start
    approve_all_carry = turn_granted or _session_auto_approve

    async def _send_child_media() -> None:
        if on_file_write:
            await forward_async_writes(
                gateway,
                _graph_target_for_local_agent(agent, metadata),
                thread_id,
                _media_sent,
                on_file_write,
                work_dir,
                since=turn_started,
                announced=notified_async_runs,
                media_dir=media_dir,
                routes=routes,
                received_files=received_files,
                failed_media_copies=state.failed_media_copies,
            )

    async def _consume() -> None:
        nonlocal _sent_thinking_text, _todo_sent
        event_stream = gateway.stream_events(
            RunRequest(
                message=message,
                thread_id=thread_id,
                metadata=metadata,
                configurable_extra=merge_configurable_extra(
                    configurable_extra,
                    approve_all_configurable_extra(approve_all_carry),
                ),
                target=_graph_target_for_local_agent(agent, metadata),
                rubric=rubric,
                # Read only with the turn's first input; a resume ignores it.
                goal_request=goal_request,
                bg_processes=bg_processes,
                notified_async_runs=notified_async_runs,
                on_stop_unconfirmed=stop_unconfirmed.set,
                turn_pause=turn_pause,
            )
        )
        try:
            async for event in event_stream:
                if is_stream_cancel_requested(cancel_scope):
                    _stopped_response()
                    return
                # Ask the first ask_user, as the TUI and the consumer do; the
                # others come back on the resume stream.
                pending_ask_user_before = state.pending_ask_user
                event_type = state.handle_event(event)
                if event_type == "ask_user" and pending_ask_user_before is not None:
                    state.pending_ask_user = pending_ask_user_before

                # Relay thinking to channel when transitioning away from
                # thinking phase.  Uses content comparison so that replayed
                # thinking after resume is skipped, but genuinely new
                # thinking is still delivered.
                if (
                    on_thinking
                    and event_type != "thinking"
                    and state.thinking_text
                    and len(state.thinking_text) >= _MIN_THINKING_LEN
                ):
                    current = state.thinking_text.rstrip()
                    if current != _sent_thinking_text:
                        on_thinking(current)
                        _sent_thinking_text = current

                # Send the todo list to the channel at the first successful
                # write_todos result (a rejected list is never sent)
                if (
                    on_todo
                    and not _todo_sent
                    and event_type == "tool_result"
                    and event.get("name") == "write_todos"
                    and event.get("success", True)
                    and state.todo_items
                ):
                    on_todo(state.todo_items)
                    _todo_sent = True

                # Send the media file a write_file / read_file result names
                if on_file_write:
                    forward_media_result(
                        state,
                        event,
                        _media_sent,
                        on_file_write,
                        work_dir,
                        media_dir=media_dir,
                        routes=routes,
                        dangerous=dangerous,
                        received_files=received_files,
                    )

                # A resumed run may still revise a child's file.
                if (
                    event_type == "done"
                    and state.pending_ask_user is None
                    and state.pending_interrupt is None
                ):
                    await _send_child_media()

                if on_stream_event is not None:
                    callback_result = on_stream_event(event_type, state)
                    if inspect.isawaitable(callback_result):
                        await callback_result

                live.update(
                    create_streaming_display(
                        **state.get_display_args(),
                        show_thinking=show_thinking,
                        response_markdown=state.get_response_markdown(),
                        status_footer=(
                            status_footer_builder() if status_footer_builder else None
                        ),
                    )
                )
        finally:
            aclose = getattr(event_stream, "aclose", None)
            if aclose is not None:
                await aclose()

    def _stopped_at_pause(reason: "ParkedCloseReason") -> str:
        """End a stopped turn that leaves an approval or a question open.

        The next message must not land on it: a stop at an approval refuses it (``rejected``),
        as Ctrl+C on the prompt does, and one at a question withdraws what is open
        (``stopped``). The close does not wait for the paused run: when another task of the
        step is still running, the thread's runs are cancelled and the pause is closed as
        stopped.
        """
        typed.clear()
        _close_parked_turn(reason, stopped=True)
        return _stopped_response()

    def _close_parked_turn(
        reason: "ParkedCloseReason", *, stopped: bool = False
    ) -> str:
        """End the turn at a pause that will not be answered.

        Closes the parked interrupt without resuming the agent (a rejecting
        resume would run another invisible model step) and returns the
        partial response gathered so far. At the round limit (issue #469) a
        notice is printed, and channel callers (``hitl_outcome_fn``) also get
        it in the returned text, because the console line never reaches them.
        A decline or an unanswered pause (not *stopped*) is closed by a run
        queued behind the paused one, and the turn waits for it, so a
        single-shot run exits on a settled thread: the other tasks of the step
        finish first, and the sub-agents left running then show how they
        ended. A stop during the wait cancels them. A channel turn, or an
        ``EvoSci serve`` notification turn (*queue_close_only*), leaves the
        close to the server and ends at once; the chat is told when other
        tasks still run.
        """
        # Stops made before the close begins must not cancel it; only a stop
        # made while it runs does.
        ignored_request = _stream_cancel_request_count(cancel_scope)
        at_limit = reason == "round_limit"
        if at_limit:
            from ..channels.hitl_budget import (
                HITL_BUDGET_STOP_NOTICE,
                MAX_HITL_TOTAL_ROUNDS,
                MAX_HUMAN_HITL_ROUNDS,
            )

            limit = (
                MAX_HITL_TOTAL_ROUNDS
                if total_rounds >= MAX_HITL_TOTAL_ROUNDS
                else MAX_HUMAN_HITL_ROUNDS
            )
            console.print(f"[yellow]{HITL_BUDGET_STOP_NOTICE}[/yellow]")
            _logger.warning("HITL loop reached max rounds (%d), stopping", limit)
        from ..backends import (
            QUEUED_CLOSE_NOTICE,
            QUEUED_CLOSE_REASONS,
            REJECT_WAIT_NOTICE,
            is_interrupt_id,
        )

        # A pseudo id (no LangGraph id) leaves nothing to match: no guard.
        pause_ids = [
            pause.get("interrupt_id")
            for pause in (state.pending_interrupt, state.pending_ask_user)
            if pause is not None
        ]
        guard = (
            pause_ids if pause_ids and all(map(is_interrupt_id, pause_ids)) else None
        )
        state.pending_interrupt = None
        state.pending_ask_user = None
        queued = reason in QUEUED_CLOSE_REASONS and not stopped
        joined = queued and hitl_outcome_fn is None and not queue_close_only
        target = _graph_target_for_local_agent(agent, metadata)
        detached = {
            sa.parent_tool_call_id: sa
            for sa in state.subagents
            if sa.detached and sa.parent_tool_call_id
        }
        late: list[dict] = []
        # Once the close has run, a stop cuts only the results read: the
        # thread may already run another client's turn.
        closed = False

        async def _show_wait_notice() -> None:
            console.print(f"[yellow]{REJECT_WAIT_NOTICE}[/yellow]")

        async def _tell_chat() -> None:
            from ..cli.channel import publish_to_channel_origin

            console.print(f"[yellow]{QUEUED_CLOSE_NOTICE}[/yellow]")
            publish_to_channel_origin(thread_id, QUEUED_CLOSE_NOTICE)

        async def _run_close() -> None:
            nonlocal closed
            from ..backends import (
                close_parked_checkpoint,
                close_stopped_pause,
                queue_pause_close,
            )
            from .replay import late_results

            if stopped:
                if not await close_stopped_pause(
                    gateway, target, thread_id, reason=reason
                ):
                    stop_unconfirmed.set()
                closed = True
                return
            if queued and not joined:
                await queue_pause_close(
                    gateway,
                    target,
                    thread_id,
                    reason=reason,
                    interrupt_ids=guard,
                    on_busy=_tell_chat,
                )
                return
            await close_parked_checkpoint(
                gateway,
                target,
                thread_id,
                reason=reason,
                on_busy=_show_wait_notice if joined else None,
                interrupt_ids=guard if joined else None,
                queued=joined,
            )
            closed = True
            if joined and detached:
                late.extend(
                    await late_results(gateway, target, thread_id, set(detached))
                )

        def _show_detached_ends(*, cut: bool) -> None:
            """How the sub-agents left running ended: their results after the
            close, or cut by a stop. Nothing redraws the turn's frame now."""
            for event in late:
                if event["type"] == "tool_result" and event["id"] in detached:
                    state.handle_event(event)
            for sa in detached.values():
                if sa.detached and cut:
                    sa.detached = False
                    sa.cut = True
                if not sa.detached:
                    for elem in _render_subagent_section(sa, compact=True):
                        console.print(elem)

        close_handle: RuntimeHandle[None] | None = None

        def _register_close(handle: RuntimeHandle[None]) -> None:
            nonlocal close_handle
            close_handle = handle
            _register_stream_cancel_handle(
                cancel_scope, handle, ignored_request=ignored_request
            )

        try:
            runtime.run_sync(_run_close, on_submitted=_register_close)
            if not stopped and not is_stream_cancel_requested(cancel_scope):
                runtime.run_sync(_send_child_media)
            if joined:
                _show_detached_ends(cut=False)
        except concurrent.futures.CancelledError:
            if not is_stream_cancel_requested(cancel_scope):
                raise
            _stopped_response()
            if stopped and not closed:
                stop_unconfirmed.set()
            elif queued and not closed:
                from ..backends import stop_thread_runs

                if not runtime.run_sync(
                    lambda: stop_thread_runs(gateway, target, thread_id)
                ):
                    stop_unconfirmed.set()
                _show_detached_ends(cut=True)
        except Exception:
            if stopped:
                stop_unconfirmed.set()
            # The close logged why (a close run on the server logs it there);
            # the turn ends either way.
            _logger.debug(
                "Parked HITL checkpoint close failed on thread %s",
                thread_id,
                exc_info=True,
            )
        finally:
            if close_handle is not None:
                _unregister_stream_cancel_handle(cancel_scope, close_handle)
        text = state.with_media_notice((state.response_text or "").strip())
        if not at_limit or hitl_outcome_fn is None:
            return text
        from ..channels.hitl_budget import channel_response_with_budget_stop

        return channel_response_with_budget_stop(text)

    try:
        # Iterative HITL resume loop (converted from recursion so a long
        # unattended turn cannot exhaust the frame stack). Only rounds that
        # prompted a human count toward the human budget in
        # ``channels.hitl_budget``; auto-resolved rounds are free (issue #469).
        human_rounds = 0
        total_rounds = 0

        stream_handle: RuntimeHandle[None] | None = None

        def _register(handle: RuntimeHandle[None]) -> None:
            nonlocal stream_handle
            stream_handle = handle
            _register_stream_cancel_handle(cancel_scope, handle)

        async def _run_with_refresh() -> None:
            async def _periodic_refresh() -> None:
                try:
                    while True:
                        await asyncio.sleep(0.05)
                        live.refresh()
                except asyncio.CancelledError:
                    pass

            refresh_task = asyncio.ensure_future(_periodic_refresh())
            try:
                with bind_stream_cancel(cancel_scope):
                    await _consume()
            finally:
                refresh_task.cancel()
                try:
                    await refresh_task
                except asyncio.CancelledError:
                    pass
                # Render clean final frame before Live exits (no spinners, expanded tools)
                if (
                    state.pending_interrupt is not None
                    or state.pending_ask_user is not None
                ):
                    # Interrupted: render current state (not final) so it
                    # looks continuous when prompt appears.
                    final_display = create_streaming_display(
                        **state.get_display_args(),
                        show_thinking=show_thinking,
                        response_markdown=state.get_response_markdown(),
                        status_footer=resolve_final_status_footer(
                            interactive, status_footer_builder
                        ),
                    )
                elif interactive:
                    final_display = create_streaming_display(
                        **state.get_display_args(),
                        show_thinking=show_thinking,
                        is_final=True,
                        final_show_thinking=False,
                        response_markdown=state.get_response_markdown(),
                        status_footer=resolve_final_status_footer(
                            interactive, status_footer_builder
                        ),
                    )
                else:
                    final_display = create_streaming_display(
                        **state.get_display_args(),
                        show_thinking=show_thinking,
                        is_final=True,
                        final_show_thinking=True,
                        final_thinking_max_length=DisplayLimits.THINKING_FINAL,
                        response_markdown=state.get_response_markdown(),
                        status_footer=resolve_final_status_footer(
                            interactive, status_footer_builder
                        ),
                    )
                _update_final_live_frame(live, final_display, stream_handle)

        while True:
            total_rounds += 1
            _todo_sent = False
            if is_stream_cancel_requested(cancel_scope):
                return _stopped_response()

            with Live(
                console=console,
                auto_refresh=False,
                transient=False,
                vertical_overflow="visible",
            ) as live:
                live.update(
                    create_streaming_display(
                        is_waiting=True,
                        status_footer=(
                            status_footer_builder() if status_footer_builder else None
                        ),
                    )
                )

                stream_handle = None
                try:
                    runtime.run_sync(_run_with_refresh, on_submitted=_register)
                except concurrent.futures.CancelledError:
                    if not is_stream_cancel_requested(cancel_scope):
                        raise
                    # The runtime can stop waiting for cancellation before the
                    # server's deadline. Do not lose the notice on loop shutdown.
                    if stream_handle is not None and not stream_handle.wait_settled(0):
                        stop_unconfirmed.set()
                    _stopped_response()
                finally:
                    if stream_handle is not None:
                        _unregister_stream_cancel_handle(cancel_scope, stream_handle)

            # Flush any remaining thinking that wasn't sent during streaming.
            if on_thinking and state.thinking_text:
                current = state.thinking_text.rstrip()
                if len(current) >= _MIN_THINKING_LEN and current != _sent_thinking_text:
                    on_thinking(current)
                    _sent_thinking_text = current

            # Total cap applies even to auto-resolved pendings. The human
            # budget is applied later, only when a prompt would actually be
            # shown, so a session grant still auto-resolves after 50 human
            # rounds (issue #469).
            from ..channels.hitl_budget import hitl_budget_stop

            if (
                state.pending_ask_user is not None
                or state.pending_interrupt is not None
            ) and hitl_budget_stop(
                human_rounds=human_rounds,
                total_rounds=total_rounds,
                needs_human=False,
            ):
                return _close_parked_turn("round_limit")

            # ask_user: check before HITL (ask_user uses the same resume loop)
            if state.pending_ask_user is not None:
                if hitl_budget_stop(
                    human_rounds=human_rounds,
                    total_rounds=total_rounds,
                    needs_human=True,
                ):
                    return _close_parked_turn("round_limit")
                human_rounds += 1  # ask_user always prompts a human
                if is_stream_cancel_requested(cancel_scope):
                    return _stopped_at_pause("stopped")
                if ask_user_prompt_fn is not None:
                    result = ask_user_prompt_fn(state.pending_ask_user)
                else:
                    try:
                        result = _resolve_ask_user_prompt(
                            state.pending_ask_user,
                            question_runner=lambda question: (
                                _run_owned_questionary_prompt(
                                    question,
                                    typed,
                                    runtime=runtime,
                                    cancel_scope=cancel_scope,
                                )
                            ),
                        )
                    except _StreamPromptCancelled:
                        return _stopped_at_pause("stopped")
                # Whatever the answer was, a stopped turn does not resume.
                if is_stream_cancel_requested(cancel_scope):
                    return _stopped_at_pause("stopped")
                from ..backends import build_ask_user_resume

                interrupt_id = state.pending_ask_user.get("interrupt_id")
                state.pending_ask_user = None
                state.thinking_text = ""  # reset accumulation for fresh round
                message = build_ask_user_resume(interrupt_id, result)
                approve_all_carry = turn_granted or _session_auto_approve
                continue

            # HITL: check for pending interrupt and handle approval
            if state.pending_interrupt is not None:
                if is_stream_cancel_requested(cancel_scope):
                    return _stopped_at_pause("rejected")
                try:
                    resolution = _resolve_hitl_approval(
                        state.pending_interrupt,
                        prompt_fn=hitl_prompt_fn,
                        outcome_fn=hitl_outcome_fn,
                        question_runner=(
                            None
                            if hitl_prompt_fn is not None or hitl_outcome_fn is not None
                            else lambda question: _run_owned_questionary_prompt(
                                question,
                                typed,
                                runtime=runtime,
                                cancel_scope=cancel_scope,
                            )
                        ),
                        human_budget_exhausted=hitl_budget_stop(
                            human_rounds=human_rounds,
                            total_rounds=total_rounds,
                            needs_human=True,
                        ),
                    )
                except _StreamPromptCancelled:
                    return _stopped_at_pause("rejected")
                if resolution.budget_exhausted:
                    return _close_parked_turn("round_limit")
                if resolution.human_prompted:
                    human_rounds += 1
                # Whatever the answer was, a stopped turn does not resume.
                if is_stream_cancel_requested(cancel_scope):
                    return _stopped_at_pause("rejected")
                if resolution.decisions is not None:
                    from ..backends import answer_keeps_grant, build_hitl_resume

                    interrupt_id = state.pending_interrupt.get("interrupt_id")
                    state.pending_interrupt = None
                    state.thinking_text = ""  # reset accumulation for fresh round
                    message = build_hitl_resume(interrupt_id, resolution.decisions)
                    turn_granted = turn_granted or resolution.grant_in_force
                    approve_all_carry = answer_keeps_grant(
                        resolution.session_granted, resolution.decisions
                    )
                    continue
                return _close_parked_turn(
                    "rejected" if resolution.rejected else "unanswered"
                )

            # Everything (tools, thinking, todos, response) is already on screen
            # from Live's final frame (transient=False). No need to re-print.

            return state.with_media_notice((state.response_text or "").strip())
    except Exception as exc:
        # Shown here for every caller, so none repeats it.
        if not console.is_terminal:
            console.line()  # Live leaves its last line open there.
        console.print(Text(f"Error: {exc}", style="red"))
        exc.already_shown = True
        raise
    finally:
        if typed and not is_stream_cancel_requested(cancel_scope):
            from prompt_toolkit.application import get_app_session
            from prompt_toolkit.input.typeahead import get_typeahead, store_typeahead

            terminal = get_app_session().input
            store_typeahead(terminal, typed + get_typeahead(terminal))
        discard_stream_cancel(cancel_scope)
        if stop_unconfirmed.is_set():
            from ..backends import STOP_UNCONFIRMED

            console.print(f"[yellow]{STOP_UNCONFIRMED}[/yellow]")
            if hitl_outcome_fn is not None or ask_user_prompt_fn is not None:
                from ..cli.channel import publish_to_channel_origin

                publish_to_channel_origin(thread_id, STOP_UNCONFIRMED)


# ---------------------------------------------------------------------------
# Thread-safe static streaming (for background channels)
# ---------------------------------------------------------------------------


async def _astream_to_console(
    agent: "CompiledStateGraph",
    message: str,
    thread_id: str,
    show_thinking: bool = True,
    *,
    gateway: GraphGateway,
) -> str:
    """Stream agent events to console using static prints (thread-safe, no Live).

    Used by the background iMessage channel to show streaming output in the CLI
    without conflicting with prompt_toolkit's terminal handling in the main thread.

    Rich console.print() is thread-safe (internal lock), unlike Live which is not.

    Args:
        agent: Compiled agent graph
        message: User message
        thread_id: Thread ID for conversation persistence
        show_thinking: Whether to display thinking panel

    Returns:
        The final response text.
    """
    state = StreamState()

    async for event in gateway.stream_events(
        RunRequest(
            message=message,
            thread_id=thread_id,
            target=_graph_target_for_local_agent(agent),
        )
    ):
        etype = state.handle_event(event)

        # Only show subagent starts as real-time progress.
        # Full results rendered by display_final_results() after streaming.
        if etype == "subagent_start":
            name = event["name"]
            desc = event.get("description", "")
            line = Text()
            line.append("\u25b6 ", style="cyan bold")
            line.append(f"Cooking with {name}", style="cyan bold")
            if desc:
                short = desc[:50] + "\u2026" if len(desc) > 50 else desc
                line.append(f" \u2014 {short}", style="dim")
            console.print(line)

    # Final output (streaming layout: tools → Task List → subagents → response)

    # Thinking
    if show_thinking and state.thinking_text:
        dt = state.thinking_text.rstrip()
        if len(dt) > 500:
            dt = dt[:250] + "\n\u2026truncated\u2026\n" + dt[-250:]
        console.print(
            Panel(Text(dt, style="dim"), title="Thinking", border_style="blue")
        )

    # Summarization
    if state.summarization_text:
        st = state.summarization_text.rstrip()
        if len(st) > 500:
            st = st[:500] + " ..."
        console.print(
            Panel(
                Text(st, style="dim italic"),
                title="Context Summarized",
                border_style="#f59e0b",
            )
        )

    # 1) Regular (non-task) tools — above Task List
    for tc in state.tool_calls:
        if tc.get("name", "").lower() == "task":
            continue
        tr = _tool_result_for_call(state.tool_results, tc)
        console.print(_render_tool_call_line(tc, tr))
        if tr and not _result_succeeded(tr):
            for elem in format_tool_result_compact(
                tr["name"], tr.get("content", ""), success=False
            ):
                console.print(elem)

    # 2) Task List panel — middle
    if state.todo_items:
        console.print(_render_todo_panel(state.todo_items))
        console.print()

    # 3) Subagent sections (compact) — below Task List
    for sa in state.subagents:
        if sa.tool_calls or not sa.is_active:
            for elem in _render_subagent_section(sa, compact=True):
                console.print(elem)

    # 4) Response
    if state.response_text:
        clean = state.response_text.strip()
        while clean.endswith("\n...") or clean.rstrip() == "...":
            clean = clean.rstrip().removesuffix("...").rstrip()
        console.print()
        console.print(
            Markdown(_fix_markdown_heading_spacing(clean or state.response_text))
        )
        console.print()

    return (state.response_text or "").strip()
