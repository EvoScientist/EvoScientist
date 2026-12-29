"""Background channel management — bus mode with ChannelManager.

Architecture:
  Bus thread: runs ChannelManager + all channels + inbound consumer.
  Main CLI thread: runs agent invocations (to avoid event-loop conflicts).

The inbound consumer does NOT call the agent directly.  Instead it
enqueues a ``ChannelMessage`` on a thread-safe ``queue.Queue`` and waits
for the main thread to set a response via ``_set_channel_response()``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import queue
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from rich.panel import Panel
from rich.text import Text

from ..channels.capabilities import ChannelCapabilities
from ..channels.interaction import (
    ASK_USER_TIMEOUT,
    HITL_APPROVAL_TIMEOUT,
    UNRECOGNIZED_FEEDBACK,
    ApprovalOutcome,
    ApprovalPolicy,
    InteractionIO,
    PendingReplyRegistry,
    agent_message_text,
    is_slash_command,
    is_stop_command,
    resolve_approval,
    resolve_ask_user,
)
from ..commands.base import ChannelRuntime
from ..stream.console import console

if TYPE_CHECKING:
    from pathlib import Path

    from ..gateway import GraphGateway
    from ..paths import SessionDirs
    from ..runtime import AsyncRuntime
    from ..stream.display import ReceivedFiles
    from .async_notifier import AsyncTaskNotification

_channel_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Queue bridge: bus thread  ⇄  main CLI thread
# ---------------------------------------------------------------------------


@dataclass
class ChannelMessage:
    """A message from a channel, enqueued for the main CLI thread."""

    msg_id: str
    content: str
    sender: str
    channel_type: str
    metadata: dict | None = None
    # Filled by the bus consumer so the main thread can send callbacks
    channel_ref: Any = None  # Channel instance (for thinking / todo / file)
    bus_ref: Any = None  # MessageBus (for publishing outbound)
    chat_id: str = ""
    message_id: str | None = None
    media: list[str] = field(default_factory=list)
    is_group: bool = False

    @property
    def agent_text(self) -> str:
        """The text a turn sends to the agent; ``content`` is what is shown."""
        return agent_message_text(self.content, self.sender, is_group=self.is_group)


# Thread-safe queue: bus → main
_message_queue: queue.Queue[ChannelMessage] = queue.Queue()

# Pending responses:
# main → bus (msg_id → {"future": Future[str], "loop": loop, "response": str|None})
_pending_responses: dict[str, dict] = {}
# Sentinel response: the command's output already reached the channel via the
# command UI, so the bus consumer must not deliver a second message.
COMMAND_OUTPUT_ALREADY_SENT = "__evosci-command-output-already-sent__"
_response_lock = threading.Lock()

_RESPONSE_TIMEOUT = 600.0
_LATE_RESPONSE_TIMEOUT = 86400.0
_LATE_RESPONSE_NOTICE = "Still working on it. I'll send the result when it's ready."
_channel_request_lock = threading.Lock()
_channel_requests: dict[str, dict[str, Any]] = {}
_session_requests: dict[str, list[str]] = {}
_cancelled_channel_messages: set[str] = set()


def _enqueue_channel_message(msg: ChannelMessage) -> asyncio.Future[str]:
    """Enqueue a channel message for the main thread and return a wait future."""
    loop = asyncio.get_running_loop()
    future: asyncio.Future[str] = loop.create_future()
    with _response_lock:
        _pending_responses[msg.msg_id] = {
            "future": future,
            "loop": loop,
            "response": None,
        }
    _register_channel_request(msg)
    _message_queue.put(msg)
    return future


def _set_channel_response(msg_id: str, response: str) -> None:
    """Set the response for a channel message and unblock the bus consumer."""
    with _response_lock:
        slot = _pending_responses.get(msg_id)
        if slot:
            slot["response"] = response
            future = slot["future"]
            loop = slot["loop"]
        else:
            return

    def _resolve_future() -> None:
        if not future.done():
            future.set_result(response)

    loop.call_soon_threadsafe(_resolve_future)


def _pop_channel_response(msg_id: str, *, cancel_pending: bool = False) -> str | None:
    """Retrieve and remove the response for a channel message."""
    with _response_lock:
        slot = _pending_responses.pop(msg_id, None)
    if not slot:
        return None

    future = slot["future"]
    if cancel_pending and not future.done():
        future.cancel()
    return slot["response"]


def _channel_session_key(channel_type: str, chat_id: str) -> str:
    return f"{channel_type}:{chat_id}"


def _channel_message_session_key(msg: ChannelMessage) -> str:
    return _channel_session_key(msg.channel_type, msg.chat_id)


def _channel_message_cancel_scope(msg: ChannelMessage) -> str:
    return f"channel:{msg.channel_type}:{msg.chat_id}:{msg.msg_id}"


def _register_channel_request(msg: ChannelMessage) -> None:
    """Track a queued channel request so `/stop` can find it later."""
    session_key = _channel_message_session_key(msg)
    with _channel_request_lock:
        _channel_requests[msg.msg_id] = {
            "session_key": session_key,
            "cancel_scope": _channel_message_cancel_scope(msg),
            "state": "queued",
        }
        _session_requests.setdefault(session_key, []).append(msg.msg_id)


@contextmanager
def chat_can_stop_turn(chat: ChannelMessage) -> Iterator[None]:
    """Let *chat*'s ``/stop`` end a turn that no chat message started. Such a
    turn runs in the default stream scope, so the terminal can stop it too."""
    _register_channel_request(chat)
    with _channel_request_lock:
        _channel_requests[chat.msg_id].update(cancel_scope=None, state="active")
    try:
        yield
    finally:
        _complete_channel_request(chat.msg_id, discard_cancel_scope=False)


def stop_channel_turns() -> None:
    """Stop every running turn that a chat or a finished task started."""
    from ..stream.display import request_stream_cancel

    with _channel_request_lock:
        scopes = [
            slot["cancel_scope"]
            for slot in _channel_requests.values()
            if slot["state"] == "active"
        ]
    for scope in {None, *scopes}:
        request_stream_cancel(scope)


def _claim_channel_request(msg: ChannelMessage) -> bool:
    """Mark a queued request active. Returns False if it was cancelled first."""
    with _channel_request_lock:
        slot = _channel_requests.get(msg.msg_id)
        if slot is None or msg.msg_id in _cancelled_channel_messages:
            return False
        slot["state"] = "active"
        return True


def _claim_or_complete_channel_request(msg: ChannelMessage) -> bool:
    """Claim a request, or clean it up if `/stop` cancelled it while queued."""
    if _claim_channel_request(msg):
        return True
    _complete_channel_request(msg.msg_id)
    return False


def _channel_request_state(msg_id: str) -> str | None:
    with _channel_request_lock:
        slot = _channel_requests.get(msg_id)
        return slot.get("state") if slot is not None else None


def _complete_channel_request(
    msg_id: str,
    *,
    discard_cancel_scope: bool = True,
) -> None:
    """Forget a request once its waiter is resolved or cancelled."""
    with _channel_request_lock:
        slot = _channel_requests.pop(msg_id, None)
        _cancelled_channel_messages.discard(msg_id)
        if slot is not None:
            request_ids = _session_requests.get(slot["session_key"])
            if request_ids:
                try:
                    request_ids.remove(msg_id)
                except ValueError:
                    pass
                if not request_ids:
                    _session_requests.pop(slot["session_key"], None)

    if slot is not None and discard_cancel_scope:
        from ..stream.display import discard_stream_cancel

        discard_stream_cancel(slot["cancel_scope"])


def _cancel_channel_session(channel_type: str, chat_id: str) -> tuple[int, int]:
    """Cancel queued and active work for one channel chat session."""
    session_key = _channel_session_key(channel_type, chat_id)
    with _channel_request_lock:
        request_ids: list[str] = []
        cancelled_ids: list[str] = []
        active_scopes: list[str | None] = []
        with _response_lock:
            for msg_id in tuple(_session_requests.get(session_key, ())):
                request_slot = _channel_requests.get(msg_id)
                if request_slot is None:
                    continue
                response_slot = _pending_responses.get(msg_id)
                response_resolved = False
                if response_slot is not None:
                    future = response_slot["future"]
                    # Once a response is already resolved, leave the slot alone
                    # so the bus waiter can still publish it instead of falling
                    # back to "No response".
                    response_resolved = (
                        response_slot.get("response") is not None or future.done()
                    )
                    if not response_resolved:
                        request_ids.append(msg_id)

                should_cancel = False
                if response_slot is None:
                    should_cancel = request_slot.get("state") == "active"
                else:
                    should_cancel = not response_resolved

                if should_cancel:
                    cancelled_ids.append(msg_id)
                if request_slot.get("state") == "active" and should_cancel:
                    active_scopes.append(request_slot["cancel_scope"])
        _cancelled_channel_messages.update(cancelled_ids)

    for msg_id in request_ids:
        _pop_channel_response(msg_id, cancel_pending=True)

    if active_scopes:
        from ..stream.display import request_stream_cancel

        for cancel_scope in active_scopes:
            request_stream_cancel(cancel_scope)

    return len(request_ids), len(active_scopes)


# ---------------------------------------------------------------------------
# Slash command dispatch for channel messages
# ---------------------------------------------------------------------------
# Shared by all three UI surfaces that accept inbound channel messages:
# Rich CLI (``cli/interactive.py::_process_channel_message``), Textual
# TUI (``cli/tui_interactive.py``'s channel handler), and headless
# serve (``cli/commands.py::_serve_process_message``).  They all route
# ``/foo`` text through ``cmd_manager`` instead of feeding it to the
# LLM as a plain prompt; a slash naming an installed skill streams to
# the agent.


async def dispatch_channel_slash_command(
    msg: ChannelMessage,
    *,
    agent: Any,
    thread_id: str,
    checkpointer: Any,
    append_system: Callable[[str, str], None],
    dirs: SessionDirs,
    graph_gateway: GraphGateway,
    start_new_session_cb: Callable[[], Awaitable[None]] | None = None,
    handle_session_resume_cb: Callable[..., Awaitable[None]] | None = None,
    await_agent_ready: Callable[[], Awaitable[Any]] | None = None,
    on_cmd_completed: Callable[..., Awaitable[None]] | None = None,
    channel_runtime: ChannelRuntime | None = None,
    async_runtime: AsyncRuntime | None = None,
) -> bool:
    """Dispatch a slash command from a channel message.

    Returns True if the helper handled the message (successfully or with
    an error, including an unknown command) — the caller must then return
    without streaming anything to the agent.  Returns False for non-slash
    content and for ``/skill-name`` input naming an installed skill, so the
    caller streams it to the agent like any other message.

    Parameters
    ----------
    msg:
        The inbound ``ChannelMessage`` to inspect.
    agent:
        Default agent handle for the ``CommandContext``.  Commands that
        do not need the agent use this value directly.
    thread_id, dirs, checkpointer:
        Populate ``CommandContext``.
    append_system:
        ``(text, style)`` callback for local CLI/TUI log output.  Used
        by ``ChannelCommandUI`` to surface system breadcrumbs and by
        this helper to print the "Executed command from ..." line.
    start_new_session_cb, handle_session_resume_cb:
        Optional lifecycle callbacks forwarded to ``ChannelCommandUI``.
        Headless serve passes ``None`` — ``/new`` and ``/resume`` degrade
        gracefully via the default ``ChannelCommandUI`` messages.
    graph_gateway:
        Graph gateway forwarded to slash commands and channel resume-history
        rendering.
    await_agent_ready:
        Optional async resolver that blocks until the background agent
        load finishes.  Called only when ``cmd.needs_agent(args)`` is
        True.  Headless serve passes ``None`` because the agent is
        loaded up-front before the bus starts.
    on_cmd_completed:
        Optional ``async (ctx, original_agent, cmd) -> None`` callback
        fired only after ``cmd_manager.execute`` returns True.  The
        ``original_agent`` argument is the agent handle command execution
        started against: ``agent_for_ctx`` after any ``await_agent_ready``
        resolution, or the dispatcher's input agent when no resolver is
        supplied.  Callers can compare ``ctx.agent`` with
        ``original_agent`` to detect command-driven swaps.  Used by Rich
        CLI to (a) adopt an agent swap (``/model``) back into the
        running session and (b) refresh the status snapshot for
        commands that mutate session-level state (``/new``,
        ``/compact``) — mirrors the REPL dispatch at
        ``cli/interactive.py:1002-1030``.  Headless serve passes
        ``None`` since it cannot hot-swap its polling-loop agent.
    """
    if not is_slash_command(msg.content):
        return False

    try:
        return await _dispatch_channel_slash_impl(
            msg,
            agent=agent,
            thread_id=thread_id,
            dirs=dirs,
            checkpointer=checkpointer,
            append_system=append_system,
            start_new_session_cb=start_new_session_cb,
            handle_session_resume_cb=handle_session_resume_cb,
            await_agent_ready=await_agent_ready,
            on_cmd_completed=on_cmd_completed,
            channel_runtime=channel_runtime,
            graph_gateway=graph_gateway,
            async_runtime=async_runtime,
        )
    except Exception as exc:
        # Last-ditch safety: any uncaught exception from inside the
        # dispatch pipeline (lazy import failure, ChannelCommandUI
        # construction, terminal I/O from ``append_system``, bus
        # publish races, ...) must not take down the caller's polling
        # loop — a crashed serve / dead channel queue task is worse
        # than one failed command.
        _channel_logger.exception(
            "Unexpected slash dispatch failure for %s (msg=%s)",
            msg.channel_type,
            msg.msg_id,
        )
        try:
            _set_channel_response(msg.msg_id, f"Command error: {exc}")
        except Exception:  # pragma: no cover — defensive
            pass
        # Return True so the caller treats the message as handled and
        # does not fall through to the agent streaming path.
        return True


async def _dispatch_channel_slash_impl(
    msg: ChannelMessage,
    *,
    agent: Any,
    thread_id: str,
    checkpointer: Any,
    append_system: Callable[[str, str], None],
    dirs: SessionDirs,
    graph_gateway: GraphGateway,
    start_new_session_cb: Callable[[], Awaitable[None]] | None,
    handle_session_resume_cb: Callable[..., Awaitable[None]] | None,
    await_agent_ready: Callable[[], Awaitable[Any]] | None,
    on_cmd_completed: Callable[..., Awaitable[None]] | None,
    channel_runtime: ChannelRuntime | None,
    async_runtime: AsyncRuntime | None,
) -> bool:
    """Inner body of ``dispatch_channel_slash_command``.

    Split from the public wrapper so the wrapper can guard with a
    top-level try/except without visually obscuring the main flow.
    """
    # Lazy imports: avoid coupling the channel module to ``commands`` at
    # import time (tui_interactive.py does the same).
    from ..commands.base import CommandContext
    from ..commands.channel_ui import ChannelCommandUI
    from ..commands.manager import manager as cmd_manager

    # An unresolved slash is a pinned skill when it names one; anything else
    # is an unknown command, answered here instead of fed to the agent.
    parsed = cmd_manager.resolve(msg.content)
    if parsed is None:
        from ..commands import skill_slash

        if skill_slash.skill_slash_names(msg.content, dirs.workspace):
            return False
        bad_cmd = msg.content.split(None, 1)[0]
        _set_channel_response(
            msg.msg_id,
            f"Unknown command: {bad_cmd}\nType /help to see available commands.",
        )
        return True
    cmd, cmd_args = parsed

    agent_for_ctx = agent
    if cmd.needs_agent(cmd_args) and await_agent_ready is not None:
        try:
            agent_for_ctx = await await_agent_ready()
        except Exception as exc:
            _set_channel_response(msg.msg_id, f"Command error: {exc}")
            return True

    ui = ChannelCommandUI(
        msg,
        append_system_callback=append_system,
        start_new_session_callback=start_new_session_cb,
        handle_session_resume_callback=handle_session_resume_cb,
        graph_gateway=graph_gateway,
    )
    ctx = CommandContext(
        agent=agent_for_ctx,
        thread_id=thread_id,
        ui=ui,
        dirs=dirs,
        checkpointer=checkpointer,
        channel_runtime=channel_runtime,
        graph_gateway=graph_gateway,
        async_runtime=async_runtime,
    )

    try:
        cmd_executed = await cmd_manager.execute(msg.content, ctx)
    except Exception as exc:
        _channel_logger.debug(f"Channel command error: {exc}", exc_info=True)
        _set_channel_response(msg.msg_id, f"Command error: {exc}")
        return True  # must return — do NOT fall through to the agent

    if cmd_executed:
        if ctx.command_error is not None:
            if ui.sent_to_channel:
                _set_channel_response(msg.msg_id, COMMAND_OUTPUT_ALREADY_SENT)
            else:
                details = ctx.command_error or "(no details)"
                _set_channel_response(msg.msg_id, f"Command error: {details}")
            return True

        if on_cmd_completed is not None:
            try:
                # Command output already flushed by ``cmd_manager.execute``
                # via ``ctx.ui.flush()`` — the hook does internal state
                # sync (agent adoption, status snapshot refresh) only,
                # so swallowing its errors keeps the user-visible reply
                # intact even if the sync path is broken.
                await on_cmd_completed(ctx, agent_for_ctx, cmd)
            except Exception as exc:
                _channel_logger.debug(
                    f"Channel command post-exec callback error: {exc}",
                    exc_info=True,
                )
        append_system(
            f"[{msg.channel_type}: Executed command from {msg.sender}]",
            "dim",
        )
        if ui.sent_to_channel:
            # The user already saw the command's own output — a second
            # "Command executed" message is just noise.
            _set_channel_response(msg.msg_id, COMMAND_OUTPUT_ALREADY_SENT)
        else:
            _set_channel_response(msg.msg_id, f"Command executed: {msg.content}")
        return True

    # ``cmd_manager.execute`` returned False (empty / unparseable input).
    # Fall through to the agent streaming path.
    return False


# ---------------------------------------------------------------------------
# HITL / ask_user interaction bridge: bus loop ⇄ main CLI thread
# ---------------------------------------------------------------------------
# The interaction protocol itself (prompt formatting, reply grammar,
# feedback, auto-approve policy) lives in ``channels.interaction``.  Here we
# only bridge it: the whole engine coroutine runs on the bus loop via
# ``run_coroutine_threadsafe`` while the calling (main / TUI) thread blocks
# on the resulting future.  Replies are routed by a single asyncio-based
# ``PendingReplyRegistry`` fed from the inbound interception point — the bus
# consumer checks it BEFORE normal enqueue, so the next reply from that chat
# is intercepted.


# Extra head-room on the outer ``.result()`` wait so the engine's own
# per-flow timeout always fires first and returns a clean cancelled/None
# instead of the bridge tearing the coroutine down mid-flight.
_ENGINE_RESULT_SLACK = 30.0
_ENGINE_CANCEL_SETTLE_TIMEOUT = 1.0
# Send timeout inside the bridge IO adapter (kept per-flow-independent, as
# the standalone consumer has no send timeout).
_BRIDGE_SEND_TIMEOUT = 15.0
_ASK_USER_WAITS_PER_QUESTION = 2
_ASK_USER_SENDS_PER_QUESTION = 3
_HITL_SENDS_PER_APPROVAL = 2

# One reply registry + one approval policy for the whole bridge process,
# both living on the bus loop (replacing the old ``_pending_hitl`` /
# ``_hitl_lock`` / ``_hitl_auto_approve`` module globals).
_reply_registry = PendingReplyRegistry()
_approval_policy = ApprovalPolicy()


class _BridgeIO(InteractionIO):
    """:class:`InteractionIO` for the CLI bridge, running on the bus loop.

    ``send`` publishes outbound (bounded by :data:`_BRIDGE_SEND_TIMEOUT`);
    ``wait_reply`` blocks on the shared :data:`_reply_registry`.  Both run on
    the bus loop because the engine coroutine is scheduled there via
    ``run_coroutine_threadsafe`` — no per-message thread hop.
    """

    def __init__(
        self,
        bus: Any,
        msg: ChannelMessage,
        capabilities: ChannelCapabilities,
        session_key: str,
        *,
        received_files: ReceivedFiles | None = None,
        stop: threading.Event | None = None,
    ) -> None:
        self._bus = bus
        self._msg = msg
        self.capabilities = capabilities
        self.base_metadata = msg.metadata
        self._session_key = session_key
        self._received_files = received_files
        self._stop = stop

    def _stopped(self) -> bool:
        return self._stop is not None and self._stop.is_set()

    async def send(self, content: str, *, metadata: dict | None = None) -> bool:
        from ..channels.bus.events import OutboundMessage

        if self._stopped():
            return False
        try:
            await asyncio.wait_for(
                self._bus.publish_outbound(
                    OutboundMessage(
                        channel=self._msg.channel_type,
                        chat_id=self._msg.chat_id,
                        content=content,
                        metadata=metadata
                        if metadata is not None
                        else self._msg.metadata or {},
                    )
                ),
                timeout=_BRIDGE_SEND_TIMEOUT,
            )
            return True
        except Exception as exc:
            _channel_logger.debug("bridge send failed: %s", exc)
            return False

    async def wait_reply(self, *, timeout: float) -> str | None:
        from ..channels.bus.events import InboundMessage
        from ..stream.display import record_received_media

        # Checked and registered in one bus-loop step, so a stop set before
        # stop_channel_interaction's resolve can never leave a waiter behind.
        if self._stopped():
            return "/stop"
        reply = await _reply_registry.wait_event(self._session_key, timeout)
        # A reply that beat the stop to the waiter answers nothing.
        if self._stopped():
            return "/stop"
        if reply is None:
            return None
        if isinstance(reply.context, InboundMessage):
            record_received_media(self._received_files, reply.context.media)
        return reply.content


def _ask_user_result_timeout(question_count: int) -> float:
    per_question = (
        ASK_USER_TIMEOUT * _ASK_USER_WAITS_PER_QUESTION
        + _BRIDGE_SEND_TIMEOUT * _ASK_USER_SENDS_PER_QUESTION
    )
    return per_question * question_count + _ENGINE_RESULT_SLACK


def _hitl_result_timeout() -> float:
    return (
        HITL_APPROVAL_TIMEOUT
        + _BRIDGE_SEND_TIMEOUT * _HITL_SENDS_PER_APPROVAL
        + _ENGINE_RESULT_SLACK
    )


# ---------------------------------------------------------------------------
# Per-thread channel-origin registry
# ---------------------------------------------------------------------------
# When a channel-originated message starts an agent turn, the turn's
# thread_id is remembered against its (channel_type, chat_id, metadata).
# Later, when an async sub-agent notification fires a synthetic agent turn
# for that same thread_id, the notifier path pushes the synthesized final
# response back to the same chat — otherwise the follow-up would only render
# locally and the channel user would never see it. Forward the final response
# with the media written by the completed runs.


@dataclass(frozen=True)
class _ChannelOrigin:
    """Channel destination remembered for a thread, for notifier push-back."""

    channel_type: str
    chat_id: str
    sender: str
    metadata: dict | None = None
    received_files: ReceivedFiles | None = None


_thread_channel_origins: dict[str, _ChannelOrigin] = {}
# Threads the user typed on at the terminal since their chat's last message.
_terminal_asks: set[str] = set()
_thread_channel_origins_lock = threading.Lock()


def remember_channel_origin(
    thread_id: str | None, msg: ChannelMessage
) -> ReceivedFiles:
    """Record that ``thread_id`` is currently bound to ``msg``'s channel chat.

    Called on entry to each channel-triggered agent turn (Rich CLI / TUI /
    serve). The latest channel turn for a given thread wins — re-registering
    is intentional, since the user can keep talking on the same thread from
    the same channel and we always want the most recent metadata. Share the
    return value with ask_user so later notifications also recognise files
    the user supplied while answering a question.
    """
    from ..stream.display import received_media_state

    received = received_media_state(msg.media)
    if not thread_id:
        return received
    with _thread_channel_origins_lock:
        _thread_channel_origins[thread_id] = _ChannelOrigin(
            received_files=received,
            channel_type=msg.channel_type,
            chat_id=msg.chat_id,
            sender=msg.sender,
            metadata=dict(msg.metadata) if msg.metadata else None,
        )
        _terminal_asks.discard(thread_id)
    return received


def restore_channel_origin(
    thread_id: str,
    *,
    channel_type: str,
    chat_id: str,
    sender: str,
    metadata: dict | None,
    received_files: ReceivedFiles | None = None,
) -> None:
    """Restore a channel origin after a restart or an in-memory rollback.

    Serve uses it for a conversation armed for proactive pushes, whose origin
    it stored in checkpoint metadata. Only an in-memory rollback carries
    received file identities. A later channel turn overwrites the origin.
    """
    with _thread_channel_origins_lock:
        _thread_channel_origins[thread_id] = _ChannelOrigin(
            channel_type=channel_type,
            received_files=received_files,
            chat_id=chat_id,
            sender=sender,
            metadata=dict(metadata) if metadata else None,
        )


def ask_at_terminal(thread_id: str) -> None:
    """Have the terminal ask for approvals and answers in ``thread_id``'s
    follow-up turns, until its chat's next message. The chat still gets their
    final text."""
    with _thread_channel_origins_lock:
        _terminal_asks.add(thread_id)


def get_channel_origin(thread_id: str | None) -> _ChannelOrigin | None:
    """Return the channel origin remembered for ``thread_id``, or ``None``."""
    if not thread_id:
        return None
    with _thread_channel_origins_lock:
        return _thread_channel_origins.get(thread_id)


def channel_origin_message(thread_id: str | None) -> ChannelMessage | None:
    """A message standing for the chat remembered for ``thread_id``, to ask it
    for approvals and answers in a turn no chat message started. ``None``
    without one, once its channel stopped or failed, or while the terminal asks
    (:func:`ask_at_terminal`)."""
    origin = get_channel_origin(thread_id)
    bus = getattr(_manager, "bus", None)
    if origin is None or thread_id in _terminal_asks or bus is None:
        return None
    if not _channels_is_running(origin.channel_type):
        return None
    return ChannelMessage(
        msg_id=str(uuid.uuid4()),
        content="",
        sender=origin.sender,
        channel_type=origin.channel_type,
        metadata=origin.metadata,
        bus_ref=bus,
        chat_id=origin.chat_id,
    )


@contextmanager
def origin_prompt_options(
    thread_id: str | None, *, received_files: ReceivedFiles | None = None
) -> Iterator[dict[str, Any]]:
    """``run_streaming`` options that send a turn's approvals and questions to
    the chat remembered for ``thread_id``, which can also stop the turn.
    Empty without one: the terminal asks."""
    chat = channel_origin_message(thread_id)
    if chat is None:
        yield {}
        return

    def hitl_outcome(action_requests: list, human_budget_exhausted: bool):
        console.print("[dim italic]Waiting for channel user approval...[/]")
        return channel_hitl_prompt(
            action_requests, chat, human_budget_exhausted=human_budget_exhausted
        )

    def ask_user(ask_user_data: dict) -> dict:
        console.print("[dim italic]Waiting for channel user input...[/]")
        return channel_ask_user_prompt(
            ask_user_data, chat, received_files=received_files
        )

    with chat_can_stop_turn(chat):
        yield {
            "approve_all_at_start": channel_session_granted(chat),
            "hitl_outcome_fn": hitl_outcome,
            "ask_user_prompt_fn": ask_user,
        }


def forget_channel_origin(thread_id: str | None) -> None:
    """Drop the registry entry for ``thread_id`` (e.g. on ``/new`` rotation)."""
    if not thread_id:
        return
    with _thread_channel_origins_lock:
        _thread_channel_origins.pop(thread_id, None)
        _terminal_asks.discard(thread_id)


class NotificationReply:
    """Collect a turn's snapshots for the channel that triggered it."""

    def __init__(
        self, thread_id: str | None, notifs: list[AsyncTaskNotification]
    ) -> None:
        self.thread_id = thread_id
        self.origin = get_channel_origin(thread_id)
        self.received_files = self.origin.received_files if self.origin else None
        if self.origin and self.received_files is None:
            self.received_files = {}
        self.on_media = self._collect if self.origin else None
        self._lock = threading.Lock()
        self._media: list[str] | None = []
        # A check during the turn may add a sibling or supersede a notified run.
        self.runs = {
            n.task_id: n.run_id
            for n in notifs
            if n.kind == "agent" and n.status == "success" and n.run_id
        }

    def rich_media_options(
        self, dirs: SessionDirs, gateway: GraphGateway, config: Any
    ) -> dict[str, Any]:
        """Use the normal channel resolver and the stream's shared media_sent."""
        if self.origin is None:
            return {}
        from ..EvoScientist import file_tool_routes
        from ..gateway.runtime import sandbox_dangerous_mode

        return {
            "on_file_write": self.on_media,
            "received_files": self.received_files,
            "work_dir": str(dirs.work_dir),
            "media_dir": dirs.sandbox_media_dir,
            "routes": file_tool_routes(dirs.workspace),
            "dangerous": sandbox_dangerous_mode(gateway, config),
        }

    def _collect(self, path: str) -> None:
        # A cancelled Rich worker can outlive its caller.
        with self._lock:
            if self._media is not None:
                self._media.append(path)
                return
        _release_unsent_media([path])

    def close(self) -> None:
        with self._lock:
            media, self._media = self._media, None
        if media:
            _release_unsent_media(media)

    def publish(self, content: str) -> bool:
        if self.origin is None:
            return False
        with self._lock:
            if self._media is None or not publish_to_channel_origin(
                self.thread_id, content, media=self._media, origin=self.origin
            ):
                return False
            # The scheduled send now owns the snapshots.
            self._media = None
        return True


def _release_unsent_media(media: list[str]) -> None:
    from ..stream.display import MediaSnapshot

    for path in media:
        if isinstance(path, MediaSnapshot):
            path.delete()


def publish_to_channel_origin(
    thread_id: str | None,
    content: str,
    *,
    media: list[str] | None = None,
    origin: _ChannelOrigin | None = None,
) -> bool:
    """Schedule pushing ``content`` to the channel remembered for ``thread_id``.

    Fire-and-forget: returns ``True`` iff a publish coroutine was scheduled
    on the bus loop; returns ``False`` if no origin is registered, the bus
    isn't running, the reply has neither text nor media, or scheduling itself
    fails. The publish runs asynchronously — failures inside the coroutine
    are logged via a done-callback so callers (which are often on event
    loops that must not block) don't pay any latency.
    """
    from ..channels.bus.events import OutboundMessage

    if not content or not content.strip():
        if not media:
            return False
        # The dispatcher skips the text send for an empty string.
        content = ""
    if origin is None:
        origin = get_channel_origin(thread_id)
    if origin is None:
        return False
    loop = _bus_loop
    manager = _manager
    if loop is None or manager is None:
        return False
    bus = getattr(manager, "bus", None)
    if bus is None:
        return False

    async def _publish_and_record() -> None:
        try:
            await bus.publish_outbound(
                OutboundMessage(
                    channel=origin.channel_type,
                    chat_id=origin.chat_id,
                    content=content,
                    media=media or [],
                    metadata=origin.metadata or {},
                )
            )
        except (Exception, asyncio.CancelledError):
            _release_unsent_media(media or [])
            raise
        # The queued message owns any snapshots even if statistics fail.
        # Mirror the normal channel-reply path, which records a "sent"
        # message after a successful publish so per-channel stats stay
        # accurate for forwarded notifications too.
        manager.record_message(origin.channel_type, "sent")

    publish = _publish_and_record()
    try:
        future = asyncio.run_coroutine_threadsafe(publish, loop)
    except Exception as exc:
        publish.close()
        _channel_logger.warning(
            "Async notification publish to %s:%s failed to schedule: %s",
            origin.channel_type,
            origin.chat_id,
            exc,
        )
        return False

    def _on_publish_done(fut) -> None:
        """Log any exception raised by the fire-and-forget publish coroutine."""
        # A cancelled future raises CancelledError from .exception() rather
        # than returning it (e.g. bus loop torn down mid-publish); treat that
        # as a benign shutdown, not a failure to log.
        if fut.cancelled():
            return
        exc = fut.exception()
        if exc is not None:
            _channel_logger.warning(
                "Async notification publish to %s:%s failed: %s",
                origin.channel_type,
                origin.chat_id,
                exc,
            )

    future.add_done_callback(_on_publish_done)
    return True


def _run_engine_on_bus(coro, *, result_timeout: float, on_error):
    """Run *coro* (an engine coroutine) on the bus loop and block for it.

    Schedules the coroutine on ``_bus_loop`` via ``run_coroutine_threadsafe``
    and waits up to *result_timeout* seconds for it (the outer bound is the
    engine's own per-flow timeout plus slack, so the engine's timeout fires
    first). Returns *on_error* (a zero-arg factory) on any failure.
    """
    bus_loop = _bus_loop
    if bus_loop is None:
        coro.close()
        return on_error()
    try:
        fut = asyncio.run_coroutine_threadsafe(coro, bus_loop)
    except Exception as exc:
        coro.close()
        _channel_logger.debug("interaction engine bridge failed: %s", exc)
        return on_error()

    try:
        return fut.result(timeout=result_timeout)
    except concurrent.futures.TimeoutError as exc:
        fut.cancel()
        try:
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), bus_loop).result(
                timeout=_ENGINE_CANCEL_SETTLE_TIMEOUT
            )
        except concurrent.futures.TimeoutError:
            _channel_logger.debug("interaction engine cancellation did not settle")
        except Exception as settle_exc:
            _channel_logger.debug(
                "interaction engine failed while settling cancellation: %s",
                settle_exc,
            )
        _channel_logger.debug("interaction engine bridge timed out: %s", exc)
        return on_error()
    except Exception as exc:
        _channel_logger.debug("interaction engine bridge failed: %s", exc)
        return on_error()


def channel_ask_user_prompt(
    ask_user_data: dict,
    msg: ChannelMessage | None = None,
    *,
    received_files: ReceivedFiles | None = None,
    stop: threading.Event | None = None,
) -> dict:
    """Collect answers to ask_user questions from a channel user.

    Thin bridge: runs :func:`channels.interaction.resolve_ask_user` on the
    bus loop over a :class:`_BridgeIO` and blocks for the result. Files
    attached to its replies extend the turn's received files before resuming;
    once *stop* is set, nothing more is asked and the wait ends as a ``/stop``.

    Returns ``{"answers": [...], "status": "answered"}`` or
    ``{"status": "cancelled"}``.
    """
    questions = ask_user_data.get("questions", [])
    if not questions:
        return {"answers": [], "status": "answered"}
    if msg is None or not msg.bus_ref or _bus_loop is None:
        return {"status": "cancelled"}

    # ask_user never uses buttons; a plain capability set suffices.
    io = _BridgeIO(
        msg.bus_ref,
        msg,
        ChannelCapabilities(),
        _channel_message_session_key(msg),
        received_files=received_files,
        stop=stop,
    )
    return _run_engine_on_bus(
        resolve_ask_user(questions, io, timeout=ASK_USER_TIMEOUT),
        result_timeout=_ask_user_result_timeout(len(questions)),
        on_error=lambda: {"status": "cancelled"},
    )


def channel_session_granted(msg: ChannelMessage) -> bool:
    """Whether this message's chat has an "approve all" grant in force."""
    return _approval_policy.is_session_granted(_channel_message_session_key(msg))


def stop_channel_interaction(msg: ChannelMessage, stop: threading.Event) -> None:
    """End the approval or question asked with *stop*, as a chat ``/stop`` does."""
    stop.set()
    loop = _bus_loop
    if loop is None:
        return
    try:
        loop.call_soon_threadsafe(
            _reply_registry.try_resolve, _channel_message_session_key(msg), "/stop"
        )
    except RuntimeError:
        pass


def channel_hitl_prompt(
    action_requests: list,
    msg: ChannelMessage,
    *,
    human_budget_exhausted: bool = False,
    stop: threading.Event | None = None,
) -> ApprovalOutcome:
    """Resolve a HITL approval prompt with a channel user.

    Thin bridge: runs :func:`channels.interaction.resolve_approval` on the
    bus loop over a :class:`_BridgeIO` and blocks for the result. Safe to
    call from a background thread (CLI channel processing / TUI
    ``to_thread``).

    The channel session grant and config rules resolve first. The human
    budget is applied only after that fast path, so a granted session keeps
    auto-approving once 50 human rounds are used up (issue #469). The
    returned :class:`ApprovalOutcome` reports whether a human was prompted
    and whether the budget skipped the prompt.
    """
    session_key = _channel_message_session_key(msg)
    in_force = _approval_policy.is_session_granted(session_key)
    decisions = _approval_policy.auto_decision(session_key, action_requests)
    if decisions is not None:
        return ApprovalOutcome(
            decisions=decisions,
            session_granted=bool(action_requests) and in_force,
            grant_in_force=in_force,
        )
    if human_budget_exhausted:
        return ApprovalOutcome(budget_exhausted=True)

    if not (_bus_loop and msg.bus_ref):
        _channel_logger.debug("HITL: no bus_loop or bus_ref, rejecting")
        return ApprovalOutcome(prompted=True)

    # Look up the channel instance so the engine can attach buttons when the
    # channel supports `inline_buttons` (Feishu cards, QQ keyboards, …).
    channel_obj = (
        _manager.get_channel(msg.channel_type) if _manager is not None else None
    )
    capabilities = (
        channel_obj.capabilities if channel_obj is not None else ChannelCapabilities()
    )
    io = _BridgeIO(msg.bus_ref, msg, capabilities, session_key, stop=stop)

    async def _hitl_flow() -> ApprovalOutcome:
        outcome = await resolve_approval(
            action_requests,
            io,
            _approval_policy,
            session_key,
            timeout=HITL_APPROVAL_TIMEOUT,
        )
        if outcome.unrecognized_reply is not None:
            # CLI-bridge policy: an unparseable reply declines with the
            # explicit notice. Only the serve-mode consumer refeeds the
            # text as a new turn.
            await io.send(UNRECOGNIZED_FEEDBACK)
            return ApprovalOutcome(prompted=True, rejected=True)
        return outcome

    return _run_engine_on_bus(
        _hitl_flow(),
        result_timeout=_hitl_result_timeout(),
        on_error=lambda: ApprovalOutcome(prompted=True),
    )


# ---------------------------------------------------------------------------
# Module-level channel state (bus mode)
# ---------------------------------------------------------------------------

_manager: Any | None = None  # ChannelManager
_bus_loop: asyncio.AbstractEventLoop | None = None
_bus_thread: threading.Thread | None = None


def _set_channels_media_dir(media_dir: Path) -> None:
    """Point running channels at the media folder of the session's workspace."""
    if _manager is not None:
        _manager.set_media_dir(media_dir)


def get_channel_startup_results() -> list[tuple[str, bool, str]]:
    """Return the current channel startup snapshot without waiting."""
    return _manager.startup_results() if _manager is not None else []


def _channels_is_running(channel_type: str | None = None) -> bool:
    """Check whether channels are running."""
    if _manager is None:
        return False
    if channel_type:
        ch = _manager.get_channel(channel_type)
        return ch is not None and ch._running
    return _manager.is_running and bool(_manager.running_channels())


def _channels_running_list() -> list[str]:
    """Return names of running channels."""
    return _manager.running_channels() if _manager else []


def _channels_stop(
    channel_type: str | None = None,
    *,
    runtime: ChannelRuntime | None = None,
) -> None:
    """Stop channel(s) and clean up module-level state.

    ``runtime`` is the ``ChannelRuntime`` whose binding should be
    cleared once the channels are gone — the caller owns it (commands
    keep a reference via ``ctx.channel_runtime``).
    """
    global _manager, _bus_loop, _bus_thread

    if channel_type is None:
        # Stop everything
        if _bus_loop and _manager and not _bus_loop.is_closed():
            try:
                future = asyncio.run_coroutine_threadsafe(
                    _manager.stop_all(),
                    _bus_loop,
                )
                future.result(timeout=10)
            except Exception as e:
                _channel_logger.debug(f"Error stopping channels: {e}")
        if _bus_thread:
            _bus_thread.join(timeout=5)
        _manager = None
        _bus_loop = None
        _bus_thread = None
        if runtime is not None:
            runtime.clear()
        return

    # Stop a specific channel
    if _manager and _bus_loop:
        try:
            future = asyncio.run_coroutine_threadsafe(
                _manager.remove_channel(channel_type),
                _bus_loop,
            )
            future.result(timeout=5)
        except Exception as e:
            _channel_logger.debug(f"Error removing channel {channel_type}: {e}")

    if _manager and not _manager.running_channels() and runtime is not None:
        runtime.clear()


def _start_channels_bus_mode(
    config,
    agent,
    thread_id: str,
    *,
    media_dir: Path,
    send_thinking: bool | None = None,
) -> list[tuple[str, bool, str]]:
    """Start all channels in bus mode with MessageBus + ChannelManager.

    Creates a single event loop in a daemon thread running the bus,
    ChannelManager, and the inbound consumer.
    """
    global _manager, _bus_loop, _bus_thread

    from ..channels.channel_manager import ChannelManager

    mgr = ChannelManager.from_config(config, media_dir=media_dir)

    effective_send_thinking = (
        getattr(config, "channel_send_thinking", True)
        if send_thinking is None
        else send_thinking
    )
    for channel in mgr._channels.values():
        channel.send_thinking = bool(effective_send_thinking)

    _manager = mgr

    def _bus_thread_entry():
        global _bus_loop
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        _bus_loop = loop

        async def _run():
            consumer = asyncio.create_task(_bus_inbound_consumer(mgr.bus, mgr))
            try:
                await mgr.start_all()
            finally:
                # ``start_all`` returns when all channel tasks terminate. This
                # includes immediate fatal startup failures, so tear down the
                # dispatcher and health server before closing the bus loop.
                await mgr.stop_all()
                consumer.cancel()
                try:
                    await consumer
                except asyncio.CancelledError:
                    pass
                # A turn's thread may still wait for a chat's answer here.
                while waiting := asyncio.all_tasks() - {asyncio.current_task()}:
                    for task in waiting:
                        task.cancel()
                    await asyncio.wait(waiting, timeout=1)

        try:
            loop.run_until_complete(_run())
        except Exception as e:
            _channel_logger.error(
                "Bus thread terminated with error: %s", e, exc_info=True
            )
        finally:
            _channel_logger.debug("Bus thread event loop closed")
            loop.close()

    thread = threading.Thread(target=_bus_thread_entry, daemon=True)
    _bus_thread = thread
    thread.start()

    # Wait briefly for the loop to start
    for _ in range(20):
        if _bus_loop is not None:
            break
        time.sleep(0.1)

    return mgr.startup_results(timeout=2.0)


def _add_channel_to_running_bus(
    channel_type: str,
    config,
    *,
    send_thinking: bool | None = None,
) -> None:
    """Dynamically add a single channel to the already-running bus.

    Raises:
        RuntimeError: If the bus loop or manager is not initialised.
        ValueError: If the channel type is unknown or already registered.
    """
    if not _manager or not _bus_loop:
        raise RuntimeError("Bus not initialised")

    effective_send_thinking = (
        getattr(config, "channel_send_thinking", True)
        if send_thinking is None
        else send_thinking
    )

    async def _do_add():
        channel = await _manager.add_channel(channel_type, config)
        channel.send_thinking = bool(effective_send_thinking)

    future = asyncio.run_coroutine_threadsafe(_do_add(), _bus_loop)
    future.result(timeout=10)


async def _bus_inbound_consumer(bus, manager) -> None:
    """Consume inbound messages from bus and bridge to the main CLI thread.

    Task-based: each inbound message is handled in its own asyncio task
    so the consumer loop stays responsive for HITL approval replies.
    """
    _tasks: set[asyncio.Task] = set()
    try:
        while True:
            try:
                msg = await asyncio.wait_for(bus.consume_inbound(), timeout=1.0)
            except TimeoutError:
                continue
            except asyncio.CancelledError:
                break

            session_key = _channel_session_key(msg.channel, msg.chat_id)

            # /stop should preempt interaction interception so cancel works
            # while waiting for approvals/questions.  If a prompt wait is
            # pending, still deliver /stop into it so the blocking engine
            # unwinds immediately (it treats /stop as a clean cancel).
            if is_stop_command(msg.content):
                if _reply_registry.try_resolve(session_key, msg.content, context=msg):
                    _channel_logger.info(
                        f"[bus] stop request released interaction wait for "
                        f"{msg.channel}:{msg.chat_id}"
                    )
                _task = asyncio.create_task(_handle_bus_message(bus, manager, msg))
                _tasks.add(_task)
                _task.add_done_callback(_tasks.discard)
                continue

            # Reply interception sits ahead of normal enqueue — if a prompt
            # is waiting on this chat, the next message is its reply and
            # must NOT be enqueued as a fresh agent turn.
            if msg.content and _reply_registry.try_resolve(
                session_key, msg.content, context=msg
            ):
                _channel_logger.info(
                    f"[bus] interaction reply from {msg.channel}:{msg.sender_id}: "
                    f"{msg.content[:60]}"
                )
                continue

            # Regular message — handle in a separate task
            _task = asyncio.create_task(_handle_bus_message(bus, manager, msg))
            _tasks.add(_task)
            _task.add_done_callback(_tasks.discard)
    finally:
        for task in list(_tasks):
            task.cancel()
        if _tasks:
            await asyncio.gather(*_tasks, return_exceptions=True)


async def _handle_bus_message(bus, manager, msg) -> None:
    """Handle a single inbound bus message (runs as an independent task)."""
    from ..channels.bus.events import OutboundMessage

    _channel_logger.info(
        f"[bus] Received from {msg.channel}:{msg.sender_id}: {msg.content[:60]}..."
    )
    manager.record_message(msg.channel, "received")

    # Fast-path: /stop intercept. Handle on the bus task itself so we
    # don't deadlock behind the main-thread stream we're trying to
    # interrupt. No typing indicator, no queue entry.
    if is_stop_command(msg.content):
        cancelled_count, active_count = _cancel_channel_session(
            msg.channel, msg.chat_id
        )
        try:
            await bus.publish_outbound(
                OutboundMessage(
                    channel=msg.channel,
                    chat_id=msg.chat_id,
                    content="Stopped.",
                    reply_to=msg.message_id or None,
                    metadata=msg.metadata,
                )
            )
            manager.record_message(msg.channel, "sent")
        except Exception as e:
            _channel_logger.error(f"[bus] /stop ack send error: {e}")
        else:
            if cancelled_count or active_count:
                _channel_logger.info(
                    "[bus] /stop cancelled %d request(s) (%d active) for %s:%s",
                    cancelled_count,
                    active_count,
                    msg.channel,
                    msg.chat_id,
                )
        return

    content = msg.agent_content
    if not content and not msg.media:
        return
    channel = manager.get_channel(msg.channel)
    typing_active = False
    if channel:
        await channel.start_typing(msg.chat_id)
        typing_active = True

    # Enqueue for main CLI thread to process with its own event loop
    cm = ChannelMessage(
        msg_id=str(uuid.uuid4()),
        content=content,
        media=list(msg.media),
        sender=msg.sender_id,
        channel_type=msg.channel,
        metadata=msg.metadata,
        channel_ref=channel,
        bus_ref=bus,
        chat_id=msg.chat_id,
        message_id=msg.message_id,
        is_group=msg.is_group,
    )
    response_waiter = _enqueue_channel_message(cm)

    try:
        # Two-stage wait: first stage with timeout, then extended wait for late reply
        try:
            await asyncio.wait_for(
                asyncio.shield(response_waiter),
                timeout=_RESPONSE_TIMEOUT,
            )
            replied = True
        except TimeoutError:
            replied = False

        if not replied:
            _channel_logger.warning(
                f"[bus] Response timeout ({_RESPONSE_TIMEOUT}s) for {cm.msg_id}; "
                "keeping late-reply delivery active"
            )
            try:
                await bus.publish_outbound(
                    OutboundMessage(
                        channel=msg.channel,
                        chat_id=msg.chat_id,
                        content=_LATE_RESPONSE_NOTICE,
                        reply_to=msg.message_id or None,
                        metadata=msg.metadata,
                    )
                )
                manager.record_message(msg.channel, "sent")
            except Exception as e:
                _channel_logger.error(f"[bus] Late notice send error: {e}")
            if channel and typing_active:
                await channel.stop_typing(msg.chat_id)
                typing_active = False

            # Keep waiting for the actual response
            try:
                await asyncio.wait_for(
                    asyncio.shield(response_waiter),
                    timeout=_LATE_RESPONSE_TIMEOUT,
                )
                replied = True
            except TimeoutError:
                replied = False

            if not replied:
                _channel_logger.warning(
                    f"[bus] Late response timeout ({_LATE_RESPONSE_TIMEOUT}s) "
                    f"for {cm.msg_id}"
                )
                _pop_channel_response(cm.msg_id, cancel_pending=True)
                if _channel_request_state(cm.msg_id) != "active":
                    _complete_channel_request(cm.msg_id)
                return

        response = _pop_channel_response(cm.msg_id) or "No response"
        if response != COMMAND_OUTPUT_ALREADY_SENT:
            await bus.publish_outbound(
                OutboundMessage(
                    channel=msg.channel,
                    chat_id=msg.chat_id,
                    content=response,
                    reply_to=msg.message_id or None,
                    metadata=msg.metadata,
                )
            )
            manager.record_message(msg.channel, "sent")
        else:
            # The command UI published its own response before returning the
            # sentinel, so account for that delivery without sending an ack.
            manager.record_message(msg.channel, "sent")
    except asyncio.CancelledError:
        _pop_channel_response(cm.msg_id, cancel_pending=True)
        if _channel_request_state(cm.msg_id) != "active":
            _complete_channel_request(cm.msg_id)
        raise
    except Exception as e:
        _channel_logger.error(f"[bus] Outbound error: {e}")
    finally:
        if channel and typing_active:
            await channel.stop_typing(msg.chat_id)


def _print_channel_panel(channels: list[tuple[str, bool, str]]) -> None:
    """Print a summary panel for active channels.

    Args:
        channels: List of (name, ok, detail) tuples.
    """
    lines: list[Text] = []
    all_ok = True
    for name, ok, detail in channels:
        line = Text()
        if ok:
            line.append("\u25cf ", style="green")
            line.append(name, style="bold")
        else:
            line.append("\u2717 ", style="yellow")
            line.append(name, style="bold yellow")
            all_ok = False
        if detail:
            line.append(f"  {detail}", style="dim")
        lines.append(line)

    body = Text("\n").join(lines)
    border = "green" if all_ok else "yellow"
    console.print(
        Panel(body, title="[bold]Channels[/bold]", border_style=border, expand=False)
    )
    console.print()


def _auto_start_channel(
    agent: Any,
    thread_id: str,
    config,
    *,
    media_dir: Path,
    send_thinking: bool | None = None,
    runtime: ChannelRuntime | None = None,
) -> list[tuple[str, bool, str]]:
    """Start channels automatically from config (bus mode).

    Args:
        agent: Compiled agent graph.
        thread_id: Current thread ID.
        config: EvoScientistConfig with channel settings.
        runtime: Caller-owned ``ChannelRuntime`` to bind so commands
            running over the channels can swap the agent later.  ``None``
            is accepted for callers that don't yet pass one.
    """
    if not config.channel_enabled:
        return []

    results = _start_channels_bus_mode(
        config,
        agent,
        thread_id,
        media_dir=media_dir,
        send_thinking=send_thinking,
    )
    # A channel that is still starting may connect later and needs the runtime
    # binding. Immediate failures must not leave a stale binding behind.
    from ..channels.channel_manager import CHANNEL_STARTUP_PENDING_DETAIL

    has_active_channel = any(
        ok or detail == CHANNEL_STARTUP_PENDING_DETAIL for _, ok, detail in results
    )
    if runtime is not None and has_active_channel:
        runtime.bind(agent, thread_id)
    _print_channel_panel(results)
    return results
