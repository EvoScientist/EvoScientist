"""Unified inbound message consumer.

Provides :class:`InboundConsumer` — a single class that consumes
inbound messages from the :class:`MessageBus`, runs them through
the agent, and publishes outbound responses.  This replaces the
inline consumer loops that were duplicated in ``cli.py`` and
``standalone.py``.
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Callable, Collection
from contextlib import (
    AbstractAsyncContextManager,
    aclosing,
    asynccontextmanager,
    nullcontext,
)
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from ..gateway import (
    GraphGateway,
    GraphRunInput,
    GraphTarget,
    PauseNotClosedError,
    RunRequest,
    ThreadBusyError,
)
from ..paths import SessionDirs, Workspace
from .base import Channel
from .bus import MessageBus
from .bus.events import InboundMessage, OutboundMessage
from .capabilities import ChannelCapabilities
from .interaction import (
    ASK_USER_TIMEOUT,
    HITL_APPROVAL_TIMEOUT,
    REJECTED_FEEDBACK,
    ApprovalPolicy,
    InteractionIO,
    PendingReplyRegistry,
    agent_message_text,
    is_stop_command,
    resolve_approval,
    resolve_ask_user,
)

if TYPE_CHECKING:
    from ..backends import ParkedCloseReason
    from ..stream.display import ReceivedFiles

logger = logging.getLogger(__name__)

# A message that finds the conversation's thread busy with an earlier run is
# sent again once the run ends, for at most this long.
BUSY_THREAD_RETRY_SECONDS = 600.0
RESUME_WAIT_NOTICE = (
    "The other tasks of this step are still running; your answer is applied "
    "when they finish. Send /stop to cancel them."
)
BUSY_THREAD_WAIT_NOTICE = (
    "An earlier task is still running in this conversation. "
    "Your message will be sent when it finishes."
)
READY_QUEUE_FULL_NOTICE = "Too many chats are waiting. Please try again later."
BUSY_THREAD_GAVE_UP_NOTICE = (
    "The earlier task is still running. Please send your message again later."
)
REFEED_NOT_SENT_NOTICE = "Your last message was not sent; please send it again."
PAUSE_NOT_CLOSED_NOTICE = (
    "The open approval or question in this conversation could not be closed, "
    "so your message was not sent. Send it again to start a new conversation."
)

T = TypeVar("T")

_MAX_SESSIONS = 10_000


@dataclass
class ConsumerMetrics:
    """Cumulative processing counters for the consumer."""

    total_processed: int = 0
    total_successes: int = 0
    total_failures: int = 0
    total_timeouts: int = 0


class _ResumeStopped(Exception):
    """The chat stopped an answer before its first event."""


async def _timeout_aiter(
    agen: AsyncIterator[T],
    idle_timeout: float,
    *,
    first_wait: AbstractAsyncContextManager | None = None,
) -> AsyncIterator[T]:
    """Wrap an async iterator with a per-yield idle timeout.

    If ``__anext__()`` does not produce a value within *idle_timeout*
    seconds, :class:`asyncio.TimeoutError` is raised.  Continuous
    yielding resets the timer each time, so only a truly stalled
    generator will trigger the timeout. A queued answer can supply its own
    interruptible wait for the first event.

    The timeout uses :func:`asyncio.timeout` rather than
    :func:`asyncio.wait_for`: before Python 3.12 ``wait_for`` runs the
    awaitable in a child task, so the wrapped generator would advance in a
    different task and context than the one that later closes it.
    """
    ait = agen.__aiter__()
    try:
        while True:
            try:
                async with first_wait or asyncio.timeout(idle_timeout):
                    item = await ait.__anext__()
            except StopAsyncIteration:
                return
            first_wait = None
            yield item
    finally:
        if hasattr(ait, "aclose"):
            await ait.aclose()


def _format_todo_list(todos: list[dict]) -> str:
    """Format todo items as a numbered list."""
    lines = ["\U0001f4cb Todo List\n"]  # 📋
    for i, item in enumerate(todos, 1):
        content = item.get("content", "")
        lines.append(f"{i}. {content}")
    lines.append(f"\n\U0001f680 {len(todos)} tasks")  # 🚀
    return "\n".join(lines)


def trim_text(text: str, chars: int) -> str:
    """Drop ``chars`` characters from the end of ``text`` (a failed model attempt's output)."""
    return text[: max(0, len(text) - chars)] if chars > 0 else text


def apply_model_discard(
    event: dict,
    final_content: str,
    subagent_text_buffers: dict[str, tuple[str, list[str]]],
    thinking_buffer: list[str],
) -> str:
    """Drop a failed model attempt's output from the reply buffers; the trimmed main text."""
    discarded = event.get("discarded") or {}
    chars = int(discarded.get("text_chars") or 0)
    instance_id = event.get("instance_id") or ""
    if instance_id:
        if instance_id in subagent_text_buffers:
            trim_buffer(subagent_text_buffers[instance_id][1], chars)
        return final_content
    trim_buffer(thinking_buffer, int(discarded.get("thinking_chars") or 0))
    return trim_text(final_content, chars)


def trim_buffer(chunks: list[str], chars: int) -> None:
    """Drop ``chars`` characters from the end of a chunk list in place."""
    remaining = chars
    while remaining > 0 and chunks:
        last = chunks[-1]
        if len(last) <= remaining:
            remaining -= len(chunks.pop())
        else:
            chunks[-1] = last[: len(last) - remaining]
            remaining = 0


def _join_subagent_text(buffers: dict[str, tuple[str, list[str]]]) -> str:
    """Join sub-agent text buffers into a single fallback string.

    *buffers* maps ``instance_id`` → ``(display_name, chunks)``.

    When only one instance produced text, return its content directly.
    When multiple instances share the same display name, number them
    (e.g. ``[research-agent #1]``, ``[research-agent #2]``).
    """
    if not buffers:
        return ""
    if len(buffers) == 1:
        _display_name, chunks = next(iter(buffers.values()))
        return "".join(chunks)

    # Group by display_name to detect same-name instances
    name_groups: dict[str, list[list[str]]] = {}
    for _instance_id, (display_name, chunks) in buffers.items():
        name_groups.setdefault(display_name, []).append(chunks)

    sections: list[str] = []
    for display_name, chunk_lists in name_groups.items():
        if len(chunk_lists) == 1:
            sections.append(f"[{display_name}]: {''.join(chunk_lists[0])}")
        else:
            for i, chs in enumerate(chunk_lists, 1):
                sections.append(f"[{display_name} #{i}]: {''.join(chs)}")
    return "\n\n".join(sections)


class _ConsumerIO(InteractionIO):
    """:class:`InteractionIO` over the consumer's bus + reply registry.

    Publishes prompts through ``bus.publish_outbound`` and blocks for
    replies on the consumer's shared :class:`PendingReplyRegistry` — both
    on the consumer's own event loop, so the engine runs natively async
    here with no thread hand-off.
    """

    def __init__(
        self,
        consumer: InboundConsumer,
        msg: InboundMessage,
        session_key: str,
        *,
        received_files: ReceivedFiles | None = None,
    ) -> None:
        self._consumer = consumer
        self._msg = msg
        self._session_key = session_key
        self._last_reply_message: InboundMessage | None = None
        self.last_reply: str | None = None
        self._received_files = received_files
        channel = consumer._get_channel(msg.channel)
        self.capabilities = (
            channel.capabilities if channel is not None else ChannelCapabilities()
        )
        self.base_metadata = msg.metadata

    async def send(self, content: str, *, metadata: dict | None = None) -> bool:
        # A full outbound queue can block feedback after wait_reply returns.
        async with (
            self._consumer._interruptible_resume(self._session_key)
            if self.last_reply is not None
            else nullcontext()
        ):
            await self._consumer.bus.publish_outbound(
                OutboundMessage(
                    channel=self._msg.channel,
                    chat_id=self._msg.chat_id,
                    content=content,
                    metadata=metadata if metadata is not None else self._msg.metadata,
                )
            )
        return True

    async def wait_reply(self, *, timeout: float) -> str | None:
        consumer, key = self._consumer, self._session_key
        try:
            reply = await consumer._reply_registry.wait_event(key, timeout)
            if key in consumer._stopped_replies:
                raise _ResumeStopped
        finally:
            consumer._resume_stops.pop(key, None)
            consumer._stopped_replies.discard(key)
        self.last_reply = None if reply is None else reply.content
        if reply is None:
            self._last_reply_message = None
            return None
        self._last_reply_message = (
            reply.context if isinstance(reply.context, InboundMessage) else None
        )
        if self._last_reply_message is not None:
            from ..stream.display import record_received_media

            record_received_media(self._received_files, self._last_reply_message.media)
        return reply.content

    def take_reply_context(self) -> InboundMessage | None:
        """Consume the last inbound reply context captured by ``wait_reply``."""
        msg = self._last_reply_message
        self._last_reply_message = None
        return msg


class InboundConsumer:
    """Consume inbound messages from the bus, process via agent, publish outbound.

    Parameters
    ----------
    bus:
        The MessageBus to consume from / publish to.
    manager:
        The ChannelManager (used to look up channel instances).
    agent:
        The local agent object used by local graph gateway targets.
    thread_id:
        Thread ID prefix for local agent conversations, suffixed by channel
        and chat ID. When empty, the gateway creates each chat's thread ID.
    workspace:
        The channel's project: every turn's target names it.
    graph_gateway:
        Gateway used for thread creation and graph streaming.
    send_thinking:
        Whether to forward thinking messages to the channel.
    on_message_received:
        Optional callback ``(msg: InboundMessage) -> None`` invoked when
        a message is consumed (e.g. for CLI Rich display).
    on_streaming_event:
        Optional callback ``(event: dict) -> None`` invoked for each
        streaming event from the agent.
    on_message_sent:
        Optional callback ``(msg: OutboundMessage) -> None`` invoked when
        the outbound message is published.
    inference_timeout:
        Per-yield idle timeout in seconds for the agent stream. A queued
        answer's first event gets one interval after the thread goes idle.
    max_concurrent:
        Maximum number of parallel inferences.
    max_pending:
        Limit on waiting chats and on each chat's backlog. Replies to
        pending prompts and stops for queued answers bypass these limits.
        Without a waiter, a stop follows the normal message limit.
    drain_timeout:
        Seconds to wait for in-flight workers to finish during ``stop()``.
    """

    def __init__(
        self,
        bus: MessageBus,
        manager: Any,
        agent: Any,
        thread_id: str,
        *,
        workspace: Workspace,
        graph_gateway: GraphGateway,
        send_thinking: bool = False,
        on_message_received: Callable[[InboundMessage], None] | None = None,
        on_streaming_event: Callable[[dict], None] | None = None,
        on_message_sent: Callable[[OutboundMessage], None] | None = None,
        inference_timeout: float = 300.0,
        max_concurrent: int = 5,
        max_pending: int = 50,
        drain_timeout: float = 30.0,
        dangerous: bool = False,
    ):
        self.bus = bus
        self.manager = manager
        self.agent = agent
        self._folders = SessionDirs(workspace).metadata()
        # Where the agent's file tools resolve paths, so media files the
        # agent names are found the way its sandbox found them.
        self._dirs = SessionDirs(workspace)
        self._dangerous = dangerous
        self.thread_id = thread_id
        self.graph_gateway = graph_gateway
        self.send_thinking = send_thinking
        self._on_message_received = on_message_received
        self._on_streaming_event = on_streaming_event
        self._on_message_sent = on_message_sent
        self._sessions: OrderedDict[str, str] = (
            OrderedDict()
        )  # session_key -> thread_id (LRU)

        # One task per admitted chat, with follow-ups kept in arrival order.
        self._held: dict[str, deque[InboundMessage]] = {}
        self._resume_stops: dict[str, Callable[[], None]] = {}
        self._stopped_replies: set[str] = set()

        # Inference timeout
        self._inference_timeout = inference_timeout

        # A chat keeps its place while a queued answer waits on the server,
        # but only active turns count against the inference limit.
        self._slots = asyncio.Semaphore(max_concurrent)
        self._active: set[str] = set()
        self._max_pending = max_pending
        self._chat_limit = max_concurrent + max_pending if max_pending > 0 else 0
        self._workers: set[asyncio.Task[None]] = set()
        self._notice_tasks: set[asyncio.Task[None]] = set()
        self._stopping = False
        self._drain_timeout = drain_timeout

        # Metrics
        self._metrics = ConsumerMetrics()

        # Interaction engine state: one reply registry (routes the next
        # message from a chat into a waiting prompt) and one approval
        # policy (config rule + session "Approve all" grants), shared by
        # the ask_user and HITL flows via ``channels.interaction``.
        self._reply_registry = PendingReplyRegistry()
        self._approval_policy = ApprovalPolicy()

    async def _get_thread_id(self, session_key: str) -> str:
        """Get or create a thread ID for the given channel and chat.

        Uses LRU ordering: recently accessed chats are moved to the
        end, so eviction always removes the least-recently-active chat.
        """
        if session_key in self._sessions:
            self._sessions.move_to_end(session_key)
            return self._sessions[session_key]

        if len(self._sessions) >= _MAX_SESSIONS:
            # Evict the least-recently-used entry
            self._sessions.popitem(last=False)
        if self.thread_id:
            self._sessions[session_key] = f"{self.thread_id}:{session_key}"
        else:
            self._sessions[session_key] = await self.graph_gateway.create_thread(
                self._target
            )
        return self._sessions[session_key]

    @property
    def _target(self) -> GraphTarget:
        """The target of every turn: the agent, in the channel's project."""
        return GraphTarget(local_graph=self.agent, **self._folders)

    def _get_channel(self, channel_name: str) -> Channel | None:
        """Look up the channel by name from the manager."""
        return self.manager.get_channel(channel_name)

    # ── lifecycle ──

    async def run(self) -> None:
        """Dispatch inbound messages until stopped or cancelled."""
        self._stopping = False
        try:
            while not self._stopping:
                try:
                    async with asyncio.timeout(1.0):
                        msg = await self.bus.consume_inbound()
                except TimeoutError:
                    continue
                except asyncio.CancelledError:
                    break
                if self._stopping:
                    break
                await self._handle_message(msg)
        finally:
            if not self._stopping:
                await self.stop()

    async def stop(self) -> None:
        """Gracefully drain in-flight work and shut down workers."""
        self._stopping = True
        logger.info("Consumer stopping: draining in-flight messages...")
        pending_count = self.pending_count

        for task in self._notice_tasks:
            task.cancel()
        await asyncio.gather(*self._notice_tasks, return_exceptions=True)

        if self._workers:
            done, pending = await asyncio.wait(
                self._workers, timeout=self._drain_timeout
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            logger.info(
                f"Consumer drain: {len(done)} finished, "
                f"{len(pending)} force-cancelled, {pending_count} were pending"
            )
        self._workers.clear()
        self._held.clear()

    async def _acquire_slot(self, key: str) -> None:
        if key in self._held and key not in self._active:
            await self._slots.acquire()
            self._active.add(key)

    def _release_slot(self, key: str) -> None:
        if key in self._active:
            self._active.remove(key)
            self._slots.release()

    async def _worker(self, msg: InboundMessage) -> None:
        """Process a single chat in order, sharing inference slots fairly."""
        key = msg.session_key
        held = self._held[key]
        try:
            while True:
                await self._acquire_slot(key)
                try:
                    await self._run_turn(msg)
                except Exception:
                    logger.exception("Channel turn failed")
                finally:
                    self._release_slot(key)
                if not held:
                    return
                # Let newly scheduled chats join the semaphore waiters first.
                await asyncio.sleep(0)
                msg = held.popleft()
        finally:
            del self._held[key]

    def _received(self, msg: InboundMessage) -> None:
        if self._on_message_received:
            try:
                self._on_message_received(msg)
            except Exception:
                pass

        self._metrics.total_processed += 1

    def _try_control(self, msg: InboundMessage) -> bool:
        """Route a prompt reply or stop without scheduling a turn."""
        key = msg.session_key
        control = msg.control_text
        replied = control and self._reply_registry.try_resolve(
            key, control, context=msg
        )
        if replied:
            # Arm the stop before the worker wakes: one can follow the reply
            # in the same step. Earlier stops stay in the ordinary queue.
            self._resume_stops[key] = lambda: self._stopped_replies.add(key)
        else:
            stop = self._resume_stops.get(key)
            if not stop or not is_stop_command(control):
                return False
            stop()
        self._received(msg)
        return True

    async def _handle_message(self, msg: InboundMessage) -> None:
        if self._try_control(msg):
            return
        self._received(msg)
        session_key = msg.session_key
        limit = self._max_pending
        held = self._held.get(session_key)
        if held is not None:
            if limit > 0 and len(held) >= limit:
                self._send_notice(msg, BUSY_THREAD_GAVE_UP_NOTICE)
                return
            held.append(msg)
            if session_key in self._resume_stops:
                self._send_notice(msg, BUSY_THREAD_WAIT_NOTICE)
            return

        if self._chat_limit and len(self._held) >= self._chat_limit:
            self._send_notice(msg, READY_QUEUE_FULL_NOTICE)
            return
        self._held[session_key] = deque()
        task = asyncio.create_task(self._worker(msg))
        self._workers.add(task)
        task.add_done_callback(self._workers.discard)

    def _send_notice(self, msg: InboundMessage, text: str) -> None:
        """Keep dispatching replies and stops even when outbound is full."""

        async def send() -> None:
            try:
                await self._reply(msg, text)
            except Exception:
                logger.exception("Failed to send channel notice")

        task = asyncio.create_task(send())
        self._notice_tasks.add(task)
        task.add_done_callback(self._notice_tasks.discard)

    async def _run_turn(self, msg: InboundMessage) -> None:
        # An earlier turn may have claimed all of a bare mention's history.
        if not msg.content and not msg.media and not msg.agent_content:
            return
        # Resolve the thread only now: the previous turn may have dropped it.
        # An unrecognized approval reply becomes a new turn in this same chat.
        turn: InboundMessage | None = msg
        while turn is not None:
            thread_id = await self._get_thread_id(turn.session_key)
            turn = await self._stream_with_hitl(
                turn, self._get_channel(turn.channel), thread_id, turn.session_key
            )

    @asynccontextmanager
    async def _interruptible_resume(
        self, session_key: str, *, busy_thread: str | None = None
    ) -> AsyncIterator[None]:
        """Accept stops until the queued answer can resume processing."""
        stopped = False
        loop = asyncio.get_running_loop()

        def stop() -> None:
            nonlocal stopped
            stopped = True
            if not timer.expired():
                timer.reschedule(loop.time())

        async def check_idle(thread_id: str) -> None:
            idle = False
            while True:
                await asyncio.sleep(self._inference_timeout)
                try:
                    async with asyncio.timeout(self._inference_timeout):
                        now_idle = await self.graph_gateway.wait_until_idle(
                            self._target, thread_id, timeout=0
                        )
                except Exception:
                    logger.warning(
                        "Cannot confirm thread %s is busy", thread_id, exc_info=True
                    )
                    now_idle = True
                # One missed status read can look idle. Check again after
                # a full interval, also giving a finished run time to replay.
                if idle and now_idle:
                    timer.reschedule(loop.time())
                    return
                idle = now_idle

        # Keep the stream in the worker's task and context, including aclose.
        try:
            async with asyncio.timeout(None) as timer:
                self._resume_stops[session_key] = stop
                watcher = (
                    asyncio.create_task(check_idle(busy_thread))
                    if busy_thread is not None
                    else None
                )
                try:
                    yield
                finally:
                    if watcher is not None:
                        watcher.cancel()
                        await asyncio.gather(watcher, return_exceptions=True)
                if busy_thread is not None and not stopped:
                    # The first event arrived. Waiting for a local slot is
                    # still interruptible but no longer a server idle timeout.
                    await self._acquire_slot(session_key)
        except (TimeoutError, StopAsyncIteration):
            if not stopped:
                raise
        finally:
            del self._resume_stops[session_key]
        if stopped:
            raise _ResumeStopped

    async def _reply(self, msg: InboundMessage, text: str) -> None:
        """Send *text* to the chat *msg* came from."""
        await self.bus.publish_outbound(
            OutboundMessage(
                channel=msg.channel,
                chat_id=msg.chat_id,
                content=text,
                metadata=msg.metadata,
            )
        )

    async def _send_media(self, msg: InboundMessage, path: str) -> None:
        """Queue the media file at *path* for the chat *msg* came from."""
        await self.bus.publish_outbound(
            OutboundMessage(
                channel=msg.channel,
                chat_id=msg.chat_id,
                content="",
                media=[path],
                metadata=msg.metadata,
            )
        )

    async def _close_parked(
        self,
        msg: InboundMessage,
        thread_id: str,
        reason: ParkedCloseReason,
        *,
        stopped: bool = False,
        pauses: Collection[Any] = (),
    ) -> None:
        """Close the pause this turn ends at; the turn ends the same if that fails.

        A decline or an unanswered pause is closed by the server once the
        other tasks of the step finish (``queue_pause_close``): the turn ends
        at once, and the thread's next message waits while the thread is
        busy. That close covers only *pauses* (the turn's interrupt ids).
        A stop does not wait: it cancels the other tasks.
        """
        from ..backends import (
            QUEUED_CLOSE_NOTICE,
            QUEUED_CLOSE_REASONS,
            STOP_UNCONFIRMED,
            close_parked_checkpoint,
            close_stopped_pause,
            is_interrupt_id,
            queue_pause_close,
        )

        if reason in QUEUED_CLOSE_REASONS and not stopped:

            async def _notify() -> None:
                await self._reply(msg, QUEUED_CLOSE_NOTICE)

            # A pseudo id (no LangGraph id) leaves nothing to match: no guard.
            ids = list(pauses)
            await queue_pause_close(
                self.graph_gateway,
                self._target,
                thread_id,
                reason=reason,
                interrupt_ids=ids if ids and all(map(is_interrupt_id, ids)) else None,
                on_busy=_notify,
            )
            return
        confirmed = True
        try:
            if stopped:
                confirmed = await close_stopped_pause(
                    self.graph_gateway, self._target, thread_id, reason=reason
                )
            else:
                await close_parked_checkpoint(
                    self.graph_gateway, self._target, thread_id, reason=reason
                )
        except Exception:
            # The close has logged why.
            logger.debug(
                "Parked HITL checkpoint close failed on thread %s",
                thread_id,
                exc_info=True,
            )
            confirmed = False
        if stopped and not confirmed:
            await self._reply(msg, STOP_UNCONFIRMED)

    async def _stream_with_hitl(
        self,
        msg: InboundMessage,
        channel: Channel | None,
        thread_id: str,
        session_key: str,
        *,
        retry_if_busy: bool = True,
    ) -> InboundMessage | None:
        """Stream agent events with HITL interrupt handling.

        Returns ``None`` normally.  When a pending approval is answered
        with unrecognized text, returns the intercepted inbound reply so the
        caller can refeed it as a new agent turn after this one unwinds.
        """
        stream_input: GraphRunInput = agent_message_text(
            msg.agent_content, msg.sender_id, is_group=msg.is_group
        )
        # A reply to start a new turn once this one ends; lost if it fails.
        refeed_msg: InboundMessage | None = None

        try:
            if channel:
                await channel.start_typing(msg.chat_id)

            _last_sent_thinking: str | None = None

            _hitl_round = 0
            _human_rounds = 0
            final_content = ""
            # Why the turn ends once the resumed run stops: set by a decline
            # (a refusal, a timeout, an unrecognized reply) or a spent budget.
            # Answers given before it are still resumed; a /stop resumes none.
            ending: ParkedCloseReason | None = None
            # A /stop ended the turn: its close cancels the run's other tasks.
            stopped = False
            # Total cap is checked after each stream, before the next
            # decision. The human budget is checked only when a prompt
            # would be shown (issue #469).
            from ..backends import approve_all_configurable_extra
            from .hitl_budget import HITL_BUDGET_STOP_NOTICE, hitl_budget_stop

            # Which calls carry this chat's grant: see ``_hitl_when``.
            approve_all_carry = self._approval_policy.is_session_granted(session_key)

            queued = False

            from ..EvoScientist import file_tool_routes
            from ..stream.display import (
                forward_media_result,
                received_media_state,
            )
            from ..stream.state import StreamState

            # Media files the agent writes or reads are sent as their results
            # arrive, so every way the turn ends keeps them. One state spans
            # the rounds: a resumed call's result answers a call the round
            # before the pause streamed.
            stream_state = StreamState()
            media: list[str] = []
            media_sent: set[str] = set()
            media_routes = file_tool_routes(self._dirs.workspace)
            received_files = received_media_state(msg.media)

            while True:
                _hitl_round += 1
                final_content = ""
                thinking_buffer: list[str] = []
                todo_sent = False
                subagent_text_buffers: dict[str, tuple[str, list[str]]] = {}
                thinking_sent = False
                # The run's pauses, in arrival order. They are asked once the
                # stream ends: a resume re-runs every task still running, so
                # one sent earlier runs an approved sibling command twice
                # (#629), and a decline would cut it.
                pauses: dict[Any, dict] = {}

                async def _flush_thinking_buffer(
                    buffer: list[str] = thinking_buffer,
                ) -> bool:
                    """Send the current thinking buffer, dedup by content."""
                    nonlocal thinking_sent, _last_sent_thinking
                    if not channel or thinking_sent or not buffer:
                        return False

                    full_thinking = "".join(buffer).rstrip()
                    buffer.clear()
                    if not full_thinking or full_thinking == _last_sent_thinking:
                        return False

                    await channel.send_thinking_message(
                        msg.sender_id,
                        full_thinking,
                        msg.metadata,
                    )
                    thinking_sent = True
                    _last_sent_thinking = full_thinking
                    return True

                async with aclosing(
                    _timeout_aiter(
                        self.graph_gateway.stream_events(
                            RunRequest(
                                message=stream_input,
                                thread_id=thread_id,
                                media=msg.media or None
                                if isinstance(stream_input, str)
                                else None,
                                target=self._target,
                                configurable_extra=approve_all_configurable_extra(
                                    approve_all_carry
                                ),
                            )
                        ),
                        self._inference_timeout,
                        first_wait=self._interruptible_resume(
                            session_key, busy_thread=thread_id
                        )
                        if queued
                        else None,
                    )
                ) as events:
                    async for event in events:
                        event_type = event.get("type")
                        stream_state.handle_event(event)
                        forward_media_result(
                            stream_state,
                            event,
                            media_sent,
                            media.append,
                            self._dirs.work_dir,
                            media_dir=self._dirs.sandbox_media_dir,
                            dangerous=self._dangerous,
                            routes=media_routes,
                            received_files=received_files,
                        )
                        for path in media:
                            await self._send_media(msg, path)
                        media.clear()

                        if self._on_streaming_event:
                            try:
                                self._on_streaming_event(event)
                            except Exception:
                                pass

                        if event_type == "thinking":
                            thinking_text = event.get("content", "")
                            if thinking_text:
                                thinking_buffer.append(thinking_text)

                        elif event_type == "tool_result":
                            # The list stream_state took at the first
                            # successful write_todos result of this round.
                            if (
                                channel
                                and not todo_sent
                                and event.get("name") == "write_todos"
                                and event.get("success", True)
                                and stream_state.todo_items
                            ):
                                await _flush_thinking_buffer()
                                await channel.send_todo_message(
                                    msg.sender_id,
                                    _format_todo_list(stream_state.todo_items),
                                    msg.metadata,
                                )
                                todo_sent = True

                        elif event_type == "text":
                            final_content += event.get("content", "")

                        elif event_type == "subagent_text":
                            sa_name = event.get("subagent", "unknown")
                            instance_id = event.get("instance_id")
                            if not instance_id:
                                continue
                            if instance_id not in subagent_text_buffers:
                                subagent_text_buffers[instance_id] = (sa_name, [])
                            subagent_text_buffers[instance_id][1].append(
                                event.get("content", "")
                            )

                        elif event_type in ("model_retry", "model_output_discarded"):
                            final_content = apply_model_discard(
                                event,
                                final_content,
                                subagent_text_buffers,
                                thinking_buffer,
                            )

                        elif event_type == "done":
                            final_content = event.get("content", "") or final_content

                        elif event_type in ("interrupt", "ask_user"):
                            pauses.setdefault(event.get("interrupt_id"), event)

                # Flush thinking
                await _flush_thinking_buffer()

                if ending is not None:
                    # The answers given before the turn's end have run; the
                    # pauses left are closed without another model step.
                    if ending == "round_limit":
                        final_content = final_content or _join_subagent_text(
                            subagent_text_buffers
                        )
                        break
                    await self._close_parked(
                        msg,
                        thread_id,
                        ending,
                        stopped=stopped,
                        pauses=pauses,
                    )
                    # What the resumed work said (an approved sibling's result).
                    said = stream_state.with_media_notice(
                        final_content or _join_subagent_text(subagent_text_buffers)
                    )
                    if said.strip():
                        await self._reply(msg, said)
                    return refeed_msg

                # No pause — normal completion
                if not pauses:
                    outbound = OutboundMessage(
                        channel=msg.channel,
                        chat_id=msg.chat_id,
                        content=stream_state.with_media_notice(
                            final_content or _join_subagent_text(subagent_text_buffers)
                        )
                        or "No response",
                        reply_to=msg.message_id or None,
                        metadata=msg.metadata,
                    )
                    await self.bus.publish_outbound(outbound)
                    self._metrics.total_successes += 1
                    if self._on_message_sent:
                        try:
                            self._on_message_sent(outbound)
                        except Exception:
                            pass
                    return  # done

                # Total cap, including auto-resolved pendings. The human
                # budget is not applied here.
                if hitl_budget_stop(
                    human_rounds=_human_rounds,
                    total_rounds=_hitl_round,
                    needs_human=False,
                ):
                    break

                from ..backends import (
                    answer_keeps_grant,
                    build_combined_resume,
                    is_interrupt_id,
                    resume_declines,
                )

                # Ask the pauses one at a time (the chat has one reply
                # waiter), then answer them all with one resume.
                answers: dict[Any, Any] = {}
                carry = True
                person_answered = False
                for interrupt_id, pause in pauses.items():
                    if answers and not (
                        is_interrupt_id(interrupt_id)
                        and all(map(is_interrupt_id, answers))
                    ):
                        # Cannot join the other answers in one resume: it
                        # stays parked; the next stream shows it again,
                        # unless the turn ends and closes it.
                        continue

                    # ask_user: send questions to channel user, collect answers
                    if pause.get("type") == "ask_user":
                        if hitl_budget_stop(
                            human_rounds=_human_rounds,
                            total_rounds=_hitl_round,
                            needs_human=True,
                        ):
                            ending = "round_limit"
                            break
                        _human_rounds += 1  # ask_user always prompts a human
                        answer = await self._resolve_ask_user(
                            msg,
                            pause,
                            session_key,
                            received_files=received_files,
                        )
                        if answer is None:
                            # A stop runs nothing more, held approvals included,
                            # and withdraws the question.
                            answers.clear()
                            ending = "stopped"
                            stopped = True
                            break
                        answers[interrupt_id] = answer
                        person_answered = (
                            person_answered or answer.get("status") == "answered"
                        )
                        carry = carry and self._approval_policy.is_session_granted(
                            session_key
                        )
                        continue

                    # HITL: resolve the interrupt through the shared engine.
                    # ``resolve_approval`` handles session/config auto-approve,
                    # the approval prompt (with capability-driven buttons), the
                    # reply wait, parsing (incl. /stop), and feedback strings.
                    io = _ConsumerIO(self, msg, session_key)
                    outcome = await resolve_approval(
                        pause.get("action_requests", []),
                        io,
                        self._approval_policy,
                        session_key,
                        timeout=HITL_APPROVAL_TIMEOUT,
                        human_budget_exhausted=hitl_budget_stop(
                            human_rounds=_human_rounds,
                            total_rounds=_hitl_round,
                            needs_human=True,
                        ),
                    )
                    if outcome.budget_exhausted:
                        ending = "round_limit"
                        break
                    if outcome.prompted:
                        _human_rounds += 1
                    if outcome.unrecognized_reply is not None:
                        # Serve-mode policy: an unrecognized reply rejects the
                        # pending action, confirms with reject feedback, and is
                        # then processed as a new agent turn once the parked
                        # pauses are closed, so the new turn does not land on
                        # them. Refeed it before the next held message.
                        await io.send(REJECTED_FEEDBACK)
                        # In this flow, the final wait_reply call is exactly the
                        # unrecognized approval reply. ask_user does not read this.
                        refeed_msg = io.take_reply_context()
                        if refeed_msg is None:
                            logger.warning(
                                "Unrecognized approval reply had no inbound "
                                "context; dropping refeed"
                            )
                        ending = "rejected"
                        break
                    if outcome.decisions is None:
                        # reject / timeout / stop — end the turn
                        ending = "rejected" if outcome.rejected else "unanswered"
                        if outcome.stopped:
                            # A stop runs nothing more, held approvals included.
                            answers.clear()
                            stopped = True
                        break
                    answers[interrupt_id] = {"decisions": outcome.decisions}
                    person_answered = person_answered or outcome.prompted
                    carry = carry and answer_keeps_grant(
                        outcome.session_granted, outcome.decisions
                    )

                if not answers:
                    if ending is None or ending == "round_limit":
                        break
                    await self._close_parked(
                        msg,
                        thread_id,
                        ending,
                        stopped=stopped,
                        pauses=pauses,
                    )
                    return refeed_msg
                stream_input = build_combined_resume(answers)
                approve_all_carry = carry and not resume_declines(stream_input)
                # Sent at once also when the step's other tasks still run: the
                # server queues it behind them, ahead of any later message, and
                # it gets no event until its run starts.
                async with self._interruptible_resume(session_key):
                    queued = not await self.graph_gateway.wait_until_idle(
                        self._target, thread_id, timeout=0
                    )
                    if queued:
                        self._release_slot(session_key)
                        if person_answered:
                            await self._reply(msg, RESUME_WAIT_NOTICE)
                # continue to next HITL round

            # Round budget exhausted. Close the parked checkpoint without
            # resuming the agent (a rejecting resume runs another model
            # step), send any partial answer from the last real round, then
            # the stop notice (issue #469).
            await self._close_parked(msg, thread_id, "round_limit")
            logger.warning(
                "HITL round limit reached for %s in %s", msg.sender_id, session_key
            )
            io = _ConsumerIO(self, msg, session_key)
            final_content = stream_state.with_media_notice(final_content)
            if final_content.strip():
                await io.send(final_content)
            await io.send(HITL_BUDGET_STOP_NOTICE)

        except _ResumeStopped:
            from ..backends import STOP_UNCONFIRMED, stop_thread_runs

            # A second /stop meanwhile is not a message for the agent.
            self._resume_stops[session_key] = lambda: None
            try:
                confirmed = await stop_thread_runs(
                    self.graph_gateway, self._target, thread_id
                )
            finally:
                del self._resume_stops[session_key]
            await self._reply(msg, "Stop requested." if confirmed else STOP_UNCONFIRMED)
            if refeed_msg is not None:
                await self._reply(msg, REFEED_NOT_SENT_NOTICE)

        except TimeoutError:
            self._metrics.total_timeouts += 1
            logger.error(
                f"Inference timeout ({self._inference_timeout}s idle) "
                f"for {msg.sender_id} in {session_key}"
            )
            await self.bus.publish_outbound(
                OutboundMessage(
                    channel=msg.channel,
                    chat_id=msg.chat_id,
                    content="Sorry, the response timed out. Please try again.",
                    metadata=msg.metadata,
                )
            )
            if refeed_msg is not None:
                await self._reply(msg, REFEED_NOT_SENT_NOTICE)

        except ThreadBusyError:
            # The thread is still busy with an earlier run; the message is
            # sent again once it is idle, ahead of this chat's later messages.
            if retry_if_busy:
                self._release_slot(session_key)
                await self._reply(msg, BUSY_THREAD_WAIT_NOTICE)
                if channel:
                    await channel.stop_typing(msg.chat_id)
                if await self.graph_gateway.wait_until_idle(
                    self._target, thread_id, timeout=BUSY_THREAD_RETRY_SECONDS
                ):
                    await self._acquire_slot(session_key)
                    return await self._stream_with_hitl(
                        msg, channel, thread_id, session_key, retry_if_busy=False
                    )
            await self._reply(msg, BUSY_THREAD_GAVE_UP_NOTICE)

        except PauseNotClosedError:
            # A chat has no /new: the chat's next message starts a new
            # conversation instead of meeting the same pause.
            if self._sessions.get(session_key) == thread_id:
                del self._sessions[session_key]
            await self._reply(msg, PAUSE_NOT_CLOSED_NOTICE)

        except Exception as e:
            self._metrics.total_failures += 1
            logger.error(f"Agent error: {e}")
            await self.bus.publish_outbound(
                OutboundMessage(
                    channel=msg.channel,
                    chat_id=msg.chat_id,
                    content="Sorry, something went wrong. Please try again later.",
                    metadata=msg.metadata,
                )
            )
            if refeed_msg is not None:
                # The thread's state after the failure is unknown, so the
                # reply is not started as a new turn.
                await self._reply(msg, REFEED_NOT_SENT_NOTICE)
        finally:
            if channel:
                await channel.stop_typing(msg.chat_id)

    # ── observability ──

    @property
    def pending_count(self) -> int:
        """Messages waiting for a slot or an earlier turn in their chat."""
        return len(self._held) - len(self._active) + sum(map(len, self._held.values()))

    @property
    def active_workers(self) -> int:
        """Number of chats currently occupying an inference slot."""
        return len(self._active)

    @property
    def metrics(self) -> dict[str, int]:
        """Cumulative processing counters."""
        m = self._metrics
        return {
            "total_processed": m.total_processed,
            "total_successes": m.total_successes,
            "total_failures": m.total_failures,
            "total_timeouts": m.total_timeouts,
            "pending": self.pending_count,
            "active_workers": self.active_workers,
            "chat_locks": len(self._held),
            "sessions": len(self._sessions),
        }

    # ── ask_user helpers ──

    async def _resolve_ask_user(
        self,
        msg: InboundMessage,
        event_data: dict,
        session_key: str,
        *,
        received_files: ReceivedFiles | None = None,
    ) -> dict | None:
        """Handle an ask_user interrupt via the shared engine.

        Delegates the whole question/answer flow (prompt formatting, choice
        + "Other" grammar, ``/stop`` handling) to
        :func:`channels.interaction.resolve_ask_user` over a
        :class:`_ConsumerIO` adapter, so serve mode and the CLI bridge
        cannot drift.

        Returns a dict suitable for ``Command(resume=...)``:
        ``{"answers": [...], "status": "answered"}`` or
        ``{"status": "cancelled"}``; ``None`` when the reply was ``/stop``,
        which the engine folds into ``cancelled`` like a ``cancel`` reply.
        """
        questions = event_data.get("questions", [])
        io = _ConsumerIO(self, msg, session_key, received_files=received_files)
        payload = await resolve_ask_user(questions, io, timeout=ASK_USER_TIMEOUT)
        if payload.get("status") == "cancelled" and is_stop_command(io.last_reply):
            return None
        return payload
