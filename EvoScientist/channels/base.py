"""Abstract base class for communication channels.

This module defines the Channel interface that all messaging channels
(iMessage, WeChat, etc.) must implement.
"""

import asyncio
import hashlib
import logging
import re
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from collections.abc import Callable as CallableABC
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..paths import file_tool_path
from ..runtime import AsyncRuntime
from .bus.events import InboundMessage, OutboundMessage
from .capabilities import ChannelCapabilities
from .config import register_config_secrets
from .debug import TraceMixin, debug_trace_enabled
from .formatter import UnifiedFormatter
from .interaction import is_slash_command
from .logging_caps import redact_secrets
from .plugin import ChannelMeta, ChannelPlugin

_logger = logging.getLogger(__name__)


# ── Text chunking ────────────────────────────────────────────────────


def chunk_text(text: str, limit: int) -> list[str]:
    """Split text into chunks that respect logical boundaries and code fences.

    If a code block is split across chunks, each chunk is automatically
    wrapped in its own fences (```...```) to maintain formatting.

    Args:
        text: The text to split.
        limit: Maximum characters per chunk.

    Returns:
        List of text chunks, each <= limit characters.
    """
    if not text:
        return []
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    remaining = text
    in_code_block = False
    code_block_lang = ""

    while remaining:
        # Effective limit is reduced if we need to add fences
        # We reserve ~20 chars for fences (```lang\n and \n```)
        effective_limit = limit - (20 if in_code_block else 0)

        if len(remaining) <= effective_limit:
            segment = remaining
            best = len(remaining)
        else:
            segment = remaining[:effective_limit]
            best = -1

            # 1. Paragraph/Line/Word boundaries
            if not in_code_block:
                # Paragraph
                pos = segment.rfind("\n\n")
                if pos > 0:
                    best = pos

                # Line
                if best == -1:
                    pos = segment.rfind("\n")
                    if pos > 0:
                        best = pos

                # Word
                if best == -1:
                    pos = segment.rfind(" ")
                    if pos > 0:
                        best = pos
            else:
                # INSIDE code block: ONLY split at newlines to avoid breaking lines of code
                pos = segment.rfind("\n")
                if pos > 0:
                    best = pos

            if best == -1:
                best = effective_limit

        chunk_raw = remaining[:best].rstrip()

        # Track state transitions within this raw segment
        starts_in_code = in_code_block
        current_lang = code_block_lang

        # We use a simple count of ``` to toggle state.
        # Note: This handles both opening and closing fences.
        fences = list(re.finditer(r"```(\w*)", chunk_raw))
        for f in fences:
            if not in_code_block:
                in_code_block = True
                code_block_lang = f.group(1) or ""
            else:
                in_code_block = False
                code_block_lang = ""

        ends_in_code = in_code_block

        # Build the final chunk with necessary fences
        prefix = f"```{current_lang}\n" if starts_in_code else ""
        suffix = "\n```" if ends_in_code else ""

        final_chunk = prefix + chunk_raw + suffix
        if final_chunk.strip():
            chunks.append(final_chunk)

        remaining = remaining[best:].lstrip("\n")

    return chunks


# ── Attachment / media helpers ───────────────────────────────────────

MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024  # 20 MB

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"})
VIDEO_EXTS = frozenset({".mp4", ".mov", ".avi", ".webm"})
AUDIO_EXTS = frozenset({".mp3", ".ogg", ".m4a", ".wav"})


def classify_media(ext: str) -> str | None:
    """Classify a file extension into a media type string.

    Returns ``"image"``, ``"video"``, ``"audio"``, or ``None``.
    """
    ext = ext.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    if ext in AUDIO_EXTS:
        return "audio"
    return None


def media_path(media_dir: Path, filename: str) -> Path:
    """Ensure *media_dir* exists and return a path inside it."""
    media_dir.mkdir(parents=True, exist_ok=True)
    return media_dir / filename


# Fixed allowance for prefixes added by current and future channel callers.
_CHANNEL_PREFIX_RESERVE = 32


def attachment_filename(filename: str, message_id: str, index: int) -> str:
    """Keep attachments distinct across messages and within one message."""
    identity = (
        hashlib.sha256(str(message_id).encode()).hexdigest()[:16]
        if message_id
        else uuid4().hex
    )
    safe_name = filename.replace("\\", "_").replace("/", "_")
    prefix = f"{identity}_{index}_"
    # Reserve caller prefix space independently of the currently longest channel.
    budget = 255 - _CHANNEL_PREFIX_RESERVE - len(prefix.encode())
    suffix = Path(safe_name).suffix
    stem = safe_name[: -len(suffix)] if suffix else safe_name
    suffix = suffix.encode()[:budget].decode(errors="ignore")
    stem_budget = budget - len(suffix.encode())
    stem = stem.encode()[:stem_budget].decode(errors="ignore")
    return f"{prefix}{stem}{suffix}"


def check_attachment_size(file_size: int, filename: str) -> str | None:
    """Return a 'too large' annotation if *file_size* exceeds the limit.

    Returns ``None`` when the file is within the allowed size.
    """
    if file_size > MAX_ATTACHMENT_BYTES:
        return f"[attachment: {filename} - too large ({file_size} bytes)]"
    return None


async def download_attachment(
    url: str,
    filename: str,
    *,
    media_dir: Path,
    channel_name: str = "",
    headers: dict[str, str] | None = None,
    file_size: int | None = None,
    proxy: str | None = None,
) -> tuple[str | None, str | None]:
    """Download an attachment via httpx into *media_dir*.

    Returns ``(local_path, annotation)``.

    If *file_size* exceeds ``MAX_ATTACHMENT_BYTES``, returns
    ``(None, too-large-annotation)`` without downloading.
    On download failure returns ``(None, failure-annotation)``.
    On success returns ``(local_path_str, success-annotation)``.
    """
    if file_size is not None:
        too_large = check_attachment_size(file_size, filename)
        if too_large:
            return None, too_large

    try:
        import httpx

        safe_name = filename.replace("/", "_")
        prefix = f"{channel_name}_" if channel_name else ""
        local_path = media_path(media_dir, f"{prefix}{safe_name}")

        async with httpx.AsyncClient(proxy=proxy) as client:
            async with client.stream(
                "GET", url, headers=headers or {}, timeout=30
            ) as resp:
                if resp.status_code != 200:
                    return None, f"[attachment: {filename} - download failed]"

                # Check Content-Length header before downloading body
                if file_size is None:
                    cl = resp.headers.get("content-length")
                    if cl:
                        try:
                            too_large = check_attachment_size(int(cl), filename)
                            if too_large:
                                return None, too_large
                        except (ValueError, TypeError):
                            pass

                # Stream body with incremental size check
                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.aiter_bytes():
                    total += len(chunk)
                    if total > MAX_ATTACHMENT_BYTES:
                        return None, check_attachment_size(total, filename)
                    chunks.append(chunk)

        local_path.write_bytes(b"".join(chunks))
        return str(local_path), f"[attachment: {local_path}]"
    except Exception as e:
        _logger.warning(f"Failed to download attachment: {e}")
        return None, f"[attachment: {filename} - download failed]"


@dataclass
class RawIncoming:
    """Raw data extracted from a platform-specific message event.

    Each channel's ``_on_message`` populates this with platform data,
    then calls ``_enqueue_raw()`` which handles allow-list checks,
    content merging, and ``InboundMessage`` creation.
    """

    sender_id: str
    chat_id: str
    text: str = ""
    media_files: list[str] = field(default_factory=list)
    content_annotations: list[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
    message_id: str = ""
    metadata: dict = field(default_factory=dict)
    is_group: bool = False
    was_mentioned: bool = True  # default True so DMs always pass


class Channel(TraceMixin, ChannelPlugin, ABC):
    """Abstract base class for messaging channels.

    Subclasses must implement:
    - start(): Initialize the channel (connect, authenticate, etc.)
    - _send_chunk(): Send a single text chunk (platform-specific)

    Subclasses may optionally override:
    - _cleanup(): Channel-specific teardown (called by stop())
    - _format_chunk(): Convert Markdown to channel format
    - _is_ready(): Return False if channel cannot send
    - _resolve_chat_id(): Extract chat_id from message
    - receive(): Only if custom exit conditions are needed

    Subclasses should set ``name`` to a unique identifier (e.g. "telegram").
    """

    name: str = "base"
    capabilities: ChannelCapabilities = ChannelCapabilities()
    _typing_interval: float = 5.0
    _ready_attrs: tuple[str, ...] = ()
    # The config.yaml key this channel's ``dm_policy`` comes from.
    _dm_policy_setting: str = "dm_policy"
    # Config fields that identify the account, so that each account's
    # rotating secrets get their own redaction slot.
    _account_fields: tuple[str, ...] = ()

    def __init__(self, config, *, queue_maxsize: int = 1000):
        ChannelPlugin.__init__(self)
        self.id = self.name
        self.meta = ChannelMeta(id=self.name, label=self.name.title())

        self.config = config
        register_config_secrets(config)

        # Cache STT config at startup to avoid loading it on every message
        from ..config.settings import load_config as _load_cfg

        _global = _load_cfg()
        self._stt_enabled: bool = _global.stt_enabled
        self._stt_language: str = _global.stt_language
        self._stt_model: str = _global.stt_model
        self._stt_device: str = _global.stt_device
        self._stt_compute_type: str = _global.stt_compute_type

        # Auto-configure formatter from capabilities
        self._formatter = UnifiedFormatter.for_channel(self.capabilities.format_type)
        self._queue: asyncio.Queue[InboundMessage] = asyncio.Queue(
            maxsize=queue_maxsize
        )
        self._running = False
        # True from the start of a stop() until it finishes: run()'s
        # ``finally`` must not restart a stop that a forced shutdown cut short.
        self._stop_unfinished = False
        self._startup_event = threading.Event()
        self._startup_error: str | None = None

        # Global tracing can be enabled via shared config/env even when
        # individual channel factories have not been updated yet.
        self._debug_trace: bool = bool(getattr(config, "debug_trace", False)) or (
            debug_trace_enabled()
        )
        self._trace_logger = _logger

        # Typing indicator — delegated to TypingManager
        from .middleware import TypingManager

        self._typing_manager = TypingManager(
            self._send_typing_action,
            interval=self._typing_interval,
            debug_trace=self._debug_trace,
            channel_name=self.name,
        )
        # Keep legacy dict reference for any subclass that touches it directly
        self._typing_tasks = self._typing_manager._tasks

        # Bus integration (injected by ChannelManager.register / set_bus)
        self._bus: Any = None
        # Where inbound attachments are stored (injected by
        # ChannelManager.register / set_media_dir)
        self._media_dir: Path | None = None
        self.send_thinking: bool = False
        self._on_activity: Callable | None = None

        # Debounce settings
        self.initial_debounce: float = 2.0
        self.debounce_step: float = 0.5
        self.max_debounce: float = 5.0

        # Per-sender message buffers for debouncing
        self._message_buffers: dict[str, list[str]] = {}
        self._message_metadata: dict[str, dict] = {}
        self._message_media: dict[str, list[str]] = {}
        self._message_ids: dict[str, str] = {}
        self._debounce_tasks: dict[str, asyncio.Task] = {}

        # Mention gating: "always" | "group" | "off"
        self.require_mention: str = getattr(config, "require_mention", "group")

        # DM policy: "open" | "allowlist"
        self.dm_policy: str = getattr(config, "dm_policy", "allowlist")

        # Per-sender is_group / was_mentioned for debounce merge
        self._message_is_group: dict[str, bool] = {}
        self._message_was_mentioned: dict[str, bool] = {}

        # Retry configuration (auto-resolved from channel name)
        from .retry import DEFAULT_RETRY, RETRY_PRESETS, RetryConfig

        self._retry_config: RetryConfig = RETRY_PRESETS.get(self.name, DEFAULT_RETRY)

        # Per-chat send locks to prevent message reordering.
        # Uses an OrderedDict as a bounded LRU cache to avoid unbounded growth.
        self._send_locks: OrderedDict[str, asyncio.Lock] = OrderedDict()
        self._send_locks_max: int = 1024

        # Build inbound middleware pipeline
        self._inbound_middlewares = self._build_inbound_middlewares()

    def _warn_if_open_dm_policy_ignores_allow_list(self, allowed_senders) -> None:
        """Warn when ``dm_policy: open`` makes the sender allow-list moot for DMs."""
        if self.dm_policy == "open" and allowed_senders:
            _logger.warning(
                "%s: dm_policy is 'open', so allowed_senders is ignored for direct messages",
                self.name,
            )

    def _refuse_removed_dm_policy(self) -> None:
        """Refuse ``pairing``: read as ``allowlist`` with no allowed senders
        it would admit everyone."""
        if str(self.dm_policy).strip().lower() == "pairing":
            setting = self._dm_policy_setting
            raise ChannelError(
                f"{setting}: 'pairing' is no longer supported. List who may "
                "message the bot with "
                f"`EvoSci config set {self.name}_allowed_senders <id1,id2>`, "
                f"then run `EvoSci config set {setting} allowlist`. Under "
                "'allowlist' a channel with no allowed senders admits everyone; "
                "'open' lets anyone send direct messages."
            )

    def _build_inbound_middlewares(self) -> list:
        """Build the inbound middleware chain from config and capabilities.

        Middleware order:
        1. DedupMiddleware — drop duplicates early
        2. AllowListMiddleware — enforce sender/channel restrictions
        3. GroupHistoryMiddleware — buffer/inject group history
        4. MentionGatingMiddleware — filter by mention policy
        """
        from .middleware import (
            AllowListMiddleware,
            DedupMiddleware,
            GroupHistoryMiddleware,
            MentionGatingMiddleware,
        )

        middlewares = []
        middlewares.append(DedupMiddleware())
        # AllowList
        allowed_senders = getattr(self.config, "allowed_senders", None)
        allowed_channels = getattr(self.config, "allowed_channels", None)
        if allowed_senders and not isinstance(allowed_senders, set):
            allowed_senders = set(allowed_senders)
        if allowed_channels and not isinstance(allowed_channels, set):
            allowed_channels = set(allowed_channels)
        self._warn_if_open_dm_policy_ignores_allow_list(allowed_senders)
        middlewares.append(
            AllowListMiddleware(
                allowed_senders=allowed_senders,
                allowed_channels=allowed_channels,
                dm_policy=self.dm_policy,
            )
        )
        # GroupHistory
        if self.capabilities.groups and self.require_mention != "off":
            middlewares.append(GroupHistoryMiddleware())
        # MentionGating
        if self.capabilities.mentions:
            middlewares.append(
                MentionGatingMiddleware(
                    require_mention=self.require_mention,
                    strip_fn=self._strip_mention,
                )
            )
        return middlewares

    def _secret_slot(self, kind: str) -> str:
        """The ``register_secret`` slot for this account's *kind* of secret."""
        account = ":".join(
            str(getattr(self.config, field, "")) for field in self._account_fields
        )
        return f"{self.name}:{account}:{kind}"

    def is_debug_trace_enabled(self) -> bool:
        """Return whether extra per-message diagnostics should be emitted."""
        return self._debug_trace

    @abstractmethod
    async def start(self) -> None:
        """Initialize and start the channel.

        This method should:
        - Establish connections
        - Verify permissions/authentication
        - Start any background tasks needed

        Raises:
            ChannelError: If initialization fails
        """
        pass

    async def stop(self) -> None:
        """Stop the channel and flush pending debounce buffers."""
        self._running = False
        self._stop_unfinished = True

        # Cancel pending debounce timers, then flush buffered messages so they
        # are not lost when stopping within the debounce window.
        pending_tasks = list(self._debounce_tasks.values())
        for task in pending_tasks:
            task.cancel()
        for task in pending_tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as e:
                _logger.debug(f"{self.name} debounce task shutdown error: {e}")
        self._debounce_tasks.clear()

        for sender in list(self._message_buffers.keys()):
            try:
                await self._process_buffered_messages(sender)
            except Exception as e:
                _logger.error(
                    f"{self.name} failed to flush buffered messages for {sender}: {e}"
                )

        await self._typing_manager.stop_all()
        await self._cleanup()
        self._stop_unfinished = False

    async def _cleanup(self) -> None:
        """Channel-specific teardown. Override in subclasses."""

    async def receive(self) -> AsyncIterator[InboundMessage]:
        """Yield incoming messages from the queue.

        Default implementation polls ``self._queue``. Override only if
        the channel needs custom exit conditions.
        """
        while self._running:
            try:
                msg = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                yield msg
            except TimeoutError:
                continue

    def _acquire_send_lock(self, chat_id: str) -> asyncio.Lock:
        """Get or create a per-chat send lock with LRU eviction.

        Moves the accessed entry to the end (most-recently-used).
        When the cache exceeds ``_send_locks_max``, the least-recently-used
        entry is evicted — but only if its lock is not currently held.
        """
        if chat_id in self._send_locks:
            self._send_locks.move_to_end(chat_id)
        else:
            self._send_locks[chat_id] = asyncio.Lock()
            # Evict oldest unlocked entries when over capacity.
            # Skip locked entries instead of giving up entirely,
            # to prevent unbounded growth.
            if len(self._send_locks) > self._send_locks_max:
                to_evict = [
                    k
                    for k, lock in self._send_locks.items()
                    if not lock.locked() and k != chat_id
                ]
                for k in to_evict:
                    if len(self._send_locks) <= self._send_locks_max:
                        break
                    del self._send_locks[k]
        return self._send_locks[chat_id]

    async def send(self, message: OutboundMessage) -> bool:
        """Send a message. Handles chunking, retry, and error logging.

        Subclasses override ``_send_chunk()`` for the platform-specific call.
        Override ``_format_chunk()`` to convert Markdown to channel format.

        A per-chat lock ensures messages to the same chat are serialised,
        preventing out-of-order delivery when multiple sends overlap.

        If formatting expands a chunk beyond the platform limit (e.g. Markdown
        → HTML), the chunk is automatically re-split at a smaller size.  Per-
        chunk errors are logged but do not abort delivery of remaining chunks.

        When the channel satisfies ``ThreadingAdapter``, its ``reply_to_mode``
        controls which chunks carry a ``reply_to`` reference.
        """
        if not self._is_ready():
            return False
        try:
            chat_id = self._resolve_chat_id(message)
            limit = self._get_chunk_limit()
            async with self._acquire_send_lock(chat_id):
                had_error = False
                for i, (formatted, raw) in enumerate(
                    self._prepare_chunks(message.content, limit)
                ):
                    reply_to = self._resolve_reply_to(message.reply_to, i)
                    try:
                        await self._send_with_retry(
                            lambda _cid=chat_id, _fmt=formatted, _raw=raw, _reply=reply_to, _meta=message.metadata: (
                                self._send_chunk(_cid, _fmt, _raw, _reply, _meta)
                            )
                        )
                    except Exception as chunk_err:
                        self._trace_event(
                            "outbound_send_chunk_error",
                            chat_id=chat_id,
                            reply_to=reply_to,
                            chunk_index=i,
                            error_type=type(chunk_err).__name__,
                        )
                        _logger.error(f"{self.name} chunk {i} send error: {chunk_err}")
                        had_error = True
            return not had_error
        except Exception as e:
            _logger.error(f"{self.name} send error: {e}")
            return False

    def _resolve_reply_to(self, reply_to: str | None, chunk_index: int) -> str | None:
        """Determine the reply_to value for a given chunk index.

        Legacy: reply_to on first chunk only.
        """
        if not reply_to:
            return None
        return reply_to if chunk_index == 0 else None

    def _prepare_chunks(
        self,
        content: str,
        limit: int,
    ) -> list[tuple[str, str]]:
        """Build ``(formatted, raw)`` pairs, re-splitting when formatting
        expands a chunk beyond *limit*.

        Returns a list of ``(formatted_text, raw_text)`` tuples ready
        for ``_send_chunk()``.
        """
        raw_chunks = chunk_text(content, limit)
        pairs: list[tuple[str, str]] = []
        for raw in raw_chunks:
            formatted = self._format_chunk(raw)
            if len(formatted) <= limit:
                pairs.append((formatted, raw))
            else:
                # Re-chunk at half the limit to leave room for format expansion
                sub_limit = max(limit // 2, 500)
                for sub_raw in chunk_text(raw, sub_limit):
                    sub_fmt = self._format_chunk(sub_raw)
                    if len(sub_fmt) <= limit:
                        pairs.append((sub_fmt, sub_raw))
                    else:
                        # Still too long — send raw text (guaranteed to fit)
                        pairs.append((sub_raw, sub_raw))
        return pairs

    def _is_ready(self) -> bool:
        """Return False if the channel cannot send (e.g. client not connected).

        Default checks that every attribute named in ``_ready_attrs`` is truthy.
        Override for channels with more complex readiness logic.
        """
        if not self._ready_attrs:
            return True
        return all(getattr(self, attr, None) for attr in self._ready_attrs)

    def _resolve_chat_id(self, message: OutboundMessage) -> str:
        """Extract chat_id from metadata or recipient. Override if needed."""
        return message.metadata.get("chat_id", message.recipient)

    def _get_chunk_limit(self) -> int:
        config_limit = getattr(self.config, "text_chunk_limit", 0)
        cap_limit = self.capabilities.max_text_length
        return config_limit or cap_limit or 4096

    def _format_chunk(self, text: str) -> str:
        """Convert Markdown to channel format via UnifiedFormatter.

        Uses the formatter auto-configured from ``capabilities.format_type``.
        Subclasses rarely need to override this — set ``capabilities`` instead.
        """
        return self._formatter.format(text)

    @abstractmethod
    async def _send_chunk(
        self,
        chat_id: str,
        formatted_text: str,
        raw_text: str,
        reply_to: str | None,
        metadata: dict,
    ) -> None:
        """Send a single text chunk. Platform-specific implementation."""
        ...

    _format_fallback_patterns: tuple[str, ...] = ("parse", "invalid")

    async def _send_with_format_fallback(
        self,
        send_fn: CallableABC[[str], Awaitable],
        formatted: str,
        raw: str,
    ) -> None:
        """Try *send_fn(formatted)*; on format-related errors retry with *raw*.

        Channels whose ``_send_chunk`` follows the try-formatted / except-fallback
        pattern can delegate to this helper instead of duplicating the logic.
        """
        try:
            await send_fn(formatted)
        except Exception as e:
            if formatted != raw and any(
                p in str(e).lower() for p in self._format_fallback_patterns
            ):
                self._trace_event(
                    "outbound_format_fallback",
                    error=str(e),
                    formatted_len=len(formatted),
                    raw_len=len(raw),
                )
                await send_fn(raw)
            else:
                raise

    async def send_media(
        self,
        recipient: str,
        file_path: str,
        caption: str = "",
        metadata: dict | None = None,
    ) -> bool:
        """Send a media file through the channel.

        Handles the ready-check guard and error logging.  Subclasses
        override ``_send_media_impl()`` with platform-specific logic.

        Args:
            recipient: Target recipient or chat identifier.
            file_path: Local path to the media file.
            caption: Optional caption text.
            metadata: Optional channel-specific metadata.

        Returns:
            True if sent successfully, False otherwise.
        """
        if not self._is_ready():
            return False
        try:
            return await self._send_media_impl(recipient, file_path, caption, metadata)
        except Exception as e:
            _logger.error(f"{self.name} send_media error: {e}")
            return False

    async def _send_media_impl(
        self,
        recipient: str,
        file_path: str,
        caption: str = "",
        metadata: dict | None = None,
    ) -> bool:
        """Platform-specific media send.  Override in subclasses."""
        return False

    # ── Attachment / proxy helpers ─────────────────────────────────

    def _require_media_dir(self) -> Path:
        if self._media_dir is None:
            raise RuntimeError(
                f"Channel {self.name!r} has no media folder; register it with "
                "a ChannelManager before it receives attachments."
            )
        return self._media_dir

    def _media_path(self, filename: str) -> Path:
        """Ensure the media folder exists and return a path inside it."""
        return media_path(self._require_media_dir(), filename)

    def _resolve_media_chat_id(self, recipient: str, metadata: dict | None) -> str:
        """Extract chat_id from metadata, falling back to recipient."""
        return (metadata or {}).get("chat_id", recipient)

    def _get_proxy(self) -> str | None:
        """Return the configured proxy URL, or ``None`` if unset/empty."""
        return getattr(self.config, "proxy", None) or None

    def _check_attachment_size(self, file_size: int, filename: str) -> str | None:
        """Return a 'too large' annotation string if *file_size* exceeds the limit."""
        return check_attachment_size(file_size, filename)

    async def _download_attachment(
        self,
        url: str,
        filename: str,
        *,
        headers: dict[str, str] | None = None,
        file_size: int | None = None,
    ) -> tuple[str | None, str | None]:
        """Download an attachment via httpx.  Returns ``(local_path, annotation)``.

        Delegates to :func:`download_attachment`.
        """
        return await download_attachment(
            url,
            filename,
            media_dir=self._require_media_dir(),
            channel_name=self.name,
            headers=headers,
            file_size=file_size,
            proxy=self._get_proxy(),
        )

    # ── Send retry abstraction ──────────────────────────────────────

    # HTTP status codes that should never be retried. Listed explicitly
    # rather than as a 4xx range: 408 and 425 are retryable by definition and
    # 429 is handled by the rate-limit path.
    _non_retryable_status_codes: tuple[int, ...] = (400, 401, 403, 404)

    # Structured SDK error codes that should never be retried (e.g. Slack invalid_auth)
    # Channel-specific message patterns (e.g. Feishu 10003, DingTalk 40014) are handled
    # via _non_retryable_patterns in respective channel subclasses.
    _non_retryable_error_codes: tuple[str, ...] = (
        "invalid_auth",
        "invalid_token",
        "expired_token",
        "token_expired",
        "token_revoked",
        "account_inactive",
        "not_authed",
        "no_permission",
        "missing_scope",
    )

    _non_retryable_patterns: tuple[str, ...] = (
        "unauthorized",
        "forbidden",
        "permission denied",
        "invalid token",
        "invalid api key",
        "authentication failed",
    )
    _rate_limit_patterns: tuple[str, ...] = ("429", "ratelimit")
    _rate_limit_delay: float = 1.0

    def _extract_retry_after(self, exc: Exception) -> float | None:
        """Extract retry-wait seconds from an exception.

        Returns a retry delay in seconds, or ``None`` when the error is
        explicitly non-retryable.

        Pipeline:
        1. Non-retryable detection → ``None``. Evaluates HTTP status codes
           (e.g. 401, 403), structured SDK error codes (e.g. Slack
           ``"invalid_auth"``), and message pattern matching
           (e.g. ``"unauthorized"``, ``"forbidden"``).
        2. Server-supplied delay via :meth:`_extract_retry_delay`
           (httpx ``Retry-After``; channels override for their SDK).
        3. Rate-limit pattern match → ``_rate_limit_delay``.
        4. Default ``1.0`` s for generic transient errors.

        Channels can customize behavior declaratively via class attributes
        ``_non_retryable_patterns``, ``_rate_limit_patterns``,
        ``_non_retryable_status_codes``, ``_non_retryable_error_codes``,
        and ``_rate_limit_delay``, or override this method entirely.
        """
        # 1. Non-retryable detection: evaluate status codes, structured SDK
        #    error codes, and message patterns independently.
        status_code = self._extract_status_code(exc)
        if status_code is not None and status_code in self._non_retryable_status_codes:
            return None

        sdk_error = self._extract_sdk_error_code(exc)
        if sdk_error is not None and sdk_error in self._non_retryable_error_codes:
            return None

        msg = str(exc).lower()
        if self._non_retryable_patterns and any(
            p in msg for p in self._non_retryable_patterns
        ):
            return None

        # 2. Server-supplied delay
        delay = self._extract_retry_delay(exc)
        if delay is not None:
            return delay

        # 3. Rate-limit patterns
        if self._rate_limit_patterns and any(
            p in msg for p in self._rate_limit_patterns
        ):
            return self._rate_limit_delay

        # 4. Default: transient error, retry with the standard delay
        return 1.0

    def _extract_status_code(self, exc: Exception) -> int | None:
        """Extract HTTP status from an httpx error.

        Channels with other SDKs (e.g. ``SlackChannel``, ``DiscordChannel``)
        override this method.
        """
        import httpx

        if isinstance(exc, httpx.HTTPStatusError):
            return exc.response.status_code

        return None

    def _extract_sdk_error_code(self, exc: Exception) -> str | None:
        """Extract structured SDK error code string from an exception.

        Plain HTTP carries no structured error code by default (returns ``None``).
        Subclasses with specialized SDKs (e.g. ``SlackChannel``, ``DiscordChannel``)
        override this method.
        """
        return None

    def _extract_retry_delay(self, exc: Exception) -> float | None:
        """Retry delay the server asked for, in seconds, or ``None``.

        Base implementation reads the ``Retry-After`` header of an httpx
        error.  Channels whose SDK reports the delay differently
        (``SlackChannel``, ``TelegramChannel``, ``DiscordChannel``) override.
        """
        import httpx

        if isinstance(exc, httpx.HTTPStatusError):
            raw = exc.response.headers.get("retry-after")
            if raw is not None:
                return self._parse_retry_after(raw)
        return None

    @staticmethod
    def _parse_retry_after(raw: str) -> float | None:
        """Convert a ``Retry-After`` header value to seconds.

        RFC 9110 allows either delay-seconds or an HTTP-date; a date is
        returned as the non-negative number of seconds until it.  Unparseable
        values yield ``None`` so the caller can fall back to its own delay.
        """
        try:
            return float(raw)
        except ValueError:
            pass
        try:
            when = parsedate_to_datetime(raw)
        except (ValueError, TypeError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        return max(0.0, (when - datetime.now(UTC)).total_seconds())

    async def _send_with_retry(
        self,
        coro_factory: CallableABC[[], Awaitable],
        max_retries: int = 3,
    ) -> Any:
        """Send helper with automatic exponential-backoff retry.

        *coro_factory* is called on every attempt so that the awaitable is
        fresh.  Uses :func:`retry.retry_async` for backoff, jitter, and
        server-supplied ``Retry-After`` support.

        The *max_retries* parameter is accepted for backward compatibility
        but the attempt count is taken from ``self._retry_config``.
        """
        from .retry import retry_async

        def _on_retry(info):
            self._trace_event(
                "outbound_send_retry",
                attempt=info.attempt,
                max_attempts=info.max_attempts,
                backoff_s=round(info.delay_s, 2),
                error_type=type(info.error).__name__,
            )
            _logger.warning(
                f"{self.name} send retry {info.attempt}/{info.max_attempts} "
                f"in {info.delay_s:.2f}s: {info.error}",
                extra={"notify_throttle": f"{self.name}.send"},
            )

        return await retry_async(
            coro_factory,
            config=self._retry_config,
            should_retry=lambda exc, _: self._extract_retry_after(exc) is not None,
            retry_after_s=self._extract_retry_after,
            on_retry=_on_retry,
            label=f"{self.name}.send",
        )

    # ── Typing indicator abstraction ─────────────────────────────────

    async def _send_typing_action(self, chat_id: str) -> None:
        """Send a single typing indicator.  Override in sub-classes."""

    async def start_typing(self, chat_id: str) -> None:
        """Start a background typing-indicator loop for *chat_id*."""
        await self._typing_manager.start(chat_id)

    async def stop_typing(self, chat_id: str) -> None:
        """Cancel the typing-indicator loop for *chat_id*."""
        await self._typing_manager.stop(chat_id)

    # ── Mention gating ──────────────────────────────────────────────

    def _should_process(self, raw: RawIncoming) -> bool:
        """Decide whether to process a message based on mention gating."""
        if self.require_mention == "off":
            return True
        # Both "always" and "group" allow DMs through unconditionally
        if not raw.is_group:
            return True
        if self.require_mention == "always":
            return raw.was_mentioned
        # "group" — require mention only in groups
        return raw.was_mentioned

    _mention_pattern: str | None = None
    _mention_strip_count: int = 0  # 0 = all occurrences, 1 = first only

    def _get_bot_identifier(self) -> str | None:
        """Return the bot's identifier for mention pattern substitution.

        Override in subclasses where ``_mention_pattern`` contains
        ``{bot_id}`` placeholder.
        """
        return None

    def _strip_mention(self, text: str) -> str:
        """Strip bot mention from text using the ``_mention_pattern`` approach."""
        if not self._mention_pattern:
            return text
        pattern = self._mention_pattern
        if "{bot_id}" in pattern:
            bot_id = self._get_bot_identifier()
            if not bot_id:
                return text
            pattern = pattern.replace("{bot_id}", re.escape(bot_id))
        return re.sub(pattern, "", text, count=self._mention_strip_count).strip()

    # ── ACK reaction ─────────────────────────────────────────────────

    async def _send_ack_reaction(
        self, chat_id: str, message_id: str, emoji: str = "👀"
    ) -> None:
        """Send an acknowledgment reaction to a message. Override in subclasses that support reactions."""
        pass  # Default no-op; channels override if they support reactions

    async def _remove_ack_reaction(
        self, chat_id: str, message_id: str, emoji: str = "👀"
    ) -> None:
        """Remove the ack reaction after replying. Override in subclasses."""
        pass

    # ── Inbound message pipeline ──────────────────────────────────────

    async def _build_inbound_async(self, raw: RawIncoming) -> InboundMessage | None:
        """Async version: run *raw* through inbound middlewares and convert."""
        context: dict = {"channel": self}
        current: RawIncoming | None = raw
        for mw in self._inbound_middlewares:
            if current is None:
                return None
            result = await mw.process_inbound(current, context)
            if result is None:
                return None
            current = result
        if current is None:
            return None
        return self._raw_to_inbound(current)

    def _build_inbound(
        self,
        raw: RawIncoming,
        *,
        runtime: AsyncRuntime | None = None,
    ) -> InboundMessage | None:
        """Run *raw* through inbound middlewares and convert to InboundMessage.

        Compatibility wrapper for synchronous integrations. Internal channel
        implementations should await :meth:`_build_inbound_async` on their
        transport loop. A caller may provide its application runtime to reuse
        that owner; otherwise a runtime is scoped to this call.

        This method deliberately rejects callers already running an event
        loop. Blocking such a loop while scheduling the coroutine back onto it
        deadlocks; async callers must await :meth:`_build_inbound_async`.
        """
        if runtime is None:
            with AsyncRuntime(thread_name="evosci-channel-adapter-runtime") as owned:
                return self._build_inbound(raw, runtime=owned)
        return runtime.run_sync(lambda: self._build_inbound_async(raw))

    def _raw_to_inbound(self, raw: RawIncoming) -> InboundMessage | None:
        """Convert a RawIncoming to InboundMessage (pure transformation, no filtering).

        Merges text + annotations into content, sets metadata.
        Returns None only if there is no content and no media.
        """
        parts = []
        if raw.text:
            parts.append(raw.text)
        for annotation in raw.content_annotations:
            for path in raw.media_files:
                annotation = annotation.replace(path, file_tool_path(path))
            parts.append(annotation)
        content = "\n".join(p for p in parts if p)
        if not content and not raw.media_files:
            return None
        meta = dict(raw.metadata)
        meta.setdefault("chat_id", raw.chat_id)
        return InboundMessage(
            channel=self.name,
            sender_id=raw.sender_id,
            chat_id=raw.chat_id,
            content=content or "[media only]",
            timestamp=raw.timestamp,
            message_id=raw.message_id,
            media=raw.media_files,
            metadata=meta,
            is_group=raw.is_group,
            was_mentioned=raw.was_mentioned,
        )

    async def _enqueue_raw(self, raw: RawIncoming) -> None:
        """Run *raw* through the inbound middleware pipeline, convert to
        InboundMessage, and put it on the queue.

        Convenience method for subclass ``_on_message`` handlers.
        If STT is enabled and the message contains audio files, each audio
        file is transcribed and the result is prepended to ``raw.text``.
        """
        self._trace_event(
            "inbound_raw",
            sender_id=raw.sender_id,
            chat_id=raw.chat_id,
            message_id=raw.message_id or "-",
            has_text=bool(raw.text),
            media_count=len(raw.media_files),
            is_group=raw.is_group,
        )
        if raw.media_files and self._stt_enabled:
            from ..stt import is_audio_file, transcribe_file

            transcripts: list[str] = []
            transcribed_files: set[str] = set()
            for fp in raw.media_files:
                if is_audio_file(fp):
                    try:
                        text = await transcribe_file(
                            fp,
                            language=self._stt_language,
                            model=self._stt_model,
                            device=self._stt_device,
                            compute_type=self._stt_compute_type,
                        )
                    except Exception as exc:
                        self._trace_event("stt_error", file_path=fp, error=str(exc))
                        continue
                    if text:
                        transcripts.append(text)
                        transcribed_files.add(fp)
                # Non-audio files are silently skipped — no trace event
                # to avoid log noise when messages contain many images.
            if transcripts:
                prefix = "\n".join(transcripts)
                raw.text = (prefix + "\n" + raw.text).strip() if raw.text else prefix
                # Remove annotations for transcribed files (exact path match)
                # so the agent does not attempt to process the audio file itself
                raw.content_annotations = [
                    a
                    for a in raw.content_annotations
                    if not any(
                        fp == a or a.endswith(f": {fp}]") or a == f"[voice: {fp}]"
                        for fp in transcribed_files
                    )
                ]

        msg = await self._build_inbound_async(raw)
        if msg is None:
            return
        if raw.message_id:
            try:
                await self._send_ack_reaction(raw.chat_id, raw.message_id)
            except Exception:
                pass
        await self._queue.put(msg)

    # ── Bus integration ──────────────────────────────────────────────

    def set_bus(self, bus) -> None:
        """Inject the MessageBus reference (called by ChannelManager)."""
        self._bus = bus

    def set_media_dir(self, media_dir: Path) -> None:
        """Set where inbound attachments are stored (called by ChannelManager)."""
        self._media_dir = media_dir

    async def queue_message(self, msg: InboundMessage) -> None:
        """Buffer *msg* with debounce, then publish to bus."""
        sender = msg.sender_id

        if self._on_activity:
            try:
                self._on_activity(sender, "received")
            except Exception:
                pass

        # Slash commands are control messages, not prompt fragments. Flush any
        # prompt already waiting for this sender, then publish the command as
        # its own message so either arrival order cannot newline-merge them.
        if is_slash_command(msg.content) and self._bus:
            # A flush removes itself from this mapping before awaiting the bus
            # publish.  Therefore a task still present here has not detached
            # its buffered payload yet and is safe to cancel; an in-flight,
            # backpressured publish is deliberately left alone.
            debounce_task = self._debounce_tasks.pop(sender, None)
            if debounce_task is not None:
                debounce_task.cancel()
                try:
                    await debounce_task
                except asyncio.CancelledError:
                    # Awaiting a cancelled child normally raises here with no
                    # cancellation pending on this task.  If our caller also
                    # cancelled queue_message(), preserve that outer signal.
                    current = asyncio.current_task()
                    if current is not None and current.cancelling() > 0:
                        raise
            try:
                await self._process_buffered_messages(sender)
            except Exception:
                _logger.error(
                    f"{self.name} buffered-prompt flush failed for {sender}; "
                    "publishing the command anyway",
                    exc_info=True,
                )
            await self._bus.publish_inbound(msg)
            return

        if sender not in self._message_buffers:
            self._message_buffers[sender] = []
            self._message_metadata[sender] = msg.metadata
            self._message_media[sender] = []
            self._message_is_group[sender] = msg.is_group
            self._message_was_mentioned[sender] = msg.was_mentioned
        self._message_buffers[sender].append(msg.content)
        if msg.message_id:
            self._message_ids[sender] = msg.message_id
        if msg.media:
            self._message_media[sender].extend(msg.media)

        if sender in self._debounce_tasks:
            self._debounce_tasks[sender].cancel()

        msg_count = len(self._message_buffers[sender])
        wait = min(
            self.initial_debounce + (msg_count - 1) * self.debounce_step,
            self.max_debounce,
        )
        _logger.debug(f"Debounce for {sender}: {wait:.1f}s (message #{msg_count})")

        async def debounce_callback(_s=sender, _w=wait):
            await asyncio.sleep(_w)
            try:
                await self._process_buffered_messages(_s)
            except Exception:
                _logger.error(
                    f"{self.name} debounce flush error for {_s}", exc_info=True
                )

        self._debounce_tasks[sender] = asyncio.create_task(debounce_callback())

    async def _process_buffered_messages(self, sender: str) -> None:
        """Flush buffered messages for *sender* and publish to bus."""
        if sender not in self._message_buffers:
            return

        messages = self._message_buffers.pop(sender, [])
        metadata = self._message_metadata.pop(sender, None)
        media = self._message_media.pop(sender, [])
        message_id = self._message_ids.pop(sender, "")
        is_group = self._message_is_group.pop(sender, False)
        was_mentioned = self._message_was_mentioned.pop(sender, True)
        self._debounce_tasks.pop(sender, None)
        if not messages:
            return

        merged_content = "\n".join(messages)
        _logger.info(f"Processing {len(messages)} merged message(s) from {sender}")

        if self._bus:
            chat_id = (metadata or {}).get("chat_id", sender)
            inbound = InboundMessage(
                channel=self.name,
                sender_id=sender,
                chat_id=str(chat_id),
                content=merged_content,
                media=media,
                metadata=metadata or {},
                message_id=message_id,
                is_group=is_group,
                was_mentioned=was_mentioned,
            )
            await self._bus.publish_inbound(inbound)

    async def _send_status_message(
        self,
        sender: str,
        content: str,
        metadata: dict | None = None,
    ) -> None:
        """Send a status/intermediate message to the channel."""
        chat_id = (metadata or {}).get("chat_id", sender)
        await self.send(
            OutboundMessage(
                channel=self.name,
                chat_id=str(chat_id),
                content=content,
                metadata=metadata or {},
            )
        )

    async def send_thinking_message(
        self,
        sender: str,
        thinking: str,
        metadata: dict | None = None,
    ) -> None:
        """Send a thinking intermediate message to the channel."""
        if not self.send_thinking:
            return
        await self._send_status_message(
            sender, f"\U0001f9e0\n{thinking}\n\u23f3", metadata
        )

    async def send_todo_message(
        self,
        sender: str,
        content: str,
        metadata: dict | None = None,
    ) -> None:
        """Send a todo list intermediate message to the channel."""
        await self._send_status_message(sender, content, metadata)

    async def run(self) -> None:
        """Run the channel with auto-reconnect (exponential backoff)."""
        backoff = 1.0
        max_backoff = 60.0
        self._startup_event.clear()
        self._startup_error = None
        self._running = True
        while self._running:
            self._stop_unfinished = False
            try:
                self._refuse_removed_dm_policy()
                await self.start()
                self._startup_error = None
                self._startup_event.set()
                backoff = 1.0
                async for msg in self.receive():
                    await self.queue_message(msg)
            except asyncio.CancelledError:
                if not self._startup_event.is_set():
                    self._startup_error = "startup cancelled"
                    self._startup_event.set()
                break
            except ChannelError as e:
                # Shown in the CLI's channel panel, which bypasses logging.
                self._startup_error = redact_secrets(str(e))
                self._startup_event.set()
                self._trace_event(
                    "channel_fatal_error",
                    error_type=type(e).__name__,
                )
                _logger.error(f"Channel {self.name} fatal error: {e}")
                self._running = False
                break
            except Exception as e:
                self._trace_event(
                    "channel_runtime_error",
                    error_type=type(e).__name__,
                )
                _logger.error(f"Channel {self.name} error: {e}")
            finally:
                # Preserve reconnect intent across stop()
                should_reconnect = self._running
                if not self._stop_unfinished:
                    try:
                        await self.stop()
                    except Exception:
                        pass
                self._running = should_reconnect

            if self._running:
                _logger.info(f"Reconnecting {self.name} in {backoff:.1f}s...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, max_backoff)

        if not self._startup_event.is_set():
            self._startup_error = "channel stopped before startup completed"
            self._startup_event.set()

    # ── Channel allow-list check ─────────────────────────────────────

    def is_channel_allowed(self, channel_id: str) -> bool:
        """Return ``True`` if *channel_id* is permitted by config.

        When the allow-list is empty or absent every channel is allowed.
        """
        allowed = getattr(self.config, "allowed_channels", None)
        return not allowed or str(channel_id) in allowed

    # ── Sender allow-list check ──────────────────────────────────────

    def is_allowed(self, sender: str) -> bool:
        """Check if *sender* is permitted by ``self.config.allowed_senders``.

        Returns ``True`` when the allow-list is empty / None (open access).
        Supports ``|``-separated composite IDs (e.g. ``"uid|gid"``).
        Subclasses with richer filtering (iMessage) may override.
        """
        config = getattr(self, "config", None)
        allowed = getattr(config, "allowed_senders", None) if config else None
        if not allowed:
            return True
        sender_str = str(sender)
        if sender_str in allowed:
            return True
        if "|" in sender_str:
            for part in sender_str.split("|"):
                if part and part in allowed:
                    return True
        return False


class ChannelError(Exception):
    """Base exception for channel-related errors."""

    pass
