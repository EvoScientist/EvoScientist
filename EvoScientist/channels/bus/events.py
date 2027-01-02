"""Event types for the message bus."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from functools import cached_property
from typing import Any

from ..interaction import current_message_label, is_slash_command


@dataclass
class InboundMessage:
    """Message received from a chat channel.

    Carries enough context for the bus to route and for the agent
    to build a session: which channel, who sent it, which chat.
    """

    channel: str
    sender_id: str
    chat_id: str
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    message_id: str = ""
    media: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    is_group: bool = False
    was_mentioned: bool = True
    group_history: Callable[[], str] | None = field(
        default=None, repr=False, compare=False
    )

    @cached_property
    def agent_content(self) -> str:
        """Attach context once, reusing the same prompt on a busy-thread retry."""
        if is_slash_command(self.content):
            return self.content
        content = self.content
        if self.metadata.get("backend") == "email":
            subject = self.metadata.get("subject", "")
            header = f"[邮件] 主题: {subject}" if subject else ""
            if header and not content.startswith(header):
                content = f"{header}\n\n{content}" if content else header
        if self.group_history:
            history = self.group_history()
            if history:
                if not content:
                    return history
                label = current_message_label(self.sender_id)
                return f"{history}\n\n{label}\n{content}"
        return content

    @property
    def sender(self) -> str:
        """Alias for ``sender_id``."""
        return self.sender_id

    @property
    def session_key(self) -> str:
        """Unique key for session identification: ``channel:chat_id``."""
        return f"{self.channel}:{self.chat_id}"


@dataclass
class OutboundMessage:
    """Message to send to a chat channel."""

    channel: str
    chat_id: str
    content: str
    reply_to: str | None = None
    media: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    failure_notice: str | None = None

    @property
    def recipient(self) -> str:
        """Alias for ``chat_id``."""
        return self.chat_id
