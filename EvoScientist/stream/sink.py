"""Session-owned event sink.

A single sink instance, created and owned by a frontend or local stream run,
that renders model-fallback notices. It is injected into the agent's
middleware, whose hooks fire on worker threads, so the display callback is
guarded by a lock (see the threading contract in
:mod:`EvoScientist.middleware.events`).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from .console import console

logger = logging.getLogger(__name__)


class SessionEventSink:
    """Model-fallback renderer for a session.

    Args:
        fallback_display: Optional ``(text, style)`` callback the frontend
            supplies to render a model-fallback notice (Rich: ``console.print``;
            TUI: append a system message). ``None`` renders to the shared
            Rich console.
    """

    def __init__(
        self, fallback_display: Callable[[str, str], None] | None = None
    ) -> None:
        self._lock = threading.Lock()
        self._fallback_display = fallback_display

    def set_fallback_display(
        self, fallback_display: Callable[[str, str], None] | None
    ) -> None:
        """(Re)bind the fallback-notice display sink.

        Frontends whose display target only exists after construction (the TUI
        binds its ``_append_system`` on mount, clears it on exit) use this
        instead of the constructor argument.
        """
        with self._lock:
            self._fallback_display = fallback_display

    def _display_fallback(self, text: str, style: str) -> None:
        with self._lock:
            fallback_display = self._fallback_display
        if fallback_display is None:
            console.print(text, style=style)
            return
        try:
            fallback_display(text, style)
        except Exception:
            logger.warning("Fallback display callback failed", exc_info=True)
            console.print(text, style=style)

    def emit_fallback_notice(self, text: str, style: str = "yellow") -> None:
        """Render a fallback lifecycle line verbatim."""
        self._display_fallback(text, style)

    def emit_notice(self, text: str, style: str = "yellow") -> None:
        """Render a gateway notice verbatim, where fallback lines are shown."""
        self._display_fallback(text, style)
