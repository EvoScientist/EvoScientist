"""Shared constants and utilities for CLI and TUI modules."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..paths import SessionDirs


def _agent_name() -> str:
    # Deferred import: ``sessions`` pulls in langgraph/aiosqlite (~300 ms)
    # and is only needed when ``build_metadata`` is actually called.
    from ..sessions import AGENT_NAME

    return AGENT_NAME


# Dangerous-mode warning banner — shared by Rich CLI, Textual TUI, and serve so
# the wording never drifts. Label is rendered white-on-red, message in red.
DANGEROUS_BANNER_LABEL = "DANGEROUS MODE"
DANGEROUS_BANNER_MESSAGE = (
    "Real-filesystem access • the agent can read/write/delete anywhere."
)

WELCOME_SLOGANS = [
    "Ready for vibe research? What do you want cooking?",
    "Science doesn't sleep. Neither do your sub-agents.",
    "From hypothesis to paper — let's cook.",
    "Your research kitchen is ready. What's on the menu?",
    "Experiments don't run themselves. Oh wait — they do now.",
    "Drop a question. We'll bring the citations.",
    "Vibe first. Discovery follows.",
    "What breakthrough are we cooking today?",
    "Harness the vibe. Start the research.",
    "Ideas in. Discoveries out.",
]

# ASCII art logo — shared by both Rich CLI and Textual TUI banners.
LOGO_LINES = (
    r" ███████╗ ██╗   ██╗  ██████╗  ███████╗  ██████╗ ██╗ ███████╗ ███╗   ██╗ ████████╗ ██╗ ███████╗ ████████╗",
    r" ██╔════╝ ██║   ██║ ██╔═══██╗ ██╔════╝ ██╔════╝ ██║ ██╔════╝ ████╗  ██║ ╚══██╔══╝ ██║ ██╔════╝ ╚══██╔══╝",
    r" █████╗   ██║   ██║ ██║   ██║ ███████╗ ██║      ██║ █████╗   ██╔██╗ ██║    ██║    ██║ ███████╗    ██║   ",
    r" ██╔══╝   ╚██╗ ██╔╝ ██║   ██║ ╚════██║ ██║      ██║ ██╔══╝   ██║╚██╗██║    ██║    ██║ ╚════██║    ██║   ",
    r" ███████╗  ╚████╔╝  ╚██████╔╝ ███████║ ╚██████╗ ██║ ███████╗ ██║ ╚████║    ██║    ██║ ███████║    ██║   ",
    r" ╚══════╝   ╚═══╝    ╚═════╝  ╚══════╝  ╚═════╝ ╚═╝ ╚══════╝ ╚═╝  ╚═══╝    ╚═╝    ╚═╝ ╚══════╝    ╚═╝   ",
)

# Blue gradient: deep navy -> royal blue -> sky blue -> cyan
LOGO_GRADIENT = ["#1a237e", "#1565c0", "#1e88e5", "#42a5f5", "#64b5f6", "#90caf9"]


def is_key_error(exc: Exception) -> bool:
    """Whether an error is about an API key, missing or refused."""
    from ..llm.errors import ProviderStreamError

    # Ollama's 401 stays a raw error: it asks for a sign-in, not for a key.
    if isinstance(exc, ProviderStreamError) and exc.status_code == 401:
        return True
    # The background server passes on only the text.
    text = str(exc).lower()
    signs = ("authentication", "api_key", "error code: 401")
    return any(sign in text for sign in signs)


def build_metadata(dirs: SessionDirs, model: str | None) -> dict:
    """Build metadata dict for LangGraph checkpoint persistence.

    ``workspace_dir`` is the workspace root; ``run_dir`` is added only for a
    ``--mode=run`` session.
    """
    return {
        "agent_name": _agent_name(),
        "updated_at": datetime.now(UTC).isoformat(),
        **dirs.metadata(),
        "model": model or "",
    }
