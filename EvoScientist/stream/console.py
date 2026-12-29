"""Shared Rich ``console`` singleton, and the table that commands print.

Lives in its own lightweight module so that importing just the ``console``
from ``EvoScientist.stream`` does not pull in the heavy rendering/event
machinery (``stream.events`` → ``langchain_core.messages``).
"""

from __future__ import annotations

import os
import sys
from typing import Any

from rich.console import Console, RenderableType  # type: ignore[import-untyped]
from rich.table import Table  # type: ignore[import-untyped]
from rich.text import Text  # type: ignore[import-untyped]

console = Console(
    legacy_windows=(sys.platform == "win32"),
    no_color=os.getenv("NO_COLOR") is not None,
    emoji=False,  # Rich would turn a ":key:" in a message into an emoji.
)


class PlainTable(Table):
    """A table that shows a string as it is: Rich would read "[a-z]" as markup."""

    def add_row(self, *cells: RenderableType | None, **kwargs: Any) -> None:
        super().add_row(
            *(Text(cell) if isinstance(cell, str) else cell for cell in cells), **kwargs
        )
