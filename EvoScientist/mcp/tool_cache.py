"""The MCP tools of one configuration, kept per server so that a server that
failed to load can be tried again on its own."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from functools import partial
from time import monotonic
from typing import Any

from ..runtime import AsyncRuntime, AsyncRuntimeClosedError
from . import client

logger = logging.getLogger(__name__)

# Seconds from a failed attempt to the next: doubled each time, up to the longest.
_FIRST_WAIT = 30
_LONGEST_WAIT = 300

# Nobody waits for a retry, so a stdio server gets the time that a large first
# package download or a browser sign-in takes. If that is not enough, the next
# attempt is far off: each one may open another sign-in page.
_STDIO_RETRY_TIMEOUT = 300
_WAIT_AFTER_TIMEOUT = 3600


class ToolCache:
    """What :func:`client.load_server_tools` returned for *config*, and the
    retries of the servers that failed."""

    # One for all caches, replaced whenever new graphs would get other tools.
    version = object()

    def __init__(
        self, config: dict[str, Any], loaded: dict[str, list | Exception]
    ) -> None:
        # None once another configuration is in force: the next build loads anew.
        self.config: dict[str, Any] | None = config
        self._lock = threading.RLock()
        self._tools: dict[str, list] = {}
        # Failed server -> when it is due again, and the wait if it fails then too.
        self._failed: dict[str, tuple[float, float]] = {}
        self._retries = AsyncRuntime(thread_name="evosci-mcp-retries")
        self._slots = asyncio.Semaphore(client._MAX_CONCURRENT_CONNECTIONS)
        # Nothing loaded: the load failed as a whole.
        for name in loaded or config:
            self._keep(name, loaded.get(name), _FIRST_WAIT)

    def _keep(self, name: str, result: list | Exception | None, wait: float) -> None:
        with self._lock:
            if isinstance(result, list):
                self._tools[name] = result
            else:
                # It keeps its place: the order of the agents decides which of
                # two tools with the same name is used.
                self._tools[name] = []
                next_wait = min(2 * wait, _LONGEST_WAIT)
                self._failed[name] = (monotonic() + wait, next_wait)

    def by_agent(self, config: dict[str, Any]) -> dict[str, list]:
        """The loaded tools by target agent, in new lists and the order of *config*."""
        with self._lock:
            return client._route_tools(config, self._tools)

    def retry_due(self) -> None:
        """Retry each failed server whose wait is over, in the background."""
        if self.config is None:
            return
        with self._lock:
            now = monotonic()
            for name, (due, wait) in list(self._failed.items()):
                if due > now:
                    continue
                del self._failed[name]
                retry = partial(self._retry, name, wait)
                try:
                    self._retries.spawn(retry, name=name)
                except AsyncRuntimeClosedError:
                    return  # the server stops, or another configuration took over
                except Exception as exc:  # no thread
                    logger.warning("MCP server %r: retry failed: %s", name, exc)
                    self._keep(name, exc, wait)

    async def _retry(self, name: str, wait: float) -> None:
        result = None
        async with self._slots:
            try:
                config = await asyncio.to_thread(client.load_mcp_config)
                if config != self.config:  # an edit, or a ${VAR} saved since
                    self.retire()
                    return
                stdio = config[name].get("transport") == "stdio"
                loaded = await client._load_tools(
                    {name: config[name]},
                    timeout=_STDIO_RETRY_TIMEOUT if stdio else None,
                )
                result = loaded.get(name, [])  # none if its transport is unknown
                if stdio and isinstance(result, client.DiscoveryTimeout):
                    wait = _WAIT_AFTER_TIMEOUT
            except Exception as exc:
                logger.warning("MCP server %r: retry failed: %s", name, exc)
        self._keep(name, result, wait)
        if isinstance(result, list):
            ToolCache.version = object()

    def retire(self) -> None:
        """Another configuration is in force: have new graphs built for it."""
        self.config = None
        ToolCache.version = object()

    def close(self, timeout: float = 3) -> None:
        """End the running retries and the servers they started.

        The default is long enough for a server that ignores SIGTERM: it is
        killed after 2 s.
        """
        with contextlib.suppress(TimeoutError):
            self._retries.close(timeout=timeout)
