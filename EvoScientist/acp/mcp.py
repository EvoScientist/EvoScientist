"""The editor's MCP servers, attached to a session on the background server.

The adapter sends each session's servers to the server (``PUT``), and holds a
streaming request open while the session lives; the server closes the set
shortly after that request drops, so no exit path leaves processes behind.
The first line of the held stream is the server's boot token: a new one means
the server restarted and lost the set, which is then sent again.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

# How long to wait before trying again after a hold failed; doubles on each
# failure in a row.
_RETRY_SECONDS = 1.0


def editor_servers(servers: list[Any]) -> list[dict[str, Any]]:
    """ACP ``McpServer`` entries as loader config: env and headers become
    dicts, and ``http`` is the streamable HTTP transport."""
    result = []
    for server in servers:
        data = server if isinstance(server, dict) else server.model_dump()
        entry: dict[str, Any] = {"name": data["name"]}
        if data.get("command"):
            entry |= {
                "transport": "stdio",
                "command": data["command"],
                "args": list(data.get("args") or []),
                "env": {e["name"]: e["value"] for e in data.get("env") or []},
            }
        else:
            entry |= {
                "transport": "sse" if data.get("type") == "sse" else "streamable_http",
                "url": data.get("url", ""),
                "headers": {h["name"]: h["value"] for h in data.get("headers") or []},
            }
        result.append(entry)
    return result


def _secret_headers(url: str) -> dict[str, str]:
    """Headers that prove this process is the server's own user."""
    from ..langgraph_dev.registration import secret_headers

    return secret_headers(url)


class SessionMCP:
    """One session's editor MCP servers on the server, kept attached."""

    def __init__(self, url: str, thread_id: str, servers: list[dict], cwd: str) -> None:
        self.url = url.rstrip("/")
        self.thread_id = thread_id
        self.servers = servers
        self.cwd = cwd
        self.statuses: dict[str, Any] = {}
        self.attached = asyncio.Event()
        self._boot: str | None = None
        self._task = asyncio.create_task(self._hold(), name=f"acp-mcp-{thread_id}")

    def _path(self, suffix: str = "") -> str:
        return f"{self.url}/api/threads/{self.thread_id}/mcp{suffix}"

    async def _attach(self, client: Any, headers: dict[str, str]) -> None:
        response = await client.put(
            self._path(),
            json={"servers": self.servers, "cwd": self.cwd},
            headers=headers,
            timeout=None,
        )
        response.raise_for_status()
        body = response.json()
        self.statuses = body.get("servers", {})
        self._boot = body.get("boot")
        self.attached.set()

    async def _hold(self) -> None:
        import httpx

        failures = 0
        headers: dict[str, str] | None = None
        while True:
            try:
                if headers is None:
                    headers = await asyncio.to_thread(_secret_headers, self.url)
                async with httpx.AsyncClient(trust_env=False) as client:
                    if self._boot is None:
                        await self._attach(client, headers)
                    async with client.stream(
                        "GET", self._path("/hold"), headers=headers, timeout=None
                    ) as response:
                        if response.status_code == 404:
                            # The server lost the set (it restarted): send it again.
                            self._boot = None
                            continue
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line.startswith("{"):
                                continue
                            if json.loads(line).get("boot") != self._boot:
                                self._boot = None
                                break
                # A hold ends after a few seconds: hold again at once.
                failures = 0
                continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failures += 1
                headers = None
                if not self.attached.is_set():
                    self.statuses = {
                        "the editor's MCP servers": {
                            "status": "failed",
                            "error": f"could not attach them ({exc})",
                        }
                    }
                    self.attached.set()  # a prompt must not wait forever
                logger.log(
                    logging.WARNING if failures == 1 else logging.DEBUG,
                    "Lost the hold on thread %s's MCP servers; holding again",
                    self.thread_id,
                    exc_info=True,
                )
                await asyncio.sleep(min(_RETRY_SECONDS * 2 ** (failures - 1), 30.0))

    def failures(self) -> list[str]:
        return [
            f"{name}: {status.get('error')}"
            for name, status in self.statuses.items()
            if status.get("status") != "connected"
        ]

    def stop(self) -> None:
        """Stop holding; the server closes the set after its grace period."""
        self._task.cancel()

    def reattach(self, url: str) -> None:
        """Attach again now: the server restarted, perhaps at another address,
        and has no set for this thread. A prompt waits on ``attached``."""
        self._task.cancel()
        self.url = url.rstrip("/")
        self._boot = None
        self.statuses = {}
        self.attached.clear()
        self._task = asyncio.create_task(self._hold(), name=f"acp-mcp-{self.thread_id}")

    async def close(self) -> None:
        """Close the set now (``session/close``)."""
        import httpx

        self.stop()
        try:
            headers = await asyncio.to_thread(_secret_headers, self.url)
            async with httpx.AsyncClient(trust_env=False) as client:
                await client.delete(self._path(), headers=headers, timeout=10)
        except Exception:
            logger.warning(
                "Could not close thread %s's MCP servers; the server closes them "
                "shortly",
                self.thread_id,
                exc_info=True,
            )
