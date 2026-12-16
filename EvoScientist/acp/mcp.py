"""The editor's MCP servers, attached to a session on the background server.

The adapter sends each session's servers to the server (``PUT``) and renews
them while the session lives; the server closes a set that is no longer
renewed, so no exit path leaves processes behind. A renewal that finds no set,
as after a restart, sends it again.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)

# A third of the server's lease (``session_sets.LEASE_SECONDS``).
_RENEW_SECONDS = 10.0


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


def _address() -> str:
    """Asked for each request: a server started again may have another one."""
    from ..langgraph_dev.sdk import configured_langgraph_dev_url

    return configured_langgraph_dev_url().rstrip("/")


class SessionMCP:
    """One session's editor MCP servers on the server, kept attached."""

    def __init__(self, thread_id: str, servers: list[dict], cwd: str) -> None:
        self.thread_id = thread_id
        self.servers = servers
        self.cwd = cwd
        # Each server's status at the last answer.
        self._statuses: dict[str, Any] = {}
        # The failed ones a prompt has shown.
        self._told: set[str] = set()
        # The address of the server that has the set.
        self._attached = ""
        # The headers for it, from when it was last verified.
        self._headers: dict[str, str] = {}
        self._lock = asyncio.Lock()
        self._renewals: set[asyncio.Task] = set()
        self._task = asyncio.create_task(self._keep(), name=f"acp-mcp-{thread_id}")

    async def _keep(self) -> None:
        while True:
            await self.ready()
            await asyncio.sleep(_RENEW_SECONDS)

    async def ready(self) -> None:
        """Renew the set, attaching it when the server has none. A prompt waits
        here; one that is cancelled leaves the attach running."""
        renewal = asyncio.create_task(self._renew())
        self._renewals.add(renewal)
        renewal.add_done_callback(self._renewals.discard)
        await asyncio.shield(renewal)

    async def _renew(self) -> None:
        # One at a time. One that waited still asks: the server may have
        # restarted under the one before it.
        async with self._lock:
            url = _address()
            try:
                if self._attached == url:
                    response = await self._send(url, "POST", "/renew", timeout=10)
                    if response.status_code != 404:
                        response.raise_for_status()
                        self._note(response.json()["servers"])
                        return
                    self._attached = ""
                # Each server has its own limit there.
                response = await self._send(
                    url,
                    "PUT",
                    json={"servers": self.servers, "cwd": self.cwd},
                    timeout=None,
                )
                response.raise_for_status()
                self._note(response.json()["servers"])
                self._attached = url
            except Exception as exc:
                self._headers = {}
                error = f"could not attach them ({exc})"
                statuses = {
                    "the editor's MCP servers": {"status": "failed", "error": error}
                }
                if self._attached == url or statuses == self._statuses:
                    logger.debug(
                        "Renewing %s's MCP servers", self.thread_id, exc_info=True
                    )
                    return
                self._note(statuses)
                logger.warning(
                    "Could not attach thread %s's MCP servers",
                    self.thread_id,
                    exc_info=True,
                )

    async def _send(
        self, url: str, method: str, suffix: str = "", **kwargs: Any
    ) -> Any:
        import httpx

        from ..langgraph_dev.registration import secret_headers

        # Only a renewal trusts the server it talked to seconds ago.
        if method != "POST" or not self._headers:
            self._headers = await asyncio.to_thread(secret_headers, url)
        async with httpx.AsyncClient(trust_env=False) as client:
            return await client.request(
                method,
                f"{url}/api/threads/{self.thread_id}/mcp{suffix}",
                headers=self._headers,
                **kwargs,
            )

    def _note(self, statuses: dict[str, Any]) -> None:
        self._statuses = statuses
        self._told &= self._failed().keys()  # one that came back can fail again

    def _failed(self) -> dict[str, str]:
        return {
            name: status["error"]
            for name, status in self._statuses.items()
            if status["status"] != "connected"
        }

    def new_failures(self) -> list[str]:
        """What is not connected and was not returned here before."""
        failed = self._failed()
        told, self._told = self._told, set(failed)
        return [f"{name}: {failed[name]}" for name in failed if name not in told]

    def stop(self) -> None:
        """Stop renewing; the server closes the set when its lease is over."""
        for task in (self._task, *self._renewals):
            task.cancel()

    async def close(self) -> None:
        """Close the set now (``session/close``)."""
        self.stop()
        try:
            (await self._send(_address(), "DELETE", timeout=10)).raise_for_status()
        except Exception:
            logger.warning(
                "Could not close thread %s's MCP servers; the server closes them "
                "shortly",
                self.thread_id,
                exc_info=True,
            )
