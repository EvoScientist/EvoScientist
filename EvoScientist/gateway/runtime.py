from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from langgraph_sdk.client import LangGraphClient

from ..langgraph_dev.sdk import get_langgraph_async_client
from .composite import CompositeGraphGateway
from .local import LocalGraphGateway, LocalThreadStore
from .server import (
    DEFAULT_GRAPH_ID,
    LangGraphServerGateway,
    LangGraphServerThreadStore,
)
from .types import GraphGateway, ThreadStore, runs_in_process

if TYPE_CHECKING:
    from ..middleware.events import SessionEvents
    from ..runtime import AsyncRuntime

logger = logging.getLogger(__name__)

RuntimeGatewayBackend = Literal["local", "langgraph_server"]


@dataclass(frozen=True, slots=True)
class RuntimeGateways:
    """Gateway handles for one CLI/TUI/serve runtime."""

    thread_store: ThreadStore
    graph_gateway: GraphGateway


def create_runtime_gateways(
    *,
    backend: RuntimeGatewayBackend = "local",
    read_backend: RuntimeGatewayBackend | None = None,
    base_url: str | None = None,
    graph_id: str = DEFAULT_GRAPH_ID,
    headers: dict[str, str] | None = None,
    langgraph_client: LangGraphClient | None = None,
    events: SessionEvents | None = None,
    async_runtime: AsyncRuntime | None = None,
) -> RuntimeGateways:
    """Create gateway handles for CLI/TUI/serve execution.

    ``events`` is the frontend event sink; it is attached to the local gateway
    so the streaming path shares the same sink instance the frontend injects
    into the agent's middleware. On the server backend it is the delivery
    point for middleware events mirrored over the run's ``custom`` stream
    channel.

    ``read_backend`` splits reads from execution (Stage 4 of #432): when it is
    ``None`` or equal to ``backend`` the gateway is a single uniform backend (the
    original behavior, byte-identical for existing callers). The only supported
    split is ``read_backend="local"`` with ``backend="langgraph_server"``, which
    reads threads from the local SQLite store and executes on the langgraph
    server via :class:`CompositeGraphGateway`; ``thread_store`` stays the local
    store so catalog consumers enumerate locally.
    """
    if read_backend is not None and read_backend != backend:
        if not (read_backend == "local" and backend == "langgraph_server"):
            raise ValueError(
                "Unsupported read/execute backend split: "
                f"read={read_backend!r}, execute={backend!r}"
            )
        if base_url is None and langgraph_client is None:
            raise ValueError("base_url is required for langgraph_server gateways")
        local_thread_store = LocalThreadStore()
        server_thread_store = LangGraphServerThreadStore(
            client=langgraph_client
            if langgraph_client is not None
            else get_langgraph_async_client(url=base_url, headers=headers or {}),
            graph_id=graph_id,
        )
        return RuntimeGateways(
            thread_store=local_thread_store,
            graph_gateway=CompositeGraphGateway(
                read=LocalGraphGateway(thread_store=local_thread_store, events=None),
                execute=LangGraphServerGateway(
                    server_thread_store,
                    graph_id=graph_id,
                    events=events,
                ),
            ),
        )

    if backend == "langgraph_server":
        if base_url is None and langgraph_client is None:
            raise ValueError("base_url is required for langgraph_server gateways")
        server_thread_store = LangGraphServerThreadStore(
            client=langgraph_client
            if langgraph_client is not None
            else get_langgraph_async_client(url=base_url, headers=headers or {}),
            graph_id=graph_id,
        )

        return RuntimeGateways(
            thread_store=server_thread_store,
            graph_gateway=LangGraphServerGateway(
                server_thread_store,
                graph_id=graph_id,
                events=events,
            ),
        )

    if backend != "local":
        raise ValueError(f"Unsupported runtime gateway backend: {backend}")

    local_thread_store = LocalThreadStore()

    return RuntimeGateways(
        thread_store=local_thread_store,
        graph_gateway=LocalGraphGateway(
            thread_store=local_thread_store,
            events=events,
            async_runtime=async_runtime,
        ),
    )


def create_runtime_gateways_for_config(
    config: Any,
    *,
    backend: RuntimeGatewayBackend | None = None,
    events: SessionEvents | None = None,
    async_runtime: AsyncRuntime | None = None,
) -> RuntimeGateways:
    """Build runtime gateways for a surface's resolved gateway backend.

    ``backend`` is the surface's effective backend, resolved once at the
    surface's entry point via
    :func:`EvoScientist.config.resolve_gateway_backend` and threaded down (the
    same value the surface passed to ``ensure_server``). When ``None``,
    falls back to the global ``config.gateway_backend`` — the pre-per-surface
    behavior, kept for callers that do not resolve a surface (and tests).

    ``local`` (the default) returns the in-process gateway unchanged.
    ``langgraph_server`` keeps reads on the local SQLite store while routing
    execution to the running langgraph dev server, via
    :class:`CompositeGraphGateway` (the Stage 4 read-path strategy of #432). The
    dev server must already be ensured — surfaces call ``ensure_server``
    before this. Shared by every surface's cutover so the flag wiring lives in
    one place; the base URL and auth headers come from the effective config via
    ``configured_langgraph_dev_url`` / ``langgraph_dev_headers``, matching every
    other dev-server client in the repo (``gateway/local.py``,
    ``gateway/background_runs.py``).
    """
    if backend is None:
        backend = getattr(config, "gateway_backend", "local")
    if backend == "langgraph_server":
        from ..langgraph_dev.manager import is_async_subagents_available
        from ..langgraph_dev.sdk import (
            configured_langgraph_dev_url,
            langgraph_dev_headers,
        )

        # The server backend has no server to execute against unless the dev
        # server actually came up. Surfaces call ``ensure_server`` before
        # this, which soft-fails (warns, leaves ``_ASYNC_SUBAGENTS_AVAILABLE``
        # False) when the port is held or the subprocess dies. Without this
        # guard the composite would be built against a dead URL and the first
        # ``create_thread`` at startup would raise a raw traceback. Fall back to
        # the in-process gateway instead — the same degraded-but-working mode
        # the manager's own warning already promises.
        if not is_async_subagents_available():
            logger.warning(
                "langgraph dev is not available; using the in-process gateway "
                "for this session instead of the langgraph_server backend."
            )
            return create_runtime_gateways(
                events=events,
                async_runtime=async_runtime,
            )

        return create_runtime_gateways(
            backend="langgraph_server",
            read_backend="local",
            base_url=configured_langgraph_dev_url(),
            headers=langgraph_dev_headers(),
            events=events,
        )
    return create_runtime_gateways(
        events=events,
        async_runtime=async_runtime,
    )


def sandbox_dangerous_mode(graph_gateway: GraphGateway, config: Any) -> bool:
    """Whether the sandbox running this session's turns is in dangerous mode.

    Only an in-process agent is built from this session's captured *config*.
    An unknown config never grants host access: reading current config.yaml
    could disagree with the already-built sandbox. Turns on the langgraph
    server run in the server's sandbox, which keeps its launch mode, and this
    session cannot tell what that is (``--dangerous`` never reaches it, and
    config.yaml may have changed since). So for any gateway that does not
    execute in process the answer is ``False``: file tool paths are then read
    the confined way, never as host paths.
    """
    if not runs_in_process(graph_gateway):
        return False
    return config is not None and bool(config.dangerous_mode)
