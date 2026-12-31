"""Shared standalone runner for channel servers.

Provides the channel-agnostic agent loop that any channel can use to
run headless — consuming inbound messages from the bus, streaming
agent events, and dispatching outbound replies.

Usage from a channel's ``main()``::

    from EvoScientist.channels.standalone import run_standalone

    channel = SomeChannel(config)
    bus = MessageBus()
    run_standalone(channel, bus, use_agent=True, send_thinking=True)
"""

import asyncio
import copy
import logging
import signal
import threading
from typing import TYPE_CHECKING, Any

from ..paths import Workspace
from .base import Channel
from .bus import MessageBus
from .bus.events import OutboundMessage
from .consumer import InboundConsumer
from .debug import emit_debug_event

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

logger = logging.getLogger(__name__)


async def _create_standalone_agent(
    workspace: Workspace,
    config: Any = None,
    backend: str | None = None,
    graph_gateway: Any = None,
) -> "CompiledStateGraph | None":
    """Construct the synchronous agent without blocking the channel loop.

    ``None`` when *graph_gateway* executes on the langgraph server.
    """
    from ..cli.agent import _load_agent

    if config is None or backend == "langgraph_server":
        agent = await asyncio.to_thread(
            _load_agent, workspace=workspace, graph_gateway=graph_gateway
        )
    else:
        config = copy.copy(config)
        config.enable_async_subagents = False
        agent = await asyncio.to_thread(
            _load_agent, workspace=workspace, config=config, graph_gateway=graph_gateway
        )
    from ..gateway.types import runs_in_process

    if config is None or not runs_in_process(graph_gateway):
        return agent
    # The turns run here (also when the server backend fell back to this
    # process): this runner's own sandbox, logged only when off.
    from ..backends import session_sandbox_state
    from ..paths import SessionDirs
    from ..sandbox.message import view

    state = session_sandbox_state(
        SessionDirs(workspace), dangerous=getattr(config, "dangerous_mode", False)
    )
    if not state.on:
        logger.warning(view(state).message)
    return agent


def _channel_trace_enabled(channel: Channel) -> bool:
    """Check if debug tracing is enabled on the channel."""
    try:
        return channel.is_debug_trace_enabled()
    except Exception:
        return False


async def _deliver_outbound(channel: Channel, msg: OutboundMessage) -> None:
    """Deliver an outbound message, including any media attachments."""
    if msg.content:
        sent = await channel.send(msg)
        if not sent:
            raise RuntimeError("send() returned False")
    for media_path in msg.media:
        media_ok = await channel.send_media(
            recipient=msg.chat_id,
            file_path=media_path,
            metadata=msg.metadata,
        )
        if not media_ok:
            raise RuntimeError(f"send_media() returned False for {media_path}")


async def standalone_outbound_dispatcher(
    bus: MessageBus,
    channel: Channel,
) -> None:
    """Consume outbound messages from the bus and send via channel."""
    while True:
        try:
            msg: OutboundMessage = await asyncio.wait_for(
                bus.consume_outbound(),
                timeout=1.0,
            )
        except TimeoutError:
            continue
        except asyncio.CancelledError:
            break

        try:
            await _deliver_outbound(channel, msg)
        except Exception as e:
            emit_debug_event(
                logger,
                "standalone_dispatch_error",
                channel=channel.name,
                enabled=_channel_trace_enabled(channel),
                recipient=msg.recipient,
                error=str(e),
            )
            logger.error(f"Error sending outbound: {e}")


async def _async_main(
    channel: Channel,
    bus: MessageBus,
    use_agent: bool,
    send_thinking: bool,
    config: Any = None,
    backend: str | None = None,
    *,
    workspace: Workspace,
) -> bool:
    """Async entry point — gather channel, dispatcher and optional consumer.

    Returns ``True`` when the channel worker stopped on its own.
    """
    from .channel_manager import ChannelManager

    channel.set_bus(bus)
    channel.set_media_dir(workspace.media_dir)
    if send_thinking:
        channel.send_thinking = True

    # Create a lightweight manager for the consumer to use
    manager = ChannelManager(bus, media_dir=workspace.media_dir)
    manager._channels[channel.name] = channel

    await manager.start_health()

    # Bound into the consumer task's context so blocking sync tools (shell)
    # see it via current_cancel_event() — the same mechanism serve's
    # run_streaming uses. Set on shutdown so in-flight tool subprocesses die
    # and asyncio.run's executor join cannot hang. Only takes effect when
    # the agent runs in-process with the `local` backend.
    turn_cancel = threading.Event()

    tasks = [channel.run()]

    dispatcher = standalone_outbound_dispatcher(bus, channel)
    tasks.append(dispatcher)

    consumer: InboundConsumer | None = None
    if use_agent:
        from ..gateway import create_runtime_gateways_for_config
        from ..gateway.runtime import sandbox_dangerous_mode
        from ..gateway.types import runs_in_process

        runtime_gateways = create_runtime_gateways_for_config(config, backend=backend)
        builds = runs_in_process(runtime_gateways.graph_gateway)
        if builds:
            logger.info("Loading EvoScientist agent...")
        # Agent construction performs synchronous MCP discovery through the
        # owned-runtime bridge.  Keep it off this already-running channel loop
        # (and avoid blocking channel health/startup work while it loads).
        agent = await _create_standalone_agent(
            workspace, config, backend, runtime_gateways.graph_gateway
        )
        if builds:
            logger.info("Agent loaded")

        consumer = InboundConsumer(
            bus=bus,
            manager=manager,
            agent=agent,
            thread_id="",
            workspace=workspace,
            graph_gateway=runtime_gateways.graph_gateway,
            send_thinking=send_thinking,
            dangerous=sandbox_dangerous_mode(runtime_gateways.graph_gateway, config),
        )
        manager.register_health_provider("consumer", lambda: consumer.metrics)

        async def _run_consumer() -> None:
            from ..cancellation import bind_cancel_event

            with bind_cancel_event(turn_cancel):
                await consumer.run()

        tasks.append(_run_consumer())
        if send_thinking:
            logger.info("Thinking messages enabled")

    # Wrap the coroutines in Task objects once, after agent init (so the
    # channel still only starts when the agent is ready) and before the
    # signal handlers go in. Everything below operates on `workers`.
    workers: list[asyncio.Task] = [asyncio.create_task(coro) for coro in tasks]

    async def _graceful_shutdown() -> None:
        """Graceful shutdown: drain consumer, flush outbound, stop channel."""
        logger.info("Graceful shutdown initiated...")
        turn_cancel.set()
        try:
            if consumer is not None:
                from ..backends import cancel_active_shell_processes

                cancel_active_shell_processes(turn_cancel)
                await consumer.stop()
            # Drain outbound queue before stopping the channel
            drained = 0
            while True:
                try:
                    msg = bus.outbound.get_nowait()
                except asyncio.QueueEmpty:
                    break
                try:
                    await asyncio.wait_for(_deliver_outbound(channel, msg), timeout=5.0)
                    if msg.content or msg.media:
                        drained += 1
                except Exception:
                    pass
            if drained:
                logger.info(f"Outbound drain: {drained} sent")
            channel._running = False
            await channel.stop()
            await manager.stop_health()
        except Exception:
            # A failing stop step must never skip worker cancellation — that
            # path leaves the first gather waiting forever (hung process).
            logger.exception("Graceful shutdown failed")
        finally:
            for t in workers:
                t.cancel()

    loop = asyncio.get_running_loop()
    shutdown_task: asyncio.Task[None] | None = None
    channel_exited = False

    def _request_shutdown() -> None:
        nonlocal shutdown_task
        if shutdown_task is None:
            shutdown_task = asyncio.create_task(_graceful_shutdown())
            return
        # A signal during shutdown forces the exit: cancel the graceful path, whose
        # `finally` then cancels the workers. Deferred one step so a task
        # created by a signal handled in the same loop pass enters its `try`.
        logger.warning("Signal received during shutdown, forcing exit")
        loop.call_soon(shutdown_task.cancel)

    owner = asyncio.current_task()

    def _channel_finished(_worker: asyncio.Task[None]) -> None:
        nonlocal channel_exited
        # Worker completion is not a second signal, and outer cancellation
        # must not start another shutdown task while the runner is exiting.
        if shutdown_task is None and not owner.cancelling():
            channel_exited = True
            logger.error("Channel %s stopped; shutting down", channel.name)
            _request_shutdown()

    workers[0].add_done_callback(_channel_finished)

    # Windows event loops have no add_signal_handler. A plain handler runs on
    # the main thread between bytecodes and hands the request to the loop; it
    # is removed on the way out so a later Ctrl+C never reaches a closed loop.
    previous_handlers: dict[int, Any] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_shutdown)
        except NotImplementedError:
            previous_handlers[sig] = signal.signal(
                sig, lambda *_: loop.call_soon_threadsafe(_request_shutdown)
            )

    try:
        await asyncio.gather(*workers, return_exceptions=True)
        if shutdown_task is not None:
            await asyncio.gather(shutdown_task, return_exceptions=True)
    finally:
        for sig, previous in previous_handlers.items():
            if previous is not None:
                signal.signal(sig, previous)
        if consumer is not None:
            # A forced exit leaves the consumer's turns running; settle them.
            current = asyncio.current_task()
            leftover = [t for t in asyncio.all_tasks() if t is not current]
            for t in leftover:
                t.cancel()
            await asyncio.gather(*leftover, return_exceptions=True)
    return channel_exited


def _ensure_standalone_dev_server(
    config: Any, *, workspace_dir: str, backend: str | None = None
) -> None:
    """Spawn the langgraph dev server for a server-backed standalone runner.

    Spawns the same dev server serve uses so a headless channel running on the
    ``langgraph_server`` gateway backend has a live dev server for execution,
    async sub-agents, and memory workers — the one production surface that never
    spawned it before. On the default ``local`` backend this is a no-op, unless
    Anthropic uses OAuth: its ccproxy runs in the server. Runs headless: no
    console/typer UI, progress goes to the log.

    Called synchronously before the asyncio loop starts (like serve), so the
    cold-start poll never blocks the channel event loop. A server this runner
    cannot use (:class:`ServerUnusableError`, also when it could not start
    its ccproxy) is logged as one error line and stops startup with exit code
    1; any other start failure does not raise here — ``ensure_server`` leaves
    the dev server unavailable, and ``create_runtime_gateways_for_config``
    then falls back to the in-process gateway for the run. serve's config-drift
    hint is not mirrored here (no console); the server reconciles the project's
    AutoSkills schedule as it registers it.
    """
    from ..ccproxy_manager import uses_oauth

    # With Anthropic's OAuth the runner's own agent needs the server's ccproxy.
    if backend != "langgraph_server" and not uses_oauth(config):
        return

    from ..langgraph_dev import manager
    from ..langgraph_dev.registration import (
        ServerUnusableError,
        exposure_messages,
        sandbox_off,
    )
    from ..paths import ensure_dirs

    ensure_dirs()
    logger.info("Starting background agent server (langgraph dev)...")
    try:
        manager.ensure_server(config, workspace_dir=workspace_dir, backend=backend)
    except ServerUnusableError as exc:
        logger.error("Cannot start the standalone channel: %s", exc)
        raise SystemExit(1) from exc
    # The server serves every project: a public bind or tunnel exposes this
    # one too.
    for message in exposure_messages(manager.SERVER_EXPOSURE):
        logger.warning(message)
    # The runner's turns run in the server: its sandbox is theirs.
    if backend == "langgraph_server" and (off := sandbox_off(manager.SERVER_EXPOSURE)):
        logger.warning(off.message)


def run_standalone(
    channel: Channel,
    bus: MessageBus,
    *,
    use_agent: bool = False,
    send_thinking: bool = False,
) -> None:
    """Synchronous entry point that spins up the standalone runner.

    Parameters
    ----------
    channel:
        A fully-configured :class:`Channel` instance.
    bus:
        The :class:`MessageBus` shared with *channel*.
    use_agent:
        When ``True``, load the EvoScientist agent and process inbound
        messages through it.
    send_thinking:
        When ``True`` **and** *use_agent* is set, forward intermediate
        thinking messages to the channel.

    Raises
    ------
    SystemExit
        Exit status 1 if the channel stops on its own (for example, a fatal
        start error). A signal-initiated shutdown returns normally.
    """
    from ..paths import process_workspace

    # Keep channel credentials out of HTTP request logs.
    from .logging_caps import quiet_credential_url_loggers, redact_root_handlers

    quiet_credential_url_loggers()
    redact_root_handlers()

    config = None
    backend = None
    if use_agent:
        from ..config import (
            GatewaySurface,
            get_effective_config,
            resolve_gateway_backend,
        )
        from ..langgraph_dev.registration import (
            ServerUnusableError,
            prepare_workdir,
        )
        from ..paths import start_workspace_path

        config = get_effective_config()
        if getattr(config, "openai_auth_mode", "api_key") == "oauth":
            # Nobody is at a terminal here, so there is no sign-in to offer.
            from ..llm import chatgpt_oauth

            state = chatgpt_oauth.status()
            if not state.signed_in:
                if state.problem:
                    logger.error("ChatGPT: %s", state.problem)
                logger.error("%s", chatgpt_oauth.SIGN_IN_HINT)
                raise SystemExit(1)
        from ..ccproxy_manager import use_server_ccproxy

        use_server_ccproxy(config)
        backend = resolve_gateway_backend(config, GatewaySurface.STANDALONE)
        # The agent serves ``default_workdir``, else the current directory.
        ws_path = start_workspace_path(default_workdir=config.default_workdir)
        try:
            prepare_workdir(ws_path)
        except ServerUnusableError as exc:
            logger.error("%s", exc)
            raise SystemExit(1) from exc
        workspace = Workspace(ws_path)
        _ensure_standalone_dev_server(
            config, workspace_dir=str(workspace.root), backend=backend
        )
    else:
        # Without an agent there is no config to read; attachments go to the
        # process workspace's ``media`` folder.
        workspace = process_workspace()
    if asyncio.run(
        _async_main(
            channel,
            bus,
            use_agent,
            send_thinking,
            config,
            backend,
            workspace=workspace,
        )
    ):
        raise SystemExit(1)
