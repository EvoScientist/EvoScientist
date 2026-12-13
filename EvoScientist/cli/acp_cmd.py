"""``EvoSci acp``: serve the Agent Client Protocol over stdin and stdout."""

from __future__ import annotations

import asyncio
import os
import signal
import sys

import typer  # type: ignore[import-untyped]

from ._app import app


@app.command("acp")
def acp_command(
    ctx: typer.Context,
    onboard: bool = typer.Option(
        False,
        "--onboard",
        help="Run the setup wizard; editors run this in a terminal to sign in",
    ),
) -> None:
    """Run EvoScientist as an ACP agent for editors (Zed, T3 Code, ...).

    The editor starts this command and talks JSON-RPC over stdin and stdout.
    """
    if onboard:
        from .commands import _get_cli_async_runtime, _run_onboard_cli

        saved = _run_onboard_cli(runtime=_get_cli_async_runtime(ctx))
        raise typer.Exit(code=0 if saved else 1)
    from ..stream.json_sink import redirect_console_to_stderr

    redirect_console_to_stderr()
    from ..acp.agent import current_config

    asyncio.run(_serve(current_config()))


async def _serve(config: object) -> None:
    from acp import run_agent
    from acp.core import DEFAULT_STDIO_BUFFER_LIMIT_BYTES
    from acp.stdio import stdio_streams

    from ..acp.agent import EvoScientistAgent

    agent = EvoScientistAgent(config)
    if sys.platform == "win32":
        # The SDK's Windows writer looks ``sys.stdout`` up on every write,
        # so stdout stays the protocol's there.
        agent.start_when_ready()
        await run_agent(agent)
        return
    # Bind the protocol to a copy of stdout, then point stdout at stderr so a
    # stray ``print`` or a child process cannot corrupt the JSON-RPC stream.
    protocol_out = os.fdopen(os.dup(sys.stdout.fileno()), "w")
    real_stdout, sys.stdout = sys.stdout, protocol_out
    try:
        reader, writer = await stdio_streams(limit=DEFAULT_STDIO_BUFFER_LIMIT_BYTES)
    finally:
        sys.stdout = real_stdout
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    agent.start_when_ready()
    # A signal ends the agent as a closed stdin does, and may follow one.
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, reader.feed_eof)
    # ``run_agent`` takes the writer first (the SDK's own call does the same).
    await run_agent(agent, writer, reader)
