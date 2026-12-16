"""``EvoSci acp``: serve the Agent Client Protocol over stdin and stdout."""

from __future__ import annotations

import asyncio
import os
import signal
import sys

import typer  # type: ignore[import-untyped]
from rich.markup import escape

from ..stream.console import console
from ._app import app


@app.command("acp")
def acp_command(
    ctx: typer.Context,
    onboard: bool = typer.Option(
        False,
        "--onboard",
        help="Set up the model provider; editors run this in a terminal to sign in",
    ),
) -> None:
    """Run EvoScientist as an ACP agent for editors (Zed, T3 Code, ...).

    The editor starts this command and talks JSON-RPC over stdin and stdout.
    """
    if onboard:
        from .commands import _get_cli_async_runtime, _run_onboard_cli

        saved = _run_onboard_cli(
            only_sections={"provider", "model"}, runtime=_get_cli_async_runtime(ctx)
        )
        raise typer.Exit(code=0 if saved and _signed_in() else 1)
    from ..stream.json_sink import redirect_console_to_stderr

    redirect_console_to_stderr()
    from ..acp.agent import current_config

    asyncio.run(_serve(current_config()))


def _signed_in() -> bool:
    """Whether the configured model can run now: the exit code is all the
    editor learns. The editor then opens a session, which starts the server
    again if this stopped one that runs older settings."""
    from ..acp.agent import claude_sign_in_problem, current_config
    from ..acp.options import provider_ready

    config = current_config()
    if not provider_ready(config, config.provider):
        console.print(f"[red]No credentials for {escape(config.provider)} yet.[/red]")
        return False
    if problem := claude_sign_in_problem(config):
        console.print(f"[red]{escape(problem)}[/red]")
        return False
    from ..llm.models import get_chat_model

    # Built as each run builds it: a name the provider's list lacks fails here,
    # and so does a provider whose client looks the model up and cannot.
    try:
        get_chat_model(config.model, config.provider)
    except Exception as exc:
        console.print(
            f"[red]Cannot use {escape(config.model)}: {escape(str(exc))}[/red]"
        )
        return False
    _restart_older_server(config)
    return True


def _restart_older_server(config: object) -> None:
    """Stop this data folder's server when it was started with other settings
    and nothing runs on it: it reads credentials only at launch."""
    from ..deploy.busy import _probe_active_state
    from ..langgraph_dev import manager
    from ..langgraph_dev.server_record import restart_hint

    record = manager.read_record()
    started_with = record and record.fields.get("config_fingerprint")
    if not started_with or started_with == manager._server_config_fingerprint(config):
        return
    answer = manager.ask(record.url)
    if answer not in ("own", "silent"):
        return
    # Only a server that answered and reports no work in flight; a busy or
    # unclear one keeps running.
    if answer == "own" and _probe_active_state(record.url) == "idle":
        try:
            manager.stop_server(keep_owned=True, record=record)
        except manager.ServerKeptError as exc:
            console.print(f"[yellow]{escape(str(exc))}[/yellow]")
        else:
            console.print(
                "[dim]Stopped the idle EvoScientist server; your next session "
                "starts it with the new settings.[/dim]"
            )
            return
    hint = restart_hint(not manager.owned_by_its_starter(record))
    console.print(
        "[yellow]The EvoScientist server still runs your previous settings. "
        f"To apply the new ones, {hint}.[/yellow]"
    )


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
