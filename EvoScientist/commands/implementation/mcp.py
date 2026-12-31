from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, ClassVar

from rich.text import Text

from ...stream.console import PlainTable
from ..base import Command, CommandContext, SubCommand
from ..manager import manager

if TYPE_CHECKING:
    from ...paths import Workspace


class MCPCommand(Command):
    """Manage MCP servers."""

    name = "/mcp"
    description = "Manage MCP servers"
    category = "MCP"
    subcommands: ClassVar[list[SubCommand]] = [
        SubCommand("list", "List configured MCP servers"),
        SubCommand("config", "Show server configuration details"),
        SubCommand("add", "Add a new MCP server"),
        SubCommand("edit", "Edit an MCP server configuration"),
        SubCommand("remove", "Remove an MCP server"),
        SubCommand("install", "Browse and install MCP servers"),
    ]

    _server_names_cache: list[str] | None = None

    def _get_server_names(self) -> list[str]:
        if self._server_names_cache is None:
            try:
                from ...mcp.client import _load_user_config

                self._server_names_cache = [
                    name for name in _load_user_config() if isinstance(name, str)
                ]
            except Exception:
                return []
        return self._server_names_cache

    def _invalidate_server_cache(self) -> None:
        self._server_names_cache = None

    def get_completions(
        self, tokens: list[str], *, workspace: Workspace | None = None
    ) -> list[tuple[str, str]]:
        if len(tokens) <= 1:
            return super().get_completions(tokens, workspace=workspace)
        subcmd = tokens[0].lower()
        if subcmd in ("config", "remove", "edit") and len(tokens) == 2:
            prefix = tokens[1].lower()
            return [
                (name, "")
                for name in self._get_server_names()
                if name.lower().startswith(prefix)
            ]
        return super().get_completions(tokens, workspace=workspace)

    async def execute(self, ctx: CommandContext, args: list[str]) -> None:
        """Dispatch to the appropriate MCP subcommand."""
        if not args or args[0] == "list":
            await self._mcp_list(ctx)
            return

        subcmd = args[0].lower()
        subargs = args[1:]

        if subcmd == "config":
            await self._mcp_config(ctx, subargs[0] if subargs else "")
        elif subcmd == "add":
            await self._mcp_add(ctx, subargs)
            self._invalidate_server_cache()
        elif subcmd == "edit":
            await self._mcp_edit(ctx, subargs)
            self._invalidate_server_cache()
        elif subcmd == "remove":
            await self._mcp_remove(ctx, subargs[0] if subargs else "")
            self._invalidate_server_cache()
        elif subcmd == "install":
            from .mcp_install import InstallMCPCommand

            await InstallMCPCommand().execute(ctx, subargs)
        else:
            ctx.ui.append_system("MCP commands:", style="bold")
            for sub in self.subcommands:
                ctx.ui.append_system(
                    f"  /mcp {sub.name:<12} {sub.description}", style="dim"
                )

    async def _mcp_list(self, ctx: CommandContext) -> None:
        """Display a table of all configured MCP servers."""
        from ...mcp import load_mcp_config
        from ...mcp.client import USER_MCP_CONFIG, skipped_mcp_servers

        config = load_mcp_config()
        skipped = skipped_mcp_servers()
        if not config and not skipped:
            ctx.ui.append_system("No MCP servers configured.", style="dim")
            ctx.ui.append_system(
                "Add one with: /mcp add <name> <command-or-url> [args...]",
                style="dim",
            )
            return

        table = PlainTable(title="MCP Servers", show_header=True)
        table.add_column("Server", style="cyan")
        table.add_column("Transport", style="green")
        table.add_column("Tools", style="yellow")
        table.add_column("Expose To", style="magenta")

        for name, server in config.items():
            transport = server.get("transport", "?")
            tools = server.get("tools")
            tools_str = ", ".join(tools) if tools else "(all)"
            expose_to = server.get("expose_to", ["main"])
            if isinstance(expose_to, str):
                expose_to = [expose_to]
            expose_str = ", ".join(expose_to)
            table.add_row(name, transport, tools_str, expose_str)

        if config:
            ctx.ui.mount_renderable(table)
        for name, reason in skipped.items():
            ctx.ui.append_system(f"Skipped {name}: {reason}", style="yellow")
        ctx.ui.append_system(f"Config file: {USER_MCP_CONFIG}", style="dim")

    async def _mcp_config(self, ctx: CommandContext, name: str) -> None:
        """Show detailed configuration for one or all MCP servers."""
        from ...mcp import load_mcp_config
        from ...mcp.client import USER_MCP_CONFIG, skipped_mcp_servers

        config = load_mcp_config()
        skipped = skipped_mcp_servers()
        if not config and not skipped:
            ctx.ui.append_system("No MCP servers configured.", style="dim")
            return

        if name and name not in config and name not in skipped:
            ctx.ui.append_system(f"Server not found: {name}", style="red")
            return

        servers = {k: v for k, v in config.items() if not name or k == name}
        skipped = {k: v for k, v in skipped.items() if not name or k == name}
        for srv_name, srv in servers.items():
            table = PlainTable(
                title=Text(f"MCP Server: {srv_name}", "bold cyan"),
                show_header=True,
            )
            table.add_column("Setting", style="cyan")
            table.add_column("Value")

            table.add_row("transport", str(srv.get("transport", "(not set)")))
            if srv.get("command"):
                table.add_row("command", str(srv["command"]))
            if srv.get("args"):
                table.add_row("args", " ".join(str(a) for a in srv["args"]))
            if srv.get("url"):
                table.add_row("url", str(srv["url"]))
            if srv.get("headers"):
                headers_str = ", ".join(f"{k}: {v}" for k, v in srv["headers"].items())
                table.add_row("headers", headers_str)
            if srv.get("env"):
                env_str = ", ".join(f"{k}={v}" for k, v in srv["env"].items())
                table.add_row("env", env_str)

            tools = srv.get("tools")
            table.add_row("tools", ", ".join(tools) if tools else Text("(all)", "dim"))
            expose_to = srv.get("expose_to", ["main"])
            if isinstance(expose_to, str):
                expose_to = [expose_to]
            table.add_row("expose_to", ", ".join(expose_to))

            ctx.ui.mount_renderable(table)

        for srv_name, reason in skipped.items():
            ctx.ui.append_system(f"Skipped {srv_name}: {reason}", style="yellow")
        ctx.ui.append_system(f"Config file: {USER_MCP_CONFIG}", style="dim")

    async def _mcp_add(self, ctx: CommandContext, tokens: list[str]) -> None:
        """Add a new MCP server from parsed arguments."""
        from ...mcp import add_mcp_server, parse_mcp_add_args

        if not tokens:
            ctx.ui.append_system(
                "Usage: /mcp add <name> <command-or-url> [args...]", style="yellow"
            )
            return

        try:
            kwargs = parse_mcp_add_args(tokens)
            entry = await asyncio.to_thread(add_mcp_server, **kwargs)
            ctx.ui.append_system(
                f"Added MCP server: {kwargs['name']} ({entry['transport']})",
                style="green",
            )
            ctx.ui.append_system("Reload with /new to apply.", style="dim")
        except Exception as exc:
            ctx.ui.append_system(f"Error: {exc}", style="red")

    async def _mcp_edit(self, ctx: CommandContext, tokens: list[str]) -> None:
        """Edit fields of an existing MCP server configuration."""
        from ...mcp import edit_mcp_server, parse_mcp_edit_args

        if not tokens:
            ctx.ui.append_system(
                "Usage: /mcp edit <name> --<field> <value> ...", style="yellow"
            )
            return

        try:
            name, fields = parse_mcp_edit_args(tokens)
            await asyncio.to_thread(edit_mcp_server, name, **fields)
            ctx.ui.append_system(f"Updated MCP server: {name}", style="green")
            ctx.ui.append_system("Reload with /new to apply.", style="dim")
        except Exception as exc:
            ctx.ui.append_system(f"Error: {exc}", style="red")

    async def _mcp_remove(self, ctx: CommandContext, name: str) -> None:
        """Remove an MCP server by name."""
        from ...mcp import remove_mcp_server

        if not name:
            ctx.ui.append_system("Usage: /mcp remove <name>", style="yellow")
            return

        if remove_mcp_server(name):
            ctx.ui.append_system(f"Removed MCP server: {name}", style="green")
            ctx.ui.append_system("Reload with /new to apply.", style="dim")
        else:
            ctx.ui.append_system(f"Server not found: {name}", style="red")


# Register MCP command
manager.register(MCPCommand())
