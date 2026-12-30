from __future__ import annotations

import logging
import shlex
import sys

from .base import Command, CommandContext

_logger = logging.getLogger(__name__)


def split_command_args(command_str: str) -> list[str]:
    """Split a slash command line into tokens the way the dispatcher needs.

    ``shlex.split`` applies POSIX rules, where a backslash escapes the next
    character. That is wrong on Windows, where ``\\`` separates path
    components: ``/mcp add demo D:\\tools\\server.exe`` would reach the
    command as ``D:toolsserver.exe`` and be saved that way. The same split
    also eats LaTeX and regex escapes in free-text arguments, such as
    ``/schedule add ... --rubric Check \\alpha+\\beta``.

    On Windows the splitter therefore stops treating ``\\`` as an escape
    character while still grouping quoted text and splitting on whitespace;
    elsewhere ``shlex``'s POSIX rules are what a shell user expects.
    """
    lexer = shlex.shlex(command_str, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    if sys.platform == "win32":
        lexer.escape = ""
    try:
        return list(lexer)
    except ValueError:
        # Fallback for unbalanced quotes
        return command_str.split()


class CommandManager:
    """Manages slash command registration and execution."""

    def __init__(self) -> None:
        self._commands: dict[str, Command] = {}

    def register(self, command: Command) -> None:
        """Register a command and its aliases."""
        names = [command.name, *command.alias]
        for name in names:
            name = name.lower()
            if not name.startswith("/"):
                name = f"/{name}"
            self._commands[name] = command

    def get_command(self, name: str) -> Command | None:
        """Lookup a command by name."""
        return self._commands.get(name.lower())

    def resolve(self, command_str: str) -> tuple[Command, list[str]] | None:
        """Return ``(command, args)`` for the dispatch of ``command_str``.

        Uses the same parsing as :meth:`execute` so callers can inspect
        metadata (e.g. call :meth:`Command.needs_agent`) without
        re-implementing ``shlex`` quirks.
        """
        command_str = command_str.strip()
        if not command_str:
            return None
        parts = split_command_args(command_str)
        if not parts:
            return None
        cmd = self.get_command(parts[0])
        if cmd is None:
            return None
        return cmd, parts[1:]

    def get_all_commands(self) -> list[Command]:
        """Return all registered command instances."""
        seen = set()
        results = []
        for cmd in self._commands.values():
            if cmd not in seen:
                results.append(cmd)
                seen.add(cmd)
        return results

    async def execute(self, command_str: str, ctx: CommandContext) -> bool:
        """Parse and execute a command string.

        Returns True if a command was found and executed, False otherwise.
        """
        command_str = command_str.strip()
        if not command_str:
            return False

        parts = split_command_args(command_str)

        if not parts:
            return False

        cmd_name = parts[0].lower()
        args = parts[1:]

        cmd = self.get_command(cmd_name)
        if not cmd:
            return False

        ctx.command_error = None
        # Shell splitting loses newlines and quotes; commands that take free
        # text (``/rubric``) read the raw remainder instead.
        remainder = command_str.split(None, 1)
        ctx.raw_args = remainder[1].strip() if len(remainder) > 1 else ""
        try:
            await cmd.execute(ctx, args)
            await ctx.ui.flush()
            return True
        except Exception as e:
            _logger.exception(f"Error executing command {cmd_name}: {e}")
            ctx.command_error = str(e)
            ctx.ui.append_system(f"Error executing {cmd_name}: {e}", style="red")
            await ctx.ui.flush()
            return True


# Global manager instance
manager = CommandManager()
