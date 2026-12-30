from __future__ import annotations

import shlex
import sys
from typing import ClassVar

from ...stream.console import PlainTable
from ..base import Argument, Command, CommandContext
from ..manager import manager


def _announce_expert_install(ctx: CommandContext, results: list[dict]) -> None:
    """Print the /new hint once if any installed directory declares an expert."""
    from pathlib import Path

    from ...tools.skills_manager import is_expert_skill_dir
    from .experts import NEW_EXPERT_DISPATCH_HINT

    if any(r.get("path") and is_expert_skill_dir(Path(r["path"])) for r in results):
        ctx.ui.append_system(NEW_EXPERT_DISPATCH_HINT, style="dim")


class SkillsCommand(Command):
    """List installed skills."""

    name = "/skills"
    description = "List installed skills"
    category = "Skills"

    async def execute(self, ctx: CommandContext, args: list[str]) -> None:
        from ...cli.agent import _shorten_path
        from ...paths import GLOBAL_SKILLS_DIR
        from ...tools.skills_manager import list_skills

        workspace = ctx.workspace
        skills = list_skills(include_system=True, workspace=workspace)
        if not skills:
            ctx.ui.append_system("No skills available.", style="dim")
            ctx.ui.append_system(
                "Install with: /install-skill <path-or-url>", style="dim"
            )
            ctx.ui.append_system(
                f"Global skills: {_shorten_path(str(GLOBAL_SKILLS_DIR))}",
                style="dim",
            )
            return

        sections = [
            (
                "Workspace Skills",
                [s for s in skills if s.source == "workspace"],
                "green",
            ),
            ("Global Skills", [s for s in skills if s.source == "global"], "cyan"),
            ("Built-in Skills", [s for s in skills if s.source == "builtin"], "blue"),
        ]

        for title, group, color in sections:
            if not group:
                continue
            table = PlainTable(title=f"{title} ({len(group)})", show_header=True)
            table.add_column("Name", style=color)
            table.add_column("Description", style="dim")
            table.add_column("Tags", style="dim")
            for s in group:
                tags = "\n".join(f"· {t}" for t in s.tags[:4]) if s.tags else ""
                table.add_row(s.name, s.description, tags)
            ctx.ui.mount_renderable(table)

        ctx.ui.append_system(
            f"Global: {_shorten_path(str(GLOBAL_SKILLS_DIR))}  "
            f"Workspace: {_shorten_path(str(workspace.skills_dir))}",
            style="dim",
        )


class InstallSkill(Command):
    """Add a skill from path or GitHub."""

    name: ClassVar[str] = "/install-skill"
    description: ClassVar[str] = "Add a skill from path or GitHub"
    category: ClassVar[str] = "Skills"
    arguments: ClassVar[list[Argument]] = [
        Argument(
            name="source",
            type=str,
            description="Path or GitHub URL of the skill",
            required=True,
        )
    ]

    async def execute(self, ctx: CommandContext, args: list[str]) -> None:
        from ...cli.agent import _shorten_path
        from ...tools.skills_manager import install_skill

        # The dispatcher's shell split consumes Windows path separators.
        # Keep quote grouping, including a final backslash before a closing quote.
        if sys.platform == "win32" and "\\" in ctx.raw_args:
            lexer = shlex.shlex(ctx.raw_args, posix=True)
            lexer.whitespace_split = True
            lexer.commenters = ""
            lexer.escape = ""
            try:
                args = list(lexer)
            except ValueError:
                args = ctx.raw_args.split()  # Unbalanced quotes, as in the dispatcher.

        local = "--local" in args
        source = " ".join(arg for arg in args if arg != "--local").strip()

        if not source:
            ctx.ui.append_system(
                "Usage: /install-skill <path-or-url> [--local]", style="yellow"
            )
            ctx.ui.append_system("Examples:", style="dim")
            ctx.ui.append_system("  /install-skill ./my-skill", style="dim")
            ctx.ui.append_system(
                "  /install-skill https://github.com/user/repo/tree/main/skill-name",
                style="dim",
            )
            ctx.ui.append_system("  /install-skill user/repo@skill-name", style="dim")
            ctx.ui.append_system(
                "  /install-skill ./my-skill --local  (workspace only)", style="dim"
            )
            return

        from ...paths import GLOBAL_SKILLS_DIR

        workspace = ctx.workspace
        dest = workspace.skills_dir if local else GLOBAL_SKILLS_DIR
        ctx.ui.append_system(f"Installing skill from: {source}", style="dim")
        ctx.ui.append_system(
            f"Destination: {_shorten_path(str(dest))} "
            f"({'workspace' if local else 'global'})",
            style="dim",
        )
        from ...backends import session_sandboxed
        from ...config import get_effective_config

        cfg = ctx.config if ctx.config is not None else get_effective_config()
        result = install_skill(
            source,
            global_install=not local,
            workspace=workspace,
            work_dir=ctx.work_dir,
            # A person's relative path still starts in their own folder.
            sandboxed=session_sandboxed(ctx.dirs, dangerous=cfg.dangerous_mode),
            from_cwd=True,
        )
        if result.get("batch"):
            for item in result.get("installed", []):
                ctx.ui.append_system(f"Installed: {item['name']}", style="green")
                ctx.ui.append_system(
                    f"  Description: {item.get('description', '(none)')}", style="dim"
                )
            for item in result.get("failed", []):
                ctx.ui.append_system(
                    f"Failed: {item['name']} — {item['error']}", style="red"
                )
            installed_count = len(result.get("installed", []))
            if installed_count:
                ctx.ui.append_system(
                    f"{installed_count} skill(s) installed.", style="dim"
                )
            _announce_expert_install(ctx, result.get("installed", []))
        elif result.get("success"):
            ctx.ui.append_system(f"Installed: {result['name']}", style="green")
            ctx.ui.append_system(
                f"Description: {result.get('description', '(none)')}", style="dim"
            )
            ctx.ui.append_system(f"Path: {_shorten_path(result['path'])}", style="dim")
            _announce_expert_install(ctx, [result])
        else:
            ctx.ui.append_system(f"Failed: {result['error']}", style="red")


class InstallSkills(Command):
    """Browse and install skills."""

    name: ClassVar[str] = "/evoskills"
    description: ClassVar[str] = (
        "Browse and install EvoSkills (optional: /evoskills <tag>)"
    )
    category: ClassVar[str] = "Skills"
    arguments: ClassVar[list[Argument]] = [
        Argument(
            name="tag", type=str, description="Tag to filter skills by", required=False
        )
    ]

    async def execute(self, ctx: CommandContext, args: list[str]) -> None:
        from pathlib import Path as _Path

        from ...git_cli import GitNotFoundError
        from ...tools.skills_manager import fetch_remote_skill_index, install_skill

        workspace = ctx.workspace

        tag = args[0] if args else ""
        ctx.ui.append_system(
            f"Fetching skill index{' for tag: ' + tag if tag else ''}...", style="dim"
        )

        try:
            index = fetch_remote_skill_index()
        except Exception as e:
            ctx.ui.append_system(f"Failed to fetch skill index: {e}", style="red")
            if not isinstance(e, GitNotFoundError):
                # The suggested install needs git too.
                ctx.ui.append_system(
                    "Try: /install-skill EvoScientist/EvoSkills@skills", style="dim"
                )
            return

        if not index:
            ctx.ui.append_system("No skills found.", style="yellow")
            return

        # Detect installed skills (both global and workspace tiers)
        from ...paths import GLOBAL_SKILLS_DIR

        installed_names: set[str] = set()
        for skills_dir in (_Path(GLOBAL_SKILLS_DIR), workspace.skills_dir):
            if skills_dir.exists():
                installed_names.update(
                    e.name for e in skills_dir.iterdir() if e.is_dir()
                )

        selected_sources: list[str] | None = None

        # For non-interactive UIs (channels), if a tag is provided, we can auto-install all matching skills
        # instead of failing due to lack of interactive UI.
        is_channel = not ctx.ui.supports_interactive
        if is_channel and tag:
            tag_lower = tag.lower()
            matches = []
            for s in index:
                tags = [t.lower() for t in s.get("tags", [])]
                if tag_lower in tags:
                    matches.append(s)

            if not matches:
                ctx.ui.append_system(
                    f"No skills found with tag '{tag}'.", style="yellow"
                )
                return

            ctx.ui.append_system(
                f"Found {len(matches)} skill(s) with tag '{tag}'. Installing..."
            )
            selected_sources = [s["install_source"] for s in matches]
        else:
            # Wait for user interaction
            selected_sources = await ctx.ui.wait_for_skill_browse(
                index,
                installed_names,
                pre_filter_tag=tag,
            )

        # ``None`` means user cancelled (Esc / Ctrl-C). An empty list means
        # the picker handled a "nothing to do" state (all-installed / no
        # tag matches) and already printed its own specific message; the
        # outer layer should stay silent rather than claim a cancel.
        if selected_sources is None:
            if not is_channel:
                ctx.ui.append_system("Browse cancelled.", style="dim")
            return

        if not selected_sources:
            return

        # Install selected skills
        installed_count = 0
        installed_results: list[dict] = []
        for source in selected_sources:
            result = install_skill(
                source,
                global_install=True,
                workspace=workspace,
                work_dir=ctx.work_dir,
            )
            if result.get("batch"):
                for item in result.get("installed", []):
                    ctx.ui.append_system(f"Installed: {item['name']}", style="green")
                    installed_count += 1
                    installed_results.append(item)
            elif result.get("success"):
                ctx.ui.append_system(f"Installed: {result['name']}", style="green")
                installed_count += 1
                installed_results.append(result)
            else:
                ctx.ui.append_system(
                    f"Failed: {result.get('error', 'unknown')}", style="red"
                )

        if installed_count > 0:
            ctx.ui.append_system(
                f"Successfully installed {installed_count} skill(s).", style="dim"
            )
            _announce_expert_install(ctx, installed_results)
        elif not is_channel:
            ctx.ui.append_system("No skills were installed.", style="yellow")


class UninstallSkill(Command):
    """Remove an installed skill."""

    name: ClassVar[str] = "/uninstall-skill"
    description: ClassVar[str] = "Remove an installed skill"
    category: ClassVar[str] = "Skills"
    arguments: ClassVar[list[Argument]] = [
        Argument(
            name="name",
            type=str,
            description="Name of the skill to remove",
            required=True,
        )
    ]

    async def execute(self, ctx: CommandContext, args: list[str]) -> None:
        from ...tools.skills_manager import uninstall_skill
        from .experts import REMOVED_EXPERT_DISPATCH_HINT

        name = args[0] if args else ""
        if not name:
            ctx.ui.append_system("Usage: /uninstall-skill <skill-name>", style="yellow")
            ctx.ui.append_system("Use /skills to see installed skills.", style="dim")
            return

        result = uninstall_skill(name, workspace=ctx.workspace)
        if result["success"]:
            ctx.ui.append_system(f"Uninstalled: {name}", style="green")
            if result.get("expert"):
                ctx.ui.append_system(REMOVED_EXPERT_DISPATCH_HINT, style="dim")
        else:
            ctx.ui.append_system(f"Failed: {result['error']}", style="red")


# Register skill commands
manager.register(SkillsCommand())
manager.register(InstallSkill())
manager.register(InstallSkills())
manager.register(UninstallSkill())
