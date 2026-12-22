"""List each skill's real folder next to its ``SKILL.md`` path."""

from __future__ import annotations

import asyncio
from typing import Any

from deepagents.backends import CompositeBackend
from deepagents.middleware.skills import SkillMetadata, SkillsMiddleware

from ..backends import MergedSkillsBackend, _routed_file_path

SKILL_PATHS_NOTE = (
    "In commands, a skill's relative paths (`scripts/run.py`) resolve against "
    "its skill directory above: run them from the workspace by the full, quoted "
    "path, without `cd`. Read a skill's files with `read_file` under "
    "`/skills/<name>/`."
)


class SkillsListingMiddleware(SkillsMiddleware):
    """deepagents' skills listing, plus the folder each skill is served from.

    Skills name their scripts relative to their own folder. Commands reach a
    script by that real folder, which needs no rewrite of the virtual
    ``/skills/`` path; file tools keep reading through ``/skills/``, which is
    the only way they reach a global or built-in skill. The folder is found
    when the skills load, off the event loop, spelled under its tier's folder
    as configured (not as resolved: a mapped network drive resolves to a
    server path the commands cannot use), and kept in each skill's
    metadata under ``directory``; the listing only reads it. A skill without
    the key (a thread loaded before this middleware, or a folder that is not
    on disk) gets no folder line.
    """

    @property
    def name(self) -> str:
        """Report deepagents' name, so its name merge puts us in the skills slot
        and ``create_deep_agent`` takes our sources as the agent's skills."""
        return "SkillsMiddleware"

    def before_agent(self, state, runtime, config):
        update = super().before_agent(state, runtime, config)
        if update:
            update["skills_metadata"] = self._with_directories(
                update["skills_metadata"]
            )
        return update

    async def abefore_agent(self, state, runtime, config):
        update = await super().abefore_agent(state, runtime, config)
        if update:
            # The lookup resolves symlinks, which the server refuses on its loop.
            update["skills_metadata"] = await asyncio.to_thread(
                self._with_directories, update["skills_metadata"]
            )
        return update

    def _with_directories(self, skills: list[SkillMetadata]) -> list[SkillMetadata]:
        listed = []
        for skill in skills:
            directory = self._skill_directory(skill["path"])
            listed.append({**skill, "directory": directory} if directory else skill)
        return listed

    def _skill_directory(self, skill_path: str) -> str | None:
        backend: Any = self._backend
        key = skill_path
        if isinstance(backend, CompositeBackend):
            backend, key = backend._get_backend_and_key(skill_path)
        if isinstance(backend, MergedSkillsBackend):
            found = backend.configured_file_path(key)
        else:
            found = _routed_file_path(backend, key)
        return found.parent.as_posix() if found is not None else None

    def format_skills_list(self, skills: list[SkillMetadata]) -> str:
        if not any(skill.get("directory") for skill in skills):
            return super().format_skills_list(skills)
        entries = []
        for skill in skills:
            entry = super().format_skills_list([skill])
            if directory := skill.get("directory"):
                entry += f"\n  -> Skill directory: `{directory}`"
            entries.append(entry)
        return "\n".join(entries) + "\n\n" + SKILL_PATHS_NOTE
