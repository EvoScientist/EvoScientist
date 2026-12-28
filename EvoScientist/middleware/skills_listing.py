"""List each skill's real folder next to its ``SKILL.md`` path."""

from __future__ import annotations

import asyncio
import os
import posixpath

from deepagents.middleware.skills import SkillMetadata, SkillsMiddleware

SKILL_PATHS_NOTE = (
    "In commands, a skill's relative paths (`scripts/run.py`) resolve against "
    "its skill directory above: run them from the workspace by the full, quoted "
    "path, without `cd`. Read a skill's files with `read_file` under "
    "`/skills/<name>/`. A file you write there is saved in "
    "`{primary_dir}/<name>/`: run that copy, not the original."
)


class SkillsListingMiddleware(SkillsMiddleware):
    """deepagents' skills listing, plus the real folder each skill is served
    from, for commands."""

    @property
    def name(self) -> str:
        """Report deepagents' name, so its name merge puts us in the skills slot
        and ``create_deep_agent`` takes our sources as the agent's skills."""
        return "SkillsMiddleware"

    def before_agent(self, state, runtime, config):
        update = super().before_agent(state, runtime, config)
        if update:
            self._add_folders(update["skills_metadata"])
        return update

    async def abefore_agent(self, state, runtime, config):
        update = await super().abefore_agent(state, runtime, config)
        if update:
            # The lookup resolves symlinks, which the server refuses on its loop.
            await asyncio.to_thread(self._add_folders, update["skills_metadata"])
        return update

    def _add_folders(self, skills: list[SkillMetadata]) -> None:
        for skill in skills:
            backend, key = self._backend._get_backend_and_key(skill["path"])
            if folder := backend.skill_folder(key):
                skill["directory"] = folder.as_posix()

    def format_skills_list(self, skills: list[SkillMetadata]) -> str:
        # A run paused before an upgrade has skills without folders.
        if not any(skill.get("directory") for skill in skills):
            return super().format_skills_list(skills)
        backend, _ = self._backend._get_backend_and_key(skills[0]["path"])
        workspace = backend.primary_dir.as_posix()
        lower = backend.lower_dirs
        entries = []
        for skill in skills:
            entry = super().format_skills_list([skill])
            if directory := skill.get("directory"):
                entry += f"\n  -> Skill directory: `{directory}`"
                # Looked up on each model call, for files written in this run.
                # The skill's folder inside its tier (`team/demo` for a
                # `/skills/team/` source).
                _, key = self._backend._get_backend_and_key(skill["path"])
                rel = posixpath.dirname(key).lstrip("/")
                changed = f"{workspace}/{rel}"
                if changed != directory:
                    if os.path.isdir(changed):
                        entry += f"\n  -> Changed files, use these first: `{changed}`"
                # The workspace copy may hold only some files (write_file of
                # SKILL.md); /skills/ reads each other file from the first
                # tier below that has it.
                elif under := [
                    f"`{f.as_posix()}/{rel}`" for f in lower if (f / rel).is_dir()
                ]:
                    entry += f"\n  -> Files not copied here: {', '.join(under)}"
            entries.append(entry)
        note = SKILL_PATHS_NOTE.format(primary_dir=workspace)
        return "\n".join(entries) + "\n\n" + note
