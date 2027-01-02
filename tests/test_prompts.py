"""Tests for EvoScientist/prompts.py."""

import pytest

from EvoScientist.prompts import (
    EVOSCIENTIST_IDENTITY,
    EXPERIMENT_WORKFLOW,
    REPORT_TEMPLATE,
    SHELL_GUIDELINES,
    WRITING_GUIDELINES,
    get_system_prompt,
)


class TestGetSystemPrompt:
    def test_triages_an_untracked_background_process(self):
        # The notifier reports a process its registry lost as untracked; the
        # agent must tell the user rather than acknowledge and wait for it.
        result = get_system_prompt()
        assert '`status="untracked"`' in result
        assert "do not wait for it to finish" in result

    def test_passes_on_how_to_allow_unattended_runs(self):
        # A refusal for want of consent names this command; nothing the
        # agent rewrites or runs itself gets past it.
        from EvoScientist.sandbox.consent import ALLOW_COMMAND

        result = " ".join(get_system_prompt().split())
        assert f"pass on the `{ALLOW_COMMAND}` line to the user" in result
        assert "don't try a workaround" in result

    def test_no_numeric_limits(self):
        result = get_system_prompt()
        assert "{max_concurrent}" not in result
        assert "{max_iterations}" not in result

    def test_section_ordering(self):
        """Every section heading is present, in this order."""
        result = get_system_prompt()
        headings = [
            "# Identity",
            "# Experiment Workflow",
            "# Experiment Report Template",
            "# Writing Guidelines",
            "# Shell Execution Guidelines",
            "# Sub-Agent Delegation",
        ]
        positions = [result.find(heading) for heading in headings]
        assert 0 <= positions[0]
        assert positions == sorted(positions)

    def test_does_not_contain_static_date(self):
        """Date is injected per-turn by runtime context, not baked into static prompt.

        Static prompt must stay byte-stable across midnight so the cache prefix
        survives. See RuntimeContextMiddleware for runtime injection.
        """
        import re

        result = get_system_prompt()
        assert not re.search(r"Current date: \d{4}-\d{2}-\d{2}", result)

    def test_mentions_skill_manager_for_discovery(self):
        """Agent must know it can browse/install skills from the EvoSkills catalog."""
        result = get_system_prompt()
        assert "skill_manager" in result
        assert "EvoSkills" in result

    def test_no_stale_memory_path_singular(self):
        """Backend route is `/memories/`, not `/memory/`. Catch silent-bug regressions.

        Anything sent to `/memory/...` falls through to CustomSandboxBackend
        (workspace files), bypassing the persistent FilesystemBackend that
        owns persistent memory files.
        """
        result = get_system_prompt()
        # `/memory/` as a filesystem path (after a backtick or whitespace, before
        # an alpha char or another /). Excludes word-list usages like
        # "context/memory/web search".
        import re

        assert not re.search(r"[\s`]/memory/[a-zA-Z]", result), (
            "Found `/memory/<file>` in system prompt — should be `/memories/<file>`"
        )


class TestEvoScientistIdentity:
    def test_states_role(self):
        assert "You are EvoScientist" in EVOSCIENTIST_IDENTITY

    def test_mentions_human_on_the_loop_paradigm(self):
        # Behavioral cue: agent should know it isn't asking permission for every action
        assert "on-the-loop" in EVOSCIENTIST_IDENTITY


class TestReportTemplate:
    def test_contains_six_sections(self):
        # Match the six recommended sections (lowercased to be tolerant of phrasing)
        body = REPORT_TEMPLATE.lower()
        for section in (
            "summary",
            "experiment plan",
            "setup",
            "baselines",
            "results",
            "limitations",
        ):
            assert section in body, section

    def test_not_duplicated_in_workflow_step5(self):
        """Step 5 should reference REPORT_TEMPLATE, not redefine the schema."""
        # Positive: Step 5 must actually reference the report template.
        assert "Experiment Report Template" in EXPERIMENT_WORKFLOW
        # Negative: section headers unique to REPORT_TEMPLATE must not appear
        # inlined inside EXPERIMENT_WORKFLOW (would mean the schema was
        # duplicated again, regardless of indentation style).
        assert "Baselines and comparisons" not in EXPERIMENT_WORKFLOW


class TestWritingGuidelines:
    def test_mentions_first_person_avoidance(self):
        assert (
            "first-person" in WRITING_GUIDELINES.lower()
            or "I ..." in WRITING_GUIDELINES
        )


class TestShellGuidelines:
    def test_mentions_timeout_limit(self):
        assert "300" in SHELL_GUIDELINES  # default timeout
        assert "3600" in SHELL_GUIDELINES  # per-command override ceiling

    def test_mentions_background_execution(self):
        assert "background" in SHELL_GUIDELINES.lower()

    def test_not_duplicated_in_workflow(self):
        """SHELL_GUIDELINES content should live ONLY in its own constant."""
        # Sentinel phrase unique to SHELL_GUIDELINES
        assert "Sandbox limits" not in EXPERIMENT_WORKFLOW


class TestDangerousShellGuidelines:
    def test_default_uses_virtual_paths(self):
        result = get_system_prompt()
        assert "> /output.log" in result
        assert "DANGEROUS MODE" not in result

    def test_dangerous_swaps_guidelines(self):
        result = get_system_prompt(dangerous=True, cwd="/Users/me/ws/demo")
        assert "DANGEROUS MODE" in result
        assert "/Users/me/ws/demo" in result
        # virtual-path example is gone
        assert "> /output.log" not in result
        # privileged-command blocklist still advertised
        assert "sudo" in result
        assert "rm -rf /" in result

    def test_only_the_sandbox_names_the_workspace_root(self):
        assert "`/` is the workspace root" in get_system_prompt()
        assert "`/` is the workspace root" not in get_system_prompt(dangerous=True)

    def test_dangerous_without_cwd_falls_back(self):
        result = get_system_prompt(dangerous=True)
        assert "DANGEROUS MODE" in result
        assert "Your current working directory is `.`." in result


class TestSandboxedShellGuidelines:
    """The sandboxed prompt names where commands may write; the prompts
    without a sandbox keep their own advice. S09 merges the prompts and
    drops the second half."""

    @staticmethod
    def _sandboxed(launcher="bubblewrap", **kwargs):
        from EvoScientist.prompts import SandboxedRun

        run = SandboxedRun(
            work_dir="/ws/sub",
            skills_dirs=("/ws/skills",),
            memories_dir="/data/memories",
            launcher=launcher,
            **kwargs,
        )
        return get_system_prompt(sandboxed=run)

    NEW_LINES = (
        "Commands run in an OS sandbox",
        "it applies after EvoScientist restarts",
        "`skills/` and `media/` folders are read-only for commands",
    )

    def test_it_names_the_folders_and_the_repository(self):
        result = self._sandboxed(
            write_folders=("the research environment `/env`", "the package caches"),
            repository="/ws",
        )

        assert (
            "write only in the work folder, `$TMPDIR` (not `/tmp`), the research "
            "environment `/env`, the package caches." in result
        )
        assert "a subfolder of the git repository `/ws`" in result
        assert "do not switch branches, reset or stash" in result
        for line in self.NEW_LINES:
            assert line in result
        assert "a few other folders" not in result

    def test_no_repository_line_at_a_repositorys_top(self):
        assert "git repository" not in self._sandboxed()

    @pytest.mark.parametrize(
        ("launcher", "kill", "protected"),
        [
            ("bubblewrap", True, True),
            ("landlock", True, False),
            ("seatbelt", False, True),
        ],
    )
    def test_what_each_launcher_allows(self, launcher, kill, protected):
        result = self._sandboxed(launcher)

        assert "`check_process(<id>)`" in result
        assert "`stop_process(<id>)`" in result
        # On a sandboxed Mac a command cannot stop a job an earlier one started.
        assert ("kill <PID>" in result) is kill
        # Landlock grants the whole work folder, skills/ and media/ included.
        assert ("`media/` folders are read-only for commands" in result) is protected
        # A branch switch cannot change git-tracked files there.
        assert ("do not switch branches, pull, reset" in result) is protected
        assert ("not protected from commands here" in result) is not protected

    @pytest.mark.parametrize(
        "variant", ["default", "dangerous", "bash on windows", "dangerous on windows"]
    )
    def test_the_prompts_without_a_sandbox_keep_their_advice(self, variant):
        result = get_system_prompt(
            dangerous="dangerous" in variant, bash_on_windows="windows" in variant
        )

        assert "check: ps -p <PID>   ·   stop: kill <PID>" in result
        for line in self.NEW_LINES:
            assert line not in result
        assert "sandbox_writable_paths" not in result


class TestBashOnWindowsShellGuidelines:
    def test_off_by_default(self):
        assert "Git for Windows" not in get_system_prompt()
        assert "Git for Windows" not in get_system_prompt(dangerous=True)

    def test_sandbox_names_the_shell_without_windows_paths(self):
        result = get_system_prompt(bash_on_windows=True)
        assert "The shell is bash (Git for Windows)." in result
        assert "Write Windows paths" not in result
        assert "C:/Users/you" not in result
        assert "> /output.log" in result

    @pytest.mark.parametrize("dangerous", [False, True])
    def test_both_modes_explain_git_bash_path_conversion(self, dangerous):
        result = get_system_prompt(dangerous=dangerous, bash_on_windows=True)
        assert "any other argument starting with `/` arrives as a path" in result
        assert "start the command with `MSYS_NO_PATHCONV=1`" in result
        assert "GNU tools (grep, sed, awk, ...) get arguments unchanged" in result
        assert "MSYS_NO_PATHCONV" not in get_system_prompt(dangerous=dangerous)

    def test_dangerous_shows_windows_paths_with_forward_slashes(self):
        result = get_system_prompt(
            dangerous=True,
            cwd=r"C:\Users\me\ws\demo",
            bash_on_windows=True,
        )
        assert "Your current working directory is `C:/Users/me/ws/demo`" in result
        assert "(e.g. `C:/Users/you/Documents/file.txt`)" in result
        assert "`/Users/you/Documents/file.txt`" not in result
        assert "The shell is bash from Git for Windows." in result

    def test_agent_prompt_follows_the_shell_decision(self, monkeypatch, tmp_path):
        from types import SimpleNamespace

        from EvoScientist import EvoScientist as evo
        from EvoScientist import agent_shell

        cfg = SimpleNamespace(dangerous_mode=False)
        assert "Git for Windows" not in evo._configured_system_prompt(cfg, tmp_path)
        monkeypatch.setattr(agent_shell, "agent_bash", lambda: object())
        assert "Git for Windows" in evo._configured_system_prompt(cfg, tmp_path)
