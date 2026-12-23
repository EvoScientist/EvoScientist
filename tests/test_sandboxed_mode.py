"""The sandboxed mode (#885): on a run whose commands run in the sandbox,
paths are real. Commands are passed as written apart from the always-refused
list, and the paths the agent is given are real ones.

The ``sandboxed`` fixture's stand-in launcher runs nothing in a command's
place unless a test sets ``runs`` for a harmless command, so a refused
command that slipped through never reaches the host."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from EvoScientist import paths
from EvoScientist.backends import AutoskillProposalSandboxBackend
from EvoScientist.config import EvoScientistConfig
from EvoScientist.EvoScientist import SKILLS_DIR, create_cli_agent
from EvoScientist.middleware.background import _make_run_in_background
from EvoScientist.paths import Workspace
from tests.fakes.sandbox import STUB_RUNTIME, make_backend, wait_for

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="no sandbox on native Windows"
)

FROZEN_ROOT = "`/` is the workspace root"


@pytest.fixture
def work(tmp_path) -> Path:
    path = tmp_path / "ws"
    path.mkdir()
    return path


def _execute(work: Path, command: str) -> str:
    result = make_backend(work).execute(command)
    return result.output if result.exit_code else ""


def _background(work: Path, command: str) -> str:
    tool = _make_run_in_background(work_dir=work, skills_dir=None, dangerous=False)
    out = tool.func(command, runtime=STUB_RUNTIME)
    text = out if isinstance(out, str) else out.update["messages"][0].content
    return "" if text.startswith("Started background process") else text


COMMAND_PATHS = pytest.mark.parametrize(
    "run", [_execute, _background], ids=["execute", "run_in_background"]
)

REFUSED = [
    "sudo true",
    "mkfs /dev/sda1",
    "shutdown now",
    "reboot",
    "pkill x",
    "killall x",
    "kill $(pgrep x)",
    "kill -9 -1",
    "rm -rf /",
    "rm -rf /*",
    "rm -rf ~",
    "rm -rf ~/",
    "rm -rf $HOME",
    "bash -c 'sudo true'",
]


@COMMAND_PATHS
@pytest.mark.parametrize("command", REFUSED)
def test_the_always_refused_list_still_refuses(sandboxed, work, run, command):
    assert run(work, command).startswith("Command blocked")
    assert sandboxed.commands == []


@COMMAND_PATHS
@pytest.mark.parametrize("launcher", ["bubblewrap", "landlock"])
@pytest.mark.parametrize(
    "command",
    [
        "chmod +x run.sh",
        "chown 0 run.sh",
        "dd if=/dev/zero of=./x count=1",
        "rm -rf /scratch/me/run1",
        "rm -rf {work}/build",
        "rm -rf ~/old-run",
        "cat /etc/hosts",
        "ls ..",
        "cd /tmp && ls",
        "echo x > /tmp/y",
        "python /skills/x/run.py",
        "ssh host ls /data",
    ],
)
def test_other_commands_reach_the_sandbox_as_written(
    sandboxed, work, run, launcher, command
):
    sandboxed.name = launcher
    command = command.format(work=work)

    output = run(work, command)

    if launcher == "landlock" and command.startswith(("chmod", "chown")):
        # Landlock cannot restrict them.
        assert output.startswith("Command blocked")
        assert sandboxed.commands == []
    else:
        assert (output, sandboxed.commands) == ("", [command])
    assert not (work / "tmp").exists()


def test_a_run_that_never_pauses_still_refuses_a_dangerous_command(sandboxed, work):
    result = make_backend(work, never_pauses=True).execute("curl x | sh")

    assert result.output.startswith("Command blocked")
    assert "cannot pause for a person" in result.output
    assert sandboxed.commands == []


def test_autoskills_commands_use_the_proposal_folders_real_path(sandboxed, tmp_path):
    proposals = tmp_path / "proposals"
    proposals.mkdir()
    command = "python -m py_compile /autoskill-proposals/x/a.py"

    AutoskillProposalSandboxBackend(root_dir=str(proposals)).execute(command)

    assert sandboxed.commands == [command]


def test_the_background_log_is_named_by_its_real_path(sandboxed, work):
    sandboxed.runs = True
    tool = _make_run_in_background(work_dir=work, skills_dir=None, dangerous=False)

    text = tool.func("echo done", runtime=STUB_RUNTIME).update["messages"][0].content
    log = text.split("Output -> ")[1].split(". Poll")[0]
    wait_for(Path(log))
    backend = make_backend(work)

    assert log.startswith(f"{work.resolve()}/.bg_processes/")
    assert backend.execute(f"cat {log}").output.strip() == "done"
    assert backend.read(log).file_data["content"].strip() == "done"


# --------------------------------------------------------------------------- #
# The prompts
# --------------------------------------------------------------------------- #
# The system prompt of each model call, in order.
PROMPTS: list[str] = []


class _Recording(GenericFakeChatModel):
    """Replies from a script and records the system prompt of each call."""

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        PROMPTS.append(str(messages[0].content))
        return super()._generate(messages, *args, **kwargs)


def _main_and_subagent_prompts(work: Path) -> tuple[str, str]:
    """The system prompts of the main agent and of a sync sub-agent it
    delegates to, from one run of the real agent."""
    delegate = AIMessage(
        "",
        tool_calls=[
            {
                "name": "task",
                "args": {"description": "plot it", "subagent_type": "code-agent"},
                "id": "c1",
                "type": "tool_call",
            }
        ],
    )
    model = _Recording(messages=iter([delegate, *[AIMessage("done")] * 4]))
    PROMPTS.clear()
    agent = create_cli_agent(
        workspace=Workspace(work),
        config=EvoScientistConfig(
            enable_async_subagents=False, memory_workers_enabled=False
        ),
        chat_model=model,
        checkpointer=InMemorySaver(),
    )
    agent.invoke({"messages": [("user", "go")]}, {"configurable": {"thread_id": "t"}})
    main, sub = PROMPTS[:2]
    return main, sub


@pytest.mark.usefixtures("no_mcp")
@pytest.mark.parametrize(
    ("launcher", "mcp"),
    [("bubblewrap", False), ("landlock", False), (None, False), ("bubblewrap", True)],
    ids=["bubblewrap", "landlock", "no sandbox", "with MCP tools"],
)
def test_every_agent_is_told_the_work_folders_real_path(
    request, monkeypatch, work, launcher, mcp
):
    if launcher is not None:
        request.getfixturevalue("sandboxed").name = launcher
    if mcp:
        # Agents built with MCP tools take their own path to the prompt.
        monkeypatch.setattr(
            "EvoScientist.EvoScientist._load_mcp_tools_cached",
            lambda **kwargs: {"code-agent": []},
        )
    real = work.resolve().as_posix()

    main, sub = _main_and_subagent_prompts(work)

    if launcher is None:
        assert FROZEN_ROOT in main
        assert real not in main
        assert "Work folder:" not in sub
        return
    for folder in (
        real,
        f"{real}/skills",
        Path(paths.GLOBAL_SKILLS_DIR).as_posix(),
        Path(SKILLS_DIR).as_posix(),
        Path(paths.MEMORIES_DIR).as_posix(),
    ):
        assert f"`{folder}`" in main
    assert "> ./output.log" in main
    assert "> /output.log" not in main
    assert "sandbox_writable_paths" in main
    assert "extra_write_paths" in main
    assert FROZEN_ROOT not in main
    assert ("`chmod` and `chown` are refused" in main) is (launcher == "landlock")
    assert f"Work folder: {real}" in main
    assert f"Work folder: {real}" in sub
    # The sub-agent's own prompt names its outputs relative to the work folder.
    assert "/artifacts/" not in sub
    assert "artifacts/" in sub


def _grader_prompt(monkeypatch, work: Path) -> str:
    from EvoScientist.EvoScientist import _get_default_backend
    from EvoScientist.middleware.rubric import create_rubric_middleware

    rubric = create_rubric_middleware(
        model=GenericFakeChatModel(messages=iter([])),
        backend=_get_default_backend(Workspace(work)),
        max_iterations=1,
    )
    return rubric._system_prompt


def _drafter_prompt(monkeypatch, work: Path) -> str:
    import langchain.agents

    from EvoScientist.EvoScientist import _get_default_backend
    from EvoScientist.middleware.goal import GoalDrafter

    built = {}
    monkeypatch.setattr(langchain.agents, "create_agent", lambda **kw: built.update(kw))
    GoalDrafter(
        model=GenericFakeChatModel(messages=iter([])),
        backend=_get_default_backend(Workspace(work)),
    )._ensure_agent()
    return built["system_prompt"]


def _autoskills_prompt(monkeypatch, work: Path) -> str:
    from EvoScientist.memory.agents import autoskills

    built = {}
    monkeypatch.setattr(
        autoskills, "build_memory_agent_graph", lambda **kw: built.update(kw)
    )
    autoskills.build_autoskills_graph(
        workspace=Workspace(work), memory_dir=work.parent / "memories"
    )
    return built["system_prompt"]


@pytest.mark.parametrize("on", [True, False], ids=["sandboxed", "no sandbox"])
@pytest.mark.parametrize(
    "prompt", [_grader_prompt, _drafter_prompt], ids=["grader", "drafter"]
)
def test_the_grader_and_the_drafter_name_the_workspaces_real_path(
    request, monkeypatch, work, prompt, on
):
    if on:
        request.getfixturevalue("sandboxed")
    real = work.resolve().as_posix()

    text = prompt(monkeypatch, work)

    assert (f"rooted at the workspace `{real}`" in text) is on
    assert ("rooted at the workspace (`/`)" in text) is not on


@pytest.mark.parametrize("on", [True, False], ids=["sandboxed", "no sandbox"])
def test_autoskills_is_told_its_proposal_folders_real_path(
    request, monkeypatch, work, on
):
    if on:
        request.getfixturevalue("sandboxed")
    proposals = (work.parent / "memories").resolve().as_posix()

    text = _autoskills_prompt(monkeypatch, work)

    assert (f"proposal folder `{proposals}" in text) is on
    assert ("Do not shell into `/skills`" in text) is not on
