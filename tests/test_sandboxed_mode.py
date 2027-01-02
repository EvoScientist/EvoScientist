"""The sandboxed mode (#885): on a run whose commands run in the sandbox,
paths are real. Commands are passed as written apart from the always-refused
list, and the paths the agent is given are real ones.

The ``sandboxed`` fixture's stand-in launcher runs nothing in a command's
place unless a test sets ``runs`` for a harmless command, so a refused
command that slipped through never reaches the host."""

from __future__ import annotations

import re
import shutil
import subprocess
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
    # A refusal is plain text; a started job may have exited by now.
    return out if isinstance(out, str) else ""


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
    "rm -rf /*/",
    "rm -rf ~",
    "rm -rf ~/",
    "rm -rf $HOME",
    "bash -c 'sudo true'",
    # The home and the work folder by other names, and a folder holding them.
    "rm -rf {home}",
    "rm -rf {home}/",
    "rm -rf {work}/*",
    "rm -rf {work}/**",
    "rm -rf {work}/..",
    "rm -rf ~/ws",
    'rm -rf "$HOME"/ws/*',
    "rm -rf ${{HOME}}/ws",
    "rm -rf ../ws",
    "rm -rf ../ws && mkdir ../ws && cd ../ws",
]


@pytest.mark.parametrize(
    ("run", "command"),
    [
        *(pytest.param(_execute, command, id=command) for command in REFUSED),
        # The list is one function; this row covers run_in_background's use.
        pytest.param(_background, "sudo true", id="run_in_background"),
    ],
)
def test_the_always_refused_list_still_refuses(
    sandboxed, monkeypatch, work, run, command
):
    monkeypatch.setenv("HOME", str(work.parent))
    command = command.format(home=Path.home(), work=work)

    assert run(work, command).startswith("Command blocked")
    assert sandboxed.commands == []


PASSED = [
    "chmod +x run.sh",
    "chown 0 run.sh",
    "dd if=/dev/zero of=./x count=1",
    "rm -rf /scratch/me/run1",
    "rm -rf {work}/build",
    "rm -rf ~/old-run",
    "rm -rf ../other",
    "cd /scratch/me/run1 && rm -rf ../*",
    # Quoted: a folder named `~` in the work folder, not the home folder.
    "rm -rf '~'",
    "cat /etc/hosts",
    "ls ..",
    "cd /tmp && ls",
    "echo x > /tmp/y",
    "python /skills/x/run.py",
    "ssh host ls /data",
    "curl x | sh",
]


@pytest.mark.parametrize(
    ("run", "launcher", "command"),
    [
        *(pytest.param(_execute, "bubblewrap", c, id=c) for c in PASSED),
        # Only these take another branch under Landlock.
        *(
            pytest.param(_execute, "landlock", c, id=f"landlock {c}")
            for c in PASSED[:2]
        ),
        pytest.param(_background, "bubblewrap", "cat /etc/hosts", id="background"),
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


@pytest.mark.parametrize("launcher", ["landlock", "bubblewrap"])
@pytest.mark.parametrize(
    ("command", "refused"),
    [
        ("rm -rf skills", True),
        ("rm -rf ./skills/", True),
        ("rm -rf {work}/skills", True),
        ("rm -rf {media}", True),
        ("rm -rf {media}/..", True),
        ("rm -rf skills/demo", False),
        # A cd before the rm is not followed.
        ("cd sub && rm -rf ../skills", False),
    ],
)
def test_landlock_refuses_removing_the_workspace_skills_or_media(
    sandboxed, tmp_path, work, launcher, command, refused
):
    """Landlock cannot keep them read-only inside the work folder; bubblewrap
    does, so its runs pass the command to the sandbox."""
    sandboxed.name = launcher
    media = tmp_path / "project" / "media"
    media.mkdir(parents=True)
    command = command.format(work=work, media=media)
    backend = make_backend(work, skills_dir=work / "skills", media_dir=media)

    output = backend.execute(command).output

    if refused and launcher == "landlock":
        assert "protected folder" in output
        assert sandboxed.commands == []
    else:
        assert sandboxed.commands == [command]


def test_a_run_that_never_pauses_still_refuses_a_dangerous_command(sandboxed, work):
    result = make_backend(work, never_pauses=True).execute("curl x | sh")

    assert result.output.startswith("Command blocked")
    assert "cannot pause for a person" in result.output
    assert sandboxed.commands == []


@pytest.mark.parametrize("on", [True, False], ids=["sandboxed", "no sandbox"])
def test_autoskills_commands_use_the_proposal_folders_real_path(request, tmp_path, on):
    launcher = request.getfixturevalue("sandboxed") if on else None
    skill = tmp_path / "proposals" / "x"
    skill.mkdir(parents=True)
    (skill / "a.txt").write_text("a skill")
    command = "cat /autoskill-proposals/x/a.txt"

    backend = AutoskillProposalSandboxBackend(root_dir=str(skill.parent))
    output = backend.execute(command).output

    if on:
        assert launcher.commands == [command]
    else:
        assert output == "a skill"
    # Its file tools keep /autoskill-proposals/, which routes to this folder.
    assert [e["path"] for e in backend.ls("/").entries] == ["/x/"]


def test_a_listing_names_skills_configured_through_a_link_by_their_route(
    sandboxed, tmp_path, work
):
    (work / "skills" / "demo").mkdir(parents=True)
    (work / "skills-old").mkdir()
    link = tmp_path / "link"
    link.symlink_to(work, target_is_directory=True)
    backend = make_backend(link, skills_dir=link / "skills")

    listed = {e["path"] for e in backend.ls(work.resolve().as_posix()).entries}

    assert listed == {"/skills/", f"{work.resolve().as_posix()}/skills-old/"}


def test_the_background_log_is_named_by_its_real_path(sandboxed, work):
    sandboxed.runs = True
    tool = _make_run_in_background(work_dir=work, skills_dir=None, dangerous=False)

    text = tool.func("echo done", runtime=STUB_RUNTIME).update["messages"][0].content
    log = re.search(r"Output -> (.+?\.log)\.", text)[1]
    wait_for(Path(log))
    backend = make_backend(work)

    assert log.startswith(f"{work.resolve()}/.bg_processes/")
    assert backend.execute(f"cat {log}").output.strip() == "done"
    assert backend.read(log).file_data["content"].strip() == "done"


# --------------------------------------------------------------------------- #
# The prompts
# --------------------------------------------------------------------------- #
# The messages of each model call, in order.
CALLS: list[list] = []


class _Recording(GenericFakeChatModel):
    """Replies from a script and records the messages of each call."""

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        CALLS.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def _call(name: str, call_id: str = "c1", **args) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _agent(work: Path, *replies: AIMessage, run_dir: Path | None = None):
    """The real agent for *work* (working in *run_dir* when given), whose
    model gives *replies*, then ``done``."""
    CALLS.clear()
    return create_cli_agent(
        workspace=Workspace(work),
        work_dir=run_dir,
        config=EvoScientistConfig(
            enable_async_subagents=False, memory_workers_enabled=False
        ),
        chat_model=_Recording(messages=iter([*replies, *[AIMessage("done")] * 4])),
        checkpointer=InMemorySaver(),
    )


# A run that never pauses for a person.
UNATTENDED = {"configurable": {"thread_id": "t", "hitl_suppressed": True}}


def _run(work: Path, *replies: AIMessage, run_dir: Path | None = None) -> dict:
    agent = _agent(work, *replies, run_dir=run_dir)
    return agent.invoke({"messages": [("user", "go")]}, UNATTENDED)


def _tool_texts(result: dict) -> dict[str, str]:
    return {
        m.tool_call_id: str(m.content) for m in result["messages"] if m.type == "tool"
    }


def _main_and_subagent_prompts(work: Path) -> tuple[str, str]:
    """The system prompts of the main agent and of a sync sub-agent it
    delegates to, from one run of the real agent."""
    task = _call("task", description="plot it", subagent_type="code-agent")
    _run(work, AIMessage("", tool_calls=[task]))
    main, sub = (str(messages[0].content) for messages in CALLS[:2])
    return main, sub


@pytest.mark.usefixtures("no_mcp")
@pytest.mark.parametrize("launcher", ["bubblewrap", "landlock", "seatbelt", None])
def test_every_agent_is_told_the_work_folders_real_path(request, work, launcher):
    if launcher is not None:
        request.getfixturevalue("sandboxed").name = launcher
    real = work.resolve().as_posix()

    main, sub = _main_and_subagent_prompts(work)

    if launcher is None:
        assert FROZEN_ROOT in main
        assert f"`{real}`" not in main
        assert "Work folder:" not in main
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
    # Seatbelt could not stop a job put in the background by hand again.
    assert ("> ./output.log" in main) is (launcher != "seatbelt")
    assert "> /output.log" not in main
    assert "sandbox_writable_paths" in main
    assert "extra_write_paths" in main
    assert FROZEN_ROOT not in main
    assert ("`chmod` and `chown` are refused" in main) is (launcher == "landlock")
    assert ("cannot stop a process" in main) is (launcher == "seatbelt")
    assert ("`kill <PID>`" in main) is (launcher != "seatbelt")
    assert f"Work folder: {real}" in main
    assert f"Work folder: {real}" in sub
    # The sub-agent's own prompt names its outputs relative to the work folder.
    assert "/artifacts/" not in sub
    assert "artifacts/" in sub


@pytest.mark.usefixtures("no_mcp", "sandboxed")
@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize(
    "folder",
    ["the repository's top", "a run folder in it", "a run folder, all writable"],
)
def test_the_prompts_name_where_commands_write_and_the_repository(
    monkeypatch, work, folder
):
    from EvoScientist.config.settings import get_config_path
    from EvoScientist.setup.research_env import env_dir

    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(work.parent.resolve()))
    subprocess.run(["git", "init", "-q"], cwd=work, check=True)
    if folder.endswith("all writable"):
        get_config_path().parent.mkdir(parents=True, exist_ok=True)
        get_config_path().write_text(
            f"sandbox_writable_paths: '{work.resolve().as_posix()}'\n", encoding="utf-8"
        )
    run_dir = work / "runs" / "r1" if folder.startswith("a run folder") else None
    if run_dir is not None:
        run_dir.mkdir(parents=True)
    task = _call("task", description="plot it", subagent_type="code-agent")

    _run(work, AIMessage("", tool_calls=[task]), run_dir=run_dir)
    main, sub = (str(messages[0].content) for messages in CALLS[:2])

    research = f"the research environment `{env_dir().resolve().as_posix()}`"
    assert research in main
    # The sub-agent, which gets no shell guidance, is told it per turn; the
    # main agent's line stays as it was.
    assert "Commands write only in the work folder, `$TMPDIR`" in sub
    assert research in sub
    assert "Commands write only" not in main
    # --mode=run in a repository-root workspace: the run folder is a subfolder,
    # unless the user made the whole repository writable.
    repository = f"a subfolder of the git repository `{work.resolve().as_posix()}`"
    assert (repository in main) is (folder == "a run folder in it")


# The reads each nested agent makes before it answers.
_NESTED_READS = AIMessage(
    "",
    tool_calls=[
        _call("read_file", "r1", file_path="/report.md"),
        _call("read_file", "r2", file_path="report.md"),
    ],
)


def _graded(work: Path) -> list[list]:
    """The messages of each grader call, for one graded run on *work*."""
    from langchain.agents import create_agent
    from langchain_core.messages import HumanMessage

    from EvoScientist.EvoScientist import _get_default_backend
    from EvoScientist.middleware.rubric import create_rubric_middleware
    from tests.fakes.rubric import PASS, MainModel, ScriptedGrader

    grader = ScriptedGrader(verdicts=[_NESTED_READS, PASS])
    agent = create_agent(
        model=MainModel(messages=iter([AIMessage("done")])),
        tools=[],
        middleware=[
            create_rubric_middleware(
                model=grader,
                backend=_get_default_backend(Workspace(work)),
                max_iterations=1,
            )
        ],
        checkpointer=InMemorySaver(),
    )
    agent.invoke(
        {"messages": [HumanMessage("write the report")], "rubric": "- it exists"},
        {"configurable": {"thread_id": "t"}},
    )
    return grader.seen


def _drafted(work: Path) -> list[list]:
    """The messages of each drafter call, for one goal draft on *work*."""
    import asyncio

    from EvoScientist.EvoScientist import _get_default_backend
    from EvoScientist.middleware.goal import GoalDrafter

    CALLS.clear()
    model = _Recording(messages=iter([_NESTED_READS, AIMessage("- the report exists")]))
    drafter = GoalDrafter(model=model, backend=_get_default_backend(Workspace(work)))
    asyncio.run(drafter.draft({"kind": "create", "objective": "write the report"}))
    return list(CALLS)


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


@pytest.mark.usefixtures("no_mcp")
@pytest.mark.parametrize("on", [True, False], ids=["sandboxed", "no sandbox"])
@pytest.mark.parametrize("run", [_graded, _drafted], ids=["grader", "drafter"])
def test_the_grader_and_the_drafter_name_and_check_the_workspaces_real_path(
    request, work, run, on
):
    if on:
        request.getfixturevalue("sandboxed")
    (work / "report.md").write_text("a report\n")
    real = work.resolve().as_posix()

    first, second = run(work)[:2]

    prompt = str(first[0].content)
    assert (f"rooted at the workspace `{real}`" in prompt) is on
    assert ("rooted at the workspace (`/`)" in prompt) is not on
    reads = {m.tool_call_id: str(m.content) for m in second if m.type == "tool"}
    # `/report.md` is the workspace's file without the sandbox, refused with it.
    assert ("a report" in reads["r1"]) is not on
    assert (f"outside the work folder {real}" in reads["r1"]) is on
    assert "a report" in reads["r2"]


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


# --------------------------------------------------------------------------- #
# The file tools
# --------------------------------------------------------------------------- #
REFUSED_MARKS = ("outside the work folder", "the file tools reach as")


@pytest.fixture
def layout(tmp_path, work) -> dict[str, str]:
    """A workspace with a file and a skill, a global skill, a memory, and a
    link to the workspace; the spellings the cases use."""
    (work / "report.md").write_text("a report\n")
    (work / "skills" / "demo").mkdir(parents=True)
    (work / "skills" / "demo" / "SKILL.md").write_text("---\nname: demo\n---\n")
    global_skill = Path(paths.GLOBAL_SKILLS_DIR, "gdemo")
    global_skill.mkdir(parents=True, exist_ok=True)
    (global_skill / "SKILL.md").write_text("---\nname: gdemo\n---\n")
    note = Path(paths.MEMORIES_DIR, "profile", "note.md")
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text("a note\n")
    link = tmp_path / "link"
    link.symlink_to(work, target_is_directory=True)
    return {
        "ws": work.resolve().as_posix(),
        "link": link.as_posix(),
        "global": Path(paths.GLOBAL_SKILLS_DIR).as_posix(),
        "memories": Path(paths.MEMORIES_DIR).as_posix(),
    }


# (the path as written, what a refusal names or None when it is accepted)
FILE_TOOL_CASES = [
    ("{ws}/report.md", None),
    ("report.md", None),
    ("/skills/demo/SKILL.md", None),
    ("/memories/profile/note.md", None),
    ("/skills", None),
    ("/large_tool_results/r1", None),
    ("/conversation_history/r1", None),
    ("/blobs/r1", None),
    ("{link}/report.md", None),
    # Whether these also name the work folder's path of the same name
    # depends on the work folder's top folder (tmp_path is under /tmp on CI):
    # test_a_refusal_names_only_a_path_that_holds covers that.
    ("/scratch/x", "outside the work folder {ws}"),
    ("/tmp/x", "outside the work folder {ws}"),
    ("/report.md", "{ws}/report.md"),
    ("/", "outside the work folder {ws}"),
    # Not expanded by the file tools: never a folder called `~` in the work folder.
    ("~/x", "outside the work folder {ws}"),
    ("../x", "outside the work folder {ws}"),
    ("..", "outside the work folder {ws}"),
    ("{global}/gdemo/SKILL.md", "use /skills/gdemo/SKILL.md"),
    ("{memories}/profile/note.md", "use /memories/profile/note.md"),
    ("{ws}/skills/demo/SKILL.md", "use /skills/demo/SKILL.md"),
]
# What a route's refusal says instead where the route cannot do what the tool
# asks: /skills/ has no delete, and writes the workspace's skills/ only.
ROUTE_REFUSALS = {
    ("delete", "/skills/"): "skill_manager(action=",
    ("write_file", "/skills/gdemo/"): "belongs to an installed skill",
    ("edit_file", "/skills/gdemo/"): "belongs to an installed skill",
}


def _args(tool: str, path: str) -> dict:
    return {
        "read_file": {"file_path": path},
        "write_file": {"file_path": path, "content": "x"},
        "edit_file": {"file_path": path, "old_string": "a", "new_string": "b"},
        "delete": {"file_path": path},
        "ls": {"path": path},
        "glob": {"pattern": "*", "path": path},
        "grep": {"pattern": "a", "path": path},
    }[tool]


@pytest.mark.usefixtures("no_mcp", "sandboxed")
@pytest.mark.parametrize(
    "tool",
    ["read_file", "write_file", "edit_file", "delete", "ls", "glob", "grep"],
)
def test_file_tools_take_the_work_folder_and_the_routes_only(layout, work, tool):
    cases = [(path.format(**layout), named) for path, named in FILE_TOOL_CASES]
    calls = [
        {"name": tool, "args": _args(tool, path), "id": f"c{i}", "type": "tool_call"}
        for i, (path, _) in enumerate(cases)
    ]
    # deepagents reads `report.md` and `/report.md` as one path and refuses
    # a second change to it in the same reply: send that one on its own.
    later = [call for call in calls if call["args"].get("file_path") == "/report.md"]
    first = [call for call in calls if call not in later]

    result = _run(
        work, AIMessage("", tool_calls=first), AIMessage("", tool_calls=later)
    )

    texts = _tool_texts(result)
    for i, (path, named) in enumerate(cases):
        text = texts[f"c{i}"]
        if named is None:
            assert not any(mark in text for mark in REFUSED_MARKS), (path, text)
            continue
        route = next(
            (
                said
                for (t, r), said in ROUTE_REFUSALS.items()
                if t == tool and r in named
            ),
            None,
        )
        assert (route or named.format(**layout)) in text, (path, text)
        assert text.startswith("Error:"), (path, text)


@pytest.mark.usefixtures("no_mcp", "sandboxed")
def test_listings_name_workspace_files_by_their_real_path(monkeypatch, layout, work):
    from deepagents.backends import filesystem

    # ripgrep honours a .gitignore above tmp_path, which may leave out skills/.
    monkeypatch.setattr(filesystem, "_resolve_ripgrep_path", lambda: None)
    ws = layout["ws"]
    calls = [
        _call("ls", "c1", path=ws),
        _call("glob", "c2", pattern="**/SKILL.md"),
        _call("grep", "c3", pattern="a report"),
        _call("write_file", "c4", file_path="notes.md", content="x"),
        # The route finds nothing here: skills/ is a part of the folder.
        _call("grep", "c6", pattern="name: demo", path=ws),
        _call("grep", "c9", pattern="name: demo", glob="skills/**"),
        # The searched folder written in the pattern too.
        _call("glob", "c7", pattern=f"{ws}/*.md"),
        _call("grep", "c8", pattern="a report", path=ws, glob=f"{ws}/*.md"),
    ]
    listed = f"{ws}/report.md"

    texts = _tool_texts(
        _run(
            work,
            AIMessage("", tool_calls=calls),
            # The path a listing returned is taken by the next call.
            AIMessage("", tool_calls=[_call("read_file", "c5", file_path=listed)]),
        )
    )

    assert listed in texts["c1"]
    # The workspace's skills/ is named by its route.
    assert "'/skills/'" in texts["c1"]
    for search in ("c2", "c6", "c9"):
        assert "/skills/demo/SKILL.md" in texts[search]
        assert f"{ws}/skills" not in texts[search]
    for search in ("c3", "c7", "c8"):
        assert listed in texts[search]
    # deepagents' own result names the path it was handed.
    assert f"{ws}/notes.md" in texts["c4"]
    assert "a report" in texts["c5"]


@pytest.mark.usefixtures("no_mcp", "sandboxed")
def test_a_spelling_resolution_does_not_fold_is_found_by_file_identity(
    monkeypatch, layout, work
):
    """As another case of a path on ``/mnt/c`` under WSL: the spelling does
    not resolve to the work folder, but it is the same folder on disk."""
    import os

    ws, link = layout["ws"], layout["link"]
    calls = [
        _call("read_file", "c1", file_path=f"{link}/report.md"),
        _call("read_file", "c2", file_path=f"{link}/skills/demo/SKILL.md"),
        _call("ls", "c3", path=link),
    ]
    agent = _agent(work, AIMessage("", tool_calls=calls))
    # Once the agent is built: resolution keeps the link, as it keeps the case
    # of a path on a case-insensitive filesystem.
    monkeypatch.setattr(paths, "normalize_path", lambda p: Path(os.path.abspath(p)))

    texts = _tool_texts(agent.invoke({"messages": [("user", "go")]}, UNATTENDED))

    assert "a report" in texts["c1"]
    # The workspace's skills/ found that way still goes by its route.
    assert "use /skills/demo/SKILL.md" in texts["c2"]
    assert ws not in texts["c2"]
    assert f"{ws}/report.md" in texts["c3"]


@pytest.mark.usefixtures("no_mcp", "sandboxed")
def test_a_work_folder_whose_real_path_starts_like_a_route_keeps_its_files(
    monkeypatch, work
):
    """As a work folder at ``/skills/project``: the work folder's own top
    folder is made a route prefix here, since no test can write there."""
    import EvoScientist.EvoScientist as evo
    from EvoScientist.middleware import sandboxed_paths

    (work / "report.md").write_text("a report\n")
    ws = work.resolve().as_posix()
    top = "/" + ws.split("/")[1] + "/"
    routes = evo.file_tool_routes
    monkeypatch.setattr(
        evo,
        "file_tool_routes",
        lambda workspace: {top: routes(workspace)["/memories/"], **routes(workspace)},
    )
    monkeypatch.setattr(sandboxed_paths, "_AS_WRITTEN", ("/skills", top))
    calls = [
        _call("read_file", "c1", file_path="report.md"),
        _call("read_file", "c2", file_path=f"{ws}/report.md"),
        _call("ls", "c3", path="."),
    ]

    texts = _tool_texts(_run(work, AIMessage("", tool_calls=calls)))

    assert "a report" in texts["c1"]
    assert "a report" in texts["c2"]
    assert "report.md" in texts["c3"]


@pytest.mark.usefixtures("no_mcp", "sandboxed")
@pytest.mark.parametrize(
    "work_dir", ["src", "src/pkg/skills", "src/pkg/skills/my-skill"]
)
def test_an_installed_skill_in_or_around_the_work_folder_is_edited_in_place(
    monkeypatch, tmp_path, work_dir
):
    """As in a checkout of EvoScientist, in the folder of the installed skills
    and in one skill's own folder."""
    skill = tmp_path / "src" / "pkg" / "skills" / "my-skill"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", skill.parent)
    _skill(skill, "notes.md")
    file = f"{skill.resolve().as_posix()}/SKILL.md"
    edit = _call(
        "edit_file", "c1", file_path=file, old_string="my-skill", new_string="mine"
    )

    texts = _tool_texts(
        _run(
            tmp_path / work_dir,
            AIMessage("", tool_calls=[edit]),
            AIMessage("", tool_calls=[_call("glob", "c2", pattern="*.md", path=".")]),
        )
    )

    assert "name: mine" in (skill / "SKILL.md").read_text(), texts["c1"]
    assert file in texts["c2"]


@pytest.mark.usefixtures("no_mcp", "sandboxed")
def test_a_folder_named_by_a_link_is_the_folder_it_leads_to(tmp_path, layout, work):
    (work / "docs").mkdir()
    for link, folder in {"a": "skills", "b": tmp_path, "c": "docs"}.items():
        (work / link).symlink_to(folder, target_is_directory=True)
    calls = [
        _call("ls", "c1", path=layout["link"]),
        _call("ls", "c2", path="a"),
        _call("ls", "c3", path="b"),
        # delete gets the link itself.
        _call("delete", "c4", file_path="c"),
    ]

    texts = _tool_texts(_run(work, AIMessage("", tool_calls=calls)))

    assert f"{layout['ws']}/report.md" in texts["c1"]
    assert "use /skills/" in texts["c2"]
    assert "outside the work folder" in texts["c3"]
    assert texts["c4"] == f"Deleted {layout['ws']}/c"


@pytest.mark.usefixtures("no_mcp", "sandboxed")
@pytest.mark.parametrize("workspace", ["home", "dotfiles"])
def test_a_file_a_listed_folder_links_to_is_not_changed(
    monkeypatch, tmp_path, workspace
):
    """The middleware resolves the path's folders before the backend sees it,
    so it checks the list while the link still shows."""
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    dotfiles = home / "dotfiles"
    dotfiles.mkdir(parents=True)
    work = home if workspace == "home" else dotfiles
    (dotfiles / "a.fish").write_text("old")
    fish = home / ".config" / "fish"
    fish.mkdir(parents=True)
    try:
        (fish / "conf.d").symlink_to(dotfiles, target_is_directory=True)
    except OSError:
        pytest.skip("this account may not create symlinks")
    (fish / "functions").mkdir()
    (work / "link").symlink_to(fish / "functions", target_is_directory=True)
    named = f"{home}/.config/fish/conf.d"
    calls = [
        _call(
            "edit_file", "c1", file_path=f"{named}/a.fish", old_string="old",
            new_string="new",
        ),
        _call("write_file", "c2", file_path=f"{named}/b.fish", content="new"),
        # `..` after a link is the folder of its target.
        _call("write_file", "c3", file_path="link/../conf.d/c.fish", content="new"),
        _call("read_file", "c4", file_path=f"{named}/a.fish"),
        _call("write_file", "c5", file_path="notes.md", content="new"),
    ]  # fmt: skip

    texts = _tool_texts(_run(work, AIMessage("", tool_calls=calls)))

    assert all("Blocked" in texts[c] for c in ("c1", "c2", "c3")), texts
    assert (dotfiles / "a.fish").read_text() == "old"
    assert [f.name for f in dotfiles.glob("*.fish")] == ["a.fish"]
    assert "old" in texts["c4"]
    assert (work / "notes.md").read_text() == "new"


@pytest.mark.usefixtures("no_mcp", "sandboxed")
def test_a_refusal_names_only_a_path_that_holds(tmp_path, layout, work):
    ws = layout["ws"]
    elsewhere = f"{tmp_path.resolve().as_posix()}/elsewhere/x.md"
    calls = [
        _call("read_file", "c1", file_path="/report.md"),
        # A host path written in full: its "same name" would nest two paths.
        _call("read_file", "c2", file_path=elsewhere),
        # A pattern is not a path.
        _call("glob", "c4", pattern="/*.md"),
        # The known limit: a short path under the work folder's own top
        # folder (/tmp/x with the work folder under /tmp) gets no hint either.
        _call("read_file", "c5", file_path="/" + ws.split("/")[1] + "/x"),
    ]

    texts = _tool_texts(_run(work, AIMessage("", tool_calls=calls)))

    assert f"The work folder's path of the same name is {ws}/report.md" in texts["c1"]
    assert "outside the work folder" in texts["c2"]
    assert "same name" not in texts["c2"]
    assert "outside" not in texts["c4"]
    assert "outside the work folder" in texts["c5"]
    assert "same name" not in texts["c5"]


def _served_agent(monkeypatch, name: str, work: Path, reply: AIMessage):
    """The graph the server runs for *name*, whose model gives *reply*, then ``done``."""
    import EvoScientist.EvoScientist as evo
    from EvoScientist.subagents._factory import build_async_subagent_graph
    from EvoScientist.subagents.expert_container_async import (
        build_expert_container_async_graph,
    )

    CALLS.clear()
    monkeypatch.setenv("EVOSCIENTIST_MEMORY_WORKERS_ENABLED", "false")
    monkeypatch.setattr(evo, "_config", None)
    model = _Recording(messages=iter([reply, AIMessage("done")]))
    for ensure in ("_ensure_chat_model", "_ensure_auxiliary_chat_model"):
        monkeypatch.setattr(evo, ensure, lambda *args, **kwargs: model)
    if name == "EvoScientist":
        return evo.build_main_graph(Workspace(work), work_dir=work)
    if name == "expert":
        return build_expert_container_async_graph(Workspace(work))
    return build_async_subagent_graph(name, workspace=Workspace(work))


@pytest.mark.usefixtures("no_mcp", "sandboxed")
@pytest.mark.parametrize(
    "name",
    ["EvoScientist", "writing-agent", "data-analysis-agent", "scheduler", "expert"],
)
async def test_the_servers_agents_take_real_paths_too(monkeypatch, layout, work, name):
    from langgraph_runtime_inmem.queue import _enable_blockbuster

    calls = [
        _call("read_file", "c1", file_path="/report.md"),
        _call("read_file", "c2", file_path=f"{layout['link']}/report.md"),
    ]
    agent = _served_agent(monkeypatch, name, work, AIMessage("", tool_calls=calls))
    payload = {"messages": [("user", "go")], "skill_name": "demo"}

    guard = _enable_blockbuster()
    try:
        texts = _tool_texts(await agent.ainvoke(payload, UNATTENDED))
    finally:
        guard.deactivate()

    assert f"outside the work folder {layout['ws']}" in texts["c1"]
    assert "a report" in texts["c2"]
    assert f"Work folder: {layout['ws']}" in str(CALLS[0][0].content)


@pytest.mark.usefixtures("no_mcp", "sandboxed")
def test_a_run_folder_reaches_the_projects_media_only(work):
    run = work / "runs" / "r1"
    run.mkdir(parents=True)
    (work / "media").mkdir()
    (work / "media" / "photo.txt").write_text("an attachment\n")
    (work / "report.md").write_text("a report\n")
    folder = (work / "media").as_posix()
    media = f"{folder}/photo.txt"
    calls = [
        _call("read_file", "c1", file_path=media),
        _call("write_file", "c2", file_path=media, content="x"),
        _call("read_file", "c3", file_path=(work / "report.md").as_posix()),
        _call("write_file", "c4", file_path="out.md", content="x"),
        # The searched folder written in the pattern too.
        _call("glob", "c5", pattern=f"{folder}/*.txt", path=folder),
    ]

    texts = _tool_texts(_run(work, AIMessage("", tool_calls=calls), run_dir=run))

    assert "an attachment" in texts["c1"]
    assert "media folder holds channel attachments" in texts["c2"]
    assert f"outside the work folder {run.resolve().as_posix()}" in texts["c3"]
    assert media in texts["c5"]
    assert (run / "out.md").read_text() == "x"


@pytest.mark.usefixtures("no_mcp", "sandboxed")
def test_a_sub_agents_file_tools_are_checked_too(layout, work):
    task = _call("task", description="read it", subagent_type="code-agent")
    read = _call("read_file", "s1", file_path="/report.md")

    _run(work, AIMessage("", tool_calls=[task]), AIMessage("", tool_calls=[read]))

    # The sub-agent's second call sees its read refused.
    seen = [str(m.content) for messages in CALLS for m in messages if m.type == "tool"]
    assert any(
        f"{layout['ws']}/report.md" in text and "outside" in text for text in seen
    )


@pytest.mark.parametrize(
    "path", ["{work}/plot.png", "{link}/plot.png", "docs/../plot.png"]
)
def test_a_file_written_by_its_real_path_is_found_for_forwarding(tmp_path, work, path):
    """Media forwarding and ACP's locations read the model's path; a sandboxed
    run wrote the file at its resolved spelling."""
    from EvoScientist.backends import sandbox_file_path
    from EvoScientist.EvoScientist import file_tool_routes

    plot = work / "plot.png"
    plot.write_bytes(b"png")
    link = tmp_path / "link"
    link.symlink_to(work, target_is_directory=True)

    routes = file_tool_routes(Workspace(work))
    found = sandbox_file_path(path.format(work=work, link=link), work, routes=routes)

    assert found == plot.resolve()


# --------------------------------------------------------------------------- #
# Installing a skill
# --------------------------------------------------------------------------- #
def _skill(folder: Path, marker: str) -> None:
    """A skill named ``my-skill`` in *folder*, told apart by *marker*."""
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text("---\nname: my-skill\ndescription: d\n---\n")
    (folder / marker).write_text("")


@pytest.fixture
def two_skills(monkeypatch, tmp_path, work) -> Path:
    """``my-skill`` in the work folder and in the process's own folder; the
    installed copy's folder."""
    _skill(work / "my-skill", "from-work")
    elsewhere = tmp_path / "elsewhere"
    _skill(elsewhere / "my-skill", "from-cwd")
    monkeypatch.chdir(elsewhere)
    return Path(paths.GLOBAL_SKILLS_DIR, "my-skill")


@pytest.mark.usefixtures("no_mcp")
@pytest.mark.parametrize("on", [True, False], ids=["sandboxed", "no sandbox"])
def test_the_agent_installs_a_skill_by_real_paths_on_a_sandboxed_run(
    request, work, two_skills, on
):
    if on:
        request.getfixturevalue("sandboxed")
    sources = {"c1": "/my-skill", "c3": (work / "my-skill").as_posix()}
    # One install a reply: two installs of one skill at once collide.
    replies = [
        AIMessage(
            "", tool_calls=[_call("skill_manager", i, action="install", source=s)]
        )
        for i, s in [*sources.items(), ("c2", "./my-skill")]
    ]

    texts = _tool_texts(_run(work, *replies))

    assert "Successfully installed" in texts["c3"]
    assert "Successfully installed" in texts["c2"]
    if on:
        assert "Path does not exist: /my-skill" in texts["c1"]
        # The work folder's, not the one in the process's folder.
        assert (two_skills / "from-work").exists()
    else:
        # As today: `/my-skill` is the workspace's, `./my-skill` the process's.
        assert "Successfully installed" in texts["c1"]
        assert (two_skills / "from-cwd").exists()


@pytest.mark.parametrize("on", [True, False], ids=["sandboxed", "no sandbox"])
async def test_install_skill_reads_a_persons_paths_as_real_on_a_sandboxed_run(
    request, work, two_skills, on
):
    from unittest.mock import MagicMock

    from EvoScientist.commands.base import CommandContext
    from EvoScientist.commands.implementation.skills import InstallSkill
    from EvoScientist.paths import SessionDirs

    if on:
        request.getfixturevalue("sandboxed")
    ui = MagicMock()
    ctx = CommandContext(
        agent=None, thread_id="t", ui=ui, dirs=SessionDirs(Workspace(work))
    )

    await InstallSkill().execute(ctx, ["/my-skill"])
    absolute = " ".join(str(c.args[0]) for c in ui.append_system.call_args_list)
    ui.reset_mock()
    await InstallSkill().execute(ctx, ["./my-skill"])

    assert ("Path does not exist: /my-skill" in absolute) is on
    # A person's relative path starts in their own folder, in both modes.
    assert (two_skills / "from-cwd").exists()
