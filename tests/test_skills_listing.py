"""The skills listing names each skill's real folder (#884)."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from EvoScientist.backends import MergedSkillsBackend
from EvoScientist.middleware.skills_listing import SkillsListingMiddleware

_SEEN: list[list[BaseMessage]] = []


class _RecordingModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        _SEEN.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _skill(tier: Path, name: str) -> Path:
    folder = tier / name
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: The {name} skill.\n---\n\nRun scripts/run.py.\n",
        encoding="utf-8",
    )
    return folder


@pytest.fixture
def tiers(tmp_path):
    tiers = SimpleNamespace(
        root=tmp_path / "ws",
        workspace=tmp_path / "ws" / "skills",
        global_=tmp_path / "global",
        builtin=tmp_path / "builtin",
    )
    for folder in (tiers.workspace, tiers.global_, tiers.builtin):
        folder.mkdir(parents=True)
    return tiers


def _backend(tiers) -> CompositeBackend:
    return CompositeBackend(
        default=FilesystemBackend(root_dir=str(tiers.root), virtual_mode=True),
        routes={
            "/skills/": MergedSkillsBackend(
                primary_dir=str(tiers.workspace),
                global_dir=str(tiers.global_),
                secondary_dir=str(tiers.builtin),
            )
        },
    )


def _agent(backend, *, middleware=None, subagents=(), responses=None, saver=None):
    if middleware is None:
        middleware = [SkillsListingMiddleware(backend=backend, sources=["/skills/"])]
    return create_deep_agent(
        model=_RecordingModel(responses=responses or [AIMessage(content="ok")]),
        backend=backend,
        skills=["/skills/"],
        middleware=middleware,
        subagents=list(subagents),
        checkpointer=saver or InMemorySaver(),
    )


def _system_text(messages: list[BaseMessage]) -> str:
    return next(m for m in messages if isinstance(m, SystemMessage)).text


def _config(thread_id: str | None = None) -> dict:
    return {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}


async def _listing(agent, mode: str, config: dict | None = None) -> str:
    _SEEN.clear()
    payload = {"messages": [("user", "hi")]}
    if mode == "async":
        await agent.ainvoke(payload, config=config or _config())
    else:
        agent.invoke(payload, config=config or _config())
    return _system_text(_SEEN[-1])


def _line(folder: Path) -> str:
    return f"  -> Skill directory: `{folder.as_posix()}`"


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_each_skill_lists_the_folder_it_is_served_from(tiers, mode):
    workspace_demo = _skill(tiers.workspace, "demo")
    global_demo = _skill(tiers.global_, "demo")
    (global_demo / "scripts").mkdir()
    builtin_demo = _skill(tiers.builtin, "demo")
    only_global = _skill(tiers.global_, "solo-global")
    only_builtin = _skill(tiers.builtin, "solo-builtin")

    text = await _listing(_agent(_backend(tiers)), mode)

    assert _line(workspace_demo) in text
    assert _line(global_demo) not in text
    assert _line(only_global) in text
    assert _line(only_builtin) in text
    assert "Changed files" not in text
    # The workspace copy over a global and a built-in skill: /skills/ reads
    # each file it lacks from the first of them that has it.
    assert (
        f"  -> Files not copied here: `{global_demo.as_posix()}`, "
        f"`{builtin_demo.as_posix()}`"
    ) in text
    assert text.count("Files not copied here") == 1
    # The note, once: write_file saves a skill's files there.
    assert text.count(f"`{tiers.workspace.as_posix()}/<name>/`") == 1
    # Reads stay on /skills/: read_file can't reach a global or built-in skill
    # by its real folder.
    assert "`read_file` under `/skills/<name>/`" in text
    folders = [
        line.split("`")[1] for line in text.splitlines() if "Skill directory:" in line
    ]
    assert len(folders) == 3
    assert all(Path(folder).is_absolute() for folder in folders)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes and symlinks")
@pytest.mark.parametrize("case", ["unreadable", "link_outside_tier", "link_loop"])
async def test_workspace_copy_the_file_tools_refuse_lists_the_global_folder(
    tiers, tmp_path, case
):
    global_demo = _skill(tiers.global_, "demo")
    if case == "unreadable":
        if os.geteuid() == 0:
            pytest.skip("root reads mode-000 files")
        (_skill(tiers.workspace, "demo") / "SKILL.md").chmod(0)
    elif case == "link_loop":
        (tiers.workspace / "demo").symlink_to(tiers.workspace / "demo")
    else:
        (tiers.workspace / "demo").symlink_to(_skill(tmp_path / "elsewhere", "demo"))

    text = await _listing(_agent(_backend(tiers)), "sync")

    assert _line(global_demo) in text
    assert text.count("Skill directory:") == 1


@pytest.mark.parametrize(
    ("tier", "mode", "source"),
    [
        ("global_", "sync", "/skills/"),
        ("builtin", "async", "/skills/"),
        # A source below the tier's root: the skill's folder keeps its parent.
        ("global_", "sync", "/skills/team/"),
    ],
)
async def test_files_written_to_another_tiers_skill_are_listed(
    tiers, tier, mode, source
):
    """write_file saves them in the workspace, where read_file finds them first.
    The run that writes them needs the line too."""
    rel = source.removeprefix("/skills/")
    demo = _skill(getattr(tiers, tier) / rel, "demo")
    changed = (tiers.workspace / rel / "demo").as_posix()
    write = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "write_file",
                "args": {"file_path": f"{source}demo/scripts/run.py", "content": "new"},
                "id": "call-1",
            }
        ],
    )
    backend = _backend(tiers)
    agent = _agent(
        backend,
        middleware=[SkillsListingMiddleware(backend=backend, sources=[source])],
        responses=[write, AIMessage(content="ok")],
    )

    after = await _listing(agent, mode)

    line = f"  -> Changed files, use these first: `{changed}`"
    assert line not in _system_text(_SEEN[0])
    assert _line(demo) in after
    assert line in after


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("case", ["no_skills", "loaded_before_the_upgrade"])
async def test_no_folder_keeps_deepagents_listing(tiers, case, mode):
    """A resumed thread keeps the skills an older build loaded, without folders."""
    from deepagents.middleware.skills import SkillsMiddleware

    backend = _backend(tiers)
    saver = InMemorySaver()
    config = _config()
    if case == "loaded_before_the_upgrade":
        _skill(tiers.global_, "demo")
        before = _agent(
            backend,
            middleware=[SkillsMiddleware(backend=backend, sources=["/skills/"])],
            saver=saver,
        )
        await _listing(before, mode, config)

    text = await _listing(_agent(backend, saver=saver), mode, config)

    expected = "- **demo**" if case == "loaded_before_the_upgrade" else "No skills"
    assert expected in text
    assert tiers.global_.resolve().as_posix() not in text
    assert "skill directory" not in text.lower()


async def test_main_agent_and_sync_subagent_list_folders_once(tiers):
    demo = _skill(tiers.global_, "demo")
    backend = _backend(tiers)
    helper = {
        "name": "helper",
        "description": "Helps.",
        "system_prompt": "You help.",
        "skills": ["/skills/"],
        "middleware": [SkillsListingMiddleware(backend=backend, sources=["/skills/"])],
    }
    task = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "task",
                "args": {"description": "Do it.", "subagent_type": "helper"},
                "id": "call-1",
            }
        ],
    )
    agent = _agent(
        backend,
        subagents=[helper],
        responses=[task, AIMessage(content="sub done"), AIMessage(content="done")],
    )

    _SEEN.clear()
    agent.invoke({"messages": [("user", "hi")]}, config=_config())

    main, sub = _system_text(_SEEN[0]), _system_text(_SEEN[1])
    assert "You help." in sub
    for text in (main, sub):
        assert text.count("- **demo**") == 1
        assert text.count(_line(demo)) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks")
@pytest.mark.parametrize("target", ["outside", "inside_the_workspace_tier"])
async def test_linked_tier_lists_folders_by_its_configured_path(
    tiers, tmp_path, target
):
    """Stands in for a mapped network drive, which resolves to a server path;
    a link into another tier still lists the tier that served the skill."""
    real_workspace = tiers.workspace
    tiers.workspace = tmp_path / "linked-workspace"
    tiers.workspace.symlink_to(real_workspace)
    real = tmp_path / "real-global"
    if target == "inside_the_workspace_tier":
        real = real_workspace / "shared"
    _skill(real, "demo")
    tiers.global_ = tmp_path / "linked-global"
    tiers.global_.symlink_to(real)

    text = await _listing(_agent(_backend(tiers)), "sync")

    assert _line(tiers.global_ / "demo") in text
    assert f"`{tiers.workspace.as_posix()}/<name>/`" in text
    assert real.as_posix() not in text


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks")
@pytest.mark.parametrize("link", ["folder", "skill_md"])
async def test_link_inside_a_tier_loads_under_the_server_blocking_guard(tiers, link):
    from langgraph_runtime_inmem.queue import _enable_blockbuster

    real = _skill(tiers.global_ / "store", "linked")
    folder = tiers.global_ / "linked"
    if link == "folder":
        folder.symlink_to(real)
    else:
        folder.mkdir()
        (folder / "SKILL.md").symlink_to(real / "SKILL.md")
    middleware = SkillsListingMiddleware(backend=_backend(tiers), sources=["/skills/"])

    guard = _enable_blockbuster()
    try:
        update = await middleware.abefore_agent({}, None, {})
        text = middleware.format_skills_list(update["skills_metadata"])
    finally:
        guard.deactivate()

    assert _line(folder) in text


def test_sync_subagents_with_skills_get_the_listing(workspace):
    from EvoScientist.EvoScientist import _inject_subagent_middleware
    from tests.fakes.common import _mock_config

    backend = SimpleNamespace()
    with_skills = {"name": "a", "skills": ["/skills/team/"]}
    without = {"name": "b"}
    _inject_subagent_middleware(
        [with_skills, without],
        workspace=workspace,
        cfg=_mock_config(),
        chat_model=MagicMock(profile={"max_input_tokens": 200_000}),
        backend=backend,
    )

    listing = [
        m for m in with_skills["middleware"] if isinstance(m, SkillsListingMiddleware)
    ]
    assert [m.sources for m in listing] == [["/skills/team/"]]
    assert not any(
        isinstance(m, SkillsListingMiddleware) for m in without["middleware"]
    )


def test_autoskills_keeps_the_stock_listing(workspace):
    """AutoSkills reads installed skills through file tools only; a listing that
    invites running their scripts would contradict its prompt."""
    from EvoScientist.memory.agents import autoskills

    with patch.object(autoskills, "build_memory_agent_graph") as build:
        autoskills.build_autoskills_graph(workspace=workspace)

    middleware = build.call_args.kwargs["middleware"]
    assert not any(isinstance(m, SkillsListingMiddleware) for m in middleware)
