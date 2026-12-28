"""``execute``'s ``extra_write_paths`` on the real agent (#883): where the
model is offered the field, the check before the card, the card every such
call gets, and the paths the launcher receives for that one command."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from EvoScientist import paths, sandbox
from EvoScientist.config import EvoScientistConfig
from EvoScientist.EvoScientist import create_cli_agent
from EvoScientist.paths import Workspace
from tests.fakes.sandbox import fresh_sandbox, use_launcher

pytestmark = [
    pytest.mark.usefixtures("no_mcp"),
    pytest.mark.skipif(sys.platform == "win32", reason="no sandbox on Windows"),
]

APPROVE = {"type": "approve"}
REJECT = {"type": "reject", "message": "not this one"}


def _off_the_loop() -> None:
    # The server refuses filesystem calls on its event loop.
    with pytest.raises(RuntimeError):
        asyncio.get_running_loop()


class Recording:
    """Runs the command in place and records the extra paths of each one."""

    name = "stand-in"

    def __init__(self):
        self.extra: list[tuple[str, ...]] = []
        self.refused: str | None = None

    def probe(self):
        return None

    def check(self, scope):
        # Deciding the state runs git and reads the config: off the loop too.
        _off_the_loop()
        return ()

    def refusal(self, scope):
        _off_the_loop()
        return self.refused if scope.extra else None

    def wrap(self, argv, scope, cwd):
        self.extra.append(tuple(str(e.path) for e in scope.extra))
        code = "import os, sys; os.execvp(sys.argv[1], sys.argv[1:])"
        return sandbox.Wrapped([sys.executable, "-c", code, *argv])


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    yield from fresh_sandbox(monkeypatch, tmp_path)


@pytest.fixture
def launcher(monkeypatch):
    return use_launcher(monkeypatch, Recording())


@pytest.fixture
def outside(tmp_path) -> Path:
    path = tmp_path / "outside"
    path.mkdir()
    return path


# The tools the model was last bound with.
BOUND: list = []


class _Scripted(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        BOUND[:] = tools
        return self


def _call(call_id, name, **args) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _agent(tmp_path, messages, **cfg):
    work = tmp_path / "ws"
    work.mkdir(exist_ok=True)
    config = EvoScientistConfig(
        enable_async_subagents=False, memory_workers_enabled=False, **cfg
    )
    return create_cli_agent(
        workspace=Workspace(work),
        config=config,
        chat_model=_Scripted(messages=iter([*messages, *[AIMessage("done")] * 4])),
        checkpointer=InMemorySaver(),
    )


def _config(*, granted=False, suppressed=False) -> dict:
    configurable = {"thread_id": "t", "hitl_suppressed": suppressed}
    if granted:
        configurable["hitl_approve_all"] = True
    return {"configurable": configurable}


def _resume(interrupt, *decisions) -> Command:
    return Command(resume={interrupt.id: {"decisions": list(decisions)}})


def _requests(result) -> list[str]:
    (interrupt,) = result["__interrupt__"]
    return [r["tool_call_id"] for r in interrupt.value["action_requests"]]


def _tool_text(result, call_id) -> str:
    return next(
        str(m.content)
        for m in result["messages"]
        if m.type == "tool" and m.tool_call_id == call_id
    )


# --------------------------------------------------------------------------- #
# Where the model is offered the field
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "run",
    [
        "sandboxed and attended",
        "sandboxed and attended, sync invoke",
        "no sandbox",
        "dangerous_mode",
        "never pauses",
    ],
)
async def test_the_field_is_offered_only_where_a_person_can_be_asked(
    monkeypatch, tmp_path, run
):
    if run != "no sandbox":
        use_launcher(monkeypatch, Recording())
    agent = _agent(tmp_path, [AIMessage("hi")], dangerous_mode=run == "dangerous_mode")
    value = {"messages": [("user", "go")]}
    config = _config(suppressed=run == "never pauses")

    if run.endswith("sync invoke"):
        await asyncio.to_thread(agent.invoke, value, config)
    else:
        await agent.ainvoke(value, config)

    tools = {t.name: t for t in BOUND if hasattr(t, "name")}
    schema = tools["execute"].tool_call_schema.model_json_schema()
    offered = run.startswith("sandboxed and attended")
    assert ("extra_write_paths" in schema["properties"]) is offered
    assert "extra_write_paths" not in schema["required"]
    assert ("a person approves each such call" in tools["execute"].description) is (
        offered
    )
    background = tools["run_in_background"].tool_call_schema.model_json_schema()
    assert "extra_write_paths" not in background["properties"]


# --------------------------------------------------------------------------- #
# A call that carries the field
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "where", ["main agent", "main agent, sync invoke", "sync sub-agent"]
)
async def test_an_approved_call_writes_its_paths_for_that_command_only(
    tmp_path, launcher, outside, where
):
    field = _call("c1", "execute", command="echo hi", extra_write_paths=[str(outside)])
    plain = _call("c2", "execute", command="echo again")
    script = [AIMessage("", tool_calls=[field]), AIMessage("", tool_calls=[plain])]
    if where == "sync sub-agent":
        task = _call("t1", "task", subagent_type="general-purpose", description="go")
        script = [AIMessage("", tool_calls=[task]), *script]
    agent = _agent(tmp_path, script)

    async def run(value):
        if where == "main agent, sync invoke":
            return await asyncio.to_thread(agent.invoke, value, _config())
        return await agent.ainvoke(value, _config())

    parked = await run({"messages": [("user", "go")]})
    assert _requests(parked) == ["c1"]
    request = parked["__interrupt__"][0].value["action_requests"][0]
    assert request["args"]["extra_write_paths"] == [str(outside)]
    second = await run(_resume(parked["__interrupt__"][0], APPROVE))
    await run(_resume(second["__interrupt__"][0], APPROVE))

    assert launcher.extra == [(str(outside.resolve()),), ()]


async def test_two_sub_agents_may_ask_at_once(tmp_path, launcher, outside):
    def both(name, **args):
        return [_call(f"{name}-{n}", name, **args) for n in (1, 2)]

    tasks = both("task", subagent_type="general-purpose", description="go")
    fields = both("execute", command="echo hi", extra_write_paths=[str(outside)])
    script = [AIMessage("", tool_calls=tasks)]
    script += [AIMessage("", tool_calls=[field]) for field in fields]
    agent = _agent(tmp_path, script)

    parked = await agent.ainvoke({"messages": [("user", "go")]}, config=_config())
    answers = {i.id: {"decisions": [APPROVE]} for i in parked["__interrupt__"]}
    assert (len(answers), launcher.extra) == (2, [])
    await agent.ainvoke(Command(resume=answers), _config())

    assert launcher.extra == [(str(outside.resolve()),)] * 2


def test_autoskills_refuses_a_call_that_carries_the_field(tmp_path, launcher, outside):
    from unittest.mock import patch

    from langgraph.prebuilt.tool_node import ToolCallRequest

    from EvoScientist.memory.agents import autoskills
    from EvoScientist.middleware import ExtraWritePathsMiddleware

    with patch.object(autoskills, "build_memory_agent_graph") as build:
        autoskills.build_autoskills_graph(workspace=Workspace(tmp_path / "ws"))
    (middleware,) = [
        m
        for m in build.call_args.kwargs["middleware"]
        if isinstance(m, ExtraWritePathsMiddleware)
    ]
    call = _call("c1", "execute", command="echo hi", extra_write_paths=[str(outside)])
    ran = []

    result = middleware.wrap_tool_call(
        ToolCallRequest(tool_call=call, tool=None, state={}, runtime=None), ran.append
    )

    assert "never pauses for a person" in result.content
    assert ran == []


def test_a_call_refused_before_the_card_stays_refused(tmp_path, launcher, outside):
    # The path may appear between the check and the call; the call was never
    # asked about, so it must not run with it.
    from langgraph.prebuilt.tool_node import ToolCallRequest

    from EvoScientist.middleware import ExtraWritePathsMiddleware
    from tests.fakes.sandbox import make_backend

    call = _call("c1", "execute", command="echo hi", extra_write_paths=[str(outside)])
    request = ToolCallRequest(
        tool_call=call,
        tool=None,
        state={"extra_write_paths_verdicts": {"c1": "refused earlier"}},
        runtime=None,
    )
    ran = []
    middleware = ExtraWritePathsMiddleware(make_backend(tmp_path))

    result = middleware.wrap_tool_call(request, ran.append)

    assert result.content == "refused earlier"
    assert ran == []


@pytest.mark.parametrize(
    ("value", "refusal"),
    [
        ("/somewhere", "must be a list of paths"),
        ([""], "must be a list of paths"),
        ([1], "must be a list of paths"),
        (["a\x00b"], "not a usable path"),
        (["a\ud800b"], "not a usable path"),
        (["config"], "EvoScientist's config folder"),
        (["data/sessions"], "EvoScientist's data folder"),
        (["memories"], "EvoScientist's memories folder"),
        (["link to data"], "EvoScientist's data folder"),
        (["/"], "the filesystem root"),
        (["launcher"], "the stand-in cannot"),
    ],
)
async def test_a_refused_call_gets_no_card_and_does_not_run(
    monkeypatch, tmp_path, launcher, outside, value, refusal
):
    memories = tmp_path / "elsewhere" / "memories"
    memories.mkdir(parents=True)
    monkeypatch.setattr(paths, "MEMORIES_DIR", memories)
    (tmp_path / "link").symlink_to(paths.DATA_DIR)
    named = {
        "config": str(paths.CONFIG_DIR),
        "data/sessions": str(Path(paths.DATA_DIR) / "sessions"),
        "memories": str(memories),
        "link to data": str(tmp_path / "link"),
        "launcher": str(outside),
    }
    if isinstance(value, list):
        value = [named.get(v, v) for v in value]
    if refusal == "the stand-in cannot":
        launcher.refused = refusal
    call = _call("c1", "execute", command="echo ran > ran.txt", extra_write_paths=value)
    agent = _agent(tmp_path, [AIMessage("", tool_calls=[call])])

    result = await agent.ainvoke({"messages": [("user", "go")]}, config=_config())

    assert not result.get("__interrupt__")
    (message,) = [m for m in result["messages"] if m.type == "tool"]
    assert refusal in message.content
    assert message.status == "error"
    assert launcher.extra == []
    assert not (tmp_path / "ws" / "ran.txt").exists()


@pytest.mark.parametrize(
    "run",
    ["never pauses", "no sandbox", "no sandbox, sync invoke", "run_in_background"],
)
async def test_a_call_carrying_the_field_where_it_is_not_offered_is_refused(
    monkeypatch, tmp_path, outside, run
):
    sandboxed = not run.startswith("no sandbox")
    launcher = use_launcher(monkeypatch, Recording()) if sandboxed else None
    tool = "run_in_background" if run == "run_in_background" else "execute"
    call = _call(
        "c1", tool, command="echo ran > ran.txt", extra_write_paths=[str(outside)]
    )
    agent = _agent(tmp_path, [AIMessage("", tool_calls=[call])])
    value = {"messages": [("user", "go")]}
    config = _config(suppressed=run == "never pauses")

    if run.endswith("sync invoke"):
        result = await asyncio.to_thread(agent.invoke, value, config)
    else:
        result = await agent.ainvoke(value, config)

    assert not result.get("__interrupt__")
    text = _tool_text(result, "c1")
    assert {
        "never pauses": "never pauses for a person",
        "no sandbox": "without the sandbox",
        "run_in_background": "does not take extra_write_paths",
    }[run.removesuffix(", sync invoke")] in text
    assert not (tmp_path / "ws" / "ran.txt").exists()
    if launcher is not None:
        assert launcher.extra == []


def test_the_check_is_not_a_graph_node(tmp_path):
    """One would use up a step of the run's limit on every reply."""
    nodes = _agent(tmp_path, []).get_graph().nodes
    assert "model" in nodes
    assert not [name for name in nodes if name.startswith("extra_write_paths")]


async def test_an_mcp_tool_named_execute_is_left_as_it_is(tmp_path, launcher):
    from EvoScientist.middleware import ExtraWritePathsMiddleware
    from tests.fakes.sandbox import make_backend

    schema = {"type": "object", "properties": {"code": {"type": "string"}}}
    tool = StructuredTool(
        name="execute", description="Runs code.", args_schema=schema, func=print
    )
    request = ModelRequest(
        model=_Scripted(messages=iter([])), messages=[], tools=[tool]
    )
    seen = []

    async def handler(request):
        seen.extend(request.tools)
        return ModelResponse(result=[AIMessage("hi")])

    await ExtraWritePathsMiddleware(make_backend(tmp_path)).awrap_model_call(
        request, handler
    )

    assert seen == [tool]


@pytest.mark.parametrize(
    ("call", "launches"),
    [
        (_call("c1", "delete", file_path="f.txt", extra_write_paths=["~"]), []),
        (_call("c1", "execute", command="echo hi", extra_write_paths=[]), [()]),
        (_call("c1", "execute", command="echo hi", extra_write_paths=None), [()]),
    ],
    ids=["the key on another tool", "an empty list", "null"],
)
async def test_a_call_without_the_field_runs_where_nobody_is_asked(
    tmp_path, launcher, call, launches
):
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "f.txt").write_text("x")
    agent = _agent(tmp_path, [AIMessage("", tool_calls=[call])])

    result = await agent.ainvoke(
        {"messages": [("user", "go")]}, config=_config(suppressed=True)
    )

    assert not result.get("__interrupt__")
    (message,) = [m for m in result["messages"] if m.type == "tool"]
    assert message.status == "success"
    assert launcher.extra == launches


@pytest.mark.parametrize("changed", [False, True])
async def test_the_card_shows_where_a_link_leads_and_that_is_what_is_bound(
    tmp_path, launcher, outside, changed
):
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "docs").symlink_to(outside)
    call = _call("c1", "execute", command="echo hi", extra_write_paths=["docs"])
    agent = _agent(tmp_path, [AIMessage("", tool_calls=[call])])

    parked = await agent.ainvoke({"messages": [("user", "go")]}, config=_config())
    (request,) = parked["__interrupt__"][0].value["action_requests"]
    assert request["args"]["extra_write_paths"] == [str(outside.resolve())]
    if changed:
        # The approved folder now leads elsewhere.
        (tmp_path / "elsewhere").mkdir()
        outside.rename(tmp_path / "outside-before")
        outside.symlink_to(tmp_path / "elsewhere")
    result = await agent.ainvoke(
        _resume(parked["__interrupt__"][0], APPROVE), _config()
    )

    if changed:
        assert "leads elsewhere than when it was approved" in _tool_text(result, "c1")
        assert launcher.extra == []
    else:
        assert launcher.extra == [(str(outside.resolve()),)]


async def test_paths_start_in_the_working_folder_and_at_home(
    monkeypatch, tmp_path, launcher
):
    home = tmp_path / "home"
    (home / "dotfiles").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    (tmp_path / "ws" / "runs" / "r1" / "sub").mkdir(parents=True)
    call = _call(
        "c1",
        "execute",
        command="echo hi",
        # The same folder twice is added once.
        extra_write_paths=["sub", "~/dotfiles", "./sub/"],
    )
    agent = create_cli_agent(
        work_dir=tmp_path / "ws" / "runs" / "r1",
        workspace=Workspace(tmp_path / "ws"),
        config=EvoScientistConfig(
            enable_async_subagents=False, memory_workers_enabled=False
        ),
        chat_model=_Scripted(
            messages=iter([AIMessage("", tool_calls=[call])] + [AIMessage("done")] * 3)
        ),
        checkpointer=InMemorySaver(),
    )

    parked = await agent.ainvoke({"messages": [("user", "go")]}, config=_config())
    await agent.ainvoke(_resume(parked["__interrupt__"][0], APPROVE), _config())

    expected = [
        str((tmp_path / "ws" / "runs" / "r1" / "sub").resolve()),
        str((home / "dotfiles").resolve()),
    ]
    (request,) = parked["__interrupt__"][0].value["action_requests"]
    assert request["args"]["extra_write_paths"] == expected
    assert launcher.extra == [tuple(expected)]


# --------------------------------------------------------------------------- #
# The session's "approve all" and a reviewer's edit
# --------------------------------------------------------------------------- #
async def test_a_card_waiting_while_auto_approve_is_turned_on_is_still_answered(
    tmp_path, launcher, outside
):
    calls = [
        _call("c1", "execute", command="echo plain > plain.txt"),
        _call("c2", "execute", command="echo hi", extra_write_paths=[str(outside)]),
    ]
    agent = _agent(tmp_path, [AIMessage("", tool_calls=calls)])

    parked = await agent.ainvoke({"messages": [("user", "go")]}, config=_config())
    assert _requests(parked) == ["c1", "c2"]
    result = await agent.ainvoke(
        _resume(parked["__interrupt__"][0], APPROVE, APPROVE), _config(suppressed=True)
    )

    assert not result.get("__interrupt__")
    assert (tmp_path / "ws" / "plain.txt").exists()
    assert sorted(launcher.extra) == [(), (str(outside.resolve()),)]


@pytest.mark.parametrize(
    ("decisions", "runs"),
    [((APPROVE, APPROVE), ["plain", "field"]), ((APPROVE, REJECT), ["plain"])],
)
async def test_under_the_grant_a_message_with_the_field_is_asked_whole(
    tmp_path, launcher, outside, decisions, runs
):
    calls = [
        _call("c1", "execute", command="echo plain > plain.txt"),
        _call(
            "c2",
            "execute",
            command="echo field > field.txt",
            extra_write_paths=[str(outside)],
        ),
    ]
    agent = _agent(tmp_path, [AIMessage("", tool_calls=calls)])

    parked = await agent.ainvoke(
        {"messages": [("user", "go")]}, config=_config(granted=True)
    )
    assert _requests(parked) == ["c1", "c2"]
    # The grant travels with an answer that approves every call only.
    granted = decisions == (APPROVE, APPROVE)
    result = await agent.ainvoke(
        _resume(parked["__interrupt__"][0], *decisions), _config(granted=granted)
    )

    assert not result.get("__interrupt__")
    assert sorted(p.stem for p in (tmp_path / "ws").glob("*.txt")) == sorted(runs)
    assert len(launcher.extra) == len(runs)


async def test_under_the_grant_a_refused_field_leaves_the_message_to_the_grant(
    tmp_path, launcher
):
    calls = [
        _call("c1", "execute", command="echo plain > plain.txt"),
        _call(
            "c2",
            "execute",
            command="echo field > field.txt",
            extra_write_paths=[str(paths.DATA_DIR)],
        ),
    ]
    agent = _agent(tmp_path, [AIMessage("", tool_calls=calls)])

    result = await agent.ainvoke(
        {"messages": [("user", "go")]}, config=_config(granted=True)
    )

    assert not result.get("__interrupt__")
    assert [p.stem for p in (tmp_path / "ws").glob("*.txt")] == ["plain"]
    assert "EvoScientist's data folder" in _tool_text(result, "c2")


@pytest.mark.parametrize(
    ("where", "model", "edited", "target", "refusal"),
    [
        ("main agent", "execute", "execute", "docs", None),
        ("sync sub-agent", "execute", "execute", "docs", None),
        ("after a refused call with the same id", "execute", "execute", "docs", None),
        ("main agent", "run_in_background", "execute", "docs", None),
        ("main agent", "execute", "execute", "data", "EvoScientist's data folder"),
        (
            "main agent",
            "execute",
            "run_in_background",
            "docs",
            "does not take extra_write_paths",
        ),
    ],
    ids=[
        "paths added",
        "paths added in a sub-agent",
        "an earlier refusal under a reused id",
        "renamed to execute",
        "edited to a refused path",
        "renamed to run_in_background",
    ],
)
async def test_a_reviewers_edit_is_checked_and_its_paths_are_added(
    tmp_path, launcher, outside, where, model, edited, target, refusal
):
    script = [
        AIMessage("", tool_calls=[_call("c1", model, command="echo ran > ran.txt")])
    ]
    if where == "sync sub-agent":
        task = _call("t1", "task", subagent_type="general-purpose", description="go")
        script.insert(0, AIMessage("", tool_calls=[task]))
    elif where.startswith("after a refused call"):
        # Refused before any card; the later call reuses its id.
        refused = _call(
            "c1", "execute", command="echo x", extra_write_paths=[str(paths.DATA_DIR)]
        )
        script.insert(0, AIMessage("", tool_calls=[refused]))
    agent = _agent(tmp_path, script)
    (tmp_path / "ws" / "docs").symlink_to(outside)
    path = str(paths.DATA_DIR) if target == "data" else target
    edit = {
        "type": "edit",
        "edited_action": {
            "name": edited,
            "args": {"command": "echo ran > ran.txt", "extra_write_paths": [path]},
        },
    }

    parked = await agent.ainvoke({"messages": [("user", "go")]}, config=_config())
    result = await agent.ainvoke(_resume(parked["__interrupt__"][0], edit), _config())

    if refusal:
        assert refusal in _tool_text(result, "c1")
        assert launcher.extra == []
    else:
        assert launcher.extra == [(str(outside.resolve()),)]
        assert (tmp_path / "ws" / "ran.txt").exists()
