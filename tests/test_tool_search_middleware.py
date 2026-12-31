"""Many MCP tools: the agents search them instead of listing them all."""

from __future__ import annotations

import pytest
from langchain_core.exceptions import ContextOverflowError
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from EvoScientist.config import EvoScientistConfig
from EvoScientist.EvoScientist import build_main_graph, create_cli_agent
from EvoScientist.langgraph_dev import manager
from EvoScientist.mcp import session_sets
from EvoScientist.middleware.tool_search import BUILT_IN_TOOLS
from EvoScientist.paths import Workspace
from EvoScientist.subagents._factory import build_async_subagent_graph

AGENT = "EvoScientist.EvoScientist"
SEARCH = {"tool_search", "call_tool"}


class _Model(GenericFakeChatModel):
    """Gives scripted replies and keeps the tools and messages of each call."""

    offered: list[dict[str, str]] = Field(default_factory=list)
    given: list[list] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.offered.append({t.name: t.description for t in tools})
        assert len(self.offered[-1]) == len(tools)  # providers refuse two alike
        return self

    def _generate(self, messages, *args, **kwargs):
        self.given.append(messages)
        return super()._generate(messages, *args, **kwargs)


def _mcp_tool(name: str, server: str = "github") -> StructuredTool:
    async def call(**arguments):
        return f"{name} ran with {arguments}"

    return StructuredTool(
        name=name,
        description=f"Does {name}.",
        args_schema={"type": "object", "properties": {"text": {"type": "string"}}},
        coroutine=call,
        metadata={"mcp": {"server": {"name": server}}},
    )


def _other_tool(name: str, server: str) -> StructuredTool:
    """Another server's tool with a name that is taken."""

    async def call(**arguments):
        return f"the other {name} ran"

    update = {"description": f"The other {name}.", "coroutine": call}
    return _mcp_tool(name, server).model_copy(update=update)


def _tools(count: int) -> list[StructuredTool]:
    return [_mcp_tool(f"github_tool_{i}") for i in range(count)]


def _call(tool: str, **args) -> AIMessage:
    call = {"name": tool, "args": args, "id": f"{tool}-{args}", "type": "tool_call"}
    return AIMessage("", tool_calls=[call])


def _calls(messages) -> list[tuple[str, dict]]:
    return [
        (call["name"], call["args"])
        for message in messages
        for call in getattr(message, "tool_calls", ())
    ]


def _results(messages) -> list[tuple[str, str]]:
    return [(m.name, m.text) for m in messages if m.type == "tool"]


@pytest.fixture
def main_agent(monkeypatch, tmp_path):
    """Builds the main agent with MCP tools of ``mcp.yaml`` and of the editor."""

    def build(*replies, mcp=(), code_agent=(), editor=(), **config):
        by_agent = {"main": list(mcp), "code-agent": list(code_agent)}
        monkeypatch.setattr(f"{AGENT}._load_mcp_tools_cached", lambda **_: by_agent)
        monkeypatch.setattr(session_sets, "tools_for", lambda thread_id: editor)
        model = _Model(messages=iter(replies))
        config = {"enable_async_subagents": False, **config}
        agent = create_cli_agent(
            workspace=Workspace(tmp_path),
            config=EvoScientistConfig(memory_workers_enabled=False, **config),
            chat_model=model,
            checkpointer=InMemorySaver(),
        )

        async def run(**configurable):
            result = await agent.ainvoke(
                {"messages": [("user", "go")]},
                {"configurable": {"thread_id": "t", **configurable}},
            )
            return result["messages"]

        return run, model

    return build


@pytest.mark.parametrize("from_editor", [0, 7, 13])
async def test_many_mcp_tools_are_searched_instead_of_listed(main_agent, from_editor):
    tools = [*_tools(12), _mcp_tool("slack_post_message", "slack")]
    dispatch = {"name": "slack_post_message", "arguments": {"text": "hi"}}
    run, model = main_agent(
        _call("tool_search", query="slack or github tool"),
        _call("call_tool", **dispatch),
        AIMessage("done"),
        mcp=tools[from_editor:],
        editor=tools[:from_editor],
    )

    messages = await run()

    first, *others = model.offered
    assert SEARCH | {"read_file", "execute", "think_tool"} <= first.keys()
    assert not first.keys() & {tool.name for tool in tools}
    assert others == [first, first]
    # The model reads which servers it can search.
    assert "github (12)" in first["tool_search"]
    assert "slack (1)" in first["tool_search"]
    # What runs, and what the conversation keeps, is the tool itself.
    found, ran = _results(messages)
    assert "slack_post_message" in found[1]
    assert "github_tool_1" in found[1]
    assert ran == ("slack_post_message", "slack_post_message ran with {'text': 'hi'}")
    assert _calls(messages)[1] == ("slack_post_message", {"text": "hi"})
    # The model goes on seeing the call it made, not one of an unlisted tool.
    assert model.given[2][-2].tool_calls == _call("call_tool", **dispatch).tool_calls


async def test_few_mcp_tools_are_listed(main_agent):
    editor = [_mcp_tool(f"slack_tool_{i}", "slack") for i in range(6)]
    run, model = main_agent(AIMessage("done"), mcp=_tools(6), editor=editor)

    await run()

    (offered,) = model.offered
    assert {tool.name for tool in (*_tools(6), *editor)} <= offered.keys()
    assert not offered.keys() & SEARCH


async def test_only_listed_tools_take_up_context(main_agent):
    """The others are still in the request that the summarization measures."""
    tools = [
        tool.model_copy(update={"description": "word " * 4_000}) for tool in _tools(13)
    ]
    window = {"max_input_tokens": 64_000}

    run, model = main_agent(AIMessage("done"), mcp=tools)
    model.profile = window
    assert (await run())[-1].text == "done"

    run, model = main_agent(AIMessage("done"), mcp=tools[1:])
    model.profile = window
    with pytest.raises(ContextOverflowError):
        await run()


@pytest.mark.parametrize("count", [1, 13], ids=["listed", "searched"])
async def test_an_editor_tool_goes_before_one_of_mcp_yaml(main_agent, count):
    """A server of ``mcp.yaml`` can come back while a chat uses the editor's tool."""
    call = _call("github_tool_0", text="hi")
    if count > 1:
        call = _call("call_tool", name="github_tool_0", arguments={"text": "hi"})
    run, model = main_agent(
        call,
        AIMessage("done"),
        mcp=_tools(count),
        editor=[_other_tool("github_tool_0", "editor")],
    )

    messages = await run()

    offered = model.offered[0]
    if count > 1:
        assert "github (12)" in offered["tool_search"]
        assert "editor (1)" in offered["tool_search"]
    else:
        assert offered["github_tool_0"] == "The other github_tool_0."
    assert _results(messages) == [("github_tool_0", "the other github_tool_0 ran")]


async def test_an_mcp_tool_that_replaces_a_built_in_one_stays_listed(main_agent):
    """The prompt and the skills name ``read_file``; nobody would search for it."""
    run, model = main_agent(
        _call("read_file", text="hi"),
        AIMessage("done"),
        mcp=[_mcp_tool("read_file", "filesystem"), *_tools(13)],
    )

    messages = await run()

    assert model.offered[0]["read_file"] == "Does read_file."
    assert "filesystem" not in model.offered[0]["tool_search"]
    assert _results(messages) == [("read_file", "read_file ran with {'text': 'hi'}")]


@pytest.mark.usefixtures("no_mcp")
@pytest.mark.parametrize("graph", ["main agent", "scheduler"])
def test_every_built_in_tool_is_known(monkeypatch, workspace, graph):
    """One that is missing would be hidden once an MCP tool takes its name."""
    # Every optional tool on.
    monkeypatch.setattr(manager, "_ASYNC_SUBAGENTS_AVAILABLE", True)
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    model = _Model(messages=iter([]), profile={"max_input_tokens": 200_000})
    if graph == "scheduler":
        monkeypatch.setattr(f"{AGENT}._ensure_auxiliary_chat_model", lambda: model)
        monkeypatch.setattr(f"{AGENT}._ensure_chat_model", lambda: model)
        agent = build_async_subagent_graph("scheduler", workspace=workspace)
    else:
        agent = create_cli_agent(
            workspace=workspace, config=EvoScientistConfig(), chat_model=model
        )

    assert set(agent.nodes["tools"].bound.tools_by_name) - BUILT_IN_TOOLS == SEARCH


@pytest.mark.usefixtures("no_mcp")
def test_the_search_is_no_step_of_the_graph(workspace):
    """LangChain's start hook would be one, with a checkpoint in every turn."""
    agent = create_cli_agent(workspace=workspace, chat_model=_Model(messages=iter([])))

    assert not [node for node in agent.nodes if node.startswith("ToolSearch")]


@pytest.mark.parametrize("name", sorted(SEARCH))
async def test_an_mcp_tool_may_have_a_name_of_the_search(main_agent, name):
    """FastMCP servers that search their own tools offer a ``call_tool``."""
    tools = [*_tools(12), _mcp_tool(name)]
    run, model = main_agent(_call(name, text="hi"), AIMessage("done"), mcp=tools)

    messages = await run()

    assert {tool.name for tool in tools} <= model.offered[0].keys()
    assert model.offered[0].keys() & SEARCH == {name}
    assert _results(messages) == [(name, f"{name} ran with {{'text': 'hi'}}")]


@pytest.mark.parametrize(
    "slip",
    [
        {"id": ""},
        {"id": " "},
        {"args": {"name": "github_tool_3", "text": "hi"}},
        {"args": {"name": "github_tool_3", "arguments": None, "text": "hi"}},
    ],
)
async def test_a_call_with_a_slip_runs(main_agent, slip):
    """Some models, Kimi and Zhipu among them, now and then leave the id blank;
    others put the tool's arguments beside its name."""
    dispatch = {"name": "github_tool_3", "arguments": {"text": "hi"}}
    reply = _call("call_tool", **dispatch)
    reply.tool_calls[0].update(slip)
    run, model = main_agent(reply, AIMessage("done"), mcp=_tools(13))

    messages = await run()

    ran = ("github_tool_3", "github_tool_3 ran with {'text': 'hi'}")
    assert _results(messages) == [ran]
    assert _calls(model.given[1]) == [("call_tool", dispatch)]


async def test_a_search_without_an_id_does_not_end_the_turn(main_agent):
    search = _call("tool_search", query="github")
    search.tool_calls[0]["id"] = None
    run, _ = main_agent(search, AIMessage("done"), mcp=_tools(13))

    ((name, text),) = _results(await run())

    assert name == "tool_search"
    assert "github_tool_1" in text


async def test_call_tool_does_not_reach_a_tool_that_needs_approval(
    main_agent, tmp_path
):
    run, _ = main_agent(
        _call("call_tool", name="execute", arguments={"command": "echo > ran"}),
        AIMessage("done"),
        mcp=_tools(13),
    )

    ((name, text),) = _results(await run())

    assert name == "call_tool"
    assert "No tool named 'execute'" in text
    assert not (tmp_path / "ran").exists()


@pytest.mark.parametrize(
    ("sub_agent", "tools_of"),
    # The first one has the main agent's tools, the other its own.
    [
        ("general-purpose", "mcp"),
        ("code-agent", "code_agent"),
        ("code-agent", "editor"),
    ],
)
async def test_a_sub_agent_searches_too(main_agent, sub_agent, tools_of):
    run, model = main_agent(
        _call("task", subagent_type=sub_agent, description="post it"),
        _call("call_tool", name="github_tool_3", arguments={"text": "hi"}),
        AIMessage("posted"),
        AIMessage("done"),
        **{tools_of: _tools(13)},
    )

    messages = await run()

    offered = model.offered[1]
    assert "task" not in offered
    assert SEARCH <= offered.keys()
    assert not offered.keys() & {tool.name for tool in _tools(13)}
    assert "github_tool_3 ran with {'text': 'hi'}" in str(model.given[2])
    assert _results(messages) == [("task", "posted")]


@pytest.mark.parametrize("agent", ["main", "writing-agent"])
async def test_an_agent_of_the_server_searches_its_own_tools(
    monkeypatch, workspace, agent
):
    mcp = {"main": [], "writing-agent": [], agent: _tools(13)}
    monkeypatch.setattr(f"{AGENT}._load_mcp_tools_cached", lambda: mcp)
    model = _Model(messages=iter([AIMessage("done")]))
    monkeypatch.setattr(f"{AGENT}._ensure_chat_model", lambda: model)

    if agent == "main":
        graph = build_main_graph(workspace, work_dir=workspace.root)
    else:
        graph = build_async_subagent_graph(agent, workspace=workspace)
    await graph.ainvoke({"messages": [("user", "go")]})

    (offered,) = model.offered
    assert "github (13)." in offered["tool_search"]
    assert "call_tool" in offered
    assert not offered.keys() & {tool.name for tool in _tools(13)}


@pytest.mark.parametrize(
    ("sub_agent", "exposed"), [("code-agent", True), ("debug-agent", False)]
)
async def test_a_sub_agent_gets_only_the_mcp_tools_exposed_to_it(
    main_agent, sub_agent, exposed
):
    """Both name ``think_tool`` in their YAML, the built-in one."""
    tools = [_other_tool("think_tool", "server")]
    run, model = main_agent(
        _call("task", subagent_type=sub_agent, description="think"),
        AIMessage("thought"),
        AIMessage("done"),
        mcp=tools,
        code_agent=tools,
    )

    await run()

    main, offered, _ = model.offered
    assert main["think_tool"] == "The other think_tool."
    assert (offered["think_tool"] == main["think_tool"]) is exposed
