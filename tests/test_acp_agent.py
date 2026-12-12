"""``EvoSci acp``: sessions, turns, approvals and cancel, through the ACP
methods an editor calls, against a fake gateway."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from acp import RequestError
from acp.schema import (
    AcceptElicitationResponse,
    AllowedOutcome,
    ClientCapabilities,
    DeclineElicitationResponse,
    DeniedOutcome,
    ElicitationCapabilities,
    ElicitationFormCapabilities,
    EmbeddedResourceContentBlock,
    ImageContentBlock,
    RequestPermissionResponse,
    ResourceContentBlock,
    TextContentBlock,
    TextResourceContents,
)

from EvoScientist.acp.agent import EvoScientistAgent
from EvoScientist.acp.questions import OTHER
from EvoScientist.backends import HITL_SUPPRESSED_KEY, REJECT_WAIT_SECONDS
from EvoScientist.config.settings import EvoScientistConfig
from EvoScientist.paths import Workspace
from tests.fakes.common import FakeGraphGateway, close_result, no_config_rule
from tests.fakes.tui import DONE, parked_agent, scripted_stream


def _approval(name: str = "execute", args: dict | None = None, n: int = 1) -> dict:
    return {
        "type": "interrupt",
        "interrupt_id": f"approval-{n}",
        "action_requests": [
            {
                "name": name,
                "args": args or {"command": f"echo {n}"},
                "tool_call_id": f"call-{n}",
            }
        ],
    }


class FakeEditor:
    """The client side: records updates, answers permission requests."""

    def __init__(self, *answers: Any) -> None:
        self.updates: list[Any] = []
        self.asked: list[Any] = []
        self.forms: list[Any] = []
        self.sent: list[tuple[str, Any]] = []
        self._answers = list(answers)
        self.on_ask: asyncio.Event = asyncio.Event()

    async def session_update(self, session_id: str, update: Any, **_kw: Any) -> None:
        self.updates.append(update)
        self.sent.append((session_id, update))

    async def request_permission(
        self, session_id: str, tool_call: Any, options: list[Any], **_kw: Any
    ) -> RequestPermissionResponse:
        self.asked.append(
            SimpleNamespace(session_id=session_id, tool_call=tool_call, options=options)
        )
        self.on_ask.set()
        answer = self._answers.pop(0)
        if answer == "hold":
            await asyncio.Event().wait()
        if answer is None:
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        return RequestPermissionResponse(
            outcome=AllowedOutcome(outcome="selected", option_id=answer)
        )

    async def create_elicitation(self, message: str, mode: Any, **_kw: Any) -> Any:
        self.forms.append(mode)
        self.on_ask.set()
        answer = self._answers.pop(0)
        if answer == "hold":
            await asyncio.Event().wait()
        if answer is None:
            return DeclineElicitationResponse(action="decline")
        if isinstance(answer, Exception):
            raise answer
        return AcceptElicitationResponse(action="accept", content=answer)

    def messages(self) -> str:
        return "".join(
            u.content.text
            for u in self.updates
            if getattr(u, "session_update", None) == "agent_message_chunk"
        )

    def kinds(self) -> list[str]:
        return [u.session_update for u in self.updates]


@pytest.fixture
def config():
    return EvoScientistConfig(
        provider="anthropic", model="claude-sonnet-4-5", anthropic_api_key="sk-test"
    )


async def _session(
    monkeypatch,
    tmp_path,
    config,
    gateway,
    editor,
    *,
    forms=False,
    subagents=False,
    **new_kwargs,
):
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project",
        lambda _config, _folder: SimpleNamespace(served=True, error=None, drift=False),
    )
    monkeypatch.setattr(
        "EvoScientist.gateway.runtime.create_runtime_gateways",
        lambda **_kw: SimpleNamespace(graph_gateway=gateway),
    )
    agent = EvoScientistAgent(config)
    agent.on_connect(editor)
    if forms or subagents:
        from acp.schema import SubagentCapabilities

        await agent.initialize(
            protocol_version=1,
            client_capabilities=ClientCapabilities(
                elicitation=ElicitationCapabilities(form=ElicitationFormCapabilities())
                if forms
                else None,
                subagents=SubagentCapabilities() if subagents else None,
            ),
        )
    response = await agent.new_session(cwd=str(tmp_path), **new_kwargs)
    return agent, response.session_id


def _text(content: str) -> list[TextContentBlock]:
    return [TextContentBlock(type="text", text=content)]


async def test_prompt_streams_the_turn_as_updates(monkeypatch, tmp_path, config):
    diff = "--- /a.txt\n+++ /a.txt\n@@ -1 +1 @@\n-old\n+new\n"
    script = [
        [
            {"type": "thinking", "content": "hmm", "id": 0},
            {"type": "text", "content": "hello"},
            {
                "type": "tool_call",
                "name": "edit_file",
                "args": {"file_path": "/a.txt"},
                "id": "t1",
            },
            {
                "type": "tool_result",
                "name": "edit_file",
                "content": "ok",
                "success": True,
                "id": "t1",
            },
            {
                "type": "file_change",
                "id": "t1",
                "file_change": {"path": "/a.txt", "diff": diff},
            },
            {"type": "tool_selection", "tools": []},
            DONE,
        ]
    ]
    gateway = FakeGraphGateway(stream=scripted_stream(script))
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    response = await agent.prompt(session_id=sid, prompt=_text("go"))

    assert response.stop_reason == "end_turn"
    assert editor.kinds() == [
        "agent_thought_chunk",
        "agent_message_chunk",
        "tool_call",
        "tool_call_update",
        "tool_call_update",
    ]
    start = editor.updates[2]
    assert (start.kind, start.locations[0].path) == (
        "edit",
        str(Workspace(tmp_path).root / "a.txt"),
    )
    edit = editor.updates[4].content[0]
    assert (edit.path, edit.old_text, edit.new_text) == (
        str(Workspace(tmp_path).root / "a.txt"),
        "old\n",
        "new\n",
    )
    run = gateway.requests[0]
    assert run.message == "go"
    assert run.configurable_extra[HITL_SUPPRESSED_KEY] is False
    assert run.configurable_extra["model"] == "claude-sonnet-4-5"


async def test_approved_call_resumes_and_session_grant_covers_that_tool(
    monkeypatch, tmp_path, config
):
    no_config_rule(monkeypatch)
    script = [
        [_approval(n=1), DONE],
        [DONE],
        [_approval(n=2), DONE],
        [DONE],
    ]
    gateway = FakeGraphGateway(stream=scripted_stream(script))
    editor = FakeEditor("allow-session")
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    await agent.prompt(session_id=sid, prompt=_text("first"))
    response = await agent.prompt(session_id=sid, prompt=_text("second"))

    assert response.stop_reason == "end_turn"
    assert len(editor.asked) == 1
    assert editor.asked[0].tool_call.tool_call_id == "call-1"
    resumes = [
        r.message.resume for r in gateway.requests if not isinstance(r.message, str)
    ]
    assert resumes == [
        {"approval-1": {"decisions": [{"type": "approve"}]}},
        {"approval-2": {"decisions": [{"type": "approve"}]}},
    ]


@pytest.mark.parametrize(
    ("tool", "grantable"),
    [("execute", True), ("delete", False), ("schedule_task", False)],
)
async def test_permission_offers_a_session_grant_except_for_always_ask_tools(
    monkeypatch, tmp_path, config, tool, grantable
):
    no_config_rule(monkeypatch)
    gateway = FakeGraphGateway(
        stream=scripted_stream([[_approval(tool, {"paths": ["/x"]}), DONE], [DONE]])
    )
    editor = FakeEditor("allow")
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    await agent.prompt(session_id=sid, prompt=_text("go"))

    kinds = {option.kind for option in editor.asked[0].options}
    assert ("allow_always" in kinds) is grantable


async def test_mode_switch_clears_grants_and_auto_mode_skips_approval(
    monkeypatch, tmp_path, config
):
    no_config_rule(monkeypatch)
    script = [[_approval(n=1), DONE], [DONE], [DONE], [_approval(n=2), DONE], [DONE]]
    gateway = FakeGraphGateway(stream=scripted_stream(script))
    editor = FakeEditor("allow-session", "allow")
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    await agent.prompt(session_id=sid, prompt=_text("granted"))
    await agent.set_config_option(
        config_id="mode", session_id=sid, value="auto-approve"
    )
    await agent.prompt(session_id=sid, prompt=_text("auto"))
    await agent.set_session_mode(session_id=sid, mode_id="ask")
    await agent.prompt(session_id=sid, prompt=_text("asks again"))

    assert len(editor.asked) == 2
    suppressed = [
        r.configurable_extra[HITL_SUPPRESSED_KEY]
        for r in gateway.requests
        if isinstance(r.message, str)
    ]
    assert suppressed == [False, True, False]
    # Both ways of switching tell the editor the current mode.
    assert [
        u.current_mode_id
        for u in editor.updates
        if u.session_update == "current_mode_update"
    ] == ["auto-approve", "ask"]


async def test_reject_closes_the_pause_without_resuming(monkeypatch, tmp_path, config):
    no_config_rule(monkeypatch)
    agent_state = parked_agent()
    call = {"type": "tool_call", "name": "execute", "args": {}, "id": "call-1"}
    gateway = FakeGraphGateway(
        stream=scripted_stream([[call, _approval(), DONE]]), checkpoint=agent_state
    )
    editor = FakeEditor("reject")
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    response = await agent.prompt(session_id=sid, prompt=_text("go"))

    assert response.stop_reason == "end_turn"
    assert len(gateway.requests) == 1
    assert gateway.idle_waits[-1][1] == REJECT_WAIT_SECONDS
    written = [
        m.content
        for values, _ in agent_state.updates
        if isinstance(values, dict)
        for m in values["messages"]
    ]
    assert [close_result(text) for text in written] == [("asked", "rejected", True)]
    # The editor does not keep showing the rejected call as running.
    assert editor.updates[-1].tool_call_id == "call-1"
    assert editor.updates[-1].status == "failed"


async def test_answers_before_a_reject_still_run(monkeypatch, tmp_path, config):
    """Two pauses: the first allowed runs, then the turn ends and the rejected
    one is closed."""
    no_config_rule(monkeypatch)
    agent_state = parked_agent()
    script = [
        [_approval(n=1), _approval(n=2), DONE],
        [{"type": "text", "content": "ran 1"}, _approval(n=2), DONE],
    ]
    gateway = FakeGraphGateway(stream=scripted_stream(script), checkpoint=agent_state)
    editor = FakeEditor("allow", "reject")
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    response = await agent.prompt(session_id=sid, prompt=_text("go"))

    assert response.stop_reason == "end_turn"
    assert len(editor.asked) == 2
    assert [r.message.resume for r in gateway.requests[1:]] == [
        {"approval-1": {"decisions": [{"type": "approve"}]}}
    ]
    written = [
        m.content
        for values, _ in agent_state.updates
        if isinstance(values, dict)
        for m in values["messages"]
    ]
    assert [close_result(text)[1] for text in written] == ["rejected"]


async def test_questions_end_the_turn_as_a_message(monkeypatch, tmp_path, config):
    agent_state = parked_agent(name="ask_user")
    ask = {
        "type": "ask_user",
        "interrupt_id": "q-1",
        "questions": [{"question": "Which dataset?", "choices": ["A", "B"]}],
    }
    gateway = FakeGraphGateway(
        stream=scripted_stream([[ask, DONE]]), checkpoint=agent_state
    )
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    response = await agent.prompt(session_id=sid, prompt=_text("go"))

    assert response.stop_reason == "end_turn"
    assert "Which dataset?" in editor.messages()
    written = [
        m.content
        for values, _ in agent_state.updates
        if isinstance(values, dict)
        for m in values["messages"]
    ]
    assert [close_result(text)[1] for text in written] == ["unanswered"]


_FORM_QUESTION = {
    "type": "ask_user",
    "interrupt_id": "q-1",
    "tool_call_id": "ask-1",
    "questions": [
        {"question": "Your name?", "type": "text"},
        {
            "question": "Which dataset?",
            "type": "multiple_choice",
            "choices": [{"value": "A"}, {"value": "B"}],
        },
    ],
}


@pytest.mark.parametrize(
    ("answer", "resume"),
    [
        (
            {"q1": "Ada", "q2": OTHER, "q2_other": "C"},
            {"answers": ["Ada", "C"], "status": "answered"},
        ),
        (None, {"status": "cancelled"}),
    ],
)
async def test_questions_in_a_form_resume_the_agent(
    monkeypatch, tmp_path, config, answer, resume
):
    """A submitted form answers the questions; a declined one resumes as
    cancelled. Either way the agent carries on."""
    gateway = FakeGraphGateway(stream=scripted_stream([[_FORM_QUESTION, DONE], [DONE]]))
    editor = FakeEditor(answer)
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, editor, forms=True
    )

    response = await agent.prompt(session_id=sid, prompt=_text("go"))

    assert response.stop_reason == "end_turn"
    form = editor.forms[0]
    assert form.tool_call_id == "ask-1"
    assert form.requested_schema.properties["q2"].enum == ["A", "B", OTHER]
    assert form.requested_schema.required == ["q1", "q2"]
    assert gateway.requests[1].message.resume == {"q-1": resume}


async def test_refused_form_falls_back_to_a_message(monkeypatch, tmp_path, config):
    agent_state = parked_agent(name="ask_user")
    gateway = FakeGraphGateway(
        stream=scripted_stream([[_FORM_QUESTION, DONE]]), checkpoint=agent_state
    )
    editor = FakeEditor(RequestError(-32601, "Method not found"))
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, editor, forms=True
    )

    response = await agent.prompt(session_id=sid, prompt=_text("go"))

    assert response.stop_reason == "end_turn"
    assert "Which dataset?" in editor.messages()
    assert len(gateway.requests) == 1


async def test_subagent_form_is_shown_on_its_task_call(monkeypatch, tmp_path, config):
    start = {"type": "subagent_start", "instance_id": "i1", "tool_call_id": "task-1"}
    question = {**_FORM_QUESTION, "tool_call_id": "inner-ask", "instance_id": "i1"}
    gateway = FakeGraphGateway(
        stream=scripted_stream([[start, question, DONE], [DONE]])
    )
    editor = FakeEditor({"q1": "Ada", "q2": "A"})
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, editor, forms=True
    )

    await agent.prompt(session_id=sid, prompt=_text("go"))

    assert editor.forms[0].tool_call_id == "task-1"


async def test_cancel_while_a_form_is_open_stops_the_thread(
    monkeypatch, tmp_path, config
):
    gateway = FakeGraphGateway(stream=scripted_stream([[_FORM_QUESTION, DONE]]))
    editor = FakeEditor("hold")
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, editor, forms=True
    )

    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("go")))
    await asyncio.wait_for(editor.on_ask.wait(), 5)
    await agent.cancel(session_id=sid)
    response = await asyncio.wait_for(turn, 5)

    assert response.stop_reason == "cancelled"
    assert len(gateway.requests) == 1
    assert gateway.cancelled == [sid]


async def test_cancel_while_running_stops_the_thread(monkeypatch, tmp_path, config):
    hold = asyncio.Event()
    gateway = FakeGraphGateway(
        stream=scripted_stream([[{"type": "text", "content": "working"}]], hold=hold)
    )
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("go")))
    async with asyncio.timeout(5):
        while not editor.updates:
            await asyncio.sleep(0)
    await agent.cancel(session_id=sid)
    response = await asyncio.wait_for(turn, 5)

    assert response.stop_reason == "cancelled"
    assert gateway.cancelled == [sid]


async def test_editor_gone_while_streaming_stops_the_thread(
    monkeypatch, tmp_path, config
):
    """After stdin closes, the SDK fails every update sent to the editor."""
    gateway = FakeGraphGateway(
        stream=scripted_stream([[{"type": "text", "content": "working"}, DONE]])
    )
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    async def gone(*_args, **_kwargs):
        raise ConnectionError("Connection closed")

    editor.session_update = gone
    with pytest.raises(ConnectionError):
        await agent.prompt(session_id=sid, prompt=_text("go"))

    assert gateway.cancelled == [sid]


async def test_editor_leaving_mid_turn_stops_the_thread(monkeypatch, tmp_path, config):
    hold = asyncio.Event()
    gateway = FakeGraphGateway(
        stream=scripted_stream([[{"type": "text", "content": "working"}]], hold=hold)
    )
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("go")))
    async with asyncio.timeout(5):
        while not editor.updates:
            await asyncio.sleep(0)
    turn.cancel()  # what the SDK does when the connection closes
    with pytest.raises(asyncio.CancelledError):
        await turn

    assert gateway.cancelled == [sid]


@pytest.mark.parametrize("answer", ["hold", None])
async def test_cancel_at_a_permission_closes_the_pause(
    monkeypatch, tmp_path, config, answer
):
    """A ``session/cancel`` during the request, or the editor answering it
    as cancelled, stop the turn at the approval."""
    no_config_rule(monkeypatch)
    agent_state = parked_agent()
    gateway = FakeGraphGateway(
        stream=scripted_stream([[_approval(), DONE]]), checkpoint=agent_state
    )
    editor = FakeEditor(answer)
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("go")))
    await asyncio.wait_for(editor.on_ask.wait(), 5)
    await agent.cancel(session_id=sid)
    response = await asyncio.wait_for(turn, 5)

    assert response.stop_reason == "cancelled"
    assert len(gateway.requests) == 1
    written = [
        m.content
        for values, _ in agent_state.updates
        if isinstance(values, dict)
        for m in values["messages"]
    ]
    assert [close_result(text)[1] for text in written] == ["rejected"]


async def test_new_session_without_credentials_requires_auth(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    config = EvoScientistConfig(provider="openrouter", model="x", openrouter_api_key="")
    gateway = FakeGraphGateway()
    with pytest.raises(RequestError) as caught:
        await _session(monkeypatch, tmp_path, config, gateway, FakeEditor())
    assert caught.value.code == -32000
    assert gateway.requests == []


async def test_model_option_lists_only_providers_that_can_run(
    monkeypatch, tmp_path, config
):
    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env")
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project",
        lambda _config, _folder: SimpleNamespace(served=True, error=None, drift=False),
    )
    monkeypatch.setattr(
        "EvoScientist.gateway.runtime.create_runtime_gateways",
        lambda **_kw: SimpleNamespace(graph_gateway=FakeGraphGateway()),
    )
    agent = EvoScientistAgent(config)
    agent.on_connect(FakeEditor())
    response = await agent.new_session(cwd=str(tmp_path))

    model = next(o for o in response.config_options if o.id == "model")
    assert {group.group for group in model.options} == {"anthropic", "deepseek"}
    assert model.current_value == "anthropic:claude-sonnet-4-5"


async def test_prompt_content_blocks_become_the_message(monkeypatch, tmp_path, config):
    gateway = FakeGraphGateway(stream=scripted_stream([[DONE]]))
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, FakeEditor())

    await agent.prompt(
        session_id=sid,
        prompt=[
            TextContentBlock(type="text", text="look at"),
            ResourceContentBlock(
                type="resource_link",
                name="a",
                uri=(Workspace(tmp_path).root / "src" / "a.py").as_uri(),
            ),
            EmbeddedResourceContentBlock(
                type="resource",
                resource=TextResourceContents(
                    uri=(Workspace(tmp_path).root / "notes.md").as_uri(), text="body"
                ),
            ),
        ],
    )
    with pytest.raises(RequestError):
        await agent.prompt(
            session_id=sid,
            prompt=[ImageContentBlock(type="image", data="", mime_type="image/png")],
        )

    message = gateway.requests[0].message
    assert message.split("\n\n")[:2] == ["look at", "/src/a.py"]
    assert message.split("\n\n")[2] == "/notes.md\n```\nbody\n```"


# --- reopening, listing and removing sessions -------------------------------


def _stored(tmp_path, **store_kwargs) -> FakeGraphGateway:
    from langchain_core.messages import AIMessage, HumanMessage

    from tests.fakes.common import FakeThreadStore

    store = FakeThreadStore(
        metadata={"workspace_dir": Workspace(tmp_path).key},
        messages=[HumanMessage(content="hi there"), AIMessage(content="hello")],
        **store_kwargs,
    )
    return FakeGraphGateway(thread_store=store)


async def _agent(monkeypatch, config, gateway, editor) -> EvoScientistAgent:
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project",
        lambda _config, _folder: SimpleNamespace(served=True, error=None, drift=False),
    )
    monkeypatch.setattr(
        "EvoScientist.gateway.runtime.create_runtime_gateways",
        lambda **_kw: SimpleNamespace(graph_gateway=gateway),
    )
    agent = EvoScientistAgent(config)
    agent.on_connect(editor)
    return agent


@pytest.mark.parametrize(
    ("method", "replayed"), [("load_session", True), ("resume_session", False)]
)
@pytest.mark.parametrize("left_paused", [True, False])
async def test_reopened_session_replays_on_load_and_tells_of_a_left_pause(
    monkeypatch, tmp_path, config, method, replayed, left_paused
):
    gateway = _stored(tmp_path)
    if left_paused:
        gateway.checkpoint = parked_agent()
        gateway.checkpoint.interrupts = ({"id": "i-1"},)
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)

    response = await getattr(agent, method)(cwd=str(tmp_path), session_id="t-1")

    assert response.modes.current_mode_id == "ask"
    users = [
        u.content.text
        for u in editor.updates
        if u.session_update == "user_message_chunk"
    ]
    assert users == (["hi there"] if replayed else [])
    assert ("hello" in editor.messages()) is replayed
    assert ("another app" in editor.messages()) is left_paused
    # The reopened session takes prompts.
    gateway.stream = scripted_stream([[DONE]])
    await agent.prompt(session_id="t-1", prompt=_text("again"))
    assert gateway.requests[0].thread_id == "t-1"


@pytest.mark.parametrize(
    ("metadata", "code"),
    [(None, -32002), ({"workspace_dir": "/somewhere/else"}, -32602)],
)
async def test_load_refuses_unknown_sessions_and_other_folders(
    monkeypatch, tmp_path, config, metadata, code
):
    gateway = _stored(tmp_path)
    gateway.thread_store.metadata = metadata
    agent = await _agent(monkeypatch, config, gateway, FakeEditor())

    with pytest.raises(RequestError) as caught:
        await agent.load_session(cwd=str(tmp_path), session_id="t-1")

    assert caught.value.code == code


async def test_list_pages_the_folders_threads(monkeypatch, tmp_path, config):
    key = Workspace(tmp_path).key
    searches: list[dict] = []

    async def search(**kwargs):
        searches.append(kwargs)
        rows = [
            {
                "thread_id": f"t-{i}",
                "metadata": {"workspace_dir": key},
                "updated_at": "2026-12-12T00:00:00Z",
            }
            for i in range(20)
        ]
        rows[3]["metadata"] = {}  # no folder: not a session
        return rows

    gateway = _stored(tmp_path)
    gateway.thread_store.client = SimpleNamespace(
        threads=SimpleNamespace(search=search)
    )
    agent = await _agent(monkeypatch, config, gateway, FakeEditor())

    first = await agent.list_sessions(cwd=str(tmp_path))
    second = await agent.list_sessions(cwd=str(tmp_path), cursor=first.next_cursor)

    assert len(first.sessions) == 19
    assert first.sessions[0].title == "hi there"
    assert first.sessions[0].cwd == str(Workspace(tmp_path).root)
    assert [s["offset"] for s in searches] == [0, 20]
    assert searches[0]["metadata"]["workspace_dir"] == key
    assert second.next_cursor == "40"


async def test_close_stops_a_running_turn_and_delete_removes_the_thread(
    monkeypatch, tmp_path, config
):
    hold = asyncio.Event()
    gateway = FakeGraphGateway(
        stream=scripted_stream([[{"type": "text", "content": "working"}]], hold=hold)
    )
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)
    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("go")))
    async with asyncio.timeout(5):
        while not editor.updates:
            await asyncio.sleep(0)

    await agent.delete_session(session_id=sid)
    # Shielded: a timeout must not cancel the turn itself.
    response = await asyncio.wait_for(asyncio.shield(turn), 5)
    await agent.close_session(session_id="unknown")

    assert response.stop_reason == "cancelled"
    assert gateway.cancelled == [sid]
    assert ("delete_thread", sid) in gateway.thread_store.calls
    with pytest.raises(RequestError):
        await agent.prompt(session_id=sid, prompt=_text("gone"))


# --- signing in -------------------------------------------------------------


@pytest.mark.parametrize("terminal", [True, False])
async def test_initialize_offers_terminal_sign_in_only_to_editors_with_terminals(
    config, terminal
):
    from acp.schema import AuthCapabilities

    agent = EvoScientistAgent(config)
    response = await agent.initialize(
        protocol_version=1,
        client_capabilities=ClientCapabilities(
            auth=AuthCapabilities(terminal=terminal)
        ),
    )

    args = [m.args for m in response.auth_methods]
    assert args == ([["--onboard"]] if terminal else [])


async def test_sign_in_takes_the_new_config_and_then_starts_the_server(
    monkeypatch, tmp_path
):
    import EvoScientist.acp.agent as agent_mod

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    unconfigured = EvoScientistConfig(
        provider="openrouter", model="x", openrouter_api_key=""
    )
    configured = EvoScientistConfig(
        provider="anthropic", model="claude-sonnet-4-5", anthropic_api_key="sk-test"
    )
    on_disk = [unconfigured]
    monkeypatch.setattr(agent_mod, "current_config", lambda: on_disk[0])
    starts: list[Any] = []

    def serve(config, folder):
        starts.append((config.provider, folder))
        return SimpleNamespace(served=True, error=None, drift=False)

    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.serve_project", serve)
    gateway = FakeGraphGateway()
    monkeypatch.setattr(
        "EvoScientist.gateway.runtime.create_runtime_gateways",
        lambda **_kw: SimpleNamespace(graph_gateway=gateway),
    )
    agent = EvoScientistAgent(unconfigured)
    agent.on_connect(FakeEditor())

    agent.start_when_ready()
    with pytest.raises(RequestError) as before:
        await agent.authenticate(method_id="evoscientist-onboard")
    with pytest.raises(RequestError):  # an editor listing past sessions first
        await agent.list_sessions(cwd=str(tmp_path))
    on_disk[0] = configured  # the wizard saved config.yaml
    await agent.authenticate(method_id="evoscientist-onboard")
    await agent.new_session(cwd=str(tmp_path))

    assert before.value.code == -32000
    # The server first starts after sign-in, with the new credentials; then
    # the session's folder is registered.
    assert starts == [("anthropic", None), ("anthropic", tmp_path)]


async def test_server_with_older_settings_is_mentioned_once(
    monkeypatch, tmp_path, config
):
    from EvoScientist.langgraph_dev.manager import CONFIG_DRIFT_MESSAGE

    gateway = FakeGraphGateway(stream=scripted_stream([[DONE], [DONE]]))
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)
    # Only registering the folder finds the server's settings out of date.
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project",
        lambda _config, folder: SimpleNamespace(
            served=True, error=None, drift=folder is not None
        ),
    )
    sid = (await agent.new_session(cwd=str(tmp_path))).session_id

    await agent.prompt(session_id=sid, prompt=_text("one"))
    await agent.prompt(session_id=sid, prompt=_text("two"))

    assert editor.messages().count(CONFIG_DRIFT_MESSAGE) == 1


@pytest.mark.parametrize(("saved", "code"), [(True, 0), (False, 1)])
def test_acp_onboard_runs_the_wizard_and_exits(monkeypatch, saved, code):
    from typer.testing import CliRunner

    import EvoScientist.cli.commands as commands
    from EvoScientist.cli._app import app

    ran: list[bool] = []

    def wizard(**_kwargs):
        ran.append(True)
        return saved

    monkeypatch.setattr(commands, "_run_onboard_cli", wizard)
    result = CliRunner().invoke(app, ["acp", "--onboard"])

    assert ran == [True]
    assert result.exit_code == code


# --- sub-agents as child sessions --------------------------------------------

_START = {
    "type": "subagent_start",
    "name": "research",
    "description": "Find three papers",
    "instance_id": "i1",
    "tool_call_id": "task-1",
}


def _child_states(editor, sid):
    return [
        (u.session_id, u.state.state)
        for to, u in editor.sent
        if to == sid and u.session_update == "subagent_update"
    ]


async def test_subagent_work_goes_to_its_child_session(monkeypatch, tmp_path, config):
    script = [
        [
            {"type": "tool_call", "name": "task", "args": {}, "id": "task-1"},
            _START,
            {
                "type": "subagent_text",
                "subagent": "research",
                "content": "looking",
                "instance_id": "i1",
            },
            {
                "type": "subagent_tool_call",
                "subagent": "research",
                "name": "execute",
                "args": {"command": "ls"},
                "id": "in-1",
                "instance_id": "i1",
            },
            {
                "type": "subagent_tool_result",
                "subagent": "research",
                "name": "execute",
                "content": "a b",
                "success": True,
                "id": "in-1",
                "instance_id": "i1",
            },
            {"type": "subagent_end", "name": "research", "instance_id": "i1"},
            DONE,
        ]
    ]
    gateway = FakeGraphGateway(stream=scripted_stream(script))
    editor = FakeEditor()
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, editor, subagents=True
    )

    await agent.prompt(session_id=sid, prompt=_text("go"))

    child = f"{sid}/i1"
    announce = next(u for to, u in editor.sent if u.session_update == "subagent_update")
    assert (announce.session_id, announce.title, announce.description) == (
        child,
        "research",
        "Find three papers",
    )
    assert [u.session_update for to, u in editor.sent if to == child] == [
        "session_message",
        "agent_message_chunk",
        "tool_call",
        "tool_call_update",
    ]
    assert _child_states(editor, sid) == [(child, "running"), (child, "idle")]
    # The task is sent in the parent (editors draw the sub-agent's card there),
    # after the announce, and received in the child; each view links the other.
    parent_kinds = [u.session_update for to, u in editor.sent if to == sid]
    assert parent_kinds.index("subagent_update") < parent_kinds.index("session_message")
    sent = next(
        u
        for to, u in editor.sent
        if to == sid and u.session_update == "session_message"
    )
    received = next(
        u
        for to, u in editor.sent
        if to == child and u.session_update == "session_message"
    )
    assert sent.recipient_session_id == child
    assert received.sender_session_id == sid
    assert (sent.recipient_message_id, received.sender_message_id) == (
        received.message_id,
        sent.message_id,
    )
    # The parent's ``task`` card no longer carries the sub-agent's calls.
    assert not [
        u
        for to, u in editor.sent
        if to == sid
        and u.session_update != "session_message"
        and getattr(u, "content", None)
    ]


async def test_subagent_approval_is_asked_in_its_child_session(
    monkeypatch, tmp_path, config
):
    no_config_rule(monkeypatch)
    approval = {**_approval(), "instance_id": "i1", "subagent": "research"}
    paused_end = {
        "type": "subagent_end",
        "name": "research",
        "instance_id": "i1",
        "paused": True,
    }
    gateway = FakeGraphGateway(
        stream=scripted_stream([[_START, approval, paused_end, DONE]]),
        checkpoint=parked_agent(),
    )
    editor = FakeEditor("reject")
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, editor, subagents=True
    )

    await agent.prompt(session_id=sid, prompt=_text("go"))

    child = f"{sid}/i1"
    asked = editor.asked[0]
    assert (asked.session_id, asked.tool_call.tool_call_id) == (child, "call-1")
    assert _child_states(editor, sid) == [
        (child, "running"),
        (child, "requires_action"),  # paused at the approval
        (child, "requires_action"),  # while the editor asks
        (child, "running"),
        (child, "idle"),  # the turn ended
    ]


async def test_requests_naming_a_child_session_are_refused(
    monkeypatch, tmp_path, config
):
    gateway = FakeGraphGateway(stream=scripted_stream([[_START, DONE]]))
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, FakeEditor(), subagents=True
    )
    await agent.prompt(session_id=sid, prompt=_text("go"))

    child = f"{sid}/i1"
    for call in (
        agent.close_session(session_id=child),
        agent.delete_session(session_id=child),
        agent.load_session(cwd=str(tmp_path), session_id=child),
        agent.prompt(session_id=child, prompt=_text("hi")),
    ):
        with pytest.raises(RequestError) as caught:
            await call
        assert caught.value.code == -32602
    await agent.cancel(session_id=child)  # a notification: ignored


# --- the editor's MCP servers -------------------------------------------------


class _FakeMCP:
    made: ClassVar[list[_FakeMCP]] = []

    def __init__(self, url, thread_id, servers, cwd):
        self.thread_id, self.servers, self.cwd = thread_id, servers, cwd
        self.statuses = {
            "good": {"status": "connected"},
            "bad": {"status": "failed", "error": "boom"},
        }
        self.attached = asyncio.Event()
        self.attached.set()
        self.closed = False
        _FakeMCP.made.append(self)

    def failures(self):
        return [
            f"{n}: {s['error']}"
            for n, s in self.statuses.items()
            if s["status"] != "connected"
        ]

    async def close(self):
        self.closed = True


async def test_editor_mcp_servers_attach_report_failures_once_and_close(
    monkeypatch, tmp_path, config
):
    from acp.schema import EnvVariable, McpServerStdio

    monkeypatch.setattr("EvoScientist.acp.mcp.SessionMCP", _FakeMCP)
    _FakeMCP.made = []
    gateway = FakeGraphGateway(stream=scripted_stream([[DONE], [DONE]]))
    editor = FakeEditor()
    server = McpServerStdio(
        name="good",
        command="node",
        args=["s.js"],
        env=[EnvVariable(name="K", value="v")],
    )
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, editor, mcp_servers=[server]
    )

    await agent.prompt(session_id=sid, prompt=_text("one"))
    await agent.prompt(session_id=sid, prompt=_text("two"))
    await agent.close_session(session_id=sid)

    held = _FakeMCP.made[0]
    assert held.thread_id == sid
    assert held.cwd == str(Workspace(tmp_path).root)
    assert held.servers == [
        {
            "name": "good",
            "transport": "stdio",
            "command": "node",
            "args": ["s.js"],
            "env": {"K": "v"},
        }
    ]
    assert editor.messages().count("bad: boom") == 1
    assert held.closed


@pytest.mark.parametrize(
    ("server", "expected"),
    [
        (
            {
                "type": "http",
                "name": "h",
                "url": "https://x",
                "headers": [{"name": "A", "value": "1"}],
            },
            {
                "name": "h",
                "transport": "streamable_http",
                "url": "https://x",
                "headers": {"A": "1"},
            },
        ),
        (
            {"type": "sse", "name": "s", "url": "https://y", "headers": []},
            {"name": "s", "transport": "sse", "url": "https://y", "headers": {}},
        ),
    ],
)
def test_editor_url_servers_become_loader_entries(server, expected):
    from EvoScientist.acp.mcp import editor_servers

    assert editor_servers([server]) == [expected]


async def test_attaching_that_keeps_failing_is_reported(monkeypatch):
    import EvoScientist.acp.mcp as acp_mcp

    def refuse(_url):
        raise RuntimeError("the server is older than this EvoScientist")

    monkeypatch.setattr(acp_mcp, "_secret_headers", refuse)
    held = acp_mcp.SessionMCP("http://127.0.0.1:1", "t-1", [], "/w")
    try:
        await asyncio.wait_for(held.attached.wait(), 5)
        assert held.failures() == [
            "the editor's MCP servers: could not attach them (the server is older "
            "than this EvoScientist)"
        ]
    finally:
        held.stop()


@pytest.mark.parametrize("idle", [True, False])
async def test_sign_in_restarts_an_out_of_date_server_only_when_idle(
    monkeypatch, tmp_path, idle
):
    import EvoScientist.acp.agent as agent_mod
    from EvoScientist.langgraph_dev.manager import CONFIG_DRIFT_MESSAGE

    configured = EvoScientistConfig(
        provider="anthropic", model="claude-sonnet-4-5", anthropic_api_key="sk-test"
    )
    monkeypatch.setattr(agent_mod, "current_config", lambda: configured)
    starts: list[bool] = []

    def serve(_config, folder):
        # The first start finds the server another run left with old settings.
        drift = folder is None and not starts
        if folder is None:
            starts.append(drift)
        return SimpleNamespace(served=True, error=None, drift=drift)

    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.serve_project", serve)
    monkeypatch.setattr(agent_mod, "_stop_idle_server", lambda: idle)
    gateway = FakeGraphGateway(stream=scripted_stream([[DONE]]))
    monkeypatch.setattr(
        "EvoScientist.gateway.runtime.create_runtime_gateways",
        lambda **_kw: SimpleNamespace(graph_gateway=gateway),
    )
    unconfigured = EvoScientistConfig(
        provider="openrouter", model="x", openrouter_api_key=""
    )
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    editor = FakeEditor()
    agent = EvoScientistAgent(unconfigured)
    agent.on_connect(editor)

    await agent.authenticate(method_id="evoscientist-onboard")
    sid = (await agent.new_session(cwd=str(tmp_path))).session_id
    await agent.prompt(session_id=sid, prompt=_text("hi"))

    assert len(starts) == (2 if idle else 1)
    assert (CONFIG_DRIFT_MESSAGE in editor.messages()) is not idle


async def test_cancelled_session_new_does_not_cancel_the_server_start(
    monkeypatch, tmp_path, config
):
    """The start is shared: one editor request giving up must not end it."""
    import threading

    release = threading.Event()

    def serve(_config, _folder):
        release.wait(5)
        return SimpleNamespace(served=True, error=None, drift=False)

    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.serve_project", serve)
    gateway = FakeGraphGateway()
    monkeypatch.setattr(
        "EvoScientist.gateway.runtime.create_runtime_gateways",
        lambda **_kw: SimpleNamespace(graph_gateway=gateway),
    )
    agent = EvoScientistAgent(config)
    agent.on_connect(FakeEditor())

    first = asyncio.create_task(agent.new_session(cwd=str(tmp_path)))
    await asyncio.sleep(0.05)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    response = await asyncio.wait_for(agent.new_session(cwd=str(tmp_path)), 5)

    assert response.session_id
