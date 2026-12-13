"""``EvoSci acp``: sessions, turns, approvals and cancel, through the ACP
methods an editor calls, against a fake gateway."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from typing import Any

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
        self._answers = list(answers)
        self.on_ask: asyncio.Event = asyncio.Event()

    async def session_update(self, session_id: str, update: Any, **_kw: Any) -> None:
        self.updates.append(update)

    async def request_permission(
        self, session_id: str, tool_call: Any, options: list[Any], **_kw: Any
    ) -> RequestPermissionResponse:
        self.asked.append(SimpleNamespace(tool_call=tool_call, options=options))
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
    monkeypatch, tmp_path, config, gateway, editor, *, forms=False, **new_kwargs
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
    if forms:
        await agent.initialize(
            protocol_version=1,
            client_capabilities=ClientCapabilities(
                elicitation=ElicitationCapabilities(form=ElicitationFormCapabilities())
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
    edit = next(c for c in editor.updates[4].content if c.type == "diff")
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
    from EvoScientist.gateway.types import DEFAULT_GRAPH_ID

    key = Workspace(tmp_path).key
    mine = {"graph_id": DEFAULT_GRAPH_ID, "workspace_dir": key}
    stored = (
        [{"thread_id": f"t-{i:02}", "metadata": mine} for i in range(25)]
        + [{"thread_id": "other-folder", "metadata": {**mine, "workspace_dir": "/x"}}]
        + [{"thread_id": "other-graph", "metadata": {**mine, "graph_id": "other"}}]
    )

    async def search(*, metadata, limit, offset, **_kw):
        rows = [
            {**row, "updated_at": "2026-12-12T00:00:00Z"}
            for row in stored
            if all(row["metadata"].get(k) == v for k, v in metadata.items())
        ]
        return rows[offset : offset + limit]

    gateway = _stored(tmp_path)
    gateway.thread_store.client = SimpleNamespace(
        threads=SimpleNamespace(search=search)
    )
    agent = await _agent(monkeypatch, config, gateway, FakeEditor())

    first = await agent.list_sessions(cwd=str(tmp_path))
    second = await agent.list_sessions(cwd=str(tmp_path), cursor=first.next_cursor)

    assert [s.session_id for s in first.sessions] == [f"t-{i:02}" for i in range(20)]
    assert [s.session_id for s in second.sessions] == [
        f"t-{i:02}" for i in range(20, 25)
    ]
    assert second.next_cursor is None
    assert first.sessions[0].title == "hi there"
    assert first.sessions[0].cwd == str(Workspace(tmp_path).root)


async def test_list_without_a_folder_skips_threads_that_have_none(
    monkeypatch, tmp_path, config
):
    async def search(**_kw):
        return [
            {
                "thread_id": "t-1",
                "metadata": {"workspace_dir": Workspace(tmp_path).key},
            },
            {"thread_id": "t-2", "metadata": {}},
        ]

    gateway = _stored(tmp_path)
    gateway.thread_store.client = SimpleNamespace(
        threads=SimpleNamespace(search=search)
    )
    agent = await _agent(monkeypatch, config, gateway, FakeEditor())

    listed = await agent.list_sessions()

    assert [s.session_id for s in listed.sessions] == ["t-1"]


async def test_reopening_a_session_with_a_running_turn_is_refused(
    monkeypatch, tmp_path, config
):
    hold = asyncio.Event()
    gateway = _stored(tmp_path)
    gateway.stream = scripted_stream(
        [[{"type": "text", "content": "working"}]], hold=hold
    )
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)
    await agent.load_session(cwd=str(tmp_path), session_id="t-1")
    turn = asyncio.create_task(agent.prompt(session_id="t-1", prompt=_text("go")))
    async with asyncio.timeout(5):
        while not any(
            u.session_update == "agent_message_chunk" and u.content.text == "working"
            for u in editor.updates
        ):
            await asyncio.sleep(0)

    with pytest.raises(RequestError):
        await agent.resume_session(cwd=str(tmp_path), session_id="t-1")
    await agent.cancel(session_id="t-1")
    await asyncio.wait_for(turn, 5)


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
    # Close waits for the stopped turn: it has already answered.
    assert turn.done()
    response = turn.result()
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
    # Every start and check after sign-in uses the new credentials; the
    # session's folder is registered last.
    assert {provider for provider, _ in starts} == {"anthropic"}
    assert starts[0] == ("anthropic", None)
    assert starts[-1] == ("anthropic", tmp_path)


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

    # The start, sign-in's comparison, and (idle only) the restart.
    assert len(starts) == (3 if idle else 2)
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


async def test_cancel_while_a_turn_ends_leaves_the_session_usable(
    monkeypatch, tmp_path, config
):
    """A stop pressed while the turn sends its last updates has nothing left
    to stop: the prompt answers normally and the next one runs."""
    call = {"type": "tool_call", "name": "execute", "args": {}, "id": "c1"}
    gateway = FakeGraphGateway(stream=scripted_stream([[call, DONE], [DONE]]))
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)
    ending, release = asyncio.Event(), asyncio.Event()
    record = editor.session_update

    async def slow_last_update(session_id, update, **kw):
        if getattr(update, "status", None) == "failed":  # the open call closed
            ending.set()
            await release.wait()
        await record(session_id, update, **kw)

    editor.session_update = slow_last_update
    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("one")))
    await asyncio.wait_for(ending.wait(), 5)
    await agent.cancel(session_id=sid)
    release.set()
    first = await asyncio.wait_for(turn, 5)
    second = await agent.prompt(session_id=sid, prompt=_text("two"))

    assert (first.stop_reason, second.stop_reason) == ("end_turn", "end_turn")


async def test_a_cancelled_close_leaves_the_session_usable(
    monkeypatch, tmp_path, config
):
    hold = asyncio.Event()
    gateway = FakeGraphGateway(
        stream=scripted_stream(
            [[{"type": "text", "content": "working"}], [DONE]], hold=hold
        )
    )
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)
    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("go")))
    async with asyncio.timeout(5):
        while not editor.updates:
            await asyncio.sleep(0)

    closing = asyncio.create_task(agent.close_session(session_id=sid))
    await asyncio.sleep(0)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    await asyncio.wait_for(turn, 5)
    response = await agent.prompt(session_id=sid, prompt=_text("again"))

    assert response.stop_reason == "end_turn"


def test_a_reread_config_takes_a_saved_oauth_mode(monkeypatch):
    """What this process exported from the first config must not override the
    file the sign-in wizard saved; a variable the user set still does."""
    from EvoScientist.acp.agent import current_config
    from EvoScientist.config import settings
    from EvoScientist.config.settings import get_config_path

    monkeypatch.setattr(settings, "_ENV_ORIGINS", {})
    for name in (
        "EVOSCIENTIST_ANTHROPIC_AUTH_MODE",
        "EVOSCIENTIST_OPENAI_AUTH_MODE",
        "EVOSCIENTIST_MODEL_FALLBACKS",
    ):
        monkeypatch.delenv(name, raising=False)
    # Set before the process reads its config, as a user does.
    monkeypatch.setenv("EVOSCIENTIST_MODEL_FALLBACKS", "gpt-5:openai")
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("provider: anthropic\nanthropic_auth_mode: api_key\n")
    assert current_config().anthropic_auth_mode == "api_key"

    path.write_text("provider: anthropic\nanthropic_auth_mode: oauth\n")
    config = current_config()

    assert config.anthropic_auth_mode == "oauth"
    assert config.model_fallbacks == "gpt-5:openai"


@pytest.mark.parametrize(
    ("state", "stopped"), [("idle", True), ("unknown", False), ("active", False)]
)
def test_restart_after_sign_in_needs_a_server_confirmed_idle(
    monkeypatch, state, stopped
):
    import EvoScientist.acp.agent as agent_mod
    from EvoScientist.langgraph_dev import manager

    stops: list[object] = []
    record = SimpleNamespace(url="http://127.0.0.1:16174")
    monkeypatch.setattr(manager, "read_record", lambda **_kw: record)
    monkeypatch.setattr(manager, "owned_by_its_starter", lambda _r: False)
    monkeypatch.setattr(
        manager, "stop_server", lambda **kw: stops.append(kw["record"]) or 1234
    )
    monkeypatch.setattr(
        "EvoScientist.deploy.busy._probe_active_state", lambda _url: state
    )

    assert agent_mod._stop_idle_server() is stopped
    assert stops == ([record] if stopped else [])


async def test_signing_in_again_takes_the_new_provider_and_clears_old_notices(
    monkeypatch, tmp_path, config
):
    """Signing in with working credentials can still switch provider; an
    idle out-of-date server restarts and open sessions drop its notice."""
    import EvoScientist.acp.agent as agent_mod
    from EvoScientist.langgraph_dev.manager import CONFIG_DRIFT_MESSAGE

    switched = EvoScientistConfig(
        provider="deepseek", model="deepseek-chat", deepseek_api_key="k"
    )
    monkeypatch.setattr(agent_mod, "current_config", lambda: switched)
    monkeypatch.setattr(agent_mod, "_stop_idle_server", lambda: True)
    gateway = FakeGraphGateway(
        stream=scripted_stream([[DONE]]), generated_thread_ids=["s-1", "s-2"]
    )
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)
    # The server is already out of date when the session opens, so the
    # session holds the notice before signing in.
    drift: list[bool] = [True]
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project",
        lambda _config, _folder: SimpleNamespace(
            served=True, error=None, drift=bool(drift) and drift.pop()
        ),
    )
    sid = (await agent.new_session(cwd=str(tmp_path))).session_id
    drift.append(True)  # the wizard changed what the running server serves

    await agent.authenticate(method_id="evoscientist-onboard")
    fresh = await agent.new_session(cwd=str(tmp_path))
    await agent.prompt(session_id=sid, prompt=_text("hi"))

    model = next(o for o in fresh.config_options if o.id == "model")
    assert model.current_value == "deepseek:deepseek-chat"
    assert CONFIG_DRIFT_MESSAGE not in editor.messages()


def test_a_reread_config_drops_the_old_claude_sign_in_route(monkeypatch):
    """Switching from Claude sign-in to an API key: the ccproxy route this
    process exported earlier must not outlive it."""
    from EvoScientist.acp.agent import current_config
    from EvoScientist.config import settings
    from EvoScientist.config.settings import get_config_path, record_env_origin

    monkeypatch.setattr(settings, "_ENV_ORIGINS", {})
    monkeypatch.delenv("EVOSCIENTIST_ANTHROPIC_AUTH_MODE", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:18000/claude")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ccproxy-oauth")
    record_env_origin("ANTHROPIC_BASE_URL", "ccproxy")
    record_env_origin("ANTHROPIC_API_KEY", "ccproxy")
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("provider: anthropic\nanthropic_api_key: sk-real\n")

    current_config()

    assert "ANTHROPIC_BASE_URL" not in os.environ
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-real"


async def test_sign_in_checks_a_server_started_before_any_session(
    monkeypatch, tmp_path, config
):
    """The agent started the server with the old config; signing in before
    any session still finds it out of date and restarts it."""
    import EvoScientist.acp.agent as agent_mod

    monkeypatch.setattr(agent_mod, "current_config", lambda: config)
    stops: list[bool] = []
    monkeypatch.setattr(
        agent_mod, "_stop_idle_server", lambda: stops.append(True) or True
    )
    gateway = FakeGraphGateway()
    agent = await _agent(monkeypatch, config, gateway, FakeEditor())
    drift = [False, True]  # the start, then the check after sign-in
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project",
        lambda _config, _folder: SimpleNamespace(
            served=True, error=None, drift=bool(drift) and drift.pop(0)
        ),
    )
    agent.start_when_ready()

    await agent.authenticate(method_id="evoscientist-onboard")

    assert stops == [True]


async def test_drift_found_while_busy_reaches_open_sessions_once(
    monkeypatch, tmp_path, config
):
    import EvoScientist.acp.agent as agent_mod
    from EvoScientist.langgraph_dev.manager import CONFIG_DRIFT_MESSAGE

    monkeypatch.setattr(agent_mod, "current_config", lambda: config)
    monkeypatch.setattr(agent_mod, "_stop_idle_server", lambda: False)  # busy
    gateway = FakeGraphGateway(
        stream=scripted_stream([[DONE], [DONE]]), generated_thread_ids=["s-1", "s-2"]
    )
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)
    sid = (await agent.new_session(cwd=str(tmp_path))).session_id
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project",
        lambda _config, _folder: SimpleNamespace(served=True, error=None, drift=True),
    )

    await agent.authenticate(method_id="evoscientist-onboard")
    await agent.prompt(session_id=sid, prompt=_text("hi"))
    # Another session meets the same out-of-date server.
    await agent.new_session(cwd=str(tmp_path))
    await agent.prompt(session_id=sid, prompt=_text("again"))

    assert editor.messages().count(CONFIG_DRIFT_MESSAGE) == 1
