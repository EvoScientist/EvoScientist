"""``EvoSci acp``: sessions, turns, approvals and cancel, through the ACP
methods an editor calls, against a fake gateway."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock
from urllib.parse import urlsplit

import pytest
from acp import PROTOCOL_VERSION, RequestError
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
        lambda _config, _folder: SimpleNamespace(served=True, error=None),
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
        lambda _config, _folder: SimpleNamespace(served=True, error=None),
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

    root = Workspace(tmp_path).root
    local_uri = (root / "src" / "a b.py").as_uri()
    outside_uri = root.with_name(f"{root.name}-outside").joinpath("a.py").as_uri()
    remote_uri = "https://example.invalid/notes"

    await agent.prompt(
        session_id=sid,
        prompt=[
            TextContentBlock(type="text", text="look at"),
            ResourceContentBlock(
                type="resource_link",
                name="a",
                uri=urlsplit(local_uri)._replace(netloc="localhost").geturl(),
            ),
            EmbeddedResourceContentBlock(
                type="resource",
                resource=TextResourceContents(
                    uri=(root / "notes.md").as_uri(), text="body"
                ),
            ),
            ResourceContentBlock(type="resource_link", name="outside", uri=outside_uri),
            ResourceContentBlock(type="resource_link", name="remote", uri=remote_uri),
        ],
    )
    with pytest.raises(RequestError) as caught:
        await agent.prompt(
            session_id=sid,
            prompt=[ImageContentBlock(type="image", data="", mime_type="image/png")],
        )

    assert caught.value.code == -32602
    (run,) = gateway.requests
    assert run.message.split("\n\n") == [
        "look at",
        "/src/a b.py",
        "/notes.md\n```\nbody\n```",
        outside_uri,
        remote_uri,
    ]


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
    try:
        await asyncio.wait_for(ending.wait(), 5)
        with pytest.raises(RequestError, match="already running") as caught:
            await agent.prompt(session_id=sid, prompt=_text("overlapping"))
        assert caught.value.code == -32602
        await agent.cancel(session_id=sid)
    finally:
        release.set()
    first = await asyncio.wait_for(turn, 5)
    second = await agent.prompt(session_id=sid, prompt=_text("two"))

    assert (first.stop_reason, second.stop_reason) == ("end_turn", "end_turn")


async def test_initialize_advertises_supported_prompt_content_without_starting_server(
    monkeypatch, config
):
    agent = EvoScientistAgent(config)
    start_server = Mock()
    monkeypatch.setattr(agent, "start_server", start_server)

    response = await agent.initialize(protocol_version=0)

    start_server.assert_not_called()
    assert response.protocol_version == PROTOCOL_VERSION
    assert response.agent_capabilities.prompt_capabilities.embedded_context is True
    assert not response.agent_capabilities.prompt_capabilities.image
    assert not response.agent_capabilities.prompt_capabilities.audio


@pytest.mark.parametrize("raises", [False, True], ids=["unavailable", "exception"])
async def test_failed_server_start_can_be_retried(
    monkeypatch, tmp_path, config, raises
):
    def serve(_config, folder):
        if folder is None and next(start_outcomes):
            if raises:
                raise RuntimeError("startup failed")
            return SimpleNamespace(served=False, error="startup failed")
        return SimpleNamespace(served=True)

    start_outcomes = iter([True, False])
    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.serve_project", serve)
    gateway = FakeGraphGateway(generated_thread_ids=["retry-thread"])
    monkeypatch.setattr(
        "EvoScientist.gateway.runtime.create_runtime_gateways",
        lambda **_kw: SimpleNamespace(graph_gateway=gateway),
    )
    agent = EvoScientistAgent(config)

    with pytest.raises(RequestError, match="startup failed") as caught:
        await agent.new_session(cwd=str(tmp_path))
    assert caught.value.code == -32603
    assert (await agent.new_session(cwd=str(tmp_path))).session_id == "retry-thread"


async def test_model_selection_updates_only_the_requested_session(
    monkeypatch, tmp_path, config
):
    default_model = config.model
    model = "local-model:quantized"
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://example.invalid")
    monkeypatch.setattr(
        "EvoScientist.llm.registry.list_model_picker_entries",
        AsyncMock(return_value=[(model, model, "ollama")]),
    )
    gateway = FakeGraphGateway(events=[DONE], generated_thread_ids=["first", "second"])
    first_folder = tmp_path / "first"
    second_folder = tmp_path / "second"
    first_folder.mkdir()
    second_folder.mkdir()
    editor = FakeEditor()
    agent, first = await _session(monkeypatch, first_folder, config, gateway, editor)
    second = await agent.new_session(cwd=str(second_folder))
    initial = next(option for option in second.config_options if option.id == "model")
    assert initial.current_value == f"anthropic:{default_model}"
    assert {option.value for group in initial.options for option in group.options} == {
        f"anthropic:{default_model}",
        f"ollama:{model}",
    }

    result = await agent.set_config_option(
        session_id=first, config_id="model", value=f"ollama:{model}"
    )
    selected = next(option for option in result.config_options if option.id == "model")
    assert selected.current_value == f"ollama:{model}"

    await agent.prompt(session_id=first, prompt=_text("first turn"))
    await agent.prompt(session_id=second.session_id, prompt=_text("second turn"))

    assert [
        (
            run.thread_id,
            run.target.workspace_dir,
            run.configurable_extra["model_provider"],
            run.configurable_extra["model"],
        )
        for run in gateway.requests
    ] == [
        (first, str(Workspace(first_folder).root), "ollama", model),
        (
            second.session_id,
            str(Workspace(second_folder).root),
            "anthropic",
            default_model,
        ),
    ]


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("model", "missing-provider"),
        ("model", "anthropic:unlisted"),
        ("mode", "invalid"),
        ("mode", True),
        ("unknown", "ask"),
    ],
)
async def test_invalid_config_options_leave_the_session_unchanged(
    monkeypatch, tmp_path, config, option, value
):
    gateway = FakeGraphGateway(events=[DONE])
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    with pytest.raises(RequestError) as caught:
        await agent.set_config_option(session_id=sid, config_id=option, value=value)
    assert caught.value.code == -32602
    assert editor.updates == []

    await agent.prompt(session_id=sid, prompt=_text("go"))
    (run,) = gateway.requests
    assert run.configurable_extra["model"] == config.model
    assert run.configurable_extra[HITL_SUPPRESSED_KEY] is False


async def test_new_session_rejects_relative_working_directory(monkeypatch, config):
    agent = EvoScientistAgent(config)
    start_server = Mock()
    monkeypatch.setattr(agent, "start_server", start_server)

    with pytest.raises(RequestError, match="absolute path") as caught:
        await agent.new_session(cwd="relative/project")
    assert caught.value.code == -32602
    start_server.assert_not_called()


@pytest.mark.parametrize("flag", ["auto_approve", "auto_mode"])
async def test_new_session_starts_in_auto_approve_when_configured(
    monkeypatch, tmp_path, config, flag
):
    setattr(config, flag, True)
    gateway = FakeGraphGateway(events=[DONE])
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, FakeEditor())

    await agent.prompt(session_id=sid, prompt=_text("go"))

    (run,) = gateway.requests
    assert run.configurable_extra[HITL_SUPPRESSED_KEY] is True
