"""``EvoSci acp``: sessions, turns, approvals and cancel, through the ACP
methods an editor calls, against a fake gateway."""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock
from urllib.parse import quote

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
from EvoScientist.backends import (
    HITL_SUPPRESSED_KEY,
    REJECT_WAIT_NOTICE_GRACE_SECONDS,
)
from EvoScientist.config.settings import EvoScientistConfig
from EvoScientist.langgraph_dev.manager import (
    ServerRecord,
    ServerResult,
    serve_project,
)
from EvoScientist.paths import Workspace, file_tool_path
from tests.fakes.common import FakeGraphGateway, close_result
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

    def sent_to(self, session_id: str) -> list[Any]:
        return [update for to, update in self.sent if to == session_id]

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


_SIZES = {"gpt-6-astra": 272_000}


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
        lambda _config, _folder: ServerResult(served=True),
    )
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.ask",
        lambda _url: "own",
    )
    monkeypatch.setattr(
        "EvoScientist.gateway.runtime.create_runtime_gateways",
        lambda **_kw: SimpleNamespace(graph_gateway=gateway),
    )
    # Building a real model takes seconds the first time.
    monkeypatch.setattr(
        "EvoScientist.llm.models.get_chat_model",
        lambda name, _provider: SimpleNamespace(
            profile={"max_input_tokens": _SIZES.get(name)}
        ),
    )
    monkeypatch.setattr("EvoScientist.acp.agent.current_config", lambda: config)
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
    result = editor.updates[3]
    assert (result.status, result.content[0].content.text) == ("completed", "ok")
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
    script = [
        [_approval(n=1), DONE],
        [DONE],
        [_approval(n=2), DONE],
        [_approval("run_in_background", n=3), DONE],
        [DONE],
    ]
    gateway = FakeGraphGateway(stream=scripted_stream(script))
    editor = FakeEditor("allow-session", "allow")
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    await agent.prompt(session_id=sid, prompt=_text("first"))
    response = await agent.prompt(session_id=sid, prompt=_text("second"))

    assert response.stop_reason == "end_turn"
    assert [a.tool_call.tool_call_id for a in editor.asked] == ["call-1", "call-3"]
    resumes = [
        r.message.resume for r in gateway.requests if not isinstance(r.message, str)
    ]
    assert resumes == [
        {f"approval-{n}": {"decisions": [{"type": "approve"}]}} for n in (1, 2, 3)
    ]


@pytest.mark.parametrize(
    ("setting", "asked"),
    [({"shell_allow_list": "echo"}, 0), ({"dangerous_mode": True}, 1)],
)
async def test_ask_mode_follows_the_allow_list_and_no_blanket_approval(
    monkeypatch, tmp_path, config, setting, asked
):
    gateway = FakeGraphGateway(stream=scripted_stream([[_approval(), DONE], [DONE]]))
    editor = FakeEditor("allow")
    agent, sid = await _session(
        monkeypatch, tmp_path, replace(config, **setting), gateway, editor
    )
    await agent.set_session_mode(session_id=sid, mode_id="ask")

    await agent.prompt(session_id=sid, prompt=_text("go"))

    assert len(editor.asked) == asked
    assert len(gateway.requests) == 2


@pytest.mark.parametrize(
    ("tool", "args", "grantable"),
    [
        ("execute", {"paths": ["/x"]}, True),
        ("delete", {"paths": ["/x"]}, False),
        ("schedule_task", {"paths": ["/x"]}, False),
        ("start_async_task", {"paths": ["/x"]}, False),
        (
            "execute",
            {"command": "echo", "extra_write_paths": ["/x, /y", "~/y", '/q"r']},
            False,
        ),
    ],
)
async def test_permission_offers_a_session_grant_except_for_always_ask_tools(
    monkeypatch, tmp_path, config, tool, args, grantable
):
    gateway = FakeGraphGateway(
        stream=scripted_stream([[_approval(tool, args), DONE], [DONE]])
    )
    editor = FakeEditor("allow")
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    await agent.prompt(session_id=sid, prompt=_text("go"))

    kinds = {option.kind for option in editor.asked[0].options}
    assert ("allow_always" in kinds) is grantable
    # The paths in full, also where only the title is shown (a folded call),
    # each quoted: a path may hold ", " or a quote.
    if "extra_write_paths" in args:
        assert editor.asked[0].tool_call.title.endswith(
            '(also writes "/x, /y", "~/y", "/q\\"r")'
        )


@pytest.mark.parametrize(
    ("answer", "tool", "asked"),
    [
        ("the grant", "execute", True),
        ("auto mode", "execute", True),
        # The key on another tool is not the field: Auto mode answers as today.
        ("auto mode", "delete", False),
    ],
)
async def test_no_automatic_answer_approves_extra_write_paths(
    monkeypatch, tmp_path, config, answer, tool, asked
):
    field = {"command": "echo 2", "extra_write_paths": ["/x"]}
    script = [[_approval(n=1), DONE], [DONE], [_approval(tool, field, n=2), DONE]]
    gateway = FakeGraphGateway(stream=scripted_stream([*script, [DONE]]))
    first = "allow-session" if answer == "the grant" else "allow"
    editor = FakeEditor(first, "allow")
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    await agent.prompt(session_id=sid, prompt=_text("first"))
    if answer == "auto mode":
        await agent.set_config_option(
            config_id="mode", session_id=sid, value="auto-approve"
        )
    await agent.prompt(session_id=sid, prompt=_text("second"))

    expected = ["call-1", "call-2"] if asked else ["call-1"]
    assert [a.tool_call.tool_call_id for a in editor.asked] == expected


async def test_mode_switch_clears_grants_and_auto_mode_skips_approval(
    monkeypatch, tmp_path, config
):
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


async def test_auto_approve_picked_at_a_permission_covers_the_rest_of_the_turn(
    monkeypatch, tmp_path, config
):
    """With the command rules of that mode: a dangerous command is refused, and
    its card ends before the others run."""
    batch = _approval()
    for n, name, args in [
        (2, "delete", {"paths": ["/x"]}),
        (3, "execute", {"command": "echo true | bash"}),
    ]:
        batch["action_requests"] += _approval(name, args, n=n)["action_requests"]
    call = {"type": "tool_call", "name": "execute", "args": {}, "id": "call-3"}
    ran = {"type": "text", "content": "ran"}
    script = [[call, batch, DONE], [ran, DONE]]
    gateway = FakeGraphGateway(stream=scripted_stream(script))
    editor = FakeEditor("allow")
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)
    answer = editor.request_permission

    async def switch_then_answer(**kwargs):
        await agent.set_session_mode(session_id=sid, mode_id="auto-approve")
        return await answer(**kwargs)

    editor.request_permission = switch_then_answer
    await agent.prompt(session_id=sid, prompt=_text("go"))

    assert len(editor.asked) == 1
    *allowed, refused = gateway.requests[1].message.resume["approval-1"]["decisions"]
    assert allowed == [{"type": "approve"}] * 2
    assert (refused["type"], bool(refused["message"])) == ("reject", True)
    card, text = editor.updates[-2:]
    assert (card.tool_call_id, card.status) == ("call-3", "failed")
    assert text.content.text == "ran"


@pytest.mark.parametrize(
    ("started", "told"), [("auto-approve", True), ("ask", False), ("config", True)]
)
async def test_ask_picked_in_an_auto_approve_turn_says_it_applies_later(
    monkeypatch, tmp_path, config, started, told
):
    """A session is in Auto-approve when the editor picked it, or when the
    config turns approvals off."""
    hold = asyncio.Event()
    gateway = FakeGraphGateway(
        stream=scripted_stream([[{"type": "text", "content": "working"}]], hold=hold)
    )
    editor = FakeEditor()
    config = replace(config, auto_approve=started == "config")
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)
    if started != "config":
        await agent.set_session_mode(session_id=sid, mode_id=started)

    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("go")))
    async with asyncio.timeout(5):
        while not editor.messages():
            await asyncio.sleep(0.01)
    await agent.set_session_mode(session_id=sid, mode_id="ask")
    during = editor.messages()
    hold.set()
    await asyncio.wait_for(turn, 5)
    await agent.set_session_mode(session_id=sid, mode_id="ask")  # no turn to wait for

    assert ("next prompt" in during) is told
    assert editor.messages() == during


@pytest.mark.parametrize(
    ("tool", "answer"),
    [("execute", "reject"), ("execute", "unknown"), ("delete", "allow-session")],
)
async def test_reject_closes_the_pause_without_resuming(
    monkeypatch, tmp_path, config, tool, answer
):
    """Any id but the allowing ones this request offered is a reject."""
    agent_state = parked_agent()
    call = {"type": "tool_call", "name": "execute", "args": {}, "id": "call-1"}
    gateway = FakeGraphGateway(
        stream=scripted_stream([[call, _approval(tool), DONE]]), checkpoint=agent_state
    )
    editor = FakeEditor(answer)
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    response = await agent.prompt(session_id=sid, prompt=_text("go"))

    assert response.stop_reason == "end_turn"
    assert len(gateway.requests) == 1
    # The turn waits for its close, queued behind the paused run.
    assert gateway.queued_closes == [(sid, "rejected", None)]
    assert gateway.joined_runs == ["close-1"]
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


@pytest.mark.parametrize(("parked_at", "closed"), [("a" * 32, True), ("b" * 32, False)])
async def test_reject_leaves_a_pause_the_thread_moved_on_from(
    monkeypatch, tmp_path, config, parked_at, closed
):
    """With real interrupt ids, only the declined pause is closed."""
    agent_state = parked_agent()
    agent_state.interrupts = ({"id": parked_at},)
    pause = {**_approval(), "interrupt_id": "a" * 32}
    gateway = FakeGraphGateway(
        stream=scripted_stream([[pause, DONE]]), checkpoint=agent_state
    )
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, FakeEditor("reject")
    )

    await agent.prompt(session_id=sid, prompt=_text("go"))

    assert bool(agent_state.updates) is closed


@pytest.mark.parametrize("answers", [("allow", "reject"), ("reject", "allow")])
async def test_an_allowed_call_runs_beside_a_rejected_one(
    monkeypatch, tmp_path, config, answers
):
    """One pause with two calls: the turn carries on with both answers."""
    calls = [
        {"type": "tool_call", "name": "execute", "args": {}, "id": f"call-{n}"}
        for n in (1, 2)
    ]
    batch = _approval(n=1)
    batch["action_requests"] += _approval(n=2)["action_requests"]
    ran, rejected = (f"call-{answers.index(a) + 1}" for a in ("allow", "reject"))
    result = {"type": "tool_result", "name": "execute", "content": "ran", "id": ran}
    script = [[*calls, batch, DONE], [result, DONE]]
    gateway = FakeGraphGateway(stream=scripted_stream(script))
    editor = FakeEditor(*answers)
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    response = await agent.prompt(session_id=sid, prompt=_text("go"))

    assert response.stop_reason == "end_turn"
    kinds = {"allow": "approve", "reject": "reject"}
    assert gateway.requests[1].message.resume == {
        "approval-1": {"decisions": [{"type": kinds[a]} for a in answers]}
    }
    # The rejected call stops showing as running before the other one ends.
    ended = [(u.tool_call_id, u.status) for u in editor.updates[2:]]
    assert ended == [(rejected, "failed"), (ran, "completed")]


async def test_answers_before_a_reject_still_run(monkeypatch, tmp_path, config):
    """Two pauses: the first allowed runs, then the turn ends and the rejected
    one is closed."""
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


def _closed(name: str, call_id: str) -> Any:
    """The result a call gets when its turn ends without one."""
    from langchain_core.messages import ToolMessage, add_notification_metadata

    from EvoScientist.message_meta import TURN_CLOSED_SOURCE

    result = ToolMessage("closed", name=name, tool_call_id=call_id, status="error")
    return add_notification_metadata(
        result, source=TURN_CLOSED_SOURCE, data={"asked": False}
    )


async def test_questions_end_the_turn_as_a_message(monkeypatch, tmp_path, config):
    agent_state = parked_agent(name="ask_user")
    ask = {
        "type": "ask_user",
        "interrupt_id": "q-1",
        "questions": [{"question": "Which dataset?", "choices": ["A", "B"]}],
    }
    call = {"type": "tool_call", "name": "ask_user", "args": {}, "id": "call-1"}
    gateway = FakeGraphGateway(
        stream=scripted_stream([[call, ask, DONE]]), checkpoint=agent_state
    )
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    response = await agent.prompt(session_id=sid, prompt=_text("go"))

    assert response.stop_reason == "end_turn"
    # The question was sent, so its call is done.
    assert _call_states(editor, sid) == [("call-1", "completed")]
    assert "Which dataset? (A / B)" in editor.messages()
    assert gateway.queued_closes == [(sid, "unanswered", None)]
    assert gateway.joined_runs == ["close-1"]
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


@pytest.mark.parametrize(
    ("forms", "pauses"),
    [
        (False, [_FORM_QUESTION, _approval()]),
        (True, [_FORM_QUESTION, _approval()]),
        (True, [_approval(), _FORM_QUESTION]),
    ],
)
async def test_approval_beside_unformed_questions_runs_first(
    monkeypatch, tmp_path, config, forms, pauses
):
    """Without forms, or when the editor refuses one, the approval is still
    asked and its call runs; then the questions end the turn."""
    agent_state = parked_agent(name="ask_user")
    script = [[*pauses, DONE], [_FORM_QUESTION, DONE]]
    gateway = FakeGraphGateway(stream=scripted_stream(script), checkpoint=agent_state)
    refused = RequestError(-32601, "Method not found")
    answers = [refused if p is _FORM_QUESTION else "allow" for p in pauses]
    editor = FakeEditor(*(answers if forms else ["allow"]))
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, editor, forms=forms
    )

    await agent.prompt(session_id=sid, prompt=_text("go"))

    assert [r.message.resume for r in gateway.requests[1:]] == [
        {"approval-1": {"decisions": [{"type": "approve"}]}}
    ]
    assert editor.messages().count("Which dataset?") == 1


async def test_reject_still_shows_the_question_beside_it(monkeypatch, tmp_path, config):
    gateway = FakeGraphGateway(
        stream=scripted_stream([[_FORM_QUESTION, _approval(), DONE]]),
        checkpoint=parked_agent(name="ask_user"),
    )
    editor = FakeEditor("reject")
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    await agent.prompt(session_id=sid, prompt=_text("go"))

    assert "Which dataset?" in editor.messages()
    assert len(gateway.requests) == 1


@pytest.mark.parametrize("subagents", [False, True])
async def test_subagent_form_is_shown_where_its_work_is(
    monkeypatch, tmp_path, config, subagents
):
    question = {**_FORM_QUESTION, "tool_call_id": "inner-ask", "instance_id": "i1"}
    gateway = FakeGraphGateway(
        stream=scripted_stream([[_TASK, _START, question, DONE], [DONE]])
    )
    editor = FakeEditor({"q1": "Ada", "q2": "A"})
    agent, sid = await _session(
        monkeypatch,
        tmp_path,
        config,
        gateway,
        editor,
        forms=True,
        subagents=subagents,
    )

    await agent.prompt(session_id=sid, prompt=_text("go"))

    form = editor.forms[0]
    assert (form.session_id, form.tool_call_id) == (
        (f"{sid}/i1", "inner-ask") if subagents else (sid, "task-1")
    )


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


async def test_cancel_before_the_run_leaves_the_thread_alone(
    monkeypatch, tmp_path, config
):
    """What runs on the thread then was started by another client."""
    gateway = FakeGraphGateway()
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)
    # The server stopped and starts again out of date: the turn says so
    # before its run starts.
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.ask", lambda _url: "refused"
    )
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project",
        lambda _config, _folder: ServerResult(served=True, drift=True),
    )
    sending = asyncio.Event()

    async def hold(*_args, **_kwargs):
        sending.set()
        await asyncio.Event().wait()

    editor.session_update = hold
    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("go")))
    await asyncio.wait_for(sending.wait(), 5)
    await agent.cancel(session_id=sid)
    response = await asyncio.wait_for(turn, 5)

    assert response.stop_reason == "cancelled"
    assert (gateway.requests, gateway.cancelled) == ([], [])


@pytest.mark.parametrize("confirmed", [True, False])
async def test_cancel_while_running_stops_the_thread(
    monkeypatch, tmp_path, config, confirmed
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
            await asyncio.sleep(0.01)
    gateway.stop_confirmed = confirmed
    await agent.cancel(session_id=sid)
    response = await asyncio.wait_for(turn, 5)

    assert response.stop_reason == "cancelled"
    assert gateway.cancelled == [sid]
    assert ("may still be running" in str(editor.sent_to(sid))) is not confirmed


@pytest.mark.parametrize("at", ["working", "Waiting for the other tasks"])
async def test_editor_gone_while_streaming_stops_the_thread(
    monkeypatch, tmp_path, config, at
):
    """After stdin closes, the SDK fails every update sent to the editor."""
    script = [[{"type": "text", "content": "working"}, _FORM_QUESTION, DONE]]
    gateway = FakeGraphGateway(
        stream=scripted_stream(script), checkpoint=parked_agent(name="ask_user")
    )
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    async def gone(session_id, update, **_kwargs):
        if at in update.content.text:
            raise ConnectionError("Connection closed")

    async def busy(*_args, timeout, **_kwargs):
        return timeout > REJECT_WAIT_NOTICE_GRACE_SECONDS

    editor.session_update = gone
    gateway.wait_until_idle = busy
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
            await asyncio.sleep(0.01)
    turn.cancel()  # what the SDK does when the connection closes
    with pytest.raises(asyncio.CancelledError):
        await turn

    assert gateway.cancelled == [sid]


async def test_editor_gone_at_a_permission_closes_the_pause(
    monkeypatch, tmp_path, config
):
    """The SDK fails the open request, then cancels the handler while it
    stops the thread."""
    agent_state = parked_agent()
    gateway = FakeGraphGateway(
        stream=scripted_stream([[_approval(), DONE]]), checkpoint=agent_state
    )
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    cancelled = asyncio.Event()

    async def slow_idle(*_args, **_kwargs):
        await cancelled.wait()
        return True

    async def gone(**_kwargs):
        gateway.wait_until_idle = slow_idle
        loop = asyncio.get_running_loop()
        loop.call_soon(lambda: (turn.cancel(), cancelled.set()))
        raise ConnectionError("Connection closed")

    editor.request_permission = gone
    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("go")))
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(turn, 5)

    written = [
        m.content
        for values, _ in agent_state.updates
        if isinstance(values, dict)
        for m in values["messages"]
    ]
    assert [close_result(text)[1] for text in written] == ["rejected"]


@pytest.mark.parametrize("answer", ["hold", None])
async def test_cancel_at_a_permission_closes_the_pause(
    monkeypatch, tmp_path, config, answer
):
    """A ``session/cancel`` during the request, or the editor answering it
    as cancelled, stop the turn at the approval."""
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
    config = replace(config, custom_anthropic_base_url="https://llm.test")
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project",
        lambda _config, _folder: ServerResult(served=True),
    )
    monkeypatch.setattr(
        "EvoScientist.gateway.runtime.create_runtime_gateways",
        lambda **_kw: SimpleNamespace(graph_gateway=FakeGraphGateway()),
    )
    monkeypatch.setattr("EvoScientist.acp.agent.current_config", lambda: config)
    agent = EvoScientistAgent(config)
    agent.on_connect(FakeEditor())
    response = await agent.new_session(cwd=str(tmp_path))

    model = next(o for o in response.config_options if o.id == "model")
    # The user's own endpoint needs an address, not a key.
    assert {group.group for group in model.options} == {
        "anthropic",
        "custom-anthropic",
        "deepseek",
    }
    assert model.current_value == "anthropic:claude-sonnet-4-5"


async def test_picked_model_runs_and_the_configured_one_stays_listed(
    monkeypatch, tmp_path, config
):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    config = replace(config, model="claude-unlisted")
    gateway = FakeGraphGateway(stream=scripted_stream([[DONE]]))
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, FakeEditor())
    monkeypatch.delenv("DEEPSEEK_API_KEY")  # the session keeps its list

    async def pick(value: str) -> set[str]:
        response = await agent.set_config_option(
            config_id="model", session_id=sid, value=value
        )
        model = next(o for o in response.config_options if o.id == "model")
        assert model.current_value == value
        return {option.value for group in model.options for option in group.options}

    assert "anthropic:claude-unlisted" in await pick("deepseek:deepseek-flash")
    await agent.prompt(session_id=sid, prompt=_text("go"))
    await pick("anthropic:claude-unlisted")
    with pytest.raises(RequestError):
        await pick("openai:no-such-model")

    run = gateway.requests[0]
    assert run.configurable_extra["model"] == "deepseek-flash"
    assert run.configurable_extra["model_provider"] == "deepseek"


async def test_context_size_is_the_picked_models_own(monkeypatch, tmp_path, config):
    """Read from the built model, which knows more than its name."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    usage = {"type": "usage_stats", "input_tokens": 10, "output_tokens": 1}
    gateway = FakeGraphGateway(
        stream=scripted_stream([[usage, DONE]] * 2), generated_thread_ids=["s-1", "s-2"]
    )
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    await agent.set_config_option(
        config_id="model", session_id=sid, value="openai:gpt-6-astra"
    )
    await agent.prompt(session_id=sid, prompt=_text("go"))
    # Signing in to ChatGPT gives the same model a smaller window.
    monkeypatch.setitem(_SIZES, "gpt-6-astra", 128_000)
    signed_in = replace(config, openai_auth_mode="oauth")
    monkeypatch.setattr("EvoScientist.acp.agent.current_config", lambda: signed_in)
    await agent.new_session(cwd=str(tmp_path))
    await agent.prompt(session_id=sid, prompt=_text("go"))

    assert [u.size for u in editor.updates] == [272_000, 128_000]


async def test_ollama_needs_no_base_url(monkeypatch, tmp_path):
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    config = EvoScientistConfig(provider="ollama", model="qwen3")
    _agent, sid = await _session(
        monkeypatch, tmp_path, config, FakeGraphGateway(), FakeEditor()
    )
    assert sid


async def test_prompt_starts_a_server_that_stopped(monkeypatch, tmp_path, config):
    """A busy one is left alone; after a start, turns run where it answers."""
    sdk = "EvoScientist.langgraph_dev.sdk.configured_langgraph_dev_url"
    monkeypatch.setattr(sdk, lambda: "http://old")
    gateway, restarted = (
        FakeGraphGateway(stream=scripted_stream([[DONE]] * 2)) for _ in range(2)
    )
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, FakeEditor())
    gateways = {"http://old": gateway, "http://new": restarted}
    monkeypatch.setattr(
        "EvoScientist.gateway.runtime.create_runtime_gateways",
        lambda base_url, **_kw: SimpleNamespace(graph_gateway=gateways[base_url]),
    )
    served = []

    def serve_project(_config, folder):
        served.append(folder)
        monkeypatch.setattr(sdk, lambda: "http://new")
        return ServerResult(served=True)

    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project", serve_project
    )

    for answer in ("own", "silent", "refused"):
        monkeypatch.setattr(
            "EvoScientist.langgraph_dev.manager.ask", lambda _url, a=answer: a
        )
        await agent.prompt(session_id=sid, prompt=_text(answer))

    assert served == [Workspace(tmp_path).root]
    assert [[r.message for r in g.requests] for g in (gateway, restarted)] == [
        ["own", "silent"],
        ["refused"],
    ]


@pytest.mark.parametrize("dangerous", [False, True])
async def test_prompt_content_blocks_become_the_message(
    monkeypatch, tmp_path, config, dangerous
):
    """A link names the real path, which the file tools take with or without
    the sandbox."""
    config = replace(config, dangerous_mode=dangerous)
    root = Workspace(tmp_path).root
    outside = root.parent / "outside.md"
    read = {"name": "read_file", "args": {"file_path": file_tool_path(outside)}}
    gateway = FakeGraphGateway(
        stream=scripted_stream([[{"type": "tool_call", "id": "t", **read}, DONE]])
    )
    editor = FakeEditor()
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    def uri(path) -> str:
        # VS Code's spelling: a Windows drive's colon is encoded too.
        return "file:///" + quote(path.as_posix().lstrip("/"))

    await agent.prompt(
        session_id=sid,
        prompt=[
            TextContentBlock(type="text", text="look at"),
            ResourceContentBlock(
                type="resource_link", name="a", uri=uri(root / "src" / "a b.py")
            ),
            EmbeddedResourceContentBlock(
                type="resource",
                resource=TextResourceContents(
                    uri=uri(root / "notes.md") + "#L10:20", text="body"
                ),
            ),
        ],
    )
    with pytest.raises(RequestError):
        await agent.prompt(
            session_id=sid,
            prompt=[ImageContentBlock(type="image", data="", mime_type="image/png")],
        )

    folder = file_tool_path(root)
    assert gateway.requests[0].message.split("\n\n") == [
        "look at",
        f"{folder}/src/a b.py",
        f"{folder}/notes.md (L10:20)\n```\nbody\n```",
    ]
    start = next(u for u in editor.updates if u.session_update == "tool_call")
    paths = [location.path for location in start.locations or []]
    assert (str(outside) in paths) is dangerous


@pytest.mark.skipif(sys.platform == "win32", reason="a UNC path on Windows")
async def test_link_to_another_host_stays_a_link(monkeypatch, tmp_path, config):
    config = replace(config, dangerous_mode=True)
    gateway = FakeGraphGateway(stream=scripted_stream([[DONE]]))
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, FakeEditor())
    uri = "file://server/share/a.py"
    link = ResourceContentBlock(type="resource_link", name="a", uri=uri)

    await agent.prompt(session_id=sid, prompt=[link])

    assert gateway.requests[0].message == uri


@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX top folder")
async def test_a_link_in_a_work_folder_that_starts_like_a_route_keeps_its_name(
    monkeypatch, tmp_path, config
):
    """As a work folder at /skills/project: its own top folder is made a
    route prefix here, since no test can write there."""
    import EvoScientist.acp.agent as acp_agent

    root = Workspace(tmp_path).root
    monkeypatch.setattr(acp_agent, "_MOUNTS", ("/" + root.parts[1] + "/",))
    gateway = FakeGraphGateway(stream=scripted_stream([[DONE]]))
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, FakeEditor())
    uri = "file:///" + quote((root / "notes.md").as_posix().lstrip("/"))
    link = ResourceContentBlock(type="resource_link", name="a", uri=uri)

    await agent.prompt(session_id=sid, prompt=[link])

    assert gateway.requests[0].message == "/notes.md"


# --- reopening, listing and removing sessions -------------------------------


def _stored(tmp_path, **store_kwargs) -> FakeGraphGateway:
    from langchain_core.messages import AIMessage, HumanMessage

    from tests.fakes.common import FakeThreadStore

    messages = [HumanMessage(content="hi there"), AIMessage(content="hello")]
    store = FakeThreadStore(
        metadata={"workspace_dir": Workspace(tmp_path).key},
        messages=messages,
        **store_kwargs,
    )
    return FakeGraphGateway(thread_store=store, state_values={"messages": messages})


_UP = ServerResult(available=True, served=True)
_DRIFT = "still runs older settings"


async def _agent(monkeypatch, config, gateway, editor) -> EvoScientistAgent:
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project",
        lambda _config, _folder: ServerResult(served=True),
    )
    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.ask", lambda _url: "own")
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.registration.served_projects", lambda _url: []
    )
    monkeypatch.setattr(
        "EvoScientist.gateway.runtime.create_runtime_gateways",
        lambda **_kw: SimpleNamespace(graph_gateway=gateway),
    )
    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.ask", lambda _url: "own")
    monkeypatch.setattr("EvoScientist.acp.agent.current_config", lambda: config)
    agent = EvoScientistAgent(config)
    agent.on_connect(editor)
    return agent


async def test_initialize_offers_past_sessions(config):
    response = await EvoScientistAgent(config).initialize(protocol_version=1)

    offered = response.agent_capabilities
    assert offered.load_session
    assert set(offered.session_capabilities.model_dump(exclude_none=True)) == {
        "list",
        "resume",
        "close",
        "delete",
    }


@pytest.mark.parametrize(
    ("method", "replayed"), [("load_session", True), ("resume_session", False)]
)
@pytest.mark.parametrize("left", ["approval", "running", None])
async def test_reopened_session_replays_on_load_and_tells_what_was_left(
    monkeypatch, tmp_path, config, method, replayed, left
):
    gateway = _stored(tmp_path)
    gateway.idle = left != "running"
    if left == "approval":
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
    assert ("stopped at an approval" in editor.messages()) is (left == "approval")
    assert ("is running a turn" in editor.messages()) is (left == "running")
    # The reopened session takes prompts.
    gateway.idle = True
    gateway.stream = scripted_stream([[DONE]])
    await agent.prompt(session_id="t-1", prompt=_text("again"))
    assert gateway.requests[0].thread_id == "t-1"


@pytest.mark.parametrize(
    "probes",
    [
        (True, True, True),
        (False, False, False),
        # Another app starts its run before the messages are read.
        (True, False, False),
        # Another app's run ends during the replay; still running at the read,
        # so the read is not asked about.
        (False, True, True),
    ],
    ids=["idle", "running", "starts-before-the-read", "ends-during-the-replay"],
)
async def test_load_replays_a_long_conversation(monkeypatch, tmp_path, config, probes):
    """Its summary, messages that do not run together, and its calls; a call
    without a result failed, unless another app still runs it."""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from EvoScientist.message_meta import RUBRIC_GRADER_SOURCE

    def harness(content, source):
        return HumanMessage(content=content, additional_kwargs={"lc_source": source})

    def call(call_id):
        return AIMessage(
            content="",
            tool_calls=[{"name": "execute", "args": {"command": "ls"}, "id": call_id}],
        )

    gateway = _stored(tmp_path)
    answers = iter(probes)

    async def wait_until_idle(*_args, timeout, **_kw):
        return next(answers)

    gateway.wait_until_idle = wait_until_idle
    gateway.thread_store.messages = [
        harness("<summary>we fixed the build</summary>", "summarization"),
        HumanMessage(content="write it"),
        HumanMessage(content="in English"),
        call("c1"),
        ToolMessage(content="a.txt", tool_call_id="c1"),
        AIMessage(content="The draft."),
        harness("too long", RUBRIC_GRADER_SOURCE),
        AIMessage(content="A shorter draft."),
        call("c2"),
    ]
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)

    await agent.load_session(cwd=str(tmp_path), session_id="t-1")

    users = [u for u in editor.updates if u.session_update == "user_message_chunk"]
    assert [u.content.text for u in users] == ["write it", "in English"]
    assert len({u.message_id for u in users} - {None}) == 2
    assert "we fixed the build" in editor.messages()
    assert "revision requested" in editor.messages()
    assert "The draft.A shorter" not in editor.messages()
    calls = [
        (u.tool_call_id, u.status)
        for u in editor.updates
        if u.session_update in ("tool_call", "tool_call_update")
    ]
    assert calls == [
        ("c1", "in_progress"),
        ("c1", "completed"),
        ("c2", "in_progress"),
        *([("c2", "failed")] if all(probes[:2]) else []),
    ]
    assert ("is running a turn" in editor.messages()) is not probes[2]
    finished = "finished a turn" in editor.messages()
    assert finished is (not all(probes[:2]) and probes[2])


async def test_reopened_run_mode_session_keeps_its_run_folder(
    monkeypatch, tmp_path, config
):
    run_dir = Workspace(tmp_path).runs_dir / "exp1"
    gateway = _stored(tmp_path)
    gateway.thread_store.metadata["run_dir"] = run_dir.as_posix()
    gateway.stream = scripted_stream([[DONE]])
    agent = await _agent(monkeypatch, config, gateway, FakeEditor())

    await agent.load_session(cwd=str(tmp_path), session_id="t-1")
    await agent.prompt(session_id="t-1", prompt=_text("go on"))

    assert gateway.requests[0].target.run_dir == run_dir.as_posix()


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

    for minute, row in enumerate(stored):
        row["updated_at"] = f"2026-12-12T00:{minute:02}:00Z"

    async def search(*, metadata, limit, offset, sort_by, sort_order, select):
        rows = [
            row
            for row in stored
            if all(row["metadata"].get(k) == v for k, v in metadata.items())
        ]
        rows.sort(key=lambda row: row[sort_by], reverse=sort_order == "desc")
        # Only the asked columns: a whole row carries the conversation.
        return [{k: row[k] for k in select} for row in rows[offset : offset + limit]]

    gateway = _stored(tmp_path)
    gateway.thread_store.client = SimpleNamespace(
        threads=SimpleNamespace(search=search)
    )
    agent = await _agent(monkeypatch, config, gateway, FakeEditor())

    first = await agent.list_sessions(cwd=str(tmp_path))
    second = await agent.list_sessions(cwd=str(tmp_path), cursor=first.next_cursor)

    assert [s.session_id for s in [*first.sessions, *second.sessions]] == [
        f"t-{i:02}" for i in reversed(range(25))
    ]
    assert len(first.sessions) == 20
    assert second.next_cursor is None
    assert first.sessions[0].cwd == str(Workspace(tmp_path).root)
    assert first.sessions[0].updated_at == "2026-12-12T00:24:00Z"


async def test_list_titles_sessions_and_skips_those_never_used(
    monkeypatch, tmp_path, config
):
    folder = {"workspace_dir": Workspace(tmp_path).key}

    def said(content):
        return {"type": "human", "content": content}

    stored = {
        "used": [said("Reproduce\nthe table"), said("yes")],
        "unused": [],
        "no-folder": [said("hi")],
        "unreadable": RuntimeError("graph failed to build"),
        "malformed": [said([{"type": "text", "text": None}])],
    }

    async def search(**_kw):
        return [
            {"thread_id": tid, "metadata": {} if tid == "no-folder" else folder}
            for tid in stored
        ]

    async def state_values(_target, thread_id):
        if isinstance(stored[thread_id], Exception):
            raise stored[thread_id]
        return {"messages": stored[thread_id]}

    gateway = _stored(tmp_path)
    gateway.thread_store.client = SimpleNamespace(
        threads=SimpleNamespace(search=search)
    )
    gateway.get_state_values = state_values
    agent = await _agent(monkeypatch, config, gateway, FakeEditor())

    listed = await agent.list_sessions()

    assert {s.session_id: s.title for s in listed.sessions} == {
        "used": "Reproduce the table",
        "unreadable": None,
        "malformed": None,
    }


@pytest.mark.parametrize(
    ("project", "served", "listed"),
    [
        ({}, True, ["t-1", "t-tui"]),
        ({}, False, ["t-1"]),
        ({"missing": True}, True, ["t-1"]),
        ({"workspace_dir": "/other"}, True, ["t-1"]),
    ],
    ids=["registered", "refused", "folder gone", "not registered"],
)
async def test_list_registers_a_registered_folder_again(
    monkeypatch, tmp_path, config, project, served, listed
):
    """A registration is what tells the server of the TUI's conversations."""
    folder = Workspace(tmp_path)
    threads = ["t-1"]

    def serve(_config, root):
        if root is not None and served:
            threads.append("t-tui")
        return ServerResult(served=root is None or served, error="refused")

    async def search(**_kw):
        metadata = {"workspace_dir": folder.key}
        return [{"thread_id": tid, "metadata": metadata} for tid in threads]

    gateway = _stored(tmp_path)
    gateway.thread_store.client = SimpleNamespace(
        threads=SimpleNamespace(search=search)
    )
    agent = await _agent(monkeypatch, config, gateway, FakeEditor())
    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.serve_project", serve)
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.registration.served_projects",
        lambda _url: [{"workspace_dir": folder.key, **project}],
    )

    response = await agent.list_sessions(cwd=str(tmp_path))

    assert [s.session_id for s in response.sessions] == listed


@pytest.mark.parametrize("signed_in", [True, False])
@pytest.mark.parametrize("request_", ["list", "load", "delete"])
async def test_past_sessions_start_a_stopped_server_again(
    monkeypatch, tmp_path, config, request_, signed_in
):
    async def search(**_kw):
        return []

    gateway = _stored(tmp_path)
    gateway.thread_store.client = SimpleNamespace(
        threads=SimpleNamespace(search=search)
    )
    agent = await _agent(monkeypatch, config, gateway, FakeEditor())
    await agent.list_sessions()
    starts = []
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project",
        lambda started_with, folder: (
            starts.append((started_with, folder)) or ServerResult(served=True)
        ),
    )
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.ask", lambda _url: "refused"
    )
    # The server is started with the config as it is now.
    saved = replace(config, anthropic_api_key="sk-new" if signed_in else "")
    monkeypatch.setattr("EvoScientist.acp.agent.current_config", lambda: saved)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    async def run() -> None:
        if request_ == "list":
            await agent.list_sessions()
        elif request_ == "load":
            await agent.load_session(cwd=str(tmp_path), session_id="t-1")
        else:
            await agent.delete_session(session_id="t-1")

    if signed_in:
        await run()
        assert starts[0] == (saved, None)
    else:
        with pytest.raises(RequestError) as error:
            await run()
        assert error.value.code == -32000
        assert starts == []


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
            await asyncio.sleep(0.01)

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
            await asyncio.sleep(0.01)

    await agent.delete_session(session_id=sid)
    # Close waits for the stopped turn: it has already answered.
    assert turn.done()
    response = turn.result()
    await agent.close_session(session_id="unknown")

    assert response.stop_reason == "cancelled"
    assert gateway.cancelled == [sid]
    assert ("delete_thread", sid) in gateway.thread_store.calls
    with pytest.raises(RequestError) as caught:
        await agent.prompt(session_id=sid, prompt=_text("gone"))
    assert (caught.value.code, caught.value.data) == (-32002, {"sessionId": sid})


@pytest.mark.parametrize("stop", ["cancel", "close_session", None])
async def test_prompt_waits_for_another_apps_run_and_leaves_it_alone(
    monkeypatch, tmp_path, config, stop
):
    waiting, ended = asyncio.Event(), asyncio.Event()
    gateway = FakeGraphGateway(stream=scripted_stream([[DONE]]))
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, FakeEditor())

    async def wait_until_idle(*_args, **_kw):
        waiting.set()
        await ended.wait()
        return False  # still running when the wait is over

    gateway.wait_until_idle = wait_until_idle
    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("go")))
    await asyncio.wait_for(waiting.wait(), 5)

    if stop is None:
        ended.set()
        with pytest.raises(RequestError, match="not sent"):
            await asyncio.wait_for(turn, 5)
    else:
        await getattr(agent, stop)(session_id=sid)
        response = await asyncio.wait_for(turn, 5)
        assert response.stop_reason == "cancelled"
    assert (gateway.cancelled, gateway.requests) == ([], [])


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

    offered = [(m.id, m.args) for m in response.auth_methods]
    assert offered == ([("evoscientist-onboard", ["--onboard"])] if terminal else [])


@pytest.mark.parametrize("first", ["session/new", "session/list", "authenticate"])
async def test_sign_in_takes_the_new_config_and_then_starts_the_server(
    monkeypatch, tmp_path, first
):
    """Editors open or list sessions once the wizard exits; ``authenticate``
    is not sent for a terminal method, and works all the same."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    unconfigured = EvoScientistConfig(
        provider="openrouter", model="x", openrouter_api_key=""
    )
    configured = EvoScientistConfig(
        provider="anthropic", model="claude-sonnet-4-5", anthropic_api_key="sk-test"
    )
    gateway = FakeGraphGateway()
    gateway.thread_store.client = SimpleNamespace(
        threads=SimpleNamespace(search=AsyncMock(return_value=[]))
    )
    agent = await _agent(monkeypatch, unconfigured, gateway, FakeEditor())
    starts: list[Any] = []

    def serve(config, folder):
        starts.append((config.provider, folder))
        return ServerResult(served=True)

    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.serve_project", serve)

    async def send(method: str) -> Any:
        if method == "session/new":
            return await agent.new_session(cwd=str(tmp_path))
        if method == "session/list":
            return await agent.list_sessions(cwd=str(tmp_path))
        return await agent.authenticate(method_id="evoscientist-onboard")

    # Launched as the editor launches it; the Windows branch leaves stdout alone.
    from EvoScientist.cli import acp_cmd

    with monkeypatch.context() as launch:
        launch.setattr(sys, "platform", "win32")
        launch.setattr("EvoScientist.acp.agent.EvoScientistAgent", lambda _c: agent)
        launch.setattr("acp.run_agent", AsyncMock())
        await acp_cmd._serve(unconfigured)
    with pytest.raises(RequestError) as before:
        await send(first)
    # The wizard saved config.yaml.
    monkeypatch.setattr("EvoScientist.acp.agent.current_config", lambda: configured)
    await send(first)
    await agent.new_session(cwd=str(tmp_path))

    assert before.value.code == -32000
    # The server first starts after sign-in, with the new credentials.
    assert {provider for provider, _ in starts} == {"anthropic"}
    assert starts[0] == ("anthropic", None)
    assert starts[-1] == ("anthropic", tmp_path)


@pytest.mark.parametrize("fails_at", ["the start", "registering the folder"])
@pytest.mark.parametrize(
    ("signed_in", "code", "says"),
    [(False, -32000, "run ccproxy auth"), (True, -32603, "port 8000 is taken")],
)
async def test_a_claude_sign_in_that_expired_asks_to_sign_in_again(
    monkeypatch, tmp_path, fails_at, signed_in, code, says
):
    from EvoScientist.langgraph_dev import manager

    def check() -> None:
        if not signed_in:
            raise RuntimeError("run ccproxy auth")

    failed = ServerResult(problem="ccproxy_failed", error="port 8000 is taken")
    results = iter([failed] if fails_at == "the start" else [_UP, failed])
    claude = EvoScientistConfig(anthropic_auth_mode="oauth")
    agent = await _agent(monkeypatch, claude, FakeGraphGateway(), FakeEditor())
    monkeypatch.setattr("EvoScientist.ccproxy_manager.check_ccproxy_ready", check)
    # The real ``serve_project``: it returns a failed start and raises for a folder.
    monkeypatch.setattr(manager, "serve_project", serve_project)
    monkeypatch.setattr("EvoScientist.ccproxy_manager.use_server_ccproxy", str)
    monkeypatch.setattr(manager, "_ccproxy_missing", lambda *_: None)
    monkeypatch.setattr(manager, "_find_or_start", lambda *_, **_kw: next(results))

    with pytest.raises(RequestError, match=says) as refused:
        await agent.new_session(cwd=str(tmp_path))

    assert refused.value.code == code


class _WatchedLock(asyncio.Lock):
    """The agent's register lock, saying when a request has tried to take it."""

    def __init__(self) -> None:
        super().__init__()
        self.attempts = 0
        self._tried = asyncio.Event()

    async def acquire(self) -> bool:
        self.attempts += 1
        self._tried.set()
        return await super().acquire()

    async def tried(self, attempts: int) -> None:
        while self.attempts < attempts:
            self._tried.clear()
            await asyncio.wait_for(self._tried.wait(), 5)


async def test_a_cancelled_session_keeps_the_config_until_its_server_call_ends(
    monkeypatch, tmp_path, config
):
    """The call reads the variables that reading the config again replaces. A
    session cancelled before its turn to register leaves its folder alone."""
    import threading

    other = tmp_path / "other"
    other.mkdir()
    agent = await _agent(monkeypatch, config, FakeGraphGateway(), FakeEditor())
    agent._register_lock = lock = _WatchedLock()
    started, release = threading.Event(), threading.Event()
    running: list[str] = []
    served: list[Any] = []

    def serve(_config, folder):
        served.append(folder)
        if folder is not None:
            running.append("call")
            started.set()
            release.wait(5)
            running.remove("call")
        return _UP

    def reread() -> Any:
        assert not running
        return config

    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.serve_project", serve)
    monkeypatch.setattr("EvoScientist.acp.agent.current_config", reread)
    given_up = [
        asyncio.create_task(agent.new_session(cwd=str(folder)))
        for folder in (tmp_path, other)
    ]
    try:
        assert await asyncio.to_thread(started.wait, 5)
        for task in given_up:
            task.cancel()
        await asyncio.wait(given_up)
        assert all(task.cancelled() for task in given_up)
        tried = lock.attempts
        second = asyncio.create_task(agent.new_session(cwd=str(tmp_path)))
        await lock.tried(tried + 1)
        assert lock.locked()
    finally:
        release.set()

    assert (await asyncio.wait_for(second, 5)).session_id
    assert other not in served


async def test_a_config_without_credentials_does_not_replace_the_one_in_use(
    monkeypatch, tmp_path, config
):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    agent = await _agent(monkeypatch, config, FakeGraphGateway(), FakeEditor())
    half_done = EvoScientistConfig(provider="openrouter", openrouter_api_key="")
    registering, release = asyncio.Event(), asyncio.Event()
    serve = agent._serve

    async def slow(folder):
        if folder is not None:
            registering.set()
            await release.wait()
        return await serve(folder)

    monkeypatch.setattr(agent, "_serve", slow)
    opening = asyncio.create_task(agent.new_session(cwd=str(tmp_path)))
    await asyncio.wait_for(registering.wait(), 5)
    monkeypatch.setattr("EvoScientist.acp.agent.current_config", lambda: half_done)
    with pytest.raises(RequestError, match="no credentials for openrouter"):
        await agent.new_session(cwd=str(tmp_path))
    release.set()
    opened = await asyncio.wait_for(opening, 5)

    model = next(o for o in opened.config_options if o.id == "model")
    assert model.current_value == f"{config.provider}:{config.model}"


@pytest.mark.parametrize(
    ("lasting", "says"),
    [(True, "EvoSci server stop"), (False, "restart the EvoSci deploy")],
)
async def test_server_with_older_settings_is_mentioned_once(
    monkeypatch, tmp_path, config, lasting, says
):
    record = ServerRecord(pid=1, port=16174, host="127.0.0.1", lasting=lasting)
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.owner_running", lambda _record: True
    )
    gateway = FakeGraphGateway(stream=scripted_stream([[DONE], [DONE]]))
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)
    # Only registering the folder finds the server's settings out of date.
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project",
        lambda _config, folder: ServerResult(
            served=True, record=record, drift=folder is not None
        ),
    )
    sid = (await agent.new_session(cwd=str(tmp_path))).session_id

    await agent.prompt(session_id=sid, prompt=_text("one"))
    await agent.prompt(session_id=sid, prompt=_text("two"))

    assert editor.messages().count(says) == 1


def _run_onboard(monkeypatch, saved: str, *, finished: bool = True) -> Any:
    """``EvoSci acp --onboard`` with a wizard that leaves *saved* in config.yaml,
    also when it is closed before its last question."""
    from typer.testing import CliRunner

    from EvoScientist.cli._app import app
    from EvoScientist.config.settings import get_config_path

    for name in ("ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def wizard(*, only_sections, **_kwargs):
        assert only_sections == {"provider", "model"}
        path = get_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(saved)
        return finished

    monkeypatch.setattr("EvoScientist.config.run_onboard", wizard)
    return CliRunner().invoke(app, ["acp", "--onboard"])


# --- sub-agents as child sessions --------------------------------------------

_TASK = {"type": "tool_call", "name": "task", "args": {}, "id": "task-1"}
_START = {
    "type": "subagent_start",
    "name": "research",
    "description": "Find three papers",
    "instance_id": "i1",
    "tool_call_id": "task-1",
}
_INNER = {
    "type": "subagent_tool_call",
    "subagent": "research",
    "name": "execute",
    "args": {"command": "ls"},
    "id": "in-1",
    "instance_id": "i1",
}
_END = {
    "type": "subagent_end",
    "name": "research",
    "instance_id": "i1",
    "tool_call_id": "task-1",
}


def _second(event: dict) -> dict:
    """The same event of another sub-agent, started by ``task-2``."""
    ids = {"i1": "i2", "task-1": "task-2", "in-1": "in-2"}
    return {k: ids.get(v, v) if isinstance(v, str) else v for k, v in event.items()}


def _task_result(content: str = "found them", success: bool = True) -> dict:
    return {
        "type": "tool_result",
        "name": "task",
        "content": content,
        "success": success,
        "id": "task-1",
    }


def _child_states(editor, sid):
    return [
        (u.session_id, u.state.state, getattr(u.state, "stop_reason", None))
        for to, u in editor.sent
        if to == sid and u.session_update == "subagent_update"
    ]


def _call_states(editor, to):
    return [
        (u.tool_call_id, u.status)
        for sent_to, u in editor.sent
        if sent_to == to and u.session_update == "tool_call_update" and u.status
    ]


async def test_subagent_work_goes_to_its_child_session(monkeypatch, tmp_path, config):
    script = [
        [
            _TASK,
            _START,
            {
                "type": "subagent_text",
                "subagent": "research",
                "content": "looking",
                "instance_id": "i1",
            },
            _INNER,
            {
                "type": "subagent_tool_result",
                "subagent": "research",
                "name": "execute",
                "content": "a b",
                "success": True,
                "id": "in-1",
                "instance_id": "i1",
            },
            {
                "type": "file_change",
                "id": "in-1",
                "instance_id": "i1",
                "file_change": {"path": "/a.txt", "created": True, "diff": ""},
            },
            _END,
            _task_result(),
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
        "tool_call_update",
    ]
    assert "Created empty file" in editor.sent_to(child)[-1].content[-1].content.text
    assert _child_states(editor, sid) == [
        (child, "running", None),
        (child, "idle", "end_turn"),
    ]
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
        for u in editor.sent_to(sid)
        if u.session_update == "tool_call_update" and u.status != "completed"
    ]


async def test_subagent_approval_is_asked_in_its_child_session(
    monkeypatch, tmp_path, config
):
    approval = {**_approval(), "instance_id": "i1", "subagent": "research"}
    parked = parked_agent(name="task")
    parked.values["messages"][0].tool_calls[0]["id"] = "task-1"
    gateway = FakeGraphGateway(
        stream=scripted_stream(
            [[_TASK, _START, approval, {**_END, "paused": True}, DONE]]
        ),
        checkpoint=parked,
    )
    editor = FakeEditor("reject")
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, editor, subagents=True
    )

    await agent.prompt(session_id=sid, prompt=_text("go"))

    child = f"{sid}/i1"
    asked = editor.asked[0]
    assert (asked.session_id, asked.tool_call.tool_call_id) == (child, "call-1")
    # The option's grant is the whole conversation's.
    assert [o.name for o in asked.options if o.kind == "allow_always"] == [
        "Allow execute for this conversation"
    ]
    assert _child_states(editor, sid) == [
        (child, "running", None),
        (child, "requires_action", None),
        (child, "idle", "cancelled"),
    ]


@pytest.mark.parametrize("stop", ["session/cancel", "connection", None])
async def test_a_turn_waiting_for_late_results_ends_and_stops_no_run(
    monkeypatch, tmp_path, config, stop
):
    """Its own run is over: what runs on the thread now is another client's."""
    reading = asyncio.Event()

    class Gateway(FakeGraphGateway):
        async def get_state_values(self, target, thread_id):
            reading.set()
            await asyncio.Event().wait()

    if stop is None:
        monkeypatch.setattr("EvoScientist.stream.replay._LATE_RESULTS_SECONDS", 0.01)
    # A declined approval closes the pause without a run to bring the result.
    gateway = Gateway(stream=scripted_stream([[_TASK, _approval(), DONE]]))
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, FakeEditor("reject")
    )
    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("go")))
    await asyncio.wait_for(reading.wait(), 5)

    if stop == "session/cancel":
        await agent.cancel(session_id=sid)
    elif stop == "connection":
        turn.cancel()
    (ended,) = await asyncio.wait_for(asyncio.gather(turn, return_exceptions=True), 5)

    assert gateway.cancelled == []
    if stop == "session/cancel":
        assert ended.stop_reason == "cancelled"


async def test_a_server_that_does_not_answer_after_the_close_ends_the_turn(
    monkeypatch, tmp_path, config
):
    """Getting the gateway back counts in the late-results bound too."""
    monkeypatch.setattr("EvoScientist.stream.replay._LATE_RESULTS_SECONDS", 0.01)
    gateway = FakeGraphGateway(stream=scripted_stream([[_TASK, _approval(), DONE]]))
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, FakeEditor("reject")
    )
    ready = agent._ready_gateway

    async def hangs_after_the_close():
        if gateway.joined_runs:
            await asyncio.Event().wait()
        return await ready()

    agent._ready_gateway = hangs_after_the_close

    response = await asyncio.wait_for(
        agent.prompt(session_id=sid, prompt=_text("go")), 5
    )

    assert response.stop_reason == "end_turn"
    assert gateway.joined_runs == ["close-1"]


async def test_rejected_subagent_call_ends_in_its_child_session(
    monkeypatch, tmp_path, config
):
    """One sub-agent pause with two calls, one allowed: the rejected call's
    card in the child session ends at once."""
    calls = [{**_INNER, "id": f"call-{n}"} for n in (1, 2)]
    batch = {**_approval(n=1), "instance_id": "i1", "subagent": "research"}
    batch["action_requests"] += _approval(n=2)["action_requests"]
    gateway = FakeGraphGateway(
        stream=scripted_stream(
            [[_TASK, _START, *calls, batch, DONE], [_END, _task_result(), DONE]]
        )
    )
    editor = FakeEditor("allow", "reject")
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, editor, subagents=True
    )

    await agent.prompt(session_id=sid, prompt=_text("go"))

    # The allowed one ends with the sub-agent.
    assert _call_states(editor, f"{sid}/i1") == [
        ("call-2", "failed"),
        ("call-1", "completed"),
    ]


def _at_anothers_pause() -> list[dict]:
    """Two sub-agents work; the first asks, the second is left working."""
    both = [event for e in (_TASK, _START, _INNER) for event in (e, _second(e))]
    approval = {**_approval(), "instance_id": "i1", "subagent": "research"}
    approval["action_requests"][0]["tool_call_id"] = "in-1"
    return [
        *both,
        approval,
        {**_END, "paused": True},
        {**_second(_END), "detached": True},
        DONE,
    ]


@pytest.mark.parametrize(
    ("success", "ended", "last"),
    [
        (True, "completed", ("idle", "end_turn")),
        (False, "failed", ("idle", "error")),
        # The gateway could not read it.
        (None, None, ("unknown", None)),
    ],
)
async def test_subagent_working_at_anothers_pause_ends_by_its_own_result(
    monkeypatch, tmp_path, config, success, ended, last
):
    """The stream stops at the first sub-agent's approval: what the second one
    does is unknown until the resumed turn brings the result of its ``task``."""
    late = [] if success is None else [{**_second(_task_result("ok", success=success))}]
    resumed = [_START, _END, _task_result(), *late, DONE]
    gateway = FakeGraphGateway(stream=scripted_stream([_at_anothers_pause(), resumed]))
    editor = FakeEditor("allow")
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, editor, subagents=True
    )

    await agent.prompt(session_id=sid, prompt=_text("go"))

    one, two = f"{sid}/i1", f"{sid}/i2"
    states = _child_states(editor, sid)
    # It runs from the answer on: its next start may wait for the other one.
    assert [s[1:] for s in states if s[0] == one] == [
        ("running", None),
        ("requires_action", None),
        ("running", None),
        ("running", None),
        ("idle", "end_turn"),
    ]
    working = [s[1:] for s in states if s[0] == two]
    assert working == [("running", None), ("unknown", None), last]
    assert _call_states(editor, two) == ([("in-2", ended)] if ended else [])
    assert [c for c in _call_states(editor, sid) if c[0] == "task-2"] == [
        ("task-2", ended or "failed")
    ]


@pytest.mark.parametrize(
    ("stored", "ended", "last"),
    [
        ("success", "completed", ("idle", "end_turn")),
        ("closed", "failed", ("idle", "cancelled")),
        ("unreadable", None, ("unknown", None)),
    ],
)
async def test_subagent_working_at_a_declined_pause_ends_by_its_stored_result(
    monkeypatch, tmp_path, config, stored, ended, last
):
    """A declined approval is closed without a run: the thread holds how the
    sub-agent left working there ended."""
    from langchain_core.messages import HumanMessage, ToolMessage

    gateway = FakeGraphGateway(stream=scripted_stream([_at_anothers_pause()]))

    def result(status: str) -> ToolMessage:
        return ToolMessage("ok", name="task", tool_call_id="task-2", status=status)

    if stored == "unreadable":
        gateway.state_error = ConnectionError()
    else:
        # Some providers use the same call ids again in every turn.
        earlier = result("error")
        own = _closed("task", "task-2") if stored == "closed" else result(stored)
        gateway.state_values = {"messages": [earlier, HumanMessage("go"), own]}
    editor = FakeEditor("reject")
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, editor, subagents=True
    )

    await agent.prompt(session_id=sid, prompt=_text("go"))

    two = f"{sid}/i2"
    working = [s[1:] for s in _child_states(editor, sid) if s[0] == two]
    assert working == [("running", None), ("unknown", None), last]
    assert _call_states(editor, two) == ([("in-2", ended)] if ended else [])
    assert [c for c in _call_states(editor, sid) if c[0] == "task-2"] == [
        ("task-2", ended or "failed")
    ]


async def test_results_from_the_wait_for_a_declined_approval_are_shown_after_it(
    monkeypatch, tmp_path, config
):
    """The stream stops at the approval and the decline closes it without a
    run, so a call that ran beside it has its result only in the thread."""
    from langchain_core.messages import ToolMessage

    write = {"type": "tool_call", "name": "write_file", "args": {}, "id": "w-1"}
    ls = {**write, "name": "execute", "id": "call-1"}
    gateway = FakeGraphGateway(stream=scripted_stream([[write, ls, _approval(), DONE]]))
    change = {"path": "/a.txt", "created": True, "diff": ""}
    gateway.state_values = {
        "messages": [
            ToolMessage("ok", name="write_file", tool_call_id="w-1", artifact=change),
        ]
    }
    editor = FakeEditor("reject")
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    await agent.prompt(session_id=sid, prompt=_text("go"))

    assert _call_states(editor, sid) == [("call-1", "failed"), ("w-1", "completed")]
    assert any(
        u.session_update == "tool_call_update"
        and u.tool_call_id == "w-1"
        and u.content
        and "Created empty file" in u.content[-1].content.text
        for u in editor.sent_to(sid)
    )


async def test_failed_subagent_is_reported_as_failed(monkeypatch, tmp_path, config):
    script = [[_TASK, _START, _END, _task_result("401 bad key", success=False), DONE]]
    editor = FakeEditor()
    agent, sid = await _session(
        monkeypatch,
        tmp_path,
        config,
        FakeGraphGateway(stream=scripted_stream(script)),
        editor,
        subagents=True,
    )

    await agent.prompt(session_id=sid, prompt=_text("go"))

    last = editor.sent_to(sid)[-1].state
    assert (last.state, last.stop_reason) == ("idle", "error")
    assert last.error.message == "401 bad key"


@pytest.mark.parametrize(
    "how", ["failure", "approval fails", "session/cancel", "request cancelled"]
)
async def test_a_turn_cut_short_says_so_on_its_subagents(
    monkeypatch, tmp_path, config, how
):
    working = asyncio.Event()

    async def stream(_request):
        for event in (_TASK, _START, _INNER):
            yield event
        working.set()
        if how == "failure":
            yield _END
            raise RuntimeError("the server went away")
        if how == "approval fails":  # the editor below has no answer
            yield {**_approval(), "instance_id": "i1"}
            return
        await asyncio.Event().wait()

    editor = FakeEditor()
    agent, sid = await _session(
        monkeypatch,
        tmp_path,
        config,
        FakeGraphGateway(stream=stream),
        editor,
        subagents=True,
    )

    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("go")))
    await asyncio.wait_for(working.wait(), 5)
    if how == "session/cancel":
        await agent.cancel(session_id=sid)
    elif how == "request cancelled":
        turn.cancel()
    await asyncio.wait_for(asyncio.gather(turn, return_exceptions=True), 5)

    assert _call_states(editor, f"{sid}/i1") == [("in-1", "failed")]
    last = editor.sent_to(sid)[-1].state
    failed = {"failure": "the server went away", "approval fails": "The turn failed"}
    if how in failed:
        assert (last.state, last.stop_reason) == ("idle", "error")
        assert failed[how] in last.error.message
    else:
        assert (last.state, last.stop_reason) == ("idle", "cancelled")


async def test_subagents_of_a_script_stay_on_its_call(monkeypatch, tmp_path, config):
    """One ``code_interpreter`` call can start several sub-agents, which the
    stream reports under one id."""
    script_call = {**_TASK, "name": "code_interpreter"}
    script = [[script_call, _START, _INNER, _END, _task_result(), DONE]]
    editor = FakeEditor()
    agent, sid = await _session(
        monkeypatch,
        tmp_path,
        config,
        FakeGraphGateway(stream=scripted_stream(script)),
        editor,
        subagents=True,
    )

    await agent.prompt(session_id=sid, prompt=_text("go"))

    assert {to for to, _ in editor.sent} == {sid}
    assert not _child_states(editor, sid)
    lines = next(
        u for u in editor.sent_to(sid) if u.session_update == "tool_call_update"
    )
    assert lines.tool_call_id == "task-1"
    assert lines.content[0].content.text == "research: ls"


@pytest.mark.parametrize("dangerous", [False, True])
async def test_child_session_locations_follow_dangerous_mode(
    monkeypatch, tmp_path, config, dangerous
):
    """With ``dangerous_mode`` the file tools take real paths, in a sub-agent's
    child session as in the main one."""
    outside = str(tmp_path.parent / "other" / "a.py")
    read = {**_INNER, "name": "read_file", "args": {"file_path": outside}}
    editor = FakeEditor()
    agent, sid = await _session(
        monkeypatch,
        tmp_path,
        replace(config, dangerous_mode=dangerous),
        FakeGraphGateway(stream=scripted_stream([[_TASK, _START, read, DONE]])),
        editor,
        subagents=True,
    )

    await agent.prompt(session_id=sid, prompt=_text("go"))

    shown = next(
        u for u in editor.sent_to(f"{sid}/i1") if u.session_update == "tool_call"
    )
    paths = [str(location.path) for location in shown.locations or []]
    assert (outside in paths) is dangerous


async def test_requests_naming_a_child_session_are_refused(
    monkeypatch, tmp_path, config
):
    hold = asyncio.Event()
    stream = scripted_stream([[_TASK, _START, _INNER]], hold=hold)
    editor = FakeEditor()
    agent, sid = await _session(
        monkeypatch,
        tmp_path,
        config,
        FakeGraphGateway(stream=stream),
        editor,
        subagents=True,
    )

    # Also after a reload, when no turn of this process knows the child.
    child = f"{sid}/i1"
    for call in (
        agent.close_session(session_id=child),
        agent.delete_session(session_id=child),
        agent.load_session(cwd=str(tmp_path), session_id=child),
        agent.prompt(session_id=child, prompt=_text("hi")),
        agent.set_session_mode(session_id=child, mode_id="auto"),
        agent.set_config_option(session_id=child, config_id="model", value="x"),
    ):
        with pytest.raises(RequestError, match="is a sub-agent's session") as caught:
            await call
        assert caught.value.code == -32602
    # A cancel is a notification: for a child it is ignored, and its parent's
    # turn goes on.
    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("go")))
    async with asyncio.timeout(5):
        while not editor.sent_to(child):
            await asyncio.sleep(0)
    await agent.cancel(session_id=child)
    hold.set()
    assert (await asyncio.wait_for(turn, 5)).stop_reason == "end_turn"


# --- the editor's MCP servers -------------------------------------------------


class _FakeMCP:
    made: ClassVar[list[_FakeMCP]] = []

    def __init__(self, thread_id, servers, cwd):
        self.thread_id, self.servers, self.cwd = thread_id, servers, cwd
        self.failed = ["bad: boom"]
        self.connected = asyncio.Event()
        self.connected.set()
        self.ended: list[str] = []
        _FakeMCP.made.append(self)

    async def ready(self):
        await self.connected.wait()

    def new_failures(self):
        failed, self.failed = self.failed, []
        return failed

    def stop(self):
        self.ended.append("stop")

    async def close(self):
        self.ended.append("close")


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
    assert held.ended == ["close"]


async def test_initialize_accepts_http_and_sse_servers(config):
    response = await EvoScientistAgent(config).initialize(protocol_version=1)

    servers = response.agent_capabilities.mcp_capabilities
    assert (servers.http, servers.sse) == (True, True)


async def test_a_prompt_waits_for_the_editor_mcp_servers(monkeypatch, tmp_path, config):
    """Also after the server was started again, which lost them."""
    from acp.schema import McpServerStdio

    monkeypatch.setattr("EvoScientist.acp.mcp.SessionMCP", _FakeMCP)
    monkeypatch.setattr("EvoScientist.acp.agent._MCP_QUIET_SECONDS", 0.01)
    _FakeMCP.made = []
    gateway = FakeGraphGateway(stream=scripted_stream([[DONE], [DONE]]))
    editor = FakeEditor()
    server = McpServerStdio(name="good", command="node", args=[], env=[])
    agent, sid = await _session(
        monkeypatch, tmp_path, config, gateway, editor, mcp_servers=[server]
    )
    await agent.prompt(session_id=sid, prompt=_text("one"))
    held = _FakeMCP.made[0]
    held.connected.clear()

    turn = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("two")))
    async with asyncio.timeout(5):
        while "Connecting the editor's MCP servers" not in editor.messages():
            await asyncio.sleep(0.01)
    assert len(gateway.requests) == 1
    held.connected.set()
    await asyncio.wait_for(turn, 5)

    assert len(gateway.requests) == 2


@pytest.mark.parametrize("how", ["load_session", "resume_session"])
async def test_a_reopened_session_attaches_its_mcp_servers_again(
    monkeypatch, tmp_path, config, how
):
    from acp.schema import McpServerStdio

    monkeypatch.setattr("EvoScientist.acp.mcp.SessionMCP", _FakeMCP)
    _FakeMCP.made = []
    server = McpServerStdio(name="good", command="node", args=[], env=[])
    agent = await _agent(monkeypatch, config, _stored(tmp_path), FakeEditor())

    for _ in range(2):
        await getattr(agent, how)(
            cwd=str(tmp_path), session_id="t-1", mcp_servers=[server]
        )

    first, second = _FakeMCP.made
    assert (first.ended, second.ended) == (["stop"], [])
    assert first.servers == second.servers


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


@pytest.mark.parametrize(
    ("saved", "finished", "claude", "says"),
    [
        ("provider: deepseek\ndeepseek_api_key: sk\n", True, True, None),
        # Closed at the model question: the old provider's model is still set.
        ("provider: deepseek\ndeepseek_api_key: sk\n", False, True, ""),
        (
            "provider: openrouter\nopenrouter_api_key: sk\nmodel: not-a-model\n",
            True,
            True,
            "'not-a-model'",
        ),
        (
            "provider: openrouter\nopenrouter_api_key: sk\nmodel: openai/gpt-5\n",
            True,
            True,
            None,
        ),
        ("provider: deepseek\n", True, True, "No credentials for deepseek"),
        ("provider: '[/x]'\n", True, True, "No credentials for [/x]"),
        ("provider: anthropic\nanthropic_auth_mode: oauth\n", True, True, None),
        ("provider: anthropic\nanthropic_auth_mode: oauth\n", True, False, "expired"),
        (
            "provider: deepseek\ndeepseek_api_key: sk\nanthropic_auth_mode: oauth\n",
            True,
            False,
            None,
        ),
    ],
)
def test_acp_onboard_exits_with_whether_the_model_can_run(
    monkeypatch, saved, finished, claude, says
):
    """*says* is why the model cannot run; None when it can."""

    def check() -> None:
        if not claude:
            raise RuntimeError("expired")

    monkeypatch.setattr("EvoScientist.ccproxy_manager.check_ccproxy_ready", check)

    result = _run_onboard(monkeypatch, saved, finished=finished)

    assert isinstance(result.exception, SystemExit | None)
    assert result.exit_code == (0 if says is None else 1)
    assert (says or "") in result.output


@pytest.mark.parametrize(
    ("server", "stopped", "says"),
    [
        ("idle", True, ""),
        ("active", False, "EvoSci server stop"),
        ("unknown", False, "EvoSci server stop"),
        ("owned by the desktop app", False, "restart the EvoSci deploy"),
        ("current", False, ""),
        ("gone", False, ""),
        ("other", False, ""),
        ("silent", False, "EvoSci server stop"),
    ],
)
def test_acp_onboard_stops_an_older_server_only_when_idle(
    monkeypatch, server, stopped, says
):
    from EvoScientist.langgraph_dev import manager

    record = ServerRecord(
        pid=1,
        port=16174,
        host="127.0.0.1",
        lasting="owned" not in server,
        fields={"config_fingerprint": "new" if server == "current" else "old"},
    )
    stops: list[Any] = []
    monkeypatch.setattr(manager, "read_record", lambda **_kw: record)
    monkeypatch.setattr(manager, "owner_running", lambda _record: True)
    monkeypatch.setattr(manager, "_server_config_fingerprint", lambda _config: "new")
    answers = {"gone": "refused", "other": "other", "silent": "silent"}
    monkeypatch.setattr(manager, "ask", lambda _url: answers.get(server, "own"))

    def stop(*, keep_owned, record):
        if keep_owned and not record.lasting:
            raise manager.ServerKeptError("An EvoSci deploy owns it.")
        stops.append(record)

    monkeypatch.setattr(manager, "stop_server", stop)
    monkeypatch.setattr(
        "EvoScientist.deploy.busy._probe_active_state",
        lambda _url: server if server in ("active", "unknown") else "idle",
    )

    result = _run_onboard(monkeypatch, "provider: deepseek\ndeepseek_api_key: sk\n")

    assert result.exit_code == 0
    assert stops == ([record] if stopped else [])
    output = " ".join(result.output.split())
    assert ("previous settings" in output) is bool(says)
    assert says in output
    assert ("An EvoSci deploy owns it." in output) is server.startswith("owned")


async def test_cancelled_session_new_does_not_cancel_the_server_start(
    monkeypatch, tmp_path, config
):
    """The start is shared: one editor request giving up must not end it."""
    import threading

    release = threading.Event()

    def serve(_config, _folder):
        release.wait(5)
        return ServerResult(served=True)

    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.serve_project", serve)
    gateway = FakeGraphGateway()
    monkeypatch.setattr(
        "EvoScientist.gateway.runtime.create_runtime_gateways",
        lambda **_kw: SimpleNamespace(graph_gateway=gateway),
    )
    monkeypatch.setattr("EvoScientist.acp.agent.current_config", lambda: config)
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
            await asyncio.sleep(0.01)

    closing = asyncio.create_task(agent.close_session(session_id=sid))
    await asyncio.sleep(0)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    await asyncio.wait_for(turn, 5)
    response = await agent.prompt(session_id=sid, prompt=_text("again"))

    assert response.stop_reason == "end_turn"


async def test_what_the_gateway_says_about_a_turn_reaches_its_session(
    monkeypatch, tmp_path, config
):
    """A fallback answers from another model than the session's option shows;
    two sessions share the gateway, so each turn gets its own lines."""
    gateways: dict[str, Any] = {}

    async def stream(request):
        yield {"type": "thinking", "content": "hmm", "id": 0}
        gateways["events"].emit_fallback_notice(f"  -> fallback for {request.message}")
        await asyncio.sleep(0)
        yield {"type": "text", "content": "ans"}
        gateways["events"].emit_notice(f"reconnected {request.message}")
        yield {"type": "text", "content": "wer"}
        yield DONE
        gateways["events"].emit_notice(f"end of {request.message}")

    gateway = FakeGraphGateway(stream=stream, generated_thread_ids=["s-1", "s-2"])
    seen: dict[str, str] = {"s-1": "", "s-2": ""}
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)

    def create(*, events=None, **_kw):
        gateways["events"] = events
        return SimpleNamespace(graph_gateway=gateway)

    async def record(session_id, update, **_kw):
        if update.session_update == "agent_message_chunk":
            seen[session_id] += update.content.text

    monkeypatch.setattr("EvoScientist.gateway.runtime.create_runtime_gateways", create)
    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.ask", lambda _url: "own")
    monkeypatch.setattr(editor, "session_update", record)
    sids = [(await agent.new_session(cwd=str(tmp_path))).session_id for _ in range(2)]

    await asyncio.gather(
        *(agent.prompt(session_id=sid, prompt=_text(sid)) for sid in sids)
    )

    assert {sid: " ".join(said.split()) for sid, said in seen.items()} == {
        sid: f"_-> fallback for {sid}_ answer _reconnected {sid}_ _end of {sid}_"
        for sid in sids
    }


def _save_config(text: str) -> None:
    from EvoScientist.config.settings import get_config_path

    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("provider: anthropic\n" + text)


@pytest.mark.parametrize(
    "before",
    ["", "anthropic_auth_mode: api_key\n", "anthropic_auth_mode: oauht\n"],
    ids=["unset", "api-key", "rejected-value"],
)
def test_a_reread_config_takes_a_saved_oauth_mode(monkeypatch, before):
    """What this process exported from the first config, also the default it
    put in place of a value it rejected, must not override the file the
    sign-in wizard saved; a variable the user set still does."""
    from EvoScientist.acp.agent import current_config

    # Set before the process reads its config, as a user does.
    monkeypatch.setenv("EVOSCIENTIST_MODEL_FALLBACKS", "gpt-5:openai")
    monkeypatch.setenv("EVOSCIENTIST_DANGEROUS_MODE", "false")
    _save_config(before)
    assert current_config().anthropic_auth_mode == "api_key"

    _save_config("anthropic_auth_mode: oauth\ndangerous_mode: true\n")
    config = current_config()

    assert config.anthropic_auth_mode == "oauth"
    assert config.dangerous_mode is False
    assert config.model_fallbacks == "gpt-5:openai"


@pytest.mark.parametrize(
    ("exported", "saved", "key"),
    [(None, "anthropic_api_key: sk-real\n", "sk-real"), ("sk-user", "", "sk-user")],
)
def test_a_reread_config_drops_the_old_claude_sign_in_route(
    monkeypatch, exported, saved, key
):
    """Switching from Claude sign-in to an API key: the ccproxy route this
    process exported does not outlive it, and the user's own key is back."""
    from EvoScientist.acp.agent import current_config
    from EvoScientist.ccproxy_manager import setup_ccproxy_env
    from EvoScientist.config.settings import env_origin

    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    if exported:
        monkeypatch.setenv("ANTHROPIC_API_KEY", exported)
    _save_config("anthropic_auth_mode: oauth\n")
    signed_in = current_config()
    setup_ccproxy_env(18000)

    assert current_config() == signed_in
    setup_ccproxy_env(18000)
    _save_config(saved)

    assert current_config().anthropic_api_key == key
    assert os.environ["ANTHROPIC_API_KEY"] == key
    assert "ANTHROPIC_BASE_URL" not in os.environ
    assert (env_origin("ANTHROPIC_API_KEY") is None) is bool(exported)


@pytest.mark.parametrize("method", ["new_session", "resume_session"])
async def test_the_next_session_takes_the_new_provider_and_clears_old_notices(
    monkeypatch, tmp_path, config, method
):
    """Signing in again with credentials that still worked: the next session
    runs the new provider, and one opened before drops the old notice."""
    gateway = _stored(tmp_path)
    gateway.stream = scripted_stream([[DONE]])
    stored = {"session_id": "t-1"} if method == "resume_session" else {}
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)
    # The server runs DeepSeek settings before this process knows of them.
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project",
        lambda config, _folder: ServerResult(
            served=True, drift=config.provider != "deepseek"
        ),
    )
    sid = (await agent.new_session(cwd=str(tmp_path))).session_id
    switched = EvoScientistConfig(
        provider="deepseek", model="deepseek-chat", deepseek_api_key="k"
    )
    monkeypatch.setattr("EvoScientist.acp.agent.current_config", lambda: switched)

    opened = await getattr(agent, method)(cwd=str(tmp_path), **stored)
    await agent.prompt(session_id=sid, prompt=_text("hi"))

    model = next(o for o in opened.config_options if o.id == "model")
    assert model.current_value == "deepseek:deepseek-chat"
    assert _DRIFT not in editor.messages()


async def test_drift_found_by_one_session_reaches_open_ones_once(
    monkeypatch, tmp_path, config
):
    gateway = FakeGraphGateway(
        stream=scripted_stream([[DONE], [DONE]]),
        generated_thread_ids=["s-1", "s-2", "s-3"],
    )
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)
    sid = (await agent.new_session(cwd=str(tmp_path))).session_id
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project",
        lambda _config, _folder: ServerResult(served=True, drift=True),
    )

    await agent.new_session(cwd=str(tmp_path))
    await agent.prompt(session_id=sid, prompt=_text("hi"))
    # Another session meets the same out-of-date server.
    await agent.new_session(cwd=str(tmp_path))
    await agent.prompt(session_id=sid, prompt=_text("again"))

    assert editor.messages().count(_DRIFT) == 1


@pytest.mark.parametrize("on", [False, True])
async def test_a_session_whose_commands_run_without_a_sandbox_is_told(
    monkeypatch, tmp_path, config, on
):
    from EvoScientist.langgraph_dev import manager
    from EvoScientist.langgraph_dev.registration import ServerExposure

    gateway = FakeGraphGateway(stream=scripted_stream([[DONE]]))
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)
    answer = {
        "launcher": "bubblewrap" if on else None,
        "line": "Sandbox: the line.",
        "notice": None if on else "The notice.",
    }

    other = {"launcher": None, "line": "Another folder's.", "notice": "Its notice."}
    if not on:
        other = {"launcher": "bubblewrap", "line": "Another folder's.", "notice": None}

    def serve(_config, _folder):
        manager.SERVER_EXPOSURE = ServerExposure.of("127.0.0.1", False, answer)
        return ServerResult(served=True)

    note_drift = agent._note_drift

    def then_another_registration(result):
        # Another folder registers as soon as the lock is free.
        note_drift(result)
        manager.SERVER_EXPOSURE = ServerExposure.of("127.0.0.1", False, other)

    monkeypatch.setattr(manager, "SERVER_EXPOSURE", None)
    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.serve_project", serve)
    monkeypatch.setattr(agent, "_note_drift", then_another_registration)

    sid = (await agent.new_session(cwd=str(tmp_path))).session_id
    await agent.prompt(session_id=sid, prompt=_text("hi"))

    said = editor.messages()
    assert ("Sandbox: the line.\nThe notice." in said) is not on
    assert ("Sandbox: the line." in said) is not on
    assert "Another folder's." not in said


async def test_two_sessions_opened_at_once_in_one_folder_are_both_told(
    monkeypatch, tmp_path, config
):
    """The second registration can answer before the first one reads its
    answer: both read the folder's answer, and neither clears the notice."""
    from EvoScientist.langgraph_dev import manager
    from EvoScientist.langgraph_dev.registration import ServerExposure

    gateway = FakeGraphGateway(
        stream=scripted_stream([[DONE]] * 2), generated_thread_ids=["s-1", "s-2"]
    )
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)
    off = {"launcher": None, "line": "Sandbox: off.", "notice": "The notice."}

    def serve(_config, _folder):
        manager.SERVER_EXPOSURE = ServerExposure.of("127.0.0.1", False, off)
        return ServerResult(served=True)

    registered, second_done = [], asyncio.Event()
    register = agent._serve

    async def first_reads_last(folder):
        result = await register(folder)
        if folder is not None:
            registered.append(folder)
            if len(registered) == 1:
                await second_done.wait()
            else:
                second_done.set()
        return result

    monkeypatch.setattr(manager, "SERVER_EXPOSURE", None)
    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.serve_project", serve)
    monkeypatch.setattr(agent, "_serve", first_reads_last)
    first, second = await asyncio.wait_for(
        asyncio.gather(
            agent.new_session(cwd=str(tmp_path)), agent.new_session(cwd=str(tmp_path))
        ),
        10,
    )
    for session in (first, second):
        await agent.prompt(session_id=session.session_id, prompt=_text("hi"))

    assert editor.messages().count("Sandbox: off.\nThe notice.") == 2


async def test_a_server_started_again_tells_open_sessions_its_new_sandbox(
    monkeypatch, tmp_path, config
):
    """The server stopped, and the one started again answers "off". The
    prompt that finds it stopped is in one folder; a session open in another
    hears it too."""
    from EvoScientist.langgraph_dev import manager
    from EvoScientist.langgraph_dev.registration import ServerExposure

    gateway = FakeGraphGateway(
        stream=scripted_stream([[DONE]] * 4),
        generated_thread_ids=["s-1", "s-2", "s-3"],
    )
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)
    on = {"launcher": "bubblewrap", "line": "Sandbox: on.", "notice": None}
    off = {"launcher": None, "line": "Sandbox: off now.", "notice": "The notice."}
    restarted: list[bool] = []

    def serve(_config, folder):
        if folder is not None:  # a registration, not the start alone
            answer = off if restarted else on
            manager.SERVER_EXPOSURE = ServerExposure.of("127.0.0.1", False, answer)
        return ServerResult(served=True)

    monkeypatch.setattr(manager, "SERVER_EXPOSURE", None)
    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.serve_project", serve)
    folders = [tmp_path / "a", tmp_path / "b"]
    sids = []
    for folder in folders:
        folder.mkdir()
        sids.append((await agent.new_session(cwd=str(folder))).session_id)
        await agent.prompt(session_id=sids[-1], prompt=_text("hi"))
    assert "Sandbox:" not in editor.messages()

    restarted.append(True)
    refusals = iter(["refused"])  # only the first prompt finds it stopped
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.ask",
        lambda _url: next(refusals, "answered"),
    )
    for sid in sids:
        await agent.prompt(session_id=sid, prompt=_text("again"))

    assert editor.messages().count("Sandbox: off now.\nThe notice.") == 2


@pytest.mark.parametrize("editor_mcp", [False, True])
async def test_an_approval_resumes_after_the_server_was_stopped_meanwhile(
    monkeypatch, tmp_path, config, editor_mcp
):
    """``EvoSci server stop`` or signing in again: a server that only waits for
    an approval counts as idle. The server started again gets the editor's MCP
    servers before the resumed run, and one it could not connect is said."""
    from acp.schema import McpServerStdio

    server = "own"
    streamed_on: list[tuple[str, bool]] = []
    scripted = scripted_stream([[_approval(), DONE], [DONE]])

    lost: list[str] = []  # what the server started again has to attach

    class _SlowMCP(_FakeMCP):
        async def ready(self):
            if lost:
                await asyncio.sleep(0.05)
                self.failed = ["good: gone"]
                lost.clear()

    monkeypatch.setattr("EvoScientist.acp.mcp.SessionMCP", _SlowMCP)
    _FakeMCP.made = []

    async def stream(request):
        streamed_on.append((server, not lost))
        async for event in scripted(request):
            yield event

    editor = FakeEditor("allow")
    agent = await _agent(monkeypatch, config, FakeGraphGateway(stream=stream), editor)

    def serve(_config, _folder):
        nonlocal server
        if server == "refused" and editor_mcp:
            lost.append("good")
        server = "own"
        return _UP

    answer = editor.request_permission

    async def stop_then_answer(**kwargs):
        nonlocal server
        server = "refused"
        return await answer(**kwargs)

    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.serve_project", serve)
    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.ask", lambda _url: server)
    servers = [McpServerStdio(name="good", command="node", args=[], env=[])]
    sid = (
        await agent.new_session(
            cwd=str(tmp_path), mcp_servers=servers if editor_mcp else None
        )
    ).session_id
    editor.request_permission = stop_then_answer

    await agent.prompt(session_id=sid, prompt=_text("go"))

    assert streamed_on == [("own", True), ("own", True)]
    said = [editor.messages().count(text) for text in ("bad: boom", "good: gone")]
    assert said == ([1, 1] if editor_mcp else [0, 0])


async def test_after_a_failed_registration_the_next_request_finds_the_server_again(
    monkeypatch, tmp_path, config
):
    """The one it finds runs the current settings, so the old notice goes."""
    gateway = FakeGraphGateway(stream=scripted_stream([[DONE]]))
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)
    found = ServerResult(served=True, drift=True)
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.serve_project", lambda *_: found
    )
    sid = (await agent.new_session(cwd=str(tmp_path))).session_id
    found = ServerResult(problem="start_failed", error="it stopped")
    with pytest.raises(RequestError, match="it stopped"):
        await agent.new_session(cwd=str(tmp_path))
    found = _UP

    await agent.delete_session(session_id="s-9")
    await agent.prompt(session_id=sid, prompt=_text("hi"))

    assert _DRIFT not in editor.messages()


async def test_a_server_stopped_by_hand_starts_with_the_settings_saved_since(
    monkeypatch, tmp_path, config
):
    """The user follows the notice: ``EvoSci server stop``, then a prompt in
    the same session. No session is told to restart the server any more."""
    gateway = FakeGraphGateway(
        stream=scripted_stream([[DONE]] * 3), generated_thread_ids=["s-1", "s-2"]
    )
    editor = FakeEditor()
    agent = await _agent(monkeypatch, config, gateway, editor)
    saved = replace(config, anthropic_api_key="sk-new")
    started: list[Any] = [None]

    def serve(asked, _folder):
        if started[-1] == "stopped":
            started.append(asked)
        return ServerResult(served=True, drift=started[-1] != saved)

    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.serve_project", serve)
    first = (await agent.new_session(cwd=str(tmp_path))).session_id
    monkeypatch.setattr("EvoScientist.acp.agent.current_config", lambda: saved)
    started.append("stopped")
    monkeypatch.setattr(
        "EvoScientist.langgraph_dev.manager.ask", lambda _url: "refused"
    )
    await agent.prompt(session_id=first, prompt=_text("hi"))
    second = (await agent.new_session(cwd=str(tmp_path))).session_id
    await agent.prompt(session_id=second, prompt=_text("hi"))

    assert started[-1] == saved
    assert _DRIFT not in editor.messages()


async def test_the_config_is_not_read_while_a_server_starts(
    monkeypatch, tmp_path, config
):
    """Reading it takes this process's exported keys away for a moment; a
    server launched in it would run without them."""
    import threading

    agent = await _agent(monkeypatch, config, FakeGraphGateway(), FakeEditor())
    agent._register_lock = lock = _WatchedLock()
    starting, release = threading.Event(), threading.Event()
    reads_during_start: list[bool] = []

    def serve(_config, folder):
        if folder is None:
            starting.set()
            release.wait(5)
            starting.clear()
        return ServerResult(served=True)

    def read() -> Any:
        reads_during_start.append(starting.is_set())
        return config

    monkeypatch.setattr("EvoScientist.langgraph_dev.manager.serve_project", serve)
    monkeypatch.setattr("EvoScientist.acp.agent.current_config", read)
    agent.start_when_ready()
    try:
        assert await asyncio.to_thread(starting.wait, 5)
        opening = asyncio.create_task(agent.new_session(cwd=str(tmp_path)))
        # The start holds the lock; the session's config read waits for it.
        await lock.tried(2)
    finally:
        release.set()
    await asyncio.wait_for(opening, 5)

    assert reads_during_start == [False]


@pytest.mark.parametrize(
    ("tool", "args", "shown"),
    [
        ("execute", {"command": "make\nmake test"}, []),
        (
            "start_async_task",
            {"subagent_type": "a", "description": "Plot it\nthen upload it"},
            ["a: Plot it\nthen upload it"],
        ),
    ],
)
async def test_permission_shows_the_instructions_its_title_cuts(
    monkeypatch, tmp_path, config, tool, args, shown
):
    gateway = FakeGraphGateway(
        stream=scripted_stream([[_approval(tool, args), DONE], [DONE]])
    )
    editor = FakeEditor("allow")
    agent, sid = await _session(monkeypatch, tmp_path, config, gateway, editor)

    await agent.prompt(session_id=sid, prompt=_text("go"))

    content = editor.asked[0].tool_call.content or []
    assert [block.content.text for block in content] == shown
