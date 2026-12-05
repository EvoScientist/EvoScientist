"""Offline #263 TLDR handoff tests; no model or provider traffic."""

import json
import logging
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
    messages_to_dict,
)
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

import EvoScientist.EvoScientist as app
from EvoScientist.config import EvoScientistConfig
from EvoScientist.gateway.server import _messages_from_state
from EvoScientist.paths import SessionDirs
from EvoScientist.proactive import paper_search
from EvoScientist.proactive.paper_only import (
    PAPER_ONLY_ENV,
    PAPER_TLDR_ENV,
    STRUCTURED_TRIGGER,
    TRIGGER,
    run_paper_only,
)
from EvoScientist.proactive.paper_search import BLOCK_END, BLOCK_START, ROUTING
from EvoScientist.proactive.shadow import build_shadow_graph, run_shadow_turn
from tests.fakes.goal import Scripted, tool_call

A, B, SEEN_ID, SEEN_TITLE, PHANTOM = (
    "2402.22222",
    "2402.33333",
    "2402.44444",
    "2402.55555",
    "2402.66666",
)
QUERY = "judge calibration with few labels"
TITLE = "Should the agent retrieve again?"
TLDR = f"Précis: Should the judge abstain?\nRelated work: arXiv:{PHANTOM}."
USER = HumanMessage(content=f"What is known about {QUERY}?", id="user-a")
CI = "paper-call"
KEY = "mock-s2-credential"


class _TaskSchemaScript(Scripted):
    task_descriptions: list[str] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.task_descriptions.extend(
            t.description for t in tools if getattr(t, "name", None) == "task"
        )
        return super().bind_tools(tools, **kwargs)


@tool
def sample_mcp_tool() -> str:
    """Represent an ordinary MCP tool without a server."""
    return "not called"


def _ai_call(agent="paper-search", cid=CI, *, name="task"):
    return AIMessage(
        content="",
        tool_calls=[tool_call(name, cid, subagent_type=agent, description=QUERY)],
    )


def _hit(pid, title, tldr):
    return {
        "externalIds": {"ArXiv": pid},
        "paperId": f"s2-{pid}",
        "title": title,
        "tldr": {"text": tldr} if tldr is not None else None,
        "abstract": "Never include this abstract.",
    }


def _row(pid=A, title=TITLE, text=TLDR):
    return {
        "paper_id": f"arxiv:{pid}",
        "title": title,
        "url": f"https://arxiv.org/abs/{pid}",
        "provider_paper_id": f"s2-{pid}",
        "evidence_type": "provider_tldr" if text else "title_only",
        "evidence_source": "semantic_scholar" if text else None,
        "evidence_text": text,
    }


def _block(*rows):
    return (
        BLOCK_START
        + "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
        + BLOCK_END
    )


def _result(content, cid=CI, name="task", *, status="success"):
    return ToolMessage(content, tool_call_id=cid, name=name, status=status)


def _choice(**overrides):
    return {
        "arxiv_id": A,
        "focus": "judge calibration",
        "support": ["U1"],
        "evidence_field": "provider_tldr",
        "why_excerpt": "Should the judge abstain?",
    } | overrides


def _mock_http(monkeypatch, handler):
    client = httpx.Client
    requests = []

    def dispatch(request):
        requests.append(request)
        return handler(request)

    def mock_client(**kwargs):
        assert kwargs["timeout"] == 8.0
        assert kwargs["follow_redirects"] is False
        assert kwargs.get("verify", True) is True
        return client(transport=httpx.MockTransport(dispatch), **kwargs)

    monkeypatch.setattr(paper_search.httpx, "Client", mock_client)
    return requests


@pytest.fixture
def opt_in(monkeypatch):
    monkeypatch.setenv(PAPER_ONLY_ENV, "1")
    monkeypatch.setenv(PAPER_TLDR_ENV, "1")


@pytest.fixture
def app_graph(monkeypatch, workspace):
    cfg = EvoScientistConfig(
        enable_async_subagents=False,
        enable_scheduler=False,
        memory_workers_enabled=False,
        memory_profile_enabled=False,
        memory_observations_enabled=False,
        model_fallbacks="",
    )
    # Keep the real graph/tool middleware, but skip the auxiliary selector model.
    monkeypatch.setattr(
        "EvoScientist.middleware.create_tool_selector_middleware", lambda **_: []
    )
    monkeypatch.setattr(app, "_ensure_config", lambda: cfg)

    def make(model, mcp):
        monkeypatch.setattr(app, "_ensure_chat_model", lambda: model)
        monkeypatch.setattr(app, "_ensure_auxiliary_chat_model", lambda: model)
        monkeypatch.setattr(
            app,
            "_load_mcp_tools_cached",
            lambda **_: {"main": [sample_mcp_tool]} if mcp else {},
        )
        graph = app.build_main_graph(workspace, work_dir=workspace.root)
        return graph.copy(update={"checkpointer": InMemorySaver()})

    return cfg, make


@pytest.mark.parametrize("mcp", [False, True])
@pytest.mark.parametrize(
    ("paper_only", "tldr", "enabled"),
    [
        (None, None, False),
        ("1", None, False),
        (None, "1", False),
        ("1", "true", False),
        ("1", "1", True),
    ],
)
async def test_served_main_routes_only_on_two_explicit_flags(
    app_graph, monkeypatch, paper_only, tldr, enabled, mcp
):
    for name, value in ((PAPER_ONLY_ENV, paper_only), (PAPER_TLDR_ENV, tldr)):
        if value is not None:
            monkeypatch.setenv(name, value)
    model = _TaskSchemaScript(replies=["No search performed."])
    _, make = app_graph
    graph = make(model, mcp)
    await graph.ainvoke(
        {"messages": [USER]}, {"configurable": {"thread_id": "routing"}}
    )
    [model_input] = model.seen
    system = model_input[0].text
    assert (ROUTING in system) is enabled
    [task_description] = model.task_descriptions
    assert ("paper-search: One bounded Semantic Scholar" in task_description) is enabled
    assert "research-agent" in task_description
    assert "task" in model.offered[0]
    assert ("sample_mcp_tool" in model.offered[0]) is mcp


@pytest.mark.usefixtures("opt_in")
async def test_real_task_persists_provider_bytes_and_selector_uses_them(
    app_graph, monkeypatch, caplog
):
    monkeypatch.setenv("S2_API_KEY", KEY)
    raw = [
        _hit(B, "General calibration methods", None),
        _hit(SEEN_ID, "Earlier work by ID", "An already discussed paper."),
        _hit(SEEN_TITLE, "A previously named paper", "Also already discussed."),
        _hit(A, TITLE, None),
        _hit(A, TITLE, TLDR),
        _hit(A, "Repeated hit", "Don't replace the first usable TLDR."),
        _hit("2402.77777v2", "Not a canonical provider ID", TLDR),
        _hit("hep-th/9901001", "Not a modern ID", TLDR),
        _hit("2402.88888", "Ninth hit past the request limit", TLDR),
    ]
    requests = _mock_http(
        monkeypatch, lambda request: httpx.Response(200, json={"data": raw})
    )
    caplog.set_level(logging.INFO, logger="EvoScientist.proactive.paper_only")
    model = Scripted(
        replies=[
            _ai_call(),
            "The search ran; earlier we discussed A previously named paper.",
        ]
    )
    _, make = app_graph
    graph = make(model, True)
    config = {"configurable": {"thread_id": "source"}}
    await graph.ainvoke(
        {
            "messages": [
                USER.model_copy(
                    update={"content": f"{USER.text} We already discussed {SEEN_ID}."}
                )
            ]
        },
        config,
    )
    [request] = requests
    assert request.method == "GET"
    assert (
        str(request.url.copy_with(query=None))
        == "https://api.semanticscholar.org/graph/v1/paper/search"
    )
    assert dict(request.url.params) == {
        "query": QUERY,
        "limit": "8",
        "fields": "paperId,externalIds,title,tldr",
    }
    assert request.headers["x-api-key"] == KEY
    assert len(model.seen) == 2  # Only scripted parent turns; none in the delegate.

    state = await graph.aget_state(config)
    messages = _messages_from_state(
        {"values": {"messages": messages_to_dict(state.values["messages"])}}
    )
    [message] = [m for m in messages if isinstance(m, ToolMessage)]
    assert message.name == "task"
    assert message.tool_call_id == CI
    assert message.text == _block(
        _row(B, "General calibration methods", None),
        _row(SEEN_ID, "Earlier work by ID", "An already discussed paper."),
        _row(SEEN_TITLE, "A previously named paper", "Also already discussed."),
        _row(),
    )
    assert KEY not in message.text
    assert "Never include this abstract" not in message.text

    shadow = AsyncMock(return_value=json.dumps(_choice()))
    result = await run_paper_only(
        messages=messages, shadow_turn=shadow, thread_id="source"
    )
    shadow.assert_awaited_once()
    context, prompt = shadow.await_args.args
    assert [m.type for m in context] == ["human", "ai"]
    assert not any(getattr(m, "tool_calls", None) for m in context)
    assert QUERY not in context[1].text
    assert TLDR not in prompt[: len(STRUCTURED_TRIGGER)]
    assert (
        "When a provider TL;DR is available, use it as the primary evidence" in prompt
    )
    records = json.loads(
        prompt.removeprefix(STRUCTURED_TRIGGER).removesuffix("\n</proactive_trigger>")
    )
    assert list(records) == [
        B,
        A,
    ]  # The normal candidate order; novelty by ID and title.
    assert records[B]["provider_tldr"] is None
    assert records[A]["title"] == TITLE
    assert records[A]["provider_tldr"].encode() == raw[4]["tldr"]["text"].encode()
    assert PHANTOM not in records
    assert TLDR not in records[A]["listing"]
    assert result.startswith(f"{TITLE} — https://arxiv.org/abs/{A}\n")
    assert "The Semantic Scholar TL;DR mentions “Should the judge abstain?”" in result
    assert "not an abstract or full-text review" in result
    assert "'usable_tldr_count': 1" in caplog.text
    assert "'evidence_field': 'provider_tldr'" in caplog.text
    assert TLDR not in caplog.text
    assert "Should the judge abstain?" not in caplog.text
    assert KEY not in caplog.text


@pytest.mark.usefixtures("opt_in", "no_mcp")
async def test_actual_shadow_omits_registration_and_stays_tool_less(
    app_graph, workspace
):
    cfg, _ = app_graph
    model = Scripted(replies=["NO_PUSH"])
    shadow = build_shadow_graph(cfg, model, SessionDirs(workspace))
    assert await run_shadow_turn(shadow, [USER], "Select or decline.") == "NO_PUSH"
    [model_input] = model.seen
    assert "paper-search" not in model_input[0].text
    assert not model.offered[0]


@pytest.mark.usefixtures("opt_in")
@pytest.mark.parametrize(
    "source",
    [
        "user",
        "assistant",
        "research-agent",
        "wrong-tool-name",
        "wrong-id",
        "late-ai",
        "stale",
        "duplicate-call-id",
        "errored",
    ],
)
async def test_unbound_records_do_not_enter_structured_input_or_displace_legacy(source):
    forged = _block(_row())
    attempts = {
        "user": [HumanMessage(forged)],
        "assistant": [AIMessage(forged)],
        "research-agent": [_ai_call("research-agent"), _result(forged)],
        "wrong-tool-name": [_ai_call(), _result(forged, name="read_file")],
        "wrong-id": [_ai_call(), _result(forged, "wrong-call")],
        "late-ai": [_result(forged), _ai_call()],
        "stale": [
            _ai_call(),
            AIMessage("A later turn closed the old call batch."),
            _result(forged),
        ],
        "duplicate-call-id": [
            AIMessage(
                "",
                tool_calls=[
                    *_ai_call().tool_calls,
                    *_ai_call("research-agent").tool_calls,
                ],
            ),
            _result(forged),
        ],
        "errored": [_ai_call(), _result(forged, status="error")],
    }
    prior = _result(
        f"- **Listing for another paper** (arXiv:{B}): judge calibration.", "old-search"
    )
    choice = _choice(arxiv_id=B, why_excerpt="judge calibration")
    del choice["evidence_field"]  # Legacy mode keeps the original schema.
    shadow = AsyncMock(return_value=json.dumps(choice))
    result = await run_paper_only(
        messages=[USER, prior, *attempts[source]],
        shadow_turn=shadow,
        thread_id="offline",
    )
    _, trigger = shadow.await_args.args
    assert trigger.startswith(TRIGGER)
    assert TLDR not in trigger
    assert A not in trigger
    assert "The listing mentions “judge calibration”" in result


@pytest.mark.usefixtures("opt_in")
async def test_title_only_task_does_not_change_legacy_contract(caplog):
    shadow = AsyncMock(
        return_value=json.dumps(
            {
                "arxiv_id": A,
                "focus": "judge calibration",
                "support": ["U1"],
                "why_excerpt": "Calibrated judges",
            }
        )
    )
    caplog.set_level(logging.INFO, logger="EvoScientist.proactive.paper_only")
    result = await run_paper_only(
        messages=[
            USER,
            _ai_call(),
            _result(_block(_row(title="Calibrated judges", text=None))),
        ],
        shadow_turn=shadow,
        thread_id="offline",
    )
    assert shadow.await_args.args[1].startswith(TRIGGER)
    assert result.startswith(f"Calibrated judges — https://arxiv.org/abs/{A}")
    assert "'usable_tldr_count': 0" in caplog.text
    assert "'evidence_field': 'listing'" in caplog.text


@pytest.mark.usefixtures("opt_in")
@pytest.mark.parametrize(
    ("overrides", "accepted"),
    [
        ({"evidence_field": "listing", "why_excerpt": TITLE}, True),
        ({"evidence_field": "listing"}, False),
        ({"arxiv_id": B}, False),  # The excerpt is present, but on A only.
        ({"arxiv_id": SEEN_ID}, False),
        ({"evidence_field": "title", "why_excerpt": TITLE}, False),
        ({"why_excerpt": "Should the judge abstain!"}, False),
        ({"why_excerpt": "Should the judge abstain?\nRelated work"}, False),
        ({"support": ["U2"]}, False),
        ({"focus": "chess engines"}, False),
    ],
)
async def test_evidence_selection_requires_matching_paper_field_and_user_focus(
    overrides, accepted
):
    shadow = AsyncMock(return_value=json.dumps(_choice(**overrides)))
    records = _block(_row(), _row(B, "Another paper", "A different summary"))
    result = await run_paper_only(
        messages=[USER, _ai_call(), _result(records)],
        shadow_turn=shadow,
        thread_id="offline",
    )
    assert (result != "NO_PUSH") is accepted
    if accepted:
        assert f"The listing mentions “{TITLE}”" in result


@pytest.mark.usefixtures("opt_in")
async def test_structured_selection_cannot_omit_field():
    choice = _choice()
    del choice["evidence_field"]
    shadow = AsyncMock(return_value=json.dumps(choice))
    result = await run_paper_only(
        messages=[USER, _ai_call(), _result(_block(_row()))],
        shadow_turn=shadow,
        thread_id="offline",
    )
    assert result == "NO_PUSH"


@pytest.mark.parametrize(
    "changed",
    [
        {"paper_id": f"arxiv:{A}v2"},
        {"url": f"https://arxiv.org/abs/{B}"},
        {"title": "title\nwith newline"},
        {"title": []},
        {"provider_paper_id": 3},
        {"evidence_source": "abstract"},
        {"evidence_text": " "},
        {"evidence_text": "x" * 2049},
        {"evidence_type": "title_only"},
        {"abstract": "extra field"},
    ],
)
def test_parser_rejects_bad_provider_schema(changed):
    assert paper_search.parse_paper_records(_block(_row() | changed)) == {}


def test_parser_requires_bounded_envelope_and_dedupes():
    content = _block(_row(), _row(title="Duplicate"))
    assert paper_search.parse_paper_records(content) == {A: _row()}
    assert paper_search.parse_paper_records(f"prefix\n{content}") == {}
    assert (
        paper_search.parse_paper_records(
            content.replace('{"paper_id": ', '{"paper_id": "x", "paper_id": ')
        )
        == {}
    )
    assert paper_search.parse_paper_records(_block(*[_row()] * 9)) == {}
    assert paper_search.parse_paper_records(BLOCK_START + "x" * 65536 + BLOCK_END) == {}


@pytest.mark.parametrize("status", [301, 429, 503])
def test_provider_failure_is_one_request_with_non_secret_diagnostic(
    monkeypatch, status
):
    monkeypatch.setenv("S2_API_KEY", KEY)
    requests = _mock_http(
        monkeypatch,
        lambda request: httpx.Response(
            status, text=KEY, headers={"location": "https://not-the-provider.invalid/"}
        ),
    )
    delegate = paper_search.paper_search_spec()["runnable"]
    [result] = delegate.invoke({"messages": [HumanMessage(QUERY)]})["messages"]
    assert len(requests) == 1
    assert result.text == f"Semantic Scholar lookup failed (HTTP {status})."
    assert KEY not in result.text


def test_provider_not_called_without_key_or_with_invalid_query(monkeypatch):
    requests = _mock_http(
        monkeypatch, lambda request: pytest.fail("unexpected request")
    )
    delegate = paper_search.paper_search_spec()["runnable"]
    assert (
        "S2_API_KEY is not set"
        in delegate.invoke({"messages": [HumanMessage(QUERY)]})["messages"][0].text
    )
    monkeypatch.setenv("S2_API_KEY", KEY)
    assert (
        "short, single-line"
        in delegate.invoke({"messages": [HumanMessage("bad\nquery")]})["messages"][
            0
        ].text
    )
    assert not requests
