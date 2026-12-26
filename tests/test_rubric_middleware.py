"""Shared acceptance grader: prompt, clearing rule and the revision loop."""

from __future__ import annotations

import logging

import pytest
from deepagents.backends import FilesystemBackend
from deepagents.middleware.rubric import GRADER_SYSTEM_PROMPT
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from EvoScientist.middleware.rubric import (
    GRADER_FILE_CHECK_PROMPT,
    create_rubric_middleware,
)
from tests.fakes.rubric import (
    FAIL,
    PASS,
    MainModel,
    RaisingFileBackend,
    ScriptedGrader,
)


class _OtherAfterAgent(AgentMiddleware):
    """Stands in for the memory-lifecycle and code-interpreter hooks."""

    name = "other_after_agent"

    def __init__(self) -> None:
        self.calls = 0

    def after_agent(self, state, runtime):
        self.calls += 1
        return None


def _agent(tmp_path, verdicts, replies, *, max_iterations=3, require_run_marker=False):
    grader = ScriptedGrader(verdicts=verdicts)
    other = _OtherAfterAgent()
    rubric = create_rubric_middleware(
        model=grader,
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        max_iterations=max_iterations,
        require_run_marker=require_run_marker,
    )
    agent = create_agent(
        model=MainModel(messages=iter([AIMessage(r) for r in replies])),
        tools=[],
        middleware=[other, rubric],
        checkpointer=InMemorySaver(),
    )
    return agent, grader, other, rubric


def _run(agent, payload, thread_id="t", *, marked=False):
    cfg = {"configurable": {"thread_id": thread_id}}
    if marked:
        cfg["configurable"]["rubric_run"] = {"mode": "input"}
    events = [
        data
        for _mode, data in agent.stream(payload, cfg, stream_mode=["custom"])
        if isinstance(data, dict)
    ]
    results = [e.get("result") for e in events if e["type"] == "rubric_evaluation_end"]
    return results, agent.get_state(cfg).values


def test_grader_prompt_is_upstream_plus_the_file_check(tmp_path):
    *_, rubric = _agent(tmp_path, [PASS], ["a"])
    assert rubric._system_prompt == GRADER_SYSTEM_PROMPT + GRADER_FILE_CHECK_PROMPT
    assert "check that file on disk" in GRADER_FILE_CHECK_PROMPT
    assert "Open only files that a criterion or the transcript names" in (
        GRADER_FILE_CHECK_PROMPT
    )


def test_revision_then_pass_clears_the_rubric(tmp_path):
    agent, grader, other, _rubric = _agent(tmp_path, [FAIL, PASS], ["draft", "revised"])
    results, values = _run(
        agent, {"messages": [HumanMessage("do it")], "rubric": "- c1"}
    )
    assert results == ["needs_revision", "satisfied"]
    assert values["rubric"] is None
    assert values["_rubric_status"] == "satisfied"
    assert grader.calls == 2
    assert other.calls == 1  # skipped on the revision pass, run once at the end
    feedback = [
        m
        for m in values["messages"]
        if isinstance(m, HumanMessage) and m.additional_kwargs.get("lc_source")
    ]
    assert [m.additional_kwargs["lc_source"] for m in feedback] == ["rubric_grader"]


def test_pass_limit_ends_the_run_and_clears_the_rubric(tmp_path):
    agent, _grader, other, _rubric = _agent(tmp_path, [FAIL], ["a", "b", "c", "d"])
    results, values = _run(
        agent, {"messages": [HumanMessage("do it")], "rubric": "- c1"}
    )
    assert results == ["needs_revision", "needs_revision", "max_iterations_reached"]
    assert values["rubric"] is None
    assert other.calls == 1


def test_grader_error_ends_the_run_and_clears_the_rubric(tmp_path):
    agent, _grader, other, _rubric = _agent(tmp_path, [RuntimeError("boom")], ["a"])
    results, values = _run(
        agent, {"messages": [HumanMessage("do it")], "rubric": "- c1"}
    )
    assert results == ["grader_error"]
    assert values["rubric"] is None
    assert values["_rubric_status"] == "grader_error"
    assert other.calls == 1


def _calls(*calls):
    return AIMessage(
        "",
        tool_calls=[
            {"name": name, "args": args, "id": f"{name}-1", "type": "tool_call"}
            for name, args in calls
        ],
    )


READ_REPORT = ("read_file", {"file_path": "/report.md"})
NO_REPORT = {**FAIL, "explanation": "see https://example.org/a\nreport.md is missing"}


@pytest.mark.parametrize(
    ("rubric", "blind"),
    [
        ("- __report.md__ exists", [PASS]),
        ("- the report exists", [NO_REPORT]),
        # As in Chinese text, which puts no space around a link or a file name.
        ("- https://example.org/a\uff0creport.md\u5b58\u5728", [PASS]),
        ("- report.md exists", [_calls(READ_REPORT, ("GraderResponse", PASS))]),
        ("- analysis.R(final) exists", [PASS]),
        ("- report.md exists", [_calls(("ls", {"path": ["/"]})), PASS]),
    ],
    ids=["checklist", "verdict", "no-spaces", "with-verdict", "parentheses", "paths"],
)
def test_a_verdict_about_an_unopened_file_is_graded_again(
    tmp_path, caplog, rubric, blind
):
    (tmp_path / "report.md").write_text("done")
    script = [*blind, _calls(READ_REPORT), PASS]
    agent, grader, *_ = _agent(tmp_path, script, ["done"])
    results, values = _run(
        agent, {"messages": [HumanMessage("do it")], "rubric": rubric}
    )
    assert results == ["satisfied"]
    assert grader.calls == len(script)
    assert "neither `ls` nor `read_file`" in grader.last_payload
    assert [m.content for m in values["messages"]] == ["do it", "done"]
    # The CLI prints warnings, and the first verdict is not the user's business.
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


@pytest.mark.parametrize(
    "second", [PASS, FAIL, RuntimeError("boom")], ids=["passes", "fails", "raises"]
)
def test_a_pass_whose_regrading_opens_no_file_ends_ungraded(tmp_path, second):
    agent, grader, *_ = _agent(tmp_path, [NO_REPORT, second], ["done"])
    results, values = _run(
        agent, {"messages": [HumanMessage("do it")], "rubric": "- the report exists"}
    )
    assert results == ["grader_error"]
    assert grader.calls == 2
    explanation = values["_rubric_evaluations"][-1]["explanation"]
    assert "about files without opening any" in explanation
    assert "auxiliary_model" in explanation
    # The agent is not told to change anything.
    assert [m.content for m in values["messages"]] == ["do it", "done"]


def test_a_file_an_earlier_pass_named_must_be_opened_too(tmp_path):
    named = {**FAIL, "criteria": [{**FAIL["criteria"][0], "gap": "report.md is empty"}]}
    agent, grader, *_ = _agent(
        tmp_path, [_calls(READ_REPORT), named, PASS], ["draft", "revised"]
    )
    results, _values = _run(
        agent, {"messages": [HumanMessage("do it")], "rubric": "- the report exists"}
    )
    assert results == ["needs_revision", "grader_error"]
    assert grader.calls == 4


def test_an_older_grading_of_the_thread_does_not_count(tmp_path):
    named = {**PASS, "explanation": "report.md exists"}
    script = [_calls(READ_REPORT), named, PASS]
    agent, grader, *_ = _agent(tmp_path, script, "ab", require_run_marker=True)
    for rubric in ("- the report exists", "- the reply is one sentence"):
        payload = {"messages": [HumanMessage("do it")], "rubric": rubric}
        results, _values = _run(agent, payload, marked=True)
        assert results == ["satisfied"]
    assert grader.calls == 3


def test_a_checklist_that_cannot_be_graded_needs_no_opened_file(tmp_path, caplog):
    failed = {"result": "failed", "explanation": "contradictory", "criteria": []}
    agent, grader, *_ = _agent(tmp_path, [failed], ["done"])
    rubric = "- report.md exists\n- report.md does not exist"
    results, _values = _run(
        agent, {"messages": [HumanMessage("do it")], "rubric": rubric}
    )
    assert results == ["failed"]
    assert grader.calls == 2
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


@pytest.mark.parametrize(
    ("rubric", "script"),
    [
        ("- report.md exists", [_calls(("ls", {"path": ""})), PASS]),
        ("1.R\u00b2, Node.js, np.log2, F.log_softmax, x.json(), \u4f5cJ.R. Li", [PASS]),
        ("- it links https://example.org/1.pdf and www.example.org/2.pdf", [PASS]),
    ],
    ids=["listed-the-folder", "names", "links"],
)
def test_a_verdict_is_taken_when_the_grader_looked_or_no_file_is_named(
    tmp_path, rubric, script
):
    agent, grader, *_ = _agent(tmp_path, script, ["done"])
    results, _values = _run(
        agent, {"messages": [HumanMessage("do it")], "rubric": rubric}
    )
    assert results == ["satisfied"]
    assert grader.calls == len(script)


def test_a_raising_file_tool_costs_one_file_not_the_whole_grading(tmp_path):
    """A symlink out of the workspace makes ``read_file`` raise upstream.

    The grader must get that error as the tool's result and still return a
    verdict, as the main agent and sub-agents already do — not ``grader_error``.
    """
    backend = RaisingFileBackend(root_dir=tmp_path, virtual_mode=True)
    grader = ScriptedGrader(
        verdicts=[_calls(("read_file", {"file_path": "/link.md"})), PASS]
    )
    agent = create_agent(
        model=MainModel(messages=iter([AIMessage("a")])),
        tools=[],
        middleware=[
            create_rubric_middleware(model=grader, backend=backend, max_iterations=3)
        ],
        checkpointer=InMemorySaver(),
    )

    results, values = _run(
        agent, {"messages": [HumanMessage("do it")], "rubric": "- c1"}
    )

    assert results == ["satisfied"]
    assert values["_rubric_status"] == "satisfied"
    # The grader saw the failure as that file's tool result and graded on.
    tool_result = next(m for m in grader.seen[1] if isinstance(m, ToolMessage))
    assert tool_result.status == "error"
    assert "[TOOL ERROR] Tool 'read_file' failed" in tool_result.content
    assert "outside root directory" in tool_result.content


class _StuckGrader(BaseChatModel):
    """Calls the raising file tool on every pass, never returning a verdict."""

    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "stuck-grader"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "read_file",
                    "args": {"file_path": "/link.md"},
                    "id": f"read-{self.calls}",
                    "type": "tool_call",
                }
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_a_grader_that_keeps_hitting_the_raising_tool_stops_at_the_budget(tmp_path):
    """The handler must not turn a broken file into an endless grading loop."""
    from EvoScientist.middleware.rubric import GRADER_MAX_CALLS

    grader = _StuckGrader()
    agent = create_agent(
        model=MainModel(messages=iter([AIMessage("a")])),
        tools=[],
        middleware=[
            create_rubric_middleware(
                model=grader,
                backend=RaisingFileBackend(root_dir=tmp_path, virtual_mode=True),
                max_iterations=3,
            )
        ],
        checkpointer=InMemorySaver(),
    )

    results, values = _run(
        agent, {"messages": [HumanMessage("do it")], "rubric": "- c1"}
    )

    assert results == ["grader_error"]
    assert values["_rubric_status"] == "grader_error"
    assert grader.calls == GRADER_MAX_CALLS
    assert (
        f"exceeded {GRADER_MAX_CALLS} model calls"
        in (values["_rubric_evaluations"][-1]["explanation"])
    )


def test_a_run_without_rubric_is_untouched(tmp_path):
    agent, grader, _other, rubric = _agent(tmp_path, [PASS], ["a"])
    results, _values = _run(
        agent, {"messages": [HumanMessage("do it")], "rubric": None}
    )
    assert results == []
    assert grader.calls == 0
    assert rubric._grader is None


def test_finished_rubric_does_not_grade_the_next_turn(tmp_path):
    agent, grader, _other, _rubric = _agent(tmp_path, [PASS], ["a", "b"])
    _run(agent, {"messages": [HumanMessage("do it")], "rubric": "- c1"})
    results, _values = _run(agent, {"messages": [HumanMessage("thanks")]})
    assert results == []
    assert grader.calls == 1


def _openrouter(model_id: str):
    from langchain_openrouter import ChatOpenRouter

    return ChatOpenRouter(model=model_id, api_key="test-key")


def _anthropic_reply():
    from langchain_core.messages import AIMessage

    return AIMessage(
        content=[
            {"type": "thinking", "thinking": "plan", "signature": "sig"},
            {"type": "text", "text": "The file says hello."},
            {"type": "tool_use", "id": "toolu_1", "name": "ls", "input": {}},
        ],
        tool_calls=[{"name": "ls", "args": {}, "id": "toolu_1", "type": "tool_call"}],
        response_metadata={"model_provider": "anthropic"},
    )


def _openrouter_reply():
    from langchain_core.messages import AIMessage

    return AIMessage(
        content="The file says hello.",
        additional_kwargs={"reasoning_content": "plan"},
        tool_calls=[{"name": "ls", "args": {}, "id": "call_1", "type": "tool_call"}],
        response_metadata={"model_provider": "openrouter"},
    )


@pytest.mark.parametrize("reply", [_anthropic_reply, _openrouter_reply])
def test_grader_transcript_leaves_out_reasoning(tmp_path, reply):
    from deepagents.middleware.rubric import _build_grader_transcript
    from langchain_core.messages import HumanMessage

    rubric = create_rubric_middleware(
        model=_openrouter("anthropic/claude-haiku-5.5"),
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        max_iterations=3,
    )
    message = reply()
    stored = message.model_copy(deep=True)
    # Upstream renders this reply's reasoning as a bare marker line.
    assert "(reasoning)" in _build_grader_transcript([message])
    state = {"messages": [HumanMessage("do it"), message], "rubric": "- x"}

    transcript = rubric._grader_input(state, 0)["messages"][0].content

    assert "(reasoning)" not in transcript
    assert "The file says hello." in transcript
    assert "<tool_call name='ls'" in transcript
    assert message == stored  # the thread's message is untouched


def test_a_reply_without_reasoning_reaches_the_grader_as_it_is():
    from langchain_core.messages import AIMessage

    from EvoScientist.middleware.rubric import _without_reasoning

    reply = AIMessage(content="The file says hello.")

    assert _without_reasoning([reply])[0] is reply


def test_main_agent_grades_a_marked_run(tmp_path):
    agent, grader, _other, _rubric = _agent(
        tmp_path, [PASS], ["a"], require_run_marker=True
    )
    results, values = _run(
        agent, {"messages": [HumanMessage("do it")], "rubric": "- c1"}, marked=True
    )
    assert results == ["satisfied"]
    assert grader.calls == 1
    assert values["rubric"] is None


def test_main_agent_ignores_a_rubric_on_a_run_without_the_marker(tmp_path):
    """A client that only sends the text gets no grading, and no rubric is kept."""
    agent, grader, _other, _rubric = _agent(
        tmp_path, [PASS], ["a"], require_run_marker=True
    )
    results, values = _run(
        agent, {"messages": [HumanMessage("do it")], "rubric": "- c1"}
    )
    assert results == []
    assert grader.calls == 0
    assert values["rubric"] is None


async def test_rubric_key_is_ignored_by_a_graph_without_the_grader():
    from EvoScientist.stream.events import build_agent_stream_input

    plain = create_agent(
        model=MainModel(messages=iter([AIMessage("one")])),
        tools=[],
        checkpointer=InMemorySaver(),
    )
    cfg = {"configurable": {"thread_id": "plain"}}
    plain.invoke(await build_agent_stream_input("hi", rubric="- a"), cfg)
    assert sorted(plain.get_state(cfg).values) == ["messages"]


def _replies_then_crash(crash_at: int):
    count = 0
    while True:
        count += 1
        if count == crash_at:
            raise RuntimeError("provider died")
        yield AIMessage(f"reply {count}")


def test_rerun_after_a_cut_short_run_gets_all_its_passes(tmp_path):
    """The same rubric text on the same thread starts a new attempt, not the dead one."""
    grader = ScriptedGrader(verdicts=[FAIL])
    rubric = create_rubric_middleware(
        model=grader,
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        max_iterations=3,
    )
    saver = InMemorySaver()
    cfg = {"configurable": {"thread_id": "cut"}}

    first = create_agent(
        model=MainModel(messages=_replies_then_crash(3)),
        tools=[],
        middleware=[rubric],
        checkpointer=saver,
    )
    with pytest.raises(RuntimeError, match="provider died"):
        first.invoke({"messages": [HumanMessage("do it")], "rubric": "- c1"}, cfg)
    assert first.get_state(cfg).values["_rubric_iterations"] == 2

    second = create_agent(
        model=MainModel(messages=_replies_then_crash(99)),
        tools=[],
        middleware=[rubric],
        checkpointer=saver,
    )
    results, _values = _run(
        second, {"messages": [HumanMessage("again")], "rubric": "- c1"}, thread_id="cut"
    )
    assert results == ["needs_revision", "needs_revision", "max_iterations_reached"]


def test_grader_failure_keeps_its_traceback_in_the_log(tmp_path, caplog):
    """The server's log is the only diagnostic of a scheduled run's grader."""
    from EvoScientist.cli.commands import _handled_failure_on_one_line

    agent, _grader, _other, _rubric = _agent(tmp_path, [RuntimeError("boom")], ["a"])
    with caplog.at_level(logging.ERROR, logger="deepagents.middleware.rubric"):
        _run(agent, {"messages": [HumanMessage("do it")], "rubric": "- c1"})
    failures = [r for r in caplog.records if "grader failed" in r.getMessage()]
    assert len(failures) == 1
    assert failures[0].exc_info is not None
    assert not logging.getLogger("deepagents.middleware.rubric").filters
    # Upstream's wording is what the console's one-line form goes by.
    short = _handled_failure_on_one_line(failures[0])
    assert short.exc_info is None
    assert short.getMessage().endswith("RuntimeError: boom")


def test_failed_second_attempt_keeps_its_traceback_too(tmp_path, caplog):
    """An incomplete verdict is retried once; that retry failing is expected as well."""
    from EvoScientist.cli.commands import _handled_failure_on_one_line

    incomplete = {"result": "satisfied", "explanation": "x", "criteria": []}
    agent, _grader, _other, _rubric = _agent(
        tmp_path, [incomplete, RuntimeError("boom")], ["a", "b", "c", "d"]
    )
    with caplog.at_level(logging.ERROR, logger="deepagents.middleware.rubric"):
        _run(agent, {"messages": [HumanMessage("do it")], "rubric": "- c1"})
    retries = [r for r in caplog.records if "coverage retry raised" in r.getMessage()]
    assert retries
    assert all(r.exc_info is not None for r in retries)
    assert (
        _handled_failure_on_one_line(retries[0])
        .getMessage()
        .endswith("RuntimeError: boom")
    )


def _parked_before_grading(tmp_path):
    """A marked run on the main-agent grader, stopped just before it grades."""
    grader = ScriptedGrader(verdicts=[PASS])
    rubric = create_rubric_middleware(
        model=grader,
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        max_iterations=3,
        require_run_marker=True,
    )
    agent = create_agent(
        model=MainModel(messages=iter([AIMessage("a")])),
        tools=[],
        middleware=[rubric],
        checkpointer=InMemorySaver(),
        interrupt_before=["EvoRubricMiddleware.after_agent"],
    )
    marked = {"configurable": {"thread_id": "parked", "rubric_run": {"mode": "input"}}}
    agent.invoke({"messages": [HumanMessage("do it")], "rubric": "- c1"}, marked)
    assert agent.get_state(marked).next == ("EvoRubricMiddleware.after_agent",)
    return agent, grader, marked


def test_continuing_a_parked_run_without_the_marker_is_not_graded(tmp_path):
    """Another client resuming the run did not ask for grading."""
    agent, grader, _marked = _parked_before_grading(tmp_path)
    unmarked = {"configurable": {"thread_id": "parked"}}

    agent.invoke(None, unmarked)

    assert grader.calls == 0
    assert agent.get_state(unmarked).values["rubric"] is None


def test_continuing_a_parked_run_with_the_marker_is_graded(tmp_path):
    agent, grader, marked = _parked_before_grading(tmp_path)

    agent.invoke(None, marked)

    assert grader.calls == 1
    assert agent.get_state(marked).values["_rubric_status"] == "satisfied"
