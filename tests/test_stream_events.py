"""Tests for EvoScientist/stream/events.py helpers."""

import asyncio
from types import SimpleNamespace

import pytest
from deepagents import create_deep_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, Interrupt

from EvoScientist.backends import CustomSandboxBackend
from EvoScientist.middleware.ask_user import AskUserMiddleware
from EvoScientist.stream.events import stream_agent_events
from EvoScientist.stream.summarization import (
    _extract_summary_message_text,
    _find_summarization_event_payload,
)
from EvoScientist.stream.tool_results import _extract_tool_content
from tests.fakes.stream import (
    ErroringStreamAgent,
    FakeStreamAgent,
    FakeSubagent,
    HangingStreamAgent,
    collect_events,
    custom_subagent_event,
    message_chunk,
    message_delta,
    message_finish,
    message_tool_call,
    model_call_end,
    model_call_start,
    retry_event,
    stream_part,
    tool_finished,
    tool_started,
    whole_message,
)


async def test_process_marks_are_added_to_message_input_not_to_a_resume():
    from EvoScientist.stream.events import build_agent_stream_input

    marks = {"p1": {"status": "success"}}
    run_input = await build_agent_stream_input("done", bg_processes=marks)
    assert run_input["bg_processes"] == marks
    agent = FakeStreamAgent([])
    async for _event in stream_agent_events(agent, "done", "t1", bg_processes=marks):
        pass
    assert agent.astream.call_args.args[0]["bg_processes"] == marks
    assert "bg_processes" not in await build_agent_stream_input("hello")
    resume = Command(resume={"ok": True})
    assert await build_agent_stream_input(resume, bg_processes=marks) is resume


class _ToolCallingFakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


class TestExtractToolContent:
    """Verify _extract_tool_content handles image and text ToolMessages."""

    def test_image_via_additional_kwargs(self):
        """Image ToolMessages with read_file_media_type return summary."""
        msg = ToolMessage(
            content=[{"type": "image", "base64": "abc123..."}],
            name="read_file",
            tool_call_id="tc-image",
            additional_kwargs={
                "read_file_media_type": "image/png",
                "read_file_path": "/chart.png",
            },
        )
        content, is_image = _extract_tool_content(msg)
        assert is_image is True
        assert "chart.png" in content
        assert "image/png" in content
        # Must NOT contain base64 data
        assert "abc123" not in content

    def test_image_via_list_content_blocks(self):
        """Image content blocks without metadata are still detected."""
        msg = ToolMessage(
            content=[
                {"type": "text", "text": "Image: chart.png"},
                {"type": "image", "base64": "iVBORw0KGgo..."},
            ],
            name="read_file",
            tool_call_id="tc-image",
        )
        content, is_image = _extract_tool_content(msg)
        assert is_image is True
        assert "iVBORw0KGgo" not in content

    def test_empty_content(self):
        """Empty content returns empty string."""
        msg = ToolMessage(
            content="",
            name="read_file",
            tool_call_id="tc-empty",
        )
        content, is_image = _extract_tool_content(msg)
        assert is_image is False
        assert content == ""

    def test_list_text_blocks(self):
        """List of text blocks are joined."""
        msg = ToolMessage(
            content=[
                {"type": "text", "text": "Line 1"},
                {"type": "text", "text": "Line 2"},
            ],
            name="read_file",
            tool_call_id="tc-list",
        )
        content, is_image = _extract_tool_content(msg)
        assert is_image is False
        assert "Line 1" in content
        assert "Line 2" in content


# =============================================================================
# Streaming a run
# =============================================================================


class TestStreamAgentEvents:
    """The parts of a run become UI events."""

    async def test_message_delta_emits_text(self):
        agent = FakeStreamAgent([message_delta("hello world")])
        events = await collect_events(agent)
        text_events = [e for e in events if e.get("type") == "text"]
        assert len(text_events) == 1
        assert text_events[0]["content"] == "hello world"

    async def test_configurable_extra_merged_into_config(self):
        """``configurable_extra`` from RunRequest lands next to thread_id."""
        agent = FakeStreamAgent([message_delta("hi")])
        await collect_events(
            agent,
            thread_id="t1",
            configurable_extra={"active_teams": ["idea-brainstorm"]},
        )
        _, kwargs = agent.astream.call_args
        configurable = kwargs["config"]["configurable"]
        assert configurable["thread_id"] == "t1"
        assert configurable["active_teams"] == ["idea-brainstorm"]

    async def test_configurable_extra_none_leaves_thread_id_only(self):
        """When no extras are passed, configurable carries the always-written
        suppression key, the retry tier this run carries, and ``thread_id``."""
        agent = FakeStreamAgent([message_delta("hi")])
        await collect_events(agent, thread_id="t1")
        _, kwargs = agent.astream.call_args
        configurable = dict(kwargs["config"]["configurable"])
        retry = configurable.pop("model_retry")
        assert set(retry) == {"unattended", "wait_budget_seconds"}
        assert configurable == {
            "hitl_suppressed": False,
            "thread_id": "t1",
        }

    async def test_text_delta_strips_legacy_thinking_tags(self):
        """Legacy <thinking> tags are removed from the text."""
        agent = FakeStreamAgent(
            [message_delta("<thinking>some reasoning</thinking>The answer is 42.")]
        )
        events = await collect_events(agent)
        text_events = [e for e in events if e.get("type") == "text"]
        assert len(text_events) == 1
        assert text_events[0]["content"] == "The answer is 42."

    async def test_text_delta_with_only_legacy_thinking_tags_is_skipped(self):
        agent = FakeStreamAgent([message_delta("<thinking>just reasoning</thinking>")])
        events = await collect_events(agent)
        assert [e for e in events if e.get("type") == "text"] == []

    async def test_updates_event_without_summary_is_skipped(self):
        """Non-summary updates are skipped without error."""
        agent = FakeStreamAgent(
            [
                stream_part("updates", {"some": "state"}),
                message_delta("should appear"),
            ]
        )
        events = await collect_events(agent)
        text_events = [e for e in events if e.get("type") == "text"]
        assert len(text_events) == 1
        assert text_events[0]["content"] == "should appear"

    async def test_command_message_clears_completed_memory_activity_counts(
        self, monkeypatch
    ):
        calls = []
        monkeypatch.setattr(
            "EvoScientist.stream.events.clear_completed_memory_activity_counts",
            lambda: calls.append(True),
        )
        agent = FakeStreamAgent([])
        resume_command = Command(resume={"decisions": [{"type": "approve"}]})

        await collect_events(agent, message=resume_command)

        assert calls == [True]
        assert agent.astream.call_args.args[0] is resume_command

    async def test_summarization_filtered(self):
        """Messages with lc_source=summarization emit summarization events."""
        agent = FakeStreamAgent(
            [
                message_delta("synthetic summary", {"lc_source": "summarization"}),
                message_delta("real content"),
            ]
        )
        events = await collect_events(agent)
        summary_start_events = [
            e for e in events if e.get("type") == "summarization_start"
        ]
        assert len(summary_start_events) == 1
        summary_events = [e for e in events if e.get("type") == "summarization"]
        assert len(summary_events) == 1
        assert summary_events[0]["content"] == "synthetic summary"
        text_events = [e for e in events if e.get("type") == "text"]
        assert len(text_events) == 1
        assert text_events[0]["content"] == "real content"

    async def test_updates_mode_summarization_event_emitted(self):
        """_summarization_event updates should emit a summarization event."""
        summary_message = HumanMessage(
            content="Here is a summary of the conversation to date:\n\nKey facts",
        )
        agent = FakeStreamAgent(
            [
                stream_part(
                    "updates",
                    {
                        "agent": {
                            "_summarization_event": {
                                "summary_message": summary_message,
                                "cutoff_index": 12,
                                "file_path": None,
                            }
                        }
                    },
                ),
                message_delta("real content"),
            ]
        )
        events = await collect_events(agent)
        summary_start_events = [
            e for e in events if e.get("type") == "summarization_start"
        ]
        assert len(summary_start_events) == 1
        summary_events = [e for e in events if e.get("type") == "summarization"]
        assert len(summary_events) == 1
        assert summary_events[0]["content"] == "Key facts"

    async def test_updates_mode_does_not_duplicate_streamed_summarization(self):
        """If streamed summarization already emitted, updates fallback should not duplicate it."""
        summary_message = HumanMessage(
            content="Here is a summary of the conversation to date:\n\nKey facts"
        )
        agent = FakeStreamAgent(
            [
                message_delta("synthetic summary", {"lc_source": "summarization"}),
                stream_part(
                    "updates",
                    {
                        "_summarization_event": {
                            "summary_message": summary_message,
                            "cutoff_index": 12,
                            "file_path": None,
                        }
                    },
                ),
                message_delta("real content"),
            ]
        )
        events = await collect_events(agent)
        summary_start_events = [
            e for e in events if e.get("type") == "summarization_start"
        ]
        assert len(summary_start_events) == 1
        summary_events = [e for e in events if e.get("type") == "summarization"]
        assert len(summary_events) == 1
        assert summary_events[0]["content"] == "synthetic summary"

    async def test_updates_mode_does_not_reemit_existing_summarization_event(self):
        """Persisted _summarization_event from a prior turn should not be replayed."""
        summary_message = HumanMessage(
            content="Here is a summary of the conversation to date:\n\nKey facts",
        )
        summary_event = {
            "_summarization_event": {
                "summary_message": summary_message,
                "cutoff_index": 12,
                "file_path": None,
            }
        }
        agent = FakeStreamAgent(
            [
                stream_part("updates", summary_event),
                message_delta("real content"),
            ],
            state_values=summary_event,
        )
        events = await collect_events(agent)
        summary_start_events = [
            e for e in events if e.get("type") == "summarization_start"
        ]
        assert summary_start_events == []
        summary_events = [e for e in events if e.get("type") == "summarization"]
        assert summary_events == []

    @pytest.mark.parametrize("extra", ["Think once.", {"text": "Think once."}, None])
    async def test_a_whole_message_shows_its_reasoning_and_its_text_once(self, extra):
        """Providers can expose the same reasoning in kwargs and content blocks."""
        message = AIMessage(
            additional_kwargs={"reasoning_content": extra},
            content=[
                {"type": "reasoning", "reasoning": "Think once."},
                {"type": "reasoning", "reasoning": None},
                {"type": "text", "text": "<thinking>Think "},
                {"type": "output_text", "text": "once.</thinking>The answer."},
            ],
        )
        agent = FakeStreamAgent([whole_message(message)])
        events = await collect_events(agent)
        shown = [(e["type"], e.get("content")) for e in events[:-1]]
        assert shown == [("thinking", "Think once."), ("text", "The answer.")]

    @pytest.mark.parametrize("api", ["responses", "chat completions", "deepseek"])
    async def test_thinking_is_shown_once_as_it_streams(self, api):
        item = {"type": "reasoning", "id": "rs_1", "index": 0}
        text = {"type": "summary_text", "index": 0, "text": "Plan."}
        # Every reasoning item of the Responses API starts without text.
        items = [{"content": [{**item, "summary": s}]} for s in ([], [text])]
        kwargs = [{"additional_kwargs": {"reasoning_content": "Plan."}}]
        writer, chunks = {
            "responses": ("openai", items),
            # OpenAI's own server sends none here, compatible ones do.
            "chat completions": ("openai", kwargs),
            # LangChain makes a block of these.
            "deepseek": ("deepseek", kwargs),
        }[api]
        metadata = {"response_metadata": {"model_provider": writer}}
        parts = [message_chunk(**chunk, **metadata) for chunk in chunks]
        stream = stream_agent_events(HangingStreamAgent(parts), "hi", "t1")
        async with asyncio.timeout(5):
            first = await anext(stream)
        await stream.aclose()

        assert (first["type"], first["content"]) == ("thinking", "Plan.")
        odd = {"reasoning_content": {"text": "Not a string."}}
        reply = message_chunk("Hi.", id="next", additional_kwargs=odd)
        whole = await collect_events(FakeStreamAgent([*parts, message_finish(), reply]))
        assert [event["type"] for event in whole] == ["thinking", "text", "done"]

    async def test_sync_middleware_event_reaches_bound_stream_sink_via_executor(self):
        """LangChain executor context carries the active stream binding."""
        from langchain.agents.middleware.types import AgentMiddleware
        from langchain_core.runnables.config import run_in_executor

        from EvoScientist.middleware.events import RunScopedEventSink
        from EvoScientist.stream.sink import SessionEventSink

        class SyncNoticeProbeMiddleware(AgentMiddleware):
            name = "sync_notice_probe"

            def wrap_model_call(self, request, handler):
                RunScopedEventSink().emit_fallback_notice("probe notice")
                return handler(request)

        shown = []
        sink = SessionEventSink(fallback_display=lambda text, style: shown.append(text))
        inner_agent = create_deep_agent(
            model=_ToolCallingFakeModel(responses=[AIMessage(content="inner answer")]),
            tools=[],
            system_prompt="Answer directly.",
            middleware=[SyncNoticeProbeMiddleware()],
        )

        class ExecutorBackedAgent:
            async def aget_state(self, _config):
                return SimpleNamespace(values={})

            async def astream(self, astream_input, config, **_kwargs):
                await run_in_executor(
                    None, lambda: inner_agent.invoke(astream_input, config=config)
                )
                yield whole_message(AIMessage(content="final answer"))

        agent = ExecutorBackedAgent()

        events = [
            event
            async for event in stream_agent_events(
                agent,
                "answer",
                "live-deepagents-sync-contextvar",
                events=sink,
            )
        ]

        assert any(
            event.get("type") == "done" and event.get("content") == "final answer"
            for event in events
        )
        # Reported from the executor thread, shown by this stream's sink.
        assert shown == ["probe notice"]

    async def test_tool_events_emit_call_and_result(self):
        """A tool's start and end become UI tool call/result events."""
        output = ToolMessage(
            name="read_file",
            content="File content",
            tool_call_id="tc1",
        )
        agent = FakeStreamAgent(
            [
                tool_started("read_file", {"path": "notes.txt"}),
                tool_finished(output),
            ]
        )
        events = await collect_events(agent)
        tool_call = next(e for e in events if e.get("type") == "tool_call")
        tool_result = next(e for e in events if e.get("type") == "tool_result")
        assert tool_call["name"] == "read_file"
        assert tool_call["args"] == {"path": "notes.txt"}
        assert tool_call["id"] == "tc1"
        assert tool_result["name"] == "read_file"
        assert tool_result["content"] == "File content"
        assert tool_result["success"] is True
        assert tool_result["id"] == "tc1"

    @pytest.mark.parametrize(
        ("message", "success"),
        [
            ({"content": "Q: Which colour?\nA: red", "artifact": None}, True),
            ({"content": "PONG", "status": "error"}, False),
        ],
    )
    async def test_a_command_result_from_the_server_shows_its_message(
        self, message, success
    ):
        """The server hands a tool's ``Command`` over in its serialized form."""
        output = {
            "graph": None,
            "update": {
                "messages": [
                    {"type": "ai", "content": "Asking the user."},
                    {
                        "type": "tool",
                        "content": "?",
                        "tool_call_id": "tc1",
                        "status": "?",
                    },
                    {
                        "type": "tool",
                        "name": None,
                        "id": None,
                        "tool_call_id": "tc1",
                        "status": "success",
                        "additional_kwargs": {},
                        "response_metadata": {},
                        **message,
                    },
                ]
            },
            "resume": None,
            "goto": [],
            # A field a later langgraph may add.
            "later_field": None,
        }
        agent = FakeStreamAgent([tool_started("ask_user", {}), tool_finished(output)])

        events = await collect_events(agent)

        tool_result = next(e for e in events if e.get("type") == "tool_result")
        assert tool_result["name"] == "ask_user"
        assert tool_result["content"] == message["content"]
        assert tool_result["success"] is success

    async def test_a_command_result_keeps_the_name_of_the_tool_that_ran(self):
        output = Command(
            update={
                "messages": [
                    ToolMessage(content="other", name="grep", tool_call_id="other"),
                    ToolMessage(content="done", name="read_file", tool_call_id="tc1"),
                ]
            }
        )
        agent = FakeStreamAgent([tool_started("wrapper", {}), tool_finished(output)])

        events = await collect_events(agent)

        tool_result = next(e for e in events if e.get("type") == "tool_result")
        assert tool_result["name"] == "wrapper"
        assert tool_result["content"] == "done"

    async def test_a_dict_result_that_is_not_a_command_is_shown_as_is(self):
        output = {"update": "nightly", "status": "ok"}
        agent = FakeStreamAgent([tool_started("lookup", {}), tool_finished(output)])

        events = await collect_events(agent)

        tool_result = next(e for e in events if e.get("type") == "tool_result")
        assert tool_result["content"] == str(output)

    async def test_a_tool_result_with_error_status_is_a_failure(self):
        """An MCP server's error result reaches the stream as a handled
        ToolMessage whose text carries no error marker."""
        output = ToolMessage(
            name="lookup_dataset",
            content="Error executing tool lookup_dataset: dataset not found: iris",
            tool_call_id="tc1",
            status="error",
        )
        agent = FakeStreamAgent(
            [
                tool_started("lookup_dataset", {"name": "iris"}),
                tool_finished(output),
            ]
        )
        events = await collect_events(agent)
        tool_result = next(e for e in events if e.get("type") == "tool_result")
        assert tool_result["success"] is False

    async def test_a_serialized_tool_message_is_read_like_the_message(self):
        """The server gateway delivers tool results in their JSON form."""
        failed = {
            "type": "tool",
            "content": [{"type": "text", "text": "dataset not found: iris"}],
            "name": "lookup_dataset",
            "tool_call_id": "tc1",
            "status": "error",
        }
        done = {
            "type": "tool",
            "content": "File content",
            "name": "read_file",
            "tool_call_id": "tc2",
            "status": "success",
        }
        agent = FakeStreamAgent(
            [
                tool_started("lookup_dataset", {"name": "iris"}),
                tool_finished(failed),
                tool_started("read_file", {"path": "notes.txt"}, tool_call_id="tc2"),
                tool_finished(done, tool_call_id="tc2"),
            ]
        )
        events = await collect_events(agent)
        results = [e for e in events if e.get("type") == "tool_result"]
        assert [(r["content"], r["success"]) for r in results] == [
            ("dataset not found: iris", False),
            ("File content", True),
        ]

    async def test_an_execute_result_is_judged_by_its_exit_code(self):
        """``execute`` reports ``status="success"`` and puts the exit code in
        ``artifact``; the text can say anything in its first lines."""
        failed = ToolMessage(
            name="execute",
            content="l1\nl2\nl3\nl4\n[Command failed with exit code 3]",
            tool_call_id="tc1",
            artifact={"exit_code": 3, "truncated": False},
        )
        passed = {
            "type": "tool",
            "content": "Error: a line the command printed\n"
            "[Command succeeded with exit code 0]",
            "name": "execute",
            "tool_call_id": "tc2",
            "status": "success",
            "artifact": {"exit_code": 0, "truncated": False},
        }
        agent = FakeStreamAgent(
            [
                tool_started("execute", {"command": "build"}),
                tool_finished(failed),
                tool_started("execute", {"command": "check"}, tool_call_id="tc2"),
                tool_finished(passed, tool_call_id="tc2"),
            ]
        )
        events = await collect_events(agent)
        results = [e for e in events if e.get("type") == "tool_result"]
        assert [r["success"] for r in results] == [False, True]

    @pytest.mark.parametrize(
        ("namespace", "result_type"),
        [((), "tool_result"), (("tools:abc",), "subagent_tool_result")],
        ids=["main agent", "sub-agent"],
    )
    async def test_a_long_result_is_sent_whole(self, namespace, result_type):
        """Events carry the whole output; renderers shorten it."""
        content = (
            "\n".join(f"collected line {i}" for i in range(400))
            + "\n[Command failed with exit code 1]"
        )
        output = ToolMessage(
            name="execute",
            content=content,
            tool_call_id="tc1",
            artifact={"exit_code": 1, "truncated": False},
        )
        agent = FakeStreamAgent(
            [
                tool_started("execute", {"command": "pytest"}, namespace=namespace),
                tool_finished(output, namespace=namespace),
            ],
            subagents=[FakeSubagent(namespace, "research-agent")] if namespace else [],
        )
        events = await collect_events(agent)
        result = next(e for e in events if e.get("type") == result_type)
        assert result["content"] == content

    async def test_a_long_tool_error_is_sent_whole(self):
        message = "boom " * 1000 + "the last words"
        agent = FakeStreamAgent(
            [
                tool_started("lookup", {}),
                stream_part(
                    "tools",
                    {
                        "event": "tool-error",
                        "message": message,
                        "tool_call_id": "tc1",
                    },
                ),
            ]
        )
        events = await collect_events(agent)
        result = next(e for e in events if e.get("type") == "tool_result")
        assert result["success"] is False
        assert result["content"] == message

    async def test_a_write_todos_result_is_judged_by_its_status(self):
        """Its result echoes the todos, which may name an error."""
        todos = (
            "[{'content': 'Fix RuntimeError: CUDA out of memory', 'status': 'pending'}]"
        )
        updated = Command(
            update={
                "messages": [
                    ToolMessage(f"Updated todo list to {todos}", tool_call_id="tc1")
                ]
            }
        )
        rejected = ToolMessage(
            "Error invoking tool 'write_todos': todos.0.status: Input should be ...",
            name="write_todos",
            tool_call_id="tc2",
            status="error",
        )
        agent = FakeStreamAgent(
            [
                tool_started("write_todos", {}),
                tool_finished(updated),
                tool_started("write_todos", {}, tool_call_id="tc2"),
                tool_finished(rejected, tool_call_id="tc2"),
            ]
        )
        events = await collect_events(agent)
        results = [e for e in events if e.get("type") == "tool_result"]
        assert [r["success"] for r in results] == [True, False]

    @pytest.mark.parametrize("status", ["success", "error"])
    async def test_a_sub_agents_answer_may_name_an_error(self, status):
        answer = ToolMessage(
            "Fixed. It was a ValueError: bad shape",
            name="task",
            tool_call_id="tc1",
            status=status,
        )
        agent = FakeStreamAgent([tool_started("task", {}), tool_finished(answer)])
        events = await collect_events(agent)
        results = [e for e in events if e.get("type") == "tool_result"]
        assert [r["success"] for r in results] == [status == "success"]

    async def test_an_interpreter_result_is_judged_by_its_closing_tag(self):
        """The interpreter's error or result follows any stdout it printed."""
        failed = ToolMessage(
            name="code_interpreter",
            content="<stdout>\nstarting\n</stdout>\n"
            '<error type="TypeError">x is not a function</error>',
            tool_call_id="tc1",
        )
        passed = ToolMessage(
            name="code_interpreter",
            content="<stdout>\nError: logged by the script\n</stdout>\n"
            '<result kind="number">1</result>',
            tool_call_id="tc2",
        )
        agent = FakeStreamAgent(
            [
                tool_started("code_interpreter", {"code": "x()"}),
                tool_finished(failed),
                tool_started("code_interpreter", {"code": "1"}, tool_call_id="tc2"),
                tool_finished(passed, tool_call_id="tc2"),
            ]
        )
        events = await collect_events(agent)
        results = [e for e in events if e.get("type") == "tool_result"]
        assert [r["success"] for r in results] == [False, True]

    async def test_live_tool_result_preserves_tool_call_id(self):
        """A real run names the call on its started and finished tool events."""

        @tool
        def probe(value: str) -> str:
            """Return a deterministic probe result."""
            return f"probe:{value}"

        model = _ToolCallingFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "probe",
                            "args": {"value": "ok"},
                            "id": "call_probe_1",
                        }
                    ],
                ),
                AIMessage(content="final answer"),
            ]
        )
        agent = create_deep_agent(
            model=model,
            tools=[probe],
            system_prompt="Use tools when requested.",
        )

        events = [
            event
            async for event in stream_agent_events(
                agent,
                "run probe",
                "live-deepagents-tool-id",
            )
        ]

        tool_call = next(e for e in events if e.get("type") == "tool_call")
        tool_result = next(e for e in events if e.get("type") == "tool_result")
        done = next(e for e in events if e.get("type") == "done")
        assert tool_call == {
            "type": "tool_call",
            "name": "probe",
            "args": {"value": "ok"},
            "id": "call_probe_1",
        }
        assert tool_result == {
            "type": "tool_result",
            "name": "probe",
            "content": "probe:ok",
            "success": True,
            "id": "call_probe_1",
        }
        assert done["content"] == "final answer"

    async def test_a_result_deepagents_evicts_is_sent_whole(self):
        """deepagents moves a result over its token limit out of the model's
        context after the tool returns; the event still carries all of it."""
        whole = "".join(f"row {i:06d}\n" for i in range(12_000))  # ~132 KB

        @tool
        def dump() -> str:
            """Return a large deterministic result."""
            return whole

        model = _ToolCallingFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "dump", "args": {}, "id": "call_dump"}],
                ),
                AIMessage(content="final answer"),
            ]
        )
        agent = create_deep_agent(
            model=model,
            tools=[dump],
            system_prompt="Use tools when requested.",
            checkpointer=InMemorySaver(),
        )

        events = [
            event
            async for event in stream_agent_events(agent, "dump", "evicted-result")
        ]

        result = next(e for e in events if e.get("type") == "tool_result")
        assert result["content"] == whole
        state = await agent.aget_state(
            {"configurable": {"thread_id": "evicted-result"}}
        )
        (stored,) = [m for m in state.values["messages"] if m.type == "tool"]
        assert stored.content != whole  # the model got the eviction notice

    async def test_a_read_audio_file_is_named_not_sent_as_base64(self, tmp_path):
        """read_file on a binary file that is not an image sends a short line."""
        (tmp_path / "note.wav").write_bytes(b"RIFF" + bytes(300_000))
        model = _ToolCallingFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_file",
                            "args": {"file_path": "/note.wav"},
                            "id": "call_wav",
                        }
                    ],
                ),
                AIMessage(content="final answer"),
            ]
        )
        agent = create_deep_agent(
            model=model,
            backend=CustomSandboxBackend(root_dir=str(tmp_path), virtual_mode=True),
            system_prompt="Use tools when requested.",
        )

        events = [
            event async for event in stream_agent_events(agent, "read", "read-audio")
        ]

        result = next(e for e in events if e["type"] == "tool_result")
        assert result["content"].startswith("[OK] File read: /note.wav (audio/")
        assert len(result["content"]) < 100

    async def test_live_execute_exit_code_reaches_the_tool_result(self, tmp_path):
        """A real ``execute`` that exits non-zero is a failed tool result."""
        model = _ToolCallingFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "execute",
                            "args": {"command": "exit 3"},
                            "id": "call_fail",
                        },
                        {
                            "name": "execute",
                            "args": {"command": "echo ok"},
                            "id": "call_ok",
                        },
                    ],
                ),
                AIMessage(content="final answer"),
            ]
        )
        agent = create_deep_agent(
            model=model,
            backend=CustomSandboxBackend(root_dir=str(tmp_path), virtual_mode=True),
            system_prompt="Use tools when requested.",
        )

        events = [
            event
            async for event in stream_agent_events(
                agent, "run commands", "live-execute-exit-code"
            )
        ]

        results = {e["id"]: e["success"] for e in events if e["type"] == "tool_result"}
        assert results == {"call_fail": False, "call_ok": True}

    async def test_live_hitl_emits_tool_call_and_single_interrupt(self):
        """Live HITL streams the model tool call once before one interrupt."""

        @tool
        def echo_tool(value: str) -> str:
            """Echo a deterministic value."""
            return f"echo:{value}"

        model = _ToolCallingFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "echo_tool",
                            "args": {"value": "ok"},
                            "id": "call_echo_1",
                        }
                    ],
                )
            ]
        )
        agent = create_deep_agent(
            model=model,
            tools=[echo_tool],
            system_prompt="Use tools when requested.",
            interrupt_on={"echo_tool": True},
            checkpointer=InMemorySaver(),
        )

        events = [
            event
            async for event in stream_agent_events(
                agent,
                "run echo",
                "live-deepagents-hitl",
            )
        ]

        tool_calls = [e for e in events if e.get("type") == "tool_call"]
        interrupts = [e for e in events if e.get("type") == "interrupt"]
        assert tool_calls == [
            {
                "type": "tool_call",
                "name": "echo_tool",
                "args": {"value": "ok"},
                "id": "call_echo_1",
            }
        ]
        assert len(interrupts) == 1
        assert events.index(tool_calls[0]) < events.index(interrupts[0])
        assert interrupts[0]["action_requests"][0]["name"] == "echo_tool"
        assert interrupts[0]["action_requests"][0]["args"] == {"value": "ok"}

    async def test_live_ask_user_suppresses_interrupt_tool_result(self):
        """ask_user pause markers are not displayed as failed tool results."""

        model = _ToolCallingFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "ask_user",
                            "args": {
                                "questions": [
                                    {
                                        "question": "What dataset?",
                                        "type": "text",
                                    }
                                ]
                            },
                            "id": "call_ask_1",
                        }
                    ],
                ),
                AIMessage(content="final after ask"),
            ]
        )
        agent = create_deep_agent(
            model=model,
            tools=[],
            system_prompt="Use ask_user when requested.",
            middleware=[AskUserMiddleware()],
            checkpointer=InMemorySaver(),
        )

        async def _collect(message):
            return [
                event
                async for event in stream_agent_events(
                    agent,
                    message,
                    "live-deepagents-ask-user",
                )
            ]

        first_events = await _collect("ask")
        first_types = [event.get("type") for event in first_events]
        assert first_types == ["tool_call", "ask_user", "done"]
        ask_event = next(e for e in first_events if e.get("type") == "ask_user")
        assert ask_event["tool_call_id"] == "call_ask_1"
        assert ask_event["questions"] == [{"question": "What dataset?", "type": "text"}]

        resumed_events = await _collect(
            Command(resume={"answers": ["CIFAR-10"], "status": "answered"})
        )
        tool_result = next(e for e in resumed_events if e.get("type") == "tool_result")
        assert tool_result == {
            "type": "tool_result",
            "name": "ask_user",
            "content": "Q: What dataset?\nA: CIFAR-10",
            "success": True,
            "id": "call_ask_1",
        }
        done = next(e for e in resumed_events if e.get("type") == "done")
        assert done["content"] == "final after ask"

    async def test_live_task_result_uses_subagent_tool_message_content(
        self,
    ):
        """Live task results should display the subagent ToolMessage content."""

        root_model = _ToolCallingFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "task",
                            "args": {
                                "subagent_type": "researcher",
                                "description": "find answer",
                            },
                            "id": "call_task_1",
                        }
                    ],
                ),
                AIMessage(content="root final"),
            ]
        )
        subagent_model = _ToolCallingFakeModel(
            responses=[AIMessage(content="subagent final")]
        )
        agent = create_deep_agent(
            model=root_model,
            tools=[],
            system_prompt="Delegate when requested.",
            subagents=[
                {
                    "name": "researcher",
                    "description": "Finds answers",
                    "system_prompt": "Answer directly.",
                    "model": subagent_model,
                    "tools": [],
                }
            ],
        )

        events = [
            event
            async for event in stream_agent_events(
                agent,
                "delegate",
                "live-deepagents-subagent",
            )
        ]

        # One of each, though the sub-agent's run has several tasks.
        subagent_start, subagent_end = (
            e for e in events if e.get("type") in ("subagent_start", "subagent_end")
        )
        task_result = next(
            e
            for e in events
            if e.get("type") == "tool_result" and e.get("name") == "task"
        )
        assert subagent_start["name"] == "researcher"
        assert subagent_start["description"] == "find answer"
        assert subagent_start["instance_id"]
        assert subagent_start["tool_call_id"] == "call_task_1"
        assert subagent_end["instance_id"] == subagent_start["instance_id"]
        assert subagent_end["tool_call_id"] == "call_task_1"
        assert task_result["id"] == "call_task_1"
        assert task_result["content"] == "subagent final"
        assert "Command(" not in task_result["content"]

    async def test_message_tool_call_block_emits_pre_execution_tool_call(self):
        """Model-declared tool calls remain visible before execution starts."""
        agent = FakeStreamAgent(
            [
                message_tool_call(
                    "execute",
                    {"command": "ls"},
                    tool_call_id="tc-msg",
                ),
                stream_part(
                    "updates",
                    {
                        "__interrupt__": [
                            Interrupt(
                                value={
                                    "action_requests": [
                                        {
                                            "name": "execute",
                                            "args": {"command": "ls"},
                                            "id": "tc-msg",
                                        }
                                    ],
                                    "review_configs": [],
                                },
                                id="main",
                            )
                        ]
                    },
                ),
            ]
        )
        events = await collect_events(agent)
        event_types = [e["type"] for e in events]
        assert event_types.index("tool_call") < event_types.index("interrupt")
        tool_call = next(e for e in events if e.get("type") == "tool_call")
        assert tool_call["id"] == "tc-msg"
        assert tool_call["args"] == {"command": "ls"}

    @pytest.mark.parametrize(
        ("name", "call_id"), [("ls", None), ("", "tc1")], ids=["no id", "no name"]
    )
    async def test_an_incomplete_call_is_shown_once_its_tool_starts(
        self, name, call_id
    ):
        """LangGraph gives a call without an id one of its own."""
        agent = FakeStreamAgent(
            [
                message_tool_call(name, tool_call_id=call_id),
                tool_started("ls", tool_call_id="run-1"),
            ]
        )
        events = await collect_events(agent)

        assert [e["id"] for e in events if e["type"] == "tool_call"] == ["run-1"]

    @pytest.mark.parametrize(
        ("replies", "announced"),
        [
            ([["", '{"path": "a', '\n"}']], [{"path": "a\n"}]),
            ([[""]], [{}]),
            ([['{"path": "a']], []),
            ([['{"path": "b"}'], ['{"path": "a"}']], [{"path": "a"}]),
        ],
        ids=["raw line break", "no arguments", "cut off", "reply sent again"],
    )
    async def test_a_streamed_call_is_announced_once_it_is_whole(
        self, replies, announced
    ):
        """Its arguments come in pieces. A reply that breaks off has no last chunk."""
        parts = [
            message_chunk(
                id=f"reply-{number}",
                tool_call_chunks=[
                    {"name": name, "args": args, "id": call_id, "index": 0}
                ],
            )
            for number, pieces in enumerate(replies)
            for args, name, call_id in zip(
                pieces, ("ls", None, None), ("tc1", None, None), strict=False
            )
        ]
        parts.append(
            message_chunk(id=f"reply-{len(replies) - 1}", chunk_position="last")
        )
        events = await collect_events(FakeStreamAgent(parts))
        calls = [e for e in events if e["type"] == "tool_call"]
        assert [e["args"] for e in calls] == announced
        assert {(e["name"], e["id"]) for e in calls} <= {("ls", "tc1")}

    @pytest.mark.parametrize(
        ("ran", "args", "status"),
        [
            ("find", {"q": "x"}, "success"),
            # A name the search does not know: ``call_tool`` runs and refuses it.
            ("call_tool", {"name": "find", "arguments": {"q": "x"}}, "error"),
        ],
    )
    @pytest.mark.parametrize("reply", ["streamed", "whole"])
    async def test_a_call_through_tool_search_shows_what_runs(
        self, ran, args, status, reply
    ):
        """The model writes ``call_tool``; the agent then runs the tool it names."""
        written = {"name": "find", "arguments": {"q": "x"}}
        call = {"name": "call_tool", "args": written, "id": "tc1", "type": "tool_call"}
        output = ToolMessage("said", tool_call_id="tc1", name=ran, status=status)
        agent = FakeStreamAgent(
            [
                {
                    "streamed": message_tool_call("call_tool", written),
                    "whole": whole_message(AIMessage("", tool_calls=[call])),
                }[reply],
                tool_started(ran, args),
                tool_finished(output),
            ]
        )
        events = await collect_events(agent)
        call, result = [e for e in events if e["type"].startswith("tool_")]
        assert (call["name"], call["args"]) == (ran, args)
        shown = (result["name"], result["content"], result["success"])
        assert shown == (ran, "said", status == "success")

    async def test_a_subagents_events_name_it(self):
        """What happens in a sub-agent's run, between its start and its end, names it."""
        namespace = ("tools:abc",)
        usage = {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
        output = ToolMessage(
            content="Found result",
            name="search",
            tool_call_id="sa-tc",
        )
        agent = FakeStreamAgent(
            [
                message_delta("Sub-agent finding.", namespace=namespace),
                message_finish(usage, namespace=namespace),
                tool_started(
                    "search",
                    {"query": "papers"},
                    tool_call_id="sa-tc",
                    namespace=namespace,
                ),
                tool_finished(output, tool_call_id="sa-tc", namespace=namespace),
            ],
            subagents=[FakeSubagent(namespace, "research-agent", "call_abc")],
        )
        events = await collect_events(agent)

        text = next(e for e in events if e.get("type") == "subagent_text")
        tool_call = next(e for e in events if e.get("type") == "subagent_tool_call")
        tool_result = next(e for e in events if e.get("type") == "subagent_tool_result")

        assert text["subagent"] == "research-agent"
        assert text["content"] == "Sub-agent finding."
        assert text["instance_id"] == "tools:abc"
        start = next(e for e in events if e.get("type") == "subagent_start")
        assert start["tool_call_id"] == "call_abc"
        assert tool_call["instance_id"] == "tools:abc"
        assert tool_call["subagent"] == "research-agent"
        assert tool_call["name"] == "search"
        assert tool_call["args"] == {"query": "papers"}
        assert tool_result["instance_id"] == "tools:abc"
        assert tool_result["subagent"] == "research-agent"
        assert tool_result["content"] == "Found result"
        event_types = [e["type"] for e in events]
        assert "usage_stats" not in event_types  # the main agent's only
        assert event_types.index("subagent_start") < event_types.index("subagent_text")
        assert event_types.index("subagent_tool_result") < event_types.index(
            "subagent_end"
        )
        assert event_types.index("subagent_end") < event_types.index("done")

    async def test_a_run_without_an_agent_name_stays_hidden(self):
        """Only a named agent is a sub-agent."""
        namespace = ("tools:abc",)
        agent = FakeStreamAgent(
            [message_delta("inner", namespace=namespace)],
            subagents=[FakeSubagent(namespace, name="")],
        )
        assert [e["type"] for e in await collect_events(agent)] == ["done"]

    async def test_subagent_tool_dedupe_uses_resolved_path(self):
        """Tool call/result events can arrive on namespace suffixes for one subagent."""
        subagent_path = ("tools:abc",)
        call_namespace = (*subagent_path, "agent")
        tool_namespace = (*subagent_path, "tools")
        output = ToolMessage(
            content="Found result",
            name="search",
            tool_call_id="sa-tc",
        )
        agent = FakeStreamAgent(
            [
                message_tool_call(
                    "search",
                    {"query": "papers"},
                    tool_call_id="sa-tc",
                    namespace=call_namespace,
                ),
                tool_started(
                    "search",
                    {"query": "papers"},
                    tool_call_id="sa-tc",
                    namespace=tool_namespace,
                ),
                tool_finished(output, tool_call_id="sa-tc", namespace=tool_namespace),
            ],
            subagents=[FakeSubagent(subagent_path, "research-agent")],
        )
        events = await collect_events(agent)

        calls = [e for e in events if e.get("type") == "subagent_tool_call"]
        results = [e for e in events if e.get("type") == "subagent_tool_result"]

        assert len(calls) == 1
        assert calls[0]["instance_id"] == "tools:abc"
        assert calls[0]["id"] == "sa-tc"
        assert len(results) == 1
        assert results[0]["instance_id"] == "tools:abc"
        assert results[0]["id"] == "sa-tc"

    @pytest.mark.parametrize(
        "written",
        [
            lambda update: update,
            lambda update: [{"jump_to": "end"}, update],
            lambda update: None,
        ],
        ids=["one write", "several writes", "no write"],
    )
    @pytest.mark.parametrize("ran", [True, False], ids=["ran", "never ran"])
    async def test_a_result_no_event_brings_comes_from_the_steps_update(
        self, ran, written
    ):
        """As when LangChain can't turn a tool's output into text, or when a
        middleware answers the call."""
        stored = ToolMessage("Error", name="count", tool_call_id="c1", status="error")
        node = written({"messages": [stored]})
        call = tool_started if ran else message_tool_call
        agent = FakeStreamAgent(
            [
                call("count", tool_call_id="c1"),
                stream_part("updates", {"tools": node, "__metadata__": {}}),
            ]
        )
        events = await collect_events(agent)

        assert [
            (event["id"], event["name"], event["success"], event["content"])
            for event in events
            if event["type"] == "tool_result"
        ] == ([("c1", "count", False, "Error")] if node else [])

    async def test_a_helpers_stored_result_belongs_to_the_call_it_started(self):
        """The helpers of one sub-agent share its row and can use the same ids."""
        row = ("tools:abc",)
        parts = [tool_started("count", tool_call_id="c1", namespace=(*row, "1"))]
        for helper in ("2", "1"):
            result = ToolMessage(f"from {helper}", name="count", tool_call_id="c1")
            update = {"tools": {"messages": [result]}}
            parts.append(stream_part("updates", update, (*row, helper)))
        agent = FakeStreamAgent(parts, subagents=[FakeSubagent(row)])
        events = await collect_events(agent)

        results = [e for e in events if e["type"].endswith("tool_result")]
        assert [e["content"] for e in results] == ["from 1"]

    async def test_subagent_end_is_emitted_before_later_root_text(self):
        """Finished subagents stop showing as active while root streaming continues."""
        subagent = FakeSubagent(("tools:abc",))
        agent = FakeStreamAgent(
            [subagent.started(), subagent.ended(), message_delta("root answer")]
        )
        event_types = [e["type"] for e in await collect_events(agent)]

        assert event_types.index("subagent_end") < event_types.index("text")

    async def test_whitespace_deltas_between_text_are_kept(self):
        """Spaces and blank lines that arrive as their own deltas stay in the answer."""
        chunks = ["F", " ", "10.6667", "\n\n", "Next", " ", "para", "."]
        agent = FakeStreamAgent([*(message_delta(c) for c in chunks), message_finish()])
        events = await collect_events(agent)

        texts = [e["content"] for e in events if e.get("type") == "text"]
        assert "".join(texts) == "F 10.6667\n\nNext para."
        assert not any(t.isspace() for t in texts)
        done = next(e for e in events if e.get("type") == "done")
        assert done["content"] == "F 10.6667\n\nNext para."

    @pytest.mark.parametrize("chunks", [5, 1])  # Gemini can send all blocks at once
    async def test_whitespace_at_a_message_edge_is_dropped(self, chunks):
        """A message that opens with whitespace before its reasoning (OpenRouter)
        shows no text until the answer, and trailing whitespace is dropped."""
        blocks = [
            {"type": "text", "text": "\n\n"},
            {"type": "reasoning", "reasoning": "thinking"},
            {"type": "text", "text": "Answer"},
            {"type": "reasoning", "reasoning": "more"},
            {"type": "text", "text": "\n"},
        ]
        size = len(blocks) // chunks
        agent = FakeStreamAgent(
            [
                *(message_chunk(blocks[i : i + size]) for i in range(0, 5, size)),
                message_finish(),
                message_delta("\n"),
                message_delta("Next"),
                message_delta(" "),
                message_finish(),
                message_delta("Last"),
                message_finish(),
            ]
        )
        events = await collect_events(agent)

        assert [(e["type"], e["content"]) for e in events[:-1]] == [
            ("thinking", "thinking"),
            ("text", "Answer"),
            ("thinking", "more"),
            ("text", "\n\nNext"),
            ("text", "\n\nLast"),
        ]

    async def test_each_subagent_holds_its_own_whitespace(self):
        """A held space belongs to the stream it arrived in."""
        ns1 = ("tools:one",)
        ns2 = ("tools:two",)
        agent = FakeStreamAgent(
            [
                message_delta("One", namespace=ns1),
                message_delta("Two", namespace=ns2),
                message_delta(" ", namespace=ns1),
                message_delta("\n\n", namespace=ns2),
                message_delta("Root"),
                message_delta("more", namespace=ns2),
                message_delta("more", namespace=ns1),
            ],
            subagents=[
                FakeSubagent(ns1, "research-agent"),
                FakeSubagent(ns2, "research-agent"),
            ],
        )
        events = await collect_events(agent)

        by_instance: dict[str, list[str]] = {}
        for e in events:
            if e.get("type") == "subagent_text":
                by_instance.setdefault(e["instance_id"], []).append(e["content"])
        assert by_instance == {
            "tools:one": ["One", " more"],
            "tools:two": ["Two", "\n\nmore"],
        }
        assert [e["content"] for e in events if e.get("type") == "text"] == ["Root"]

    async def test_parallel_same_name_subagent_events_carry_instance_ids(self):
        """Events tell same-name parallel subagents apart, also when a server
        gives their replies the same id."""
        ns1 = ("tools:one",)
        ns2 = ("tools:two",)
        output1 = ToolMessage(
            content="Found one",
            name="search",
            tool_call_id="tc1",
        )
        output2 = ToolMessage(
            content="Found two",
            name="search",
            tool_call_id="tc2",
        )
        call = {"name": "search", "args": "{}", "index": 0}
        agent = FakeStreamAgent(
            [
                message_chunk(tool_call_chunks=[{**call, "id": "tc1"}], namespace=ns1),
                message_chunk(tool_call_chunks=[{**call, "id": "tc2"}], namespace=ns2),
                message_finish(namespace=ns1),
                message_finish(namespace=ns2),
                tool_started("search", tool_call_id="tc2", namespace=ns2),
                tool_finished(output2, tool_call_id="tc2", namespace=ns2),
                tool_started("search", tool_call_id="tc1", namespace=ns1),
                tool_finished(output1, tool_call_id="tc1", namespace=ns1),
            ],
            subagents=[
                FakeSubagent(ns1, "research-agent"),
                FakeSubagent(ns2, "research-agent"),
            ],
        )
        events = await collect_events(agent)

        starts = [e for e in events if e.get("type") == "subagent_start"]
        shown = [e for e in events if e["type"].startswith("subagent_tool")]
        ends = [e for e in events if e.get("type") == "subagent_end"]

        assert {e["instance_id"] for e in starts} == {"tools:one", "tools:two"}
        assert [(e["type"], e["instance_id"], e["id"]) for e in shown] == [
            ("subagent_tool_call", "tools:one", "tc1"),
            ("subagent_tool_call", "tools:two", "tc2"),
            ("subagent_tool_result", "tools:two", "tc2"),
            ("subagent_tool_result", "tools:one", "tc1"),
        ]
        assert {e["instance_id"] for e in ends} == {"tools:one", "tools:two"}

    async def test_stream_construction_error_emits_error_before_reraising(self):
        """A run that fails to start preserves the UI error event contract."""
        events = []

        async def collect():
            async for ev in stream_agent_events(
                ErroringStreamAgent(RuntimeError("boom")),
                "hi",
                "t1",
            ):
                events.append(ev)

        with pytest.raises(RuntimeError, match="boom"):
            await collect()
        assert events == [{"type": "error", "message": "boom"}]

    async def test_the_run_goes_on_until_the_client_leaves(self):
        agent = HangingStreamAgent(
            [message_delta(text) for text in ("hi", " you", "!")]
        )
        stream = stream_agent_events(agent, "hi", "t1")
        first = await anext(stream)
        async with asyncio.timeout(5):
            await agent.parts_read.wait()
        await stream.aclose()

        assert (first["type"], first["content"]) == ("text", "hi")
        assert agent.stopped


class TestUsageStatsExtraction:
    """Test token usage extraction from the end of a message."""

    async def test_usage_metadata_emitted(self):
        """A message's usage emits a usage_stats event, also when it comes in parts."""

        def usage(inp, out):
            return {
                "input_tokens": inp,
                "output_tokens": out,
                "total_tokens": inp + out,
            }

        agent = FakeStreamAgent(
            [
                message_chunk("hi", usage_metadata=usage(100, 0)),
                message_finish(usage(0, 50)),
            ]
        )
        events = await collect_events(agent)
        usage_events = [e for e in events if e.get("type") == "usage_stats"]
        assert len(usage_events) == 1
        assert usage_events[0]["input_tokens"] == 100
        assert usage_events[0]["output_tokens"] == 50

    async def test_no_usage_metadata_no_event(self):
        """A message without usage does not emit usage_stats."""
        agent = FakeStreamAgent([message_delta("hi"), message_finish()])
        events = await collect_events(agent)
        usage_events = [e for e in events if e.get("type") == "usage_stats"]
        assert len(usage_events) == 0


class TestPanelDispatchEvents:
    """Custom-stream subagent lifecycle from in-eval task() fan-out."""

    async def test_start_event_becomes_panel_dispatch_start(self):
        agent = FakeStreamAgent(
            [
                custom_subagent_event(
                    {
                        "type": "subagent",
                        "phase": "start",
                        "id": "ptc_task_abc12345",
                        "eval_id": "ci_eval_1",
                        "subagent_type": "idea-brainstorm",
                        "label": "innovator voice",
                        "description": "generate one bold candidate",
                    }
                ),
            ]
        )
        events = await collect_events(agent)
        starts = [e for e in events if e.get("type") == "panel_dispatch_start"]
        assert len(starts) == 1
        start = starts[0]
        assert start["id"] == "ptc_task_abc12345"
        assert start["eval_id"] == "ci_eval_1"
        assert start["subagent_type"] == "idea-brainstorm"
        assert start["label"] == "innovator voice"
        assert start["description"] == "generate one bold candidate"

    async def test_complete_event_becomes_panel_dispatch_complete(self):
        agent = FakeStreamAgent(
            [
                custom_subagent_event(
                    {
                        "type": "subagent",
                        "phase": "complete",
                        "id": "ptc_task_abc12345",
                        "eval_id": "ci_eval_1",
                        "duration_ms": 1234,
                    }
                ),
            ]
        )
        events = await collect_events(agent)
        completes = [e for e in events if e.get("type") == "panel_dispatch_complete"]
        assert len(completes) == 1
        assert completes[0]["id"] == "ptc_task_abc12345"
        assert completes[0]["duration_ms"] == 1234

    async def test_complete_event_with_null_duration_normalizes_to_zero(self):
        agent = FakeStreamAgent(
            [
                custom_subagent_event(
                    {
                        "type": "subagent",
                        "phase": "complete",
                        "id": "ptc_task_abc12345",
                        "eval_id": "ci_eval_1",
                        "duration_ms": None,
                    }
                ),
            ]
        )
        events = await collect_events(agent)
        completes = [e for e in events if e.get("type") == "panel_dispatch_complete"]
        assert len(completes) == 1
        assert completes[0]["duration_ms"] == 0

    async def test_error_event_becomes_panel_dispatch_error(self):
        agent = FakeStreamAgent(
            [
                custom_subagent_event(
                    {
                        "type": "subagent",
                        "phase": "error",
                        "id": "ptc_task_abc12345",
                        "eval_id": "ci_eval_1",
                        "duration_ms": 42,
                        "error": "boom",
                    }
                ),
            ]
        )
        events = await collect_events(agent)
        errors = [e for e in events if e.get("type") == "panel_dispatch_error"]
        assert len(errors) == 1
        assert errors[0]["error"] == "boom"
        assert errors[0]["duration_ms"] == 42

    async def test_unknown_custom_type_ignored(self):
        """Custom payloads whose ``type`` is not ``subagent`` don't emit events."""
        agent = FakeStreamAgent(
            [
                custom_subagent_event({"type": "something-else", "value": 1}),
            ]
        )
        events = await collect_events(agent)
        assert not any(e.get("type", "").startswith("panel_dispatch") for e in events)

    async def test_missing_id_dropped(self):
        """A malformed subagent event without ``id`` is silently dropped."""
        agent = FakeStreamAgent(
            [
                custom_subagent_event(
                    {
                        "type": "subagent",
                        "phase": "start",
                        "subagent_type": "x",
                        "label": "y",
                    }
                ),
            ]
        )
        events = await collect_events(agent)
        assert not any(e.get("type", "").startswith("panel_dispatch") for e in events)

    async def test_grouped_fanout_shares_eval_id(self):
        """Parallel dispatches from one eval share the same ``eval_id``."""
        agent = FakeStreamAgent(
            [
                custom_subagent_event(
                    {
                        "type": "subagent",
                        "phase": "start",
                        "id": "d1",
                        "eval_id": "e1",
                        "subagent_type": "innovator",
                        "label": "a",
                        "description": "d",
                    }
                ),
                custom_subagent_event(
                    {
                        "type": "subagent",
                        "phase": "start",
                        "id": "d2",
                        "eval_id": "e1",
                        "subagent_type": "pragmatist",
                        "label": "b",
                        "description": "d",
                    }
                ),
                custom_subagent_event(
                    {
                        "type": "subagent",
                        "phase": "complete",
                        "id": "d1",
                        "eval_id": "e1",
                        "duration_ms": 100,
                    }
                ),
                custom_subagent_event(
                    {
                        "type": "subagent",
                        "phase": "complete",
                        "id": "d2",
                        "eval_id": "e1",
                        "duration_ms": 200,
                    }
                ),
            ]
        )
        events = await collect_events(agent)
        panel_events = [
            e for e in events if e.get("type", "").startswith("panel_dispatch")
        ]
        assert len(panel_events) == 4
        assert {e["eval_id"] for e in panel_events} == {"e1"}


class TestSummarizationHelpers:
    """Summarization extraction helpers."""

    def test_extract_summary_message_text_from_summary_tag(self):
        message = HumanMessage(
            content="Before\n<summary>\nImportant facts\n</summary>\nAfter",
        )
        assert _extract_summary_message_text(message) == "Important facts"

    def test_extract_summary_message_text_accepts_output_text_blocks(self):
        message = HumanMessage(
            content=[{"type": "output_text", "text": "Summary body"}],
        )
        assert _extract_summary_message_text(message) == "Summary body"

    def test_find_summarization_event_payload_nested(self):
        payload = {
            "node": {
                "response": {
                    "_summarization_event": {
                        "summary_message": HumanMessage(content="Summary body"),
                    }
                }
            }
        }
        event = _find_summarization_event_payload(payload)
        assert event is not None
        summary_message = event["summary_message"]
        assert isinstance(summary_message, HumanMessage)
        assert summary_message.content == "Summary body"

    async def test_zero_tokens_not_emitted(self):
        """Zero input and output tokens should not emit usage_stats."""
        agent = FakeStreamAgent(
            [
                message_delta("hi"),
                message_finish(
                    {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
                ),
            ]
        )
        events = await collect_events(agent)
        usage_events = [e for e in events if e.get("type") == "usage_stats"]
        assert len(usage_events) == 0


class TestRunInputRubric:
    async def test_text_message_carries_the_rubric_only_when_given(self):
        from EvoScientist.stream.events import build_agent_stream_input

        without = await build_agent_stream_input("hi")
        assert without == {
            "messages": [{"role": "user", "content": "hi"}],
            "goal_request": None,
        }
        with_rubric = await build_agent_stream_input("hi", rubric="- a")
        assert with_rubric == {
            "messages": [{"role": "user", "content": "hi"}],
            "goal_request": None,
            "rubric": "- a",
        }

    async def test_a_goal_request_travels_without_a_message(self):
        from EvoScientist.stream.events import build_agent_stream_input

        request = {"kind": "create", "id": "r1", "objective": "ship it"}
        run_input = await build_agent_stream_input("", goal_request=request)
        assert run_input == {"messages": [], "goal_request": request}
        assert run_input["goal_request"] is not request

    async def test_resume_command_is_passed_through_untouched(self):
        from EvoScientist.stream.events import build_agent_stream_input

        command = Command(resume={"decisions": []})
        assert await build_agent_stream_input(command, rubric="- a") is command


class TestRubricEvents:
    async def test_grader_events_become_rubric_ui_events(self):
        agent = FakeStreamAgent(
            [
                custom_subagent_event(
                    {
                        "type": "rubric_evaluation_start",
                        "grading_run_id": "g",
                        "iteration": 0,
                    }
                ),
                custom_subagent_event(
                    {
                        "type": "rubric_evaluation_end",
                        "grading_run_id": "g",
                        "iteration": 0,
                        "result": "needs_revision",
                        "explanation": "one gap",
                        "criteria": [{"name": "c1", "passed": False, "gap": "missing"}],
                        "unverified": False,
                    }
                ),
            ]
        )
        events = await collect_events(agent)
        rubric = [e for e in events if e.get("type", "").startswith("rubric_")]
        assert rubric == [
            {"type": "rubric_evaluation_start", "iteration": 0},
            {
                "type": "rubric_evaluation",
                "iteration": 0,
                "result": "needs_revision",
                "explanation": "one gap",
                "criteria": [{"name": "c1", "passed": False, "gap": "missing"}],
                "unverified": False,
            },
        ]

    async def test_deferred_grading_becomes_a_ui_event(self):
        agent = FakeStreamAgent(
            [
                custom_subagent_event(
                    {"type": "rubric_evaluation_deferred", "tasks": 1, "processes": 2}
                ),
                custom_subagent_event({"type": "rubric_evaluation_deferred"}),
            ]
        )
        events = await collect_events(agent)
        deferred = [e for e in events if e.get("type") == "rubric_evaluation_deferred"]
        assert deferred == [
            {"type": "rubric_evaluation_deferred", "tasks": 1, "processes": 2},
            {"type": "rubric_evaluation_deferred", "tasks": 0, "processes": 0},
        ]

    async def test_malformed_grader_payload_degrades_instead_of_raising(self):
        agent = FakeStreamAgent(
            [
                custom_subagent_event(
                    {
                        "type": "rubric_evaluation_end",
                        "iteration": "x",
                        "result": None,
                        "explanation": 3,
                        "criteria": "nope",
                    }
                )
            ]
        )
        events = await collect_events(agent)
        rubric = [e for e in events if e.get("type") == "rubric_evaluation"]
        assert rubric == [
            {
                "type": "rubric_evaluation",
                "iteration": 0,
                "result": "",
                "explanation": "",
                "criteria": [],
                "unverified": False,
            }
        ]

    @staticmethod
    def _verdict(result: str, iteration: int = 0):
        return custom_subagent_event(
            {
                "type": "rubric_evaluation_end",
                "iteration": iteration,
                "result": result,
                "explanation": "",
                "criteria": [],
            }
        )

    async def _done(self, *events):
        collected = await collect_events(FakeStreamAgent(list(events)))
        return [e for e in collected if e.get("type") == "done"][-1]

    async def test_an_ungraded_run_has_no_last_pass_field(self):
        done = await self._done(message_delta("Answer."), message_finish())
        assert "last_pass_response" not in done

    async def test_a_run_satisfied_at_once_has_the_whole_answer_as_its_last_pass(self):
        done = await self._done(
            message_delta("Answer."), message_finish(), self._verdict("satisfied")
        )
        assert done["last_pass_response"] == done["response"] == "Answer."

    async def test_the_last_pass_is_the_text_after_the_last_revision_request(self):
        done = await self._done(
            message_delta("One."),
            message_finish(),
            self._verdict("needs_revision"),
            message_delta("Two."),
            message_finish(),
            self._verdict("needs_revision", 1),
            message_delta("Three."),
            message_finish(),
            self._verdict("max_iterations_reached", 2),
        )
        assert done["response"] == "One.\n\nTwo.\n\nThree."
        assert done["last_pass_response"] == "Three."

    async def test_a_revision_pass_without_text_has_an_empty_last_pass(self):
        done = await self._done(
            message_delta("Draft."),
            message_finish(),
            self._verdict("needs_revision"),
            self._verdict("satisfied", 1),
        )
        assert done["response"].startswith("Draft.")
        assert done["last_pass_response"] == ""

    async def test_a_failed_pass_with_no_answer_yet_adds_nothing(self):
        collected = await collect_events(
            FakeStreamAgent([self._verdict("needs_revision")])
        )
        assert [e for e in collected if e.get("type") == "text"] == []
        assert [e for e in collected if e.get("type") == "done"][-1]["response"] == ""


class TestModelRetryRollback:
    """The decoder discards a failed call's output between its model_call start and end events."""

    @staticmethod
    async def _run(events, *, subagents=()):
        return await collect_events(FakeStreamAgent(events, subagents=subagents), "hi")

    @staticmethod
    def _done(events):
        return next(e for e in events if e["type"] == "done")

    @staticmethod
    def _retries(events):
        return [e for e in events if e["type"] == "model_retry"]

    @staticmethod
    def _discards(events):
        return [e for e in events if e["type"] == "model_output_discarded"]

    @staticmethod
    def _zero():
        return {"text_chars": 0, "thinking_chars": 0, "tool_call_ids": []}

    async def test_retry_after_partial_text_discards_it_and_reports_counts(self):
        out = await self._run(
            [
                model_call_start("1"),
                message_delta("Half a sen"),
                model_call_end("1", "failed"),
                retry_event(),
                model_call_start("2"),
                message_delta("Full answer."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        retry = self._retries(out)[0]
        assert retry["discarded"] == {
            "text_chars": len("Half a sen"),
            "thinking_chars": 0,
            "tool_call_ids": [],
        }
        assert retry["instance_id"] == ""
        assert retry["subagent"] == ""
        assert retry["attempt"] == 2
        assert "message_id" not in retry
        assert self._done(out)["response"] == "Full answer."
        assert [e["type"] for e in out if e["type"] == "model_call"] == []

    async def test_a_new_call_does_not_inherit_held_whitespace(self):
        """Whitespace a failed call held back is not put in front of the retry's answer."""
        out = await self._run(
            [
                model_call_start("1"),
                message_delta("Half a sen"),
                message_delta("\n\n"),
                model_call_end("1", "failed"),
                retry_event(),
                model_call_start("2"),
                message_delta("Full answer."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._done(out)["response"] == "Full answer."

    async def test_a_rolled_back_call_never_reaches_into_an_earlier_pass(self):
        """A graded run's last pass starts after the verdict; a failed call of
        the revision pass is cut back to its own start, not past that point."""

        def verdict(result, iteration):
            return custom_subagent_event(
                {
                    "type": "rubric_evaluation_end",
                    "iteration": iteration,
                    "result": result,
                    "explanation": "",
                    "criteria": [],
                }
            )

        out = await self._run(
            [
                model_call_start("1"),
                message_delta("Draft."),
                message_finish(),
                model_call_end("1"),
                verdict("needs_revision", 0),
                model_call_start("2"),
                message_delta("Half a rev"),
                model_call_end("2", "failed"),
                retry_event(),
                model_call_start("3"),
                message_delta("Revised."),
                message_finish(),
                model_call_end("3"),
                verdict("satisfied", 1),
            ]
        )
        done = self._done(out)
        assert done["response"] == "Draft.\n\nRevised."
        assert done["last_pass_response"] == "Revised."

    async def test_connect_time_failure_after_tool_step_discards_nothing(self):
        out = await self._run(
            [
                model_call_start("1"),
                message_delta("Let me check."),
                message_tool_call("ls", tool_call_id="t1"),
                message_finish(),
                model_call_end("1"),
                tool_started("ls", tool_call_id="t1"),
                tool_finished("files", tool_call_id="t1"),
                model_call_start("2"),
                model_call_end("2", "failed"),  # died at connect: no output
                retry_event(),
                model_call_start("3"),
                message_delta("Done."),
                message_finish(),
                model_call_end("3"),
            ]
        )
        assert self._retries(out)[0]["discarded"] == self._zero()
        assert self._discards(out) == []
        assert self._done(out)["response"] == "Let me check.\n\nDone."
        assert [
            e["type"] for e in out if e["type"] in ("tool_call", "tool_result")
        ] == ["tool_call", "tool_result"]

    async def test_error_finished_call_is_discarded_on_retry(self):
        out = await self._run(
            [
                model_call_start("1"),
                message_delta("Half"),
                message_finish(),
                model_call_end("1", "error"),
                retry_event(cause="finish_reason"),
                model_call_start("2"),
                message_delta("Whole."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._retries(out)[0]["discarded"]["text_chars"] == 4
        assert self._done(out)["response"] == "Whole."

    async def test_error_finished_primary_then_fallback_discards_the_primary(self):
        out = await self._run(
            [
                model_call_start("1"),
                message_delta("Half"),
                message_finish(),
                model_call_end("1", "error"),
                model_call_start("2"),
                message_delta("Fallback answer."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        discarded = self._discards(out)[0]
        assert discarded["discarded"]["text_chars"] == 4
        assert discarded["instance_id"] == ""
        assert "subagent" not in discarded
        assert self._done(out)["response"] == "Fallback answer."

    async def test_open_primary_then_fallback_discards_the_primary(self):
        out = await self._run(
            [
                model_call_start("1"),
                message_delta("partial "),
                model_call_end("1", "failed"),
                model_call_start("2"),
                message_delta("complete"),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._done(out)["response"] == "complete"
        assert len(self._discards(out)) == 1

    async def test_error_finished_primary_then_fallback_dying_at_connect_then_retry(
        self,
    ):
        out = await self._run(
            [
                model_call_start("1"),
                message_delta("Half"),
                message_finish(),
                model_call_end("1", "error"),
                model_call_start("2"),
                model_call_end("2", "failed"),
                retry_event(cause="exception"),
                model_call_start("3"),
                message_delta("Whole."),
                message_finish(),
                model_call_end("3"),
            ]
        )
        assert [d["discarded"]["text_chars"] for d in self._discards(out)] == [4]
        assert self._retries(out)[0]["discarded"] == self._zero()
        assert self._done(out)["response"] == "Whole."

    async def test_clean_call_is_never_discarded(self):
        out = await self._run(
            [
                model_call_start("1"),
                message_delta("First."),
                message_finish(),
                model_call_end("1"),
                retry_event(),
                model_call_start("2"),
                message_delta("Second."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._discards(out) == []
        assert self._retries(out)[0]["discarded"] == self._zero()
        assert self._done(out)["response"] == "First.\n\nSecond."

    async def test_whole_message_fallback_after_partial_primary(self):
        from langchain_core.messages import AIMessage

        out = await self._run(
            [
                model_call_start("1"),
                message_delta("partial "),
                model_call_end("1", "failed"),
                model_call_start("2"),
                whole_message(AIMessage("complete", id="lc_run--b-0")),
                model_call_end("2"),
            ]
        )
        assert self._done(out)["response"] == "complete"
        assert len(self._discards(out)) == 1

    async def test_tool_calls_of_the_failed_attempt_are_discarded(self):
        out = await self._run(
            [
                model_call_start("1"),
                message_delta("Doing "),
                message_tool_call("ls", tool_call_id="dead"),
                model_call_end("1", "failed"),
                retry_event(),
                model_call_start("2"),
                message_chunk(
                    tool_call_chunks=[
                        {"name": "ls", "args": "{}", "id": "broke off", "index": 0}
                    ]
                ),
                model_call_end("2", "failed"),
                retry_event(),
                model_call_start("3"),
                message_delta("Done."),
                # Some servers number the calls of each reply from the start.
                message_tool_call("ls", tool_call_id="dead"),
                model_call_end("3"),
            ]
        )
        assert self._retries(out)[0]["discarded"]["tool_call_ids"] == ["dead"]
        assert [e["id"] for e in out if e["type"] == "tool_call"] == ["dead"] * 2
        assert self._done(out)["response"] == "Done."

    async def test_text_outside_a_call_is_not_tracked(self):
        """Model streams that bypass the boundary (a tool's own model) are never discarded."""
        out = await self._run(
            [
                message_delta("A"),
                message_delta("B"),
                model_call_start("1"),
                message_delta("x"),
                model_call_end("1", "failed"),
                retry_event(),
                model_call_start("2"),
                message_delta("Y"),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._retries(out)[0]["discarded"]["text_chars"] == len("\n\nx")
        assert self._done(out)["response"] == "AB\n\nY"

    async def test_summarization_messages_are_skipped(self):
        meta = {"lc_source": "summarization"}
        out = await self._run(
            [
                message_delta("sum", meta),
                model_call_start("1"),
                message_delta("Answer."),
                message_finish(),
                model_call_end("1"),
            ]
        )
        assert self._discards(out) == []
        assert self._done(out)["response"] == "Answer."

    async def test_grader_namespace_retry_leaves_the_main_answer_alone(self):
        grader_ns = ("EvoRubricMiddleware.after_agent:1",)
        out = await self._run(
            [
                model_call_start("1"),
                message_delta("Main answer."),
                message_finish(),
                model_call_end("1"),
                model_call_start("g", namespace=grader_ns),
                message_delta("grading", namespace=grader_ns),
                model_call_end("g", "failed", namespace=grader_ns),
                retry_event(namespace=grader_ns),
                model_call_start("g2", namespace=grader_ns),
                message_delta("verdict", namespace=grader_ns),
                message_finish(namespace=grader_ns),
                model_call_end("g2", namespace=grader_ns),
            ],
            subagents=[FakeSubagent(grader_ns, "rubric_grader")],
        )
        retry = self._retries(out)[0]
        assert retry["instance_id"] != ""
        assert retry["subagent"] == "rubric_grader"
        # The grader's output was never shown, so there is nothing to take back.
        assert retry["discarded"]["text_chars"] == 0
        assert [e["type"] for e in out if e["type"].startswith("subagent")] == []
        assert self._done(out)["response"] == "Main answer."

    async def test_subagent_retry_is_keyed_by_raw_namespace(self):
        ns1, ns2 = ("tools:t1",), ("tools:t1", "1")
        call = {"name": "ls", "args": "{}", "id": "tc1", "index": 0}
        out = await self._run(
            [
                model_call_start("r", namespace=ns1),
                message_chunk("one ", tool_call_chunks=[call], namespace=ns1),
                model_call_start("c", namespace=ns2),
                message_delta("two ", namespace=ns2),
                model_call_end("c", "failed", namespace=ns2),
                retry_event(namespace=ns2, agent="code"),
                model_call_start("c2", namespace=ns2),
                message_delta("two again", namespace=ns2),
                message_finish(namespace=ns2),
                model_call_end("c2", namespace=ns2),
                message_delta("more", namespace=ns1),
                message_finish(namespace=ns1),
                model_call_end("r", namespace=ns1),
            ],
            subagents=[FakeSubagent(ns1, "research")],
        )
        retries = self._retries(out)
        assert len(retries) == 1
        assert retries[0]["subagent"] == "code"
        assert retries[0]["discarded"]["text_chars"] == len("two ")
        # The sibling's open call survived, and so did the reply it was writing.
        assert self._discards(out) == []
        assert [e["id"] for e in out if e["type"] == "subagent_tool_call"] == ["tc1"]

    async def test_empty_discards_emit_no_event(self):
        out = await self._run(
            [
                model_call_start("1"),
                model_call_end("1", "failed"),
                model_call_start("2"),
                model_call_end("2"),
            ]
        )
        assert self._discards(out) == []

    async def test_end_of_another_call_leaves_the_open_record_alone(self):
        out = await self._run(
            [
                model_call_start("1"),
                message_delta("x"),
                model_call_end("other"),
                retry_event(),
            ]
        )
        assert self._retries(out)[0]["discarded"]["text_chars"] == 1

    async def test_call_without_an_end_mark_is_left_alone_by_the_next_start(self):
        """A lost end mark must not cost a good answer: only a call known to have ended badly is dropped."""
        out = await self._run(
            [
                model_call_start("1"),
                message_delta("First."),
                message_finish(),
                model_call_start("2"),
                message_delta("Second."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._discards(out) == []
        assert self._done(out)["response"] == "First.\n\nSecond."

    async def test_retry_names_the_agent_from_the_event_not_the_namespace(self):
        """The server tracker names a namespace after its graph node; the event knows the agent."""
        ns = ("tools:t1",)
        out = await self._run(
            [
                model_call_start("c", namespace=ns),
                model_call_end("c", "failed", namespace=ns),
                retry_event(namespace=ns, agent="research-agent"),
            ],
            subagents=[FakeSubagent(ns, "tools")],
        )
        assert self._retries(out)[0]["subagent"] == "research-agent"

    async def test_retry_without_an_agent_name_falls_back_to_the_namespace_name(self):
        ns = ("tools:t1",)
        out = await self._run(
            [retry_event(namespace=ns)], subagents=[FakeSubagent(ns, "research")]
        )
        assert self._retries(out)[0]["subagent"] == "research"

    async def test_main_agent_retry_carries_no_name(self):
        out = await self._run([retry_event(agent="EvoScientist")])
        assert self._retries(out)[0]["subagent"] == ""

    @staticmethod
    def _screen(events):
        """The answer text a client holds after applying every event."""
        from EvoScientist.stream.state import StreamState

        state = StreamState()
        for event in events:
            state.handle_event(event)
        return state.response_text

    async def test_root_text_after_a_failed_call_is_trimmed_on_both_sides(self):
        """What the decoder cuts from the answer is exactly what it tells clients to trim."""
        out = await self._run(
            [
                model_call_start("1"),
                model_call_end("1", "failed"),
                message_delta("SUMMARY "),  # root text that bypassed the boundary
                model_call_start("2"),
                message_delta("Answer."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._discards(out)[0]["discarded"]["text_chars"] == len("SUMMARY ")
        assert self._done(out)["response"] == "Answer."
        assert self._screen(out) == "Answer."

    async def test_stray_root_text_before_a_retry_is_trimmed_on_both_sides(self):
        out = await self._run(
            [
                model_call_start("1"),
                message_delta("Half"),
                model_call_end("1", "failed"),
                message_delta("ST"),
                retry_event(),
                model_call_start("2"),
                message_delta("Answer."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._retries(out)[0]["discarded"]["text_chars"] == len("HalfST")
        assert self._done(out)["response"] == "Answer."
        assert self._screen(out) == "Answer."
