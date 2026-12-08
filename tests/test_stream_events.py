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
from tests.fakes.stream_v3 import (
    ErroringV3Agent,
    FakeSubagent,
    FakeV3Agent,
    FakeV3Run,
    HangingV3Agent,
    SubscriptionSensitiveV3Agent,
    async_iter,
    collect_events,
    custom_subagent_event,
    message_delta,
    message_finish,
    message_tool_call_block,
    protocol_event,
    tool_finished,
    tool_started,
    whole_message,
)


async def test_process_marks_are_added_to_message_input_not_to_a_resume():
    from EvoScientist.stream.events import build_agent_stream_input

    marks = {"p1": {"status": "success"}}
    run_input = await build_agent_stream_input("done", bg_processes=marks)
    assert run_input["bg_processes"] == marks
    agent = FakeV3Agent([])
    async for _event in stream_agent_events(agent, "done", "t1", bg_processes=marks):
        pass
    assert agent.astream_events.call_args.args[0]["bg_processes"] == marks
    assert "bg_processes" not in await build_agent_stream_input("hello")
    resume = Command(resume={"ok": True})
    assert await build_agent_stream_input(resume, bg_processes=marks) is resume


class _ToolCallingFakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


def _select(sink, tools: list[str], total: int) -> None:
    """One finished selector call, as the middleware reports it to the sink."""
    sink.on_tool_selection_started(total)
    sink.on_tool_selection(tools, total)
    sink.on_tool_selection_ended()


def _selecting_at_start(agent: FakeV3Agent, sink, tools: list[str], total: int):
    """Have the run select once it starts, before the model's first output."""
    run = agent.astream_events.return_value

    def start_run(*_args, **_kwargs):
        _select(sink, tools, total)
        return run

    agent.astream_events.side_effect = start_run
    return agent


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

    def test_normal_text_passthrough(self):
        """Normal text content passes through unchanged."""
        msg = ToolMessage(
            content="File written successfully to /output.txt",
            name="write_file",
            tool_call_id="tc-write",
        )
        content, is_image = _extract_tool_content(msg)
        assert is_image is False
        assert content == "File written successfully to /output.txt"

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
# v3 protocol streaming
# =============================================================================


class TestV3ProtocolStreaming:
    """Test stream_agent_events against v3 protocol events."""

    async def test_message_delta_emits_text(self):
        """v3 content-block text deltas are processed."""
        agent = FakeV3Agent([message_delta("hello world")])
        events = await collect_events(agent)
        text_events = [e for e in events if e.get("type") == "text"]
        assert len(text_events) == 1
        assert text_events[0]["content"] == "hello world"
        _, kwargs = agent.astream_events.call_args
        assert kwargs["version"] == "v3"
        assert "stream_mode" not in kwargs
        assert "subgraphs" not in kwargs

    async def test_configurable_extra_merged_into_config(self):
        """``configurable_extra`` from RunRequest lands next to thread_id."""
        agent = FakeV3Agent([message_delta("hi")])
        await collect_events(
            agent,
            thread_id="t1",
            configurable_extra={"active_teams": ["idea-brainstorm"]},
        )
        _, kwargs = agent.astream_events.call_args
        configurable = kwargs["config"]["configurable"]
        assert configurable["thread_id"] == "t1"
        assert configurable["active_teams"] == ["idea-brainstorm"]

    async def test_configurable_extra_none_leaves_thread_id_only(self):
        """When no extras are passed, configurable carries the always-written
        suppression key, the retry tier this run carries, and ``thread_id``."""
        agent = FakeV3Agent([message_delta("hi")])
        await collect_events(agent, thread_id="t1")
        _, kwargs = agent.astream_events.call_args
        configurable = dict(kwargs["config"]["configurable"])
        retry = configurable.pop("model_retry")
        assert set(retry) == {"unattended", "wait_budget_seconds"}
        assert configurable == {
            "hitl_suppressed": False,
            "thread_id": "t1",
        }

    async def test_streamed_non_selector_json_is_replayed(self):
        """Normal JSON answers are not swallowed by selector JSON buffering."""
        agent = FakeV3Agent(
            [
                message_delta("{"),
                message_delta('"answer"'),
                message_delta(": 1}"),
            ]
        )
        events = await collect_events(agent)
        text_events = [e for e in events if e.get("type") == "text"]
        assert "".join(e["content"] for e in text_events) == '{"answer": 1}'
        assert events[-1]["type"] == "done"
        assert events[-1]["response"] == '{"answer": 1}'

    async def test_incomplete_non_selector_json_flushes_on_message_finish(self):
        """Buffered non-selector text is not lost if the message ends mid-object."""
        agent = FakeV3Agent(
            [
                message_delta("{"),
                message_delta('"answer":'),
                message_finish(),
            ]
        )
        events = await collect_events(agent)
        text_events = [e for e in events if e.get("type") == "text"]
        assert "".join(e["content"] for e in text_events) == '{"answer":'
        assert events[-1]["response"] == '{"answer":'

    async def test_json_answer_with_tools_key_is_replayed_without_selector_context(
        self,
    ):
        """Normal answers may legitimately contain a top-level tools key."""
        agent = FakeV3Agent(
            [
                message_delta('{"tools":["hammer"],"answer":"use safely"}'),
            ]
        )
        events = await collect_events(agent)
        text_events = [e for e in events if e.get("type") == "text"]
        assert len(text_events) == 1
        assert text_events[0]["content"] == '{"tools":["hammer"],"answer":"use safely"}'
        assert events[-1]["response"] == '{"tools":["hammer"],"answer":"use safely"}'

    async def test_text_delta_strips_legacy_thinking_tags(self):
        """Legacy <thinking> tags are still removed on the v3 text path."""
        agent = FakeV3Agent(
            [message_delta("<thinking>some reasoning</thinking>The answer is 42.")]
        )
        events = await collect_events(agent)
        text_events = [e for e in events if e.get("type") == "text"]
        assert len(text_events) == 1
        assert text_events[0]["content"] == "The answer is 42."

    async def test_text_delta_with_only_legacy_thinking_tags_is_skipped(self):
        agent = FakeV3Agent([message_delta("<thinking>just reasoning</thinking>")])
        events = await collect_events(agent)
        assert [e for e in events if e.get("type") == "text"] == []

    async def test_updates_event_without_summary_is_skipped(self):
        """Non-summary updates are skipped without error."""
        agent = FakeV3Agent(
            [
                protocol_event("updates", {"some": "state"}),
                message_delta("should appear"),
            ]
        )
        events = await collect_events(agent)
        text_events = [e for e in events if e.get("type") == "text"]
        assert len(text_events) == 1
        assert text_events[0]["content"] == "should appear"

    async def test_user_message_clears_completed_memory_activity_counts(
        self, monkeypatch
    ):
        calls = []
        monkeypatch.setattr(
            "EvoScientist.stream.events.clear_completed_memory_activity_counts",
            lambda: calls.append(True),
        )
        agent = FakeV3Agent([])

        await collect_events(agent, message="new user turn")

        assert calls == [True]

    async def test_command_message_clears_completed_memory_activity_counts(
        self, monkeypatch
    ):
        calls = []
        monkeypatch.setattr(
            "EvoScientist.stream.events.clear_completed_memory_activity_counts",
            lambda: calls.append(True),
        )
        agent = FakeV3Agent([])
        resume_command = Command(resume={"decisions": [{"type": "approve"}]})

        await collect_events(agent, message=resume_command)

        assert calls == [True]
        assert agent.astream_events.call_args.args[0] is resume_command

    async def test_summarization_filtered(self):
        """v3 messages with lc_source=summarization emit summarization events."""
        agent = FakeV3Agent(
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
        agent = FakeV3Agent(
            [
                protocol_event(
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
        agent = FakeV3Agent(
            [
                message_delta("synthetic summary", {"lc_source": "summarization"}),
                protocol_event(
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
        agent = FakeV3Agent(
            [
                protocol_event("updates", summary_event),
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

    async def test_direct_stream_loads_existing_summarization_event_when_omitted(self):
        """Public stream_agent_events() suppresses persisted summary replays."""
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
        agent = FakeV3Agent(
            [
                protocol_event("updates", summary_event),
                message_delta("real content"),
            ],
            state_values=summary_event,
        )

        events = []
        async for event in stream_agent_events(agent, "hi", "t1"):
            events.append(event)

        summary_start_events = [
            e for e in events if e.get("type") == "summarization_start"
        ]
        assert summary_start_events == []
        summary_events = [e for e in events if e.get("type") == "summarization"]
        assert summary_events == []

    async def test_whole_message_reasoning_is_not_duplicated(self):
        """Providers can expose the same reasoning in kwargs and content blocks."""
        message = AIMessage(
            additional_kwargs={"reasoning_content": "Think once."},
            content=[{"type": "reasoning", "reasoning": "Think once."}],
        )
        agent = FakeV3Agent([protocol_event("messages", (message, {}))])
        events = await collect_events(agent)
        thinking_events = [e for e in events if e.get("type") == "thinking"]
        assert len(thinking_events) == 1
        assert thinking_events[0]["content"] == "Think once."

    async def test_tool_selector_reasoning_delta_is_suppressed(self):
        """Selector reasoning must not appear as main-agent thinking."""
        from EvoScientist.stream.sink import SessionEventSink

        sink = SessionEventSink()
        sink.on_tool_selection_started(30)  # selector call in flight
        agent = FakeV3Agent(
            [
                protocol_event(
                    "messages",
                    (
                        {
                            "event": "content-block-delta",
                            "index": 0,
                            "delta": {
                                "type": "reasoning-delta",
                                "reasoning": "selector-only thought",
                            },
                        },
                        {},
                    ),
                )
            ]
        )
        events = await collect_events(agent, events=sink)

        assert not any(
            e.get("type") == "thinking" and e.get("content") == "selector-only thought"
            for e in events
        )

    async def test_default_run_scoped_sink_suppresses_selector_reasoning(self):
        """Default main-agent middleware reports into the current stream sink."""
        from EvoScientist.middleware.events import RunScopedEventSink

        middleware_events = RunScopedEventSink()

        class Run:
            def __init__(self):
                self.subagents = async_iter([])
                self.aborted = False

            def __aiter__(self):
                return self._iter_events()

            async def _iter_events(self):
                middleware_events.on_tool_selection_started(30)
                try:
                    yield protocol_event(
                        "messages",
                        (
                            {
                                "event": "content-block-delta",
                                "index": 0,
                                "delta": {
                                    "type": "reasoning-delta",
                                    "reasoning": "default selector thought",
                                },
                            },
                            {},
                        ),
                    )
                finally:
                    middleware_events.on_tool_selection_ended()

            async def abort(self):
                self.aborted = True

        class Agent:
            async def aget_state(self, _config):
                return SimpleNamespace(values={})

            def astream_events(self, *_args, **_kwargs):
                return Run()

        events = await collect_events(Agent())

        assert not any(
            e.get("type") == "thinking"
            and e.get("content") == "default selector thought"
            for e in events
        )

    @pytest.mark.filterwarnings(
        "ignore:The v3 streaming protocol on Pregel is experimental"
    )
    async def test_sync_middleware_event_reaches_bound_stream_sink_via_executor(self):
        """LangChain executor context carries the active stream binding."""
        from langchain.agents.middleware.types import AgentMiddleware
        from langchain_core.runnables.config import run_in_executor

        from EvoScientist.middleware.events import RunScopedEventSink
        from EvoScientist.stream.sink import SessionEventSink

        class SyncSelectionProbeMiddleware(AgentMiddleware):
            name = "sync_selection_probe"

            def __init__(self):
                super().__init__()
                self.called = False
                self.events = RunScopedEventSink()

            def wrap_model_call(self, request, handler):
                self.called = True
                self.events.on_tool_selection_started(2)
                self.events.on_tool_selection(["probe_tool"], 2)
                try:
                    return handler(request)
                finally:
                    self.events.on_tool_selection_ended()

        middleware = SyncSelectionProbeMiddleware()
        sink = SessionEventSink()
        inner_agent = create_deep_agent(
            model=_ToolCallingFakeModel(responses=[AIMessage(content="inner answer")]),
            tools=[],
            system_prompt="Answer directly.",
            middleware=[middleware],
        )

        class ExecutorBackedAgent:
            async def aget_state(self, _config):
                return SimpleNamespace(values={})

            def astream_events(self, astream_input, config, **_kwargs):
                return ExecutorBackedRun(astream_input, config)

        class ExecutorBackedRun:
            def __init__(self, astream_input, config):
                self._astream_input = astream_input
                self._config = config
                self.subagents = async_iter([])

            def __aiter__(self):
                return self._iter_events()

            async def _iter_events(self):
                await run_in_executor(
                    None,
                    lambda: inner_agent.invoke(
                        self._astream_input,
                        config=self._config,
                    ),
                )
                yield protocol_event(
                    "messages", (AIMessage(content="final answer"), {})
                )

            async def abort(self):
                pass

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

        assert middleware.called is True
        assert any(
            event.get("type") == "done" and event.get("content") == "final answer"
            for event in events
        )
        assert sink.tool_selection_active is False
        # Reported from the executor thread, shown by this stream.
        selection = next(e for e in events if e.get("type") == "tool_selection")
        assert selection["tools"] == ["probe_tool"]
        assert sink.consume_tool_selection() == (False, None)

    async def test_tool_selector_whole_message_reasoning_is_suppressed(self):
        """Selector reasoning in whole-message payloads is also hidden."""
        from EvoScientist.stream.sink import SessionEventSink

        sink = SessionEventSink()
        sink.on_tool_selection_started(30)
        message = AIMessage(
            additional_kwargs={"reasoning_content": "selector whole thought"},
            content="",
        )
        agent = FakeV3Agent([protocol_event("messages", (message, {}))])
        events = await collect_events(agent, events=sink)

        assert not any(
            e.get("type") == "thinking" and e.get("content") == "selector whole thought"
            for e in events
        )

    async def test_tool_events_emit_call_and_result(self):
        """v3 tool projection events become UI tool call/result events."""
        output = ToolMessage(
            name="read_file",
            content="File content",
            tool_call_id="tc1",
        )
        agent = FakeV3Agent(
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
        agent = FakeV3Agent([tool_started("ask_user", {}), tool_finished(output)])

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
        agent = FakeV3Agent([tool_started("wrapper", {}), tool_finished(output)])

        events = await collect_events(agent)

        tool_result = next(e for e in events if e.get("type") == "tool_result")
        assert tool_result["name"] == "wrapper"
        assert tool_result["content"] == "done"

    async def test_a_dict_result_that_is_not_a_command_is_shown_as_is(self):
        output = {"update": "nightly", "status": "ok"}
        agent = FakeV3Agent([tool_started("lookup", {}), tool_finished(output)])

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
        agent = FakeV3Agent(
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
        agent = FakeV3Agent(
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
        agent = FakeV3Agent(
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
        [((), "tool_result"), (("task", "abc"), "subagent_tool_result")],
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
        agent = FakeV3Agent(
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
        agent = FakeV3Agent(
            [
                tool_started("lookup", {}),
                protocol_event(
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
        agent = FakeV3Agent(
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
        agent = FakeV3Agent(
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

    @pytest.mark.filterwarnings(
        "ignore:The v3 streaming protocol on Pregel is experimental"
    )
    async def test_live_deepagents_v3_tool_result_preserves_tool_call_id(self):
        """DeepAgents v3 emits tool_call_id on started and finished tool events."""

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

    @pytest.mark.filterwarnings(
        "ignore:The v3 streaming protocol on Pregel is experimental"
    )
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

    @pytest.mark.filterwarnings(
        "ignore:The v3 streaming protocol on Pregel is experimental"
    )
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

    @pytest.mark.filterwarnings(
        "ignore:The v3 streaming protocol on Pregel is experimental"
    )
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

    @pytest.mark.filterwarnings(
        "ignore:The v3 streaming protocol on Pregel is experimental"
    )
    async def test_live_deepagents_v3_hitl_emits_tool_call_and_single_interrupt(self):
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

    @pytest.mark.filterwarnings(
        "ignore:The v3 streaming protocol on Pregel is experimental"
    )
    async def test_live_deepagents_v3_ask_user_suppresses_interrupt_tool_result(self):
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

    @pytest.mark.filterwarnings(
        "ignore:The v3 streaming protocol on Pregel is experimental"
    )
    async def test_live_deepagents_v3_task_result_uses_subagent_tool_message_content(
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

        subagent_start = next(e for e in events if e.get("type") == "subagent_start")
        subagent_end = next(e for e in events if e.get("type") == "subagent_end")
        task_result = next(
            e
            for e in events
            if e.get("type") == "tool_result" and e.get("name") == "task"
        )
        assert subagent_start["name"] == "researcher"
        assert subagent_start["description"] == ""
        assert subagent_start["instance_id"]
        assert subagent_start["tool_call_id"] == "call_task_1"
        assert subagent_end["instance_id"] == subagent_start["instance_id"]
        assert task_result["id"] == "call_task_1"
        assert task_result["content"] == "subagent final"
        assert "Command(" not in task_result["content"]

    async def test_message_tool_call_block_emits_pre_execution_tool_call(self):
        """Model-declared tool calls remain visible before execution starts."""
        agent = FakeV3Agent(
            [
                message_tool_call_block(
                    "execute",
                    {"command": "ls"},
                    tool_call_id="tc-msg",
                ),
                protocol_event(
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
        "first", ["text", "thinking", "tool_block", "tool_started", "whole_message"]
    )
    async def test_tool_selection_is_shown_without_selector_output(self, first):
        """The selector's model call is kept out of the stream; the selection
        the sink recorded is still shown, ahead of the model's own output."""
        from EvoScientist.stream.sink import SessionEventSink

        sink = SessionEventSink()
        reasoning = {"type": "reasoning-delta", "reasoning": "Let me look."}
        args = {"path": "notes.txt"}
        output = ToolMessage(content="File content", name="read_file", tool_call_id="1")
        step = {
            "text": [message_delta("Answer.")],
            "thinking": [
                protocol_event(
                    "messages",
                    (
                        {
                            "event": "content-block-delta",
                            "index": 0,
                            "delta": reasoning,
                        },
                        {},
                    ),
                )
            ],
            # A streamed step that only calls a tool.
            "tool_block": [message_tool_call_block("read_file", args)],
            "tool_started": [tool_started("read_file", args), tool_finished(output)],
            # The same step from a model that does not stream.
            "whole_message": [
                whole_message(
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "read_file", "args": args, "id": "1"}],
                    )
                )
            ],
        }[first]
        agent = _selecting_at_start(FakeV3Agent(step), sink, ["read_file"], 3)

        events = await collect_events(agent, events=sink)

        event_types = [e["type"] for e in events]
        shown = first if first in ("text", "thinking") else "tool_call"
        assert event_types.index("tool_selection") < event_types.index(shown)
        selection = next(e for e in events if e.get("type") == "tool_selection")
        assert selection["tools"] == ["read_file"]

    async def test_selector_output_is_hidden_while_its_call_is_active(self):
        """Should the selector's own output reach the stream after all, neither
        its JSON text nor its structured-output call is shown as the agent's."""
        from EvoScientist.stream.sink import SessionEventSink

        sink = SessionEventSink()
        sink.on_tool_selection_started(30)  # selector call in flight
        picked = {"tools": ["read_file"]}
        agent = FakeV3Agent(
            [
                message_delta('{"tools": ["read_file"]}'),
                message_tool_call_block("ToolSelectionResponse", picked),
            ]
        )

        events = await collect_events(agent, events=sink)

        assert not [e for e in events if e["type"] in ("text", "tool_call")]

    async def test_tool_selection_is_shown_before_its_own_step(self):
        """The selector runs before every model call: each step's selection
        lands after the earlier step's result and before its own output."""
        from EvoScientist.stream.sink import SessionEventSink

        sink = SessionEventSink()
        output = ToolMessage(content="File content", name="read_file", tool_call_id="1")

        async def steps():
            _select(sink, ["read_file"], 3)
            yield tool_started("read_file", {"path": "notes.txt"})
            yield tool_finished(output)
            _select(sink, ["ls"], 3)
            yield message_delta("Answer.")

        class TwoStepRun(FakeV3Run):
            def __aiter__(self):
                return steps()

        agent = FakeV3Agent([])
        agent.astream_events.return_value = TwoStepRun([])

        events = await collect_events(agent, events=sink)

        order = [e["type"] for e in events if e["type"] != "done"]
        assert order == [
            "tool_selection",
            "tool_call",
            "tool_result",
            "tool_selection",
            "text",
        ]
        shown = [e["tools"] for e in events if e["type"] == "tool_selection"]
        assert shown == [["read_file"], ["ls"]]

    async def test_json_answer_with_tools_key_is_shown_after_a_selection(self):
        """Once the selector call has ended, JSON with a ``tools`` key is the
        agent's own answer, not the selector's."""
        from EvoScientist.stream.sink import SessionEventSink

        sink = SessionEventSink()
        answer = '{"tools": ["hammer"], "note": "from the agent"}'
        agent = _selecting_at_start(
            FakeV3Agent([message_delta(answer)]), sink, ["read_file"], 3
        )

        events = await collect_events(agent, events=sink)

        shown = [e["tools"] for e in events if e["type"] == "tool_selection"]
        assert shown == [["read_file"]]
        assert "".join(e["content"] for e in events if e["type"] == "text") == answer

    async def test_selection_left_by_an_earlier_run_is_not_shown(self):
        """A run that ended before its first output leaves its selection in the
        session's sink; the next run did not make it."""
        from EvoScientist.stream.sink import SessionEventSink

        sink = SessionEventSink()
        sink.on_tool_selection(["old_tool"], 3)

        events = await collect_events(
            FakeV3Agent([message_delta("Answer.")]), events=sink
        )

        assert "tool_selection" not in [e["type"] for e in events]
        assert sink.consume_tool_selection() == (False, None)

    async def test_subagent_projection_routes_namespaced_events(self):
        """DeepAgents subagent projection supplies identity for namespaced events."""
        namespace = ("task", "abc")
        output = ToolMessage(
            content="Found result",
            name="search",
            tool_call_id="sa-tc",
        )
        agent = FakeV3Agent(
            [
                message_delta("Sub-agent finding.", namespace=namespace),
                tool_started(
                    "search",
                    {"query": "papers"},
                    tool_call_id="sa-tc",
                    namespace=namespace,
                ),
                tool_finished(output, tool_call_id="sa-tc", namespace=namespace),
            ],
            subagents=[FakeSubagent(namespace, "research-agent")],
        )
        events = await collect_events(agent)
        assert any(e.get("type") == "subagent_start" for e in events)
        assert any(e.get("type") == "subagent_end" for e in events)

        text = next(e for e in events if e.get("type") == "subagent_text")
        tool_call = next(e for e in events if e.get("type") == "subagent_tool_call")
        tool_result = next(e for e in events if e.get("type") == "subagent_tool_result")

        assert text["subagent"] == "research-agent"
        assert text["content"] == "Sub-agent finding."
        assert text["instance_id"] == "task:abc"
        start = next(e for e in events if e.get("type") == "subagent_start")
        assert start["tool_call_id"] == "call_task_abc"
        assert tool_call["instance_id"] == "task:abc"
        assert tool_call["subagent"] == "research-agent"
        assert tool_call["name"] == "search"
        assert tool_call["args"] == {"query": "papers"}
        assert tool_result["instance_id"] == "task:abc"
        assert tool_result["subagent"] == "research-agent"
        assert tool_result["content"] == "Found result"
        event_types = [e["type"] for e in events]
        assert event_types.index("subagent_start") < event_types.index("subagent_text")
        assert event_types.index("subagent_tool_result") < event_types.index(
            "subagent_end"
        )
        assert event_types.index("subagent_end") < event_types.index("done")

    async def test_namespaced_events_wait_for_delayed_subagent_registration(self):
        """Subagent events are not dropped if protocol events arrive first."""
        namespace = ("task", "late")

        class DelayedSubagentRun:
            def __init__(self):
                self.subagents = self._subagent_iter()

            async def _subagent_iter(self):
                await asyncio.sleep(0)
                yield FakeSubagent(namespace, "research-agent")

            def __aiter__(self):
                return self._events()

            async def _events(self):
                yield message_delta("Sub-agent finding.", namespace=namespace)

            async def abort(self):
                pass

        class Agent:
            def __init__(self):
                self._run = DelayedSubagentRun()

            def astream_events(self, *_args, **_kwargs):
                return self._run

            async def aget_state(self, _config):
                class Snapshot:
                    def __init__(self):
                        self.values = {}

                return Snapshot()

        events = await collect_events(Agent())
        event_types = [e["type"] for e in events]
        text = next(e for e in events if e.get("type") == "subagent_text")

        assert text["content"] == "Sub-agent finding."
        assert text["instance_id"] == "task:late"
        assert event_types.index("subagent_start") < event_types.index("subagent_text")

    async def test_subagent_tool_dedupe_uses_resolved_path(self):
        """Tool call/result events can arrive on namespace suffixes for one subagent."""
        subagent_path = ("task", "abc")
        call_namespace = (*subagent_path, "agent")
        tool_namespace = (*subagent_path, "tools")
        output = ToolMessage(
            content="Found result",
            name="search",
            tool_call_id="sa-tc",
        )
        agent = FakeV3Agent(
            [
                message_tool_call_block(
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
        assert calls[0]["instance_id"] == "task:abc"
        assert calls[0]["id"] == "sa-tc"
        assert len(results) == 1
        assert results[0]["instance_id"] == "task:abc"
        assert results[0]["id"] == "sa-tc"

    async def test_subagent_end_is_emitted_before_later_root_text(self):
        """Finished subagents stop showing as active while root streaming continues."""
        output_returned = asyncio.Event()

        class CompletingSubagent:
            path = ("task", "done-first")
            name = "research-agent"

            @property
            def cause(self) -> dict[str, str]:
                return {"type": "toolCall", "tool_call_id": "call_done_first"}

            async def output(self):
                output_returned.set()
                return {"messages": []}

        class RootTextAfterSubagentDoneRun:
            def __init__(self):
                self.subagents = self._subagent_iter()

            async def _subagent_iter(self):
                yield CompletingSubagent()

            def __aiter__(self):
                return self._events()

            async def _events(self):
                await output_returned.wait()
                await asyncio.sleep(0)
                yield message_delta("root answer")

            async def abort(self):
                pass

        class Agent:
            def __init__(self):
                self._run = RootTextAfterSubagentDoneRun()

            def astream_events(self, *_args, **_kwargs):
                return self._run

            async def aget_state(self, _config):
                class Snapshot:
                    def __init__(self):
                        self.values = {}

                return Snapshot()

        events = await collect_events(Agent())
        event_types = [e["type"] for e in events]

        assert event_types.index("subagent_end") < event_types.index("text")

    async def test_subagent_projection_is_subscribed_before_protocol_pump(self):
        """Subagent handles are not dropped by lazy projection subscription."""
        namespace = ("task", "early")
        agent = SubscriptionSensitiveV3Agent(
            [message_delta("Sub-agent finding.", namespace=namespace)],
            [FakeSubagent(namespace, "research-agent")],
        )
        events = await collect_events(agent)
        assert any(e.get("type") == "subagent_start" for e in events)
        assert any(e.get("type") == "subagent_end" for e in events)
        assert [e for e in events if e.get("type") == "text"] == []

        text = next(e for e in events if e.get("type") == "subagent_text")
        assert text["subagent"] == "research-agent"
        assert text["content"] == "Sub-agent finding."
        assert text["instance_id"] == "task:early"

    async def test_whitespace_deltas_between_text_are_kept(self):
        """Spaces and blank lines that arrive as their own deltas stay in the answer."""
        chunks = ["F", " ", "10.6667", "\n\n", "Next", " ", "para", "."]
        agent = FakeV3Agent([*(message_delta(c) for c in chunks), message_finish()])
        events = await collect_events(agent)

        texts = [e["content"] for e in events if e.get("type") == "text"]
        assert "".join(texts) == "F 10.6667\n\nNext para."
        assert not any(t.isspace() for t in texts)
        done = next(e for e in events if e.get("type") == "done")
        assert done["content"] == "F 10.6667\n\nNext para."

    async def test_whitespace_at_a_message_edge_is_dropped(self):
        """A message that opens with whitespace before its reasoning (OpenRouter)
        shows no text until the answer, and trailing whitespace is dropped."""
        reasoning = protocol_event(
            "messages",
            (
                {
                    "event": "content-block-delta",
                    "index": 0,
                    "delta": {"type": "reasoning-delta", "reasoning": "thinking"},
                },
                {},
            ),
        )
        agent = FakeV3Agent(
            [
                message_delta("\n\n"),
                reasoning,
                message_delta("Answer"),
                message_delta("\n"),
                message_finish(),
                message_delta("\n"),
                message_delta("Next"),
                message_delta(" "),
                protocol_event("messages", ({"event": "message-start"}, {})),
                message_delta("Last"),
                message_finish(),
            ]
        )
        events = await collect_events(agent)

        kinds = [e["type"] for e in events if e["type"] in ("thinking", "text")]
        assert kinds == ["thinking", "text", "text", "text"]
        texts = [e["content"] for e in events if e.get("type") == "text"]
        assert texts == ["Answer", "\n\nNext", "\n\nLast"]

    async def test_each_subagent_holds_its_own_whitespace(self):
        """A held space belongs to the stream it arrived in."""
        ns1 = ("task", "one")
        ns2 = ("task", "two")
        agent = FakeV3Agent(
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
            "task:one": ["One", " more"],
            "task:two": ["Two", "\n\nmore"],
        }
        assert [e["content"] for e in events if e.get("type") == "text"] == ["Root"]

    async def test_parallel_same_name_subagent_events_carry_instance_ids(self):
        """Lifecycle and tool events distinguish same-name parallel subagents."""
        ns1 = ("task", "one")
        ns2 = ("task", "two")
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
        agent = FakeV3Agent(
            [
                tool_started(
                    "search", {"query": "a"}, tool_call_id="tc1", namespace=ns1
                ),
                tool_started(
                    "search", {"query": "b"}, tool_call_id="tc2", namespace=ns2
                ),
                tool_finished(output2, tool_call_id="tc2", namespace=ns2),
                tool_finished(output1, tool_call_id="tc1", namespace=ns1),
            ],
            subagents=[
                FakeSubagent(ns1, "research-agent"),
                FakeSubagent(ns2, "research-agent"),
            ],
        )
        events = await collect_events(agent)

        starts = [e for e in events if e.get("type") == "subagent_start"]
        calls = [e for e in events if e.get("type") == "subagent_tool_call"]
        results = [e for e in events if e.get("type") == "subagent_tool_result"]
        ends = [e for e in events if e.get("type") == "subagent_end"]

        assert {e["instance_id"] for e in starts} == {"task:one", "task:two"}
        assert {e["instance_id"] for e in calls} == {"task:one", "task:two"}
        assert {e["instance_id"] for e in results} == {"task:one", "task:two"}
        assert {e["instance_id"] for e in ends} == {"task:one", "task:two"}

    async def test_stream_construction_error_emits_error_before_reraising(self):
        """astream_events construction failures preserve the UI error event contract."""
        events = []

        async def collect():
            async for ev in stream_agent_events(
                ErroringV3Agent(RuntimeError("boom")),
                "hi",
                "t1",
            ):
                events.append(ev)

        with pytest.raises(RuntimeError, match="boom"):
            await collect()
        assert events == [{"type": "error", "message": "boom"}]

    async def test_generator_close_aborts_underlying_v3_stream(self):
        """Early consumer exit should abort the caller-driven v3 run."""

        async def consume_one_and_close():
            agent = HangingV3Agent([message_delta("hi")])
            stream = stream_agent_events(
                agent,
                "hi",
                "t1",
            )
            first = await stream.__anext__()
            await stream.aclose()
            return first, agent.aborted

        first, aborted = await consume_one_and_close()
        assert first["type"] == "text"
        assert first["content"] == "hi"
        assert aborted is True


class TestUsageStatsExtraction:
    """Test token usage extraction from v3 message-finish events."""

    async def test_usage_metadata_emitted(self):
        """v3 message-finish usage emits usage_stats event."""
        agent = FakeV3Agent(
            [
                message_delta("hi"),
                message_finish(
                    {
                        "input_tokens": 100,
                        "output_tokens": 50,
                        "total_tokens": 150,
                    }
                ),
            ]
        )
        events = await collect_events(agent)
        usage_events = [e for e in events if e.get("type") == "usage_stats"]
        assert len(usage_events) == 1
        assert usage_events[0]["input_tokens"] == 100
        assert usage_events[0]["output_tokens"] == 50

    async def test_no_usage_metadata_no_event(self):
        """message-finish without usage does not emit usage_stats."""
        agent = FakeV3Agent([message_delta("hi"), message_finish()])
        events = await collect_events(agent)
        usage_events = [e for e in events if e.get("type") == "usage_stats"]
        assert len(usage_events) == 0


class TestPanelDispatchEvents:
    """Custom-stream subagent lifecycle from in-eval task() fan-out."""

    async def test_start_event_becomes_panel_dispatch_start(self):
        agent = FakeV3Agent(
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
        agent = FakeV3Agent(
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
        agent = FakeV3Agent(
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
        agent = FakeV3Agent(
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
        agent = FakeV3Agent(
            [
                custom_subagent_event({"type": "something-else", "value": 1}),
            ]
        )
        events = await collect_events(agent)
        assert not any(e.get("type", "").startswith("panel_dispatch") for e in events)

    async def test_missing_id_dropped(self):
        """A malformed subagent event without ``id`` is silently dropped."""
        agent = FakeV3Agent(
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
        agent = FakeV3Agent(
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
        agent = FakeV3Agent(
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

    async def test_every_message_clears_a_goal_request_left_on_the_thread(self):
        """A request whose run never finished must not take over this message."""
        from EvoScientist.stream.events import build_agent_stream_input

        run_input = await build_agent_stream_input("hi")
        assert "goal_request" in run_input
        assert run_input["goal_request"] is None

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
        agent = FakeV3Agent(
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
        agent = FakeV3Agent(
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
        agent = FakeV3Agent(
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

    async def test_done_response_keeps_every_pass_on_its_own_paragraph(self):
        agent = FakeV3Agent(
            [
                message_delta("First draft."),
                message_finish(),
                custom_subagent_event(
                    {
                        "type": "rubric_evaluation_end",
                        "iteration": 0,
                        "result": "needs_revision",
                        "explanation": "one gap",
                        "criteria": [],
                    }
                ),
                message_delta("Revised answer."),
                message_finish(),
            ]
        )
        events = await collect_events(agent)
        done = [e for e in events if e.get("type") == "done"]
        assert done[-1]["response"] == "First draft.\n\nRevised answer."
        assert done[-1]["last_pass_response"] == "Revised answer."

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
        collected = await collect_events(FakeV3Agent(list(events)))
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


class TestModelRetryRollback:
    """The decoder discards a failed call's output between its model_call start and end events."""

    @staticmethod
    async def _run(events, *, subagents=None):
        from tests.fakes.stream_v3 import FakeV3Agent, collect_events

        return await collect_events(FakeV3Agent(events, subagents=subagents), "hi")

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
        from tests.fakes.stream_v3 import (
            local_text_delta,
            message_finish,
            model_call_end,
            model_call_start,
            retry_event,
        )

        out = await self._run(
            [
                model_call_start("1"),
                local_text_delta("Half a sen"),
                model_call_end("1", "failed"),
                retry_event(),
                model_call_start("2"),
                local_text_delta("Full answer."),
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
        from tests.fakes.stream_v3 import (
            local_text_delta,
            message_finish,
            model_call_end,
            model_call_start,
            retry_event,
        )

        out = await self._run(
            [
                model_call_start("1"),
                local_text_delta("Half a sen"),
                local_text_delta("\n\n"),
                model_call_end("1", "failed"),
                retry_event(),
                model_call_start("2"),
                local_text_delta("Full answer."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._done(out)["response"] == "Full answer."

    async def test_a_rolled_back_call_never_reaches_into_an_earlier_pass(self):
        """A graded run's last pass starts after the verdict; a failed call of
        the revision pass is cut back to its own start, not past that point."""
        from tests.fakes.stream_v3 import (
            custom_subagent_event,
            local_text_delta,
            message_finish,
            model_call_end,
            model_call_start,
            retry_event,
        )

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
                local_text_delta("Draft."),
                message_finish(),
                model_call_end("1"),
                verdict("needs_revision", 0),
                model_call_start("2"),
                local_text_delta("Half a rev"),
                model_call_end("2", "failed"),
                retry_event(),
                model_call_start("3"),
                local_text_delta("Revised."),
                message_finish(),
                model_call_end("3"),
                verdict("satisfied", 1),
            ]
        )
        done = self._done(out)
        assert done["response"] == "Draft.\n\nRevised."
        assert done["last_pass_response"] == "Revised."

    async def test_server_transport_shape_without_message_metadata(self):
        """langgraph-api strips run metadata before SSE: the boundary events alone must do."""
        from tests.fakes.stream_v3 import (
            message_finish,
            model_call_end,
            model_call_start,
            retry_event,
            text_delta,
        )

        out = await self._run(
            [
                model_call_start("1"),
                text_delta("Half a sen"),
                model_call_end("1", "failed"),
                retry_event(),
                model_call_start("2"),
                text_delta("Full answer."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._retries(out)[0]["discarded"]["text_chars"] == len("Half a sen")
        assert self._done(out)["response"] == "Full answer."

    async def test_connect_time_failure_after_tool_step_discards_nothing(self):
        from tests.fakes.stream_v3 import (
            message_finish,
            message_tool_call_block,
            model_call_end,
            model_call_start,
            retry_event,
            text_delta,
            tool_finished,
            tool_started,
        )

        out = await self._run(
            [
                model_call_start("1"),
                text_delta("Let me check."),
                message_tool_call_block("ls", tool_call_id="t1"),
                message_finish(),
                model_call_end("1"),
                tool_started("ls", tool_call_id="t1"),
                tool_finished("files", tool_call_id="t1"),
                model_call_start("2"),
                model_call_end("2", "failed"),  # died at connect: no output
                retry_event(),
                model_call_start("3"),
                text_delta("Done."),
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
        from tests.fakes.stream_v3 import (
            message_finish,
            model_call_end,
            model_call_start,
            retry_event,
            text_delta,
        )

        out = await self._run(
            [
                model_call_start("1"),
                text_delta("Half"),
                message_finish(),
                model_call_end("1", "error"),
                retry_event(cause="finish_reason"),
                model_call_start("2"),
                text_delta("Whole."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._retries(out)[0]["discarded"]["text_chars"] == 4
        assert self._done(out)["response"] == "Whole."

    async def test_error_finished_primary_then_fallback_discards_the_primary(self):
        from tests.fakes.stream_v3 import (
            message_finish,
            model_call_end,
            model_call_start,
            text_delta,
        )

        out = await self._run(
            [
                model_call_start("1"),
                text_delta("Half"),
                message_finish(),
                model_call_end("1", "error"),
                model_call_start("2"),
                text_delta("Fallback answer."),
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
        from tests.fakes.stream_v3 import (
            message_finish,
            model_call_end,
            model_call_start,
            text_delta,
        )

        out = await self._run(
            [
                model_call_start("1"),
                text_delta("partial "),
                model_call_end("1", "failed"),
                model_call_start("2"),
                text_delta("complete"),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._done(out)["response"] == "complete"
        assert len(self._discards(out)) == 1

    async def test_error_finished_primary_then_fallback_dying_at_connect_then_retry(
        self,
    ):
        from tests.fakes.stream_v3 import (
            message_finish,
            model_call_end,
            model_call_start,
            retry_event,
            text_delta,
        )

        out = await self._run(
            [
                model_call_start("1"),
                text_delta("Half"),
                message_finish(),
                model_call_end("1", "error"),
                model_call_start("2"),
                model_call_end("2", "failed"),
                retry_event(cause="exception"),
                model_call_start("3"),
                text_delta("Whole."),
                message_finish(),
                model_call_end("3"),
            ]
        )
        assert [d["discarded"]["text_chars"] for d in self._discards(out)] == [4]
        assert self._retries(out)[0]["discarded"] == self._zero()
        assert self._done(out)["response"] == "Whole."

    async def test_clean_call_is_never_discarded(self):
        from tests.fakes.stream_v3 import (
            message_finish,
            model_call_end,
            model_call_start,
            retry_event,
            text_delta,
        )

        out = await self._run(
            [
                model_call_start("1"),
                text_delta("First."),
                message_finish(),
                model_call_end("1"),
                retry_event(),
                model_call_start("2"),
                text_delta("Second."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._discards(out) == []
        assert self._retries(out)[0]["discarded"] == self._zero()
        assert self._done(out)["response"] == "First.\n\nSecond."

    async def test_whole_message_fallback_after_partial_primary(self):
        from langchain_core.messages import AIMessage

        from tests.fakes.stream_v3 import (
            model_call_end,
            model_call_start,
            text_delta,
            whole_message,
        )

        out = await self._run(
            [
                model_call_start("1"),
                text_delta("partial "),
                model_call_end("1", "failed"),
                model_call_start("2"),
                whole_message(AIMessage("complete", id="lc_run--b-0")),
                model_call_end("2"),
            ]
        )
        assert self._done(out)["response"] == "complete"
        assert len(self._discards(out)) == 1

    async def test_tool_calls_of_the_failed_attempt_are_discarded(self):
        from tests.fakes.stream_v3 import (
            message_finish,
            message_tool_call_block,
            model_call_end,
            model_call_start,
            retry_event,
            text_delta,
        )

        out = await self._run(
            [
                model_call_start("1"),
                text_delta("Doing "),
                message_tool_call_block("ls", tool_call_id="dead"),
                model_call_end("1", "failed"),
                retry_event(),
                model_call_start("2"),
                text_delta("Done."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._retries(out)[0]["discarded"]["tool_call_ids"] == ["dead"]
        assert self._done(out)["response"] == "Done."

    async def test_text_outside_a_call_is_not_tracked(self):
        """Model streams that bypass the boundary (a tool's own model) are never discarded."""
        from tests.fakes.stream_v3 import (
            message_finish,
            model_call_end,
            model_call_start,
            retry_event,
            text_delta,
        )

        out = await self._run(
            [
                text_delta("A"),
                text_delta("B"),
                model_call_start("1"),
                text_delta("x"),
                model_call_end("1", "failed"),
                retry_event(),
                model_call_start("2"),
                text_delta("Y"),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._retries(out)[0]["discarded"]["text_chars"] == len("\n\nx")
        assert self._done(out)["response"] == "AB\n\nY"

    async def test_summarization_messages_are_skipped(self):
        from tests.fakes.stream_v3 import (
            message_delta,
            message_finish,
            model_call_end,
            model_call_start,
            text_delta,
        )

        meta = {"lc_source": "summarization"}
        out = await self._run(
            [
                message_delta("sum", meta),
                model_call_start("1"),
                text_delta("Answer."),
                message_finish(),
                model_call_end("1"),
            ]
        )
        assert self._discards(out) == []
        assert self._done(out)["response"] == "Answer."

    async def test_grader_namespace_retry_leaves_the_main_answer_alone(self):
        from tests.fakes.stream_v3 import (
            FakeSubagent,
            message_finish,
            model_call_end,
            model_call_start,
            retry_event,
            text_delta,
        )

        grader_ns = ("EvoRubricMiddleware.after_agent:1",)
        out = await self._run(
            [
                model_call_start("1"),
                text_delta("Main answer."),
                message_finish(),
                model_call_end("1"),
                model_call_start("g", namespace=grader_ns),
                text_delta("grading", namespace=grader_ns),
                model_call_end("g", "failed", namespace=grader_ns),
                retry_event(namespace=grader_ns),
                model_call_start("g2", namespace=grader_ns),
                text_delta("verdict", namespace=grader_ns),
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
        from tests.fakes.stream_v3 import (
            FakeSubagent,
            message_finish,
            model_call_end,
            model_call_start,
            retry_event,
            text_delta,
        )

        ns1, ns2 = ("tools:t1",), ("tools:t1", "1")
        out = await self._run(
            [
                model_call_start("r", namespace=ns1),
                text_delta("one ", namespace=ns1),
                model_call_start("c", namespace=ns2),
                text_delta("two ", namespace=ns2),
                model_call_end("c", "failed", namespace=ns2),
                retry_event(namespace=ns2),
                model_call_start("c2", namespace=ns2),
                text_delta("two again", namespace=ns2),
                message_finish(namespace=ns2),
                model_call_end("c2", namespace=ns2),
                text_delta("more", namespace=ns1),
                message_finish(namespace=ns1),
                model_call_end("r", namespace=ns1),
            ],
            subagents=[FakeSubagent(ns1, "research"), FakeSubagent(ns2, "code")],
        )
        retries = self._retries(out)
        assert len(retries) == 1
        assert retries[0]["subagent"] == "code"
        assert retries[0]["discarded"]["text_chars"] == len("two ")
        assert self._discards(out) == []  # the sibling's open call survived

    async def test_empty_discards_emit_no_event(self):
        from tests.fakes.stream_v3 import model_call_end, model_call_start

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
        from tests.fakes.stream_v3 import (
            model_call_end,
            model_call_start,
            retry_event,
            text_delta,
        )

        out = await self._run(
            [
                model_call_start("1"),
                text_delta("x"),
                model_call_end("other"),
                retry_event(),
            ]
        )
        assert self._retries(out)[0]["discarded"]["text_chars"] == 1

    async def test_call_without_an_end_mark_is_left_alone_by_the_next_start(self):
        """A lost end mark must not cost a good answer: only a call known to have ended badly is dropped."""
        from tests.fakes.stream_v3 import (
            message_finish,
            model_call_end,
            model_call_start,
            text_delta,
        )

        out = await self._run(
            [
                model_call_start("1"),
                text_delta("First."),
                message_finish(),
                model_call_start("2"),
                text_delta("Second."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._discards(out) == []
        assert self._done(out)["response"] == "First.\n\nSecond."

    async def test_retry_names_the_agent_from_the_event_not_the_namespace(self):
        """The server tracker names a namespace after its graph node; the event knows the agent."""
        from tests.fakes.stream_v3 import (
            FakeSubagent,
            model_call_end,
            model_call_start,
            retry_event,
        )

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
        from tests.fakes.stream_v3 import FakeSubagent, retry_event

        ns = ("tools:t1",)
        out = await self._run(
            [retry_event(namespace=ns)], subagents=[FakeSubagent(ns, "research")]
        )
        assert self._retries(out)[0]["subagent"] == "research"

    async def test_main_agent_retry_carries_no_name(self):
        from tests.fakes.stream_v3 import retry_event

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
        from tests.fakes.stream_v3 import (
            message_finish,
            model_call_end,
            model_call_start,
            text_delta,
        )

        out = await self._run(
            [
                model_call_start("1"),
                model_call_end("1", "failed"),
                text_delta("SUMMARY "),  # root text that bypassed the boundary
                model_call_start("2"),
                text_delta("Answer."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._discards(out)[0]["discarded"]["text_chars"] == len("SUMMARY ")
        assert self._done(out)["response"] == "Answer."
        assert self._screen(out) == "Answer."

    async def test_stray_root_text_before_a_retry_is_trimmed_on_both_sides(self):
        from tests.fakes.stream_v3 import (
            message_finish,
            model_call_end,
            model_call_start,
            retry_event,
            text_delta,
        )

        out = await self._run(
            [
                model_call_start("1"),
                text_delta("Half"),
                model_call_end("1", "failed"),
                text_delta("ST"),
                retry_event(),
                model_call_start("2"),
                text_delta("Answer."),
                message_finish(),
                model_call_end("2"),
            ]
        )
        assert self._retries(out)[0]["discarded"]["text_chars"] == len("HalfST")
        assert self._done(out)["response"] == "Answer."
        assert self._screen(out) == "Answer."
