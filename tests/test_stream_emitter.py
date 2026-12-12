"""Tests for EvoScientist/stream/emitter.py."""

from EvoScientist.stream.emitter import StreamEvent, StreamEventEmitter


class TestStreamEventEmitter:
    def test_thinking(self):
        ev = StreamEventEmitter.thinking("deep thought", thinking_id=1)
        assert isinstance(ev, StreamEvent)
        assert ev.type == "thinking"
        assert ev.data["content"] == "deep thought"
        assert ev.data["id"] == 1

    def test_subagent_end(self):
        ev = StreamEventEmitter.subagent_end("research-agent", "task:abc")
        assert ev.type == "subagent_end"
        assert ev.data["name"] == "research-agent"
        assert ev.data["instance_id"] == "task:abc"
        assert "paused" not in ev.data

    def test_subagent_end_at_a_pause(self):
        ev = StreamEventEmitter.subagent_end("research-agent", "task:abc", paused=True)
        assert ev.data["paused"] is True

    def test_done_carries_the_last_pass_only_for_a_graded_run(self):
        assert StreamEventEmitter.done().data["response"] == ""
        assert "last_pass_response" not in StreamEventEmitter.done("a").data
        graded = StreamEventEmitter.done("a\n\nb", last_pass_response="b").data
        assert graded["last_pass_response"] == "b"
        assert graded["response"] == "a\n\nb"
        assert (
            StreamEventEmitter.done("a", last_pass_response="").data[
                "last_pass_response"
            ]
            == ""
        )

    def test_all_events_have_type_in_data(self):
        """Every event's data dict should contain a 'type' key matching the event type."""
        events = [
            StreamEventEmitter.thinking("x"),
            StreamEventEmitter.text("x"),
            StreamEventEmitter.tool_call("t", {}, "tc1"),
            StreamEventEmitter.tool_result("t", "x", True, "tc1"),
            StreamEventEmitter.subagent_start("s", "d", "task:1", "call_task_1"),
            StreamEventEmitter.subagent_tool_call("s", "t", {}, "tc2", "task:1"),
            StreamEventEmitter.subagent_tool_result(
                "s", "t", "x", True, "tc2", "task:1"
            ),
            StreamEventEmitter.subagent_text("s", "c", "task:1"),
            StreamEventEmitter.subagent_end("s", "task:1"),
            StreamEventEmitter.interrupt("i", []),
            StreamEventEmitter.done(),
            StreamEventEmitter.error("e"),
        ]
        for ev in events:
            assert "type" in ev.data
            assert ev.data["type"] == ev.type
