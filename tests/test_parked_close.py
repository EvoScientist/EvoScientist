"""Closing a parked approval or question: the reason, the sentence per call, the completeness check."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from EvoScientist.backends import (
    _ASKED_RESULT,
    _MAY_HAVE_RUN,
    _NO_RETRY,
    _TURN_ENDED,
    HITL_ROUND_LIMIT_REJECT_MESSAGE,
    REJECT_WAIT_NOTICE_GRACE_SECONDS,
    abandoned_tool_messages,
    close_parked_checkpoint,
    close_stopped_pause,
    queue_pause_close,
)
from EvoScientist.gateway import GraphTarget, RunRequest
from EvoScientist.gateway.server import (
    LangGraphServerGateway,
    LangGraphServerThreadStore,
)
from tests.fakes.common import (
    FakeCheckpointAgent,
    FakeGraphGateway,
    FakeLangGraphClient,
    FakeLangGraphThreadsClient,
    FakeLangGraphThreadStream,
    close_result,
)

BEFORE_TOOLS = ("HumanInTheLoopMiddleware.after_model",)
REASONS = ["rejected", "unanswered", "round_limit", "stopped"]


def _call(call_id: str, name: str, **args) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _invalid(call_id: str | None, name: str = "execute") -> dict:
    return {
        "name": name,
        "args": "not-json",
        "id": call_id,
        "error": "parse",
        "type": "invalid_tool_call",
    }


def _ai(*calls: dict, invalid: tuple[dict, ...] = ()) -> AIMessage:
    return AIMessage(
        content="", tool_calls=list(calls), invalid_tool_calls=list(invalid)
    )


def _texts(patch: list) -> dict[str, str]:
    return {message.tool_call_id: message.content for message in patch}


def _results(texts: dict[str, str]) -> dict[str, tuple[str, str, bool]]:
    """Per call: what its result says, as facts (``close_result``)."""
    return {call_id: close_result(text) for call_id, text in texts.items()}


# -- what the sentences tell the model -----------------------------------------
#
# ``close_result`` reads a result against the constants in ``backends``, so it
# would follow them wherever they went. These pin what the constants say.


def test_the_retry_ban_forbids_a_retry():
    assert "do not retry" in _NO_RETRY.lower()
    assert "unless the user" in _NO_RETRY


def test_each_reason_is_named_in_its_own_words():
    for sentences in (_ASKED_RESULT, _TURN_ENDED):
        assert "rejected" in sentences["rejected"]
        assert "unanswered" in sentences["unanswered"]
        assert "rejected" not in sentences["unanswered"]
        assert HITL_ROUND_LIMIT_REJECT_MESSAGE in sentences["round_limit"]
        assert "stopped" in sentences["stopped"]
        assert "rejected" not in sentences["stopped"]
    assert "limit" in HITL_ROUND_LIMIT_REJECT_MESSAGE


def test_a_call_that_had_started_comes_with_a_caution():
    assert "may have taken effect" in _MAY_HAVE_RUN
    assert "check the current state" in _MAY_HAVE_RUN
    assert "instead of re-running it" in _MAY_HAVE_RUN


# -- the sentence per call ---------------------------------------------------


@pytest.mark.parametrize("reason", REASONS)
def test_a_gated_call_parked_before_tools_was_asked_and_not_executed(reason):
    patch = abandoned_tool_messages(
        [_ai(_call("c1", "execute", command="ls"))],
        reason=reason,
        parked_before_tools=True,
    )
    (message,) = patch
    assert close_result(message.content) == ("asked", reason, True)
    assert "`execute` with id c1" in message.content
    assert "The tool was not executed." in message.content
    assert message.content.endswith(_NO_RETRY)
    assert message.status == "error"
    assert message.name == "execute"


def test_each_reason_has_its_own_sentence_for_a_call_the_user_was_asked_about():
    texts = {
        reason: abandoned_tool_messages(
            [_ai(_call("c1", "execute", command="ls"))],
            reason=reason,
            parked_before_tools=True,
        )[0].content
        for reason in REASONS
    }
    assert len(set(texts.values())) == len(REASONS)


@pytest.mark.parametrize("reason", REASONS)
def test_calls_the_user_was_not_asked_about_get_no_retry_ban(reason):
    """An ungated sibling, a question that was never shown and a malformed call."""
    patch = abandoned_tool_messages(
        [
            _ai(
                _call("c1", "execute", command="ls"),
                _call("w1", "write_file", file_path="/a.txt", content="x"),
                _call("q1", "ask_user", questions=[]),
                invalid=(_invalid("bad-1"),),
            )
        ],
        reason=reason,
        parked_before_tools=True,
    )
    texts = _texts(patch)
    assert _results(texts) == {
        "c1": ("asked", reason, True),
        "w1": ("not executed", reason, False),
        "q1": ("not executed", reason, False),
        "bad-1": ("not executed", reason, False),
    }
    for call_id, name in (
        ("w1", "write_file"),
        ("q1", "ask_user"),
        ("bad-1", "execute"),
    ):
        assert f"`{name}` with id {call_id}" in texts[call_id]


@pytest.mark.parametrize("reason", REASONS)
def test_a_call_that_had_started_did_not_finish(reason):
    patch = abandoned_tool_messages(
        [_ai(_call("t1", "task", description="work"))], reason=reason
    )
    (message,) = patch
    assert close_result(message.content) == ("did not finish", reason, False)
    assert "`task` with id t1" in message.content
    assert f"did not finish ({_TURN_ENDED[reason]})." in message.content
    # It may have run in part, and the model is told to look before redoing it.
    assert message.content.endswith(_MAY_HAVE_RUN)


def test_an_invalid_call_beside_a_running_question_was_not_executed():
    """Parked in ``tools`` by the question; the malformed call never ran."""
    patch = abandoned_tool_messages(
        [_ai(_call("q1", "ask_user", questions=[]), invalid=(_invalid("bad-1"),))],
        reason="unanswered",
    )
    assert _results(_texts(patch)) == {
        "q1": ("did not finish", "unanswered", False),
        "bad-1": ("not executed", "unanswered", False),
    }


def test_a_call_id_answered_in_an_earlier_turn_is_still_closed():
    """Some providers repeat call ids across turns: only results after the last
    AI message answer its calls."""
    patch = abandoned_tool_messages(
        [
            _ai(_call("c1", "execute", command="ls")),
            ToolMessage(content="done", name="execute", tool_call_id="c1"),
            _ai(_call("c1", "execute", command="pwd")),
        ],
        reason="rejected",
        parked_before_tools=True,
    )
    assert [message.tool_call_id for message in patch] == ["c1"]


def test_a_gated_name_parked_in_tools_is_not_called_unexecuted():
    """Only the position before tools proves that nothing ran."""
    patch = abandoned_tool_messages(
        [_ai(_call("c1", "execute", command="ls"))], reason="rejected"
    )
    assert close_result(patch[0].content) == ("did not finish", "rejected", False)


# -- through the close ---------------------------------------------------------


async def _close(agent: Any, reason: str = "rejected") -> None:
    await close_parked_checkpoint(
        FakeGraphGateway(checkpoint=agent), GraphTarget(), "t-close", reason=reason
    )


def _written(agent: Any) -> dict[str, str]:
    for values, _node in agent.updates:
        if isinstance(values, dict):
            return _texts(values["messages"])
    return {}


async def test_parked_before_tools_separates_asked_from_not_asked():
    agent = FakeCheckpointAgent(
        next=BEFORE_TOOLS,
        values={
            "messages": [
                _ai(
                    _call("c1", "execute", command="ls"),
                    _call("w1", "write_file", file_path="/a.txt", content="x"),
                )
            ]
        },
    )
    await _close(agent)
    assert _results(_written(agent)) == {
        "c1": ("asked", "rejected", True),
        "w1": ("not executed", "rejected", False),
    }


@pytest.mark.parametrize(
    "position",
    [
        ("tools",),
        ("tools", "tools"),
        ("somewhere",),
        # Only a park where every node is the approval node proves nothing ran.
        (*BEFORE_TOOLS, "tools"),
    ],
)
async def test_any_other_position_gets_the_cautious_sentence(position):
    agent = FakeCheckpointAgent(
        next=position,
        values={"messages": [_ai(_call("t1", "task", description="work"))]},
    )
    await _close(agent, "unanswered")
    assert _results(_written(agent)) == {"t1": ("did not finish", "unanswered", False)}


async def test_a_pause_without_a_position_gets_the_cautious_sentence():
    agent = FakeCheckpointAgent(
        next=(), values={"messages": [_ai(_call("c1", "execute", command="ls"))]}
    )
    agent.interrupts = (object(),)
    await _close(agent, "rejected")
    assert _results(_written(agent)) == {"c1": ("did not finish", "rejected", False)}


def test_every_reason_has_its_sentences():
    from typing import get_args

    from EvoScientist.backends import _ASKED_RESULT, _TURN_ENDED, ParkedCloseReason

    reasons = set(get_args(ParkedCloseReason))
    assert set(_ASKED_RESULT) == reasons
    assert set(_TURN_ENDED) == reasons


class _ParkedServerThreads(FakeLangGraphThreadsClient):
    """Applies state updates the way the server does, on the dict state it returns."""

    async def update_state(self, thread_id, values, *, as_node=None):
        self.state_updates.append((thread_id, values, as_node))
        state = self.states[thread_id]
        if as_node == "__end__":
            parked = list(state["next"]) not in ([], ["model"])
            self.states[thread_id] = {
                **state,
                "next": ["model"] if parked else [],
                "tasks": [],
                "interrupts": [],
            }
        elif isinstance(values, dict):
            sent = [
                {
                    "type": "tool",
                    "content": message.content,
                    "name": message.name,
                    "tool_call_id": message.tool_call_id,
                    "status": message.status,
                }
                for message in values["messages"]
            ]
            messages = [*state["values"]["messages"], *sent]
            self.states[thread_id] = {**state, "values": {"messages": messages}}
        return {"checkpoint": {"thread_id": thread_id}}


def _parked_server_state() -> dict:
    request = {
        "id": "i-1",
        "value": {"action_requests": [{"name": "execute", "args": {"command": "ls"}}]},
    }
    return {
        "next": list(BEFORE_TOOLS),
        "tasks": [{"name": BEFORE_TOOLS[0], "interrupts": [request]}],
        "interrupts": [request],
        "values": {
            "messages": [
                {"type": "human", "content": "go"},
                {
                    "type": "ai",
                    "content": "",
                    "tool_calls": [
                        _call("c1", "execute", command="ls"),
                        _call("w1", "write_file", file_path="/a.txt", content="x"),
                    ],
                },
            ]
        },
    }


def _server_gateway(threads) -> LangGraphServerGateway:
    return LangGraphServerGateway(
        LangGraphServerThreadStore(client=FakeLangGraphClient(threads))
    )


async def test_the_close_through_the_server_gateway_classifies_like_the_local_one():
    """The server returns dict state; the three writes and the sentences are the same."""
    threads = _ParkedServerThreads(
        threads=[{"thread_id": "t-srv"}], states={"t-srv": _parked_server_state()}
    )
    await close_parked_checkpoint(
        _server_gateway(threads), GraphTarget(), "t-srv", reason="rejected"
    )
    assert [node for _tid, _values, node in threads.state_updates] == [
        "__end__",
        BEFORE_TOOLS[0],
        "__end__",
    ]
    assert _results(_texts(threads.state_updates[1][1]["messages"])) == {
        "c1": ("asked", "rejected", True),
        "w1": ("not executed", "rejected", False),
    }
    assert threads.states["t-srv"]["next"] == []


async def test_the_close_through_the_server_gateway_answers_an_invalid_call():
    """A malformed call in the server's dict state is closed too (#509)."""
    state = _parked_server_state()
    state["values"]["messages"][-1]["invalid_tool_calls"] = [_invalid("bad-1")]
    threads = _ParkedServerThreads(
        threads=[{"thread_id": "t-srv"}], states={"t-srv": state}
    )
    await close_parked_checkpoint(
        _server_gateway(threads), GraphTarget(), "t-srv", reason="rejected"
    )
    assert _results(_texts(threads.state_updates[1][1]["messages"])) == {
        "c1": ("asked", "rejected", True),
        "w1": ("not executed", "rejected", False),
        "bad-1": ("not executed", "rejected", False),
    }
    assert threads.states["t-srv"]["next"] == []


async def test_a_server_that_refuses_the_write_fails_the_close_with_one_short_line(
    caplog,
):
    """A run still in flight on the server: ``update_state`` answers 409."""
    import httpx
    from langgraph_sdk.errors import ConflictError

    class _Busy(_ParkedServerThreads):
        async def update_state(self, thread_id, values, *, as_node=None):
            raise ConflictError(
                "Thread has in-flight runs\n" + "x" * 5000,
                response=httpx.Response(
                    409, request=httpx.Request("POST", "http://server/threads/t/state")
                ),
                body=None,
            )

    threads = _Busy(
        threads=[{"thread_id": "t-busy"}], states={"t-busy": _parked_server_state()}
    )
    with caplog.at_level(logging.DEBUG, logger="EvoScientist"):
        with pytest.raises(
            RuntimeError, match="Could not close parked HITL checkpoint"
        ):
            await close_parked_checkpoint(
                _server_gateway(threads), GraphTarget(), "t-busy", reason="rejected"
            )
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert len(warnings[0].getMessage()) < 400
    assert "\n" not in warnings[0].getMessage()
    assert warnings[0].exc_info is None
    assert threads.states["t-busy"]["next"] == list(BEFORE_TOOLS)


def _message_on_a_paused_thread(threads_cls):
    """A server gateway whose thread is paused at an approval, and its stream."""
    threads = threads_cls(
        threads=[{"thread_id": "t-msg", "metadata": {"graph_id": "EvoScientist"}}],
        states={"t-msg": _parked_server_state()},
        streams={"t-msg": FakeLangGraphThreadStream("t-msg")},
    )
    return _server_gateway(threads), threads


async def _send(gateway, message: str) -> list[dict]:
    async with asyncio.timeout(10):
        return [
            event
            async for event in gateway.stream_events(
                RunRequest(message=message, thread_id="t-msg")
            )
        ]


async def test_a_new_message_on_a_paused_server_thread_closes_the_pause_first():
    """The server would hand the message to the paused approval as its answer."""
    order: list[str] = []

    class _Recording(_ParkedServerThreads):
        async def update_state(self, thread_id, values, *, as_node=None):
            order.append(f"update {as_node}")
            return await super().update_state(thread_id, values, as_node=as_node)

    gateway, threads = _message_on_a_paused_thread(_Recording)
    run = threads.streams["t-msg"].run
    start = run.start

    async def recording_start(**kwargs):
        order.append("start")
        return await start(**kwargs)

    run.start = recording_start

    events = await _send(gateway, "never mind, say hi")

    assert order[-1:] == ["start"]
    assert order.count("start") == 1
    (closing,) = [
        values
        for _, values, _ in threads.state_updates
        if values and "messages" in values
    ]
    assert _results(_texts(closing["messages"])) == {
        "c1": ("asked", "unanswered", True),
        "w1": ("not executed", "unanswered", False),
    }
    (start,) = threads.streams["t-msg"].run.starts
    assert "never mind, say hi" in repr(start["input"])
    assert events[-1]["type"] == "done"


def _refusing_threads(status: str):
    import httpx
    from langgraph_sdk.errors import ConflictError

    class _Refusing(_ParkedServerThreads):
        async def update_state(self, thread_id, values, *, as_node=None):
            raise ConflictError(
                "Thread has in-flight runs",
                response=httpx.Response(
                    409, request=httpx.Request("POST", "http://server/threads/t/state")
                ),
                body=None,
            )

        async def get(self, thread_id):
            return {**await super().get(thread_id), "status": status}

    return _Refusing


@pytest.fixture
def instant_idle_polls(monkeypatch):
    """Poll a busy thread without delay; the default deadlines only catch a hang."""
    monkeypatch.setattr("EvoScientist.gateway.server._IDLE_POLL_SECONDS", 0)


@pytest.fixture
def short_idle_wait(monkeypatch):
    """Keep a wait that gives up off the wall clock."""
    monkeypatch.setattr("EvoScientist.backends.PAUSE_CLOSE_WAIT_SECONDS", 0.05)
    monkeypatch.setattr("EvoScientist.gateway.server._MESSAGE_WAIT_SECONDS", 0.05)
    monkeypatch.setattr("EvoScientist.gateway.server._IDLE_POLL_SECONDS", 0.01)


def _busy_for(polls: int, base=_ParkedServerThreads):
    """Threads whose status reads ``busy`` for the first *polls* reads; the
    pause is listed in the state only once the run has stopped, as the
    server does for a sub-agent's pause while its siblings still work."""

    class _BusyFor(base):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.status_reads = 0
            self.order: list[str] = []

        async def get(self, thread_id):
            self.status_reads += 1
            busy = self.status_reads <= polls
            self.order.append("busy" if busy else "idle")
            return {
                **await super().get(thread_id),
                "status": "busy" if busy else "idle",
            }

        async def get_state(self, thread_id):
            state = await super().get_state(thread_id)
            if self.status_reads <= polls:
                return {**state, "next": [], "tasks": [], "interrupts": []}
            return state

        async def update_state(self, thread_id, values, *, as_node=None):
            self.order.append("update")
            return await super().update_state(thread_id, values, as_node=as_node)

    return _BusyFor


async def test_the_close_waits_for_the_paused_run_to_stop(instant_idle_polls):
    """Right after ``done`` the paused run can still be in flight, and the
    server refuses state writes until it stops."""
    threads_cls = _busy_for(2)
    threads = threads_cls(
        threads=[{"thread_id": "t-srv"}], states={"t-srv": _parked_server_state()}
    )

    await close_parked_checkpoint(
        _server_gateway(threads), GraphTarget(), "t-srv", reason="rejected"
    )

    assert threads.order[:3] == ["busy", "busy", "idle"]
    assert "update" in threads.order[3:]
    assert "busy" not in threads.order[3:]
    assert threads.states["t-srv"]["next"] == []


async def test_the_close_gives_up_while_the_run_stays_in_flight(short_idle_wait):
    from EvoScientist.gateway import ThreadBusyError

    threads = _busy_for(10**6)(
        threads=[{"thread_id": "t-srv"}], states={"t-srv": _parked_server_state()}
    )

    with pytest.raises(ThreadBusyError):
        await close_parked_checkpoint(
            _server_gateway(threads), GraphTarget(), "t-srv", reason="rejected"
        )

    assert "update" not in threads.order


@pytest.mark.parametrize(
    ("busy_past_grace", "notices_expected"),
    [
        pytest.param(False, [], id="settling"),
        pytest.param(True, ["busy"], id="other-tasks"),
    ],
)
async def test_a_queued_close_waits_for_its_run_and_tells_a_busy_thread(
    busy_past_grace, notices_expected
):
    """No poll of the thread: the close runs behind the paused run on the
    server, and the turn waits for that run. A paused run reads busy for a
    moment while the server saves it: only a run still busy after the grace
    gets the notice."""
    gateway = FakeGraphGateway()
    gateway.idle = not busy_past_grace
    notices: list[str] = []

    async def on_busy() -> None:
        notices.append("busy")

    await close_parked_checkpoint(
        gateway,
        GraphTarget(),
        "t1",
        reason="unanswered",
        interrupt_ids=["i-1"],
        on_busy=on_busy,
        queued=True,
    )

    assert gateway.queued_closes == [("t1", "unanswered", ["i-1"])]
    assert gateway.joined_runs == ["close-1"]
    assert notices == notices_expected
    assert [timeout for _tid, timeout in gateway.idle_waits] == [
        REJECT_WAIT_NOTICE_GRACE_SECONDS
    ]


@pytest.mark.parametrize(
    ("status", "raises"),
    [("error", True), ("interrupted", False)],
    ids=["failed", "stopped"],
)
async def test_a_queued_close_fails_only_when_its_run_failed(status, raises):
    """A stop cancels the close run and closes the pause itself."""
    gateway = FakeGraphGateway()
    gateway.close_status = status

    async def close() -> None:
        await close_parked_checkpoint(
            gateway, GraphTarget(), "t1", reason="rejected", queued=True
        )

    if raises:
        with pytest.raises(RuntimeError, match="ended error"):
            await close()
    else:
        await close()


async def test_a_queued_close_on_the_local_backend_closes_at_once():
    from EvoScientist.gateway.local import LocalGraphGateway

    agent = FakeCheckpointAgent(
        next=BEFORE_TOOLS,
        values={"messages": [_ai(_call("c1", "execute", command="ls"))]},
    )

    async def close(**kwargs: Any) -> None:
        await close_parked_checkpoint(
            LocalGraphGateway(),
            GraphTarget(local_graph=agent),
            "t1",
            reason="rejected",
            queued=True,
            **kwargs,
        )

    # Nothing of the named pause is pending: the thread moved on.
    await close(interrupt_ids=["i-1"])
    assert agent.next == BEFORE_TOOLS
    assert len(agent.values["messages"]) == 1

    await close()
    assert agent.next == ()
    assert close_result(agent.values["messages"][-1].content) == (
        "asked",
        "rejected",
        True,
    )


async def test_the_server_queues_the_close_behind_the_paused_run_and_joins_it():
    """One run with no input, queued (``enqueue``) on the turn's assistant
    and folders; its status says how it ended."""
    from EvoScientist.backends import CLOSE_PAUSE_KEY
    from EvoScientist.langgraph_dev.assistants import launch_assistant_id

    threads = _ParkedServerThreads(
        threads=[{"thread_id": "t-srv"}], states={"t-srv": _parked_server_state()}
    )
    gateway = _server_gateway(threads)
    runs = gateway.thread_store.client.runs
    created: list[tuple] = []
    joined: list[tuple] = []

    async def create(thread_id, assistant_id, **kwargs):
        created.append((thread_id, assistant_id, kwargs))
        return {"run_id": "close-run", "status": "pending"}

    async def join(thread_id, run_id):
        joined.append((thread_id, run_id))
        return {}

    async def get(thread_id, run_id):
        return {"run_id": run_id, "status": "success"}

    runs.create, runs.join, runs.get = create, join, get
    target = GraphTarget(workspace_dir="/w", run_dir="/w/run")

    run_id = await gateway.queue_close(
        target, "t-srv", reason="rejected", interrupt_ids=("i-1",)
    )

    ((thread_id, assistant_id, kwargs),) = created
    assert (thread_id, run_id) == ("t-srv", "close-run")
    assert assistant_id == launch_assistant_id(target.graph_id, target.workspace_dir)
    assert kwargs == {
        "input": None,
        "config": {
            "configurable": {
                "workspace_dir": "/w",
                "run_dir": "/w/run",
                "__event_streaming_v2": True,
                CLOSE_PAUSE_KEY: {"reason": "rejected", "interrupt_ids": ["i-1"]},
            }
        },
        "multitask_strategy": "enqueue",
        "stream_resumable": True,
    }
    # Nothing is written from here: the run closes on the server.
    assert threads.state_updates == []
    assert await gateway.join_run(target, "t-srv", run_id) == "success"
    assert joined == [("t-srv", "close-run")]


@pytest.mark.parametrize(
    ("settles", "notices_expected"),
    [
        pytest.param(True, [], id="settling"),
        pytest.param(False, ["busy"], id="other-tasks"),
    ],
)
async def test_a_close_left_to_the_server_tells_only_a_thread_busy_past_the_grace(
    settles, notices_expected
):
    """The close is queued at once; the chat is told only when the thread
    is still busy after the grace, not while the paused run is being saved
    or a close with nothing to wait for runs."""
    order: list[Any] = []

    class _Gateway(FakeGraphGateway):
        async def queue_close(self, *args, **kwargs):
            order.append("queued")
            return await super().queue_close(*args, **kwargs)

        async def wait_until_idle(self, target, thread_id, *, timeout):
            order.append(("wait", timeout))
            return settles and timeout > 0

    notices: list[str] = []

    async def on_busy() -> None:
        notices.append("busy")

    await queue_pause_close(
        _Gateway(), GraphTarget(), "t1", reason="rejected", on_busy=on_busy
    )

    assert order == ["queued", ("wait", REJECT_WAIT_NOTICE_GRACE_SECONDS)]
    assert notices == notices_expected


async def test_a_stop_whose_cancel_fails_is_logged_not_raised(caplog):
    agent = FakeCheckpointAgent(
        next=BEFORE_TOOLS,
        values={"messages": [_ai(_call("c1", "execute", command="ls"))]},
    )
    gateway = FakeGraphGateway(checkpoint=agent)
    gateway.idle = False

    async def _failing_cancel(_target, _thread_id):
        raise RuntimeError("server down")

    gateway.cancel = _failing_cancel
    with caplog.at_level(logging.WARNING, logger="EvoScientist"):
        assert await close_stopped_pause(gateway, GraphTarget(), "t1") is False

    assert len(caplog.records) == 1
    assert agent.updates == []


def _running_threads(threads_cls, state: dict):
    """Server threads with one run in flight on ``t-srv``."""
    stream = FakeLangGraphThreadStream("t-srv")
    stream.run.status = "running"
    stream.run._add_run(None)
    return threads_cls(
        threads=[{"thread_id": "t-srv", "status": "idle"}],
        states={"t-srv": state},
        streams={"t-srv": stream},
    )


# ``cancel``'s deadline when a test shortens it.
_SHORT_CANCEL_SECONDS = 0.5


class _SlowWrites(_ParkedServerThreads):
    """Each state write takes longer than ``cancel``'s shortened deadline."""

    async def update_state(self, thread_id, values, *, as_node=None):
        await asyncio.sleep(_SHORT_CANCEL_SECONDS + 0.1)
        return await super().update_state(thread_id, values, as_node=as_node)


@pytest.mark.parametrize(
    "writes",
    [
        pytest.param(_ParkedServerThreads, id="quick-close"),
        # The close runs after the deadline: a slow one is not cut part way.
        pytest.param(_SlowWrites, id="close-past-the-deadline"),
    ],
)
async def test_cancel_stops_the_runs_waits_and_closes_the_pause(
    instant_idle_polls, monkeypatch, writes
):
    if writes is _SlowWrites:
        monkeypatch.setattr(
            "EvoScientist.gateway.server._CANCEL_SECONDS", _SHORT_CANCEL_SECONDS
        )
    threads = _running_threads(_busy_for(2, base=writes), _parked_server_state())
    gateway = _server_gateway(threads)

    assert await gateway.cancel(GraphTarget(), "t-srv") is True

    assert gateway.thread_store.client.runs.cancelled == [("t-srv", ["run-1"])]
    assert threads.order[:3] == ["busy", "busy", "idle"]
    assert _results(_texts(threads.state_updates[1][1]["messages"])) == {
        "c1": ("asked", "stopped", True),
        "w1": ("not executed", "stopped", False),
    }
    assert threads.states["t-srv"]["next"] == []


async def test_cancel_closes_a_call_a_run_left_without_a_result():
    """A run stopped mid-step with no pause leaves ``next`` and a dangling call."""
    state = {
        "next": ["tools"],
        "tasks": [{"name": "tools", "interrupts": []}],
        "interrupts": [],
        "values": {
            "messages": [
                {"type": "human", "content": "go"},
                {
                    "type": "ai",
                    "content": "",
                    "tool_calls": [_call("t1", "task", description="work")],
                },
            ]
        },
    }
    threads = _running_threads(_ParkedServerThreads, state)
    gateway = _server_gateway(threads)

    await gateway.cancel(GraphTarget(), "t-srv")

    assert gateway.thread_store.client.runs.cancelled == [("t-srv", ["run-1"])]
    assert _results(_texts(threads.state_updates[1][1]["messages"])) == {
        "t1": ("did not finish", "stopped", False),
    }
    assert threads.states["t-srv"]["next"] == []


async def test_cancel_on_a_thread_with_nothing_pending_closes_nothing():
    state = {
        "next": [],
        "tasks": [],
        "interrupts": [],
        "values": {"messages": [{"type": "human", "content": "go"}]},
    }
    threads = _ParkedServerThreads(
        threads=[{"thread_id": "t-srv", "status": "idle"}], states={"t-srv": state}
    )
    gateway = _server_gateway(threads)

    await gateway.cancel(GraphTarget(), "t-srv")

    assert gateway.thread_store.client.runs.cancelled == []
    assert threads.state_updates == []


async def test_cancel_leaves_the_pause_when_the_run_does_not_stop_in_time(
    short_idle_wait, monkeypatch, caplog
):
    """The Rich CLI gives a stop 5 s; the next message closes what is left."""
    monkeypatch.setattr("EvoScientist.gateway.server._CANCEL_SECONDS", 0.05)
    threads = _running_threads(_busy_for(10**6), _parked_server_state())

    with caplog.at_level(logging.WARNING, logger="EvoScientist"):
        assert await _server_gateway(threads).cancel(GraphTarget(), "t-srv") is False

    assert "update" not in threads.order
    assert any(r.levelno == logging.WARNING for r in caplog.records)


async def test_failed_status_read_does_not_confirm_a_stop():
    from EvoScientist.backends import stop_thread_runs

    class _Offline(_ParkedServerThreads):
        async def get(self, thread_id):
            raise OSError("connection lost")

    threads = _running_threads(_Offline, _parked_server_state())
    assert not await stop_thread_runs(_server_gateway(threads), GraphTarget(), "t-srv")
    assert threads.state_updates == []


async def test_a_new_message_waits_for_a_busy_run_before_looking_for_a_pause(
    instant_idle_polls,
):
    """A sub-agent's pause is listed only once its siblings have finished."""
    gateway, threads = _message_on_a_paused_thread(_busy_for(2))

    await _send(gateway, "never mind")

    assert threads.order[:3] == ["busy", "busy", "idle"]
    assert "update" in threads.order
    (start,) = threads.streams["t-msg"].run.starts
    assert "never mind" in repr(start["input"])


async def test_a_new_message_is_refused_while_the_paused_run_stays_busy(
    short_idle_wait,
):
    gateway, threads = _message_on_a_paused_thread(_refusing_threads("busy"))
    events: list[dict] = []

    async def collect() -> None:
        async for event in gateway.stream_events(
            RunRequest(message="never mind", thread_id="t-msg")
        ):
            events.append(event)

    from EvoScientist.gateway import ThreadBusyError

    with pytest.raises(ThreadBusyError):
        await collect()

    assert [event["type"] for event in events] == ["error"]
    assert threads.streams["t-msg"].run.starts == []


async def test_a_new_message_is_refused_when_an_idle_pause_cannot_be_closed():
    """Sent anyway, the message would become the pause's answer."""
    from EvoScientist.gateway import PauseNotClosedError

    gateway, threads = _message_on_a_paused_thread(_refusing_threads("interrupted"))
    events: list[dict] = []

    async def collect() -> None:
        async for event in gateway.stream_events(
            RunRequest(message="never mind", thread_id="t-msg")
        ):
            events.append(event)

    with pytest.raises(PauseNotClosedError):
        await collect()

    assert [event["type"] for event in events] == ["error"]
    assert threads.streams["t-msg"].run.starts == []


# -- completeness ----------------------------------------------------------------


class _LosesTheResults(FakeCheckpointAgent):
    """The write of the results reports success but nothing lands."""

    async def aupdate_state(self, _config, values, as_node=None):
        if isinstance(values, dict):
            self.updates.append((values, as_node))
            return
        await super().aupdate_state(_config, values, as_node)


async def test_a_close_whose_results_did_not_land_fails():
    agent = _LosesTheResults(
        next=BEFORE_TOOLS,
        values={"messages": [_ai(_call("c1", "execute", command="ls"))]},
    )
    with pytest.raises(RuntimeError, match="Could not close parked HITL checkpoint"):
        await _close(agent)


async def test_a_half_closed_thread_is_reported_not_called_clean():
    """Nothing is pending, yet a call has no result: an earlier close stopped half-way."""
    agent = FakeCheckpointAgent(
        next=(), values={"messages": [_ai(_call("c1", "execute", command="ls"))]}
    )
    with pytest.raises(RuntimeError, match="Could not close parked HITL checkpoint"):
        await _close(agent)
    assert agent.updates == []


async def test_crash_recovery_does_not_apply_the_close_checks(caplog):
    """Only a close reports a call left without a result; recovery after a
    crash answers as before."""
    from EvoScientist.stream.events import _recover_interrupted_graph_state

    config = {"configurable": {"thread_id": "t1"}}
    messages = [_ai(_call("c1", "execute", command="ls"))]
    clean = FakeCheckpointAgent(next=(), values={"messages": list(messages)})
    crashed = _LosesTheResults(next=("tools",), values={"messages": list(messages)})
    crashed.interrupts = ()
    with caplog.at_level(logging.WARNING, logger="EvoScientist"):
        assert await _recover_interrupted_graph_state(clean, config) is True
        assert await _recover_interrupted_graph_state(crashed, config) is True
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert clean.updates == []


async def test_messages_that_cannot_be_read_are_not_proof_of_a_clean_close():
    agent = FakeCheckpointAgent(next=(), values={"messages": [object()]})
    with pytest.raises(RuntimeError, match="Could not close parked HITL checkpoint"):
        await _close(agent)


async def test_a_closed_thread_can_be_closed_again_without_writes():
    agent = FakeCheckpointAgent(
        next=(),
        values={
            "messages": [
                _ai(_call("c1", "execute", command="ls")),
                ToolMessage(content="done", name="execute", tool_call_id="c1"),
            ]
        },
    )
    await _close(agent)
    assert agent.updates == []


async def test_an_invalid_call_without_an_id_does_not_fail_a_healthy_close():
    agent = FakeCheckpointAgent(
        next=BEFORE_TOOLS,
        values={
            "messages": [
                _ai(_call("c1", "execute", command="ls"), invalid=(_invalid(None),))
            ]
        },
    )
    await _close(agent)
    assert list(_written(agent)) == ["c1"]


async def test_a_failing_close_logs_one_short_line(caplog):
    agent = FakeCheckpointAgent(
        next=BEFORE_TOOLS,
        values={"messages": [_ai(_call("c1", "execute", command="ls"))]},
        update_error=RuntimeError("409 conflict\nrun kwargs:\n" + "x" * 5000),
    )
    with caplog.at_level(logging.DEBUG, logger="EvoScientist"):
        with pytest.raises(RuntimeError):
            await _close(agent)
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert len(warnings[0].getMessage()) < 400
    assert "\n" not in warnings[0].getMessage()
    assert warnings[0].exc_info is None


class _NeverClears(FakeCheckpointAgent):
    """Accepts every write and stays parked, with a task that prints at length."""

    async def aupdate_state(self, _config, values, as_node=None):
        self.updates.append((values, as_node))


async def test_a_thread_that_stays_stuck_is_reported_in_one_short_line(caplog):
    agent = _NeverClears(
        next=BEFORE_TOOLS,
        values={"messages": [_ai(_call("c1", "execute", command="ls"))]},
    )
    # No ``next``, so the position is read from the task, which prints at length.
    agent.next = ()
    agent.tasks = (
        SimpleNamespace(name="tools", interrupts=(), payload="line\n" + "y" * 5000),
    )
    with caplog.at_level(logging.DEBUG, logger="EvoScientist"):
        with pytest.raises(RuntimeError, match="Could not close parked HITL"):
            await _close(agent)
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert len(warnings[0].getMessage()) < 400
    assert "\n" not in warnings[0].getMessage()


async def test_crash_recovery_keeps_its_full_stuck_report(caplog):
    """Only the close shortens the line; recovery after a crash reports as before."""
    from EvoScientist.stream.events import _recover_interrupted_graph_state

    agent = _NeverClears(
        next=BEFORE_TOOLS,
        values={"messages": [_ai(_call("c1", "execute", command="ls"))]},
    )
    agent.next = ()
    agent.tasks = (
        SimpleNamespace(name="tools", interrupts=(), payload="line\n" + "y" * 5000),
    )
    agent.interrupts = ()  # a crash, not a pause: recovery acts on it
    with caplog.at_level(logging.WARNING, logger="EvoScientist"):
        ok = await _recover_interrupted_graph_state(
            agent, {"configurable": {"thread_id": "t1"}}
        )
    assert ok is False
    (warning,) = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warning.getMessage()) > 5000


async def test_a_cancelled_close_says_so_once(caplog):
    """A cancellation is not an error the close reports on its own."""
    agent = FakeCheckpointAgent(
        next=BEFORE_TOOLS,
        values={"messages": [_ai(_call("c1", "execute", command="ls"))]},
        update_error=asyncio.CancelledError(),
    )
    with caplog.at_level(logging.DEBUG, logger="EvoScientist"):
        with pytest.raises(asyncio.CancelledError):
            await _close(agent)
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "was cancelled before it finished" in warnings[0].getMessage()
    assert warnings[0].exc_info is None


async def test_a_cancelled_crash_recovery_logs_nothing(caplog):
    from EvoScientist.stream.events import _recover_interrupted_graph_state

    agent = FakeCheckpointAgent(
        next=("tools",),
        values={"messages": [_ai(_call("c1", "execute", command="ls"))]},
        update_error=asyncio.CancelledError(),
    )
    agent.interrupts = ()
    with caplog.at_level(logging.WARNING, logger="EvoScientist"):
        with pytest.raises(asyncio.CancelledError):
            await _recover_interrupted_graph_state(
                agent, {"configurable": {"thread_id": "t1"}}
            )
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize(
    "detail",
    ["Thread is already running a task.", "409: Conflict"],
    ids=["known wording", "other wording"],
)
async def test_a_new_message_never_queues_behind_a_busy_run(detail):
    """The run starts with the ``reject`` strategy: the server refuses a busy
    thread instead of queueing the message behind a run that may pause. Any
    409 is that refusal, whatever its wording."""
    from EvoScientist.gateway import ThreadBusyError

    threads = FakeLangGraphThreadsClient(
        threads=[{"thread_id": "t-msg"}],
        states={"t-msg": {"values": {}}},
        streams={"t-msg": FakeLangGraphThreadStream("t-msg")},
    )
    run = threads.streams["t-msg"].run
    run.start_reply = {
        "type": "error",
        "id": 1,
        "error": "conflict",
        "message": detail,
    }
    events: list[dict] = []

    async def collect() -> None:
        async for event in _server_gateway(threads).stream_events(
            RunRequest(message="hi", thread_id="t-msg")
        ):
            events.append(event)

    with pytest.raises(ThreadBusyError):
        await collect()

    assert run.start_strategies == ["reject"]
    assert run.starts == []
    assert [event["type"] for event in events] == ["error"]
