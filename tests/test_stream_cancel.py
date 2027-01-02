"""Tests for channel-initiated stream cancellation."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from EvoScientist.backends import STOP_UNCONFIRMED, CustomSandboxBackend
from EvoScientist.cancellation import current_cancel_event
from EvoScientist.runtime import AsyncRuntime
from EvoScientist.stream import display as display_mod
from tests.fakes.common import FakeGraphGateway

# ---------------------------------------------------------------------------
# 1. _consume breaks on cancel event
# ---------------------------------------------------------------------------


def test_consume_breaks_on_cancel_event():
    """After set(), ``_consume`` should stop pulling events and mark
    ``state.response_text`` with the ``[Stopped.]`` suffix."""
    seen_events: list[int] = []
    cancel_scope = "scope:consume"

    async def _fake_stream(_request):
        for i in range(100):
            if i == 3:
                # Set during iteration — next loop iter should bail.
                display_mod.request_stream_cancel(cancel_scope)
            seen_events.append(i)
            yield {"type": "text", "content": f"chunk-{i}"}

    result = display_mod._run_streaming(
        agent=MagicMock(),
        message="hello",
        thread_id="t1",
        show_thinking=False,
        interactive=True,
        cancel_scope=cancel_scope,
        gateway=FakeGraphGateway(stream=_fake_stream),
    )

    # We set the flag during event index 3; the cancel check runs at the
    # top of the NEXT iteration (index 4), so indices 0-3 are pulled from
    # the generator before exit.
    assert len(seen_events) <= 5
    assert "[Stopped.]" in result


def test_cancel_interrupts_stalled_stream_and_closes_it_in_consumer_task():
    """Cancellation must not wait for a stalled gateway to yield again."""
    cancel_scope = "scope:stalled"
    stream_started = threading.Event()
    stream_closed = threading.Event()
    tasks: dict[str, asyncio.Task[object] | None] = {}
    result: dict[str, str] = {}

    async def _stalled_stream(_request):
        tasks["consumer"] = asyncio.current_task()
        stream_started.set()
        try:
            await asyncio.Event().wait()
            if False:
                yield {}
        finally:
            tasks["closer"] = asyncio.current_task()
            stream_closed.set()

    def _run() -> None:
        result["response"] = display_mod._run_streaming(
            agent=MagicMock(),
            message="hello",
            thread_id="t1",
            show_thinking=False,
            interactive=True,
            cancel_scope=cancel_scope,
            gateway=FakeGraphGateway(stream=_stalled_stream),
        )

    worker = threading.Thread(target=_run)
    worker.start()
    assert stream_started.wait(2)

    display_mod.request_stream_cancel(cancel_scope)
    worker.join(2)

    assert not worker.is_alive()
    assert stream_closed.is_set()
    assert tasks["closer"] is tasks["consumer"]
    assert result["response"] == "[Stopped.]"


@pytest.mark.parametrize("unsettled", [False, True])
def test_stopped_stream_warns_the_terminal_and_chat(monkeypatch, unsettled):
    from concurrent.futures import ThreadPoolExecutor

    started = threading.Event()
    printed = []
    monkeypatch.setattr(
        display_mod.console, "print", lambda text, **kw: printed.append(str(text))
    )

    publish = MagicMock()
    monkeypatch.setattr("EvoScientist.cli.channel.publish_to_channel_origin", publish)

    async def stream(request):
        started.set()
        try:
            await asyncio.Event().wait()
            yield {}
        finally:
            if unsettled:
                await asyncio.Event().wait()
            request.on_stop_unconfirmed()

    with (
        AsyncRuntime(cancellation_timeout=0 if unsettled else 2) as runtime,
        ThreadPoolExecutor(1) as pool,
    ):
        worker = pool.submit(
            display_mod._run_streaming,
            None,
            "hello",
            "t1",
            False,
            True,
            runtime=runtime,
            gateway=FakeGraphGateway(stream=stream),
            hitl_outcome_fn=MagicMock(),
            cancel_scope="unsettled",
        )
        assert started.wait(2)
        display_mod.request_stream_cancel("unsettled")
        worker.result(timeout=2)
        assert sum("may still be running" in line for line in printed) == 1
        publish.assert_called_once_with("t1", STOP_UNCONFIRMED)


def test_cancelled_stream_does_not_repaint_final_live_frame():
    """Late stream cleanup must not overwrite a newer frontend frame."""
    live = MagicMock()
    handle = display_mod.RuntimeHandle()
    handle.cancel()

    display_mod._update_final_live_frame(live, object(), handle)

    live.update.assert_not_called()
    live.refresh.assert_not_called()


def test_a_stop_after_the_ignored_count_cancels_at_registration():
    scope = "scope:close"
    display_mod.request_stream_cancel(scope)
    seen = display_mod._stream_cancel_request_count(scope)
    display_mod.request_stream_cancel(scope)
    handle = display_mod.RuntimeHandle()
    display_mod._register_stream_cancel_handle(scope, handle, ignored_request=seen)
    assert handle.cancelled()


def test_cancel_unwinds_hitl_prompt_and_renderer(monkeypatch):
    """The real Rich HITL branch must release its prompt before returning."""
    cancel_scope = "scope:hitl-questionary"
    started = threading.Event()
    closed = threading.Event()
    result: dict[str, str] = {}

    class _BlockingQuestion:
        async def ask_async(self):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()

        def ask(self):  # pragma: no cover - the owned path must use ask_async
            raise AssertionError("blocking questionary.ask() was used")

    monkeypatch.setitem(
        sys.modules,
        "questionary",
        SimpleNamespace(select=lambda *_args, **_kwargs: _BlockingQuestion()),
    )
    monkeypatch.setattr(
        "EvoScientist.EvoScientist._ensure_config",
        lambda: SimpleNamespace(
            auto_approve=False, dangerous_mode=False, shell_allow_list=""
        ),
    )

    async def _empty_stream(_request):
        if False:
            yield {}

    state = display_mod.StreamState()
    state.response_text = "Partial answer"
    state.pending_interrupt = {
        "action_requests": [{"name": "execute", "args": {"command": "echo hi"}}]
    }

    def _run(runtime: AsyncRuntime) -> None:
        result["response"] = display_mod._run_streaming(
            agent=MagicMock(),
            message="hello",
            thread_id="t1",
            show_thinking=False,
            interactive=True,
            cancel_scope=cancel_scope,
            _state=state,
            gateway=FakeGraphGateway(stream=_empty_stream),
            runtime=runtime,
        )

    with AsyncRuntime(thread_name="test-hitl-runtime") as runtime:
        worker = threading.Thread(target=_run, args=(runtime,))
        worker.start()
        assert started.wait(2)

        display_mod.request_stream_cancel(cancel_scope)
        worker.join(2)

    assert not worker.is_alive()
    assert closed.is_set()
    assert result["response"] == "Partial answer\n[Stopped.]"


def test_cancel_terminates_active_shell_process_tree(tmp_path):
    """A cancelled turn must not leave delayed shell side effects running."""
    cancel_scope = "scope:shell"
    backend = CustomSandboxBackend(root_dir=str(tmp_path), virtual_mode=True)
    started = tmp_path / "started.txt"
    forbidden = tmp_path / "forbidden.txt"
    result: dict[str, object] = {}

    if sys.platform == "win32":
        command = (
            "echo started> started.txt & "
            "ping -n 11 127.0.0.1 > nul & "
            "echo late> forbidden.txt"
        )
    else:
        command = "printf started > started.txt; sleep 10; printf late > forbidden.txt"

    def _execute() -> None:
        # The stop also ends the wait for this thread.
        result["response"] = backend.execute(command)

    async def _events():
        await asyncio.to_thread(_execute)
        if False:
            yield {}

    async def _consume() -> None:
        async for _ in display_mod.iter_with_stream_cancel(_events(), cancel_scope):
            pass

    worker = threading.Thread(target=lambda: asyncio.run(_consume()))
    worker.start()

    # The shell creates the file before it writes to it, so wait for the text,
    # not for the file.
    def _started() -> bool:
        try:
            return started.read_text().strip() == "started"
        except OSError:
            return False

    deadline = time.monotonic() + 3
    while not _started() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert started.read_text().strip() == "started"

    display_mod.request_stream_cancel(cancel_scope)
    worker.join(3)

    assert not worker.is_alive()
    assert result["response"].exit_code == 130
    assert not forbidden.exists()


async def test_stream_cancel_binding_can_close_in_different_task_context():
    """No ContextVar token may survive across an async-generator yield."""
    closed = False

    async def _events():
        nonlocal closed
        try:
            yield {"type": "text", "content": "one"}
            await asyncio.Event().wait()
        finally:
            closed = True

    wrapped = display_mod.iter_with_stream_cancel(_events(), "scope:cross-context")
    async for _ in wrapped:
        break

    assert current_cancel_event() is None
    await asyncio.create_task(wrapped.aclose())

    assert closed is True
    assert current_cancel_event() is None


async def test_a_stop_from_another_thread_ends_the_wait_for_the_next_event():
    """The wait ends in the turn's own task, which itself is not cancelled."""
    scope = "scope:waiting"
    closed_in: list[asyncio.Task | None] = []
    seen: list[int] = []

    async def _events():
        try:
            yield 1
            threading.Timer(0.05, display_mod.request_stream_cancel, [scope]).start()
            await asyncio.Event().wait()
        finally:
            closed_in.append(asyncio.current_task())

    task = asyncio.current_task()
    assert task is not None
    try:
        async with asyncio.timeout(5) as limit:
            async for event in display_mod.iter_with_stream_cancel(_events(), scope):
                seen.append(event)
        # The stop itself woke the loop, not the timeout.
        assert asyncio.get_running_loop().time() < limit.when()
        assert seen == [1]
        assert closed_in == [task]
        assert task.cancelling() == 0
        assert scope not in display_mod._stream_cancel_handles
    finally:
        display_mod.discard_stream_cancel(scope)


async def test_a_stop_while_an_event_is_handled_ends_the_next_wait():
    scope = "scope:busy"

    async def _events():
        yield 1
        await asyncio.Event().wait()

    try:
        async with asyncio.timeout(2):
            async for _ in display_mod.iter_with_stream_cancel(_events(), scope):
                display_mod.request_stream_cancel(scope)
                await asyncio.sleep(0.01)  # The wake finds nobody waiting.
    finally:
        display_mod.discard_stream_cancel(scope)


async def test_a_stop_that_meets_a_timeout_in_the_source_ends_the_wait():
    scope = "scope:timeout"

    async def _events():
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(0):
                # The timeout cancels the task just before the stop looks at it.
                display_mod.request_stream_cancel(scope)
                await asyncio.Event().wait()
        await asyncio.Event().wait()
        yield 1

    try:
        async with asyncio.timeout(2):
            async for _ in display_mod.iter_with_stream_cancel(_events(), scope):
                pass
    finally:
        display_mod.discard_stream_cancel(scope)


@pytest.mark.parametrize("order", ["together", "ctrl_c_first", "stop_first"])
async def test_ctrl_c_with_a_stop_still_cancels_the_turn(order):
    """Ctrl+C requests a stop and cancels the task: the cancel is not swallowed."""
    scope = "scope:ctrl-c"
    waiting = asyncio.Event()
    cleaned_up = False

    async def _events():
        nonlocal cleaned_up
        try:
            waiting.set()
            await asyncio.Event().wait()
            yield 1
        finally:
            await asyncio.sleep(0.15)  # Longer than a stop waits to look again.
            cleaned_up = True

    async def _turn() -> None:
        async for _ in display_mod.iter_with_stream_cancel(_events(), scope):
            pass

    turn = asyncio.create_task(_turn())
    try:
        await waiting.wait()
        if order == "ctrl_c_first":
            turn.cancel()
            await asyncio.sleep(0.01)  # The cleanup is already running.
            display_mod.request_stream_cancel(scope)
        else:
            display_mod.request_stream_cancel(scope)
            if order == "stop_first":
                await asyncio.sleep(0.01)
            turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        # Only a Ctrl+C can cut the cleanup, never the stop.
        assert cleaned_up is (order != "stop_first")
    finally:
        display_mod.discard_stream_cancel(scope)


# ---------------------------------------------------------------------------
# 2. fresh _run_streaming clears stale set event
# ---------------------------------------------------------------------------


def test_run_streaming_short_circuits_when_scope_already_cancelled():
    """A queued request that is cancelled before start should stop immediately."""
    seen_event = False
    cancel_scope = "scope:queued"

    async def _fake_stream(_request):
        nonlocal seen_event
        seen_event = True
        yield {"type": "text", "content": "ok"}

    display_mod.request_stream_cancel(cancel_scope)

    result = display_mod._run_streaming(
        agent=MagicMock(),
        message="hello",
        thread_id="t1",
        show_thinking=False,
        interactive=True,
        cancel_scope=cancel_scope,
        gateway=FakeGraphGateway(stream=_fake_stream),
    )

    assert result == "[Stopped.]"
    assert seen_event is False
    assert not display_mod.is_stream_cancel_requested(cancel_scope)


def test_run_streaming_ignores_other_scope_cancel():
    """Cancelling one scope must not bleed into a different stream."""
    display_mod.request_stream_cancel("scope:other")

    async def _fake_stream(_request):
        yield {"type": "text", "content": "ok"}

    result = display_mod._run_streaming(
        agent=MagicMock(),
        message="hello",
        thread_id="t1",
        show_thinking=False,
        interactive=True,
        cancel_scope="scope:self",
        gateway=FakeGraphGateway(stream=_fake_stream),
    )

    assert "[Stopped.]" not in result


# ---------------------------------------------------------------------------
# 3. pending approval/ask_user branches short-circuit when stop is requested
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pending", "value", "prompt_kw", "closed_as"),
    [
        (
            "pending_interrupt",
            {"action_requests": [{"name": "execute", "args": {"command": "echo hi"}}]},
            "hitl_prompt_fn",
            ["rejected"],
        ),
        (
            "pending_ask_user",
            {"type": "ask_user", "questions": [{"question": "Which dataset?"}]},
            "ask_user_prompt_fn",
            ["stopped"],
        ),
    ],
    ids=["approval", "ask_user"],
)
def test_run_streaming_pending_interrupt_short_circuits_on_cancel(
    monkeypatch, pending, value, prompt_kw, closed_as
):
    """A stop that lands while the stream parks on a pause skips its prompt."""
    import EvoScientist.backends as backends_mod

    closed: list[str] = []

    async def _close(_gateway, _target, _thread_id, *, reason, wait_seconds=None):
        closed.append(reason)

    monkeypatch.setattr(backends_mod, "close_parked_checkpoint", _close)

    async def _stream_stopped_at_the_pause(_request):
        display_mod.request_stream_cancel("scope:hitl")
        if False:
            yield {}

    state = display_mod.StreamState()
    state.response_text = "Partial answer"
    setattr(state, pending, value)

    prompted = []

    result = display_mod._run_streaming(
        agent=MagicMock(),
        message="hello",
        thread_id="t1",
        show_thinking=False,
        interactive=True,
        cancel_scope="scope:hitl",
        _state=state,
        gateway=FakeGraphGateway(stream=_stream_stopped_at_the_pause),
        **{prompt_kw: lambda *_args: prompted.append(_args)},
    )

    assert result == "Partial answer\n[Stopped.]"
    assert prompted == []
    assert closed == closed_as
