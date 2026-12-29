"""Turns the TUI's queue poll starts on its own (channel messages, background
task notifications) take the app only if it is still free when they start.

The poll runs on its timer and schedules the turn as a callback on the app's
message pump, so input handled in between can take the app first. These tests
call the poll themselves, as the timer would, and count the runs that are going
at once."""

from __future__ import annotations

import asyncio
import queue
import random
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("textual")

from EvoScientist.cli import async_notifier
from EvoScientist.cli import channel as channel_mod
from EvoScientist.cli import tui_interactive as tui_mod
from EvoScientist.cli.async_notifier import (
    AsyncTaskNotification,
    drain_notifications,
    enqueue_task_notification,
    has_pending_notifications,
)
from EvoScientist.cli.channel import (
    ChannelMessage,
    _message_queue,
    _register_channel_request,
)
from EvoScientist.commands import manager as cmd_manager
from EvoScientist.commands.base import CommandContext
from EvoScientist.config import EvoScientistConfig
from EvoScientist.gateway import GraphTarget
from EvoScientist.paths import SessionDirs
from EvoScientist.stream import display as display_mod
from tests.fakes.common import BusLoopThread, FakeGraphGateway, FakeThreadStore
from tests.fakes.tui import (
    NoHistory,
    capture_app,
    finish_turns,
    prepare_app,
    submit,
    system_lines,
)

NOTICE = "notice"


def _label(message: str) -> str:
    return NOTICE if message.startswith("[Async tasks update]") else message


class _Runs:
    """A fake gateway whose runs each wait until the test finishes them. It
    records the runs in the order they started and the most that were ever
    going at once."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.running: list[tuple[str, asyncio.Event]] = []
        self.peak = 0
        self.free = False  # once set, a run finishes as soon as it starts
        outer = self

        class _Gateway(FakeGraphGateway):
            async def stream_events(self, request):
                self.requests.append(request)
                entry = (_label(str(request.message)), asyncio.Event())
                outer.started.append(entry[0])
                outer.running.append(entry)
                outer.peak = max(outer.peak, len(outer.running))
                try:
                    if not outer.free:
                        await entry[1].wait()
                    yield {"type": "text", "content": "ok"}
                    yield {"type": "done", "response": "ok"}
                finally:
                    outer.running.remove(entry)

        self.gateway = _Gateway(thread_store=FakeThreadStore(messages=[]))

    def finish(self, name: str | None = None) -> None:
        """Let the oldest running run (named *name*, if given) finish."""
        for entry_name, done in self.running:
            if name is None or entry_name == name:
                done.set()
                return

    def finish_all(self) -> None:
        self.free = True
        for _, done in self.running:
            done.set()


def _empty_queues() -> None:
    while True:
        try:
            _message_queue.get_nowait()
        except queue.Empty:
            break
    drain_notifications()


@pytest.fixture(autouse=True)
def _fresh_queues(monkeypatch):
    """The channel and notification queues are module-wide."""
    _empty_queues()
    monkeypatch.setattr(async_notifier, "_reader_enqueued_task_ids", set())
    monkeypatch.setattr(async_notifier, "_reader_released_task_ids", set())
    monkeypatch.setattr(async_notifier, "_idle_reader_active_seen", {})
    monkeypatch.setattr(channel_mod, "_thread_channel_origins", {})
    monkeypatch.setattr(channel_mod, "_channel_requests", {})
    monkeypatch.setattr(channel_mod, "_session_requests", {})
    monkeypatch.setattr(channel_mod, "_cancelled_channel_messages", set())
    yield
    _empty_queues()
    display_mod.discard_stream_cancel()


async def _app(monkeypatch, workspace):
    app = await capture_app(monkeypatch, workspace)
    # These tests drive queue polling themselves.
    app._channel_timer = MagicMock()
    app._start_channels = AsyncMock()
    return app


def _wire(app, workspace, runs: _Runs) -> None:
    app._dirs = SessionDirs(workspace)
    app._runtime_gateways = SimpleNamespace(graph_gateway=runs.gateway)
    app._agent_loader.adopt(object())
    app._await_agent_ready = AsyncMock(return_value=object())
    app._history_suggester = NoHistory()


def _channel_message(content: str) -> None:
    msg = ChannelMessage(
        msg_id=f"id-{content}",
        content=content,
        sender="u1",
        channel_type="imessage",
        metadata={},
        channel_ref=None,
        bus_ref=None,
        chat_id="chat-a",
        message_id=f"ts-{content}",
    )
    _register_channel_request(msg)
    _message_queue.put(msg)


def _notification(app, task_id: str) -> None:
    enqueue_task_notification(
        AsyncTaskNotification(
            task_id=task_id,
            agent_name="worker",
            status="success",
            received_at="2026-10-18T00:00:00Z",
            origin_cli_thread_id=app._conversation_tid,
        )
    )


async def _discover_completed_run(app, gateway):
    gateway.state_values["async_tasks"] = {
        "task-1": {"status": "running", "run_id": "run-1", "agent_name": "worker"}
    }
    gateway.run_statuses["run-1"] = "success"
    await async_notifier.enqueue_completions_from_state(
        gateway, GraphTarget(), app._conversation_tid
    )


def _idle(app, runs: _Runs) -> bool:
    return (
        not app._busy
        and app._run_task is None
        and not app._queued_messages
        and not app._notification_consuming
        and not runs.running
        and _message_queue.empty()
        and app._held_channel_msg is None
        and not app._channel_turn_scheduled
        and not has_pending_notifications(app._conversation_tid)
    )


async def _until(condition, *, seconds: float = 10.0) -> None:
    for _ in range(int(seconds / 0.05)):
        if condition():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("the expected point was never reached")


async def _poll_until(app, condition, *, seconds: float = 10.0) -> None:
    """Run the poll in place of its timer, every 50 ms, until *condition* holds."""
    for _ in range(int(seconds / 0.05)):
        if condition():
            return
        app._poll_channel_queue()
        await asyncio.sleep(0.05)
    raise AssertionError("the expected point was never reached")


async def test_polls_while_a_notifier_runs_start_no_second_one(monkeypatch, workspace):
    """A poll that lands while a notifier is still consuming starts no second
    consumer. The consume call blocks, so the app stays free and the notice
    stays queued for the second poll. The blocked consumer holds the message
    pump, so anything that poll scheduled runs only after the release."""
    release = asyncio.Event()
    calls: list[str] = []

    async def _blocking_consume(**kwargs):
        calls.append(kwargs["current_thread_id"])
        await release.wait()

    monkeypatch.setattr(tui_mod, "consume_notifications", _blocking_consume)
    runs = _Runs()
    runs.free = True
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        _wire(app, workspace, runs)
        _notification(app, "task-1")
        app._poll_channel_queue()
        try:
            await _until(lambda: calls)
            app._poll_channel_queue()
        finally:
            release.set()
        await pilot.pause()
        assert len(calls) == 1


async def test_a_failed_notifier_does_not_block_later_notices(monkeypatch, workspace):
    """A notifier whose consume raises leaves the next poll free to deliver."""
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)

    async def _fail_first(*args, **kwargs):
        if consume.await_count == 1:
            raise RuntimeError("boom")
        await async_notifier.consume_notifications(*args, **kwargs)

    consume = AsyncMock(side_effect=_fail_first)
    monkeypatch.setattr(tui_mod, "consume_notifications", consume)
    runs = _Runs()
    runs.free = True
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            _notification(app, "task-1")
            app._poll_channel_queue()
            await _until(lambda: consume.await_count == 1)
            _notification(app, "task-2")
            await _poll_until(app, lambda: runs.started == [NOTICE])
            await _poll_until(app, lambda: _idle(app, runs))
            assert runs.started == [NOTICE]
        finally:
            runs.finish_all()


@pytest.mark.parametrize("first_load", ["failed", "cancelled", "succeeded"])
async def test_startup_poll_delivers_after_agent_load_recovers(
    monkeypatch, workspace, first_load
):
    """The real timer delivers work after each initial loading outcome."""
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    entered = threading.Event()
    release = threading.Event()

    def load_agent(**_kwargs):
        """Gate the first load and let a user retry succeed."""
        if not entered.is_set():
            entered.set()
            if not release.wait(timeout=10):
                raise RuntimeError("test agent load timed out")
            if first_load == "failed":
                raise RuntimeError("initial agent load failed")
        return object()

    runs = _Runs()
    runs.free = True
    app = await capture_app(monkeypatch, workspace)
    app._dirs = SessionDirs(workspace)
    app._runtime_gateways = SimpleNamespace(graph_gateway=runs.gateway)
    app._history_suggester = NoHistory()
    loader = MagicMock(side_effect=load_agent)
    monkeypatch.setattr(app._agent_loader, "_loader_fn", loader)
    ready = AsyncMock(wraps=app._agent_loader.await_ready)
    monkeypatch.setattr(app._agent_loader, "await_ready", ready)
    poll = MagicMock(wraps=app._poll_channel_queue)
    monkeypatch.setattr(app, "_poll_channel_queue", poll)
    channels = AsyncMock(return_value=[])
    monkeypatch.setattr(tui_mod, "_auto_start_channel_in_worker", channels)
    monkeypatch.setattr(
        "EvoScientist.config.load_config",
        lambda: EvoScientistConfig(channel_enabled="telegram"),
    )

    try:
        async with app.run_test(size=(100, 40)) as pilot:
            await _until(lambda: entered.is_set() and ready.await_count == 1)
            startup = next(
                task
                for task in app._background_tasks
                if task.get_coro().__name__ == "_deferred_start_channels"
            )
            if first_load == "cancelled":
                await submit(app, "interrupted while loading")
                await _until(lambda: ready.await_count == 2)
                await pilot.press("ctrl+c")
                await _until(lambda: not app._busy and app._run_task is None)
                assert app._agent_loader.task.cancelled()
            release.set()
            await asyncio.gather(startup, return_exceptions=True)
            timer = app._channel_timer
            assert timer is not None

            _notification(app, "task-1")
            if first_load != "succeeded":
                channels.assert_not_awaited()
                polls_before = poll.call_count
                await _until(lambda: poll.call_count >= polls_before + 3)
                assert loader.call_count == 1
                assert has_pending_notifications(app._conversation_tid)
                assert runs.started == []
                await submit(app, "retry")
                await _until(lambda: runs.started == ["retry", NOTICE])
                assert loader.call_count == 2
            else:
                await _until(lambda: channels.await_count == 1)
                channels.assert_awaited_once()
                await _until(lambda: runs.started == [NOTICE])
                assert loader.call_count == 1
            await _until(lambda: channels.await_count == 1)
            assert channels.await_args.args[0] is app._agent_loader.agent
            await _until(lambda: _idle(app, runs))
            _channel_message("from the channel")
            await _until(lambda: runs.started[-1:] == ["from the channel"])
            await _until(lambda: _idle(app, runs))
            await app._start_channels()
            assert channels.await_count == 1
            assert app._channel_timer is timer
            assert runs.peak == 1
            app.force_quit()
            assert app._channel_timer is None
    finally:
        release.set()
        runs.finish_all()


async def test_stopped_channels_are_not_restarted_by_a_later_load(
    monkeypatch, workspace
):
    """Auto-start runs once; a later load does not reconnect stopped channels."""
    running = {"on": False}

    def load_agent(**_kwargs):
        return object()

    def mark_running(*_args, **_kwargs):
        running["on"] = True
        return []

    def channels_running(*_args, **_kwargs) -> bool:
        return running["on"]

    runs = _Runs()
    app = await capture_app(monkeypatch, workspace)
    app._dirs = SessionDirs(workspace)
    app._runtime_gateways = SimpleNamespace(graph_gateway=runs.gateway)
    monkeypatch.setattr(app._agent_loader, "_loader_fn", load_agent)
    channels = AsyncMock(side_effect=mark_running)
    monkeypatch.setattr(tui_mod, "_auto_start_channel_in_worker", channels)
    monkeypatch.setattr(tui_mod, "_channels_is_running", channels_running)
    monkeypatch.setattr(
        "EvoScientist.config.load_config",
        lambda: EvoScientistConfig(channel_enabled="telegram"),
    )
    monkeypatch.setattr(
        "EvoScientist.EvoScientist._ensure_config",
        lambda: SimpleNamespace(model="test-model", provider="openai"),
    )
    try:
        async with app.run_test(size=(100, 40)):
            await _until(
                lambda: (
                    channels.await_count == 1
                    and app._channel_start_task is not None
                    and app._channel_start_task.done()
                )
            )
            assert running["on"] is True
            first = app._channel_start_task
            # /channel stop leaves channels down. A second load must not
            # treat that as "never started" and connect again.
            running["on"] = False
            replacement = object()
            ctx = CommandContext(
                dirs=app._dirs,
                agent=replacement,
                thread_id=app._conversation_tid,
                ui=app,
            )
            await tui_mod._sync_tui_command_completion(
                app,
                ctx,
                app._agent_loader.agent,
                SimpleNamespace(name="/model"),
            )
            assert app._agent_loader.agent is replacement
            second = app._channel_start_task
            assert second is not None
            assert second is not first
            await second
            assert channels.await_count == 1
            app.force_quit()
    finally:
        app._channel_start_stop.set()
        await asyncio.gather(*list(app._background_tasks), return_exceptions=True)


async def test_replacing_initial_agent_does_not_wait_for_channel_startup(
    monkeypatch, workspace
):
    """Replacing a pending loader cancels its waiter before channels connect."""
    entered = threading.Event()
    release_load = threading.Event()
    channels_started = asyncio.Event()
    release_channels = asyncio.Event()

    def load_agent(**_kwargs):
        """Keep the initial agent pending until the test releases it."""
        entered.set()
        if not release_load.wait(timeout=10):
            raise RuntimeError("test agent load timed out")
        return object()

    async def start_channels(*_args, **_kwargs):
        """Hold channel connection independently of the cancelled loader."""
        channels_started.set()
        await release_channels.wait()
        return []

    runs = _Runs()
    app = await capture_app(monkeypatch, workspace)
    app._dirs = SessionDirs(workspace)
    app._runtime_gateways = SimpleNamespace(graph_gateway=runs.gateway)
    monkeypatch.setattr(app._agent_loader, "_loader_fn", load_agent)
    monkeypatch.setattr(tui_mod, "_auto_start_channel_in_worker", start_channels)
    monkeypatch.setattr(tui_mod, "_channels_is_running", lambda: False)
    monkeypatch.setattr(
        "EvoScientist.config.load_config",
        lambda: EvoScientistConfig(channel_enabled="telegram"),
    )
    monkeypatch.setattr(
        "EvoScientist.EvoScientist._ensure_config",
        lambda: SimpleNamespace(model="test-model", provider="openai"),
    )
    try:
        async with app.run_test(size=(100, 40)):
            await _until(entered.is_set)
            startup = next(
                task
                for task in app._background_tasks
                if task.get_coro().__name__ == "_deferred_start_channels"
            )
            replacement = object()
            ctx = CommandContext(
                dirs=app._dirs,
                agent=replacement,
                thread_id=app._conversation_tid,
                ui=app,
            )
            await tui_mod._sync_tui_command_completion(
                app, ctx, None, SimpleNamespace(name="/model")
            )
            await _until(channels_started.is_set)
            assert startup.cancelled()
            assert app._agent_loader.agent is replacement
            assert app._channel_timer is not None
            channel_task = app._channel_start_task
            app._schedule_channel_start()
            assert app._channel_start_task is channel_task
            app.force_quit()
    finally:
        app._channel_start_stop.set()
        release_load.set()
        release_channels.set()
        await asyncio.gather(*app._background_tasks, return_exceptions=True)


@pytest.mark.parametrize("interrupt", [False, True])
async def test_channel_turn_accepts_terminal_input(monkeypatch, workspace, interrupt):
    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            _channel_message("from the channel")
            app._poll_channel_queue()
            await _until(lambda: runs.started == ["from the channel"])

            await pilot.press("h", "i", "enter")
            await _until(lambda: app._queued_messages == ["hi"])

            if interrupt:
                await pilot.press("ctrl+c")
                await _until(lambda: _idle(app, runs))
                assert runs.started == ["from the channel"]
            else:
                runs.finish("from the channel")
                await _until(lambda: runs.started == ["from the channel", "hi"])
                runs.finish("hi")
                await _until(lambda: _idle(app, runs))
            assert runs.peak == 1
        finally:
            runs.finish_all()


@pytest.mark.parametrize("prompt", ["approval", "question"])
async def test_ctrl_c_closes_a_channel_prompt_the_turn_left_open(
    monkeypatch, workspace, prompt
):
    class _Bus:
        async def publish_outbound(self, _message):
            pass

    msg = ChannelMessage(
        msg_id="id-ask",
        content="please run ls",
        sender="u1",
        channel_type="imessage",
        metadata={},
        channel_ref=None,
        bus_ref=_Bus(),
        chat_id="chat-a",
        message_id="ts-ask",
    )
    session_key = channel_mod._channel_message_session_key(msg)

    async def _stream(*_args, **kwargs):
        if prompt == "approval":
            ask, payload = kwargs["channel_hitl_fn"], [{"name": "execute", "args": {}}]
        else:
            ask, payload = (
                kwargs["channel_ask_user_fn"],
                {"questions": [{"question": "?"}]},
            )
        try:
            await asyncio.to_thread(ask, payload)
        except asyncio.CancelledError:
            # The stream's own cleanup runs here: the prompt is closed already.
            await _until(lambda: session_key not in channel_mod._reply_registry)
            raise
        return "ok"

    app = await _app(monkeypatch, workspace)
    with BusLoopThread() as loop:
        monkeypatch.setattr(channel_mod, "_bus_loop", loop)
        async with app.run_test(size=(100, 40)) as pilot:
            try:
                await pilot.pause()
                _wire(app, workspace, _Runs())
                monkeypatch.setattr(app, "_stream_with_widgets", _stream)
                _register_channel_request(msg)
                _message_queue.put(msg)
                app._poll_channel_queue()
                await _until(lambda: session_key in channel_mod._reply_registry)

                await pilot.press("ctrl+c")
                await _until(lambda: not app._busy)
                await _until(lambda: session_key not in channel_mod._reply_registry)
            finally:
                loop.call_soon_threadsafe(channel_mod._reply_registry.clear)
                await asyncio.wrap_future(
                    asyncio.run_coroutine_threadsafe(asyncio.sleep(0.1), loop)
                )


async def test_ctrl_c_stops_the_scope_of_the_turn_it_cancels(monkeypatch, workspace):
    started: list[str | None] = []
    stopped: list[tuple[bool, bool]] = []

    async def _stream(*_args, cancel_scope=None, **_kwargs):
        started.append(cancel_scope)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            stopped.append(
                (
                    display_mod.is_stream_cancel_requested(cancel_scope),
                    display_mod.is_stream_cancel_requested(),
                )
            )
            raise

    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        _wire(app, workspace, _Runs())
        monkeypatch.setattr(app, "_stream_with_widgets", _stream)
        _channel_message("from the channel")
        app._poll_channel_queue()
        await _until(lambda: len(started) == 1)
        await pilot.press("ctrl+c")
        await _until(lambda: not app._busy)

        app._start_turn("from the terminal")
        await _until(lambda: len(started) == 2)
        await pilot.press("ctrl+c")
        await _until(lambda: not app._busy)
    assert stopped == [(True, False), (True, True)]


async def test_a_channel_turn_waits_for_input_typed_before_it_starts(
    monkeypatch, workspace
):
    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            _channel_message("from the channel")
            app._poll_channel_queue()  # schedules the channel turn
            await submit(app, "typed")  # Enter, handled before that turn starts
            typed = app._run_task
            await _until(lambda: runs.started)
            await asyncio.sleep(0.3)
            assert runs.started == ["typed"]
            assert app._run_task is typed
            # The app holds the message, for the poll after this turn.
            assert app._held_channel_msg.content == "from the channel"
            runs.finish("typed")
            await _poll_until(app, lambda: len(runs.started) == 2)
            assert runs.started == ["typed", "from the channel"]
            runs.finish_all()
            await _poll_until(app, lambda: _idle(app, runs))
            assert runs.peak == 1
        finally:
            runs.finish_all()


async def test_a_channel_turn_waits_for_a_command_typed_before_it_starts(
    monkeypatch, workspace
):
    """Started anyway, the channel turn would also free the app at its end
    while the command still holds it."""
    runs = _Runs()
    runs.free = True
    hold = asyncio.Event()

    async def _held_execute(_command, _ctx):
        await hold.wait()
        return True

    monkeypatch.setattr(cmd_manager, "execute", _held_execute)
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            _channel_message("from the channel")
            app._poll_channel_queue()  # schedules the channel turn
            await submit(app, "/hold")  # a command that runs until released
            await asyncio.sleep(0.5)
            assert runs.started == []
            assert app._busy is True
            assert app._active_command is not None
            hold.set()
            await _poll_until(app, lambda: runs.started)
            assert runs.started == ["from the channel"]
            await _poll_until(app, lambda: _idle(app, runs))
        finally:
            hold.set()
            runs.finish_all()


async def test_a_notifier_turn_waits_for_input_typed_before_it_starts(
    monkeypatch, workspace
):
    """Started anyway, the notifier turn took the typed turn's handle: Ctrl+C
    then stopped the notifier turn and lost the notification, and the typed
    turn ran on with the app marked free."""
    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            _notification(app, "task-1")
            app._poll_channel_queue()  # schedules the notifier
            await submit(app, "typed")  # Enter, handled before the notifier runs
            typed = app._run_task
            await _until(lambda: runs.started)
            # Past the notifier's batch wait.
            await asyncio.sleep(async_notifier.NOTIFICATION_BATCH_GRACE_SECONDS + 0.3)
            assert runs.started == ["typed"]
            assert app._run_task is typed
            assert has_pending_notifications(app._conversation_tid)
            app.action_request_quit()  # stops the typed turn
            await _until(lambda: not app._busy)
            assert typed.done()
            await _poll_until(app, lambda: len(runs.started) == 2)
            assert runs.started == ["typed", NOTICE]
            runs.finish_all()
            await _poll_until(app, lambda: _idle(app, runs))
            assert runs.peak == 1
        finally:
            runs.finish_all()


async def test_a_channel_turn_waits_for_a_notifier_turn_that_took_the_app_first(
    monkeypatch, workspace
):
    """The channel message arrives while the notifier is in its batch wait,
    with the app still free, and its turn is scheduled behind the notifier."""
    # A wide batch wait, so a slow runner still acts inside it.
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 1.0)
    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            tid = app._conversation_tid
            _notification(app, "task-1")
            app._poll_channel_queue()  # schedules the notifier
            # Drained: the notifier is in its batch wait.
            await _until(lambda: not has_pending_notifications(tid))
            assert not app._busy
            _channel_message("from the channel")
            app._poll_channel_queue()  # the app is free: schedules the channel turn
            await _until(lambda: runs.started)
            await asyncio.sleep(0.3)
            assert runs.started == [NOTICE]
            runs.finish(NOTICE)
            await _poll_until(app, lambda: len(runs.started) == 2)
            assert runs.started == [NOTICE, "from the channel"]
            runs.finish_all()
            await _poll_until(app, lambda: _idle(app, runs))
            assert runs.peak == 1
        finally:
            runs.finish_all()


async def test_ctrl_c_before_notifier_request_requeues_the_batch(
    monkeypatch, workspace
):
    """Post Ctrl+C through the pump during batching, before the notifier sends.
    The turn runs again later, so its chat is not told that it ended."""
    from EvoScientist.cli import channel as channel_mod

    told = []
    monkeypatch.setattr(
        channel_mod, "publish_to_channel_origin", lambda _tid, text: told.append(text)
    )
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0.3)
    ready = asyncio.Event()
    entered = asyncio.Event()

    async def load_agent():
        entered.set()
        await ready.wait()
        return object()

    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            app._await_agent_ready = AsyncMock(side_effect=load_agent)
            tid = app._conversation_tid
            await _discover_completed_run(app, runs.gateway)
            app._poll_channel_queue()
            await _until(lambda: not has_pending_notifications(tid))
            app.call_later(app.action_request_quit)
            await _until(lambda: entered.is_set())
            await _until(lambda: not app._busy and app._run_task is None)
            assert runs.started == []
            await _until(lambda: has_pending_notifications(tid))
            assert not any(told)

            # A reader racing the requeued batch must not add the same run twice.
            await async_notifier.enqueue_completions_from_state(
                runs.gateway, GraphTarget(), tid
            )
            ready.set()
            await _poll_until(app, lambda: runs.started == [NOTICE])
            [request] = runs.gateway.requests
            assert request.message.count('"task_id": "task-1"') == 1
            runs.gateway.state_values["notified_async_runs"] = (
                request.notified_async_runs
            )
            runs.finish_all()
            await _poll_until(app, lambda: _idle(app, runs))
            assert runs.started == [NOTICE]
        finally:
            ready.set()
            runs.finish_all()


@pytest.mark.parametrize("committed_before_error", [False, True])
async def test_failed_notifier_stream_retries_only_uncommitted_input(
    monkeypatch, workspace, committed_before_error
):
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    committed = []

    async def stream(request):
        # The async iterator starts after the TUI has marked the request sent.
        first = len(gateway.requests) == 1
        if committed_before_error or not first:
            gateway.state_values["notified_async_runs"] = request.notified_async_runs
            committed.append(request)
        if first:
            raise ConnectionError("gateway restarting")
        yield {"type": "done", "response": "ok"}

    gateway = FakeGraphGateway(stream=stream)
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        prepare_app(app, workspace, gateway)
        tid = app._conversation_tid
        await _discover_completed_run(app, gateway)
        # One delivery attempt, one opportunity to retry, and one poll after commit.
        for _ in range(3):
            await async_notifier.enqueue_completions_from_state_throttled(
                gateway, GraphTarget(), tid, min_interval_s=0
            )
            if has_pending_notifications(tid):
                await app._consume_notifications_tui()
                await app._run_task
        assert len(gateway.requests) == (1 if committed_before_error else 2)
        [delivered] = committed
        assert delivered.notified_async_runs == {"run-1": "task-1"}
        assert delivered.message.count('"task_id": "task-1"') == 1


async def test_ctrl_c_before_notifier_request_survives_input_typed_since(
    monkeypatch, workspace
):
    """A queued input turn can clear the stop flag before the done-callback."""
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0.3)
    ready = asyncio.Event()
    entered = asyncio.Event()

    async def load_agent():
        entered.set()
        await ready.wait()
        return object()

    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            app._await_agent_ready = AsyncMock(side_effect=load_agent)
            tid = app._conversation_tid
            real_drain = app._drain_queue
            typed = []

            def drain_with_typed_input() -> None:
                if not typed:
                    typed.append(True)
                    app._queued_messages.append("typed")
                real_drain()

            app._drain_queue = drain_with_typed_input
            _notification(app, "task-1")
            app._poll_channel_queue()
            await _until(lambda: entered.is_set())
            app.call_later(app.action_request_quit)
            await _until(lambda: typed)
            ready.set()
            await _until(lambda: runs.started == ["typed"])
            assert has_pending_notifications(tid)

            runs.finish_all()
            await _poll_until(app, lambda: runs.started == ["typed", NOTICE])
            runs.finish_all()
            await _poll_until(app, lambda: _idle(app, runs))
        finally:
            ready.set()
            runs.finish_all()


async def test_second_ctrl_c_before_notifier_request_keeps_the_batch(
    monkeypatch, workspace
):
    """A second Ctrl+C during the stopped turn's cleanup ends its task cancelled."""
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    ready = asyncio.Event()
    entered = asyncio.Event()
    closing = asyncio.Event()
    closed = asyncio.Event()

    async def load_agent():
        entered.set()
        await ready.wait()
        return object()

    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            app._await_agent_ready = AsyncMock(side_effect=load_agent)
            refresh = app._refresh_status_snapshot

            async def held_cleanup(*args, **kwargs):
                if kwargs.get("reset_streaming_text"):
                    closing.set()
                    await closed.wait()
                return await refresh(*args, **kwargs)

            app._refresh_status_snapshot = held_cleanup
            tid = app._conversation_tid
            _notification(app, "task-1")
            app._poll_channel_queue()
            await _until(lambda: entered.is_set())
            app.call_later(app.action_request_quit)
            await _until(lambda: closing.is_set())
            app.call_later(app.action_request_quit)
            await _until(lambda: not app._busy and app._run_task is None)
            await _until(lambda: has_pending_notifications(tid))
            assert runs.started == []

            closed.set()
            ready.set()
            await _poll_until(app, lambda: runs.started == [NOTICE])
            runs.finish_all()
            await _poll_until(app, lambda: _idle(app, runs))
        finally:
            closed.set()
            ready.set()
            runs.finish_all()


async def test_ctrl_c_after_notifier_request_does_not_replay(monkeypatch, workspace):
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            _notification(app, "task-1")
            await _poll_until(app, lambda: runs.started == [NOTICE])
            app.call_later(app.action_request_quit)
            await _until(lambda: not app._busy and app._run_task is None)
            for _ in range(10):
                app._poll_channel_queue()
                await asyncio.sleep(0.05)
            assert runs.started == [NOTICE]
            assert not has_pending_notifications(app._conversation_tid)
        finally:
            runs.finish_all()


async def test_failed_notifier_agent_load_does_not_retry_each_poll(
    monkeypatch, workspace
):
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            app._await_agent_ready = AsyncMock(side_effect=RuntimeError("load failed"))
            _notification(app, "task-1")
            await _poll_until(app, lambda: app._await_agent_ready.await_count > 0)
            await _until(lambda: not app._busy and app._run_task is None)
            for _ in range(10):
                app._poll_channel_queue()
                await asyncio.sleep(0.05)
            assert app._await_agent_ready.await_count == 1
            assert runs.started == []
            assert not has_pending_notifications(app._conversation_tid)
        finally:
            runs.finish_all()


async def test_a_notice_waits_until_the_agent_is_loaded(monkeypatch, workspace):
    """Started anyway, a notifier turn would restart a load that Ctrl+C cancelled."""
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    runs = _Runs()
    runs.free = True
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            app._agent_loader.agent = None
            _notification(app, "task-1")
            for _ in range(10):
                app._poll_channel_queue()
                await asyncio.sleep(0.05)
            assert runs.started == []
            assert not app._busy
            assert has_pending_notifications(app._conversation_tid)

            app._agent_loader.agent = object()
            await _poll_until(app, lambda: runs.started == [NOTICE])
            await _poll_until(app, lambda: _idle(app, runs))
            assert runs.started == [NOTICE]
        finally:
            runs.finish_all()


async def test_a_channel_turn_that_waits_stays_ahead_of_a_later_message(
    monkeypatch, workspace
):
    """The poll schedules the first message, a second one arrives, and Enter
    takes the app before the first turn starts. The first message still runs
    first: if it is ``/new``, the second one belongs in the new thread."""
    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            _channel_message("first")
            app._poll_channel_queue()  # schedules the turn for "first"
            _channel_message("second")
            await submit(app, "typed")  # Enter, handled before that turn starts
            await _until(lambda: runs.started)
            await asyncio.sleep(0.3)
            assert runs.started == ["typed"]
            runs.finish("typed")
            await _until(lambda: not app._busy and app._run_task is None)
            await _poll_until(app, lambda: len(runs.started) == 2)
            assert runs.started == ["typed", "first"]
            runs.finish_all()
            await _poll_until(app, lambda: _idle(app, runs))
            assert runs.started == ["typed", "first", "second"]
            assert runs.peak == 1
        finally:
            runs.finish_all()


async def test_channel_messages_keep_their_order_while_the_app_is_busy(
    monkeypatch, workspace
):
    """A poll that finds the app taken leaves the waiting messages in order."""
    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            await submit(app, "typed")
            await _until(lambda: runs.started)
            _channel_message("first")
            _channel_message("second")
            app._poll_channel_queue()  # the app is taken: nothing starts
            await asyncio.sleep(0.1)
            assert runs.started == ["typed"]
            runs.finish("typed")
            await _until(lambda: not app._busy and app._run_task is None)
            await _poll_until(app, lambda: len(runs.started) == 2)
            assert runs.started == ["typed", "first"]
            runs.finish_all()
            await _poll_until(app, lambda: _idle(app, runs))
            assert runs.started == ["typed", "first", "second"]
            assert runs.peak == 1
        finally:
            runs.finish_all()


async def test_polls_before_a_channel_turn_starts_take_no_second_message(
    monkeypatch, workspace
):
    """The poll runs off the message pump, so it can tick again before the turn
    it scheduled starts. It takes nothing more until then, so no message is
    overwritten or overtaken."""
    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            for content in ("first", "second", "third"):
                _channel_message(content)
            app._poll_channel_queue()  # schedules the turn for "first"
            app._poll_channel_queue()  # ticks again before that turn starts
            app._poll_channel_queue()
            await submit(app, "typed")  # Enter, handled before that turn starts
            await _until(lambda: runs.started)
            await asyncio.sleep(0.3)
            assert runs.started == ["typed"]
            runs.finish_all()
            await _poll_until(app, lambda: _idle(app, runs))
            assert runs.started == ["typed", "first", "second", "third"]
            assert runs.peak == 1
        finally:
            runs.finish_all()


# Weighted: the poll runs most often, as its 100 ms timer does.
ACTIONS = ("poll",) * 3 + ("type", "ctrl+c", "channel", "notice") + ("finish",) * 2


def _ctrl_c(app) -> None:
    # Never the second press of a quit on an idle app.
    app._quit_pending = False
    app.action_request_quit()


@pytest.mark.parametrize("seed", [1, 4])
async def test_random_input_and_queue_arrivals_never_run_two_turns(
    monkeypatch, workspace, seed
):
    """Typed input, Ctrl+C, channel messages, notifications and runs that end,
    in a random order. Input and Ctrl+C go through the message pump, as keys do;
    the poll runs off it, as its timer does."""
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0.05)
    rng = random.Random(seed)
    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    sent: list[str] = []
    claimed: list[str] = []
    claim = channel_mod._claim_or_complete_channel_request

    def claim_channel_message(msg):
        accepted = claim(msg)
        if accepted:
            claimed.append(msg.content)
        return accepted

    monkeypatch.setattr(
        channel_mod, "_claim_or_complete_channel_request", claim_channel_message
    )
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            for step in range(60):
                # Up to three things in the same loop step, before the pump or
                # the timer gets to run again.
                for burst in range(rng.randint(1, 3)):
                    name = f"{step}.{burst}"
                    action = rng.choice(ACTIONS)
                    if action == "poll":
                        app._poll_channel_queue()
                    elif action == "type":
                        app.call_later(
                            app.on_chat_text_area_submitted,
                            SimpleNamespace(value=f"typed-{name}"),
                        )
                    elif action == "ctrl+c":
                        app.call_later(_ctrl_c, app)
                    elif action == "channel":
                        sent.append(f"channel-{name}")
                        _channel_message(sent[-1])
                    elif action == "notice":
                        _notification(app, f"task-{name}")
                    else:
                        runs.finish()
                await asyncio.sleep(rng.choice([0, 0.01, 0.03, 0.08]))
            runs.finish_all()
            await _poll_until(app, lambda: _idle(app, runs), seconds=20)
            assert runs.started
            assert runs.peak == 1
            # Ctrl+C can cancel a claimed turn before it reaches the gateway.
            assert claimed == sent
        finally:
            runs.finish_all()


async def test_a_notifier_turn_waits_while_the_thread_is_busy(monkeypatch, workspace):
    """A thread still busy with an earlier run would refuse the turn."""
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    runs = _Runs()
    runs.free = True
    runs.gateway.idle = False
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            tid = app._conversation_tid
            _notification(app, "task-1")
            await _poll_until(app, lambda: len(runs.gateway.idle_waits) >= 2)
            assert runs.started == []
            assert has_pending_notifications(tid)

            runs.gateway.idle = True
            await _poll_until(app, lambda: runs.started == [NOTICE])
            await _poll_until(app, lambda: _idle(app, runs))
        finally:
            runs.finish_all()


async def test_a_refused_notifier_turn_requeues_the_batch(monkeypatch, workspace):
    """The thread turned busy between the check and the run's start."""
    from EvoScientist.gateway import ThreadBusyError

    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    runs = _Runs()
    runs.free = True
    refused: list[str] = []
    stream_events = type(runs.gateway).stream_events

    async def refuse_first(self, request):
        if not refused:
            refused.append(str(request.message))
            raise ThreadBusyError("busy")
        async for event in stream_events(self, request):
            yield event

    monkeypatch.setattr(type(runs.gateway), "stream_events", refuse_first)
    app = await _app(monkeypatch, workspace)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            _notification(app, "task-1")
            await _poll_until(app, lambda: runs.started == [NOTICE])
            await _poll_until(app, lambda: _idle(app, runs))
            assert len(refused) == 1
        finally:
            runs.finish_all()


async def test_input_typed_during_the_notifier_idle_check_keeps_its_turn(
    monkeypatch, workspace
):
    """A turn started while the notifier checks the thread keeps the app."""
    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    typed_during_check: list[bool] = []
    wait_until_idle = type(runs.gateway).wait_until_idle

    async def type_while_checking(self, target, thread_id, *, timeout):
        if not typed_during_check:
            typed_during_check.append(True)
            await submit(app, "typed")
        return await wait_until_idle(self, target, thread_id, timeout=timeout)

    monkeypatch.setattr(type(runs.gateway), "wait_until_idle", type_while_checking)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await pilot.pause()
            _wire(app, workspace, runs)
            _notification(app, "task-1")
            await _poll_until(app, lambda: runs.started == ["typed"])
            typed = app._run_task
            for _ in range(5):
                app._poll_channel_queue()
                await asyncio.sleep(0.05)
            assert app._run_task is typed
            assert runs.started == ["typed"]
            assert has_pending_notifications(app._conversation_tid)

            runs.finish_all()
            await _poll_until(app, lambda: runs.started == ["typed", NOTICE])
            await _poll_until(app, lambda: _idle(app, runs))
            assert runs.peak == 1
        finally:
            runs.finish_all()


@pytest.mark.parametrize("refusal_type", ["ThreadBusyError", "PauseNotClosedError"])
async def test_a_refused_turn_returns_the_refusal_as_is(
    refusal_type, monkeypatch, workspace
):
    """A channel turn hosted by the TUI replies with the refusal's own wording,
    and the screen shows it once."""
    from EvoScientist import gateway as gateway_mod
    from EvoScientist.gateway import RuntimeGateways

    refusal = "The message was not sent."

    async def refuse(_request):
        yield {"type": "error", "message": refusal}  # as the gateways do
        raise getattr(gateway_mod, refusal_type)(refusal)

    app = await capture_app(monkeypatch, workspace)
    gateway = FakeGraphGateway(stream=refuse)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app._runtime_gateways = RuntimeGateways(
            thread_store=gateway.thread_store, graph_gateway=gateway
        )
        monkeypatch.setattr(
            app, "_await_agent_ready", AsyncMock(return_value=MagicMock())
        )
        response = await app._stream_with_widgets("hello")

        assert response == refusal
        assert system_lines(app).count(f"Error: {refusal}") == 1


@pytest.mark.parametrize(
    ("message", "event_first", "hint"),
    [
        (
            "Error code: 401 - {'error': {'code': 'invalid_api_key'}}",
            True,
            ["Run EvoSci onboard to set up your API key."],
        ),
        ("Connection error.", False, []),
    ],
)
async def test_a_failed_turn_shows_its_message_once_and_for_a_key_the_hint(
    monkeypatch, workspace, message, event_first, hint
):
    async def fail(_request):
        if event_first:  # as the gateways do
            yield {"type": "error", "message": message}
        raise RuntimeError(message)

    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        prepare_app(app, workspace, FakeGraphGateway(stream=fail))
        await submit(app, "hello")
        await finish_turns(app, pilot)

        lines = system_lines(app)
        assert lines[lines.index(f"Error: {message}") + 1 :] == hint


async def test_queued_channel_during_notification_keeps_original_recipient(
    monkeypatch, workspace
):
    from pathlib import Path

    monkeypatch.setattr(async_notifier, "NOTIFICATION_BATCH_GRACE_SECONDS", 0)
    runs = _Runs()
    app = await _app(monkeypatch, workspace)
    entered, release = asyncio.Event(), asyncio.Event()
    delivered = []

    def publish(tid, content, *, media=None, origin=None):
        delivered.append((origin, content, [Path(p).read_bytes() for p in media or []]))
        for p in media or []:
            p.delete()
        return True

    async def read_child(*args):
        entered.set()
        await release.wait()
        return [
            {
                "type": "tool_call",
                "name": "read_file",
                "args": {"file_path": "/chart.png"},
                "id": "p",
            },
            {"type": "tool_result", "name": "read_file", "success": True, "id": "p"},
        ]

    stream = runs.gateway.stream_events

    async def parent(request):
        async for event in stream(request):
            if event["type"] == "done" and _label(request.message) == NOTICE:
                yield {
                    "type": "tool_call",
                    "name": "read_file",
                    "args": {"file_path": "/retained.svg"},
                    "id": "r",
                }
                yield {
                    "type": "tool_result",
                    "name": "read_file",
                    "success": True,
                    "id": "r",
                }
            yield event

    (workspace.root / "retained.svg").write_bytes(b"retained")
    (workspace.root / "chart.png").write_bytes(b"chart")
    monkeypatch.setattr(runs.gateway, "stream_events", parent)
    monkeypatch.setattr(runs.gateway, "get_run_events", read_child, raising=False)
    monkeypatch.setattr(channel_mod, "publish_to_channel_origin", publish)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        _wire(app, workspace, runs)
        tid = app._conversation_tid
        channel_mod.restore_channel_origin(
            tid,
            channel_type="imessage",
            chat_id="original",
            sender="alice",
            metadata={"id": "1"},
        )
        expected = channel_mod.get_channel_origin(tid)
        try:
            await _discover_completed_run(app, runs.gateway)
            app._poll_channel_queue()
            await _until(lambda: runs.started == [NOTICE])
            _channel_message("next")
            runs.finish(NOTICE)
            await _until(lambda: entered.is_set() or delivered)
            # A second sender can rebind the same thread during history replay.
            channel_mod.restore_channel_origin(
                tid,
                channel_type="imessage",
                chat_id="other",
                sender="bob",
                metadata=None,
            )
            app._poll_channel_queue()
            release.set()
            runs.finish_all()
            await _until(lambda: bool(delivered))
            assert delivered == [(expected, "ok", [b"retained", b"chart"])]
            await _poll_until(app, lambda: _idle(app, runs))
            assert channel_mod.get_channel_origin(tid).chat_id == "chat-a"
        finally:
            release.set()
            runs.finish_all()
            channel_mod.forget_channel_origin(tid)
