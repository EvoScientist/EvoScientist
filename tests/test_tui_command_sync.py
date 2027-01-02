"""Tests for TUI command-completion state sync."""

from types import SimpleNamespace

import pytest

from EvoScientist.commands.base import ChannelRuntime, CommandContext
from EvoScientist.paths import SessionDirs
from tests.fakes.common import TEST_WORKSPACE

pytest.importorskip("textual")


class _Loader:
    def __init__(self) -> None:
        self.adopt_calls: list[object] = []
        self.agent: object | None = None

    def adopt(self, agent: object) -> None:
        self.adopt_calls.append(agent)
        self.agent = agent


class _StubApp:
    def __init__(self) -> None:
        self._agent_loader = _Loader()
        self._conversation_tid = "thread-1"
        self._channel_runtime = ChannelRuntime()
        self._exiting = False
        self.channel_starts = 0
        self.model_updates: list[tuple[str, str | None]] = []
        self.refresh_calls: list[bool] = []

    def _schedule_channel_start(self) -> None:
        """Record channel startup requested by an adopted agent."""
        self.channel_starts += 1

    def _show_sandbox(self) -> None:
        pass

    def update_status_after_model_change(
        self,
        new_model: str,
        new_provider: str | None = None,
    ) -> None:
        self.model_updates.append((new_model, new_provider))

    async def _refresh_status_snapshot(
        self,
        *,
        reset_streaming_text: bool = True,
    ) -> None:
        self.refresh_calls.append(reset_streaming_text)


async def test_sync_tui_command_completion_adopts_agent_swap(monkeypatch):
    import EvoScientist.cli.tui_interactive as tui_mod
    from EvoScientist import EvoScientist as evosci_mod

    app = _StubApp()
    ctx = CommandContext(
        dirs=SessionDirs(TEST_WORKSPACE),
        agent="new-agent",
        thread_id="thread-1",
        ui=SimpleNamespace(),
    )
    cmd = SimpleNamespace(name="/model")

    monkeypatch.setattr(
        evosci_mod,
        "_ensure_config",
        lambda: SimpleNamespace(model="gpt-5.5", provider="openai"),
    )
    monkeypatch.setattr(tui_mod, "_channels_is_running", lambda: True)
    app._channel_runtime.bind("old-agent", "old-thread")

    await tui_mod._sync_tui_command_completion(app, ctx, "old-agent", cmd)

    assert app._agent_loader.adopt_calls == ["new-agent"]
    assert app.channel_starts == 1
    assert app.model_updates == [("gpt-5.5", "openai")]
    assert app.refresh_calls == [True]
    assert app._channel_runtime.agent == "new-agent"
    assert app._channel_runtime.thread_id == "thread-1"


async def test_sync_tui_command_completion_refreshes_without_agent_swap(monkeypatch):
    import EvoScientist.cli.tui_interactive as tui_mod

    app = _StubApp()
    ctx = CommandContext(
        dirs=SessionDirs(TEST_WORKSPACE),
        agent="same-agent",
        thread_id="thread-1",
        ui=SimpleNamespace(),
    )
    cmd = SimpleNamespace(name="/compact")

    monkeypatch.setattr(tui_mod, "_channels_is_running", lambda: False)

    await tui_mod._sync_tui_command_completion(app, ctx, "same-agent", cmd)

    assert app._agent_loader.adopt_calls == []
    assert app.model_updates == []
    assert app.refresh_calls == [True]


async def test_sync_tui_command_completion_skips_unmounted_app(monkeypatch):
    import EvoScientist.cli.tui_interactive as tui_mod

    app = _StubApp()
    app._exiting = True
    ctx = CommandContext(
        dirs=SessionDirs(TEST_WORKSPACE),
        agent="new-agent",
        thread_id="thread-1",
        ui=SimpleNamespace(),
    )
    cmd = SimpleNamespace(name="/exit")

    monkeypatch.setattr(tui_mod, "_channels_is_running", lambda: True)

    await tui_mod._sync_tui_command_completion(app, ctx, "old-agent", cmd)

    assert app._agent_loader.adopt_calls == []
    assert app.model_updates == []
    assert app.refresh_calls == []
    assert app._channel_runtime.agent is None
    assert app._channel_runtime.thread_id is None


async def test_sync_tui_rebinds_runtime_on_thread_rotation_without_agent_swap(
    monkeypatch,
):
    """Regression: ``/new`` and ``/resume`` rotate ``app._conversation_tid``
    without swapping the agent.  The runtime must still pick up the new
    thread id so the bus contract stays consistent with serve mode."""
    import EvoScientist.cli.tui_interactive as tui_mod

    app = _StubApp()
    app._conversation_tid = "rotated-thread"
    app._agent_loader.agent = "same-agent"
    app._channel_runtime.bind("same-agent", "old-thread")
    ctx = CommandContext(
        dirs=SessionDirs(TEST_WORKSPACE),
        agent="same-agent",
        thread_id="rotated-thread",
        ui=SimpleNamespace(),
    )
    cmd = SimpleNamespace(name="/new")

    monkeypatch.setattr(tui_mod, "_channels_is_running", lambda: True)

    await tui_mod._sync_tui_command_completion(app, ctx, "same-agent", cmd)

    assert app._channel_runtime.agent == "same-agent"
    assert app._channel_runtime.thread_id == "rotated-thread"
