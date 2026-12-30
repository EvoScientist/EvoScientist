"""Regression tests for issue #301: banner position after /new.

A turn anchors the chat to its end, and Textual keeps an anchored widget there
also when its content fits: after ``/new`` had removed a long conversation,
``scroll_y`` was negative (observed: ``-7``) and the welcome banner was pushed
below the top.

These tests boot the real TUI class via Textual's pilot so they exercise the
actual production code path.
"""

from __future__ import annotations

import pytest

pytest.importorskip("textual")

from tests.fakes.common import FakeGraphGateway
from tests.fakes.tui import (
    FINISHED_REPLY,
    capture_app,
    finish_turns,
    prepare_app,
    submit,
)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_clear_chat_resets_scroll_after_long_anchored_conversation(
    monkeypatch, workspace
):
    """Repro of issue #301: clear after a long anchored stream → banner on top."""

    from textual.containers import VerticalScroll
    from textual.widgets import Static

    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        chat = app.query_one("#chat", VerticalScroll)
        welcome = app.query_one("#welcome", Static)

        for i in range(80):
            await chat.mount(Static(f"prior message {i}\n" * 2))
        await pilot.pause()
        chat.scroll_end(animate=False)
        await pilot.pause()
        chat.anchor()
        await pilot.pause()

        assert chat.scroll_y > 0, "precondition: viewport must be scrolled"

        app.clear_chat()
        assert chat.scroll_y == 0, "an empty window would be drawn first"
        app._append_system("New session: tid", style="green")
        await pilot.pause()
        await pilot.pause()

        _assert_banner_at_top(chat, welcome, label="after /new on long anchored convo")
        assert len(chat.children) == 2


async def test_clear_chat_with_anchor_released_also_resets(monkeypatch, workspace):
    """User scrolled up (anchor released) before /new → still lands at top."""

    from textual.containers import VerticalScroll
    from textual.widgets import Static

    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        chat = app.query_one("#chat", VerticalScroll)
        welcome = app.query_one("#welcome", Static)

        for i in range(80):
            await chat.mount(Static(f"msg {i}\n" * 2))
        await pilot.pause()
        chat.anchor()
        chat.scroll_to(y=80, animate=False, immediate=True)
        await pilot.pause()

        app.clear_chat()
        app._append_system("New session: tid", style="green")
        await pilot.pause()
        await pilot.pause()

        _assert_banner_at_top(chat, welcome, label="after /new with released anchor")
        assert len(chat.children) == 2


async def test_clear_chat_then_full_user_turn_keeps_banner_at_top(
    monkeypatch, workspace
):
    """Repro of the user-reported scenario: clear → mount welcome banner →
    mount new-session → a full turn, in a normal-sized terminal where the
    resulting content fits in the viewport.
    """

    from textual.containers import VerticalScroll
    from textual.widgets import Static

    app = await capture_app(monkeypatch, workspace)
    # Tall-ish terminal: welcome + a few messages must fit in the
    # viewport, mirroring the user's manual-test setup.
    async with app.run_test(size=(80, 40)) as pilot:
        await pilot.pause()
        chat = app.query_one("#chat", VerticalScroll)
        welcome = app.query_one("#welcome", Static)

        # Long conversation, then /new.
        for i in range(80):
            await chat.mount(Static(f"prior message {i}\n" * 2))
        await pilot.pause()
        chat.scroll_end(animate=False)
        chat.anchor()
        await pilot.pause()

        app.clear_chat()
        # Render the actual banner (not the empty placeholder) and add
        # the /new system message — this is exactly what
        # ``start_new_session`` does after clearing.
        app._render_welcome()
        app._append_system("New session: tid", style="green")
        await pilot.pause()
        await pilot.pause()

        prepare_app(app, workspace, FakeGraphGateway(events=FINISHED_REPLY))
        await submit(app, "hello")
        await finish_turns(app, pilot)
        await pilot.pause()

        _assert_banner_at_top(
            chat,
            welcome,
            label=(
                f"after full /new → user msg → reply "
                f"(max={chat.max_scroll_y}, "
                f"viewport={chat.scrollable_content_region.height}, "
                f"content={chat.content_size.height})"
            ),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_banner_at_top(chat, welcome, label: str = "") -> None:
    """Assert the welcome banner is the first child and visible near the top.

    Textual layout can leave ``scroll_y`` at 0 or 1 depending on runner/font
    metrics when the welcome + a single message fill the viewport edge.  The
    regression we care about is a negative ``scroll_y`` that pushes the banner
    out of view (issue #301), so we bound the value instead of requiring 0.
    """
    suffix = f" ({label})" if label else ""
    assert chat.children[0] is welcome, f"welcome must remain first child{suffix}"
    assert chat.scroll_y >= 0, (
        f"banner must not be pushed below the top{suffix}, scroll_y={chat.scroll_y}"
    )
    assert chat.scroll_y <= 1, (
        f"banner must stay at top{suffix}, scroll_y={chat.scroll_y}"
    )


async def test_agent_shell_notices_are_shown_in_the_app(monkeypatch, workspace):
    """Textual hides terminal output while the app runs, so the hint and the
    server-python warning must reach the user as notifications."""
    from EvoScientist.cli import tui_interactive as tui_mod

    notice = "Run `EvoSci setup` [/x]"
    asked: list = []
    monkeypatch.setattr(
        tui_mod,
        "_agent_shell_notices",
        lambda *a, **k: asked.append((a, k)) or [notice],
    )
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        (shown,) = [n for n in app._notifications if n.message == notice]
        assert shown.severity == "warning"
        assert shown.markup is False
    # For the turns' own backend: the --dangerous note depends on it, and
    # the server's sandbox on the session's dangerous_mode.
    assert asked == [(("local",), {"dangerous": False})]


@pytest.mark.parametrize("smaller", [(80, 24), (40, 80)])
async def test_a_pinned_chat_stays_at_the_top_while_it_fits(
    monkeypatch, workspace, smaller
):
    """As when a larger window, or an answered approval, leaves room to spare."""
    from textual.widgets import Static

    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        chat = app.query_one("#chat")
        await chat.mount(Static("word " * 800))
        await pilot.pause()
        chat.anchor()
        await pilot.resize_terminal(80, 80)
        await pilot.pause()
        assert (chat.max_scroll_y, chat.scroll_y) == (0, 0)

        await pilot.resize_terminal(*smaller)
        await pilot.pause()
        assert chat.scroll_y == chat.max_scroll_y > 0
