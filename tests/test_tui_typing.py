"""A dialog takes the keyboard, so it waits until the user has stopped typing."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("textual")

import EvoScientist.cli.tui_interactive as tui_mod
from tests.fakes.common import FakeGraphGateway, no_config_rule
from tests.fakes.tui import (
    APPROVE,
    ASK,
    DONE,
    FINISHED_REPLY,
    approval_interrupt,
    capture_app,
    finish_turns,
    prepare_app,
)


async def _until(condition, seconds=10) -> None:
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.mark.parametrize(
    ("pause", "dialog", "keys", "answer"),
    [
        (approval_interrupt(1), "ApprovalWidget", ["y"], {"decisions": APPROVE}),
        (
            ASK,
            "AskUserWidget",
            ["o", "k", "enter"],
            {"answers": ["ok"], "status": "answered"},
        ),
    ],
    ids=["approval", "question"],
)
async def test_a_dialog_opens_two_seconds_after_the_last_key(
    monkeypatch, workspace, pause, dialog, keys, answer
):
    no_config_rule(monkeypatch)
    app = await capture_app(monkeypatch, workspace)
    clock = SimpleNamespace(now=0, monotonic=lambda: clock.now)
    monkeypatch.setattr(tui_mod, "time", clock)
    finish = asyncio.Event()

    async def _stream(_request):
        if len(gateway.requests) <= 2:
            yield pause
            yield DONE
            return
        await _until(finish.is_set, 30)  # outlasts the checks below
        for event in FINISHED_REPLY:
            yield event

    gateway = FakeGraphGateway(stream=_stream)
    async with app.run_test(size=(80, 32)) as pilot:
        prepare_app(app, workspace, gateway)
        chat, prompt = app.query_one("#chat"), app.query_one("#prompt")
        row, completions = app.query_one("#input-row"), app.query_one("#completions")

        async def _type(*typed):
            clock.now += 1.5
            await pilot.pause(0.2)
            await pilot.press(*typed)

        await _type("g", "o", "enter")
        await _until(lambda: row.border_title)
        await _type("n", "e", "x", "t", "enter")
        await _type("/")
        # Every key counts, also one that changes no text, wherever it goes.
        await pilot.click("#chat")
        assert chat.has_focus
        assert completions.display
        await _type("down")
        await _type()
        assert not app.query(dialog)

        clock.now += 0.5
        # The second one follows at once: an answer is no typing.
        for runs in (2, 3):
            await _until(lambda: app.query(f"{dialog}:focus-within"))
            # Only the dialog makes the chat longer than the screen.
            await _until(lambda: chat.max_scroll_y)
            await _until(lambda: chat.can_view_entire(app.query_one(dialog)))
            assert not row.border_title
            # Not even Tab brings the list back: it would take the arrow keys.
            await pilot.press("tab")
            assert not completions.display
            await pilot.press(*keys)
            await _until(lambda runs=runs: len(gateway.requests) == runs)

        # The run goes on: the chat fits again, and the input has the keyboard.
        await _until(lambda: (chat.scroll_y, chat.max_scroll_y) == (0, 0))
        await pilot.press(*"hi")
        assert prompt.text == "/hi"
        finish.set()
        await finish_turns(app, pilot)
    resume = {pause["interrupt_id"]: answer}
    assert [r.message.resume for r in gateway.requests[1:3]] == [resume, resume]
    assert gateway.requests[3].message == "next"
