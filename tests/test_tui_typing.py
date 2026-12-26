"""A dialog takes the keyboard, so it waits until the user has stopped typing."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("textual")

from textual.events import Event, Key, Paste

import EvoScientist.cli.tui_interactive as tui_mod
from EvoScientist.cli import clipboard
from EvoScientist.cli.widgets.approval_widget import ApprovalWidget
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
        # The input holds a draft, so the arrow keys have to pick an answer. They
        # start where they do without one: Down goes to "Reject".
        (
            approval_interrupt(1),
            "ApprovalWidget",
            ["down", "up", "enter"],
            {"decisions": APPROVE},
        ),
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


@pytest.mark.parametrize(
    ("draft", "keys", "sent"),
    [
        # An input method hands over a phrase only once it is complete.
        ("", ["\u4f60", "\u597d", "enter"], ["\u4f60\u597d"]),
        ("", [Paste("plot it"), "enter"], ["plot it"]),
        ("", ["ctrl+v", "enter"], ["plot it"]),
        ("", ["a", "n", "y", "enter"], ["any"]),
        ("", ["3", "backspace", "n", "o", "enter"], ["no"]),
        # Both of them quick keys, but the first has no time to answer.
        ("", [Key("1", "1"), Key("2", "2"), "enter"], ["12"]),
        ("plot ", ["a", "l", "l", "enter"], ["plot all"]),
        ("plot it", ["enter"], ["plot it"]),
        ("plot itt", ["up", "backspace", "enter"], ["plot it"]),
    ],
    ids=[
        "a phrase",
        "a paste",
        "a paste by the app",
        "a word that starts with a quick key",
        "a quick key taken back",
        "a word at once",
        "more of a draft",
        "a finished draft",
        "an edit of a draft after an arrow key",
    ],
)
async def test_an_open_approval_gives_way_to_typing(
    monkeypatch, workspace, draft, keys, sent
):
    no_config_rule(monkeypatch)
    monkeypatch.setattr(clipboard, "get_clipboard_text", lambda: "plot it")
    app = await capture_app(monkeypatch, workspace)
    clock = SimpleNamespace(now=0, monotonic=lambda: clock.now)
    monkeypatch.setattr(tui_mod, "time", clock)

    async def _stream(_request):
        if len(gateway.requests) <= 2:
            yield approval_interrupt(len(gateway.requests))
            yield DONE
            return
        for event in FINISHED_REPLY:
            yield event

    gateway = FakeGraphGateway(stream=_stream)
    async with app.run_test(size=(80, 32)) as pilot:
        prepare_app(app, workspace, gateway)
        row = app.query_one("#input-row")

        async def _type(*typed):
            for key in typed:
                if isinstance(key, Event):
                    app.post_message(key)
                else:
                    await pilot.press(key)
            await _until(lambda: row.border_title)
            assert not app.query("ApprovalWidget:focus-within")
            clock.now += 2
            await _until(lambda: app.query("ApprovalWidget:focus-within"))

        await _type("g", "o", "enter", *draft)
        await _type(*keys)
        await _type("k", "enter")  # Nothing is left from the first time.
        await _type("space")  # Not a draft.
        assert len(gateway.requests) == 1

        # What the command palette gets is not for the input.
        await pilot.press("ctrl+p", "k")
        await app.pop_screen()
        await pilot.press("y")
        await _until(lambda: len(gateway.requests) == 2)

        # Over a draft, Down and Enter refuse as they do without one.
        await _until(lambda: app.query("ApprovalWidget:focus-within"))
        await _type("x")
        await pilot.press("down", "enter")
        await finish_turns(app, pilot)
    assert gateway.requests[1].message.resume == {"approval-1": {"decisions": APPROVE}}
    assert [request.message for request in gateway.requests[2:]] == [*sent, "k"]


@pytest.mark.parametrize(
    ("keys", "decisions", "for_the_session"),
    [
        ("a enter", APPROVE, True),
        ("home 3 enter", APPROVE, True),  # Home comes back unused.
        ("a down enter", APPROVE, False),
        ("y down enter", APPROVE, False),
        ("1 down enter", APPROVE, False),
        ("n enter", None, False),
        ("2 enter", None, False),
        ("down enter a", None, False),
    ],
)
async def test_an_approval_takes_its_keys_in_order(
    monkeypatch, workspace, keys, decisions, for_the_session
):
    """Also when they arrive at once. Only Enter approves for the session."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        widget = ApprovalWidget([{"name": "execute", "args": {}}])
        await app.query_one("#chat").mount(widget)
        answer = asyncio.ensure_future(app._wait_for_approval(widget))
        await _until(lambda: widget.has_focus)
        for key in keys.split():
            app.post_message(Key(key, key if len(key) == 1 else None))
        decided = await asyncio.wait_for(answer, 10)
    assert decided.decisions == decisions
    assert decided.auto_approve_session is for_the_session
