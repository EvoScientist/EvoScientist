"""A dialog takes the keyboard, so it waits until the user has stopped typing."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("textual")

from textual.events import AppBlur, Event, Key, Paste

import EvoScientist.cli.tui_interactive as tui_mod
from EvoScientist.cli import clipboard
from EvoScientist.cli.widgets.ask_user_widget import AskUserWidget
from tests.fakes.common import FakeGraphGateway, no_config_rule
from tests.fakes.tui import (
    APPROVE,
    DONE,
    FINISHED_REPLY,
    approval_interrupt,
    capture_app,
    choices_interrupt,
    finish_turns,
    pausing_stream,
    prepare_app,
)

TWO_APPROVALS = [
    [approval_interrupt(1)],
    [approval_interrupt(2)],
    FINISHED_REPLY,
    FINISHED_REPLY,
]


async def _until(condition, seconds=10) -> None:
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.01)


def _shown(app) -> str:
    return " ".join(str(widget.render()) for widget in app.query("Static"))


def _typing_at(app, pilot, clock, dialog):
    """Types what is no answer: *dialog* waits for a pause, and opens again."""

    async def _type(*typed):
        for key in typed:
            if isinstance(key, Event):
                app.post_message(key)
            else:
                await pilot.press(key)
        await _until(lambda: app.query_one("#input-row").border_title)
        assert not app.query(f"{dialog}:focus-within")
        assert "Esc" not in _shown(app)
        clock.now += 2
        await _until(lambda: app.query(f"{dialog}:focus-within"))
        assert "Esc" in _shown(app)

    return _type


@pytest.mark.parametrize(
    ("pause", "dialog", "keys", "answer"),
    [
        # The input holds a draft, so the arrow keys have to pick an answer. Down
        # goes to the second one, as it does without a draft.
        (
            approval_interrupt(1),
            "ApprovalWidget",
            ["pageup", "super+c", "down", "up", "enter"],
            {"decisions": APPROVE},
        ),
        (
            # Longer than the screen.
            choices_interrupt(["PDF\n" * 30, "LaTeX"]),
            "AskUserWidget",
            ["down", "enter"],
            {"answers": ["LaTeX"], "status": "answered"},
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
            await _until(lambda: chat.scroll_y == chat.max_scroll_y)
            assert not row.border_title
            # Not even Tab brings the list back: it would take the arrow keys.
            await pilot.press("tab")
            assert not completions.display
            # It gives way to typing, and every key counts again.
            await pilot.press("pageup", "x")
            await _type("backspace")
            await _type()
            assert not app.query(f"{dialog}:focus-within")
            assert chat.scroll_y < chat.max_scroll_y
            clock.now += 0.5
            await _until(lambda: app.query(f"{dialog}:focus-within"))
            # The chat goes to its answers at once, and stays there.
            assert chat.scroll_y == chat.max_scroll_y
            await pilot.pause()
            assert chat.scroll_y == chat.max_scroll_y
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
        ("now ", [Key("ctrl+v", None), Key("enter", None)], ["now plot it"]),
        ("", ["a", "n", "y", "enter"], ["any"]),
        ("", ["3", "backspace", "n", "o", "enter"], ["no"]),
        # Both of them quick keys, but the first has no time to answer.
        ("", [Key("1", "1"), Key("2", "2"), "enter"], ["12"]),
        ("plot ", ["a", "l", "l", "enter"], ["plot all"]),
        ("plot it", ["enter"], ["plot it"]),
        ("plot itt", ["up", "backspace", "enter"], ["plot it"]),
        ([Paste("12\n\n34"), "shift+up"], ["shift+up", "x", "enter"], ["12x"]),
        ("plot", ["ctrl+j", "i", "t", "enter"], ["plot\nit"]),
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
        "a selection in a draft",
        "a new line in a draft",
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

    gateway = FakeGraphGateway(stream=pausing_stream(TWO_APPROVALS))
    async with app.run_test(size=(80, 32)) as pilot:
        prepare_app(app, workspace, gateway)
        _type = _typing_at(app, pilot, clock, "ApprovalWidget")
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

        # Over a draft, Up goes to "Reject" as Down does: it can be for the draft.
        await _until(lambda: app.query("ApprovalWidget:focus-within"))
        await _type("x")
        await pilot.press("up", "enter")
        await finish_turns(app, pilot)
    assert gateway.requests[1].message.resume == {"approval-1": {"decisions": APPROVE}}
    assert [request.message for request in gateway.requests[2:]] == [*sent, "k"]


async def test_an_open_question_gives_way_to_typing(monkeypatch, workspace):
    """While it shows choices. In a text field, typing is the answer."""
    no_config_rule(monkeypatch)
    monkeypatch.setattr(clipboard, "get_clipboard_text", lambda: "a paste")
    app = await capture_app(monkeypatch, workspace)
    clock = SimpleNamespace(now=0, monotonic=lambda: clock.now)
    monkeypatch.setattr(tui_mod, "time", clock)
    questions = choices_interrupt(["delete all", "keep"], ["loss"], ["PDF"])
    script = [[questions], *[FINISHED_REPLY] * 4]
    gateway = FakeGraphGateway(stream=pausing_stream(script))
    compose = AskUserWidget.compose

    def _type_while_it_mounts(self):
        app.post_message(Key("t", "t"))
        return compose(self)

    monkeypatch.setattr(AskUserWidget, "compose", _type_while_it_mounts)
    async with app.run_test(size=(80, 20)) as pilot:
        prepare_app(app, workspace, gateway)
        _type = _typing_at(app, pilot, clock, "AskUserWidget")
        chat = app.query_one("#chat")
        await pilot.press("g", "o", "enter", *"plo")
        await _until(lambda: app.query_one("#input-row").border_title)
        chat.scroll_home(animate=False)
        clock.now += 2
        await _until(lambda: "Waits until you stop typing" in _shown(app))
        assert "delete all" in _shown(app)
        assert chat.scroll_y == 0  # It waits, so the view stays.
        await _type()
        # It opened over a draft. Not every terminal tells when it has the focus again.
        await _type(AppBlur(), "enter")
        await _type(Key("ctrl+v", None), Key("enter", None))
        await _type("j")
        # At once. The next question opens over the same draft.
        await _type(Key("down", None), Key("enter", None), Key("enter", None))
        assert "loss?" in _shown(app)
        await _type("k")
        assert "your message" in _shown(app)
        # A text field and the next question come on screen after scrolling up.
        await pilot.press("pageup", "up", "enter")
        assert "your message" not in _shown(app)
        assert chat.scroll_y == chat.max_scroll_y
        # A click or Shift+Tab doesn't leave a text field, which has its own Ctrl+V.
        app.copy_to_clipboard("1")
        await pilot.press("f")
        await pilot.click(".ask-question-text")
        await pilot.press("pageup")
        assert chat.scroll_y < chat.max_scroll_y
        for key in ("shift+tab", "ctrl+v", "enter"):
            app.post_message(Key(key, None))
        await _until(lambda: "PDF?" in _shown(app))
        await pilot.pause()
        assert chat.scroll_y == chat.max_scroll_y
        for key in ("up", "enter", *"speed", "enter"):
            app.post_message(Key(key, key if len(key) == 1 else None))
        await finish_turns(app, pilot)
    answer = {"answers": ["keep", "f1", "speed"], "status": "answered"}
    assert gateway.requests[1].message.resume == {"question-1": answer}
    assert [request.message for request in gateway.requests[2:]] == [
        "plot",
        "a paste",
        "j",
    ]


@pytest.mark.parametrize(
    ("keys", "approved"),
    [
        ("a enter", 2),
        ("home 3 enter", 2),  # Home comes back unused.
        ("a down enter", 1),
        ("y down enter", 1),
        ("1 down enter", 1),
        ("n enter", 0),
        ("2 enter", 0),
        ("down enter a", 0),
    ],
)
async def test_an_approval_takes_its_keys_in_order(
    monkeypatch, workspace, keys, approved
):
    """Also when they arrive at once. Only Enter approves for the session."""
    no_config_rule(monkeypatch)
    monkeypatch.setattr(tui_mod, "TYPING_PAUSE", 0)
    app = await capture_app(monkeypatch, workspace)
    gateway = FakeGraphGateway(stream=pausing_stream(TWO_APPROVALS))
    async with app.run_test(size=(80, 32)) as pilot:
        prepare_app(app, workspace, gateway)
        await pilot.press("g", "o", "enter")
        await _until(lambda: app.query("ApprovalWidget:focus-within"))
        first = app.query_one("ApprovalWidget")
        for key in keys.split():
            app.post_message(Key(key, key if len(key) == 1 else None))
        await _until(lambda: not first.is_attached)
        await _until(lambda: app.query("ApprovalWidget:focus-within") or not app._busy)
        await pilot.press("escape")  # Refuses the second one, if it is asked.
        await finish_turns(app, pilot)
    assert [request.message.resume for request in gateway.requests[1:]] == [
        {f"approval-{n + 1}": {"decisions": APPROVE}} for n in range(approved)
    ]
