"""Text typed while the agent works does not answer what it stops to ask."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import questionary
from prompt_toolkit import PromptSession
from prompt_toolkit.application import create_app_session, get_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.output import DummyOutput

from EvoScientist.cli.tui_runtime import run_streaming
from EvoScientist.stream import display as display_mod
from tests.fakes.common import FakeGraphGateway, interrupt_event, no_config_rule

ENTER = "\r"
ESCAPE = "\x1b"
CTRL_B = "\x02"  # Left, in a line.
CTRL_C = "\x03"
CTRL_D = "\x04"
CTRL_P = "\x10"  # Up, for a list.
BACKSPACE = "\x7f"
NEW_LINE = ESCAPE + ENTER  # Alt+Enter
PASTE_START, PASTE_END = ESCAPE + "[200~", ESCAPE + "[201~"
UP, DOWN = ESCAPE + "[A", ESCAPE + "[B"
SHIFT_PAGE_UP = ESCAPE + "[5;2~"  # prompt_toolkit has no binding for it.
REJECT = DOWN + ENTER
STOP = display_mod.request_stream_cancel
QUESTION = {
    "type": "ask_user",
    "interrupt_id": "q1",
    "questions": [{"question": "Which data?"}],
}
APPROVED = {"decisions": [{"type": "approve"}]}


class _Output(DummyOutput):
    marks_pastes = False

    def enable_bracketed_paste(self) -> None:
        self.marks_pastes = True

    def disable_bracketed_paste(self) -> None:
        self.marks_pastes = False


@pytest.fixture
def terminal(monkeypatch):
    no_config_rule(monkeypatch)
    monkeypatch.setattr(display_mod, "_session_auto_approve", False)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    with (
        create_pipe_input() as keys,
        create_app_session(input=keys, output=_Output()),
    ):
        yield keys


def _run_turn(monkeypatch, terminal, *pauses) -> tuple[str, list, list[int]]:
    """Run a turn that stops at *pauses*: an event, what is typed before its
    question opens, one part a second, and the keys pressed each time it is open.
    STOP as an event or a part stops the turn from outside.

    Returns the reply, what resumed the turn and when each question opened.
    """
    pauses, typed, answers, waited = iter(pauses), iter(()), iter(()), []
    clock = SimpleNamespace(now=0, monotonic=lambda: clock.now)
    monkeypatch.setattr(display_mod, "time", clock, raising=False)
    raw_modes = []
    read_keys = terminal.read_keys

    @contextmanager
    def _raw_mode():
        raw_modes.append(True)
        yield
        raw_modes.pop()

    def _read_a_second_later():
        clock.now += 1
        if raw_modes:  # Else a terminal keeps a line to itself until Enter.
            part = next(typed, "")
            if part is STOP:
                STOP()
                part = ""
            if not get_app_session().output.marks_pastes:
                part = part.replace(PASTE_START, "").replace(PASTE_END, "")
            terminal.send_text(part)
        return read_keys()

    monkeypatch.setattr(terminal, "raw_mode", _raw_mode)
    monkeypatch.setattr(terminal, "read_keys", _read_a_second_later)

    def _answered(prompt):
        def _open(*args, **kwargs):
            question = prompt(*args, **kwargs)
            ask = question.ask_async

            def _ask():
                waited.append(clock.now)
                terminal.send_text("".join(typed) + next(answers))
                return ask()

            question.ask_async = _ask
            return question

        return _open

    for name in ("select", "text"):
        monkeypatch.setattr(questionary, name, _answered(getattr(questionary, name)))

    async def _stream(_request):
        nonlocal typed, answers
        done = ({"type": "done", "response": ""}, [])
        event, parts, *keys = next(pauses, done)
        typed, answers, clock.now = iter(parts), iter(keys), 0
        if event is STOP:
            STOP()
        yield event

    gateway = FakeGraphGateway(stream=_stream)
    reply = run_streaming(
        ui_backend="cli",
        agent=MagicMock(),
        message="go",
        thread_id="t1",
        show_thinking=False,
        interactive=True,
        gateway=gateway,
    )
    return reply, [request.message.resume for request in gateway.requests[1:]], waited


@pytest.mark.parametrize(
    ("last", "resumed"),
    [
        ((interrupt_event(2), [], REJECT + "next" + ENTER), []),
        (
            (QUESTION, [], CTRL_D + "next" + ENTER),
            [{"q1": {"status": "cancelled"}}],
        ),
    ],
    ids=["declined", "goes on after Ctrl+D"],
)
def test_typed_text_answers_nothing_and_goes_to_the_next_prompt(
    monkeypatch, terminal, capsys, last, resumed
):
    _reply, resumes, waited = _run_turn(
        monkeypatch,
        terminal,
        (QUESTION, ["pl", "", "ot it\n", "", ESCAPE], "the old one" + ENTER + "f"),
        # Typed into an approval, "k" picks "Approve all (session)".
        (interrupt_event(1), ["", "ork\n"], ENTER),
        last,
    )
    answered = {"answers": ["the old one"], "status": "answered"}
    assert resumes == [{"q1": answered}, {"i1": APPROVED}, *resumed]
    # Two seconds after the last key, or at the first look when nobody types.
    assert waited == [7, 4, 1]
    assert capsys.readouterr().out.count("stop typing") == 2
    terminal.send_text(ENTER * 3)  # A lost line must fail the test, not hang it.
    sent = [PromptSession().prompt() for _ in range(3)]
    assert sent == ["plot it", "fork", "next"]


@pytest.mark.parametrize(
    ("typed_ahead", "keys", "opened", "sent"),
    [
        ("", "\u4f60\u597d" + ENTER, [1, 5], ["\u4f60\u597d"]),
        ("", PASTE_START + "plot it" + PASTE_END + ENTER, [1, 5], ["plot it"]),
        ("", "j" + ENTER, [1, 5], ["j"]),
        ("", "k" + ENTER, [1, 5], ["k"]),
        ("", ESCAPE + "a" + ENTER, [1, 5], ["a"]),
        ("", ESCAPE + NEW_LINE + "a" + ENTER, [1, 5], ["\na"]),
        ("plot it", ENTER, [3, 7], ["plot it"]),
        (PASTE_START + "plot\nit" + PASTE_END, ENTER, [3, 7], ["plot\nit"]),
        ("plot itt", UP + BACKSPACE + ENTER, [3, 7], ["plot it"]),
        ("plot t", CTRL_B + "i" + ENTER, [3, 7], ["plot it"]),
        ("plot that", ESCAPE + BACKSPACE + "it" + ENTER, [3, 7], ["plot it"]),
        ("plot now", ESCAPE + "b" + "it " + ENTER, [3, 7], ["plot it now"]),
        ("plot it" + NEW_LINE, ENTER, [3, 7], ["plot it\n"]),
        # Ctrl+Q inserts the next key as it is, Ctrl+] looks for it in the line.
        ("plot it" + "\x11" + ENTER, ENTER, [3, 7], ["plot it\r"]),
        ("plot it" + "\x1d" + ENTER, ENTER, [3, 7], ["plot it"]),
    ],
    ids=[
        "a phrase",
        "a paste",
        "j",
        "k",
        "a letter after Escape",
        "a new line first",
        "a finished draft",
        "a pasted draft",
        "an edit of a draft after an arrow key",
        "a letter put into a draft",
        "a word taken from a draft",
        "a word put into a draft",
        "a draft that ends in a new line",
        "a draft with a quoted Enter",
        "a draft searched for an Enter",
    ],
)
def test_an_open_choice_gives_way_to_typing(
    monkeypatch, terminal, typed_ahead, keys, opened, sent
):
    _reply, resumes, waited = _run_turn(
        monkeypatch, terminal, (interrupt_event(1), [typed_ahead], keys, REJECT)
    )
    assert resumes == []
    assert waited == opened
    terminal.send_text("next" + ENTER * 3)  # A lost line must not hang the test.
    chat_keys = KeyBindings()
    chat_keys.add("escape", "enter")(lambda event: event.current_buffer.newline())
    chat = PromptSession(key_bindings=chat_keys)
    expected = [*sent, "next"]
    assert [chat.prompt() for _ in expected] == expected


@pytest.mark.parametrize(
    ("typed_ahead", "keys", "resumed", "sent"),
    [
        # Over a draft, either arrow key goes to "Reject".
        ("plot", ESCAPE + SHIFT_PAGE_UP + ESCAPE + DOWN + ENTER, [], "plot it"),
        ("plot", UP + ENTER, [], "plot it"),
        ("plot", CTRL_P + ENTER, [], "plot it"),
        (UP, ENTER, [{"i1": APPROVED}], " it"),
    ],
    ids=[
        "Down over a draft",
        "Up over a draft",
        "Ctrl+P over a draft",
        "an arrow key is no draft",
    ],
)
def test_an_open_choice_is_answered(
    monkeypatch, terminal, typed_ahead, keys, resumed, sent
):
    _reply, resumes, _waited = _run_turn(
        monkeypatch, terminal, (interrupt_event(1), [typed_ahead], keys)
    )
    assert resumes == resumed
    terminal.send_text(" it" + ENTER)
    assert PromptSession().prompt() == sent


@pytest.mark.parametrize(
    ("asked", "resumed", "pauses"),
    [
        (0, 0, [(QUESTION, ["o", "k\n" + CTRL_C], "the old one" + ENTER)]),
        (0, 0, [(QUESTION, ["ok\n", STOP], "the old one" + ENTER)]),
        (1, 0, [(QUESTION, ["ok\n"], CTRL_C)]),
        (1, 0, [(QUESTION, ["ok\n"], "the old one" + ENTER + CTRL_C)]),
        (1, 0, [(interrupt_event(1), [], "ok" + CTRL_C)]),
        (1, 1, [(QUESTION, ["ok\n"], "the old one" + ENTER), (STOP, [], "")]),
    ],
    ids=[
        "Ctrl+C before a question",
        "from outside before a question",
        "Ctrl+C at a question",
        "Ctrl+C together with the answer",
        "Ctrl+C after typing at a question",
        "from outside later on",
    ],
)
def test_a_stop_ends_the_turn_and_drops_the_typed_text(
    monkeypatch, terminal, asked, resumed, pauses
):
    reply, resumes, waited = _run_turn(monkeypatch, terminal, *pauses)
    assert reply == "[Stopped.]"
    assert (len(waited), len(resumes)) == (asked, resumed)
    terminal.send_text("next" + ENTER)
    assert PromptSession().prompt() == "next"


@pytest.mark.parametrize("stdin", [SimpleNamespace(isatty=lambda: False), None])
def test_input_that_nobody_types_is_the_answer(monkeypatch, terminal, stdin):
    monkeypatch.setattr(sys, "stdin", stdin)
    _reply, resumes, _waited = _run_turn(
        monkeypatch, terminal, (interrupt_event(1), [ENTER], REJECT)
    )
    assert resumes == [{"i1": APPROVED}]
