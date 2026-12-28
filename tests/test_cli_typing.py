"""Text typed while the agent works does not answer what it stops to ask."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import questionary
from prompt_toolkit import PromptSession
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from EvoScientist.cli.tui_runtime import run_streaming
from EvoScientist.stream import display as display_mod
from tests.fakes.common import FakeGraphGateway, interrupt_event, no_config_rule

ENTER = "\r"
ESCAPE = "\x1b"
CTRL_C = "\x03"
CTRL_D = "\x04"
REJECT = ESCAPE + "[B" + ENTER
STOP = display_mod.request_stream_cancel
QUESTION = {
    "type": "ask_user",
    "interrupt_id": "q1",
    "questions": [{"question": "Which data?"}],
}
APPROVED = {"decisions": [{"type": "approve"}]}


@pytest.fixture
def terminal(monkeypatch):
    no_config_rule(monkeypatch)
    monkeypatch.setattr(display_mod, "_session_auto_approve", False)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    with (
        create_pipe_input() as keys,
        create_app_session(input=keys, output=DummyOutput()),
    ):
        yield keys


def _run_turn(monkeypatch, terminal, *pauses) -> tuple[str, list, list[int]]:
    """Run a turn that stops at *pauses*: an event, what is typed before its
    question opens, one part a second, and the keys pressed once it is open.
    STOP as an event or a part stops the turn from outside.

    Returns the reply, what resumed the turn and how long each question waited.
    """
    pauses, typed, answer, waited = iter(pauses), iter(()), "", []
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
            else:
                terminal.send_text(part)
        return read_keys()

    monkeypatch.setattr(terminal, "raw_mode", _raw_mode)
    monkeypatch.setattr(terminal, "read_keys", _read_a_second_later)

    def _answered(prompt):
        def _open(*args, **kwargs):
            question = prompt(*args, **kwargs)
            question.application.pre_run_callables += [
                lambda: waited.append(clock.now),
                lambda: terminal.send_text("".join(typed) + answer),
            ]
            return question

        return _open

    for name in ("select", "text"):
        monkeypatch.setattr(questionary, name, _answered(getattr(questionary, name)))

    async def _stream(_request):
        nonlocal typed, answer
        done = ({"type": "done", "response": ""}, [], "")
        event, parts, answer = next(pauses, done)
        typed, clock.now = iter(parts), 0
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
    ("asked", "resumed", "pauses"),
    [
        (0, 0, [(QUESTION, ["o", "k\n" + CTRL_C], "the old one" + ENTER)]),
        (0, 0, [(QUESTION, ["ok\n", STOP], "the old one" + ENTER)]),
        (1, 0, [(QUESTION, ["ok\n"], CTRL_C)]),
        (1, 0, [(QUESTION, ["ok\n"], "the old one" + ENTER + CTRL_C)]),
        (1, 1, [(QUESTION, ["ok\n"], "the old one" + ENTER), (STOP, [], "")]),
    ],
    ids=[
        "Ctrl+C before a question",
        "from outside before a question",
        "Ctrl+C at a question",
        "Ctrl+C together with the answer",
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
