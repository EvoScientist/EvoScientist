"""A question asked while the classic CLI's input prompt is open gets every key."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import questionary
from prompt_toolkit import PromptSession
from prompt_toolkit.application.current import get_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.input.typeahead import get_typeahead
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.patch_stdout import patch_stdout

from EvoScientist.runtime import AsyncRuntime
from EvoScientist.stream import display as display_mod

BACKSPACE = "\x7f"
CTRL_C = "\x03"
DOWN = "\x1b[B"
ENTER = "\r"
SCOPE = "question-over-input-prompt"


async def _until(condition) -> None:
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.fixture
async def runtime(terminal):
    # Async, and closed before the terminal, so that an open question ends before the
    # test's loop waits for its thread.
    with AsyncRuntime() as owned:
        yield owned
        display_mod.request_stream_cancel(SCOPE)
    # Else the stop would also cancel the next test's question.
    display_mod.discard_stream_cancel(SCOPE)


class _Screen(DummyOutput):
    """Keeps what is written."""

    def __init__(self) -> None:
        self.text = ""

    def write(self, data: str) -> None:
        self.text += data


@pytest.fixture
def terminal(monkeypatch):
    # In the default session, as in the CLI: patch_stdout sees no other one.
    session = get_app_session()
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(display_mod, "TYPING_PAUSE", 0)
    with create_pipe_input() as keys:
        monkeypatch.setattr(session, "_input", keys)
        monkeypatch.setattr(session, "_output", _Screen())
        yield keys


def _input_prompt() -> PromptSession:
    # With its own output, the prompt works the same whatever TERM is.
    session = PromptSession(output=get_app_session().output)
    # Half a second after a key, a prompt collects what is left of an escape
    # sequence. The Windows pipe input would also give it the question's keys.
    session.app.ttimeoutlen = 0
    return session


def _ask(runtime: AsyncRuntime, typed: list | None = None):
    """Ask from a worker thread, as a turn of the classic CLI does."""
    question = questionary.select("Approval required", choices=["Approve", "Reject"])
    answer = asyncio.create_task(
        asyncio.to_thread(
            display_mod._run_owned_questionary_prompt,
            question,
            [] if typed is None else typed,
            runtime=runtime,
            cancel_scope=SCOPE,
        )
    )
    return question.application, answer


async def test_question_gets_every_key_while_the_input_prompt_is_open(
    runtime, terminal
):
    session = _input_prompt()
    typed = asyncio.create_task(session.prompt_async("> "))
    await _until(lambda: session.app.is_running)
    terminal.send_text("dra")
    await _until(lambda: session.default_buffer.text == "dra")

    for _ in range(5):
        question, answer = _ask(runtime)
        await _until(lambda q=question: q.is_running)
        drawn = session.app.render_counter
        session.app.invalidate()
        await _until(lambda: not session.app.invalidated)
        assert session.app.render_counter == drawn  # Not drawn over the question.
        # The second Enter must not answer the next question.
        for key in (DOWN, ENTER * 2):
            terminal.send_text(key)
            await asyncio.sleep(0.05)
        async with asyncio.timeout(10):
            assert await answer == "Reject"

    # The input prompt is back, with what was typed before the questions.
    assert not typed.done()
    terminal.send_text("ft" + ENTER)
    async with asyncio.timeout(10):
        assert await typed == "draft"


async def test_stop_ends_the_question_and_gives_the_input_prompt_back(
    runtime, terminal
):
    session = _input_prompt()
    typed = asyncio.create_task(session.prompt_async("> "))
    await _until(lambda: session.app.is_running)

    question, answer = _ask(runtime)
    await _until(lambda: question.is_running)
    display_mod.request_stream_cancel(SCOPE)
    with pytest.raises(display_mod._StreamPromptCancelled):
        await answer
    await _until(lambda: not question.is_running)

    terminal.send_text("next" + ENTER)
    async with asyncio.timeout(10):
        assert await typed == "next"


async def test_what_was_printed_before_the_question_shows_before_it(runtime, terminal):
    screen = get_app_session().output
    with patch_stdout():
        session = _input_prompt()
        typed = asyncio.create_task(session.prompt_async("> "))
        await _until(lambda: session.app.is_running)
        # What is printed right after this line is held back.
        print("working")
        await _until(lambda: "working" in screen.text)
        print("command to approve")

        question, answer = _ask(runtime)
        await _until(lambda: question.is_running)
        shown = screen.text

        terminal.send_text(DOWN + ENTER)
        async with asyncio.timeout(10):
            assert await answer == "Reject"
        terminal.send_text("next" + ENTER)
        async with asyncio.timeout(10):
            assert await typed == "next"
    assert "command to approve" in shown


async def test_typing_into_the_input_prompt_holds_the_question_back(
    runtime, terminal, monkeypatch
):
    clock = SimpleNamespace(now=0, monotonic=lambda: clock.now)
    monkeypatch.setattr(display_mod, "time", clock)
    monkeypatch.setattr(display_mod, "TYPING_PAUSE", 2)
    with patch_stdout():
        session = _input_prompt()
        line = asyncio.create_task(session.prompt_async("> "))
        await _until(lambda: session.app.is_running)
        terminal.send_text("pl")
        await _until(lambda: session.default_buffer.text == "pl")

        question, answer = _ask(runtime)
        for length, key in enumerate("ot the loss", 3):
            terminal.send_text(key)
            await _until(lambda n=length: len(session.default_buffer.text) == n)
            clock.now += 1
            await asyncio.sleep(0.1)
            assert not question.is_running
        terminal.send_text(ENTER)
        async with asyncio.timeout(10):
            assert await line == "plot the loss"
        assert not answer.done()

        clock.now += 2
        await _until(lambda: question.is_running)
        terminal.send_text(DOWN + ENTER)
        async with asyncio.timeout(10):
            assert await answer == "Reject"


@pytest.mark.parametrize(
    ("held", "keys"),
    [("plot it", ENTER), ("plot ", "it" + ENTER), ("", "plot it" + ENTER)],
    ids=["an Enter", "the rest", "all of it"],
)
async def test_an_open_question_gives_way_to_typing(runtime, terminal, held, keys):
    """What is typed goes on with the line that the input prompt holds."""
    session = _input_prompt()
    line = asyncio.create_task(session.prompt_async("> "))
    await _until(lambda: session.app.is_running)
    terminal.send_text(held)
    await _until(lambda: session.default_buffer.text == held)

    question, answer = _ask(runtime)
    await _until(lambda: question.is_running)
    terminal.send_text(keys)
    await _until(lambda: not question.is_running)
    await _until(lambda: question.is_running)
    terminal.send_text(DOWN + ENTER)
    async with asyncio.timeout(10):
        assert await answer == "Reject"
        assert await line == "plot it"


async def test_text_typed_right_after_the_answer_goes_on_with_the_line(
    runtime, terminal
):
    session = _input_prompt()
    line = asyncio.create_task(session.prompt_async("> "))
    await _until(lambda: session.app.is_running)
    terminal.send_text("dra")
    await _until(lambda: session.default_buffer.text == "dra")

    question, answer = _ask(runtime)
    await _until(lambda: question.is_running)
    # In one read. The second Enter is not kept: it would send the line.
    terminal.send_text(DOWN + ENTER * 2 + "fx" + BACKSPACE + "t")
    async with asyncio.timeout(10):
        assert await answer == "Reject"
        terminal.send_text(ENTER)
        assert await line == "draft"


async def test_ctrl_c_at_a_question_that_came_back_sends_nothing(runtime, terminal):
    session = _input_prompt()
    line = asyncio.create_task(session.prompt_async("> "))
    await _until(lambda: session.app.is_running)
    terminal.send_text("plot ")
    await _until(lambda: session.default_buffer.text == "plot ")

    question, answer = _ask(runtime)
    await _until(lambda: question.is_running)
    terminal.send_text("it" + ENTER)
    await _until(lambda: not question.is_running)
    await _until(lambda: question.is_running)
    terminal.send_text(CTRL_C)
    async with asyncio.timeout(10):
        assert await answer is None
        await _until(lambda: session.app.is_running)
        terminal.send_text("now" + ENTER)
        assert await line == "plot now"


@pytest.mark.parametrize(
    ("prompt", "default"),
    [
        (lambda: questionary.select("Delete which?", choices=["one", "two"]), "one"),
        (lambda: questionary.confirm("Delete it?"), True),
    ],
    ids=["a list", "a yes/no question"],
)
async def test_a_picker_does_not_take_what_is_typed_at_the_question(
    runtime, terminal, prompt, default
):
    picker = prompt()
    picker.application.ttimeoutlen = 0  # As for the input prompt.
    picked = asyncio.create_task(picker.ask_async())
    await _until(lambda: picker.application.is_running)

    typed = []
    question, answer = _ask(runtime, typed)
    await _until(lambda: question.is_running)
    # "j" would move in the list, and "n" answer the yes/no question.
    terminal.send_text("just now" + ENTER)
    await _until(lambda: not question.is_running)
    await _until(lambda: question.is_running)
    terminal.send_text(DOWN + ENTER * 2 + "just now")  # The end is typed too early.
    async with asyncio.timeout(10):
        assert await answer == "Reject"
        # Nor does the next prompt, which can be a picker too.
        assert not typed + get_typeahead(terminal)
        terminal.send_text(ENTER)
        assert await picked == default
