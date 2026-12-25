"""A question asked while the classic CLI's input prompt is open gets every key."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest
import questionary
from prompt_toolkit import PromptSession
from prompt_toolkit.application import create_app_session, in_terminal
from prompt_toolkit.application.current import get_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.patch_stdout import patch_stdout

from EvoScientist.runtime import AsyncRuntime
from EvoScientist.stream import display as display_mod

DOWN = "\x1b[B"
ENTER = "\r"
SCOPE = "question-over-input-prompt"


async def _until(condition) -> None:
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.fixture
def runtime():
    with AsyncRuntime() as owned:
        yield owned
    display_mod.discard_stream_cancel(SCOPE)


@pytest.fixture
def terminal():
    with (
        create_pipe_input() as keys,
        create_app_session(input=keys, output=DummyOutput()),
    ):
        yield keys


def _input_prompt() -> PromptSession:
    # With its own output, the prompt works the same whatever TERM is.
    session = PromptSession(output=get_app_session().output)
    # Half a second after a key, a prompt collects what is left of an escape
    # sequence. The Windows pipe input would also give it the question's keys.
    session.app.ttimeoutlen = 0
    return session


def _ask(runtime: AsyncRuntime):
    """Ask from a worker thread, as a turn of the classic CLI does."""
    question = questionary.select("Approval required", choices=["Approve", "Reject"])
    answer = asyncio.create_task(
        asyncio.to_thread(
            display_mod._run_owned_questionary_prompt,
            question,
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
        for key in (DOWN, ENTER):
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


async def test_stop_before_the_question_shows_does_not_hang_the_input_prompt(
    runtime, terminal, monkeypatch
):
    session = _input_prompt()
    typed = asyncio.create_task(session.prompt_async("> "))
    await _until(lambda: session.app.is_running)

    # Something else holds the terminal, so the question has to wait for it.
    held, waiting, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def _hold_terminal() -> None:
        async with in_terminal():
            held.set()
            await release.wait()

    @asynccontextmanager
    async def _in_terminal_after_signal():
        # Runs on this loop, and set() wakes the test only at the next await:
        # by then in_terminal() waits for its turn.
        waiting.set()
        async with in_terminal():
            yield

    holder = asyncio.create_task(_hold_terminal())
    await held.wait()
    monkeypatch.setattr(
        "prompt_toolkit.application.in_terminal", _in_terminal_after_signal
    )
    question, answer = _ask(runtime)
    async with asyncio.timeout(10):
        await waiting.wait()
    assert not question.is_running
    display_mod.request_stream_cancel(SCOPE)
    with pytest.raises(display_mod._StreamPromptCancelled):
        await answer
    release.set()
    await holder

    terminal.send_text("next" + ENTER)
    async with asyncio.timeout(10):
        assert await typed == "next"
    assert not question.is_running


class _SlowTerminal(DummyOutput):
    """Keeps what is written, and is slow to say where the cursor is."""

    responds_to_cpr = True

    def __init__(self, keys) -> None:
        self.keys = keys
        self.text = ""

    def write(self, data: str) -> None:
        self.text += data

    def get_rows_below_cursor_position(self) -> int:
        raise NotImplementedError

    def ask_for_cpr(self) -> None:
        asyncio.get_running_loop().call_later(0.3, self.keys.send_text, "\x1b[1;1R")


async def test_what_was_printed_before_the_question_shows_before_it(runtime):
    with (
        create_pipe_input() as keys,
        create_app_session(input=keys, output=_SlowTerminal(keys)) as app_session,
        patch_stdout(),
    ):
        session = _input_prompt()
        typed = asyncio.create_task(session.prompt_async("> "))
        await _until(lambda: session.app.is_running)
        await session.app.renderer.wait_for_cpr_responses()
        # What is printed right after this line is held back.
        print("working")
        await _until(lambda: "working" in app_session.output.text)
        print("command to approve")

        question, answer = _ask(runtime)
        await _until(lambda: question.is_running)
        assert "command to approve" in app_session.output.text

        keys.send_text(DOWN + ENTER)
        async with asyncio.timeout(10):
            assert await answer == "Reject"
        keys.send_text("next" + ENTER)
        async with asyncio.timeout(10):
            assert await typed == "next"


async def test_question_without_an_input_prompt(runtime, terminal):
    question, answer = _ask(runtime)
    await _until(lambda: question.is_running)
    terminal.send_text(DOWN + ENTER)
    async with asyncio.timeout(10):
        assert await answer == "Reject"
