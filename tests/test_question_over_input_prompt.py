"""A question asked while the classic CLI's input prompt is open gets every key."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest
import questionary
from prompt_toolkit import PromptSession
from prompt_toolkit.application import create_app_session, in_terminal
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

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
    session = PromptSession()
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
    session = PromptSession()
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
    session = PromptSession()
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


async def test_question_without_an_input_prompt(runtime, terminal):
    question, answer = _ask(runtime)
    await _until(lambda: question.is_running)
    terminal.send_text(DOWN + ENTER)
    async with asyncio.timeout(10):
        assert await answer == "Reject"
