"""A message the user sends while the agent works waits above the input."""

import asyncio

import pytest

pytest.importorskip("textual")

from tests.fakes.common import FakeGraphGateway, no_config_rule
from tests.fakes.tui import (
    DONE,
    capture_app,
    finish_turns,
    prepare_app,
    scripted_stream,
    submit,
)


async def test_a_queued_message_takes_one_row(monkeypatch, workspace):
    """More rows can push an approval out of a small window, and Enter approves."""
    no_config_rule(monkeypatch)
    message = "\n".join("🧪" * 60)  # many lines, and two columns per character
    go_on = asyncio.Event()
    app = await capture_app(monkeypatch, workspace)
    gateway = FakeGraphGateway(stream=scripted_stream([[DONE], [DONE]], hold=go_on))
    async with app.run_test(size=(80, 24)) as pilot:
        prepare_app(app, workspace, gateway)
        await submit(app, "go")
        await submit(app, message)
        await pilot.pause()
        assert app.query_one("#queued-message").size.height == 2  # with the key hint
        go_on.set()
        await finish_turns(app, pilot)
    assert gateway.requests[-1].message == message
