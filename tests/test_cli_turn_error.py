"""How the Rich CLI reports a failed turn (#782)."""

from __future__ import annotations

import pytest
from rich.console import Console

from EvoScientist.cli import interactive
from EvoScientist.llm.errors import ProviderStreamError


@pytest.fixture
def recorded(monkeypatch) -> Console:
    console = Console(record=True, width=200)
    monkeypatch.setattr(interactive, "console", console)
    return console


@pytest.mark.parametrize(
    "message",
    [
        "No Anthropic API key is set. Save it with "
        "`EvoSci config set anthropic_api_key <key>`, set the "
        "ANTHROPIC_API_KEY environment variable, or run `EvoSci onboard`.",
        "{'type': 'error', 'error': "
        "{'type': 'authentication_error', 'message': 'invalid x-api-key'}}",
        "Error code: 401 - {'error': 'Unauthorized'}",
    ],
    ids=["missing", "refused", "refused by vLLM"],
)
def test_a_key_error_prints_its_message_and_the_onboarding_hint(recorded, message):
    # What reaches the loop: the error, normalized at the model boundary.
    exc = ProviderStreamError(
        provider="anthropic",
        class_qualname="anthropic.AuthenticationError",
        message=message,
    )

    # Returns instead of raising or ending the session, so the next prompt
    # can still run ``/model`` to pick a model that has a key.
    assert interactive._print_turn_error(exc) is None

    out = recorded.export_text()
    assert f"Error: {message}" in out
    assert "Run EvoSci onboard to set up your API key." in out


def test_other_errors_print_their_message(recorded):
    interactive._print_turn_error(RuntimeError("Connection error. [x]"))

    out = recorded.export_text()
    assert "Error: Connection error. [x]" in out
    assert "onboard" not in out
