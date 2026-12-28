"""How the Rich CLI reports a failed turn (#782)."""

from __future__ import annotations

import ollama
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
    ("message", "status_code"),
    [
        (
            "No Anthropic API key is set. Save it with "
            "`EvoSci config set anthropic_api_key <key>`, set the "
            "ANTHROPIC_API_KEY environment variable, or run `EvoSci onboard`.",
            None,
        ),
        (
            "{'type': 'error', 'error': "
            "{'type': 'authentication_error', 'message': 'invalid x-api-key'}}",
            None,
        ),
        ("Error code: 401 - {'error': 'Unauthorized'}", None),
        ("User not found.", 401),
    ],
    ids=["missing", "refused", "refused by vLLM", "refused by OpenRouter"],
)
def test_a_key_error_prints_its_message_and_the_onboarding_hint(
    recorded, message, status_code
):
    # What reaches the loop: the error, normalized at the model boundary.
    exc = ProviderStreamError(
        provider="anthropic",
        class_qualname="anthropic.AuthenticationError",
        message=message,
        status_code=status_code,
    )

    # Returns instead of raising or ending the session, so the next prompt
    # can still run ``/model`` to pick a model that has a key.
    assert interactive._print_turn_error(exc) is None

    out = recorded.export_text()
    assert f"Error: {message}" in out
    assert "Run EvoSci onboard to set up your API key." in out


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("Connection error. [x]"),
        # An Ollama cloud model needs `ollama signin`; there is no key to set.
        ollama.ResponseError("unauthorized", 401),
    ],
    ids=["no connection", "Ollama not signed in"],
)
def test_other_errors_print_their_message(recorded, exc):
    interactive._print_turn_error(exc)

    out = recorded.export_text()
    assert f"Error: {exc}" in out
    assert "onboard" not in out
