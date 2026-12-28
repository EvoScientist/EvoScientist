"""A session's mode and model options, and which providers can run."""

from __future__ import annotations

import os
from typing import Any

from acp.schema import (
    SessionConfigOptionSelect,
    SessionConfigSelectGroup,
    SessionConfigSelectOption,
    SessionMode,
    SessionModeState,
)

MODE_ASK = "ask"
MODE_AUTO = "auto-approve"
_MODES = (
    SessionMode(
        id=MODE_ASK,
        name="Ask",
        description="Ask before running commands, deleting files, or starting "
        "background agents or scheduled tasks.",
    ),
    SessionMode(
        id=MODE_AUTO,
        name="Auto-approve",
        description="Run commands, deletions, background agents and scheduled tasks "
        "without asking.",
    ),
)
MODE_IDS = frozenset(mode.id for mode in _MODES)


def initial_mode(config: Any) -> str:
    """Auto-approve when the operator's config turns approvals off."""
    return MODE_AUTO if config.auto_approve or config.auto_mode else MODE_ASK


def provider_ready(config: Any, provider: str) -> bool:
    """Whether *provider* has what it needs to run: a key, a sign-in or an
    endpoint, from config.yaml or the environment. Reads no network."""
    from ..config.provider_keys import configured_base_url, provider_spec

    if provider == "anthropic" and config.anthropic_auth_mode == "oauth":
        return True
    if provider == "openai" and config.openai_auth_mode == "oauth":
        from ..llm import chatgpt_oauth

        return chatgpt_oauth.status().signed_in
    try:
        spec = provider_spec(provider)
    except KeyError:
        return False
    if spec.needs_base_url and not configured_base_url(spec, config):
        return False
    if spec.needs_base_url or spec.key_field is None:
        # A custom endpoint may need no key; Ollama has none.
        return True
    return bool(
        getattr(config, spec.key_field, None) or os.environ.get(spec.key_env or "")
    )


def model_value(name: str, provider: str) -> str:
    return f"{provider}:{name}"


def parse_model_value(value: str) -> tuple[str, str]:
    """``(name, provider)`` from :func:`model_value`'s form."""
    provider, sep, name = value.partition(":")
    if not sep or not provider or not name:
        raise ValueError(f"not a model option: {value!r}")
    return name, provider


async def model_entries(config: Any) -> list[tuple[str, str]]:
    """``(name, provider)`` for the configured model and every listed model
    whose provider can run."""
    from ..llm.registry import list_model_picker_entries

    entries = await list_model_picker_entries(
        config.ollama_base_url,
        include_custom_ollama=False,
        custom_openai_base_url=config.custom_openai_base_url,
        custom_openai_api_key=config.custom_openai_api_key,
    )
    ready: dict[str, bool] = {}
    result = []
    for name, _model_id, provider in entries:
        if provider not in ready:
            ready[provider] = provider_ready(config, provider)
        if ready[provider] or provider == config.provider:
            result.append((name, provider))
    configured = (config.model, config.provider)
    return result if configured in result else [*result, configured]


def mode_state(mode: str) -> SessionModeState:
    return SessionModeState(current_mode_id=mode, available_modes=list(_MODES))


def config_options(
    mode: str, model: tuple[str, str], entries: list[tuple[str, str]]
) -> list[SessionConfigOptionSelect]:
    """The session's ``mode`` and ``model`` options, models grouped by provider."""
    from ..config.provider_keys import PROVIDERS

    groups: dict[str, list[SessionConfigSelectOption]] = {}
    for name, provider in entries:
        groups.setdefault(provider, []).append(
            SessionConfigSelectOption(value=model_value(name, provider), name=name)
        )
    return [
        SessionConfigOptionSelect(
            type="select",
            id="mode",
            name="Mode",
            category="mode",
            current_value=mode,
            options=[
                SessionConfigSelectOption(
                    value=m.id, name=m.name, description=m.description
                )
                for m in _MODES
            ],
        ),
        SessionConfigOptionSelect(
            type="select",
            id="model",
            name="Model",
            category="model",
            current_value=model_value(*model),
            options=[
                SessionConfigSelectGroup(
                    group=provider,
                    name=PROVIDERS[provider].label
                    if provider in PROVIDERS
                    else provider,
                    options=options,
                )
                for provider, options in groups.items()
            ],
        ),
    ]
