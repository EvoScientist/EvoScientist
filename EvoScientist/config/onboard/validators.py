"""Input validators for the onboarding wizard.

- validate_*_key: per-provider API key validators (live HTTP probes) that
  return ``(is_valid, message)``. The checks live in
  :mod:`EvoScientist.config.provider_keys`; these wrap them for the wizard.
"""

from __future__ import annotations

from collections.abc import Callable

from .. import provider_keys
from ..provider_keys import KeyCheck

# =============================================================================
# API Key Validation
# =============================================================================


def as_pair(result: KeyCheck) -> tuple[bool, str]:
    """``(is_valid, message)`` for the wizard: a skipped (empty) key passes,
    anything not conclusively valid fails."""
    return result.status in ("valid", "empty"), result.message


def _pair(check_name: str) -> Callable[..., tuple[bool, str]]:
    # Looked up on every call so a patched check in provider_keys applies.
    def validate(*args, **kwargs) -> tuple[bool, str]:
        return as_pair(getattr(provider_keys, check_name)(*args, **kwargs))

    validate.__name__ = check_name.replace("check_", "validate_")
    validate.__doc__ = f"``{check_name}`` as ``(is_valid, message)``."
    return validate


validate_anthropic_key = _pair("check_anthropic_key")
validate_openai_key = _pair("check_openai_key")
validate_nvidia_key = _pair("check_nvidia_key")
validate_google_key = _pair("check_google_key")
validate_minimax_key = _pair("check_minimax_key")
validate_siliconflow_key = _pair("check_siliconflow_key")
validate_openrouter_key = _pair("check_openrouter_key")
validate_opper_key = _pair("check_opper_key")
validate_atlascloud_key = _pair("check_atlascloud_key")
validate_requesty_key = _pair("check_requesty_key")
validate_novita_key = _pair("check_novita_key")
validate_deepseek_key = _pair("check_deepseek_key")
validate_zhipu_key = _pair("check_zhipu_key")
validate_volcengine_key = _pair("check_volcengine_key")
validate_dashscope_key = _pair("check_dashscope_key")
validate_dashscope_code_key = _pair("check_dashscope_code_key")
validate_moonshot_key = _pair("check_moonshot_key")
validate_kimi_key = _pair("check_kimi_key")
validate_xiaomi_key = _pair("check_xiaomi_key")
validate_tavily_key = _pair("check_tavily_key")
