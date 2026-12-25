"""Model registry data — short names, model ids, providers, routing tables.

Pure data with no langchain/provider-SDK imports: the onboard wizard, the
``/model`` pickers, and provider validation read this registry without paying
for the chat-model construction stack in :mod:`.models` (~2000 modules).
"""

from __future__ import annotations

import asyncio


class UnknownModelError(ValueError):
    """A router was given a model id it cannot address (a bare short name)."""


_MINIMAX_ANTHROPIC_BASE_URL = "https://api.minimaxi.com/anthropic"
_SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"

_ZHIPU_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
_ZHIPU_CODE_BASE_URL = "https://open.bigmodel.cn/api/coding/paas/v4"
_VOLCENGINE_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
_VOLCENGINE_CODE_BASE_URL = "https://ark.cn-beijing.volces.com/api/coding/v3"
_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_DASHSCOPE_CODE_BASE_URL = "https://coding.dashscope.aliyuncs.com/v1"

_ATLASCLOUD_BASE_URL = "https://api.atlascloud.ai/v1"
_MOONSHOT_BASE_URL = "https://api.moonshot.cn/v1"
_KIMI_CODING_BASE_URL = "https://api.kimi.com/coding/"
_REQUESTY_BASE_URL = "https://router.requesty.ai/v1"
_NOVITA_BASE_URL = "https://api.novita.ai/openai/v1"
_XIAOMI_ANTHROPIC_BASE_URL = "https://api.xiaomimimo.com/anthropic"
_XIAOMI_TOKEN_PLAN_BASE_URL = "https://token-plan-cn.xiaomimimo.com/anthropic"
_OPPER_BASE_URL = "https://api.opper.ai/v3/compat"

# Providers routed through the OpenAI provider with a custom base_url.
# Maps provider name → (base_url or None, env var for API key).
_OPENAI_ROUTED_PROVIDERS: dict[str, tuple[str | None, str]] = {
    "atlascloud": (_ATLASCLOUD_BASE_URL, "ATLASCLOUD_API_KEY"),
    "moonshot": (_MOONSHOT_BASE_URL, "MOONSHOT_API_KEY"),
    "siliconflow": (_SILICONFLOW_BASE_URL, "SILICONFLOW_API_KEY"),
    "zhipu": (_ZHIPU_BASE_URL, "ZHIPU_API_KEY"),
    "zhipu-code": (_ZHIPU_CODE_BASE_URL, "ZHIPU_API_KEY"),
    "volcengine": (_VOLCENGINE_BASE_URL, "VOLCENGINE_API_KEY"),
    "volcengine-code": (_VOLCENGINE_CODE_BASE_URL, "VOLCENGINE_API_KEY"),
    "dashscope": (_DASHSCOPE_BASE_URL, "DASHSCOPE_API_KEY"),
    "dashscope-code": (_DASHSCOPE_CODE_BASE_URL, "DASHSCOPE_API_KEY"),
    "requesty": (_REQUESTY_BASE_URL, "REQUESTY_API_KEY"),
    "novita": (_NOVITA_BASE_URL, "NOVITA_API_KEY"),
    "opper": (_OPPER_BASE_URL, "OPPER_API_KEY"),
    "custom-openai": (
        None,
        "CUSTOM_OPENAI_API_KEY",
    ),  # base_url from CUSTOM_OPENAI_BASE_URL env
}

# Providers routed through the Anthropic provider with a custom base_url.
# Maps provider name → (base_url or None, env var for API key).
_ANTHROPIC_ROUTED_PROVIDERS: dict[str, tuple[str | None, str]] = {
    "minimax": (_MINIMAX_ANTHROPIC_BASE_URL, "MINIMAX_API_KEY"),
    "kimi-coding": (_KIMI_CODING_BASE_URL, "KIMI_API_KEY"),
    "xiaomi": (_XIAOMI_ANTHROPIC_BASE_URL, "MIMO_API_KEY"),
    "xiaomi-token-plan": (_XIAOMI_TOKEN_PLAN_BASE_URL, "MIMO_TOKEN_PLAN_API_KEY"),
    "custom-anthropic": (None, "CUSTOM_ANTHROPIC_API_KEY"),
}

# The user's own endpoints serve the ids they are asked for, so a name given
# with one is sent as written, never rewritten into another provider's id.
_CUSTOM_ENDPOINT_PROVIDERS = frozenset({"custom-openai", "custom-anthropic"})

# Anthropic-routed providers that support extended thinking.
_THINKING_CAPABLE_PROVIDERS: set[str] = {"minimax", "xiaomi", "xiaomi-token-plan"}


def _is_mandatory_thinking_kimi(model_id: str) -> bool:
    """True for Kimi models whose thinking cannot be disabled (K3 family)."""
    short_id = model_id.split("/")[-1]
    return short_id.startswith("kimi-k3") or short_id == "kimi-for-coding"


def _openrouter_needs_json_schema(model_name: str) -> bool:
    """Moonshot rejects a forced tool choice while thinking is enabled, and the
    K3 family cannot disable thinking. Moonshot-specific: do NOT widen."""
    return model_name.startswith("moonshotai/") and _is_mandatory_thinking_kimi(
        model_name
    )


# Model registry: list of (short_name, model_id, provider)
# Allows same short_name across different providers.
_MODEL_ENTRIES: list[tuple[str, str, str]] = [
    # Custom Anthropic (third-party Claude-compatible endpoints, current-gen defaults)
    # Listed BEFORE native anthropic so MODELS dict defaults to native provider
    ("claude-sonnet-5-5", "claude-sonnet-5-5", "custom-anthropic"),
    ("claude-haiku-5-5", "claude-haiku-5-5", "custom-anthropic"),
    # Custom OpenAI (third-party OpenAI-compatible endpoints, 3 defaults)
    # Listed BEFORE native openai so MODELS dict defaults to native provider
    ("gpt-6.1-sol", "gpt-6.1-sol", "custom-openai"),
    ("gpt-6-sol", "gpt-6-sol", "custom-openai"),
    ("gpt-6-luna", "gpt-6-luna", "custom-openai"),
    # Atlas Cloud (OpenAI-compatible)
    ("qwen3.5-27b", "qwen/qwen3.5-27b", "atlascloud"),
    # Anthropic (current generation)
    ("claude-fable-5-2", "claude-fable-5-2", "anthropic"),
    ("claude-fable-5-1", "claude-fable-5-1", "anthropic"),
    ("claude-opus-5-6", "claude-opus-5-6", "anthropic"),
    ("claude-sonnet-5-6", "claude-sonnet-5-6", "anthropic"),
    ("claude-opus-5-5", "claude-opus-5-5", "anthropic"),
    ("claude-sonnet-5-5", "claude-sonnet-5-5", "anthropic"),
    ("claude-haiku-5-5", "claude-haiku-5-5", "anthropic"),
    # OpenAI
    ("gpt-6.3-astra", "gpt-6.3-astra", "openai"),
    ("gpt-6.2-sol", "gpt-6.2-sol", "openai"),
    ("gpt-6.2-astra", "gpt-6.2-astra", "openai"),
    ("gpt-6.1-terra", "gpt-6.1-terra", "openai"),
    ("gpt-6.1-sol", "gpt-6.1-sol", "openai"),
    ("gpt-6-astra", "gpt-6-astra", "openai"),
    ("gpt-6-sol", "gpt-6-sol", "openai"),
    ("gpt-6-luna", "gpt-6-luna", "openai"),
    ("gpt-5.6-sol", "gpt-5.6-sol", "openai"),
    # Requesty (aggregator — OpenAI-compatible router, provider/model IDs).
    # Listed before the native providers and OpenRouter so that a short name
    # shared with them never resolves here (the dict below is last-entry-wins);
    # Requesty is selected explicitly via get_models_for_provider.
    ("claude-sonnet-5.5", "anthropic/claude-sonnet-5-5", "requesty"),
    ("claude-opus-5.5", "anthropic/claude-opus-5-5", "requesty"),
    ("gemini-3.5-flash", "google/gemini-3.5-flash", "requesty"),
    ("grok-4.3", "xai/grok-4.3", "requesty"),
    ("grok-build-0.1", "xai/grok-build-0.1", "requesty"),
    # Novita (aggregator — OpenAI-compatible, Kimi/GLM/DeepSeek, etc.)
    ("kimi-k3", "moonshotai/kimi-k3", "novita"),
    ("glm-5.2", "zai-org/glm-5.2", "novita"),
    ("deepseek-v4-flash", "deepseek/deepseek-v4-flash-0731", "novita"),
    # Opper (EU-hosted aggregator — OpenAI-compatible, bare pool-name model IDs
    # where a pool is every provider serving that model and Opper picks the
    # route per request). Listed before the native providers and OpenRouter so
    # shared short names keep resolving to them (the dict below is
    # last-entry-wins); Opper is selected explicitly via get_models_for_provider.
    ("claude-sonnet-5.5", "claude-sonnet-5-5", "opper"),
    ("claude-opus-5.5", "claude-opus-5-5", "opper"),
    ("gemini-3.8-flash", "gemini-3.8-flash", "opper"),
    ("deepseek-v4-pro", "deepseek-v4-pro", "opper"),
    ("mistral-large-2512", "mistral-large-2512", "opper"),
    # Google GenAI
    ("gemini-4-hydrogen", "gemini-4-hydrogen", "google-genai"),
    ("gemini-helium", "gemini-helium", "google-genai"),
    ("gemini-4-carbon", "gemini-4-carbon", "google-genai"),
    ("gemini-3.8-flash", "gemini-3.8-flash", "google-genai"),
    ("gemini-3.7-flash", "gemini-3.7-flash", "google-genai"),
    ("gemini-3.6-flash", "gemini-3.6-flash", "google-genai"),
    ("gemini-3.5-flash", "gemini-3.5-flash", "google-genai"),
    ("gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "google-genai"),
    ("gemini-3.1-pro", "gemini-3.1-pro-preview", "google-genai"),
    (
        "gemini-3.1-pro-customtools",
        "gemini-3.1-pro-preview-customtools",
        "google-genai",
    ),
    ("gemini-3.1-flash-lite", "gemini-3.1-flash-lite-preview", "google-genai"),
    ("gemini-3-flash", "gemini-3-flash-preview", "google-genai"),
    ("gemini-2.5-flash", "gemini-2.5-flash", "google-genai"),
    ("gemini-2.5-flash-lite", "gemini-2.5-flash-lite", "google-genai"),
    ("gemini-2.5-pro", "gemini-2.5-pro", "google-genai"),
    # MiniMax (direct API — Anthropic-compatible; default: api.minimaxi.com, global: api.minimax.io)
    ("minimax-m4", "MiniMax-M4", "minimax"),
    ("minimax-m3.1-flash", "MiniMax-M3.1-Flash", "minimax"),
    ("minimax-m3", "MiniMax-M3", "minimax"),
    # NVIDIA
    ("nemotron-super", "nvidia/nemotron-3-super-120b-a12b", "nvidia"),
    ("nemotron-nano", "nvidia/nemotron-3-nano-30b-a3b", "nvidia"),
    ("glm-5.2", "z-ai/glm-5.2", "nvidia"),
    ("glm4.7", "z-ai/glm4.7", "nvidia"),
    ("deepseek-v3.2", "deepseek-ai/deepseek-v3.2", "nvidia"),
    ("deepseek-v3.1", "deepseek-ai/deepseek-v3.1-terminus", "nvidia"),
    ("qwen3.5-397b", "qwen/qwen3.5-397b-a17b", "nvidia"),
    ("step-3.5-flash", "stepfun-ai/step-3.5-flash", "nvidia"),
    # SiliconFlow
    ("glm-5.2", "Pro/zai-org/GLM-5.2", "siliconflow"),
    ("glm-5", "Pro/zai-org/GLM-5", "siliconflow"),
    ("glm-4.7", "Pro/zai-org/GLM-4.7", "siliconflow"),
    # OpenRouter
    ("claude-fable-5.2", "anthropic/claude-fable-5.2", "openrouter"),
    ("claude-fable-5.1", "anthropic/claude-fable-5.1", "openrouter"),
    ("claude-opus-5.6", "anthropic/claude-opus-5.6", "openrouter"),
    ("claude-sonnet-5.6", "anthropic/claude-sonnet-5.6", "openrouter"),
    ("claude-opus-5.5", "anthropic/claude-opus-5.5", "openrouter"),
    ("claude-sonnet-5.5", "anthropic/claude-sonnet-5.5", "openrouter"),
    ("claude-haiku-5.5", "anthropic/claude-haiku-5.5", "openrouter"),
    ("gpt-6.3-astra", "openai/gpt-6.3-astra", "openrouter"),
    ("gpt-6.2-sol", "openai/gpt-6.2-sol", "openrouter"),
    ("gpt-6.2-astra", "openai/gpt-6.2-astra", "openrouter"),
    ("gpt-6.1-terra", "openai/gpt-6.1-terra", "openrouter"),
    ("gpt-6.1-sol", "openai/gpt-6.1-sol", "openrouter"),
    ("gpt-6-astra", "openai/gpt-6-astra", "openrouter"),
    ("gpt-6-luna", "openai/gpt-6-luna", "openrouter"),
    ("gemini-helium", "google/gemini-helium", "openrouter"),
    ("gemini-4-neon", "google/gemini-4-neon", "openrouter"),
    ("gemini-4-hydrogen", "google/gemini-4-hydrogen", "openrouter"),
    ("gemini-4-carbon", "google/gemini-4-carbon", "openrouter"),
    ("gemini-4-argon", "google/gemini-4-argon", "openrouter"),
    ("gemini-3.8-flash", "google/gemini-3.8-flash", "openrouter"),
    ("gemini-3.5-flash-lite", "google/gemini-3.5-flash-lite", "openrouter"),
    ("kimi-k3.1-pro", "moonshotai/kimi-k3.1-pro", "openrouter"),
    ("kimi-k3", "moonshotai/kimi-k3", "openrouter"),
    ("glm-5.3", "z-ai/glm-5.3", "openrouter"),
    ("glm-5.3-flash", "z-ai/glm-5.3-flash", "openrouter"),
    ("glm-5.3-flashx", "z-ai/glm-5.3-flashx", "openrouter"),
    ("glm-5.2", "z-ai/glm-5.2", "openrouter"),
    ("glm-5v-turbo", "z-ai/glm-5v-turbo", "openrouter"),
    ("minimax-m4", "minimax/minimax-m4", "openrouter"),
    ("minimax-m3.1-flash", "minimax/minimax-m3.1-flash", "openrouter"),
    ("minimax-m3", "minimax/minimax-m3", "openrouter"),
    ("mimo-v2.6-pro", "xiaomi/mimo-v2.6-pro", "openrouter"),
    ("mimo-v2.6-flash", "xiaomi/mimo-v2.6-flash", "openrouter"),
    ("grok-4.7", "x-ai/grok-4.7", "openrouter"),
    ("hy4", "tencent/hy4", "openrouter"),
    ("hy4-flash", "tencent/hy4-flash", "openrouter"),
    ("qwen4-max", "qwen/qwen4-max", "openrouter"),
    ("qwen3.8-max", "qwen/qwen3.8-max-0902", "openrouter"),
    ("qwen3.8-flash", "qwen/qwen3.8-flash", "openrouter"),
    ("qwen3.7-max", "qwen/qwen3.7-max", "openrouter"),
    ("deepseek-v4.1-flash-1214", "deepseek/deepseek-v4.1-flash-1214", "openrouter"),
    ("deepseek-v4-pro-0813", "deepseek/deepseek-v4-pro-0813", "openrouter"),
    ("deepseek-flash", "~deepseek/deepseek-flash-latest", "openrouter"),
    ("mistral-5-flash", "mistralai/mistral-5-flash", "openrouter"),
    ("muse-wonder", "meta/muse-wonder", "openrouter"),
    ("muse-spark-open", "meta/muse-spark-open", "openrouter"),
    # Volcengine Coding Plan (火山引擎代码计划 — coding-only endpoint)
    # Listed before Zhipu so simple GLM lookups keep their existing default.
    ("glm-5.2", "glm-5-2", "volcengine-code"),
    # Zhipu CodePlan (智谱代码计划 — coding-only endpoint)
    ("glm-5.3", "glm-5.3", "zhipu-code"),
    ("glm-5.3-flash", "glm-5.3-flash", "zhipu-code"),
    ("glm-5.2", "glm-5.2", "zhipu-code"),
    ("glm-5.1", "glm-5.1", "zhipu-code"),
    ("glm-5", "glm-5", "zhipu-code"),
    ("glm-5-turbo", "glm-5-turbo", "zhipu-code"),
    ("glm-5v-turbo", "glm-5v-turbo", "zhipu-code"),
    ("glm-4.7", "glm-4.7", "zhipu-code"),
    # Zhipu (智谱 — general endpoint, default for simple lookups)
    ("glm-5.3", "glm-5.3", "zhipu"),
    ("glm-5.3-flash", "glm-5.3-flash", "zhipu"),
    ("glm-5.3-flashx", "glm-5.3-flashx", "zhipu"),
    ("glm-5.2", "glm-5.2", "zhipu"),
    ("glm-5.1", "glm-5.1", "zhipu"),
    ("glm-5", "glm-5", "zhipu"),
    ("glm-5-turbo", "glm-5-turbo", "zhipu"),
    ("glm-5v-turbo", "glm-5v-turbo", "zhipu"),
    ("glm-4.7", "glm-4.7", "zhipu"),
    # Volcengine (火山引擎 — Doubao models)
    ("doubao-seed-2.0-pro", "doubao-seed-2-0-pro-260215", "volcengine"),
    ("doubao-seed-2.0-lite", "doubao-seed-2-0-lite-260215", "volcengine"),
    ("doubao-seed-2.0-mini", "doubao-seed-2-0-mini-260215", "volcengine"),
    ("doubao-seed-2.0-code", "doubao-seed-2-0-code-preview-260215", "volcengine"),
    ("doubao-seed-1.6", "doubao-seed-1.6", "volcengine"),
    ("doubao-1.5-pro", "doubao-1.5-pro-256k", "volcengine"),
    ("doubao-1.5-thinking-pro", "doubao-1.5-thinking-pro", "volcengine"),
    # DashScope Coding Plan (阿里云代码计划 — subscription sk-sp-* endpoint)
    ("qwen3.8-max", "qwen3.8-max", "dashscope-code"),
    ("qwen3.8-flash", "qwen3.8-flash", "dashscope-code"),
    ("qwen3.7-max", "qwen3.7-max", "dashscope-code"),
    ("qwen3.7-plus", "qwen3.7-plus", "dashscope-code"),
    ("qwen3.6-max", "qwen3.6-max-preview", "dashscope-code"),
    ("qwen3.6-plus", "qwen3.6-plus", "dashscope-code"),
    ("qwen3.6-flash", "qwen3.6-flash", "dashscope-code"),
    ("qwen3-coder", "qwen3-coder-plus", "dashscope-code"),
    ("qwen3-coder-next", "qwen3-coder-next", "dashscope-code"),
    ("qwen3-max", "qwen3-max", "dashscope-code"),
    ("qwen3.5-plus", "qwen3.5-plus", "dashscope-code"),
    # DashScope (阿里云 — Qwen models, default for simple lookups)
    ("qwen3.8-max", "qwen3.8-max", "dashscope"),
    ("qwen3.8-flash", "qwen3.8-flash", "dashscope"),
    ("qwen3.7-max", "qwen3.7-max", "dashscope"),
    ("qwen3.7-plus", "qwen3.7-plus", "dashscope"),
    ("qwen3.6-max", "qwen3.6-max-preview", "dashscope"),
    ("qwen3.6-plus", "qwen3.6-plus", "dashscope"),
    ("qwen3.6-flash", "qwen3.6-flash", "dashscope"),
    ("qwen3-coder", "qwen3-coder-plus", "dashscope"),
    ("qwen3-235b", "qwen3-235b-a22b", "dashscope"),
    ("qwen-max", "qwen-max", "dashscope"),
    ("qwq-plus", "qwq-plus", "dashscope"),
    # DeepSeek — ``deepseek-flash`` is the rolling Flash tier (V4.1-Flash today).
    ("deepseek-flash", "deepseek-flash", "deepseek"),
    ("deepseek-v4-pro", "deepseek-v4-pro", "deepseek"),
    # Moonshot (OpenAI-compatible)
    ("kimi-k3.1-pro", "kimi-k3.1-pro", "moonshot"),
    ("kimi-k3", "kimi-k3", "moonshot"),
    # Kimi Coding Plan (Anthropic-compatible)
    ("kimi-for-coding", "kimi-for-coding", "kimi-coding"),
    # Xiaomi MiMo Token Plan (subscription, Anthropic-compatible)
    ("mimo-v2.6-pro", "mimo-v2.6-pro", "xiaomi-token-plan"),
    ("mimo-v2.6-flash", "mimo-v2.6-flash", "xiaomi-token-plan"),
    # Xiaomi MiMo (Anthropic-compatible, default for simple lookups)
    ("mimo-v2.6-pro", "mimo-v2.6-pro", "xiaomi"),
    ("mimo-v2.6-flash", "mimo-v2.6-flash", "xiaomi"),
]

# Public dict for simple lookups (last entry wins for duplicate names).
# Use get_models_for_provider() for provider-aware lookups.
MODELS: dict[str, tuple[str, str]] = {
    name: (model_id, provider) for name, model_id, provider in _MODEL_ENTRIES
}

DEFAULT_MODEL = "claude-sonnet-5-5"
# The reasoning level native Claude, OpenAI, OpenRouter and DeepSeek run at when
# none is configured.
DEFAULT_REASONING_EFFORT = "high"
# Every reasoning level EvoScientist knows, lightest first.
REASONING_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def get_models_for_provider(provider: str) -> list[tuple[str, str]]:
    """Get all models for a specific provider.

    Args:
        provider: Provider name (e.g., 'anthropic', 'openrouter').

    Returns:
        List of (short_name, model_id) tuples for the provider.
    """
    return [(name, model_id) for name, model_id, p in _MODEL_ENTRIES if p == provider]


def list_models() -> list[str]:
    """List all available model short names.

    Returns:
        List of unique model short names that can be passed to get_chat_model().
    """
    seen = set()
    result = []
    for name, _, _ in _MODEL_ENTRIES:
        if name not in seen:
            seen.add(name)
            result.append(name)
    return result


def list_models_by_provider() -> list[tuple[str, str, str]]:
    """List all unique (short_name, model_id, provider) entries.

    Returns:
        De-duplicated list of model entries preserving registry order.
    """
    seen: set[tuple[str, str]] = set()
    result: list[tuple[str, str, str]] = []
    for name, model_id, provider in _MODEL_ENTRIES:
        key = (name, provider)
        if key not in seen:
            seen.add(key)
            result.append((name, model_id, provider))
    return result


async def list_model_picker_entries(
    ollama_base_url: str | None,
    *,
    include_custom_ollama: bool,
    custom_openai_base_url: str | None = None,
    custom_openai_api_key: str | None = None,
) -> list[tuple[str, str, str]]:
    """Return model picker entries, optionally including live endpoint models.

    Ollama rows are appended. When ``custom_openai_base_url`` is set and the
    endpoint lists models, those names replace the static ``custom-openai``
    defaults in place (the group stays where the registry put it). An empty
    or failed probe keeps the defaults, so the picker still opens offline.
    """
    entries = list_models_by_provider()
    if not (ollama_base_url or custom_openai_base_url):
        return entries

    from .custom_openai_discovery import discover_custom_openai_models
    from .ollama_discovery import discover_ollama_models

    ollama_probe = (
        discover_ollama_models(ollama_base_url, timeout=1.5)
        if ollama_base_url
        else None
    )
    custom_probe = (
        discover_custom_openai_models(
            custom_openai_base_url, custom_openai_api_key, timeout=1.5
        )
        if custom_openai_base_url
        else None
    )
    ollama_models: list[str] = []
    discovered: list[str] = []
    if ollama_probe is not None and custom_probe is not None:
        ollama_models, discovered = await asyncio.gather(ollama_probe, custom_probe)
    elif ollama_probe is not None:
        ollama_models = await ollama_probe
    elif custom_probe is not None:
        discovered = await custom_probe

    for name in ollama_models:
        entries.append((name, name, "ollama"))
    if ollama_base_url and include_custom_ollama:
        entries.append(("Custom Ollama model...", "__custom_ollama__", "ollama"))
    if discovered:
        # In place, not appended: the custom-openai group keeps the
        # position it has in the static registry. The discovery already
        # stripped blank ids and removed duplicates.
        replacement = [(name, name, "custom-openai") for name in discovered]
        merged: list[tuple[str, str, str]] = []
        inserted = False
        for row in entries:
            if row[2] == "custom-openai":
                if not inserted:
                    merged.extend(replacement)
                    inserted = True
                continue
            merged.append(row)
        if not inserted:
            merged.extend(replacement)
        entries = merged
    return entries


def resolve_provider(model: str, preferred: str | None = None) -> str | None:
    """Provider for a short name, staying on ``preferred`` when it serves it.

    ``MODELS`` keeps only the last entry per short name, which would move a
    user off their provider (Token Plan -> pay-as-you-go, native -> OpenRouter).
    """
    if preferred and any(n == model and p == preferred for n, _, p in _MODEL_ENTRIES):
        return preferred
    info = MODELS.get(model)
    return info[1] if info else None


def get_model_info(model: str) -> tuple[str, str] | None:
    """Get the (model_id, provider) tuple for a short name.

    Args:
        model: Short model name.

    Returns:
        Tuple of (model_id, provider) or None if not found.
    """
    return MODELS.get(model)
