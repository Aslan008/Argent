"""LLM Provider abstraction facade for Argent.

Individual provider implementations live under `argent/provider_parts/*`; this module
provides the unified public API and provider factory functions.
"""

import time
from typing import Optional

from argent.provider_parts.base import (
    LLMProvider,
    ProviderError,
    UpstreamBodyError,
    _client_timeout,
    _friendly_api_error,
    _friendly_stream_error,
    _images_for_ollama,
    _images_for_openai,
    _is_claude_model,
    _is_openai_reasoning_model,
    _is_transient_stream_error,
    _parse_openai_usage,
    _sleep_fn,
    wants_reasoning_content,
    with_retry,
)
from argent.provider_parts.claude import ClaudeProvider
from argent.provider_parts.ollama import OllamaProvider
from argent.provider_parts.openai_base import OpenAICompatibleProvider
from argent.provider_parts.vendors_basic import (
    KoboldCPPProvider,
    OpenAICompatProvider,
    OpenRouterProvider,
    ZAIProvider,
)
from argent.provider_parts.vendors_cloud import (
    DeepSeekProvider,
    GeminiProvider,
    WormSoftProvider,
    XKiroProvider,
)

__all__ = [
    "ProviderError",
    "UpstreamBodyError",
    "LLMProvider",
    "OpenAICompatibleProvider",
    "OllamaProvider",
    "ZAIProvider",
    "KoboldCPPProvider",
    "OpenAICompatProvider",
    "OpenRouterProvider",
    "XKiroProvider",
    "WormSoftProvider",
    "DeepSeekProvider",
    "GeminiProvider",
    "ClaudeProvider",
    "with_retry",
    "wants_reasoning_content",
    "_sleep_fn",
    "_parse_openai_usage",
    "_is_transient_stream_error",
    "_client_timeout",
    "_friendly_stream_error",
    "_friendly_api_error",
    "_images_for_ollama",
    "_images_for_openai",
    "_is_openai_reasoning_model",
    "_is_claude_model",
    "create_provider",
    "_build_provider",
    "starting_model",
    "create_service_provider",
]


def create_provider(provider_name: Optional[str] = None) -> LLMProvider:
    """Build a provider. Defaults to the configured main provider; pass a name
    to build a specific one (used for the auxiliary service model).

    Whatever runs on this machine comes back governed: its requests wait in the model server's lane (see
    src/agent/governor.py). Cloud models pass through untouched."""
    from src.agent.governor import govern
    return govern(_build_provider(provider_name))


def _build_provider(provider_name: Optional[str] = None) -> LLMProvider:
    from argent.config import (
        get_claude_api_key,
        get_claude_url,
        get_claude_workspace_id,
        get_deepseek_api_key,
        get_deepseek_url,
        get_gemini_api_key,
        get_gemini_url,
        get_koboldcpp_url,
        get_openaicompat_api_key,
        get_openaicompat_url,
        get_openrouter_api_key,
        get_openrouter_url,
        get_provider as _get_provider_name,
        get_wormsoft_api_key,
        get_wormsoft_url,
        get_xkiro_api_key,
        get_xkiro_url,
        get_zai_api_key,
        get_zai_endpoint,
        normalize_provider_name,
    )
    name = normalize_provider_name(provider_name or _get_provider_name())
    if name == "zai":
        return ZAIProvider(api_key=get_zai_api_key() or "", base_url=get_zai_endpoint() or "")
    elif name == "koboldcpp":
        return KoboldCPPProvider(base_url=get_koboldcpp_url() or "")
    elif name == "openaicompat":
        return OpenAICompatProvider(
            base_url=get_openaicompat_url() or "",
            api_key=get_openaicompat_api_key() or "",
        )
    elif name == "openrouter":
        return OpenRouterProvider(
            api_key=get_openrouter_api_key() or "",
            base_url=get_openrouter_url() or "",
        )
    elif name == "xkiro":
        return XKiroProvider(api_key=get_xkiro_api_key() or "", base_url=get_xkiro_url() or "")
    elif name == "wormsoft":
        return WormSoftProvider(
            api_key=get_wormsoft_api_key() or "",
            base_url=get_wormsoft_url() or "",
        )
    elif name == "deepseek":
        return DeepSeekProvider(
            api_key=get_deepseek_api_key() or "",
            base_url=get_deepseek_url() or "",
        )
    elif name == "gemini":
        return GeminiProvider(
            api_key=get_gemini_api_key() or "",
            base_url=get_gemini_url() or "",
        )
    elif name in ("claude", "anthropic"):
        return ClaudeProvider(
            api_key=get_claude_api_key() or "",
            base_url=get_claude_url() or "",
            workspace_id=get_claude_workspace_id() or "",
        )
    elif name == "ollama":
        return OllamaProvider()
    else:
        raise ValueError(f"Unknown provider: {name}")


def starting_model(provider_name: str, *candidates) -> Optional[str]:
    """The model to start a provider with: the first candidate that provider recognises, else its
    own default, else the first candidate as given."""
    try:
        provider = create_provider(provider_name)
    except Exception:
        return next((c for c in candidates if c), None)
    for candidate in candidates:
        if candidate:
            try:
                resolved = provider.resolve_model(candidate)
            except Exception:
                resolved = candidate
            if resolved:
                return resolved
    try:
        fallback = provider.default_model()
    except Exception:
        fallback = None
    return fallback or next((c for c in candidates if c), None)


def create_service_provider():
    """Provider + model for lightweight service tasks (summarization, commit
    messages). Uses the auxiliary model when configured, otherwise falls
    back to the main provider and model. Returns (provider, model_name)."""
    from argent.config import (
        get_auxiliary_model,
        get_auxiliary_provider,
        get_current_model,
        get_provider as _get_provider_name,
    )
    aux_model = get_auxiliary_model()
    if aux_model:
        aux_provider = get_auxiliary_provider() or _get_provider_name()
        return create_provider(aux_provider), aux_model
    return create_provider(), get_current_model()
