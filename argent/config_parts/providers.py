"""Provider selection, endpoints, API keys, and sampling parameter configuration."""

import os


def _cfg():
    import argent.config as cfg
    return cfg


ZAI_ENDPOINT_GENERAL = "https://api.z.ai/api/paas/v4/"
ZAI_ENDPOINT_CODING = "https://api.z.ai/api/coding/paas/v4/"
DEFAULT_KOBOLDCPP_URL = "http://localhost:5001/v1"
DEFAULT_OPENROUTER_URL = "https://openrouter.ai/api/v1"
DEFAULT_XKIRO_URL = "https://api.xkiro.com/v1"
DEFAULT_WORMSOFT_URL = "https://ai.wormsoft.ru/api/gpt"
DEFAULT_DEEPSEEK_URL = "https://api.deepseek.com"
DEFAULT_CLAUDE_URL = "https://api.anthropic.com"
DEFAULT_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_OPENAI_COMPAT_URL = ""

PROVIDER_ALIASES = {
    "openai-compatible": "openaicompat",
    "openai_compatible": "openaicompat",
    "openai compatible": "openaicompat",
    "compatible": "openaicompat",
    "custom": "openaicompat",
    "google": "gemini",
    "google-gemini": "gemini",
    "google gemini": "gemini",
    "googleai": "gemini",
}

SAMPLING_PRESETS = {
    "code": {"temperature": 0.2, "min_p": 0.05, "repeat_penalty": 1.05, "top_p": None, "top_k": None},
    "precise": {"temperature": 0.0, "min_p": None, "repeat_penalty": None, "top_p": None, "top_k": None},
    "creative": {"temperature": 0.8, "min_p": None, "repeat_penalty": 1.1, "top_p": 0.95, "top_k": 50},
    "default": {"temperature": 0.3, "min_p": None, "repeat_penalty": None, "top_p": None, "top_k": None},
}


def normalize_provider_name(name: str) -> str:
    """`OpenAI-Compatible` -> `openaicompat`; other names lowercased and unchanged."""
    text = (name or "").strip().lower()
    return PROVIDER_ALIASES.get(text, text)


def get_provider_models() -> dict:
    """Dictionary mapping provider names to their last selected models."""
    return _cfg()._get("provider_models", {})


def get_model_for_provider(provider_name: str) -> str | None:
    """Return the saved model for a specific provider if known."""
    return get_provider_models().get(provider_name)


def set_model_for_provider(provider_name: str, model_name: str):
    """Save the model for a specific provider."""
    models_map = dict(get_provider_models())
    models_map[provider_name] = model_name
    _cfg()._set("provider_models", models_map)


def get_current_model(provider_name: str = None) -> str:
    cfg = _cfg()
    prov = provider_name or cfg.get_provider()
    saved = cfg.get_model_for_provider(prov)
    if saved:
        return saved
    return cfg._get("model", cfg.DEFAULT_MODEL)


def set_current_model(model_name: str, provider_name: str = None):
    cfg = _cfg()
    prov = provider_name or cfg.get_provider()
    config = cfg.load_config()
    config["model"] = model_name
    provider_models = dict(config.get("provider_models", {}))
    provider_models[prov] = model_name
    config["provider_models"] = provider_models
    cfg.save_config(config)


def get_provider() -> str:
    """Currently selected API provider."""
    return normalize_provider_name(_cfg()._get("provider", "ollama"))


def set_provider(provider_name: str):
    cfg = _cfg()
    config = cfg.load_config()
    name = normalize_provider_name(provider_name)
    config["provider"] = name
    provider_models = config.get("provider_models", {})
    if name in provider_models:
        config["model"] = provider_models[name]
    cfg.save_config(config)


def get_zai_api_key() -> str | None:
    return _cfg()._api_key("zai_api_key", "ZAI_API_KEY")


def set_zai_api_key(api_key: str):
    _cfg()._store_api_key("zai_api_key", api_key)


def get_zai_endpoint() -> str:
    return _cfg()._get("zai_endpoint", ZAI_ENDPOINT_GENERAL)


def set_zai_endpoint(endpoint: str):
    _cfg()._set("zai_endpoint", endpoint)


def get_koboldcpp_url() -> str:
    return _cfg()._get("koboldcpp_url", DEFAULT_KOBOLDCPP_URL)


def set_koboldcpp_url(url: str):
    _cfg()._set("koboldcpp_url", url)


def _normalize_base_url(raw: str, default_path: str = "/v1") -> str:
    """Normalize a user-entered OpenAI-compatible server address to its base URL."""
    from urllib.parse import urlsplit, urlunsplit

    text = (raw or "").strip().strip("\"'")
    if not text:
        raise ValueError("адрес пуст")
    if "://" not in text:
        text = "http://" + text
    try:
        parts = urlsplit(text)
        host, _port = parts.hostname, parts.port
    except ValueError as e:
        raise ValueError(f"не похоже на адрес: {raw!r} ({e})") from None
    if parts.scheme not in ("http", "https"):
        raise ValueError(f"поддерживаются только http:// и https:// (получено {parts.scheme}://)")
    if not host:
        raise ValueError(f"в адресе нет хоста: {raw!r}")
    path = parts.path.rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if path.endswith(suffix):
            path = path[:-len(suffix)]
    path = path.rstrip("/") or default_path
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def normalize_koboldcpp_url(raw: str) -> str:
    return _normalize_base_url(raw, "/v1")


def normalize_openaicompat_url(raw: str) -> str:
    return _normalize_base_url(raw, "/v1")


def get_openrouter_api_key() -> str | None:
    return _cfg()._api_key("openrouter_api_key", "OPENROUTER_API_KEY")


def set_openrouter_api_key(api_key: str):
    _cfg()._store_api_key("openrouter_api_key", api_key)


def get_openrouter_url() -> str:
    return _cfg()._get("openrouter_url", DEFAULT_OPENROUTER_URL)


def set_openrouter_url(url: str):
    _cfg()._set("openrouter_url", url)


def get_xkiro_api_key() -> str | None:
    return _cfg()._api_key("xkiro_api_key")


def set_xkiro_api_key(api_key: str):
    _cfg()._store_api_key("xkiro_api_key", api_key)


def get_xkiro_url() -> str:
    return _cfg()._get("xkiro_url", DEFAULT_XKIRO_URL)


def set_xkiro_url(url: str):
    _cfg()._set("xkiro_url", url)


def get_wormsoft_api_key() -> str | None:
    return _cfg()._api_key("wormsoft_api_key")


def set_wormsoft_api_key(api_key: str):
    _cfg()._store_api_key("wormsoft_api_key", api_key)


def get_wormsoft_url() -> str:
    cfg = _cfg()
    url = cfg._get("wormsoft_url", DEFAULT_WORMSOFT_URL)
    if url in (
        "https://ai.wormsoft.ru/v1",
        "https://ai.wormsoft.ru/v1/",
        "https://ai.wormsoft.ru/api/v1",
        "https://ai.wormsoft.ru/api/v1/",
    ):
        url = DEFAULT_WORMSOFT_URL
        cfg._set("wormsoft_url", url)
    return url


def set_wormsoft_url(url: str):
    _cfg()._set("wormsoft_url", url)


def get_deepseek_api_key() -> str | None:
    return _cfg()._api_key("deepseek_api_key", "DEEPSEEK_API_KEY")


def set_deepseek_api_key(api_key: str):
    _cfg()._store_api_key("deepseek_api_key", api_key)


def get_deepseek_url() -> str:
    return _cfg()._get("deepseek_url", DEFAULT_DEEPSEEK_URL)


def set_deepseek_url(url: str):
    _cfg()._set("deepseek_url", url)


def get_gemini_api_key() -> str | None:
    return _cfg()._api_key("gemini_api_key", "GEMINI_API_KEY", "GOOGLE_API_KEY")


def set_gemini_api_key(api_key: str):
    _cfg()._store_api_key("gemini_api_key", api_key)


def get_gemini_url() -> str:
    return _cfg()._get("gemini_url", DEFAULT_GEMINI_URL)


def set_gemini_url(url: str):
    _cfg()._set("gemini_url", url)


def get_claude_api_key() -> str | None:
    return _cfg()._api_key("claude_api_key", "ANTHROPIC_API_KEY", "CLAUDE_API_KEY")


def set_claude_api_key(api_key: str):
    _cfg()._store_api_key("claude_api_key", api_key)


def get_claude_workspace_id() -> str | None:
    return _cfg()._api_key("claude_workspace_id", "ANTHROPIC_WORKSPACE_ID")


def set_claude_workspace_id(workspace_id: str | None):
    _cfg()._set("claude_workspace_id", (workspace_id or "").strip() or None)


def get_claude_url() -> str:
    return _cfg()._get("claude_url", DEFAULT_CLAUDE_URL)


def set_claude_url(url: str):
    _cfg()._set("claude_url", url)


def get_openaicompat_url() -> str:
    return _cfg()._get(
        "openaicompat_url",
        (os.environ.get("OPENAI_BASE_URL") or "").strip() or DEFAULT_OPENAI_COMPAT_URL,
    )


def set_openaicompat_url(url: str):
    _cfg()._set("openaicompat_url", url)


def get_openaicompat_api_key() -> str | None:
    return _cfg()._api_key("openaicompat_api_key", "OPENAI_COMPAT_API_KEY", "OPENAI_API_KEY")


def set_openaicompat_api_key(api_key: str):
    _cfg()._store_api_key("openaicompat_api_key", api_key)


def get_temperature() -> float:
    val = _cfg()._get("temperature", 0.3)
    try:
        return float(val)
    except (ValueError, TypeError):
        return 0.3


def set_temperature(val: float):
    try:
        v = max(0.0, min(2.0, float(val)))
        _cfg()._set("temperature", round(v, 4))
    except (ValueError, TypeError):
        _cfg()._set("temperature", 0.3)


def _get_optional_float(key: str) -> float | None:
    val = _cfg()._get(key)
    if val is not None:
        try:
            return float(val)
        except (ValueError, TypeError):
            pass
    return None


def _set_clamped_float(key: str, val: float | None, lo: float, hi: float):
    if val is None:
        _cfg()._set(key, None)
        return
    try:
        v = max(lo, min(hi, float(val)))
        _cfg()._set(key, round(v, 4))
    except (ValueError, TypeError):
        _cfg()._set(key, None)


def get_top_p() -> float | None:
    return _get_optional_float("top_p")


def set_top_p(val: float | None):
    _set_clamped_float("top_p", val, 0.0001, 1.0)


def get_top_k() -> int | None:
    val = _cfg()._get("top_k")
    if val is not None:
        try:
            return int(val)
        except (ValueError, TypeError):
            pass
    return None


def set_top_k(val: int | None):
    if val is None:
        _cfg()._set("top_k", None)
        return
    try:
        v = int(val)
        _cfg()._set("top_k", None if v < 1 else v)
    except (ValueError, TypeError):
        _cfg()._set("top_k", None)


def get_min_p() -> float | None:
    return _get_optional_float("min_p")


def set_min_p(val: float | None):
    _set_clamped_float("min_p", val, 0.0, 1.0)


def get_repeat_penalty() -> float | None:
    return _get_optional_float("repeat_penalty")


def set_repeat_penalty(val: float | None):
    _set_clamped_float("repeat_penalty", val, 0.5, 2.5)


def get_sampling_params() -> dict:
    return {
        "temperature": get_temperature(),
        "top_p": get_top_p(),
        "top_k": get_top_k(),
        "min_p": get_min_p(),
        "repeat_penalty": get_repeat_penalty(),
    }


def apply_sampling_preset(preset_name: str) -> dict:
    key = preset_name.lower().strip()
    aliases = {
        "coding": "code",
        "coder": "code",
        "deterministic": "precise",
        "exact": "precise",
        "math": "precise",
        "chat": "creative",
        "story": "creative",
        "reset": "default",
        "defaults": "default",
    }
    key = aliases.get(key, key)
    if key not in SAMPLING_PRESETS:
        raise ValueError(f"Неизвестный пресет '{preset_name}'. Доступные: {list(SAMPLING_PRESETS.keys())}")
    preset = SAMPLING_PRESETS[key]
    set_temperature(preset["temperature"])
    set_top_p(preset["top_p"])
    set_top_k(preset["top_k"])
    set_min_p(preset["min_p"])
    set_repeat_penalty(preset["repeat_penalty"])
    return preset


def reset_sampling_params():
    apply_sampling_preset("default")


def get_context_window() -> int:
    return _cfg()._get("context_window", 32768)


def set_context_window(size: int):
    _cfg()._set("context_window", size)


def get_max_generation_tokens() -> int:
    return _cfg()._get("max_generation_tokens", 8192)


def set_max_generation_tokens(tokens: int):
    _cfg()._set("max_generation_tokens", tokens)


def get_strip_reasoning() -> bool:
    return _cfg()._get("strip_reasoning", True)


def set_strip_reasoning(enabled: bool):
    _cfg()._set("strip_reasoning", enabled)
