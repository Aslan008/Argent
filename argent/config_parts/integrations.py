"""Paths, UI/feature toggles, RAG/search, browser, MCP, external KBs, Telegram, sounds, and desktop."""

import os
import sys
from pathlib import Path

DEFAULT_SOUND_EVENTS = {"done": "system", "prompt": "system", "error": "system"}
UI_STYLES = ("premium", "classic")


def _cfg():
    return sys.modules["argent.config"]


# ─── Paths & integrations ────────────────────────────────────────────────────

def get_hooks_dir() -> str:
    return _cfg()._get("hooks_dir", str(Path.cwd() / "plugins"))


def set_hooks_dir(path: str):
    _cfg()._set("hooks_dir", path)


def get_skills_dir() -> str:
    return _cfg()._get("skills_dir", str(Path.cwd() / "skills"))


def set_skills_dir(path: str):
    _cfg()._set("skills_dir", path)


def get_visuals_dir() -> str:
    return _cfg()._get("visuals_dir", str(Path.cwd() / "visuals"))


def set_visuals_dir(path: str):
    _cfg()._set("visuals_dir", path)


# ─── Feature toggles & presentation ──────────────────────────────────────────

def get_disabled_tools() -> list[str]:
    return _cfg()._get("disabled_tools", [])


def set_disabled_tools(tools_list: list[str]):
    _cfg()._set("disabled_tools", tools_list)


def get_verbose_status() -> bool:
    return _cfg()._get("verbose_status", True)


def set_verbose_status(enabled: bool):
    _cfg()._set("verbose_status", enabled)


def get_show_tool_results() -> bool:
    return _cfg()._get("show_tool_results", False)


def set_show_tool_results(enabled: bool):
    _cfg()._set("show_tool_results", enabled)


def get_debug_mode() -> bool:
    return _cfg()._get("debug_mode", False)


def set_debug_mode(enabled: bool):
    _cfg()._set("debug_mode", enabled)


def get_autonomous_plugins_enabled() -> bool:
    return _cfg()._get("autonomous_plugins", False)


def set_autonomous_plugins_enabled(enabled: bool):
    _cfg()._set("autonomous_plugins", enabled)


def get_disabled_plugins() -> list[str]:
    return _cfg()._get("disabled_plugins", [])


def set_disabled_plugins(plugins_list: list[str]):
    _cfg()._set("disabled_plugins", plugins_list)


def get_disabled_skills() -> list[str]:
    return _cfg()._get("disabled_skills", [])


def set_disabled_skills(skills_list: list[str]):
    _cfg()._set("disabled_skills", skills_list)


def get_trusted_files() -> dict:
    return _cfg()._get("trusted_files", {})


def set_trusted_files(files: dict):
    _cfg()._set("trusted_files", files)


def get_turn_snapshot_mode() -> str:
    val = _cfg()._get("turn_snapshot_mode", "compact")
    if not isinstance(val, str) or val.strip().lower() not in ("compact", "verbose", "off"):
        return "compact"
    return val.strip().lower()


def set_turn_snapshot_mode(mode: str):
    norm = str(mode or "").strip().lower()
    if norm not in ("compact", "verbose", "off"):
        raise ValueError(f"Invalid snapshot mode: '{mode}'. Must be 'compact', 'verbose', or 'off'.")
    _cfg()._set("turn_snapshot_mode", norm)


def get_system_prompt_style() -> str:
    val = _cfg()._get("system_prompt_style", "minimal")
    if not isinstance(val, str) or val.strip().lower() not in ("minimal", "full"):
        return "minimal"
    return val.strip().lower()


def set_system_prompt_style(style: str) -> None:
    norm = str(style or "").strip().lower()
    if norm not in ("minimal", "full"):
        raise ValueError(f"Invalid prompt style: '{style}'. Must be 'minimal' or 'full'.")
    _cfg()._set("system_prompt_style", norm)


def is_secret_redaction_enabled() -> bool:
    return bool(_cfg()._get("redact_secrets", True))


def set_secret_redaction_enabled(enabled: bool):
    _cfg()._set("redact_secrets", bool(enabled))


def get_ui_style() -> str:
    env = (os.environ.get("ARGENT_UI_STYLE") or "").strip().lower()
    if env in UI_STYLES:
        return env
    val = str(_cfg()._get("ui_style", "premium") or "").strip().lower()
    return val if val in UI_STYLES else "premium"


def set_ui_style(style: str):
    style = str(style).strip().lower()
    if style not in UI_STYLES:
        raise ValueError(f"Invalid UI style '{style}'. Choose from: 'premium', 'classic'")
    _cfg()._set("ui_style", style)


# ─── RAG / embeddings / search / timeouts ────────────────────────────────────

def get_embedding_provider() -> str:
    return _cfg()._get("embedding_provider", "sentence_transformers")


def set_embedding_provider(provider: str):
    _cfg()._set("embedding_provider", provider)


def get_ollama_embedding_model() -> str:
    return _cfg()._get("ollama_embedding_model", "nomic-embed-text")


def set_ollama_embedding_model(model: str):
    _cfg()._set("ollama_embedding_model", model)


def get_reranker_model() -> str:
    return _cfg()._get("reranker_model", "") or ""


def set_reranker_model(model: str):
    _cfg()._set("reranker_model", (model or "").strip())


def get_search_languages() -> list:
    value = _cfg()._get("search_languages", ["en"])
    if isinstance(value, str):
        value = [v.strip() for v in value.split(",")]
    return [v for v in (value or []) if v] or ["en"]


def set_search_languages(languages):
    if isinstance(languages, str):
        languages = [ln.strip() for ln in languages.split(",")]
    _cfg()._set("search_languages", [ln for ln in (languages or []) if ln] or ["en"])


def get_brave_api_key() -> str:
    return _cfg()._api_key("brave_api_key", "BRAVE_API_KEY") or ""


def set_brave_api_key(key: str):
    _cfg()._store_api_key("brave_api_key", (key or "").strip())


def get_ollama_api_key() -> str:
    return _cfg()._api_key("ollama_api_key", "OLLAMA_API_KEY") or ""


def set_ollama_api_key(key: str):
    _cfg()._store_api_key("ollama_api_key", (key or "").strip())


def get_search_engine() -> str:
    return _cfg()._get("search_engine", "all") or "all"


def set_search_engine(engine: str):
    _cfg()._set("search_engine", (engine or "all").strip().lower())


def get_stream_read_timeout() -> float:
    try:
        return max(30.0, float(_cfg()._get("stream_read_timeout", 180)))
    except (TypeError, ValueError):
        return 180.0


def set_stream_read_timeout(seconds: float):
    _cfg()._set("stream_read_timeout", max(30.0, float(seconds)))


def get_mcp_call_timeout() -> float:
    try:
        return max(5.0, float(_cfg()._get("mcp_call_timeout", 120)))
    except (TypeError, ValueError):
        return 120.0


def set_mcp_call_timeout(seconds: float):
    _cfg()._set("mcp_call_timeout", max(5.0, float(seconds)))


def get_desktop_notifications() -> bool:
    return bool(_cfg()._get("desktop_notifications", True))


def set_desktop_notifications(enabled: bool):
    _cfg()._set("desktop_notifications", bool(enabled))


def get_embedding_batch_size() -> int:
    try:
        return max(1, int(_cfg()._get("embedding_batch_size", 32)))
    except (TypeError, ValueError):
        return 32


def get_embedding_concurrency() -> int:
    try:
        return max(1, int(_cfg()._get("embedding_concurrency", 4)))
    except (TypeError, ValueError):
        return 4


def get_auto_rag() -> bool:
    return _cfg()._get("auto_rag", False)


def set_auto_rag(enabled: bool):
    _cfg()._set("auto_rag", enabled)


def get_auto_kb() -> bool:
    return _cfg()._get("auto_kb", True)


def set_auto_kb(enabled: bool):
    _cfg()._set("auto_kb", enabled)


def get_auto_retrieve() -> bool:
    return _cfg()._get("auto_retrieve", False)


def set_auto_retrieve(enabled: bool):
    _cfg()._set("auto_retrieve", enabled)


# ─── Browser automation ──────────────────────────────────────────────────────

def get_browser_mode() -> str:
    return _cfg()._get("browser_mode", "isolated")


def set_browser_mode(mode: str):
    _cfg()._set("browser_mode", mode)


def get_browser_state_mode() -> str:
    return _cfg()._get("browser_state_mode", "auto")


def set_browser_state_mode(mode: str):
    if mode not in ("auto", "a11y", "dom"):
        raise ValueError(f"Invalid browser_state_mode: {mode!r}. Must be 'auto', 'a11y', or 'dom'.")
    _cfg()._set("browser_state_mode", mode)


def get_effective_browser_state_mode() -> str:
    cfg = _cfg()
    mode = cfg.get_browser_state_mode()
    if mode == "auto":
        category = cfg.get_model_size_category(cfg.get_current_model())
        return "dom" if category in ("tiny", "small") else "a11y"
    return mode


def get_browser_name() -> str:
    return _cfg()._get("browser_name", "auto")


def set_browser_name(name: str):
    _cfg()._set("browser_name", name)


def get_browser_engine() -> str:
    return _cfg()._get("browser_engine", "obscura")


def set_browser_engine(engine: str):
    normalized = (engine or "").strip().lower()
    if normalized in ("playwright", "playwright_chromium"):
        normalized = "chromium"
    if normalized not in ("obscura", "chromium"):
        raise ValueError(f"Invalid browser_engine: {engine!r}. Must be 'obscura' or 'chromium'.")
    _cfg()._set("browser_engine", normalized)


def get_obscura_path() -> str:
    return _cfg()._get("obscura_path", "")


def set_obscura_path(path: str):
    _cfg()._set("obscura_path", (path or "").strip())


# ─── MCP servers & External KBs ──────────────────────────────────────────────

def get_mcp_servers(include_disabled: bool = False) -> list[dict]:
    servers = _cfg()._get("mcp_servers", [])
    if not isinstance(servers, list):
        return []
    if include_disabled:
        return servers
    return [s for s in servers if isinstance(s, dict) and s.get("enabled", True) is not False]


def set_mcp_servers(servers: list[dict]):
    _cfg()._set("mcp_servers", servers)


def add_mcp_server(
    name: str, server_type: str = "stdio", url: str = None, command: str = None, args: list = None, env: dict = None
):
    cfg = _cfg()
    servers = [s for s in cfg.get_mcp_servers(include_disabled=True) if s["name"] != name]
    entry = {"name": name, "type": server_type, "enabled": True}
    if url:
        entry["url"] = url
    if command:
        entry["command"] = command
    if args:
        entry["args"] = args
    if env:
        entry["env"] = env
    servers.append(entry)
    cfg.set_mcp_servers(servers)


def remove_mcp_server(name: str):
    cfg = _cfg()
    cfg.set_mcp_servers([s for s in cfg.get_mcp_servers(include_disabled=True) if s["name"] != name])


def toggle_mcp_server(name: str) -> bool:
    cfg = _cfg()
    servers = [dict(s) for s in cfg.get_mcp_servers(include_disabled=True) if isinstance(s, dict)]
    new_status = False
    for s in servers:
        if s.get("name") == name:
            new_status = not bool(s.get("enabled", True))
            s["enabled"] = new_status
            break
    cfg.set_mcp_servers(servers)
    return new_status


def get_external_kbs() -> list[dict]:
    return _cfg()._get("external_kbs", [])


def set_external_kbs(kbs: list[dict]):
    _cfg()._set("external_kbs", kbs)


def add_external_kb(kb_id: str, name: str, path: str):
    cfg = _cfg()
    kbs = [kb for kb in cfg.get_external_kbs() if kb["id"] != kb_id]
    kbs.append({"id": kb_id, "name": name, "path": path, "enabled": True})
    cfg.set_external_kbs(kbs)


def remove_external_kb(kb_id: str):
    cfg = _cfg()
    cfg.set_external_kbs([kb for kb in cfg.get_external_kbs() if kb["id"] != kb_id])


def toggle_external_kb(kb_id: str) -> bool:
    cfg = _cfg()
    kbs = cfg.get_external_kbs()
    new_status = False
    for kb in kbs:
        if kb["id"] == kb_id:
            kb["enabled"] = not kb.get("enabled", True)
            new_status = kb["enabled"]
            break
    cfg.set_external_kbs(kbs)
    return new_status


# ─── Telegram bot & sounds & desktop ─────────────────────────────────────────

def get_telegram_token() -> str | None:
    return _cfg()._get("telegram_token", None)


def set_telegram_token(token: str | None):
    _cfg()._set("telegram_token", token.strip() if token else None)


def get_telegram_chat_id() -> str | None:
    val = _cfg()._get("telegram_chat_id", None)
    return str(val) if val is not None else None


def set_telegram_chat_id(chat_id: str | int | None):
    _cfg()._set("telegram_chat_id", str(chat_id).strip() if chat_id is not None else None)


def get_telegram_enabled() -> bool:
    return bool(_cfg()._get("telegram_enabled", False))


def set_telegram_enabled(enabled: bool):
    _cfg()._set("telegram_enabled", bool(enabled))


def get_telegram_mode() -> str:
    mode = _cfg()._get("telegram_mode", "shared")
    return mode if mode in ("shared", "isolated") else "shared"


def set_telegram_mode(mode: str):
    if mode not in ("shared", "isolated"):
        raise ValueError(f"Unknown Telegram mode: {mode}. Must be 'shared' or 'isolated'.")
    _cfg()._set("telegram_mode", mode)


def get_telegram_groups() -> list:
    value = _cfg()._get("telegram_groups", [])
    return [str(g).strip() for g in value if str(g).strip()] if isinstance(value, list) else []


def add_telegram_group(chat_id: str | int) -> list:
    cfg = _cfg()
    groups = cfg.get_telegram_groups()
    cid = str(chat_id).strip()
    if cid and cid not in groups:
        groups.append(cid)
        cfg._set("telegram_groups", groups)
    return cfg.get_telegram_groups()


def remove_telegram_group(chat_id: str | int) -> list:
    cfg = _cfg()
    cid = str(chat_id).strip()
    groups = [g for g in cfg.get_telegram_groups() if g != cid]
    cfg._set("telegram_groups", groups)
    cfg.set_telegram_group_agent(cid, False)
    return cfg.get_telegram_groups()


def is_telegram_group_allowed(chat_id: str | int) -> bool:
    return str(chat_id).strip() in _cfg().get_telegram_groups()


def get_telegram_group_agent(chat_id: str | int) -> bool:
    value = _cfg()._get("telegram_group_agent", [])
    if not isinstance(value, list):
        return False
    return str(chat_id).strip() in [str(g).strip() for g in value]


def set_telegram_group_agent(chat_id: str | int, enabled: bool):
    cfg = _cfg()
    cid = str(chat_id).strip()
    if not cid:
        return
    current = [str(g).strip() for g in (cfg._get("telegram_group_agent", []) or []) if str(g).strip()]
    if enabled and cid not in current:
        current.append(cid)
    elif not enabled:
        current = [g for g in current if g != cid]
    cfg._set("telegram_group_agent", current)


def get_chat_personas() -> dict:
    value = _cfg()._get("telegram_personas", {})
    if not isinstance(value, dict):
        return {}
    return {str(k).strip(): str(v).strip() for k, v in value.items() if str(v).strip()}


def get_chat_persona(chat_id: str | int) -> str:
    return _cfg().get_chat_personas().get(str(chat_id).strip(), "")


def set_chat_persona(chat_id: str | int, text: str | None):
    cfg = _cfg()
    key = str(chat_id).strip()
    if not key:
        return
    personas = cfg.get_chat_personas()
    cleaned = (text or "").strip()
    if cleaned:
        personas[key] = cleaned
    else:
        personas.pop(key, None)
    cfg._set("telegram_personas", personas)


def get_telegram_model() -> str:
    return str(_cfg()._get("telegram_model", "") or "").strip()


def set_telegram_model(model: str | None):
    _cfg()._set("telegram_model", str(model).strip() if model else "")


def get_telegram_provider() -> str:
    return str(_cfg()._get("telegram_provider", "") or "").strip()


def set_telegram_provider(provider: str | None):
    _cfg()._set("telegram_provider", str(provider).strip() if provider else "")


def get_telegram_reactions() -> str:
    value = str(_cfg()._get("telegram_reactions", "auto") or "auto").strip().lower()
    return "off" if value in ("off", "none", "no", "выкл") else "auto"


def set_telegram_reactions(mode: str):
    off = str(mode).strip().lower() in ("off", "none", "no", "выкл")
    _cfg()._set("telegram_reactions", "off" if off else "auto")


def get_telegram_games() -> bool:
    return bool(_cfg()._get("telegram_games", True))


def set_telegram_games(enabled: bool):
    _cfg()._set("telegram_games", bool(enabled))


def get_telegram_game_time() -> int:
    try:
        return max(5, min(300, int(_cfg()._get("telegram_game_time", 30))))
    except (TypeError, ValueError):
        return 30


def get_sound_notification() -> bool:
    val = _cfg()._get("sound_notification", True)
    if isinstance(val, str):
        return val.strip().lower() not in ("false", "0", "off", "no", "disable")
    return bool(val)


def set_sound_notification(enabled: bool):
    _cfg()._set("sound_notification", bool(enabled))


def get_sound_events_config() -> dict[str, str]:
    raw = _cfg()._get("sound_events", {})
    res = dict(DEFAULT_SOUND_EVENTS)
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k in res and isinstance(v, str):
                res[k] = v.strip()
    return res


def get_sound_event(event: str) -> str:
    norm_event = str(event).strip().lower() if event else "done"
    if norm_event in ("confirm", "attention"):
        norm_event = "prompt"
    return _cfg().get_sound_events_config().get(norm_event, "system")


def set_sound_event(event: str, value: str):
    cfg = _cfg()
    norm_event = str(event).strip().lower() if event else "done"
    norm_val = str(value).strip() if value else "system"
    if norm_event not in ("done", "prompt", "error", "all", "*", "confirm", "attention"):
        raise ValueError(f"Unknown sound event: '{event}'. Must be one of: done, prompt, error, all")
    current = cfg.get_sound_events_config()
    if norm_event in ("all", "*"):
        for k in ("done", "prompt", "error"):
            current[k] = norm_val
    else:
        if norm_event in ("confirm", "attention"):
            norm_event = "prompt"
        current[norm_event] = norm_val
    cfg._set("sound_events", current)


def get_desktop_allowed_apps() -> list:
    value = _cfg()._get("desktop_allowed_apps", [])
    if not isinstance(value, list):
        return []
    return [str(v).strip().lower() for v in value if str(v).strip()]


def set_desktop_allowed_apps(apps: list):
    cleaned = []
    for app in apps or []:
        name = str(app).strip().lower()
        if name and name not in cleaned:
            cleaned.append(name)
    _cfg()._set("desktop_allowed_apps", cleaned)


def get_desktop_stop_chord() -> str:
    value = str(_cfg()._get("desktop_stop_chord", "") or "").strip().lower()
    return value or "ctrl+alt+shift+f12"


def set_desktop_stop_chord(chord: str):
    _cfg()._set("desktop_stop_chord", str(chord or "").strip().lower())


def get_tool_gateway_enabled() -> bool:
    """Whether late tool groups are hidden behind `load_tools` to save prompt context."""
    return bool(_cfg()._get("tool_gateway", True))


def set_tool_gateway_enabled(enabled: bool):
    _cfg()._set("tool_gateway", bool(enabled))
