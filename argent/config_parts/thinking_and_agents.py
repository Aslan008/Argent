"""Thinking levels, subagent/critic/auxiliary/fallback, memory/dream, local agents, and Leeth settings."""

import os
import sys
from contextlib import contextmanager

THINKING_LEVELS = ("off", "auto", "low", "medium", "high", "xhigh")
LEETH_BACKENDS = ("legacy", "leeth2")


def _cfg():
    return sys.modules["argent.config"]


def thinking_settings(level: str | None) -> dict | None:
    """Resolve a named thinking level to explicit mode/effort/budget knobs or None to inherit."""
    key = (level or "").strip().lower()
    if key in ("", "auto", "inherit", "default"):
        return None
    if key == "off":
        return {"mode": "off", "effort": None, "budget": 0}
    if key in ("minimal", "low", "medium", "high", "xhigh", "max"):
        return {"mode": "on", "effort": "low" if key == "minimal" else key, "budget": None}
    raise ValueError(f"thinking must be one of {', '.join(_cfg().THINKING_LEVELS)}; got {level!r}")


@contextmanager
def thinking_scope(
    level: str | None = None, *, mode: str | None = None, effort: str | None = None, budget: int | None = None
):
    """Apply a thinking level only inside this contextvar block."""
    cfg = _cfg()
    base = (thinking_settings(level) or {}) if level is not None else {}
    value = {
        "mode": mode if mode is not None else base.get("mode"),
        "effort": effort if effort is not None else base.get("effort"),
        "budget": budget if budget is not None else base.get("budget"),
    }
    if value["mode"] is None and value["effort"] is None and value["budget"] is None:
        yield
        return
    token = cfg._thinking_scope.set(value)
    try:
        yield
    finally:
        cfg._thinking_scope.reset(token)


def current_thinking_scope() -> dict | None:
    return _cfg()._thinking_scope.get()


def get_thinking_mode() -> str:
    cfg = _cfg()
    scope = cfg._thinking_scope.get()
    if scope and scope.get("mode"):
        return scope["mode"]
    return cfg._get("thinking_mode", "auto")


def set_thinking_mode(mode: str):
    _cfg()._set("thinking_mode", mode)


def get_reasoning_effort() -> str | None:
    cfg = _cfg()
    scope = cfg._thinking_scope.get()
    if scope and scope.get("effort"):
        return scope["effort"]
    return cfg._get("reasoning_effort", None)


def set_reasoning_effort(effort: str | None):
    _cfg()._set("reasoning_effort", effort)


def get_thinking_budget() -> int | None:
    cfg = _cfg()
    scope = cfg._thinking_scope.get()
    if scope and scope.get("budget") is not None:
        return scope["budget"]
    return cfg._get("thinking_budget", None)


def set_thinking_budget(budget: int | None):
    _cfg()._set("thinking_budget", budget)


def get_thinking_rethink() -> bool:
    return _cfg()._get("thinking_rethink", False)


def set_thinking_rethink(enabled: bool):
    _cfg()._set("thinking_rethink", bool(enabled))


COMPACTION_THINKING_LEVELS = ("off", "low", "medium", "high")


def get_compaction_thinking_auto() -> bool:
    return bool(_cfg()._get("compaction_thinking_auto", False))


def set_compaction_thinking_auto(enabled: bool):
    _cfg()._set("compaction_thinking_auto", bool(enabled))


def get_compaction_thinking_level() -> str:
    val = str(_cfg()._get("compaction_thinking_level", "low") or "low").strip().lower()
    return val if val in COMPACTION_THINKING_LEVELS else "low"


def set_compaction_thinking_level(level: str):
    key = str(level or "low").strip().lower()
    if key not in COMPACTION_THINKING_LEVELS:
        key = "low"
    _cfg()._set("compaction_thinking_level", key)


def get_compaction_thinking_override() -> str | None:
    """Return compaction thinking override level, or None to keep the active chat level."""
    if not get_compaction_thinking_auto():
        return None
    return get_compaction_thinking_level()


MCP_SERVER_EFFORT_LEVELS = ("off", "low", "medium", "high")


def get_mcp_server_model() -> str:
    return (_cfg()._get("mcp_server_model", "") or "").strip()


def set_mcp_server_model(model: str):
    _cfg()._set("mcp_server_model", (model or "").strip())


def get_mcp_server_provider() -> str:
    return (_cfg()._get("mcp_server_provider", "") or "").strip()


def set_mcp_server_provider(provider: str):
    _cfg()._set("mcp_server_provider", (provider or "").strip().lower())


def get_mcp_server_default_effort() -> str:
    val = str(_cfg()._get("mcp_server_default_effort", "") or "").strip().lower()
    return val if val in MCP_SERVER_EFFORT_LEVELS else ""


def set_mcp_server_default_effort(level: str):
    key = str(level or "").strip().lower()
    if key and key not in MCP_SERVER_EFFORT_LEVELS:
        key = ""
    _cfg()._set("mcp_server_default_effort", key)


def get_mcp_server_max_effort() -> str:
    val = str(_cfg()._get("mcp_server_max_effort", "high") or "high").strip().lower()
    return val if val in MCP_SERVER_EFFORT_LEVELS else "high"


def set_mcp_server_max_effort(level: str):
    key = str(level or "high").strip().lower()
    if key not in MCP_SERVER_EFFORT_LEVELS:
        key = "high"
    _cfg()._set("mcp_server_max_effort", key)


def get_mcp_server_allow_edit() -> bool:
    return bool(_cfg()._get("mcp_server_allow_edit", True))


def set_mcp_server_allow_edit(enabled: bool):
    _cfg()._set("mcp_server_allow_edit", bool(enabled))


def get_mcp_server_max_turns() -> int:
    try:
        val = int(_cfg()._get("mcp_server_max_turns", 20))
    except (TypeError, ValueError):
        val = 20
    return max(1, min(100, val))


def set_mcp_server_max_turns(turns: int):
    try:
        val = int(turns)
    except (TypeError, ValueError):
        val = 20
    _cfg()._set("mcp_server_max_turns", max(1, min(100, val)))


def get_mcp_server_max_depth() -> int:
    try:
        val = int(_cfg()._get("mcp_server_max_depth", 2))
    except (TypeError, ValueError):
        val = 2
    return max(1, min(10, val))


def set_mcp_server_max_depth(depth: int):
    try:
        val = int(depth)
    except (TypeError, ValueError):
        val = 2
    _cfg()._set("mcp_server_max_depth", max(1, min(10, val)))


def resolve_mcp_server_effort(requested: str | None = None) -> str | None:
    """Resolve effective thinking/effort level for an external MCP request, capped by max_effort."""
    cfg = _cfg()
    cap = cfg.get_mcp_server_max_effort()
    cap_idx = MCP_SERVER_EFFORT_LEVELS.index(cap)
    req = (requested or "").strip().lower()
    if req in MCP_SERVER_EFFORT_LEVELS:
        return MCP_SERVER_EFFORT_LEVELS[min(MCP_SERVER_EFFORT_LEVELS.index(req), cap_idx)]
    default_lvl = cfg.get_mcp_server_default_effort()
    if default_lvl in MCP_SERVER_EFFORT_LEVELS:
        return MCP_SERVER_EFFORT_LEVELS[min(MCP_SERVER_EFFORT_LEVELS.index(default_lvl), cap_idx)]
    return None


def get_subagent_model() -> str:
    return (_cfg()._get("subagent_model", "") or "").strip()


def get_subagent_provider() -> str:
    return (_cfg()._get("subagent_provider", "") or "").strip()


def get_subagent_thinking() -> str:
    return (_cfg()._get("subagent_thinking", "") or "").strip().lower()


def get_thinking_display_label() -> str:
    cfg = _cfg()
    mode = (cfg.get_thinking_mode() or "auto").upper()
    effort = cfg.get_reasoning_effort()
    rethink = cfg.get_thinking_rethink()
    suffix = "+rethink" if rethink else ""
    if mode == "OFF":
        return f"OFF{suffix}" if rethink else "OFF"
    if effort:
        return f"{mode}/{effort}{suffix}"
    return f"{mode}{suffix}"


def get_thinking_level() -> str:
    cfg = _cfg()
    mode = (cfg.get_thinking_mode() or "auto").strip().lower()
    effort = (cfg.get_reasoning_effort() or "").strip().lower()
    if mode == "off":
        return "off"
    if effort in THINKING_LEVELS:
        return effort
    return "auto"


def set_thinking_level(level: str) -> str:
    cfg = _cfg()
    val = (level or "").strip().lower()
    if val not in THINKING_LEVELS:
        raise ValueError(f"Invalid thinking level '{level}'. Choose from: {', '.join(THINKING_LEVELS)}.")
    if val == "off":
        cfg.set_thinking_mode("off")
        cfg.set_reasoning_effort(None)
    elif val == "auto":
        cfg.set_thinking_mode("auto")
        cfg.set_reasoning_effort(None)
    else:
        cfg.set_thinking_mode("on")
        cfg.set_reasoning_effort(val)
    return val


def get_thinking_display_mode() -> str:
    return _cfg()._get("thinking_display_mode", "summary")


def set_thinking_display_mode(mode: str):
    val = mode.strip().lower() if mode else "summary"
    if val not in ("summary", "full"):
        raise ValueError(f"Invalid thinking display mode '{mode}'. Must be 'summary' or 'full'.")
    _cfg()._set("thinking_display_mode", val)


def get_critic_auto() -> bool:
    return _cfg()._get("critic_auto", False)


def set_critic_auto(val: bool):
    _cfg()._set("critic_auto", val)


def get_rooms_spawn() -> bool:
    return _cfg()._get("rooms_spawn", False)


def set_rooms_spawn(val: bool):
    _cfg()._set("rooms_spawn", val)


def get_rooms_hint() -> bool:
    return bool(_cfg()._get("rooms_hint", True))


def set_rooms_hint(val: bool):
    _cfg()._set("rooms_hint", bool(val))


def get_critic_model() -> str:
    return _cfg()._get("critic_model", "")


def set_critic_model(name: str):
    _cfg()._set("critic_model", name)


def get_critic_provider() -> str:
    return _cfg()._get("critic_provider", "")


def set_critic_provider(name: str):
    _cfg()._set("critic_provider", name)


ORCHESTRATOR_ROLES = ("coder", "researcher", "reviewer", "critic")


def get_orchestrator_enabled() -> bool:
    """Whether Coordinator/Orchestrator mode is enabled for the main agent."""
    return bool(_cfg()._get("orchestrator_enabled", False))


def set_orchestrator_enabled(enabled: bool) -> bool:
    val = bool(enabled)
    _cfg()._set("orchestrator_enabled", val)
    return val


def get_role_model_config(role: str) -> dict:
    """Return per-role model configuration: provider, model, thinking, context_window."""
    key = (role or "").strip().lower()
    raw_all = _cfg()._get("role_models", {})
    raw = raw_all.get(key, {}) if isinstance(raw_all, dict) else {}
    if not isinstance(raw, dict):
        raw = {}
    prov = (raw.get("provider") or "").strip().lower()
    mod = (raw.get("model") or "").strip()
    thk = (raw.get("thinking") or "").strip().lower()
    try:
        ctx = max(0, int(raw.get("context_window") or 0))
    except (TypeError, ValueError):
        ctx = 0
    if key == "critic":
        if not prov:
            prov = (get_critic_provider() or "").strip().lower()
        if not mod:
            mod = (get_critic_model() or "").strip()
    return {
        "provider": prov,
        "model": mod,
        "thinking": thk,
        "context_window": ctx,
    }


def set_role_model_config(
    role: str,
    provider: str = "",
    model: str = "",
    thinking: str = "",
    context_window: int = 0,
) -> dict:
    """Save per-role model overrides; empty values mean inherit from Main/Subagent defaults."""
    key = (role or "").strip().lower()
    if key not in ORCHESTRATOR_ROLES:
        raise ValueError(f"Unknown orchestrator role: {role!r}")
    cfg = _cfg()
    prov = cfg.normalize_provider_name(provider) if (provider or "").strip() else ""
    mod = (model or "").strip()
    thk = (thinking or "").strip().lower()
    if thk:
        thinking_settings(thk)
    try:
        ctx = max(0, int(context_window or 0))
    except (TypeError, ValueError):
        ctx = 0

    current = cfg._get("role_models", {})
    updated = dict(current) if isinstance(current, dict) else {}
    entry = {
        "provider": prov,
        "model": mod,
        "thinking": thk,
        "context_window": ctx,
    }
    if not any((prov, mod, thk, ctx)):
        updated.pop(key, None)
    else:
        updated[key] = entry
    cfg._set("role_models", updated)

    if key == "critic":
        set_critic_provider(prov)
        set_critic_model(mod)
    return entry


def get_all_role_models() -> dict:
    """Return normalized model config for every orchestrator role."""
    return {role: get_role_model_config(role) for role in ORCHESTRATOR_ROLES}


def get_command_guard() -> str:
    return _cfg()._get("command_guard", "warn")


def set_command_guard(level: str):
    _cfg()._set("command_guard", level)


def get_loop_guard_mode() -> str:
    return _cfg()._get("loop_guard_mode", "auto")


def set_loop_guard_mode(mode: str):
    mode_clean = (mode or "auto").lower().strip()
    if mode_clean not in ("auto", "on", "off"):
        raise ValueError(f"Invalid loop_guard mode '{mode}'. Valid: 'auto', 'on', 'off'")
    _cfg()._set("loop_guard_mode", mode_clean)


def get_auxiliary_model() -> str | None:
    return _cfg()._get("auxiliary_model")


def set_auxiliary_model(model: str | None):
    cfg = _cfg()
    if model is None:
        config = cfg.load_config()
        config.pop("auxiliary_model", None)
        cfg.save_config(config)
    else:
        cfg._set("auxiliary_model", model)


def get_auxiliary_provider() -> str | None:
    return _cfg()._get("auxiliary_provider")


def set_auxiliary_provider(provider: str | None):
    cfg = _cfg()
    if provider is None:
        config = cfg.load_config()
        config.pop("auxiliary_provider", None)
        cfg.save_config(config)
    else:
        cfg._set("auxiliary_provider", provider)


def get_compress_fallback_models() -> list:
    value = _cfg()._get("compress_fallback_models", [])
    return [str(m).strip() for m in value if str(m).strip()] if isinstance(value, list) else []


def set_compress_fallback_models(models: list | None):
    _cfg()._set("compress_fallback_models", [str(m).strip() for m in (models or []) if str(m).strip()])


def get_compress_on_failure() -> str:
    value = str(_cfg()._get("compress_on_failure", "auto") or "auto").strip().lower()
    return value if value in ("auto", "ask") else "auto"


def set_compress_on_failure(mode: str):
    _cfg()._set("compress_on_failure", "ask" if str(mode).strip().lower() == "ask" else "auto")


def get_model_fallback_enabled() -> bool:
    return bool(_cfg()._get("model_fallback_enabled", True))


def set_model_fallback_enabled(enabled: bool):
    _cfg()._set("model_fallback_enabled", bool(enabled))


def get_model_fallback_chain() -> list:
    value = _cfg()._get("model_fallback_chain", [])
    return [str(m).strip() for m in value if str(m).strip()] if isinstance(value, list) else []


def set_model_fallback_chain(models: list | None):
    _cfg()._set("model_fallback_chain", [str(m).strip() for m in (models or []) if str(m).strip()])


def get_model_fallback_switch_limit() -> int:
    try:
        return max(1, min(10, int(_cfg()._get("model_fallback_switch_limit", 5))))
    except (TypeError, ValueError):
        return 5


def get_compress_retries() -> int:
    try:
        return max(1, min(6, int(_cfg()._get("compress_retries", 3))))
    except (TypeError, ValueError):
        return 3


def set_compress_retries(count: int):
    _cfg()._set("compress_retries", max(1, min(6, int(count))))


def is_summary_precompute_enabled() -> bool:
    return bool(_cfg()._get("summary_precompute", True))


def set_summary_precompute_enabled(enabled: bool):
    _cfg()._set("summary_precompute", bool(enabled))


def get_network_patience() -> float:
    try:
        return max(0.0, min(86400.0, float(_cfg()._get("network_patience", 900))))
    except (TypeError, ValueError):
        return 900.0


def set_network_patience(seconds: float):
    _cfg()._set("network_patience", max(0.0, min(86400.0, float(seconds))))


def is_local_governor_enabled() -> bool:
    return bool(_cfg()._get("local_governor", True))


def set_local_governor_enabled(enabled: bool):
    _cfg()._set("local_governor", bool(enabled))


def get_local_parallelism() -> int:
    try:
        return min(8, max(1, int(_cfg()._get("local_parallelism", 1))))
    except (TypeError, ValueError):
        return 1


def set_local_parallelism(value: int):
    _cfg()._set("local_parallelism", min(8, max(1, int(value))))


def is_lower_server_priority_enabled() -> bool:
    return bool(_cfg()._get("lower_model_server_priority", False))


def set_lower_server_priority_enabled(enabled: bool):
    _cfg()._set("lower_model_server_priority", bool(enabled))


def is_limit_server_threads_enabled() -> bool:
    return bool(_cfg()._get("limit_server_threads", False))


def set_limit_server_threads_enabled(enabled: bool):
    _cfg()._set("limit_server_threads", bool(enabled))


def get_advisor_model() -> str:
    return _cfg()._get("advisor_model", "")


def set_advisor_model(name: str):
    _cfg()._set("advisor_model", name)


def get_advisor_provider() -> str:
    return _cfg()._get("advisor_provider", "")


def set_advisor_provider(name: str):
    _cfg()._set("advisor_provider", name)


def is_advisor_cloud_consented() -> bool:
    return bool(_cfg()._get("advisor_cloud_consent", False))


def set_advisor_cloud_consented(enabled: bool):
    _cfg()._set("advisor_cloud_consent", bool(enabled))


def get_ultracode_level():
    value = _cfg()._get("ultracode_level", "auto")
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value)
    if isinstance(value, int) and 0 <= value <= 3:
        return value
    return "auto"


def set_ultracode_level(value):
    _cfg()._set("ultracode_level", value if value == "auto" else min(3, max(0, int(value))))


def is_ultracode_keyword_enabled() -> bool:
    return bool(_cfg()._get("workflow_keyword_trigger", True))


def set_ultracode_keyword_enabled(enabled: bool):
    _cfg()._set("workflow_keyword_trigger", bool(enabled))


def get_ultracode_max_minutes() -> int:
    try:
        return min(24 * 60, max(5, int(_cfg()._get("ultracode_max_minutes", 120))))
    except (TypeError, ValueError):
        return 120


def set_ultracode_max_minutes(minutes: int):
    _cfg()._set("ultracode_max_minutes", min(24 * 60, max(5, int(minutes))))


def is_memory_enabled() -> bool:
    return bool(_cfg()._get("memory_enabled", True))


def set_memory_enabled(enabled: bool):
    _cfg()._set("memory_enabled", bool(enabled))


def get_dream_model() -> str:
    return _cfg()._get("dream_model", "")


def set_dream_model(name: str):
    _cfg()._set("dream_model", name)


def get_dream_provider() -> str:
    return _cfg()._get("dream_provider", "")


def set_dream_provider(name: str):
    _cfg()._set("dream_provider", name)


def is_memory_cloud_consented() -> bool:
    return bool(_cfg()._get("memory_cloud_consent", False))


def set_memory_cloud_consented(enabled: bool):
    _cfg()._set("memory_cloud_consent", bool(enabled))


def is_dream_global_enabled() -> bool:
    return bool(_cfg()._get("dream_global", False))


def set_dream_global_enabled(enabled: bool):
    _cfg()._set("dream_global", bool(enabled))


def is_dream_on_battery_allowed() -> bool:
    return bool(_cfg()._get("dream_on_battery", False))


def set_dream_on_battery_allowed(enabled: bool):
    _cfg()._set("dream_on_battery", bool(enabled))


def is_local_agent_enabled() -> bool:
    return bool(_cfg()._get("local_agent_enabled", False))


def set_local_agent_enabled(enabled: bool):
    _cfg()._set("local_agent_enabled", bool(enabled))


def get_local_model_tier() -> int:
    try:
        return max(0, min(3, int(_cfg()._get("local_model_tier", 2))))
    except (TypeError, ValueError):
        return 2


def set_local_model_tier(tier: int | str):
    if str(tier).strip().lower() in ("0", "cloud", "t0", "c"):
        val = 0
    else:
        try:
            val = max(0, min(3, int(tier)))
        except (TypeError, ValueError):
            val = 2
    _cfg()._set("local_model_tier", val)


def get_local_model_path() -> str | None:
    return _cfg()._get("local_model_path", None)


def set_local_model_path(path: str | None):
    _cfg()._set("local_model_path", (path or "").strip() if path else None)


def get_local_agent_cloud_provider() -> str:
    cfg = _cfg()
    prov = cfg._get("local_agent_cloud_provider")
    if prov:
        return str(prov).strip().lower()
    return cfg._get("auxiliary_provider") or "openrouter"


def set_local_agent_cloud_provider(provider: str | None):
    _cfg()._set("local_agent_cloud_provider", (provider or "").strip().lower() if provider else None)


def get_local_agent_cloud_model() -> str:
    cfg = _cfg()
    m = cfg._get("local_agent_cloud_model")
    if m:
        return str(m).strip()
    return cfg._get("auxiliary_model") or "google/gemini-2.0-flash-exp:free"


def set_local_agent_cloud_model(model: str | None):
    _cfg()._set("local_agent_cloud_model", (model or "").strip() if model else None)


def is_local_agent_cloud_fallback() -> bool:
    return bool(_cfg()._get("local_agent_cloud_fallback", True))


def set_local_agent_cloud_fallback(enabled: bool):
    _cfg()._set("local_agent_cloud_fallback", bool(enabled))


def get_local_agent_timeout() -> float:
    try:
        return max(5.0, float(_cfg()._get("local_agent_timeout", 30.0)))
    except (TypeError, ValueError):
        return 30.0


def set_local_agent_timeout(seconds: float):
    _cfg()._set("local_agent_timeout", max(5.0, float(seconds)))


def get_needle_enabled() -> bool:
    return bool(_cfg()._get("needle_enabled", False))


def set_needle_enabled(enabled: bool):
    _cfg()._set("needle_enabled", bool(enabled))


def get_needle_fast_path() -> bool:
    return bool(_cfg()._get("needle_fast_path", False))


def set_needle_fast_path(enabled: bool):
    _cfg()._set("needle_fast_path", bool(enabled))


def get_fast_mode() -> bool:
    return _cfg().get_fast_dispatch_backend() != "off"


def set_fast_mode(enabled: bool):
    cfg = _cfg()
    if enabled:
        prev = cfg._get("fast_dispatch_backend_prev", "leeth")
        cfg.set_fast_dispatch_backend(prev if prev != "off" else "leeth")
    else:
        cur = cfg.get_fast_dispatch_backend()
        if cur != "off":
            cfg._set("fast_dispatch_backend_prev", cur)
        cfg.set_fast_dispatch_backend("off")


def get_micromodel_enabled() -> bool:
    return _cfg().get_fast_dispatch_backend() == "micromodel"


def set_micromodel_enabled(enabled: bool):
    _cfg().set_fast_dispatch_backend("micromodel" if enabled else "off")


def get_speculative_lookahead_enabled() -> bool:
    cfg = _cfg()
    return cfg._get("speculative_lookahead_enabled", True) and cfg.get_micromodel_enabled()


def set_speculative_lookahead_enabled(enabled: bool):
    _cfg()._set("speculative_lookahead_enabled", bool(enabled))


def get_leeth_enabled() -> bool:
    val = _cfg()._get("leeth_enabled", None)
    if val is not None:
        return bool(val)
    try:
        from src.leeth.runtime import leeth

        return leeth.is_available
    except Exception:
        return False


def set_leeth_enabled(enabled: bool):
    _cfg()._set("leeth_enabled", bool(enabled))


def get_fast_dispatch_backend() -> str:
    cfg = _cfg()
    val = cfg._get("fast_dispatch_backend", None)
    if val is not None:
        return str(val).lower().strip()
    if cfg.get_leeth_enabled():
        return "leeth"
    return "off"


def set_fast_dispatch_backend(backend: str):
    b = str(backend).lower().strip()
    if b not in ("leeth", "micromodel", "needle", "off"):
        raise ValueError(
            f"Invalid fast dispatch backend '{backend}'. Choose from: 'leeth', 'micromodel', 'needle', 'off'"
        )
    _cfg()._set("fast_dispatch_backend", b)


def get_leeth_backend() -> str:
    val = os.environ.get("LEETH_BACKEND") or _cfg()._get("leeth_backend", "legacy")
    val = str(val).lower().strip()
    return val if val in LEETH_BACKENDS else "legacy"


def set_leeth_backend(backend: str):
    b = str(backend).lower().strip()
    if b not in LEETH_BACKENDS:
        raise ValueError(f"Invalid Leeth backend '{backend}'. Choose from: {', '.join(LEETH_BACKENDS)}")
    _cfg()._set("leeth_backend", b)


def get_leeth_device() -> str:
    return _cfg()._get("leeth_device", "auto")


def set_leeth_device(device: str):
    dev = device.lower().strip()
    if dev not in ("auto", "cuda", "cpu", "onnx"):
        raise ValueError(f"Invalid device '{device}'. Choose from: 'auto', 'cuda', 'cpu', 'onnx'")
    _cfg()._set("leeth_device", dev)


def get_leeth_review_mode() -> str:
    val = _cfg()._get("leeth_review_mode", "agent")
    return val if val in ("off", "agent", "human") else "agent"


def set_leeth_review_mode(mode: str):
    mode = mode.lower().strip()
    if mode not in ("off", "agent", "human"):
        raise ValueError(f"Invalid review mode '{mode}'. Choose from: 'off', 'agent', 'human'")
    _cfg()._set("leeth_review_mode", mode)


def get_leeth_feedback_enabled() -> bool:
    return bool(_cfg()._get("leeth_feedback_enabled", True))


def set_leeth_feedback_enabled(enabled: bool):
    _cfg()._set("leeth_feedback_enabled", bool(enabled))
