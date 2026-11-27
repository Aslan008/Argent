"""Tests for Orchestrator mode, per-role model config, and Model Studio bridge APIs."""

import json

import argent.config as config
from src.agent.subagents import resolve_target
from src.bridge.repl_bridge import ReplBridge


def test_role_model_config_roundtrip_and_resolve_target(tmp_path, monkeypatch):
    cfg_file = tmp_path / "cfg.json"
    monkeypatch.setattr(config, "CONFIG_FILE", cfg_file)
    monkeypatch.setattr(config, "_CONFIG_CACHE", None)
    monkeypatch.setattr(config, "_CONFIG_MTIME", None)

    assert config.get_orchestrator_enabled() is False
    config.set_orchestrator_enabled(True)
    assert config.get_orchestrator_enabled() is True

    config.set_role_model_config("coder", provider="ollama", model="qwen2.5-coder:32b", thinking="low", context_window=16384)
    coder_cfg = config.get_role_model_config("coder")
    assert coder_cfg["provider"] == "ollama"
    assert coder_cfg["model"] == "qwen2.5-coder:32b"
    assert coder_cfg["thinking"] == "low"
    assert coder_cfg["context_window"] == 16384

    model, prov, think = resolve_target(role="coder", strict=False)
    assert model == "qwen2.5-coder:32b"
    assert prov == "ollama"
    assert think == "low"

    # Unset role inherits defaults
    r_model, r_prov, r_think = resolve_target(role="researcher", strict=False)
    assert (r_model, r_prov, r_think) == ("", "", "")


def test_model_studio_bridge_state_and_apply(tmp_path, monkeypatch):
    cfg_file = tmp_path / "cfg.json"
    monkeypatch.setattr(config, "CONFIG_FILE", cfg_file)
    monkeypatch.setattr(config, "_CONFIG_CACHE", None)
    monkeypatch.setattr(config, "_CONFIG_MTIME", None)

    class _DummyAgent:
        provider = "ollama"
        model_name = "llama3.1"

        def refresh_tier(self):
            pass

    class _DummySession:
        agent = _DummyAgent()

    bridge = ReplBridge.__new__(ReplBridge)
    bridge.session = _DummySession()
    monkeypatch.setattr(bridge, "fetch_provider_models", lambda prov: json.dumps(["llama3.1", "qwen2.5:14b"]))

    raw = bridge.get_model_studio_state()
    state = json.loads(raw)
    assert state["orchestrator_enabled"] is False
    assert "coder" in state["roles"]

    payload = {
        "orchestrator_enabled": True,
        "main": {
            "provider": "openrouter",
            "model": "anthropic/claude-sonnet-4",
            "context_window": 131072,
            "thinking": "high",
            "tier_override": "cloud",
        },
        "roles": {
            "coder": {
                "provider": "ollama",
                "model": "qwen2.5-coder:14b",
                "thinking": "low",
                "context_window": 32768,
            },
        },
    }
    updated = json.loads(bridge.apply_model_studio(json.dumps(payload)))
    assert updated["orchestrator_enabled"] is True
    assert updated["main"]["provider"] == "openrouter"
    assert updated["main"]["model"] == "anthropic/claude-sonnet-4"
    assert updated["main"]["context_window"] == 131072
    assert updated["main"]["thinking"] == "high"
    assert updated["main"]["tier_override"] == "cloud"
    assert updated["roles"]["coder"]["model"] == "qwen2.5-coder:14b"
    assert bridge.agent.provider == "openrouter"
    assert bridge.agent.model_name == "anthropic/claude-sonnet-4"


def test_thinking_studio_bridge_state_and_apply(tmp_path, monkeypatch):
    cfg_file = tmp_path / "cfg.json"
    monkeypatch.setattr(config, "CONFIG_FILE", cfg_file)
    monkeypatch.setattr(config, "_CONFIG_CACHE", None)
    monkeypatch.setattr(config, "_CONFIG_MTIME", None)

    bridge = ReplBridge.__new__(ReplBridge)
    initial = json.loads(bridge.get_thinking_studio_state())
    assert initial["thinking_mode"] == "auto"
    assert initial["compaction_thinking_auto"] is False
    assert initial["compaction_thinking_level"] == "low"

    res = json.loads(
        bridge.apply_thinking_studio(
            json.dumps({
                "thinking_mode": "on",
                "reasoning_effort": "high",
                "thinking_budget": 16384,
                "thinking_rethink": True,
                "thinking_display_mode": "full",
                "strip_reasoning": False,
                "compaction_thinking_auto": True,
                "compaction_thinking_level": "off",
            })
        )
    )
    assert res["thinking_mode"] == "on"
    assert res["reasoning_effort"] == "high"
    assert res["thinking_budget"] == 16384
    assert res["thinking_rethink"] is True
    assert res["thinking_display_mode"] == "full"
    assert res["strip_reasoning"] is False
    assert res["compaction_thinking_auto"] is True
    assert res["compaction_thinking_level"] == "off"
