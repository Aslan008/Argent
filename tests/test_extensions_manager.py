"""Tests for MCP, skills, and plugins enable/disable/delete management."""

import json

import argent.config as config
from argent.hook_manager import HookManager
from argent.skill_manager import SkillManager
from src.bridge.repl_bridge import ReplBridge


def _reset_cfg(tmp_path, monkeypatch):
    cfg_file = tmp_path / "cfg.json"
    monkeypatch.setattr(config, "CONFIG_FILE", cfg_file)
    monkeypatch.setattr(config, "_CONFIG_CACHE", None)
    monkeypatch.setattr(config, "_CONFIG_MTIME", None)


def test_mcp_toggle_and_filtering(tmp_path, monkeypatch):
    _reset_cfg(tmp_path, monkeypatch)
    config.add_mcp_server("srv1", command="npx", args=["-y", "srv1"])
    config.add_mcp_server("srv2", url="http://localhost:9000")

    assert len(config.get_mcp_servers()) == 2
    assert config.toggle_mcp_server("srv1") is False
    assert [s["name"] for s in config.get_mcp_servers()] == ["srv2"]
    assert len(config.get_mcp_servers(include_disabled=True)) == 2

    assert config.toggle_mcp_server("srv1") is True
    assert len(config.get_mcp_servers()) == 2

    config.remove_mcp_server("srv2")
    assert [s["name"] for s in config.get_mcp_servers(include_disabled=True)] == ["srv1"]


def test_skill_disable_and_delete(tmp_path, monkeypatch):
    _reset_cfg(tmp_path, monkeypatch)
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    (skills_dir / "alpha.md").write_text("# Alpha\nHello\n", encoding="utf-8")
    folder = skills_dir / "beta"
    folder.mkdir()
    (folder / "SKILL.md").write_text("---\nname: beta\ndescription: Beta skill\n---\nBody\n", encoding="utf-8")

    sm = SkillManager()
    sm.skills_dir = skills_dir
    assert len(sm.list_skills()) == 2

    config.set_disabled_skills(["alpha"])
    assert [s["name"] for s in sm.list_skills()] == ["beta"]
    assert sm.read_skill("alpha") is None
    assert len(sm.list_skills(include_disabled=True)) == 2

    assert "deleted" in sm.delete_skill("beta").lower()
    assert not folder.exists()
    assert [s["name"] for s in sm.list_skills(include_disabled=True)] == ["alpha"]


def test_plugin_list_toggle_and_delete(tmp_path, monkeypatch):
    _reset_cfg(tmp_path, monkeypatch)
    hooks_dir = tmp_path / "plugins"
    hooks_dir.mkdir()
    p1 = hooks_dir / "my_plugin.py"
    p1.write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr("argent.hook_manager.get_global_hooks_dir", lambda: hooks_dir)

    hm = HookManager()
    listed = hm.list_plugins()
    assert len(listed) == 1 and listed[0]["enabled"] is True

    assert hm.toggle_plugin("my_plugin") is False
    assert hm.list_plugins()[0]["enabled"] is False
    assert "my_plugin" in config.get_disabled_plugins()

    assert hm.delete_plugin("my_plugin") is True
    assert not p1.exists()
    assert hm.list_plugins() == []


def test_bridge_extensions_rpcs(tmp_path, monkeypatch):
    _reset_cfg(tmp_path, monkeypatch)
    config.add_mcp_server("demo", command="echo")
    bridge = ReplBridge.__new__(ReplBridge)

    state = json.loads(bridge.get_extensions_state())
    assert state["mcp"][0]["name"] == "demo"
    assert state["mcp"][0]["enabled"] is True

    after_toggle = json.loads(bridge.toggle_extension("mcp", "demo"))
    assert after_toggle["mcp"][0]["enabled"] is False

    after_del = json.loads(bridge.delete_extension("mcp", "demo"))
    assert after_del["mcp"] == []
