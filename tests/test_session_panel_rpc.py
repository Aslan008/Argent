"""Tests for session listing/switching RPCs in ReplBridge."""

import json

import argent.session as session_mod
from src.bridge.repl_bridge import ReplBridge


def test_get_sessions_state_splits_here_and_other(tmp_path, monkeypatch):
    here_dir = tmp_path / "proj_a"
    other_dir = tmp_path / "proj_b"
    here_dir.mkdir()
    other_dir.mkdir()
    monkeypatch.chdir(here_dir)

    fake_sessions = [
        {"id": "s1", "label": "Fix auth", "preview": "fix login", "cwd": str(here_dir), "saved_at": "2026-11-26T01:00:00", "messages": 6, "model": "m1"},
        {"id": "s2", "label": "", "preview": "other task", "cwd": str(other_dir), "saved_at": "2026-11-26T00:30:00", "messages": 4, "model": "m2"},
    ]
    monkeypatch.setattr(session_mod, "list_sessions", lambda query=None: list(fake_sessions))

    class _DummyAgent:
        session_id = "s1"

    class _DummySession:
        agent = _DummyAgent()

    bridge = ReplBridge.__new__(ReplBridge)
    bridge.session = _DummySession()

    res = json.loads(bridge.get_sessions_state())
    assert res["current_id"] == "s1"
    assert len(res["here"]) == 1
    assert res["here"][0]["id"] == "s1"
    assert res["here"][0]["is_current"] is True
    assert len(res["other"]) == 1
    assert res["other"][0]["id"] == "s2"


def test_switch_session_refuses_while_running_and_switches_when_idle(tmp_path, monkeypatch):
    target_dir = tmp_path / "other_proj"
    target_dir.mkdir()
    fake_sessions = [{"id": "s2", "cwd": str(target_dir), "saved_at": "2026-11-26T00:30:00"}]
    monkeypatch.setattr(session_mod, "list_sessions", lambda query=None: list(fake_sessions))

    restored = []
    monkeypatch.setattr("src.cli.commands.session_commands.restore_session", lambda ag, meta: restored.append(meta["id"]) or True)

    class _DummySession:
        agent = object()

    bridge = ReplBridge.__new__(ReplBridge)
    bridge.session = _DummySession()
    bridge.is_running = True

    busy_res = json.loads(bridge.switch_session("s2", change_dir=True))
    assert busy_res["ok"] is False

    bridge.is_running = False
    ok_res = json.loads(bridge.switch_session("s2", change_dir=True))
    assert ok_res["ok"] is True
    assert restored == ["s2"]
