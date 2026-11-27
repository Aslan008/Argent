import json
import subprocess
import sys
from pathlib import Path

import pytest

from argent import config
from src import mcp_server


def test_readonly_guard_blocks_mutations_and_allows_reads(tmp_path):
    guard = mcp_server.build_mcp_tool_guard("readonly", tmp_path)

    assert guard("read_file", {"path": "a.py"}) is None
    assert guard("grep_search", {"query": "foo"}) is None
    assert guard("run_command", {"command": "git status"}) is None

    assert guard("write_file", {"path": "a.py", "content": "x"}) is not None
    assert guard("replace_in_file", {"path": "a.py"}) is not None
    assert guard("delete_file", {"path": "a.py"}) is not None
    assert guard("run_command", {"command": "rm -rf build"}) is not None
    assert guard("memory", {"action": "write"}) is not None
    assert guard("ask_user_questions", {"questions": []}) is not None


def test_edit_guard_enforces_allowed_paths(tmp_path):
    allowed = mcp_server.normalize_allowed_paths(["src/allowed.py", "tests"], tmp_path)
    guard = mcp_server.build_mcp_tool_guard("edit", tmp_path, allowed)

    # Inside allowed_paths
    assert guard("write_file", {"path": "src/allowed.py", "content": "ok"}) is None
    assert guard("replace_in_file", {"path": "tests/test_new.py"}) is None
    assert guard("read_file", {"path": "README.md"}) is None

    # Outside allowed_paths
    assert guard("write_file", {"path": "README.md", "content": "nope"}) is not None
    assert guard("write_file", {"path": "src/other.py", "content": "nope"}) is not None
    assert guard("move_file", {"source": "src/other.py", "destination": "tests/x.py"}) is not None
    assert guard(
        "replace_in_file",
        {"changes": [{"path": "src/allowed.py"}, {"path": "outside.py"}]},
    ) is not None


def test_approval_backend_headless_behavior(tmp_path):
    ro = mcp_server.make_mcp_approval_backend("readonly", tmp_path)
    assert ro.unattended is True
    assert ro("write a.py", destructive=False)["decision"] == "deny"

    ed = mcp_server.make_mcp_approval_backend("edit", tmp_path)
    assert ed.unattended is True
    assert ed("write a.py", destructive=False) == "once"
    assert ed("git reset --hard", destructive=True)["decision"] == "deny"


def test_resolve_mcp_server_effort_respects_cap(monkeypatch):
    monkeypatch.setattr(config, "get_mcp_server_max_effort", lambda: "low")
    monkeypatch.setattr(config, "get_mcp_server_default_effort", lambda: "medium")

    assert config.resolve_mcp_server_effort("high") == "low"
    assert config.resolve_mcp_server_effort("off") == "off"
    assert config.resolve_mcp_server_effort(None) == "low"


def test_handle_argent_ask_guards_depth_and_allow_edit(monkeypatch):
    monkeypatch.setattr(config, "get_mcp_server_max_depth", lambda: 2)
    res_depth = mcp_server.handle_argent_ask({"prompt": "hi", "depth": 2})
    assert res_depth["ok"] is False
    assert "Recursion limit" in res_depth["error"]

    monkeypatch.setattr(config, "get_mcp_server_allow_edit", lambda: False)
    res_edit = mcp_server.handle_argent_ask({"prompt": "hi", "mode": "edit"})
    assert res_edit["ok"] is False
    assert "disabled" in res_edit["error"]


def test_jsonrpc_dispatch_lifecycle():
    init_resp = mcp_server.dispatch_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp["result"]["serverInfo"]["name"] == "argent"

    notif = mcp_server.dispatch_jsonrpc({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif is None

    tools_resp = mcp_server.dispatch_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [t["name"] for t in tools_resp["result"]["tools"]]
    assert set(names) == {"argent_ask", "argent_sessions", "argent_run_room"}


def test_cli_mcp_stdio_roundtrip():
    repo_root = Path(__file__).resolve().parents[1]
    reqs = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "argent.main", "--mcp"],
        input=reqs,
        text=True,
        capture_output=True,
        cwd=str(repo_root),
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 2
    r1 = json.loads(lines[0])
    r2 = json.loads(lines[1])
    assert r1["id"] == 1 and r1["result"]["serverInfo"]["name"] == "argent"
    assert r2["id"] == 2 and any(t["name"] == "argent_ask" for t in r2["result"]["tools"])


def test_format_tool_result_includes_tools_summary():
    formatted = mcp_server._format_tool_result({
        "ok": True,
        "answer": "Done",
        "session_id": "mcp_test_1",
        "model": "test-model",
        "mode": "readonly",
        "effort": "low",
        "context_pct": 1.5,
        "tools_used": ["grep_search", "read_file", "read_file"],
        "elapsed_sec": 1.2,
        "timed_out": False,
    })
    text = formatted["content"][0]["text"]
    assert "model=test-model" in text
    assert "tools=grep_search,read_file×2" in text
    assert text.endswith("Done")


def test_handle_argent_ask_collects_content_stream_and_model_name(monkeypatch, tmp_path):
    class FakeAgent:
        model_name = "demo-model"
        provider_name = "demo-provider"
        messages = []
        _mcp_tool_guard = None

        def request_stop(self):
            pass

        def get_context_usage(self):
            return {"percent": 2.5}

        def process_user_input(self, prompt, allowed_tools=None):
            yield {"type": "tool_start", "name": "read_file"}
            yield {"type": "content_stream", "content": "Hello "}
            yield {"type": "content_stream", "content": "world!"}
            self.messages.append({"role": "assistant", "content": "Hello world!"})

    import argent.agent as agent_mod
    import argent.session_persist as persist_mod

    monkeypatch.setattr(agent_mod, "ArgentAgent", FakeAgent)
    monkeypatch.setattr(persist_mod, "save_agent_session", lambda *a, **kw: "mcp_demo_1")

    res = mcp_server.handle_argent_ask({"prompt": "hi", "cwd": str(tmp_path), "caller": "antigravity"})
    assert res["ok"] is True
    assert res["answer"] == "Hello world!"
    assert res["model"] == "demo-model"
    assert res["provider"] == "demo-provider"
    assert res["tools_used"] == ["read_file"]


def test_background_argent_ask_and_poll(monkeypatch, tmp_path):
    import threading
    import time

    gate = threading.Event()

    class SlowAgent:
        model_name = "slow-model"
        provider_name = "slow-provider"
        messages = []
        _mcp_tool_guard = None

        def request_stop(self):
            pass

        def get_context_usage(self):
            return {"percent": 1.0}

        def process_user_input(self, prompt, allowed_tools=None):
            gate.wait(timeout=2.0)
            yield {"type": "content_stream", "content": "Async result ready"}

    import argent.agent as agent_mod
    import argent.session_persist as persist_mod

    monkeypatch.setattr(agent_mod, "ArgentAgent", SlowAgent)
    monkeypatch.setattr(persist_mod, "save_agent_session", lambda *a, **kw: None)

    started = mcp_server.handle_argent_ask({
        "prompt": "analyze",
        "cwd": str(tmp_path),
        "background": True,
        "caller": "antigravity",
    })
    assert started["ok"] is True
    assert started["status"] == "running"
    sid = started["session_id"]

    running_poll = mcp_server.handle_argent_ask({"session_id": sid})
    assert running_poll["status"] == "running"

    gate.set()
    for _ in range(40):
        done_poll = mcp_server.handle_argent_ask({"session_id": sid})
        if done_poll.get("status") == "done":
            break
        time.sleep(0.02)

    assert done_poll["status"] == "done"
    assert done_poll["answer"] == "Async result ready"
    assert done_poll["model"] == "slow-model"


def test_run_cli_ask_parses_args_and_prints_json(monkeypatch, tmp_path):
    captured = {}

    def fake_handle(args):
        captured.update(args)
        return {
            "ok": True,
            "answer": "CLI ok",
            "session_id": "mcp_cli_1",
            "model": "m1",
            "mode": args["mode"],
            "effort": args.get("effort", "inherit"),
            "context_pct": 0,
            "tools_used": [],
            "elapsed_sec": 0.1,
            "timed_out": False,
        }

    monkeypatch.setattr(mcp_server, "handle_argent_ask", fake_handle)
    import io

    buf = io.BytesIO()
    fake_stdout = type("FakeOut", (), {"buffer": buf})()
    monkeypatch.setattr(sys, "__stdout__", fake_stdout)

    rc = mcp_server.run_cli_ask([
        "--mode", "edit",
        "--allowed-path", "src/a.py",
        "--effort", "low",
        "--cwd", str(tmp_path),
        "--json",
        "check this",
    ])
    assert rc == 0
    assert captured["prompt"] == "check this"
    assert captured["mode"] == "edit"
    assert captured["allowed_paths"] == ["src/a.py"]
    assert captured["effort"] == "low"
    out = json.loads(buf.getvalue().decode("utf-8"))
    assert out["answer"] == "CLI ok"


def test_cli_ask_missing_prompt_exits_nonzero():
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-m", "argent.main", "--ask"],
        input="",
        text=True,
        capture_output=True,
        cwd=str(repo_root),
        timeout=20,
    )
    assert proc.returncode == 1
    assert "Missing required argument" in proc.stdout


def test_consult_external_agent_list_and_readonly_commands(monkeypatch, tmp_path):
    from argent.tools import external_agents
    from src.agent import plan_mode

    monkeypatch.setattr(
        external_agents.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in ("claude", "codex") else None,
    )
    listing = external_agents.consult_external_agent("list")
    assert "/usr/bin/claude" in listing
    assert "/usr/bin/codex" in listing
    assert "not found in PATH" in listing

    captured = {}

    def fake_run(cmd, cwd, env, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = env
        return type("Proc", (), {"returncode": 0, "stdout": "external advice", "stderr": ""})()

    monkeypatch.setattr(external_agents.subprocess, "run", fake_run)
    monkeypatch.delenv("ARGENT_CALL_DEPTH", raising=False)
    monkeypatch.setattr(config, "get_mcp_server_max_depth", lambda: 2)

    reply = external_agents.consult_external_agent("claude", "review auth", mode="readonly", cwd=str(tmp_path))
    assert reply == "external advice"
    assert "--permission-mode" in captured["cmd"] and "plan" in captured["cmd"]
    assert captured["env"]["ARGENT_CALL_DEPTH"] == "1"

    # Depth guard blocks nested call when ARGENT_CALL_DEPTH >= max_depth
    monkeypatch.setenv("ARGENT_CALL_DEPTH", "2")
    blocked = external_agents.consult_external_agent("claude", "review auth", cwd=str(tmp_path))
    assert "recursion limit reached" in blocked.lower()

    # Plan mode blocks mode='edit' for consult_external_agent
    p = plan_mode.PlanMode()
    p.enter()
    assert plan_mode.violation("consult_external_agent", {"mode": "edit"}, plan=p) is not None
    assert plan_mode.violation("consult_external_agent", {"mode": "readonly"}, plan=p) is None


def test_mcp_guard_blocks_external_agent_edit_in_readonly(tmp_path, monkeypatch):
    guard = mcp_server.build_mcp_tool_guard("readonly", tmp_path)
    assert guard("consult_external_agent", {"agent": "claude", "mode": "edit"}) is not None
    assert guard("consult_external_agent", {"agent": "claude", "mode": "readonly"}) is None

    monkeypatch.setenv("ARGENT_CALL_DEPTH", "2")
    monkeypatch.setattr(config, "get_mcp_server_max_depth", lambda: 2)
    res = mcp_server.handle_argent_ask({"prompt": "hi"})
    assert res["ok"] is False
    assert "Recursion limit" in res["error"]


def test_thinking_studio_bridge_roundtrips_mcp_settings(monkeypatch):
    from src.bridge.repl_bridge import ReplBridge

    store = {}
    monkeypatch.setattr(config, "get_thinking_mode", lambda: store.get("tm", "auto"))
    monkeypatch.setattr(config, "set_thinking_mode", lambda v: store.__setitem__("tm", v))
    monkeypatch.setattr(config, "get_reasoning_effort", lambda: store.get("re", None))
    monkeypatch.setattr(config, "set_reasoning_effort", lambda v: store.__setitem__("re", v))
    monkeypatch.setattr(config, "get_thinking_budget", lambda: store.get("tb", None))
    monkeypatch.setattr(config, "set_thinking_budget", lambda v: store.__setitem__("tb", v))
    monkeypatch.setattr(config, "get_thinking_rethink", lambda: store.get("tr", False))
    monkeypatch.setattr(config, "set_thinking_rethink", lambda v: store.__setitem__("tr", v))
    monkeypatch.setattr(config, "get_thinking_display_mode", lambda: store.get("td", "summary"))
    monkeypatch.setattr(config, "set_thinking_display_mode", lambda v: store.__setitem__("td", v))
    monkeypatch.setattr(config, "get_strip_reasoning", lambda: store.get("sr", True))
    monkeypatch.setattr(config, "set_strip_reasoning", lambda v: store.__setitem__("sr", v))
    monkeypatch.setattr(config, "get_mcp_server_allow_edit", lambda: store.get("mae", True))
    monkeypatch.setattr(config, "set_mcp_server_allow_edit", lambda v: store.__setitem__("mae", v))
    monkeypatch.setattr(config, "get_mcp_server_max_effort", lambda: store.get("mme", "high"))
    monkeypatch.setattr(config, "set_mcp_server_max_effort", lambda v: store.__setitem__("mme", v))
    monkeypatch.setattr(config, "get_mcp_server_default_effort", lambda: store.get("mde", ""))
    monkeypatch.setattr(config, "set_mcp_server_default_effort", lambda v: store.__setitem__("mde", v))
    monkeypatch.setattr(config, "get_mcp_server_max_turns", lambda: store.get("mmt", 20))
    monkeypatch.setattr(config, "set_mcp_server_max_turns", lambda v: store.__setitem__("mmt", v))

    bridge = ReplBridge.__new__(ReplBridge)
    applied = json.loads(
        bridge.apply_thinking_studio(
            json.dumps({
                "mcp_server_allow_edit": False,
                "mcp_server_max_effort": "medium",
                "mcp_server_default_effort": "low",
                "mcp_server_max_turns": 30,
            })
        )
    )
    assert applied["mcp_server_allow_edit"] is False
    assert applied["mcp_server_max_effort"] == "medium"
    assert applied["mcp_server_default_effort"] == "low"
    assert applied["mcp_server_max_turns"] == 30



def test_consult_external_agent_list_and_depth_guard(monkeypatch):
    from argent.tools.external_agents import consult_external_agent

    monkeypatch.setenv("ARGENT_CALL_DEPTH", "2")
    monkeypatch.setattr(config, "get_mcp_server_max_depth", lambda: 2)
    err = consult_external_agent("claude", "review this")
    assert "recursion limit" in err.lower()

    listing = consult_external_agent("list")
    assert "External CLI agents:" in listing
    assert "claude" in listing and "codex" in listing and "gemini" in listing


def test_consult_external_agent_readonly_and_env_depth(monkeypatch, tmp_path):
    from argent.tools import external_agents

    monkeypatch.delenv("ARGENT_CALL_DEPTH", raising=False)
    monkeypatch.setattr(external_agents.shutil, "which", lambda b: f"/usr/bin/{b}")
    captured = {}

    def fake_run(cmd, cwd=None, env=None, **kwargs):
        captured["cmd"] = cmd
        captured["depth"] = env.get("ARGENT_CALL_DEPTH")
        return type("Proc", (), {"returncode": 0, "stdout": "looks good", "stderr": ""})()

    monkeypatch.setattr(external_agents.subprocess, "run", fake_run)
    res = external_agents.consult_external_agent("codex", "check bug", mode="readonly", cwd=str(tmp_path))
    assert res == "looks good"
    assert "--sandbox" in captured["cmd"] and "read-only" in captured["cmd"]
    assert captured["depth"] == "1"


def test_handle_argent_ask_honors_env_depth(monkeypatch):
    monkeypatch.setenv("ARGENT_CALL_DEPTH", "2")
    monkeypatch.setattr(config, "get_mcp_server_max_depth", lambda: 2)
    res = mcp_server.handle_argent_ask({"prompt": "hi"})
    assert res["ok"] is False
    assert "Recursion limit" in res["error"]



def test_consult_external_agent_list_and_recursion_guard(monkeypatch, tmp_path):
    from argent.tools import external_agents

    monkeypatch.setattr(external_agents.shutil, "which", lambda b: f"/usr/bin/{b}" if b == "claude" else None)
    listed = external_agents.consult_external_agent("list")
    assert "claude (Claude Code CLI): /usr/bin/claude" in listed
    assert "codex (OpenAI Codex CLI): not found" in listed

    monkeypatch.setenv("ARGENT_CALL_DEPTH", "2")
    monkeypatch.setattr(config, "get_mcp_server_max_depth", lambda: 2)
    blocked = external_agents.consult_external_agent("claude", prompt="hi", cwd=str(tmp_path))
    assert "recursion limit" in blocked.lower()

    # Also test handle_argent_ask honors ARGENT_CALL_DEPTH from env
    res = mcp_server.handle_argent_ask({"prompt": "hi", "cwd": str(tmp_path)})
    assert res["ok"] is False
    assert "Recursion limit" in res["error"]


def test_consult_external_agent_invokes_cli_with_incremented_depth(monkeypatch, tmp_path):
    from argent.tools import external_agents

    monkeypatch.delenv("ARGENT_CALL_DEPTH", raising=False)
    monkeypatch.setattr(external_agents.shutil, "which", lambda b: "/usr/bin/codex" if b == "codex" else None)
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env_depth"] = kwargs["env"].get("ARGENT_CALL_DEPTH")
        return type("Proc", (), {"returncode": 0, "stdout": "codex answer", "stderr": ""})()

    monkeypatch.setattr(external_agents.subprocess, "run", fake_run)
    out = external_agents.consult_external_agent("codex", prompt="review", mode="readonly", cwd=str(tmp_path))
    assert out == "codex answer"
    assert "--sandbox" in captured["cmd"] and "read-only" in captured["cmd"]
    assert captured["env_depth"] == "1"


def test_thinking_studio_bridge_roundtrip_includes_mcp_settings(monkeypatch):
    from src.bridge.repl_bridge import ReplBridge

    bridge = ReplBridge.__new__(ReplBridge)
    saved = {}
    monkeypatch.setattr(config, "set_thinking_mode", lambda v: saved.setdefault("tm", v))
    monkeypatch.setattr(config, "set_reasoning_effort", lambda v: saved.setdefault("re", v))
    monkeypatch.setattr(config, "set_thinking_budget", lambda v: saved.setdefault("tb", v))
    monkeypatch.setattr(config, "set_thinking_rethink", lambda v: saved.setdefault("tr", v))
    monkeypatch.setattr(config, "set_thinking_display_mode", lambda v: saved.setdefault("td", v))
    monkeypatch.setattr(config, "set_strip_reasoning", lambda v: saved.setdefault("sr", v))
    monkeypatch.setattr(config, "set_mcp_server_allow_edit", lambda v: saved.setdefault("mae", v))
    monkeypatch.setattr(config, "set_mcp_server_max_effort", lambda v: saved.setdefault("mme", v))
    monkeypatch.setattr(config, "set_mcp_server_default_effort", lambda v: saved.setdefault("mde", v))
    monkeypatch.setattr(config, "set_mcp_server_max_turns", lambda v: saved.setdefault("mmt", v))

    bridge.apply_thinking_studio(json.dumps({
        "thinking_mode": "on",
        "reasoning_effort": "medium",
        "mcp_server_allow_edit": False,
        "mcp_server_max_effort": "medium",
        "mcp_server_default_effort": "inherit",
        "mcp_server_max_turns": 30,
    }))
    assert saved["mae"] is False
    assert saved["mme"] == "medium"
    assert saved["mde"] == ""
    assert saved["mmt"] == 30




