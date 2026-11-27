"""Consult external CLI coding agents (Claude Code, Codex CLI, Gemini CLI) from Argent."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

SUPPORTED_EXTERNAL_AGENTS = {
    "claude": {
        "binary": "claude",
        "label": "Claude Code CLI",
    },
    "codex": {
        "binary": "codex",
        "label": "OpenAI Codex CLI",
    },
    "gemini": {
        "binary": "gemini",
        "label": "Gemini CLI",
    },
}


def discover_external_agents() -> dict[str, Optional[str]]:
    """Return mapping `{agent_name: resolved_executable_or_None}`."""
    return {
        name: shutil.which(meta["binary"])
        for name, meta in SUPPORTED_EXTERNAL_AGENTS.items()
    }


def _build_command(agent_key: str, exe: str, prompt: str, mode: str) -> list[str]:
    if agent_key == "claude":
        cmd = [exe, "-p", prompt, "--output-format", "text"]
        if mode == "readonly":
            cmd.extend(["--permission-mode", "plan"])
        return cmd
    if agent_key == "codex":
        if mode == "readonly":
            return [exe, "exec", "--sandbox", "read-only", prompt]
        return [exe, "exec", prompt]
    # gemini
    effective_prompt = (
        f"[Read-only consultation: analyze and answer without modifying files]\n\n{prompt}"
        if mode == "readonly"
        else prompt
    )
    return [exe, "-p", effective_prompt]


def consult_external_agent(
    agent: str,
    prompt: str = "",
    mode: str = "readonly",
    cwd: str = "",
    timeout_sec: int = 120,
) -> str:
    """Consult an external CLI agent (`claude`, `codex`, `gemini`, or `list` to inspect availability).

    Args:
        agent: Target agent name ('claude', 'codex', 'gemini', or 'list').
        prompt: Question or task for the external agent.
        mode: 'readonly' (default, safe consultation) or 'edit'.
        cwd: Working directory (defaults to current directory).
        timeout_sec: Subprocess timeout in seconds (10..600).
    """
    from argent import config

    key = str(agent or "").strip().lower()
    if key == "list":
        found = discover_external_agents()
        lines = ["External CLI agents:"]
        for name, path in found.items():
            label = SUPPORTED_EXTERNAL_AGENTS[name]["label"]
            status = path if path else "not found in PATH"
            lines.append(f"- {name} ({label}): {status}")
        return "\n".join(lines)

    if key not in SUPPORTED_EXTERNAL_AGENTS:
        allowed = ", ".join(["list", *SUPPORTED_EXTERNAL_AGENTS.keys()])
        return f"Error: unknown external agent '{agent}'. Choose from: {allowed}."

    norm_mode = str(mode or "readonly").strip().lower()
    if norm_mode not in ("readonly", "edit"):
        return f"Error: invalid mode '{mode}'. Expected 'readonly' or 'edit'."

    text = str(prompt or "").strip()
    if not text:
        return "Error: 'prompt' is required when consulting an external agent."

    try:
        current_depth = int(os.environ.get("ARGENT_CALL_DEPTH", "0") or 0)
    except ValueError:
        current_depth = 0
    max_depth = config.get_mcp_server_max_depth()
    if current_depth >= max_depth:
        return (
            f"Error: recursion limit reached (ARGENT_CALL_DEPTH={current_depth} >= "
            f"max_depth={max_depth})."
        )

    exe = shutil.which(SUPPORTED_EXTERNAL_AGENTS[key]["binary"])
    if not exe:
        return (
            f"Error: '{key}' CLI is not installed or not found in PATH. "
            "Use agent='list' to check available external agents."
        )

    target_cwd = Path(cwd).resolve() if cwd else Path.cwd().resolve()
    if not target_cwd.exists() or not target_cwd.is_dir():
        return f"Error: working directory does not exist: {target_cwd}"

    try:
        timeout = max(10, min(600, int(timeout_sec)))
    except (TypeError, ValueError):
        timeout = 120

    cmd = _build_command(key, exe, text, norm_mode)
    env = os.environ.copy()
    env["ARGENT_CALL_DEPTH"] = str(current_depth + 1)

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(target_cwd),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"Error: '{key}' timed out after {timeout}s."
    except Exception as exc:
        return f"Error running '{key}': {type(exc).__name__}: {exc}"

    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode != 0:
        detail = err or out or f"exit code {proc.returncode}"
        return f"Error from '{key}' (exit {proc.returncode}): {detail}"
    return out or err or f"({key} returned empty output)"
