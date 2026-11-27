"""Stdio MCP server exposing Argent to external agent environments
(Antigravity, Claude Code, Codex, Gemini CLI, etc.).

Transport: JSON-RPC 2.0 over stdio (newline-delimited JSON, with optional
Content-Length header support). All internal logs/prints are redirected away
from stdout so the JSON-RPC stream stays clean.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "argent"

_VALID_MODES = ("readonly", "edit")
_INTERACTIVE_TOOLS = frozenset({
    "ask_user_questions",
    "request_user_approval",
    "exit_plan_mode",
})
_FILE_WRITE_TOOLS = frozenset({
    "write_file",
    "replace_in_file",
    "delete_file",
    "create_directory",
    "move_file",
    "copy_file",
})
_READONLY_BLOCKED_ACTIONS = {
    "memory": frozenset({"write", "forget"}),
    "subagents": frozenset({"apply", "discard"}),
    "rooms": frozenset({"run", "resume", "build", "edit", "patch", "create"}),
}


def _resolve_under(base_dir: Path, raw_path: str) -> Path:
    """Resolve `raw_path` relative to `base_dir` without requiring it to exist."""
    p = Path(raw_path)
    if not p.is_absolute():
        p = base_dir / p
    return Path(os.path.abspath(os.path.normpath(str(p))))


def _is_within(candidate: Path, allowed: Path) -> bool:
    """Case-insensitive on Windows, exact on POSIX."""
    try:
        cand_s = os.path.normcase(str(candidate))
        allow_s = os.path.normcase(str(allowed))
        return cand_s == allow_s or cand_s.startswith(allow_s.rstrip(os.sep) + os.sep)
    except Exception:
        return False


def _extract_write_paths(func_name: str, args: dict) -> list[str]:
    """Collect all target filesystem paths mutated by a file-write tool call."""
    paths: list[str] = []
    for key in ("path", "destination", "target", "target_file"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            paths.append(val.strip())
    if func_name == "move_file":
        src = args.get("source")
        if isinstance(src, str) and src.strip():
            paths.append(src.strip())
    raw_changes = args.get("changes") or args.get("changes_json")
    if isinstance(raw_changes, str):
        try:
            raw_changes = json.loads(raw_changes)
        except Exception:
            raw_changes = None
    if isinstance(raw_changes, list):
        for item in raw_changes:
            if isinstance(item, dict):
                p = item.get("path")
                if isinstance(p, str) and p.strip():
                    paths.append(p.strip())
    return paths


def normalize_allowed_paths(allowed_paths: Optional[Iterable[str]], base_dir: Path) -> list[Path]:
    out: list[Path] = []
    for raw in allowed_paths or ():
        if isinstance(raw, str) and raw.strip():
            out.append(_resolve_under(base_dir, raw.strip()))
    return out


def build_mcp_tool_guard(
    mode: str,
    cwd: Path,
    allowed_paths: Optional[list[Path]] = None,
) -> Callable[[str, dict], Optional[str]]:
    """Return a pre-tool guard `(func_name, args) -> error_str | None`."""
    from src.agent import plan_mode

    norm_mode = (mode or "readonly").strip().lower()
    resolved_allowed = list(allowed_paths or [])

    def _guard(func_name: str, args: dict) -> Optional[str]:
        args = args or {}
        if func_name in _INTERACTIVE_TOOLS:
            return (
                f"MCP headless mode: interactive tool '{func_name}' is disabled. "
                "Return your question or proposal in the final text response."
            )

        if norm_mode == "readonly":
            if plan_mode._mutates(func_name):
                return (
                    f"MCP readonly mode: '{func_name}' modifies state and is blocked. "
                    "Re-run with mode='edit' if changes are required."
                )
            blocked = _READONLY_BLOCKED_ACTIONS.get(func_name)
            if blocked and str(args.get("action", "")).strip().lower() in blocked:
                return f"MCP readonly mode: '{func_name}' action '{args.get('action')}' is blocked."
            if func_name == "consult_external_agent" and str(args.get("mode", "readonly")).strip().lower() == "edit":
                return "MCP readonly mode: consult_external_agent cannot use mode='edit'. Use mode='readonly'."
            if func_name == "run_command":
                cmd = str(args.get("command") or args.get("cmd") or "")
                ok, why = plan_mode.readonly_command(cmd)
                if not ok:
                    return (
                        f"MCP readonly mode: command is not read-only ({why}). "
                        "Only inspection commands are allowed."
                    )
            return None

        # Edit mode: enforce allowed_paths on file mutations when provided.
        if resolved_allowed and func_name in _FILE_WRITE_TOOLS:
            targets = _extract_write_paths(func_name, args)
            for raw_target in targets:
                resolved_target = _resolve_under(cwd, raw_target)
                if not any(_is_within(resolved_target, allow) for allow in resolved_allowed):
                    allowed_str = ", ".join(str(p) for p in resolved_allowed)
                    return (
                        f"MCP edit restriction: '{raw_target}' is outside allowed_paths "
                        f"({allowed_str}). Read-only access only outside allowed_paths."
                    )
        return None

    return _guard


def build_mcp_allowed_tools(mode: str) -> list[str]:
    """Filter advertised tools for readonly vs edit MCP mode."""
    from argent.config import get_disabled_tools
    from argent.tools.schemas import get_available_tools
    from src.agent import plan_mode

    disabled = set(get_disabled_tools() or [])
    tools = get_available_tools()
    names = list(tools.keys()) if isinstance(tools, dict) else list(tools or [])
    out: list[str] = []
    for name in names:
        if name in disabled or name in _INTERACTIVE_TOOLS:
            continue
        if mode == "readonly" and plan_mode._mutates(name):
            continue
        out.append(name)
    return out


def make_mcp_approval_backend(mode: str, cwd: Path):
    """Non-interactive per-thread approval backend for headless MCP turns."""
    norm_mode = (mode or "readonly").strip().lower()

    def _backend(action: str, destructive: bool = False, grant_key: str | None = None):
        if norm_mode != "edit":
            return {
                "decision": "deny",
                "reason": "MCP readonly mode: mutating actions require mode='edit'.",
            }
        if destructive:
            return {
                "decision": "deny",
                "reason": (
                    f"MCP headless mode refused destructive action ({action}). "
                    "Ask the user for confirmation in the caller UI."
                ),
            }
        return "once"

    _backend.unattended = True
    return _backend


@contextmanager
def _working_directory(path: Path):
    prev = os.getcwd()
    os.chdir(str(path))
    try:
        yield
    finally:
        os.chdir(prev)


def _new_mcp_session_id(caller: str, model: str) -> str:
    safe_caller = "".join(c if c.isalnum() or c in "-_" else "_" for c in (caller or "ext").lower())[:16] or "ext"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return f"mcp_{safe_caller}_{stamp}_{uuid.uuid4().hex[:6]}"


def _load_or_fork_session(agent, session_id: Optional[str], caller: str) -> tuple[str, bool]:
    """Attach an existing MCP session, or fork a TUI session into a new MCP session.

    Returns (effective_session_id, is_resumed).
    """
    from argent.session import load_session

    if not session_id:
        sid = _new_mcp_session_id(caller, getattr(agent, "model", "unknown"))
        agent.session_id = sid
        return sid, False

    loaded = load_session(session_id)
    if loaded is None:
        sid = _new_mcp_session_id(caller, getattr(agent, "model", "unknown"))
        agent.session_id = sid
        return sid, False

    messages = loaded.get("messages") or []
    agent.messages = [m for m in messages if isinstance(m, dict) and m.get("role") != "system"]

    if session_id.startswith("mcp_"):
        agent.session_id = session_id
        return session_id, True

    # Never overwrite an interactive TUI session from an external MCP call: fork it.
    forked_id = _new_mcp_session_id(caller, getattr(agent, "model", "unknown"))
    agent.session_id = forked_id
    return forked_id, True


_BG_LOCK = threading.Lock()
_BG_TASKS: dict[str, dict[str, Any]] = {}


def _poll_background_task(session_id: str) -> dict[str, Any]:
    """Return status or finished result for a background argent_ask session."""
    with _BG_LOCK:
        entry = _BG_TASKS.get(session_id)
        if entry is not None:
            if entry["status"] == "running":
                return {
                    "ok": True,
                    "status": "running",
                    "session_id": session_id,
                    "mode": entry.get("mode", "readonly"),
                    "effort": entry.get("effort", "inherit"),
                    "tools_used": list(entry.get("tools_used") or []),
                    "elapsed_sec": round(time.monotonic() - entry["started"], 2),
                    "answer": "Background task is still running. Poll again later with the same session_id.",
                }
            return dict(entry["result"])

    from argent.session import load_session

    loaded = load_session(session_id)
    if loaded:
        for msg in reversed(loaded.get("messages") or []):
            if isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("content"):
                return {
                    "ok": True,
                    "status": "done",
                    "session_id": session_id,
                    "model": loaded.get("model") or "",
                    "provider": loaded.get("provider") or "",
                    "mode": "readonly",
                    "effort": "inherit",
                    "context_pct": 0,
                    "tools_used": [],
                    "timed_out": False,
                    "elapsed_sec": 0.0,
                    "answer": str(msg["content"]).strip(),
                }
    return {
        "ok": False,
        "error": f"No active background task or saved response for session_id='{session_id}', and 'prompt' is empty.",
    }


def _execute_argent_ask(
    *,
    prompt: str,
    caller: str,
    depth: int,
    mode: str,
    cwd: Path,
    allowed_paths: list[Path],
    effective_effort: str | None,
    timeout_sec: int,
    session_id_arg: Optional[str],
    fixed_session_id: Optional[str] = None,
    bg_tools_ref: Optional[list[str]] = None,
) -> dict[str, Any]:
    from argent import approval, config
    from argent.agent import ArgentAgent
    from argent.session_persist import save_agent_session

    started = time.monotonic()
    timed_out = False
    chunks_text: list[str] = []
    errors: list[str] = []
    tool_events: list[str] = []

    with _working_directory(cwd):
        agent = ArgentAgent()
        cfg_provider = config.get_mcp_server_provider()
        cfg_model = config.get_mcp_server_model()
        if cfg_provider:
            try:
                agent.set_provider(cfg_provider)
            except Exception:
                pass
        if cfg_model:
            try:
                agent.set_model(cfg_model)
            except Exception:
                pass

        eff_session_id, _ = _load_or_fork_session(agent, session_id_arg, caller)
        if fixed_session_id:
            eff_session_id = fixed_session_id
            agent.session_id = fixed_session_id
        agent._mcp_tool_guard = build_mcp_tool_guard(mode, cwd, allowed_paths)
        allowed_tools = build_mcp_allowed_tools(mode)

        scope_notes: list[str] = [f"[MCP Caller: {caller}, mode={mode}, depth={depth}]"]
        if mode == "edit" and allowed_paths:
            scope_notes.append(
                "Edit restriction: you may ONLY modify files inside: "
                + ", ".join(str(p) for p in allowed_paths)
            )
        effective_prompt = "\n".join(scope_notes) + "\n\n" + prompt

        approval_backend = make_mcp_approval_backend(mode, cwd)
        approval.set_approval_backend(approval_backend)

        max_turns = config.get_mcp_server_max_turns()
        msg_start_idx = len(getattr(agent, "messages", None) or [])
        prev_depth = os.environ.get("ARGENT_CALL_DEPTH")
        os.environ["ARGENT_CALL_DEPTH"] = str(depth + 1)
        timer = threading.Timer(timeout_sec, agent.request_stop)
        timer.daemon = True
        timer.start()
        try:
            with config.thinking_scope(effective_effort):
                for chunk in agent.process_user_input(effective_prompt, allowed_tools=allowed_tools):
                    ctype = chunk.get("type")
                    if ctype in ("content_stream", "content"):
                        chunks_text.append(str(chunk.get("content") or ""))
                    elif ctype == "content_replace":
                        chunks_text = [str(chunk.get("content") or "")]
                    elif ctype == "error":
                        errors.append(str(chunk.get("content") or ""))
                    elif ctype == "tool_start":
                        if chunks_text and not chunks_text[-1].endswith("\n"):
                            chunks_text.append("\n\n")
                        tname = chunk.get("tool") or chunk.get("name") or ""
                        if tname:
                            tool_events.append(str(tname))
                            if bg_tools_ref is not None:
                                with _BG_LOCK:
                                    bg_tools_ref.append(str(tname))
                        if len(tool_events) >= max_turns:
                            errors.append(f"Reached mcp_server_max_turns limit ({max_turns}).")
                            agent.request_stop()
                    if (time.monotonic() - started) >= timeout_sec:
                        timed_out = True
                        agent.request_stop()
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            timer.cancel()
            if prev_depth is None:
                os.environ.pop("ARGENT_CALL_DEPTH", None)
            else:
                os.environ["ARGENT_CALL_DEPTH"] = prev_depth
            approval.reset_approval_backend()
            label = f"[MCP: {caller}] {prompt[:48]}"
            save_agent_session(agent, label=label)

        usage = agent.get_context_usage() if hasattr(agent, "get_context_usage") else {}
        elapsed = round(time.monotonic() - started, 2)

    answer = "".join(chunks_text).strip()
    if not answer:
        for msg in reversed((getattr(agent, "messages", None) or [])[msg_start_idx:]):
            if isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("content"):
                answer = str(msg["content"]).strip()
                break
    if not answer and errors:
        answer = "\n".join(errors)

    model_name = getattr(agent, "model_name", "") or getattr(agent, "model", "")
    provider_name = getattr(agent, "provider_name", "") or getattr(agent, "provider", "")

    return {
        "ok": not bool(errors) or bool(answer),
        "status": "done",
        "answer": answer,
        "session_id": eff_session_id,
        "model": model_name,
        "provider": provider_name,
        "mode": mode,
        "effort": effective_effort or "inherit",
        "context_pct": usage.get("percent", 0),
        "tools_used": tool_events,
        "timed_out": timed_out,
        "elapsed_sec": elapsed,
        "errors": errors,
    }


def handle_argent_ask(arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute one Argent turn (or start/poll a background turn) for an external MCP caller."""
    from argent import config

    prompt = str(arguments.get("prompt") or "").strip()
    session_id_arg = arguments.get("session_id")
    session_id_arg = str(session_id_arg).strip() if session_id_arg else None

    if not prompt:
        if session_id_arg:
            return _poll_background_task(session_id_arg)
        return {"ok": False, "error": "Missing required argument 'prompt' (or 'session_id' to poll)."}

    caller = str(arguments.get("caller") or "external").strip() or "external"
    try:
        arg_depth = int(arguments.get("depth") or 0)
    except (TypeError, ValueError):
        arg_depth = 0
    try:
        env_depth = int(os.environ.get("ARGENT_CALL_DEPTH", "0") or 0)
    except ValueError:
        env_depth = 0
    depth = max(arg_depth, env_depth)
    max_depth = config.get_mcp_server_max_depth()
    if depth >= max_depth:
        return {
            "ok": False,
            "error": f"Recursion limit reached: caller depth {depth} >= max_depth {max_depth}.",
        }

    mode = str(arguments.get("mode") or "readonly").strip().lower()
    if mode not in _VALID_MODES:
        return {"ok": False, "error": f"Invalid mode '{mode}'. Expected 'readonly' or 'edit'."}
    if mode == "edit" and not config.get_mcp_server_allow_edit():
        return {
            "ok": False,
            "error": "Edit mode is disabled in Argent settings (mcp_server_allow_edit=False).",
        }

    raw_cwd = arguments.get("cwd")
    cwd = Path(raw_cwd).resolve() if raw_cwd else Path.cwd().resolve()
    if not cwd.exists() or not cwd.is_dir():
        return {"ok": False, "error": f"Working directory does not exist: {cwd}"}

    allowed_paths = normalize_allowed_paths(arguments.get("allowed_paths"), cwd)
    requested_effort = arguments.get("effort")
    effective_effort = config.resolve_mcp_server_effort(
        str(requested_effort) if requested_effort is not None else None
    )

    try:
        timeout_sec = max(10, min(600, int(arguments.get("timeout_sec") or 120)))
    except (TypeError, ValueError):
        timeout_sec = 120

    if session_id_arg:
        with _BG_LOCK:
            existing = _BG_TASKS.get(session_id_arg)
            if existing and existing["status"] == "running":
                return {
                    "ok": False,
                    "error": f"Background task for session_id='{session_id_arg}' is already running.",
                }

    background = bool(arguments.get("background", False))
    if not background:
        return _execute_argent_ask(
            prompt=prompt,
            caller=caller,
            depth=depth,
            mode=mode,
            cwd=cwd,
            allowed_paths=allowed_paths,
            effective_effort=effective_effort,
            timeout_sec=timeout_sec,
            session_id_arg=session_id_arg,
        )

    eff_sid = (
        session_id_arg
        if (session_id_arg and session_id_arg.startswith("mcp_"))
        else _new_mcp_session_id(caller, config.get_mcp_server_model() or "bg")
    )
    bg_tools: list[str] = []
    with _BG_LOCK:
        _BG_TASKS[eff_sid] = {
            "status": "running",
            "started": time.monotonic(),
            "mode": mode,
            "effort": effective_effort or "inherit",
            "tools_used": bg_tools,
            "result": None,
        }

    def _worker():
        try:
            res = _execute_argent_ask(
                prompt=prompt,
                caller=caller,
                depth=depth,
                mode=mode,
                cwd=cwd,
                allowed_paths=allowed_paths,
                effective_effort=effective_effort,
                timeout_sec=timeout_sec,
                session_id_arg=session_id_arg,
                fixed_session_id=eff_sid,
                bg_tools_ref=bg_tools,
            )
        except Exception as exc:
            res = {
                "ok": False,
                "status": "done",
                "session_id": eff_sid,
                "error": f"{type(exc).__name__}: {exc}",
                "answer": f"Background task failed: {type(exc).__name__}: {exc}",
            }
        with _BG_LOCK:
            _BG_TASKS[eff_sid]["result"] = res
            _BG_TASKS[eff_sid]["status"] = "done"

    threading.Thread(target=_worker, daemon=True).start()
    return {
        "ok": True,
        "status": "running",
        "session_id": eff_sid,
        "model": config.get_mcp_server_model() or "",
        "mode": mode,
        "effort": effective_effort or "inherit",
        "context_pct": 0,
        "tools_used": [],
        "timed_out": False,
        "elapsed_sec": 0.0,
        "answer": f"Background task started. Call argent_ask(session_id='{eff_sid}') later to check status/result.",
    }


def handle_argent_sessions(arguments: dict[str, Any]) -> dict[str, Any]:
    """List saved Argent sessions (optionally filtered by cwd)."""
    from argent.session import list_sessions

    cwd_filter = str(arguments.get("cwd") or "").strip()
    try:
        limit = max(1, min(50, int(arguments.get("limit") or 15)))
    except (TypeError, ValueError):
        limit = 15

    entries = list_sessions()
    if cwd_filter:
        norm_cwd = os.path.normcase(os.path.abspath(cwd_filter))
        entries = [
            e for e in entries
            if os.path.normcase(os.path.abspath(str(e.get("cwd") or ""))) == norm_cwd
        ]
    compact = [
        {
            "id": e.get("id"),
            "label": e.get("label") or "",
            "model": e.get("model") or "",
            "provider": e.get("provider") or "",
            "cwd": e.get("cwd") or "",
            "saved_at": e.get("saved_at") or "",
            "message_count": e.get("message_count", 0),
            "preview": (e.get("preview") or "")[:120],
        }
        for e in entries[:limit]
    ]
    return {"ok": True, "sessions": compact}


def handle_argent_run_room(arguments: dict[str, Any]) -> dict[str, Any]:
    """Run a saved Argent room headlessly."""
    from src.rooms.headless import run_headless

    room = str(arguments.get("room") or "").strip()
    if not room:
        return {"ok": False, "error": "Missing required argument 'room'."}
    task = str(arguments.get("task") or "")
    params = arguments.get("params") if isinstance(arguments.get("params"), dict) else None
    result = run_headless(room, task, params=params)
    return {"ok": result.get("status") == "ok", "result": result}


TOOLS_SPEC = [
    {
        "name": "argent_ask",
        "description": (
            "Ask Argent (autonomous coding/review agent) a question or delegate a task. "
            "Defaults to mode='readonly' (safe analysis/review). Pass mode='edit' and optional "
            "allowed_paths to permit file modifications."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Question or task for Argent. Omit or leave empty with session_id to poll a background task.",
                },
                "session_id": {"type": "string", "description": "Existing MCP or TUI session_id to continue/fork/poll."},
                "background": {
                    "type": "boolean",
                    "default": False,
                    "description": "Run asynchronously and return session_id immediately; poll later with argent_ask(session_id=...).",
                },
                "cwd": {"type": "string", "description": "Working directory for the task."},
                "mode": {
                    "type": "string",
                    "enum": ["readonly", "edit"],
                    "default": "readonly",
                    "description": "Access mode: readonly (default) or edit.",
                },
                "allowed_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of files or directories Argent may edit when mode='edit'.",
                },
                "effort": {
                    "type": "string",
                    "enum": ["off", "low", "medium", "high"],
                    "description": "Requested thinking/effort level (capped by Argent settings).",
                },
                "caller": {"type": "string", "description": "Caller identifier (e.g. antigravity, claude-code, codex)."},
                "depth": {"type": "integer", "default": 0, "description": "Call depth for recursion protection."},
                "timeout_sec": {"type": "integer", "default": 120, "description": "Soft timeout in seconds (10..600)."},
            },
        },
    },
    {
        "name": "argent_sessions",
        "description": "List saved Argent sessions (including [MCP: ...] sessions) to resume or inspect.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cwd": {"type": "string", "description": "Optional working directory filter."},
                "limit": {"type": "integer", "default": 15, "description": "Maximum sessions to return (1..50)."},
            },
        },
    },
    {
        "name": "argent_run_room",
        "description": "Run a saved Argent Room headlessly and return its structured summary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "room": {"type": "string", "description": "Room name."},
                "task": {"type": "string", "description": "Task text for the room."},
                "params": {"type": "object", "description": "Optional room parameters."},
            },
            "required": ["room"],
        },
    },
]

_TOOL_HANDLERS = {
    "argent_ask": handle_argent_ask,
    "argent_sessions": handle_argent_sessions,
    "argent_run_room": handle_argent_run_room,
}


def _format_tool_result(payload: dict[str, Any]) -> dict[str, Any]:
    if "answer" in payload:
        tools_used = payload.get("tools_used") or []
        tools_part = ""
        if tools_used:
            counts: dict[str, int] = {}
            for t in tools_used:
                counts[t] = counts.get(t, 0) + 1
            summary = ",".join(f"{k}×{v}" if v > 1 else k for k, v in counts.items())
            tools_part = f" | tools={summary}"
        status_part = f" | status={payload['status']}" if payload.get("status") == "running" else ""
        meta = (
            f"[Argent | session={payload.get('session_id')}{status_part} | "
            f"model={payload.get('model')} | mode={payload.get('mode')} | "
            f"effort={payload.get('effort')} | ctx={payload.get('context_pct')}%{tools_part} | "
            f"{payload.get('elapsed_sec')}s"
            + (" | TIMED_OUT" if payload.get("timed_out") else "")
            + "]"
        )
        text = f"{meta}\n\n{payload.get('answer', '')}"
    else:
        text = json.dumps(payload, ensure_ascii=False, indent=2)
    return {
        "content": [{"type": "text", "text": text}],
        "isError": not bool(payload.get("ok", True)),
    }


def dispatch_jsonrpc(request: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Handle one MCP JSON-RPC 2.0 message; return response dict or None for notifications."""
    req_id = request.get("id")
    method = request.get("method")
    params = request.get("params") or {}

    if method == "initialize":
        try:
            from argent.version import __version__ as ver
        except Exception:
            ver = "0.1.0"
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": str(ver)},
            },
        }

    if method and method.startswith("notifications/"):
        return None

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}}

    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        handler = _TOOL_HANDLERS.get(name)
        if handler is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        try:
            payload = handler(arguments)
        except Exception as exc:
            payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return {"jsonrpc": "2.0", "id": req_id, "result": _format_tool_result(payload)}

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_message(stream) -> Optional[dict[str, Any]]:
    """Read one JSON-RPC message (newline-delimited or Content-Length framed)."""
    while True:
        line = stream.readline()
        if not line:
            return None
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stream.readline()
                if not hdr or not hdr.strip():
                    break
            body = stream.read(length)
            return json.loads(body.decode("utf-8"))
        return json.loads(stripped.decode("utf-8"))


def run_stdio_server() -> None:
    """Run the blocking MCP JSON-RPC stdio loop."""
    raw_in = sys.stdin.buffer
    raw_out = sys.__stdout__.buffer
    # Redirect Python stdout to stderr so accidental prints from tools/UI never corrupt JSON-RPC.
    sys.stdout = sys.stderr

    write_lock = threading.Lock()
    while True:
        try:
            msg = _read_message(raw_in)
        except Exception as exc:
            sys.stderr.write(f"[argent-mcp] parse error: {exc}\n")
            sys.stderr.flush()
            continue
        if msg is None:
            break
        resp = dispatch_jsonrpc(msg)
        if resp is not None:
            line = (json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8")
            with write_lock:
                raw_out.write(line)
                raw_out.flush()


def run_cli_ask(argv: Optional[list[str]] = None) -> int:
    """One-shot CLI entrypoint (`argent --ask ...`) sharing handle_argent_ask."""
    import argparse

    parser = argparse.ArgumentParser(prog="argent --ask", description="Run one Argent ask turn and exit.")
    parser.add_argument("prompt_pos", nargs="?", default="", help="Prompt text.")
    parser.add_argument("--prompt", default="", help="Prompt text (alternative to positional).")
    parser.add_argument("--session-id", default="", help="Existing session_id to continue/fork/poll.")
    parser.add_argument("--cwd", default="", help="Working directory.")
    parser.add_argument("--mode", choices=["readonly", "edit"], default="readonly")
    parser.add_argument("--allowed-path", action="append", default=[], help="Allowed path in edit mode.")
    parser.add_argument("--effort", choices=["off", "low", "medium", "high"], default=None)
    parser.add_argument("--caller", default="cli", help="Caller label.")
    parser.add_argument("--timeout", type=int, default=120, help="Soft timeout in seconds.")
    parser.add_argument("--json", action="store_true", help="Print raw JSON payload.")
    ns = parser.parse_args(argv)

    prompt = (ns.prompt or ns.prompt_pos or "").strip()
    if not prompt and not ns.session_id and sys.stdin is not None and not sys.stdin.isatty():
        try:
            prompt = sys.stdin.read().strip()
        except Exception:
            prompt = ""

    arguments: dict[str, Any] = {
        "prompt": prompt,
        "mode": ns.mode,
        "caller": ns.caller,
        "timeout_sec": ns.timeout,
    }
    if ns.session_id:
        arguments["session_id"] = ns.session_id
    if ns.cwd:
        arguments["cwd"] = ns.cwd
    if ns.allowed_path:
        arguments["allowed_paths"] = ns.allowed_path
    if ns.effort is not None:
        arguments["effort"] = ns.effort

    sys.stdout = sys.stderr
    payload = handle_argent_ask(arguments)
    if ns.json:
        out_text = json.dumps(payload, ensure_ascii=False, indent=2)
    else:
        out_text = _format_tool_result(payload)["content"][0]["text"]

    out_stream = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
    buf = getattr(out_stream, "buffer", None)
    if buf is not None:
        buf.write((out_text + "\n").encode("utf-8", errors="replace"))
        buf.flush()
    else:
        out_stream.write(out_text + "\n")
        out_stream.flush()
    return 0 if payload.get("ok") else 1

