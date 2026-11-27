"""Read-cache deduplication, staleness checks, and turn-level rewind/checkpoint helpers."""

import copy
import json
from typing import Any, Dict, Optional

from argent.logger import get_logger

log = get_logger("agent")

EDIT_TOOLS = {"replace_in_file", "write_file"}
TREE_MUTATING_TOOLS = EDIT_TOOLS | {"delete_file", "move_file", "copy_file", "create_directory"}
MAX_TURN_RECORDS = 12
REWIND_STATE_KEYS = (
    "text", "head", "edited", "checkpoint", "clean_start", "skip_reason", "before_count"
)


def read_dedup_note(agent, filtered_args: dict) -> str | None:
    """Short-circuit a re-read of an UNCHANGED whole file still in history."""
    if filtered_args.get("start_line") is not None or filtered_args.get("end_line") is not None:
        return None
    fp = filtered_args.get("path")
    if not fp:
        return None
    try:
        from argent.tools._helpers import _resolve_path
        path = _resolve_path(fp)
        if not path.is_file():
            return None
        st = path.stat()
        sig = [st.st_mtime_ns, st.st_size]
        cached = agent._read_cache.get(str(path))
        if not cached or cached.get("sig") != sig:
            return None
        stored = cached.get("stored")
        if not stored or not any(stored in (m.get("content") or "") for m in agent.messages):
            return None
        return (
            f"[read_file] '{path.name}' is UNCHANGED since you read it earlier "
            f"(same size and modification time). Its content is already in the "
            f"conversation above — do NOT re-read it. Apply your edit directly "
            f"with replace_in_file or write_file."
        )
    except Exception:
        return None


def record_read(agent, filtered_args: dict, stored_result: str) -> None:
    """Remember the on-disk signature + exact stored text of a real whole-file read."""
    if filtered_args.get("start_line") is not None or filtered_args.get("end_line") is not None:
        return
    fp = filtered_args.get("path")
    if not fp or not isinstance(stored_result, str):
        return
    try:
        from argent.tools._helpers import _resolve_path
        path = _resolve_path(fp)
        if not path.is_file():
            return
        st = path.stat()
        agent._read_cache[str(path)] = {"sig": [st.st_mtime_ns, st.st_size], "stored": stored_result}
    except Exception:
        pass


def external_change_note(agent, func_name: str, filtered_args: dict) -> str | None:
    """Warn when an edit targets a file that changed on disk AFTER the last read."""
    if func_name not in agent._EDIT_TOOLS:
        return None
    fp = filtered_args.get("path")
    if not fp:
        return None
    try:
        from argent.tools._helpers import _resolve_path
        path = _resolve_path(fp)
        cached = agent._read_cache.get(str(path))
        if not cached or not path.is_file():
            return None
        st = path.stat()
        if cached.get("sig") == [st.st_mtime_ns, st.st_size]:
            return None
        return (
            "\n\n[Note]: this file changed on disk AFTER you last read it (edited outside "
            "this session — e.g. by the user, Unity, or a formatter). The content you saw "
            "may be stale; re-read the file to confirm the edit landed where intended."
        )
    except Exception:
        return None


def drop_read_cache(agent, filtered_args: dict) -> None:
    """Forget a file's read signature after we edited it ourselves."""
    if not isinstance(filtered_args, dict):
        return
    fps = []
    fp = filtered_args.get("path")
    if fp:
        fps.append(fp)
    changes_json = filtered_args.get("changes_json")
    if changes_json:
        raw_changes = changes_json
        if isinstance(raw_changes, str):
            try:
                raw_changes = json.loads(raw_changes)
            except Exception:
                raw_changes = []
        if isinstance(raw_changes, dict):
            raw_changes = [raw_changes]
        if isinstance(raw_changes, list):
            for item in raw_changes:
                if isinstance(item, dict) and item.get("path"):
                    fps.append(item.get("path"))

    try:
        from argent.tools._helpers import _resolve_path
        for p in fps:
            agent._read_cache.pop(str(_resolve_path(p)), None)
    except Exception:
        pass


def maybe_turn_checkpoint(agent, func_name: str) -> dict | None:
    """Snapshot the pre-turn tree before the FIRST file-mutating tool of a turn."""
    if func_name not in agent._TREE_MUTATING_TOOLS or agent._turn_checkpoint_done:
        return None
    agent._turn_checkpoint_done = True
    from src.agent.checkpoints import auto_checkpoint_detailed
    label = agent._turn_label or func_name
    result = auto_checkpoint_detailed(label)
    records = getattr(agent, "_turn_records", None)
    rec = records[-1] if records else None
    if rec is not None:
        rec.update(edited=True, checkpoint=result.sha, clean_start=result.clean, skip_reason=result.reason)
    if result.sha:
        agent._checkpoint_turn_indices[result.sha] = agent._current_turn_msg_index
        return {"type": "checkpoint", "sha": result.sha, "label": label}
    if result.warn:
        return {"type": "error", "content": f"\n[System: {result.reason}]"}
    return None


def begin_turn_record(agent, user_text: str) -> None:
    """Record the conversation snapshot and git HEAD before the turn modifies either."""
    rec: Dict[str, Any] = {
        "text": user_text,
        "messages": None,
        "head": None,
        "edited": False,
        "checkpoint": None,
        "clean_start": False,
        "skip_reason": None,
        "before_count": len(agent.messages),
    }
    try:
        rec["messages"] = copy.deepcopy(agent.messages)
    except Exception as e:
        log.warning("could not snapshot the conversation for rewind: %s", e)
    try:
        from src.agent.checkpoints import current_head
        rec["head"] = current_head()
    except Exception:
        pass
    records = agent.__dict__.setdefault("_turn_records", [])
    records.append(rec)
    del records[:-agent.MAX_TURN_RECORDS]


def export_rewind_state(agent) -> Optional[Dict[str, Any]]:
    """Return the last turn's rewind record in a JSON-safe form for session persistence."""
    records = getattr(agent, "_turn_records", None) or []
    if not records:
        return None
    rec = records[-1]
    if rec.get("messages") is None:
        return None
    state = {key: rec.get(key) for key in REWIND_STATE_KEYS}
    if not state.get("text") and not state.get("checkpoint"):
        return None
    return state


def restore_rewind_state(agent, state: Optional[Dict[str, Any]]) -> bool:
    """Rebuild 'back to before the last message' from a saved session."""
    if not isinstance(state, dict) or not state:
        return False
    text = str(state.get("text") or "")
    messages = getattr(agent, "messages", None) or []
    before = state.get("before_count")
    index_ok = (
        isinstance(before, int)
        and 0 <= before < len(messages)
        and isinstance(messages[before], dict)
        and str(messages[before].get("content") or "") == text
    )
    if not index_ok:
        before = None
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            if (
                isinstance(msg, dict)
                and msg.get("role") == "user"
                and str(msg.get("content") or "") == text
            ):
                before = idx
                break
    if before is None:
        return False
    rec = {key: state.get(key) for key in REWIND_STATE_KEYS}
    rec["before_count"] = before
    try:
        rec["messages"] = copy.deepcopy(messages[:before])
    except Exception:
        return False
    agent._turn_records = [rec]
    return True


def plan_last_turn_rewind(agent) -> Dict[str, Any]:
    """Describe what 'back to before the last message' would do without mutating state."""
    if not getattr(agent, "_turn_records", None):
        return {
            "ok": False,
            "error": "Нет сообщения, к которому можно вернуться (оно было до этого сеанса или история сброшена).",
        }
    rec = agent._turn_records[-1]
    if rec.get("messages") is None:
        return {"ok": False, "error": "Диалог этого хода не удалось сохранить — вернуться нельзя."}
    text = rec.get("text") or ""
    if not rec.get("edited"):
        return {
            "ok": True,
            "text": text,
            "files": "none",
            "detail": "Этот ход не менял файлы через инструменты Argent — вернётся только диалог.",
        }
    if rec.get("checkpoint"):
        return {
            "ok": True,
            "text": text,
            "files": "restore",
            "detail": (
                f"Файлы вернутся к состоянию до сообщения (чекпоинт {rec['checkpoint']}); "
                "правки хода сохранятся в git stash."
            ),
        }
    if rec.get("clean_start") and rec.get("head"):
        return {
            "ok": True,
            "text": text,
            "files": "restore",
            "detail": (
                "Файлы вернутся к последнему коммиту (до сообщения дерево было чистым); "
                "правки хода сохранятся в git stash."
            ),
        }
    return {
        "ok": True,
        "text": text,
        "files": "unavailable",
        "detail": (
            "Файлы вернуть нельзя: "
            + (rec.get("skip_reason") or "для этого хода нет git-чекпоинта")
            + ". Вернётся только диалог."
        ),
    }


def rewind_last_turn(agent, files: bool = True) -> Dict[str, Any]:
    """Roll back the conversation — and, unless files=False, the working tree."""
    plan = agent.plan_last_turn_rewind()
    if not plan.get("ok"):
        return plan
    rec = agent._turn_records[-1]
    files_mode = plan["files"] if (files or plan["files"] != "restore") else "kept"
    files_note = plan["detail"]
    if plan["files"] == "restore":
        if not files:
            files_note = "Файлы не тронуты: вернулся только диалог."
        else:
            from src.agent.checkpoints import CheckpointError, rewind_to, rewind_to_base
            try:
                files_note = rewind_to(rec["checkpoint"]) if rec.get("checkpoint") else rewind_to_base(rec["head"])
            except CheckpointError as e:
                return {"ok": False, "error": f"Файлы не удалось вернуть, ничего не изменено: {e}"}
    agent.messages = rec["messages"]
    agent._turn_records.pop()
    agent._read_cache.clear()
    agent._turn_checkpoint_done = False
    agent._checkpoint_turn_indices = {
        sha: i for sha, i in agent._checkpoint_turn_indices.items() if i < len(agent.messages)
    }
    return {"ok": True, "text": plan["text"], "files": files_mode, "detail": files_note}


def on_rewind(agent, target_sha: str, label: str = "") -> None:
    """Synchronize in-memory agent state after a Git tree rewind."""
    agent._read_cache.clear()
    agent._turn_checkpoint_done = False
    getattr(agent, "_turn_records", []).clear()

    target_idx = None
    target_lower = (target_sha or "").strip().lower()
    for sha, idx in agent._checkpoint_turn_indices.items():
        if sha.lower().startswith(target_lower) or target_lower.startswith(sha.lower()):
            target_idx = idx
            break

    lbl_text = f" — '{label}'" if label else ""
    if target_idx is not None and 0 < target_idx <= len(agent.messages):
        agent.messages = agent.messages[:target_idx]
        agent.messages.append({
            "role": "system",
            "content": (
                f"[System: Дерево проекта откачено к чекпоинту {target_sha}{lbl_text}. "
                f"Последующие правки и сообщения отменены. Актуальное состояние файлов на диске восстановлено.]"
            ),
        })
    else:
        agent.messages.append({
            "role": "system",
            "content": (
                f"[System: Дерево проекта откачено к чекпоинту {target_sha}{lbl_text}. "
                f"Все последующие правки файлов отменены. Обязательно перепроверяйте файлы на диске (read_file), "
                f"не полагайтесь на предыдущие ответы.]"
            ),
        })
