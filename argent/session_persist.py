"""One place that turns a live agent into a saved session.

The save paths grew separately: the agent's progress autosave, the TUI bridge,
the terminal REPL, the startup's "save before switching" and `/save` each
assembled their own metadata and state. They drifted — the progress autosave
saved the todo list but not the `/back` record, so a save in the middle of a
turn could take the button away; `/save` could lose its label on the next
autosave. A chat branch adds one more thing that must survive every write
(`branch`), and a field one caller forgets is a branch that silently becomes a
root.

Everything now goes through `save_agent_session`.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from argent.logger import get_logger

log = get_logger("session")


def _provider(agent) -> str:
    try:
        from argent.config import get_provider

        return get_provider()
    except Exception:
        return str(getattr(agent, "provider", "") or "unknown")


def _cwd() -> str:
    try:
        return os.getcwd()
    except OSError:
        return ""


def branch_metadata(agent) -> Optional[dict]:
    """The branch block to write into the session, or None for a root."""
    info = getattr(agent, "branch_info", None)
    if not isinstance(info, dict) or not info:
        return None
    return info


def session_state(agent) -> dict:
    """What belongs to the conversation but is not a message.

    `Agent.session_state()` carries the todo list and the `/back` record. The
    helper is deliberately tolerant: tests and front ends use small agent
    doubles that need not implement either.
    """
    state: dict = {}
    try:
        snap = agent.session_state()
        if isinstance(snap, dict):
            state.update(snap)
    except Exception:
        pass
    # Older agents may not put the rewind record into session_state yet, and
    # other callers may pass an object without that method at all.
    try:
        rewind = agent.export_rewind_state()
        if rewind:
            state["rewind"] = rewind
    except Exception:
        pass
    return state


def usage_snapshot() -> dict:
    """What this conversation has spent so far, for the session file."""
    try:
        from argent.usage_tracker import usage

        return usage.snapshot()
    except Exception:
        return {}


def session_metadata(agent, label: Optional[str] = None) -> dict:
    metadata: dict[str, Any] = {
        "model": getattr(agent, "model_name", "unknown"),
        "provider": _provider(agent),
        "cwd": _cwd(),
    }
    branch = branch_metadata(agent)
    if branch:
        metadata["branch"] = branch
    if label:
        metadata["label"] = label
    return metadata


def save_agent_session(agent, label: Optional[str] = None) -> Optional[str]:
    """Save `agent` as its current session; return the id, or None on failure.

    Never raises: autosave is a safety net, not a step that may stop a turn.
    Carries forward the label and the branch block from the index when the
    live agent does not know them — a caller that only has messages and an id
    must not turn a branch into a root.
    """
    try:
        from argent.session import get_index_entry, save_session

        session_id = getattr(agent, "session_id", None)
        previous = get_index_entry(session_id) if session_id else None
        metadata = session_metadata(agent, label)
        if "branch" not in metadata and previous and previous.get("branch"):
            metadata["branch"] = previous["branch"]
        if label is None and previous and previous.get("label"):
            label = previous["label"]
        saved = save_session(
            list(getattr(agent, "messages", None) or []),
            metadata,
            session_id=session_id,
            label=label,
            state=session_state(agent),
            usage=usage_snapshot(),
        )
    except Exception as e:
        log.warning("session save failed: %s", e)
        return None
    if saved:
        try:
            agent.session_id = saved
        except Exception:
            pass
    return saved
