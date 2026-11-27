"""Explicit per-session runtime state container (DI for session singletons).

Holds the mutable runtime state that belongs to one interactive session:
- `plan`: PlanMode state
- `todos`: TodoStore checklist state
- `watches`: WatchRegistry background watch/timer state
- `compaction_log`: CompactionLog compaction history & thrash detector

Module-level singletons (`PLAN`, `TODOS`, `WATCHES`, `COMPACTION_LOG`) remain
available and back `default_session()`, so existing callers and tests work
unchanged while multi-session runtimes and isolated tests can instantiate an
independent `SessionContext()` or scope one via `use_session(ctx)`.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator, Optional

from src.agent.compaction_log import COMPACTION_LOG, CompactionLog
from src.agent.plan_mode import PLAN, PlanMode
from src.agent.todos import TODOS, TodoStore
from src.agent.watches import WATCHES, WatchRegistry


@dataclass
class SessionContext:
    """Isolated runtime state for a single agent conversation/session."""

    plan: PlanMode = field(default_factory=PlanMode)
    todos: TodoStore = field(default_factory=TodoStore)
    watches: WatchRegistry = field(default_factory=WatchRegistry)
    compaction_log: CompactionLog = field(default_factory=CompactionLog)

    def reset(self, *, reset_precompute: bool = True) -> None:
        """Reset all mutable session state for a fresh conversation."""
        self.plan.leave()
        self.todos.clear()
        self.watches.cancel()
        self.compaction_log.reset(clear_precompute=reset_precompute)


_DEFAULT_SESSION = SessionContext(
    plan=PLAN,
    todos=TODOS,
    watches=WATCHES,
    compaction_log=COMPACTION_LOG,
)

_current_session: contextvars.ContextVar[Optional[SessionContext]] = contextvars.ContextVar(
    "argent_session_context",
    default=None,
)


def default_session() -> SessionContext:
    """Return the process-wide default SessionContext backed by module singletons."""
    return _DEFAULT_SESSION


def current_session() -> SessionContext:
    """Return the active SessionContext for this execution context, or the default."""
    ctx = _current_session.get()
    return ctx if ctx is not None else _DEFAULT_SESSION


@contextmanager
def use_session(ctx: SessionContext) -> Iterator[SessionContext]:
    """Bind `ctx` as the active SessionContext for the current contextvars scope."""
    token = _current_session.set(ctx)
    try:
        yield ctx
    finally:
        _current_session.reset(token)
