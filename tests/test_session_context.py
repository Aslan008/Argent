"""Tests for explicit SessionContext DI and runtime state isolation."""

from argent.agent import ArgentAgent
from src.agent.session_context import SessionContext, current_session, default_session, use_session
from src.agent.todos import Todo


def test_session_contexts_are_isolated():
    s1 = SessionContext()
    s2 = SessionContext()

    s1.plan.enter()
    assert s1.plan.active is True
    assert s2.plan.active is False

    s1.todos.set([Todo("task 1", "in_progress")])
    assert len(s1.todos.get()) == 1
    assert s2.todos.get() == []

    s1.compaction_log.record("trim", 1, 1000, 500)
    assert s1.compaction_log.seq() == 1
    assert s2.compaction_log.seq() == 0

    s1.reset(reset_precompute=False)
    assert s1.plan.active is False
    assert s1.todos.get() == []
    assert s1.compaction_log.seq() == 0


def test_use_session_scopes_current_session():
    default = default_session()
    assert current_session() is default

    scoped = SessionContext()
    with use_session(scoped):
        assert current_session() is scoped
    assert current_session() is default


def test_agent_accepts_isolated_session(monkeypatch):
    monkeypatch.setattr(ArgentAgent, "build_system_prompt", lambda self, *a, **kw: "sys")
    s1 = SessionContext()
    s2 = SessionContext()
    a1 = ArgentAgent(session=s1)
    a2 = ArgentAgent(session=s2)

    s1.plan.enter()
    assert a1._pre_tool_block("write_file", {"path": "x.py"}) is not None
    assert a2._pre_tool_block("write_file", {"path": "x.py"}) is None

    s1.compaction_log.record("trim", 1, 2000, 800)
    assert a1.turn_compactions == 1
    assert a2.turn_compactions == 0
