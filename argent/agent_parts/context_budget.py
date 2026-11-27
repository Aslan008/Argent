"""Context-window budgeting, trimming, history repair, and usage breakdown for ArgentAgent."""

import json
import os
from typing import Any, Dict

from argent.config import (
    get_context_window,
    get_model_size_category,
    get_provider,
    is_moe_model,
)
from argent.logger import get_logger
from argent.memory_manager import memory
from argent.providers import create_provider
from argent.tools import get_tool_schemas
from src.agent.constrained import build_tool_catalog

log = get_logger("agent")

WINDOW_PROBE_PROVIDERS = ("koboldcpp", "openaicompat")


def request_tools(
    agent,
    allowed_tools=None,
    *,
    get_schemas_fn=get_tool_schemas,
    get_category_fn=get_model_size_category,
    is_moe_fn=is_moe_model,
):
    """Return (tool schemas sent to the model, its size category)."""
    active_tools = get_schemas_fn(
        include_hidden=(allowed_tools is not None),
        category=None if allowed_tools is not None else get_category_fn(agent.model_name),
    )
    if allowed_tools is not None:
        active_tools = [t for t in active_tools if t["function"]["name"] in allowed_tools]

    category = get_category_fn(agent.model_name)
    is_moe = category == "moe" or is_moe_fn(agent.model_name)
    if is_moe:
        category = "moe"
    if allowed_tools is None and not is_moe:
        from argent.tool_profiles import slim_tools_for_category
        keep = set(slim_tools_for_category([t["function"]["name"] for t in active_tools], category))
        active_tools = [t for t in active_tools if t["function"]["name"] in keep]

    wants_minify = getattr(agent.strategy, "wants_minified_schemas", lambda: False)()
    if (category in ("tiny", "small", "moe") or wants_minify) and active_tools:
        from argent.tool_profiles import minify_tool_schemas
        active_tools = minify_tool_schemas(active_tools)
    return active_tools, category


def request_overhead_tokens(agent) -> int:
    """Tokens carried by system prompt, tool schemas/catalog, and per-turn tail."""
    measured = getattr(agent, "_request_overhead", None)
    if measured:
        return measured
    sys_tokens = agent._estimate_tokens(str(agent.messages[0])) if agent.messages else 0
    try:
        tools, _ = agent._request_tools()
        tools_tokens = agent._estimate_tokens(json.dumps(tools, ensure_ascii=False)) if tools else 0
    except Exception:
        tools_tokens = 2048
    return sys_tokens + tools_tokens


def history_budget(agent) -> int:
    """Tokens the history may take: window minus overhead, response reserve, and margin."""
    from argent.config import get_max_generation_tokens
    from src.agent.context_limit import effective_history_budget
    sys_tokens = agent._estimate_tokens(str(agent.messages[0])) if agent.messages else 0
    response_reserve = min(get_max_generation_tokens() or 1024, 2048)
    other = max(0, agent._request_overhead_tokens() - sys_tokens)
    return effective_history_budget(
        agent.max_context_tokens, sys_tokens, response_reserve, tools_reserve=other
    )


def history_load(agent, *, get_context_window_fn=get_context_window, get_provider_fn=get_provider):
    """Return (history tokens, message count, budget) of the history as it would be sent."""
    agent.max_context_tokens = get_context_window_fn()

    from argent.config import get_strip_reasoning
    from argent.providers import wants_reasoning_content
    from src.agent.trimmer import clean_messages_for_llm
    cleaned = clean_messages_for_llm(
        agent.messages,
        get_strip_reasoning(),
        keep_reasoning=wants_reasoning_content(get_provider_fn()),
    )
    return sum(agent._estimate_message(m) for m in cleaned[1:]), len(cleaned) - 1, agent._history_budget()


def preflight_overflow(agent, request_messages, tools, history_count: int) -> bool:
    """Measure the assembled request; True when history was trimmed to fit."""
    try:
        from argent.config import get_max_generation_tokens
        total = sum(agent._estimate_message(m) for m in request_messages)
        if tools:
            total += agent._estimate_tokens(json.dumps(tools, ensure_ascii=False))
        history = sum(agent._estimate_message(m) for m in request_messages[1:history_count])
        agent._request_overhead = max(0, total - history)
        limit = agent.max_context_tokens - min(get_max_generation_tokens() or 1024, 2048)
        if total <= limit or getattr(agent, "_preflight_trims", 0) >= 2:
            return False
        if history <= agent._history_budget():
            return False
        agent._preflight_trims = getattr(agent, "_preflight_trims", 0) + 1
        log.info("request ~%d tokens over the %d limit: trimming before sending", total - limit, limit)
        agent._trim_history()
        return True
    except Exception:
        log.debug("pre-flight size check failed", exc_info=True)
        return False


def precompute_summary(agent, active_subagents: set) -> None:
    """Start background summary generation when history nears its budget."""
    try:
        if os.environ.get("ARGENT_LANE_PRIORITY") or agent in active_subagents:
            return
        from src.agent import summary_precompute
        if not summary_precompute.enabled() or not agent.strategy.summarizes_history():
            return
        tokens, count, budget = agent._history_load()
        start = summary_precompute.START
        if tokens < start * budget and count < start * agent.max_history_messages:
            return
        from src.agent.trimmer import precompute_summary as _precompute
        _precompute(agent.messages, agent.model_name, max(1024, int(budget * 0.75)))
    except Exception:
        log.debug("summary precompute skipped", exc_info=True)


def server_base_url(agent):
    """Address of the local server behind the active provider, or None."""
    from argent.config import get_koboldcpp_url, get_openaicompat_url
    if agent.provider == "koboldcpp":
        return get_koboldcpp_url()
    if agent.provider == "openaicompat":
        from src.agent.local_backend import classify
        if not classify(agent.provider, agent.model_name).local:
            return None
        return get_openaicompat_url()
    return None


def sync_server_context(agent, *, get_context_window_fn=get_context_window):
    """Lower the configured window if the local server reports a smaller one."""
    if agent.provider not in WINDOW_PROBE_PROVIDERS:
        return None
    try:
        from argent.config import set_context_window
        from src.agent.context_limit import probe_server_context
        real = probe_server_context(agent._server_base_url() or "")
        if not real:
            return None
        fitted = max(2048, int(real * 0.95))
        current = get_context_window_fn()
        if current <= fitted:
            return None
        set_context_window(fitted)
        agent.max_context_tokens = fitted
        log.info("server window %d < configured %d: window set to %d", real, current, fitted)
        return (
            f"\n[Argent: сервер {agent.provider} запущен с окном {real} токенов, а в настройках было "
            f"{current} — окно уменьшено до {fitted}, чтобы запросы не упирались в предел сервера. "
            f"Больше окно — перезапуском сервера с большим --contextsize.]"
        )
    except Exception:
        log.debug("server context probe failed", exc_info=True)
        return None


def trim_history(
    agent,
    extra_reserve: int = 0,
    *,
    get_context_window_fn=get_context_window,
    get_provider_fn=get_provider,
) -> None:
    """Bring the history under its budget with hysteresis."""
    agent.max_context_tokens = get_context_window_fn()

    from argent.config import get_strip_reasoning
    from argent.providers import wants_reasoning_content
    from src.agent.trimmer import age_tool_results, clean_messages_for_llm
    strip_enabled = get_strip_reasoning()

    agent.messages = age_tool_results(agent.messages)

    cleaned = clean_messages_for_llm(
        agent.messages, strip_enabled, keep_reasoning=wants_reasoning_content(get_provider_fn())
    )

    budget = agent._history_budget()
    if extra_reserve > 0:
        budget = max(1024, budget - extra_reserve)

    history_tokens = sum(agent._estimate_message(m) for m in cleaned[1:])
    msg_count = len(cleaned) - 1
    limit = max(1, int(agent.max_history_messages))

    over_budget = history_tokens > budget
    if not over_budget and not (msg_count > limit and history_tokens > budget // 2):
        return

    target_msgs = max(4, int(limit * 0.6))
    target_budget = max(1024, int(budget * 0.75))
    agent.messages = agent.strategy.trim_history(
        agent.messages, agent.model_name, target_msgs, target_budget
    )


def flatten_tool_messages(agent) -> None:
    """Convert structured tool_calls in message history to plain-text format."""
    new_messages = []
    i = 0
    while i < len(agent.messages):
        msg = agent.messages[i]
        if msg.get("role") == "assistant" and "tool_calls" in msg:
            text_parts = []
            if msg.get("thinking"):
                text_parts.append(f"[Reasoning process]:\n{msg['thinking']}")
            if msg.get("content"):
                text_parts.append(msg["content"])

            for tc in msg["tool_calls"]:
                func = tc.get("function", {})
                name = func.get("name", "unknown")
                args = func.get("arguments", {})
                text_parts.append(f"[Called tool: {name}({json.dumps(args, ensure_ascii=False)})]")

            j = i + 1
            while j < len(agent.messages) and agent.messages[j].get("role") == "tool":
                tool_result = agent.messages[j].get("content", "")
                if len(tool_result) > 500:
                    tool_result = tool_result[:500] + "..."
                text_parts.append(f"[Tool result: {tool_result}]")
                j += 1

            new_messages.append({"role": "assistant", "content": "\n".join(text_parts)})
            i = j
        else:
            new_messages.append(msg)
            i += 1

    agent.messages = new_messages


def repair_history(agent, reason: str = "user", fix_tail: bool = True, *, create_provider_fn=create_provider):
    """Restore message-history invariants after an interrupted turn."""
    if not agent.messages:
        return 0

    try:
        provider = create_provider_fn()
    except Exception:
        provider = None

    note = "Interrupted (session restored / cancelled). The tool did not finish."
    total_repaired = 0

    pending_ids: set[str] = set()
    cleaned: list[dict] = []
    for m in agent.messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            pending_ids = {
                str(tc.get("id")) for tc in m["tool_calls"] if isinstance(tc, dict) and tc.get("id")
            }
            cleaned.append(m)
        elif role == "tool":
            tid = str(m.get("tool_call_id") or "")
            if tid and tid in pending_ids:
                pending_ids.discard(tid)
                cleaned.append(m)
            else:
                total_repaired += 1
        else:
            pending_ids.clear()
            cleaned.append(m)
    agent.messages = cleaned

    i = 0
    while i < len(agent.messages):
        msg = agent.messages[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            tool_calls = msg["tool_calls"]
            j = i + 1
            seen_call_ids = set()
            while j < len(agent.messages) and agent.messages[j].get("role") == "tool":
                tid = agent.messages[j].get("tool_call_id")
                if tid:
                    seen_call_ids.add(tid)
                j += 1

            missing = [tc for tc in tool_calls if tc.get("id") and tc["id"] not in seen_call_ids]
            if not missing and len(seen_call_ids) < len(tool_calls):
                missing = tool_calls[len(seen_call_ids):]

            if missing:
                insert_pos = j
                for tc in missing:
                    cid = tc.get("id") if isinstance(tc, dict) else None
                    if provider:
                        synth = provider.format_tool_result(note, cid)
                        if cid and isinstance(synth, dict) and "tool_call_id" not in synth:
                            synth["tool_call_id"] = cid
                    else:
                        synth = {"role": "tool", "content": note}
                        if cid:
                            synth["tool_call_id"] = cid
                    agent.messages.insert(insert_pos, synth)
                    insert_pos += 1
                    total_repaired += 1
                i = insert_pos - 1
        i += 1

    if fix_tail and agent.messages and agent.messages[-1].get("role") == "user":
        note_text = (
            "[Ход прерван: пропала связь с провайдером, ответ не получен. Когда пользователь напишет "
            "«продолжай» — продолжи выполнение его последнего запроса.]"
            if reason == "network"
            else "[Выполнение прервано пользователем (Ctrl+C / Cancel)]"
        )
        agent.messages.append({"role": "assistant", "content": note_text})
        total_repaired += 1

    if total_repaired:
        log.info("repair_history: appended %d synthetic tool result(s)", total_repaired)
    return total_repaired


def clear_history(agent, *, memory_obj=memory) -> None:
    """Reset conversation state, caches, todos, pending images, and system prompt."""
    memory_obj.clear()
    agent.loop_guard.reset()
    if hasattr(agent, "semantic_loop_guard"):
        try:
            agent.semantic_loop_guard.reset()
        except Exception:
            pass
    agent._read_cache.clear()
    agent._checkpoint_turn_indices.clear()
    getattr(agent, "_turn_records", []).clear()
    try:
        session = getattr(agent, "session", None)
        if session is not None:
            session.todos.clear("main")
        else:
            from src.agent.todos import TODOS
            TODOS.clear("main")
    except Exception:
        pass
    agent._turn_checkpoint_done = False
    agent._current_turn_msg_index = 0
    agent._stop_requested = False

    try:
        from argent.vision import drain_images
        drain_images()
    except Exception:
        pass

    agent.messages = [{"role": "system", "content": agent.build_system_prompt()}]
    try:
        session = getattr(agent, "session", None)
        if session is not None:
            session.compaction_log.reset(clear_precompute=True)
        else:
            from src.agent.compaction_log import reset_compaction_history
            reset_compaction_history()
    except Exception:
        pass
    agent.session_id = None
    agent.branch_info = None


def get_context_usage(agent, *, get_context_window_fn=get_context_window) -> Dict[str, Any]:
    """Calculate current context usage statistics."""
    history_tokens = sum(agent._estimate_message(m) for m in agent.messages)
    max_tokens = get_context_window_fn()
    percent = (history_tokens / max_tokens) * 100 if max_tokens > 0 else 0
    result = {
        "tokens": history_tokens,
        "max": max_tokens,
        "percent": min(percent, 100),
        "messages": len(agent.messages),
    }
    agent._last_context_usage = result
    return result


def get_context_breakdown(agent, *, get_context_window_fn=get_context_window) -> Dict[str, Any]:
    """Token breakdown of system prompt, tools, and history for the next request."""
    system_tokens = agent._estimate_tokens(str(agent.messages[0])) if agent.messages else 0
    history_tokens = sum(agent._estimate_message(m) for m in agent.messages[1:])

    sent, _ = agent._request_tools()
    tool_count = len(sent)
    if not sent:
        tool_tokens = 0
    elif agent.strategy.supports_native_tools() and not getattr(agent, "_native_tools_unsupported", False):
        tool_tokens = agent._estimate_tokens(json.dumps(sent))
    else:
        tool_tokens = agent._estimate_tokens(build_tool_catalog(sent))

    max_tokens = get_context_window_fn()
    total = system_tokens + tool_tokens + history_tokens
    return {
        "system": system_tokens,
        "tools": tool_tokens,
        "tool_count": tool_count,
        "history": history_tokens,
        "total": total,
        "max": max_tokens,
        "percent": min((total / max_tokens) * 100, 100) if max_tokens else 0,
    }
