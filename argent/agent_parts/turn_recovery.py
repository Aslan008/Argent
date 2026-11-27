"""Turn-loop recovery helpers: stream error handling, truncation salvage, and empty-turn nudges."""

import time

from argent.config import get_context_window, get_max_generation_tokens, set_context_window
from argent.logger import get_logger
from argent.providers import ProviderError
from src.agent import netstate
from src.agent.context_limit import (
    is_context_overflow,
    parse_context_limit,
    parse_prompt_tokens,
)
from src.agent.parser import looks_like_tool_call_text
from src.agent.salvage import (
    SALVAGEABLE_TOOLS,
    extract_partial_write,
    last_lines,
    trim_to_last_line,
    verify_salvaged_file,
)

log = get_logger("agent")

MAX_TRUNCATE_CONTINUES = 2
MAX_SALVAGE_CONTINUES = 12
MAX_NO_ACTION_CONTINUES = 2
MAX_TEXTUAL_CALL_CONTINUES = 2

DUMMY_STOP_PHRASES = frozenset({
    "no response requested",
    "no response needed",
    "no response required",
    "n/a",
    "null",
    "none",
    "done",
    "finished",
})


def salvage_truncated_write(tool_calls_accumulator):
    """Persist partial write_file/replace_in_file output when truncated."""
    if not tool_calls_accumulator:
        return None
    fn = tool_calls_accumulator[0].get("function", {})
    if fn.get("name") not in SALVAGEABLE_TOOLS:
        return None
    extracted = extract_partial_write(fn.get("arguments", ""))
    if not extracted:
        return None
    file_path, partial = extracted
    kept = trim_to_last_line(partial)
    if not kept.strip():
        return None
    try:
        from argent.tools._helpers import _resolve_path
        p = _resolve_path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8", newline="") as f:
            f.write(kept)
    except Exception as e:
        log.warning("Salvage append crashed: %s", e)
        return None
    return file_path, kept.count("\n") or 1, last_lines(kept)


def handle_stream_exception(
    agent,
    exc: Exception,
    provider,
    cleaned_messages,
    temp,
    acc,
    step_schema,
    net_streak,
    switched_models: set,
    stream_fn,
):
    """Handle an exception raised during provider streaming.

    Yields UI events and ends with an internal control dict:
      {"type": "__exc_outcome__", "action": "return" | "continue" | "break", ...}
    """
    if agent._stop_requested:
        agent._log_turn_end("turn stopped by user request during stream")
        yield {"type": "error", "content": "\n[System: Выполнение прервано пользователем (Ctrl+C / Telegram)]"}
        agent.repair_history()
        yield {"type": "__exc_outcome__", "action": "return"}
        return

    error_str = str(exc).lower()
    if any(
        s in error_str
        for s in (
            "does not support tools",
            "element type",
            "support tool use",
            "tool use is not supported",
            "no endpoints found that support tool",
        )
    ):
        if not agent._native_tools_unsupported:
            log.warning("No native tool channel (%s); switching to prompted tool-calling", exc)
            agent._native_tools_unsupported = True
            yield {
                "type": "error",
                "content": "\n[Argent: this model has no native tool support — switching to in-prompt tool calling and retrying...]",
            }
            yield {"type": "__exc_outcome__", "action": "continue", "step_schema": step_schema, "resume_prefix": None}
            return
        try:
            for chunk in stream_fn(
                lambda: provider.stream_chat(
                    model=agent.model_name,
                    messages=cleaned_messages,
                    tools=None,
                    context_window=(
                        agent.max_context_tokens
                        if agent.provider not in ("zai", "openrouter", "claude", "deepseek", "gemini", "xkiro", "wormsoft")
                        else None
                    ),
                    temperature=temp,
                ),
                lambda: agent._stop_requested,
                on_stop=lambda: getattr(provider, "abort", lambda: None)(),
            ):
                if agent._stop_requested:
                    agent.repair_history()
                    yield {"type": "__exc_outcome__", "action": "return"}
                    return
                content_chunk = chunk.get("content", "")
                if content_chunk:
                    acc.full_content += content_chunk
                    yield {"type": "content_stream", "content": content_chunk}
            yield {"type": "__exc_outcome__", "action": "proceed"}
            return
        except Exception as retry_e:
            agent._log_turn_end("fallback stream failed", str(retry_e))
            yield {"type": "error", "content": f"Fallback Error: {retry_e}"}
            yield {"type": "__exc_outcome__", "action": "break"}
            return

    if "thought_signature" in error_str or "functioncall" in error_str:
        agent._flatten_tool_messages()
        yield {"type": "__exc_outcome__", "action": "continue", "step_schema": step_schema, "resume_prefix": None}
        return

    if step_schema is not None and any(k in error_str for k in ("format", "schema", "grammar")):
        log.warning("Constrained decoding unsupported by provider, falling back: %s", exc)
        agent._constrained_unsupported = True
        yield {"type": "__exc_outcome__", "action": "continue", "step_schema": None, "resume_prefix": None}
        return

    if isinstance(exc, ProviderError) and is_context_overflow(str(exc)):
        agent._ctx_overflow_retries = getattr(agent, "_ctx_overflow_retries", 0) + 1
        if agent._ctx_overflow_retries > 3:
            agent._log_turn_end("context overflow after 3 shrinks", str(exc))
            yield {
                "type": "error",
                "content": (
                    f"{exc}\n[Argent: the prompt still won't fit after shrinking the window "
                    f"3×. Start a fresh chat with /clear, or lower it with /context.]"
                ),
            }
            yield {"type": "__exc_outcome__", "action": "break"}
            return
        real_ctx = parse_context_limit(str(exc))
        sent = parse_prompt_tokens(str(exc))
        if real_ctx and int(real_ctx * 0.9) < get_context_window():
            set_context_window(max(2048, int(real_ctx * 0.9)))
        agent.max_context_tokens = get_context_window()
        over = max(0, sent - real_ctx) if (sent and real_ctx) else 0
        extra = over + int(agent.max_context_tokens * 0.1 * agent._ctx_overflow_retries)
        agent._trim_history(extra_reserve=extra)
        yield {
            "type": "error",
            "content": (
                f"\n[Argent: prompt exceeded the model's context window — trimmed history "
                f"and retrying (window ~{agent.max_context_tokens} tokens, "
                f"{extra} more held back)...]"
            ),
        }
        yield {"type": "__exc_outcome__", "action": "continue", "step_schema": step_schema, "resume_prefix": None}
        return

    if isinstance(exc, ProviderError) and (notice := agent._rotate_model(exc, switched_models)):
        yield {"type": "error", "content": notice}
        net_streak.reset()
        can_continue = bool(
            acc.full_content.strip()
            and not acc.tool_calls_accumulator
            and not acc.is_building_raw_tool
            and not acc.reasoning_tag_active
            and not acc.rethink_tag_active
            and acc.constrained_extractor is None
        )
        yield {
            "type": "__exc_outcome__",
            "action": "continue",
            "step_schema": step_schema,
            "resume_prefix": acc.full_content if can_continue else "",
        }
        return

    wait_plan = agent._wait_plan(exc)
    if wait_plan is not None and netstate.patience_seconds() > 0:
        kind, retry_after, detail = wait_plan
        can_continue = bool(
            acc.full_content.strip()
            and not acc.tool_calls_accumulator
            and not acc.is_building_raw_tool
            and not acc.reasoning_tag_active
            and not acc.rethink_tag_active
            and acc.constrained_extractor is None
        )
        new_prefix = acc.full_content if can_continue else ""
        waiter = netstate.RecoveryWait(
            provider=provider,
            streak=net_streak,
            patience=netstate.patience_seconds(),
            kind=kind,
            retry_after=retry_after,
            detail=detail,
            stop=lambda: agent._stop_requested,
        )
        for note in waiter.run():
            yield {"type": "error", "content": note}
        if waiter.recovered:
            yield {"type": "__exc_outcome__", "action": "continue", "step_schema": step_schema, "resume_prefix": new_prefix}
            return
        if waiter.reason == "stopped":
            agent._log_turn_end("turn stopped by user request while waiting for the network")
            yield {"type": "error", "content": "\n[System: Выполнение прервано пользователем (Ctrl+C / Telegram)]"}
            agent.repair_history()
            yield {"type": "__exc_outcome__", "action": "return"}
            return
        agent._log_turn_end("network lost", f"{waiter.reason}: {detail}")
        waited = netstate.clock_text(net_streak.waited(time.time()))
        yield {
            "type": "error",
            "content": (
                f"{exc}\n[Argent: связь с провайдером не восстановилась за {waited} — ход остановлен. "
                f"Диалог сохранён: когда связь вернётся, напишите «продолжай», и работа пойдёт с этого места. "
                f"Срок ожидания: /network.]"
            ),
        }
        agent.repair_history(reason="network")
        agent._persist_progress(force=True)
        yield {"type": "__exc_outcome__", "action": "break"}
        return

    if isinstance(exc, ProviderError):
        error_lower = str(exc).lower()
        is_vision_rejection = any(
            term in error_lower
            for term in (
                "image input is not supported",
                "need to provide the mmproj",
                "does not support image",
                "image_url is not supported",
                "vision is not supported",
                "multimodal not supported",
            )
        )
        has_images = any(isinstance(m, dict) and bool(m.get("images")) for m in agent.messages)
        if is_vision_rejection and has_images:
            from argent.vision import mark_vision_unsupported
            mark_vision_unsupported(agent.provider, agent.model_name)
            log.warning(
                "Provider %s rejected image input for %s: %s; stripping images and retrying turn",
                agent.provider, agent.model_name, exc,
            )
            for m in agent.messages:
                if isinstance(m, dict) and "images" in m:
                    m.pop("images", None)
            for m in cleaned_messages:
                if isinstance(m, dict) and "images" in m:
                    m.pop("images", None)
            how = (
                " Если модель мультимодальная (например Ornith-1.5, Qwen3.5), запустите KoboldCPP "
                "с её файлом проектора: --mmproj <файл mmproj .gguf из репозитория модели>."
                if agent.provider == "koboldcpp"
                else ""
            )
            yield {
                "type": "error",
                "content": (
                    f"\n[Argent: сервер {agent.provider} не принял картинку для '{agent.model_name}' "
                    f"(не загружен mmproj или модель чисто текстовая).{how} "
                    f"Изображение откреплено, повтор запроса в текстовом режиме...]"
                ),
            }
            yield {"type": "__exc_outcome__", "action": "continue", "step_schema": step_schema, "resume_prefix": None}
            return

        agent._log_turn_end("provider error", str(exc))
        yield {"type": "error", "content": str(exc)}
        yield {"type": "__exc_outcome__", "action": "break"}
        return

    agent._log_turn_end("unhandled error", f"{type(exc).__name__}: {exc}")
    log.exception("turn aborted by an unhandled exception")
    yield {"type": "error", "content": f"Error: {exc}"}
    yield {"type": "__exc_outcome__", "action": "break"}


def handle_truncated_generation(agent, acc):
    """Handle mid-generation max_tokens truncation; yields events and ends with __trunc_outcome__ ('continue'|'break')."""
    was_building_tool = bool(
        acc.tool_calls_accumulator
        or acc.is_building_raw_tool
        or (acc.constrained_extractor is not None and acc.constrained_extractor.mode == "tool")
    )

    salvaged = agent._salvage_truncated_write(acc.tool_calls_accumulator) if was_building_tool else None
    if was_building_tool:
        acc.tool_calls_accumulator = []

    if salvaged:
        agent._salvage_continues += 1
        file_path, written_lines, tail = salvaged
        if agent._salvage_continues > MAX_SALVAGE_CONTINUES:
            ok, detail = verify_salvaged_file(file_path)
            status = "The saved file parses cleanly." if ok else f"WARNING — the saved file is INCOMPLETE: {detail}"
            agent._log_turn_end("salvage continuations exhausted", f"{file_path}: {status}")
            yield {
                "type": "error",
                "content": (
                    f"\n[System: '{file_path}' kept hitting the length limit after "
                    f"{MAX_SALVAGE_CONTINUES} continuations — stopping. The content "
                    f"generated so far is saved to the file. {status}]"
                ),
            }
            yield {"type": "__trunc_outcome__", "action": "break"}
            return
        yield {
            "type": "error",
            "content": f"\n[System: Saved {written_lines} line(s) to {file_path}; asking the model to continue the file...]",
        }
        agent.messages.append({
            "role": "user",
            "content": (
                f"Your file write was cut off by the length limit, but I saved the "
                f"{written_lines} line(s) you produced into '{file_path}'. The file is "
                f"INCOMPLETE. Continue writing the REST of it now with "
                f"replace_in_file('{file_path}', ...), or write_file('{file_path}', ..., overwrite=True), starting exactly after this tail:\n"
                f"---\n{tail}\n---\n"
                f"Do NOT repeat content that is already written. Keep going until the file is complete."
            ),
        })
        agent._trim_history()
        yield {"type": "__trunc_outcome__", "action": "continue"}
        return

    agent._truncate_continues += 1
    if agent._truncate_continues > MAX_TRUNCATE_CONTINUES:
        if acc.full_content and not was_building_tool:
            agent.messages.append({"role": "assistant", "content": acc.full_content})
        agent._log_turn_end("length limit hit repeatedly", f"{agent._truncate_continues} truncations in a row")
        max_gen_val = get_max_generation_tokens() or 8192
        yield {
            "type": "error",
            "content": (
                f"\n[System: Generation reached the per-response limit ({max_gen_val} tokens) "
                f"{agent._truncate_continues} times in a row — auto-continue stopped. "
                "Increase max_generation_tokens in config or split the task into smaller pieces.]"
            ),
        }
        yield {"type": "__trunc_outcome__", "action": "break"}
        return

    if was_building_tool:
        yield {
            "type": "error",
            "content": "\n[System: Tool call was truncated by the length limit. Asking the model to work in smaller chunks...]",
        }
        agent.messages.append({
            "role": "user",
            "content": (
                "Your tool call was cut off by the generation length limit. "
                "Do NOT retry the same single huge call — it will be cut off again. "
                "Produce the result in SMALLER STEPS instead: create the initial structure "
                "with `write_file`, then populate sections with `replace_in_file`. Keep each call small."
            ),
        })
    else:
        msg_to_append = {"role": "assistant", "content": acc.full_content}
        if acc.full_reasoning:
            msg_to_append["thinking"] = acc.full_reasoning
        if acc.full_rethink:
            msg_to_append["rethink"] = acc.full_rethink
        agent.messages.append(msg_to_append)
        if acc.reasoning_tag_active or acc.rethink_tag_active:
            yield {
                "type": "error",
                "content": "\n[System: Model reasoning reached the max_tokens limit. Auto-continuing to direct response...]",
            }
            agent.messages.append({
                "role": "user",
                "content": (
                    "Your preliminary reasoning was captured. Do NOT restart your thinking or "
                    "re-open <think> or <rethink> tags. Continue directly where you left off "
                    "with your response or required tool calls."
                ),
            })
        else:
            yield {
                "type": "error",
                "content": "\n[System: Model generation was truncated by max_tokens limit. Auto-continuing...]",
            }
            agent.messages.append({
                "role": "user",
                "content": "Your previous response was cut off due to length limits. Please continue exactly where you left off, without any introductory text.",
            })

    agent._trim_history()
    yield {"type": "__trunc_outcome__", "action": "continue"}


def handle_no_tool_turn(agent, full_content: str):
    """Decide whether a turn with no tool calls is a healthy answer or needs a bounded nudge."""
    normalized_reply = full_content.strip().lower().rstrip(".! \n\t")
    is_dummy_stop = normalized_reply in DUMMY_STOP_PHRASES and len(full_content.strip().split()) <= 4

    if full_content and full_content.strip() and not is_dummy_stop:
        if looks_like_tool_call_text(full_content):
            agent._textual_call_continues = getattr(agent, "_textual_call_continues", 0) + 1
            if agent._textual_call_continues <= MAX_TEXTUAL_CALL_CONTINUES:
                agent._log_turn_end("tool call written as text", f"{agent._textual_call_continues} nudge(s)")
                yield {
                    "type": "error",
                    "content": "\n[System: вместо вызова инструмента пришёл тег в тексте — он НЕ выполнен. Прошу вызвать инструмент ещё раз.]",
                }
                agent.messages.append({
                    "role": "user",
                    "content": (
                        "Your last message contained a tool call written as TEXT "
                        "(for example `<create_artifact><parameter name=\"filename\">…`). "
                        "It was NOT executed — nothing happened. "
                        "Call the tool through the real tool-call mechanism now, with "
                        "proper arguments. Do not print a tag, XML or JSON as your answer."
                    ),
                })
                agent._trim_history()
                yield {"type": "__notool_outcome__", "action": "continue"}
                return
            agent._log_turn_end("tool call written as text", "nudges ignored")
            yield {
                "type": "error",
                "content": (
                    f"\n[System: модель {MAX_TEXTUAL_CALL_CONTINUES} раза подряд записала "
                    f"вызов инструмента текстом вместо вызова — остановка.]"
                ),
            }
            yield {"type": "__notool_outcome__", "action": "break"}
            return

        agent._log_turn_end("final answer", f"{len(full_content)} chars")
        yield {"type": "__notool_outcome__", "action": "break"}
        return

    agent._no_action_continues = getattr(agent, "_no_action_continues", 0) + 1
    if agent._no_action_continues > MAX_NO_ACTION_CONTINUES:
        agent._log_turn_end("no answer and no action", f"{MAX_NO_ACTION_CONTINUES} nudges ignored")
        yield {
            "type": "error",
            "content": (
                f"\n[System: the model produced no answer and no action after "
                f"{MAX_NO_ACTION_CONTINUES} nudges — stopping.]"
            ),
        }
        yield {"type": "__notool_outcome__", "action": "break"}
        return

    yield {"type": "error", "content": "\n[System: no answer or action produced — nudging the model to continue...]"}
    nudge_prompt = (
        f"You emitted a placeholder stop phrase ('{full_content.strip()}') instead of finishing the task. "
        if is_dummy_stop
        else "You stopped after thinking, without producing anything. "
    )
    agent.messages.append({
        "role": "user",
        "content": (
            f"{nudge_prompt}Either CALL A TOOL to take the next concrete action, or "
            f"WRITE your final answer to the user in Russian now. Do not stop again without doing one of these."
        ),
    })
    agent._trim_history()
    yield {"type": "__notool_outcome__", "action": "continue"}
