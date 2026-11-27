"""Batch execution of LLM tool calls: validation, guards, caching, LSP, and output framing."""

import difflib
import inspect
import os
import re
import time
from typing import Any, Dict, List

from argent.config import get_hooks_dir
from argent.hook_manager import hook_manager
from argent.logger import get_logger
from argent.prompt_compressor import compress_tool_result
from argent.tool_recovery import recover_tool_call
from argent.tools import get_available_tools
from src.agent.arg_coercion import coerce_and_log
from src.agent.healing import HEALING_TOOLS, build_healing_hint, detect_tool_failure
from src.agent.loop_guard import build_loop_note
from src.agent.semantic_loop_guard import (
    browser_eval_expression,
    build_semantic_loop_note,
    is_browser_eval_call,
    is_page_changing_browser_action,
)

log = get_logger("agent")

TURN_PROGRESS_EVERY = 25
NO_PROGRESS_WARN = 20
NO_PROGRESS_STOP = 40

STATE_CHANGING_TOOLS = (
    "write_file", "replace_in_file",
    "delete_file", "create_directory", "move_file",
    "browser_open", "todo_write", "create_artifact",
    "ask_user_questions", "request_user_approval",
    "run_command", "subagents", "run_subagent",
)


def _append_lsp_diagnostics(filtered_args: dict, result: str) -> str:
    """Append critical LSP diagnostics for files just modified by an edit tool."""
    try:
        from src.lsp.manager import lsp_manager
        if not lsp_manager.is_available():
            return result
        target_fps = []
        fp = filtered_args.get("path")
        if fp and fp not in target_fps:
            target_fps.append(fp)
        raw_changes = filtered_args.get("changes") or filtered_args.get("changes_json")
        if raw_changes:
            from argent.tools.file_ops import _parse_multi_replace_changes
            items, _ = _parse_multi_replace_changes(raw_changes)
            if items:
                for it in items:
                    if isinstance(it, dict) and it.get("path") and it["path"] not in target_fps:
                        target_fps.append(it["path"])

        for target_fp in target_fps:
            language = lsp_manager.detect_language(target_fp)
            if not language:
                continue
            diags = lsp_manager.get_diagnostics(target_fp, timeout=2.0)
            if diags:
                crit_diags = [d for d in diags if d.get("severity", 1) in (1, 2)]
                if crit_diags:
                    formatted = lsp_manager.format_diagnostics(target_fp, crit_diags)
                    if formatted and "No issues" not in formatted:
                        result = result + "\n\n" + formatted
    except Exception:
        pass
    return result


def _missing_args_error(func_name: str, arguments: dict, valid_params: set, missing_args: list, hallucinated_args: dict) -> str:
    provided_args = list(arguments.keys())
    hint = ""
    if hallucinated_args:
        hint = f"\n\n[HINT]: You passed parameters that do NOT exist in '{func_name}': {list(hallucinated_args.keys())}. "
        if func_name == "read_file" and "content" in hallucinated_args:
            hint += "It looks like you want to WRITE content, not READ. Use `write_file(path, content)` to create or write a file."
        elif func_name == "write_file" and "target_text" in hallucinated_args:
            hint += "It looks like you want to EDIT part of a file. Use `replace_in_file(path, target_text, replacement_text)` instead."
        else:
            hint += f"Valid parameters for '{func_name}' are: {list(valid_params)}."
    return f"Error executing tool '{func_name}': Missing REQUIRED arguments: {missing_args}. You provided: {provided_args}.{hint}"


def execute_tool_batch(
    agent,
    provider,
    user_text: str,
    tool_calls_accumulator: List[Dict[str, Any]],
    category: str,
    *,
    allowed_tools=None,
    speculative_enabled: bool = False,
    speculative_cache=None,
    get_tools_fn=get_available_tools,
    recover_fn=recover_tool_call,
    coerce_fn=coerce_and_log,
    compress_result_fn=compress_tool_result,
    hooks_obj=hook_manager,
    get_hooks_dir_fn=get_hooks_dir,
    state_changing_fn=None,
):
    """Execute a full batch of tool calls; yields UI chunks and ends with ('__batch_done__', stopped, auto_signal, loop_stop)."""
    if user_text and not user_text.startswith("/"):
        try:
            from src.micromodels.data_collector import collector
            first_tc = tool_calls_accumulator[0].get("function", {})
            collector.log_live_tool_call(
                user_query=user_text,
                tool_name=first_tc.get("name", ""),
                tool_arguments=first_tc.get("arguments", {}),
            )
        except Exception:
            pass

    current_tools = get_tools_fn()
    if allowed_tools is not None:
        current_tools = {name: func for name, func in current_tools.items() if name in allowed_tools}

    has_fatal_error = False
    from src.agent.parallel_tools import precompute_readonly_parallel
    parallel_results = precompute_readonly_parallel(
        tool_calls_accumulator, current_tools, dedup=agent._read_dedup_note
    ) or {}

    has_auto_signal = False
    loop_guard_stop = False
    queued_images_batch = []

    for tc_index, tool_call in enumerate(tool_calls_accumulator):
        if agent._stop_requested:
            agent._log_turn_end("turn stopped by user request before tool call")
            yield {"type": "error", "content": "\n[System: Выполнение прервано пользователем (Ctrl+C / Telegram)]"}
            agent.repair_history()
            yield {"type": "__batch_done__", "stopped": True, "has_auto_signal": False, "loop_guard_stop": False}
            return

        func_name = tool_call["function"]["name"]
        arguments = tool_call["function"].get("arguments", {})
        agent._turn_tool_calls += 1
        if agent._turn_tool_calls > 500:
            agent._log_turn_end("tool call limit", f"{agent._turn_tool_calls} calls")
            yield {
                "type": "error",
                "content": f"\n[System: превышен лимит {agent._turn_tool_calls} вызовов инструментов в одном ходе — остановка.]",
            }
            agent.repair_history()
            yield {"type": "__batch_done__", "stopped": True, "has_auto_signal": False, "loop_guard_stop": False}
            return
        if func_name == "delegate_local":
            agent._turn_local_agent_calls = getattr(agent, "_turn_local_agent_calls", 0) + 1

        if has_fatal_error:
            result = "Error: Execution cancelled due to failure in a previous tool call."
            yield {"type": "tool_start", "name": func_name, "args": arguments}
            yield {"type": "tool_end", "name": func_name, "result": result}
            agent.messages.append(provider.format_tool_result(str(result), tool_call.get("id")))
            continue

        substituted_from = None
        if func_name not in current_tools:
            recovered = recover_fn(tool_call, current_tools)
            if recovered:
                substituted_from = recovered.get("renamed_from")
                func_name = recovered["function"]["name"]
                arguments = recovered["function"]["arguments"]
                tool_call["function"]["name"] = func_name
                tool_call["function"]["arguments"] = arguments

        yield {"type": "tool_start", "name": func_name, "args": arguments}

        if isinstance(arguments, dict) and "__unparsable__" in arguments:
            result = (
                f"Error: the arguments for '{func_name}' were not valid JSON "
                f"({arguments.get('__error__')}). Send the call again with one "
                f"well-formed JSON object per tool call."
            )
            yield {"type": "tool_end", "name": func_name, "result": result}
            agent.messages.append(provider.format_tool_result(result, tool_call.get("id")))
            continue

        ran_tool = False
        filtered_args: dict = {}
        if func_name in current_tools:
            try:
                func = current_tools[func_name]
                coerced_args = coerce_fn(func_name, arguments)
                sig = inspect.signature(func)
                valid_params = set(sig.parameters.keys())
                hallucinated_args = {k: v for k, v in coerced_args.items() if k not in valid_params}
                filtered_args = {k: v for k, v in coerced_args.items() if k in valid_params}

                missing_args = [
                    p.name for p in sig.parameters.values()
                    if p.default == inspect.Parameter.empty
                    and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                    and p.name not in filtered_args
                ]

                if missing_args:
                    result = _missing_args_error(
                        func_name, arguments, valid_params, missing_args, hallucinated_args
                    )
                else:
                    pre_block = agent._pre_tool_block(func_name, filtered_args)
                    hook_results = [] if pre_block else hooks_obj.call_hook(
                        "on_tool_call", func_name, filtered_args
                    )
                    if pre_block:
                        result = pre_block
                    elif False in hook_results:
                        result = f"Error: Execution of tool '{func_name}' was blocked by a user plugin."
                    else:
                        cp_chunk = agent._maybe_turn_checkpoint(func_name)
                        if cp_chunk:
                            yield cp_chunk
                        stale_note = agent._external_change_note(func_name, filtered_args)
                        pre = parallel_results.get(tc_index)
                        spec_hit = False
                        if pre is not None:
                            result = pre
                        else:
                            if speculative_enabled and speculative_cache is not None:
                                cached_val = speculative_cache.get(func_name, filtered_args)
                                if cached_val is not None:
                                    result = cached_val
                                    spec_hit = True
                            if not spec_hit:
                                dedup = agent._read_dedup_note(filtered_args) if func_name == "read_file" else None
                                result = dedup if dedup is not None else func(**filtered_args)
                        ran_tool = True
                        if stale_note:
                            result = str(result) + stale_note
                        if spec_hit:
                            yield {"type": "content_stream", "content": "\n[Speculative CoT Cache Hit: 0.1 ms]\n"}

                    if speculative_enabled and speculative_cache is not None:
                        if func_name in ("write_file", "replace_in_file", "delete_file"):
                            target_file = filtered_args.get("path")
                            if target_file:
                                speculative_cache.invalidate(target_file)
                        elif func_name in ("run_command", "git_rollback"):
                            speculative_cache.clear_turn()

                    if func_name in ("write_file", "replace_in_file", "delete_file"):
                        target_file = filtered_args.get("path")
                        if target_file and "Error" not in result:
                            abs_target = os.path.abspath(target_file)
                            hooks_dir = os.path.abspath(get_hooks_dir_fn())
                            if abs_target.startswith(hooks_dir):
                                hooks_obj.reload_plugins(hooks_dir)
                                result += (
                                    f"\n\n[Argent]: Plugin system reloaded. Any new or modified commands "
                                    f"in '{os.path.basename(abs_target)}' are now active."
                                )

                    if func_name == "git_rollback" and "Rewound to checkpoint" in str(result):
                        m = re.search(r"Rewound to checkpoint ([0-9a-zA-Z]+)", str(result))
                        agent.on_rewind(m.group(1) if m else "")
            except Exception as e:
                result = f"Error executing tool {func_name}: {e}"
        else:
            near = difflib.get_close_matches(func_name, current_tools.keys(), n=3, cutoff=0.4)
            result = (
                f"Error: Tool '{func_name}' is not available."
                + (f" Closest available: {', '.join(near)}." if near else "")
                + " Call one of the tools you were given."
            )

        if ran_tool:
            result = agent._post_tool_hooks(func_name, filtered_args, result)

        if substituted_from:
            result = str(result) + (
                f"\n\n[Argent]: no tool named '{substituted_from}' exists; the closest match "
                f"`{func_name}` was run instead. If that does not match your intent, the action "
                f"you wanted has NOT happened — call the correct tool now."
            )

        import argent.config as _cfg
        lg_mode = getattr(_cfg, "get_loop_guard_mode", lambda: "auto")()
        if lg_mode == "on":
            guard_enabled = True
        elif lg_mode == "off":
            guard_enabled = False
        else:
            guard_enabled = getattr(agent.strategy, "is_loop_guard_enabled", lambda: True)()
        guard_level = agent.loop_guard.record(
            func_name, arguments, str(result), enabled=guard_enabled, category=category
        )
        if guard_level:
            result = str(result) + build_loop_note(guard_level)
            if guard_level == "stop":
                loop_guard_stop = True
            elif guard_level == "nudge":
                log.warning("LoopGuard: injected sobering nudge for '%s' (%s)", func_name, category)

        if func_name in ("write_file", "replace_in_file") and not str(result).startswith("Error"):
            target_file = filtered_args.get("path")
            if target_file:
                sem_level = agent.semantic_loop_guard.record_file_edit(target_file)
                if sem_level:
                    result = str(result) + build_semantic_loop_note(sem_level, "edit_revert")
                    if sem_level == "stop":
                        loop_guard_stop = True
        elif func_name in ("run_command", "start_background_command"):
            cmd_arg = arguments.get("command") if isinstance(arguments, dict) else ""
            exit_code = 1 if ("Error" in str(result) or "FAILED" in str(result)) else 0
            sem_level = agent.semantic_loop_guard.record_command_result(cmd_arg, str(result), exit_code)
            if sem_level:
                result = str(result) + build_semantic_loop_note(sem_level, "error_ping_pong")
                if sem_level == "stop":
                    loop_guard_stop = True
        elif func_name == "browser_action" and is_browser_eval_call(arguments):
            expr_arg = browser_eval_expression(arguments)
            sem_level = agent.semantic_loop_guard.record_browser_eval(expr_arg, str(result))
            if sem_level:
                result = str(result) + build_semantic_loop_note(sem_level, "browser_probing")
                if sem_level == "stop":
                    loop_guard_stop = True

        is_changed = (
            state_changing_fn(func_name, arguments)
            if state_changing_fn is not None
            else (
                func_name in STATE_CHANGING_TOOLS
                or (func_name == "browser_action" and is_page_changing_browser_action(arguments))
            )
        )
        if is_changed and not str(result).startswith("Error"):
            agent.loop_guard.reset()
            agent.semantic_loop_guard.reset_browser_eval()
            agent._tools_since_progress = 0
        else:
            agent._tools_since_progress = getattr(agent, "_tools_since_progress", 0) + 1
            if agent._tools_since_progress == NO_PROGRESS_WARN:
                result = str(result) + (
                    f"\n\n[NO-PROGRESS GUARD]: {NO_PROGRESS_WARN} tool calls without "
                    "a file/state change. Stop probing: read the most relevant source, "
                    "state what is missing, or ask the user."
                )
            elif agent._tools_since_progress >= NO_PROGRESS_STOP:
                result = str(result) + (
                    f"\n\n[NO-PROGRESS GUARD]: {NO_PROGRESS_STOP} tool calls without "
                    "any file/state change. The turn is stopped; explain what is blocked."
                )
                loop_guard_stop = True

        healing_enabled = getattr(agent.strategy, "is_auto_healing_enabled", lambda: True)()
        if func_name in HEALING_TOOLS and healing_enabled:
            cmd_arg = arguments.get("command") if isinstance(arguments, dict) else None
            if detect_tool_failure(func_name, str(result), command=cmd_arg, category=category, enabled=healing_enabled):
                has_fatal_error = True
                agent.error_retries = getattr(agent, "error_retries", 0) + 1
                result += build_healing_hint(agent.error_retries, func_name=func_name)
            else:
                agent.error_retries = 0

        result = compress_result_fn(result, agent.model_name, tool_name=func_name)

        if func_name == "read_file" and not result.startswith(("[read_file]", "Error")):
            agent._record_read(filtered_args, result)
        elif func_name in agent._EDIT_TOOLS and result.startswith("Successfully"):
            agent._drop_read_cache(filtered_args)
            result = _append_lsp_diagnostics(filtered_args, result)

        from argent.tools._helpers import drain_diff_events
        for d in drain_diff_events():
            yield {"type": "diff", "file": d["file"], "diff": d["diff"]}

        yield {"type": "tool_end", "name": func_name, "result": result}

        try:
            from src.leeth import trajectory as leeth_trajectory
            if leeth_trajectory.current_trajectory_id():
                llm_ok = not str(result).startswith(("Error", "[DIAGNOSIS"))
                args_snap = (
                    {k: str(v)[:120] for k, v in list(filtered_args.items())[:4]}
                    if isinstance(filtered_args, dict)
                    else {}
                )
                leeth_trajectory.record_event(
                    "llm_tool_exec", tool=func_name, ok=llm_ok, args=args_snap, detail=str(result)[:200]
                )
        except Exception:
            pass

        if func_name == "wait_heartbeat" and isinstance(result, str) and "[HEARTBEAT_REQUEST:" in result:
            has_auto_signal = True
        if agent._turn_tool_calls % TURN_PROGRESS_EVERY == 0:
            mins = (time.monotonic() - agent._turn_started) / 60
            yield {
                "type": "error",
                "content": (
                    f"[Argent: {agent._turn_tool_calls} вызовов инструментов, "
                    f"{mins:.0f} мин работы над этим запросом. Ctrl+C — остановить.]"
                ),
            }

        agent.messages.append(provider.format_tool_result(str(result), tool_call.get("id")))

        from argent.vision import drain_images
        queued_images_batch.extend(drain_images())

    if queued_images_batch:
        from argent.vision import build_image_message
        agent.messages.append(
            build_image_message(
                [(img["data"], img["media_type"]) for img in queued_images_batch],
                "Вот запрошенное изображение: "
                + ", ".join(img["label"] for img in queued_images_batch),
            )
        )
        yield {"type": "content_stream", "content": ""}

    agent._persist_progress()
    yield {
        "type": "__batch_done__",
        "stopped": False,
        "has_auto_signal": has_auto_signal,
        "loop_guard_stop": loop_guard_stop,
    }
