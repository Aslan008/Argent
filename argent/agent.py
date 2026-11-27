"""Core ArgentAgent and ArgentSubAgent orchestrators.

Implementation details live in modular sub-modules under `argent/agent_parts/`
while this module remains the stable public entry point and monkeypatch facade.
"""

import json
import os
import time
from typing import Any, Dict, Generator, List, Optional

import argent.host_os as host_os
from argent.agent_parts import (
    context_budget,
    fast_dispatch,
    prompt_builder,
    rewind_cache,
    stream_runner,
    tool_executor,
    turn_recovery,
)
from argent.config import (
    get_autonomous_plugins_enabled,
    get_context_window,
    get_current_model,
    get_hooks_dir,
    get_mcp_servers,
    get_model_size_category,
    get_provider,
    is_moe_model,
)
from argent.hook_manager import hook_manager
from argent.logger import get_logger
from argent.memory_manager import memory
from argent.prompt_compressor import (
    compress_system_prompt,
    compress_tool_result,
    drop_unavailable_tool_lines,
)
from argent.providers import create_provider
from argent.tool_recovery import recover_tool_call
from argent.tools import (
    get_available_tools,
    get_tool_schemas,
)
from src.agent import governor, netstate
from src.agent.arg_coercion import coerce_and_log
from src.agent.constrained import StepStreamExtractor, build_step_schema, build_tool_catalog
from src.agent.loop_guard import LoopGuard
from src.agent.parser import parse_raw_tool_call
from src.agent.semantic_loop_guard import (
    SemanticLoopGuard,
    is_page_changing_browser_action,
)
from src.agent.strategy import get_model_strategy
from src.agent.trimmer import estimate_tokens

log = get_logger("agent")

MAX_TRUNCATE_CONTINUES = turn_recovery.MAX_TRUNCATE_CONTINUES
MAX_SALVAGE_CONTINUES = turn_recovery.MAX_SALVAGE_CONTINUES
MAX_NO_ACTION_CONTINUES = turn_recovery.MAX_NO_ACTION_CONTINUES
MAX_TEXTUAL_CALL_CONTINUES = turn_recovery.MAX_TEXTUAL_CALL_CONTINUES
TURN_PROGRESS_EVERY = tool_executor.TURN_PROGRESS_EVERY
NO_PROGRESS_WARN = tool_executor.NO_PROGRESS_WARN
NO_PROGRESS_STOP = tool_executor.NO_PROGRESS_STOP

RESUME_NOTE = (
    "[Argent: соединение оборвалось на этом месте ответа. Продолжи ровно с места обрыва: "
    "не повторяй написанное, не извиняйся и не пересказывай начало.]"
)

_provider_stream = stream_runner.provider_stream
_RAW_TOOL_MARKERS = stream_runner.RAW_TOOL_MARKERS
_RAW_TOOL_LOOKBACK = stream_runner.RAW_TOOL_LOOKBACK
_raw_tool_marker_started = stream_runner.raw_tool_marker_started
build_agents_memory = prompt_builder.build_agents_memory
_MINIMAL_PROMPT = prompt_builder.MINIMAL_PROMPT

_ACTIVE_SUBAGENTS: set = set()


class ArgentAgent:
    """Interactive coding agent managing turn loop, context, tools, and resilience."""

    _EDIT_TOOLS = rewind_cache.EDIT_TOOLS
    _TREE_MUTATING_TOOLS = rewind_cache.TREE_MUTATING_TOOLS
    MAX_TURN_RECORDS = rewind_cache.MAX_TURN_RECORDS
    _REWIND_STATE_KEYS = rewind_cache.REWIND_STATE_KEYS
    _WINDOW_PROBE_PROVIDERS = context_budget.WINDOW_PROBE_PROVIDERS

    autosave_enabled = True
    _AUTOSAVE_MIN_GAP_S = 2.0
    _last_persist = None
    messages: List[Dict[str, Any]]
    _active_provider: Any | None = None

    def _build_chat_prompt(self) -> str:
        return prompt_builder.build_chat_prompt(self)

    def build_system_prompt(self, available_tools=None) -> str:
        return prompt_builder.build_system_prompt(
            self,
            available_tools=available_tools,
            get_category_fn=get_model_size_category,
            is_moe_fn=is_moe_model,
            get_auto_plugins_fn=get_autonomous_plugins_enabled,
            get_hooks_dir_fn=get_hooks_dir,
            get_mcp_servers_fn=get_mcp_servers,
            compress_fn=compress_system_prompt,
            drop_lines_fn=drop_unavailable_tool_lines,
        )

    def effective_tool_names(self, allowed_tools=None, mode=None) -> set:
        return prompt_builder.effective_tool_names(
            self,
            allowed_tools=allowed_tools,
            mode=mode,
            get_schemas_fn=get_tool_schemas,
            get_category_fn=get_model_size_category,
            is_moe_fn=is_moe_model,
        )

    def _log_turn_end(self, reason: str, detail: str = "") -> None:
        if getattr(self, "_turn_end_logged", False):
            return
        self._turn_end_logged = True
        self._turn_end_reason = reason
        started = getattr(self, "_turn_started", None)
        elapsed = (time.monotonic() - started) if started else 0.0
        log.info(
            "turn ended: %s after %d tool call(s) in %.1fs%s",
            reason,
            getattr(self, "_turn_tool_calls", 0),
            elapsed,
            f" — {detail[:300]}" if detail else "",
        )
        try:
            from src.leeth import trajectory as leeth_trajectory
            leeth_trajectory.end_trajectory(reason[:60])
        except Exception:
            pass

    def _refresh_system_prompt(self, allowed_tools=None) -> bool:
        new_prompt = self.build_system_prompt(self.effective_tool_names(allowed_tools))
        if self.messages and self.messages[0].get("role") == "system":
            if self.messages[0].get("content") == new_prompt:
                return False
            self.messages[0]["content"] = new_prompt
        elif self.messages:
            self.messages.insert(0, {"role": "system", "content": new_prompt})
        else:
            self.messages = [{"role": "system", "content": new_prompt}]
        return True

    def _build_ephemeral_context(self) -> str | None:
        return prompt_builder.build_ephemeral_context(
            self,
            get_category_fn=get_model_size_category,
            is_moe_fn=is_moe_model,
        )

    def _pre_tool_block(self, func_name: str, args: dict) -> str | None:
        mcp_guard = getattr(self, "_mcp_tool_guard", None)
        if mcp_guard is not None:
            refused = mcp_guard(func_name, args)
            if refused:
                return refused
        from src.agent import plan_mode
        refused = plan_mode.violation(func_name, args, plan=self.session.plan)
        if refused:
            return refused
        refused = self._permission_block(func_name, args)
        if refused:
            return refused
        try:
            from src.agent.shell_hooks import SHELL_HOOKS
            return SHELL_HOOKS.pre_tool(func_name, args)
        except Exception as e:
            log.warning("PreToolUse hooks failed: %s", e)
            return None

    @staticmethod
    def _permission_block(func_name: str, args: dict) -> str | None:
        try:
            from src.agent.permissions import COMMAND_TOOLS, PERMISSIONS
            denied = PERMISSIONS.denied(func_name, args)
            if denied:
                return denied
            rule = PERMISSIONS.asked(func_name, args)
            if rule is not None and func_name not in COMMAND_TOOLS:
                from argent.approval import request_approval
                if not request_approval(
                    f"{func_name}: {args.get('path') or args} (правило ask: {rule.raw})",
                    destructive=False,
                ):
                    return (
                        f"The user declined '{func_name}' (their rule {rule.raw} asks first). "
                        "It was NOT done; ask what they want instead."
                    )
        except Exception as e:
            log.warning("permission rules failed: %s", e)
        return None

    def _post_tool_hooks(self, func_name: str, args: dict, result):
        try:
            from src.agent.shell_hooks import SHELL_HOOKS
            extra = SHELL_HOOKS.post_tool(func_name, args, result)
        except Exception as e:
            log.warning("PostToolUse hooks failed: %s", e)
            return result
        return f"{result}\n\n{extra}" if extra else result

    @property
    def session(self):
        sess = getattr(self, "_session", None)
        if sess is None:
            from src.agent.session_context import current_session
            sess = current_session()
            self._session = sess
        return sess

    @session.setter
    def session(self, value) -> None:
        self._session = value

    def __init__(self, max_history_messages: int | None = None, session: Any | None = None):
        if session is not None:
            self._session = session
        self.model_name = get_current_model()
        self.provider = get_provider()
        self.refresh_tier()
        self.persona = ""
        self.preferred_model = ""
        self.preferred_provider = ""
        self.prompt_mode = "agent"

        if max_history_messages is not None:
            self.max_history_messages = max_history_messages

        self.loop_guard = LoopGuard()
        self.semantic_loop_guard = SemanticLoopGuard()
        self.session_id: str | None = None
        self.branch_info: Dict[str, Any] | None = None
        self._read_cache: Dict[str, Dict[str, Any]] = {}
        self._turn_checkpoint_done = False
        self._turn_label = ""
        self._current_turn_msg_index = 0
        self._checkpoint_turn_indices: Dict[str, int] = {}
        self._turn_records: List[Dict[str, Any]] = []
        self._stop_requested = False
        self._turn_tool_calls = 0
        self._turn_local_agent_calls = 0
        self._turn_compaction_seq = 0
        self._tools_since_progress = 0
        try:
            from argent.model_pricing import ensure_prices_async
            ensure_prices_async()
        except Exception:
            pass
        self.messages = [
            {"role": "system", "content": self.build_system_prompt()}
        ]

    @property
    def turn_compactions(self) -> int:
        try:
            return self.session.compaction_log.count_since(getattr(self, "_turn_compaction_seq", 0))
        except Exception:
            return 0

    def request_stop(self) -> None:
        self._stop_requested = True
        active_provider = getattr(self, "_active_provider", None)
        if active_provider is not None:
            abort = getattr(active_provider, "abort", None)
            if callable(abort):
                try:
                    abort()
                except Exception:
                    pass
        try:
            from src.agent.service_llm import request_cancel
            request_cancel()
        except Exception:
            pass
        try:
            from src.agent.workflow import control as ultracode_control
            ultracode_control.request_stop()
        except Exception:
            pass
        for sub in list(_ACTIVE_SUBAGENTS):
            try:
                sub.request_stop()
            except Exception:
                pass

    def reset_stop(self) -> None:
        self._stop_requested = False
        for sub in list(_ACTIVE_SUBAGENTS):
            try:
                sub.reset_stop()
            except Exception:
                pass

    def refresh_tier(self):
        self.strategy = get_model_strategy(self.model_name, self.provider)
        category = get_model_size_category(self.model_name)
        self.max_history_messages = self.strategy.get_max_history_messages(category)
        self.max_context_tokens = get_context_window()
        self._constrained_unsupported = False
        self._native_tools_unsupported = False

    def set_model(self, model_name: str):
        self.model_name = model_name
        self.refresh_tier()

    def set_provider(self, provider_name: str):
        self.provider = provider_name
        self.model_name = get_current_model(provider_name)
        self.refresh_tier()

    def _rotate_model(self, exc: BaseException, tried: set) -> Optional[str]:
        from argent import model_chain
        try:
            rotated = model_chain.next_model(self, exc, tried)
        except Exception as e:
            log.debug("model fallback failed: %s", e)
            return None
        if rotated is None:
            return None
        model, notice = rotated
        tried.add(str(self.model_name))
        try:
            self.set_model(model)
        except Exception as e:
            log.warning("could not switch to %s: %s", model, e)
            return None
        tried.add(model)
        log.info("model fallback: %s", notice)
        return notice

    # ── Read-cache & Turn-Rewind delegation ──────────────────────────────

    def _read_dedup_note(self, filtered_args: dict) -> str | None:
        return rewind_cache.read_dedup_note(self, filtered_args)

    def _record_read(self, filtered_args: dict, stored_result: str) -> None:
        rewind_cache.record_read(self, filtered_args, stored_result)

    def _external_change_note(self, func_name: str, filtered_args: dict) -> str | None:
        return rewind_cache.external_change_note(self, func_name, filtered_args)

    def _maybe_turn_checkpoint(self, func_name: str) -> dict | None:
        return rewind_cache.maybe_turn_checkpoint(self, func_name)

    def _begin_turn_record(self, user_text: str) -> None:
        rewind_cache.begin_turn_record(self, user_text)

    def reset_turn_records(self) -> None:
        getattr(self, "_turn_records", []).clear()

    def export_rewind_state(self) -> Optional[Dict[str, Any]]:
        return rewind_cache.export_rewind_state(self)

    def restore_rewind_state(self, state: Optional[Dict[str, Any]]) -> bool:
        return rewind_cache.restore_rewind_state(self, state)

    def plan_last_turn_rewind(self) -> Dict[str, Any]:
        return rewind_cache.plan_last_turn_rewind(self)

    def rewind_last_turn(self, files: bool = True) -> Dict[str, Any]:
        return rewind_cache.rewind_last_turn(self, files=files)

    def on_rewind(self, target_sha: str, label: str = "") -> None:
        rewind_cache.on_rewind(self, target_sha, label=label)

    def _drop_read_cache(self, filtered_args: dict) -> None:
        rewind_cache.drop_read_cache(self, filtered_args)

    # ── Context budget, trimming & repair delegation ─────────────────────

    def _get_fast_dispatch_context(self) -> Dict[str, Any]:
        return fast_dispatch.get_fast_dispatch_context(self)

    def _estimate_tokens(self, text: str) -> int:
        return estimate_tokens(text, self.model_name, self.provider)

    def _estimate_message(self, message) -> int:
        from src.agent.trimmer import estimate_message_tokens
        return estimate_message_tokens(message, self.model_name, self.provider)

    def _request_tools(self, allowed_tools=None):
        return context_budget.request_tools(
            self,
            allowed_tools=allowed_tools,
            get_schemas_fn=get_tool_schemas,
            get_category_fn=get_model_size_category,
            is_moe_fn=is_moe_model,
        )

    def _request_overhead_tokens(self) -> int:
        return context_budget.request_overhead_tokens(self)

    def _history_budget(self) -> int:
        return context_budget.history_budget(self)

    def _history_load(self):
        return context_budget.history_load(
            self, get_context_window_fn=get_context_window, get_provider_fn=get_provider
        )

    def _preflight_overflow(self, request_messages, tools, history_count: int) -> bool:
        return context_budget.preflight_overflow(self, request_messages, tools, history_count)

    def _precompute_summary(self) -> None:
        context_budget.precompute_summary(self, _ACTIVE_SUBAGENTS)

    def _server_base_url(self):
        return context_budget.server_base_url(self)

    def _sync_server_context(self):
        return context_budget.sync_server_context(self, get_context_window_fn=get_context_window)

    def _trim_history(self, extra_reserve: int = 0):
        context_budget.trim_history(
            self,
            extra_reserve=extra_reserve,
            get_context_window_fn=get_context_window,
            get_provider_fn=get_provider,
        )

    def _parse_raw_tool_call(self, content: str) -> dict | None:
        return parse_raw_tool_call(content)

    def _salvage_truncated_write(self, tool_calls_accumulator):
        return turn_recovery.salvage_truncated_write(tool_calls_accumulator)

    def _maybe_auto_retrieve(self, user_text: str):
        try:
            from argent.config import get_auto_retrieve
            if not get_auto_retrieve() or len(user_text.strip()) < 8:
                return
            from argent.rag_engine import is_rag_enabled, semantic_search
            if not is_rag_enabled():
                return
            results = semantic_search(user_text, n_results=4)
            if not results or results.startswith("Error") or "No relevant" in results:
                return
            self.messages.append({
                "role": "system",
                "content": (
                    "## RETRIEVED CONTEXT (auto)\n"
                    "Snippets relevant to the user's query, pulled automatically from the knowledge base. "
                    "Use them to ground your answer; verify before relying.\n\n" + results
                ),
            })
            log.info("auto-retrieve injected context for query: %.60s", user_text)
        except Exception as e:
            log.warning("auto-retrieve failed: %s", e)

    def _build_objective_anchor(self) -> str | None:
        return prompt_builder.build_objective_anchor(self, memory_obj=memory)

    def _execute_dispatched_tool(self, tool_name: str, args: dict, decision_id: Optional[str] = None) -> str:
        return fast_dispatch.execute_dispatched_tool(self, tool_name, args, decision_id=decision_id)

    def _execute_fast_tool(self, tool_name: str, args: dict) -> str:
        return fast_dispatch.execute_fast_tool(tool_name, args)

    def _review_leeth_proposal(self, provider, user_text: str, dispatch) -> Optional[Dict[str, Any]]:
        return fast_dispatch.review_leeth_proposal(self, provider, user_text, dispatch)

    def _flatten_tool_messages(self):
        context_budget.flatten_tool_messages(self)

    @staticmethod
    def _wait_plan(e):
        try:
            from src.agent import service_llm
            info = service_llm.classify(e)
            if netstate.is_transport_error(e):
                return "transport", info.retry_after, info.detail
            if info.kind is service_llm.Kind.RATE_LIMITED:
                return "rate_limited", info.retry_after, info.detail
            if info.kind is service_llm.Kind.BUSY:
                return "busy", info.retry_after, info.detail
        except Exception:
            log.debug("could not classify %r", e, exc_info=True)
        return None

    def session_state(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {}
        try:
            todos = self.session.todos.snapshot("main")
            if todos:
                state["todos"] = todos
        except Exception:
            pass
        try:
            rewind = self.export_rewind_state()
            if rewind:
                state["rewind"] = rewind
        except Exception:
            pass
        return state

    def _persist_progress(self, force: bool = False) -> None:
        if not getattr(self, "autosave_enabled", True) or not getattr(self, "messages", None):
            return
        now = time.monotonic()
        if not force and self._last_persist is not None and now - self._last_persist < self._AUTOSAVE_MIN_GAP_S:
            return
        self._last_persist = now
        try:
            from argent.session_persist import save_agent_session
            save_agent_session(self)
        except Exception as e:
            log.debug("autosave skipped: %s", e)

    def repair_history(self, reason: str = "user", fix_tail: bool = True):
        return context_budget.repair_history(
            self, reason=reason, fix_tail=fix_tail, create_provider_fn=create_provider
        )

    def clear_history(self):
        context_budget.clear_history(self, memory_obj=memory)

    def get_context_usage(self) -> Dict[str, Any]:
        return context_budget.get_context_usage(self, get_context_window_fn=get_context_window)

    def get_context_breakdown(self) -> Dict[str, Any]:
        return context_budget.get_context_breakdown(self, get_context_window_fn=get_context_window)

    def inject_context(self):
        self.messages = [{"role": "system", "content": self.messages[0]["content"]}]

    # ── Turn Execution ───────────────────────────────────────────────────

    def process_user_input(self, user_text: str, allowed_tools: List[str] | None = None) -> Generator[Dict[str, Any], None, None]:
        self._turn_end_logged = False
        self._turn_end_reason = ""
        try:
            yield from self._run_turn(user_text, allowed_tools)
        except GeneratorExit:
            self._log_turn_end("interrupted — the caller stopped reading")
            raise
        except BaseException as e:
            self._log_turn_end("turn raised", f"{type(e).__name__}: {e}")
            raise
        finally:
            self._active_provider = None
            try:
                from argent.config import get_speculative_lookahead_enabled
                if get_speculative_lookahead_enabled():
                    from src.micromodels.lookahead_observer import lookahead_observer
                    lookahead_observer.reset_turn()
            except Exception:
                pass
            self._log_turn_end("ended without a recorded reason")
            self._persist_progress(force=True)
            self._precompute_summary()

    def _run_turn(self, user_text: str, allowed_tools: List[str] | None = None) -> Generator[Dict[str, Any], None, None]:
        """Process the user input and yield chunks of response or tool activity."""
        self._begin_turn_record(user_text)
        try:
            from argent import model_chain
            model_chain.restore(self)
        except Exception:
            pass
        self.session.todos.begin_turn()
        self._todos_at_turn_start = [(t.content, t.status) for t in self.session.todos.get()]
        try:
            from src.automation import desktop_guard
            desktop_guard.SERIES.begin_turn()
        except Exception:
            pass
        try:
            if not (os.environ.get("ARGENT_LANE_PRIORITY") or self in _ACTIVE_SUBAGENTS):
                from src.agent.workflow import trigger as ultracode_trigger
                ultracode_trigger.on_user_message(user_text)
        except Exception:
            pass

        self._refresh_system_prompt(allowed_tools)
        from argent.vision import build_image_message, drain_images
        initial_queued = drain_images()
        if initial_queued:
            self.messages.append(
                build_image_message(
                    [(img["data"], img["media_type"]) for img in initial_queued],
                    user_text,
                )
            )
        else:
            self.messages.append({"role": "user", "content": user_text})

        self._current_turn_msg_index = max(0, len(self.messages) - 1)
        if not user_text.startswith("/") and str(getattr(self, "prompt_mode", "agent") or "agent") != "chat":
            self._maybe_auto_retrieve(user_text)

        window_note = self._sync_server_context()
        if window_note:
            yield {"type": "error", "content": window_note}
        self._trim_history()
        self._persist_progress()
        self._turn_checkpoint_done = False
        _label_lines = (user_text or "").strip().splitlines()
        self._turn_label = _label_lines[0][:60] if _label_lines else ""
        self._truncate_continues = 0
        self._salvage_continues = 0
        self._ctx_overflow_retries = 0
        self._preflight_trims = 0
        self._no_action_continues = 0
        self._textual_call_continues = 0
        self._turn_started = time.monotonic()
        self._turn_tool_calls = 0
        self._turn_local_agent_calls = 0
        try:
            self._turn_compaction_seq = self.session.compaction_log.seq()
        except Exception:
            self._turn_compaction_seq = 0
        self._tools_since_progress = 0

        try:
            from src.leeth import trajectory as leeth_trajectory
            leeth_trajectory.start_trajectory(user_text)
        except Exception:
            pass

        try:
            provider = create_provider(self.provider)
            validation_error = provider.validate_config()
            if validation_error:
                self._log_turn_end("provider config invalid", validation_error)
                yield {"type": "error", "content": validation_error}
                return
        except Exception as e:
            self._log_turn_end("provider could not be created", str(e))
            yield {"type": "error", "content": f"Provider error: {e}"}
            return

        self._active_provider = provider
        step_schema = None
        if (
            self.strategy.wants_constrained_decoding()
            and provider.supports_constrained_decoding()
            and not getattr(self, "_constrained_unsupported", False)
        ):
            step_schema = build_step_schema()

        self._stop_requested = False

        from argent.config import get_speculative_lookahead_enabled
        speculative_enabled = get_speculative_lookahead_enabled()
        speculative_observer = None
        speculative_cache_obj = None
        if speculative_enabled:
            try:
                from src.micromodels.lookahead_observer import lookahead_observer
                from src.micromodels.speculative_cache import speculative_cache
                lookahead_observer.reset_turn()
                speculative_observer = lookahead_observer
                speculative_cache_obj = speculative_cache
            except Exception as _e:
                log.debug(f"Speculative lookahead init skipped: {_e}")
                speculative_enabled = False

        fast_handled = False
        for handled, chunk in fast_dispatch.run_fast_path(self, provider, user_text):
            if chunk is not None:
                yield chunk
            if handled:
                fast_handled = True
        if fast_handled:
            return

        net_streak = netstate.Streak()
        resume_prefix = ""
        switched_models: set = set()

        while True:
            if self._stop_requested:
                self._log_turn_end("turn stopped by user request")
                yield {"type": "error", "content": "\n[System: Выполнение прервано пользователем (Ctrl+C / Telegram)]"}
                self.repair_history()
                return

            self.repair_history(fix_tail=False)

            constrained_extractor = StepStreamExtractor() if step_schema is not None else None
            acc = stream_runner.StreamTagAccumulator(
                resume_prefix=resume_prefix,
                constrained_extractor=constrained_extractor,
                speculative_observer=speculative_observer,
            )

            from argent.config import get_strip_reasoning, get_temperature
            from argent.providers import wants_reasoning_content
            from src.agent.trimmer import clean_messages_for_llm
            cleaned_messages = clean_messages_for_llm(
                self.messages,
                get_strip_reasoning(),
                keep_reasoning=wants_reasoning_content(self.provider),
            )
            history_count = len(cleaned_messages)

            try:
                active_tools, category = self._request_tools(allowed_tools)
                if not self.strategy.supports_native_tools() or self._native_tools_unsupported:
                    if active_tools:
                        cleaned_messages = cleaned_messages + [
                            {"role": "system", "content": build_tool_catalog(active_tools)}
                        ]
                    active_tools = None

                is_tool_followup = bool(cleaned_messages and cleaned_messages[-1].get("role") == "tool")
                if not is_tool_followup:
                    _volatile = {"volatile": True} if getattr(provider, "splits_volatile_system", False) else {}
                    ephemeral = self._build_ephemeral_context()
                    if ephemeral:
                        cleaned_messages = cleaned_messages + [
                            {"role": "system", "content": ephemeral, **_volatile}
                        ]
                    if self.strategy.wants_objective_anchor() and len(cleaned_messages) > 8:
                        anchor = self._build_objective_anchor()
                        if anchor:
                            cleaned_messages = cleaned_messages + [
                                {"role": "system", "content": anchor, **_volatile}
                            ]

                temp = get_temperature()
                if resume_prefix:
                    cleaned_messages = cleaned_messages + [
                        {"role": "assistant", "content": resume_prefix},
                        {"role": "user", "content": RESUME_NOTE},
                    ]

                if self._preflight_overflow(cleaned_messages, active_tools, history_count):
                    yield {
                        "type": "error",
                        "content": "\n[Argent: the next request would not fit the context window — compacting the history first...]",
                    }
                    continue

                for chunk in _provider_stream(
                    lambda: provider.stream_chat(
                        model=self.model_name,
                        messages=cleaned_messages,
                        tools=active_tools,
                        context_window=(
                            self.max_context_tokens
                            if self.provider not in ("zai", "openrouter", "claude", "deepseek", "gemini", "xkiro", "wormsoft")
                            else None
                        ),
                        temperature=temp,
                        format_schema=step_schema,
                    ),
                    lambda: self._stop_requested,
                    on_stop=lambda: getattr(provider, "abort", lambda: None)(),
                ):
                    if self._stop_requested:
                        self._log_turn_end("turn stopped by user request during stream")
                        yield {"type": "error", "content": "\n[System: Выполнение прервано пользователем (Ctrl+C / Telegram)]"}
                        self.repair_history()
                        return
                    for ev in acc.feed_chunk(chunk):
                        yield ev

                for ev in acc.flush():
                    yield ev
            except Exception as e:
                outcome = None
                for ev in turn_recovery.handle_stream_exception(
                    self, e, provider, cleaned_messages, temp if "temp" in locals() else None,
                    acc, step_schema, net_streak, switched_models, _provider_stream,
                ):
                    if ev.get("type") == "__exc_outcome__":
                        outcome = ev
                    else:
                        yield ev
                action = (outcome or {}).get("action", "break")
                if action == "return":
                    return
                if action == "break":
                    break
                if action == "continue" and outcome is not None:
                    if "step_schema" in outcome:
                        step_schema = outcome["step_schema"]
                    if outcome.get("resume_prefix") is not None:
                        resume_prefix = outcome["resume_prefix"]
                    continue

            net_streak.reset()
            resume_prefix = ""
            self._preflight_trims = 0

            full_content = acc.full_content
            full_reasoning = acc.full_reasoning
            full_rethink = acc.full_rethink
            tool_calls_accumulator = acc.tool_calls_accumulator
            is_truncated = acc.is_truncated

            if tool_calls_accumulator and not is_truncated:
                for tc in tool_calls_accumulator:
                    if isinstance(tc["function"]["arguments"], str):
                        raw_args = tc["function"]["arguments"]
                        try:
                            tc["function"]["arguments"] = json.loads(raw_args)
                        except json.JSONDecodeError as e:
                            log.warning("Failed to parse tool args for %s (%s): %r", tc["function"]["name"], e, raw_args[:200])
                            tc["function"]["arguments"] = {"__unparsable__": raw_args[:2000], "__error__": str(e)}

            if constrained_extractor is not None and not is_truncated and not tool_calls_accumulator:
                final_step = constrained_extractor.finalize()
                if final_step and "tool" in final_step:
                    tool_calls_accumulator.append({
                        "type": "function",
                        "function": {"name": final_step["tool"]["name"], "arguments": final_step["tool"]["arguments"]},
                    })
                elif final_step and "reply" in final_step and not full_content:
                    full_content = final_step["reply"]
                    yield {"type": "content_replace", "content": full_content}

            if not tool_calls_accumulator and not is_truncated and constrained_extractor is None:
                parsed_tool = self._parse_raw_tool_call(full_content.strip())
                if parsed_tool:
                    tool_calls_accumulator.append({"type": "function", "function": parsed_tool["parsed"]})
                    if parsed_tool.get("match_str"):
                        full_content = full_content.replace(parsed_tool["match_str"], "").strip()
                    else:
                        full_content = ""
                    yield {"type": "content_replace", "content": full_content}

            if is_truncated:
                acc.full_content = full_content
                acc.tool_calls_accumulator = tool_calls_accumulator
                trunc_outcome = None
                for ev in turn_recovery.handle_truncated_generation(self, acc):
                    if ev.get("type") == "__trunc_outcome__":
                        trunc_outcome = ev
                    else:
                        yield ev
                if (trunc_outcome or {}).get("action") == "continue":
                    continue
                break

            if full_content or tool_calls_accumulator or full_reasoning or full_rethink:
                msg_to_append: Dict[str, Any] = {"role": "assistant", "content": full_content}
                if full_reasoning:
                    msg_to_append["thinking"] = full_reasoning
                if full_rethink:
                    msg_to_append["rethink"] = full_rethink
                if tool_calls_accumulator:
                    msg_to_append["tool_calls"] = tool_calls_accumulator
                self.messages.append(msg_to_append)
                self._persist_progress()

            if tool_calls_accumulator:
                _state_changing_tools = (
                    "write_file", "replace_in_file",
                    "delete_file", "create_directory", "move_file",
                    "browser_open", "todo_write", "create_artifact",
                    "ask_user_questions", "request_user_approval",
                    "run_command", "subagents", "run_subagent",
                )

                def _is_state_changing(fn_name: str, fn_args: Any) -> bool:
                    return (
                        fn_name in _state_changing_tools
                        or (fn_name == "browser_action" and is_page_changing_browser_action(fn_args))
                    )

                batch_outcome = None
                for ev in tool_executor.execute_tool_batch(
                    self,
                    provider,
                    user_text,
                    tool_calls_accumulator,
                    category,
                    allowed_tools=allowed_tools,
                    speculative_enabled=speculative_enabled,
                    speculative_cache=speculative_cache_obj,
                    get_tools_fn=get_available_tools,
                    recover_fn=recover_tool_call,
                    coerce_fn=coerce_and_log,
                    compress_result_fn=compress_tool_result,
                    hooks_obj=hook_manager,
                    get_hooks_dir_fn=get_hooks_dir,
                    state_changing_fn=_is_state_changing,
                ):
                    if ev.get("type") == "__batch_done__":
                        batch_outcome = ev
                    else:
                        yield ev
                if (batch_outcome or {}).get("stopped"):
                    return
                if (batch_outcome or {}).get("has_auto_signal"):
                    self._log_turn_end("heartbeat_signal", "heartbeat wait requested")
                    break
                if (batch_outcome or {}).get("loop_guard_stop"):
                    self._log_turn_end("loop guard", "a tool call repeated verbatim")
                    yield {"type": "error", "content": "\n[Loop Guard]: повторяющийся цикл инструментов остановлен — ход завершён принудительно."}
                    break
            else:
                notool_outcome = None
                for ev in turn_recovery.handle_no_tool_turn(self, full_content):
                    if ev.get("type") == "__notool_outcome__":
                        notool_outcome = ev
                    else:
                        yield ev
                if (notool_outcome or {}).get("action") == "continue":
                    continue
                break

        try:
            from src.agent.todos import end_of_turn_note
            _todos = self.session.todos
            _now = [(t.content, t.status) for t in _todos.get()]
            _changed = _now != getattr(self, "_todos_at_turn_start", _now)
            _left = end_of_turn_note(_todos.get(), bool(self._stop_requested), changed=_changed)
            if _left:
                yield {"type": "notice", "text": _left}
        except Exception:
            pass


class ArgentSubAgent(ArgentAgent):
    """Stateless sub-agent for isolated tasks under strict tool restrictions."""

    fast_path_allowed = False
    autosave_enabled = False

    def __init__(
        self,
        role: str,
        task: str,
        tools_override: List[str] | None = None,
        model_override: str | None = None,
        provider_override: str | None = None,
        thinking: str = "",
    ):
        super().__init__()
        if provider_override:
            self.provider = provider_override
        if model_override:
            self.model_name = model_override
        if model_override or provider_override:
            self.refresh_tier()
        self.thinking = (thinking or "").strip().lower()
        self.role = role
        self.task = task
        self.tools_override = tools_override

        from src.agent.critic import CRITIC_SYSTEM
        role_prompts = {
            "Coder": (
                f"You are a specialized Coder sub-agent on {host_os.system()}. Your goal is to IMPLEMENT specific code as described.\n"
                "- NEVER use write_file to overwrite existing large files (>150 lines). You MUST use replace_in_file (pass `changes` to apply several edits at once) to apply targeted patches.\n"
                "- Use forward slashes (/) in file paths (e.g. C:/path/file.py).\n"
                "- Be concise and follow project style conventions."
            ),
            "Researcher": "You are a specialized Research sub-agent. Your goal is to gather technical information and documentation. Synthesize your findings into a clear report.",
            "Reviewer": "You are a specialized Code Reviewer. Your goal is to find bugs, security vulnerabilities, and architectural flaws in the provided code.",
            "DocWriter": "You are a specialized Documentation sub-agent. Your goal is to write clear, accurate markdown documentation for the project.",
            "BrowserWorker": (
                "You are a specialized BrowserWorker sub-agent. Your goal is to navigate web pages, inspect elements, and interact with the browser.\n"
                "- Open pages with `browser_open` and inspect interactive elements or screenshots with `browser_inspect`.\n"
                "- Interact with elements using `browser_action` (action='click', 'type', 'select', 'scroll', 'press_key', 'upload_file', 'wait_for').\n"
                "- Verify the resulting state and return a clear factual summary of your actions and findings."
            ),
            "Critic": CRITIC_SYSTEM,
        }
        language_rule = (
            "# CRITICAL: LANGUAGE RULE\n"
            "- You MUST respond and perform ALL internal reasoning (thinking process) in the EXACT SAME LANGUAGE as the user request or task.\n"
            "- If the task or user writes in Russian, you THINK in Russian and REPLY in Russian.\n"
        )
        role_body = role_prompts.get(role, f"You are a specialized {role} sub-agent.")
        custom_system = (
            f"{language_rule}\n# ROLE: {role}\n{role_body}\n\n"
            f"## PROTOCOL:\n- Focus ONLY on the assigned task.\n- Return a final summary to the Supervisor when finished.\n"
        )
        if tools_override is not None:
            custom_system = drop_unavailable_tool_lines(custom_system, set(tools_override))
        self.messages[0] = {"role": "system", "content": custom_system}

    def _refresh_system_prompt(self, allowed_tools=None) -> bool:
        return False

    def execute(self) -> str:
        from argent.config import thinking_scope
        with thinking_scope(self.thinking or None):
            return self._execute()

    def _execute(self) -> str:
        from argent.ui import console
        console.print(f"[bold cyan]Sub-Agent ({self.role}) starting task...[/bold cyan]")

        _ACTIVE_SUBAGENTS.add(self)
        from src.agent.todos import use_scope
        own_list = use_scope(f"sub-{id(self)}")
        own_list.__enter__()
        try:
            final_answer = ""
            last_error = ""
            with governor.capped(governor.P_ADVISOR):
                for chunk in self.process_user_input(f"Start task: {self.task}", allowed_tools=self.tools_override):
                    ctype = chunk.get("type")
                    if ctype == "content_stream":
                        final_answer += chunk.get("content", "")
                    elif ctype == "content_replace":
                        final_answer = chunk.get("content", "")
                    elif ctype == "error":
                        content = str(chunk.get("content", "")).strip()
                        if any(content.startswith(p) for p in ("[Argent:", "[System:", "[Loop Guard]:")):
                            console.print(f"[dim yellow]{content}[/dim yellow]")
                            continue
                        last_error = content

            if not final_answer.strip() and last_error:
                return f"Sub-Agent Error: {last_error}"
            return final_answer or "Sub-agent finished without producing text output."
        finally:
            _ACTIVE_SUBAGENTS.discard(self)
            own_list.__exit__(None, None, None)


def run_plan_critique(target: str, goal: str | None = None, what: str = "plan / idea") -> str:
    """Spawn an independent Critic sub-agent on the given material and return its findings."""
    from argent.config import get_critic_model, get_critic_provider
    from src.agent.critic import build_critique_task

    task = build_critique_task(target, goal=goal, what=what)
    model = get_critic_model() or None
    provider = get_critic_provider() or None
    try:
        return ArgentSubAgent(
            "Critic", task, tools_override=[], model_override=model, provider_override=provider,
        ).execute()
    except Exception as e:
        if model or provider:
            from argent.ui import console
            console.print(f"[dim yellow]Critic on {provider or ''}:{model} failed ({e}); falling back to current model...[/dim yellow]")
            log.warning("Critic on %s/%s failed (%s); falling back to current model", provider, model, e)
            return ArgentSubAgent("Critic", task, tools_override=[]).execute()
        raise
