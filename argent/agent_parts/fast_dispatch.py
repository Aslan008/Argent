"""System-1 fast-path dispatching, review gate, and inline tool execution."""

import json
import os
import time
from typing import Any, Dict, Optional

from argent.logger import get_logger

log = get_logger("agent")


def get_fast_dispatch_context(agent) -> Dict[str, Any]:
    """Gather runtime session facts for System One decision models."""
    ctx: Dict[str, Any] = {
        "active_tasks": [],
        "last_target": None,
        "last_tool": None,
        "prev_turn": None,
    }
    try:
        from argent.tools import ACTIVE_PROCESSES, ACTIVE_PROCESSES_LOCK
        with ACTIVE_PROCESSES_LOCK:
            for pid, info in ACTIVE_PROCESSES.items():
                started = info.get("started", 0)
                elapsed_s = int(time.time() - started) if started else 0
                ctx["active_tasks"].append({
                    "pid": pid,
                    "command": info.get("command", ""),
                    "status": "running",
                    "elapsed": f"{elapsed_s}s",
                })
    except Exception:
        pass

    try:
        if hasattr(agent, "_read_cache") and agent._read_cache:
            ctx["last_target"] = next(reversed(agent._read_cache))

        for msg in reversed(getattr(agent, "messages", [])[-6:]):
            if msg.get("role") in ("assistant", "model"):
                if not ctx["prev_turn"]:
                    txt = msg.get("content") or ""
                    ctx["prev_turn"] = txt.splitlines()[0][:120] if txt else None
                if not ctx["last_tool"]:
                    tc = msg.get("tool_calls")
                    if tc and isinstance(tc, list) and tc[0].get("function"):
                        ctx["last_tool"] = tc[0]["function"].get("name")
    except Exception:
        pass

    return ctx


def execute_dispatched_tool(agent, tool_name: str, args: dict, decision_id: Optional[str] = None) -> str:
    """Run one dispatched tool call and record trajectory/feedback outcomes."""
    try:
        result = agent._execute_fast_tool(tool_name, args)
    except Exception as e:
        result = f"Error executing {tool_name}: {e}"
    ok = not (isinstance(result, str) and result.startswith("Error executing"))
    try:
        from src.leeth import feedback as leeth_feedback
        from src.leeth import trajectory as leeth_trajectory
        leeth_trajectory.record_event("tool_exec", tool=tool_name, ok=ok, detail=str(result)[:200])
        if decision_id:
            leeth_feedback.record_outcome(
                decision_id, "executed_ok" if ok else "executed_error", {"tool": tool_name}
            )
    except Exception:
        pass
    return result


def execute_fast_tool(tool_name: str, args: dict) -> str:
    """Execute one fast-path tool call inline (no LLM, no approval flow)."""
    from src.agent import plan_mode
    refused = plan_mode.violation(tool_name, args)
    if refused:
        return refused
    try:
        from src.agent.permissions import PERMISSIONS
        refused = PERMISSIONS.denied(tool_name, args)
    except Exception as e:
        log.warning("permission rules failed: %s", e)
        refused = None
    if refused:
        return refused
    if tool_name == "read_file":
        from argent.tools.file_ops import read_file
        return read_file(**args)
    if tool_name == "grep_search":
        from argent.tools.search_ops import grep_search as _grep
        return _grep(**args)
    if tool_name == "search_files":
        from argent.tools.search_ops import search_files as _sfiles
        return _sfiles(**args)
    if tool_name == "list_directory":
        from argent.tools.file_ops import list_directory as _ldir
        return _ldir(**args)
    if tool_name == "calculate":
        from argent.tools.misc_tools import calculate as _calc
        return _calc(**args)
    if tool_name == "run_command":
        from src.agent.shell import run_text
        cmd = args.get("command", "")
        cp = run_text(cmd, shell=True, capture_output=True, timeout=15)
        return (cp.stdout or "") + (cp.stderr or "")
    if tool_name == "read_background_command":
        from argent.tools.command_ops import read_background_command
        return read_background_command(**args)
    if tool_name == "browser_open":
        from argent.tools.browser_tools import browser_open
        return browser_open(**args)
    if tool_name in ("browser_click", "browser_type", "browser_act"):
        from argent.tools.stagehand_tools import browser_act
        instr = args.get("instruction") or args.get("text") or args.get("selector") or ""
        return browser_act(instruction=instr)
    return f"Fast-path not implemented for tool: {tool_name}"


def review_leeth_proposal(agent, provider, user_text: str, dispatch) -> Optional[Dict[str, Any]]:
    """Active-learning review: ask the main agent LLM to verify a Leeth fast-path proposal."""
    from src.leeth import feedback as leeth_feedback
    try:
        record = leeth_feedback.get_record(dispatch.decision_id)
        if record is None:
            log.warning("Leeth review: decision record %s not found.", dispatch.decision_id)
            return None
        review_messages = [
            {
                "role": "system",
                "content": (
                    "You are the reviewer for Leeth — Argent's fast-path tool-dispatch model. "
                    "Verify its proposal and answer with ONLY a JSON object. Be strict: reject "
                    "conversational, ambiguous or dangerous proposals; correct wrong tools or arguments."
                ),
            },
            {"role": "user", "content": leeth_feedback.format_review_prompt(record)},
        ]
        text = ""
        stream = provider.stream_chat(
            model=agent.model_name,
            messages=review_messages,
            tools=None,
            context_window=None,
            temperature=0.0,
        )
        for chunk in stream:
            if agent._stop_requested:
                try:
                    stream.close()
                except Exception:
                    pass
                break
            if isinstance(chunk, dict):
                text += chunk.get("content", "") or ""
        verdict = leeth_feedback.parse_review_response(text)
        if verdict is None:
            log.warning("Leeth review response could not be parsed (len=%d).", len(text))
        else:
            log.info("Leeth review verdict: %s (%s)", verdict.get("verdict"), verdict.get("reason", ""))
        return verdict
    except Exception as e:
        log.warning("Leeth review call failed: %s", e)
        return None


def _review_proposal_step(agent, provider, user_text: str, step, leeth_disp, review_mode: str, label: str) -> bool:
    """Verify and possibly patch a single Leeth proposal step; returns False if rejected."""
    verdict = agent._review_leeth_proposal(provider, user_text, step)
    if verdict is None:
        return False
    try:
        from src.leeth import feedback as leeth_feedback
        leeth_feedback.submit_verdict(
            step.decision_id,
            verdict.get("verdict", "reject"),
            correction_tool=verdict.get("correction_tool"),
            correction_param=verdict.get("correction_param"),
            source=(review_mode if review_mode in ("agent", "human") else "agent"),
            reason=verdict.get("reason", ""),
        )
    except Exception as fb_err:
        log.debug(f"Feedback verdict submit failed: {fb_err}")

    vtype = verdict.get("verdict")
    if vtype == "reject":
        log.info("%s rejected by reviewer: %s", label, verdict.get("reason", ""))
        return False
    if vtype == "partial":
        corr_tool = verdict.get("correction_tool") or step.tool_name
        corr_param = verdict.get("correction_param")
        new_args = (
            leeth_disp._build_arguments(corr_tool, corr_param)
            if (corr_param or verdict.get("correction_tool"))
            else None
        )
        if not new_args:
            return False
        log.info("%s corrected by reviewer: %s -> %s %s", label, step.tool_name, corr_tool, corr_param)
        step.tool_name = corr_tool
        step.arguments = new_args
    return True


def run_fast_path(agent, provider, user_text: str):
    """Attempt System-1 fast-path execution. Yields (handled: bool, chunk_or_none)."""
    from argent.config import get_fast_dispatch_backend, get_needle_enabled, get_needle_fast_path

    backend = get_fast_dispatch_backend() if getattr(agent, "fast_path_allowed", True) else "off"
    is_forced_leeth = bool(user_text and (user_text.startswith("!fast ") or user_text.startswith("/leeth ")))
    query_for_dispatch = user_text[6:].strip() if is_forced_leeth else user_text

    if backend != "off" and (is_forced_leeth or (user_text and not user_text.startswith("/") and not user_text.startswith("!"))):
        try:
            dispatch = None
            badge_title = ""
            leeth_disp = None

            if backend == "leeth":
                from src.leeth import trajectory as leeth_trajectory
                from src.leeth.dispatcher import dispatcher as leeth_disp
                session_ctx = agent._get_fast_dispatch_context()
                dispatch = leeth_disp.try_fast_dispatch(
                    query_for_dispatch,
                    trajectory_id=leeth_trajectory.current_trajectory_id(),
                    context=session_ctx,
                )
                badge_title = "Leeth Fast-Path (Forced)" if is_forced_leeth else "Leeth Fast-Path"
            elif backend == "micromodel":
                from src.micromodels.dispatcher import dispatcher as micro_disp
                dispatch = micro_disp.try_fast_dispatch(user_text)
                badge_title = "MicroModel Fast-Path"
            elif backend == "needle" and get_needle_enabled() and get_needle_fast_path():
                from src.agent.needle_coprocessor import coprocessor as needle_disp
                dispatch = needle_disp.try_fast_dispatch(user_text)
                badge_title = "Needle 3 Fast-Path"

            if dispatch is not None:
                chain_steps = getattr(dispatch, "steps", None)
                if chain_steps:
                    for st in chain_steps:
                        if st.tool_name == "read_file":
                            fp = st.arguments.get("path", "")
                            if not fp or not os.path.exists(fp):
                                log.debug(f"Fast-path chain read_file rejected non-existent path '{fp}', delegating to LLM")
                                dispatch = None
                                break
                elif dispatch.tool_name == "read_file":
                    fpath = dispatch.arguments.get("path", "")
                    if not fpath or not os.path.exists(fpath):
                        log.debug(f"Fast-path read_file rejected non-existent path '{fpath}', delegating to LLM")
                        dispatch = None

            if dispatch is not None and backend == "leeth":
                from argent.config import get_leeth_review_mode
                review_mode = get_leeth_review_mode()
                decision_id = getattr(dispatch, "decision_id", None)
                if not is_forced_leeth and review_mode != "off" and decision_id:
                    yield False, {
                        "type": "content_stream",
                        "content": f"\n[Ревью предложения Leeth: {dispatch.tool_name} {json.dumps(dispatch.arguments, ensure_ascii=False)}]\n",
                    }
                    if not _review_proposal_step(
                        agent, provider, user_text, dispatch, leeth_disp, review_mode, "Leeth proposal"
                    ):
                        dispatch = None

            if dispatch is not None and backend == "leeth" and getattr(dispatch, "steps", None):
                from argent.config import get_leeth_review_mode
                review_mode_c = get_leeth_review_mode()
                if not is_forced_leeth and review_mode_c != "off":
                    kept_steps = []
                    chain_rejected = False
                    for st in dispatch.steps:
                        if not st.decision_id:
                            kept_steps.append(st)
                            continue
                        yield False, {
                            "type": "content_stream",
                            "content": f"\n[Ревью шага цепочки: {st.tool_name} {json.dumps(st.arguments, ensure_ascii=False)}]\n",
                        }
                        if not _review_proposal_step(
                            agent, provider, user_text, st, leeth_disp, review_mode_c, "Chain step"
                        ):
                            chain_rejected = True
                            break
                        kept_steps.append(st)
                    if chain_rejected:
                        dispatch = None
                    else:
                        dispatch.steps = kept_steps

            if dispatch is not None:
                try:
                    from src.leeth import trajectory as leeth_trajectory
                    traj = leeth_trajectory.current_trajectory_id()
                    if traj:
                        if getattr(dispatch, "decision_id", None):
                            leeth_trajectory.attach_decision(dispatch.decision_id, traj)
                        for st in (getattr(dispatch, "steps", None) or []):
                            if getattr(st, "decision_id", None):
                                leeth_trajectory.attach_decision(st.decision_id, traj)
                except Exception:
                    pass
                chain_steps = getattr(dispatch, "steps", None)
                if chain_steps:
                    chain_results = []
                    chain_aborted = False
                    for st in chain_steps:
                        tn, ta = st.tool_name, st.arguments
                        yield False, {"type": "tool_start", "name": tn, "args": ta}
                        res = agent._execute_dispatched_tool(tn, ta, getattr(st, "decision_id", None))
                        yield False, {"type": "tool_end", "name": tn, "result": res}
                        if isinstance(res, str) and res.startswith("Error executing"):
                            chain_aborted = True
                        chain_results.append((tn, res))
                        if chain_aborted:
                            break
                    badge = f"[{badge_title}: {dispatch.elapsed_ms:.1f} ms — цепочка {len(chain_results)}/{len(chain_steps)} шагов]"
                    yield False, {"type": "content_stream", "content": f"\n{badge}\n"}
                    hist = "\n".join(
                        f"{i}) Tool: {tn}\nResult:\n{res}" for i, (tn, res) in enumerate(chain_results, 1)
                    )
                    agent.messages.append({
                        "role": "assistant",
                        "content": f"{badge}\nВыполнено шагов: {len(chain_results)} из {len(chain_steps)}\n{hist}",
                    })
                    if chain_aborted:
                        agent._log_turn_end(
                            f"{backend} fast-path chain aborted",
                            f"{len(chain_results)}/{len(chain_steps)} steps",
                        )
                    else:
                        agent._log_turn_end(
                            f"{backend} fast-path chain",
                            f"{len(chain_steps)} steps in {dispatch.elapsed_ms:.1f}ms",
                        )
                        yield True, None
                        return
                else:
                    tool_name = dispatch.tool_name
                    args = dispatch.arguments
                    badge = f"[{badge_title}: {dispatch.elapsed_ms:.1f} ms]"
                    yield False, {"type": "tool_start", "name": tool_name, "args": args}
                    result = agent._execute_dispatched_tool(
                        tool_name, args, getattr(dispatch, "decision_id", None)
                    )
                    yield False, {"type": "tool_end", "name": tool_name, "result": result}
                    yield False, {"type": "content_stream", "content": f"\n{badge}\n"}
                    agent.messages.append({
                        "role": "assistant",
                        "content": f"{badge}\nTool: {tool_name}\nResult:\n{result}",
                    })
                    agent._log_turn_end(f"{backend} fast-path", f"{tool_name} in {dispatch.elapsed_ms:.1f}ms")
                    yield True, None
                    return
        except Exception as e:
            log.debug(f"Fast-path interception skipped: {e}")

    try:
        from src.leeth import trajectory as leeth_trajectory
        if leeth_trajectory.current_trajectory_id():
            leeth_trajectory.record_event("delegated_llm", backend=backend)
    except Exception:
        pass
    yield False, None
