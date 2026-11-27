"""SAT/SMT bounded action planner & safety verifier (`solve_plan`)."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from argent.solver.backend import discover_backends
from argent.solver.constraints import _build_env, _compute_int_width, _decode_signed
from argent.solver.expr_parser import (
    ExprCompiler,
    ExprParseError,
    VarSpec,
    _cardinality_clauses,
    _coerce_numeric_pair,
    _to_bool,
)
from argent.solver.smt import ast as smt_ast
from argent.solver.smt.context import SMTContext, Solver
from argent.solver.smt.int_theory import IntExpr, IntVal


def _step_var_defs(state_vars: Sequence[Dict[str, Any]], step: int) -> List[Dict[str, Any]]:
    defs: List[Dict[str, Any]] = []
    for v in state_vars:
        copy = dict(v)
        copy["name"] = f"{v['name']}__t{step}"
        defs.append(copy)
    return defs


def _normalize_eff(raw_eff: Any) -> Dict[str, str]:
    """Normalize action effects to {var_name: expr_str}."""
    if raw_eff is None:
        return {}
    if isinstance(raw_eff, dict):
        return {str(k).strip(): (str(v).lower() if isinstance(v, bool) else str(v)) for k, v in raw_eff.items()}
    if isinstance(raw_eff, list):
        out: Dict[str, str] = {}
        for item in raw_eff:
            s = str(item).strip()
            if "=" not in s or "==" in s:
                raise ExprParseError(f"Action effect string must be 'var = expr', got {item!r}")
            lhs, rhs = s.split("=", 1)
            out[lhs.strip()] = rhs.strip()
        return out
    raise ExprParseError(f"Unsupported action 'eff' type: {type(raw_eff).__name__}")


def _extract_step_state(model: Any, step_map: Dict[str, VarSpec], orig_names: Sequence[str], int_width: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name in orig_names:
        spec = step_map[name]
        raw = model.eval(spec.expr)
        if spec.kind == "bool":
            out[name] = bool(raw)
        elif spec.kind == "int":
            out[name] = _decode_signed(int(raw), spec.width)
        elif spec.kind == "bv":
            out[name] = int(raw)
        elif spec.kind == "enum":
            idx = _decode_signed(int(raw), spec.width)
            vals = spec.enum_values or []
            out[name] = vals[idx] if 0 <= idx < len(vals) else idx
    return out


def solve_plan(
    state_vars: List[Dict[str, Any]],
    init: Any,
    actions: List[Dict[str, Any]],
    goal: Optional[Any] = None,
    invariants: Optional[List[str]] = None,
    mode: str = "reach",
    max_steps: int = 12,
    allow_parallel: bool = False,
    max_conflicts: int = 300000,
    timeout_sec: float = 15.0,
    threads: int = 4,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Synthesize a shortest valid action plan or find a bounded safety violation trace."""
    mode_norm = (mode or "reach").strip().lower()
    if mode_norm not in ("reach", "verify_safety"):
        raise ExprParseError(f"Unknown mode {mode!r}; expected 'reach' or 'verify_safety'.")
    if not state_vars:
        raise ExprParseError("'state_vars' must contain at least one state variable.")

    horizon_cap = max(0, min(int(max_steps), 30))
    orig_names = [str(v["name"]).strip() for v in state_vars]
    inv_list = [str(x) for x in (invariants or [])]

    # Collect numeric literals across init/goal/invariants/actions to pick int_width once.
    scan_texts: List[str] = list(inv_list)
    if isinstance(init, dict):
        scan_texts.extend(str(v) for v in init.values())
    elif isinstance(init, list):
        scan_texts.extend(str(v) for v in init)
    elif isinstance(init, str):
        scan_texts.append(init)
    if isinstance(goal, str):
        scan_texts.append(goal)
    elif isinstance(goal, list):
        scan_texts.extend(str(g) for g in goal)
    for act in actions:
        eff = _normalize_eff(act.get("eff"))
        scan_texts.extend(eff.values())
        pre = act.get("pre")
        if isinstance(pre, str):
            scan_texts.append(pre)
        elif isinstance(pre, list):
            scan_texts.extend(str(p) for p in pre)

    lit_vals = [int(m.group(0)) for txt in scan_texts for m in re.finditer(r"(?<![A-Za-z0-9_])[-+]?\d+", txt)]
    int_width = _compute_int_width(state_vars, lit_vals)

    # Validate action structure early
    parsed_actions: List[Tuple[str, List[str], Dict[str, str]]] = []
    for i, act in enumerate(actions):
        aname = str(act.get("name") or f"action_{i}")
        raw_pre = act.get("pre")
        if raw_pre is None:
            pre_list: List[str] = []
        elif isinstance(raw_pre, str):
            pre_list = [raw_pre] if raw_pre.strip() else []
        elif isinstance(raw_pre, list):
            pre_list = [str(p) for p in raw_pre if str(p).strip()]
        else:
            raise ExprParseError(f"Action {aname!r} has invalid 'pre' type.")
        eff_dict = _normalize_eff(act.get("eff"))
        for target_var in eff_dict:
            if target_var not in orig_names:
                raise ExprParseError(f"Action {aname!r} modifies unknown state variable {target_var!r}.")
        parsed_actions.append((aname, pre_list, eff_dict))

    if mode_norm == "reach" and not goal:
        raise ExprParseError("mode='reach' requires 'goal' expression or list.")
    if mode_norm == "verify_safety" and not goal and not inv_list:
        raise ExprParseError("mode='verify_safety' requires 'invariants' or 'goal' (bad state).")

    t0 = time.perf_counter()
    deadline = t0 + timeout_sec
    total_conflicts = 0
    last_backend = ""

    for k in range(0, horizon_cap + 1):
        if time.perf_counter() >= deadline:
            return {
                "status": "UNKNOWN",
                "mode": mode_norm,
                "reason": "timeout",
                "checked_up_to_steps": max(0, k - 1),
                "backend": last_backend or discover_backends()["default"],
                "conflicts": total_conflicts,
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        ctx = SMTContext()
        # Allocate variables for steps 0..k
        all_step_defs: List[Dict[str, Any]] = []
        for t in range(k + 1):
            all_step_defs.extend(_step_var_defs(state_vars, t))
        flat_vars, domain_clauses = _build_env(ctx, all_step_defs, int_width)

        step_maps: List[Dict[str, VarSpec]] = []
        step_compilers: List[ExprCompiler] = []
        for t in range(k + 1):
            smap = {name: flat_vars[f"{name}__t{t}"] for name in orig_names}
            step_maps.append(smap)
            step_compilers.append(ExprCompiler(ctx, smap, int_width))

        solver = Solver(ctx=ctx, threads=threads)
        for dc in domain_clauses:
            solver.add(dc)

        # Step 0: init
        comp0 = step_compilers[0]
        smap0 = step_maps[0]
        if isinstance(init, dict):
            for var_name, val in init.items():
                if var_name not in smap0:
                    raise ExprParseError(f"init references unknown variable {var_name!r}")
                rhs = repr(val) if isinstance(val, str) else str(val)
                solver.add(comp0.compile_bool(f"{var_name} == {rhs}"))
        elif isinstance(init, list):
            for expr in init:
                solver.add(comp0.compile_bool(str(expr)))
        elif isinstance(init, str):
            solver.add(comp0.compile_bool(init))
        else:
            raise ExprParseError("'init' must be a dict, list of expressions, or expression string.")

        # Global invariants on steps 0..k-1 (and step k in reach mode)
        inv_horizon = (k + 1) if mode_norm == "reach" else k
        for t in range(inv_horizon):
            for inv_expr in inv_list:
                solver.add(step_compilers[t].compile_bool(inv_expr))

        # Action & frame encoding for t = 0..k-1
        act_vars_by_step: List[List[Tuple[str, smt_ast.BoolExpr]]] = []
        for t in range(k):
            comp_t = step_compilers[t]
            smap_t = step_maps[t]
            smap_next = step_maps[t + 1]

            step_acts: List[Tuple[str, smt_ast.BoolExpr]] = []
            for a_idx, (aname, pre_list, eff_dict) in enumerate(parsed_actions):
                a_var = smt_ast.Bool(f"__act_{a_idx}_t{t}", ctx=ctx)
                step_acts.append((aname, a_var))

                conds: List[smt_ast.BoolExpr] = [comp_t.compile_bool(p) for p in pre_list]
                for target_var, rhs_str in eff_dict.items():
                    lhs_spec = smap_next[target_var]
                    if lhs_spec.kind == "enum" and lhs_spec.enum_to_idx and rhs_str in lhs_spec.enum_to_idx:
                        rhs_val: Any = IntVal(lhs_spec.enum_to_idx[rhs_str], width=int_width, ctx=ctx)
                    else:
                        rhs_val = comp_t.compile(rhs_str)
                        if lhs_spec.kind == "enum" and isinstance(rhs_val, str):
                            if not lhs_spec.enum_to_idx or rhs_val not in lhs_spec.enum_to_idx:
                                raise ExprParseError(f"Unknown enum value {rhs_val!r} for {target_var!r}")
                            rhs_val = IntVal(lhs_spec.enum_to_idx[rhs_val], width=int_width, ctx=ctx)
                    l_pair, r_pair = _coerce_numeric_pair(lhs_spec.expr, rhs_val, ctx, int_width)
                    if lhs_spec.kind == "bool":
                        conds.append(smt_ast.BoolEq(_to_bool(l_pair, ctx), _to_bool(r_pair, ctx)))
                    else:
                        conds.append(_to_bool(l_pair == r_pair, ctx))

                if conds:
                    solver.add(smt_ast.Implies(a_var, smt_ast.And(*conds, ctx=ctx), ctx=ctx))

            act_bools = [av for _, av in step_acts]
            if not act_bools and k > 0:
                # Impossible step with no actions
                solver.add(smt_ast.BoolVal(False, ctx=ctx))
            elif act_bools:
                if not allow_parallel:
                    solver.add(_cardinality_clauses(act_bools, 1, "exactly", ctx))
                else:
                    # Require at least one action per step and forbid write-write conflicts on the same step
                    solver.add(smt_ast.Or(*act_bools, ctx=ctx))
                    for var_name in orig_names:
                        writers = [
                            step_acts[i][1]
                            for i, (_, _, eff_dict) in enumerate(parsed_actions)
                            if var_name in eff_dict
                        ]
                        if len(writers) > 1:
                            solver.add(_cardinality_clauses(writers, 1, "at_most", ctx))

            # Frame axioms: untouched variables preserve their values from step t to t+1
            for var_name in orig_names:
                writers = [
                    step_acts[i][1]
                    for i, (_, _, eff_dict) in enumerate(parsed_actions)
                    if var_name in eff_dict
                ]
                eq_expr = (
                    smt_ast.BoolEq(smap_next[var_name].expr, smap_t[var_name].expr)
                    if smap_t[var_name].kind == "bool"
                    else _to_bool(smap_next[var_name].expr == smap_t[var_name].expr, ctx)
                )
                if not writers:
                    solver.add(eq_expr)
                else:
                    no_writer = smt_ast.And(*[smt_ast.Not(w, ctx=ctx) for w in writers], ctx=ctx)
                    solver.add(smt_ast.Implies(no_writer, eq_expr, ctx=ctx))

            act_vars_by_step.append(step_acts)

        # Target condition at step k
        comp_k = step_compilers[k]
        if mode_norm == "reach":
            goals = [str(g) for g in goal] if isinstance(goal, list) else [str(goal)]
            for g in goals:
                solver.add(comp_k.compile_bool(g))
        else:
            # verify_safety: look for violation of invariants OR reachability of explicit bad_state `goal`
            bad_clauses: List[smt_ast.BoolExpr] = []
            if goal:
                bad_list = [str(g) for g in goal] if isinstance(goal, list) else [str(goal)]
                bad_clauses.append(smt_ast.And(*[comp_k.compile_bool(g) for g in bad_list], ctx=ctx))
            if inv_list:
                bad_clauses.extend(smt_ast.Not(comp_k.compile_bool(inv_expr), ctx=ctx) for inv_expr in inv_list)
            solver.add(smt_ast.Or(*bad_clauses, ctx=ctx))

        rem = max(0.2, deadline - time.perf_counter())
        res = solver.check(threads=threads, max_conflicts=max_conflicts, timeout_sec=rem, backend=backend)
        total_conflicts += res.conflicts
        last_backend = res.backend or last_backend

        if res.is_sat():
            model = solver.model()
            trace: List[Dict[str, Any]] = []
            prev_state: Optional[Dict[str, Any]] = None
            for t in range(k + 1):
                cur_state = _extract_step_state(model, step_maps[t], orig_names, int_width)
                chosen: List[str] = []
                if t > 0:
                    chosen = [aname for aname, avar in act_vars_by_step[t - 1] if bool(model.eval(avar))]
                changed = (
                    {name: val for name, val in cur_state.items() if prev_state is not None and prev_state[name] != val}
                    if prev_state is not None
                    else cur_state
                )
                entry: Dict[str, Any] = {"step": t}
                if t > 0:
                    entry["actions"] = chosen
                    entry["changed"] = changed
                entry["state"] = cur_state
                trace.append(entry)
                prev_state = cur_state

            return {
                "status": "PLAN_FOUND" if mode_norm == "reach" else "VIOLATION_FOUND",
                "mode": mode_norm,
                "steps": k,
                "plan": [e.get("actions", []) for e in trace[1:]],
                "trace": trace,
                "backend": last_backend,
                "conflicts": total_conflicts,
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if not res.is_unsat():
            return {
                "status": "UNKNOWN",
                "mode": mode_norm,
                "checked_up_to_steps": max(0, k - 1),
                "backend": last_backend,
                "conflicts": total_conflicts,
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": res.error,
            }

    return {
        "status": "NO_PLAN" if mode_norm == "reach" else "SAFE_BOUNDED",
        "mode": mode_norm,
        "checked_up_to_steps": horizon_cap,
        "backend": last_backend or discover_backends()["default"],
        "conflicts": total_conflicts,
        "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
