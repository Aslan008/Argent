"""argent/tools/solver_tools.py — Optional on-demand CDCL/SMT tools for Argent."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from argent.solver.constraints import solve_constraints as _solve_constraints_impl
from argent.solver.expr_parser import ExprParseError
from argent.solver.planner import solve_plan as _solve_plan_impl


def _format_result(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def solve_constraints(
    variables: Optional[List[Dict[str, Any]]] = None,
    hard: Optional[List[Any]] = None,
    mode: str = "satisfy",
    target: Optional[str] = None,
    soft: Optional[List[Dict[str, Any]]] = None,
    objective: Optional[Dict[str, Any]] = None,
    max_solutions: int = 5,
    raw_input: Optional[str] = None,
    format: str = "dsl",
    timeout_sec: float = 15.0,
) -> str:
    """Solve SAT/SMT constraints, prove invariants, optimize objectives, or extract UNSAT cores."""
    try:
        res = _solve_constraints_impl(
            variables=variables,
            hard=hard,
            mode=mode,
            target=target,
            soft=soft,
            objective=objective,
            max_solutions=max_solutions,
            raw_input=raw_input,
            format=format,
            timeout_sec=float(timeout_sec),
        )
        return _format_result(res)
    except (ExprParseError, ValueError, TypeError, ZeroDivisionError) as exc:
        return _format_result({"status": "ERROR", "error": str(exc)})
    except Exception as exc:
        return _format_result({"status": "ERROR", "error": f"Solver failure: {exc}"})


def solve_plan(
    state_vars: List[Dict[str, Any]],
    init: Any,
    actions: List[Dict[str, Any]],
    goal: Optional[Any] = None,
    invariants: Optional[List[str]] = None,
    mode: str = "reach",
    max_steps: int = 12,
    allow_parallel: bool = False,
    timeout_sec: float = 15.0,
) -> str:
    """Synthesize a shortest action plan or verify bounded state-machine safety."""
    try:
        res = _solve_plan_impl(
            state_vars=state_vars,
            init=init,
            actions=actions,
            goal=goal,
            invariants=invariants,
            mode=mode,
            max_steps=int(max_steps),
            allow_parallel=bool(allow_parallel),
            timeout_sec=float(timeout_sec),
        )
        return _format_result(res)
    except (ExprParseError, ValueError, TypeError, ZeroDivisionError) as exc:
        return _format_result({"status": "ERROR", "error": str(exc)})
    except Exception as exc:
        return _format_result({"status": "ERROR", "error": f"Planner failure: {exc}"})
