"""High-level CDCL/SMT constraint solver (`solve_constraints`)."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from argent.solver.backend import discover_backends, solve_cnf
from argent.solver.expr_parser import ExprCompiler, ExprParseError, VarSpec, _cardinality_clauses
from argent.solver.smt import ast as smt_ast
from argent.solver.smt.context import SMTContext, Solver
from argent.solver.smt.int_theory import Int, IntExpr, IntVal
from argent.solver.smt.smtlib2 import SmtLibSolver


def _compute_int_width(variables: Sequence[Dict[str, Any]], extra_values: Sequence[int] = ()) -> int:
    """Choose a compact signed bit-width covering all declared integer bounds with headroom."""
    max_mag = 16
    explicit_width = 0
    for v in variables:
        kind = str(v.get("type", "bool")).strip().lower()
        if kind == "int":
            w = v.get("width")
            if isinstance(w, int) and w > 0:
                explicit_width = max(explicit_width, min(w, 64))
            for key in ("min", "max"):
                val = v.get(key)
                if isinstance(val, int) and not isinstance(val, bool):
                    max_mag = max(max_mag, abs(val))
        elif kind == "enum":
            vals = v.get("values") or []
            max_mag = max(max_mag, len(vals))
    for val in extra_values:
        if isinstance(val, int) and not isinstance(val, bool):
            max_mag = max(max_mag, abs(val))

    if explicit_width:
        return explicit_width
    # Leave headroom for linear combinations / products before triggering overflow CEGAR
    needed_bits = max_mag.bit_length() + 4  # +1 sign, +3 arithmetic headroom
    for bucket in (8, 12, 16, 20, 24, 32, 48, 64):
        if needed_bits <= bucket:
            return bucket
    return 64


def _decode_signed(raw_unsigned: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    if raw_unsigned >= sign_bit:
        return raw_unsigned - (1 << width)
    return raw_unsigned


def _extract_model(model: Any, vars_map: Dict[str, VarSpec]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, spec in vars_map.items():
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


def _normalize_hard(hard: Sequence[Any]) -> List[Tuple[str, str]]:
    """Return [(label, expr_str), ...] for hard constraints."""
    items: List[Tuple[str, str]] = []
    for i, entry in enumerate(hard):
        if isinstance(entry, str):
            items.append((f"c{i}", entry))
        elif isinstance(entry, dict):
            expr = str(entry.get("expr") or entry.get("constraint") or "").strip()
            label = str(entry.get("name") or entry.get("id") or f"c{i}")
            if not expr:
                raise ExprParseError(f"Hard constraint at index {i} is missing 'expr'.")
            items.append((label, expr))
        else:
            raise ExprParseError(f"Unsupported hard constraint entry at index {i}: {type(entry).__name__}")
    return items


def _build_env(
    ctx: SMTContext,
    variables: Sequence[Dict[str, Any]],
    int_width: int,
) -> Tuple[Dict[str, VarSpec], List[smt_ast.BoolExpr]]:
    vars_map: Dict[str, VarSpec] = {}
    domain_clauses: List[smt_ast.BoolExpr] = []

    for entry in variables:
        if not isinstance(entry, dict) or not entry.get("name"):
            raise ExprParseError("Each variable must be an object with 'name'.")
        name = str(entry["name"]).strip()
        if not name.isidentifier():
            raise ExprParseError(f"Variable name must be a valid identifier, got {name!r}")
        if name in vars_map:
            raise ExprParseError(f"Duplicate variable name: {name!r}")

        kind = str(entry.get("type", "bool")).strip().lower()
        if kind in ("bool", "boolean"):
            expr = smt_ast.Bool(name, ctx=ctx)
            vars_map[name] = VarSpec(name=name, kind="bool", expr=expr, width=1)
        elif kind in ("int", "integer"):
            expr = Int(name, width=int_width, ctx=ctx)
            min_v = entry.get("min")
            max_v = entry.get("max")
            if min_v is not None and max_v is not None and int(min_v) > int(max_v):
                raise ExprParseError(f"Variable {name!r} has min ({min_v}) > max ({max_v})")
            if min_v is not None:
                domain_clauses.append(expr >= int(min_v))
            if max_v is not None:
                domain_clauses.append(expr <= int(max_v))
            vars_map[name] = VarSpec(
                name=name,
                kind="int",
                expr=expr,
                width=int_width,
                min_val=int(min_v) if min_v is not None else None,
                max_val=int(max_v) if max_v is not None else None,
            )
        elif kind in ("bv", "bitvec"):
            w = int(entry.get("width", 8))
            if w <= 0 or w > 64:
                raise ExprParseError(f"BitVec {name!r} width must be in 1..64, got {w}")
            expr = smt_ast.BitVec(name, w, ctx=ctx)
            vars_map[name] = VarSpec(name=name, kind="bv", expr=expr, width=w)
        elif kind == "enum":
            vals = [str(v) for v in (entry.get("values") or [])]
            if not vals:
                raise ExprParseError(f"Enum variable {name!r} requires a non-empty 'values' list")
            expr = Int(name, width=int_width, ctx=ctx)
            domain_clauses.append(expr >= 0)
            domain_clauses.append(expr <= len(vals) - 1)
            vars_map[name] = VarSpec(
                name=name,
                kind="enum",
                expr=expr,
                width=int_width,
                min_val=0,
                max_val=len(vals) - 1,
                enum_values=vals,
                enum_to_idx={v: i for i, v in enumerate(vals)},
            )
        else:
            raise ExprParseError(f"Unknown variable type {kind!r} for {name!r}")

    return vars_map, domain_clauses


def _solve_raw_dimacs(dimacs_text: str, threads: int, max_conflicts: int, timeout_sec: float, backend: str) -> Dict[str, Any]:
    num_vars = 0
    declared_clauses = 0
    clauses: List[List[int]] = []
    cur: List[int] = []
    for raw_line in dimacs_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("c") or line.startswith("%"):
            continue
        if line.startswith("p"):
            parts = line.split()
            if len(parts) >= 4 and parts[1] == "cnf":
                num_vars = int(parts[2])
                declared_clauses = int(parts[3])
            continue
        for tok in line.split():
            lit = int(tok)
            if lit == 0:
                clauses.append(cur)
                cur = []
            else:
                num_vars = max(num_vars, abs(lit))
                cur.append(lit)
    if cur:
        clauses.append(cur)

    res = solve_cnf(
        num_vars=max(num_vars, 1),
        clauses=clauses,
        threads=threads,
        max_conflicts=max_conflicts,
        timeout_sec=timeout_sec,
        backend=backend,
    )
    out: Dict[str, Any] = {
        "status": res.status,
        "backend": res.backend,
        "conflicts": res.conflicts,
        "time_ms": round(res.time_s * 1000.0, 2),
        "vars": num_vars,
        "clauses": len(clauses) if not declared_clauses else max(len(clauses), declared_clauses),
    }
    if res.status == "SAT":
        out["model"] = {str(v): (res.model[v] == 1) for v in range(1, min(num_vars + 1, len(res.model)))}
    if res.error:
        out["error"] = res.error
    return out


def _solve_raw_smtlib2(
    smt2_text: str,
    threads: int,
    max_conflicts: int,
    timeout_sec: float,
    backend: str,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    slib = SmtLibSolver(threads=threads, int_width=16)
    slib._backend = backend
    slib._max_conflicts = max_conflicts
    slib._timeout_sec = timeout_sec
    slib.run(smt2_text)
    if slib.last_result is None:
        slib._check()
    res = slib.last_result
    out: Dict[str, Any] = {
        "status": res.status,
        "backend": getattr(res, "backend", "") or backend,
        "conflicts": res.conflicts,
        "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "vars": slib.ctx.num_vars,
        "clauses": len(slib.ctx._clauses),
    }
    if res.is_sat():
        model = slib._model()
        vals: Dict[str, Any] = {}
        for name, sym in slib.vars.items():
            try:
                raw = model.eval(sym)
                if isinstance(sym, IntExpr):
                    vals[name] = _decode_signed(int(raw), sym.width)
                elif isinstance(sym, smt_ast.BitVecExpr):
                    vals[name] = int(raw)
                else:
                    vals[name] = bool(raw)
            except Exception:
                continue
        out["model"] = vals
    if getattr(res, "error", ""):
        out["error"] = res.error
    return out


def _find_unsat_core(
    variables: Sequence[Dict[str, Any]],
    hard_items: List[Tuple[str, str]],
    int_width: int,
    threads: int,
    max_conflicts: int,
    timeout_sec: float,
    backend: str,
) -> List[Dict[str, str]]:
    """Deletion-based minimal UNSAT core over named hard constraints with a tight time budget."""
    if not hard_items:
        return []
    if len(hard_items) == 1:
        return [{"name": hard_items[0][0], "expr": hard_items[0][1]}]

    deadline = time.perf_counter() + min(timeout_sec, 6.0)
    active = list(range(len(hard_items)))

    def _is_unsat(indices: Sequence[int]) -> bool:
        ctx = SMTContext()
        vars_map, domain_clauses = _build_env(ctx, variables, int_width)
        comp = ExprCompiler(ctx, vars_map, int_width)
        solver = Solver(ctx=ctx, threads=threads)
        for dc in domain_clauses:
            solver.add(dc)
        for idx in indices:
            solver.add(comp.compile_bool(hard_items[idx][1]))
        rem = max(0.2, deadline - time.perf_counter())
        res = solver.check(threads=threads, max_conflicts=min(max_conflicts, 50000), timeout_sec=rem, backend=backend)
        return res.is_unsat()

    for pos in range(len(hard_items)):
        if time.perf_counter() >= deadline or len(active) <= 1:
            break
        trial = [x for x in active if x != pos]
        if _is_unsat(trial):
            active = trial

    return [{"name": hard_items[i][0], "expr": hard_items[i][1]} for i in active]


def _blocking_clause(vars_map: Dict[str, VarSpec], decoded: Dict[str, Any], ctx: SMTContext, int_width: int) -> smt_ast.BoolExpr:
    diffs: List[smt_ast.BoolExpr] = []
    for name, spec in vars_map.items():
        val = decoded[name]
        if spec.kind == "bool":
            diffs.append(smt_ast.Not(spec.expr, ctx=ctx) if val else spec.expr)
        elif spec.kind == "int":
            diffs.append(spec.expr != IntVal(int(val), width=int_width, ctx=ctx))
        elif spec.kind == "bv":
            diffs.append(spec.expr != smt_ast.BitVecVal(int(val), spec.width, ctx=ctx))
        elif spec.kind == "enum" and spec.enum_to_idx:
            idx = spec.enum_to_idx[val]
            diffs.append(spec.expr != IntVal(idx, width=int_width, ctx=ctx))
    return smt_ast.Or(*diffs, ctx=ctx) if diffs else smt_ast.BoolVal(False, ctx=ctx)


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
    max_conflicts: int = 300000,
    timeout_sec: float = 15.0,
    threads: int = 4,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Solve SAT/SMT constraints, prove invariants, optimize objectives, or extract UNSAT cores."""
    fmt = (format or "dsl").strip().lower()
    if fmt == "dimacs":
        if not raw_input:
            raise ExprParseError("format='dimacs' requires 'raw_input'.")
        return _solve_raw_dimacs(raw_input, threads, max_conflicts, timeout_sec, backend)
    if fmt == "smtlib2":
        if not raw_input:
            raise ExprParseError("format='smtlib2' requires 'raw_input'.")
        return _solve_raw_smtlib2(raw_input, threads, max_conflicts, timeout_sec, backend)
    if fmt != "dsl":
        raise ExprParseError(f"Unknown format {format!r}; expected 'dsl', 'smtlib2', or 'dimacs'.")

    var_list = list(variables or [])
    hard_items = _normalize_hard(hard or [])
    mode_norm = (mode or "satisfy").strip().lower()
    if mode_norm not in ("satisfy", "prove", "optimize", "enumerate"):
        raise ExprParseError(f"Unknown mode {mode!r}; expected 'satisfy', 'prove', 'optimize', or 'enumerate'.")

    # Scan integer literals in hard / target / objective so auto int_width fits constants too.
    literal_scan_texts = [expr for _, expr in hard_items]
    if target:
        literal_scan_texts.append(target)
    if objective and objective.get("expr"):
        literal_scan_texts.append(str(objective["expr"]))
    lit_vals = [int(m.group(0)) for txt in literal_scan_texts for m in re.finditer(r"(?<![A-Za-z0-9_])[-+]?\d+", txt)]
    for s_item in (soft or []):
        lit_vals.append(abs(int(s_item.get("weight", 1))) * max(1, len(soft or [])))
    int_width = _compute_int_width(var_list, lit_vals)

    ctx = SMTContext()
    vars_map, domain_clauses = _build_env(ctx, var_list, int_width)
    comp = ExprCompiler(ctx, vars_map, int_width)
    solver = Solver(ctx=ctx, threads=threads)
    for dc in domain_clauses:
        solver.add(dc)
    for _lbl, expr in hard_items:
        solver.add(comp.compile_bool(expr))

    t_start = time.perf_counter()

    if mode_norm == "satisfy":
        res = solver.check(threads=threads, max_conflicts=max_conflicts, timeout_sec=timeout_sec, backend=backend)
        out: Dict[str, Any] = {
            "status": res.status,
            "mode": "satisfy",
            "backend": res.backend,
            "conflicts": res.conflicts,
            "time_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            "vars": ctx.num_vars,
            "clauses": len(ctx._clauses),
        }
        if res.is_sat():
            out["model"] = _extract_model(solver.model(), vars_map)
        elif res.is_unsat() and hard_items:
            out["unsat_core"] = _find_unsat_core(
                var_list, hard_items, int_width, threads, max_conflicts, timeout_sec, backend
            )
        if res.error:
            out["error"] = res.error
        return out

    if mode_norm == "prove":
        if not target or not str(target).strip():
            raise ExprParseError("mode='prove' requires 'target' invariant expression.")
        target_expr = comp.compile_bool(str(target))

        # Check vacuous truth first when hard assumptions exist so contradictory premises are surfaced.
        if hard_items:
            solver.push()
            prem_res = solver.check(
                threads=threads,
                max_conflicts=max_conflicts,
                timeout_sec=max(1.0, timeout_sec * 0.4),
                backend=backend,
            )
            solver.pop()
            if prem_res.is_unsat():
                return {
                    "status": "VACUOUS_UNSAT",
                    "mode": "prove",
                    "proved": False,
                    "note": "Hard premises are self-contradictory, so the invariant holds vacuously.",
                    "unsat_core": _find_unsat_core(
                        var_list, hard_items, int_width, threads, max_conflicts, timeout_sec, backend
                    ),
                    "backend": prem_res.backend,
                    "conflicts": prem_res.conflicts,
                    "time_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                }

        solver.add(smt_ast.Not(target_expr, ctx=ctx))
        res = solver.check(threads=threads, max_conflicts=max_conflicts, timeout_sec=timeout_sec, backend=backend)
        out = {
            "status": "PROVED" if res.is_unsat() else ("COUNTEREXAMPLE" if res.is_sat() else res.status),
            "mode": "prove",
            "proved": res.is_unsat(),
            "backend": res.backend,
            "conflicts": res.conflicts,
            "time_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            "vars": ctx.num_vars,
            "clauses": len(ctx._clauses),
        }
        if res.is_sat():
            out["counterexample"] = _extract_model(solver.model(), vars_map)
        if res.error:
            out["error"] = res.error
        return out

    if mode_norm == "enumerate":
        limit = max(1, min(int(max_solutions), 50))
        solutions: List[Dict[str, Any]] = []
        total_conflicts = 0
        last_status = "SAT"
        last_backend = ""
        deadline = t_start + timeout_sec
        while len(solutions) < limit:
            rem = max(0.2, deadline - time.perf_counter())
            res = solver.check(threads=threads, max_conflicts=max_conflicts, timeout_sec=rem, backend=backend)
            total_conflicts += res.conflicts
            last_backend = res.backend or last_backend
            if not res.is_sat():
                last_status = res.status
                break
            decoded = _extract_model(solver.model(), vars_map)
            solutions.append(decoded)
            solver.add(_blocking_clause(vars_map, decoded, ctx, int_width))
            if time.perf_counter() >= deadline:
                last_status = "UNKNOWN"
                break
        if solutions:
            status_out = "SAT"
            exhausted = last_status == "UNSAT"
        elif last_status == "UNSAT":
            status_out = "UNSAT"
            exhausted = True
        else:
            status_out = "UNKNOWN"
            exhausted = False
        return {
            "status": status_out,
            "mode": "enumerate",
            "count": len(solutions),
            "exhausted": exhausted,
            "solutions": solutions,
            "backend": last_backend or discover_backends()["default"],
            "conflicts": total_conflicts,
            "time_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }

    # mode == "optimize"
    obj_terms: List[Any] = []
    direction = "min"
    if objective and objective.get("expr"):
        direction = str(objective.get("direction", "min")).strip().lower()
        if direction not in ("min", "max", "minimize", "maximize"):
            raise ExprParseError("objective.direction must be 'min' or 'max'.")
        direction = "min" if direction.startswith("min") else "max"
        raw_obj = comp.compile(str(objective["expr"]))
        if isinstance(raw_obj, int) and not isinstance(raw_obj, bool):
            raw_obj = IntVal(raw_obj, width=int_width, ctx=ctx)
        obj_terms.append((raw_obj, 1 if direction == "min" else -1))

    soft_entries = list(soft or [])
    soft_compiled: List[Tuple[str, smt_ast.BoolExpr, int]] = []
    for i, s_item in enumerate(soft_entries):
        s_expr = comp.compile_bool(str(s_item["expr"]))
        weight = int(s_item.get("weight", 1))
        name = str(s_item.get("name") or f"soft_{i}")
        soft_compiled.append((name, s_expr, weight))

    if not obj_terms and not soft_compiled:
        raise ExprParseError("mode='optimize' requires 'objective' or 'soft' constraints.")

    # Build total score to MINIMIZE (for soft constraints, penalize violation by weight).
    if obj_terms and not soft_compiled:
        target_expr = obj_terms[0][0]
        minimize = (direction == "min")
        eval_fn = lambda m: (
            _decode_signed(int(m.eval(target_expr)), target_expr.width)
            if isinstance(target_expr, IntExpr)
            else int(m.eval(target_expr))
        )
    else:
        one = IntVal(1, width=int_width, ctx=ctx)
        zero = IntVal(0, width=int_width, ctx=ctx)
        penalty_acc: Any = IntVal(0, width=int_width, ctx=ctx)
        for _name, s_expr, w in soft_compiled:
            penalty_acc = penalty_acc + smt_ast.ITE(s_expr, zero, IntVal(w, width=int_width, ctx=ctx))
        if obj_terms:
            base_obj, sign = obj_terms[0]
            base_int = base_obj if isinstance(base_obj, IntExpr) else IntVal(0, width=int_width, ctx=ctx)
            total_obj = (base_int + penalty_acc) if sign > 0 else (-base_int + penalty_acc)
        else:
            total_obj = penalty_acc
        target_expr = total_obj
        minimize = True
        eval_fn = lambda m: _decode_signed(int(m.eval(target_expr)), int_width)

    # Phase 1: check baseline SAT
    deadline = t_start + timeout_sec
    res = solver.check(threads=threads, max_conflicts=max_conflicts, timeout_sec=timeout_sec, backend=backend)
    total_conflicts = res.conflicts
    if res.is_unsat():
        return {
            "status": "UNSAT",
            "mode": "optimize",
            "backend": res.backend,
            "conflicts": total_conflicts,
            "time_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            "unsat_core": _find_unsat_core(var_list, hard_items, int_width, threads, max_conflicts, timeout_sec, backend),
        }
    if not res.is_sat():
        return {
            "status": res.status,
            "mode": "optimize",
            "backend": res.backend,
            "conflicts": total_conflicts,
            "time_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }

    best_model_raw = solver.model()
    best_decoded = _extract_model(best_model_raw, vars_map)
    best_val = eval_fn(best_model_raw)

    # Phase 2: iterative tightening with binary bracketing
    max_bound = (1 << (int_width - 2)) - 1 if isinstance(target_expr, IntExpr) else ((1 << target_expr.width) - 1)
    min_bound = -(1 << (int_width - 2)) if isinstance(target_expr, IntExpr) else 0

    if minimize:
        hi = best_val
        lo = min_bound
        step = 1
        # Quick exponential probe downward to avoid huge binary search range when optimum is near best_val
        while lo < hi and time.perf_counter() < deadline:
            probe = max(lo, hi - step)
            solver.push()
            cond = (
                (target_expr <= IntVal(probe, width=target_expr.width, ctx=ctx))
                if isinstance(target_expr, IntExpr)
                else smt_ast.ULE(target_expr, smt_ast.BitVecVal(probe, target_expr.width, ctx=ctx))
            )
            solver.add(cond)
            rem = max(0.2, deadline - time.perf_counter())
            r2 = solver.check(threads=threads, max_conflicts=max_conflicts, timeout_sec=rem, backend=backend)
            total_conflicts += r2.conflicts
            if r2.is_sat():
                m2 = solver.model()
                best_val = eval_fn(m2)
                best_decoded = _extract_model(m2, vars_map)
                hi = best_val
                solver.pop()
                if best_val <= lo:
                    break
                step *= 2
            elif r2.is_unsat():
                lo = probe + 1
                solver.pop()
                break
            else:
                solver.pop()
                break

        while lo < hi and time.perf_counter() < deadline:
            mid = lo + (hi - lo) // 2
            solver.push()
            cond = (
                (target_expr <= IntVal(mid, width=target_expr.width, ctx=ctx))
                if isinstance(target_expr, IntExpr)
                else smt_ast.ULE(target_expr, smt_ast.BitVecVal(mid, target_expr.width, ctx=ctx))
            )
            solver.add(cond)
            rem = max(0.2, deadline - time.perf_counter())
            r2 = solver.check(threads=threads, max_conflicts=max_conflicts, timeout_sec=rem, backend=backend)
            total_conflicts += r2.conflicts
            if r2.is_sat():
                m2 = solver.model()
                best_val = eval_fn(m2)
                best_decoded = _extract_model(m2, vars_map)
                hi = best_val
                solver.pop()
            elif r2.is_unsat():
                solver.pop()
                lo = mid + 1
            else:
                solver.pop()
                break
    else:
        lo = best_val
        hi = max_bound
        step = 1
        while lo < hi and time.perf_counter() < deadline:
            probe = min(hi, lo + step)
            solver.push()
            cond = (
                (target_expr >= IntVal(probe, width=target_expr.width, ctx=ctx))
                if isinstance(target_expr, IntExpr)
                else smt_ast.UGE(target_expr, smt_ast.BitVecVal(probe, target_expr.width, ctx=ctx))
            )
            solver.add(cond)
            rem = max(0.2, deadline - time.perf_counter())
            r2 = solver.check(threads=threads, max_conflicts=max_conflicts, timeout_sec=rem, backend=backend)
            total_conflicts += r2.conflicts
            if r2.is_sat():
                m2 = solver.model()
                best_val = eval_fn(m2)
                best_decoded = _extract_model(m2, vars_map)
                lo = best_val
                solver.pop()
                if best_val >= hi:
                    break
                step *= 2
            elif r2.is_unsat():
                hi = probe - 1
                solver.pop()
                break
            else:
                solver.pop()
                break

        while lo < hi and time.perf_counter() < deadline:
            mid = lo + (hi - lo + 1) // 2
            solver.push()
            cond = (
                (target_expr >= IntVal(mid, width=target_expr.width, ctx=ctx))
                if isinstance(target_expr, IntExpr)
                else smt_ast.UGE(target_expr, smt_ast.BitVecVal(mid, target_expr.width, ctx=ctx))
            )
            solver.add(cond)
            rem = max(0.2, deadline - time.perf_counter())
            r2 = solver.check(threads=threads, max_conflicts=max_conflicts, timeout_sec=rem, backend=backend)
            total_conflicts += r2.conflicts
            if r2.is_sat():
                m2 = solver.model()
                best_val = eval_fn(m2)
                best_decoded = _extract_model(m2, vars_map)
                lo = best_val
                solver.pop()
            elif r2.is_unsat():
                solver.pop()
                hi = mid - 1
            else:
                solver.pop()
                break

    out = {
        "status": "OPTIMAL" if lo >= hi else "SAT_SUBOPTIMAL",
        "mode": "optimize",
        "best_value": best_val,
        "model": best_decoded,
        "backend": res.backend,
        "conflicts": total_conflicts,
        "time_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
    }
    if soft_compiled:
        out["soft_total_penalty"] = best_val
    return out
