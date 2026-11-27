"""Tests for optional CDCL/SMT solver tools (`solve_constraints`, `solve_plan`) and gateway loading."""

import json
import pytest

from argent.solver.backend import discover_backends, solve_cnf
from argent.solver.constraints import solve_constraints as solve_constraints_raw
from argent.solver.planner import solve_plan as solve_plan_raw
from argent.solver.py_cdcl import solve_cnf_python
from argent.tools import schemas as S
from argent.tools.solver_tools import solve_constraints, solve_plan


class TestPurePythonCDCL:
    """Blind-spot and edge-case checks for the portable pure-Python CDCL fallback."""

    @pytest.mark.parametrize(
        "num_vars,clauses,expected",
        [
            (1, [], "SAT"),
            (1, [[]], "UNSAT"),
            (2, [[1, -1]], "SAT"),  # tautology
            (2, [[1, 1], [-1]], "UNSAT"),  # duplicate literals conflicting with unit
            (3, [[1, 2], [-1, 3], [-2, 3], [-3]], "UNSAT"),  # PHP-like chain
            (4, [[1, 2, 3], [-1, 4], [-2, -4], [3, -4], [-3, 1]], "SAT"),
        ],
    )
    def test_edge_cases(self, num_vars, clauses, expected):
        res = solve_cnf_python(num_vars, clauses)
        assert res.status == expected
        if expected == "SAT":
            # Verify every clause is actually satisfied by the returned model
            for cl in clauses:
                assert any(
                    (res.model[abs(lit)] == 1 if lit > 0 else res.model[abs(lit)] == -1)
                    for lit in cl
                ), f"Clause {cl} violated by model {res.model}"

    def test_pigeonhole_3_into_2_is_unsat(self):
        # 3 pigeons in 2 holes: p_{i,h} -> var i*2 + h + 1
        clauses = []
        for i in range(3):
            clauses.append([i * 2 + 1, i * 2 + 2])
        for h in range(2):
            for i in range(3):
                for j in range(i + 1, 3):
                    clauses.append([-(i * 2 + h + 1), -(j * 2 + h + 1)])
        res = solve_cnf_python(6, clauses)
        assert res.status == "UNSAT"

    def test_max_conflicts_limit_triggers_unknown(self):
        # 4 pigeons into 3 holes takes > 2 conflicts
        clauses = []
        for i in range(4):
            clauses.append([i * 3 + 1, i * 3 + 2, i * 3 + 3])
        for h in range(3):
            for i in range(4):
                for j in range(i + 1, 4):
                    clauses.append([-(i * 3 + h + 1), -(j * 3 + h + 1)])
        res = solve_cnf_python(12, clauses, max_conflicts=2)
        assert res.status == "UNKNOWN"


class TestBackendParity:
    def test_cli_and_python_backends_agree_if_cli_present(self):
        info = discover_backends()
        clauses = [[1, 2], [-1, 3], [-2, -3], [1, 3]]
        py_res = solve_cnf(3, clauses, backend="python")
        assert py_res.status == "SAT"
        assert py_res.backend == "python_cdcl"
        if info["cli_binary"]:
            cli_res = solve_cnf(3, clauses, backend="cli")
            assert cli_res.status == "SAT"
            assert cli_res.backend == "cli_cdcl"

    def test_differential_fuzz_python_vs_cli_cdcl(self):
        import random

        info = discover_backends()
        if not info["cli_binary"]:
            pytest.skip("cli sat_solver binary not present")

        rng = random.Random(42)
        for _ in range(40):
            nvars = rng.randint(4, 14)
            nclauses = rng.randint(8, nvars * 5)
            clauses = []
            for _c in range(nclauses):
                k = rng.randint(2, 3)
                vars_chosen = rng.sample(range(1, nvars + 1), k)
                clauses.append([v if rng.random() < 0.5 else -v for v in vars_chosen])

            py_res = solve_cnf(nvars, clauses, backend="python", timeout_sec=5.0)
            cli_res = solve_cnf(nvars, clauses, backend="cli", timeout_sec=5.0)
            assert py_res.status in ("SAT", "UNSAT")
            assert cli_res.status == py_res.status
            if py_res.status == "SAT":
                for cl in clauses:
                    assert any((py_res.model[abs(l)] == (1 if l > 0 else -1)) for l in cl)
                    assert any((cli_res.model[abs(l)] == (1 if l > 0 else -1)) for l in cl)


class TestSolveConstraints:
    @pytest.mark.parametrize("backend", ["auto", "python"])
    def test_satisfy_distinct_and_cardinality(self, backend):
        res = solve_constraints_raw(
            variables=[
                {"name": "a", "type": "int", "min": 1, "max": 3},
                {"name": "b", "type": "int", "min": 1, "max": 3},
                {"name": "c", "type": "int", "min": 1, "max": 3},
                {"name": "flag", "type": "bool"},
            ],
            hard=[
                "distinct(a, b, c)",
                "a < b",
                "implies(flag, c == 3)",
                "flag",
                "at_most_k(a == 1, b == 1, c == 1, 1)",
            ],
            backend=backend,
        )
        assert res["status"] == "SAT"
        assert res["model"] == {"a": 1, "b": 2, "c": 3, "flag": True}

    def test_unsat_core_localizes_contradiction(self):
        res = solve_constraints_raw(
            variables=[
                {"name": "x", "type": "int", "min": 0, "max": 20},
                {"name": "y", "type": "int", "min": 0, "max": 20},
            ],
            hard=[
                {"name": "min_sum", "expr": "x + y >= 15"},
                {"name": "cap_x", "expr": "x <= 5"},
                {"name": "cap_y", "expr": "y <= 8"},
                {"name": "unrelated", "expr": "x >= 0"},
            ],
            backend="python",
        )
        assert res["status"] == "UNSAT"
        core_names = {item["name"] for item in res["unsat_core"]}
        assert core_names == {"min_sum", "cap_x", "cap_y"}

    def test_prove_invariant_and_counterexample_and_vacuous_guard(self):
        # True invariant
        proved = solve_constraints_raw(
            variables=[
                {"name": "x", "type": "int", "min": 0, "max": 10},
                {"name": "y", "type": "int", "min": 0, "max": 10},
            ],
            hard=["x >= 3", "y == x + 2"],
            mode="prove",
            target="y >= 5",
            backend="python",
        )
        assert proved["status"] == "PROVED"
        assert proved["proved"] is True

        # False invariant -> counterexample
        cex = solve_constraints_raw(
            variables=[{"name": "x", "type": "int", "min": 0, "max": 10}],
            hard=["x >= 2"],
            mode="prove",
            target="x > 5",
            backend="python",
        )
        assert cex["status"] == "COUNTEREXAMPLE"
        assert cex["proved"] is False
        assert 2 <= cex["counterexample"]["x"] <= 5

        # Contradictory assumptions -> must not report PROVED silently
        vacuous = solve_constraints_raw(
            variables=[{"name": "x", "type": "int", "min": 0, "max": 10}],
            hard=["x > 7", "x < 3"],
            mode="prove",
            target="x == 999",
            backend="python",
        )
        assert vacuous["status"] == "VACUOUS_UNSAT"
        assert vacuous["proved"] is False

    def test_optimize_objective_and_soft_constraints(self):
        res = solve_constraints_raw(
            variables=[
                {"name": "x", "type": "int", "min": 1, "max": 10},
                {"name": "y", "type": "int", "min": 1, "max": 10},
            ],
            hard=["x + y >= 9"],
            mode="optimize",
            objective={"expr": "2 * x + 3 * y", "direction": "min"},
            backend="python",
        )
        assert res["status"] == "OPTIMAL"
        # Min of 2x + 3y with x+y >= 9 and x,y in 1..10 is x=8, y=1 -> 19
        assert res["best_value"] == 19
        assert res["model"]["x"] + res["model"]["y"] >= 9

        # Weighted soft constraints: only one of a/b can hold; keep higher-weight b
        soft_res = solve_constraints_raw(
            variables=[
                {"name": "a", "type": "bool"},
                {"name": "b", "type": "bool"},
            ],
            hard=["at_most_k([a, b], 1)"],
            mode="optimize",
            soft=[
                {"name": "prefer_a", "expr": "a", "weight": 2},
                {"name": "prefer_b", "expr": "b", "weight": 5},
            ],
            backend="python",
        )
        assert soft_res["status"] == "OPTIMAL"
        assert soft_res["soft_total_penalty"] == 2
        assert soft_res["model"] == {"a": False, "b": True}

    def test_error_handling_on_invalid_dsl_and_unreachable_plan(self):
        err_syntax = json.loads(
            solve_constraints(
                variables=[{"name": "a", "type": "bool"}, {"name": "b", "type": "bool"}],
                hard=["a => b"],
            )
        )
        assert err_syntax["status"] == "ERROR"
        assert "implies" in err_syntax["error"]

        err_enum = json.loads(
            solve_constraints(
                variables=[{"name": "s", "type": "enum", "values": ["open", "closed"]}],
                hard=["s == 'unknown_state'"],
            )
        )
        assert err_enum["status"] == "ERROR"

        no_plan = solve_plan_raw(
            state_vars=[{"name": "locked", "type": "bool"}, {"name": "done", "type": "bool"}],
            init={"locked": True, "done": False},
            goal="done",
            actions=[{"name": "finish", "pre": "not locked", "eff": {"done": "True"}}],
            max_steps=4,
            backend="python",
        )
        assert no_plan["status"] == "NO_PLAN"

    def test_enumerate_solutions(self):
        res = solve_constraints_raw(
            variables=[
                {"name": "a", "type": "bool"},
                {"name": "b", "type": "bool"},
                {"name": "c", "type": "bool"},
            ],
            hard=["exactly_k([a, b, c], 2)"],
            mode="enumerate",
            max_solutions=10,
            backend="python",
        )
        assert res["status"] == "SAT"
        assert res["count"] == 3
        assert res["exhausted"] is True

    def test_bitvec_and_smtlib2_and_dimacs(self):
        bv = json.loads(
            solve_constraints(
                variables=[
                    {"name": "a", "type": "bv", "width": 8},
                    {"name": "b", "type": "bv", "width": 8},
                ],
                hard=["(a ^ b) == 0xAA", "ult(a, 10)", "a > 5"],
            )
        )
        assert bv["status"] == "SAT"
        assert (bv["model"]["a"] ^ bv["model"]["b"]) == 0xAA

        smt2 = json.loads(
            solve_constraints(
                format="smtlib2",
                raw_input="(declare-const x (_ BitVec 8))\n(assert (= (bvadd x #x05) #x0c))\n(check-sat)\n",
            )
        )
        assert smt2["status"] == "SAT"
        assert smt2["model"]["x"] == 7

        dimacs = json.loads(
            solve_constraints(
                format="dimacs",
                raw_input="p cnf 2 2\n1 2 0\n-1 0\n",
            )
        )
        assert dimacs["status"] == "SAT"
        assert dimacs["model"] == {"1": False, "2": True}


class TestSolvePlan:
    def test_shortest_plan_with_enums_and_frame_axioms(self):
        res = solve_plan_raw(
            state_vars=[
                {"name": "db", "type": "enum", "values": ["down", "migrating", "ready"]},
                {"name": "app", "type": "enum", "values": ["stopped", "running"]},
                {"name": "version", "type": "int", "min": 1, "max": 2},
            ],
            init={"db": "down", "app": "stopped", "version": 1},
            goal="db == 'ready' and app == 'running' and version == 2",
            actions=[
                {"name": "start_migration", "pre": "db == 'down'", "eff": {"db": "migrating"}},
                {"name": "finish_migration", "pre": "db == 'migrating'", "eff": {"db": "ready", "version": "2"}},
                {"name": "start_app", "pre": "db == 'ready' and version == 2", "eff": {"app": "running"}},
            ],
            invariants=["implies(app == 'running', db == 'ready')"],
            max_steps=6,
            backend="python",
        )
        assert res["status"] == "PLAN_FOUND"
        assert res["steps"] == 3
        assert res["plan"] == [["start_migration"], ["finish_migration"], ["start_app"]]

    def test_verify_safety_finds_violation_trace(self):
        res = json.loads(
            solve_plan(
                state_vars=[
                    {"name": "locks", "type": "int", "min": 0, "max": 2},
                    {"name": "unsafe_write", "type": "bool"},
                ],
                init={"locks": 0, "unsafe_write": False},
                actions=[
                    {"name": "acquire", "pre": "locks < 2", "eff": {"locks": "locks + 1"}},
                    {"name": "write", "pre": "locks >= 1", "eff": {"unsafe_write": True}},
                ],
                invariants=["not unsafe_write"],
                mode="verify_safety",
                max_steps=4,
            )
        )
        assert res["status"] == "VIOLATION_FOUND"
        assert res["steps"] == 2
        assert res["plan"] == [["acquire"], ["write"]]

    def test_parallel_actions_forbid_write_conflict(self):
        res = solve_plan_raw(
            state_vars=[
                {"name": "a", "type": "bool"},
                {"name": "b", "type": "bool"},
            ],
            init={"a": False, "b": False},
            goal="a and b",
            actions=[
                {"name": "set_a", "eff": {"a": "True"}},
                {"name": "set_b", "eff": {"b": "True"}},
            ],
            allow_parallel=True,
            max_steps=3,
            backend="python",
        )
        assert res["status"] == "PLAN_FOUND"
        assert res["steps"] == 1
        assert set(res["plan"][0]) == {"set_a", "set_b"}


class TestGatewayIntegration:
    def test_solver_group_is_gated_behind_load_tools(self, monkeypatch):
        S.reset_opened_groups()
        monkeypatch.setattr(S, "gateway_enabled", lambda: True)
        before = {t["function"]["name"] for t in S.get_tool_schemas(category="cloud")}
        assert "solve_constraints" not in before
        assert "solve_plan" not in before

        msg = S.load_tools("solver")
        assert "solve_constraints" in msg and "solve_plan" in msg

        after = {t["function"]["name"] for t in S.get_tool_schemas(category="cloud")}
        assert "solve_constraints" in after
        assert "solve_plan" in after
        S.reset_opened_groups()
