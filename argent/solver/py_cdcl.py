"""Pure-Python CDCL SAT solver (2-watched literals, 1-UIP learning, VSIDS, Luby restarts).

Used as a zero-dependency portable fallback whenever neither the native
`physics_cdcl` Python extension nor the compiled `sat_solver` binary is present
on the user's machine.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import time
from typing import Iterable, List, Optional, Sequence


@dataclass
class CdclResult:
    status: str  # "SAT" | "UNSAT" | "UNKNOWN"
    conflicts: int
    decisions: int
    propagations: int
    time_s: float
    model: List[int]  # 1-indexed array where model[v] in {1, -1} (0 at index 0)


def _luby(i: int) -> int:
    """Return the i-th (1-indexed) term of the Luby restart sequence."""
    k = 1
    while True:
        power = (1 << k) - 1
        if i == power:
            return 1 << (k - 1)
        if i < power:
            return _luby(i - ((1 << (k - 1)) - 1))
        k += 1


def _lit_idx(lit: int) -> int:
    """Map non-zero DIMACS literal to compact non-negative index: v -> 2v, -v -> 2v+1."""
    v = abs(lit)
    return (v << 1) | (1 if lit < 0 else 0)


class _PyCDCLSolver:
    def __init__(self, num_vars: int, clauses: Iterable[Sequence[int]]) -> None:
        self.num_vars = max(int(num_vars), 0)
        # Value per variable: 0 = unassigned, 1 = True, -1 = False
        self.assigns: List[int] = [0] * (self.num_vars + 1)
        self.level: List[int] = [0] * (self.num_vars + 1)
        self.reason: List[int] = [-1] * (self.num_vars + 1)
        self.saved_phase: List[int] = [1] * (self.num_vars + 1)

        # VSIDS activity max-heap (entries are (-activity, var))
        self.activity: List[float] = [0.0] * (self.num_vars + 1)
        self.var_inc: float = 1.0
        self.var_decay: float = 0.95
        self._heap: List[tuple[float, int]] = [(0.0, v) for v in range(1, self.num_vars + 1)]
        heapq.heapify(self._heap)

        self.trail: List[int] = []
        self.trail_lim: List[int] = []
        self.qhead: int = 0

        self.clauses: List[List[int]] = []
        self.watches: List[List[int]] = [[] for _ in range((self.num_vars + 1) * 2)]

        self.conflicts: int = 0
        self.decisions: int = 0
        self.propagations: int = 0
        self.unsat_at_root: bool = False

        # Preprocess clauses: remove duplicates, skip tautologies, enqueue units.
        for raw_cl in clauses:
            seen_pos = set()
            seen_neg = set()
            tautology = False
            norm: List[int] = []
            for lit in raw_cl:
                lit_i = int(lit)
                if lit_i == 0:
                    continue
                v = abs(lit_i)
                if v > self.num_vars:
                    self._grow_vars(v)
                if lit_i > 0:
                    if v in seen_neg:
                        tautology = True
                        break
                    if v not in seen_pos:
                        seen_pos.add(v)
                        norm.append(lit_i)
                else:
                    if v in seen_pos:
                        tautology = True
                        break
                    if v not in seen_neg:
                        seen_neg.add(v)
                        norm.append(lit_i)
            if tautology:
                continue
            if not norm:
                self.unsat_at_root = True
                return
            if len(norm) == 1:
                if not self._enqueue(norm[0], -1):
                    self.unsat_at_root = True
                    return
            else:
                for lit in norm:
                    self.activity[abs(lit)] += 0.1
                self._add_clause(norm)

        self._rebuild_heap()

    def _grow_vars(self, new_num: int) -> None:
        old = self.num_vars
        if new_num <= old:
            return
        extra = new_num - old
        self.num_vars = new_num
        self.assigns.extend([0] * extra)
        self.level.extend([0] * extra)
        self.reason.extend([-1] * extra)
        self.saved_phase.extend([1] * extra)
        self.activity.extend([0.0] * extra)
        for _ in range(extra * 2):
            self.watches.append([])

    def _rebuild_heap(self) -> None:
        self._heap = [(-self.activity[v], v) for v in range(1, self.num_vars + 1) if self.assigns[v] == 0]
        heapq.heapify(self._heap)

    def _lit_value(self, lit: int) -> int:
        v = self.assigns[abs(lit)]
        return v if lit > 0 else -v

    def _current_level(self) -> int:
        return len(self.trail_lim)

    def _bump_var(self, v: int) -> None:
        self.activity[v] += self.var_inc
        if self.activity[v] > 1e100:
            scale = 1e-100
            for i in range(1, self.num_vars + 1):
                self.activity[i] *= scale
            self.var_inc *= scale
        heapq.heappush(self._heap, (-self.activity[v], v))

    def _decay_vars(self) -> None:
        self.var_inc /= self.var_decay

    def _add_clause(self, lits: List[int]) -> int:
        cid = len(self.clauses)
        self.clauses.append(lits)
        # Watch the first two literals (blocking / standard 2-watched scheme)
        self.watches[_lit_idx(-lits[0])].append(cid)
        self.watches[_lit_idx(-lits[1])].append(cid)
        return cid

    def _enqueue(self, lit: int, reason_cid: int) -> bool:
        val = self._lit_value(lit)
        if val != 0:
            return val > 0
        v = abs(lit)
        self.assigns[v] = 1 if lit > 0 else -1
        self.level[v] = self._current_level()
        self.reason[v] = reason_cid
        self.saved_phase[v] = self.assigns[v]
        self.trail.append(lit)
        return True

    def _propagate(self) -> int:
        """Boolean Constraint Propagation. Returns conflicting clause ID or -1."""
        while self.qhead < len(self.trail):
            p = self.trail[self.qhead]
            self.qhead += 1
            self.propagations += 1

            w_idx = _lit_idx(p)
            w_list = self.watches[w_idx]
            i = 0
            while i < len(w_list):
                cid = w_list[i]
                cl = self.clauses[cid]
                false_lit = -p
                if cl[0] == false_lit:
                    cl[0], cl[1] = cl[1], cl[0]

                first = cl[0]
                if self._lit_value(first) == 1:
                    i += 1
                    continue

                # Search for another non-false literal to watch
                found_replacement = False
                for k in range(2, len(cl)):
                    if self._lit_value(cl[k]) != -1:
                        cl[1], cl[k] = cl[k], cl[1]
                        self.watches[_lit_idx(-cl[1])].append(cid)
                        w_list[i] = w_list[-1]
                        w_list.pop()
                        found_replacement = True
                        break
                if found_replacement:
                    continue

                # No replacement: unit or conflict
                if self._lit_value(first) == -1:
                    return cid

                if not self._enqueue(first, cid):
                    return cid
                i += 1
        return -1

    def _cancel_until(self, target_lvl: int) -> None:
        if self._current_level() <= target_lvl:
            return
        cut = self.trail_lim[target_lvl]
        for k in range(len(self.trail) - 1, cut - 1, -1):
            lit = self.trail[k]
            v = abs(lit)
            self.assigns[v] = 0
            self.reason[v] = -1
            heapq.heappush(self._heap, (-self.activity[v], v))
        del self.trail[cut:]
        del self.trail_lim[target_lvl:]
        self.qhead = len(self.trail)

    def _analyze(self, confl_cid: int) -> tuple[List[int], int]:
        """1-UIP conflict analysis returning (learned_clause, backtrack_level)."""
        learned: List[int] = [0]  # Slot 0 reserved for asserting literal
        seen = set()
        counter = 0
        p = 0
        cid = confl_cid
        trail_idx = len(self.trail) - 1
        cur_lvl = self._current_level()

        while True:
            cl = self.clauses[cid]
            start = 1 if p != 0 else 0
            for j in range(start, len(cl)):
                q = cl[j]
                v = abs(q)
                if v not in seen and self.level[v] > 0:
                    seen.add(v)
                    self._bump_var(v)
                    if self.level[v] >= cur_lvl:
                        counter += 1
                    else:
                        learned.append(q)

            # Walk backward on trail to find next seen literal from current level
            while True:
                p = self.trail[trail_idx]
                trail_idx -= 1
                if abs(p) in seen:
                    break
            seen.remove(abs(p))
            counter -= 1
            cid = self.reason[abs(p)]
            if counter <= 0:
                break

        learned[0] = -p

        if len(learned) == 1:
            return learned, 0

        # Find highest decision level among learned[1..] and put it at index 1 for watch
        max_pos = 1
        max_lvl = self.level[abs(learned[1])]
        for idx in range(2, len(learned)):
            lvl = self.level[abs(learned[idx])]
            if lvl > max_lvl:
                max_lvl = lvl
                max_pos = idx
        learned[1], learned[max_pos] = learned[max_pos], learned[1]
        return learned, max_lvl

    def _pick_branch_lit(self) -> int:
        while self._heap:
            neg_act, v = heapq.heappop(self._heap)
            if self.assigns[v] == 0:
                # Stale heap entry check
                if -neg_act != self.activity[v]:
                    heapq.heappush(self._heap, (-self.activity[v], v))
                    continue
                return v if self.saved_phase[v] >= 0 else -v
        for v in range(1, self.num_vars + 1):
            if self.assigns[v] == 0:
                return v if self.saved_phase[v] >= 0 else -v
        return 0

    def solve(self, max_conflicts: int = 300000, timeout_sec: float = 15.0) -> CdclResult:
        t0 = time.perf_counter()
        if self.unsat_at_root:
            return CdclResult("UNSAT", 0, 0, 0, time.perf_counter() - t0, [])

        # Initial propagation at level 0
        if self._propagate() != -1:
            return CdclResult("UNSAT", 0, 0, self.propagations, time.perf_counter() - t0, [])

        restart_idx = 1
        restart_base = 100
        conflicts_since_restart = 0
        next_restart = restart_base * _luby(restart_idx)

        while True:
            confl = self._propagate()
            if confl != -1:
                self.conflicts += 1
                conflicts_since_restart += 1
                if self._current_level() == 0:
                    return CdclResult("UNSAT", self.conflicts, self.decisions, self.propagations, time.perf_counter() - t0, [])
                if max_conflicts > 0 and self.conflicts >= max_conflicts:
                    return CdclResult("UNKNOWN", self.conflicts, self.decisions, self.propagations, time.perf_counter() - t0, [])
                if timeout_sec > 0 and (self.conflicts & 63) == 0:
                    if time.perf_counter() - t0 >= timeout_sec:
                        return CdclResult("UNKNOWN", self.conflicts, self.decisions, self.propagations, time.perf_counter() - t0, [])

                learned, bt_lvl = self._analyze(confl)
                self._cancel_until(bt_lvl)
                if len(learned) == 1:
                    if not self._enqueue(learned[0], -1):
                        return CdclResult("UNSAT", self.conflicts, self.decisions, self.propagations, time.perf_counter() - t0, [])
                else:
                    cid = self._add_clause(learned)
                    self._enqueue(learned[0], cid)
                self._decay_vars()
            else:
                if timeout_sec > 0 and (self.decisions & 255) == 0:
                    if time.perf_counter() - t0 >= timeout_sec:
                        return CdclResult("UNKNOWN", self.conflicts, self.decisions, self.propagations, time.perf_counter() - t0, [])

                if conflicts_since_restart >= next_restart:
                    self._cancel_until(0)
                    conflicts_since_restart = 0
                    restart_idx += 1
                    next_restart = restart_base * _luby(restart_idx)

                lit = self._pick_branch_lit()
                if lit == 0:
                    model = [0] + [self.assigns[v] if self.assigns[v] != 0 else 1 for v in range(1, self.num_vars + 1)]
                    return CdclResult("SAT", self.conflicts, self.decisions, self.propagations, time.perf_counter() - t0, model)
                self.decisions += 1
                self.trail_lim.append(len(self.trail))
                self._enqueue(lit, -1)


def solve_cnf_python(
    num_vars: int,
    clauses: Iterable[Sequence[int]],
    max_conflicts: int = 300000,
    timeout_sec: float = 15.0,
) -> CdclResult:
    """Solve a DIMACS CNF instance using the pure-Python CDCL engine."""
    solver = _PyCDCLSolver(num_vars, clauses)
    return solver.solve(max_conflicts=max_conflicts, timeout_sec=timeout_sec)
