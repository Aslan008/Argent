# -*- coding: utf-8 -*-
"""
SMT Context, Solver and Model reconstruction.
Connects high-level AST and bit-blasting to C++ physics_cdcl solver.
"""

import sys
import os
import time
from typing import List, Dict, Optional, Any, Union

from argent.solver.backend import find_physics_cdcl_module, solve_cnf as _backend_solve_cnf

physics_cdcl_module = find_physics_cdcl_module()


class CheckSatResult:
    def __init__(
        self,
        status: str,
        conflicts: int = 0,
        time_s: float = 0.0,
        raw_model: Optional[List[int]] = None,
        backend: str = "",
        error: str = "",
    ):
        self.status = status.upper()
        self.conflicts = conflicts
        self.time_s = time_s
        self.raw_model = raw_model or []
        self.backend = backend
        self.error = error

    def is_sat(self) -> bool:
        return self.status == "SAT"

    def is_unsat(self) -> bool:
        return self.status == "UNSAT"

    def is_unknown(self) -> bool:
        return self.status == "UNKNOWN"

    def __eq__(self, other):
        if isinstance(other, str):
            return self.status == other.upper()
        if isinstance(other, CheckSatResult):
            return self.status == other.status
        return False

    def __repr__(self):
        return f"<CheckSatResult status={self.status} conflicts={self.conflicts} time={self.time_s:.4f}s>"


class Model:
    """Извлеченная модель истинности переменных."""
    def __init__(self, raw_model: List[int], expr_map: Dict[str, Any]):
        self._raw_model = raw_model or []
        self._expr_map = expr_map

    def get_var_value(self, sat_var: int) -> bool:
        """В C++ physics_cdcl model[v] равен 1 (True) или -1 (False)."""
        if 0 < sat_var < len(self._raw_model):
            return self._raw_model[sat_var] == 1
        return False

    def eval(self, expr: Any) -> Any:
        """Вычисляет значение AST-выражения в контексте найденной модели."""
        if hasattr(expr, '_eval_in_model'):
            return expr._eval_in_model(self)
        if isinstance(expr, int):
            return expr
        if isinstance(expr, bool):
            return expr
        raise TypeError(f"Cannot evaluate expression of type {type(expr)}")

    def __getitem__(self, item: Any) -> Any:
        return self.eval(item)

    def __repr__(self):
        items = []
        for name, expr in sorted(self._expr_map.items()):
            try:
                val = self.eval(expr)
                if hasattr(expr, 'width'):
                    items.append(f"{name} = {val} (0x{val:X})")
                else:
                    items.append(f"{name} = {val}")
            except Exception:
                continue
        return "Model(\n  " + ",\n  ".join(items) + "\n)"


class SMTContext:
    """Контекст SMT: управляет КНФ-базой, аллокацией переменных и AST."""
    def __init__(self):
        self._var_counter = 0
        self._clauses = []
        self._named_exprs = {}
        self._true_lit = None
        self._scopes = []  # Для push / pop
        self._epoch = 0
        # QF_UF: применения неинтерпретированных функций для аккерманизации
        # {имя_функции: [(args_tuple, result_expr), ...]}
        self._uf_apps = {}
        self._uf_axioms_emitted = False
        # Мемоизация вентилей: одинаковые подвыражения дают ОДИН вентиль,
        # а не копию схемы. Без этого формула с повторяющейся структурой
        # (например, два одинаковых умножителя) давала вдвое больший CNF.
        self._gate_memo = {}
        # Арифметические операции над «целыми» — чтобы после SAT проверить,
        # не было ли ПЕРЕПОЛНЕНИЯ: наша арифметика ограничена шириной и
        # заворачивается, а в SMT-LIB Int неограничен. Молча выдать такой ответ —
        # значит дать неверный результат.
        self._int_ops = []
        # Реестр всех базовых массивов контекста. Нужен, чтобы pop() мог откатить
        # накопленные ArrayVar._reads: они живут на объектах AST, а не в контексте,
        # и при откате _var_counter их val_bv начинают указывать на переиспользованные
        # номера переменных — отсюда ложный UNSAT после pop.
        self._arrays = []

    def register_array(self, arr: Any):
        """Зарегистрировать базовый массив, чтобы push/pop мог откатить его чтения."""
        self._arrays.append(arr)

    @property
    def epoch(self) -> int:
        return self._epoch

    def new_var(self) -> int:
        self._var_counter += 1
        return self._var_counter

    @property
    def num_vars(self) -> int:
        return self._var_counter

    def add_clause(self, *lits: int):
        cl = [int(l) for l in lits if l != 0]
        if cl:
            self._clauses.append(cl)
        else:
            from .bitblast import BitBlaster
            self._clauses.append([BitBlaster.false_lit(self)])

    def add_clauses(self, clauses: List[List[int]]):
        for cl in clauses:
            self.add_clause(*cl)

    def register_named_expr(self, name: str, expr: Any):
        self._named_exprs[name] = expr

    # -------------------------------------------------------------- QF_UF
    def register_uf_application(self, fn, args, result):
        """Запомнить применение неинтерпретированной функции для аккерманизации."""
        self._uf_apps.setdefault(fn.name, []).append((tuple(args), result))
        # Новое применение требует новых аксиом конгруэнтности, поэтому снимаем флаг
        self._uf_axioms_emitted = False

    def emit_uf_axioms(self):
        """Аккерманизация: для каждой пары применений f добавить

            (a1 == b1) AND ... AND (an == bn)  IMPLIES  (r1 == r2)

        в виде клаузы Or(a1 != b1, ..., r1 == r2). Даёт точную семантику функции:
        одним и тем же аргументам — одно и то же значение.
        """
        if self._uf_axioms_emitted:
            return
        # Импорт внутри метода: ast импортирует context, на уровне модуля будет цикл
        from .ast import Or

        for _fname, apps in self._uf_apps.items():
            for i in range(len(apps)):
                args_i, res_i = apps[i]
                for j in range(i + 1, len(apps)):
                    args_j, res_j = apps[j]
                    # если все аргументы совпали, результаты обязаны совпасть
                    disjuncts = [a != b for a, b in zip(args_i, args_j)]
                    disjuncts.append(res_i == res_j)
                    clause_lit = Or(*disjuncts)._to_bool_lit(self)
                    self.add_clause(clause_lit)

        self._uf_axioms_emitted = True

    def push(self):
        """Сохраняет текущее состояние КНФ-базы.

        Сохраняется ВСЁ, что накапливает ссылки на номера переменных: иначе после
        pop() эти номера переиспользуются, а старые ссылки остаются валидными
        для выражений, которые о них уже «забыли».
        """
        self._scopes.append((
            self._var_counter,
            len(self._clauses),
            dict(self._named_exprs),
            self._true_lit,
            # Аккерманизация: длина списка применений каждой функции
            {name: len(apps) for name, apps in self._uf_apps.items()},
            # Чтения базовых массивов — по одному счётчику на массив
            [(arr, len(arr._reads)) for arr in self._arrays],
            len(self._int_ops),
            self._uf_axioms_emitted,
        ))

    def pop(self):
        """Откатывает состояние до предыдущего push."""
        if not self._scopes:
            raise IndexError("Cannot pop empty scope")
        (v_count, cl_count, named, true_lit,
         uf_lens, array_lens, int_ops_len, uf_emitted) = self._scopes.pop()
        self._var_counter = v_count
        del self._clauses[cl_count:]
        self._named_exprs = named
        self._true_lit = true_lit

        # Применения неинтерпретированных функций: всё, что добавлено в скоупе,
        # отбрасываем. Иначе аксиомы конгруэнтности будут связывать новые
        # переменные с переменными уничтоженного скоупа.
        for name in list(self._uf_apps.keys()):
            keep = uf_lens.get(name, 0)
            if keep == 0:
                del self._uf_apps[name]
            else:
                del self._uf_apps[name][keep:]
        self._uf_axioms_emitted = uf_emitted

        # Чтения базовых массивов. _reads живёт на объекте ArrayVar, поэтому откат
        # счётчика переменных обязан откатить и его: иначе лемма конгруэнтности
        # привяжет новое чтение к фантомной переменной из уничтоженного скоупа.
        # (Проверено: m[1]==5 в скоупе, pop, затем m[1]==20 давало UNSAT.)
        for arr, keep in array_lens:
            del arr._reads[keep:]

        del self._int_ops[int_ops_len:]

        # Откат удаляет переменные, поэтому кэш вентилей на них больше не годится
        self._gate_memo.clear()
        self._epoch += 1

    def reset(self):
        """Полный сброс контекста."""
        self._var_counter = 0
        self._clauses.clear()
        self._named_exprs.clear()
        self._true_lit = None
        self._scopes.clear()
        self._uf_apps.clear()
        self._uf_axioms_emitted = False
        self._gate_memo.clear()
        self._int_ops.clear()
        for arr in self._arrays:
            arr._reads.clear()
        self._arrays.clear()
        self._epoch += 1


# ==============================================================================
# Глобальный (default) контекст
# ==============================================================================
# Выражения, создаваемые через smt.BitVec(...) / smt.Bool(...), по умолчанию попадают
# в ЭТОТ контекст. Раньше Solver() создавал себе отдельный SMTContext, и получался
# рассинхрон: переменные жили в глобальном контексте, а клаузы собирались в контексте
# солвера. Следствие — испорченный CNF и ЛОЖНЫЙ UNSAT на первом запросе в процессе
# (проверено: x == 7 при 8 битах давало UNSAT вместо SAT).
# Теперь Solver по умолчанию использует тот же контекст, что и конструкторы выражений,
# как это делает Z3.
_GLOBAL_CONTEXT: Optional['SMTContext'] = None


def get_default_context() -> 'SMTContext':
    global _GLOBAL_CONTEXT
    if _GLOBAL_CONTEXT is None:
        _GLOBAL_CONTEXT = SMTContext()
    return _GLOBAL_CONTEXT


def set_default_context(ctx: 'SMTContext'):
    global _GLOBAL_CONTEXT
    _GLOBAL_CONTEXT = ctx


class Solver:
    """Высокоуровневый SMT-солвер."""
    def __init__(self, ctx: Optional[SMTContext] = None, threads: int = 8):
        # По умолчанию — ОБЩИЙ контекст с конструкторами выражений (smt.BitVec и др.),
        # иначе переменные и клаузы окажутся в разных контекстах и CNF будет испорчен.
        self.ctx = ctx if ctx is not None else get_default_context()
        self.threads = threads
        self.last_result: Optional[CheckSatResult] = None
        self._model: Optional[Model] = None

    def add(self, *assertions):
        """Добавляет логические ограничения (условия)."""
        from .bitblast import BitBlaster
        for assertion in assertions:
            if hasattr(assertion, '_to_bool_lit'):
                lit = assertion._to_bool_lit(self.ctx)
                self.ctx.add_clause(lit)
            elif isinstance(assertion, bool):
                if not assertion:
                    self.ctx.add_clause(BitBlaster.false_lit(self.ctx))
            else:
                raise TypeError(f"Invalid assertion type: {type(assertion)}")

    def check(
        self,
        threads: Optional[int] = None,
        max_conflicts: int = 300000,
        timeout_sec: float = 15.0,
        backend: str = "auto",
    ) -> CheckSatResult:
        """Запуск решения формулы через доступный CDCL-бэкенд (CLI / native / Python)."""
        if self.ctx._uf_apps:
            self.ctx.emit_uf_axioms()

        th = threads if threads is not None else self.threads
        num_vars = max(self.ctx.num_vars, 1)
        clauses = list(self.ctx._clauses)

        res = _backend_solve_cnf(
            num_vars=num_vars,
            clauses=clauses,
            threads=th,
            max_conflicts=max_conflicts,
            timeout_sec=timeout_sec,
            backend=backend,
        )
        self.last_result = CheckSatResult(
            status=res.status,
            conflicts=res.conflicts,
            time_s=res.time_s,
            raw_model=res.model,
            backend=res.backend,
            error=res.error,
        )

        self.overflow_detail = []
        if self.last_result.is_sat():
            self._model = Model(self.last_result.raw_model, self.ctx._named_exprs)
            if self.ctx._int_ops:
                self._refine_int_overflow(th, max_conflicts, timeout_sec=timeout_sec, backend=backend)
        else:
            self._model = None

        return self.last_result

    def _no_overflow_axiom(self, rec):
        """Точная аксиома «операция не переполнилась».

        Считаем операцию заново в УДВОЕННОЙ разрядности, где переполнения произойти
        не может, и требуем совпадения с результатом, расширенным знаковым образом.
        Для умножения B-битных чисел произведение помещается в 2B бит всегда.
        """
        kind, a_bv, b_bv, r_bv = rec
        B = a_bv.width
        a2 = a_bv.sign_extend(B)
        b2 = b_bv.sign_extend(B)
        r2 = r_bv.sign_extend(B)
        if kind == 'add':
            exact = a2 + b2
        elif kind == 'sub':
            exact = a2 - b2
        else:
            exact = a2 * b2
        return r2 == exact

    def _add_safe_range(self, rec):
        """Ограничить операнды диапазоном, где переполнение невозможно.

        Для умножения B-битных чисел достаточно |a|,|b| <= 2^((B-2)/2):
        тогда |a*b| <= 2^(B-2) и результат помещается в знаковые B бит.
        Для сложения/вычитания достаточно |a|,|b| <= 2^(B-2).
        Ограничение делает поиск неполным, но любой найденный ответ — честный.
        """
        from .ast import BitVecVal, SLE, SGE

        kind, a_bv, b_bv, _r_bv = rec
        B = a_bv.width
        if B < 4:
            return
        exp = (B - 2) // 2 if kind == 'mul' else B - 2
        # Для сложения/вычитания 2^(B-2) НЕ хватает: 64 + 64 = 128 уже не влезает
        # в знаковые 8 бит (максимум 127), и CEGAR зацикливался на такой модели.
        # Для умножения 2^exp хватает: |a*b| <= 2^(B-2) < 2^(B-1).
        bound = (1 << exp) if kind == 'mul' else ((1 << exp) - 1)
        mask = (1 << B) - 1
        for bv in (a_bv, b_bv):
            # -bound <= bv <= bound  (знаковые сравнения)
            ge_low = SGE(bv, BitVecVal((-bound) & mask, B, self.ctx))
            le_high = SLE(bv, BitVecVal(bound & mask, B, self.ctx))
            self.ctx.add_clause(ge_low._to_bool_lit(self.ctx))
            self.ctx.add_clause(le_high._to_bool_lit(self.ctx))

    def _refine_int_overflow(self, th, max_conflicts, timeout_sec: float = 15.0, backend: str = "auto"):
        """CEGAR для целых: добавить аксиому «без переполнения» и решить заново."""
        from .int_theory import find_overflow

        axiomatized = set()
        for _attempt in range(40):
            if not self.last_result.is_sat():
                self._model = None
                self.overflow_detail = []
                return
            self._model = Model(self.last_result.raw_model, self.ctx._named_exprs)
            problems = find_overflow(self.ctx, self._model)
            if not problems:
                self.overflow_detail = []
                return                  # модель честная и для неограниченных целых

            self.overflow_detail = [msg for _rec, msg in problems]

            width = problems[0][0][1].width
            exact = 2 * width <= 48          # удвоение ещё дёшево
            changed = False

            for rec, _msg in problems:
                key = (rec[0], id(rec[1]), id(rec[2]), id(rec[3]))
                if key in axiomatized:
                    continue
                axiomatized.add(key)
                if exact:
                    lit = self._no_overflow_axiom(rec)._to_bool_lit(self.ctx)
                    self.ctx.add_clause(lit)
                else:
                    self._add_safe_range(rec)
                changed = True

            if not changed:
                break

            res = _backend_solve_cnf(
                num_vars=max(self.ctx.num_vars, 1),
                clauses=list(self.ctx._clauses),
                threads=th,
                max_conflicts=max_conflicts,
                timeout_sec=timeout_sec,
                backend=backend,
            )
            self.last_result = CheckSatResult(
                status=res.status,
                conflicts=self.last_result.conflicts + res.conflicts,
                time_s=self.last_result.time_s + res.time_s,
                raw_model=res.model,
                backend=res.backend,
                error=res.error,
            )

        # Разобраться не удалось — честно говорим UNKNOWN, а не подсовываем SAT
        self.last_result = CheckSatResult(
            status='UNKNOWN',
            conflicts=self.last_result.conflicts,
            time_s=self.last_result.time_s,
            raw_model=None,
            backend=self.last_result.backend,
            error=self.last_result.error,
        )
        self._model = None

    def model(self) -> Model:
        """Возвращает найденную модель (если результат SAT)."""
        if self._model is None:
            raise RuntimeError("Model is not available. Did you call check() and get 'SAT'?")
        return self._model

    def push(self):
        self.ctx.push()

    def pop(self):
        self.ctx.pop()
        self._model = None
        self.last_result = None

    def reset(self):
        self.ctx.reset()
        self._model = None
        self.last_result = None
