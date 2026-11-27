# -*- coding: utf-8 -*-
"""QF_UF: неинтерпретированные функции (Uninterpreted Functions).

Реализация через АККЕРМАНИЗАЦИЮ — точное (звуковое и полное) сведение к чистому
пропозициональному случаю, без отдельного теорийного солвера.

Идея: каждое применение f(a1..an) заменяется свежей константой r_i. Чтобы функция
оставалась функцией (одним и тем же аргументам — одно и то же значение), для каждой
пары применений одной и той же f добавляется ограничение согласованности:

    (a1 == b1) AND (a2 == b2) ... IMPLIES (r1 == r2)

Стоимость O(k^2) ограничений на k применений одной функции — приемлемо для
верификационных задач, где применений десятки, а не тысячи.

Ограничение против Z3: поддерживаются только функции над битовыми векторами
(BitVec), без вложенных теорий (нет функций над целыми, массивами, строками).

Пример:
    import smt
    f = smt.Function('f', [8], 8)
    x, y = smt.BitVec('x', 8), smt.BitVec('y', 8)
    s = smt.Solver()
    s.add(x == y)
    s.add(f(x) != f(y))
    print(s.check().status)   # UNSAT — это и есть аксиома конгруэнтности
"""
from typing import List, Optional

from .context import SMTContext, get_default_context
from .ast import BitVec, BitVecExpr


class UninterpretedFunction:
    """Неинтерпретированная функция BitVec^n -> BitVec.

    apply/__call__ создаёт свежую переменную-результат и регистрирует применение в
    контексте; Solver.check() затем добавляет аккерманизационные ограничения.
    """

    def __init__(self, name: str, arg_widths: List[int], ret_width: int,
                 ctx: Optional[SMTContext] = None):
        if not arg_widths:
            raise ValueError('нужна хотя бы одна аргументная сортировка')
        self.name = name
        self.arg_widths = list(arg_widths)
        self.ret_width = ret_width
        self.ctx = ctx if ctx is not None else get_default_context()
        self._app_counter = 0

    def __call__(self, *args) -> BitVecExpr:
        if len(args) != len(self.arg_widths):
            raise TypeError(
                f'{self.name}: ожидалось {len(self.arg_widths)} аргументов, '
                f'получено {len(args)}')
        for a, w in zip(args, self.arg_widths):
            aw = getattr(a, 'width', None)
            if aw is not None and aw != w:
                raise TypeError(
                    f'{self.name}: аргумент ширины {aw}, ожидалась {w}')
        self._app_counter += 1
        result = BitVec(f'{self.name}!{self._app_counter}', self.ret_width, self.ctx)
        self.ctx.register_uf_application(self, args, result)
        return result

    def __repr__(self):
        return f'Function({self.name!r}, {self.arg_widths} -> {self.ret_width})'


def Function(name: str, arg_widths, ret_width: int,
             ctx: Optional[SMTContext] = None) -> UninterpretedFunction:
    """Фабрика: Function('f', [8, 8], 8) — функция двух 8-битных аргументов."""
    if isinstance(arg_widths, int):
        arg_widths = [arg_widths]
    return UninterpretedFunction(name, arg_widths, ret_width, ctx)
