# -*- coding: utf-8 -*-
"""Целые числа (QF_LIA) как ОГРАНИЧЕННЫЕ целые: IntExpr поверх битовых векторов.

ЗАЧЕМ: раньше в SMT-слое не было типа «целое» вообще — задачу вида
«существует ли x, что x*x + 3 < 100» нельзя было даже выразить.

КАК: целое представляется знаковым битовым вектором ширины width (дополнение до двух),
арифметика и сравнения сводятся к бит-векторным операциям (сложения, умножение,
знаковые сравнения SLT/SLE). Никакой отдельной теории не требуется.

ОГРАНИЧЕНИЕ (важно понимать):
  * Это ОГРАНИЧЕННЫЕ целые, а не математические. При переполнении результат
    заворачивается как в битовых векторах: 128 + 128 = -128 при width=8.
    В Z3 тип Int неограничен, поэтому на переполняющихся задачах ответы разойдутся.
  * ПРАВИЛО: берите ширину с запасом и СЛЕДИТЕ ЗА ПЕРЕПОЛНЕНИЕМ. Солвер сам
    проверяет модель на переполнение (int_theory.find_overflow) и либо добавляет
    точную аксиому «без переполнения», либо ограничивает диапазон, либо честно
    возвращает UNKNOWN вместо неверного SAT.
  * ТОЧНОСТЬ ЗАВИСИТ ОТ ШИРИНЫ: на ширине <= 24 аксиома строится в удвоенной
    разрядности (48 бит) и решение ТОЧНОЕ. На ширине 32 терпимо медленно, на 64 —
    дорого, поэтому там включается ограничение диапазона и возможен UNKNOWN.
    Хотите гарантии — используйте width <= 24.
  * Нет деления, остатка, возведения в степень — только +, -, *, сравнения.

Пример:
    import smt
    x = smt.Int('x', 64)
    s = smt.Solver()
    s.add(x * x + smt.IntVal(3, 64) < smt.IntVal(100, 64))
    print(s.check().status)     # SAT
"""
from typing import Optional

from .context import SMTContext, get_default_context
from .ast import BitVec, BitVecVal, BitVecExpr, BoolExpr, BVEq, SLT, SLE, SGT, SGE


def _record_op(kind: str, a_bv, b_bv, res_bv, ctx):
    """Запомнить операцию над целыми для последующей проверки ПЕРЕПОЛНЕНИЯ.

    Наши целые ограничены шириной и заворачиваются, а в SMT-LIB Int неограничен.
    Без этой проверки ответ SAT мог бы опираться на переполнение, то есть быть
    неверным для настоящих целых.
    """
    ctx._int_ops.append((kind, a_bv, b_bv, res_bv))


class IntExpr:
    """Ограниченное целое: обёртка над знаковым битовым вектором."""

    def __init__(self, bv: BitVecExpr, width: int):
        self._bv = bv
        self.width = width
        self.ctx = bv.ctx

    # --- преобразования
    def _wrap(self, other) -> 'IntExpr':
        return _to_int_expr(other, self.width, self.ctx)

    # --- арифметика
    def __add__(self, other):
        o = self._wrap(other)
        r = self._bv + o._bv
        _record_op('add', self._bv, o._bv, r, self.ctx)
        return IntExpr(r, self.width)

    def __radd__(self, other):
        o = self._wrap(other)
        r = o._bv + self._bv
        _record_op('add', o._bv, self._bv, r, self.ctx)
        return IntExpr(r, self.width)

    def __sub__(self, other):
        o = self._wrap(other)
        r = self._bv - o._bv
        _record_op('sub', self._bv, o._bv, r, self.ctx)
        return IntExpr(r, self.width)

    def __rsub__(self, other):
        o = self._wrap(other)
        r = o._bv - self._bv
        _record_op('sub', o._bv, self._bv, r, self.ctx)
        return IntExpr(r, self.width)

    def __mul__(self, other):
        o = self._wrap(other)
        r = self._bv * o._bv
        _record_op('mul', self._bv, o._bv, r, self.ctx)
        return IntExpr(r, self.width)

    def __rmul__(self, other):
        o = self._wrap(other)
        r = o._bv * self._bv
        _record_op('mul', o._bv, self._bv, r, self.ctx)
        return IntExpr(r, self.width)

    def __neg__(self):
        zero_bv = BitVecVal(0, self.width, self.ctx)
        res_bv = zero_bv - self._bv
        _record_op('sub', zero_bv, self._bv, res_bv, self.ctx)
        return IntExpr(res_bv, self.width)

    # --- знаковые сравнения (именно они отличают Int от BitVec)
    def __lt__(self, other) -> BoolExpr:
        return SLT(self._bv, self._wrap(other)._bv)

    def __le__(self, other) -> BoolExpr:
        return SLE(self._bv, self._wrap(other)._bv)

    def __gt__(self, other) -> BoolExpr:
        return SGT(self._bv, self._wrap(other)._bv)

    def __ge__(self, other) -> BoolExpr:
        return SGE(self._bv, self._wrap(other)._bv)

    def __eq__(self, other) -> BoolExpr:
        return BVEq(self._bv, self._wrap(other)._bv)

    def __ne__(self, other) -> BoolExpr:
        from .ast import Not
        return Not(BVEq(self._bv, self._wrap(other)._bv))

    __hash__ = None  # выражения не должны использоваться как ключи словарей

    def _eval_in_model(self, model) -> int:
        """Значение в модели: БЕЗЗНАКОВОЕ из битового вектора.

        Model.eval ожидает именно беззнаковое (как у BitVec); перевод в знаковое
        делает _value_str при печати модели.
        """
        return model.eval(self._bv)

    def __repr__(self):
        return f'Int({self._bv!r})'


def _to_int_expr(value, width: int, ctx: SMTContext) -> IntExpr:
    if isinstance(value, IntExpr):
        if value.width != width:
            raise TypeError(
                f'разная ширина целых: {value.width} и {width}. '
                'Используйте одинаковую ширину во всей формуле.')
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return IntExpr(BitVecVal(value % (1 << width), width, ctx), width)
    raise TypeError(
        f'ожидалось целое или IntExpr, получено {type(value).__name__}. '
        'Смешивать Int и BitVec нельзя — это разные сорта.')


def Int(name: str, width: int = 64, ctx: Optional[SMTContext] = None) -> IntExpr:
    """Свежее целое (ограниченное, знаковое, ширина width)."""
    c = ctx if ctx is not None else get_default_context()
    return IntExpr(BitVec(name, width, c), width)


def IntVal(value: int, width: int = 64,
           ctx: Optional[SMTContext] = None) -> IntExpr:
    """Целая константа. Значение приводится по модулю 2^width (дополнение до двух)."""
    c = ctx if ctx is not None else get_default_context()
    return IntExpr(BitVecVal(value % (1 << width), width, c), width)


def find_overflow(ctx: SMTContext, model):
    """Найти операции над целыми, где в модели произошло ПЕРЕПОЛНЕНИЕ.

    Возвращает список пар (запись_операции, описание). Пустой список = модель
    честная и для неограниченных целых тоже.
    """
    problems = []

    def signed(bv):
        w = bv.width
        v = model.eval(bv)
        return v - (1 << w) if v >= (1 << (w - 1)) else v

    for kind, a_bv, b_bv, r_bv in ctx._int_ops:
        try:
            av, bv, rv = signed(a_bv), signed(b_bv), signed(r_bv)
        except Exception:
            continue
        if kind == 'add':
            exact = av + bv
        elif kind == 'sub':
            exact = av - bv
        elif kind == 'mul':
            exact = av * bv
        else:
            continue
        if exact != rv:
            problems.append((
                (kind, a_bv, b_bv, r_bv),
                f'{av} {"+" if kind == "add" else "-" if kind == "sub" else "*"} {bv} '
                f'= {exact} по математике, но в {a_bv.width} битах получено {rv}'))
    return problems
