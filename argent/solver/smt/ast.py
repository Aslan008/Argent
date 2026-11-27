# -*- coding: utf-8 -*-
"""
AST Expressions for SMT: Bool, BitVec, ITE and Operators.
Supports rich Pythonic syntax (operator overloading) with seamless evaluation in models.
"""

from typing import List, Optional, Union, Any
from .bitblast import BitBlaster
# Глобальный контекст живёт в context.py: там же его использует Solver по умолчанию,
# чтобы переменные и клаузы гарантированно попадали в один и тот же контекст.
from .context import SMTContext, get_default_context, set_default_context


# ==============================================================================
# Base AST Expression
# ==============================================================================
class ASTExpr:
    def __init__(self, ctx: Optional[SMTContext] = None):
        self.ctx = ctx if ctx is not None else get_default_context()

    def _eval_in_model(self, model) -> Any:
        raise NotImplementedError()


# ==============================================================================
# Boolean Expressions
# ==============================================================================
class BoolExpr(ASTExpr):
    """Булево выражение (True/False, логические связки, предикаты)."""
    def __init__(self, ctx: Optional[SMTContext] = None):
        super().__init__(ctx)
        self._cached_lit: Optional[int] = None
        self._cached_epoch: int = -1

    def _to_bool_lit(self, ctx: SMTContext) -> int:
        if self._cached_lit is None or self._cached_epoch != ctx.epoch:
            self._cached_lit = self._build_lit(ctx)
            self._cached_epoch = ctx.epoch
        return self._cached_lit

    def _build_lit(self, ctx: SMTContext) -> int:
        raise NotImplementedError()

    def __and__(self, other: Union['BoolExpr', bool]) -> 'BoolExpr':
        return And(self, other, ctx=self.ctx)

    def __rand__(self, other: Union['BoolExpr', bool]) -> 'BoolExpr':
        return And(other, self, ctx=self.ctx)

    def __or__(self, other: Union['BoolExpr', bool]) -> 'BoolExpr':
        return Or(self, other, ctx=self.ctx)

    def __ror__(self, other: Union['BoolExpr', bool]) -> 'BoolExpr':
        return Or(other, self, ctx=self.ctx)

    def __invert__(self) -> 'BoolExpr':
        return Not(self, ctx=self.ctx)

    def __xor__(self, other: Union['BoolExpr', bool]) -> 'BoolExpr':
        return Xor(self, other, ctx=self.ctx)

    def __rxor__(self, other: Union['BoolExpr', bool]) -> 'BoolExpr':
        return Xor(other, self, ctx=self.ctx)

    def __rshift__(self, other: Union['BoolExpr', bool]) -> 'BoolExpr':
        """Импликация: self >> other эквивалентно self -> other"""
        return Implies(self, other, ctx=self.ctx)

    def __eq__(self, other: Any) -> 'BoolExpr':
        if not isinstance(other, (BoolExpr, bool)):
            return False
        return BoolEq(self, other, ctx=self.ctx)

    def __ne__(self, other: Any) -> 'BoolExpr':
        if not isinstance(other, (BoolExpr, bool)):
            return True
        return Not(BoolEq(self, other, ctx=self.ctx), ctx=self.ctx)


class BoolVar(BoolExpr):
    def __init__(self, name: str, ctx: Optional[SMTContext] = None):
        super().__init__(ctx)
        self.name = name
        self._sat_var = self.ctx.new_var()
        self.ctx.register_named_expr(name, self)

    def _build_lit(self, ctx: SMTContext) -> int:
        return self._sat_var

    def _eval_in_model(self, model) -> bool:
        return model.get_var_value(self._sat_var)

    def __repr__(self):
        return f"Bool({self.name})"


class BoolValExpr(BoolExpr):
    def __init__(self, val: bool, ctx: Optional[SMTContext] = None):
        super().__init__(ctx)
        self.val = bool(val)

    def _build_lit(self, ctx: SMTContext) -> int:
        t = BitBlaster.true_lit(ctx)
        return t if self.val else -t

    def _eval_in_model(self, model) -> bool:
        return self.val

    def __repr__(self):
        return f"BoolVal({self.val})"


def Bool(name: str, ctx: Optional[SMTContext] = None) -> BoolVar:
    return BoolVar(name, ctx)

def BoolVal(val: bool, ctx: Optional[SMTContext] = None) -> BoolValExpr:
    return BoolValExpr(val, ctx)

def _to_bool_expr(expr: Union[BoolExpr, bool], ctx: SMTContext) -> BoolExpr:
    if isinstance(expr, BoolExpr):
        return expr
    if isinstance(expr, bool):
        return BoolVal(expr, ctx)
    raise TypeError(f"Expected BoolExpr or bool, got {type(expr)}")


class NotExpr(BoolExpr):
    def __init__(self, child: BoolExpr, ctx: Optional[SMTContext] = None):
        super().__init__(ctx)
        self.child = child

    def _build_lit(self, ctx: SMTContext) -> int:
        return -self.child._to_bool_lit(ctx)

    def _eval_in_model(self, model) -> bool:
        return not model.eval(self.child)

    def __repr__(self):
        return f"~({self.child})"


class AndExpr(BoolExpr):
    def __init__(self, children: List[BoolExpr], ctx: Optional[SMTContext] = None):
        super().__init__(ctx)
        self.children = children

    def _build_lit(self, ctx: SMTContext) -> int:
        lits = [c._to_bool_lit(ctx) for c in self.children]
        return BitBlaster.and_all(ctx, lits)

    def _eval_in_model(self, model) -> bool:
        return all(model.eval(c) for c in self.children)

    def __repr__(self):
        return f"And({', '.join(repr(c) for c in self.children)})"


class OrExpr(BoolExpr):
    def __init__(self, children: List[BoolExpr], ctx: Optional[SMTContext] = None):
        super().__init__(ctx)
        self.children = children

    def _build_lit(self, ctx: SMTContext) -> int:
        lits = [c._to_bool_lit(ctx) for c in self.children]
        return BitBlaster.or_all(ctx, lits)

    def _eval_in_model(self, model) -> bool:
        return any(model.eval(c) for c in self.children)

    def __repr__(self):
        return f"Or({', '.join(repr(c) for c in self.children)})"


class XorExpr(BoolExpr):
    def __init__(self, a: BoolExpr, b: BoolExpr, ctx: Optional[SMTContext] = None):
        super().__init__(ctx)
        self.a = a
        self.b = b

    def _build_lit(self, ctx: SMTContext) -> int:
        return BitBlaster.gate_xor(ctx, self.a._to_bool_lit(ctx), self.b._to_bool_lit(ctx))

    def _eval_in_model(self, model) -> bool:
        return bool(model.eval(self.a) ^ model.eval(self.b))

    def __repr__(self):
        return f"({self.a} ^ {self.b})"


class BoolEq(BoolExpr):
    def __init__(self, a: Union[BoolExpr, bool], b: Union[BoolExpr, bool], ctx: Optional[SMTContext] = None):
        super().__init__(ctx)
        self.a = _to_bool_expr(a, self.ctx)
        self.b = _to_bool_expr(b, self.ctx)

    def _build_lit(self, ctx: SMTContext) -> int:
        return BitBlaster.gate_iff(ctx, self.a._to_bool_lit(ctx), self.b._to_bool_lit(ctx))

    def _eval_in_model(self, model) -> bool:
        return model.eval(self.a) == model.eval(self.b)

    def __repr__(self):
        return f"({self.a} == {self.b})"


def Not(expr: Union[BoolExpr, bool], ctx: Optional[SMTContext] = None) -> BoolExpr:
    c = ctx or (expr.ctx if isinstance(expr, ASTExpr) else get_default_context())
    return NotExpr(_to_bool_expr(expr, c), c)

def And(*exprs: Union[BoolExpr, bool], ctx: Optional[SMTContext] = None) -> BoolExpr:
    if not exprs:
        return BoolVal(True, ctx)
    c = ctx or (exprs[0].ctx if isinstance(exprs[0], ASTExpr) else get_default_context())
    cleaned = [_to_bool_expr(e, c) for e in exprs]
    return AndExpr(cleaned, c)

def Or(*exprs: Union[BoolExpr, bool], ctx: Optional[SMTContext] = None) -> BoolExpr:
    if not exprs:
        return BoolVal(False, ctx)
    c = ctx or (exprs[0].ctx if isinstance(exprs[0], ASTExpr) else get_default_context())
    cleaned = [_to_bool_expr(e, c) for e in exprs]
    return OrExpr(cleaned, c)

def Xor(a: Union[BoolExpr, bool], b: Union[BoolExpr, bool], ctx: Optional[SMTContext] = None) -> BoolExpr:
    # Третий позиционный аргумент — ТОЛЬКО контекст. Раньше лишний операнд молча
    # попадал сюда и бесследно выпадал из формулы (это давало ложный UNSAT),
    # поэтому теперь такой вызов — ошибка, а не тихая подмена.
    if ctx is not None and not isinstance(ctx, SMTContext):
        raise TypeError(
            'Xor принимает ровно два операнда; для n-арного xor сложите их попарно')
    c = ctx or (a.ctx if isinstance(a, ASTExpr) else get_default_context())
    return XorExpr(_to_bool_expr(a, c), _to_bool_expr(b, c), c)

def Implies(a: Union[BoolExpr, bool], b: Union[BoolExpr, bool], ctx: Optional[SMTContext] = None) -> BoolExpr:
    c = ctx or (a.ctx if isinstance(a, ASTExpr) else get_default_context())
    return Or(Not(_to_bool_expr(a, c)), _to_bool_expr(b, c), ctx=c)


# ==============================================================================
# BitVector Expressions
# ==============================================================================
class BitVecExpr(ASTExpr):
    """Битовый вектор фиксированной ширины (Bit-Vector QF_BV)."""
    def __init__(self, width: int, ctx: Optional[SMTContext] = None):
        super().__init__(ctx)
        self.width = width
        self._cached_bits: Optional[List[int]] = None
        self._cached_epoch: int = -1

    def _to_bits(self, ctx: SMTContext) -> List[int]:
        if self._cached_bits is None or self._cached_epoch != ctx.epoch:
            self._cached_bits = self._build_bits(ctx)
            self._cached_epoch = ctx.epoch
        return self._cached_bits

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        raise NotImplementedError()

    def _to_bits_upto(self, ctx: SMTContext, n: int) -> List[int]:
        """Младшие n бит (минимизация разрядности).

        Если снаружи нужны только младшие n бит (например, после extract), строить
        полную схему незачем. Узлы, умеющие строить частично, переопределяют этот
        метод; остальные строятся полностью и режутся.
        """
        if n <= 0:
            return []
        bits = self._to_bits(ctx)
        if n >= len(bits):
            return bits
        return bits[:n]

    def _eval_in_model(self, model) -> int:
        bits = self._to_bits(self.ctx)
        val = 0
        for i, lit in enumerate(bits):
            if lit > 0:
                bit_val = model.get_var_value(lit)
            else:
                bit_val = not model.get_var_value(abs(lit))
            if bit_val:
                val |= (1 << i)
        return val

    # Arithmetic
    def __add__(self, other: Union['BitVecExpr', int]) -> 'BitVecExpr':
        return _bv_binop('add', BVAdd, self, _to_bv_expr(other, self.width, self.ctx))

    def __radd__(self, other: int) -> 'BitVecExpr':
        return _bv_binop('add', BVAdd, _to_bv_expr(other, self.width, self.ctx), self)

    def __sub__(self, other: Union['BitVecExpr', int]) -> 'BitVecExpr':
        return _bv_binop('sub', BVSub, self, _to_bv_expr(other, self.width, self.ctx))

    def __rsub__(self, other: int) -> 'BitVecExpr':
        return _bv_binop('sub', BVSub, _to_bv_expr(other, self.width, self.ctx), self)

    def __neg__(self) -> 'BitVecExpr':
        return BVNeg(self)

    def __mul__(self, other: Union['BitVecExpr', int]) -> 'BitVecExpr':
        return _bv_binop('mul', BVMul, self, _to_bv_expr(other, self.width, self.ctx))

    def __rmul__(self, other: int) -> 'BitVecExpr':
        return _bv_binop('mul', BVMul, _to_bv_expr(other, self.width, self.ctx), self)

    # Bitwise
    def __and__(self, other: Union['BitVecExpr', int]) -> 'BitVecExpr':
        return _bv_binop('and', BVBitwiseAnd, self,
                         _to_bv_expr(other, self.width, self.ctx))

    def __rand__(self, other: int) -> 'BitVecExpr':
        return _bv_binop('and', BVBitwiseAnd,
                         _to_bv_expr(other, self.width, self.ctx), self)

    def __or__(self, other: Union['BitVecExpr', int]) -> 'BitVecExpr':
        return _bv_binop('or', BVBitwiseOr, self,
                         _to_bv_expr(other, self.width, self.ctx))

    def __ror__(self, other: int) -> 'BitVecExpr':
        return _bv_binop('or', BVBitwiseOr,
                         _to_bv_expr(other, self.width, self.ctx), self)

    def __xor__(self, other: Union['BitVecExpr', int]) -> 'BitVecExpr':
        return _bv_binop('xor', BVBitwiseXor, self,
                         _to_bv_expr(other, self.width, self.ctx))

    def __rxor__(self, other: int) -> 'BitVecExpr':
        return _bv_binop('xor', BVBitwiseXor,
                         _to_bv_expr(other, self.width, self.ctx), self)

    def __invert__(self) -> 'BitVecExpr':
        return BVBitwiseNot(self)

    def __lshift__(self, shift) -> 'BitVecExpr':
        return BVShiftLeft(self, _shift_operand(shift))

    def __rshift__(self, shift) -> 'BitVecExpr':
        return BVShiftRightLogical(self, _shift_operand(shift))

    def ashr(self, shift) -> 'BitVecExpr':
        """Арифметический сдвиг вправо (bvashr). Отличается от >> — тот ЛОГИЧЕСКИЙ,
        как LShR в z3 (в самом z3 оператор >> арифметический, это расхождение API)."""
        return BVShiftRightArithmetic(self, _shift_operand(shift))

    def udiv(self, other) -> 'BitVecExpr':
        return BVUDiv(self, _to_bv_expr(other, self.width, self.ctx))

    def urem(self, other) -> 'BitVecExpr':
        return BVURem(self, _to_bv_expr(other, self.width, self.ctx))

    def sdiv(self, other) -> 'BitVecExpr':
        """Знаковое деление bvsdiv."""
        return BVDiv(self, _to_bv_expr(other, self.width, self.ctx))

    def srem(self, other) -> 'BitVecExpr':
        """Знаковый остаток bvsrem."""
        return BVRem(self, _to_bv_expr(other, self.width, self.ctx))

    # Comparisons (Produce BoolExpr)
    def __eq__(self, other: Union['BitVecExpr', int]) -> BoolExpr:
        o = _to_bv_expr(other, self.width, self.ctx)
        masked = _simplify_masked_eq(self, o)
        if masked is not None:
            return masked
        return BVEq(self, o)

    def __ne__(self, other: Union['BitVecExpr', int]) -> BoolExpr:
        return Not(BVEq(self, _to_bv_expr(other, self.width, self.ctx)))

    def __lt__(self, other: Union['BitVecExpr', int]) -> BoolExpr:
        """По умолчанию беззнаковое сравнение (Unsigned Less Than)."""
        return ULT(self, _to_bv_expr(other, self.width, self.ctx))

    def __le__(self, other: Union['BitVecExpr', int]) -> BoolExpr:
        return ULE(self, _to_bv_expr(other, self.width, self.ctx))

    def __gt__(self, other: Union['BitVecExpr', int]) -> BoolExpr:
        return UGT(self, _to_bv_expr(other, self.width, self.ctx))

    def __ge__(self, other: Union['BitVecExpr', int]) -> BoolExpr:
        return UGE(self, _to_bv_expr(other, self.width, self.ctx))

    # Bit manipulation methods
    def extract(self, high: int, low: int) -> 'BitVecExpr':
        """Срез битов [low..high] включительно."""
        return BVExtract(self, high, low)

    def concat(self, other: 'BitVecExpr') -> 'BitVecExpr':
        """Конкатенация битовых векторов."""
        return BVConcat(self, other)

    def zero_extend(self, extra_bits: int) -> 'BitVecExpr':
        """Расширение нулями (Zero Extension)."""
        return BVZeroExtend(self, extra_bits)

    def sign_extend(self, extra_bits: int) -> 'BitVecExpr':
        """Расширение знаком (Sign Extension)."""
        return BVSignExtend(self, extra_bits)

    def rol(self, shift: int) -> 'BitVecExpr':
        """Циклический сдвиг влево."""
        return BVRotateLeft(self, shift)

    def ror(self, shift: int) -> 'BitVecExpr':
        """Циклический сдвиг вправо."""
        return BVRotateRight(self, shift)


class BitVecVar(BitVecExpr):
    def __init__(self, name: str, width: int, ctx: Optional[SMTContext] = None):
        super().__init__(width, ctx)
        self.name = name
        self._bits = [self.ctx.new_var() for _ in range(width)]
        self.ctx.register_named_expr(name, self)

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        return self._bits

    def __repr__(self):
        return f"BitVec({self.name}, {self.width})"


class BitVecValExpr(BitVecExpr):
    def __init__(self, val: int, width: int, ctx: Optional[SMTContext] = None):
        super().__init__(width, ctx)
        self.val = val & ((1 << width) - 1)

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        t = BitBlaster.true_lit(ctx)
        f = -t
        bits = []
        for i in range(self.width):
            if (self.val >> i) & 1:
                bits.append(t)
            else:
                bits.append(f)
        return bits

    def _eval_in_model(self, model) -> int:
        return self.val

    def __repr__(self):
        return f"BitVecVal({self.val}, {self.width})"


def BitVec(name: str, width: int, ctx: Optional[SMTContext] = None) -> BitVecVar:
    return BitVecVar(name, width, ctx)

def BitVecVal(val: int, width: int, ctx: Optional[SMTContext] = None) -> BitVecValExpr:
    return BitVecValExpr(val, width, ctx)


# ==============================================================================
# Word-level перезапись: упрощение ДО бит-бластинга
# ==============================================================================
# Каждый убранный здесь узел — это не сгенерированные вентили и клаузы. Именно
# отсутствие этого шага и есть главная причина отставания от z3/Bitwuzla.

def _const_of(e):
    """Значение, если выражение — константа, иначе None."""
    return e.val if isinstance(e, BitVecValExpr) else None


def _same(a, b) -> bool:
    """Структурное совпадение: тот же объект выражения (без дорогого сравнения)."""
    return a is b


def _simplify_bv(op: str, a, b):
    """Свёртка констант и тождества для бинарных BV-операций.

    Возвращает упрощённое выражение либо None, если применить нечего.
    Все правила точные (сохраняют семантику при любом значении переменных).
    """
    av, bv = _const_of(a), _const_of(b)
    w = a.width
    mask = (1 << w) - 1

    def const(v):
        return BitVecVal(v & mask, w, a.ctx)

    # --- 1. свёртка констант (обе стороны известны)
    if av is not None and bv is not None:
        if op == 'add':
            return const(av + bv)
        if op == 'sub':
            return const(av - bv)
        if op == 'mul':
            return const(av * bv)
        if op == 'and':
            return const(av & bv)
        if op == 'or':
            return const(av | bv)
        if op == 'xor':
            return const(av ^ bv)

    # --- 2. тождества
    if op == 'add':
        if av == 0:
            return b
        if bv == 0:
            return a
    elif op == 'sub':
        if bv == 0:
            return a
        if av == 0:
            return BVNeg(b)
        if _same(a, b):
            return const(0)
    elif op == 'mul':
        if av == 0 or bv == 0:
            return const(0)
        if av == 1:
            return b
        if bv == 1:
            return a
        # Умножение на степень двойки — это сдвиг (точно по модулю 2^w).
        # Снимает ЦЕЛЫЙ умножитель: главный вклад в размер CNF.
        if bv is not None and bv > 1 and (bv & (bv - 1)) == 0:
            return BVShiftLeft(a, bv.bit_length() - 1)
        if av is not None and av > 1 and (av & (av - 1)) == 0:
            return BVShiftLeft(b, av.bit_length() - 1)
    elif op == 'and':
        if av == 0 or bv == 0:
            return const(0)
        if av is not None and av == mask:
            return b
        if bv is not None and bv == mask:
            return a
        if _same(a, b):
            return a
    elif op == 'or':
        if av is not None and av == mask:
            return const(mask)
        if bv is not None and bv == mask:
            return const(mask)
        if av == 0:
            return b
        if bv == 0:
            return a
        if _same(a, b):
            return a
    elif op == 'xor':
        if av == 0:
            return b
        if bv == 0:
            return a
        if _same(a, b):
            return const(0)
    return None


def _bv_binop(op: str, cls, a, b):
    """Построить бинарную BV-операцию, по возможности упростив её заранее."""
    simplified = _simplify_bv(op, a, b)
    return simplified if simplified is not None else cls(a, b)


def _simplify_masked_eq(a, b):
    """(x & M) == C  ->  сравнение только по битам маски.

    Это повсеместный шаблон в сгенерированном коде (проверка младших байтов, флагов,
    полей). Без правила приходится строить полную схему операнда только для того,
    чтобы потом отрезать от неё 8 бит — вместе с ПОЛНЫМ умножителем внутри.

    Возвращает упрощённое выражение или None.
    """
    for and_e, const_e in ((a, b), (b, a)):
        if not isinstance(and_e, BVBitwiseAnd):
            continue
        mv = _const_of(and_e.a)
        inner = and_e.b
        if mv is None:
            mv = _const_of(and_e.b)
            inner = and_e.a
        if mv is None:
            continue
        cv = _const_of(const_e)
        if cv is None:
            continue
        w = and_e.width
        full = (1 << w) - 1
        # в C есть единицы вне маски — равенство невозможно
        if cv & ~mv & full:
            return BoolVal(False, a.ctx)
        # маска из младших подряд идущих бит: 0x1, 0x3, 0xFF, 0xFFFF ...
        if mv > 0 and (mv & (mv + 1)) == 0:
            low_bits = mv.bit_length()
            if low_bits >= w:
                return BVEq(inner, const_e)
            return BVEq(inner.extract(low_bits - 1, 0),
                        BitVecVal(cv & mv, low_bits, a.ctx))
    return None

def _shift_operand(shift):
    """Привести операнд сдвига к int (константа) или оставить выражением (переменный).

    Раньше константный и переменный сдвиги путались: BitVecVal попадал в
    shift_left_const, где сравнение `shift >= n` давало объект-выражение (истинный
    для Python), и функция ВСЕГДА возвращала нули. Теперь:
      * int / BitVecVal  -> константный сдвиг;
      * BitVecExpr         -> бочка-шифтер на переменную величину.
    """
    if isinstance(shift, BitVecValExpr):
        return shift.val
    if isinstance(shift, int) and not isinstance(shift, bool):
        return shift
    if isinstance(shift, BitVecExpr):
        return shift
    raise TypeError(
        f'операнд сдвига должен быть int, BitVecVal или BitVecExpr; '
        f'получено {type(shift).__name__}')


def _to_bv_expr(expr: Union[BitVecExpr, int], width: int, ctx: SMTContext) -> BitVecExpr:
    if isinstance(expr, BitVecExpr):
        return expr
    if isinstance(expr, int):
        return BitVecVal(expr, width, ctx)
    raise TypeError(f"Expected BitVecExpr or int, got {type(expr)}")


# ==============================================================================
# Operations on BitVectors
# ==============================================================================
class BVAdd(BitVecExpr):
    def __init__(self, a: BitVecExpr, b: BitVecExpr):
        super().__init__(max(a.width, b.width), a.ctx)
        self.a = a
        self.b = b

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        # Младшие n бит суммы зависят только от младших n бит слагаемых
        n = self.width
        sa, _ = BitBlaster.add_nbit(ctx, self.a._to_bits_upto(ctx, n),
                                    self.b._to_bits_upto(ctx, n))
        return sa[:n]

    def _to_bits_upto(self, ctx: SMTContext, n: int) -> List[int]:
        sa, _ = BitBlaster.add_nbit(ctx, self.a._to_bits_upto(ctx, n),
                                    self.b._to_bits_upto(ctx, n))
        return sa[:n]

    def _eval_in_model(self, model) -> int:
        mask = (1 << self.width) - 1
        return (model.eval(self.a) + model.eval(self.b)) & mask


class BVSub(BitVecExpr):
    def __init__(self, a: BitVecExpr, b: BitVecExpr):
        super().__init__(max(a.width, b.width), a.ctx)
        self.a = a
        self.b = b

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        n = self.width
        d, _ = BitBlaster.sub_nbit(ctx, self.a._to_bits_upto(ctx, n),
                                   self.b._to_bits_upto(ctx, n))
        return d[:n]

    def _to_bits_upto(self, ctx: SMTContext, n: int) -> List[int]:
        d, _ = BitBlaster.sub_nbit(ctx, self.a._to_bits_upto(ctx, n),
                                   self.b._to_bits_upto(ctx, n))
        return d[:n]

    def _eval_in_model(self, model) -> int:
        mask = (1 << self.width) - 1
        return (model.eval(self.a) - model.eval(self.b)) & mask


class BVNeg(BitVecExpr):
    def __init__(self, a: BitVecExpr):
        super().__init__(a.width, a.ctx)
        self.a = a

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        return BitBlaster.neg_nbit(ctx, self.a._to_bits(ctx))

    def _eval_in_model(self, model) -> int:
        mask = (1 << self.width) - 1
        return (-model.eval(self.a)) & mask


class BVMul(BitVecExpr):
    def __init__(self, a: BitVecExpr, b: BitVecExpr):
        super().__init__(max(a.width, b.width), a.ctx)
        self.a = a
        self.b = b

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        # Младшие n бит произведения зависят только от младших n бит сомножителей
        n = self.width
        return BitBlaster.mul_nbit(ctx, self.a._to_bits_upto(ctx, n),
                                   self.b._to_bits_upto(ctx, n))[:n]

    def _to_bits_upto(self, ctx: SMTContext, n: int) -> List[int]:
        return BitBlaster.mul_nbit(ctx, self.a._to_bits_upto(ctx, n),
                                   self.b._to_bits_upto(ctx, n))[:n]

    def _eval_in_model(self, model) -> int:
        mask = (1 << self.width) - 1
        return (model.eval(self.a) * model.eval(self.b)) & mask


class BVBitwiseAnd(BitVecExpr):
    def __init__(self, a: BitVecExpr, b: BitVecExpr):
        super().__init__(max(a.width, b.width), a.ctx)
        self.a = a
        self.b = b

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        a_bits = self.a._to_bits(ctx)
        b_bits = self.b._to_bits(ctx)
        return [BitBlaster.gate_and(ctx, a_bits[i], b_bits[i]) for i in range(self.width)]

    def _eval_in_model(self, model) -> int:
        return model.eval(self.a) & model.eval(self.b)


class BVBitwiseOr(BitVecExpr):
    def __init__(self, a: BitVecExpr, b: BitVecExpr):
        super().__init__(max(a.width, b.width), a.ctx)
        self.a = a
        self.b = b

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        a_bits = self.a._to_bits(ctx)
        b_bits = self.b._to_bits(ctx)
        return [BitBlaster.gate_or(ctx, a_bits[i], b_bits[i]) for i in range(self.width)]

    def _eval_in_model(self, model) -> int:
        return model.eval(self.a) | model.eval(self.b)


class BVBitwiseXor(BitVecExpr):
    def __init__(self, a: BitVecExpr, b: BitVecExpr):
        super().__init__(max(a.width, b.width), a.ctx)
        self.a = a
        self.b = b

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        a_bits = self.a._to_bits(ctx)
        b_bits = self.b._to_bits(ctx)
        return [BitBlaster.gate_xor(ctx, a_bits[i], b_bits[i]) for i in range(self.width)]

    def _eval_in_model(self, model) -> int:
        return model.eval(self.a) ^ model.eval(self.b)


class BVBitwiseNot(BitVecExpr):
    def __init__(self, a: BitVecExpr):
        super().__init__(a.width, a.ctx)
        self.a = a

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        return [-bit for bit in self.a._to_bits(ctx)]

    def _eval_in_model(self, model) -> int:
        mask = (1 << self.width) - 1
        return (~model.eval(self.a)) & mask


class BVShiftLeft(BitVecExpr):
    def __init__(self, a: BitVecExpr, shift: int):
        super().__init__(a.width, a.ctx)
        self.a = a
        self.shift = shift

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        a = self.a._to_bits(ctx)
        if isinstance(self.shift, int):
            return BitBlaster.shift_left_const(ctx, a, self.shift)
        # сдвиг на ПЕРЕМЕННУЮ величину — бочка-шифтер
        return BitBlaster.shift_left_var(ctx, a, self.shift._to_bits(ctx))

    def _eval_in_model(self, model) -> int:
        mask = (1 << self.width) - 1
        sh = self.shift if isinstance(self.shift, int) else model.eval(self.shift)
        return (model.eval(self.a) << sh) & mask


class BVShiftRightLogical(BitVecExpr):
    def __init__(self, a: BitVecExpr, shift):
        super().__init__(a.width, a.ctx)
        self.a = a
        self.shift = shift

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        a = self.a._to_bits(ctx)
        if isinstance(self.shift, int):
            return BitBlaster.shift_right_logical_const(ctx, a, self.shift)
        return BitBlaster.shift_right_logical_var(ctx, a, self.shift._to_bits(ctx))

    def _eval_in_model(self, model) -> int:
        sh = self.shift if isinstance(self.shift, int) else model.eval(self.shift)
        return model.eval(self.a) >> sh


class BVShiftRightArithmetic(BitVecExpr):
    """Арифметический сдвиг вправо (с сохранением знака) — bvashr в SMT-LIB."""
    def __init__(self, a: BitVecExpr, shift):
        super().__init__(a.width, a.ctx)
        self.a = a
        self.shift = shift

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        a = self.a._to_bits(ctx)
        if isinstance(self.shift, int):
            return BitBlaster.shift_right_arithmetic_const(ctx, a, self.shift)
        return BitBlaster.shift_right_arithmetic_var(ctx, a, self.shift._to_bits(ctx))

    def _eval_in_model(self, model) -> int:
        sh = self.shift if isinstance(self.shift, int) else model.eval(self.shift)
        v = model.eval(self.a)
        w = self.width
        if v >= (1 << (w - 1)):      # отрицательное в доп. коде
            v -= (1 << w)
        return (v >> sh) & ((1 << w) - 1)


class BVUDiv(BitVecExpr):
    """Беззнаковое деление bvudiv."""
    def __init__(self, a: BitVecExpr, b: BitVecExpr):
        super().__init__(a.width, a.ctx)
        self.a = a
        self.b = b

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        q, _r = BitBlaster.udiv_urem(ctx, self.a._to_bits(ctx), self.b._to_bits(ctx))
        return q

    def _eval_in_model(self, model) -> int:
        av, bv = model.eval(self.a), model.eval(self.b)
        mask = (1 << self.width) - 1
        return mask if bv == 0 else (av // bv) & mask


class BVURem(BitVecExpr):
    """Беззнаковый остаток bvurem."""
    def __init__(self, a: BitVecExpr, b: BitVecExpr):
        super().__init__(a.width, a.ctx)
        self.a = a
        self.b = b

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        _q, r = BitBlaster.udiv_urem(ctx, self.a._to_bits(ctx), self.b._to_bits(ctx))
        return r

    def _eval_in_model(self, model) -> int:
        av, bv = model.eval(self.a), model.eval(self.b)
        return av if bv == 0 else av % bv


class BVDiv(BitVecExpr):
    """Знаковое деление bvsdiv (усечённое к нулю)."""
    def __init__(self, a: BitVecExpr, b: BitVecExpr):
        super().__init__(a.width, a.ctx)
        self.a = a
        self.b = b

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        q, _r = BitBlaster.sdiv_srem(ctx, self.a._to_bits(ctx), self.b._to_bits(ctx))
        return q

    def _eval_in_model(self, model) -> int:
        return _ref_sdiv(model.eval(self.a), model.eval(self.b), self.width)


class BVRem(BitVecExpr):
    """Знаковый остаток bvsrem (знак делимого)."""
    def __init__(self, a: BitVecExpr, b: BitVecExpr):
        super().__init__(a.width, a.ctx)
        self.a = a
        self.b = b

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        _q, r = BitBlaster.sdiv_srem(ctx, self.a._to_bits(ctx), self.b._to_bits(ctx))
        return r

    def _eval_in_model(self, model) -> int:
        return _ref_srem(model.eval(self.a), model.eval(self.b), self.width)


def _signed(v: int, w: int) -> int:
    return v - (1 << w) if v >= (1 << (w - 1)) else v


def _ref_sdiv(av: int, bv: int, w: int) -> int:
    """Эталон bvsdiv по семантике SMT-LIB."""
    mask = (1 << w) - 1
    a, b = _signed(av, w), _signed(bv, w)
    if b == 0:
        return 1 if a < 0 else mask          # -1 при a >= 0
    q = abs(a) // abs(b)
    if (a < 0) != (b < 0):
        q = -q
    return q & mask


def _ref_srem(av: int, bv: int, w: int) -> int:
    """Эталон bvsrem: остаток имеет знак делимого."""
    mask = (1 << w) - 1
    a, b = _signed(av, w), _signed(bv, w)
    if b == 0:
        return av
    r = abs(a) % abs(b)
    if a < 0:
        r = -r
    return r & mask


class BVRotateLeft(BitVecExpr):
    def __init__(self, a: BitVecExpr, shift: int):
        super().__init__(a.width, a.ctx)
        self.a = a
        self.shift = shift

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        return BitBlaster.rotate_left_const(self.a._to_bits(ctx), self.shift)

    def _eval_in_model(self, model) -> int:
        v = model.eval(self.a)
        s = self.shift % self.width
        mask = (1 << self.width) - 1
        return ((v << s) | (v >> (self.width - s))) & mask


class BVRotateRight(BitVecExpr):
    def __init__(self, a: BitVecExpr, shift: int):
        super().__init__(a.width, a.ctx)
        self.a = a
        self.shift = shift

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        return BitBlaster.rotate_right_const(self.a._to_bits(ctx), self.shift)

    def _eval_in_model(self, model) -> int:
        v = model.eval(self.a)
        s = self.shift % self.width
        mask = (1 << self.width) - 1
        return ((v >> s) | (v << (self.width - s))) & mask


class BVExtract(BitVecExpr):
    def __init__(self, a: BitVecExpr, high: int, low: int):
        if not (0 <= low <= high < a.width):
            raise ValueError(f"Invalid extract bounds: high={high}, low={low} for width={a.width}")
        super().__init__(high - low + 1, a.ctx)
        self.a = a
        self.high = high
        self.low = low

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        # Достраиваем только те биты операнда, которые реально нужны
        return self.a._to_bits_upto(ctx, self.high + 1)[self.low:self.high + 1]

    def _to_bits_upto(self, ctx: SMTContext, n: int) -> List[int]:
        hi = min(self.high, self.low + n - 1)
        return self.a._to_bits_upto(ctx, hi + 1)[self.low:hi + 1]

    def _eval_in_model(self, model) -> int:
        v = model.eval(self.a)
        return (v >> self.low) & ((1 << self.width) - 1)


class BVConcat(BitVecExpr):
    def __init__(self, high_expr: BitVecExpr, low_expr: BitVecExpr):
        super().__init__(high_expr.width + low_expr.width, high_expr.ctx)
        self.high_expr = high_expr
        self.low_expr = low_expr

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        # В нашей конвенции младшие биты идут первыми: [low_bits, high_bits]
        return self.low_expr._to_bits(ctx) + self.high_expr._to_bits(ctx)

    def _to_bits_upto(self, ctx: SMTContext, n: int) -> List[int]:
        lo_len = self.low_expr.width
        if n <= lo_len:
            return self.low_expr._to_bits_upto(ctx, n)
        return (self.low_expr._to_bits(ctx)
                + self.high_expr._to_bits_upto(ctx, n - lo_len))

    def _eval_in_model(self, model) -> int:
        h = model.eval(self.high_expr)
        l = model.eval(self.low_expr)
        return (h << self.low_expr.width) | l


def Concat(high_expr: BitVecExpr, low_expr: BitVecExpr) -> BitVecExpr:
    return BVConcat(high_expr, low_expr)

def Extract(high: int, low: int, expr: BitVecExpr) -> BitVecExpr:
    return expr.extract(high, low)


class BVZeroExtend(BitVecExpr):
    def __init__(self, a: BitVecExpr, extra_bits: int):
        super().__init__(a.width + extra_bits, a.ctx)
        self.a = a
        self.extra_bits = extra_bits

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        f = BitBlaster.false_lit(ctx)
        return self.a._to_bits(ctx) + [f] * self.extra_bits

    def _to_bits_upto(self, ctx: SMTContext, n: int) -> List[int]:
        if n <= self.a.width:
            return self.a._to_bits_upto(ctx, n)
        f = BitBlaster.false_lit(ctx)
        return self.a._to_bits(ctx) + [f] * (n - self.a.width)

    def _eval_in_model(self, model) -> int:
        return model.eval(self.a)


class BVSignExtend(BitVecExpr):
    def __init__(self, a: BitVecExpr, extra_bits: int):
        super().__init__(a.width + extra_bits, a.ctx)
        self.a = a
        self.extra_bits = extra_bits

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        a_bits = self.a._to_bits(ctx)
        msb = a_bits[-1]
        return a_bits + [msb] * self.extra_bits

    def _eval_in_model(self, model) -> int:
        v = model.eval(self.a)
        if v & (1 << (self.a.width - 1)):
            # Отрицательное число
            ext_mask = ((1 << (self.width)) - 1) ^ ((1 << self.a.width) - 1)
            return v | ext_mask
        return v


def ZeroExtend(extra_bits: int, expr: BitVecExpr) -> BitVecExpr:
    return expr.zero_extend(extra_bits)

def SignExtend(extra_bits: int, expr: BitVecExpr) -> BitVecExpr:
    return expr.sign_extend(extra_bits)


# ==============================================================================
# Comparators (BitVector -> BoolExpr)
# ==============================================================================
class BVEq(BoolExpr):
    def __init__(self, a: BitVecExpr, b: BitVecExpr):
        super().__init__(a.ctx)
        self.a = a
        self.b = b

    def _build_lit(self, ctx: SMTContext) -> int:
        return BitBlaster.equal_nbit(ctx, self.a._to_bits(ctx), self.b._to_bits(ctx))

    def _eval_in_model(self, model) -> bool:
        return model.eval(self.a) == model.eval(self.b)

    def __repr__(self):
        return f"({self.a} == {self.b})"


class BVULT(BoolExpr):
    """Unsigned Less Than: a < b"""
    def __init__(self, a: BitVecExpr, b: BitVecExpr):
        super().__init__(a.ctx)
        self.a = a
        self.b = b

    def _build_lit(self, ctx: SMTContext) -> int:
        return BitBlaster.unsigned_lt(ctx, self.a._to_bits(ctx), self.b._to_bits(ctx))

    def _eval_in_model(self, model) -> bool:
        return model.eval(self.a) < model.eval(self.b)

    def __repr__(self):
        return f"({self.a} <_u {self.b})"


class BVSLT(BoolExpr):
    """Signed Less Than: a < b (signed)"""
    def __init__(self, a: BitVecExpr, b: BitVecExpr):
        super().__init__(a.ctx)
        self.a = a
        self.b = b

    def _build_lit(self, ctx: SMTContext) -> int:
        return BitBlaster.signed_lt(ctx, self.a._to_bits(ctx), self.b._to_bits(ctx))

    def _eval_in_model(self, model) -> bool:
        def to_signed(v, w):
            if v & (1 << (w - 1)):
                return v - (1 << w)
            return v
        return to_signed(model.eval(self.a), self.a.width) < to_signed(model.eval(self.b), self.b.width)

    def __repr__(self):
        return f"({self.a} <_s {self.b})"


def ULT(a: BitVecExpr, b: BitVecExpr) -> BoolExpr: return BVULT(a, b)
def ULE(a: BitVecExpr, b: BitVecExpr) -> BoolExpr: return Or(ULT(a, b), a == b)
def UGT(a: BitVecExpr, b: BitVecExpr) -> BoolExpr: return ULT(b, a)
def UGE(a: BitVecExpr, b: BitVecExpr) -> BoolExpr: return Or(ULT(b, a), a == b)

def SLT(a: BitVecExpr, b: BitVecExpr) -> BoolExpr: return BVSLT(a, b)
def SLE(a: BitVecExpr, b: BitVecExpr) -> BoolExpr: return Or(SLT(a, b), a == b)
def SGT(a: BitVecExpr, b: BitVecExpr) -> BoolExpr: return SLT(b, a)
def SGE(a: BitVecExpr, b: BitVecExpr) -> BoolExpr: return Or(SLT(b, a), a == b)


# ==============================================================================
# If-Then-Else (ITE)
# ==============================================================================
class BVITE(BitVecExpr):
    def __init__(self, cond: BoolExpr, then_expr: BitVecExpr, else_expr: BitVecExpr):
        super().__init__(max(then_expr.width, else_expr.width), then_expr.ctx)
        self.cond = cond
        self.then_expr = then_expr
        self.else_expr = else_expr

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        c_lit = self.cond._to_bool_lit(ctx)
        t_bits = self.then_expr._to_bits(ctx)
        e_bits = self.else_expr._to_bits(ctx)
        return BitBlaster.mux_nbit(ctx, c_lit, t_bits, e_bits)

    def _eval_in_model(self, model) -> int:
        if model.eval(self.cond):
            return model.eval(self.then_expr)
        else:
            return model.eval(self.else_expr)


class BoolITE(BoolExpr):
    def __init__(self, cond: BoolExpr, then_expr: BoolExpr, else_expr: BoolExpr):
        super().__init__(then_expr.ctx)
        self.cond = cond
        self.then_expr = then_expr
        self.else_expr = else_expr

    def _build_lit(self, ctx: SMTContext) -> int:
        c_lit = self.cond._to_bool_lit(ctx)
        t_lit = self.then_expr._to_bool_lit(ctx)
        e_lit = self.else_expr._to_bool_lit(ctx)
        return BitBlaster.gate_mux(ctx, c_lit, t_lit, e_lit)

    def _eval_in_model(self, model) -> bool:
        if model.eval(self.cond):
            return model.eval(self.then_expr)
        else:
            return model.eval(self.else_expr)


def ITE(cond: Union[BoolExpr, bool], then_val: Any, else_val: Any) -> Any:
    """Условный оператор (If-Then-Else)."""
    from .int_theory import IntExpr, _to_int_expr
    c = _to_bool_expr(cond, get_default_context())
    if isinstance(then_val, IntExpr) or isinstance(else_val, IntExpr):
        w = then_val.width if isinstance(then_val, IntExpr) else else_val.width
        t_int = _to_int_expr(then_val, w, c.ctx)
        e_int = _to_int_expr(else_val, w, c.ctx)
        return IntExpr(BVITE(c, t_int._bv, e_int._bv), w)
    if isinstance(then_val, BitVecExpr) or isinstance(else_val, BitVecExpr) or (isinstance(then_val, int) and isinstance(else_val, int)):
        w = 32
        if isinstance(then_val, BitVecExpr):
            w = max(w, then_val.width)
        elif isinstance(then_val, int):
            w = max(w, then_val.bit_length() + 1)
            
        if isinstance(else_val, BitVecExpr):
            w = max(w, else_val.width)
        elif isinstance(else_val, int):
            w = max(w, else_val.bit_length() + 1)
            
        t_bv = _to_bv_expr(then_val, w, c.ctx)
        e_bv = _to_bv_expr(else_val, w, c.ctx)
        return BVITE(c, t_bv, e_bv)
    elif isinstance(then_val, (BoolExpr, bool)) and isinstance(else_val, (BoolExpr, bool)):
        t_b = _to_bool_expr(then_val, c.ctx)
        e_b = _to_bool_expr(else_val, c.ctx)
        return BoolITE(c, t_b, e_b)
    else:
        raise TypeError(f"Unsupported types for ITE: {type(then_val)}, {type(else_val)}")

