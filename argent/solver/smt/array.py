# -*- coding: utf-8 -*-
"""
Theory of Arrays and Memory (QF_ABV).
Models memory operations: select (load) and store.
Implements Read-Over-Write (ROW) lemma synthesis and array extensionality.
"""

from typing import Optional, Union, Dict, List, Any, Tuple
from .ast import ASTExpr, BitVecExpr, BitVec, _to_bv_expr, ITE, get_default_context
from .context import SMTContext

class ArrayExpr(ASTExpr):
    """Базовый класс массива / памяти (Array of Bit-Vectors)."""
    def __init__(self, index_width: int, value_width: int, ctx: Optional[SMTContext] = None):
        super().__init__(ctx)
        self.index_width = index_width
        self.value_width = value_width

    def select(self, index: Union[BitVecExpr, int]) -> BitVecExpr:
        """Чтение из массива (load / read): arr[index]"""
        idx_bv = _to_bv_expr(index, self.index_width, self.ctx)
        return ArraySelect(self, idx_bv)

    def store(self, index: Union[BitVecExpr, int], value: Union[BitVecExpr, int]) -> 'ArrayExpr':
        """Запись в массив (store / write): возвращает новый массив с обновленным значением."""
        idx_bv = _to_bv_expr(index, self.index_width, self.ctx)
        val_bv = _to_bv_expr(value, self.value_width, self.ctx)
        return ArrayStore(self, idx_bv, val_bv)

    def __getitem__(self, index: Union[BitVecExpr, int]) -> BitVecExpr:
        return self.select(index)


class ArrayVar(ArrayExpr):
    """Именованный базовый массив."""
    def __init__(self, name: str, index_width: int, value_width: int, ctx: Optional[SMTContext] = None):
        super().__init__(index_width, value_width, ctx)
        self.name = name
        self._reads: List[Tuple[BitVecExpr, BitVecExpr]] = []
        self.ctx.register_named_expr(name, self)
        # Контекст должен знать о массиве, чтобы pop() откатил _reads
        # вместе с номерами переменных, на которые они ссылаются.
        self.ctx.register_array(self)

    def _get_read_val(self, index: BitVecExpr) -> BitVecExpr:
        # Для базового массива создаем новую переменную значения и добавляем конгруэнтность
        val_bv = BitVec(f"{self.name}_at_{len(self._reads)}", self.value_width, self.ctx)
        
        # Аксиома конгруэнтности: если индексы равны, значения равны
        for prev_idx, prev_val in self._reads:
            # (index == prev_idx) >> (val_bv == prev_val)
            cond = (index == prev_idx)
            # Добавляем в солвер: cond -> (val_bv == prev_val)
            clause_expr = cond >> (val_bv == prev_val)
            lit = clause_expr._to_bool_lit(self.ctx)
            self.ctx.add_clause(lit)

        self._reads.append((index, val_bv))
        return val_bv

    def _eval_in_model(self, model) -> Dict[int, int]:
        result = {}
        for idx_expr, val_expr in self._reads:
            idx = model.eval(idx_expr)
            val = model.eval(val_expr)
            result[idx] = val
        return result

    def __repr__(self):
        return f"Array({self.name}, {self.index_width} -> {self.value_width})"


class ArrayStore(ArrayExpr):
    """Массив после операции store(A, i, v)."""
    def __init__(self, base_array: ArrayExpr, index: BitVecExpr, value: BitVecExpr):
        super().__init__(base_array.index_width, base_array.value_width, base_array.ctx)
        self.base_array = base_array
        self.index = index
        self.value = value

    def _eval_in_model(self, model) -> Dict[int, int]:
        base_dict = model.eval(self.base_array)
        idx = model.eval(self.index)
        val = model.eval(self.value)
        updated = dict(base_dict)
        updated[idx] = val
        return updated

    def __repr__(self):
        return f"Store({self.base_array}, {self.index}, {self.value})"


class ArraySelect(BitVecExpr):
    """Выражение чтения: select(arr, idx) -> BitVecExpr."""
    def __init__(self, array: ArrayExpr, index: BitVecExpr):
        super().__init__(array.value_width, array.ctx)
        self.array = array
        self.index = index
        self._inner_expr: Optional[BitVecExpr] = None
        # Эпоха, в которой посчитан кэш. После pop() номера переменных
        # переиспользуются, поэтому кэш, построенный до отката, недействителен.
        self._inner_epoch: int = -1

    def _get_inner_expr(self) -> BitVecExpr:
        if self._inner_expr is None or self._inner_epoch != self.ctx.epoch:
            self._inner_epoch = self.ctx.epoch
            # Разворачиваем через Read-Over-Write (ROW) леммы
            curr = self.array
            if isinstance(curr, ArrayStore):
                # select(store(A, i, v), j) -> ITE(i == j, v, select(A, j))
                self._inner_expr = ITE(curr.index == self.index, curr.value, ArraySelect(curr.base_array, self.index))
            elif isinstance(curr, ArrayVar):
                self._inner_expr = curr._get_read_val(self.index)
            else:
                raise TypeError(f"Unknown array type {type(curr)}")
        return self._inner_expr

    def _build_bits(self, ctx: SMTContext) -> List[int]:
        inner = self._get_inner_expr()
        return inner._to_bits(ctx)

    def _eval_in_model(self, model) -> int:
        if self._inner_expr is not None and self._inner_epoch == self.ctx.epoch:
            return model.eval(self._inner_expr)
        if isinstance(self.array, ArrayVar):
            target_idx = model.eval(self.index)
            for prev_idx, prev_val in self.array._reads:
                if model.eval(prev_idx) == target_idx:
                    return model.eval(prev_val)
        inner = self._get_inner_expr()
        return model.eval(inner)

    def __repr__(self):
        return f"{self.array}[{self.index}]"


def Array(name: str, index_width: int, value_width: int, ctx: Optional[SMTContext] = None) -> ArrayVar:
    return ArrayVar(name, index_width, value_width, ctx)

def Select(array: ArrayExpr, index: Union[BitVecExpr, int]) -> BitVecExpr:
    return array.select(index)

def Store(array: ArrayExpr, index: Union[BitVecExpr, int], value: Union[BitVecExpr, int]) -> ArrayExpr:
    return array.store(index, value)
