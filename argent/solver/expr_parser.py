"""Safe AST-based expression compiler targeting `argent.solver.smt` expressions."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from argent.solver.smt import ast as smt_ast
from argent.solver.smt.context import SMTContext
from argent.solver.smt.int_theory import IntExpr, IntVal


@dataclass
class VarSpec:
    name: str
    kind: str  # "bool" | "int" | "bv" | "enum"
    expr: Any
    width: int = 0
    min_val: Optional[int] = None
    max_val: Optional[int] = None
    enum_values: Optional[List[str]] = None
    enum_to_idx: Optional[Dict[str, int]] = None


class ExprParseError(ValueError):
    """Raised when a DSL expression cannot be compiled safely."""


def _is_bool_expr(val: Any) -> bool:
    return isinstance(val, (bool, smt_ast.BoolExpr))


def _to_bool(val: Any, ctx: SMTContext) -> smt_ast.BoolExpr:
    if isinstance(val, bool):
        return smt_ast.BoolVal(val, ctx=ctx)
    if isinstance(val, smt_ast.BoolExpr):
        return val
    raise ExprParseError(f"Expected boolean expression, got {type(val).__name__}")


def _coerce_numeric_pair(left: Any, right: Any, ctx: SMTContext, int_width: int) -> Tuple[Any, Any]:
    """Align Python ints or enum literals with IntExpr / BitVecExpr / VarSpec."""
    if isinstance(left, IntExpr) and isinstance(right, int) and not isinstance(right, bool):
        return left, IntVal(right, width=left.width, ctx=ctx)
    if isinstance(right, IntExpr) and isinstance(left, int) and not isinstance(left, bool):
        return IntVal(left, width=right.width, ctx=ctx), right
    if isinstance(left, smt_ast.BitVecExpr) and isinstance(right, int) and not isinstance(right, bool):
        return left, smt_ast.BitVecVal(right, left.width, ctx=ctx)
    if isinstance(right, smt_ast.BitVecExpr) and isinstance(left, int) and not isinstance(left, bool):
        return smt_ast.BitVecVal(left, right.width, ctx=ctx), right
    if isinstance(left, bool) and isinstance(right, smt_ast.BoolExpr):
        return smt_ast.BoolVal(left, ctx=ctx), right
    if isinstance(right, bool) and isinstance(left, smt_ast.BoolExpr):
        return left, smt_ast.BoolVal(right, ctx=ctx)
    if isinstance(left, int) and isinstance(right, int) and not isinstance(left, bool) and not isinstance(right, bool):
        return IntVal(left, width=int_width, ctx=ctx), IntVal(right, width=int_width, ctx=ctx)
    return left, right


def _cardinality_clauses(bools: Sequence[Any], k: int, mode: str, ctx: SMTContext) -> smt_ast.BoolExpr:
    """Encode at_most_k / at_least_k / exactly_k over boolean expressions using 0/1 integer sum."""
    n = len(bools)
    if k < 0:
        if mode == "at_least":
            return smt_ast.BoolVal(True, ctx=ctx)
        return smt_ast.BoolVal(False, ctx=ctx)
    if k > n:
        if mode == "at_most":
            return smt_ast.BoolVal(True, ctx=ctx)
        return smt_ast.BoolVal(False, ctx=ctx)
    if n == 0:
        if mode == "at_most":
            return smt_ast.BoolVal(True, ctx=ctx)
        if mode == "at_least":
            return smt_ast.BoolVal(k <= 0, ctx=ctx)
        return smt_ast.BoolVal(k == 0, ctx=ctx)

    # Small direct encodings avoid bit-vector adders when unnecessary.
    bexprs = [_to_bool(b, ctx) for b in bools]
    if mode == "at_most" and k == 0:
        return smt_ast.And(*[smt_ast.Not(b, ctx=ctx) for b in bexprs], ctx=ctx)
    if mode == "at_least" and k == 1:
        return smt_ast.Or(*bexprs, ctx=ctx)
    if mode == "at_least" and k == n:
        return smt_ast.And(*bexprs, ctx=ctx)
    if mode == "exactly" and k == 0:
        return smt_ast.And(*[smt_ast.Not(b, ctx=ctx) for b in bexprs], ctx=ctx)
    if mode == "exactly" and k == n:
        return smt_ast.And(*bexprs, ctx=ctx)
    if mode == "at_most" and k == 1 and n <= 16:
        pairs = [
            smt_ast.Or(smt_ast.Not(bexprs[i], ctx=ctx), smt_ast.Not(bexprs[j], ctx=ctx), ctx=ctx)
            for i in range(n)
            for j in range(i + 1, n)
        ]
        return smt_ast.And(*pairs, ctx=ctx) if pairs else smt_ast.BoolVal(True, ctx=ctx)
    if mode == "exactly" and k == 1 and n <= 16:
        clauses = [smt_ast.Or(*bexprs, ctx=ctx)]
        for i in range(n):
            for j in range(i + 1, n):
                clauses.append(smt_ast.Or(smt_ast.Not(bexprs[i], ctx=ctx), smt_ast.Not(bexprs[j], ctx=ctx), ctx=ctx))
        return smt_ast.And(*clauses, ctx=ctx)

    # General sequential counter / bit-vector sum encoding (exact, O(n * log n)).
    w = max(8, (n + 2).bit_length() + 1)
    one = smt_ast.BitVecVal(1, w, ctx=ctx)
    zero = smt_ast.BitVecVal(0, w, ctx=ctx)
    acc = smt_ast.BitVecVal(0, w, ctx=ctx)
    for b in bexprs:
        acc = acc + smt_ast.ITE(b, one, zero)
    target = smt_ast.BitVecVal(k, w, ctx=ctx)
    if mode == "at_most":
        return smt_ast.ULE(acc, target)
    if mode == "at_least":
        return smt_ast.UGE(acc, target)
    return acc == target


class ExprCompiler:
    """Compiles safe Python-like boolean/arithmetic expressions to SMT AST."""

    def __init__(self, ctx: SMTContext, vars_map: Mapping[str, VarSpec], int_width: int = 16) -> None:
        self.ctx = ctx
        self.vars_map = vars_map
        self.int_width = int_width

    def compile(self, expr_str: str) -> Any:
        if not isinstance(expr_str, str) or not expr_str.strip():
            raise ExprParseError("Expression must be a non-empty string.")
        try:
            tree = ast.parse(expr_str.strip(), mode="eval")
        except SyntaxError as exc:
            hint = ""
            if "=>" in expr_str or "->" in expr_str:
                hint = " Use 'implies(a, b)' instead of '=>' or '->'."
            elif "&&" in expr_str or "||" in expr_str:
                hint = " Use Python 'and' / 'or' / 'not' operators."
            raise ExprParseError(f"Syntax error in expression {expr_str!r}: {exc.msg}.{hint}") from exc
        return self._eval_node(tree.body)

    def compile_bool(self, expr_str: str) -> smt_ast.BoolExpr:
        return _to_bool(self.compile(expr_str), self.ctx)

    def _resolve_enum_literal(self, spec: VarSpec, other: Any) -> Optional[IntExpr]:
        if spec.kind != "enum" or not spec.enum_to_idx:
            return None
        if isinstance(other, str):
            if other not in spec.enum_to_idx:
                raise ExprParseError(
                    f"Unknown enum value {other!r} for {spec.name!r}; allowed: {spec.enum_values}"
                )
            return IntVal(spec.enum_to_idx[other], width=self.int_width, ctx=self.ctx)
        return None

    def _compare(self, op: ast.cmpop, left_raw: Any, right_raw: Any, left_node: ast.AST, right_node: ast.AST) -> smt_ast.BoolExpr:
        # Handle enum comparisons (`state == 'ready'` or bare identifier `state == ready`)
        if isinstance(left_node, ast.Name) and left_node.id in self.vars_map:
            spec = self.vars_map[left_node.id]
            if spec.kind == "enum" and isinstance(right_node, (ast.Constant, ast.Name)) and not (
                isinstance(right_node, ast.Name) and right_node.id in self.vars_map
            ):
                key = right_node.id if isinstance(right_node, ast.Name) else right_raw
                lit_expr = self._resolve_enum_literal(spec, key)
                if lit_expr is not None:
                    right_raw = lit_expr
        if isinstance(right_node, ast.Name) and right_node.id in self.vars_map:
            spec = self.vars_map[right_node.id]
            if spec.kind == "enum" and isinstance(left_node, (ast.Constant, ast.Name)) and not (
                isinstance(left_node, ast.Name) and left_node.id in self.vars_map
            ):
                key = left_node.id if isinstance(left_node, ast.Name) else left_raw
                lit_expr = self._resolve_enum_literal(spec, key)
                if lit_expr is not None:
                    left_raw = lit_expr

        left, right = _coerce_numeric_pair(left_raw, right_raw, self.ctx, self.int_width)

        if isinstance(op, ast.Eq):
            if _is_bool_expr(left) and _is_bool_expr(right):
                return smt_ast.BoolEq(_to_bool(left, self.ctx), _to_bool(right, self.ctx))
            return _to_bool(left == right, self.ctx)
        if isinstance(op, ast.NotEq):
            if _is_bool_expr(left) and _is_bool_expr(right):
                return smt_ast.Not(smt_ast.BoolEq(_to_bool(left, self.ctx), _to_bool(right, self.ctx)), ctx=self.ctx)
            return _to_bool(left != right, self.ctx)
        if isinstance(op, ast.Lt):
            return _to_bool(left < right, self.ctx)
        if isinstance(op, ast.LtE):
            return _to_bool(left <= right, self.ctx)
        if isinstance(op, ast.Gt):
            return _to_bool(left > right, self.ctx)
        if isinstance(op, ast.GtE):
            return _to_bool(left >= right, self.ctx)
        raise ExprParseError(f"Unsupported comparison operator: {type(op).__name__}")

    def _eval_node(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (bool, int, str)):
                return node.value
            raise ExprParseError(f"Unsupported constant type: {type(node.value).__name__}")

        if isinstance(node, ast.Name):
            ident = node.id
            if ident in ("True", "true"):
                return True
            if ident in ("False", "false"):
                return False
            if ident in self.vars_map:
                return self.vars_map[ident].expr
            raise ExprParseError(f"Unknown variable or symbol: {ident!r}")

        if isinstance(node, ast.List) or isinstance(node, ast.Tuple):
            return [self._eval_node(e) for e in node.elts]

        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand)
            if isinstance(node.op, ast.Not):
                return smt_ast.Not(_to_bool(operand, self.ctx), ctx=self.ctx)
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.Invert):
                if _is_bool_expr(operand):
                    return smt_ast.Not(_to_bool(operand, self.ctx), ctx=self.ctx)
                return ~operand
            raise ExprParseError(f"Unsupported unary operator: {type(node.op).__name__}")

        if isinstance(node, ast.BoolOp):
            vals = [_to_bool(self._eval_node(v), self.ctx) for v in node.values]
            if isinstance(node.op, ast.And):
                return smt_ast.And(*vals, ctx=self.ctx)
            if isinstance(node.op, ast.Or):
                return smt_ast.Or(*vals, ctx=self.ctx)
            raise ExprParseError(f"Unsupported bool op: {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            left_raw = self._eval_node(node.left)
            right_raw = self._eval_node(node.right)
            if isinstance(node.op, ast.BitAnd) and _is_bool_expr(left_raw) and _is_bool_expr(right_raw):
                return smt_ast.And(_to_bool(left_raw, self.ctx), _to_bool(right_raw, self.ctx), ctx=self.ctx)
            if isinstance(node.op, ast.BitOr) and _is_bool_expr(left_raw) and _is_bool_expr(right_raw):
                return smt_ast.Or(_to_bool(left_raw, self.ctx), _to_bool(right_raw, self.ctx), ctx=self.ctx)
            if isinstance(node.op, ast.BitXor) and _is_bool_expr(left_raw) and _is_bool_expr(right_raw):
                return smt_ast.Xor(_to_bool(left_raw, self.ctx), _to_bool(right_raw, self.ctx), ctx=self.ctx)

            left, right = _coerce_numeric_pair(left_raw, right_raw, self.ctx, self.int_width)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv):
                if isinstance(left, IntExpr):
                    raise ExprParseError("Floor division '//' is supported on BitVec ('bv') variables, not bounded 'int'.")
                return left / right
            if isinstance(node.op, ast.Mod):
                if isinstance(left, IntExpr):
                    raise ExprParseError("Modulo '%' is supported on BitVec ('bv') variables, not bounded 'int'.")
                return left % right
            if isinstance(node.op, ast.BitAnd):
                return left & right
            if isinstance(node.op, ast.BitOr):
                return left | right
            if isinstance(node.op, ast.BitXor):
                return left ^ right
            if isinstance(node.op, ast.LShift):
                return left << right
            if isinstance(node.op, ast.RShift):
                return left >> right
            raise ExprParseError(f"Unsupported binary operator: {type(node.op).__name__}")

        if isinstance(node, ast.Compare):
            # Special case: `enum_var == unknown_ident` evaluated inside `_compare`
            results: List[smt_ast.BoolExpr] = []
            cur_node = node.left
            cur_val = self._eval_name_or_expr(cur_node)
            for op, comp_node in zip(node.ops, node.comparators):
                comp_val = self._eval_name_or_expr(comp_node)
                results.append(self._compare(op, cur_val, comp_val, cur_node, comp_node))
                cur_node = comp_node
                cur_val = comp_val
            return results[0] if len(results) == 1 else smt_ast.And(*results, ctx=self.ctx)

        if isinstance(node, ast.IfExp):
            cond = _to_bool(self._eval_node(node.test), self.ctx)
            t_raw = self._eval_node(node.body)
            f_raw = self._eval_node(node.orelse)
            t_val, f_val = _coerce_numeric_pair(t_raw, f_raw, self.ctx, self.int_width)
            return smt_ast.ITE(cond, t_val, f_val)

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ExprParseError("Only simple positional function calls are allowed in expressions.")
            fn = node.func.id.lower()
            args = [self._eval_node(a) for a in node.args]
            return self._eval_call(fn, args)

        raise ExprParseError(f"Unsupported AST construct: {type(node).__name__}")

    def _eval_name_or_expr(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Name) and node.id not in self.vars_map and node.id not in ("True", "true", "False", "false"):
            return node.id
        return self._eval_node(node)

    def _eval_call(self, fn: str, args: List[Any]) -> Any:
        if fn in ("and", "and_"):
            return smt_ast.And(*[_to_bool(a, self.ctx) for a in args], ctx=self.ctx)
        if fn in ("or", "or_"):
            return smt_ast.Or(*[_to_bool(a, self.ctx) for a in args], ctx=self.ctx)
        if fn in ("not", "not_"):
            if len(args) != 1:
                raise ExprParseError("not() takes 1 argument")
            return smt_ast.Not(_to_bool(args[0], self.ctx), ctx=self.ctx)
        if fn == "implies":
            if len(args) != 2:
                raise ExprParseError("implies(a, b) takes 2 arguments")
            return smt_ast.Implies(_to_bool(args[0], self.ctx), _to_bool(args[1], self.ctx), ctx=self.ctx)
        if fn == "iff":
            if len(args) != 2:
                raise ExprParseError("iff(a, b) takes 2 arguments")
            return smt_ast.BoolEq(_to_bool(args[0], self.ctx), _to_bool(args[1], self.ctx))
        if fn == "xor":
            if len(args) < 2:
                raise ExprParseError("xor() takes at least 2 arguments")
            cur = _to_bool(args[0], self.ctx)
            for nxt in args[1:]:
                cur = smt_ast.Xor(cur, _to_bool(nxt, self.ctx), ctx=self.ctx)
            return cur
        if fn == "ite":
            if len(args) != 3:
                raise ExprParseError("ite(cond, t, f) takes 3 arguments")
            t_val, f_val = _coerce_numeric_pair(args[1], args[2], self.ctx, self.int_width)
            return smt_ast.ITE(_to_bool(args[0], self.ctx), t_val, f_val)
        if fn == "distinct":
            items = args[0] if len(args) == 1 and isinstance(args[0], list) else args
            if len(items) < 2:
                return smt_ast.BoolVal(True, ctx=self.ctx)
            clauses = []
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    a, b = _coerce_numeric_pair(items[i], items[j], self.ctx, self.int_width)
                    if _is_bool_expr(a) and _is_bool_expr(b):
                        clauses.append(smt_ast.Xor(_to_bool(a, self.ctx), _to_bool(b, self.ctx), ctx=self.ctx))
                    else:
                        clauses.append(_to_bool(a != b, self.ctx))
            return smt_ast.And(*clauses, ctx=self.ctx)
        if fn in ("at_most_k", "at_least_k", "exactly_k"):
            if len(args) == 2 and isinstance(args[0], list) and isinstance(args[1], int) and not isinstance(args[1], bool):
                bool_items, k_val = args[0], int(args[1])
            elif len(args) >= 2 and isinstance(args[-1], int) and not isinstance(args[-1], bool):
                bool_items, k_val = args[:-1], int(args[-1])
            else:
                raise ExprParseError(f"{fn}([b1, b2, ...], k) expects a list of booleans and an integer k")
            mode = fn.replace("_k", "")
            return _cardinality_clauses(bool_items, k_val, mode, self.ctx)
        if fn == "sum":
            items = args[0] if len(args) == 1 and isinstance(args[0], list) else args
            if not items:
                return IntVal(0, width=self.int_width, ctx=self.ctx)
            conv: List[Any] = []
            one_int = IntVal(1, width=self.int_width, ctx=self.ctx)
            zero_int = IntVal(0, width=self.int_width, ctx=self.ctx)
            for item in items:
                if _is_bool_expr(item):
                    conv.append(smt_ast.ITE(_to_bool(item, self.ctx), one_int, zero_int))
                elif isinstance(item, int) and not isinstance(item, bool):
                    conv.append(IntVal(item, width=self.int_width, ctx=self.ctx))
                else:
                    conv.append(item)
            acc = conv[0]
            for item in conv[1:]:
                acc_a, acc_b = _coerce_numeric_pair(acc, item, self.ctx, self.int_width)
                acc = acc_a + acc_b
            return acc
        if fn == "abs":
            if len(args) != 1:
                raise ExprParseError("abs(x) takes 1 argument")
            x = args[0]
            if isinstance(x, int) and not isinstance(x, bool):
                return abs(x)
            zero = IntVal(0, width=x.width, ctx=self.ctx) if isinstance(x, IntExpr) else smt_ast.BitVecVal(0, x.width, ctx=self.ctx)
            cond = (x < zero) if isinstance(x, IntExpr) else smt_ast.SLT(x, zero)
            return smt_ast.ITE(cond, -x, x)
        if fn in ("min", "max"):
            items = args[0] if len(args) == 1 and isinstance(args[0], list) else args
            if not items:
                raise ExprParseError(f"{fn}() requires at least 1 argument")
            cur = items[0]
            for nxt in items[1:]:
                a, b = _coerce_numeric_pair(cur, nxt, self.ctx, self.int_width)
                cond = (a < b) if fn == "min" else (a > b)
                cur = smt_ast.ITE(cond, a, b)
            return cur
        # BitVec explicit operations
        if fn in ("ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge"):
            if len(args) != 2:
                raise ExprParseError(f"{fn}(a, b) takes 2 arguments")
            a, b = _coerce_numeric_pair(args[0], args[1], self.ctx, self.int_width)
            if isinstance(a, IntExpr):
                a = a._bv
            if isinstance(b, IntExpr):
                b = b._bv
            op_fn = getattr(smt_ast, fn.upper())
            return op_fn(a, b)
        if fn == "lshr" and len(args) == 2:
            a, b = _coerce_numeric_pair(args[0], args[1], self.ctx, self.int_width)
            return a.lshr(b)
        if fn == "extract" and len(args) == 3:
            hi, lo, x = args
            return smt_ast.Extract(int(hi), int(lo), x)
        if fn == "concat" and len(args) == 2:
            return smt_ast.Concat(args[0], args[1])
        if fn == "zext" and len(args) == 2:
            return smt_ast.ZeroExtend(int(args[0]), args[1])
        if fn == "sext" and len(args) == 2:
            return smt_ast.SignExtend(int(args[0]), args[1])
        raise ExprParseError(f"Unsupported function in expression: {fn!r}")
