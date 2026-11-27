# -*- coding: utf-8 -*-
"""
High-Performance SMT (Satisfiability Modulo Theories) Layer
Powered by Physics-CDCL Parallel C++ Core.

Supports:
- QF_BV (Bit-Vectors: 8, 16, 32, 64-bit arithmetic, bitwise, shifts, rotations, signed/unsigned comparisons)
- QF_ABV (Arrays and Memory: select, store, Read-Over-Write reasoning)
- Propositional Logic & Predicates (And, Or, Not, Xor, Implies, ITE)
- Direct In-Memory Model Extraction
"""

from .context import SMTContext, Solver, Model, CheckSatResult, physics_cdcl_module
from .ast import (
    ASTExpr,
    Bool, BoolVal, BoolExpr,
    And, Or, Not, Xor, Implies,
    BitVec, BitVecVal, BitVecExpr,
    Concat, Extract, ZeroExtend, SignExtend,
    ULT, ULE, UGT, UGE,
    SLT, SLE, SGT, SGE,
    ITE,
    get_default_context, set_default_context
)
from .array import Array, Select, Store, ArrayExpr
from .uf import Function, UninterpretedFunction
from .int_theory import Int, IntVal, IntExpr
from .smtlib2 import SmtLibSolver, solve_file

# Константы статусов решения (аналог Z3)
sat = "SAT"
unsat = "UNSAT"
unknown = "UNKNOWN"

def solve(*assertions, threads: int = 8) -> CheckSatResult:
    """Удобная функция быстрого решения списка условий."""
    s = Solver(threads=threads)
    s.add(*assertions)
    return s.check()

__all__ = [
    "SMTContext", "Solver", "Model", "CheckSatResult", "physics_cdcl_module",
    "Bool", "BoolVal", "BoolExpr",
    "And", "Or", "Not", "Xor", "Implies",
    "BitVec", "BitVecVal", "BitVecExpr",
    "Concat", "Extract", "ZeroExtend", "SignExtend",
    "ULT", "ULE", "UGT", "UGE",
    "SLT", "SLE", "SGT", "SGE",
    "ITE",
    "Array", "Select", "Store", "ArrayExpr",
    "Function", "UninterpretedFunction",
    "Int", "IntVal", "IntExpr",
    "SmtLibSolver", "solve_file",
    "sat", "unsat", "unknown",
    "solve", "get_default_context", "set_default_context"
]
