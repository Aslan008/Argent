# -*- coding: utf-8 -*-
"""Парсер SMT-LIB 2 — самый важный недостающий охват.

Без него солвер принимал только Python-API, то есть прогнать стандартный бенчмарк
SMT-LIB (.smt2) было нельзя вообще. Здесь реализовано практическое подмножество,
покрывающее QF_BV, QF_UF, QF_LIA/QF_UFLIA и арифметику над ограниченными целыми.

Поддерживается:
  команды: set-logic, set-option, set-info, declare-sort(игнор), declare-const,
           declare-fun, define-fun, assert, check-sat, get-model, get-value,
           push, pop, exit
  сорта:   Bool, (_ BitVec N), Int
  логика:  and or not => = distinct ite xor
  BV:      bvnot bvneg bvand bvor bvxor bvadd bvsub bvmul bvudiv bvurem bvsdiv
           bvsrem bvshl bvlshr bvashr bvult bvule bvugt bvuge bvslt bvsle bvsgt
           bvsge concat (_ extract i j) (_ zero_extend n) (_ sign_extend n)
           (_ repeat n) (_ rotate_left n) (_ rotate_right n)
           константы #b1010, #xFF, (_ bv123 8)
  Arith:   + - * div mod abs <= < >= >  (Int — ограниченный, см. int_theory)
  let      с корректной областью видимости

ОГРАНИЧЕНИЯ (важно):
  * Тип Int здесь ОГРАНИЧЕННЫЙ (по умолчанию 64 бита), а в SMT-LIB он неограничен.
  * Нет строк, вещественных, чисел с плавающей точкой, кванторов, массивов в парсере.
  * Тайп-чекинг минимальный: ошибки размерностей ловятся частично.
"""
import sys
from typing import Any, Dict, List, Optional

from .context import SMTContext, get_default_context
from . import ast
from .int_theory import Int as _Int, IntVal as _IntVal, IntExpr


# ============================================================== S-выражения
def tokenize(text: str) -> List[str]:
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in ' \t\r\n':
            i += 1
        elif c == ';':                      # комментарий до конца строки
            while i < n and text[i] != '\n':
                i += 1
        elif c in '()':
            out.append(c)
            i += 1
        elif c == '|':                      # quoted symbol |...|
            j = text.find('|', i + 1)
            if j < 0:
                raise SyntaxError('незакрытый символ |...|')
            out.append(text[i:j + 1])
            i = j + 1
        elif c == '"':                      # строковый литерал (не поддерживаем в логике)
            j = i + 1
            while j < n:
                if text[j] == '"' and text[j - 1] != '\\':
                    break
                j += 1
            if j >= n:
                raise SyntaxError('незакрытый строковый литерал')
            out.append(text[i:j + 1])
            i = j + 1
        else:
            j = i
            while j < n and text[j] not in ' \t\r\n()':
                j += 1
            out.append(text[i:j])
            i = j
    return out


def read_sexpr(tokens: List[str], pos: int):
    """Читает одно S-выражение, возвращает (expr, новый_pos)."""
    if pos >= len(tokens):
        raise SyntaxError('неожиданный конец ввода')
    tok = tokens[pos]
    if tok == '(':
        lst = []
        pos += 1
        while pos < len(tokens) and tokens[pos] != ')':
            item, pos = read_sexpr(tokens, pos)
            lst.append(item)
        if pos >= len(tokens):
            raise SyntaxError('незакрытая скобка')
        return lst, pos + 1
    if tok == ')':
        raise SyntaxError('лишняя закрывающая скобка')
    return tok, pos + 1


def parse_all(text: str) -> List[Any]:
    tokens = tokenize(text)
    out = []
    pos = 0
    while pos < len(tokens):
        e, pos = read_sexpr(tokens, pos)
        out.append(e)
    return out


# ============================================================== парсер команд
class SmtLibSolver:
    """Солвер, читающий SMT-LIB 2 напрямую."""

    def __init__(self, ctx: Optional[SMTContext] = None,
                 threads: int = 1, int_width: int = 64):
        self.ctx = ctx if ctx is not None else SMTContext()
        self.threads = threads
        self.int_width = int_width
        self.vars: Dict[str, Any] = {}
        self.functions: Dict[str, Any] = {}
        # Макросы define-fun с параметрами: имя -> callable, вычисляющий тело
        # на фактических аргументах
        self.macros: Dict[str, Any] = {}
        self.sorts: Dict[str, Any] = {}
        self.assertions: List[Any] = []
        # Снимки состояния на каждый push: (длина assertions, vars, functions, macros)
        self._scopes: List[Any] = []
        self.logic: Optional[str] = None
        self.last_result = None

    # ---------------------------------------------------------- разбор сорта
    def _sort(self, sexpr):
        if isinstance(sexpr, str):
            if sexpr == 'Bool':
                return ('Bool', None)
            if sexpr == 'Int':
                return ('Int', self.int_width)
            if sexpr in self.sorts:
                return ('UF', self.sorts[sexpr])
            raise SyntaxError(f'неизвестный сорт: {sexpr}')
        if isinstance(sexpr, list) and len(sexpr) == 3 and sexpr[0] == '_' and sexpr[1] == 'BitVec':
            return ('BitVec', int(sexpr[2]))
        if isinstance(sexpr, list) and len(sexpr) == 3 and sexpr[0] == 'Array':
            ki, wi = self._sort(sexpr[1])
            kv, wv = self._sort(sexpr[2])
            if ki != 'BitVec' or kv != 'BitVec':
                raise SyntaxError('массивы поддерживаются только над BitVec')
            return ('Array', (wi, wv))
        raise SyntaxError(f'неподдерживаемый сорт: {sexpr}')

    def _declare(self, name: str, sort):
        kind, width = sort
        if kind == 'Bool':
            e = ast.Bool(name, self.ctx)
        elif kind == 'Int':
            e = _Int(name, width, self.ctx)
        elif kind == 'BitVec':
            e = ast.BitVec(name, width, self.ctx)
        elif kind == 'Array':
            from .array import Array as _Array
            iw, vw = width
            e = _Array(name, iw, vw, self.ctx)
        else:
            raise SyntaxError(f'переменные неинтерпретированных сортов не поддержаны: {name}')
        self.vars[name] = e
        return e

    # ---------------------------------------------------------- термы
    def term(self, e, env: Optional[Dict[str, Any]] = None):
        env = env or {}
        if isinstance(e, str):
            if e in env:
                return env[e]
            if e in self.vars:
                return self.vars[e]
            if e == 'true':
                return ast.BoolVal(True, self.ctx)
            if e == 'false':
                return ast.BoolVal(False, self.ctx)
            # битовые литералы: #b1010 и #xFF
            if e.startswith('#b'):
                bits = e[2:]
                return ast.BitVecVal(int(bits, 2), len(bits), self.ctx)
            if e.startswith('#x'):
                hexs = e[2:]
                return ast.BitVecVal(int(hexs, 16), 4 * len(hexs), self.ctx)
            # числовой литерал — целое (в SMT-LIB голое число имеет сорт Int)
            try:
                return _IntVal(int(e), self.int_width, self.ctx)
            except ValueError:
                pass
            raise SyntaxError(f'неизвестный символ: {e}')
        if not isinstance(e, list) or not e:
            raise SyntaxError(f'некорректный терм: {e}')

        head = e[0]

        # --- литералы: #b1010, #xFF
        if isinstance(head, str) and (head.startswith('#b') or head.startswith('#x')):
            if head.startswith('#b'):
                bits = head[2:]
                return ast.BitVecVal(int(bits, 2), len(bits), self.ctx)
            hexs = e[1:] if len(e) > 1 else head[2:]
            if len(e) > 1:
                return ast.BitVecVal(int(e[1], 16), 4 * len(e[1]), self.ctx)
            return ast.BitVecVal(int(hexs, 16), 4 * len(hexs), self.ctx)

        # --- (_ bv123 8)
        if head == '_':
            if len(e) == 3 and isinstance(e[1], str) and e[1].startswith('bv'):
                return ast.BitVecVal(int(e[1][2:]), int(e[2]), self.ctx)
            raise SyntaxError(f'индексированный терм не поддержан: {e}')

        # --- let
        if head == 'let':
            bindings = e[1]
            local = dict(env)
            # по SMT-LIB все связывания вычисляются в СТАРОМ окружении (параллельно)
            computed = {}
            for b in bindings:
                if isinstance(b, list) and len(b) == 2:
                    computed[b[0]] = self.term(b[1], env)
                else:
                    raise SyntaxError(f'некорректный let-биндинг: {b}')
            local.update(computed)
            return self.term(e[2], local)

        # --- индексированные операторы ((_ extract 7 4) x), ((_ zero_extend 8) x)
        if isinstance(head, list):
            if head and head[0] == '_':
                op = head[1]
                idx = head[2:]
                args = [self.term(a, env) for a in e[1:]]
                if op == 'extract':
                    if len(idx) != 2:
                        raise SyntaxError(f'extract требует два индекса: {head}')
                    return args[0].extract(int(idx[0]), int(idx[1]))
                if op == 'zero_extend':
                    return args[0].zero_extend(int(idx[0]))
                if op == 'sign_extend':
                    return args[0].sign_extend(int(idx[0]))
                if op == 'repeat':
                    cnt = int(idx[0])
                    r = args[0]
                    for _ in range(cnt - 1):
                        r = r.concat(args[0])
                    return r
                if op == 'rotate_left':
                    return args[0].rol(int(idx[0]))
                if op == 'rotate_right':
                    return args[0].ror(int(idx[0]))
            raise SyntaxError(f'неподдерживаемый индексированный оператор: {head}')

        # --- макрос define-fun с параметрами
        if head in self.macros:
            return self.macros[head](*[self.term(a, env) for a in e[1:]])

        # --- применение неинтерпретированной функции
        if head in self.functions:
            fn = self.functions[head]
            args = [self.term(a, env) for a in e[1:]]
            return fn(*args)

        # --- обычные операторы
        op = head
        args = [self.term(a, env) for a in e[1:]]
        return self._apply(op, args)

    def _apply(self, op: str, args: List[Any]):
        # булевы
        if op == 'not':
            return ast.Not(args[0])
        if op == 'and':
            return ast.And(*args)
        if op == 'or':
            return ast.Or(*args)
        if op == 'xor':
            # SMT-LIB допускает произвольное число аргументов, а ast.Xor бинарный.
            # Раньше args разворачивались как Xor(*args): третий операнд попадал
            # в параметр ctx и МОЛЧА выпадал из формулы (ложный UNSAT), а на
            # четырёх аргументах было TypeError. Складываем явно.
            if not args:
                return ast.BoolVal(False, self.ctx)
            r = args[0]
            for a in args[1:]:
                r = ast.Xor(r, a)
            return r
        if op == '=>':
            r = args[-1]
            for a in reversed(args[:-1]):
                r = ast.Implies(a, r)
            return r
        if op == '=':
            return _chain_eq(args)
        if op == 'distinct':
            parts = []
            for i in range(len(args)):
                for j in range(i + 1, len(args)):
                    parts.append(ast.Not(_eq(args[i], args[j])))
            return ast.And(*parts) if parts else ast.BoolVal(True, self.ctx)
        if op == 'ite':
            return ast.ITE(args[0], args[1], args[2])

        # арифметика Int и BV через общие операторы
        if op == '+':
            return _fold_left(args, lambda a, b: a + b)
        if op == '-':
            if len(args) == 1:
                return -args[0]
            return _fold_left(args, lambda a, b: a - b)
        if op == '*':
            return _fold_left(args, lambda a, b: a * b)
        if op in ('div',):
            def _div(a, b):
                if hasattr(a, '__truediv__'):
                    return a / b
                raise NotImplementedError('целочисленное деление div пока не поддерживается в IntExpr')
            return _fold_left(args, _div)
        if op == 'abs':
            return ast.ITE(args[0] < _zero_like(args[0]), -args[0], args[0])
        if op == '<':
            return _chain_compare(args, lambda a, b: a < b)
        if op == '<=':
            return _chain_compare(args, lambda a, b: a <= b)
        if op == '>':
            return _chain_compare(args, lambda a, b: a > b)
        if op == '>=':
            return _chain_compare(args, lambda a, b: a >= b)

        # BV-операторы
        if op == 'bvnot':
            return ~args[0]
        if op == 'bvneg':
            return -args[0]
        if op == 'bvand':
            return _fold_left(args, lambda a, b: a & b)
        if op == 'bvor':
            return _fold_left(args, lambda a, b: a | b)
        if op == 'bvxor':
            return _fold_left(args, lambda a, b: a ^ b)
        if op == 'bvadd':
            return _fold_left(args, lambda a, b: a + b)
        if op == 'bvsub':
            return _fold_left(args, lambda a, b: a - b)
        if op == 'bvmul':
            return _fold_left(args, lambda a, b: a * b)
        if op == 'bvudiv':
            return args[0].udiv(args[1])
        if op == 'bvurem':
            return args[0].urem(args[1])
        if op == 'bvsdiv':
            return args[0].sdiv(args[1])
        if op == 'bvsrem':
            return args[0].srem(args[1])
        if op == 'bvsmod':
            raise NotImplementedError(
                'bvsmod пока не кодируется: у bvsrem и bvsmod разная семантика знака '
                '(bvsmod берёт знак ДЕЛИТЕЛЯ). Молча выдать bvsrem было бы неверно.')
        if op == 'bvshl':
            return args[0] << args[1]
        if op == 'bvlshr':
            return args[0] >> args[1]
        if op == 'bvashr':
            return args[0].ashr(args[1])
        if op == 'bvult':
            return ast.ULT(args[0], args[1])
        if op == 'bvule':
            return ast.ULE(args[0], args[1])
        if op == 'bvugt':
            return ast.UGT(args[0], args[1])
        if op == 'bvuge':
            return ast.UGE(args[0], args[1])
        if op == 'bvslt':
            return ast.SLT(args[0], args[1])
        if op == 'bvsle':
            return ast.SLE(args[0], args[1])
        if op == 'bvsgt':
            return ast.SGT(args[0], args[1])
        if op == 'bvsge':
            return ast.SGE(args[0], args[1])
        if op == 'concat':
            r = args[-1]
            for a in reversed(args[:-1]):
                r = a.concat(r)
            return r

        # массивы (QF_ABV)
        if op == 'select':
            return args[0].select(args[1])
        if op == 'store':
            return args[0].store(args[1], args[2])

        raise SyntaxError(f'неподдерживаемый оператор: {op}')

    # ---------------------------------------------------------- команды
    def run(self, text: str) -> List[Any]:
        """Выполнить скрипт SMT-LIB. Возвращает список результатов check-sat."""
        results = []
        for cmd in parse_all(text):
            if isinstance(cmd, str):
                continue
            if not cmd:
                continue
            op = cmd[0]
            if op == 'set-logic':
                self.logic = cmd[1]
            elif op in ('set-option', 'set-info', 'declare-sort'):
                pass
            elif op == 'declare-const':
                self._declare(cmd[1], self._sort(cmd[2]))
            elif op == 'declare-fun':
                name, arg_sorts, ret_sort = cmd[1], cmd[2], cmd[3]
                if len(arg_sorts) == 0:
                    self._declare(name, self._sort(ret_sort))
                else:
                    from .uf import Function
                    widths = []
                    for a in arg_sorts:
                        k, w = self._sort(a)
                        if k != 'BitVec':
                            raise SyntaxError(
                                f'UF поддерживаются только над BitVec (аргумент {a})')
                        widths.append(w)
                    k, w = self._sort(ret_sort)
                    if k != 'BitVec':
                        raise SyntaxError('UF поддерживаются только над BitVec (результат)')
                    self.functions[name] = Function(name, widths, w, self.ctx)
            elif op == 'define-fun':
                name = cmd[1]
                params = cmd[2]
                body = cmd[4]
                if params:
                    # Параметризованное определение — это макрос: тело вычисляется
                    # заново на каждом вызове с подстановкой фактических аргументов.
                    # Раньше тело считалось один раз с фиктивными параметрами, а имя
                    # ложилось в self.vars, поэтому вызов (add1 a) падал с SyntaxError.
                    pnames = [p[0] for p in params]
                    for p in params:
                        self._sort(p[1])   # валидация сорта параметра

                    def _macro(*fargs, _body=body, _pnames=pnames, _name=name):
                        if len(fargs) != len(_pnames):
                            raise SyntaxError(
                                f'{_name}: нужно {len(_pnames)} аргументов, '
                                f'получено {len(fargs)}')
                        return self.term(_body, dict(zip(_pnames, fargs)))

                    self.macros[name] = _macro
                else:
                    self.vars[name] = self.term(body)
            elif op == 'assert':
                self.assertions.append(self.term(cmd[1]))
            elif op == 'check-sat':
                results.append(self._check())
            elif op == 'push':
                self.ctx.push()
                self._scopes.append((len(self.assertions), dict(self.vars),
                                     dict(self.functions), dict(self.macros)))
            elif op == 'pop':
                if not self._scopes:
                    raise SyntaxError('pop без push')
                n_ass, vars_s, fns_s, macros_s = self._scopes.pop()
                # Утверждения, добавленные в скоупе, обязаны исчезнуть: раньше список
                # не откатывался, и следующий check-sat снова заливал их в контекст,
                # давая ЛОЖНЫЙ UNSAT после pop.
                del self.assertions[n_ass:]
                # Имена тоже откатываем: объявленные в скоупе переменные ссылаются
                # на номера, которые ctx.pop() уже переиспользует.
                self.vars = vars_s
                self.functions = fns_s
                self.macros = macros_s
                self.ctx.pop()
            elif op == 'exit':
                break
            elif op == 'get-model':
                results.append(self._get_model())
            elif op == 'get-value':
                results.append(self._get_value(cmd[1]))
            else:
                raise SyntaxError(f'неподдерживаемая команда: {op}')
        return results

    def _check(self):
        from .context import Solver
        s = Solver(ctx=self.ctx, threads=self.threads)
        s.add(*self.assertions)
        r = s.check(
            max_conflicts=getattr(self, "_max_conflicts", 300000),
            timeout_sec=getattr(self, "_timeout_sec", 15.0),
            backend=getattr(self, "_backend", "auto"),
        )
        self.last_result = r
        # Сохраняем солвер: после SAT в нём лежит модель, нужная для get-model/get-value
        self._solver = s
        return r

    # ---------------------------------------------------------- модель
    def _model(self):
        solver = getattr(self, '_solver', None)
        if solver is None or solver.last_result is None:
            raise RuntimeError('get-model вызван до check-sat')
        if not solver.last_result.is_sat():
            raise RuntimeError('модель есть только после SAT')
        return solver._model

    def _value_str(self, expr, value) -> str:
        if isinstance(value, bool):
            return 'true' if value else 'false'
        if isinstance(expr, IntExpr):
            w = expr.width
            return str(value - (1 << w) if value >= (1 << (w - 1)) else value)
        w = getattr(expr, 'width', None)
        if w is not None and isinstance(value, int):
            return f'(_ bv{value} {w})'
        if isinstance(value, dict):
            return '(array)'
        return str(value)

    def _get_model(self) -> str:
        model = self._model()
        lines = ['(model']
        for name, expr in self.vars.items():
            if isinstance(expr, IntExpr):
                sort = 'Int'
            elif getattr(expr, 'width', None) is not None:
                sort = f'(_ BitVec {expr.width})'
            else:
                sort = 'Bool'
            try:
                val = model.eval(expr)
            except Exception as e:            # массив или составное — не рендерим
                lines.append(f'  ; {name}: {type(e).__name__}')
                continue
            lines.append(f'  (define-fun {name} () {sort} {self._value_str(expr, val)})')
        lines.append(')')
        return '\n'.join(lines)

    def _get_value(self, terms) -> str:
        model = self._model()
        if not isinstance(terms, list):
            terms = [terms]
        parts = []
        for t in terms:
            expr = self.term(t)
            val = model.eval(expr)
            parts.append(f'({self._render(t)} {self._value_str(expr, val)})')
        return '(' + ' '.join(parts) + ')'

    @staticmethod
    def _render(sexpr) -> str:
        if isinstance(sexpr, list):
            return '(' + ' '.join(SmtLibSolver._render(x) for x in sexpr) + ')'
        return str(sexpr)


# ============================================================== утилиты
def _eq(a, b):
    from .array import ArrayExpr as _ArrExpr
    if isinstance(a, _ArrExpr) or isinstance(b, _ArrExpr):
        raise NotImplementedError(
            'Равенство массивов (экстенсиональность) не поддержано: для него нужна '
            'кванторная аксиома «a != b эквивалентно существует индекс k, где значения '
            'различаются». select/store работают, сравнение массивов — нет.')
    return a == b


def _chain_eq(args):
    if len(args) < 2:
        return ast.BoolVal(True, None)
    parts = [_eq(args[i], args[i + 1]) for i in range(len(args) - 1)]
    return ast.And(*parts) if len(parts) > 1 else parts[0]


def _chain_compare(args, cmp):
    parts = [cmp(args[i], args[i + 1]) for i in range(len(args) - 1)]
    return ast.And(*parts) if len(parts) > 1 else parts[0]


def _fold_left(args, fn):
    r = args[0]
    for a in args[1:]:
        r = fn(r, a)
    return r


def _zero_like(e):
    if isinstance(e, IntExpr):
        return _IntVal(0, e.width, e.ctx)
    w = getattr(e, 'width', 8)
    return ast.BitVecVal(0, w, e.ctx)


def solve_file(path: str, threads: int = 1, int_width: int = 64):
    """Удобная обёртка: прочитать .smt2 и вернуть результаты check-sat."""
    with open(path, encoding='utf-8', errors='replace') as f:
        text = f.read()
    s = SmtLibSolver(threads=threads, int_width=int_width)
    return s.run(text)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('usage: python -m smt.smtlib2 <file.smt2>')
        sys.exit(1)
    for r in solve_file(sys.argv[1]):
        print(r.status)
