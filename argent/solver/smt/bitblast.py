# -*- coding: utf-8 -*-
"""
Bit-Blasting Engine for SMT.
Translates arithmetic, bitwise logic, comparators, and multiplexers into CNF clauses.
"""

from typing import List, Tuple, Dict, Optional, Union

class BitBlaster:
    """Генератор булевых схем и КНФ-дизъюнктов (Tseitin Encoding)."""

    @staticmethod
    def true_lit(ctx) -> int:
        """Возвращает литерал, зафиксированный в True."""
        if not hasattr(ctx, '_true_lit') or ctx._true_lit is None:
            t = ctx.new_var()
            ctx.add_clause(t)
            ctx._true_lit = t
        return ctx._true_lit

    @staticmethod
    def false_lit(ctx) -> int:
        """Возвращает литерал, зафиксированный в False."""
        return -BitBlaster.true_lit(ctx)

    @staticmethod
    def gate_not(lit: int) -> int:
        """Логическое НЕ: ~lit"""
        return -lit

    @staticmethod
    def gate_and(ctx, a: int, b: int) -> int:
        """Логическое И: r = a & b"""
        t = BitBlaster.true_lit(ctx)
        if a == t: return b
        if b == t: return a
        if a == -t or b == -t: return -t
        if a == b: return a
        if a == -b: return -t

        # Дедупликация: тот же вентиль уже строился — переиспользуем его.
        key = ('and', a, b) if a <= b else ('and', b, a)
        memo = ctx._gate_memo
        if key in memo:
            return memo[key]

        r = ctx.new_var()
        # r -> a:  (~r | a)
        # r -> b:  (~r | b)
        # a & b -> r: (~a | ~b | r)
        ctx.add_clause(-r, a)
        ctx.add_clause(-r, b)
        ctx.add_clause(-a, -b, r)
        memo[key] = r
        return r

    @staticmethod
    def gate_or(ctx, a: int, b: int) -> int:
        """Логическое ИЛИ: r = a | b"""
        t = BitBlaster.true_lit(ctx)
        if a == t or b == t: return t
        if a == -t: return b
        if b == -t: return a
        if a == b: return a
        if a == -b: return t

        key = ('or', a, b) if a <= b else ('or', b, a)
        memo = ctx._gate_memo
        if key in memo:
            return memo[key]

        r = ctx.new_var()
        # a -> r: (~a | r)
        # b -> r: (~b | r)
        # r -> a | b: (~r | a | b)
        ctx.add_clause(-a, r)
        ctx.add_clause(-b, r)
        ctx.add_clause(-r, a, b)
        memo[key] = r
        return r

    @staticmethod
    def gate_xor(ctx, a: int, b: int) -> int:
        """Логическое XOR: r = a ^ b"""
        t = BitBlaster.true_lit(ctx)
        if a == -t: return b
        if b == -t: return a
        if a == t: return -b
        if b == t: return -a
        if a == b: return -t
        if a == -b: return t

        key = ('xor', a, b) if a <= b else ('xor', b, a)
        memo = ctx._gate_memo
        if key in memo:
            return memo[key]

        r = ctx.new_var()
        ctx.add_clause(-a, -b, -r)
        ctx.add_clause(a, b, -r)
        ctx.add_clause(a, -b, r)
        ctx.add_clause(-a, b, r)
        memo[key] = r
        return r

    @staticmethod
    def gate_iff(ctx, a: int, b: int) -> int:
        """Логическая эквивалентность: r = (a == b)"""
        return BitBlaster.gate_xor(ctx, a, -b)

    @staticmethod
    def gate_mux(ctx, cond: int, then_lit: int, else_lit: int) -> int:
        """Мультиплексор (ITE): r = cond ? then_lit : else_lit"""
        t = BitBlaster.true_lit(ctx)
        if cond == t: return then_lit
        if cond == -t: return else_lit
        if then_lit == else_lit: return then_lit

        key = ('mux', cond, then_lit, else_lit)
        memo = ctx._gate_memo
        if key in memo:
            return memo[key]

        r = ctx.new_var()
        # cond & then_lit -> r:     (~cond | ~then_lit | r)
        # cond & ~then_lit -> ~r:    (~cond | then_lit | ~r)
        # ~cond & else_lit -> r:    (cond | ~else_lit | r)
        # ~cond & ~else_lit -> ~r:   (cond | else_lit | ~r)
        ctx.add_clause(-cond, -then_lit, r)
        ctx.add_clause(-cond, then_lit, -r)
        ctx.add_clause(cond, -else_lit, r)
        ctx.add_clause(cond, else_lit, -r)
        memo[key] = r
        return r

    @staticmethod
    def and_all(ctx, lits: List[int]) -> int:
        """Многовходовое И: r = a0 & a1 & ... & an"""
        if not lits:
            return BitBlaster.true_lit(ctx)
        curr = lits[0]
        for lit in lits[1:]:
            curr = BitBlaster.gate_and(ctx, curr, lit)
        return curr

    @staticmethod
    def or_all(ctx, lits: List[int]) -> int:
        """Многовходовое ИЛИ: r = a0 | a1 | ... | an"""
        if not lits:
            return BitBlaster.false_lit(ctx)
        curr = lits[0]
        for lit in lits[1:]:
            curr = BitBlaster.gate_or(ctx, curr, lit)
        return curr

    @staticmethod
    def half_adder(ctx, a: int, b: int) -> Tuple[int, int]:
        """Полусумматор: s = a ^ b, cout = a & b"""
        s = BitBlaster.gate_xor(ctx, a, b)
        cout = BitBlaster.gate_and(ctx, a, b)
        return s, cout

    @staticmethod
    def full_adder(ctx, a: int, b: int, cin: int) -> Tuple[int, int]:
        """Полный сумматор: s = a ^ b ^ cin, cout = (a & b) | (cin & (a ^ b))"""
        t = BitBlaster.true_lit(ctx)
        if cin == -t:
            return BitBlaster.half_adder(ctx, a, b)
        
        axorb = BitBlaster.gate_xor(ctx, a, b)
        s = BitBlaster.gate_xor(ctx, axorb, cin)
        
        a_and_b = BitBlaster.gate_and(ctx, a, b)
        cin_and_axorb = BitBlaster.gate_and(ctx, cin, axorb)
        cout = BitBlaster.gate_or(ctx, a_and_b, cin_and_axorb)
        return s, cout

    @staticmethod
    def add_nbit(ctx, a_bits: List[int], b_bits: List[int], cin: Optional[int] = None) -> Tuple[List[int], int]:
        """Сумматор N бит: a + b (+ cin) -> sum_bits, cout"""
        n = max(len(a_bits), len(b_bits))
        t = BitBlaster.true_lit(ctx)
        f = -t
        
        # Выравниваем длину
        a_padded = a_bits + [f] * (n - len(a_bits))
        b_padded = b_bits + [f] * (n - len(b_bits))
        
        carry = cin if cin is not None else f
        res_bits = []
        for i in range(n):
            s, carry = BitBlaster.full_adder(ctx, a_padded[i], b_padded[i], carry)
            res_bits.append(s)
        return res_bits, carry

    @staticmethod
    def sub_nbit(ctx, a_bits: List[int], b_bits: List[int]) -> Tuple[List[int], int]:
        """Вычитатель N бит через дополнительный код: a - b = a + (~b) + 1"""
        n = max(len(a_bits), len(b_bits))
        t = BitBlaster.true_lit(ctx)
        f = -t
        
        a_padded = a_bits + [f] * (n - len(a_bits))
        b_padded = b_bits + [f] * (n - len(b_bits))
        
        not_b = [-bit for bit in b_padded]
        # cin = 1 для инкремента (+1)
        res_bits, cout = BitBlaster.add_nbit(ctx, a_padded, not_b, cin=t)
        # В вычитании borrow_out = ~cout
        return res_bits, -cout

    @staticmethod
    def neg_nbit(ctx, a_bits: List[int]) -> List[int]:
        """Унарный минус (двоичный дополнительный код): -a = ~a + 1"""
        t = BitBlaster.true_lit(ctx)
        not_a = [-bit for bit in a_bits]
        zero_bits = [-t] * len(a_bits)
        res_bits, _ = BitBlaster.add_nbit(ctx, not_a, zero_bits, cin=t)
        return res_bits

    @staticmethod
    def mul_nbit(ctx, a_bits: List[int], b_bits: List[int]) -> List[int]:
        """Умножитель N бит: a * b (размерность сохраняется = max(len(a), len(b)))"""
        n = len(a_bits)
        m = len(b_bits)
        out_len = max(n, m)
        t = BitBlaster.true_lit(ctx)
        f = -t
        
        a_padded = a_bits + [f] * (out_len - n)
        b_padded = b_bits + [f] * (out_len - m)

        # Частичные произведения
        sum_row = [BitBlaster.gate_and(ctx, a_padded[i], b_padded[0]) for i in range(out_len)]
        
        for j in range(1, out_len):
            # j-й ряд частичных произведений со сдвигом на j
            partial = [f] * j + [BitBlaster.gate_and(ctx, a_padded[i], b_padded[j]) for i in range(out_len - j)]
            sum_row, _ = BitBlaster.add_nbit(ctx, sum_row, partial)
            
        return sum_row[:out_len]

    @staticmethod
    def equal_nbit(ctx, a_bits: List[int], b_bits: List[int]) -> int:
        """Сравнение на равенство: r = (a == b)"""
        n = max(len(a_bits), len(b_bits))
        t = BitBlaster.true_lit(ctx)
        f = -t
        a_padded = a_bits + [f] * (n - len(a_bits))
        b_padded = b_bits + [f] * (n - len(b_bits))
        
        eq_bits = []
        for i in range(n):
            eq_bits.append(BitBlaster.gate_iff(ctx, a_padded[i], b_padded[i]))
        return BitBlaster.and_all(ctx, eq_bits)

    @staticmethod
    def unsigned_lt(ctx, a_bits: List[int], b_bits: List[int]) -> int:
        """Беззнаковое сравнение: a < b"""
        _, borrow = BitBlaster.sub_nbit(ctx, a_bits, b_bits)
        return borrow

    @staticmethod
    def unsigned_le(ctx, a_bits: List[int], b_bits: List[int]) -> int:
        """Беззнаковое сравнение: a <= b эквивалентно ~(b < a)"""
        b_lt_a = BitBlaster.unsigned_lt(ctx, b_bits, a_bits)
        return -b_lt_a

    @staticmethod
    def signed_lt(ctx, a_bits: List[int], b_bits: List[int]) -> int:
        """Знаковое сравнение: a < b (MSB — знаковый бит)"""
        t = BitBlaster.true_lit(ctx)
        n = max(len(a_bits), len(b_bits))
        a_msb_orig = a_bits[-1] if a_bits else -t
        b_msb_orig = b_bits[-1] if b_bits else -t
        a_padded = a_bits + [a_msb_orig] * (n - len(a_bits))
        b_padded = b_bits + [b_msb_orig] * (n - len(b_bits))

        a_msb = a_padded[-1]
        b_msb = b_padded[-1]
        
        # a отрицательное (msb=1) и b положительное (msb=0) -> True
        a_neg_b_pos = BitBlaster.gate_and(ctx, a_msb, -b_msb)
        # a положительное (msb=0) и b отрицательное (msb=1) -> False
        a_pos_b_neg = BitBlaster.gate_and(ctx, -a_msb, b_msb)
        
        # Если знаки одинаковые, сравниваем младшие биты беззнаково
        ult = BitBlaster.unsigned_lt(ctx, a_padded[:-1], b_padded[:-1]) if n > 1 else -t
        
        diff_signs = BitBlaster.gate_or(ctx, a_neg_b_pos, a_pos_b_neg)
        same_sign_lt = BitBlaster.gate_and(ctx, -diff_signs, ult)
        return BitBlaster.gate_or(ctx, a_neg_b_pos, same_sign_lt)

    @staticmethod
    def signed_le(ctx, a_bits: List[int], b_bits: List[int]) -> int:
        """Знаковое сравнение: a <= b эквивалентно ~(b < a)"""
        b_slt_a = BitBlaster.signed_lt(ctx, b_bits, a_bits)
        return -b_slt_a

    @staticmethod
    def mux_nbit(ctx, cond: int, then_bits: List[int], else_bits: List[int]) -> List[int]:
        """Векторный мультиплексор: cond ? then_bits : else_bits"""
        n = max(len(then_bits), len(else_bits))
        t = BitBlaster.true_lit(ctx)
        f = -t
        t_pad = then_bits + [f] * (n - len(then_bits))
        e_pad = else_bits + [f] * (n - len(else_bits))
        
        res = []
        for i in range(n):
            res.append(BitBlaster.gate_mux(ctx, cond, t_pad[i], e_pad[i]))
        return res

    @staticmethod
    def shift_left_const(ctx, bits: List[int], shift: int) -> List[int]:
        """Константный логический сдвиг влево: a << shift"""
        n = len(bits)
        f = BitBlaster.false_lit(ctx)
        if shift >= n:
            return [f] * n
        return [f] * shift + bits[:n - shift]

    @staticmethod
    def shift_right_logical_const(ctx, bits: List[int], shift: int) -> List[int]:
        """Константный логический сдвиг вправо: a >> shift"""
        n = len(bits)
        f = BitBlaster.false_lit(ctx)
        if shift >= n:
            return [f] * n
        return bits[shift:] + [f] * shift

    @staticmethod
    def shift_right_arithmetic_const(ctx, bits: List[int], shift: int) -> List[int]:
        """Константный арифметический сдвиг вправо (сохранение знака): a >> shift"""
        n = len(bits)
        msb = bits[-1]
        if shift >= n:
            return [msb] * n
        return bits[shift:] + [msb] * shift

    @staticmethod
    def rotate_left_const(bits: List[int], shift: int) -> List[int]:
        """Циклический сдвиг влево"""
        n = len(bits)
        if n == 0:
            raise ValueError("Bit-width must be >= 1")
        shift = shift % n
        if shift == 0: return list(bits)
        return bits[-shift:] + bits[:-shift]

    @staticmethod
    def rotate_right_const(bits: List[int], shift: int) -> List[int]:
        """Циклический сдвиг вправо"""
        n = len(bits)
        if n == 0:
            raise ValueError("Bit-width must be >= 1")
        shift = shift % n
        if shift == 0: return list(bits)
        return bits[shift:] + bits[:shift]

    # ==========================================================
    # Сдвиги на ПЕРЕМЕННУЮ величину (barrel shifter)
    # ==========================================================
    # Раньше их не было вовсе: `x << y` с символическим y было невозможно (бросалось
    # исключение). Теперь собирается бочка: бит k управляющей величины условно
    # сдвигает на 2^k, суммарно получается сдвиг на любое значение.
    @staticmethod
    def shift_left_var(ctx, bits: List[int], amt_bits: List[int]) -> List[int]:
        """Логический сдвиг влево на переменную величину."""
        n = len(bits)
        t = BitBlaster.true_lit(ctx)
        f = -t
        cur = list(bits)
        for k, ctrl in enumerate(amt_bits):
            sh = 1 << k
            if sh >= n:
                shifted = [f] * n          # сдвиг на величину >= разрядности даёт 0
            else:
                shifted = [f] * sh + cur[:n - sh]
            cur = BitBlaster.mux_nbit(ctx, ctrl, shifted, cur)
        return cur

    @staticmethod
    def shift_right_logical_var(ctx, bits: List[int], amt_bits: List[int]) -> List[int]:
        """Логический сдвиг вправо на переменную величину."""
        n = len(bits)
        t = BitBlaster.true_lit(ctx)
        f = -t
        cur = list(bits)
        for k, ctrl in enumerate(amt_bits):
            sh = 1 << k
            if sh >= n:
                shifted = [f] * n
            else:
                shifted = cur[sh:] + [f] * sh
            cur = BitBlaster.mux_nbit(ctx, ctrl, shifted, cur)
        return cur

    @staticmethod
    def shift_right_arithmetic_var(ctx, bits: List[int], amt_bits: List[int]) -> List[int]:
        """Арифметический сдвиг вправо на переменную величину (знак сохраняется)."""
        n = len(bits)
        if n == 0:
            raise ValueError("Bit-width must be >= 1")
        sign = bits[-1]
        cur = list(bits)
        for k, ctrl in enumerate(amt_bits):
            sh = 1 << k
            if sh >= n:
                shifted = [sign] * n
            else:
                shifted = cur[sh:] + [sign] * sh
            cur = BitBlaster.mux_nbit(ctx, ctrl, shifted, cur)
        return cur

    # ==========================================================
    # Деление и остаток (восстанавливающее деление)
    # ==========================================================
    @staticmethod
    def udiv_urem(ctx, a_bits: List[int], b_bits: List[int]):
        """Беззнаковое деление: возвращает (quotient, remainder).

        Семантика SMT-LIB: при b == 0 частное = все единицы, остаток = a.
        Схема восстанавливающего деления: n шагов, на каждом — сдвиг остатка,
        сравнение с делителем и условное вычитание.
        """
        n = max(len(a_bits), len(b_bits))
        t = BitBlaster.true_lit(ctx)
        f = -t
        a_p = list(a_bits) + [f] * (n - len(a_bits))
        b_p = list(b_bits) + [f] * (n - len(b_bits))

        rem = [f] * n
        q_bits = []
        # идём от старшего бита делимого к младшему
        for i in range(n - 1, -1, -1):
            rem = [a_p[i]] + rem[:-1]                     # сдвиг с вдвиганием бита
            ge = -BitBlaster.unsigned_lt(ctx, rem, b_p)   # rem >= b ?
            diff, _ = BitBlaster.sub_nbit(ctx, rem, b_p)  # rem - b
            rem = BitBlaster.mux_nbit(ctx, ge, diff, rem) # если можно — вычли
            q_bits.append(ge)
        q_bits.reverse()
        return q_bits, rem

    @staticmethod
    def sdiv_srem(ctx, a_bits: List[int], b_bits: List[int]):
        """Знаковое деление (bvsdiv) и остаток (bvsrem).

        Считаем на модулях через беззнаковое деление, затем возвращаем знаки:
          знак частного  = знак(a) XOR знак(b)
          знак остатка   = знак(a)   (остаток имеет знак делимого, как в SMT-LIB)
        Деление на ноль получается автоматически из udiv_urem и совпадает со
        спецификацией SMT-LIB: bvsdiv(s, 0) = -1 при s >= 0 и 1 при s < 0,
        bvsrem(s, 0) = s.
        """
        n = max(len(a_bits), len(b_bits))
        t = BitBlaster.true_lit(ctx)
        f = -t
        a_p = list(a_bits) + [f] * (n - len(a_bits))
        b_p = list(b_bits) + [f] * (n - len(b_bits))

        sign_a = a_p[-1]
        sign_b = b_p[-1]

        abs_a = BitBlaster.mux_nbit(ctx, sign_a, BitBlaster.neg_nbit(ctx, a_p), a_p)
        abs_b = BitBlaster.mux_nbit(ctx, sign_b, BitBlaster.neg_nbit(ctx, b_p), b_p)

        q, r = BitBlaster.udiv_urem(ctx, abs_a, abs_b)

        sign_q = BitBlaster.gate_xor(ctx, sign_a, sign_b)
        q = BitBlaster.mux_nbit(ctx, sign_q, BitBlaster.neg_nbit(ctx, q), q)
        r = BitBlaster.mux_nbit(ctx, sign_a, BitBlaster.neg_nbit(ctx, r), r)
        return q, r
