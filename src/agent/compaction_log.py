"""What compaction did, and whether it is doing any good.

Kept apart from `trimmer` on purpose: anything that starts a new conversation (a restored session, /clear) must
be able to say "forget the old one's history" without importing the whole trimming machinery.

The history belongs to ONE conversation. It is process-wide state, so whoever replaces the conversation resets it
(`agent.clear_history`, restoring a session) and the tests start every test with it empty (tests/conftest.py).
"""

import threading
import time
from typing import Any, Dict, List, Optional

#: Consecutive compactions that each saved too little, within the window, make a "thrash".
THRASH_RUNS = 3
THRASH_WINDOW_SECONDS = 900.0
THRASH_MIN_SAVING = 0.25
_COMPACTIONS: List[Dict[str, Any]] = []
_COMPACTIONS_LOCK = threading.Lock()
_COMPACTIONS_KEEP = 20


class CompactionLog:
    """Per-session compaction history and thrash detector."""

    def __init__(
        self,
        entries: Optional[List[Dict[str, Any]]] = None,
        lock: Optional[threading.Lock] = None,
    ):
        self._entries: List[Dict[str, Any]] = entries if entries is not None else []
        self._lock: threading.Lock = lock if lock is not None else threading.Lock()
        self._total: int = 0

    def record(
        self,
        kind: str,
        compression_id: int,
        pre_tokens: int,
        post_tokens: int,
        model_name: str = "",
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Remember one compaction: what it started from, what it left, and when."""
        saving = (1.0 - post_tokens / pre_tokens) if pre_tokens > 0 else 0.0
        entry = {
            "kind": kind,
            "id": compression_id,
            "pre_tokens": int(pre_tokens),
            "post_tokens": int(post_tokens),
            "saving": round(saving, 3),
            "model": model_name,
            "at": time.time() if now is None else now,
        }
        with self._lock:
            self._entries.append(entry)
            del self._entries[:-_COMPACTIONS_KEEP]
            self._total += 1
        return entry

    def last(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._entries[-1]) if self._entries else None

    def reset(self, *, clear_precompute: bool = True) -> None:
        with self._lock:
            self._entries.clear()
            self._total = 0
        if clear_precompute:
            from src.agent import summary_precompute
            summary_precompute.reset()

    def is_thrashing(self, now: Optional[float] = None) -> bool:
        """True when the last THRASH_RUNS compactions came close together and saved little."""
        now = time.time() if now is None else now
        with self._lock:
            recent = self._entries[-THRASH_RUNS:]
        if len(recent) < THRASH_RUNS:
            return False
        if now - recent[0]["at"] > THRASH_WINDOW_SECONDS:
            return False
        return all(r["saving"] < THRASH_MIN_SAVING for r in recent)

    def seq(self) -> int:
        with self._lock:
            return self._total

    def count_since(self, seq: int) -> int:
        try:
            mark = int(seq or 0)
        except (TypeError, ValueError):
            mark = 0
        with self._lock:
            return max(0, self._total - mark)


COMPACTION_LOG = CompactionLog(entries=_COMPACTIONS, lock=_COMPACTIONS_LOCK)


def record_compaction(kind: str, compression_id: int, pre_tokens: int, post_tokens: int,
                      model_name: str = "", now: Optional[float] = None) -> Dict[str, Any]:
    """Remember one compaction: what it started from, what it left, and when."""
    return COMPACTION_LOG.record(kind, compression_id, pre_tokens, post_tokens, model_name=model_name, now=now)


def last_compaction() -> Optional[Dict[str, Any]]:
    return COMPACTION_LOG.last()


def reset_compaction_history() -> None:
    COMPACTION_LOG.reset(clear_precompute=True)


def is_thrashing(now: Optional[float] = None) -> bool:
    """True when the last THRASH_RUNS compactions came close together and each saved little.

    The usual cause: every request brings tens of thousands of tokens that are NOT in the history yet
    (a huge file pasted again and again, the active window itself over the budget). More compaction
    cannot help, and each one costs a model call: the person should be told, and the summariser left alone."""
    return COMPACTION_LOG.is_thrashing(now=now)


def _fmt_tokens(n: int) -> str:
    return f"{n / 1000:.1f}k".replace(".0k", "k") if n >= 1000 else str(n)


def describe_compaction(entry: Dict[str, Any]) -> str:
    return (f"Контекст сжат: {_fmt_tokens(entry['pre_tokens'])} → {_fmt_tokens(entry['post_tokens'])} токенов "
            f"({entry['saving'] * 100:.0f}% экономии)")


THRASH_ADVICE = ("Контекст сжимается слишком часто и почти ничего не выигрывает: в каждом запросе столько "
                 "данных, что они не умещаются даже после сжатия. Не вставляйте файлы целиком; пусть агент "
                 "читает нужные диапазоны строк. Модель для сжатия больше не вызывается, пока это не пройдёт.")


def compaction_seq() -> int:
    """Сколько сжатий было в этой беседе. Монотонно, без обрезки — по нему считается «за ход»."""
    return COMPACTION_LOG.seq()


def count_since(seq: int) -> int:
    """Сжатия после метки `seq`. Ноль, если беседу за это время заменили (счётчик сброшен)."""
    return COMPACTION_LOG.count_since(seq)


def _compactions_word(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return "сжатие"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return "сжатия"
    return "сжатий"


def turn_note(compactions: int, entry: Optional[Dict[str, Any]] = None) -> str:
    """Подпись для сводки хода: «2 сжатия · 128k→12k». Пустая строка — сжатий не было.

    Пустая строка — это и есть «нечего показывать»: сводка не должна говорить
    «0 сжатий» каждый ход, иначе строка превращается в шум.
    """
    try:
        n = int(compactions or 0)
    except (TypeError, ValueError):
        n = 0
    if n <= 0:
        return ""
    word = _compactions_word(n)
    if entry and entry.get("pre_tokens"):
        return (f"{n} {word} · {_fmt_tokens(entry['pre_tokens'])}"
                f"→{_fmt_tokens(entry['post_tokens'])}")
    return f"{n} {word}"
