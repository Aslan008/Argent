"""An unattended run must not treat a forced stop as progress.

The loop guard ends the turn when a tool call repeats. The auto-continue decision
only looked at "did this turn call any tool" — and a spinning turn always does. So
the guard stopped the turn, and the next one started a second later, forever: the
"busy dead end" that made leaving the agent alone a gamble.
"""

import pytest

from src.bridge import repl_bridge as rb


class _Session:
    def __init__(self, tools=3, end="final answer"):
        self.last_turn_tools = tools
        self.last_turn_end = end
        self.last_tool_output = ""


class _Noop:
    daemon = False

    def start(self):
        pass

    def cancel(self):
        pass


class _Bridge:
    """Just enough of the bridge to run the auto-continue decision without a UI."""

    _maybe_auto_continue = rb.ReplBridge._maybe_auto_continue
    _cancel_auto = rb.ReplBridge._cancel_auto

    def __init__(self, session, vibe=True):
        self.session = session
        self.vibe_mode = vibe
        self._shutting_down = False
        self._idle_turns = 0
        self._wakes_in_a_row = 0
        self._auto_timer = None
        self.events = []
        self.vibe_off = False
        self.queued = []

    def set_vibe(self, on):
        self.vibe_mode = on
        self.vibe_off = not on

    def _emit(self, event):
        self.events.append(event)

    def _auto_turn(self, prompt):
        self.queued.append(prompt)


@pytest.fixture
def timers(monkeypatch):
    made = []
    monkeypatch.setattr(rb.threading, "Timer",
                        lambda delay, fn, args=(): made.append((delay, fn, args)) or _Noop())
    return made


def test_a_forced_stop_ends_the_run_instead_of_waking_again(timers):
    # Plenty of tools were called — that is exactly why the old check missed it.
    bridge = _Bridge(_Session(tools=7, end="loop guard"))

    bridge._maybe_auto_continue()

    assert not bridge.vibe_off, "vibe — переключатель одобрений, сам он не выключается"
    assert timers == [], "следующий автоход всё равно запланирован"
    assert any("принудительно" in e.get("text", "") for e in bridge.events)


def test_a_textual_call_stop_ends_it_too(timers):
    bridge = _Bridge(_Session(tools=2, end="tool call written as text"))
    bridge._maybe_auto_continue()
    assert not bridge.vibe_off
    assert timers == []


def test_a_normal_turn_still_wakes_again(timers):
    # The healthy path must be untouched: the turn did not conclude, the run continues.
    bridge = _Bridge(_Session(tools=4, end="tool call limit"))
    bridge._maybe_auto_continue()
    assert not bridge.vibe_off
    assert len(timers) == 1


def test_a_finished_answer_ends_the_run(timers):
    # The agent said it was done. A heartbeat one second later, while nothing is
    # running, is exactly what made vibe look broken.
    session = _Session(tools=3, end="final answer")
    bridge = _Bridge(session)

    bridge._maybe_auto_continue()

    assert not bridge.vibe_off, "vibe остаётся включён: его выключает человек, а не конец хода"
    assert timers == [], "автоход всё равно запланирован"
    assert not any("vibe выключен" in e.get("text", "").lower() for e in bridge.events)


def test_a_turn_the_person_stopped_ends_the_run_too(timers):
    session = _Session(tools=5, end="turn stopped by user request during stream")
    bridge = _Bridge(session)

    bridge._maybe_auto_continue()

    assert not bridge.vibe_off, "остановка хода прекращает прогон, но не режим"
    assert timers == []


def test_the_run_ending_never_flips_the_switch(timers, monkeypatch):
    """Only the person turns vibe off. The auto-continue decision may end a run,
    but it must never touch the mode itself — that is what made /vibe last one task."""
    bridge = _Bridge(_Session(tools=3, end="final answer"))
    flips = []
    monkeypatch.setattr(bridge, "set_vibe", lambda on: flips.append(on))

    bridge._maybe_auto_continue()

    assert flips == [], "авто-прогон выключил vibe за спиной у человека"


def test_an_unfinished_turn_continues(timers):
    # A tool-call limit is work left to do: the run is allowed to pick itself up.
    # Provider and network failures are the opposite (see the halting tests below):
    # retrying them a second later is the heartbeat loop, not progress.
    session = _Session(tools=9, end="tool call limit")
    bridge = _Bridge(session)

    bridge._maybe_auto_continue()

    assert not bridge.vibe_off
    assert len(timers) == 1, "оборванный по лимиту ход должен продолжаться"


def test_a_wake_that_was_asked_for_still_wakes(timers):
    # wait_heartbeat asked to be woken: that is not an idle turn, whatever the tools.
    session = _Session(tools=0, end="final answer")
    session.last_tool_output = "[HEARTBEAT_REQUEST: 7 | ждём сборку]"
    bridge = _Bridge(session)

    bridge._maybe_auto_continue()

    assert not bridge.vibe_off
    assert len(timers) == 1, "запрошенное пробуждение потерялось"


def test_turns_without_tools_stop_after_auto_max_idle_turns(timers):
    """3 хода подряд без единого вызова инструментов останавливают авто-прогон."""
    session = _Session(tools=0, end="tool call limit")
    bridge = _Bridge(session)

    # 1st idle turn
    bridge._maybe_auto_continue()
    assert len(timers) == 1
    assert bridge._idle_turns == 1

    # 2nd idle turn
    bridge._maybe_auto_continue()
    assert len(timers) == 2
    assert bridge._idle_turns == 2

    # 3rd idle turn -> stops!
    bridge._maybe_auto_continue()
    assert len(timers) == 2, "3-й холостой ход не должен планировать новый таймер"
    assert bridge._idle_turns == 0
    assert not bridge.vibe_off, "vibe остаётся включён"
    assert any("без вызова инструментов" in e.get("text", "") for e in bridge.events)


def test_a_turn_with_tools_resets_idle_counter(timers):
    """Ход с вызовом инструмента сбрасывает счётчик холостых ходов."""
    session_idle = _Session(tools=0, end="tool call limit")
    session_work = _Session(tools=2, end="tool call limit")
    bridge = _Bridge(session_idle)

    # 2 idle turns
    bridge._maybe_auto_continue()
    bridge._maybe_auto_continue()
    assert bridge._idle_turns == 2

    # 1 working turn
    bridge.session = session_work
    bridge._maybe_auto_continue()
    assert bridge._idle_turns == 0
    assert len(timers) == 3


@pytest.mark.parametrize("reason", [
    "provider error",
    "provider could not be created",
    "provider config invalid",
    "fallback stream failed",
    "network lost",
    "context overflow after 3 shrinks",
    "turn raised",
    "unhandled error",
])
def test_a_failed_turn_halts_the_run_instead_of_heartbeating(timers, reason):
    """Регрессия DeepSeek 402: ошибка провайдера завершала ход, а автоход через
    секунду отправлял тот же запрос снова — ошибка, «[Heartbeat завершен]
    Продолжай.», ошибка. Инструменты в этом ходу ничего не меняют: работа не
    продвинулась, провайдер сломан, повторять нечего."""
    bridge = _Bridge(_Session(tools=7, end=reason))

    bridge._maybe_auto_continue()

    assert timers == [], f"после «{reason}» автоход всё равно запланирован"
    assert bridge._idle_turns == 0
    assert bridge.vibe_mode is True, "vibe — переключатель одобрений, а не одна задача"
    assert any("автоход остановлен" in e.get("text", "") for e in bridge.events)


def test_a_user_cancel_halts_the_run_without_a_heartbeat(timers):
    """Ctrl+C закрывает генератор, и ход помечается «interrupted — the caller
    stopped reading». Раньше это считалось незавершённой работой, и vibe через
    секунду запускал новый ход за спиной у человека."""
    bridge = _Bridge(_Session(tools=5, end="interrupted — the caller stopped reading"))

    bridge._maybe_auto_continue()

    assert timers == [], "отменённый ход не должен продолжаться сам"
    assert bridge._idle_turns == 0
    assert not any("автоход" in e.get("text", "") for e in bridge.events)


def test_cancel_turn_disarms_the_timer_and_pending_wakes(monkeypatch):
    """Нажатие Ctrl+C отменяет и уже взведённый автоход, и пробуждения, которые
    пришли, пока ход ещё выполнялся: иначе `_drain_wakes` запустил бы новый ход
    сразу после отменённого."""
    bridge = rb.ReplBridge()
    bridge._pending_wakes.append("[Heartbeat завершен] Продолжай.")
    cancelled = []

    class _Timer:
        def cancel(self):
            cancelled.append(True)

    bridge._auto_timer = _Timer()
    monkeypatch.setattr(bridge.session, "cancel", lambda: None)
    monkeypatch.setattr(bridge.agent, "repair_history", lambda: None)

    bridge.cancel_turn()

    assert cancelled == [True]
    assert bridge._auto_timer is None
    assert bridge._pending_wakes == []
