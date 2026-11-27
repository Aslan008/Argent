"""Terminal-to-Telegram mirroring, companion live panels, and dual-device approvals."""

import json
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from argent.logger import get_logger
from src.bridge.events import to_event
from src.telegram.cards import DECISION_LABELS, approval_card, approval_keyboard, select_keyboard
from src.telegram.live import LiveStatus
from src.telegram.render import esc, format_html, one_line, turn_footer

log = get_logger("telegram_bot")


def _bot():
    return sys.modules["src.telegram.bot"]


class TerminalTurn:
    """A task running at the PC, as the phone sees it."""

    def __init__(self, user_input: str, live: LiveStatus, source: str):
        self.user_input = user_input
        self.live = live
        self.source = source
        self.content: List[str] = []
        self.errors: List[str] = []
        self.snapshot: Optional[Dict[str, Any]] = None
        self.stopped = False


def pump(bridge, fn: Callable[..., Any], *args: Any) -> None:
    """Run fn(*args) on the dedicated mirror thread in arrival order."""
    with bridge._pump_lock:
        if bridge._pump_thread is None or not bridge._pump_thread.is_alive():
            bridge._pump_thread = threading.Thread(
                target=bridge._pump_loop, daemon=True, name="ArgentTelegramMirror"
            )
            bridge._pump_thread.start()
    bridge._pump_q.put((fn, args))


def pump_loop(bridge) -> None:
    while True:
        fn, args = bridge._pump_q.get()
        try:
            fn(*args)
        except Exception as e:
            log.debug("telegram mirror step failed: %s", e)


def notify_terminal_turn_started(bridge, user_input: str, source: str = "repl", wait: bool = True) -> None:
    """Show a PC-started task on the phone with a live status panel and Stop button."""
    chat_id = _bot().get_telegram_chat_id()
    if not chat_id or not bridge.client:
        return
    if bridge._term is not None:
        bridge._term.live.finish("done")
    clean_input = " ".join((user_input or "").split())
    live = LiveStatus(bridge.client, chat_id, title=clean_input, label="Выполняется на ПК")
    bridge._active_lives.append(live)
    bridge._term = TerminalTurn(user_input, live, source)
    bridge._turn_started_at = time.monotonic()

    def _show() -> None:
        bridge._start_typing(chat_id)
        try:
            live.start()
        except Exception as e:
            log.warning("Failed to send terminal turn start notification: %s", e)
        if live.message_id is not None:
            bridge._active_terminal_msg_id = live.message_id

    if wait:
        _show()
    else:
        bridge._pump(_show)


def notify_terminal_turn_completed(
    bridge, user_input: str, response_text: str, state: Optional[str] = None, wait: bool = True
) -> None:
    """Send completion notification to Telegram when a terminal turn finishes."""
    term, bridge._term = bridge._term, None
    bridge._turn_started_at = None
    if wait:
        bridge._finish_terminal_turn(term, user_input, response_text, state)
    else:
        bridge._pump(bridge._finish_terminal_turn, term, user_input, response_text, state)


def finish_terminal_turn(
    bridge, term: Optional[TerminalTurn], user_input: str, response_text: str, state: Optional[str]
) -> None:
    bridge._stop_typing()
    chat_id = _bot().get_telegram_chat_id()
    if not chat_id or not bridge.client:
        return
    try:
        snapshot = None
        if term is not None:
            snapshot = term.snapshot
            response_text = response_text or "".join(term.content).strip()
            state = state or (
                "stopped" if term.stopped else ("failed" if term.errors and not response_text else "done")
            )
            term.live.finish(state)
            if term.live in bridge._active_lives:
                bridge._active_lives.remove(term.live)
        bridge._active_terminal_msg_id = None
        state = state or "done"

        clean_input = one_line(user_input, 80)
        head = {
            "done": "🔔 <b>[Терминал] Задача завершена</b>",
            "stopped": "⏹ <b>[Терминал] Задача остановлена</b>",
            "failed": "❌ <b>[Терминал] Задача завершилась ошибкой</b>",
        }.get(state, "🔔 <b>[Терминал] Задача завершена</b>")
        body = format_html(response_text) if response_text else "<i>(без текстового вывода)</i>"
        footer = turn_footer(snapshot)
        text = f"{head}\n<i>«{esc(clean_input)}»</i>\n\n{body}" + (f"\n\n{footer}" if footer else "")
        bridge.client.send_message(chat_id, text, parse_mode="HTML")
    except Exception as e:
        log.warning("Failed to send terminal turn completion to Telegram: %s", e)
    finally:
        bridge._drain_queue()


def mirror_event(bridge, event: Dict[str, Any]) -> None:
    if bridge._pump_q.qsize() > 4000 and event.get("type") in ("content", "content_stream", "thinking"):
        return
    bridge._pump(bridge._mirror_event_now, event)


def mirror_event_now(bridge, event: Dict[str, Any]) -> None:
    etype = event.get("type")
    if etype in ("approval_request", "select_request"):
        if bridge.mirrors_terminal:
            (bridge._mirror_tui_approval if etype == "approval_request" else bridge._mirror_tui_select)(event)
        return
    term = bridge._term
    if term is None:
        return
    live = term.live
    if etype == "tool_start":
        live.begin(event.get("name", ""), event.get("args") if isinstance(event.get("args"), dict) else {})
    elif etype == "tool_end":
        live.end(event.get("name", ""), event.get("result", ""), event.get("duration_secs"))
    elif etype == "diff":
        live.diff(event.get("file", ""), event.get("diff", ""))
    elif etype == "thinking":
        live.phase("🧠 Размышляю…")
    elif etype in ("content", "content_stream"):
        term.content.append(event.get("text", ""))
    elif etype == "content_replace":
        term.content = [event.get("text", "")]
    elif etype == "notice":
        live.note(re.sub(r"^\[(?:Argent|System):?\s*|\]$", "", str(event.get("text", "")).strip()))
    elif etype == "error":
        text = str(event.get("text", ""))
        if "прервано" in text.lower():
            term.stopped = True
        else:
            term.errors.append(text)
    elif etype == "turn_snapshot":
        term.snapshot = event.get("data") if isinstance(event.get("data"), dict) else None
    elif etype in ("cancelling",):
        term.stopped = True
    elif etype == "done" and term.source == "tui":
        bridge.notify_terminal_turn_completed(term.user_input, "".join(term.content).strip(), wait=True)


def tee_chunks(bridge, chunks: Any) -> Any:
    """Wrap the classic terminal's chunk stream so the phone sees tools running."""
    for chunk in chunks:
        try:
            ev = to_event(chunk) if isinstance(chunk, dict) else None
            if ev is not None:
                bridge.mirror_event(ev)
        except Exception:
            pass
        yield chunk


def relay_terminal_approval(
    bridge,
    action: str,
    destructive: bool,
    grant_key: Optional[str],
    terminal_fn: Callable[[str, bool, Optional[str]], str],
) -> str:
    """Simultaneously prompt in terminal and send interactive approval buttons to Telegram."""
    chat_id = _bot().get_telegram_chat_id()
    if not chat_id or not bridge.client or bridge._stop_event.is_set():
        return terminal_fn(action, destructive, grant_key)

    with bridge._lock:
        bridge._approval_counter += 1
        aid = bridge._approval_counter
        done_event = threading.Event()
        entry = {
            "event": done_event,
            "decision": "deny",
            "resolved": False,
            "msg_id": None,
            "action": action,
            "chat_id": chat_id,
            "destructive": destructive,
        }
        bridge._pending_terminal_approvals[aid] = entry

    card = approval_card(action, destructive, source="Терминал")
    tg_res = bridge.client.send_message(
        chat_id, card, reply_markup=approval_keyboard("appr", aid, grant_key, destructive), parse_mode="HTML"
    )
    mid = bridge._remember_card(chat_id, tg_res, card)
    if mid is not None:
        entry["msg_id"] = mid
        entry["html"] = card

    def _run_terminal_prompt():
        try:
            dec = terminal_fn(action, destructive, grant_key)
            bridge._resolve_terminal_approval(aid, dec, source="terminal")
        except BaseException:
            bridge._resolve_terminal_approval(aid, "deny", source="terminal")

    threading.Thread(
        target=_run_terminal_prompt, daemon=True, name=f"ArgentTerminalApproval-{aid}"
    ).start()
    done_event.wait()

    with bridge._lock:
        decision = entry.get("decision", "deny")
        bridge._pending_terminal_approvals.pop(aid, None)
    return decision


def resolve_terminal_approval(bridge, aid: int, decision: str, source: str = "telegram") -> None:
    with bridge._lock:
        entry = bridge._pending_terminal_approvals.get(aid)
        if not entry or entry["resolved"]:
            return
        entry["decision"] = decision if decision in ("once", "always", "deny") else "deny"
        entry["resolved"] = True
        entry["event"].set()

    chat_id = entry.get("chat_id")
    msg_id = entry.get("msg_id")
    label = DECISION_LABELS.get(decision, decision)

    if bridge.client and chat_id and msg_id:
        who = "с телефона" if source == "telegram" else "на ПК"
        base = entry.get("html") or approval_card(
            entry.get("action", ""), bool(entry.get("destructive")), source="Терминал"
        )
        bridge.client.edit_message_text(
            chat_id=chat_id,
            message_id=msg_id,
            text=f"{base}\n\n<b>Решение ({who}):</b> {esc(label)}",
            reply_markup={"inline_keyboard": []},
        )

    if source == "telegram":
        _bot()._console_print(f"\n[bold green]✓ Решение получено из Telegram: {label}[/bold green]")


def mirror_tui_approval(bridge, event: Dict[str, Any]) -> None:
    chat_id = _bot().get_telegram_chat_id()
    if not chat_id or not bridge.client:
        return
    aid = event.get("id")
    destructive = bool(event.get("destructive"))
    card = approval_card(str(event.get("action", "")), destructive, source="Терминал")
    res = bridge.client.send_message(
        chat_id,
        card,
        reply_markup=approval_keyboard("tui:ap", aid, event.get("grant_key"), destructive),
        parse_mode="HTML",
    )
    mid = bridge._remember_card(chat_id, res, card)
    if mid is not None:
        bridge._cards[("ap", str(aid))] = {"chat_id": chat_id, "msg_id": mid, "html": card}


def mirror_tui_select(bridge, event: Dict[str, Any]) -> None:
    options = [str(o) for o in (event.get("options") or [])][:10]
    chat_id = _bot().get_telegram_chat_id()
    if not options or not chat_id or not bridge.client:
        return
    sid = str(event.get("id"))
    multi = bool(event.get("multi"))
    checked = [bool(b) for b in (event.get("initial_checked") or [])][: len(options)]
    checked += [False] * (len(options) - len(checked))
    card = f"❓ <b>{esc(one_line(event.get('title', ''), 300))}</b>" + (
        "\n<i>Отметьте нужное и нажмите «Готово»</i>" if multi else ""
    )
    info = {"chat_id": chat_id, "options": options, "multi": multi, "checked": checked, "html": card}
    res = bridge.client.send_message(
        chat_id, card, reply_markup=select_keyboard(sid, info), parse_mode="HTML"
    )
    mid = bridge._remember_card(chat_id, res, card)
    if mid is not None:
        info["msg_id"] = mid
        bridge._cards[("sel", sid)] = info


def mirror_resolved(bridge, kind: str, ident: Any, outcome: str = "") -> None:
    """Close a mirrored TUI card on the phone after the PC answered it."""
    card = bridge._cards.pop((kind, str(ident)), None)
    if not card or not bridge.client:
        return
    label = DECISION_LABELS.get(outcome, outcome) if kind == "ap" else outcome
    text = card["html"] + (
        f"\n\n<b>Решение (на ПК):</b> {esc(label)}" if label else "\n\n<i>Отвечено на ПК</i>"
    )
    bridge.client.edit_message_text(
        chat_id=card["chat_id"], message_id=card["msg_id"], text=text, reply_markup={"inline_keyboard": []}
    )


def handle_tui_callback(bridge, query_id: Optional[str], data: str) -> None:
    bot = _bot()
    frontend = bridge._terminal_frontend
    parts = data.split(":")
    kind = parts[1] if len(parts) > 1 else ""

    def answer(text: Optional[str] = None) -> None:
        if bridge.client and query_id:
            if text:
                bridge.client.answer_callback_query(query_id, text)
            else:
                bridge.client.answer_callback_query(query_id)

    if frontend is None:
        answer("Терминал недоступен")
        return

    if kind == "ap" and len(parts) == 4:
        _, _, aid, decision = parts
        card = bridge._cards.pop(("ap", aid), None)
        if card is None:
            answer("Уже отвечено")
            return
        try:
            frontend.reply_approval(int(aid), decision)
        except Exception as e:
            log.warning("could not relay approval to the terminal: %s", e)
        label = DECISION_LABELS.get(decision, decision)
        answer(f"Выбор: {label}")
        bridge.client.edit_message_text(
            chat_id=card["chat_id"],
            message_id=card["msg_id"],
            text=f"{card['html']}\n\n<b>Решение (с телефона):</b> {esc(label)}",
            reply_markup={"inline_keyboard": []},
        )
        bot._console_print(f"\n[bold green]✓ Решение получено из Telegram: {label}[/bold green]")
        return

    sid = parts[2] if len(parts) > 2 else ""
    card = bridge._cards.get(("sel", sid))
    if card is None:
        answer("Уже отвечено")
        return

    def close(summary: str) -> None:
        bridge.client.edit_message_text(
            chat_id=card["chat_id"],
            message_id=card["msg_id"],
            text=f"{card['html']}\n\n<b>Ответ (с телефона):</b> {esc(summary)}",
            reply_markup={"inline_keyboard": []},
        )

    try:
        if kind == "sel" and len(parts) == 4:
            value = card["options"][int(parts[3])]
            bridge._cards.pop(("sel", sid), None)
            frontend.reply_select(sid, value)
            answer("Выбрано")
            close(value)
        elif kind == "mt" and len(parts) == 4:
            i = int(parts[3])
            card["checked"][i] = not card["checked"][i]
            answer()
            bridge.client.edit_message_reply_markup(card["chat_id"], card["msg_id"], select_keyboard(sid, card))
        elif kind == "md":
            chosen = [o for o, c in zip(card["options"], card["checked"]) if c]
            bridge._cards.pop(("sel", sid), None)
            frontend.reply_select(sid, json.dumps(chosen, ensure_ascii=False))
            answer("Отправлено")
            close(", ".join(chosen) or "ничего")
        elif kind == "sc":
            bridge._cards.pop(("sel", sid), None)
            frontend.reply_select(sid, None)
            answer("Отменено")
            close("отмена")
        else:
            answer()
    except (ValueError, IndexError) as e:
        log.debug("bad select callback %r: %s", data, e)
        answer()
    except Exception as e:
        log.warning("could not relay the answer to the terminal: %s", e)
        answer("Не удалось передать ответ")
