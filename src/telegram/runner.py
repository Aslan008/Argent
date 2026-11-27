"""Telegram polling loop, agent turn execution, event consumption, delivery, and group games."""

import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from argent.logger import get_logger
from src.telegram import games as games_lib
from src.telegram import reactions as reactions_lib
from src.telegram.cards import approval_card, approval_keyboard, cut_markdown, publish_commands
from src.telegram.live import LiveStatus
from src.telegram.render import MAX_HTML, esc, format_html, one_line, turn_footer

log = get_logger("telegram_bot")

MAX_QUEUE = 5
LONG_ANSWER = 3 * (MAX_HTML - 200)
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
_CAPTURE_TOOLS = {"capture_desktop_screen", "capture_desktop_window", "get_clipboard_image"}


def _bot():
    return sys.modules["src.telegram.bot"]


def polling_loop(bridge) -> None:
    """Long polling loop with exponential backoff and conflict detection."""
    offset = None
    backoff = 1.0
    down_since: Optional[float] = None
    told_conflict = False

    bridge._quiet(bridge.client.delete_webhook)
    bridge._quiet(publish_commands, bridge.client)

    while not bridge._stop_event.is_set():
        try:
            if not bridge.client:
                break
            updates = bridge.client.get_updates(offset=offset, timeout=15)

            if getattr(bridge.client, "last_ok", True) is False:
                code = getattr(bridge.client, "last_code", 0)
                if down_since is None:
                    down_since = time.time()
                    log.warning(
                        "Telegram unreachable (%s %s); retrying with backoff",
                        code or "network",
                        getattr(bridge.client, "last_error", ""),
                    )
                if code == 409 and not told_conflict:
                    told_conflict = True
                    log.error(
                        "Telegram: another process is polling this bot (409). Only one Argent can use one bot token."
                    )
                delay = 30.0 if code in (401, 403) else backoff
                bridge._stop_event.wait(delay)
                backoff = min(backoff * 2, 30.0)
                continue

            if down_since is not None:
                log.info("Telegram reachable again after %.0fs", time.time() - down_since)
                down_since = None
            told_conflict = False
            backoff = 1.0

            for update in updates:
                offset = update.get("update_id", 0) + 1
                try:
                    bridge._handle_update(update)
                except Exception as e:
                    log.error("Error processing update: %s", e)
            bridge._report_stale()

        except Exception as e:
            if bridge._stop_event.is_set():
                break
            log.warning("Telegram polling error: %s (retrying in %.1fs)", e, backoff)
            bridge._stop_event.wait(backoff)
            backoff = min(backoff * 1.5, 10.0)


def report_stale(bridge) -> None:
    if not bridge._stale_skipped or not bridge.client:
        return
    skipped, bridge._stale_skipped = bridge._stale_skipped, []
    chat_id = _bot().get_telegram_chat_id()
    if not chat_id:
        return
    shown = "\n".join(f"• <i>{esc(one_line(t, 70))}</i>" for t in skipped[:5])
    more = f"\n… и ещё {len(skipped) - 5}" if len(skipped) > 5 else ""
    bridge.client.send_message(
        chat_id,
        f"⏱ <b>Пропущено сообщений: {len(skipped)}</b>\n"
        "Они пришли, пока Argent был недоступен (старше 15 минут), поэтому я их не выполнял — "
        f"вдруг задача уже неактуальна.\n\n{shown}{more}\n\nОтправьте заново, если нужно.",
    )


def maybe_send_artifact(bridge, chat_id: str | int, name: str, args: Dict[str, Any], result: Any) -> None:
    if name not in _CAPTURE_TOOLS or not bridge.client:
        return
    candidates = [str((args or {}).get("output_path") or "")]
    candidates += re.findall(
        r"([A-Za-z]:[\\/][^\s\"'<>|]+?\.(?:png|jpe?g|webp)|[\w./\\-]+?\.(?:png|jpe?g|webp))",
        str(result or ""),
    )
    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        try:
            if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES and p.stat().st_size <= 10 * 1024 * 1024:
                bridge._bg(bridge.client.send_photo, chat_id, str(p), "📸 Снимок экрана")
                return
        except OSError:
            continue


def run_prompt_turn(
    bridge, chat_id: str | int, text: str, message_id: Optional[int] = None, allowed_tools=None
) -> None:
    if not bridge.client:
        return
    sess = bridge.session_for(chat_id)
    bridge._prepare_session(chat_id, sess, allowed_tools)
    q = bridge._queue_of(chat_id)
    with bridge._lock:
        if bridge._busy(chat_id):
            if len(q) >= MAX_QUEUE:
                bridge.client.send_message(
                    chat_id,
                    f"⏳ <b>Argent сейчас выполняет задачу, а очередь заполнена ({MAX_QUEUE}).</b>\n"
                    "Дождитесь завершения или отправьте <code>/stop</code> для отмены.",
                )
                return
            q.append({"chat_id": chat_id, "text": text, "message_id": message_id, "allowed_tools": allowed_tools})
            position = len(q)
            queued = True
        else:
            queued = False
            sess.start(text, allowed_tools=allowed_tools)
            if not bridge._is_group_chat(chat_id):
                bridge._turn_started_at = time.monotonic()

    if queued:
        bridge.client.send_message(
            chat_id,
            f"🕓 <b>В очереди №{position}</b>\n<i>«{esc(one_line(text, 80))}»</i>\n"
            "Argent сейчас занят — выполню сразу после текущей задачи.",
            reply_markup={"inline_keyboard": [[{"text": "🗑 Убрать из очереди", "callback_data": f"q:del:{position - 1}"}]]},
            disable_notification=True,
        )
        return

    threading.Thread(
        target=bridge._event_consumer_worker,
        args=(chat_id, text, message_id),
        daemon=True,
        name="ArgentTelegramConsumer",
    ).start()


def drain_queue(bridge, chat_id: str | int | None = None) -> None:
    bot = _bot()
    if not bridge.client or bridge._stop_event.is_set():
        return
    keys = [str(chat_id)] if chat_id is not None else list(bridge._queues.keys())
    for key in keys:
        with bridge._lock:
            q = bridge._queues.get(key)
            if not q or bridge._busy(key):
                continue
            item = q.pop(0)
        bridge.client.send_message(
            item["chat_id"],
            f"▶️ <b>Из очереди:</b> <i>«{esc(one_line(item['text'], 80))}»</i>",
            disable_notification=True,
            reply_to=item.get("message_id"),
        )
        if not bridge._is_group_chat(key) and bot.get_telegram_mode() == "shared":
            bot._console_print(f"\n[bold #58a6ff]📱 [Telegram, из очереди]:[/bold #58a6ff] {item['text']}")
        bridge._run_prompt_turn(
            item["chat_id"],
            item["text"],
            message_id=item.get("message_id"),
            allowed_tools=item.get("allowed_tools"),
        )
        return


def event_consumer_worker(bridge, chat_id: str | int, title: str = "", message_id: Optional[int] = None) -> None:
    bot = _bot()
    if not bridge.client:
        return

    live = LiveStatus(bridge.client, chat_id, title=title)
    bridge._active_lives.append(live)
    sess = bridge.session_for(chat_id)
    bridge._start_typing(chat_id)
    content: List[str] = []
    errors: List[str] = []
    snapshot: Optional[Dict[str, Any]] = None
    stopped = False
    failed = False
    pending_args: Dict[str, Dict[str, Any]] = {}
    wrote_phase = False

    try:
        while True:
            event = sess.get_event()
            etype = event.get("type")

            if etype == "approval_request":
                bridge._stop_typing()
                bridge._send_approval_request(chat_id, event)
                live.phase("🔐 Жду вашего решения")
                bridge._start_typing(chat_id)
            elif etype == "tool_start":
                name = event.get("name", "инструмент")
                args = event.get("args") if isinstance(event.get("args"), dict) else {}
                pending_args[name] = args
                live.begin(name, args)
                wrote_phase = False
                if bot.get_telegram_mode() == "shared":
                    bot._console_print(f"[dim]⚙️ [Telegram]: {name}...[/dim]")
            elif etype == "tool_end":
                name = event.get("name", "")
                live.end(name, event.get("result", ""), event.get("duration_secs"))
                bridge._maybe_send_artifact(chat_id, name, pending_args.pop(name, {}), event.get("result", ""))
            elif etype == "diff":
                live.diff(event.get("file", ""), event.get("diff", ""))
            elif etype == "thinking":
                if not wrote_phase:
                    live.phase("🧠 Размышляю…")
            elif etype in ("content", "content_stream"):
                content.append(event.get("text", ""))
                if live.started and not wrote_phase:
                    wrote_phase = True
                    live.phase("✍️ Пишу ответ…")
            elif etype == "content_replace":
                content = [event.get("text", "")]
            elif etype == "notice":
                live.note(re.sub(r"^\[(?:Argent|System):?\s*|\]$", "", str(event.get("text", "")).strip()))
            elif etype == "error":
                text = str(event.get("text", ""))
                if "прервано пользователем" in text.lower():
                    stopped = True
                else:
                    errors.append(text)
            elif etype == "turn_snapshot":
                snapshot = event.get("data") if isinstance(event.get("data"), dict) else None
            elif etype in ("cancelling",):
                stopped = True
            elif etype == "done":
                break
    except Exception as e:
        log.error("Error in event consumer: %s", e)
        errors.append(f"Ошибка сессии: {e}")
        failed = True
    finally:
        bridge._stop_typing(chat_id)
        if not bridge._is_group_chat(chat_id):
            bridge._turn_started_at = None

    final_text = "".join(content).strip()
    chosen_reaction = None
    if bot.get_telegram_reactions() != "off":
        final_text, chosen_reaction = reactions_lib.extract(final_text)
    quiz = None
    if bot.get_telegram_games() and bridge._is_group_chat(chat_id):
        final_text, quiz = games_lib.extract(final_text, bot.get_telegram_game_time())
    state = "stopped" if stopped else ("failed" if (failed or (errors and not final_text)) else "done")
    try:
        if live.started:
            live.finish(state)
        elif live in bridge._active_lives:
            live.drop()
        bridge._deliver_result(chat_id, final_text, errors, state, snapshot, message_id)
        bridge._react(chat_id, message_id, bridge._turn_reaction(chat_id, state, chosen_reaction))
        if quiz:
            bridge._start_game(chat_id, quiz)
    except Exception as e:
        log.warning("could not deliver the result to Telegram: %s", e)
    finally:
        if live in bridge._active_lives:
            bridge._active_lives.remove(live)
        if not bridge._is_group_chat(chat_id):
            bridge._turn_started_at = None
        bridge._drain_queue(chat_id)


def turn_reaction(bridge, chat_id: str | int, state: str, chosen: Optional[str]) -> Optional[str]:
    if bridge._is_group_chat(chat_id):
        if _bot().get_telegram_reactions() == "off" or state != "done":
            return None
        return chosen
    return {"done": "👍", "stopped": None, "failed": "😢"}[state]


def start_game(bridge, chat_id: str | int, spec: dict) -> None:
    if not bridge.client:
        return
    round_ = bridge._games.start(chat_id, spec)
    if round_ is None:
        bridge.client.send_message(chat_id, "🎲 В этом чате уже идёт раунд — дождитесь его конца.")
        return
    res = bridge.client.send_message(
        chat_id, games_lib.question_text(round_), reply_markup=games_lib.keyboard(round_)
    )
    round_.message_id = bridge._message_id(res)
    if round_.open_ended:
        return
    timer = threading.Timer(round_.seconds, bridge._finish_game, args=(chat_id, round_.id))
    timer.daemon = True
    timer.start()


def finish_game(bridge, chat_id: str | int, round_id: Optional[str] = None) -> None:
    if not bridge.client:
        return
    round_ = bridge._games.close(chat_id)
    if round_ is None or not round_.message_id:
        return
    bridge.client.edit_message_text(
        chat_id,
        round_.message_id,
        games_lib.result_text(round_, bridge._games.scoreboard(chat_id)),
        reply_markup={"inline_keyboard": []},
    )


def answer_game(bridge, chat_id: str | int, sender: Dict[str, Any], data: str, query_id: str) -> None:
    if not bridge.client:
        return
    parts = str(data).split(":")
    if len(parts) != 3 or not parts[2].isdigit():
        bridge.client.answer_callback_query(query_id, "Этот раунд уже закрыт.")
        return
    round_ = bridge._games.find(chat_id, parts[1])
    if not round_:
        bridge.client.answer_callback_query(query_id, "Этот раунд уже закрыт.")
        return
    status = bridge._games.answer(
        chat_id, round_.id, sender.get("id", ""), bridge._display_name(sender), int(parts[2])
    )
    if status in ("correct", "wrong"):
        right = round_.options[round_.answer]
        bridge.client.answer_callback_query(
            query_id,
            "✅ Верно!" if status == "correct" else f"❌ Нет, правильно: {right}",
            alert=True,
        )
        return
    toast = {
        "ok": "Принято ✅",
        "complete": "Принято ✅",
        "already": "Вы уже ответили",
        "closed": "Раунд закрыт",
        "timeout": "Время вышло",
        "bad": "Нет такого варианта",
    }.get(status, "Принято")
    bridge.client.answer_callback_query(query_id, toast)
    if status == "complete":
        bridge._finish_game(chat_id, round_.id)


def deliver_result(
    bridge,
    chat_id: str | int,
    final_text: str,
    errors: List[str],
    state: str,
    snapshot: Optional[Dict[str, Any]],
    message_id: Optional[int],
) -> None:
    assert bridge.client is not None
    bot = _bot()
    in_group = bridge._is_group_chat(chat_id)
    footer = turn_footer(snapshot, compact=in_group, with_model=not in_group)
    if final_text:
        body = final_text
        if errors:
            body += "\n\n⚠️ **Были ошибки:**\n" + "\n".join(f"- {one_line(e, 160)}" for e in errors[:3])
        html_body = format_html(body)
        if state == "stopped":
            html_body += "\n\n⏹ <i>Остановлено до завершения. Напишите «продолжай», чтобы вернуться к задаче.</i>"
        document = None
        if len(html_body) > LONG_ANSWER:
            document = ("answer.md", final_text.encode("utf-8"))
            html_body = format_html(cut_markdown(final_text, 2200)) + "\n\n<i>… полный ответ — во вложении.</i>"
        bridge.client.send_message(chat_id, html_body + (f"\n\n{footer}" if footer else ""), parse_mode="HTML")
        if document is not None:
            bridge.client.send_document_bytes(chat_id, document[0], document[1], caption="📎 Полный ответ")
    elif state == "stopped":
        bridge.client.send_message(
            chat_id,
            "⏹ <b>Остановлено.</b> Напишите «продолжай», чтобы вернуться к задаче."
            + (f"\n\n{footer}" if footer else ""),
        )
    elif errors:
        detail = "\n".join(one_line(e, 400) for e in errors[:3])
        bridge.client.send_message(
            chat_id,
            f"❌ <b>Не получилось</b>\n<pre>{esc(detail)}</pre>" + (f"\n\n{footer}" if footer else ""),
        )
    else:
        bridge.client.send_message(chat_id, "✅ <b>Готово.</b>" + (f"\n\n{footer}" if footer else ""))

    if final_text and bot.get_telegram_mode() == "shared" and not bridge._is_group_chat(chat_id):
        try:
            from rich.markdown import Markdown
            from rich.panel import Panel

            from argent.ui import console

            console.print()
            console.print(
                Panel(
                    Markdown(final_text),
                    title="[bold #58a6ff]🤖 Argent → Telegram[/bold #58a6ff]",
                    border_style="#58a6ff",
                )
            )
        except Exception:
            bot._console_print(f"\n[bold #58a6ff]🤖 [Argent → Telegram]:[/bold #58a6ff]\n{final_text}\n")


def send_approval_request(bridge, chat_id: str | int, event: Dict[str, Any]) -> None:
    if not bridge.client:
        return
    aid = event.get("id")
    destructive = bool(event.get("destructive", False))
    card = approval_card(str(event.get("action", "")), destructive)
    res = bridge.client.send_message(
        chat_id,
        card,
        reply_markup=approval_keyboard("appr", aid, event.get("grant_key"), destructive),
        parse_mode="HTML",
    )
    bridge._remember_card(chat_id, res, card)
