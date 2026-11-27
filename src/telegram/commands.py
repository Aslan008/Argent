"""Telegram incoming update, callback, upload, and slash-command handlers."""

import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from argent.logger import get_logger
from src.bridge import persona as persona_lib
from src.bridge.policy import ChatPolicy, annotate
from src.telegram import games as games_lib
from src.telegram import members as members_lib
from src.telegram.cards import DECISION_LABELS, MODE_DESC, MODE_LABEL, REPLY_BUTTONS, send_welcome
from src.telegram.live import STOP_CALLBACK
from src.telegram.render import esc, one_line

log = get_logger("telegram_bot")

STALE_AFTER = 900
MAX_ATTACH = 20 * 1024 * 1024

_SENSITIVE_NAMES = re.compile(
    r"(^\.env|\.pem$|\.key$|\.pfx$|\.p12$|^id_(rsa|dsa|ecdsa|ed25519)|credentials|secret|\.argent_coder_config|^\.netrc$|^\.npmrc$|^\.pypirc$)",
    re.IGNORECASE,
)
_SENSITIVE_DIRS = {".git", ".ssh", ".gnupg", ".aws", ".kube"}
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def _bot():
    return sys.modules["src.telegram.bot"]


def handle_update(bridge, update: Dict[str, Any]) -> None:
    if "callback_query" in update:
        bridge._handle_callback_query(update["callback_query"])
        return
    if "message" in update:
        bridge._handle_message(update["message"])


def handle_callback_query(bridge, query: Dict[str, Any]) -> None:
    bot = _bot()
    query_id = query.get("id")
    user = query.get("from", {})
    sender_id = str(user.get("id", ""))
    message = query.get("message", {})
    chat = message.get("chat", {}) or {}
    chat_id = str(chat.get("id", ""))
    msg_id = message.get("message_id")
    data = query.get("data", "")

    policy = bridge._policy_for(chat_id, str(chat.get("type") or ""), sender_id)
    if policy is None:
        if bridge.client and query_id:
            bridge.client.answer_callback_query(query_id, "⛔ Доступ запрещен.")
        return
    if data.startswith("qz:"):
        bridge._answer_game(chat_id, query.get("from") or {}, data, query_id)
        return
    if policy.is_group and not bridge._is_owner(sender_id):
        if bridge.client and query_id:
            bridge.client.answer_callback_query(query_id, "⛔ В группе кнопками управляет только владелец.")
        return

    if data == STOP_CALLBACK:
        if bridge.client and query_id:
            bridge.client.answer_callback_query(query_id, "⏹️ Прерывание выполнения...")
        bridge._stop_work(chat_id)
        for live in list(bridge._active_lives):
            live.request_stop_ui()
        if not bridge._is_group_chat(chat_id) and bot.get_telegram_mode() == "shared":
            bot._console_print("\n[bold yellow]⏹️ [Telegram]: Выполнение прервано пользователем по кнопке (Ctrl+C).[/bold yellow]")
        return

    if data.startswith("ui:") or data.startswith("q:"):
        bridge._handle_panel_callback(query_id, chat_id, msg_id, data)
        return
    if data.startswith("tui:"):
        bridge._handle_tui_callback(query_id, data)
        return
    if not data.startswith("appr:"):
        if bridge.client and query_id:
            bridge.client.answer_callback_query(query_id)
        return

    parts = data.split(":")
    if len(parts) != 3:
        return
    _, approval_id_str, decision = parts
    try:
        aid = int(approval_id_str)
    except ValueError:
        return

    label = DECISION_LABELS.get(decision, decision)
    if aid in bridge._pending_terminal_approvals:
        if bridge.client and query_id:
            bridge.client.answer_callback_query(query_id, f"Выбор: {label}")
        bridge._resolve_terminal_approval(aid, decision, source="telegram")
        return

    bridge.session_for(chat_id).reply_approval(aid, decision)
    if bridge.client:
        if query_id:
            bridge.client.answer_callback_query(query_id, f"Выбор: {label}")
        base = bridge._card_html.pop((chat_id, msg_id), None) or esc(message.get("text") or "")
        bridge.client.edit_message_text(
            chat_id=chat_id,
            message_id=msg_id,
            text=f"{base}\n\n<b>Решение:</b> {esc(label)}",
            reply_markup={"inline_keyboard": []},
        )


def handle_panel_callback(bridge, query_id: Optional[str], chat_id: str, msg_id: Any, data: str) -> None:
    bot = _bot()
    if not bridge.client:
        return
    back = {"inline_keyboard": [[{"text": "☰ Меню", "callback_data": "ui:menu"}]]}
    refresh = {"inline_keyboard": [[{"text": "🔄 Обновить", "callback_data": "ui:status"}, {"text": "☰ Меню", "callback_data": "ui:menu"}]]}
    parts = data.split(":")
    answer = ""
    action = parts[1] if len(parts) > 1 else ""

    if parts[0] == "q":
        q = bridge._queue_of(chat_id)
        if action == "clear":
            q.clear()
            answer = "Очередь очищена"
        elif action == "del" and len(parts) == 3 and parts[2].isdigit() and int(parts[2]) < len(q):
            q.pop(int(parts[2]))
            answer = "Убрано"
        text, kb = bridge._queue_card(chat_id)
        if answer:
            bridge.client.answer_callback_query(query_id, answer)
        else:
            bridge.client.answer_callback_query(query_id)
        bridge._show(chat_id, msg_id, text, kb)
        return

    if action == "stop":
        answer = "Останавливаю…" if bridge._stop_work(chat_id) else "Сейчас нечего останавливать"
        for live in list(bridge._active_lives):
            live.request_stop_ui()
    elif action == "vibe":
        sess = bridge.session_for(chat_id)
        new = sess.set_vibe(not bool(getattr(sess, "vibe", False)))
        answer = "Vibe включён" if new else "Vibe выключен"
    elif action == "mode" and len(parts) == 3 and parts[2] in MODE_LABEL and not bridge._is_group_chat(chat_id):
        bot.set_telegram_mode(parts[2])
        answer = f"Режим: {MODE_LABEL[parts[2]]}"
    elif action == "new" and len(parts) == 3 and parts[2] == "yes":
        bridge._reset_dialog(chat_id)
        answer = "Новый диалог начат"

    if query_id:
        if answer:
            bridge.client.answer_callback_query(query_id, answer)
        else:
            bridge.client.answer_callback_query(query_id)

    if action == "status":
        bridge._show(chat_id, msg_id, bridge._status_card(chat_id), refresh)
    elif action == "help":
        bridge._show(chat_id, msg_id, bridge._help_card(), back)
    elif action == "queue":
        text, kb = bridge._queue_card(chat_id)
        bridge._show(chat_id, msg_id, text, kb)
    elif action == "mode" and len(parts) == 2:
        mode = bot.get_telegram_mode()
        kb = {
            "inline_keyboard": [
                [{"text": ("● " if mode == m else "○ ") + MODE_LABEL[m], "callback_data": f"ui:mode:{m}"}]
                for m in ("shared", "isolated")
            ]
            + [[{"text": "☰ Меню", "callback_data": "ui:menu"}]]
        }
        text = (
            "<b>Режим работы</b>\n\n"
            f"{MODE_LABEL['shared']} — {esc(MODE_DESC['shared'])}.\n\n"
            f"{MODE_LABEL['isolated']} — {esc(MODE_DESC['isolated'])}."
        )
        bridge._show(chat_id, msg_id, text, kb)
    elif action == "new" and len(parts) == 2:
        kb = {"inline_keyboard": [[{"text": "🆕 Да, начать заново", "callback_data": "ui:new:yes"}, {"text": "Отмена", "callback_data": "ui:menu"}]]}
        bridge._show(chat_id, msg_id, "🆕 <b>Начать новый диалог?</b>\nКонтекст текущего будет сброшен.", kb)
    else:
        text, kb = bridge._menu_card(chat_id)
        bridge._show(chat_id, msg_id, text, kb)


def save_upload(bridge, file_id: str, name_hint: str, suffix_default: str = "") -> Optional[Tuple[str, str]]:
    if not bridge.client:
        return None
    info = bridge.client.get_file(file_id)
    if not info or not info.get("file_path"):
        return None
    if int(info.get("file_size") or 0) > MAX_ATTACH:
        return None
    remote = info["file_path"]
    base = re.sub(r"[^\w.\- ]+", "_", name_hint or Path(remote).name)[:80].strip() or "file"
    if not Path(base).suffix:
        base += Path(remote).suffix or suffix_default
    local = Path(".argent") / "artifacts" / "telegram_uploads" / f"{int(time.time())}_{base}"
    if bridge.client.download_file(remote, str(local)):
        return str(local), remote
    return None


def ingest_attachments(bridge, message: Dict[str, Any], text: str) -> str:
    photos = message.get("photo")
    doc = message.get("document")
    notes: List[str] = []
    try:
        if photos and isinstance(photos, list):
            got = bridge._save_upload(photos[-1].get("file_id"), "", ".jpg")
            if got:
                bridge._queue_image(got[0], "Telegram Photo")
                if not text:
                    text = "Пользователь отправил скриншот/изображение. Проанализируй его и опиши, что там видно."
        elif doc:
            is_image = str(doc.get("mime_type", "")).startswith("image/")
            got = bridge._save_upload(doc.get("file_id"), doc.get("file_name") or "", ".bin")
            if got and is_image:
                bridge._queue_image(got[0], "Telegram Photo")
                if not text:
                    text = "Пользователь отправил скриншот/изображение. Проанализируй его и опиши, что там видно."
            elif got:
                notes.append(f"[Пользователь прислал файл из Telegram: {got[0]}]")
                if not text:
                    text = "Пользователь прислал файл. Посмотри его и скажи, что в нём."
            elif doc.get("file_size") and int(doc["file_size"]) > MAX_ATTACH:
                bridge.client.send_message(
                    message.get("chat", {}).get("id"), "⚠️ Файл больше 20 МБ — Telegram не отдаёт такие боту."
                )
    except Exception as e:
        log.error("Failed downloading telegram attachment: %s", e)
    return (text + ("\n\n" + "\n".join(notes) if notes else "")).strip()


def handle_message(bridge, message: Dict[str, Any]) -> None:
    bot = _bot()
    chat = message.get("chat", {}) or {}
    chat_id = str(chat.get("id", ""))
    chat_type = str(chat.get("type") or "")
    user = message.get("from", {}) or {}
    sender_id = str(user.get("id", ""))
    text = (message.get("text") or message.get("caption") or "").strip()
    has_attachment = bool(message.get("photo") or message.get("document"))
    is_media = any(k in message for k in ("voice", "audio", "video", "video_note", "sticker"))

    if not text and not has_attachment and not is_media and not message.get("new_chat_members"):
        return

    policy = bridge._policy_for(chat_id, chat_type, sender_id)
    if policy is None:
        if bridge._is_group_chat(chat_id, chat_type):
            bridge._announce_group_unbound(chat_id)
        elif not bot.get_telegram_chat_id():
            if bridge.client:
                bridge.client.send_message(
                    chat_id,
                    f"🔐 <b>Argent Security</b>\n\n"
                    f"Ваш Chat ID: <code>{chat_id}</code>\n"
                    "Бот ещё не привязан к вашей установке Argent.\n"
                    "Выполните в терминале Argent команду: <code>/telegram setup</code>",
                )
        else:
            log.warning("Rejected unauthorized message from chat_id %s (%s)", chat_id, user.get("username"))
        return

    newcomers = message.get("new_chat_members") or []
    if newcomers and policy.is_group:
        bridge._greet(chat_id, newcomers)
        return

    addressed = bridge._mentions_bot(message)
    if policy.is_group:
        bridge._roster.note(chat_id, user)
        log.debug(
            "group message chat=%s type=%s from=%s addressed=%s text=%r entities=%s",
            chat_id, chat_type, sender_id, addressed, text[:120], message.get("entities") or [],
        )
        if not (addressed or text.startswith("/")):
            return
        text = bridge._strip_mention(text)
        if not text and not has_attachment:
            log.debug("group message after stripping the mention is empty (chat=%s)", chat_id)
            return

    msg_id = message.get("message_id")
    if message.get("date") and time.time() - float(message["date"]) > STALE_AFTER and not text.startswith(("/stop", "/cancel")):
        bridge._stale_skipped.append(text or "(вложение)")
        return

    if is_media and not text and not has_attachment:
        if bridge.client:
            bridge.client.send_message(chat_id, "🎙 Голосовые, аудио и видео я пока не разбираю — напишите задачу текстом.")
        return

    text = REPLY_BUTTONS.get(text, text)
    if has_attachment:
        if policy.is_group and not policy.is_owner:
            if bridge.client:
                bridge.client.send_message(chat_id, "📎 Вложения в группе не принимаю. Пришлите файл в личку боту.")
            return
        text = bridge._ingest_attachments(message, text)
    if not text:
        return

    if text.startswith("/"):
        bridge._handle_command(chat_id, text, policy, message)
        return

    if policy.is_group:
        text = annotate(text, bridge._display_name(user), policy)
    elif bot.get_telegram_mode() == "shared":
        bot._console_print(f"\n[bold #58a6ff]📱 [Telegram]:[/bold #58a6ff] {text}")
    if bot.get_telegram_reactions() != "off":
        bridge._react(chat_id, msg_id, "👀")
    bridge._run_prompt_turn(chat_id, text, message_id=msg_id, allowed_tools=policy.allowed_tools)


def _handle_group_slash(bridge, chat_id: str | int, verb: str, arg: str, policy: ChatPolicy, message: Optional[Dict[str, Any]]) -> None:
    bot = _bot()
    if verb == "/help":
        bridge.client.send_message(chat_id, bridge._help_card(group=True))
    elif verb in ("/new", "/clear", "/reset"):
        bridge._reset_dialog(chat_id)
        bridge.client.send_message(chat_id, "🧹 <b>Контекст этой группы очищен.</b> Начата новая сессия.")
    elif verb == "/agent":
        if not policy.is_owner:
            bridge.client.send_message(chat_id, "⛔ Инструменты в группе переключает только владелец.")
            return
        enabled = not bot.get_telegram_group_agent(chat_id)
        bot.set_telegram_group_agent(chat_id, enabled)
        if enabled:
            bridge.client.send_message(
                chat_id,
                "⚙️ <b>Инструменты в этой группе: включены.</b>\n"
                "Подтверждения здесь запрещены: шаги, которые требуют согласия, будут отклонены. "
                "Полноценная работа с файлами — в личке с ботом.",
            )
        else:
            bridge.client.send_message(chat_id, "🔒 <b>Инструменты в этой группе: выключены.</b> Только разговор.")
    elif verb == "/model":
        if not policy.is_owner:
            bridge.client.send_message(chat_id, "⛔ Модель этого чата видит только владелец.")
            return
        bridge._send_model_private(chat_id)
    elif verb == "/score":
        bridge.client.send_message(chat_id, games_lib.score_text(bridge._games.scoreboard(chat_id)))
    elif verb == "/members":
        bridge._handle_members(chat_id)
    elif verb == "/whois":
        bridge._handle_whois(chat_id, message)
    elif verb == "/persona":
        bridge._handle_persona(chat_id, arg, policy)
    else:
        bridge.client.send_message(
            chat_id,
            "ℹ️ В группе доступны <code>/help</code>, <code>/reset</code>, <code>/score</code>, "
            "<code>/members</code>, <code>/whois</code>, <code>/persona</code>, "
            "<code>/agent</code> и <code>/model</code> видят только владельцы.\n"
            "Остальные команды — в личке с ботом.",
        )


def handle_command(
    bridge, chat_id: str | int, command_text: str, policy: Optional[ChatPolicy] = None, message: Optional[Dict[str, Any]] = None
) -> None:
    bot = _bot()
    if not bridge.client:
        return

    parts = command_text.strip().split(None, 1)
    verb = parts[0].lower().split("@", 1)[0]
    arg = parts[1].strip() if len(parts) > 1 else ""

    if policy is not None and policy.is_group:
        _handle_group_slash(bridge, chat_id, verb, arg, policy, message)
        return

    if verb == "/start":
        send_welcome(bridge.client, chat_id)
        text, kb = bridge._menu_card(chat_id)
        bridge.client.send_message(chat_id, text, reply_markup=kb, parse_mode="HTML")
        return
    if verb == "/menu":
        text, kb = bridge._menu_card(chat_id)
        bridge.client.send_message(chat_id, text, reply_markup=kb, parse_mode="HTML")
        return
    if verb == "/group":
        bridge._handle_group_command(chat_id, arg)
        return
    if verb == "/persona":
        bridge._handle_persona(chat_id, arg, policy)
        return
    if verb == "/score":
        bridge.client.send_message(chat_id, games_lib.score_text(bridge._games.scoreboard(chat_id)))
        return
    if verb == "/members":
        bridge._handle_members(chat_id)
        return
    if verb == "/whois":
        bridge._handle_whois(chat_id, message)
        return
    if verb == "/reactions":
        mode = arg.strip().lower()
        if mode in ("off", "none", "выкл", "on", "auto", "вкл"):
            bot.set_telegram_reactions(mode)
        current = bot.get_telegram_reactions()
        bridge.client.send_message(
            chat_id,
            f"💬 <b>Реакции: {'выключены' if current == 'off' else 'по решению модели'}</b>\n\n"
            + (
                "Бот не ставит реакции вообще."
                if current == "off"
                else "В группе бот сам решает, поставить ли реакцию на ваше сообщение, и может не ставить.\n"
                "В личке 👍/😢 остаются индикатором исхода хода."
            )
            + "\n\nНастройка: <code>/reactions off</code> · <code>/reactions auto</code>",
        )
        return
    if verb == "/help":
        bridge.client.send_message(chat_id, bridge._help_card())
        return
    if verb == "/mode":
        if arg.lower() in ("shared", "companion"):
            bot.set_telegram_mode("shared")
            bridge.client.send_message(
                chat_id,
                "🔗 <b>Режим переключен на: Компаньон (shared)</b>\n"
                "Сессия объединена с терминалом на ПК. Ваши сообщения и ответы будут отображаться в консоли, "
                "а подтверждения и завершение задач из терминала будут приходить на ваш телефон.",
            )
        elif arg.lower() in ("isolated", "standalone"):
            bot.set_telegram_mode("isolated")
            bridge.client.send_message(
                chat_id,
                "🔒 <b>Режим переключен на: Изолированный (isolated)</b>\n"
                "Бот работает в отдельной сессии и не выводит сообщения в терминал на ПК.",
            )
        else:
            curr = bot.get_telegram_mode()
            kb = {
                "inline_keyboard": [
                    [{"text": ("● " if curr == m else "○ ") + MODE_LABEL[m], "callback_data": f"ui:mode:{m}"}]
                    for m in ("shared", "isolated")
                ]
            }
            bridge.client.send_message(
                chat_id,
                f"ℹ️ <b>Текущий режим:</b> {esc(MODE_LABEL.get(curr, curr))} — {esc(MODE_DESC.get(curr, ''))}\n\n"
                "Выберите режим кнопкой или командой <code>/mode shared</code> / <code>/mode isolated</code>.",
                reply_markup=kb,
            )
        return
    if verb in ("/stop", "/cancel"):
        if bridge._stop_work(chat_id):
            for live in list(bridge._active_lives):
                live.request_stop_ui()
            bridge.client.send_message(chat_id, "⏹️ <b>Выполнение остановлено пользователем (Ctrl+C).</b>")
            if bot.get_telegram_mode() == "shared":
                bot._console_print("\n[bold yellow]⏹️ [Telegram]: Выполнение остановлено пользователем (Ctrl+C).[/bold yellow]")
        else:
            bridge.client.send_message(chat_id, "ℹ️ Сейчас нет активных задач для остановки.")
        return
    if verb in ("/clear", "/new", "/reset"):
        bridge._reset_dialog(chat_id)
        bridge.client.send_message(chat_id, "🧹 <b>Контекст диалога очищен.</b> Начата новая сессия.")
        return
    if verb == "/new_confirm":
        kb = {"inline_keyboard": [[{"text": "🆕 Да, начать заново", "callback_data": "ui:new:yes"}, {"text": "Отмена", "callback_data": "ui:menu"}]]}
        bridge.client.send_message(chat_id, "🆕 <b>Начать новый диалог?</b>\nКонтекст текущего будет сброшен.", reply_markup=kb)
        return
    if verb == "/queue":
        text, kb = bridge._queue_card(chat_id)
        bridge.client.send_message(chat_id, text, reply_markup=kb)
        return
    if verb == "/file":
        bridge._send_project_file(chat_id, arg)
        return
    if verb == "/vibe":
        if arg in ("on", "1", "true"):
            bridge.session.set_vibe(True)
            bridge.client.send_message(chat_id, "✨ <b>Vibe режим:</b> ВКЛЮЧЁН (безопасные действия одобряются автоматически)")
        elif arg in ("off", "0", "false"):
            bridge.session.set_vibe(False)
            bridge.client.send_message(chat_id, "🔒 <b>Vibe режим:</b> ВЫКЛЮЧЕН (подтверждение для всех действий)")
        elif arg:
            bridge.session.set_vibe(True)
            if bot.get_telegram_mode() == "shared":
                bot._console_print(f"\n[bold #58a6ff]📱 [Telegram /vibe]:[/bold #58a6ff] {arg}")
            bridge._run_prompt_turn(chat_id, arg)
        else:
            new_vibe = bridge.session.set_vibe(not getattr(bridge.session, "vibe", False))
            status = "ВКЛЮЧЁН (безопасные действия одобряются автоматически)" if new_vibe else "ВЫКЛЮЧЕН (подтверждение для всех действий)"
            bridge.client.send_message(chat_id, f"✨ <b>Vibe режим:</b> {status}")
        return
    if verb in ("/stats", "/status"):
        bridge.client.send_message(
            chat_id,
            bridge._status_card(chat_id),
            reply_markup={"inline_keyboard": [[{"text": "🔄 Обновить", "callback_data": "ui:status"}, {"text": "☰ Меню", "callback_data": "ui:menu"}]]},
        )
        return

    if bot.get_telegram_mode() == "shared":
        bot._console_print(f"\n[bold #58a6ff]📱 [Telegram]:[/bold #58a6ff] {command_text}")
    bridge._run_prompt_turn(chat_id, command_text)


def send_model_private(bridge, chat_id: str | int) -> None:
    bot = _bot()
    if not bridge.client:
        return
    from argent.config import get_current_model, get_provider, get_telegram_model

    try:
        agent = bridge.session_for(chat_id).agent
        current = str(getattr(agent, "model_name", "") or "") or get_current_model()
        provider = str(getattr(agent, "provider", "") or "") or get_provider()
    except Exception:
        current, provider = get_current_model(), get_provider()

    text = f"🧠 В этом чате отвечает <b>{esc(current)}</b> ({esc(provider)})" + (
        "\n<i>Это модель бота, заданная в /telegram model, — не модель терминала.</i>"
        if get_telegram_model()
        else "\n<i>У бота не задана своя модель — используется модель терминала.</i>"
    )
    owner = bot.get_telegram_chat_id()
    if owner and str(owner) != str(chat_id):
        if bridge.client.send_message(owner, text):
            bridge.client.send_message(chat_id, "🧠 Модель отправил вам в личку.")
            return
        bridge.client.send_message(chat_id, "🧠 Не смог написать вам в личку — начните диалог с ботом.")
        return
    bridge.client.send_message(chat_id, text)


def handle_members(bridge, chat_id: str | int) -> None:
    if not bridge.client:
        return
    total = None
    try:
        total = bridge.client.get_chat_member_count(chat_id)
    except Exception:
        total = None
    bridge.client.send_message(chat_id, members_lib.roster_text(bridge._roster.known(chat_id), total))


def handle_whois(bridge, chat_id: str | int, message: Optional[Dict[str, Any]] = None) -> None:
    if not bridge.client:
        return
    parent = (message or {}).get("reply_to_message") or {}
    user = parent.get("from") or (message or {}).get("from") or {}
    uid = user.get("id")
    member = bridge._roster.get(chat_id, uid) if uid is not None else None
    if member is None and uid is not None:
        member = bridge._roster.note(chat_id, user, count_message=False)
    bridge.client.send_message(chat_id, members_lib.member_text(member))


def handle_persona(bridge, chat_id: str | int, arg: str, policy: Optional[ChatPolicy] = None) -> None:
    bot = _bot()
    if not bridge.client:
        return
    group = bool(policy.is_group) if policy is not None else bridge._is_group_chat(chat_id)
    if group and not (policy is not None and policy.is_owner):
        bridge.client.send_message(chat_id, "⛔ Роль бота в группе меняет только владелец.")
        return
    if not group and bot.get_telegram_mode() == "shared":
        bridge.client.send_message(
            chat_id,
            "🎭 <b>Персона в личке — только в изолированном режиме.</b>\n"
            "В режиме «Компаньон» это тот же агент, что в терминале: роль изменила бы "
            "и его поведение на ПК. Переключитесь: <code>/mode isolated</code>",
        )
        return

    raw = (arg or "").strip()
    if raw.lower() in ("list", "список"):
        presets = "\n".join(f"• <code>{name}</code>" for name in persona_lib.names())
        bridge.client.send_message(
            chat_id,
            f"🎭 <b>Готовые роли</b>\n{presets}\n\nСвоя роль — просто текстом: <code>/persona будь как старый пират</code>",
        )
        return

    if not raw:
        current = bot.get_chat_persona(chat_id)
        presets = ", ".join(f"<code>{n}</code>" for n in persona_lib.names())
        if current:
            bridge.client.send_message(
                chat_id,
                f"🎭 <b>Роль этого чата</b>\n<i>{esc(one_line(current, 500))}</i>\n\n"
                f"Готовые: {presets}\nСменить: <code>/persona &lt;текст или роль&gt;</code> · "
                "Снять: <code>/persona off</code>",
            )
        else:
            bridge.client.send_message(
                chat_id,
                "🎭 <b>Роль не задана</b> — обычный Argent.\n\n"
                f"Готовые: {presets}\nЗадать: <code>/persona rude</code> или <code>/persona &lt;свой текст&gt;</code>",
            )
        return

    text = persona_lib.resolve(raw)
    bot.set_chat_persona(chat_id, text)
    if not text:
        bridge.client.send_message(chat_id, "🎭 Роль снята — обычный Argent.")
        return
    preset = (raw.lower() in persona_lib.PRESETS or raw.lower() in persona_lib.ALIASES) and " " not in raw
    bridge.client.send_message(
        chat_id,
        f"🎭 <b>Роль задана{'(пресет ' + raw.lower() + ')' if preset else ''}</b>\n"
        f"<i>{esc(one_line(text, 400))}</i>\n\nПрименится со следующего сообщения. Снять: <code>/persona off</code>",
    )


def greet(bridge, chat_id: str | int, newcomers: List[Dict[str, Any]]) -> None:
    if not bridge.client:
        return
    bot_id = (bridge._bot_info or {}).get("id")
    names: List[str] = []
    for user in newcomers:
        if bot_id is not None and user.get("id") == bot_id:
            continue
        bridge._roster.note(chat_id, user, count_message=False)
        names.append(bridge._display_name(user))
    if names:
        bridge.client.send_message(chat_id, f"👋 Добро пожаловать, {esc(', '.join(names[:5]))}!")


def handle_group_command(bridge, chat_id: str | int, arg: str) -> None:
    bot = _bot()
    if not bridge.client:
        return
    parts = arg.split()
    action = parts[0].lower() if parts else ""
    target = parts[1].strip() if len(parts) > 1 else ""

    if action in ("allow", "add") and target:
        bot.add_telegram_group(target)
        bridge.client.send_message(
            chat_id,
            f"✅ Группа <code>{esc(target)}</code> разрешена.\n\n"
            "Добавьте меня в эту группу и напишите через @имя. Отвечать буду только на упоминания, "
            "ответы на мои сообщения и команды — и только разговором, без инструментов.",
        )
        return
    if action in ("deny", "remove", "del") and target:
        bot.remove_telegram_group(target)
        bridge.client.send_message(chat_id, f"🔒 Группа <code>{esc(target)}</code> больше не разрешена.")
        return

    groups = bot.get_telegram_groups()
    if not groups:
        bridge.client.send_message(
            chat_id,
            "👥 <b>Группы</b>\n\nПока ни одной.\n\n"
            "1. Добавьте бота в группу — он один раз напишет её ID.\n"
            "2. Здесь: <code>/group allow &lt;id&gt;</code>",
        )
        return
    shown = "\n".join(
        f"• <code>{esc(g)}</code>" + ("  ⚙️ инструменты" if bot.get_telegram_group_agent(g) else "")
        for g in groups
    )
    bridge.client.send_message(
        chat_id,
        f"👥 <b>Разрешённые группы ({len(groups)})</b>\n\n{shown}\n\n"
        "<code>/group allow &lt;id&gt;</code> — добавить\n"
        "<code>/group deny &lt;id&gt;</code> — убрать",
    )


def safe_project_path(raw: str) -> Tuple[Optional[Path], str]:
    root = Path.cwd().resolve()
    try:
        target = (root / raw.strip().strip('"').strip("'")).resolve()
    except (OSError, ValueError):
        return None, "Некорректный путь."
    try:
        target.relative_to(root)
    except ValueError:
        return None, "Могу отдать только файлы из папки проекта."
    rel_parts = target.relative_to(root).parts
    if any(p in _SENSITIVE_DIRS for p in rel_parts) or _SENSITIVE_NAMES.search(target.name):
        return None, "Этот файл похож на секрет или служебные данные — не отдаю."
    return target, ""


def send_project_file(bridge, chat_id: str | int, raw: str) -> None:
    if not bridge.client:
        return
    if not raw:
        bridge.client.send_message(chat_id, "📎 <b>Получить файл из проекта</b>\nНапример: <code>/file README.md</code> или <code>/file src/app.py</code>")
        return
    target, why = bridge._safe_project_path(raw)
    if target is None:
        bridge.client.send_message(chat_id, f"⛔ {esc(why)}")
        return
    if target.is_dir():
        names = sorted(
            p.name + ("/" if p.is_dir() else "")
            for p in target.iterdir()
            if not _SENSITIVE_NAMES.search(p.name) and p.name not in _SENSITIVE_DIRS
        )
        shown = "\n".join(names[:40]) + (f"\n… и ещё {len(names) - 40}" if len(names) > 40 else "")
        bridge.client.send_message(chat_id, f"📂 <b>{esc(raw)}</b>\n<pre>{esc(shown or '(пусто)')}</pre>")
        return
    if not target.is_file():
        bridge.client.send_message(chat_id, f"❔ Не нашёл <code>{esc(raw)}</code>.")
        return
    caption = f"📎 <code>{esc(one_line(raw, 80))}</code>"
    if target.suffix.lower() in _IMAGE_SUFFIXES:
        res = bridge.client.send_photo(chat_id, str(target), caption=caption)
    else:
        res = bridge.client.send_document(chat_id, str(target), caption=caption)
    if res is None:
        bridge.client.send_message(
            chat_id, f"⚠️ Не удалось отправить файл: {esc(getattr(bridge.client, 'last_error', '') or 'ошибка Telegram')}"
        )
