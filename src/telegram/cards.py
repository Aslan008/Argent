"""Telegram bot cards, keyboards, menus, and static message templates."""

import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from argent.logger import get_logger
from src.telegram.render import bar, esc, fmt_duration, one_line

log = get_logger("telegram_bot")

GROUP_TYPES = ("group", "supergroup")

MODE_LABEL = {"shared": "🔗 Компаньон", "isolated": "🔒 Изолированный"}
MODE_DESC = {
    "shared": "единая сессия с ПК: сообщения видны в терминале, подтверждения приходят на оба устройства",
    "isolated": "отдельная тихая сессия, терминал не затрагивается",
}
DECISION_LABELS = {
    "once": "✅ Разрешено (однократно)",
    "always": "🔒 Разрешено (всегда в этой сессии)",
    "deny": "❌ Отклонено",
}

BOT_COMMANDS: List[Tuple[str, str]] = [
    ("menu", "Панель управления"),
    ("status", "Состояние: модель, контекст, режим"),
    ("stop", "Прервать текущую задачу"),
    ("new", "Начать новый диалог"),
    ("vibe", "Автоодобрение безопасных действий"),
    ("mode", "Режим: компаньон или изолированный"),
    ("queue", "Очередь сообщений"),
    ("file", "Получить файл из проекта"),
    ("group", "Группы, где мне можно отвечать"),
    ("persona", "Роль бота в этом чате"),
    ("reactions", "Ставить ли реакции на сообщения"),
    ("score", "Счёт игры в этом чате"),
    ("members", "Кого я знаю в этом чате"),
    ("whois", "Карточка участника (ответом)"),
    ("help", "Справка"),
]

REPLY_BUTTONS = {
    "📊 Статус": "/status",
    "⏹ Стоп": "/stop",
    "🆕 Новый диалог": "/new_confirm",
    "☰ Меню": "/menu",
}


def _bot():
    return sys.modules["src.telegram.bot"]


def reply_keyboard() -> Dict[str, Any]:
    return {
        "keyboard": [[{"text": "📊 Статус"}, {"text": "⏹ Стоп"}], [{"text": "🆕 Новый диалог"}, {"text": "☰ Меню"}]],
        "resize_keyboard": True,
        "is_persistent": True,
        "input_field_placeholder": "Задача для Argent…",
    }


def publish_commands(client: Any) -> bool:
    """Put the command list into Telegram's '/' menu."""
    try:
        return bool(client.set_my_commands([{"command": c, "description": d} for c, d in BOT_COMMANDS]))
    except Exception as e:
        log.debug("could not publish bot commands: %s", e)
        return False


def welcome_html(mode: Optional[str] = None) -> str:
    mode = mode or _bot().get_telegram_mode()
    return (
        "🤖 <b>Argent на связи</b>\n\n"
        "Напишите задачу обычным сообщением — я выполню её на вашем компьютере и буду показывать ход работы. "
        "Можно прислать скриншот или файл: он попадёт в контекст.\n\n"
        f"<b>Режим:</b> {MODE_LABEL.get(mode, mode)} — {esc(MODE_DESC.get(mode, ''))}\n\n"
        "Кнопки под полем ввода — для частых действий, а ☰ Меню открывает полную панель."
    )


def send_welcome(client: Any, chat_id: str | int) -> None:
    """First message after pairing: description, command menu, quick keyboard."""
    publish_commands(client)
    client.send_message(chat_id, welcome_html(), reply_markup=reply_keyboard(), parse_mode="HTML")


def approval_card(action: str, destructive: bool, source: str = "") -> str:
    head = "🚨 <b>Деструктивное действие</b>" if destructive else "🔐 <b>Нужно подтверждение</b>"
    if source:
        head += f" · {esc(source)}"
    shown = action if len(action) <= 1200 else action[:1200] + "…"
    return f"{head}\n<pre>{esc(shown)}</pre>"


def approval_keyboard(prefix: str, aid: Any, grant_key: Optional[str], destructive: bool) -> Dict[str, Any]:
    row = [{"text": "✅ Разрешить", "callback_data": f"{prefix}:{aid}:once"}]
    if grant_key and not destructive:
        row.append({"text": f"🔒 Всегда «{one_line(grant_key, 22)}»", "callback_data": f"{prefix}:{aid}:always"})
    return {"inline_keyboard": [row, [{"text": "❌ Отклонить", "callback_data": f"{prefix}:{aid}:deny"}]]}


def cut_markdown(text: str, limit: int) -> str:
    """Cut Markdown at a paragraph boundary with any open code fence closed."""
    if len(text) <= limit:
        return text
    cut = text.rfind("\n\n", limit // 3, limit)
    if cut == -1:
        cut = text.rfind("\n", limit // 3, limit)
    head = text[: cut if cut != -1 else limit].rstrip()
    if head.count("```") % 2:
        head += "\n```"
    return head


def select_keyboard(sid: str, info: Dict[str, Any]) -> Dict[str, Any]:
    rows = []
    for i, opt in enumerate(info["options"]):
        if info["multi"]:
            rows.append(
                [{"text": f"{'☑' if info['checked'][i] else '☐'} {one_line(opt, 40)}", "callback_data": f"tui:mt:{sid}:{i}"}]
            )
        else:
            rows.append([{"text": one_line(opt, 44), "callback_data": f"tui:sel:{sid}:{i}"}])
    if info["multi"]:
        rows.append(
            [{"text": "✅ Готово", "callback_data": f"tui:md:{sid}"}, {"text": "✖ Отмена", "callback_data": f"tui:sc:{sid}"}]
        )
    return {"inline_keyboard": rows}


def build_menu_card(bridge, chat_id: str | int | None = None) -> Tuple[str, Dict[str, Any]]:
    bot = _bot()
    st = bridge._state(chat_id)
    ctx = st.get("context") or {}
    mode = bot.get_telegram_mode()
    sess = bridge.session_for(chat_id) if chat_id is not None else bridge.session
    vibe = bool(st.get("vibe", getattr(sess, "vibe", False)))
    busy = bridge._busy(chat_id) if chat_id is not None else bridge._busy()
    model, provider = st.get("model", "?"), str(st.get("provider", "?")).upper()
    pct = ctx.get("percent", 0)
    queued = len(bridge._queue_of(chat_id)) if chat_id is not None else bridge._queue_len()

    if chat_id is not None and bridge._is_group_chat(chat_id):
        tools = bot.get_telegram_group_agent(chat_id)
        lines = [
            "🤖 <b>Argent</b> · групповой чат",
            f"<i>{esc(model)} · {esc(provider)}</i>",
            "",
            "⚙️ Инструменты: "
            + ("включены владельцем (подтверждения запрещены)" if tools else "выключены — только разговор"),
            "Упомяните меня через @ или ответьте на моё сообщение.",
        ]
        return "\n".join(lines), {"inline_keyboard": [[{"text": "📖 Справка", "callback_data": "ui:help"}]]}

    lines = [
        "🤖 <b>Argent</b> · на связи",
        f"<i>{esc(model)} · {esc(provider)}</i>",
        "",
        f"{bar(pct)} контекст {pct:.0f}%" if isinstance(pct, (int, float)) else "",
        f"{MODE_LABEL.get(mode, mode)}  ·  ✨ Vibe: {'вкл' if vibe else 'выкл'}",
        (
            "⏳ Работаю над задачей"
            + (f" · {fmt_duration(time.monotonic() - bridge._turn_started_at)}" if bridge._turn_started_at else "")
        )
        if busy
        else "🟢 Свободен",
    ]
    if queued:
        lines.append(f"🕓 В очереди: {queued}")
    keyboard = {
        "inline_keyboard": [
            [{"text": "📊 Статус", "callback_data": "ui:status"}, {"text": "⏹ Прервать", "callback_data": "ui:stop"}],
            [
                {"text": f"✨ Vibe: {'вкл' if vibe else 'выкл'}", "callback_data": "ui:vibe"},
                {"text": MODE_LABEL.get(mode, mode), "callback_data": "ui:mode"},
            ],
            [
                {"text": "🆕 Новый диалог", "callback_data": "ui:new"},
                {"text": f"🕓 Очередь ({queued})", "callback_data": "ui:queue"},
            ],
            [{"text": "📖 Справка", "callback_data": "ui:help"}],
        ]
    }
    return "\n".join(ln for ln in lines if ln is not None).replace("\n\n\n", "\n\n"), keyboard


def build_status_card(bridge, chat_id: str | int | None = None) -> str:
    import os

    bot = _bot()
    st = bridge._state(chat_id)
    ctx = st.get("context") or {}
    tokens, max_tokens, pct = ctx.get("tokens", 0), ctx.get("max", 0), ctx.get("percent", 0)
    mode = bot.get_telegram_mode()
    vibe = "вкл" if st.get("vibe") else "выкл"
    busy = bridge._busy(chat_id) if chat_id is not None else bridge._busy()
    work = (
        "⏳ Работает"
        + (f" · {fmt_duration(time.monotonic() - bridge._turn_started_at)}" if bridge._turn_started_at else "")
        if busy
        else "🟢 Свободен"
    )
    queued = len(bridge._queue_of(chat_id)) if chat_id is not None else bridge._queue_len()
    lines = [
        "📊 <b>Состояние Argent</b>",
        "",
        f"<b>Модель</b>  <code>{esc(st.get('model', '?'))}</code>",
        f"<b>Провайдер</b>  <code>{esc(str(st.get('provider', '?')).upper())}</code>",
        f"<b>Категория</b>  <code>{esc(st.get('tier', '?'))}</code>",
        (
            f"<b>Контекст</b>  {bar(pct)} {pct:.0f}%  <i>({tokens} / {max_tokens})</i>"
            if isinstance(pct, (int, float))
            else f"<b>Контекст</b>  {tokens} / {max_tokens}"
        ),
        f"<b>Vibe</b>  {vibe}   <b>Режим</b>  {esc(MODE_LABEL.get(mode, mode))}",
        f"<b>Статус</b>  {work}",
        f"<b>Очередь</b>  {queued}",
        f"<b>Папка</b>  <code>{esc(one_line(os.getcwd(), 60))}</code>",
    ]
    if chat_id is not None and bridge._is_group_chat(chat_id):
        lines.insert(
            6,
            "<b>Чат</b>  группа · инструменты " + ("вкл" if bot.get_telegram_group_agent(chat_id) else "выкл"),
        )
    persona = bot.get_chat_persona(chat_id) if chat_id is not None else ""
    if persona:
        lines.append(f"<b>Роль</b>  <i>{esc(one_line(persona, 80))}</i>")
    return "\n".join(lines)


def build_help_card(group: bool = False) -> str:
    if group:
        return (
            "🤖 <b>Argent в групповом чате</b>\n\n"
            "Обращайтесь ко мне через @имя или ответом на моё сообщение — без этого я молчу.\n"
            "В группе я только разговариваю: файлы, команды и правки — в личке с ботом.\n\n"
            "<b>Команды</b>\n"
            "/reset — забыть историю этой группы\n"
            "/score — счёт игры\n"
            "/members — кого я здесь знаю\n"
            "/whois — карточка участника (ответом на сообщение)\n"
            "/persona — роль бота в этой группе (только владелец)\n"
            "/agent — инструменты вкл/выкл (только владелец; подтверждения всё равно запрещены)\n"
            "/help — эта справка"
        )
    mode = _bot().get_telegram_mode()
    return (
        "🤖 <b>Argent — справка</b>\n\n"
        "Напишите задачу обычным сообщением. Пока она выполняется, я показываю ход работы одним обновляемым "
        "сообщением; ответ приходит отдельно. Если Argent занят, ваше сообщение встанет в очередь.\n"
        "Можно прислать скриншот или файл — он попадёт в контекст.\n\n"
        "<b>Команды</b>\n"
        "/menu — панель управления\n"
        "/status — модель, контекст, режим\n"
        "/stop — прервать задачу\n"
        "/new — новый диалог (контекст сбрасывается)\n"
        "/vibe [on|off|&lt;задача&gt;] — автоодобрение безопасных действий\n"
        "/mode [shared|isolated] — компаньон или изолированный\n"
        "/queue — очередь сообщений\n"
        "/file &lt;путь&gt; — получить файл из проекта\n"
        "/group allow|deny &lt;id&gt; · list — группы, где мне можно отвечать\n"
        "/persona [роль|off|list] — характер бота в этом чате\n"
        "/reactions [auto|off] — ставить ли реакции на сообщения\n"
        "/members — кого я знаю в этом чате\n"
        "/whois — карточка участника (ответом)\n"
        "/score — счёт игры\n\n"
        f"<b>Режим сейчас:</b> {MODE_LABEL.get(mode, mode)} — {esc(MODE_DESC.get(mode, ''))}"
    )


def build_queue_card(bridge, chat_id: str | int | None = None) -> Tuple[str, Dict[str, Any]]:
    queue = bridge._queue_of(chat_id) if chat_id is not None else [i for q in bridge._queues.values() for i in q]
    if not queue:
        return (
            "🕓 <b>Очередь пуста.</b>\nСообщение, отправленное во время работы, встанет сюда.",
            {"inline_keyboard": [[{"text": "☰ Меню", "callback_data": "ui:menu"}]]},
        )
    lines = ["🕓 <b>Очередь</b>", ""]
    rows = []
    for i, item in enumerate(queue, 1):
        lines.append(f"{i}. <i>{esc(one_line(item['text'], 70))}</i>")
        rows.append([{"text": f"🗑 Убрать №{i}", "callback_data": f"q:del:{i - 1}"}])
    rows.append([{"text": "🧹 Очистить всё", "callback_data": "q:clear"}, {"text": "☰ Меню", "callback_data": "ui:menu"}])
    return "\n".join(lines), {"inline_keyboard": rows}


def show_card(bridge, chat_id: Any, msg_id: Any, text: str, keyboard: Optional[Dict[str, Any]]) -> None:
    """Replace the panel message in place (or send fresh if it cannot be edited)."""
    if not bridge.client:
        return
    if msg_id is not None:
        if bridge.client.edit_message_text(chat_id=chat_id, message_id=msg_id, text=text, reply_markup=keyboard):
            return
    bridge.client.send_message(chat_id, text, reply_markup=keyboard, parse_mode="HTML")
