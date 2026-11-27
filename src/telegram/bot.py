"""Telegram bridge facade coordinating src.telegram.{cards,commands,mirror,runner}."""

import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from argent.config import (  # noqa: F401
    add_telegram_group,
    get_chat_persona,
    get_telegram_chat_id,
    get_telegram_enabled,
    get_telegram_game_time,
    get_telegram_games,
    get_telegram_group_agent,
    get_telegram_groups,
    get_telegram_mode,
    get_telegram_reactions,
    get_telegram_token,
    is_telegram_group_allowed,
    remove_telegram_group,
    set_chat_persona,
    set_telegram_chat_id,
    set_telegram_enabled,
    set_telegram_group_agent,
    set_telegram_mode,
    set_telegram_reactions,
    set_telegram_token,
)
from argent.logger import get_logger
from src.bridge.policy import ChatPolicy, dm_policy, group_policy
from src.bridge.session import AgentSession
from src.telegram import cards as _cards
from src.telegram import commands as _commands
from src.telegram import games as games_lib
from src.telegram import members as members_lib
from src.telegram import mirror as _mirror
from src.telegram import runner as _runner
from src.telegram.cards import (  # noqa: F401
    BOT_COMMANDS,
    DECISION_LABELS,
    GROUP_TYPES,
    MODE_DESC,
    MODE_LABEL,
    REPLY_BUTTONS,
    approval_card,
    approval_keyboard,
    publish_commands,
    reply_keyboard,
    send_welcome,
    welcome_html,
)
from src.telegram.client import MAX_MSG_LEN, TELEGRAM_API_BASE, TelegramClient  # noqa: F401
from src.telegram.live import STOP_CALLBACK, LiveStatus, stop_keyboard  # noqa: F401
from src.telegram.mirror import TerminalTurn as _TerminalTurn  # noqa: F401
from src.telegram.render import (  # noqa: F401
    MAX_HTML,
    bar,
    esc,
    fmt_duration,
    format_html,
    format_markdown_for_telegram,
    one_line,
    split_html,
    turn_footer,
)

log = get_logger("telegram_bot")

TYPING_INTERVAL = 4.0
MAX_QUEUE = _runner.MAX_QUEUE
STALE_AFTER = _commands.STALE_AFTER
LONG_ANSWER = _runner.LONG_ANSWER
MAX_ATTACH = _commands.MAX_ATTACH

_SENSITIVE_NAMES = _commands._SENSITIVE_NAMES
_SENSITIVE_DIRS = _commands._SENSITIVE_DIRS
_IMAGE_SUFFIXES = _commands._IMAGE_SUFFIXES
_CAPTURE_TOOLS = _runner._CAPTURE_TOOLS


def _console_print(markup: str) -> None:
    """Echo to the PC terminal when the bridge runs beside it; never an error."""
    try:
        from argent.ui import console

        console.print(markup)
    except Exception:
        pass


class TelegramBridge:
    """Bridge coordinating Telegram polling, authorization, approvals, and Argent sessions."""

    def __init__(self, session: Optional[AgentSession] = None):
        self._isolated_session = session or AgentSession()
        self._terminal_agent = None
        self._terminal_session: Optional[AgentSession] = None
        self._terminal_frontend: Any = None

        self._pending_terminal_approvals: Dict[int, Dict[str, Any]] = {}
        self._approval_counter = 1000
        self._cards: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._card_html: Dict[Tuple[str, int], str] = {}
        self._queues: Dict[str, List[Dict[str, Any]]] = {}
        self._group_sessions: Dict[str, AgentSession] = {}
        self._unbound_told: set = set()
        self._games = games_lib.Games()
        self._roster = members_lib.Roster()
        self._term: Optional[_TerminalTurn] = None
        self._active_lives: List[LiveStatus] = []
        self._stale_skipped: List[str] = []
        self._turn_started_at: Optional[float] = None
        self._pump_q: "queue.Queue[Tuple[Callable[..., Any], tuple]]" = queue.Queue()
        self._pump_thread: Optional[threading.Thread] = None
        self._pump_lock = threading.Lock()

        self.client: Optional[TelegramClient] = None
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._typing_stop_event = threading.Event()
        self._typing_thread: Optional[threading.Thread] = None
        self._typing_chats: set = set()
        self._typing_lock = threading.Lock()
        self._lock = threading.Lock()
        self._bot_info: Optional[Dict[str, Any]] = None
        self._active_terminal_msg_id: Optional[int] = None

    def attach_terminal_agent(self, agent: Any) -> None:
        self._terminal_agent = agent
        self._terminal_session = AgentSession(agent=agent)

    def attach_terminal_frontend(self, frontend: Any) -> None:
        self._terminal_frontend = frontend

    @property
    def session(self) -> AgentSession:
        if get_telegram_mode() == "shared" and self._terminal_session is not None:
            return self._terminal_session
        return self._isolated_session

    @session.setter
    def session(self, new_session: AgentSession) -> None:
        if get_telegram_mode() == "shared" and self._terminal_session is not None:
            self._terminal_session = new_session
        else:
            self._isolated_session = new_session

    @property
    def is_running(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    @property
    def mirrors_terminal(self) -> bool:
        return self.is_running and get_telegram_mode() == "shared"

    def start(self, token: Optional[str] = None, chat_id: Optional[str] = None) -> tuple[bool, str]:
        with self._lock:
            if self.is_running:
                return True, "Telegram bridge already running."
            tok = token or get_telegram_token()
            if not tok:
                return False, "Telegram token is not configured. Run /telegram setup first."
            self.client = TelegramClient(tok)
            me = self.client.get_me()
            if not me:
                return False, "Failed to authenticate with Telegram API. Please check your bot token."
            self._bot_info = me
            self._stop_event.clear()
            self._worker_thread = threading.Thread(target=self._polling_loop, daemon=True, name="ArgentTelegramBridge")
            self._worker_thread.start()
            bot_username = me.get("username", "bot")
            log.info("Telegram bridge started for @%s (mode: %s)", bot_username, get_telegram_mode())
            return True, f"Telegram bridge started successfully (@{bot_username})."

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            self._stop_typing()
            if self.session and self.session.busy:
                self.session.cancel()
            for sess in list(self._group_sessions.values()):
                try:
                    if sess.busy:
                        sess.cancel()
                except Exception:
                    pass
            for entry in list(self._pending_terminal_approvals.values()):
                if not entry.get("resolved"):
                    entry["decision"] = "deny"
                    entry["resolved"] = True
                    entry["event"].set()
            self._queues.clear()
            for live in list(self._active_lives):
                try:
                    live.finish("stopped")
                except Exception:
                    pass
            self._active_lives.clear()
            self._term = None
            if self.client and hasattr(self.client, "session"):
                try:
                    self.client.session.close()
                except Exception:
                    pass

        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        self._worker_thread = None
        log.info("Telegram bridge stopped.")

    # ─── typing indicator & policy helpers ────────────────────────────────────

    def _start_typing(self, chat_id: str | int) -> None:
        with self._typing_lock:
            self._typing_chats.add(str(chat_id))
            if self._typing_thread is None or not self._typing_thread.is_alive():
                self._typing_stop_event.clear()
                self._typing_thread = threading.Thread(
                    target=self._typing_worker, daemon=True, name="ArgentTelegramTyping"
                )
                self._typing_thread.start()

    def _typing_worker(self) -> None:
        while not self._typing_stop_event.is_set():
            with self._typing_lock:
                chats = list(self._typing_chats)
            for chat in chats:
                if self.client:
                    self.client.send_chat_action(chat, "typing")
            if self._typing_stop_event.wait(TYPING_INTERVAL):
                break

    def _stop_typing(self, chat_id: str | int | None = None) -> None:
        with self._typing_lock:
            if chat_id is None:
                self._typing_chats.clear()
            else:
                self._typing_chats.discard(str(chat_id))
            quiet = not self._typing_chats
        if not quiet:
            return
        self._typing_stop_event.set()
        thread = self._typing_thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        with self._typing_lock:
            if not self._typing_chats:
                self._typing_thread = None

    def _is_authorized(self, chat_id: str | int) -> bool:
        configured = get_telegram_chat_id()
        return bool(configured) and str(chat_id).strip() == str(configured).strip()

    def _is_owner(self, sender_id: str | int | None) -> bool:
        configured = get_telegram_chat_id()
        return bool(configured) and sender_id is not None and str(sender_id).strip() == str(configured).strip()

    @staticmethod
    def _is_group_chat(chat_id: str | int, chat_type: str = "") -> bool:
        return chat_type in GROUP_TYPES if chat_type else str(chat_id).strip().startswith("-")

    def _policy_for(self, chat_id: str | int, chat_type: str = "", sender_id: str | int = "") -> Optional[ChatPolicy]:
        if not self._is_group_chat(chat_id, chat_type):
            return dm_policy() if (self._is_authorized(chat_id) or self._is_authorized(sender_id)) else None
        if not is_telegram_group_allowed(chat_id):
            return None
        return group_policy(is_owner=self._is_owner(sender_id), agent_mode=get_telegram_group_agent(chat_id))

    def _persona_for(self, chat_id: str | int) -> str:
        if not self._is_group_chat(chat_id) and get_telegram_mode() == "shared":
            return ""
        return get_chat_persona(chat_id) or ""

    def _apply_bot_model(self, chat_id: str | int, sess: AgentSession) -> None:
        if not self._is_group_chat(chat_id) and get_telegram_mode() == "shared":
            return
        from argent.config import get_telegram_model, get_telegram_provider

        model, provider = get_telegram_model(), get_telegram_provider()
        if not model and not provider:
            return
        try:
            agent = sess.agent
            agent.preferred_model = model or ""
            agent.preferred_provider = provider or ""
            if provider and getattr(agent, "provider", "") != provider:
                agent.set_provider(provider)
            from argent import model_chain

            model_chain.restore(agent)
        except Exception as e:
            log.debug("could not apply the bot model: %s", e)

    def _prepare_session(self, chat_id: str | int, sess: AgentSession, allowed_tools=None) -> None:
        sess.persona = self._persona_for(chat_id)
        self._apply_bot_model(chat_id, sess)
        sess.prompt_mode = "chat" if allowed_tools == [] else "agent"

    def session_for(self, chat_id: str | int) -> AgentSession:
        if not self._is_group_chat(chat_id):
            return self.session
        key = str(chat_id)
        sess = self._group_sessions.get(key)
        if sess is None:
            sess = AgentSession()
            sess.approvals_allowed = False
            self._group_sessions[key] = sess
        return sess

    def _queue_of(self, chat_id: str | int) -> List[Dict[str, Any]]:
        return self._queues.setdefault(str(chat_id), [])

    def _queue_len(self) -> int:
        return sum(len(q) for q in self._queues.values())

    def _bot_username(self) -> str:
        return str((self._bot_info or {}).get("username") or "")

    def _mention_pattern(self) -> str:
        name = self._bot_username()
        return rf"@{re.escape(name)}(?![A-Za-z0-9_])" if name else ""

    def _mentions_bot(self, message: Dict[str, Any]) -> bool:
        text = message.get("text") or message.get("caption") or ""
        entities = message.get("entities") or message.get("caption_entities") or []
        bot_id = (self._bot_info or {}).get("id")
        wanted = f"@{self._bot_username()}".lower()

        for entity in entities:
            if not isinstance(entity, dict):
                continue
            kind = entity.get("type")
            if kind == "text_mention" and bot_id is not None and (entity.get("user") or {}).get("id") == bot_id:
                return True
            if kind == "mention":
                start, length = entity.get("offset"), entity.get("length")
                if isinstance(start, int) and isinstance(length, int):
                    if text[start:start + length].strip().rstrip("\u2060").lower() == wanted:
                        return True

        pattern = self._mention_pattern()
        if pattern and re.search(pattern, text, re.IGNORECASE):
            return True
        parent = message.get("reply_to_message") or {}
        return bot_id is not None and (parent.get("from") or {}).get("id") == bot_id

    def _strip_mention(self, text: str) -> str:
        pattern = self._mention_pattern()
        return re.sub(pattern, "", text, flags=re.IGNORECASE).replace("\u2060", "").strip() if pattern else text.strip()

    @staticmethod
    def _display_name(user: Dict[str, Any]) -> str:
        name = " ".join(p for p in (user.get("first_name"), user.get("last_name")) if p).strip()
        if name:
            return name
        username = str(user.get("username") or "").strip()
        return f"@{username}" if username else "Участник"

    def _announce_group_unbound(self, chat_id: str | int) -> None:
        key = str(chat_id)
        if key in self._unbound_told or not self.client:
            return
        self._unbound_told.add(key)
        self.client.send_message(
            chat_id,
            "🔐 <b>Argent</b>\n\nЭтот групповой чат ещё не привязан — я в нём ничего не выполняю.\n"
            f"ID чата: <code>{esc(key)}</code>\nВладельцу: в личке с ботом — <code>/group allow {esc(key)}</code>",
        )

    def _bg(self, fn: Callable[..., Any], *args: Any) -> None:
        threading.Thread(target=lambda: self._quiet(fn, *args), daemon=True, name="ArgentTelegramBg").start()

    @staticmethod
    def _quiet(fn: Callable[..., Any], *args: Any) -> Any:
        try:
            return fn(*args)
        except Exception as e:
            log.debug("telegram side call failed: %s", e)
            return None

    def _react(self, chat_id: str | int, message_id: Optional[int], emoji: Optional[str]) -> None:
        fn = getattr(self.client, "set_reaction", None)
        if message_id and callable(fn):
            self._bg(fn, chat_id, message_id, emoji)

    @staticmethod
    def _message_id(res: Any) -> Optional[int]:
        return res.get("message_id") if isinstance(res, dict) else None

    def _remember_card(self, chat_id: Any, res: Any, card_html: str) -> Optional[int]:
        mid = self._message_id(res)
        if mid is not None:
            if len(self._card_html) > 60:
                self._card_html.pop(next(iter(self._card_html)))
            self._card_html[(str(chat_id), mid)] = card_html
        return mid

    def _state(self, chat_id: str | int | None = None) -> Dict[str, Any]:
        try:
            source = self.session_for(chat_id) if chat_id is not None else self.session
            st = source.state()
            return st if isinstance(st, dict) else {}
        except Exception:
            return {}

    def _terminal_busy(self) -> bool:
        return self._term is not None and (self._turn_started_at is None or time.monotonic() - self._turn_started_at < 7200)

    def _busy(self, chat_id: str | int | None = None) -> bool:
        if chat_id is not None:
            try:
                busy = bool(self.session_for(chat_id).busy)
            except Exception:
                busy = False
            if not self._is_group_chat(chat_id):
                busy = busy or self._terminal_busy()
            return busy
        try:
            if self.session.busy:
                return True
        except Exception:
            pass
        return self._terminal_busy() or any(s.busy for s in self._group_sessions.values())

    def _stop_work(self, chat_id: str | int | None = None) -> bool:
        stopped = False
        if chat_id is not None and self._is_group_chat(chat_id):
            sess = self._group_sessions.get(str(chat_id))
            if sess is not None and sess.busy:
                sess.cancel()
                stopped = True
            self._stop_typing(chat_id)
            return stopped
        if self._terminal_agent is not None:
            self._terminal_agent.request_stop()
            stopped = True
        if self.session and self.session.busy:
            self.session.cancel()
            stopped = True
        self._stop_typing(chat_id)
        return stopped

    def _reset_dialog(self, chat_id: str | int | None = None) -> None:
        if chat_id is not None and self._is_group_chat(chat_id):
            key = str(chat_id)
            sess = self._group_sessions.get(key)
            if sess is not None:
                if sess.busy:
                    sess.cancel()
                self._group_sessions.pop(key, None)
            self._queues.pop(key, None)
            self._unbound_told.discard(key)
            self._games.cancel(key)
            self._stop_typing(chat_id)
            return
        if self.session.busy:
            self.session.cancel()
            self._stop_typing()
        if get_telegram_mode() == "shared" and self._terminal_agent is not None:
            if hasattr(self._terminal_agent, "clear_history"):
                self._terminal_agent.clear_history()
            self._terminal_session = AgentSession(agent=self._terminal_agent)
        else:
            self._isolated_session = AgentSession()
        self._queues.pop(str(chat_id) if chat_id is not None else (get_telegram_chat_id() or ""), None)

    # ─── Delegated methods ────────────────────────────────────────────────────

    def _pump(self, fn: Callable[..., Any], *args: Any) -> None:
        _mirror.pump(self, fn, *args)

    def _pump_loop(self) -> None:
        _mirror.pump_loop(self)

    def notify_terminal_turn_started(self, user_input: str, source: str = "repl", wait: bool = True) -> None:
        _mirror.notify_terminal_turn_started(self, user_input, source=source, wait=wait)

    def notify_terminal_turn_completed(
        self, user_input: str, response_text: str, state: Optional[str] = None, wait: bool = True
    ) -> None:
        _mirror.notify_terminal_turn_completed(self, user_input, response_text, state=state, wait=wait)

    def _finish_terminal_turn(
        self, term: Optional[_TerminalTurn], user_input: str, response_text: str, state: Optional[str]
    ) -> None:
        _mirror.finish_terminal_turn(self, term, user_input, response_text, state)

    def mirror_event(self, event: Dict[str, Any]) -> None:
        _mirror.mirror_event(self, event)

    def _mirror_event_now(self, event: Dict[str, Any]) -> None:
        _mirror.mirror_event_now(self, event)

    def tee_chunks(self, chunks: Any) -> Any:
        return _mirror.tee_chunks(self, chunks)

    def relay_terminal_approval(
        self, action: str, destructive: bool, grant_key: Optional[str],
        terminal_fn: Callable[[str, bool, Optional[str]], str],
    ) -> str:
        return _mirror.relay_terminal_approval(self, action, destructive, grant_key, terminal_fn)

    def _resolve_terminal_approval(self, aid: int, decision: str, source: str = "telegram") -> None:
        _mirror.resolve_terminal_approval(self, aid, decision, source=source)

    def _mirror_tui_approval(self, event: Dict[str, Any]) -> None:
        _mirror.mirror_tui_approval(self, event)

    def _mirror_tui_select(self, event: Dict[str, Any]) -> None:
        _mirror.mirror_tui_select(self, event)

    @staticmethod
    def _select_keyboard(sid: str, info: Dict[str, Any]) -> Dict[str, Any]:
        return _cards.select_keyboard(sid, info)

    def mirror_resolved(self, kind: str, ident: Any, outcome: str = "") -> None:
        _mirror.mirror_resolved(self, kind, ident, outcome=outcome)

    def _handle_tui_callback(self, query_id: Optional[str], data: str) -> None:
        _mirror.handle_tui_callback(self, query_id, data)

    def _polling_loop(self) -> None:
        _runner.polling_loop(self)

    def _report_stale(self) -> None:
        _runner.report_stale(self)

    def _handle_update(self, update: Dict[str, Any]) -> None:
        _commands.handle_update(self, update)

    def _handle_callback_query(self, query: Dict[str, Any]) -> None:
        _commands.handle_callback_query(self, query)

    def _menu_card(self, chat_id: str | int | None = None) -> Tuple[str, Dict[str, Any]]:
        return _cards.build_menu_card(self, chat_id)

    def _status_card(self, chat_id: str | int | None = None) -> str:
        return _cards.build_status_card(self, chat_id)

    def _help_card(self, group: bool = False) -> str:
        return _cards.build_help_card(group=group)

    def _queue_card(self, chat_id: str | int | None = None) -> Tuple[str, Dict[str, Any]]:
        return _cards.build_queue_card(self, chat_id)

    def _show(self, chat_id: Any, msg_id: Any, text: str, keyboard: Optional[Dict[str, Any]]) -> None:
        _cards.show_card(self, chat_id, msg_id, text, keyboard)

    def _handle_panel_callback(self, query_id: Optional[str], chat_id: str, msg_id: Any, data: str) -> None:
        _commands.handle_panel_callback(self, query_id, chat_id, msg_id, data)

    def _save_upload(self, file_id: str, name_hint: str, suffix_default: str = "") -> Optional[Tuple[str, str]]:
        return _commands.save_upload(self, file_id, name_hint, suffix_default=suffix_default)

    def _ingest_attachments(self, message: Dict[str, Any], text: str) -> str:
        return _commands.ingest_attachments(self, message, text)

    @staticmethod
    def _queue_image(local_file: str, label: str) -> None:
        from argent.vision import encode_image, queue_image

        payload, media_type, _ = encode_image(local_file)
        if payload and media_type:
            queue_image(payload, media_type, f"{label} ({local_file})", path=local_file)

    def _handle_message(self, message: Dict[str, Any]) -> None:
        _commands.handle_message(self, message)

    def _handle_command(
        self, chat_id: str | int, command_text: str, policy: Optional[ChatPolicy] = None,
        message: Optional[Dict[str, Any]] = None,
    ) -> None:
        _commands.handle_command(self, chat_id, command_text, policy=policy, message=message)

    def _send_model_private(self, chat_id: str | int) -> None:
        _commands.send_model_private(self, chat_id)

    def _handle_members(self, chat_id: str | int) -> None:
        _commands.handle_members(self, chat_id)

    def _handle_whois(self, chat_id: str | int, message: Optional[Dict[str, Any]] = None) -> None:
        _commands.handle_whois(self, chat_id, message=message)

    def _handle_persona(self, chat_id: str | int, arg: str, policy: Optional[ChatPolicy] = None) -> None:
        _commands.handle_persona(self, chat_id, arg, policy=policy)

    def _greet(self, chat_id: str | int, newcomers: List[Dict[str, Any]]) -> None:
        _commands.greet(self, chat_id, newcomers)

    def _handle_group_command(self, chat_id: str | int, arg: str) -> None:
        _commands.handle_group_command(self, chat_id, arg)

    @staticmethod
    def _safe_project_path(raw: str) -> Tuple[Optional[Path], str]:
        return _commands.safe_project_path(raw)

    def _send_project_file(self, chat_id: str | int, raw: str) -> None:
        _commands.send_project_file(self, chat_id, raw)

    def _maybe_send_artifact(self, chat_id: str | int, name: str, args: Dict[str, Any], result: Any) -> None:
        _runner.maybe_send_artifact(self, chat_id, name, args, result)

    def _run_prompt_turn(
        self, chat_id: str | int, text: str, message_id: Optional[int] = None, allowed_tools=None
    ) -> None:
        _runner.run_prompt_turn(self, chat_id, text, message_id=message_id, allowed_tools=allowed_tools)

    def _drain_queue(self, chat_id: str | int | None = None) -> None:
        _runner.drain_queue(self, chat_id)

    def _event_consumer_worker(self, chat_id: str | int, title: str = "", message_id: Optional[int] = None) -> None:
        _runner.event_consumer_worker(self, chat_id, title=title, message_id=message_id)

    def _turn_reaction(self, chat_id: str | int, state: str, chosen: Optional[str]) -> Optional[str]:
        return _runner.turn_reaction(self, chat_id, state, chosen)

    def _start_game(self, chat_id: str | int, spec: dict) -> None:
        _runner.start_game(self, chat_id, spec)

    def _finish_game(self, chat_id: str | int, round_id: Optional[str] = None) -> None:
        _runner.finish_game(self, chat_id, round_id=round_id)

    def _answer_game(self, chat_id: str | int, sender: Dict[str, Any], data: str, query_id: str) -> None:
        _runner.answer_game(self, chat_id, sender, data, query_id)

    def _deliver_result(
        self, chat_id: str | int, final_text: str, errors: List[str], state: str,
        snapshot: Optional[Dict[str, Any]], message_id: Optional[int],
    ) -> None:
        _runner.deliver_result(self, chat_id, final_text, errors, state, snapshot, message_id)

    def _send_approval_request(self, chat_id: str | int, event: Dict[str, Any]) -> None:
        _runner.send_approval_request(self, chat_id, event)


telegram_bridge = TelegramBridge()
