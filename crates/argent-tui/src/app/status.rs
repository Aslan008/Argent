use std::time::Instant;
use super::types::AppStatus;


impl Default for AppStatus {
    fn default() -> Self {
        Self {
            model: "Argent".to_string(),
            provider: "".to_string(),
            tier: "".to_string(),
            ctx_tokens: 0,
            ctx_max: 32768,
            ctx_percent: 0.0,
            thinking_level: "auto".to_string(),
            snapshot_mode: "compact".to_string(),
            session_prompt: 0.0,
            session_completion: 0.0,
            session_cost: 0.0,
            session_requests: 0,
            thinking_label: String::new(),
            mode: "CHAT".to_string(),
            session_summary: String::new(),
            last_spend: String::new(),
            spend_breakdown: String::new(),
            inert_label: String::new(),
            ctx_breakdown: String::new(),
            vibe: false,
            orchestrator_enabled: false,
            cwd: std::env::current_dir()
                .map(|p| p.file_name().unwrap_or_default().to_string_lossy().to_string())
                .unwrap_or_else(|_| "Argent".to_string()),
            turn_counter: 0,
            can_rewind: false,
            todos: Vec::new(),
            todos_sub: Vec::new(),
            background: Vec::new(),
            background_done: 0,
            bg_done: Vec::new(),
            subagents: Vec::new(),
            start_time: Instant::now(),
        }
    }
}

impl AppStatus {
    pub fn session_elapsed_formatted(&self) -> String {
        let secs = self.start_time.elapsed().as_secs();
        let hours = secs / 3600;
        let mins = (secs % 3600) / 60;
        let s = secs % 60;
        if hours > 0 {
            format!("{:02}:{:02}:{:02}", hours, mins, s)
        } else {
            format!("{:02}:{:02}", mins, s)
        }
    }
}

/// Directories never walked by @-mention completion.
pub(super) const PRUNE_DIRS: [&str; 8] = [
    "node_modules", "target", ".venv", "venv", "__pycache__", "dist", "build", ".git",
];

/// How many times the bridge may refuse the same queued prompt in a row before
/// the frontend gives up on it.
///
/// A refused prompt is put back at the head of the queue and the main loop
/// retries on the very next tick, so without a cap a permanently rejected turn
/// livelocks the loop and starves every other queued message.
pub(crate) const MAX_TURN_REJECTS: usize = 3;

/// What the frontend should do with a submitted prompt.
#[derive(Debug, PartialEq, Eq)]
pub enum Submit {
    /// Send it to the bridge as a turn.
    Dispatch,
    /// Handled entirely inside the TUI; nothing to send.
    Handled,
}

/// `10`, `10m`, `2h`, `90s`, `1d` → a delay. A bare number means minutes, because
/// "через 10" is what a person types. `None` when it is not a duration at all.
pub fn parse_delay(text: &str) -> Option<std::time::Duration> {
    let mut t = text.trim().to_lowercase().replace(' ', "");
    if t.is_empty() {
        return None;
    }
    let last = t.chars().last()?;
    let unit = if last.is_ascii_digit() {
        "m"
    } else {
        t.pop();
        match last {
            's' | 'с' => "s",
            'm' | 'м' => "m",
            'h' | 'ч' => "h",
            'd' | 'д' => "d",
            _ => return None,
        }
    };
    let n: u64 = t.parse().ok()?;
    if n == 0 {
        return None;
    }
    let secs = match unit {
        "s" => n,
        "m" => n.saturating_mul(60),
        "h" => n.saturating_mul(3600),
        _ => n.saturating_mul(86_400),
    };
    Some(std::time::Duration::from_secs(secs))
}

/// The provider's balance is empty: an account with no credit will not run a turn,
/// so a message queued "on error" would only buy another failure.
pub fn is_balance_error(text: &str) -> bool {
    let t = text.to_lowercase();
    const NEEDLES: [&str; 16] = [
        "insufficient_quota",
        "insufficient quota",
        "insufficient balance",
        "insufficient credit",
        "insufficient funds",
        "exceeded your current quota",
        "quota exceeded",
        "credit balance",
        "balance is too low",
        "payment required",
        "error code: 402",
        "out of credits",
        "no credits",
        "недостаточно средств",
        "баланс исчерпан",
        "billing",
    ];
    NEEDLES.iter().any(|p| t.contains(p))
}

/// Seconds on the wall clock, for the `since` stamps the bridge sends.
pub fn now_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Truncate for single-line queue display, matching the legacy CLI's 65-char cap.
pub(super) fn queue_preview(s: &str) -> String {
    const LIMIT: usize = 65;
    if s.chars().count() > LIMIT {
        let head: String = s.chars().take(LIMIT - 3).collect();
        format!("{head}\u{2026}")
    } else {
        s.to_string()
    }
}

/// Everything after the first whitespace-delimited word.
pub(super) fn strip_first_word(s: &str) -> &str {
    match s.find(char::is_whitespace) {
        Some(i) => s[i..].trim_start(),
        None => "",
    }
}

/// The part of `s` whose characters START in display columns `from..to`.
pub(crate) fn slice_columns(s: &str, from: usize, to: usize) -> String {
    let mut col = 0usize;
    let mut out = String::new();
    for ch in s.chars() {
        let w = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
        if col >= from && col < to {
            out.push(ch);
        }
        col += w;
        if col >= to {
            break;
        }
    }
    out
}

/// `8.2s` under a minute, then `1m 24s` / `1h 12m`.
pub(super) fn format_time(secs: f64) -> String {
    if secs < 60.0 {
        format!("{secs:.1}s")
    } else if secs < 3600.0 {
        format!("{}m {}s", (secs / 60.0) as i64, (secs % 60.0) as i64)
    } else {
        format!("{}h {}m", (secs / 3600.0) as i64, ((secs % 3600.0) / 60.0) as i64)
    }
}

/// The folded one-liner of a finished turn: время · токены · кеш · инструменты · контекст · цена.
///
/// Built from the raw numbers rather than from `lines`, so the folded row does not
/// depend on which `turn_snapshot` mode the bridge used: `verbose` sends four typed
/// rows, and between two answers the person still gets one line until they click.
#[allow(clippy::too_many_arguments)]
pub(super) fn compact_snapshot_line(
    total_s: f64,
    prompt_tokens: Option<f64>,
    completion_tokens: Option<f64>,
    cached_tokens: Option<f64>,
    cost: Option<f64>,
    ctx_tokens: Option<f64>,
    ctx_max: Option<f64>,
    ctx_percent: Option<f64>,
    tool_calls: usize,
    compaction: Option<&str>,
) -> String {
    let mut parts: Vec<String> = vec![format_time(total_s)];
    if let (Some(p), Some(c)) = (prompt_tokens, completion_tokens) {
        let mut tok = format!("{}\u{2192}{} tok", short_tokens(p), short_tokens(c));
        if let Some(cached) = cached_tokens {
            if cached > 0.0 && p > 0.0 {
                tok.push_str(&format!(
                    " \u{b7} cached {} ({}%)",
                    short_tokens(cached),
                    (cached / p * 100.0) as i64
                ));
            }
        }
        parts.push(tok);
    }
    if tool_calls > 0 {
        parts.push(format!("{tool_calls} tools"));
    }
    if let (Some(t), Some(m), Some(p)) = (ctx_tokens, ctx_max, ctx_percent) {
        if m > 0.0 {
            parts.push(format!("ctx {}/{} ({:.0}%)", short_tokens(t), short_tokens(m), p));
        }
    }
    if let Some(c) = cost {
        if c > 0.0 {
            parts.push(if c < 0.1 { format!("${c:.4}") } else { format!("${c:.2}") });
        }
    }
    // Only when the turn really compacted the history: an ordinary turn keeps the
    // folded row to the numbers it already had.
    if let Some(note) = compaction.map(str::trim).filter(|n| !n.is_empty()) {
        parts.push(note.to_string());
    }
    parts.join(" \u{b7} ")
}

/// `1234` -> `1.2k`, `1500000` -> `1.5M` (matches `usage_tracker._short`).
pub(super) fn short_tokens(n: f64) -> String {
    let n = n.max(0.0);
    let scale = |v: f64, suffix: &str| -> String {
        let s = format!("{v:.1}");
        format!("{}{suffix}", s.trim_end_matches(".0"))
    };
    if n >= 1_000_000.0 {
        scale(n / 1_000_000.0, "M")
    } else if n >= 1000.0 {
        scale(n / 1000.0, "k")
    } else {
        format!("{}", n.round() as i64)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClickAction {
    ToggleThinking(usize), // message index
    ToggleLiveThought,     // currently streaming thought/rethink block
    ToggleTool(usize),     // message index
    /// A folded turn: open it (and hide it again).
    ToggleFold(usize),     // index of the group's first message
    CycleThinkingLevel,
    OpenThinkingStudio,
    ThinkingField(usize),
    ThinkingSave,
    ThinkingCancel,
    OpenModelPicker,
    OpenProviderPicker,
    CopyResponse(usize),   // message index
    CopyLastResponse,
    CopyLastCode,
    CopyCode(String),
    /// Click on the toolbar's `ctx:` figure — say what it actually measures.
    ShowContext,
    /// Click on the toolbar's spend figure — the per-request breakdown.
    ShowSpend,
    ToggleMouseCapture,
    /// The "back to here" button under the last message the person sent.
    RewindLast,
    /// The "newest" chip shown while the chat is scrolled back.
    ScrollToBottom,
    /// Fold / unfold the agent's checklist above the prompt.
    ToggleTodos,
    /// Fold / unfold the finished steps inside that checklist.
    ToggleTodosDone,
    /// Open / close one sub-agent's own checklist (by its position in the list).
    ToggleSubTodos(usize),
    /// Fold / unfold the background-command panel.
    ToggleBackground,
    /// Fold / unfold its "Завершённые" section.
    ToggleBackgroundDone,
    /// One finished entry: prints that process's output in the chat.
    ShowBackgroundOutput(String),
    /// A row of the background panel, running or finished: opens the window on it —
    /// status, elapsed time and the output as it arrives.
    OpenBackground(String),
    /// The ⏹ at the right edge of a running row. Takes two clicks: stopping a
    /// process is not something to do by brushing the panel.
    StopBackground(String),
    /// A thumbnail under an image-tool card: opens it for the whole screen.
    ShowImage(usize),
    /// Hand the picture to the system viewer — the only way to see real pixels.
    OpenImageExternally(usize),
    /// An artifact card: hand the written file to the system's default application.
    OpenArtifactExternally(String),
    /// The turn summary under an answer: the folded one-liner and its breakdown.
    ToggleSnapshot(usize), // message index
    /// Fold / unfold the sub-agent list above the prompt.
    ToggleSubagents,
    /// One sub-agent's row: opens its window — task, files and its own dialogue.
    OpenSubagent(u64),
    /// The ⏹ on a running sub-agent. Takes two clicks, like stopping a process.
    StopSubagent(u64),
    /// A queued message: click takes it into the draft for editing.
    EditQueue(usize),
    /// The ✕ on the right of a queued row.
    DropQueue(usize),
    /// The ⏎ on a queued row: send it now, stopping whatever the agent is doing.
    SendQueueNow(usize),
    /// An attached picture above the prompt: opens it for the whole screen.
    ShowAttachment(usize),
    /// The ✕ in an attachment's corner: takes it off the message.
    DropAttachment(usize),
    /// Model & Orchestrator Studio interactive mouse targets.
    StudioSlot(usize),
    StudioField(usize),
    StudioModel(usize),
    StudioSave,
    StudioCancel,
    ToggleSidePanel,
    SidePanelTab(usize),
    SideInspectSubagent(u64),
    SideInspectBg(String),
    SideCloseInspect,
    SideExpandInspect,
    SideRefreshDiff,
    SideSelectDiff(usize),
    SideDiffScroll(isize),
    SideExtSubtab(usize),
    SideExtRefresh,
    SideExtToggle(String, String),
    SideExtAskDelete(String, String),
    SideExtConfirmDelete,
    SideExtCancelDelete,
    SideSessionsRefresh,
    SideSessionsToggleHere,
    SideSessionsToggleOther,
    SideSessionAskSwitch(bool, usize),
    SideSessionConfirmSwitch(bool),
    SideSessionCancelSwitch,
}

impl ClickAction {
    /// The one-line hover hint for this control. `None` for actions that are
    /// keyboard-only or too self-evident to explain.
    pub fn hint(&self) -> Option<&'static str> {
        match self {
            Self::ToggleThinking(_) => Some("Клик — раскрыть/свернуть рассуждение"),
            Self::ToggleLiveThought => Some("Клик — свернуть/развернуть рассуждение"),
            // The card already says it can be opened with its ▸/▾ marker. A
            // tooltip repeating that is noise over the output the user is
            // reading; the chevron is the affordance.
            Self::ToggleTool(_) => None,
            Self::ToggleFold(_) => Some("Клик — показать или свернуть работу этого хода"),
            Self::CycleThinkingLevel => Some("Клик — сменить глубину рассуждений · Ctrl+T"),
            Self::OpenThinkingStudio => Some("Клик — настройки мышления · Ctrl+T — быстрая смена"),
            Self::ThinkingField(_) | Self::ThinkingSave | Self::ThinkingCancel => None,
            Self::OpenModelPicker => Some("Клик — модель, контекст и оркестратор"),
            Self::OpenProviderPicker => Some("Клик — выбрать провайдера"),
            Self::CopyResponse(_) | Self::CopyLastResponse => Some("Клик — скопировать ответ"),
            Self::CopyLastCode | Self::CopyCode(_) => Some("Клик — скопировать код"),
            Self::ToggleMouseCapture => Some("Клик — включить/выключить мышь"),
            Self::RewindLast => Some("Клик — вернуться к состоянию до этого сообщения · /back"),
            Self::ScrollToBottom => Some("Клик — к последнему сообщению"),
            Self::ToggleTodos => Some("Клик — свернуть/развернуть список задач"),
            Self::ToggleTodosDone => Some("Клик — показать/скрыть выполненные шаги"),
            Self::ToggleSubTodos(_) => Some("Клик — раскрыть/свернуть список подагента"),
            Self::ToggleBackground => Some("Клик — свернуть/развернуть фоновые задачи"),
            Self::ToggleBackgroundDone => Some("Клик — свернуть/развернуть завершённые"),
            Self::ShowBackgroundOutput(_) => Some("Клик — показать вывод в чате · /jobs <pid>"),
            Self::OpenBackground(_) => Some("Клик — окно задачи: статус и вывод · Esc — закрыть"),
            Self::StopBackground(_) => Some("Клик — остановить · второй клик подтвердит"),
            Self::EditQueue(_) => Some("Клик — править сообщение · Enter заменит его в очереди"),
            Self::DropQueue(_) => Some("Клик — убрать из очереди"),
            Self::SendQueueNow(_) => Some("Клик — отправить сейчас · текущий ход остановится"),
            Self::ShowAttachment(_) => Some("Клик — открыть изображение"),
            Self::DropAttachment(_) => Some("Клик — убрать вложение"),
            Self::ShowImage(_) => Some("Клик — открыть изображение на весь экран · Esc закроет"),
            Self::OpenImageExternally(_) => Some("Клик — открыть в просмотрщике Windows"),
            Self::OpenArtifactExternally(_) => Some("Клик — открыть артефакт в системе"),
            Self::ToggleSnapshot(_) => Some("Клик — подробности хода: время, токены, контекст"),
            Self::ToggleSubagents => Some("Клик — свернуть/развернуть список субагентов"),
            Self::OpenSubagent(_) => Some("Клик — окно субагента: задача и его диалог"),
            Self::StopSubagent(_) => Some("Клик — остановить · второй клик подтвердит"),
            Self::ShowContext => Some("Клик — сколько контекста занято и чем"),
            Self::ShowSpend => Some("Клик — расход: сессия и последний запрос"),
            Self::StudioSlot(_)
            | Self::StudioField(_)
            | Self::StudioModel(_)
            | Self::StudioSave
            | Self::StudioCancel
            | Self::SidePanelTab(_)
            | Self::SideInspectSubagent(_)
            | Self::SideInspectBg(_)
            | Self::SideCloseInspect
            | Self::SideExpandInspect
            | Self::SideRefreshDiff
            | Self::SideSelectDiff(_)
            | Self::SideDiffScroll(_)
            | Self::SideExtSubtab(_)
            | Self::SideExtRefresh
            | Self::SideExtToggle(_, _)
            | Self::SideExtAskDelete(_, _)
            | Self::SideExtConfirmDelete
            | Self::SideExtCancelDelete
            | Self::SideSessionsRefresh
            | Self::SideSessionsToggleHere
            | Self::SideSessionsToggleOther
            | Self::SideSessionAskSwitch(_, _)
            | Self::SideSessionConfirmSwitch(_)
            | Self::SideSessionCancelSwitch => None,
            Self::ToggleSidePanel => Some("Клик — свернуть/развернуть боковую панель · Ctrl+B"),
        }
    }
}

/// A rectangle that shows a tooltip when the pointer is over it. Unlike a
/// `ClickableRegion` it does not act on click; it only explains.
#[derive(Debug, Clone)]
pub struct HoverRegion {
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct ClickableRegion {
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
    pub action: ClickAction,
}

/// The transcript row at the TOP of the viewport while the chat is scrolled back,
/// and the scroll offset it was measured at.
///
/// The offset counts rows up from the newest output, so anything that arrives
/// below the viewport (a tool result, the next paragraph of an answer) would slide
/// the text the user is reading upward. Pinning the top row and recomputing the
/// offset from it each frame keeps what they are reading where it is. `offset`
/// says which scroll position the anchor belongs to: once the user scrolls, the
/// two differ and the anchor is dropped in favour of where they scrolled to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScrollAnchor {
    pub item: usize,
    pub row: usize,
    pub offset: usize,
}

#[allow(dead_code)]
/// One folded turn-process: the tool calls and their output of a finished turn, hidden
/// behind a single line. `end` is exclusive; the key is the index of the first hidden
/// message, whose row becomes the summary line.
pub struct FoldGroup {
    pub end: usize,
}

/// Whitespace-insensitive key for "is this the same text".
///
/// The console writes a table with runs of spaces and its own line breaks; the tool's
/// result string has the same content laid out slightly differently. Collapsing runs of
/// whitespace is what makes the two comparable without pretending they are identical.
pub(super) fn squash(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Did this tool result come back as an error?
pub(crate) fn tool_failed(result: Option<&str>) -> bool {
    let text = match result {
        Some(t) => t.trim_start(),
        None => return false,
    };
    if text.starts_with("Error") || text.starts_with("Ошибка") || text.starts_with("Traceback") {
        return true;
    }
    let low = text.to_ascii_lowercase();
    low.starts_with("error:") || low.starts_with("error ") || low.contains("\nerror:")
        || low.contains("\ntraceback")
}
