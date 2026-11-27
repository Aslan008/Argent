use std::collections::HashMap;
use std::time::Instant;
use super::parsers::{BgDone, BgTask, SubRun};
use crate::events::ApprovalPrompt;
use crate::stream::StreamState;

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ApprovalData {
    pub id: usize,
    pub action: String,
    pub destructive: bool,
    pub grant_key: Option<String>,
    /// The REPL's wording of the question; `None` falls back to the same text.
    pub prompt: Option<ApprovalPrompt>,
    /// Row the arrow keys are on in the choice list.
    pub selected: usize,
}

impl ApprovalData {
    /// The question to draw: what the bridge sent, or the REPL's own wording
    /// rebuilt from the same two facts (a session key, destructiveness).
    pub fn resolved_prompt(&self) -> ApprovalPrompt {
        if let Some(p) = &self.prompt {
            return p.clone();
        }
        let question = "Разрешить это действие?".to_string();
        match (&self.grant_key, self.destructive) {
            (Some(key), false) => ApprovalPrompt {
                question,
                choices: vec![
                    "✓ Да (однократно)".to_string(),
                    format!("✓ Да, и всегда разрешать '{key}' в этой сессии"),
                    "✕ Нет".to_string(),
                ],
                decisions: vec!["once".into(), "always".into(), "deny".into()],
                confirm: false,
            },
            _ => ApprovalPrompt {
                question,
                choices: vec!["Да".to_string(), "Нет".to_string()],
                decisions: vec!["once".into(), "deny".into()],
                confirm: true,
            },
        }
    }

    /// The decision under the pointer.
    pub fn selected_decision(&self) -> String {
        let p = self.resolved_prompt();
        p.decisions
            .get(self.selected.min(p.decisions.len().saturating_sub(1)))
            .cloned()
            .unwrap_or_else(|| "deny".to_string())
    }
}

#[derive(Debug, Clone)]
pub struct SelectModalData {
    pub id: String,
    pub title: String,
    pub options: Vec<String>,
    pub selected_idx: usize,
    pub filter: String,
    /// Caret position inside `filter`, in chars. Without it the modal could only
    /// append and delete from the end — there was no way back to fix a typo in
    /// the middle of a free-text answer.
    pub filter_cursor: usize,
    pub multi: bool,
    pub checked: Vec<bool>,
}

impl SelectModalData {
    pub fn new(id: String, title: String, options: Vec<String>, default_val: Option<String>) -> Self {
        Self::new_full(id, title, options, default_val, false, None)
    }

    pub fn new_full(
        id: String,
        title: String,
        options: Vec<String>,
        default_val: Option<String>,
        multi: bool,
        initial_checked: Option<Vec<bool>>,
    ) -> Self {
        let filter = if options.is_empty() {
            default_val.clone().unwrap_or_default()
        } else {
            String::new()
        };
        let filter_cursor = filter.chars().count();
        let selected_idx = if let Some(ref def) = default_val {
            options.iter().position(|o| o == def).unwrap_or(0)
        } else {
            0
        };
        let checked = match initial_checked {
            Some(mut v) => {
                v.resize(options.len(), false);
                v
            }
            None => vec![false; options.len()],
        };
        Self {
            id,
            title,
            options,
            selected_idx,
            filter,
            filter_cursor,
            multi,
            checked,
        }
    }

    pub fn toggle_current(&mut self) {
        if self.multi && self.selected_idx < self.checked.len() {
            self.checked[self.selected_idx] = !self.checked[self.selected_idx];
        }
    }

    /// Matching options as `(index into self.options, option)`.
    ///
    /// `selected_idx` is always an index into the FULL `options` list, never
    /// into this filtered view — see `move_up`/`move_down`, which translate.
    pub fn filtered_options(&self) -> Vec<(usize, &String)> {
        let f = self.filter.to_lowercase();
        self.options
            .iter()
            .enumerate()
            .filter(|(_, opt)| f.is_empty() || opt.to_lowercase().contains(&f))
            .collect()
    }

    pub fn move_up(&mut self) {
        let filtered = self.filtered_options();
        if filtered.is_empty() {
            return;
        }
        let next = match filtered.iter().position(|(i, _)| *i == self.selected_idx) {
            None | Some(0) => filtered.len() - 1,
            Some(p) => p - 1,
        };
        self.selected_idx = filtered[next].0;
    }

    pub fn move_down(&mut self) {
        let filtered = self.filtered_options();
        if filtered.is_empty() {
            return;
        }
        let next = match filtered.iter().position(|(i, _)| *i == self.selected_idx) {
            None => 0,
            Some(p) => (p + 1) % filtered.len(),
        };
        self.selected_idx = filtered[next].0;
    }

    pub fn selected_value(&self) -> Option<String> {
        if self.multi {
            let selected: Vec<String> = self.options
                .iter()
                .enumerate()
                .filter(|(i, _)| self.checked.get(*i).copied().unwrap_or(false))
                .map(|(_, opt)| opt.clone())
                .collect();
            return Some(serde_json::to_string(&selected).unwrap_or_else(|_| "[]".to_string()));
        }
        let filtered = self.filtered_options();
        if filtered.is_empty() {
            // Nothing matched: treat what the user typed as a free-text answer.
            return if self.filter.is_empty() {
                None
            } else {
                Some(self.filter.clone())
            };
        }
        // Prefer the tracked selection when it survived filtering, else the
        // first match — never the raw filter text while options still match.
        filtered
            .iter()
            .find(|(i, _)| *i == self.selected_idx)
            .or_else(|| filtered.first())
            .map(|(_, opt)| (*opt).clone())
    }

    /// Update tracked selection after the filter text changes.
    /// Preserves the currently selected option if it still matches the filter,
    /// otherwise moves selection to the first matching option.
    pub fn on_filter_changed(&mut self) {
        let filtered = self.filtered_options();
        if !filtered.iter().any(|(orig, _)| *orig == self.selected_idx) {
            if let Some((first_orig, _)) = filtered.first() {
                self.selected_idx = *first_orig;
            }
        }
    }

    /// Number of chars in the typed text (the caret counts chars, not bytes).
    pub fn filter_len(&self) -> usize {
        self.filter.chars().count()
    }

    /// Byte offset of a char index, clamped to the end.
    fn filter_byte(&self, char_idx: usize) -> usize {
        self.filter
            .char_indices()
            .nth(char_idx)
            .map(|(b, _)| b)
            .unwrap_or(self.filter.len())
    }

    pub fn filter_insert(&mut self, c: char) {
        let at = self.filter_byte(self.filter_cursor);
        self.filter.insert(at, c);
        self.filter_cursor += 1;
        self.on_filter_changed();
    }

    /// Delete the char before the caret.
    pub fn filter_backspace(&mut self) {
        if self.filter_cursor == 0 {
            return;
        }
        let start = self.filter_byte(self.filter_cursor - 1);
        let end = self.filter_byte(self.filter_cursor);
        self.filter.replace_range(start..end, "");
        self.filter_cursor -= 1;
        self.on_filter_changed();
    }

    /// Delete the char under the caret.
    pub fn filter_delete(&mut self) {
        if self.filter_cursor >= self.filter_len() {
            return;
        }
        let start = self.filter_byte(self.filter_cursor);
        let end = self.filter_byte(self.filter_cursor + 1);
        self.filter.replace_range(start..end, "");
        self.on_filter_changed();
    }

    pub fn filter_left(&mut self) {
        self.filter_cursor = self.filter_cursor.saturating_sub(1);
    }

    pub fn filter_right(&mut self) {
        self.filter_cursor = (self.filter_cursor + 1).min(self.filter_len());
    }

    pub fn filter_home(&mut self) {
        self.filter_cursor = 0;
    }

    pub fn filter_end(&mut self) {
        self.filter_cursor = self.filter_len();
    }

    pub fn filter_clear(&mut self) {
        self.filter.clear();
        self.filter_cursor = 0;
        self.on_filter_changed();
    }
}

#[derive(Debug, Clone)]
pub struct CompletionItem {
    pub name: String,
    pub help: String,
}

/// What a message says, for the transcript search. Blocks that carry no prose
/// (an image preview, a checkpoint marker) contribute nothing — searching them
/// would only produce hits with an empty preview.
pub(super) fn message_text(msg: &MessageItem) -> String {
    match msg {
        MessageItem::User(text) => text.clone(),
        MessageItem::Assistant { content, thinking, .. } => format!("{content} {thinking}"),
        MessageItem::Rethink { text, .. } => text.clone(),
        MessageItem::Tool { name, result, .. } => match result {
            Some(result) => format!("{name} {result}"),
            None => name.clone(),
        },
        MessageItem::Notice(text)
        | MessageItem::Output(text)
        | MessageItem::System(text)
        | MessageItem::Banner(text) => text.clone(),
        MessageItem::Error { text, hint } => match hint {
            Some(hint) => format!("{text} {hint}"),
            None => text.clone(),
        },
        MessageItem::Diff { file, diff, .. } => format!("{file} {diff}"),
        MessageItem::Checkpoint { sha, label } => format!("{label} {sha}"),
        // An image preview or a snapshot carries no prose worth searching.
        _ => String::new(),
    }
}

/// One line of a hit, short enough for the popup. Cut by CHARACTERS: Russian is
/// two bytes per letter, and slicing a String by bytes would panic mid-word.
pub(super) fn search_preview(text: &str) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = flat.chars().collect();
    if chars.len() <= 64 {
        flat
    } else {
        let head: String = chars[..64].iter().collect();
        format!("{head}…")
    }
}

/// The input as it was when Tab started cycling through suggestions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionCycle {
    /// The whole input and cursor before the first Tab (Esc restores them).
    pub original: String,
    pub original_cursor: usize,
    /// The text before the cursor then; the popup keeps filtering on it.
    pub typed: String,
    /// The text after the cursor, kept when a file mention is completed.
    pub tail: String,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum MessageItem {
    User(String),
    Assistant {
        content: String,
        thinking: String,
        thinking_expanded: bool,
        is_streaming_thinking: bool,
        is_streaming_content: bool,
        thinking_duration: Option<f64>,
        thinking_start: Option<Instant>,
        /// Which prefix of `content` has been committed, block by block (see
        /// `stream.rs`). Default for an item that was not built by streaming.
        stream: StreamState,
    },
    /// The model's second-pass verification (`◈ Перепроверка`), a reasoning
    /// block of its own.
    Rethink {
        text: String,
        expanded: bool,
        is_streaming: bool,
        duration: Option<f64>,
        start: Option<Instant>,
    },
    Tool {
        name: String,
        args: HashMap<String, serde_json::Value>,
        result: Option<String>,
        duration_secs: Option<f64>,
        expanded: bool,
        is_running: bool,
    },
    Diff {
        file: String,
        diff: String,
        /// A long change is folded to its first rows; a click shows every line.
        expanded: bool,
    },
    /// The REPL's own post-response snapshot, as Rich markup lines, plus the
    /// `Context: …` meter printed under it.
    Snapshot {
        lines: Vec<String>,
        context_line: Option<String>,
        /// The folded row: time · tokens · context · tools · cost, computed from the
        /// raw numbers of the event. `lines` can be four typed rows (verbose mode),
        /// but between two answers the person needs one line, not a table.
        summary: String,
        /// False until the row is clicked: the full breakdown is one click away.
        expanded: bool,
    },
    /// Live card shown while the model streams a tool call's raw arguments.
    ToolGenerating { name: String, bytes: usize, text: String },
    /// Raw command output (may carry SGR colour) or a plain notice.
    Notice(String),
    /// A fragment of live console output. Fragments are joined into one item until
    /// one of them ends the line, so a read() boundary never becomes a line break.
    Output(String),
    /// A line styled like the REPL's `print_system` (muted).
    System(String),
    /// The rule at the top of a fresh session.
    Banner(String),
    Error {
        text: String,
        hint: Option<String>,
    },
    Checkpoint {
        sha: String,
        label: String,
    },
}

impl MessageItem {
    /// An assistant message in the idle state, for callers that do not stream.
    pub fn assistant(content: impl Into<String>, thinking: impl Into<String>) -> Self {
        MessageItem::Assistant {
            content: content.into(),
            thinking: thinking.into(),
            thinking_expanded: false,
            is_streaming_thinking: false,
            is_streaming_content: false,
            thinking_duration: None,
            thinking_start: None,
            stream: StreamState::default(),
        }
    }
}

#[derive(Debug, Clone, Default, serde::Deserialize)]
pub struct ExtensionEntry {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub detail: String,
}

#[derive(Debug, Clone, Default, serde::Deserialize)]
pub struct ExtensionsState {
    #[serde(default)]
    pub mcp: Vec<ExtensionEntry>,
    #[serde(default)]
    pub skills: Vec<ExtensionEntry>,
    #[serde(default)]
    pub plugins: Vec<ExtensionEntry>,
}

#[derive(Debug, Clone, Default, serde::Deserialize)]
pub struct SideSessionEntry {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub preview: String,
    #[serde(default)]
    pub rel_time: String,
    #[serde(default)]
    pub cwd: String,
    #[serde(default)]
    pub short_cwd: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub msg_count: usize,
    #[serde(default)]
    pub is_current: bool,
}

#[derive(Debug, Clone, Default, serde::Deserialize)]
pub struct SideSessionsState {
    #[serde(default)]
    pub current_cwd: String,
    #[serde(default)]
    pub current_id: String,
    #[serde(default)]
    pub here: Vec<SideSessionEntry>,
    #[serde(default)]
    pub other: Vec<SideSessionEntry>,
}

#[derive(Debug, Clone)]
pub struct AppStatus {
    pub model: String,
    pub provider: String,
    pub tier: String,
    pub ctx_tokens: usize,
    pub ctx_max: usize,
    pub ctx_percent: f64,
    /// Flattened reasoning level (off/auto/low/medium/high/xhigh) reported by
    /// the bridge. Reflects the config the agent reads on every request.
    pub thinking_level: String,
    /// 'compact' | 'verbose' | 'off'.
    pub snapshot_mode: String,
    pub session_prompt: f64,
    pub session_completion: f64,
    pub session_cost: f64,
    pub session_requests: usize,
    /// The REPL toolbar's label for the reasoning setting (`AUTO+rethink`).
    pub thinking_label: String,
    /// `CHAT` or `VIBE`, as the REPL toolbar shows it.
    pub mode: String,
    /// `sum 5k tok · $0.01`, empty until something was spent.
    pub session_summary: String,
    /// What the LAST request took (`last $0.0021`, `last~ $0.03`), empty when
    /// the provider reports neither a cost nor a balance. Restored with the
    /// session, so it survives a restart.
    pub last_spend: String,
    /// Hover text for the spend chip: the last request's tokens, how the money
    /// figure was obtained, the balance and the session total.
    pub spend_breakdown: String,
    /// Settings this provider/model is known to ignore (`n/a: thinking, depth`),
    /// empty when nothing is known (see argent/model_capabilities.py).
    pub inert_label: String,
    /// Hover text for the context chip: where the next request's tokens go
    /// (system prompt, tool schemas, history, total).
    pub ctx_breakdown: String,
    pub vibe: bool,
    pub orchestrator_enabled: bool,
    pub cwd: String,
    pub turn_counter: usize,
    /// The bridge has a conversation state to go back to ("back to here" is offered).
    pub can_rewind: bool,
    /// The agent's checklist for the work in hand (`todo_write`), shown above the prompt.
    pub todos: Vec<TodoItem>,
    /// The sub-agents' own checklists: delegated work has a plan too, and showing
    /// only the main one left the interesting part of an unattended run invisible.
    pub todos_sub: Vec<SubTodos>,
    /// The sub-agents themselves: a swarm's members, each with status and time.
    pub subagents: Vec<SubRun>,
    /// Commands still running in the background (`start_background_command`).
    pub background: Vec<BgTask>,
    /// How many have finished this session: the count on the panel's button.
    pub background_done: usize,
    /// The last few finished commands, named in the panel's "Завершённые" fold.
    pub bg_done: Vec<BgDone>,
    pub start_time: Instant,
}

/// One step of the agent's checklist. `status` is `pending`, `in_progress` or `completed`.
#[derive(Debug, Clone, PartialEq)]
pub struct TodoItem {
    pub content: String,
    pub status: String,
    /// When the step entered `in_progress`, epoch seconds, from the bridge. A step
    /// that hangs is the one thing a person watching an unattended run must see.
    pub since: Option<f64>,
}

impl TodoItem {
    pub fn is_done(&self) -> bool {
        self.status == "completed"
    }
    pub fn is_active(&self) -> bool {
        self.status == "in_progress"
    }
}

/// The checklist the bridge reports as JSON text (`[{"content": .., "status": ..}, ..]`).
/// Anything unreadable is an empty list: a broken payload must not break the screen.
pub fn parse_todos(raw: &str) -> Vec<TodoItem> {
    let Ok(items) = serde_json::from_str::<Vec<serde_json::Value>>(raw.trim()) else {
        return Vec::new();
    };
    items
        .into_iter()
        .filter_map(|v| {
            let content = v.get("content")?.as_str()?.trim().to_string();
            if content.is_empty() {
                return None;
            }
            let status = v.get("status").and_then(|s| s.as_str()).unwrap_or("pending").to_string();
            let since = v.get("since").and_then(|s| s.as_f64());
            Some(TodoItem { content, status, since })
        })
        .collect()
}

/// A sub-agent's own checklist, as `state["todos_sub"]` reports it.
#[derive(Debug, Clone, PartialEq)]
pub struct SubTodos {
    pub name: String,
    pub items: Vec<TodoItem>,
}

impl SubTodos {
    pub fn done(&self) -> usize {
        self.items.iter().filter(|t| t.is_done()).count()
    }
    /// The step it is on now, or the first still to come.
    pub fn current(&self) -> Option<&TodoItem> {
        self.items.iter().find(|t| t.is_active()).or_else(|| self.items.iter().find(|t| !t.is_done()))
    }
}

/// The sub-agents' checklists: `{"sub-1": [{"content": .., "status": ..}, ..]}`.
/// Anything unreadable is an empty list — a broken payload must not break the screen.
pub fn parse_sub_todos(raw: &str) -> Vec<SubTodos> {
    let Ok(map) = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(raw.trim()) else {
        return Vec::new();
    };
    map.into_iter()
        .filter_map(|(name, value)| {
            let items = parse_todos(&value.to_string());
            if items.is_empty() {
                return None;
            }
            Some(SubTodos { name, items })
        })
        .collect()
}

/// Why a queued message waits instead of going out with the next turn.
#[derive(Debug, Clone, PartialEq)]
pub enum QueueCondition {
    /// Send when a turn fails. `filter`, when set, narrows it to failures whose
    /// text contains it. A failure caused by the provider's empty balance never
    /// fires it: sending "продолжай" to an account with no credit is noise.
    OnError { filter: Option<String> },
    /// Send when a turn ends successfully.
    OnSuccess,
    /// Send when a step has sat in `in_progress` too long: an unattended run that
    /// stopped advancing rather than failed.
    OnStuck,
    /// Send no earlier than this moment.
    At(Instant),
}

/// What just happened, for `release_queued`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QueueTrigger {
    Error,
    Success,
    Stuck,
    Timer,
}

/// A message waiting its turn, and the reason it waits.
#[derive(Debug, Clone, PartialEq)]
pub struct QueuedMessage {
    pub text: String,
    pub condition: Option<QueueCondition>,
}

impl From<&str> for QueuedMessage {
    fn from(text: &str) -> Self {
        Self::plain(text)
    }
}

impl From<String> for QueuedMessage {
    fn from(text: String) -> Self {
        Self::plain(text)
    }
}

// A queued message is its text as far as a caller is concerned; the condition is
// the transport detail. Comparing and converting without unwrapping keeps the
// queue readable at the call sites.
impl PartialEq<str> for QueuedMessage {
    fn eq(&self, other: &str) -> bool {
        self.text == other
    }
}

impl PartialEq<&str> for QueuedMessage {
    fn eq(&self, other: &&str) -> bool {
        self.text == *other
    }
}

impl PartialEq<String> for QueuedMessage {
    fn eq(&self, other: &String) -> bool {
        self.text == *other
    }
}

impl QueuedMessage {
    pub fn plain(text: impl Into<String>) -> Self {
        Self { text: text.into(), condition: None }
    }

    /// Ready to go out with the next turn.
    pub fn is_ready(&self) -> bool {
        self.condition.is_none()
    }

    /// The badge the panel shows next to a waiting message.
    pub fn badge(&self) -> Option<String> {
        Some(match self.condition.as_ref()? {
            QueueCondition::OnError { filter: Some(f) } => format!("⚡ ошибка «{f}»"),
            QueueCondition::OnError { filter: None } => "⚡ при ошибке".to_string(),
            QueueCondition::OnSuccess => "✓ при успехе".to_string(),
            QueueCondition::OnStuck => "⏳ при зависании".to_string(),
            QueueCondition::At(at) => {
                let secs = at.saturating_duration_since(Instant::now()).as_secs();
                format!("⏱ через {}", crate::ui::fmt_step_time(secs as f64))
            }
        })
    }
}
