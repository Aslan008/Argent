mod commands;
mod events;
mod input;
mod input_edit;
pub mod model_studio;
mod parsers;
mod scroll;
mod search_palette;
mod state;
mod status;
mod types;

use std::cell::{Cell, RefCell};
use std::time::Instant;
use crate::renderer::BlockRenderer;
use crate::speed::SpeedMeter;
use crate::theme::UiConfig;

pub use crate::selection::{MouseSelection, TextPos};
pub use parsers::{
    b64_decode, parse_attachments, parse_background, parse_background_done,
    parse_bg_view, parse_image_preview, parse_sub_view, parse_subagents,
    Attachment, BgDone, BgTask, BgView, ImagePreview, InputGeom, RgbGrid, SubRun, SubView,
};
pub use status::{
    is_balance_error, now_secs, parse_delay, ClickAction, ClickableRegion,
    FoldGroup, HoverRegion, ScrollAnchor, Submit,
};
pub(crate) use status::{slice_columns, tool_failed};
use status::{
    compact_snapshot_line, queue_preview, squash, strip_first_word, MAX_TURN_REJECTS, PRUNE_DIRS,
};
pub use model_studio::{ModelSlotConfig, ModelStudioData, ThinkingStudioData, STUDIO_ROLE_LABELS};
pub use types::{
    parse_sub_todos, parse_todos, AppStatus, ApprovalData, CompletionCycle,
    CompletionItem, ExtensionEntry, ExtensionsState, MessageItem, QueueCondition,
    QueueTrigger, QueuedMessage, SelectModalData, SideSessionEntry, SideSessionsState,
    SubTodos, TodoItem,
};
use types::{message_text, search_preview};

/// The most empty space that can be scrolled open under the newest output (the
/// frame also keeps it under half the chat's height).
pub const OVERSCROLL_MAX: usize = 20;

/// Wheel notches closer together than this count as one continuous turn.
const WHEEL_STREAK_GAP: std::time::Duration = std::time::Duration::from_millis(70);

pub type CardRect = (u16, u16, u16, u16, usize);

pub struct App {
    pub clickable_regions: std::cell::RefCell<Vec<ClickableRegion>>,
    /// Rectangles that explain themselves on hover (the context chip, the
    /// approval buttons, a collapsed card).
    pub hover_regions: std::cell::RefCell<Vec<HoverRegion>>,
    /// Where the pointer is, in screen cells; `None` until the mouse moves.
    pub mouse_pos: Option<(u16, u16)>,
    pub mouse_capture_enabled: bool,
    pub status: AppStatus,
    pub messages: Vec<MessageItem>,
    pub input: String,
    pub cursor_pos: usize,
    pub input_history: Vec<String>,
    pub history_idx: Option<usize>,
    pub active_approval: Option<ApprovalData>,
    pub active_select: Option<SelectModalData>,
    pub active_model_studio: Option<ModelStudioData>,
    pub active_thinking_studio: Option<ThinkingStudioData>,
    pub side_panel_open: bool,
    pub side_panel_tab: usize,
    pub side_panel_inline: bool,
    pub side_changes: Vec<(String, String)>,
    pub side_changes_scroll: usize,
    pub side_changes_hover: std::cell::Cell<Option<(u16, u16, u16, u16, usize)>>,
    pub side_diff_file: String,
    pub side_diff_lines: Vec<String>,
    pub side_diff_scroll: usize,
    pub side_diff_hover: std::cell::Cell<Option<(u16, u16, u16, u16, usize)>>,
    pub side_extensions: ExtensionsState,
    pub side_ext_subtab: usize,
    pub side_ext_scroll: usize,
    pub side_ext_hover: std::cell::Cell<Option<(u16, u16, u16, u16, usize)>>,
    pub pending_ext_delete: Option<(String, String)>,
    pub side_sessions: SideSessionsState,
    pub side_sessions_here_open: bool,
    pub side_sessions_other_open: bool,
    pub side_sessions_scroll: usize,
    pub side_sessions_hover: std::cell::Cell<Option<(u16, u16, u16, u16, usize)>>,
    pub pending_session_switch: Option<(bool, SideSessionEntry)>,
    pub is_busy: bool,
    pub is_command_in_flight: bool,
    /// A stop was requested and acknowledged; the turn is still unwinding, so
    /// `is_busy` stays true and the message queue stays paused.
    pub is_cancelling: bool,
    /// A queued message was asked to go out immediately. The loop honours it by
    /// stopping the running turn — it is the only side holding the bridge — and
    /// then starts the message through the ordinary queue path.
    pub start_queued_now: bool,
    pub message_queue: Vec<QueuedMessage>,
    /// How many queue rows the person scrolled past: the panel shows a window, and
    /// a queue longer than it must stay reachable with the mouse.
    pub queue_scroll: usize,
    /// Where the queue panel was drawn, so the wheel over it scrolls that list.
    pub queue_hover: std::cell::Cell<Option<(u16, u16, u16, u16)>>,
    /// The last balance failure reported to the person: the queue keeps its
    /// "on error" messages, and saying it once per turn would be a lecture.
    pub queue_error_seen: Option<String>,
    /// This turn reported an error, so its end is not a success. Reset by `Done`.
    pub turn_had_error: bool,
    /// Consecutive `turn_was_rejected` answers for the prompt at the head of the
    /// queue. Reset as soon as the bridge produces any turn output.
    pub reject_streak: usize,
    pub scroll_offset: usize,
    pub max_scroll: std::cell::Cell<usize>,
    /// The scroll offset the last frame actually used (it clamps to what exists).
    pub scroll_used: std::cell::Cell<Option<usize>>,
    /// What keeps a scrolled-back chat still while output arrives (see `ScrollAnchor`).
    pub scroll_anchor: std::cell::Cell<Option<ScrollAnchor>>,
    /// Rows of empty space the user has scrolled open under the newest output.
    pub overscroll: usize,
    /// The agent's checklist is folded to one row (a click on its header, or on its row, toggles it).
    pub todos_folded: bool,
    /// Whether the finished steps are listed or folded into one «✓ N готово» row.
    pub todos_done_expanded: bool,
    /// The sub-agents' own checklists, drawn under the main one.
    pub todos_sub: Vec<SubTodos>,
    /// Which sub-agent lists are opened.
    pub todos_sub_open: Vec<bool>,
    /// How far the checklist window is moved from its automatic position: positive
    /// is back (earlier steps), negative is forward. Clamped to
    /// `todos_scroll_bounds`, which the drawing code sets every frame.
    pub todos_scroll: i32,
    /// How far that window may move up (0) and down (1), in rows.
    pub todos_scroll_bounds: std::cell::Cell<(i32, i32)>,
    /// Where the checklist was drawn, so the wheel over it scrolls the list and
    /// not the chat behind it.
    pub todos_hover: std::cell::Cell<Option<(u16, u16, u16, u16)>>,
    /// Which drawn rows are sub-agent headers, for the click that opens them.
    pub todos_sub_rows: std::cell::RefCell<Vec<(u16, usize)>>,
    /// Rows the input was peeked back from the caret (the wheel over the prompt).
    pub input_scroll: usize,
    /// The background-command panel starts folded: it is a glance, not the screen.
    pub bg_folded: bool,
    /// Its "Завершённые" section starts folded too — twice folded, opened on demand.
    pub bg_done_folded: bool,
    /// An open window on one background command (see `BgView`), or none.
    pub bg_view: Option<BgView>,
    /// The process whose ⏹ was clicked once. The second click on the same row stops
    /// it; anything else disarms it. Destructive controls in a panel you scan with
    /// the mouse need that gap.
    pub pending_stop: Option<String>,
    /// The window's inner size as of the last frame: the wheel and PgUp need it to
    /// know how far the output can be scrolled back.
    pub bg_view_bounds: std::cell::Cell<(usize, usize)>,
    /// When the window may ask the bridge for fresh output (`None` = right now).
    pub bg_view_refresh: std::cell::Cell<Option<Instant>>,
    /// The sub-agent list starts folded: a swarm is a glance, not the screen.
    pub sub_folded: bool,
    /// An open window on one sub-agent (see `SubView`), or none.
    pub sub_view: Option<SubView>,
    /// The sub-agent whose ⏹ was clicked once: the second click stops it.
    pub pending_sub_stop: Option<u64>,
    /// The sub-agent window's inner size, as of the last frame (wheel and PgUp).
    pub sub_view_bounds: std::cell::Cell<(usize, usize)>,
    /// When the sub-agent window may ask the bridge for its log (`None` = now).
    pub sub_view_refresh: std::cell::Cell<Option<Instant>>,
    /// The folded process of each finished turn, keyed by the index of its first row.
    pub fold_groups: std::collections::BTreeMap<usize, FoldGroup>,
    /// Which of those the person opened again (a click on the summary line).
    pub fold_open: std::collections::HashSet<usize>,
    /// Whether a finished turn folds its process at all (`/compact-view off` turns it off).
    pub compact_view: bool,
    /// How far the window inside a tool card is scrolled, keyed by message index. The
    /// card is a window on the whole result: nothing is dropped, only moved out of sight.
    pub card_scroll: std::collections::HashMap<usize, usize>,
    /// The largest offset each card's window can reach, measured at the last draw (it
    /// depends on the number of lines and on the viewport, not on the scroll itself).
    pub card_max: std::cell::RefCell<std::collections::HashMap<usize, usize>>,
    /// Where the scrollable tool cards were drawn, so the wheel knows which one is under
    /// the pointer. A card is not a panel: several can be on screen at once.
    pub card_rects: std::cell::RefCell<Vec<CardRect>>,
    /// How many lines up the live streaming thought window is scrolled (`0` = follow tail).
    pub live_thought_scroll: usize,
    /// Maximum upward scroll offset of the currently streaming thought block.
    pub live_thought_max: std::cell::Cell<usize>,
    /// Whether the currently streaming thought/rethink block was folded by the user.
    pub live_thought_folded: bool,
    /// True when `bg_view` / `sub_view` is rendered inline in the side panel (not as a modal overlay).
    pub inline_view_active: std::cell::Cell<bool>,
    /// Pictures brought back by image tools, drawn under their own card.
    pub previews: std::collections::HashMap<usize, ImagePreview>,
    /// The newest preview sequence taken from the bridge.
    pub preview_seq: u64,
    /// Pictures waiting to go out with the next message, shown above the prompt.
    pub attachments: Vec<Attachment>,
    /// The queue slot the draft is editing: Enter puts the text back there
    /// instead of appending it to the tail, so editing never reorders the turn.
    pub queue_edit: Option<usize>,
    /// The full-screen view: a click on a thumbnail opens it, Esc closes it.
    pub image_view: Option<ImagePreview>,
    pub auto_scroll: bool,
    /// Set by an `exit` event from the bridge (e.g. the `/exit` command). The
    /// main loop checks it and shuts down cleanly.
    pub should_quit: bool,
    pub completions: Vec<CompletionItem>,
    pub completion_idx: usize,
    /// The transcript search box's query, or `None` when it is closed.
    pub search: Option<String>,
    /// The highlighted hit of the transcript search.
    pub search_sel: usize,
    /// A message the next draw should scroll to. A request instead of a scroll
    /// value: only the draw knows the width and height the rows were laid out
    /// at, so the offset cannot be computed where the search box is.
    pub jump_to: std::cell::Cell<Option<usize>>,
    /// The command palette's query, or `None` when it is closed.
    ///
    /// The `/` popup only matches a command NAME from its start, so reaching
    /// `/queue` means remembering the word "queue". Here the same list is
    /// filtered by name OR by the command's own description, so «очередь»
    /// finds it too.
    pub palette: Option<String>,
    /// The highlighted row of the palette.
    pub palette_idx: usize,
    pub show_completions: bool,
    pub file_completions: Vec<String>,
    pub file_completion_idx: usize,
    pub show_file_completions: bool,
    /// Set while Tab is cycling through suggestions: the text the user had typed
    /// before the first Tab. The popup keeps listing what matches *that*, not the
    /// suggestion that is previewed in the input, so Tab can go on cycling.
    pub completion_cycle: Option<CompletionCycle>,
    pub saved_draft: Option<String>,
    /// Emacs-style kill ring. Consecutive kills with the same `unit` are
    /// concatenated, so Ctrl+K twice then Ctrl+Y restores both.
    pub kill_ring: Vec<String>,
    /// `unit` of the most recent kill, for append semantics.
    pub last_kill_unit: Option<&'static str>,
    /// Set by `yank` so a following `yank_pop` can replace the insertion.
    pub yanked: Option<String>,
    pub undo_stack: Vec<(String, usize)>,
    /// The level cycle offered by the bridge, used by `cycle_thinking_level`.
    pub thinking_levels: Vec<String>,
    /// Set when a level change could not be applied, shown as a notice.
    pub thinking_error: Option<String>,
    /// Anchor of a Shift-arrow selection in char indices.
    pub sel_anchor: Option<usize>,
    /// Mirror of the CLI's `show_tool_results` setting.
    pub show_tool_results: bool,
    /// False while the window is unfocused, so stray keystrokes are ignored.
    pub focused: bool,
    /// Name of the interactive tool currently running, if any.
    pub interactive_running: Option<String>,
    /// Incremental reverse history search (Ctrl+R) state.
    pub search_active: bool,
    pub search_query: String,
    pub search_idx: Option<usize>,
    pub search_saved: Option<String>,
    pub tick: u64,
    pub spinner_frames: [&'static str; 10],
    /// Index into `messages` of the collapsible block the user is working with:
    /// an assistant reasoning accordion or a tool card. `None` when the
    /// transcript holds nothing collapsible.
    pub focus_idx: Option<usize>,
    /// True once the user has moved the block focus themselves. While it is
    /// false the selection follows newly arrived blocks, so Tab acts on the
    /// latest reply; once pinned it stays where the user put it, so several
    /// blocks can be opened independently.
    pub focus_pinned: bool,
    /// Renders static blocks: the Python bridge in production, a small Rust
    /// approximation when none is attached (tests) or when a render fails.
    pub renderer: Box<dyn BlockRenderer>,
    /// Theme and display settings handed over by the bridge.
    pub ui: UiConfig,
    /// Rendered blocks, keyed by position and validated by a content fingerprint.
    pub view_cache: RefCell<crate::view::ViewCache>,
    /// The first render failure not yet reported to the user.
    pub render_error: RefCell<Option<String>>,
    /// When the running turn began; `None` while idle. Drives the `(0:08)` timers.
    pub turn_started: Option<Instant>,
    /// Start of the current live phase (reasoning, generating, a tool).
    pub phase_started: Instant,
    /// How fast the model is generating, timed from when its output arrived.
    pub speed: SpeedMeter,
    /// Something visible changed since the last frame was drawn.
    pub dirty: Cell<bool>,
    /// Pins the spinner to one frame instead of following the clock, so a frame
    /// can be compared against the REPL's (the tests set it).
    pub spinner_frame: Cell<Option<usize>>,
    /// A selection made with the mouse in the transcript. Both ends are places in
    /// the conversation, not screen cells, so scrolling does not disturb it.
    pub mouse_sel: Option<MouseSelection>,
    /// The mouse button is down and the selection is still being dragged.
    pub selecting: bool,
    /// Where the pointer last was during the drag, in screen cells.
    pub last_drag: Option<(u16, u16)>,
    /// The screen row the drag began on.
    pub press_row: Option<u16>,
    /// The pointer is held above (-1) or below (1) the chat: it scrolls on its own.
    pub drag_edge: Option<i8>,
    /// The last press, to tell a double or triple click from three single ones.
    pub last_click: Option<(Instant, u16, u16, u8)>,
    /// When the chat last scrolled on its own during a drag (paces the scrolling).
    pub last_edge_scroll: Option<Instant>,
    /// The last wheel notch: when, which way, and how many notches in a row.
    pub last_wheel: Option<(Instant, bool, u8)>,
    /// What the rows last drawn in the transcript are, for selecting and copying.
    pub view_text: RefCell<ViewText>,
    /// The prompt's box as last drawn: the mouse needs it to place the caret.
    pub input_geom: Cell<InputGeom>,
    /// A press inside the prompt is dragging a selection through the draft.
    pub input_selecting: bool,
}

/// The transcript rows as last drawn: their text and where each one comes from.
#[derive(Debug, Default, Clone)]
pub struct ViewText {
    /// Screen row of the first transcript row.
    pub top: u16,
    pub rows: Vec<String>,
    /// For each row, the message it belongs to and its index inside that message.
    pub anchors: Vec<(usize, usize)>,
    /// For each row, the columns that are text (the rest is rail, margin, padding).
    pub cols: Vec<crate::view::Cols>,
    /// Columns the transcript was laid out at, and how many rows the chat area has.
    pub width: u16,
    pub view_h: u16,
}

impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod output_tests {
    use super::*;
    use std::collections::HashMap;
    use crate::events::ArgentEvent;

    fn running_tool() -> MessageItem {
        MessageItem::Tool {
            name: "run_command".to_string(),
            args: HashMap::new(),
            result: None,
            duration_secs: None,
            expanded: false,
            is_running: true,
        }
    }

    #[test]
    fn output_fragments_join_until_a_newline_ends_the_line() {
        // The REPL prints a command's output write by write with `end=""`; a write
        // that starts mid-line has to land on the row the previous one left open.
        let mut app = App::new();
        app.push_output(" M".to_string());
        app.push_output(" .github/ci.yml\n".to_string());
        assert_eq!(app.messages.len(), 1);
        match &app.messages[0] {
            MessageItem::Output(text) => assert_eq!(text, " M .github/ci.yml\n"),
            _ => panic!("expected one joined output item"),
        }
        // A finished line takes the next fragment with it.
        app.push_output(" M .gitignore\n".to_string());
        assert_eq!(app.messages.len(), 2);
    }

    #[test]
    fn output_lands_before_the_tool_that_is_still_running() {
        let mut app = App::new();
        app.messages.push(running_tool());
        app.push_output("first\n".to_string());
        app.push_output("second\n".to_string());
        assert_eq!(app.messages.len(), 3);
        assert!(matches!(app.messages[0], MessageItem::Output(_)));
        assert!(matches!(app.messages[1], MessageItem::Output(_)));
        // The placeholder stays last, so the result still lands under its output.
        assert!(matches!(app.messages[2], MessageItem::Tool { is_running: true, .. }));
    }

    #[test]
    fn a_turn_started_by_the_bridge_makes_the_ui_busy() {
        // Vibe's auto-turn and a fired watch start in the bridge, not in the TUI.
        // Without the event the interface stayed idle, so Ctrl+C armed the exit
        // instead of stopping the model the person was trying to stop.
        let mut app = App::new();
        assert!(!app.is_busy);

        app.handle_event(ArgentEvent::TurnStart);

        assert!(app.is_busy);
        assert!(app.turn_started.is_some());
        assert!(!app.is_cancelling);

        app.handle_event(ArgentEvent::Cancelling);
        assert!(app.is_cancelling);

        app.handle_event(ArgentEvent::Done);
        assert!(!app.is_busy);
        assert!(!app.is_cancelling);
        assert!(app.turn_started.is_none());
    }
}
