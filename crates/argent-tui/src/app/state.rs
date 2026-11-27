use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::time::Instant;
use crate::events::HistoryItem;
use crate::renderer::FallbackRenderer;
use crate::speed::SpeedMeter;
use crate::theme::UiConfig;
use super::*;

impl App {
    pub fn new() -> Self {
        Self {
            renderer: Box::new(FallbackRenderer),
            ui: UiConfig::default(),
            view_cache: RefCell::new(crate::view::ViewCache::default()),
            render_error: RefCell::new(None),
            turn_started: None,
            phase_started: Instant::now(),
            speed: SpeedMeter::new(),
            dirty: Cell::new(true),
            spinner_frame: Cell::new(None),
            mouse_sel: None,
            selecting: false,
            last_drag: None,
            press_row: None,
            drag_edge: None,
            last_click: None,
            last_edge_scroll: None,
            last_wheel: None,
            view_text: RefCell::new(ViewText::default()),
            input_geom: Cell::new(InputGeom::default()),
            input_selecting: false,
            status: AppStatus::default(),
            messages: Vec::new(),
            input: String::new(),
            cursor_pos: 0,
            input_history: Vec::new(),
            history_idx: None,
            saved_draft: None,
            kill_ring: Vec::new(),
            last_kill_unit: None,
            yanked: None,
            undo_stack: Vec::new(),
            search_active: false,
            search_query: String::new(),
            search_idx: None,
            search_saved: None,
            thinking_levels: vec![
                "off".into(),
                "auto".into(),
                "low".into(),
                "medium".into(),
                "high".into(),
                "xhigh".into(),
            ],
            thinking_error: None,
            sel_anchor: None,
            show_tool_results: false,
            focused: true,
            interactive_running: None,
            active_approval: None,
            active_select: None,
            active_model_studio: None,
            active_thinking_studio: None,
            side_panel_open: true,
            side_panel_tab: 0,
            side_panel_inline: false,
            side_changes: Vec::new(),
            side_changes_scroll: 0,
            side_changes_hover: std::cell::Cell::new(None),
            side_diff_file: String::new(),
            side_diff_lines: Vec::new(),
            side_diff_scroll: 0,
            side_diff_hover: std::cell::Cell::new(None),
            side_extensions: super::types::ExtensionsState::default(),
            side_ext_subtab: 0,
            side_ext_scroll: 0,
            side_ext_hover: std::cell::Cell::new(None),
            pending_ext_delete: None,
            side_sessions: super::types::SideSessionsState::default(),
            side_sessions_here_open: true,
            side_sessions_other_open: false,
            side_sessions_scroll: 0,
            side_sessions_hover: std::cell::Cell::new(None),
            pending_session_switch: None,
            is_busy: false,
            is_command_in_flight: false,
            is_cancelling: false,
            start_queued_now: false,
            message_queue: Vec::new(),
            queue_scroll: 0,
            queue_hover: std::cell::Cell::new(None),
            queue_error_seen: None,
            turn_had_error: false,
            reject_streak: 0,
            scroll_offset: 0,
            max_scroll: std::cell::Cell::new(0),
            scroll_used: std::cell::Cell::new(None),
            scroll_anchor: std::cell::Cell::new(None),
            overscroll: 0,
            todos_folded: false,
            todos_sub: Vec::new(),
            todos_sub_open: Vec::new(),
            todos_scroll: 0,
            todos_scroll_bounds: std::cell::Cell::new((0, 0)),
            todos_hover: std::cell::Cell::new(None),
            todos_sub_rows: std::cell::RefCell::new(Vec::new()),
            input_scroll: 0,
            todos_done_expanded: false,
            bg_folded: true,
            bg_done_folded: true,
            bg_view: None,
        pending_stop: None,
            bg_view_bounds: std::cell::Cell::new((80, 20)),
            bg_view_refresh: std::cell::Cell::new(None),
            sub_folded: true,
            sub_view: None,
            pending_sub_stop: None,
            sub_view_bounds: std::cell::Cell::new((80, 20)),
            sub_view_refresh: std::cell::Cell::new(None),
            fold_groups: std::collections::BTreeMap::new(),
            fold_open: std::collections::HashSet::new(),
            compact_view: true,
            card_scroll: std::collections::HashMap::new(),
            card_max: std::cell::RefCell::new(std::collections::HashMap::new()),
            card_rects: std::cell::RefCell::new(Vec::new()),
            live_thought_scroll: 0,
            live_thought_max: std::cell::Cell::new(0),
            live_thought_folded: false,
            inline_view_active: std::cell::Cell::new(false),
            previews: std::collections::HashMap::new(),
            preview_seq: 0,
            attachments: Vec::new(),
            queue_edit: None,
            image_view: None,
            auto_scroll: true,
            should_quit: false,
            completions: Vec::new(),
            completion_idx: 0,
            palette: None,
            palette_idx: 0,
            search: None,
            search_sel: 0,
            jump_to: std::cell::Cell::new(None),
            show_completions: false,
            file_completions: Vec::new(),
            file_completion_idx: 0,
            show_file_completions: false,
            completion_cycle: None,
            tick: 0,
            focus_idx: None,
            focus_pinned: false,
            spinner_frames: ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"],
            clickable_regions: std::cell::RefCell::new(Vec::new()),
            hover_regions: std::cell::RefCell::new(Vec::new()),
            mouse_pos: None,
            mouse_capture_enabled: false,
        }
    }

    pub fn register_clickable(&self, x: u16, y: u16, width: u16, height: u16, action: ClickAction) {
        if width > 0 && height > 0 {
            self.clickable_regions.borrow_mut().push(ClickableRegion {
                x,
                y,
                width,
                height,
                action,
            });
        }
    }

    /// A rectangle that shows `text` in a tooltip on hover.
    pub fn register_hover(&self, x: u16, y: u16, width: u16, height: u16, text: impl Into<String>) {
        if width > 0 && height > 0 {
            self.hover_regions.borrow_mut().push(HoverRegion {
                x,
                y,
                width,
                height,
                text: text.into(),
            });
        }
    }

    pub fn clear_hoverables(&self) {
        self.hover_regions.borrow_mut().clear();
    }

    /// The hint under the pointer: an explicit hover region wins over a clickable
    /// control's generic hint.
    pub fn hover_text_at(&self, col: u16, row: u16) -> Option<String> {
        for r in self.hover_regions.borrow().iter().rev() {
            if col >= r.x
                && col < r.x.saturating_add(r.width)
                && row >= r.y
                && row < r.y.saturating_add(r.height)
            {
                return Some(r.text.clone());
            }
        }
        self.get_clicked_action(col, row)
            .and_then(|a| a.hint().map(str::to_string))
    }

    /// The pointer moved; the tooltip (and any hover highlight) follows.
    pub fn set_mouse_pos(&mut self, col: u16, row: u16) {
        if self.mouse_pos != Some((col, row)) {
            self.mouse_pos = Some((col, row));
            self.dirty.set(true);
        }
    }

    /// An input event arrived, which is itself proof that this window has focus.
    ///
    /// Keys and clicks cannot reach this process while another window owns the
    /// keyboard, so a lost `FocusGained` (a minimize, a window switch, a terminal that
    /// never sends the event) must not be able to leave `focused` false forever: that
    /// state dropped every keystroke and made the whole interface look frozen.
    pub fn note_input(&mut self) {
        if !self.focused {
            self.focused = true;
            self.dirty.set(true);
        }
    }

    /// Forget where the pointer was.
    ///
    /// After the window loses focus or changes size, the last known position refers to
    /// a layout that no longer exists (or to a pointer that is no longer reported). The
    /// hover hint is drawn from it, and a stale one hangs over the chat forever — the
    /// symptom a person describes as "the tooltip got stuck".
    pub fn forget_pointer(&mut self) {
        if self.mouse_pos.take().is_some() {
            self.dirty.set(true);
        }
    }

    /// Leave the answer to a question in the transcript.
    ///
    /// The modal is the only place the question and the answer ever appeared: closing
    /// it left nothing behind, so there was no way to look back and see what had been
    /// picked.
    pub fn note_answer(&mut self, chosen: &str) {
        let text = if chosen.trim().is_empty() {
            "Ответ: (без выбора)".to_string()
        } else {
            format!("Ответ: {chosen}")
        };
        self.push_static(MessageItem::Notice(text));
        self.dirty.set(true);
    }

    pub fn clear_clickables(&self) {
        self.clickable_regions.borrow_mut().clear();
    }

    pub fn get_clicked_action(&self, col: u16, row: u16) -> Option<ClickAction> {
        let regions = self.clickable_regions.borrow();
        for r in regions.iter().rev() {
            if col >= r.x
                && col < r.x.saturating_add(r.width)
                && row >= r.y
                && row < r.y.saturating_add(r.height)
            {
                return Some(r.action.clone());
            }
        }
        None
    }

    pub fn toggle_block_by_idx(&mut self, idx: usize) -> bool {
        if idx >= self.messages.len() {
            return false;
        }
        match &mut self.messages[idx] {
            MessageItem::Assistant { thinking, thinking_expanded, .. } if !thinking.is_empty() => {
                *thinking_expanded = !*thinking_expanded;
                self.focus_idx = Some(idx);
                self.focus_pinned = true;
                true
            }
            MessageItem::Tool { expanded, .. } => {
                *expanded = !*expanded;
                self.focus_idx = Some(idx);
                self.focus_pinned = true;
                true
            }
            // A file change is often longer than 25 rows, and the tail is exactly
            // what a person wants when reviewing. Folded it is a glance; a click
            // shows every line.
            MessageItem::Diff { expanded, .. } => {
                *expanded = !*expanded;
                self.focus_idx = Some(idx);
                self.focus_pinned = true;
                true
            }
            MessageItem::Rethink { expanded, text, .. } if !text.is_empty() => {
                *expanded = !*expanded;
                self.focus_idx = Some(idx);
                self.focus_pinned = true;
                true
            }
            // The turn summary: one folded row that opens into the REPL's breakdown.
            MessageItem::Snapshot { expanded, .. } => {
                *expanded = !*expanded;
                true
            }
            _ => false,
        }
    }

    pub fn current_spinner(&self) -> &'static str {
        self.spinner_frames[(self.tick as usize / 2) % self.spinner_frames.len()]
    }

    /// The card a fresh picture belongs to: the newest image tool's.
    pub(super) fn last_image_card(&self) -> Option<usize> {
        self.messages.iter().rposition(|m| match m {
            MessageItem::Tool { name, .. } => matches!(
                name.as_str(),
                "view_image" | "capture_desktop_window" | "capture_desktop_screen" | "get_clipboard_image"
            ),
            _ => false,
        })
    }

    pub fn update_status(&mut self, state: HashMap<String, String>) {
        // A different model counts tokens differently: what the speed meter learned
        // from the old one's token counts no longer applies.
        let changed = |new: Option<&String>, old: &str| new.is_some_and(|n| n != old && !old.is_empty());
        if changed(state.get("model"), &self.status.model) || changed(state.get("provider"), &self.status.provider) {
            self.speed.forget_calibration();
        }
        if let Some(m) = state.get("model") { self.status.model = m.clone(); }
        if let Some(p) = state.get("provider") { self.status.provider = p.clone(); }
        if let Some(t) = state.get("tier") { self.status.tier = t.clone(); }
        if let Some(c) = state.get("cwd") { self.status.cwd = c.clone(); }
        if let Some(v) = state.get("vibe") {
            let v_lower = v.trim().to_lowercase();
            self.status.vibe = v_lower == "true" || v_lower == "1";
        }
        if let Some(raw) = state.get("todos") {
            let todos = parse_todos(raw);
            if todos != self.status.todos {
                self.status.todos = todos;
                // A new plan starts at its top: a scroll position left over from the
                // previous one would open the panel in the middle of an empty list.
                self.todos_scroll = 0;
            }
        }
        if let Some(raw) = state.get("todos_sub") {
            let subs = parse_sub_todos(raw);
            if subs != self.status.todos_sub {
                self.status.todos_sub = subs;
                self.todos_sub_open.resize(self.status.todos_sub.len(), false);
            }
        }
        if let Some(raw) = state.get("background") {
            let tasks = parse_background(raw);
            if tasks != self.status.background {
                self.status.background = tasks;
            }
        }
        if let Some(raw) = state.get("subagents") {
            let runs = parse_subagents(raw);
            if runs != self.status.subagents {
                self.status.subagents = runs;
                self.dirty.set(true);
            }
        }
        if let Some(n) = state.get("background_done") {
            if let Ok(val) = n.trim().parse::<usize>() {
                self.status.background_done = val;
            }
        }
        if let Some(raw) = state.get("background_finished") {
            let done = parse_background_done(raw);
            if done != self.status.bg_done {
                self.status.bg_done = done;
            }
        }
        if let Some(raw) = state.get("image_preview") {
            if let Some(p) = parse_image_preview(raw) {
                // The same payload arrives on every poll: only a new one is news,
                // and it belongs to the newest image-tool card.
                if p.seq > self.preview_seq {
                    self.preview_seq = p.seq;
                    if let Some(idx) = self.last_image_card() {
                        self.previews.insert(idx, p);
                    }
                }
            }
        }
        if let Some(raw) = state.get("pending_images") {
            let items = parse_attachments(raw);
            if items != self.attachments {
                self.attachments = items;
                self.dirty.set(true);
            }
        }
        if let Some(v) = state.get("can_rewind") {
            let v = v.trim().to_lowercase();
            self.status.can_rewind = v == "true" || v == "1";
        }
        if let Some(tc) = state.get("turn_counter") {
            if let Ok(val) = tc.parse::<usize>() { self.status.turn_counter = val; }
        }
        if let Some(tok) = state.get("ctx_tokens") {
            if let Ok(val) = tok.parse::<usize>() { self.status.ctx_tokens = val; }
        }
        if let Some(m) = state.get("ctx_max") {
            if let Ok(val) = m.parse::<usize>() { self.status.ctx_max = val; }
        }
        if let Some(pct) = state.get("ctx_percent") {
            if let Ok(val) = pct.parse::<f64>() { self.status.ctx_percent = val; }
        }
        if let Some(lvl) = state.get("thinking_level") {
            let lvl = lvl.trim();
            if !lvl.is_empty() { self.status.thinking_level = lvl.to_string(); }
        }
        if let Some(m) = state.get("snapshot_mode") {
            let m = m.trim();
            if !m.is_empty() { self.status.snapshot_mode = m.to_string(); }
        }
        if let Some(l) = state.get("thinking_label") {
            self.status.thinking_label = l.trim().to_string();
        }
        if let Some(m) = state.get("mode") {
            let m = m.trim();
            if !m.is_empty() {
                self.status.mode = m.to_string();
            }
        }
        if let Some(oe) = state.get("orchestrator_enabled") {
            self.status.orchestrator_enabled = oe.trim().eq_ignore_ascii_case("true") || oe.trim() == "1";
        }
        if let Some(s) = state.get("session_summary") {
            self.status.session_summary = s.trim().to_string();
        }
        if let Some(s) = state.get("last_spend") {
            self.status.last_spend = s.trim().to_string();
        }
        if let Some(s) = state.get("spend_breakdown") {
            self.status.spend_breakdown = s.trim().to_string();
        }
        if let Some(s) = state.get("inert_label") {
            self.status.inert_label = s.trim().to_string();
        }
        if let Some(s) = state.get("ctx_breakdown") {
            self.status.ctx_breakdown = s.trim().to_string();
        }
        let usage_keys = ["session_prompt", "session_completion", "session_cost", "session_requests"];
        for (i, key) in usage_keys.iter().enumerate() {
            if let Some(v) = state.get(*key) {
                if let Ok(f) = v.parse::<f64>() {
                    match i {
                        0 => self.status.session_prompt = f,
                        1 => self.status.session_completion = f,
                        2 => self.status.session_cost = f,
                        _ => self.status.session_requests = f as usize,
                    }
                }
            }
        }
    }

    /// Record that a turn is in flight; the first sign of life starts its timer.
    pub(super) fn begin_turn_if_idle(&mut self) {
        if self.turn_started.is_none() {
            let now = Instant::now();
            self.turn_started = Some(now);
            self.phase_started = now;
        }
    }

    /// `messages.insert` that keeps the scroll anchor on the same message.
    pub(super) fn insert_message(&mut self, at: usize, item: MessageItem) {
        if let Some(mut a) = self.scroll_anchor.get() {
            if a.item >= at {
                a.item += 1;
                self.scroll_anchor.set(Some(a));
            }
        }
        self.messages.insert(at, item);
    }

    /// `messages.retain(|m| !gone(m))` that keeps the scroll anchor on the same
    /// message, or drops it when that message is the one removed.
    /// Is message `idx` hidden inside a folded turn-process?
    pub fn fold_hides(&self, idx: usize) -> bool {
        match self.fold_groups.range(..=idx).next_back() {
            Some((start, group)) => idx > *start && idx < group.end && !self.fold_open.contains(start),
            None => false,
        }
    }

    /// The group that starts at `idx` and is closed: its row becomes the summary.
    pub fn fold_at(&self, idx: usize) -> Option<&FoldGroup> {
        self.fold_groups.get(&idx).filter(|_| !self.fold_open.contains(&idx))
    }

    /// Fold the work of EVERY finished turn into one line per turn.
    ///
    /// The unit is the turn, and it is the whole of it: a turn that thought, then ran
    /// three tools, then said "проверяю ещё раз", then ran two more, reads as ONE line
    /// with the answer right under it. Not a line per run of tools, not a line per
    /// block — the person asked for "all the steps" as one thing.
    ///
    /// Everything before the answer goes in: the reasoning, the progress notes, the
    /// cards, their output, the diffs, a failed call (the line names failures in yellow,
    /// so the fold does not hide a red step without saying so). What stays out: the
    /// answer itself, the question, and whatever came AFTER the last text — that is an
    /// open auto-run, not part of "everything before the answer".
    ///
    /// Every turn is folded, not just the newest one: a history where only the last
    /// turn is compact reads as a wall of individual blocks.
    pub fn fold_finished_turn(&mut self) {
        if !self.compact_view || self.messages.is_empty() {
            return;
        }
        // Groups are keyed by message index, so they are rebuilt whole: a key left over
        // from a previous pass would hide the wrong rows.
        self.fold_groups.clear();

        // A turn is what the person asked for. Output with no question above it — a
        // command's own printout, `/help`, a background job — is not a turn and has no
        // answer, so there is nothing to fold.
        let starts: Vec<usize> = self
            .messages
            .iter()
            .enumerate()
            .filter(|(_, m)| matches!(m, MessageItem::User(_)))
            .map(|(i, _)| i + 1)
            .collect();
        if starts.is_empty() {
            return;
        }
        let ends: Vec<usize> = starts
            .iter()
            .skip(1)
            .copied()
            .chain(std::iter::once(self.messages.len()))
            .collect();

        let newest = starts.len() - 1;
        for (n, (&from, &to)) in starts.iter().zip(ends.iter()).enumerate() {
            if to <= from {
                continue;
            }
            // A wait_heartbeat pause ends a phase once the assistant has reported to the
            // user; when the wakeup arrives later, keep that pre-sleep answer visible
            // instead of folding it into the post-wakeup steps.
            let mut phase_start = from;
            let mut saw_heartbeat = false;
            let mut last_answer: Option<usize> = None;

            for i in from..to {
                match &self.messages[i] {
                    MessageItem::Tool { name, .. } if name == "wait_heartbeat" => {
                        saw_heartbeat = true;
                    }
                    MessageItem::Notice(text)
                        if text.starts_with("[System: автоход")
                            || text.starts_with("[Heartbeat") =>
                    {
                        if let Some(ans) = last_answer {
                            if ans > phase_start {
                                self.fold_groups.insert(phase_start, FoldGroup { end: ans });
                            }
                            phase_start = ans + 1;
                            last_answer = None;
                        }
                        saw_heartbeat = false;
                    }
                    MessageItem::Assistant { content, .. } if !content.trim().is_empty() => {
                        if saw_heartbeat {
                            if let Some(ans) = last_answer {
                                if ans > phase_start {
                                    self.fold_groups.insert(phase_start, FoldGroup { end: ans });
                                }
                                phase_start = ans + 1;
                                saw_heartbeat = false;
                            }
                        }
                        last_answer = Some(i);
                    }
                    _ => {
                        if saw_heartbeat {
                            if let Some(ans) = last_answer {
                                if ans > phase_start {
                                    self.fold_groups.insert(phase_start, FoldGroup { end: ans });
                                }
                                phase_start = ans + 1;
                                last_answer = None;
                                saw_heartbeat = false;
                            }
                        }
                    }
                }
            }

            // A running turn is not a finished one: folding it would hide the output
            // the person is watching arrive.
            if n == newest && self.is_busy {
                continue;
            }
            let answer = self.messages[phase_start..to]
                .iter()
                .rposition(|m| matches!(m, MessageItem::Assistant { content, .. } if !content.trim().is_empty()))
                .map(|i| phase_start + i);
            // No text of its own — it ended on a question, an error or a tool call. There
            // is no "before the final answer" of such a turn, so it stays as it is.
            let Some(answer) = answer else { continue };
            if answer > phase_start {
                self.fold_groups.insert(phase_start, FoldGroup { end: answer });
            }
        }

        // A turn the person opened stays open while the other turns re-fold.
        let groups: Vec<usize> = self.fold_groups.keys().copied().collect();
        self.fold_open.retain(|at| groups.contains(at));
    }

    /// A click on the summary line: show the work, or hide it again.
    pub fn toggle_fold(&mut self, idx: usize) {
        if !self.fold_groups.contains_key(&idx) {
            return;
        }
        if !self.fold_open.remove(&idx) {
            self.fold_open.insert(idx);
        }
        self.dirty.set(true);
    }

    /// Forget every group: the message indices they are keyed by may have moved.
    pub fn fold_clear(&mut self) {
        if !self.fold_groups.is_empty() {
            self.fold_groups.clear();
            self.fold_open.clear();
        }
    }

    pub(super) fn drop_messages(&mut self, gone: impl Fn(&MessageItem) -> bool) {
        if let Some(mut a) = self.scroll_anchor.get() {
            let mut before = 0;
            let mut anchor_gone = false;
            for (i, m) in self.messages.iter().enumerate() {
                if gone(m) {
                    if i < a.item {
                        before += 1;
                    } else if i == a.item {
                        anchor_gone = true;
                    }
                }
            }
            if anchor_gone {
                self.scroll_anchor.set(None);
            } else if before > 0 {
                a.item -= before;
                self.scroll_anchor.set(Some(a));
            }
        }
        let before = self.messages.len();
        self.messages.retain(|m| !gone(m));
        // Only a real removal moves the indices a folded group is keyed by. Clearing them on
        // every pass would make each new turn forget the folds of the previous ones.
        if self.messages.len() != before {
            self.fold_clear();
        }
    }

    /// The message the "back to here" button sits under: the newest one the person sent
    /// to the agent. A `/command` or `!shell` line is not part of the conversation the
    /// agent can be returned to. None while a turn runs, a question is open, or the
    /// bridge reports nothing to go back to.
    pub fn rewind_target(&self) -> Option<usize> {
        if !self.status.can_rewind
            || self.is_busy
            || self.is_command_in_flight
            || self.active_approval.is_some()
            || self.active_select.is_some()
            || self.active_model_studio.is_some()
        {
            return None;
        }
        self.messages.iter().rposition(|m| match m {
            MessageItem::User(t) => {
                let t = t.trim_start();
                !t.starts_with('/') && !t.starts_with('!')
            }
            _ => false,
        })
    }

    /// The bridge went back to before the person's last message: forget that message
    /// and everything after it, and hand its text back in the prompt to edit or resend.
    pub fn apply_rewind(&mut self, text: &str, detail: &str) {
        let at = self
            .messages
            .iter()
            .rposition(|m| matches!(m, MessageItem::User(t) if t == text))
            .or_else(|| {
                self.messages.iter().rposition(|m| {
                    matches!(m, MessageItem::User(t) if !t.trim_start().starts_with('/') && !t.trim_start().starts_with('!'))
                })
            });
        if let Some(at) = at {
            self.messages.truncate(at);
        }
        self.fold_clear();
        self.scroll_anchor.set(None);        self.view_cache.borrow_mut().clear();
        self.mouse_sel = None;
        self.selecting = false;
        self.clear_selection();
        self.status.can_rewind = false;

        self.record_undo();
        let draft = std::mem::take(&mut self.input);
        self.input = if draft.trim().is_empty() { text.to_string() } else { format!("{text}\n{draft}") };
        self.cursor_pos = text.chars().count();
        self.history_idx = None;
        let note = if detail.is_empty() {
            "↩ Вернулись к состоянию до сообщения.".to_string()
        } else {
            format!("↩ Вернулись к состоянию до сообщения. {detail}")
        };
        self.messages.push(MessageItem::Notice(note));
        self.auto_scroll = true;
        self.dirty.set(true);
    }

    /// A brand-new chat on the screen: no transcript, no folds, no queue, nothing
    /// left to go back to. `/clear`, `/reset` and `/new` are still dispatched to the
    /// bridge so the agent's own history is reset too; this is only the part the
    /// Python side cannot touch.
    pub fn clear_conversation(&mut self) {
        self.finish_streams();
        self.messages.clear();
        self.fold_clear();
        self.scroll_anchor.set(None);
        self.view_cache.borrow_mut().clear();
        self.mouse_sel = None;
        self.selecting = false;
        self.clear_selection();
        self.focus_idx = None;
        self.focus_pinned = false;
        self.message_queue.clear();
        self.queue_edit = None;
        self.queue_scroll = 0;
        self.status.can_rewind = false;
        self.scroll_offset = 0;
        self.overscroll = 0;
        self.auto_scroll = true;
        self.dirty.set(true);
    }

    /// Put a saved conversation back on the screen.
    ///
    /// The blocks are added as finished items. Nothing here touches the turn state (`is_busy`,
    /// the turn clock, the queue): a restored dialogue is history, not a turn in progress.
    pub fn apply_history(&mut self, items: Vec<HistoryItem>, replace: bool) {
        self.finish_streams();
        if replace {
            self.messages.clear();
            self.fold_clear();
            self.scroll_anchor.set(None);            self.view_cache.borrow_mut().clear();
            self.mouse_sel = None;
            self.selecting = false;
            self.clear_selection();
            self.focus_idx = None;
            self.focus_pinned = false;
        }
        for item in items {
            self.messages.push(match item {
                HistoryItem::User(text) => MessageItem::User(text),
                HistoryItem::Assistant { text, thinking } => MessageItem::assistant(text, thinking),
                HistoryItem::Tool { name, args, result } => MessageItem::Tool {
                    name,
                    args,
                    result: Some(result),
                    duration_secs: None,
                    expanded: false,
                    is_running: false,
                },
                HistoryItem::Note(text) => MessageItem::System(text),
            });
        }
        self.auto_scroll = true;
        self.scroll_offset = 0;
        // A restored dialogue is history: every turn in it is finished, so every turn in it
        // folds. Otherwise an old session opens as a wall of individual blocks.
        self.fold_finished_turn();
        self.dirty.set(true);
    }

    pub(super) fn pop_message(&mut self) {
        if let Some(a) = self.scroll_anchor.get() {
            if a.item + 1 >= self.messages.len() {
                self.scroll_anchor.set(None);
            }
        }
        self.messages.pop();
    }

    /// Append a line-like item (diff, notice, error, checkpoint).
    ///
    /// While a tool runs, the REPL shows only a transient spinner for it and
    /// prints its result when it FINISHES; anything printed in between lands above
    /// that result. The running tool's placeholder therefore stays last, so the
    /// final order matches.
    pub(super) fn push_static(&mut self, item: MessageItem) {
        if matches!(self.messages.last(), Some(MessageItem::Tool { is_running: true, .. })) {
            let at = self.messages.len() - 1;
            self.insert_message(at, item);
        } else {
            self.messages.push(item);
        }
    }

    /// Append a fragment of live console output, continuing the previous one when
    /// it did not end its line.
    ///
    /// The REPL prints a command's output as it arrives and tells the console to
    /// continue the line (`end=""`), so a write that starts mid-line has to land on
    /// that same row. Pushed as separate items, each fragment became its own
    /// paragraph: `git status --short` broke after its status letter, and every
    /// fragment lost the leading space that is part of the column layout.
    pub(super) fn push_output(&mut self, text: String) {
        if text.is_empty() {
            return;
        }
        // A running tool's placeholder stays last (see `push_static`), so the
        // fragment belongs just before it.
        let mut at = self.messages.len();
        while at > 0 && matches!(self.messages[at - 1], MessageItem::Tool { is_running: true, .. }) {
            at -= 1;
        }
        if at > 0 {
            if let MessageItem::Output(prev) = &mut self.messages[at - 1] {
                if !prev.ends_with('\n') {
                    prev.push_str(&text);
                    self.dirty.set(true);
                    return;
                }
            }
        }
        self.push_static(MessageItem::Output(text));
    }

    /// Close any reasoning/answer stream that is still open: commit the rest of
    /// the answer and freeze the reasoning timers. Idempotent.
    pub(super) fn finish_streams(&mut self) {
        for item in self.messages.iter_mut().rev() {
            match item {
                MessageItem::Assistant {
                    content,
                    is_streaming_thinking,
                    is_streaming_content,
                    thinking_expanded,
                    thinking_start,
                    thinking_duration,
                    stream,
                    ..
                } => {
                    if *is_streaming_thinking {
                        *is_streaming_thinking = false;
                        // The thought is over: a tool call or the answer follows.
                        // Folding it here is what keeps the transcript readable by
                        // default — an open chain of reasoning buries the very call
                        // it led to. A click on the block opens it again.
                        *thinking_expanded = false;
                        self.live_thought_scroll = 0;
                        self.live_thought_max.set(0);
                        self.live_thought_folded = false;
                        if let Some(start) = thinking_start {
                            *thinking_duration = Some(start.elapsed().as_secs_f64());
                        }
                    }
                    if *is_streaming_content {
                        stream.finalize(content);
                    }
                    *is_streaming_content = false;
                    break;
                }
                MessageItem::Rethink { is_streaming, start, duration, expanded, .. } if *is_streaming => {
                    *is_streaming = false;
                    // The second pass is reasoning too: it folds when it ends and
                    // opens on a click, exactly like the first one.
                    *expanded = false;
                    self.live_thought_scroll = 0;
                    self.live_thought_max.set(0);
                    self.live_thought_folded = false;
                    if let Some(s) = start {
                        *duration = Some(s.elapsed().as_secs_f64());
                    }
                    // A rethink sits between the answer and what follows; keep
                    // looking for the assistant block it belongs to.
                }
                MessageItem::Tool { .. } | MessageItem::User(_) => break,
                _ => {}
            }
        }
    }
}
