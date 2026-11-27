use std::time::Instant;
use super::*;

impl App {
    /// Ctrl+Home one screenful short of the top of a long chat.
    pub fn scroll_to_top(&mut self) {
        self.scroll_offset = usize::MAX;
        self.auto_scroll = false;
    }

    /// After a frame: bring `scroll_offset` back inside what the frame measured.
    pub fn sync_scroll(&mut self) {
        if let Some(used) = self.scroll_used.get() {
            // Only a chat that is scrolled back has an offset to take in: the frame
            // may have clamped it to what exists, or moved it to keep the text the
            // user is reading where it was while new output arrived below.
            if self.scroll_offset > 0 && self.scroll_offset != used {
                self.scroll_offset = used;
                // Pinned text that came to rest at the newest output: following again.
                if used == 0 {
                    self.auto_scroll = true;
                }
            }
        }
    }

    pub fn scroll_up(&mut self, amount: usize) {
        if amount == usize::MAX {
            self.overscroll = 0;
            return self.scroll_to_top();
        }
        // Empty space under the chat goes first: back to the newest, then up.
        let closed = amount.min(self.overscroll);
        self.overscroll -= closed;
        let amount = amount - closed;
        if amount == 0 {
            return;
        }
        self.scroll_offset = self.scroll_offset.saturating_add(amount);
        let max = self.max_scroll.get();
        if max > 0 && self.scroll_offset > max {
            self.scroll_offset = max;
        }
        self.auto_scroll = false;
    }

    /// Let the queue conditions that just became true go.
    ///
    /// A message keeps its slot; it simply stops waiting, and the normal "next
    /// message after the turn" path picks it up. Returns how many went free.
    pub fn release_queued(&mut self, trigger: QueueTrigger, detail: &str) -> usize {
        let detail_lc = detail.to_lowercase();
        let mut fired = 0;
        for m in self.message_queue.iter_mut() {
            let go = match (&m.condition, trigger) {
                (Some(QueueCondition::OnError { filter }), QueueTrigger::Error) => match filter {
                    Some(f) => detail_lc.contains(&f.to_lowercase()),
                    None => true,
                },
                (Some(QueueCondition::OnSuccess), QueueTrigger::Success) => true,
                (Some(QueueCondition::OnStuck), QueueTrigger::Stuck) => true,
                (Some(QueueCondition::At(at)), QueueTrigger::Timer) => Instant::now() >= *at,
                _ => false,
            };
            if go {
                m.condition = None;
                fired += 1;
            }
        }
        fired
    }

    /// A turn failed. Messages waiting for a failure go — unless the failure is the
    /// provider's empty balance: the turn they would start cannot run either, so
    /// "продолжай" against an account with no credit is noise, not recovery.
    pub fn fire_error_conditions(&mut self, error_text: &str) -> usize {
        if is_balance_error(error_text) {
            if self.queue_error_seen.as_deref() != Some(error_text) {
                self.queue_error_seen = Some(error_text.to_string());
                self.messages.push(MessageItem::Notice(
                    "Ошибка баланса у провайдера: сообщения «при ошибке» не отправлены — \
                     без средств они закончатся той же ошибкой. Проверьте счёт или смените \
                     модель (/model)."
                        .into(),
                ));
            }
            return 0;
        }
        self.queue_error_seen = None;
        self.release_queued(QueueTrigger::Error, error_text)
    }

    /// Time-based conditions and the stuck check. The event loop calls this a few
    /// times a second; it returns how many messages became ready.
    pub fn tick_queue(&mut self) -> usize {
        let mut fired = self.release_queued(QueueTrigger::Timer, "");
        if self.active_step_hangs() {
            fired += self.release_queued(QueueTrigger::Stuck, "");
        }
        fired
    }

    pub(super) fn active_step_hangs(&self) -> bool {
        const HANG_SECONDS: f64 = 600.0;
        self.status.todos.iter().any(|t| {
            t.is_active()
                && t.since
                    .map(|s| now_secs() - s >= HANG_SECONDS)
                    .unwrap_or(false)
        })
    }

    /// Open the window on one background task. The panel's row is one line; a
    /// build's output is hundreds, and watching it must not take the output away
    /// from the agent (that is what `read_background_command` does).
    pub fn open_bg_view(&mut self, pid: &str) {
        let mut view = BgView::placeholder(pid);
        if let Some(task) = self.status.background.iter().find(|t| t.pid == pid) {
            view.command = task.command.clone();
            view.status = "running".into();
            view.elapsed = task.elapsed;
        } else if let Some(done) = self.status.bg_done.iter().find(|t| t.pid == pid) {
            view.command = done.command.clone();
            view.status = "done".into();
            view.code = done.code;
            view.elapsed = done.secs;
        }
        self.bg_view = Some(view);
        self.bg_view_refresh.set(None);       // ask the bridge at once
    }

    pub fn close_bg_view(&mut self) {
        self.bg_view = None;
    }

    /// Take a refresh from the bridge. Where the person scrolled to is kept: a
    /// window that jumped back to the tail every half second could not be read.
    pub fn apply_bg_view(&mut self, raw: &str) {
        let Some(fresh) = parse_bg_view(raw) else { return };
        if let Some(view) = self.bg_view.as_mut() {
            if !fresh.pid.is_empty() && !view.pid.is_empty() && fresh.pid != view.pid {
                return;                        // an answer for another window
            }
            if !fresh.command.is_empty() {
                view.command = fresh.command;
            }
            view.status = fresh.status;
            view.elapsed = fresh.elapsed;
            view.code = fresh.code;
            view.output = fresh.output;
            view.error = fresh.error;
            if view.pid.is_empty() {
                view.pid = fresh.pid;
            }
        }
    }

    /// Rows back from the newest line: negative `delta` (wheel up) reads further
    /// back, positive returns toward the tail.
    pub fn bg_view_scroll(&mut self, delta: i32) {
        let (width, height) = self.bg_view_bounds.get();
        let Some(view) = self.bg_view.as_mut() else { return };
        let max = view.max_scroll(width, height);
        let next = if delta < 0 {
            view.scroll.saturating_add(delta.unsigned_abs() as usize)
        } else {
            view.scroll.saturating_sub(delta as usize)
        };
        view.scroll = next.min(max);
    }

    /// A page of the window (PgUp/PgDn): the wheel's notch is a row, a page is the
    /// whole height, so long output is crossed quickly.
    pub fn bg_view_page(&mut self, up: bool) {
        let (_, height) = self.bg_view_bounds.get();
        let step = height.saturating_sub(2).max(1) as i32;
        self.bg_view_scroll(if up { -step } else { step });
    }

    // ── the sub-agent window ─────────────────────────────────────────────────

    /// Open the window on one sub-agent. The list row is one line; a worker's
    /// dialogue is hundreds, and it belongs to that worker, not to the chat.
    pub fn open_sub_view(&mut self, id: u64) {
        let mut view = SubView { id, status: "opening".into(), ..Default::default() };
        if let Some(run) = self.status.subagents.iter().find(|r| r.id == id) {
            view.role = run.role.clone();
            view.task = run.task.clone();
            view.status = run.status.clone();
            view.elapsed = run.elapsed;
            view.model = run.model.clone();
        }
        self.sub_view = Some(view);
        self.sub_view_refresh.set(None);        // ask the bridge at once
        self.dirty.set(true);
    }

    pub fn close_sub_view(&mut self) {
        if self.sub_view.is_some() {
            self.sub_view = None;
            self.dirty.set(true);
        }
    }

    /// Fresh payload for the open window. Where the person scrolled to is kept: a
    /// window that jumped back to the tail every second could not be read.
    pub fn apply_sub_view(&mut self, raw: &str) {
        let Some(fresh) = parse_sub_view(raw) else { return };
        if let Some(view) = self.sub_view.as_mut() {
            if fresh.id != 0 && view.id != 0 && fresh.id != view.id {
                return;                        // an answer for another window
            }
            let keep = view.scroll;
            *view = fresh;
            view.scroll = keep;
            self.dirty.set(true);
        }
    }

    /// Rows back from the newest line (negative = further back).
    pub fn sub_view_scroll(&mut self, delta: i32) {
        let (width, height) = self.sub_view_bounds.get();
        let Some(view) = self.sub_view.as_mut() else { return };
        let max = view.max_scroll(width, height);
        let next = if delta < 0 {
            view.scroll.saturating_add(delta.unsigned_abs() as usize)
        } else {
            view.scroll.saturating_sub(delta as usize)
        };
        view.scroll = next.min(max);
        self.dirty.set(true);
    }

    pub fn sub_view_page(&mut self, up: bool) {
        let (_, height) = self.sub_view_bounds.get();
        let step = height.saturating_sub(2).max(1) as i32;
        self.sub_view_scroll(if up { -step } else { step });
    }

    /// True when the pointer (as last seen) is inside the rectangle.
    pub(super) fn pointer_in(&self, x: u16, y: u16, w: u16, h: u16) -> bool {
        match self.mouse_pos {
            Some((mx, my)) => {
                mx >= x && mx < x.saturating_add(w) && my >= y && my < y.saturating_add(h)
            }
            None => false,
        }
    }

    pub(super) fn pointer_in_input(&self) -> bool {
        let g = self.input_geom.get();
        if g.rows == 0 {
            return false;
        }
        self.pointer_in(g.left, g.top, g.avail as u16 + g.prefix, g.rows as u16)
    }

    /// The scrollable tool card under the pointer, if any. Unlike the panels, cards live
    /// inside the transcript: several can be on screen, so the rects of the last draw
    /// decide which one the wheel belongs to.
    pub(super) fn card_under_pointer(&self) -> Option<usize> {
        let (x, y) = self.mouse_pos?;
        self.card_rects
            .borrow()
            .iter()
            .rev()
            .find(|(cx, cy, cw, ch, _)| {
                x >= *cx && x < cx.saturating_add(*cw) && y >= *cy && y < cy.saturating_add(*ch)
            })
            .map(|(_, _, _, _, idx)| *idx)
    }

    /// Move the window inside one tool card. `max` is what the last draw measured.
    pub fn scroll_card(&mut self, idx: usize, delta: isize, max: usize) -> bool {
        let cur = self.card_scroll.get(&idx).copied().unwrap_or(0).min(max);
        let next = if delta < 0 {
            cur.saturating_sub(delta.unsigned_abs())
        } else {
            cur.saturating_add(delta as usize).min(max)
        };
        if next == cur {
            return false;
        }
        self.card_scroll.insert(idx, next);
        self.dirty.set(true);
        true
    }

    /// Page the focused tool card's window (PgUp/PgDn). `false` when the focus is not on
    /// a card with more output than fits, so the chat keeps the keys.
    pub fn page_focused_card(&mut self, up: bool) -> bool {
        let Some(idx) = self.focus_idx else { return false };
        let scrollable = matches!(
            self.messages.get(idx),
            Some(
                MessageItem::Tool { .. }
                    | MessageItem::Assistant { thinking_expanded: true, .. }
                    | MessageItem::Rethink { expanded: true, .. }
            )
        );
        if !scrollable {
            return false;
        }
        let max = self.card_max.borrow().get(&idx).copied().unwrap_or(0);
        if max == 0 {
            return false;
        }
        self.scroll_card(idx, if up { -10 } else { 10 }, max)
    }

    /// One notch of the mouse wheel: three rows, and more the longer the wheel keeps
    /// turning (notches less than 70 ms apart in the same direction build up to
    /// twelve), so a long history is crossed in a flick and a slow turn stays fine.
    ///
    /// Drop the live copy of a result that the finished card now carries.
    ///
    /// A running command prints as it goes; the bridge turns every chunk into an
    /// `output` event, and `tool_end` then delivers the same text as the call's result.
    /// `push_output` keeps those fragments just ABOVE the running card, which is why an
    /// untouched transcript shows the output first and a card saying "13 строк" below it.
    /// The fragments are removed only when they really are the result (whitespace aside):
    /// a truncated live tail is information, not a duplicate.
    pub(super) fn absorb_streamed_output(&mut self, name: &str, result: &str) {
        // Compare what the person SEES. The live rows still carry the colours the REPL
        // wrote (`\x1b[2m …`), while the result arrives cleaned by Python — the raw
        // bytes never match, and the same text looked different to the two sides.
        let want = squash(&crate::ansi::strip_ansi(result));
        if want.is_empty() {
            return;
        }
        let Some(card) = self.messages.iter().rposition(|m| {
            matches!(m, MessageItem::Tool { name: n, is_running: true, .. } if n == name)
        }) else {
            return;
        };
        let mut start = card;
        while start > 0 {
            match &self.messages[start - 1] {
                MessageItem::Output(_) => start -= 1,
                _ => break,
            }
        }
        if start == card {
            return;
        }
        // Take the block apart from its END, one row at a time. The items above the
        // running card are not all the command's output: the approval line (“✓
        // Авто-одобрено …”, “Чекпоинт хода позволит откатить”) lands there too, and
        // comparing the whole block with the result could never match — the output
        // stayed on the screen twice because of one line in front of it.
        //
        // Each row the result already carries is a duplicate of the card; the first
        // row it does not carry is the boundary, and everything from there up is left
        // alone. `run_command` wraps the child's bytes in “Exit code: N / OUTPUT:”, so
        // containment, not equality, is what “the card carries this row” means.
        let mut from = card;
        while from > start {
            let Some(MessageItem::Output(text)) = self.messages.get(from - 1) else { break };
            let piece = squash(&crate::ansi::strip_ansi(text));
            if !piece.is_empty() && !want.contains(&piece) {
                break;
            }
            from -= 1;
        }
        if from < card {
            // Nothing before `from` moves, so the grids of earlier turns stay valid.
            self.messages.drain(from..card);
            self.dirty.set(true);
        }
    }

    /// Turning down stops at the newest output. It never carries on into the empty
    /// space under it (`lower`): the prompt sits right under the chat, so that space
    /// pushes the input field up the screen, and a wheel is turned too freely to be
    /// allowed to move it. Only the scroll keys open that space on purpose.
    ///
    /// Over the checklist, the queue panel or the prompt, the wheel moves that
    /// panel's own window instead — a scroll that silently scrolls something else
    /// is worse than no scroll at all.
    pub fn wheel(&mut self, up: bool, now: Instant) {
        self.dirty.set(true);
        // An open background/sub-agent overlay is a modal window: it takes the wheel
        // before anything behind it does (unless rendered inline in the side panel).
        if !self.inline_view_active.get() {
            if self.bg_view.is_some() {
                self.bg_view_scroll(if up { -1 } else { 1 });
                return;
            }
            if self.sub_view.is_some() {
                self.sub_view_scroll(if up { -1 } else { 1 });
                return;
            }
        }
        // A tool card or live thought is a window on its own output: a wheel over it
        // moves the card while it has room, and spills over to the chat once it hits
        // its top or bottom boundary so a tall card never traps chat scrolling.
        if let Some(idx) = self.card_under_pointer() {
            if idx == self.messages.len() {
                let max = self.live_thought_max.get();
                if max > 0 {
                    let cur = self.live_thought_scroll.min(max);
                    let next = if up {
                        cur.saturating_add(3).min(max)
                    } else {
                        cur.saturating_sub(3)
                    };
                    if next != cur {
                        self.live_thought_scroll = next;
                        self.dirty.set(true);
                        return;
                    }
                }
            }
            let max = self.card_max.borrow().get(&idx).copied().unwrap_or(0);
            if max > 0 && self.scroll_card(idx, if up { -3 } else { 3 }, max) {
                return;
            }
        }
        // A panel with its own list takes the wheel when the pointer is over it:
        // scrolling the chat because the pointer happened to rest on the checklist
        // is what makes a scroll feel broken.
        if let Some((x, y, w, h, max_s)) = self.side_changes_hover.get() {
            if max_s > 0 && self.pointer_in(x, y, w, h) {
                self.side_changes_scroll = if up {
                    self.side_changes_scroll.saturating_sub(1)
                } else {
                    (self.side_changes_scroll + 1).min(max_s)
                };
                return;
            }
        }
        if let Some((x, y, w, h, max_s)) = self.side_diff_hover.get() {
            if max_s > 0 && self.pointer_in(x, y, w, h) {
                self.side_diff_scroll = if up {
                    self.side_diff_scroll.saturating_sub(3)
                } else {
                    (self.side_diff_scroll + 3).min(max_s)
                };
                return;
            }
        }
        if let Some((x, y, w, h, max_s)) = self.side_ext_hover.get() {
            if max_s > 0 && self.pointer_in(x, y, w, h) {
                self.side_ext_scroll = if up {
                    self.side_ext_scroll.saturating_sub(2)
                } else {
                    (self.side_ext_scroll + 2).min(max_s)
                };
                return;
            }
        }
        if let Some((x, y, w, h, max_s)) = self.side_sessions_hover.get() {
            if max_s > 0 && self.pointer_in(x, y, w, h) {
                self.side_sessions_scroll = if up {
                    self.side_sessions_scroll.saturating_sub(2)
                } else {
                    (self.side_sessions_scroll + 2).min(max_s)
                };
                return;
            }
        }
        if let Some((x, y, w, h)) = self.todos_hover.get() {
            let (back, fwd) = self.todos_scroll_bounds.get();
            if (back > 0 || fwd > 0) && self.pointer_in(x, y, w, h) {
                self.todos_scroll = if up {
                    (self.todos_scroll + 1).min(back)
                } else {
                    (self.todos_scroll - 1).max(-fwd)
                };
                return;
            }
        }
        if let Some((x, y, w, h)) = self.queue_hover.get() {
            let hidden = self.message_queue.len().saturating_sub(crate::ui::QUEUE_ROWS);
            if hidden > 0 && self.pointer_in(x, y, w, h) {
                self.queue_scroll = if up {
                    self.queue_scroll.saturating_sub(1)
                } else {
                    (self.queue_scroll + 1).min(hidden)
                };
                return;
            }
        }
        let peek_max = self.input_geom.get().base_skip;
        if peek_max > 0 && self.pointer_in_input() {
            self.input_scroll = if up {
                self.input_scroll.saturating_add(1).min(peek_max)
            } else {
                self.input_scroll.saturating_sub(1)
            };
            return;
        }
        // The wheel is on the chat: the prompt goes back to following its caret
        // instead of staying peeked back at the lines above it.
        self.input_scroll = 0;
        let streak = match self.last_wheel {
            Some((at, was_up, n))
                if was_up == up && now.checked_duration_since(at).is_some_and(|d| d <= WHEEL_STREAK_GAP) =>
            {
                (n + 1).min(9)
            }
            _ => 0,
        };
        self.last_wheel = Some((now, up, streak));
        let step = 3 + streak as usize;
        if up {
            self.scroll_up(step);
        } else {
            self.scroll_down(step);
        }
    }

    /// Scroll toward the newest output, stopping at it. With `usize::MAX` this is
    /// "jump to the newest" (Ctrl+End), which also closes any empty space opened
    /// below the chat by `lower`.
    pub fn scroll_down(&mut self, amount: usize) {
        let max = self.max_scroll.get();
        if max > 0 && self.scroll_offset > max {
            self.scroll_offset = max;
        }
        self.scroll_offset = self.scroll_offset.saturating_sub(amount);
        if self.scroll_offset == 0 {
            self.auto_scroll = true;
            if amount == usize::MAX {
                self.overscroll = 0;
            }
        }
    }

    /// Scroll down and, once the newest output is reached, carry on into empty
    /// space under it — as a console lets you scroll below the last line. The chat
    /// then ends part-way up the screen with a gap above the prompt (at most half
    /// the chat's height). Scrolling up closes the gap first, and anything new
    /// (output, a sent message) closes it at once.
    pub fn lower(&mut self, amount: usize) {
        let before = self.scroll_offset;
        self.scroll_down(amount);
        let used = before - self.scroll_offset.min(before);
        if self.scroll_offset == 0 {
            self.overscroll = self.overscroll.saturating_add(amount.saturating_sub(used)).min(OVERSCROLL_MAX);
        }
    }

}
