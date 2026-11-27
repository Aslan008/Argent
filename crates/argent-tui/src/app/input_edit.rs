use super::*;

impl App {
    pub fn set_cursor(&mut self, to: usize, extend: bool) {
        let total = self.input.chars().count();
        if extend {
            if self.sel_anchor.is_none() {
                self.sel_anchor = Some(self.cursor_pos);
            }
        } else {
            self.sel_anchor = None;
        }
        self.cursor_pos = to.min(total);
        self.check_completions();
    }

    pub fn extend_selection(&mut self, n: isize) {
        let total = self.input.chars().count() as isize;
        let cur = self.cursor_pos as isize;
        self.set_cursor((cur + n).clamp(0, total) as usize, true);
    }

    /// Cut the selected text out of the input without an undo step of its own
    /// (the caller records one), returning it; `None` when nothing is selected.
    pub(super) fn take_selection(&mut self) -> Option<String> {
        if !self.has_selection() {
            return None;
        }
        let text = self.selected_text()?;
        let a = self.sel_anchor.unwrap_or(0);
        let lo = a.min(self.cursor_pos);
        let s_byte = self.input.char_indices().nth(lo).map(|(i, _)| i).unwrap_or(0);
        let e_byte = self
            .input
            .char_indices()
            .nth(lo + text.chars().count())
            .map(|(i, _)| i)
            .unwrap_or(self.input.len());
        self.input.drain(s_byte..e_byte);
        self.cursor_pos = lo;
        self.sel_anchor = None;
        Some(text)
    }

    /// Remove the selection, returning the removed text.
    pub fn delete_selection(&mut self) -> Option<String> {
        self.selected_text()?;
        self.record_undo();
        let text = self.take_selection();
        self.check_completions();
        text
    }

    /// Swap the characters either side of the cursor. The CLI binds this to
    /// Ctrl+T, which here drives the thinking level, so it lives on Alt+T
    /// alongside `transpose_words`.
    pub fn transpose_chars(&mut self) {
        let chars: Vec<char> = self.input.chars().collect();
        let n = chars.len();
        if n < 2 {
            return;
        }
        // The cursor has to sit *between* the two characters to swap, so it is
        // pulled inside the buffer first. A cursor at the end transposes the
        // final pair instead of indexing one past the last character.
        let c = self.cursor_pos.min(n - 1);
        if c == 0 {
            // Nothing to the left of the cursor: only advance.
            self.record_undo();
            self.cursor_pos = 1;
            self.check_completions();
            return;
        }
        self.record_undo();
        self.collapse_selection();
        let mut s = chars;
        s.swap(c - 1, c);
        self.input = s.into_iter().collect();
        self.cursor_pos = c + 1;
        self.check_completions();
    }

    /// Swap the words around the cursor.
    pub fn transpose_words(&mut self) {
        let chars: Vec<char> = self.input.chars().collect();
        let n = chars.len();
        if n < 2 {
            return;
        }
        self.record_undo();
        self.collapse_selection();
        let c = self.cursor_pos.min(n);
        let is_sep = |ch: char| ch.is_whitespace();
        let mut a = c;
        while a > 0 && !is_sep(chars[a - 1]) {
            a -= 1;
        }
        let mut b = c;
        while b < n && is_sep(chars[b]) {
            b += 1;
        }
        let mut e = b;
        while e < n && !is_sep(chars[e]) {
            e += 1;
        }
        if a == b && b == e {
            return;
        }
        let left: String = chars[a..c].iter().collect();
        let mid: String = chars[c..b].iter().collect();
        let right: String = chars[b..e].iter().collect();
        // Swap the word ending at the cursor with the one after it.
        let mut rebuilt = String::new();
        rebuilt.push_str(&right);
        rebuilt.push_str(&mid);
        rebuilt.push_str(&left);
        let head: String = chars[..a].iter().collect();
        let tail: String = chars[e..].iter().collect();
        self.input = format!("{head}{rebuilt}{tail}");
        self.cursor_pos = a + right.chars().count() + mid.chars().count();
        self.check_completions();
    }

    /// Push the current buffer so the next destructive edit can be undone.
    pub fn record_undo(&mut self) {
        self.undo_stack.push((self.input.clone(), self.cursor_pos));
        if self.undo_stack.len() > 200 {
            self.undo_stack.remove(0);
        }
    }

    /// Undo the last recorded edit. Returns false when there is nothing to undo.
    pub fn undo(&mut self) -> bool {
        match self.undo_stack.pop() {
            Some((text, cursor)) => {
                self.input = text;
                self.cursor_pos = cursor.min(self.input.chars().count());
                self.collapse_selection();
                self.check_completions();
                true
            }
            None => false,
        }
    }

    /// Remove the `[start, end)` character range and push it onto the kill ring.
    ///
    /// Consecutive kills sharing a `unit` append to the same entry, matching
    /// emacs: Ctrl+K twice then Ctrl+Y brings back both chunks.
    pub fn kill_range(&mut self, start: usize, end: usize, unit: &'static str) {
        let total = self.input.chars().count();
        let start = start.min(total);
        let end = end.min(total).max(start);
        if start == end {
            return;
        }
        self.record_undo();
        self.collapse_selection();
        let s_byte = self.input.char_indices().nth(start).map(|(i, _)| i).unwrap_or(self.input.len());
        let e_byte = self.input.char_indices().nth(end).map(|(i, _)| i).unwrap_or(self.input.len());
        let killed: String = self.input.drain(s_byte..e_byte).collect();
        self.cursor_pos = start;
        if self.last_kill_unit == Some(unit) {
            if let Some(last) = self.kill_ring.last_mut() {
                last.push_str(&killed);
            }
        } else {
            self.kill_ring.push(killed);
        }
        self.last_kill_unit = Some(unit);
        self.yanked = None;
        self.check_completions();
    }

    /// Insert the most recent kill at the cursor.
    pub fn yank(&mut self) -> bool {
        let Some(text) = self.kill_ring.last().cloned() else { return false };
        self.record_undo();
        self.last_kill_unit = None;
        self.yanked = Some(text.clone());
        let mut s = text;
        if self.cursor_pos > 0 && !self.input.is_empty() {
            // Emacs does not add a space; keep it literal.
            let _ = &mut s;
        }
        self.insert_str_raw(&s);
        true
    }

    /// Replace the previous yank with the one before it (Alt+Y).
    pub fn yank_pop(&mut self) -> bool {
        if self.kill_ring.len() < 2 || self.yanked.is_none() {
            return false;
        }
        let popped = self.yanked.take().unwrap_or_default();
        if let Some(byte_pos) = self.input.rfind(&popped) {
            // `rfind` yields a BYTE offset; `cursor_pos` is a CHAR index. Slice
            // by bytes (always a char boundary) and convert for the cursor, or
            // multibyte input gets sliced at the wrong offset.
            let pos = self.input[..byte_pos].chars().count();
            self.input = format!(
                "{}{}",
                &self.input[..byte_pos],
                &self.input[byte_pos + popped.len()..]
            );
            self.cursor_pos = pos;
        }
        let prev = self.kill_ring[self.kill_ring.len() - 2].clone();
        self.yanked = Some(prev.clone());
        self.insert_str_raw(&prev);
        true
    }

    /// `insert_str` without pushing another undo frame (used by yank).
    pub(super) fn insert_str_raw(&mut self, s: &str) {
        let byte_pos = self.input.char_indices().nth(self.cursor_pos).map(|(i, _)| i).unwrap_or(self.input.len());
        self.collapse_selection();
        self.input.insert_str(byte_pos, s);
        self.cursor_pos += s.chars().count();
        self.check_completions();
    }

    // ── incremental reverse history search (Ctrl+R) ───────────────────────

    pub fn history_search_start(&mut self) -> bool {
        if self.input_history.is_empty() {
            return false;
        }
        self.record_undo();
        self.search_active = true;
        self.search_query.clear();
        self.search_idx = None;
        // Snapshotted exactly once, here. Repeating Ctrl+R must not overwrite
        // it, or Esc would restore a history entry instead of the user's line.
        self.search_saved = Some(self.input.clone());
        self.show_match(self.find_match(None));
        true
    }

    pub fn history_search_push(&mut self, c: char) {
        if !self.search_active {
            self.history_search_start();
        }
        self.search_query.push(c);
        self.show_match(self.find_match(None));
    }

    pub fn history_search_backspace(&mut self) {
        if !self.search_active {
            return;
        }
        self.search_query.pop();
        self.show_match(self.find_match(None));
    }

    /// Move to the next older match; Ctrl+R again repeats.
    ///
    /// The current match is the exclusive upper bound, so each press advances
    /// by exactly one entry. At the oldest match the line is left alone.
    pub fn history_search_prev(&mut self) {
        if !self.search_active {
            self.history_search_start();
            return;
        }
        if let Some(next) = self.find_match(self.search_idx) {
            self.show_match(Some(next));
        }
    }

    /// Accept the current match and leave search mode.
    pub fn history_search_accept(&mut self) {
        self.search_active = false;
        self.search_query.clear();
        self.search_idx = None;
        self.search_saved = None;
        self.history_idx = None;
        self.saved_draft = None;
        self.last_kill_unit = None;
        self.yanked = None;
        self.check_completions();
    }

    /// Restore whatever was in the line before the search started.
    pub fn history_search_cancel(&mut self) {
        if let Some(saved) = self.search_saved.take() {
            self.input = saved;
        }
        self.cursor_pos = self.input.chars().count();
        self.collapse_selection();
        self.search_active = false;
        self.search_query.clear();
        self.search_idx = None;
        self.last_kill_unit = None;
        self.yanked = None;
        self.check_completions();
    }

    /// Newest entry strictly older than `upper` that matches the query.
    ///
    /// `upper` of `None` means "start from the newest entry". An empty query
    /// matches everything, so Ctrl+R with no text still walks the history.
    pub(super) fn find_match(&self, upper: Option<usize>) -> Option<usize> {
        let start = upper
            .unwrap_or(self.input_history.len())
            .min(self.input_history.len());
        let q = self.search_query.to_lowercase();
        (0..start)
            .rev()
            .find(|&i| q.is_empty() || self.input_history[i].to_lowercase().contains(&q))
    }

    /// Show the entry at `idx`, or leave the line untouched when there is no
    /// match (an empty result keeps whatever was already displayed).
    pub(super) fn show_match(&mut self, idx: Option<usize>) {
        self.search_idx = idx;
        if let Some(i) = idx {
            self.input = self.input_history[i].clone();
            self.cursor_pos = self.input.chars().count();
            self.collapse_selection();
        }
    }

    /// Step to the next thinking level and return it.
    ///
    /// The caller must persist the result through the bridge; this only decides
    /// what the next value should be, so the frontend stays responsive even if
    /// the config write fails (in which case the level is not updated here).
    pub fn next_thinking_level(&self) -> Option<String> {
        if self.thinking_levels.is_empty() {
            return None;
        }
        let cur = self.status.thinking_level.as_str();
        let idx = self
            .thinking_levels
            .iter()
            .position(|l| l == cur)
            .map(|i| (i + 1) % self.thinking_levels.len())
            .unwrap_or(0);
        self.thinking_levels.get(idx).cloned()
    }

    /// Adopt a level the bridge confirmed, or record why it was rejected.
    pub fn apply_thinking_level(&mut self, level: &str) {
        self.thinking_error = None;
        self.status.thinking_level = level.to_string();
    }

    pub fn set_thinking_error(&mut self, msg: String) {
        self.messages.push(MessageItem::Error { text: msg.clone(), hint: None });
        self.thinking_error = Some(msg);
    }

    /// Replace the level cycle with what the bridge reports it supports.
    pub fn set_thinking_levels(&mut self, levels: Vec<String>) {
        if !levels.is_empty() {
            self.thinking_levels = levels;
        }
    }

    /// Walk back through input history. Returns false when already at the oldest
    /// entry, so the caller can fall back to another action (e.g. recalling the
    /// newest queued message).
    pub fn history_prev(&mut self) -> bool {
        if self.input_history.is_empty() {
            return false;
        }
        if self.history_idx.is_none() {
            self.saved_draft = Some(self.input.clone());
        }
        let new_idx = match self.history_idx {
            None => self.input_history.len().saturating_sub(1),
            Some(i) => i.saturating_sub(1),
        };
        if self.history_idx == Some(new_idx) {
            return false;
        }
        self.history_idx = Some(new_idx);
        if let Some(hist_entry) = self.input_history.get(new_idx) {
            self.input = hist_entry.clone();
            self.cursor_pos = self.input.chars().count();
            self.collapse_selection();
            // A recalled line is history, not typing: opening command completion
            // here made the popup eat the NEXT Up/Down, so a `/command` in the
            // history ended the walk (and looked like history had stopped).
            self.completion_cycle = None;
            self.show_completions = false;
            self.show_file_completions = false;
        }
        true
    }

    pub fn history_next(&mut self) {
        if let Some(i) = self.history_idx {
            if i + 1 < self.input_history.len() {
                let next_idx = i + 1;
                self.history_idx = Some(next_idx);
                self.input = self.input_history[next_idx].clone();
                self.cursor_pos = self.input.chars().count();
                self.collapse_selection();
            } else {
                self.history_idx = None;
                self.input = self.saved_draft.take().unwrap_or_default();
                self.cursor_pos = self.input.chars().count();
                self.collapse_selection();
            }
            // Same rule as history_prev: the popup must not take the next arrow.
            self.completion_cycle = None;
            self.show_completions = false;
            self.show_file_completions = false;
        }
    }
}
