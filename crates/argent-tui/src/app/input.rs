use super::*;

impl App {
    pub fn insert_char(&mut self, c: char) {
        self.record_undo();
        // Typing over a selection replaces it, as in any editor.
        self.take_selection();
        self.collapse_selection();
        let c = if c == '\r' { '\n' } else { c };
        let byte_pos = self.input.char_indices().nth(self.cursor_pos).map(|(i, _)| i).unwrap_or(self.input.len());
        self.input.insert(byte_pos, c);
        self.cursor_pos += 1;
        self.check_completions();
    }

    pub fn insert_str(&mut self, s: &str) {
        self.record_undo();
        self.take_selection();
        self.collapse_selection();
        let normalized = s.replace("\r\n", "\n").replace('\r', "\n");
        let byte_pos = self.input.char_indices().nth(self.cursor_pos).map(|(i, _)| i).unwrap_or(self.input.len());
        self.input.insert_str(byte_pos, &normalized);
        self.cursor_pos += normalized.chars().count();
        self.check_completions();
    }

    pub fn backspace(&mut self) {
        if self.has_selection() {
            self.delete_selection();
            return;
        }
        if self.cursor_pos > 0 {
            self.record_undo();
            self.collapse_selection();
            self.cursor_pos -= 1;
            let byte_pos = self.input.char_indices().nth(self.cursor_pos).map(|(i, _)| i).unwrap_or(0);
            self.input.remove(byte_pos);
            self.check_completions();
        }
    }

    pub fn delete_char(&mut self) {
        if self.has_selection() {
            self.delete_selection();
            return;
        }
        if self.cursor_pos < self.input.chars().count() {
            self.record_undo();
            self.collapse_selection();
            let byte_pos = self.input.char_indices().nth(self.cursor_pos).map(|(i, _)| i).unwrap_or(0);
            self.input.remove(byte_pos);
            self.check_completions();
        }
    }

    /// Char index of the start of the word before `from` (skipping blanks first).
    pub(super) fn word_left_of(&self, from: usize) -> usize {
        let chars: Vec<char> = self.input.chars().collect();
        let mut idx = from.min(chars.len());
        while idx > 0 && chars[idx - 1].is_whitespace() {
            idx -= 1;
        }
        while idx > 0 && !chars[idx - 1].is_whitespace() {
            idx -= 1;
        }
        idx
    }

    /// Char index of the end of the word after `from` (skipping blanks first).
    pub(super) fn word_right_of(&self, from: usize) -> usize {
        let chars: Vec<char> = self.input.chars().collect();
        let total = chars.len();
        let mut idx = from.min(total);
        while idx < total && chars[idx].is_whitespace() {
            idx += 1;
        }
        while idx < total && !chars[idx].is_whitespace() {
            idx += 1;
        }
        idx
    }

    pub fn delete_word_left(&mut self) {
        if self.has_selection() {
            self.delete_selection();
            return;
        }
        let idx = self.word_left_of(self.cursor_pos);
        self.kill_range(idx, self.cursor_pos, "word");
    }

    pub fn delete_word_right(&mut self) {
        if self.has_selection() {
            self.delete_selection();
            return;
        }
        let idx = self.word_right_of(self.cursor_pos);
        self.kill_range(self.cursor_pos, idx, "word");
    }

    pub fn move_word_left(&mut self) {
        self.cursor_pos = self.word_left_of(self.cursor_pos);
    }

    pub fn move_word_right(&mut self) {
        self.cursor_pos = self.word_right_of(self.cursor_pos);
    }

    /// Ctrl+Shift+Left: grow the selection one word to the left.
    pub fn select_word_left(&mut self) {
        self.set_cursor(self.word_left_of(self.cursor_pos), true);
    }

    /// Ctrl+Shift+Right: grow the selection one word to the right.
    pub fn select_word_right(&mut self) {
        self.set_cursor(self.word_right_of(self.cursor_pos), true);
    }

    /// Ctrl+A: select everything — the whole input, or, with nothing typed, the
    /// whole conversation (Ctrl+C then copies it).
    pub fn select_all(&mut self) {
        if !self.select_all_input() {
            self.select_all_transcript();
        }
    }

    /// Tab (`forward`) or Shift+Tab: step through the open suggestions; with none
    /// open, open or close the focused reasoning / tool block instead.
    pub fn tab(&mut self, forward: bool) {
        if !self.cycle_completion(forward, false) {
            self.toggle_focused_block();
        }
    }

    /// Ctrl+A: select the whole input. False when there is nothing to select.
    pub fn select_all_input(&mut self) -> bool {
        let total = self.input.chars().count();
        if total == 0 {
            return false;
        }
        self.sel_anchor = Some(0);
        self.cursor_pos = total;
        self.completion_cycle = None;
        self.show_completions = false;
        self.show_file_completions = false;
        true
    }

    pub fn delete_to_start(&mut self) {
        self.kill_range(0, self.cursor_pos, "line");
    }

    pub fn delete_to_end(&mut self) {
        let total = self.input.chars().count();
        self.kill_range(self.cursor_pos, total, "line");
    }

    pub fn move_cursor_up(&mut self) -> bool {
        let (line, col) = self.cursor_coordinates();
        if line == 0 {
            return false;
        }
        let target_line = line - 1;
        let mut cur_l = 0;
        let mut target_char = 0;
        let mut visual_w = 0;

        for (idx, c) in self.input.chars().enumerate() {
            if c == '\n' {
                cur_l += 1;
                if cur_l == target_line {
                    target_char = idx + 1;
                }
            } else if cur_l == target_line {
                let w = unicode_width::UnicodeWidthChar::width(c).unwrap_or(1);
                visual_w += w;
                if visual_w <= col {
                    target_char = idx + 1;
                }
            } else if cur_l > target_line {
                break;
            }
        }
        self.cursor_pos = target_char;
        self.check_completions();
        true
    }

    pub fn move_cursor_down(&mut self) -> bool {
        let (line, col) = self.cursor_coordinates();
        let total_lines = self.input.split('\n').count();
        if line + 1 >= total_lines {
            return false;
        }
        let target_line = line + 1;
        let mut cur_l = 0;
        let mut target_char = 0;
        let mut visual_w = 0;

        for (idx, c) in self.input.chars().enumerate() {
            if c == '\n' {
                cur_l += 1;
                if cur_l == target_line {
                    target_char = idx + 1;
                }
            } else if cur_l == target_line {
                let w = unicode_width::UnicodeWidthChar::width(c).unwrap_or(1);
                visual_w += w;
                if visual_w <= col {
                    target_char = idx + 1;
                }
            } else if cur_l > target_line {
                break;
            }
        }
        self.cursor_pos = target_char;
        self.check_completions();
        true
    }

    pub fn move_cursor_left(&mut self) {
        if self.cursor_pos > 0 {
            self.cursor_pos -= 1;
            self.check_completions();
        }
    }

    pub fn move_cursor_right(&mut self) {
        if self.cursor_pos < self.input.chars().count() {
            self.cursor_pos += 1;
            self.check_completions();
        }
    }

    pub fn move_cursor_home(&mut self) {
        self.cursor_pos = 0;
        self.check_completions();
    }

    pub fn move_cursor_end(&mut self) {
        self.cursor_pos = self.input.chars().count();
        self.check_completions();
    }

    /// Tools the legacy CLI treats as interactive; a spinner would fight
    /// whatever prompt the tool itself draws.
    pub fn is_interactive_tool(name: &str) -> bool {
        matches!(
            name,
            "ask_user_questions"
                | "request_user_approval"
                | "run_command"
                | "start_background_command"
                | "delete_file"
                | "git_rollback"
        )
    }

    pub fn clear_selection(&mut self) {
        self.sel_anchor = None;
        // A selection that is gone cannot still be dragged.
        self.input_selecting = false;
    }

    /// Drop the selection anchor.
    ///
    /// The anchor is a char index into `input`, so any edit that rewrites the
    /// buffer without going through `delete_selection` must invalidate it —
    /// otherwise a stale index outlives the text it pointed into and the TUI
    /// routes Backspace / Ctrl+C / Ctrl+X into the selection paths for a
    /// selection that no longer exists.
    pub(super) fn collapse_selection(&mut self) {
        self.sel_anchor = None;
    }

    pub fn has_selection(&self) -> bool {
        // The `a <= len` guard keeps a stale anchor inert even if a future edit
        // path forgets to collapse it.
        let len = self.input.chars().count();
        matches!(self.sel_anchor, Some(a) if a != self.cursor_pos && a <= len && self.cursor_pos <= len)
    }

    /// The prompt records its own box while drawing: width, wrap, scroll.
    pub fn set_input_box(&self, prefix: usize, avail: usize, skip: usize, rows: usize, pad: u16) {
        let mut g = self.input_geom.get();
        g.prefix = prefix as u16;
        g.avail = avail.max(1);
        g.skip = skip;
        g.rows = rows;
        g.pad = pad;
        self.input_geom.set(g);
    }

    /// How far the caret-following scroll went; the wheel may peek back that far.
    pub fn set_input_base_skip(&self, base: usize) {
        let mut g = self.input_geom.get();
        g.base_skip = base;
        self.input_geom.set(g);
    }

    /// Where the prompt was drawn: the caller knows the screen position.
    pub fn set_input_origin(&self, top: u16, left: u16) {
        let mut g = self.input_geom.get();
        g.top = top;
        g.left = left;
        self.input_geom.set(g);
    }

    /// What kind of text a char belongs to, for word selection: a word is letters,
    /// digits and `_`; everything else is its own character.
    pub(super) fn is_word_char(c: char) -> bool {
        c.is_alphanumeric() || c == '_'
    }

    /// Caret position under a screen cell of the prompt, `None` when the cell is
    /// not in it (so a click elsewhere keeps its old meaning).
    pub fn input_char_at(&self, x: u16, y: u16) -> Option<usize> {
        let g = self.input_geom.get();
        if g.rows == 0 || y < g.top || y >= g.top.saturating_add(g.rows as u16) {
            return None;
        }
        let line = g.skip + (y - g.top) as usize;
        let layout = crate::ui::layout_input(&self.input, g.avail);
        let row = layout.get(line)?;
        let col = x.saturating_sub(g.left.saturating_add(g.prefix)) as usize;
        // Wide characters take two cells, so the click walks the row by widths
        // and lands on the nearer edge of the character it hit.
        let mut used = 0usize;
        for (k, ch) in self.input.chars().skip(row.start).take(row.end.saturating_sub(row.start)).enumerate() {
            let cw = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(1).max(1);
            if col < used + cw {
                return Some(row.start + k + usize::from(col - used > cw / 2));
            }
            used += cw;
        }
        Some(row.end)
    }

    /// The word around a char index: what a double click selects.
    pub fn word_bounds_at(&self, idx: usize) -> (usize, usize) {
        let chars: Vec<char> = self.input.chars().collect();
        if chars.is_empty() {
            return (0, 0);
        }
        let mut at = idx.min(chars.len() - 1);
        // A press just past a word still means that word, as in any editor.
        if at > 0 && !Self::is_word_char(chars[at]) && Self::is_word_char(chars[at - 1]) {
            at -= 1;
        }
        if !Self::is_word_char(chars[at]) {
            return (at, at + 1);
        }
        let mut lo = at;
        while lo > 0 && Self::is_word_char(chars[lo - 1]) {
            lo -= 1;
        }
        let mut hi = at + 1;
        while hi < chars.len() && Self::is_word_char(chars[hi]) {
            hi += 1;
        }
        (lo, hi)
    }

    /// Select the word under a char index (a double click in the prompt).
    pub fn select_word_at(&mut self, idx: usize) {
        let (lo, hi) = self.word_bounds_at(idx);
        self.sel_anchor = Some(lo);
        self.cursor_pos = hi;
        self.check_completions();
    }

    /// A press inside the prompt: place the caret, take the word (`clicks == 2`)
    /// or the whole draft (`clicks >= 3`). False when the press was not in the
    /// prompt at all.
    pub fn begin_input_selection(&mut self, x: u16, y: u16, clicks: u8) -> bool {
        let Some(idx) = self.input_char_at(x, y) else {
            return false;
        };
        self.mouse_sel = None;
        self.selecting = false;
        match clicks {
            0 | 1 => {
                self.sel_anchor = None;
                self.cursor_pos = idx;
                self.check_completions();
            }
            2 => self.select_word_at(idx),
            _ => {
                self.select_all_input();
            }
        }
        // Even a double click may be dragged on: the anchor is where it landed.
        self.input_selecting = true;
        true
    }

    /// The pointer moved with the button down inside the draft: the selection
    /// grows from where the press landed to the cell under the pointer.
    pub fn drag_input_selection(&mut self, x: u16, y: u16) {
        if !self.input_selecting {
            return;
        }
        let g = self.input_geom.get();
        if g.rows == 0 {
            return;
        }
        // Past the top or the bottom of the prompt the drag keeps extending to
        // the first or the last visible row instead of stopping where it left.
        let last = g.top.saturating_add(g.rows.saturating_sub(1) as u16);
        let mut ty = y.clamp(g.top, last);
        if y > last {
            ty = last;
        }
        let Some(idx) = self.input_char_at(x, ty) else {
            return;
        };
        if self.sel_anchor.is_none() {
            self.sel_anchor = Some(self.cursor_pos);
        }
        self.cursor_pos = idx;
    }

    /// The button went up: the selection stays (it is a draft, not a copy).
    pub fn finish_input_selection(&mut self) {
        self.input_selecting = false;
    }

    pub fn selected_text(&self) -> Option<String> {
        let a = self.sel_anchor?;
        let b = self.cursor_pos;
        if a == b {
            return None;
        }
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        Some(self.input.chars().take(hi).skip(lo).collect())
    }

    /// Extract clean Markdown text of the Assistant response at a specific index.
    /// The whole answer a click on `idx` refers to.
    ///
    /// An answer is sometimes re-sent as a second ADJACENT Assistant item (a
    /// resumed segment). The header — and so the copy button — sits on the first
    /// one, and copying just that item handed over half a reply.
    pub fn assistant_run_content(&self, idx: usize) -> Option<String> {
        if !matches!(self.messages.get(idx), Some(MessageItem::Assistant { .. })) {
            return None;
        }
        let mut start = idx;
        while start > 0
            && matches!(self.messages.get(start - 1), Some(MessageItem::Assistant { .. }))
        {
            start -= 1;
        }
        let mut end = idx;
        while matches!(self.messages.get(end + 1), Some(MessageItem::Assistant { .. })) {
            end += 1;
        }
        let mut parts: Vec<String> = Vec::new();
        for item in &self.messages[start..=end] {
            if let MessageItem::Assistant { content, .. } = item {
                if !content.trim().is_empty() {
                    parts.push(content.trim().to_string());
                }
            }
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join("\n\n"))
        }
    }

    pub fn assistant_content_at(&self, idx: usize) -> Option<String> {
        if let Some(MessageItem::Assistant { content, .. }) = self.messages.get(idx) {
            if !content.trim().is_empty() {
                return Some(content.clone());
            }
        }
        None
    }

    /// Extract clean Markdown text of the most recent Assistant response.
    pub fn last_assistant_content(&self) -> Option<String> {
        for msg in self.messages.iter().rev() {
            if let MessageItem::Assistant { content, .. } = msg {
                if !content.trim().is_empty() {
                    return Some(content.clone());
                }
            }
        }
        None
    }

    /// Extract code blocks (```...```) from the most recent Assistant response.
    pub fn last_assistant_code(&self) -> Option<String> {
        let content = self.last_assistant_content()?;
        let mut blocks = Vec::new();
        let mut in_block = false;
        let mut current_block = Vec::new();

        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("```") {
                if in_block {
                    in_block = false;
                    let block_text = current_block.join("\n");
                    if !block_text.trim().is_empty() {
                        blocks.push(block_text);
                    }
                    current_block.clear();
                } else {
                    in_block = true;
                    current_block.clear();
                }
            } else if in_block {
                current_block.push(line);
            }
        }

        if !blocks.is_empty() {
            Some(blocks.join("\n\n"))
        } else {
            None
        }
    }
}
