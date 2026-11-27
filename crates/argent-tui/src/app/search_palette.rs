use super::*;

impl App {
    pub fn check_completions(&mut self) {
        // Any edit or cursor move ends a Tab cycle: the popup follows the text again.
        self.completion_cycle = None;
        let chars_before: String = self.input.chars().take(self.cursor_pos).collect();

        // Command completion stays open while the typed text is still a viable
        // command prefix. Matching on the registry instead of "contains no
        // space" keeps multi-word commands like `/skill import` reachable while
        // still closing the popup once the text can no longer become a command.
        if chars_before.starts_with('/') {
            let prefix = chars_before.to_lowercase();
            let viable = self
                .completions
                .iter()
                .any(|c| c.name.to_lowercase().starts_with(&prefix));
            if viable {
                self.show_completions = true;
                self.show_file_completions = false;
                self.completion_idx = 0;
                return;
            }
        }

        // Check @file mentions (only at start or word boundary, avoiding user@domain false positive)
        if let Some(at_idx) = chars_before.rfind('@') {
            let is_at_boundary = at_idx == 0 || chars_before[..at_idx].ends_with(|c: char| c.is_whitespace());
            if is_at_boundary {
                let file_query = &chars_before[at_idx + 1..];
                if !file_query.contains(' ') {
                    self.show_completions = false;
                    self.file_completion_idx = 0;
                    self.find_matching_files(file_query);
                    self.show_file_completions = !self.file_completions.is_empty();
                    return;
                }
            }
        }

        self.show_completions = false;
        self.show_file_completions = false;
    }

    /// Collect @-mention candidates: a pruned recursive walk, ranked.
    ///
    /// Ranking follows the CLI: exact basename prefix beats path prefix beats
    /// any substring, and ties break on path so the list is stable.
    pub fn find_matching_files(&mut self, query: &str) {
        const MAX_FILES: usize = 300;
        const MAX_WALK_DEPTH: usize = 6;
        const MAX_RESULTS: usize = 40;

        let query_lower = query.to_lowercase();
        let mut files: Vec<String> = Vec::new();

        fn walk(dir: &std::path::Path, depth: usize, out: &mut Vec<String>) {
            if depth > MAX_WALK_DEPTH || out.len() >= MAX_FILES {
                return;
            }
            let Ok(entries) = std::fs::read_dir(dir) else { return };
            let mut children: Vec<_> = entries.flatten().collect();
            // Deterministic order so the ranking, not the filesystem, decides.
            children.sort_by_key(|e| e.file_name());
            for entry in children {
                if out.len() >= MAX_FILES {
                    return;
                }
                let name = entry.file_name().to_string_lossy().to_string();
                if name.starts_with('.') || PRUNE_DIRS.contains(&name.as_str()) {
                    continue;
                }
                let path = entry.path();
                if path.is_dir() {
                    walk(&path, depth + 1, out);
                } else {
                    let rel = path
                        .strip_prefix(".")
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .replace('\\', "/");
                    out.push(rel);
                }
            }
        }

        walk(std::path::Path::new("."), 0, &mut files);

        let mut ranked: Vec<(u8, String)> = files
            .into_iter()
            .filter_map(|p| {
                let low = p.to_lowercase();
                let base = low.rsplit('/').next().unwrap_or(&low).to_string();
                // An empty query lists everything at the top rank.
                let rank = if query_lower.is_empty() || base.starts_with(&query_lower) {
                    0
                } else if low.starts_with(&query_lower) {
                    1
                } else if base.contains(&query_lower) {
                    2
                } else if low.contains(&query_lower) {
                    3
                } else {
                    return None;
                };
                Some((rank, p))
            })
            .collect();

        ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        ranked.truncate(MAX_RESULTS);
        self.file_completions = ranked.into_iter().map(|(_, p)| p).collect();
    }

    pub fn cursor_coordinates(&self) -> (usize, usize) {
        let chars: Vec<char> = self.input.chars().take(self.cursor_pos).collect();
        let mut line = 0;
        let mut col = 0;
        for c in chars {
            if c == '\n' {
                line += 1;
                col = 0;
            } else {
                col += unicode_width::UnicodeWidthChar::width(c).unwrap_or(1);
            }
        }
        (line, col)
    }

    pub fn input_lines_count(&self) -> usize {
        let count = self.input.matches('\n').count() + 1;
        count.clamp(1, 14)
    }

    pub fn input_visual_lines_count(&self, available_width: usize) -> usize {
        let width = available_width.max(10);
        let mut total = 0;
        for line_str in self.input.split('\n') {
            let line_w = unicode_width::UnicodeWidthStr::width(line_str) + 2; // account for "❯ " or "  "
            let rows = line_w.div_ceil(width);
            total += rows;
        }
        total.max(1)
    }

    /// Every command that matches what was typed. The popup shows a window of
    /// them and scrolls, so the list is not cut: `/` alone reaches all commands.
    // ── transcript search ──────────────────────────────────────────────────
    //
    // Ctrl+R searches what you TYPED (input history). Finding the place where the
    // agent said something was impossible: on a long session there was no way to
    // get back to a paragraph you remembered reading.

    pub fn search_is_open(&self) -> bool {
        self.search.is_some()
    }

    pub fn open_search(&mut self) {
        self.search = Some(String::new());
        self.search_sel = 0;
        self.show_completions = false;
        self.show_file_completions = false;
    }

    pub fn search_close(&mut self) {
        self.search = None;
        self.search_sel = 0;
    }

    pub fn search_push(&mut self, ch: char) {
        if let Some(query) = self.search.as_mut() {
            query.push(ch);
        }
        self.search_sel = 0;
    }

    pub fn search_backspace(&mut self) {
        let empty = match self.search.as_mut() {
            Some(query) => {
                query.pop();
                query.is_empty()
            }
            None => false,
        };
        if empty {
            self.search_close();
        }
        self.search_sel = 0;
    }

    /// Every message whose text contains the query, as (index, one-line preview).
    pub fn search_matches(&self) -> Vec<(usize, String)> {
        let query = self.search.as_deref().unwrap_or("").trim().to_lowercase();
        if query.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (idx, msg) in self.messages.iter().enumerate() {
            let text = message_text(msg);
            if text.to_lowercase().contains(&query) {
                out.push((idx, search_preview(&text)));
            }
        }
        out
    }

    pub fn search_move(&mut self, delta: isize) {
        let count = self.search_matches().len();
        if count == 0 {
            self.search_sel = 0;
            return;
        }
        let current = self.search_sel.min(count - 1) as isize;
        self.search_sel = (current + delta).rem_euclid(count as isize) as usize;
    }

    /// Scroll to the highlighted hit. Returns false when nothing matched.
    pub fn search_accept(&mut self) -> bool {
        let target = {
            let hits = self.search_matches();
            if hits.is_empty() {
                return false;
            }
            hits[self.search_sel.min(hits.len() - 1)].0
        };
        self.search_close();
        self.auto_scroll = false;
        // The frame that resolves the jump measures the real distance, but
        // `sync_scroll` writes that measurement back only when `scroll_offset` is
        // non-zero. Leaving it at 0 made the jump last exactly one frame and then
        // snap back to the bottom. "As far as it goes" is the same trick
        // `scroll_to_top` uses: the jump overrides it in this frame, and the next
        // one adopts the measured value.
        self.scroll_offset = usize::MAX;
        self.jump_to.set(Some(target));
        true
    }

    /// Take a pending jump. Called once by the draw, which knows the geometry.
    pub fn take_jump(&self) -> Option<usize> {
        self.jump_to.take()
    }

    // ── the command palette ────────────────────────────────────────────────

    pub fn palette_is_open(&self) -> bool {
        self.palette.is_some()
    }

    pub fn open_palette(&mut self) {
        self.palette = Some(String::new());
        self.palette_idx = 0;
        // The `/` popup and the palette would fight for the same corner.
        self.show_completions = false;
        self.show_file_completions = false;
    }

    pub fn palette_close(&mut self) {
        self.palette = None;
        self.palette_idx = 0;
    }

    pub fn palette_push(&mut self, ch: char) {
        if let Some(query) = self.palette.as_mut() {
            query.push(ch);
        }
        self.palette_idx = 0;
    }

    pub fn palette_backspace(&mut self) {
        let empty = match self.palette.as_mut() {
            Some(query) => {
                query.pop();
                query.is_empty()
            }
            None => false,
        };
        // Backspacing past the start closes it, as in any search box.
        if empty {
            self.palette_close();
        }
        self.palette_idx = 0;
    }

    /// Commands whose name OR description mentions the query.
    pub fn palette_matches(&self) -> Vec<&CompletionItem> {
        let query = self.palette.as_deref().unwrap_or("").to_lowercase();
        self.completions
            .iter()
            .filter(|c| {
                query.is_empty()
                    || c.name.to_lowercase().contains(&query)
                    || c.help.to_lowercase().contains(&query)
            })
            .collect()
    }

    pub fn palette_move(&mut self, delta: isize) {
        let count = self.palette_matches().len();
        if count == 0 {
            self.palette_idx = 0;
            return;
        }
        let current = self.palette_idx.min(count - 1) as isize;
        self.palette_idx = (current + delta).rem_euclid(count as isize) as usize;
    }

    /// Put the highlighted command into the prompt, ready for its arguments.
    /// Returns false when nothing matched.
    pub fn palette_accept(&mut self) -> bool {
        let name = {
            let matches = self.palette_matches();
            if matches.is_empty() {
                return false;
            }
            matches[self.palette_idx.min(matches.len() - 1)].name.clone()
        };
        self.palette_close();
        self.input = format!("{name} ");
        self.cursor_pos = self.input.chars().count();
        self.check_completions();
        true
    }

    pub fn get_matched_completions(&self) -> Vec<&CompletionItem> {
        let typed: String = match &self.completion_cycle {
            Some(cycle) => cycle.typed.clone(),
            None => self.input.chars().take(self.cursor_pos).collect(),
        };
        let filter = typed.to_lowercase();
        self.completions
            .iter()
            .filter(|c| c.name.to_lowercase().starts_with(&filter))
            .collect()
    }

    /// Tab (`forward`) and Shift+Tab with a suggestion popup open: move to the
    /// next / previous suggestion and show it in the input. The popup stays open
    /// and keeps listing what matched before the first Tab, so Tab can go on
    /// cycling instead of the list collapsing onto the one suggestion shown.
    ///
    /// `step_first` is what the arrow keys use: their first press already moves
    /// the highlight, while the first Tab shows the suggestion highlighted now.
    /// Returns false when no popup is open, so the caller can use the key itself.
    pub fn cycle_completion(&mut self, forward: bool, step_first: bool) -> bool {
        let commands = self.show_completions && !self.completions.is_empty();
        let files = !commands && self.show_file_completions && !self.file_completions.is_empty();
        if !commands && !files {
            return false;
        }
        let first = self.completion_cycle.is_none();
        if first {
            let typed: String = self.input.chars().take(self.cursor_pos).collect();
            if files && typed.rfind('@').is_none() {
                return false;
            }
            self.record_undo();
            self.completion_cycle = Some(CompletionCycle {
                original: self.input.clone(),
                original_cursor: self.cursor_pos,
                tail: self.input.chars().skip(self.cursor_pos).collect(),
                typed,
            });
        }
        let count = if commands { self.get_matched_completions().len() } else { self.file_completions.len() };
        if count == 0 {
            return false;
        }
        let idx = if commands { self.completion_idx } else { self.file_completion_idx };
        let idx = idx.min(count - 1);
        let idx = if first && !step_first {
            // The first Tab shows the highlighted suggestion; Shift+Tab goes back.
            if forward { idx } else { (idx + count - 1) % count }
        } else if forward {
            (idx + 1) % count
        } else {
            (idx + count - 1) % count
        };
        if commands {
            self.completion_idx = idx;
        } else {
            self.file_completion_idx = idx;
        }

        let cycle = self.completion_cycle.clone().expect("set above");
        let (text, cursor) = if commands {
            let name = self.get_matched_completions()[idx].name.clone();
            let cursor = name.chars().count();
            (format!("{name}{}", cycle.tail), cursor)
        } else {
            let Some(at) = cycle.typed.rfind('@') else {
                return false;
            };
            let head = format!("{}{}", &cycle.typed[..=at], self.file_completions[idx]);
            let cursor = head.chars().count();
            (format!("{head}{}", cycle.tail), cursor)
        };
        self.input = text;
        self.cursor_pos = cursor;
        self.sel_anchor = None;
        true
    }

    /// Enter with a suggestion popup open: take the highlighted suggestion and
    /// close the popup. Returns true when it changed the input (the caller then
    /// swallows the Enter instead of submitting).
    pub fn accept_completion(&mut self) -> bool {
        let cycle = self.completion_cycle.take();
        let typed: String = match &cycle {
            Some(c) => c.typed.clone(),
            None => self.input.chars().take(self.cursor_pos).collect(),
        };
        let tail: String = match &cycle {
            Some(c) => c.tail.clone(),
            None => self.input.chars().skip(self.cursor_pos).collect(),
        };
        if self.show_completions && !self.completions.is_empty() {
            self.show_completions = false;
            let name = self.get_matched_completions_for(&typed).get(self.completion_idx).map(|c| c.name.clone());
            let Some(name) = name else { return false };
            let cursor = name.chars().count();
            self.input = format!("{name}{tail}");
            self.cursor_pos = cursor;
            return true;
        }
        if self.show_file_completions && !self.file_completions.is_empty() {
            self.show_file_completions = false;
            let (Some(path), Some(at)) = (self.file_completions.get(self.file_completion_idx), typed.rfind('@'))
            else {
                return false;
            };
            let mut head = format!("{}{} ", &typed[..=at], path);
            let cursor = head.chars().count();
            head.push_str(tail.trim_start_matches(' '));
            self.input = head;
            self.cursor_pos = cursor;
            return true;
        }
        false
    }

    /// Esc with a suggestion popup open: close it; if Tab had been cycling, the
    /// text goes back to what the user typed.
    pub fn cancel_completion(&mut self) -> bool {
        if !(self.show_completions || self.show_file_completions) {
            return false;
        }
        if let Some(cycle) = self.completion_cycle.take() {
            self.input = cycle.original;
            self.cursor_pos = cycle.original_cursor;
        }
        self.show_completions = false;
        self.show_file_completions = false;
        true
    }

    /// The commands matching `typed` (not the live input), for acceptance after a cycle.
    pub(super) fn get_matched_completions_for(&self, typed: &str) -> Vec<&CompletionItem> {
        let filter = typed.to_lowercase();
        self.completions.iter().filter(|c| c.name.to_lowercase().starts_with(&filter)).collect()
    }

    pub fn completion_next(&mut self) {
        let count = self.get_matched_completions().len();
        if count > 0 {
            self.completion_idx = (self.completion_idx + 1) % count;
        }
    }

    pub fn completion_prev(&mut self) {
        let count = self.get_matched_completions().len();
        if count > 0 {
            self.completion_idx = if self.completion_idx == 0 { count - 1 } else { self.completion_idx - 1 };
        }
    }

    pub fn file_completion_next(&mut self) {
        let count = self.file_completions.len();
        if count > 0 {
            self.file_completion_idx = (self.file_completion_idx + 1) % count;
        }
    }

    pub fn file_completion_prev(&mut self) {
        let count = self.file_completions.len();
        if count > 0 {
            self.file_completion_idx = if self.file_completion_idx == 0 { count - 1 } else { self.file_completion_idx - 1 };
        }
    }
}
