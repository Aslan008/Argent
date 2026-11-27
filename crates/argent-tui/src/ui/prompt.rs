use ratatui::{
    style::{Color, Modifier, Style},
    text::{Line, Span},
};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::ansi::clip_line;
use crate::app::App;
use crate::view::wrap_hard;

pub(crate) const MENU_ROWS: usize = 8;

// ── prompt ──────────────────────────────────────────────────────────────────

/// How the typed text is cut into screen rows: char ranges into the input.
pub(crate) struct InRow {
    pub(crate) start: usize,
    pub(crate) end: usize,
}

/// Hard-wrap `input` into rows of at most `avail` columns, remembering which
/// characters each row holds (newlines belong to no row).
pub(crate) fn layout_input(input: &str, avail: usize) -> Vec<InRow> {
    let avail = avail.max(1);
    let mut rows = Vec::new();
    let mut base = 0usize;
    for logical in input.split('\n') {
        let chars: Vec<char> = logical.chars().collect();
        if chars.is_empty() {
            rows.push(InRow { start: base, end: base });
        } else {
            let mut start = 0usize;
            let mut w = 0usize;
            for (i, ch) in chars.iter().enumerate() {
                let cw = ch.width().unwrap_or(0);
                if w + cw > avail && i > start {
                    rows.push(InRow { start: base + start, end: base + i });
                    start = i;
                    w = 0;
                }
                w += cw;
            }
            rows.push(InRow { start: base + start, end: base + chars.len() });
        }
        base += chars.len() + 1;
    }
    rows
}

/// (row, column) of char index `cursor` in a layout; a cursor sitting at the end
/// of a wrapped row belongs to the start of the next one, like in a terminal.
pub(crate) fn cursor_in_layout(input: &str, rows: &[InRow], cursor: usize) -> (usize, usize) {
    let chars: Vec<char> = input.chars().collect();
    for (i, r) in rows.iter().enumerate() {
        let continues = rows.get(i + 1).is_some_and(|n| n.start == r.end);
        if cursor >= r.start && (cursor < r.end || (cursor == r.end && !continues)) {
            let col: usize = chars[r.start..cursor.min(chars.len())]
                .iter()
                .map(|c| c.width().unwrap_or(0))
                .sum();
            return (i, col);
        }
    }
    (rows.len().saturating_sub(1), 0)
}

pub(crate) struct PromptBlock {
    pub(crate) rows: Vec<Line<'static>>,
    /// Where the terminal cursor goes, relative to the first prompt row.
    pub(crate) cursor: Option<(u16, u16)>,
}

fn qmark() -> Span<'static> {
    Span::styled("?", Style::default().fg(Color::Rgb(0x5f, 0x81, 0x9d)))
}

fn bold() -> Style {
    Style::default().add_modifier(Modifier::BOLD)
}

/// A question's title as rows: wrapped to the width (it may hold line breaks and run long), cut
/// to `max_rows`. One row of a short title is exactly what the title was before.
pub(super) fn title_rows(title: &str, width: usize, max_rows: usize) -> Vec<String> {
    // `? ` in front of the first row, two blanks under it on the others.
    let avail = width.saturating_sub(4).max(8);
    let mut rows: Vec<String> = crate::view::wrap_words(title.trim(), avail);
    while rows.last().is_some_and(|r| r.trim().is_empty()) && rows.len() > 1 {
        rows.pop();
    }
    if rows.is_empty() {
        rows.push(String::new());
    }
    let max_rows = max_rows.max(1);
    if rows.len() > max_rows {
        rows.truncate(max_rows);
        if let Some(last) = rows.last_mut() {
            last.push('…');
        }
    }
    rows
}

/// The title rows of a question as styled lines: the `?` mark on the first, the rest set in under
/// the text. `tail` is added after the last row (the typed text, or the hint of what keys do).
pub(super) fn title_lines(rows: &[String], tail: Vec<Span<'static>>) -> Vec<Line<'static>> {
    let n = rows.len();
    rows.iter()
        .enumerate()
        .map(|(i, r)| {
            let mut spans = if i == 0 {
                vec![qmark(), Span::styled(format!(" {r} "), bold())]
            } else {
                vec![Span::styled(format!("  {r} "), bold())]
            };
            if i + 1 == n {
                spans.extend(tail.iter().cloned());
            }
            Line::from(spans)
        })
        .collect()
}

/// The `❯ ` prompt while idle, or the REPL's `❯ [Ввод на лету]:` echo while a
/// turn runs (nothing at all while busy and nothing typed — as in the REPL).
pub(crate) fn prompt_block_classic(app: &App, width: u16, max_rows: usize) -> PromptBlock {
    let theme = &app.ui.theme;
    let w = width as usize;

    if app.is_busy {
        // The echo of the queue prompt is not an editor: clicks do not belong in it.
        app.set_input_box(0, 1, 0, 0, 0);
        if app.input.is_empty() {
            return PromptBlock { rows: Vec::new(), cursor: None };
        }
        // cli_ui._render_queue_input_display: label, then the text with a fake
        // block cursor, continuation rows marked with a gutter.
        let label_style = Style::default().fg(Color::Rgb(0x58, 0xa6, 0xff)).add_modifier(Modifier::BOLD);
        let chars: Vec<char> = app.input.chars().collect();
        let cur = app.cursor_pos.min(chars.len());
        let mut spans: Vec<Span<'static>> = vec![Span::styled("❯ [Ввод на лету]:", label_style), Span::raw(" ")];
        let gutter = "  │ ";
        let mut col = UnicodeWidthStr::width("❯ [Ввод на лету]: ");
        let mut rows: Vec<Line<'static>> = Vec::new();
        let flush = |spans: &mut Vec<Span<'static>>, rows: &mut Vec<Line<'static>>| {
            rows.push(Line::from(std::mem::take(spans)));
        };
        let emit = |s: String, style: Style, spans: &mut Vec<Span<'static>>, rows: &mut Vec<Line<'static>>, col: &mut usize| {
            for ch in s.chars() {
                let cw = ch.width().unwrap_or(0);
                if *col + cw > w {
                    flush(spans, rows);
                    *col = 0;
                }
                spans.push(Span::styled(ch.to_string(), style));
                *col += cw;
            }
        };
        let plain = Style::default().fg(Color::White);
        let block = Style::default().fg(Color::Black).bg(Color::White);
        for (i, ch) in chars.iter().enumerate() {
            if i == cur {
                let shown = if *ch == '\n' { "↵".to_string() } else { ch.to_string() };
                emit(shown, block, &mut spans, &mut rows, &mut col);
                if *ch == '\n' {
                    flush(&mut spans, &mut rows);
                    col = 0;
                    emit(gutter.to_string(), plain, &mut spans, &mut rows, &mut col);
                }
                continue;
            }
            if *ch == '\n' {
                flush(&mut spans, &mut rows);
                col = 0;
                emit(gutter.to_string(), plain, &mut spans, &mut rows, &mut col);
            } else {
                emit(ch.to_string(), plain, &mut spans, &mut rows, &mut col);
            }
        }
        if cur >= chars.len() {
            emit(" ".to_string(), block, &mut spans, &mut rows, &mut col);
        }
        flush(&mut spans, &mut rows);
        rows.push(Line::from(Span::styled(
            "(Enter: в очередь · Shift+Enter: новая строка · ↑: вернуть из очереди · Esc: стереть)",
            Style::default().add_modifier(Modifier::DIM),
        )));
        let skip = rows.len().saturating_sub(max_rows);
        return PromptBlock { rows: rows.into_iter().skip(skip).collect(), cursor: None };
    }

    let avail = w.saturating_sub(2).max(1);
    let layout = layout_input(&app.input, avail);
    let (cur_row, cur_col) = cursor_in_layout(&app.input, &layout, app.cursor_pos);
    let (sel_lo, sel_hi) = match app.sel_anchor {
        Some(a) if a != app.cursor_pos => (a.min(app.cursor_pos), a.max(app.cursor_pos)),
        _ => (0, 0),
    };
    let chars: Vec<char> = app.input.chars().collect();
    let sym = theme.user_prompt_symbol.add_modifier(Modifier::BOLD);

    let mut rows: Vec<Line<'static>> = Vec::new();
    for (i, r) in layout.iter().enumerate() {
        let prefix = if i == 0 { "❯ " } else { "  " };
        let mut spans = vec![Span::styled(prefix, sym)];
        let mut seg = String::new();
        let mut seg_sel = false;
        for (k, ch) in chars[r.start..r.end].iter().enumerate() {
            let idx = r.start + k;
            let sel = sel_hi > sel_lo && idx >= sel_lo && idx < sel_hi;
            if sel != seg_sel && !seg.is_empty() {
                let st = if seg_sel { theme.user_prompt.add_modifier(Modifier::REVERSED) } else { theme.user_prompt };
                spans.push(Span::styled(std::mem::take(&mut seg), st));
            }
            seg_sel = sel;
            seg.push(*ch);
        }
        if !seg.is_empty() {
            let st = if seg_sel { theme.user_prompt.add_modifier(Modifier::REVERSED) } else { theme.user_prompt };
            spans.push(Span::styled(seg, st));
        }
        rows.push(Line::from(spans));
    }

    // Keep the cursor row visible when the text is taller than the allowance. The
    // wheel can then peek further back without moving the caret: the peek is
    // measured from there, so it never scrolls past the top of the draft.
    let base_skip = if rows.len() > max_rows {
        (cur_row + 1).saturating_sub(max_rows).min(rows.len() - max_rows)
    } else {
        0
    };
    app.set_input_base_skip(base_skip);
    let skip = base_skip.saturating_sub(app.input_scroll.min(base_skip));
    let rows: Vec<Line<'static>> = rows.into_iter().skip(skip).take(max_rows).collect();
    let cursor = Some(((2 + cur_col) as u16, cur_row.saturating_sub(skip) as u16));
    // The mouse turns a click into a caret position through this box.
    app.set_input_box(2, avail, skip, rows.len(), 0);
    PromptBlock { rows, cursor }
}

// ── completion menu (prompt_toolkit's `completion-menu`) ───────────────────

fn menu_style(current: bool) -> Style {
    if current {
        Style::default()
            .fg(Color::Rgb(0x88, 0x88, 0x88))
            .bg(Color::Rgb(0xff, 0xff, 0xff))
            .add_modifier(Modifier::REVERSED)
    } else {
        Style::default().fg(Color::Black).bg(Color::Rgb(0xbb, 0xbb, 0xbb))
    }
}

fn meta_style(current: bool) -> Style {
    let bg = if current { Color::Rgb(0xaa, 0xaa, 0xaa) } else { Color::Rgb(0x99, 0x99, 0x99) };
    Style::default().fg(Color::Black).bg(bg)
}

/// What the open completion menu lists — (name, description) — and which item
/// is current, or `None` when no menu is open.
pub(crate) fn menu_items(app: &App) -> Option<(Vec<(String, String)>, usize)> {
    let (items, cur): (Vec<(String, String)>, usize) = if app.search_is_open() {
        (
            app.search_matches()
                .into_iter()
                .map(|(idx, preview)| (format!("#{}  {preview}", idx + 1), String::new()))
                .collect(),
            app.search_sel,
        )
    } else if app.palette_is_open() {
        (
            app.palette_matches()
                .into_iter()
                .map(|c| (c.name.clone(), c.help.clone()))
                .collect(),
            app.palette_idx,
        )
    } else if app.show_completions && !app.completions.is_empty() {
        (
            app.get_matched_completions()
                .into_iter()
                .map(|c| (c.name.clone(), c.help.clone()))
                .collect(),
            app.completion_idx,
        )
    } else if app.show_file_completions && !app.file_completions.is_empty() {
        (
            app.file_completions.iter().map(|p| (format!("@{p}"), String::new())).collect(),
            app.file_completion_idx,
        )
    } else {
        return None;
    };
    // An open palette still shows its query line when nothing matches — a blank
    // corner would read as "the shortcut did nothing".
    if items.is_empty() && !app.palette_is_open() && !app.search_is_open() {
        None
    } else {
        Some((items, cur))
    }
}

/// Rows of the open completion menu (commands or `@files`), if any.
pub(super) fn menu_rows(app: &App, width: u16) -> Vec<Line<'static>> {
    let Some((items, cur)) = menu_items(app) else { return Vec::new() };
    let cur = cur.min(items.len().saturating_sub(1));
    let name_w = items.iter().map(|(n, _)| UnicodeWidthStr::width(n.as_str())).max().unwrap_or(0) + 2;
    let meta_w = items.iter().map(|(_, m)| UnicodeWidthStr::width(m.as_str())).max().unwrap_or(0);
    let meta_w = if meta_w > 0 { meta_w + 2 } else { 0 };
    let max_total = (width as usize).saturating_sub(2);
    let top = if cur >= MENU_ROWS { cur + 1 - MENU_ROWS } else { 0 };

    let mut out = Vec::new();
    if let Some(query) = app.search.as_deref() {
        let hits = items.len();
        let tail = if hits == 0 {
            "ничего не найдено".to_string()
        } else {
            format!("{}/{} · Enter — перейти · Esc — закрыть", cur + 1, hits)
        };
        out.push(clip_line(
            Line::from(vec![
                Span::raw("  "),
                Span::styled("Поиск ", Style::default().add_modifier(Modifier::BOLD)),
                Span::styled(
                    format!("› {query}"),
                    Style::default().fg(Color::Rgb(0xE5, 0xC0, 0x7B)),
                ),
                Span::styled(
                    format!("   {tail}"),
                    Style::default().fg(Color::Rgb(0x88, 0x88, 0x88)),
                ),
            ]),
            max_total + 2,
        ));
    }
    if let Some(query) = app.palette.as_deref() {
        let matched = items.len();
        let tail = if matched == 0 {
            "ничего не найдено".to_string()
        } else {
            format!("{matched} шт. · Enter — вставить · Esc — закрыть")
        };
        out.push(clip_line(
            Line::from(vec![
                Span::raw("  "),
                Span::styled("Палитра ", Style::default().add_modifier(Modifier::BOLD)),
                Span::styled(
                    format!("› {query}"),
                    Style::default().fg(Color::Rgb(0xE5, 0xC0, 0x7B)),
                ),
                Span::styled(
                    format!("   {tail}"),
                    Style::default().fg(Color::Rgb(0x88, 0x88, 0x88)),
                ),
            ]),
            max_total + 2,
        ));
    }
    for (i, (name, meta)) in items.iter().enumerate().skip(top).take(MENU_ROWS) {
        let cur_row = i == cur;
        let mut spans = vec![Span::raw("  ")];
        let n = format!(" {name:<w$}", w = name_w - 1);
        spans.push(Span::styled(n, menu_style(cur_row)));
        if meta_w > 0 {
            spans.push(Span::styled(format!(" {meta:<w$}", w = meta_w - 1), meta_style(cur_row)));
        }
        out.push(clip_line(Line::from(spans), max_total + 2));
    }
    out
}


/// Wrap helper re-exported for tests that need the prompt's own row split.
pub fn wrap_prompt_text(text: &str, width: usize) -> Vec<String> {
    wrap_hard(text, width)
}
