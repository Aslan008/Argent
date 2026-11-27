use ratatui::{
    layout::{Alignment, Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Paragraph, Wrap},
    Frame,
};
use unicode_width::UnicodeWidthStr;

use super::panels::mmss;
use super::put_line;
use crate::app::{App, ImagePreview};

/// The window on one background command: what it is doing, what it printed, and
/// the way out. Its output is a terminal's, not a card's — the newest line at the
/// bottom, the wheel to go back, `PgUp` for a page.
pub(super) fn draw_bg_view(f: &mut Frame, area: Rect, app: &App) {
    let Some(view) = app.bg_view.as_ref() else { return };
    let pal = &app.ui.palette;
    if area.width < 24 || area.height < 7 {
        return;
    }
    let width = area.width.saturating_sub(4).min(120);
    let height = area.height.saturating_sub(2);
    let x = area.x + area.width.saturating_sub(width) / 2;
    let y = area.y + area.height.saturating_sub(height) / 2;
    let rect = Rect { x, y, width, height };

    f.render_widget(Clear, rect);
    let title = format!(" {} ", view.headline());
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(pal.accent))
        .title(Span::styled(
            clip_text(&title, width.saturating_sub(2) as usize),
            Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
        ));
    f.render_widget(block, rect);

    let inner_w = width.saturating_sub(2);
    // One line of state, the output, one line of keys.
    let body_h = height.saturating_sub(3);
    if inner_w == 0 || body_h == 0 {
        return;
    }
    app.bg_view_bounds.set((inner_w as usize, body_h as usize));

    let state = if !view.error.is_empty() {
        view.error.clone()
    } else {
        match view.status.as_str() {
            "running" => format!("▶ выполняется {} · вывод обновляется", mmss(view.elapsed)),
            "done" => format!(
                "✓ завершён · код {} · {}",
                view.code.map(|c| c.to_string()).unwrap_or_else(|| "?".to_string()),
                mmss(view.elapsed)
            ),
            "stopped" => "■ остановлен".to_string(),
            "opening" => "открываю окно…".to_string(),
            _ => "состояние неизвестно".to_string(),
        }
    };
    put_line(
        f.buffer_mut(),
        rect,
        y + 1,
        &Line::from(Span::styled(clip_text(&state, inner_w as usize), Style::default().fg(pal.muted))),
        inner_w,
    );

    let rows = view.window(inner_w as usize, body_h as usize);
    if rows.is_empty() || rows.iter().all(|r| r.trim().is_empty()) {
        let empty = if view.running() {
            "пока ничего не выведено — окно обновится само"
        } else {
            "вывод не сохранён (хвост держится только для последних задач)"
        };
        put_line(
            f.buffer_mut(),
            rect,
            y + 2,
            &Line::from(Span::styled(clip_text(empty, inner_w as usize), Style::default().fg(pal.muted))),
            inner_w,
        );
    } else {
        for (i, text) in rows.iter().enumerate() {
            let row = y + 2 + i as u16;
            if row >= y + height.saturating_sub(1) {
                break;
            }
            put_line(
                f.buffer_mut(),
                rect,
                row,
                &Line::from(Span::styled(text.clone(), Style::default().fg(pal.text))),
                inner_w,
            );
        }
    }

    let back = view.scroll;
    let hint = if back > 0 {
        format!("Esc — закрыть · колесо вниз / PgDn — к свежему (отступлено {back})")
    } else {
        "Esc — закрыть · колесо вверх / PgUp — прокрутить вывод".to_string()
    };
    put_line(
        f.buffer_mut(),
        rect,
        y + height.saturating_sub(1),
        &Line::from(Span::styled(clip_text(&hint, inner_w as usize), Style::default().fg(pal.muted))),
        inner_w,
    );
}

/// Truncate to `width` characters: the window clips rather than wraps its chrome.
pub(super) fn clip_text(text: &str, width: usize) -> String {
    let clean = text.replace('\n', " ");
    clean.chars().take(width).collect()
}

/// A picture filling the screen, centred, with its caption and the way out.
pub(super) fn draw_image_overlay(f: &mut Frame, area: Rect, app: &App, prev: &ImagePreview) {
    let pal = &app.ui.palette;
    f.render_widget(Clear, area);
    // Fit the picture to the window, do not crop it. Clipping a 320-column grid at the
    // window edge meant the right half of a screenshot simply was not on screen — and
    // what did fit was upscaled from whichever narrow grid was in the poll.
    let max_cols = area.width.max(1) as usize;
    let max_rows = area.height.saturating_sub(2).max(1) as usize;
    if prev.full.cols == 0 || prev.full.rows == 0 || area.height < 3 {
        return;
    }
    let mut cols = prev.full.cols.min(max_cols);
    let mut rows = ((prev.full.rows as f32) * (cols as f32) / (prev.full.cols as f32))
        .round()
        .max(1.0) as usize;
    if rows > max_rows {
        rows = max_rows;
        cols = ((prev.full.cols as f32) * (rows as f32) / (prev.full.rows as f32))
            .round()
            .max(1.0) as usize;
    }
    let x = area.x + (area.width.saturating_sub(cols as u16)) / 2;
    let y = area.y + (area.height.saturating_sub(rows as u16 + 2)) / 2;
    let lines = crate::cards::image_lines_scaled(&prev.full, cols);
    // No grid size in the caption: “120×34” read as “the picture is 120 pixels wide”,
    // which says how the terminal draws it, not how much of the frame is shown.
    // The last part is the honest escape hatch: half-blocks give the picture a
    // tenth of a screenshot's pixels, so readable text needs the real file.
    let hint = "O — открыть в системе  ·  Esc — закрыть";
    let caption = if prev.caption.is_empty() {
        hint.to_string()
    } else {
        format!("{}  ·  {hint}", prev.caption)
    };
    let caption: String = caption.chars().take(area.width as usize).collect();
    let caption_w = UnicodeWidthStr::width(caption.as_str()) as u16;
    let cx = area.x + (area.width.saturating_sub(caption_w)) / 2;
    let cy = (y + rows as u16 + 1).min(area.y + area.height - 1);
    let buf = f.buffer_mut();
    for (i, line) in lines.iter().enumerate().take(rows) {
        let row = y + i as u16;
        if row >= area.y + area.height {
            break;
        }
        buf.set_line(x, row, line, cols as u16);
    }
    buf.set_line(
        cx,
        cy,
        &Line::from(Span::styled(caption, Style::default().fg(pal.muted))),
        area.width,
    );
}

/// The window on one sub-agent: its task, files and its own dialogue.
///
/// A worker's lines never enter the chat: a swarm of four would bury the conversation,
/// and the question “what is #3 doing?” is about one agent, not all of them.
pub(super) fn draw_sub_view(f: &mut Frame, area: Rect, app: &App) {
    let Some(view) = app.sub_view.as_ref() else { return };
    let pal = &app.ui.palette;
    if area.width < 24 || area.height < 7 {
        return;
    }
    let width = area.width.saturating_sub(4).min(140);
    let height = area.height.saturating_sub(2);
    let x = area.x + area.width.saturating_sub(width) / 2;
    let y = area.y + area.height.saturating_sub(height) / 2;
    let rect = Rect { x, y, width, height };

    f.render_widget(Clear, rect);
    let title = format!(" {} ", view.headline());
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(pal.accent))
        .title(Span::styled(
            clip_text(&title, width.saturating_sub(2) as usize),
            Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
        ));
    f.render_widget(block, rect);

    let inner_w = width.saturating_sub(2);
    // The border takes one row at the top and the key line one at the bottom.
    let body_h = height.saturating_sub(2);
    if inner_w == 0 || body_h == 0 {
        return;
    }
    app.sub_view_bounds.set((inner_w as usize, body_h as usize));

    for (i, text) in view.window(inner_w as usize, body_h as usize).iter().enumerate() {
        let row = y + 1 + i as u16;
        if row >= y + height - 1 {
            break;
        }
        put_line(
            f.buffer_mut(),
            rect,
            row,
            &Line::from(Span::styled(clip_text(text, inner_w as usize), Style::default().fg(pal.text))),
            inner_w,
        );
    }

    let keys = if view.running() {
        "Esc — закрыть · колесо/PgUp — листать · /agents stop <N> — остановить"
    } else {
        "Esc — закрыть · колесо/PgUp — листать"
    };
    put_line(
        f.buffer_mut(),
        rect,
        y + height - 1,
        &Line::from(Span::styled(clip_text(keys, inner_w as usize), Style::default().fg(pal.muted))),
        inner_w,
    );
}

/// A small floating explanation under the pointer. Deliberately drawn on top of
/// everything (a tooltip, not a modal): it disappears when the pointer moves.
pub(super) fn draw_tooltip(f: &mut Frame, app: &App, mx: u16, my: u16, text: &str) {
    let p = &app.ui.palette;
    let area = f.area();
    let all_lines: Vec<&str> = text.lines().collect();
    let visible = all_lines.iter().filter(|l| !l.trim().is_empty()).count();
    if visible == 0 {
        return;
    }
    let longest = all_lines.iter().map(|l| UnicodeWidthStr::width(*l)).max().unwrap_or(0);
    let width = (longest as u16 + 4).clamp(16, area.width.saturating_sub(2).max(16));
    let height = (all_lines.len() as u16 + 2).clamp(3, area.height.max(3));
    let x = mx.min(area.x + area.width.saturating_sub(width));
    let y = if my > height {
        my - height
    } else {
        (my + 1).min(area.y + area.height.saturating_sub(height))
    };
    // Never cover the toolbar: it is the one line that must stay readable while
    // a hint is open. If the hint would reach it, slide the hint up.
    let toolbar_row = area.y + area.height.saturating_sub(1);
    let y = y.min(toolbar_row.saturating_sub(height)).max(area.y);
    let rect = Rect { x, y, width, height };
    f.render_widget(Clear, rect);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.accent))
        .style(Style::default().bg(p.surface_hi).fg(p.text));
    let paragraph = Paragraph::new(text.to_string())
        .block(block)
        .wrap(Wrap { trim: false });
    f.render_widget(paragraph, rect);
}

// Kept for callers that draw a standalone note over the whole frame.
#[allow(dead_code)]
fn too_small_note(f: &mut Frame) {
    let area = f.area();
    let note: String = "Окно: терминал слишком мал.".chars().take(area.width.max(1) as usize).collect();
    f.render_widget(Clear, area);
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1)])
        .split(area);
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(note, Style::default().fg(Color::Red)))).alignment(Alignment::Left),
        chunks[0],
    );
}

