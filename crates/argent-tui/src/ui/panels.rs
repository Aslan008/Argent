use ratatui::{
    style::{Color, Modifier, Style},
    text::{Line, Span},
};

use crate::ansi::clip_line;
use crate::app::App;

// ── the agent's checklist ───────────────────────────────────────────────────

/// Rows of the agent's checklist (`todo_write`), drawn between the chat and the prompt.
///
/// Finished work is history: it folds into one «✓ N готово» row, opened on a
/// click. Screen space then goes to what is left — the step being worked on and
/// the ones after it — carrying how long the current one has been running, since
/// that is the one number a person watching an unattended run needs.
pub(crate) fn todo_rows(app: &App, width: u16, max_rows: usize) -> Vec<Line<'static>> {
    let todos = &app.status.todos;
    let folded = app.todos_folded;
    // Filled again below; a stale row would make a click open a sub-agent that is
    // not on screen (a folded panel draws none of them).
    app.todos_sub_rows.borrow_mut().clear();
    if todos.is_empty() || max_rows < if folded { 1 } else { 2 } {
        return Vec::new();
    }
    let (muted, accent, ok, text) = if app.ui.is_premium() {
        let p = &app.ui.palette;
        (p.muted, p.accent, p.ok, p.text)
    } else {
        (Color::Rgb(0x88, 0x88, 0x88), Color::Rgb(0xff, 0xb3, 0x00), Color::Rgb(0x4c, 0xaf, 0x50), Color::Reset)
    };
    let done = todos.iter().filter(|t| t.is_done()).count();
    // The header is the fold button: `▾` open, `▸` folded. Folded, it also says what is going on now.
    let mut head = vec![
        Span::styled(if folded { "  ▸ Задачи " } else { "  ▾ Задачи " }, Style::default().fg(muted).add_modifier(Modifier::BOLD)),
        Span::styled(format!("{done}/{}", todos.len()), Style::default().fg(muted)),
    ];
    if folded {
        let now = todos.iter().find(|t| t.is_active()).or_else(|| todos.iter().find(|t| !t.is_done()));
        if let Some(t) = now {
            head.push(Span::styled("  ·  ", Style::default().fg(muted)));
            head.push(Span::styled(t.content.clone(), Style::default().fg(text)));
            if let Some((label, _)) = step_elapsed(t.since) {
                head.push(Span::styled(label, Style::default().fg(muted)));
            }
        }
        return style_todo_panel(app, vec![clip_line(Line::from(head), width as usize)], width);
    }
    let mut rows = vec![clip_line(Line::from(head), width as usize)];
    let mut room = max_rows - 1;

    if done > 0 && room > 0 {
        let open = app.todos_done_expanded;
        rows.push(clip_line(
            Line::from(vec![
                Span::styled(if open { "  ▾ " } else { "  ▸ " }, Style::default().fg(muted)),
                Span::styled(format!("✓ {done} готово"), Style::default().fg(ok)),
                Span::styled(
                    if open { "" } else { "  · клик — показать" },
                    Style::default().fg(muted),
                ),
            ]),
            width as usize,
        ));
        room -= 1;
        if open {
            for t in todos.iter().filter(|t| t.is_done()) {
                if room == 0 {
                    break;
                }
                rows.push(clip_line(
                    Line::from(vec![
                        Span::styled("  ✓ ", Style::default().fg(ok)),
                        Span::styled(
                            t.content.clone(),
                            Style::default().fg(muted).add_modifier(Modifier::CROSSED_OUT),
                        ),
                    ]),
                    width as usize,
                ));
                room -= 1;
            }
        }
    }

    let rest: Vec<&crate::app::TodoItem> = todos.iter().filter(|t| !t.is_done()).collect();
    if rest.is_empty() || room == 0 {
        return rows;
    }
    // The active step is the question this panel answers, so the window follows
    // it rather than starting from the top. Clipping is said out loud: a plan
    // with a silent hole is worse than a short one.
    let focus = rest.iter().position(|t| t.is_active()).unwrap_or(0);
    let fits = rest.len() <= room;
    let list_room = if fits { room } else { room.saturating_sub(1) }.max(1);
    let base_start = if rest.len() <= list_room {
        0
    } else {
        focus.saturating_sub(1).min(rest.len() - list_room)
    };
    let max_start = rest.len().saturating_sub(list_room);
    // How far the wheel may move this window: back to the first step, forward to
    // the last one. Past the list it does nothing, so a stray flick is harmless.
    app.todos_scroll_bounds
        .set((base_start as i32, (max_start - base_start) as i32));
    let shift = app
        .todos_scroll
        .clamp(-((max_start - base_start) as i32), base_start as i32);
    let start = ((base_start as i32) - shift).clamp(0, max_start as i32) as usize;
    let end = (start + list_room).min(rest.len());

    for t in rest.iter().take(end).skip(start) {
        let (mark, mark_style, text_style) = if t.is_active() {
            (
                "  ▶ ",
                Style::default().fg(accent).add_modifier(Modifier::BOLD),
                Style::default().fg(text).add_modifier(Modifier::BOLD),
            )
        } else {
            ("  ○ ", Style::default().fg(muted), Style::default().fg(text))
        };
        let mut spans = vec![
            Span::styled(mark, mark_style),
            Span::styled(t.content.clone(), text_style),
        ];
        if t.is_active() {
            if let Some((label, style)) = step_elapsed(t.since) {
                spans.push(Span::styled(label, style));
            }
        }
        rows.push(clip_line(Line::from(spans), width as usize));
    }

    let hidden_before = start;
    let hidden_after = rest.len() - end;
    if (hidden_before > 0 || hidden_after > 0) && rows.len() < max_rows {
        let mut parts = Vec::new();
        if hidden_before > 0 {
            parts.push(format!("{hidden_before} выше"));
        }
        if hidden_after > 0 {
            parts.push(format!("{hidden_after} ниже"));
        }
        if app.todos_scroll_bounds.get().0 > 0 || app.todos_scroll_bounds.get().1 > 0 {
            parts.push("колесо".to_string());
        }
        rows.push(clip_line(
            Line::from(Span::styled(
                format!("    … {}", parts.join(" · ")),
                Style::default().fg(muted),
            )),
            width as usize,
        ));
    }

    // Delegated work has a plan of its own. Showing only the main list left the
    // interesting part of an unattended run — what the sub-agent is doing — invisible.
    let mut sub_rows: Vec<(u16, usize)> = Vec::new();
    for (i, sub) in app.status.todos_sub.iter().enumerate() {
        if rows.len() >= max_rows {
            break;
        }
        let open = app.todos_sub_open.get(i).copied().unwrap_or(false);
        let mut spans = vec![
            Span::styled(if open { "  ▾ ↳ " } else { "  ▸ ↳ " }, Style::default().fg(muted)),
            Span::styled(
                sub.name.clone(),
                Style::default().fg(text).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(" {}/{}", sub.done(), sub.items.len()),
                Style::default().fg(muted),
            ),
        ];
        if let Some(t) = sub.current() {
            spans.push(Span::styled("  ·  ", Style::default().fg(muted)));
            spans.push(Span::styled(t.content.clone(), Style::default().fg(text)));
            if let Some((label, _)) = step_elapsed(t.since) {
                spans.push(Span::styled(label, Style::default().fg(muted)));
            }
        }
        sub_rows.push((rows.len() as u16, i));
        rows.push(clip_line(Line::from(spans), width as usize));
        if open {
            for t in &sub.items {
                if rows.len() >= max_rows {
                    break;
                }
                let (mark, style) = if t.is_done() {
                    ("    ✓ ", Style::default().fg(ok))
                } else if t.is_active() {
                    ("    ▶ ", Style::default().fg(accent).add_modifier(Modifier::BOLD))
                } else {
                    ("    ○ ", Style::default().fg(muted))
                };
                rows.push(clip_line(
                    Line::from(vec![
                        Span::styled(mark, style),
                        Span::styled(t.content.clone(), Style::default().fg(text)),
                    ]),
                    width as usize,
                ));
            }
        }
    }
    app.todos_sub_rows.borrow_mut().clear();
    app.todos_sub_rows.borrow_mut().extend(sub_rows);
    style_todo_panel(app, rows, width)
}

fn style_todo_panel(app: &App, rows: Vec<Line<'static>>, width: u16) -> Vec<Line<'static>> {
    if !app.ui.is_premium() {
        return rows;
    }
    let p = &app.ui.palette;
    let rail = Span::styled("▎", Style::default().fg(p.accent).bg(p.surface));
    rows.into_iter()
        .map(|line| {
            let mut spans = Vec::with_capacity(line.spans.len() + 1);
            spans.push(rail.clone());
            for s in line.spans {
                let st = if s.style.bg.is_none() {
                    s.style.bg(p.surface)
                } else {
                    s.style
                };
                spans.push(Span::styled(s.content, st));
            }
            crate::premium::panel_row(clip_line(Line::from(spans), width as usize), width as usize, p.surface)
        })
        .collect()
}

/// After this long the current step stops looking like normal work.
const STEP_HANG_SECONDS: f64 = 600.0;

/// How long the step has been running; a warning once it looks stuck.
fn step_elapsed(since: Option<f64>) -> Option<(String, Style)> {
    let since = since?;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_secs_f64();
    let secs = (now - since).max(0.0);
    let label = fmt_step_time(secs);
    if secs >= STEP_HANG_SECONDS {
        Some((
            format!("  ·  {label} · долго"),
            Style::default().fg(Color::Rgb(0xff, 0x9d, 0x00)).add_modifier(Modifier::BOLD),
        ))
    } else {
        Some((format!("  ·  {label}"), Style::default().add_modifier(Modifier::DIM)))
    }
}

pub(crate) fn fmt_step_time(secs: f64) -> String {
    let s = secs as u64;
    if s < 60 {
        format!("{s}с")
    } else if s < 3600 {
        format!("{}м {:02}с", s / 60, s % 60)
    } else {
        format!("{}ч {:02}м", s / 3600, (s % 3600) / 60)
    }
}

// ── background commands ────────────────────────────────────────────────────────

/// The background panel's rows plus the controls that live inside them.
pub(crate) struct BgPanel {
    pub rows: Vec<Line<'static>>,
    /// Row of the nested "Завершённые" fold header, when it is drawn.
    pub done_header: Option<usize>,
    /// Finished rows that open their output, each with the pid it opens.
    pub done_rows: Vec<(usize, String)>,
    /// Running rows, each with the pid whose window a click opens.
    pub task_rows: Vec<(usize, String)>,
    /// Running rows that carry the ⏹ stop button, each with the pid it stops.
    pub stop_rows: Vec<(usize, String)>,
}

impl BgPanel {
    pub(super) fn empty() -> Self {
        Self {
            rows: Vec::new(),
            done_header: None,
            done_rows: Vec::new(),
            task_rows: Vec::new(),
            stop_rows: Vec::new(),
        }
    }
}

/// Rows of the background commands, drawn under the checklist.
///
/// Nothing at all when nothing runs: this is a glance at work in progress, not a
/// permanent panel. Folded it is one row that still says what is going on. Open,
/// it lists the running commands and a nested "Завершённые" fold — folded too,
/// because what has finished is history, not news.
pub(crate) fn background_rows(app: &App, width: u16, max_rows: usize) -> BgPanel {
    let tasks = &app.status.background;
    let folded = app.bg_folded;
    let done_total = app.status.background_done.max(app.status.bg_done.len());
    // A running command — or history worth opening — earns the row. Without this,
    // the panel would vanish the moment the last process exits, taking the way
    // back to its output with it.
    if (tasks.is_empty() && done_total == 0) || max_rows < if folded { 1 } else { 2 } {
        return BgPanel::empty();
    }
    let (muted, accent, text, ok, bad) = if app.ui.is_premium() {
        let p = &app.ui.palette;
        (p.muted, p.accent, p.text, p.ok, p.warn)
    } else {
        (
            Color::Rgb(0x88, 0x88, 0x88),
            Color::Rgb(0xff, 0xb3, 0x00),
            Color::Reset,
            Color::Rgb(0x4c, 0xaf, 0x50),
            Color::Rgb(0xe0, 0x52, 0x52),
        )
    };
    let mut head = vec![
        Span::styled(
            if folded { "  ▸ Фоновые задачи " } else { "  ▾ Фоновые задачи " },
            Style::default().fg(muted).add_modifier(Modifier::BOLD),
        ),
        Span::styled(tasks.len().to_string(), Style::default().fg(muted)),
    ];
    if folded {
        // Folded, the header still answers "what is going on?" without a click.
        let tail = match tasks.first() {
            Some(task) => Some(task.command.clone()),
            None => Some(format!("завершено {done_total}")),
        };
        if let Some(tail) = tail {
            head.push(Span::styled("  ·  ", Style::default().fg(muted)));
            head.push(Span::styled(tail, Style::default().fg(text)));
        }
        return BgPanel { rows: vec![clip_line(Line::from(head), width as usize)], ..BgPanel::empty() };
    }
    let mut rows = vec![clip_line(Line::from(head), width as usize)];
    let mut task_rows: Vec<(usize, String)> = Vec::new();
    let mut stop_rows: Vec<(usize, String)> = Vec::new();
    let room = max_rows.saturating_sub(1);
    let mut used = 0usize;
    // Reserve a row for the "… ещё" note whenever something has to be cut: a list
    // that silently stops at the edge looks complete.
    let mut visible = tasks.len().min(room);
    if tasks.len() > visible && room > 1 {
        visible = room - 1;
    }
    for task in tasks.iter().take(visible) {
        // A process with a terminal of its own can be answered; the glyph says so.
        let mark = if task.pty { "⌨" } else { "●" };
        task_rows.push((rows.len(), task.pid.clone()));
        // The ⏹ sits in the same column on every row, so it can be clicked without
        // guessing where the command text ends. Text is clipped to make room for it:
        // a stop button the command name can push off the edge is not a button.
        let text_room = (width as usize).saturating_sub(2);
        let head = clip_line(
            Line::from(vec![
                Span::styled(format!("  {mark} "), Style::default().fg(accent)),
                Span::styled(task.command.clone(), Style::default().fg(text)),
                Span::styled(
                    format!("  · pid {} · {}", task.pid, mmss(task.elapsed)),
                    Style::default().fg(muted),
                ),
            ]),
            text_room,
        );
        let pad = text_room.saturating_sub(head.width());
        let mut spans = head.spans.clone();
        spans.push(Span::raw(" ".repeat(pad)));
        // Armed twice in a row for the same row: bright red, it is about to happen.
        let armed = app.pending_stop.as_deref() == Some(task.pid.as_str());
        let colour = if armed { Color::Rgb(0xe0, 0x52, 0x52) } else { muted };
        spans.push(Span::styled("⏹", Style::default().fg(colour)));
        stop_rows.push((rows.len(), task.pid.clone()));
        rows.push(Line::from(spans));
        used += 1;
    }
    if tasks.len() > visible && used < room {
        rows.push(clip_line(
            Line::from(Span::styled(
                format!("    … ещё {}", tasks.len() - visible),
                Style::default().fg(muted),
            )),
            width as usize,
        ));
        used += 1;
    }
    let mut done_header = None;
    let mut done_rows = Vec::new();
    // A header that could not show a single entry is worse than no header.
    if done_total > 0 && room.saturating_sub(used) >= 2 {
        done_header = Some(rows.len());
        rows.push(clip_line(
            Line::from(vec![
                Span::styled(
                    if app.bg_done_folded { "    ▸ Завершённые " } else { "    ▾ Завершённые " },
                    Style::default().fg(muted).add_modifier(Modifier::BOLD),
                ),
                Span::styled(done_total.to_string(), Style::default().fg(muted)),
            ]),
            width as usize,
        ));
        used += 1;
        if !app.bg_done_folded {
            let space = room.saturating_sub(used);
            // Newest first: the one that just finished is the interesting one.
            for item in app.status.bg_done.iter().rev().take(space) {
                let (mark, style) = if item.succeeded() {
                    ("✓", Style::default().fg(ok))
                } else {
                    ("✗", Style::default().fg(bad))
                };
                let code = item.code.map(|c| c.to_string()).unwrap_or_else(|| "?".to_string());
                done_rows.push((rows.len(), item.pid.clone()));
                rows.push(clip_line(
                    Line::from(vec![
                        Span::styled(format!("      {mark} "), style),
                        Span::styled(format!("{code}  "), style),
                        Span::styled(item.command.clone(), Style::default().fg(text)),
                        Span::styled(format!("  · {}", mmss(item.secs)), Style::default().fg(muted)),
                    ]),
                    width as usize,
                ));
            }
        }
    }
    BgPanel { rows, done_header, done_rows, task_rows, stop_rows }
}

/// `0:42` / `7s` — the shape the CLI already uses for a running job.
pub(super) fn mmss(secs: u64) -> String {
    if secs >= 60 {
        format!("{}:{:02}", secs / 60, secs % 60)
    } else {
        format!("{secs}s")
    }
}

