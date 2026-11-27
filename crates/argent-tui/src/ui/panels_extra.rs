use ratatui::{
    style::{Color, Modifier, Style},
    text::{Line, Span},
};
use unicode_width::UnicodeWidthStr;

use super::overlays::clip_text;
use super::panels::mmss;
use crate::ansi::clip_line;
use crate::app::{App, ClickAction};

// ── queue panel and attachment strip ────────────────────────────────────────

/// A clickable row of a panel drawn above the prompt: `(row, x, width, action)`.
pub(crate) type StripClick = (usize, u16, u16, ClickAction);

/// The queued messages, above the prompt where they can actually be reached.
///
/// The REPL's box used to sit inside the chat: it was a picture of the queue,
/// not a control — nothing could be clicked, and a person had to know that
/// `/queue edit 2 …` existed to change anything. Every row here is a button.
/// How many queued messages the panel shows at once. The rest are reachable with
/// the wheel over the panel, or with `/queue <№>`.
pub(crate) const QUEUE_ROWS: usize = 6;

pub(crate) fn queue_panel(app: &App, width: u16) -> (Vec<Line<'static>>, Vec<StripClick>) {
    let w = width as usize;
    if app.message_queue.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let dim = Style::default().add_modifier(Modifier::DIM);
    let n = app.message_queue.len();
    let head = format!("Очередь сообщений ({n})");
    let hint = if app.queue_edit.is_some() {
        "  · Enter — заменить · Esc — отменить"
    } else {
        "  · клик — править · ⏎ — сейчас · ✕ — убрать"
    };
    // The hint used to share the header row, where a narrow window clipped it away
    // and left a panel that never said how to use it. It gets its own row now.
    let mut rows: Vec<Line<'static>> = Vec::new();
    if head.chars().count() + hint.chars().count() <= w {
        rows.push(Line::from(vec![
            Span::styled(head, Style::default().add_modifier(Modifier::BOLD)),
            Span::styled(hint, dim),
        ]));
    } else {
        rows.push(Line::from(Span::styled(
            head,
            Style::default().add_modifier(Modifier::BOLD),
        )));
        if w >= 22 {
            rows.push(clip_line(
                Line::from(Span::styled(hint.trim_start().to_string(), dim)),
                w,
            ));
        }
    }

    let hidden = n.saturating_sub(QUEUE_ROWS);
    let top = app.queue_scroll.min(hidden);
    let mut clicks: Vec<StripClick> = Vec::new();
    for (i, msg) in app.message_queue.iter().enumerate().skip(top).take(QUEUE_ROWS) {
        let editing = app.queue_edit == Some(i);
        let num = format!("{}{}. ", if editing { "✎" } else { " " }, i + 1);
        // A waiting message says why it waits; everything after the text must fit.
        let badge = msg.badge().unwrap_or_default();
        // Exactly what the badge span below occupies: one space and the badge.
        // Reserving two spaces left every badged row one cell short, which put the
        // ✕ outside its own click target — a click on it edited the message instead.
        let badge_w = if badge.is_empty() {
            0
        } else {
            UnicodeWidthStr::width(badge.as_str()) + 1
        };
        // Two cells on the right: ⏎ (send now) and ✕ (drop).
        let body_w = w.saturating_sub(UnicodeWidthStr::width(num.as_str()) + badge_w + 2);
        let flat: String = msg.text.replace('\n', " ");
        let mut body = String::new();
        let mut cur_w = 0usize;
        for ch in flat.chars() {
            let cw = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
            if cur_w + cw > body_w {
                break;
            }
            body.push(ch);
            cur_w += cw;
        }
        while cur_w < body_w {
            body.push(' ');
            cur_w += 1;
        }
        let style = if editing {
            Style::default().fg(Color::Rgb(0xff, 0x9d, 0x00))
        } else {
            Style::default().fg(Color::Indexed(7))
        };
        let mut spans = vec![
            Span::styled(num, dim),
            Span::styled(crate::ansi::strip_ansi(&body), style),
        ];
        if !badge.is_empty() {
            spans.push(Span::styled(
                format!(" {badge}"),
                Style::default()
                    .fg(Color::Rgb(0x58, 0xa6, 0xff))
                    .add_modifier(Modifier::DIM),
            ));
        }
        // ⏎ sends this message now, stopping the turn in the way. It sits one cell
        // from ✕ on purpose: a click on the row body still means "edit", so the two
        // cannot be hit by accident.
        spans.push(Span::styled(
            "⏎",
            Style::default().fg(Color::Rgb(0x5f, 0xd7, 0x5f)).add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(
            "✕",
            Style::default().fg(Color::Rgb(0xff, 0x5f, 0x5f)).add_modifier(Modifier::BOLD),
        ));
        let row = rows.len();
        // The row edits; the two cells on the right send now and delete.
        clicks.push((row, 0, (w as u16).saturating_sub(2), ClickAction::EditQueue(i)));
        clicks.push((row, (w as u16).saturating_sub(2), 1, ClickAction::SendQueueNow(i)));
        clicks.push((row, (w as u16).saturating_sub(1), 1, ClickAction::DropQueue(i)));
        rows.push(clip_line(Line::from(spans), w));
    }
    if hidden > 0 {
        // Said out loud: a queue that silently hides its tail is a queue that loses
        // messages, and the wheel is not discoverable on its own.
        rows.push(clip_line(
            Line::from(Span::styled(
                format!("  …и ещё {hidden} · колесо или /queue"),
                dim,
            )),
            w,
        ));
    }

    (rows, clicks)
}

// ── sub-agents ─────────────────────────────────────────────────────────────────

/// Строки панели субагентов и кнопки внутри них.
pub(crate) struct SubPanel {
    pub rows: Vec<Line<'static>>,
    /// Строка заголовка: клик сворачивает/разворачивает список.
    pub header_row: Option<usize>,
    /// Строки агентов: строка → id, окно которого она открывает.
    pub agent_rows: Vec<(usize, u64)>,
    /// Строки с ⏹ и id, который эта кнопка останавливает.
    pub stop_rows: Vec<(usize, u64)>,
}

impl SubPanel {
    pub(super) fn empty() -> Self {
        Self { rows: Vec::new(), header_row: None, agent_rows: Vec::new(), stop_rows: Vec::new() }
    }
}

/// Субагенты этой сессии: свернутая — одна строка, развёрнутая — все, работающие сверху.
///
/// Строка открывает окно самого агента: его диалог живёт там и в чат не попадает.
pub(crate) fn subagents_rows(app: &App, width: u16, max_rows: usize) -> SubPanel {
    let runs = &app.status.subagents;
    if runs.is_empty() || max_rows < 1 {
        return SubPanel::empty();
    }
    let folded = app.sub_folded;
    let (muted, accent, text, ok, bad) = if app.ui.is_premium() {
        let p = &app.ui.palette;
        (p.muted, p.accent, p.text, p.ok, p.danger)
    } else {
        (
            Color::Rgb(0x88, 0x88, 0x88),
            Color::Rgb(0xff, 0xb3, 0x00),
            Color::Reset,
            Color::Rgb(0x4c, 0xaf, 0x50),
            Color::Rgb(0xe0, 0x52, 0x52),
        )
    };
    let running = runs.iter().filter(|r| r.running()).count();
    let finished = runs.len() - running;
    let mut head = vec![
        Span::styled(
            if folded { "  \u{25b8} Субагенты " } else { "  \u{25be} Субагенты " },
            Style::default().fg(muted).add_modifier(Modifier::BOLD),
        ),
        Span::styled(runs.len().to_string(), Style::default().fg(muted)),
        Span::styled(
            format!("  \u{b7}  {running} работают \u{b7} {finished} готово"),
            Style::default().fg(muted),
        ),
    ];
    if folded {
        // Свёрнутая строка всe равно отвечает «что сейчас»: имя и последняя строка.
        if let Some(run) = runs.iter().find(|r| r.running()) {
            head.push(Span::styled("  \u{b7}  ", Style::default().fg(muted)));
            head.push(Span::styled(run.label(), Style::default().fg(text)));
            if !run.last.is_empty() {
                let room = (width as usize).saturating_sub(60).max(12);
                head.push(Span::styled(
                    format!("  {}", clip_text(&run.last, room)),
                    Style::default().fg(muted),
                ));
            }
        }
        let mut panel = SubPanel::empty();
        panel.header_row = Some(0);
        panel.rows.push(clip_line(Line::from(head), width as usize));
        return panel;
    }
    let mut rows = vec![clip_line(Line::from(head), width as usize)];
    let mut agent_rows: Vec<(usize, u64)> = Vec::new();
    let mut stop_rows: Vec<(usize, u64)> = Vec::new();
    let room = max_rows.saturating_sub(1);
    let mut visible = runs.len().min(room);
    if runs.len() > visible && room > 1 {
        visible = room - 1;
    }
    for run in runs.iter().take(visible) {
        let colour = if run.running() {
            accent
        } else if run.status == "failed" {
            bad
        } else {
            ok
        };
        let detail = if run.running() {
            if run.last.is_empty() {
                "работает".to_string()
            } else {
                run.last.clone()
            }
        } else {
            let mut parts: Vec<String> = Vec::new();
            if run.files > 0 {
                parts.push(format!("{} файлов", run.files));
            }
            if run.patch {
                parts.push("патч".to_string());
            }
            if parts.is_empty() {
                parts.push(run.status.clone());
            }
            parts.join(" \u{b7} ")
        };
        let task = if run.task.is_empty() { String::new() } else { format!(" \u{b7} {}", run.task) };
        // ⏹ всегда в одной и той же колонке, текст под него не заходит.
        let text_room = (width as usize).saturating_sub(2);
        let line = clip_line(
            Line::from(vec![
                Span::styled(format!("  {} ", run.mark()), Style::default().fg(colour)),
                Span::styled(run.label(), Style::default().fg(text).add_modifier(Modifier::BOLD)),
                Span::styled(format!(" \u{b7} {}", mmss(run.elapsed)), Style::default().fg(muted)),
                Span::styled(format!(" \u{b7} {detail}{task}"), Style::default().fg(muted)),
            ]),
            text_room,
        );
        let pad = text_room.saturating_sub(line.width());
        let mut spans = line.spans.clone();
        spans.push(Span::raw(" ".repeat(pad)));
        if run.running() {
            let armed = app.pending_sub_stop == Some(run.id);
            spans.push(Span::styled(
                "\u{23f9}",
                Style::default().fg(if armed { bad } else { muted }),
            ));
            stop_rows.push((rows.len(), run.id));
        } else {
            spans.push(Span::raw(" "));
        }
        agent_rows.push((rows.len(), run.id));
        rows.push(Line::from(spans));
    }
    if runs.len() > visible && rows.len() < max_rows {
        rows.push(clip_line(
            Line::from(Span::styled(
                format!("    \u{2026} ещё {}", runs.len() - visible),
                Style::default().fg(muted),
            )),
            width as usize,
        ));
    }
    SubPanel { rows, header_row: Some(0), agent_rows, stop_rows }
}

/// The pictures attached to the next message: a strip of previews.
///
/// Each one opens on a click and carries a ✕ in its corner, so an accidental
/// paste can be taken back without hunting for a command.
///
/// The preview is drawn from the wide frame Python sends, averaged down to the
/// Compact attachment chips above the prompt (`▎ 🖼 <label>  ✕`), with click to preview
/// full-screen and `✕` to detach.
pub(crate) fn attachment_strip(app: &App, width: u16) -> (Vec<Line<'static>>, Vec<StripClick>) {
    let w = width as usize;
    if app.attachments.is_empty() || w == 0 {
        return (Vec::new(), Vec::new());
    }
    let p = &app.ui.palette;
    let mut rows: Vec<Line<'static>> = Vec::new();
    let mut shows: Vec<StripClick> = Vec::new();
    let mut drops: Vec<StripClick> = Vec::new();
    let mut cur: Vec<Span<'static>> = Vec::new();
    let mut x = 0usize;

    let max_label = w.saturating_sub(10).max(6);
    for (i, a) in app.attachments.iter().enumerate() {
        let raw_label = if a.label.trim().is_empty() {
            format!("Изображение #{}", i + 1)
        } else {
            a.label.trim().to_string()
        };
        let label = clip_text(&raw_label, max_label);
        let body = format!(" 🖼 {label}  ");
        let chip_w = 1 + UnicodeWidthStr::width(body.as_str()) + 2; // `▎` + body + `✕ `
        let gap = usize::from(x > 0);
        if x > 0 && x + gap + chip_w > w {
            rows.push(Line::from(std::mem::take(&mut cur)));
            x = 0;
        }
        if x > 0 {
            cur.push(Span::raw(" "));
            x += 1;
        }
        let row_idx = rows.len();
        let chip_x = x as u16;
        let drop_x = (x + 1 + UnicodeWidthStr::width(body.as_str())) as u16;
        cur.push(Span::styled("▎", Style::default().fg(p.accent).bg(p.surface)));
        cur.push(Span::styled(body, Style::default().fg(p.text).bg(p.surface)));
        cur.push(Span::styled(
            "✕",
            Style::default().fg(p.danger).bg(p.surface).add_modifier(Modifier::BOLD),
        ));
        cur.push(Span::styled(" ", Style::default().bg(p.surface)));
        shows.push((row_idx, chip_x, chip_w as u16, ClickAction::ShowAttachment(i)));
        drops.push((row_idx, drop_x, 2, ClickAction::DropAttachment(i)));
        x += chip_w;
    }
    if !cur.is_empty() {
        rows.push(Line::from(cur));
    }
    let mut clicks = shows;
    clicks.extend(drops);
    (rows, clicks)
}

