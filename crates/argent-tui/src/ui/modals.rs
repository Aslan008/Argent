use ratatui::{
    style::{Color, Modifier, Style},
    text::{Line, Span},
};
use unicode_width::UnicodeWidthStr;

use super::prompt::{title_lines, title_rows};
use crate::ansi::clip_line;
use crate::app::{App, ApprovalData, ClickAction, ModelStudioData, SelectModalData, ThinkingStudioData, STUDIO_ROLE_LABELS};

// ── questionary-style prompts ───────────────────────────────────────────────

fn answer_pointer(selected: bool) -> Span<'static> {
    Span::raw(if selected { " » " } else { "   " })
}

/// The approval question, drawn as a framed, unmissable block instead of a line
/// that blends into the transcript. A question the user has to answer must not
/// look like output they can scroll past.
pub(super) fn approval_rows(app: &App, a: &ApprovalData, width: u16) -> Vec<Line<'static>> {
    let p = &app.ui.palette;
    let avail = width as usize;
    if avail < 12 {
        return approval_body(app, a, width);
    }
    let inner = avail - 4;
    let border = Style::default().fg(p.warn);
    let label = if a.destructive {
        "! ТРЕБУЕТСЯ ПОДТВЕРЖДЕНИЕ — ОПАСНОЕ ДЕЙСТВИЕ"
    } else {
        "! ТРЕБУЕТСЯ ПОДТВЕРЖДЕНИЕ"
    };
    let label: String = label.chars().take(inner.saturating_sub(2)).collect();
    let pad = inner.saturating_sub(UnicodeWidthStr::width(label.as_str()) + 1);
    let mut rows = Vec::new();
    rows.push(Line::from(vec![
        Span::styled("╭─ ", border),
        Span::styled(
            label,
            Style::default().fg(p.warn).bg(p.surface_hi).add_modifier(Modifier::BOLD),
        ),
        Span::styled(format!(" {}╮", "─".repeat(pad)), border),
    ]));
    for line in approval_body(app, a, inner as u16) {
        rows.push(box_line(line, inner, border));
    }
    let help = if a.resolved_prompt().confirm {
        "y — разрешить · n / Enter / Esc — отклонить"
    } else {
        "Enter — выбрать · ↑↓ — вариант · Esc — отклонить"
    };
    rows.push(box_line(
        Line::from(Span::styled(
            help,
            Style::default().fg(p.muted).add_modifier(Modifier::DIM),
        )),
        inner,
        border,
    ));
    rows.push(Line::from(Span::styled(format!("╰{}╯", "─".repeat(avail - 2)), border)));
    rows
}

/// One body row with the frame's side bars added and the width filled exactly.
fn box_line(line: Line<'static>, inner: usize, border: Style) -> Line<'static> {
    let mut spans = vec![Span::styled("│ ", border)];
    let mut used = 2usize;
    for span in line.spans {
        used += UnicodeWidthStr::width(span.content.as_ref());
        spans.push(span);
    }
    if used < inner + 2 {
        spans.push(Span::raw(" ".repeat(inner + 2 - used)));
    }
    spans.push(Span::styled(" │", border));
    Line::from(spans)
}

/// The content of the question, in questionary's own wording.
fn approval_body(app: &App, a: &ApprovalData, width: u16) -> Vec<Line<'static>> {
    let p = a.resolved_prompt();
    let fp = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (a.id, a.destructive, &a.action).hash(&mut h);
        h.finish()
    };
    let header = app.cached_block(usize::MAX, 0, fp, width, || {
        (
            "approval_header",
            serde_json::json!({"action": a.action, "destructive": a.destructive}),
        )
    });
    let mut rows: Vec<Line<'static>> = header.iter().cloned().collect();
    let trows = title_rows(&p.question, width as usize, 8);
    if p.confirm {
        rows.extend(title_lines(&trows, vec![Span::raw("(y/N) ")]));
        return rows;
    }
    rows.extend(title_lines(&trows, vec![Span::raw("(Use arrow keys)")]));
    for (i, c) in p.choices.iter().enumerate() {
        rows.push(Line::from(vec![answer_pointer(i == a.selected), Span::raw(c.clone())]));
    }
    rows
}

/// A generic select / checkbox / text prompt from the bridge, in questionary's
/// look. Returns the rows and where the cursor goes (text prompts only).
pub(super) fn select_rows(s: &SelectModalData, width: u16, max_rows: usize) -> (Vec<Line<'static>>, Option<(u16, u16)>) {
    let w = width as usize;
    if s.options.is_empty() {
        let typed = crate::ansi::strip_ansi(&s.filter);
        let trows = title_rows(&s.title, w, max_rows.saturating_sub(1).max(1));
        let last = trows.last().cloned().unwrap_or_default();
        // The typed text goes on the row of the last line of the title.
        let head = if trows.len() == 1 { format!("? {last} ") } else { format!("  {last} ") };
        let budget = w.saturating_sub(UnicodeWidthStr::width(head.as_str()) + 1).max(1);
        // The window follows the caret, not the end of the text: with the caret in
        // the middle the character under it has to stay on screen.
        let total = typed.chars().count();
        let caret = s.filter_cursor.min(total);
        let start = if total > budget {
            caret.saturating_sub(budget).min(total - budget)
        } else {
            0
        };
        let shown: String = typed.chars().skip(start).take(budget).collect();
        let tail = vec![Span::styled(
            shown.clone(),
            Style::default().fg(Color::Rgb(0xff, 0x9d, 0x00)).add_modifier(Modifier::BOLD),
        )];
        let rows = title_lines(&trows, tail);
        let before: String = shown.chars().take(caret.saturating_sub(start)).collect();
        let col = UnicodeWidthStr::width(head.as_str()) + UnicodeWidthStr::width(before.as_str());
        return (rows, Some((col as u16, (trows.len() - 1) as u16)));
    }

    let filtered = s.filtered_options();
    let long = s.options.len() > 12;
    let checked_count = if s.multi { s.checked.iter().filter(|c| **c).count() } else { 0 };
    // The count is the visible proof of what is chosen: a lone ● at the left of a long
    // option is easy to miss, and once the list is scrolled there may be no marked row
    // on screen at all — which reads as "nothing was selected".
    let instruction: String = if s.multi {
        if checked_count == 0 {
            "(↑↓ — двигаться, <space> — отметить)".to_string()
        } else {
            format!("(↑↓ — двигаться, <space> — отметить; выбрано: {checked_count})")
        }
    } else if long {
        "(печатайте для поиска, ↑↓ выбор, Enter подтвердить)".to_string()
    } else {
        "(Use arrow keys)".to_string()
    };
    // A long title takes the rows it needs, but at least three are kept for the choices.
    let trows = title_rows(&s.title, w, max_rows.saturating_sub(3).max(1));
    let title_h = trows.len();
    let mut rows = title_lines(&trows, vec![Span::raw(instruction)]);

    let list_h = max_rows.saturating_sub(title_h + usize::from(!s.filter.is_empty())).max(1);
    let pos = filtered.iter().position(|(o, _)| *o == s.selected_idx).unwrap_or(0);
    let top = if pos >= list_h { pos + 1 - list_h } else { 0 };
    for (orig, opt) in filtered.iter().skip(top).take(list_h) {
        let pointed = *orig == s.selected_idx;
        let mut spans = vec![answer_pointer(pointed)];
        if s.multi {
            let on = s.checked.get(*orig).copied().unwrap_or(false);
            spans.push(if on {
                Span::styled("● ", Style::default()
                    .fg(Color::Rgb(0x00, 0xd7, 0x5f))
                    .add_modifier(Modifier::BOLD))
            } else {
                Span::styled("○ ", Style::default().add_modifier(Modifier::DIM))
            });
        }
        spans.push(Span::raw((*opt).clone()));
        rows.push(clip_line(Line::from(spans), w));
    }
    if !s.filter.is_empty() {
        let style = if filtered.is_empty() {
            Style::default().fg(Color::Rgb(0xff, 0x00, 0x00)).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::Rgb(0x00, 0xff, 0x00)).add_modifier(Modifier::BOLD)
        };
        let prefix = "  Search filter: ";
        rows.push(Line::from(Span::styled(format!("{prefix}{}", s.filter), style)));
        // The caret lives inside the typed text, so the arrows can walk it.
        let before: String = s.filter.chars().take(s.filter_cursor).collect();
        let col = UnicodeWidthStr::width(prefix) + UnicodeWidthStr::width(before.as_str());
        let filter_row = rows.len() - 1;
        return (rows, Some((col as u16, filter_row as u16)));
    }
    (rows, None)
}

pub(super) fn model_studio_rows(
    app: &App,
    studio: &ModelStudioData,
    width: u16,
    max_rows: usize,
) -> (Vec<Line<'static>>, Vec<(usize, u16, u16, ClickAction)>) {
    let p = &app.ui.palette;
    let avail = width as usize;
    let inner = avail.saturating_sub(4).max(20);
    let border = Style::default().fg(p.accent);
    let mut rows = Vec::new();
    let mut clicks: Vec<(usize, u16, u16, ClickAction)> = Vec::new();

    let title = " MODEL & ORCHESTRATOR STUDIO ";
    let pad = inner.saturating_sub(UnicodeWidthStr::width(title) + 1);
    rows.push(Line::from(vec![
        Span::styled("╭─ ", border),
        Span::styled(
            title,
            Style::default()
                .fg(p.base)
                .bg(p.accent)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(format!(" {}╮", "─".repeat(pad)), border),
    ]));

    // Role tabs
    let mut tab_spans: Vec<Span<'static>> = Vec::new();
    let tab_row = rows.len();
    let mut tab_x: u16 = 2; // left border "│ "
    for (idx, label) in STUDIO_ROLE_LABELS.iter().enumerate() {
        let active = idx == studio.slot_idx;
        let short = if idx == 0 { "Main/Orch" } else { label };
        let style = if active {
            Style::default()
                .fg(p.base)
                .bg(p.warn)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(p.muted)
        };
        let text = format!(" {short} ");
        let tw = UnicodeWidthStr::width(text.as_str()) as u16;
        if (tab_x as usize) < avail.saturating_sub(2) {
            clicks.push((tab_row, tab_x, tw, ClickAction::StudioSlot(idx)));
        }
        tab_x = tab_x.saturating_add(tw);
        tab_spans.push(Span::styled(text, style));
        if idx + 1 < STUDIO_ROLE_LABELS.len() {
            tab_spans.push(Span::styled("│", Style::default().fg(p.border)));
            tab_x = tab_x.saturating_add(1);
        }
    }
    rows.push(box_line(clip_line(Line::from(tab_spans), inner), inner, border));

    let slot = studio.current_slot();
    let inherit_label = "<inherit Main>";
    let prov_disp = if slot.provider.is_empty() {
        format!("{inherit_label} ({})", studio.slots[0].provider)
    } else {
        slot.provider.clone()
    };
    let model_disp = if slot.model.is_empty() {
        if studio.is_main() {
            "<not set>".to_string()
        } else {
            format!("{inherit_label} ({})", studio.slots[0].model)
        }
    } else {
        slot.model.clone()
    };
    let ctx_disp = if slot.context_window == 0 {
        format!("{inherit_label} ({})", studio.slots[0].context_window)
    } else {
        format!("{} tok", slot.context_window)
    };
    let think_disp = if slot.thinking.is_empty() {
        if studio.is_main() {
            "auto".to_string()
        } else {
            format!("{inherit_label} ({})", studio.slots[0].thinking)
        }
    } else {
        slot.thinking.clone()
    };

    let mut fields: Vec<(&str, String)> = vec![
        ("Provider", prov_disp),
        ("Model", model_disp),
        ("Context", ctx_disp),
        ("Thinking", think_disp),
    ];
    if studio.is_main() {
        let tier_disp = if slot.tier_override.is_empty() {
            "auto".to_string()
        } else {
            slot.tier_override.clone()
        };
        let orch_disp = if studio.orchestrator_enabled {
            "ON (Coordinator + Subagents)"
        } else {
            "OFF (Single Agent)"
        };
        fields.push(("Tier", tier_disp));
        fields.push(("Orchestrator", orch_disp.to_string()));
    }

    for (f_idx, (fname, fval)) in fields.iter().enumerate() {
        let focused = f_idx == studio.field_idx;
        let ptr = if focused { " » " } else { "   " };
        let val_style = if focused {
            Style::default().fg(p.warn).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(p.text)
        };
        let line = Line::from(vec![
            Span::styled(ptr, val_style),
            Span::styled(format!("{fname:<13}: "), Style::default().fg(p.muted)),
            Span::styled(fval.clone(), val_style),
            if focused {
                Span::styled("  [←/→]", Style::default().fg(p.muted).add_modifier(Modifier::DIM))
            } else {
                Span::raw("")
            },
        ]);
        let r_idx = rows.len();
        rows.push(box_line(clip_line(line, inner), inner, border));
        clicks.push((r_idx, 2, inner as u16, ClickAction::StudioField(f_idx)));
    }

    if studio.field_idx == 1 {
        let filter_txt = if studio.model_filter.is_empty() {
            "   Filter models (type to search): <none>".to_string()
        } else {
            format!("   Filter: {}", studio.model_filter)
        };
        rows.push(box_line(
            clip_line(Line::from(Span::styled(filter_txt, Style::default().fg(p.accent))), inner),
            inner,
            border,
        ));
        let avail_models = studio.available_models();
        let list_cap = max_rows.saturating_sub(rows.len() + 3).clamp(1, 5);
        let top = if studio.model_idx >= list_cap {
            studio.model_idx + 1 - list_cap
        } else {
            0
        };
        for (i, m) in avail_models.iter().enumerate().skip(top).take(list_cap) {
            let cur = i == studio.model_idx;
            let mark = if cur { "   ● " } else { "     " };
            let st = if cur {
                Style::default().fg(p.warn).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(p.muted)
            };
            let r_idx = rows.len();
            rows.push(box_line(
                clip_line(Line::from(Span::styled(format!("{mark}{m}"), st)), inner),
                inner,
                border,
            ));
            clicks.push((r_idx, 2, inner as u16, ClickAction::StudioModel(i)));
        }
    }

    if !studio.status_note.is_empty() {
        rows.push(box_line(
            clip_line(
                Line::from(Span::styled(
                    format!("   {}", studio.status_note),
                    Style::default().fg(p.accent),
                )),
                inner,
            ),
            inner,
            border,
        ));
    }

    let save_btn = " [ Сохранить (Enter) ] ";
    let cancel_btn = " [ Отмена (Esc) ] ";
    let act_row = rows.len();
    let save_x = 4u16;
    let save_w = UnicodeWidthStr::width(save_btn) as u16;
    let cancel_x = save_x + save_w + 2;
    let cancel_w = UnicodeWidthStr::width(cancel_btn) as u16;
    rows.push(box_line(
        clip_line(
            Line::from(vec![
                Span::raw("  "),
                Span::styled(save_btn, Style::default().fg(p.base).bg(p.accent).add_modifier(Modifier::BOLD)),
                Span::raw("  "),
                Span::styled(cancel_btn, Style::default().fg(p.text).bg(p.surface_hi)),
            ]),
            inner,
        ),
        inner,
        border,
    ));
    clicks.push((act_row, save_x, save_w, ClickAction::StudioSave));
    clicks.push((act_row, cancel_x, cancel_w, ClickAction::StudioCancel));

    let help = "Tab/Клик — роль · ↑↓ — поле · ←→ — изменить · Ctrl+O — Оркестратор · F2 — Inherit All";
    rows.push(box_line(
        clip_line(
            Line::from(Span::styled(help, Style::default().fg(p.muted).add_modifier(Modifier::DIM))),
            inner,
        ),
        inner,
        border,
    ));
    rows.push(Line::from(Span::styled(
        format!("╰{}╯", "─".repeat(avail.saturating_sub(2))),
        border,
    )));
    (rows, clicks)
}

pub(super) fn thinking_studio_rows(
    app: &App,
    ts: &ThinkingStudioData,
    width: u16,
) -> (Vec<Line<'static>>, Vec<(usize, u16, u16, ClickAction)>) {
    let p = &app.ui.palette;
    let avail = width as usize;
    let inner = avail.saturating_sub(4).max(20);
    let border = Style::default().fg(p.warn);
    let mut rows = Vec::new();
    let mut clicks: Vec<(usize, u16, u16, ClickAction)> = Vec::new();

    let title = " THINKING STUDIO ";
    let pad = inner.saturating_sub(UnicodeWidthStr::width(title) + 1);
    rows.push(Line::from(vec![
        Span::styled("╭─ ", border),
        Span::styled(
            title,
            Style::default().fg(p.base).bg(p.warn).add_modifier(Modifier::BOLD),
        ),
        Span::styled(format!(" {}╮", "─".repeat(pad)), border),
    ]));

    let budget_disp = if ts.thinking_budget == 0 {
        "auto (default)".to_string()
    } else {
        format!("{} tok", ts.thinking_budget)
    };
    let rethink_disp = if ts.thinking_rethink {
        "ON (2-pass verification)".to_string()
    } else {
        "OFF".to_string()
    };
    let strip_disp = if ts.strip_reasoning {
        "ON (save context)".to_string()
    } else {
        "OFF (keep <think> in history)".to_string()
    };
    let compact_auto_disp = if ts.compaction_thinking_auto {
        "ON (override on compact)".to_string()
    } else {
        "OFF (inherit chat)".to_string()
    };
    let compact_lvl_disp = if ts.compaction_thinking_auto {
        ts.compaction_thinking_level.clone()
    } else {
        format!("{} (off)", ts.compaction_thinking_level)
    };
    let mcp_edit_disp = if ts.mcp_server_allow_edit {
        "ON (allow mode=edit)".to_string()
    } else {
        "OFF (readonly only)".to_string()
    };
    let fields = [
        ("Mode", ts.thinking_mode.clone()),
        ("Effort", ts.reasoning_effort.clone()),
        ("Budget", budget_disp),
        ("Rethink", rethink_disp),
        ("Display", ts.thinking_display_mode.clone()),
        ("Strip History", strip_disp),
        ("Compact Auto", compact_auto_disp),
        ("Compact Effort", compact_lvl_disp),
        ("MCP Allow Edit", mcp_edit_disp),
        ("MCP Max Effort", ts.mcp_server_max_effort.clone()),
        ("MCP Def Effort", ts.mcp_server_default_effort.clone()),
        ("MCP Max Turns", format!("{} turns", ts.mcp_server_max_turns)),
    ];

    for (f_idx, (fname, fval)) in fields.iter().enumerate() {
        let focused = f_idx == ts.field_idx;
        let ptr = if focused { " » " } else { "   " };
        let val_style = if focused {
            Style::default().fg(p.warn).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(p.text)
        };
        let line = Line::from(vec![
            Span::styled(ptr, val_style),
            Span::styled(format!("{fname:<14}: "), Style::default().fg(p.muted)),
            Span::styled(fval.clone(), val_style),
            if focused {
                Span::styled("  [←/→]", Style::default().fg(p.muted).add_modifier(Modifier::DIM))
            } else {
                Span::raw("")
            },
        ]);
        let r_idx = rows.len();
        rows.push(box_line(clip_line(line, inner), inner, border));
        clicks.push((r_idx, 2, inner as u16, ClickAction::ThinkingField(f_idx)));
    }

    let save_btn = " [ Сохранить (Enter) ] ";
    let cancel_btn = " [ Отмена (Esc) ] ";
    let act_row = rows.len();
    let save_x = 4u16;
    let save_w = UnicodeWidthStr::width(save_btn) as u16;
    let cancel_x = save_x + save_w + 2;
    let cancel_w = UnicodeWidthStr::width(cancel_btn) as u16;
    rows.push(box_line(
        clip_line(
            Line::from(vec![
                Span::raw("  "),
                Span::styled(save_btn, Style::default().fg(p.base).bg(p.accent).add_modifier(Modifier::BOLD)),
                Span::raw("  "),
                Span::styled(cancel_btn, Style::default().fg(p.text).bg(p.surface_hi)),
            ]),
            inner,
        ),
        inner,
        border,
    ));
    clicks.push((act_row, save_x, save_w, ClickAction::ThinkingSave));
    clicks.push((act_row, cancel_x, cancel_w, ClickAction::ThinkingCancel));

    let help = "↑↓/Клик — поле · ←→/Space — изменить · Enter/Ctrl+S — сохранить · Esc — отмена";
    rows.push(box_line(
        clip_line(
            Line::from(Span::styled(help, Style::default().fg(p.muted).add_modifier(Modifier::DIM))),
            inner,
        ),
        inner,
        border,
    ));
    rows.push(Line::from(Span::styled(
        format!("╰{}╯", "─".repeat(avail.saturating_sub(2))),
        border,
    )));
    (rows, clicks)
}

