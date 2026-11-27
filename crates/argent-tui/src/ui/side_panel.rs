use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span},
};
use unicode_width::UnicodeWidthStr;

use crate::ansi::clip_line;
use crate::app::{App, ClickAction};

pub(super) fn draw_side_panel(buf: &mut Buffer, area: Rect, app: &App) {
    if area.width < 16 || area.height < 5 {
        return;
    }
    let p = &app.ui.palette;
    let border_style = Style::default().fg(p.border);

    // Vertical divider on column `area.x - 1` if space exists
    if area.x > 0 {
        let div_x = area.x - 1;
        for row in 0..area.height {
            buf.set_line(
                div_x,
                area.y + row,
                &Line::from(Span::styled("│", border_style)),
                1,
            );
        }
    }

    let w = area.width as usize;
    let mut y = area.y;
    let max_y = area.y + area.height;

    // Header: title + close button
    let title = " ◨ ПАНЕЛЬ ";
    let close_lbl = " [×] ";
    let title_w = UnicodeWidthStr::width(title);
    let close_w = UnicodeWidthStr::width(close_lbl);
    let gap = w.saturating_sub(title_w + close_w);
    let header = Line::from(vec![
        Span::styled(
            title,
            Style::default()
                .fg(p.base)
                .bg(p.accent)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(" ".repeat(gap), Style::default().bg(p.surface)),
        Span::styled(
            close_lbl,
            Style::default()
                .fg(p.muted)
                .bg(p.surface)
                .add_modifier(Modifier::BOLD),
        ),
    ]);
    buf.set_line(area.x, y, &clip_line(header, w), area.width);
    if close_w > 0 && w >= close_w {
        app.register_clickable(
            area.x + (w - close_w) as u16,
            y,
            close_w as u16,
            1,
            ClickAction::ToggleSidePanel,
        );
    }
    y += 1;
    if y >= max_y {
        return;
    }

    // Tabs row: 0=Задачи, 1=Процессы, 2=Изменения, 3=Инстр, 4=Сессия
    let todos_n = app.status.todos.len();
    let proc_n = app.status.subagents.len() + app.status.background.len();
    let diff_n = app.side_changes.len();
    let ext_n = app.side_extensions.mcp.len()
        + app.side_extensions.skills.len()
        + app.side_extensions.plugins.len();
    let tab_labels = [
        if todos_n > 0 { format!(" Задачи({todos_n}) ") } else { " Задачи ".to_string() },
        if proc_n > 0 { format!(" Проц({proc_n}) ") } else { " Процессы ".to_string() },
        if diff_n > 0 { format!(" Изм({diff_n}) ") } else { " Изм ".to_string() },
        if ext_n > 0 { format!(" Инстр({ext_n}) ") } else { " Инстр ".to_string() },
        " Сессия ".to_string(),
    ];
    let mut tab_spans: Vec<Span<'static>> = Vec::new();
    let mut tx = 0usize;
    for (idx, lbl) in tab_labels.iter().enumerate() {
        let lw = UnicodeWidthStr::width(lbl.as_str());
        let active = idx == app.side_panel_tab;
        let st = if active {
            Style::default()
                .fg(p.warn)
                .bg(p.surface_hi)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(p.muted).bg(p.surface)
        };
        if tx < w {
            app.register_clickable(
                area.x + tx as u16,
                y,
                lw.min(w - tx) as u16,
                1,
                ClickAction::SidePanelTab(idx),
            );
        }
        tx += lw;
        tab_spans.push(Span::styled(lbl.clone(), st));
        if idx + 1 < tab_labels.len() {
            tab_spans.push(Span::styled("│", border_style));
            tx += 1;
        }
    }
    if tx < w {
        tab_spans.push(Span::styled(" ".repeat(w - tx), Style::default().bg(p.surface)));
    }
    buf.set_line(area.x, y, &clip_line(Line::from(tab_spans), w), area.width);
    y += 1;
    if y >= max_y {
        return;
    }

    // Divider under tabs
    buf.set_line(
        area.x,
        y,
        &Line::from(Span::styled("─".repeat(w), border_style)),
        area.width,
    );
    y += 1;
    if y >= max_y {
        return;
    }

    match app.side_panel_tab {
        0 => draw_todos_tab(buf, area, y, max_y, app),
        1 => draw_processes_tab(buf, area, y, max_y, app),
        2 => draw_changes_tab(buf, area, y, max_y, app),
        3 => draw_extensions_tab(buf, area, y, max_y, app),
        _ => draw_session_tab(buf, area, y, max_y, app),
    }
}

fn draw_todos_tab(buf: &mut Buffer, area: Rect, mut y: u16, max_y: u16, app: &App) {
    let p = &app.ui.palette;
    let w = area.width as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();
    if app.status.todos.is_empty() && app.status.todos_sub.is_empty() {
        lines.push(Line::from(Span::styled(
            " Нет активных задач.",
            Style::default().fg(p.muted),
        )));
    } else {
        for t in &app.status.todos {
            let (mark, st) = if t.is_done() {
                (" [x] ", Style::default().fg(p.muted).add_modifier(Modifier::DIM))
            } else if t.is_active() {
                (" [~] ", Style::default().fg(p.warn).add_modifier(Modifier::BOLD))
            } else {
                (" [ ] ", Style::default().fg(p.text))
            };
            lines.push(Line::from(vec![
                Span::styled(mark, st),
                Span::styled(t.content.clone(), st),
            ]));
        }
        for sub in &app.status.todos_sub {
            lines.push(Line::from(Span::styled(
                format!(" ▸ {}", sub.name),
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            )));
            for st_item in &sub.items {
                let mark = if st_item.is_done() {
                    "   [x] "
                } else if st_item.is_active() {
                    "   [~] "
                } else {
                    "   [ ] "
                };
                lines.push(Line::from(Span::styled(
                    format!("{mark}{}", st_item.content),
                    Style::default().fg(p.muted),
                )));
            }
        }
    }
    for line in lines {
        if y >= max_y {
            break;
        }
        buf.set_line(area.x, y, &clip_line(line, w), area.width);
        y += 1;
    }
}

fn draw_processes_tab(buf: &mut Buffer, area: Rect, mut y: u16, max_y: u16, app: &App) {
    let p = &app.ui.palette;
    let w = area.width as usize;
    let border_style = Style::default().fg(p.border);

    if app.status.subagents.is_empty() && app.status.background.is_empty() && app.status.bg_done.is_empty() {
        buf.set_line(
            area.x,
            y,
            &clip_line(
                Line::from(Span::styled(
                    " Нет активных субагентов и фоновых задач.",
                    Style::default().fg(p.muted),
                )),
                w,
            ),
            area.width,
        );
        return;
    }

    // Reserve lower half for live inline view when an item is inspected
    let has_inline = app.side_panel_inline && (app.sub_view.is_some() || app.bg_view.is_some());
    let list_max_y = if has_inline {
        y + ((max_y - y) / 3).max(4)
    } else {
        max_y
    };

    if !app.status.subagents.is_empty() && y < list_max_y {
        buf.set_line(
            area.x,
            y,
            &clip_line(
                Line::from(Span::styled(
                    " Субагенты (клик — работа · ⏹×2 — стоп):",
                    Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
                )),
                w,
            ),
            area.width,
        );
        y += 1;

        for r in &app.status.subagents {
            if y >= list_max_y {
                break;
            }
            let running = r.status == "running";
            let selected = app.side_panel_inline
                && app.sub_view.as_ref().is_some_and(|v| v.id == r.id);
            let armed = app.pending_sub_stop == Some(r.id);
            let icon = if running { "●" } else { "○" };
            let row_st = if selected {
                Style::default().fg(p.warn).bg(p.surface_hi).add_modifier(Modifier::BOLD)
            } else if running {
                Style::default().fg(p.warn).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(p.muted)
            };
            let mod_info = if r.model.is_empty() {
                String::new()
            } else {
                format!(" · {}", r.model)
            };
            let stop_btn = if running {
                if armed { " [⏹?] " } else { " [⏹] " }
            } else {
                ""
            };
            let stop_w = UnicodeWidthStr::width(stop_btn) as u16;
            let line = Line::from(vec![
                Span::styled(format!(" {icon} #{} {} ", r.id, r.role), row_st),
                Span::styled(format!("({}){mod_info}", r.status), Style::default().fg(p.muted)),
            ]);
            let left_w = area.width.saturating_sub(stop_w);
            buf.set_line(area.x, y, &clip_line(line, left_w as usize), left_w);
            app.register_clickable(area.x, y, left_w, 1, ClickAction::SideInspectSubagent(r.id));
            if stop_w > 0 && area.width >= stop_w {
                let s_style = if armed {
                    Style::default().fg(Color::White).bg(Color::Rgb(180, 40, 40)).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(p.muted)
                };
                buf.set_line(
                    area.x + left_w,
                    y,
                    &Line::from(Span::styled(stop_btn, s_style)),
                    stop_w,
                );
                app.register_clickable(area.x + left_w, y, stop_w, 1, ClickAction::StopSubagent(r.id));
            }
            y += 1;
        }
    }

    if !app.status.background.is_empty() && y < list_max_y {
        buf.set_line(
            area.x,
            y,
            &clip_line(
                Line::from(Span::styled(
                    " Фоновые процессы (клик — вывод · ⏹×2 — стоп):",
                    Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
                )),
                w,
            ),
            area.width,
        );
        y += 1;

        for b in &app.status.background {
            if y >= list_max_y {
                break;
            }
            let selected = app.side_panel_inline
                && app.bg_view.as_ref().is_some_and(|v| v.pid == b.pid);
            let armed = app.pending_stop.as_deref() == Some(b.pid.as_str());
            let row_st = if selected {
                Style::default().fg(p.warn).bg(p.surface_hi).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(p.warn)
            };
            let stop_btn = if armed { " [⏹?] " } else { " [⏹] " };
            let stop_w = UnicodeWidthStr::width(stop_btn) as u16;
            let left_w = area.width.saturating_sub(stop_w);
            let line = Line::from(vec![
                Span::styled(format!(" ● {} ", b.pid), row_st),
                Span::styled(b.command.clone(), Style::default().fg(p.text)),
            ]);
            buf.set_line(area.x, y, &clip_line(line, left_w as usize), left_w);
            app.register_clickable(area.x, y, left_w, 1, ClickAction::SideInspectBg(b.pid.clone()));
            if area.width >= stop_w {
                let s_style = if armed {
                    Style::default().fg(Color::White).bg(Color::Rgb(180, 40, 40)).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(p.muted)
                };
                buf.set_line(
                    area.x + left_w,
                    y,
                    &Line::from(Span::styled(stop_btn, s_style)),
                    stop_w,
                );
                app.register_clickable(area.x + left_w, y, stop_w, 1, ClickAction::StopBackground(b.pid.clone()));
            }
            y += 1;
        }
    }

    if !app.status.bg_done.is_empty() && y < list_max_y {
        let arrow = if app.bg_done_folded { "▸" } else { "▾" };
        let hdr = format!(" {arrow} Завершённые ({}):", app.status.bg_done.len());
        buf.set_line(
            area.x,
            y,
            &clip_line(
                Line::from(Span::styled(hdr, Style::default().fg(p.muted).add_modifier(Modifier::BOLD))),
                w,
            ),
            area.width,
        );
        app.register_clickable(area.x, y, area.width, 1, ClickAction::ToggleBackgroundDone);
        y += 1;

        if !app.bg_done_folded {
            for d in app.status.bg_done.iter().rev() {
                if y >= list_max_y {
                    break;
                }
                let selected = app.side_panel_inline
                    && app.bg_view.as_ref().is_some_and(|v| v.pid == d.pid);
                let (mark, m_color) = if d.succeeded() {
                    ("✓", Color::Rgb(90, 210, 130))
                } else {
                    ("✗", Color::Rgb(230, 90, 90))
                };
                let cmd_st = if selected {
                    Style::default().fg(p.warn).bg(p.surface_hi).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(p.text)
                };
                let line = Line::from(vec![
                    Span::styled(format!("  {mark} {} ", d.pid), Style::default().fg(m_color).add_modifier(Modifier::BOLD)),
                    Span::styled(format!("{} ({}s)", d.command, d.secs), cmd_st),
                ]);
                buf.set_line(area.x, y, &clip_line(line, w), area.width);
                app.register_clickable(area.x, y, area.width, 1, ClickAction::SideInspectBg(d.pid.clone()));
                y += 1;
            }
        }
    }

    if !has_inline || y >= max_y {
        return;
    }

    // Inline live detail view
    buf.set_line(
        area.x,
        y,
        &Line::from(Span::styled("─".repeat(w), border_style)),
        area.width,
    );
    y += 1;
    if y >= max_y {
        return;
    }

    let expand_btn = " [⤢] ";
    let close_btn = " [×] ";
    let eb_w = UnicodeWidthStr::width(expand_btn) as u16;
    let cb_w = UnicodeWidthStr::width(close_btn) as u16;
    let btns_w = eb_w + cb_w;

    if let Some(sv) = app.sub_view.as_ref() {
        let hdr = format!(" Субагент #{} · {} ({})", sv.id, sv.role, sv.status);
        let left_w = area.width.saturating_sub(btns_w);
        buf.set_line(
            area.x,
            y,
            &clip_line(
                Line::from(Span::styled(hdr, Style::default().fg(p.warn).add_modifier(Modifier::BOLD))),
                left_w as usize,
            ),
            left_w,
        );
        if area.width >= btns_w {
            buf.set_line(area.x + left_w, y, &Line::from(Span::styled(expand_btn, Style::default().fg(p.accent))), eb_w);
            app.register_clickable(area.x + left_w, y, eb_w, 1, ClickAction::SideExpandInspect);
            buf.set_line(area.x + left_w + eb_w, y, &Line::from(Span::styled(close_btn, Style::default().fg(p.muted))), cb_w);
            app.register_clickable(area.x + left_w + eb_w, y, cb_w, 1, ClickAction::SideCloseInspect);
        }
        y += 1;

        let mut detail_lines: Vec<Line<'static>> = Vec::new();
        if !sv.model.is_empty() {
            detail_lines.push(Line::from(Span::styled(
                format!(" Модель: {}", sv.model),
                Style::default().fg(p.muted),
            )));
        }
        if !sv.task.is_empty() {
            detail_lines.push(Line::from(Span::styled(
                format!(" Задание: {}", sv.task.replace('\n', " ")),
                Style::default().fg(p.text),
            )));
        }
        if !sv.files.is_empty() {
            detail_lines.push(Line::from(Span::styled(
                format!(" Файлы: {}", sv.files.join(", ")),
                Style::default().fg(p.accent),
            )));
        }
        let avail_h = (max_y - y) as usize;
        let header_count = detail_lines.len();
        let tail_cap = avail_h.saturating_sub(header_count).max(1);
        let log_src: Vec<String> = if !sv.lines.is_empty() {
            sv.lines.clone()
        } else if !sv.report.is_empty() {
            sv.report.lines().map(ToString::to_string).collect()
        } else if !sv.error.is_empty() {
            sv.error.lines().map(ToString::to_string).collect()
        } else {
            vec!["(ожидание вывода субагента...)".to_string()]
        };
        let skip = log_src.len().saturating_sub(tail_cap);
        for ln in log_src.into_iter().skip(skip) {
            detail_lines.push(Line::from(Span::styled(
                format!(" {ln}"),
                Style::default().fg(p.muted),
            )));
        }
        for line in detail_lines {
            if y >= max_y {
                break;
            }
            buf.set_line(area.x, y, &clip_line(line, w), area.width);
            y += 1;
        }
    } else if let Some(bv) = app.bg_view.as_ref() {
        let code_txt = bv.code.map(|c| format!(" [exit {c}]")).unwrap_or_default();
        let hdr = format!(" PID {} · {} ({}s){code_txt}", bv.pid, bv.status, bv.elapsed);
        let left_w = area.width.saturating_sub(btns_w);
        buf.set_line(
            area.x,
            y,
            &clip_line(
                Line::from(Span::styled(hdr, Style::default().fg(p.warn).add_modifier(Modifier::BOLD))),
                left_w as usize,
            ),
            left_w,
        );
        if area.width >= btns_w {
            buf.set_line(area.x + left_w, y, &Line::from(Span::styled(expand_btn, Style::default().fg(p.accent))), eb_w);
            app.register_clickable(area.x + left_w, y, eb_w, 1, ClickAction::SideExpandInspect);
            buf.set_line(area.x + left_w + eb_w, y, &Line::from(Span::styled(close_btn, Style::default().fg(p.muted))), cb_w);
            app.register_clickable(area.x + left_w + eb_w, y, cb_w, 1, ClickAction::SideCloseInspect);
        }
        y += 1;
        if y < max_y && !bv.command.is_empty() {
            buf.set_line(
                area.x,
                y,
                &clip_line(
                    Line::from(Span::styled(format!(" $ {}", bv.command), Style::default().fg(p.accent))),
                    w,
                ),
                area.width,
            );
            y += 1;
        }
        let avail_h = (max_y - y) as usize;
        let out_lines: Vec<&str> = if bv.output.trim().is_empty() {
            vec!["(вывод пока пуст...)"]
        } else {
            bv.output.lines().collect()
        };
        let skip = out_lines.len().saturating_sub(avail_h.max(1));
        for ln in out_lines.into_iter().skip(skip) {
            if y >= max_y {
                break;
            }
            buf.set_line(
                area.x,
                y,
                &clip_line(Line::from(Span::styled(format!(" {ln}"), Style::default().fg(p.text))), w),
                area.width,
            );
            y += 1;
        }
    }
}

fn draw_changes_tab(buf: &mut Buffer, area: Rect, mut y: u16, max_y: u16, app: &App) {
    let p = &app.ui.palette;
    let w = area.width as usize;
    let border_style = Style::default().fg(p.border);

    let ref_btn = " [↻ Обновить] ";
    let ref_w = UnicodeWidthStr::width(ref_btn) as u16;
    let hdr = Line::from(vec![
        Span::styled(" Изменённые файлы:", Style::default().fg(p.accent).add_modifier(Modifier::BOLD)),
    ]);
    let left_w = area.width.saturating_sub(ref_w);
    buf.set_line(area.x, y, &clip_line(hdr, left_w as usize), left_w);
    if area.width >= ref_w {
        buf.set_line(area.x + left_w, y, &Line::from(Span::styled(ref_btn, Style::default().fg(p.accent))), ref_w);
        app.register_clickable(area.x + left_w, y, ref_w, 1, ClickAction::SideRefreshDiff);
    }
    y += 1;
    if y >= max_y {
        return;
    }

    if app.side_changes.is_empty() {
        buf.set_line(
            area.x,
            y,
            &clip_line(
                Line::from(Span::styled(" Рабочее дерево чисто (или нажмите Обновить).", Style::default().fg(p.muted))),
                w,
            ),
            area.width,
        );
        return;
    }

    let has_diff = !app.side_diff_file.is_empty();
    let list_max_y = if has_diff {
        y + ((max_y - y) / 3).clamp(4, 9)
    } else {
        max_y
    };

    let list_y0 = y;
    let list_cap = list_max_y.saturating_sub(list_y0) as usize;
    let max_list_scroll = app.side_changes.len().saturating_sub(list_cap);
    let list_skip = app.side_changes_scroll.min(max_list_scroll);
    if list_cap > 0 {
        app.side_changes_hover.set(Some((area.x, list_y0, area.width, list_cap as u16, max_list_scroll)));
    }

    for (idx, (st, path)) in app.side_changes.iter().enumerate().skip(list_skip).take(list_cap) {
        if y >= list_max_y {
            break;
        }
        let sel = path == &app.side_diff_file;
        let st_color = match st.as_str() {
            "A" | "??" => Color::Rgb(80, 200, 120),
            "D" => Color::Rgb(220, 80, 80),
            _ => p.warn,
        };
        let path_st = if sel {
            Style::default().fg(p.warn).bg(p.surface_hi).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(p.text)
        };
        let line = Line::from(vec![
            Span::styled(format!(" {st:<2} "), Style::default().fg(st_color).add_modifier(Modifier::BOLD)),
            Span::styled(path.clone(), path_st),
        ]);
        buf.set_line(area.x, y, &clip_line(line, w), area.width);
        app.register_clickable(area.x, y, area.width, 1, ClickAction::SideSelectDiff(idx));
        y += 1;
    }

    if !has_diff || y >= max_y {
        return;
    }

    buf.set_line(
        area.x,
        y,
        &Line::from(Span::styled("─".repeat(w), border_style)),
        area.width,
    );
    y += 1;
    if y >= max_y {
        return;
    }

    let diff_area_h = max_y.saturating_sub(y + 1) as usize;
    let max_diff_scroll = app.side_diff_lines.len().saturating_sub(diff_area_h.max(1));
    let skip = app.side_diff_scroll.min(max_diff_scroll);

    let pos_lbl = format!(" {}/{} ", skip + 1, app.side_diff_lines.len().max(1));
    let pos_w = UnicodeWidthStr::width(pos_lbl.as_str()) as u16;
    let d_left = area.width.saturating_sub(pos_w);
    buf.set_line(
        area.x,
        y,
        &clip_line(
            Line::from(Span::styled(
                format!(" diff: {}", app.side_diff_file),
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            )),
            d_left as usize,
        ),
        d_left,
    );
    if area.width >= pos_w {
        buf.set_line(area.x + d_left, y, &Line::from(Span::styled(pos_lbl, Style::default().fg(p.muted))), pos_w);
    }
    y += 1;

    if y < max_y {
        app.side_diff_hover.set(Some((area.x, y, area.width, max_y - y, max_diff_scroll)));
    }
    for ln in app.side_diff_lines.iter().skip(skip) {
        if y >= max_y {
            break;
        }
        let st = if ln.starts_with('+') && !ln.starts_with("+++") {
            Style::default().fg(Color::Rgb(110, 220, 140))
        } else if ln.starts_with('-') && !ln.starts_with("---") {
            Style::default().fg(Color::Rgb(240, 110, 110))
        } else if ln.starts_with("@@") {
            Style::default().fg(p.accent)
        } else {
            Style::default().fg(p.muted)
        };
        buf.set_line(
            area.x,
            y,
            &clip_line(Line::from(Span::styled(format!(" {ln}"), st)), w),
            area.width,
        );
        y += 1;
    }
}

fn draw_extensions_tab(buf: &mut Buffer, area: Rect, mut y: u16, max_y: u16, app: &App) {
    let p = &app.ui.palette;
    let w = area.width as usize;
    let border_style = Style::default().fg(p.border);

    let subtabs = [
        format!(" MCP({}) ", app.side_extensions.mcp.len()),
        format!(" Скиллы({}) ", app.side_extensions.skills.len()),
        format!(" Плагины({}) ", app.side_extensions.plugins.len()),
    ];
    let ref_btn = " [↻] ";
    let ref_w = UnicodeWidthStr::width(ref_btn) as u16;
    let avail_tabs = w.saturating_sub(ref_w as usize);
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut tx = 0usize;
    for (idx, lbl) in subtabs.iter().enumerate() {
        let lw = UnicodeWidthStr::width(lbl.as_str());
        let active = idx == app.side_ext_subtab;
        let st = if active {
            Style::default().fg(p.warn).bg(p.surface_hi).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(p.muted)
        };
        if tx < avail_tabs {
            app.register_clickable(
                area.x + tx as u16,
                y,
                lw.min(avail_tabs - tx) as u16,
                1,
                ClickAction::SideExtSubtab(idx),
            );
        }
        tx += lw;
        spans.push(Span::styled(lbl.clone(), st));
        if idx + 1 < subtabs.len() {
            spans.push(Span::styled("│", border_style));
            tx += 1;
        }
    }
    buf.set_line(area.x, y, &clip_line(Line::from(spans), avail_tabs), area.width.saturating_sub(ref_w));
    if area.width >= ref_w {
        let rx = area.x + area.width - ref_w;
        buf.set_line(rx, y, &Line::from(Span::styled(ref_btn, Style::default().fg(p.accent))), ref_w);
        app.register_clickable(rx, y, ref_w, 1, ClickAction::SideExtRefresh);
    }
    y += 1;
    if y >= max_y {
        return;
    }

    // Delete confirmation banner
    if let Some((ref kind, ref name)) = app.pending_ext_delete {
        if y + 1 < max_y {
            let warn_line = Line::from(Span::styled(
                format!(" ⚠ Удалить {kind} '{name}'? Это необратимо!"),
                Style::default().fg(Color::White).bg(Color::Rgb(160, 40, 40)).add_modifier(Modifier::BOLD),
            ));
            buf.set_line(area.x, y, &clip_line(warn_line, w), area.width);
            y += 1;

            let yes_btn = " [Удалить] ";
            let no_btn = " [Отмена] ";
            let yw = UnicodeWidthStr::width(yes_btn) as u16;
            let nw = UnicodeWidthStr::width(no_btn) as u16;
            let btn_line = Line::from(vec![
                Span::raw(" "),
                Span::styled(yes_btn, Style::default().fg(Color::White).bg(Color::Rgb(190, 45, 45)).add_modifier(Modifier::BOLD)),
                Span::raw("  "),
                Span::styled(no_btn, Style::default().fg(p.text).bg(p.surface_hi)),
            ]);
            buf.set_line(area.x, y, &clip_line(btn_line, w), area.width);
            if area.width > yw + 1 {
                app.register_clickable(area.x + 1, y, yw, 1, ClickAction::SideExtConfirmDelete);
            }
            if area.width > yw + nw + 3 {
                app.register_clickable(area.x + 1 + yw + 2, y, nw, 1, ClickAction::SideExtCancelDelete);
            }
            y += 1;
        }
    }

    let (kind_key, items) = match app.side_ext_subtab {
        0 => ("mcp", &app.side_extensions.mcp),
        1 => ("skill", &app.side_extensions.skills),
        _ => ("plugin", &app.side_extensions.plugins),
    };

    if items.is_empty() {
        if y < max_y {
            buf.set_line(
                area.x,
                y,
                &clip_line(Line::from(Span::styled(" Список пуст.", Style::default().fg(p.muted))), w),
                area.width,
            );
        }
        return;
    }

    let list_cap = max_y.saturating_sub(y) as usize;
    let max_ext_scroll = items.len().saturating_sub(list_cap);
    let skip = app.side_ext_scroll.min(max_ext_scroll);
    if list_cap > 0 {
        app.side_ext_hover.set(Some((area.x, y, area.width, list_cap as u16, max_ext_scroll)));
    }

    for item in items.iter().skip(skip).take(list_cap) {
        if y >= max_y {
            break;
        }
        let toggle_lbl = if item.enabled { " ● ВКЛ " } else { " ○ ВЫКЛ " };
        let del_lbl = " [🗑] ";
        let tw = UnicodeWidthStr::width(toggle_lbl) as u16;
        let dw = UnicodeWidthStr::width(del_lbl) as u16;
        let mid_w = area.width.saturating_sub(tw + dw);

        let t_style = if item.enabled {
            Style::default().fg(Color::Rgb(90, 210, 130)).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(p.muted)
        };
        buf.set_line(area.x, y, &Line::from(Span::styled(toggle_lbl, t_style)), tw);
        app.register_clickable(
            area.x,
            y,
            tw,
            1,
            ClickAction::SideExtToggle(kind_key.to_string(), item.name.clone()),
        );

        let info = if item.detail.is_empty() {
            item.name.clone()
        } else {
            format!("{} — {}", item.name, item.detail)
        };
        let n_style = if item.enabled {
            Style::default().fg(p.text)
        } else {
            Style::default().fg(p.muted).add_modifier(Modifier::DIM)
        };
        buf.set_line(
            area.x + tw,
            y,
            &clip_line(Line::from(Span::styled(info, n_style)), mid_w as usize),
            mid_w,
        );

        if area.width >= tw + dw {
            let dx = area.x + area.width - dw;
            buf.set_line(dx, y, &Line::from(Span::styled(del_lbl, Style::default().fg(p.muted))), dw);
            app.register_clickable(
                dx,
                y,
                dw,
                1,
                ClickAction::SideExtAskDelete(kind_key.to_string(), item.name.clone()),
            );
        }
        y += 1;
    }
}

fn draw_session_tab(buf: &mut Buffer, area: Rect, mut y: u16, max_y: u16, app: &App) {
    let p = &app.ui.palette;
    let w = area.width as usize;
    let border_style = Style::default().fg(p.border);

    let orch = if app.status.orchestrator_enabled { "ВКЛ" } else { "ВЫКЛ" };
    let rows_info = [
        ("Модель", format!("{}:{}", app.status.provider, app.status.model)),
        ("Режим", format!("{} · Оркестратор: {orch}", app.status.mode)),
        ("Контекст", format!("{} / {} ({:.0}%)", app.status.ctx_tokens, app.status.ctx_max, app.status.ctx_percent)),
    ];
    for (k, v) in rows_info {
        if y >= max_y {
            return;
        }
        let line = Line::from(vec![
            Span::styled(format!(" {k:<9}: "), Style::default().fg(p.muted)),
            Span::styled(v, Style::default().fg(p.text)),
        ]);
        buf.set_line(area.x, y, &clip_line(line, w), area.width);
        y += 1;
    }
    if y >= max_y {
        return;
    }

    buf.set_line(
        area.x,
        y,
        &Line::from(Span::styled("─".repeat(w), border_style)),
        area.width,
    );
    y += 1;
    if y >= max_y {
        return;
    }

    // Sessions header + refresh
    let ref_btn = " [↻] ";
    let ref_w = UnicodeWidthStr::width(ref_btn) as u16;
    let left_w = area.width.saturating_sub(ref_w);
    buf.set_line(
        area.x,
        y,
        &clip_line(
            Line::from(Span::styled(
                " Сессии (клик — переключить):",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            )),
            left_w as usize,
        ),
        left_w,
    );
    if area.width >= ref_w {
        let rx = area.x + area.width - ref_w;
        buf.set_line(rx, y, &Line::from(Span::styled(ref_btn, Style::default().fg(p.accent))), ref_w);
        app.register_clickable(rx, y, ref_w, 1, ClickAction::SideSessionsRefresh);
    }
    y += 1;
    if y >= max_y {
        return;
    }

    // Confirmation banner when user clicked a session
    if let Some((is_other, ref entry)) = app.pending_session_switch {
        if y + 1 < max_y {
            let msg = if is_other {
                format!(" ⚠ Сессия из '{}': {}", entry.short_cwd, entry.title)
            } else {
                format!(" ⚠ Переключить сессию на '{}'?", entry.title)
            };
            buf.set_line(
                area.x,
                y,
                &clip_line(
                    Line::from(Span::styled(
                        msg,
                        Style::default().fg(Color::White).bg(Color::Rgb(150, 95, 25)).add_modifier(Modifier::BOLD),
                    )),
                    w,
                ),
                area.width,
            );
            y += 1;

            if is_other {
                let b1 = " [Сессия+папка] ";
                let b2 = " [Только чат] ";
                let b3 = " [Отмена] ";
                let w1 = UnicodeWidthStr::width(b1) as u16;
                let w2 = UnicodeWidthStr::width(b2) as u16;
                let w3 = UnicodeWidthStr::width(b3) as u16;
                let line = Line::from(vec![
                    Span::raw(" "),
                    Span::styled(b1, Style::default().fg(p.base).bg(p.accent).add_modifier(Modifier::BOLD)),
                    Span::raw(" "),
                    Span::styled(b2, Style::default().fg(p.text).bg(p.surface_hi)),
                    Span::raw(" "),
                    Span::styled(b3, Style::default().fg(p.muted).bg(p.surface)),
                ]);
                buf.set_line(area.x, y, &clip_line(line, w), area.width);
                if area.width > 1 + w1 {
                    app.register_clickable(area.x + 1, y, w1, 1, ClickAction::SideSessionConfirmSwitch(true));
                }
                if area.width > 2 + w1 + w2 {
                    app.register_clickable(area.x + 2 + w1, y, w2, 1, ClickAction::SideSessionConfirmSwitch(false));
                }
                if area.width > 3 + w1 + w2 + w3 {
                    app.register_clickable(area.x + 3 + w1 + w2, y, w3, 1, ClickAction::SideSessionCancelSwitch);
                }
            } else {
                let b1 = " [Переключить] ";
                let b2 = " [Отмена] ";
                let w1 = UnicodeWidthStr::width(b1) as u16;
                let w2 = UnicodeWidthStr::width(b2) as u16;
                let line = Line::from(vec![
                    Span::raw(" "),
                    Span::styled(b1, Style::default().fg(p.base).bg(p.accent).add_modifier(Modifier::BOLD)),
                    Span::raw("  "),
                    Span::styled(b2, Style::default().fg(p.muted).bg(p.surface_hi)),
                ]);
                buf.set_line(area.x, y, &clip_line(line, w), area.width);
                if area.width > 1 + w1 {
                    app.register_clickable(area.x + 1, y, w1, 1, ClickAction::SideSessionConfirmSwitch(false));
                }
                if area.width > 3 + w1 + w2 {
                    app.register_clickable(area.x + 3 + w1, y, w2, 1, ClickAction::SideSessionCancelSwitch);
                }
            }
            y += 1;
        }
    }

    // Build flat scrollable list of session rows + optional click actions
    let mut rows: Vec<(Line<'static>, Option<ClickAction>)> = Vec::new();
    let here_arrow = if app.side_sessions_here_open { "▾" } else { "▸" };
    rows.push((
        Line::from(Span::styled(
            format!(" {here_arrow} В этой директории ({})", app.side_sessions.here.len()),
            Style::default().fg(p.warn).add_modifier(Modifier::BOLD),
        )),
        Some(ClickAction::SideSessionsToggleHere),
    ));
    if app.side_sessions_here_open {
        if app.side_sessions.here.is_empty() {
            rows.push((
                Line::from(Span::styled("   (нет сохранённых сессий)", Style::default().fg(p.muted))),
                None,
            ));
        } else {
            for (idx, s) in app.side_sessions.here.iter().enumerate() {
                let mark = if s.is_current { "●" } else { "○" };
                let st = if s.is_current {
                    Style::default().fg(Color::Rgb(90, 210, 130)).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(p.text)
                };
                let meta = format!("{} · {}с", s.rel_time, s.msg_count);
                rows.push((
                    Line::from(vec![
                        Span::styled(format!("  {mark} {} ", s.title), st),
                        Span::styled(format!("({meta})"), Style::default().fg(p.muted)),
                    ]),
                    if s.is_current {
                        None
                    } else {
                        Some(ClickAction::SideSessionAskSwitch(false, idx))
                    },
                ));
            }
        }
    }

    let other_arrow = if app.side_sessions_other_open { "▾" } else { "▸" };
    rows.push((
        Line::from(Span::styled(
            format!(" {other_arrow} В других директориях ({})", app.side_sessions.other.len()),
            Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
        )),
        Some(ClickAction::SideSessionsToggleOther),
    ));
    if app.side_sessions_other_open {
        if app.side_sessions.other.is_empty() {
            rows.push((
                Line::from(Span::styled("   (нет других сессий)", Style::default().fg(p.muted))),
                None,
            ));
        } else {
            for (idx, s) in app.side_sessions.other.iter().enumerate() {
                let dir_lbl = if s.short_cwd.is_empty() { "?" } else { s.short_cwd.as_str() };
                rows.push((
                    Line::from(vec![
                        Span::styled(format!("  ○ {} ", s.title), Style::default().fg(p.text)),
                        Span::styled(format!("📁 {dir_lbl} · {}", s.rel_time), Style::default().fg(p.muted)),
                    ]),
                    Some(ClickAction::SideSessionAskSwitch(true, idx)),
                ));
            }
        }
    }

    let list_cap = max_y.saturating_sub(y) as usize;
    let max_scroll = rows.len().saturating_sub(list_cap);
    let skip = app.side_sessions_scroll.min(max_scroll);
    if list_cap > 0 {
        app.side_sessions_hover.set(Some((area.x, y, area.width, list_cap as u16, max_scroll)));
    }
    for (line, click) in rows.into_iter().skip(skip).take(list_cap) {
        if y >= max_y {
            break;
        }
        buf.set_line(area.x, y, &clip_line(line, w), area.width);
        if let Some(action) = click {
            app.register_clickable(area.x, y, area.width, 1, action);
        }
        y += 1;
    }
}
