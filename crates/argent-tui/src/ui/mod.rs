//! Frame composition: the transcript, the prompt, and the bottom toolbar.

mod modals;
mod overlays;
mod panels;
mod panels_extra;
mod prompt;
mod side_panel;
mod toolbar;

use ratatui::{
    layout::Rect,
    style::{Color, Modifier, Style},
    text::Line,
    widgets::{Scrollbar, ScrollbarOrientation, ScrollbarState},
    Frame,
};
use unicode_width::UnicodeWidthStr;

use self::modals::{approval_rows, model_studio_rows, select_rows, thinking_studio_rows};
use self::overlays::{draw_bg_view, draw_image_overlay, draw_sub_view, draw_tooltip};
use self::panels::{background_rows, todo_rows, BgPanel};
use self::panels_extra::{attachment_strip, queue_panel, subagents_rows, SubPanel};
use self::prompt::menu_rows;
use crate::ansi::line_width;
use crate::app::{App, ClickAction};
use crate::premium;
use crate::view::build_transcript;

pub use self::prompt::wrap_prompt_text;
pub(crate) use self::prompt::{cursor_in_layout, layout_input, menu_items, prompt_block_classic, PromptBlock, MENU_ROWS};
pub use self::toolbar::{fmt_cost, fmt_tokens, session_spend, toolbar};
pub(crate) use self::panels::fmt_step_time;
pub(crate) use self::panels_extra::QUEUE_ROWS;
pub(crate) use self::toolbar::uptime_label;

// ── frame ───────────────────────────────────────────────────────────────────

/// How selected transcript text is painted: reversed in the classic look, a soft
/// accent background (text keeps its colours) in the premium one.
fn selection_style(app: &App) -> Style {
    if app.ui.is_premium() {
        Style::default().bg(app.ui.palette.selection)
    } else {
        Style::default().add_modifier(Modifier::REVERSED)
    }
}

/// Write a row only if it lies inside the frame. ratatui indexes its buffer
/// directly, so a row computed one past the bottom edge (a short terminal with
/// a menu open, say) would otherwise panic instead of being clipped.
pub(super) fn put_line(buf: &mut ratatui::buffer::Buffer, area: Rect, y: u16, line: &Line<'_>, width: u16) {
    if y >= area.y.saturating_add(area.height) {
        return;
    }
    buf.set_line(area.x, y, line, width);
}

/// Draw one frame.
pub fn draw_ui(f: &mut Frame, app: &App) {
    app.clear_clickables();
    app.clear_hoverables();
    app.side_changes_hover.set(None);
    app.side_diff_hover.set(None);
    app.side_ext_hover.set(None);
    app.side_sessions_hover.set(None);
    let full_area = f.area();
    if full_area.width < 8 || full_area.height < 4 {
        return;
    }
    f.buffer_mut().reset();
    app.set_input_box(0, 1, 0, 0, 0);

    let show_side = app.side_panel_open && full_area.width >= 110;
    let (area, side_area) = if show_side {
        let side_w = (full_area.width * 33 / 100).clamp(34, 54);
        let main_w = full_area.width.saturating_sub(side_w + 1);
        (
            Rect {
                x: full_area.x,
                y: full_area.y,
                width: main_w,
                height: full_area.height,
            },
            Some(Rect {
                x: full_area.x + main_w + 1,
                y: full_area.y,
                width: side_w,
                height: full_area.height.saturating_sub(1),
            }),
        )
    } else {
        (full_area, None)
    };
    let w = area.width;
    let h = area.height as usize;

    let premium = app.ui.is_premium();
    // Bottom stack: prompt (or a question), completion menu, toolbar.
    let max_prompt = (h * 4 / 10).clamp(3, 14);
    let mut studio_clicks: Vec<(usize, u16, u16, ClickAction)> = Vec::new();
    let (mut prompt_rows, mut cursor): (Vec<Line<'static>>, Option<(u16, u16)>) =
        if let Some(a) = app.active_approval.as_ref() {
            (approval_rows(app, a, w), None)
        } else if let Some(studio) = app.active_model_studio.as_ref() {
            let (rows, clicks) = model_studio_rows(app, studio, w, max_prompt.max(15));
            studio_clicks = clicks;
            (rows, None)
        } else if let Some(ts) = app.active_thinking_studio.as_ref() {
            let (rows, clicks) = thinking_studio_rows(app, ts, w);
            studio_clicks = clicks;
            (rows, None)
        } else if let Some(s) = app.active_select.as_ref() {
            select_rows(s, w, max_prompt.max(10))
        } else if premium {
            // Soft panel edges only where there is height to spare.
            let b = premium::prompt_block(app, w, max_prompt, h >= 14);
            (b.rows, b.cursor)
        } else {
            let b = prompt_block_classic(app, w, max_prompt);
            (b.rows, b.cursor)
        };
    let modal = app.active_approval.is_some()
        || app.active_select.is_some()
        || app.active_model_studio.is_some()
        || app.active_thinking_studio.is_some();
    let mut menu = if modal {
        Vec::new()
    } else if premium {
        premium::menu_rows(app, w)
    } else {
        menu_rows(app, w)
    };
    let toolbar_h = 1usize;
    // The menu yields to the prompt and the toolbar on a short terminal: with
    // both of those on screen there are only `h - 2` rows left for it.
    menu.truncate(h.saturating_sub(toolbar_h + 1));
    // The queue and the attached pictures sit between the checklist and the prompt.
    // They are measured HERE, before the bottom height is decided: drawn later without
    // reserving their rows, they pushed the prompt out of the area, and a draft vanished
    // exactly when a picture was attached.
    let (mut q_rows, mut q_clicks) = queue_panel(app, w);
    let (mut a_rows, mut a_clicks) = attachment_strip(app, w);
    // The agent's checklist sits between the chat and the prompt. It is the first thing to give way:
    // never in front of a question, and only with room to spare for the chat above it.
    // At most six rows (the header and five steps): the checklist is a glance, not the screen. A
    // click on its header folds it to that one row.
    let todo_room = h
        .saturating_sub(prompt_rows.len() + menu.len() + toolbar_h + q_rows.len() + a_rows.len() + 5)
        .min(6);
    let todo = if modal { Vec::new() } else { todo_rows(app, w, todo_room) };
    // Running background commands go right under the checklist and give way first
    // after it: five rows is already a lot for a list that is usually one item.
    //
    // Only two rows are held back for the chat. Holding four used to push the panel
    // off the screen entirely as soon as a draft wrapped to three lines — so it
    // vanished exactly while a person was writing, when the header earns its row.
    let bg_room = h
        .saturating_sub(prompt_rows.len() + menu.len() + toolbar_h + todo.len()
            + q_rows.len() + a_rows.len() + 2)
        .min(8);
    let bg = if modal {
        BgPanel::empty()
    } else {
        background_rows(app, w, bg_room)
    };
    // At the very least one transcript row survives, however tall the draft: a
    // panel with nothing above it is a wall, not a glance.
    let bg_rows = if h.saturating_sub(prompt_rows.len() + menu.len() + toolbar_h + 1) < bg.rows.len() {
        Vec::new()
    } else {
        bg.rows.clone()
    };
    let bg = BgPanel { rows: bg_rows, ..bg };
    // The sub-agent list sits right under the background panel: work in progress,
    // above everything that belongs to the next message.
    let sub_room = h
        .saturating_sub(prompt_rows.len() + menu.len() + toolbar_h + todo.len()
            + bg.rows.len() + q_rows.len() + a_rows.len() + 2)
        .min(10);
    let sub = if modal {
        SubPanel::empty()
    } else {
        subagents_rows(app, w, sub_room)
    };
    // The stack may never squeeze the transcript out entirely.
    let reserved = prompt_rows.len() + menu.len() + toolbar_h + q_rows.len();
    if reserved + 1 > h {
        let keep = h.saturating_sub(toolbar_h + menu.len() + 1).max(1);
        if !modal {
            let skip = prompt_rows.len().saturating_sub(keep);
            prompt_rows = prompt_rows.into_iter().skip(skip).collect();
            cursor = cursor.map(|(x, y)| (x, y.saturating_sub(skip as u16)));
        }
    }
    // A preview is worth less than the prompt: if the stack still does not fit, the strip
    // gives way row by row instead of pushing the draft off the screen.
    while !a_rows.is_empty()
        && todo.len() + bg.rows.len() + sub.rows.len() + q_rows.len() + a_rows.len()
            + prompt_rows.len() + menu.len() + toolbar_h + 1 > h
    {
        a_rows.pop();
    }
    a_clicks.retain(|(row, _, _, _)| *row < a_rows.len());
    while !q_rows.is_empty()
        && todo.len() + bg.rows.len() + sub.rows.len() + q_rows.len() + a_rows.len()
            + prompt_rows.len() + menu.len() + toolbar_h + 1 > h
    {
        q_rows.pop();
    }
    q_clicks.retain(|(row, _, _, _)| *row < q_rows.len());
    let bottom_h = todo.len() + bg.rows.len() + sub.rows.len() + q_rows.len() + a_rows.len()
        + prompt_rows.len() + menu.len() + toolbar_h;
    let view_max = h.saturating_sub(bottom_h).max(1);
    // Empty space the user scrolled open under the newest output (`App::lower`);
    // the chat always keeps at least half of its rows.
    let over = app.overscroll.min(view_max / 2);
    let chat_max = view_max - over;

    let t = build_transcript(app, w, chat_max, app.scroll_offset);
    app.max_scroll
        .set(if t.exact { t.total.saturating_sub(chat_max) } else { t.total.max(t.scroll + chat_max) });
    app.scroll_used.set(Some(t.scroll));
    // Pin the text at the top of a scrolled-back view, so output that arrives below
    // it (or a prompt that grows) does not slide it. Rows of the live area have no
    // fixed place in the history and cannot be pinned.
    app.scroll_anchor.set(match t.rows.first() {
        Some(r) if t.scroll > 0 && r.anchor.0 < app.messages.len() => {
            Some(crate::app::ScrollAnchor { item: r.anchor.0, row: r.anchor.1, offset: t.scroll })
        }
        _ => None,
    });
    // Short conversations sit at the top with the prompt right under them (as in
    // the terminal); long ones fill the viewport.
    let view_h = if t.exact { t.total.min(chat_max) } else { chat_max };

    let buf = f.buffer_mut();
    let mut texts: Vec<String> = Vec::with_capacity(t.rows.len());
    for (i, row) in t.rows.iter().enumerate() {
        let y = area.y + i as u16;
        put_line(buf, area, y, &row.line, w);
        texts.push(crate::view::row_text(&row.line));
        if let Some(click) = &row.click {
            app.register_clickable(area.x, y, w, 1, click.clone());
        }
    }
    // A tool card is a window on its own output, and several can be on screen at once:
    // the wheel has to know which card the pointer is over.
    {
        let mut rects = app.card_rects.borrow_mut();
        rects.clear();
        let maxes = app.card_max.borrow();
        let mut spans: Vec<(usize, usize, usize)> = Vec::new(); // item, first row, last row
        for (i, row) in t.rows.iter().enumerate() {
            let is_scrollable_card_row = matches!(
                row.click,
                Some(
                    crate::app::ClickAction::ToggleThinking(_)
                        | crate::app::ClickAction::ToggleTool(_)
                        | crate::app::ClickAction::ToggleLiveThought
                )
            );
            if !is_scrollable_card_row {
                continue;
            }
            match spans.last_mut() {
                Some((item, _, last)) if *item == row.anchor.0 && *last + 1 == i => *last = i,
                _ => spans.push((row.anchor.0, i, i)),
            }
        }
        let live_idx = app.messages.len();
        let live_max = app.live_thought_max.get();
        for (item, first, last) in spans {
            let max = if item == live_idx { live_max } else { maxes.get(&item).copied().unwrap_or(0) };
            if max > 0 {
                rects.push((area.x, area.y + first as u16, w, (last - first + 1) as u16, item));
            }
        }
    }
    {
        let mut vt = app.view_text.borrow_mut();
        vt.top = area.y;
        vt.anchors = t.rows.iter().map(|r| r.anchor).collect();
        vt.cols = t.rows.iter().map(|r| r.cols).collect();
        vt.rows = texts;
        vt.width = w;
        vt.view_h = view_h as u16;
    }

    // Mouse selection over the transcript: each visible row asks which of its
    // columns the selection covers, so it stays on the same text while scrolling.
    if let Some(sel) = app.mouse_sel {
        let style = selection_style(app);
        let vt = app.view_text.borrow();
        for (i, (item, row)) in vt.anchors.iter().enumerate() {
            // The rail, the margin and the padding of a card are not text: never painted.
            let cols = vt.cols.get(i).copied().unwrap_or(crate::view::Cols::ALL);
            let text_w = UnicodeWidthStr::width(vt.rows[i].trim_end()).min(cols.to);
            if let Some((from, to)) = crate::selection::selected_columns(&sel, *item, *row, text_w) {
                let from = from.max(cols.from);
                if from >= to {
                    continue;
                }
                let x = area.x + (from as u16).min(w.saturating_sub(1));
                let width = ((to - from) as u16).min(w.saturating_sub(x - area.x));
                if width > 0 {
                    buf.set_style(Rect { x, y: area.y + i as u16, width, height: 1 }, style);
                }
            }
        }
    }

    // Scroll position while looking at history.
    if t.scroll > 0 && view_h > 1 {
        let range = app.max_scroll.get().max(1);
        let mut state = ScrollbarState::new(range).position(range.saturating_sub(t.scroll.min(range)));
        let bar = Scrollbar::default()
            .orientation(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .track_symbol(Some(" "))
            .thumb_symbol("▐")
            .style(Style::default().fg(if premium {
                crate::theme::blend(app.ui.palette.accent, app.ui.palette.base, 0.6)
            } else {
                Color::Rgb(0x6e, 0x76, 0x81)
            }));
        f.render_stateful_widget(
            bar,
            Rect { x: area.x, y: area.y, width: area.width, height: view_h as u16 },
            &mut state,
        );
    }

    // While the chat is scrolled back (or scrolled past its end), a chip over the
    // last row of its area jumps to the newest.
    if premium && (t.scroll > 0 || over > 0) && view_h > 1 {
        let (chip, cx) = premium::jump_chip(&app.ui.palette, w);
        let chip_w = line_width(&chip) as u16;
        if cx + chip_w <= w {
            let cy = area.y + (view_h + over) as u16 - 1;
            f.buffer_mut().set_line(area.x + cx, cy, &chip, chip_w);
            app.register_clickable(area.x + cx, cy, chip_w, 1, ClickAction::ScrollToBottom);
        }
    }

    // The checklist right under the transcript (and the empty space scrolled open), then the prompt.
    let todo_y = area.y + (view_h + over) as u16;
    for (i, row) in todo.iter().enumerate() {
        put_line(f.buffer_mut(), area, todo_y + i as u16, row, w);
    }
    if !todo.is_empty() && todo_y < area.y + area.height {
        // The header row is a button: it folds and unfolds the list.
        app.register_clickable(area.x, todo_y, w, 1, ClickAction::ToggleTodos);
        // The wheel over the panel moves its window, not the chat behind it.
        app.todos_hover.set(Some((area.x, todo_y, w, todo.len() as u16)));
        // Sub-agent rows open their own list.
        for (row, idx) in app.todos_sub_rows.borrow().iter() {
            let y = todo_y + row;
            if y < area.y + area.height {
                app.register_clickable(
                    area.x,
                    y,
                    w,
                    1,
                    ClickAction::ToggleSubTodos(*idx),
                );
            }
        }
        // Under it sits «✓ N готово», itself a button that opens the finished steps.
        let done_count = app.status.todos.iter().filter(|t| t.is_done()).count();
        if !app.todos_folded && done_count > 0 && todo.len() > 1 {
            app.register_clickable(area.x, todo_y + 1, w, 1, ClickAction::ToggleTodosDone);
        }
    } else {
        app.todos_hover.set(None);
        app.todos_scroll_bounds.set((0, 0));
    }
    // The background panel follows the checklist: its header, the nested
    // "Завершённые" fold and every finished row are click targets.
    let bg_y = todo_y + todo.len() as u16;
    for (i, row) in bg.rows.iter().enumerate() {
        put_line(f.buffer_mut(), area, bg_y + i as u16, row, w);
    }
    if !bg.rows.is_empty() && bg_y < area.y + area.height {
        app.register_clickable(area.x, bg_y, w, 1, ClickAction::ToggleBackground);
    }
    if let Some(idx) = bg.done_header {
        let y = bg_y + idx as u16;
        if y < area.y + area.height {
            app.register_clickable(area.x, y, w, 1, ClickAction::ToggleBackgroundDone);
        }
    }
    // Every row opens the window on that task — running or finished: a click is how
    // you look inside a job without printing a hundred lines into the chat.
    for (idx, pid) in bg.task_rows.iter().chain(bg.done_rows.iter()) {
        let y = bg_y + *idx as u16;
        if y < area.y + area.height {
            app.register_clickable(area.x, y, w, 1, ClickAction::OpenBackground(pid.clone()));
        }
    }
    // The ⏹ at the right edge of a running row. Registered after the row itself, so
    // it wins the click where they overlap.
    for (idx, pid) in bg.stop_rows.iter() {
        let y = bg_y + *idx as u16;
        if y < area.y + area.height && w >= 3 {
            app.register_clickable(area.x + w - 2, y, 2, 1, ClickAction::StopBackground(pid.clone()));
        }
    }
    // The sub-agent list, then the queue panel: what goes out once this turn ends.
    let sub_y = bg_y + bg.rows.len() as u16;
    for (i, row) in sub.rows.iter().enumerate() {
        let y = sub_y + i as u16;
        if y < area.y + area.height {
            put_line(f.buffer_mut(), area, y, row, w);
        }
    }
    for (row, id) in sub.agent_rows.iter() {
        let y = sub_y + *row as u16;
        if y < area.y + area.height {
            app.register_clickable(area.x, y, w, 1, ClickAction::OpenSubagent(*id));
        }
    }
    if let Some(row) = sub.header_row {
        let y = sub_y + row as u16;
        if y < area.y + area.height {
            app.register_clickable(area.x, y, w, 1, ClickAction::ToggleSubagents);
        }
    }
    // The ⏹ wins over the row where they overlap.
    for (row, id) in sub.stop_rows.iter() {
        let y = sub_y + *row as u16;
        if y < area.y + area.height && w >= 3 {
            app.register_clickable(area.x + w - 2, y, 2, 1, ClickAction::StopSubagent(*id));
        }
    }
    let qy = sub_y + sub.rows.len() as u16;
    if q_rows.is_empty() {
        app.queue_hover.set(None);
    } else {
        app.queue_hover.set(Some((area.x, qy, w, q_rows.len() as u16)));
    }
    for (i, row) in q_rows.iter().enumerate() {
        let y = qy + i as u16;
        if y < area.y + area.height {
            put_line(f.buffer_mut(), area, y, row, w);
        }
    }
    for (row, x, cw, action) in q_clicks {
        let y = qy + row as u16;
        if y < area.y + area.height {
            app.register_clickable(area.x + x, y, cw, 1, action);
        }
    }
    // The pictures attached to the next message, right above the prompt.
    let ay = qy + q_rows.len() as u16;
    for (i, row) in a_rows.iter().enumerate() {
        let y = ay + i as u16;
        if y < area.y + area.height {
            put_line(f.buffer_mut(), area, y, row, w);
        }
    }
    for (row, x, cw, action) in a_clicks {
        let y = ay + row as u16;
        if y < area.y + area.height {
            app.register_clickable(area.x + x, y, cw, 1, action);
        }
    }
    let py = ay + a_rows.len() as u16;
    app.set_input_origin(py + app.input_geom.get().pad, area.x);
    for (i, row) in prompt_rows.iter().enumerate() {
        put_line(f.buffer_mut(), area, py + i as u16, row, w);
    }
    for (row, x, cw, action) in studio_clicks {
        let y = py + row as u16;
        if y < area.y + area.height {
            app.register_clickable(area.x + x, y, cw, 1, action);
        }
    }
    // Completion menu under the prompt.
    let my = py + prompt_rows.len() as u16;
    for (i, row) in menu.iter().enumerate() {
        put_line(f.buffer_mut(), area, my + i as u16, row, w);
    }

    if let Some(sa) = side_area {
        side_panel::draw_side_panel(f.buffer_mut(), sa, app);
    }

    // Toolbar on the last row (full terminal width).
    let fw = full_area.width;
    let (bar, targets, hovers) = if premium {
        premium::toolbar(app, fw)
    } else {
        let (line, targets) = toolbar(app, fw);
        // The classic bar has no chip objects; attach the same spend hover to
        // the summary span by walking the laid-out row.
        let mut hovers = Vec::new();
        let summary = app.status.session_summary.as_str();
        let breakdown = app.status.spend_breakdown.as_str();
        if !summary.is_empty() && !breakdown.is_empty() {
            let mut x = 0u16;
            for span in &line.spans {
                let sw = UnicodeWidthStr::width(span.content.as_ref()) as u16;
                if span.content.as_ref() == summary {
                    hovers.push((x, sw, breakdown.to_string()));
                    break;
                }
                x = x.saturating_add(sw);
            }
        }
        (line, targets, hovers)
    };
    let ty = full_area.y + full_area.height - 1;
    put_line(f.buffer_mut(), full_area, ty, &bar, fw);
    for (x0, x1, action) in targets {
        app.register_clickable(full_area.x + x0, ty, x1.saturating_sub(x0), 1, action);
    }
    for (x0, width, text) in hovers {
        app.register_hover(full_area.x + x0, ty, width, 1, text);
    }

    // The pointer is over a control that can explain itself: draw its hint.
    if let Some((mx, my)) = app.mouse_pos {
        if app.mouse_sel.is_none()
            && mx >= full_area.x
            && mx < full_area.x + full_area.width
            && my >= full_area.y
            && my < full_area.y + full_area.height
        {
            if let Some(text) = app.hover_text_at(mx, my) {
                draw_tooltip(f, app, mx, my, &text);
            }
        }
    }

    // The picture on the whole screen is drawn last: it is a look at one thing,
    // and the prompt underneath has no business showing through it.
    if let Some(prev) = app.image_view.as_ref() {
        draw_image_overlay(f, full_area, app, prev);
        return;
    }

    // The window on a background task sits above everything but a picture: the
    // person asked to look at one job, so it is not drawn behind the chat.
    // When `side_panel_inline` is active on a wide screen, it renders inside the
    // side panel instead of covering the chat.
    let inline_active = app.side_panel_inline && side_area.is_some();
    app.inline_view_active.set(inline_active);
    if app.bg_view.is_some() && !inline_active {
        draw_bg_view(f, full_area, app);
    }
    // The sub-agent's window is the same kind of thing: one worker, looked at closely.
    if app.sub_view.is_some() && !inline_active {
        draw_sub_view(f, full_area, app);
    }

    if let Some((cx, cy)) = cursor {
        let y = py + cy;
        if cx < w && y < ty {
            f.set_cursor_position((area.x + cx, y));
        }
    }
}


#[cfg(test)]
mod caret_tests {
    use super::*;
    use crate::app::SelectModalData;

    #[test]
    fn the_free_text_prompt_puts_the_caret_where_the_cursor_is() {
        let mut s = SelectModalData::new("id".into(), "Ваш ответ ❯ ".into(), Vec::new(), None);
        for c in "abc".chars() {
            s.filter_insert(c);
        }
        let (x_end, y_end) = select_rows(&s, 80, 10).1.expect("текстовый промпт отдаёт каретку");

        s.filter_left();
        let (x_mid, y_mid) = select_rows(&s, 80, 10).1.expect("каретка есть и в середине");
        assert_eq!(y_mid, y_end, "каретка остаётся на той же строке");
        assert_eq!(x_mid, x_end - 1, "на один символ левее");

        s.filter_home();
        let (x_home, _) = select_rows(&s, 80, 10).1.expect("каретка есть в начале");
        assert!(x_home < x_mid);
    }

    #[test]
    fn the_filter_line_carries_the_caret_too() {
        let mut s = SelectModalData::new(
            "id".into(),
            "Выберите".into(),
            vec!["alpha".into(), "beta".into()],
            None,
        );
        s.filter_insert('a');
        let (rows1, caret1) = select_rows(&s, 80, 12);
        let (x1, row1) = caret1.expect("строка фильтра отдаёт каретку");
        // The filter line sits under the list, and the list shrinks as it filters,
        // so the caret follows the last row rather than a fixed one.
        assert_eq!(row1 as usize, rows1.len() - 1, "каретка на строке фильтра");

        s.filter_insert('l');
        let (rows2, caret2) = select_rows(&s, 80, 12);
        let (x2, row2) = caret2.expect("и после второго символа тоже");
        assert_eq!(row2 as usize, rows2.len() - 1);
        assert_eq!(x2, x1 + 1);
        s.filter_left();
        assert_eq!(select_rows(&s, 80, 12).1.unwrap().0, x1, "шаг влево возвращает каретку");
    }

    #[test]
    fn a_plain_choice_list_gets_no_caret() {
        let s = SelectModalData::new(
            "id".into(),
            "Выберите".into(),
            vec!["alpha".into(), "beta".into()],
            None,
        );
        assert!(select_rows(&s, 80, 12).1.is_none(), "пока ничего не набрано, каретке негде стоять");
    }

    /// A checked option has to be visible as checked, and the count has to say how many
    /// there are: a person reported selecting answers and not being able to see them.
    #[test]
    fn a_multi_choice_shows_what_is_checked() {
        let mut s = SelectModalData::new_full(
            "id".into(),
            "Что включить?".into(),
            vec!["alpha".into(), "beta".into(), "gamma".into()],
            None,
            true,
            None,
        );
        s.selected_idx = 1;
        s.toggle_current();

        let (rows, _) = select_rows(&s, 80, 12);
        let text: Vec<String> = rows.iter().map(|r| r.to_string()).collect();
        let joined = text.join("\n");

        assert!(joined.contains("● beta"), "отметка выбранного видна: {joined}");
        assert!(joined.contains("выбрано: 1"), "счётчик говорит, сколько отмечено: {joined}");
        assert!(joined.contains("○ alpha"), "невыбранные видны как пустые: {joined}");
        assert!(!joined.contains("● alpha") && !joined.contains("● gamma"),
                "отмечен только выбранный: {joined}");
    }

    #[test]
    fn an_unchecked_multi_choice_has_no_counter_noise() {
        let s = SelectModalData::new_full(
            "id".into(),
            "Что включить?".into(),
            vec!["alpha".into()],
            None,
            true,
            None,
        );
        let joined: String = select_rows(&s, 80, 12).0.iter().map(|r| r.to_string()).collect();
        assert!(!joined.contains("выбрано:"), "пока ничего не отмечено, счётчика нет: {joined}");
    }

    /// Two belts: identity left, state right. On a narrow row the gap must vanish
    /// rather than push anything out — a toolbar that drops `ctx` on a small
    /// window would be worse than the flat bar it replaced.
    #[test]
    fn the_state_group_sits_on_the_right_belt() {
        let mut app = App::new();
        app.status.mode = "CHAT".into();
        app.status.provider = "deepseek".into();
        app.status.model = "v4".into();
        app.status.tier = "cloud".into();
        app.status.cwd = "Argent".into();
        app.status.ctx_tokens = 3100;
        app.status.ctx_max = 32800;
        app.status.ctx_percent = 9.5;

        let text = |w: u16| -> String {
            let (line, _) = toolbar(&app, w);
            line.spans.iter().map(|s| s.content.as_ref()).collect()
        };

        let wide = text(200);
        let wide_at = wide.find("ctx:").expect("ctx есть в широкой полосе");
        assert!(wide_at > 140, "состояние не ушло вправо: столбец {wide_at} из 200");
        assert_eq!(wide.chars().count(), 200, "строка должна занимать всю ширину");

        let narrow = text(120);
        let narrow_at = narrow.find("ctx:").expect("ctx есть и в узкой полосе");
        assert!(
            narrow_at < wide_at,
            "зазор не сжимается: {narrow_at} против {wide_at}"
        );
        assert_eq!(narrow.chars().count(), 120, "узкая строка тоже во всю ширину");
    }

    /// How many messages wait must be visible from the bar: the queue strip sits
    /// above the prompt and is easy to miss while typing.
    #[test]
    fn the_queue_counter_appears_only_when_something_waits() {
        use crate::app::QueuedMessage;
        let mut app = App::new();
        app.status.mode = "CHAT".into();
        app.status.cwd = "Argent".into();

        let text = |app: &App| -> String {
            let (line, _) = toolbar(app, 200);
            line.spans.iter().map(|s| s.content.as_ref()).collect()
        };

        assert!(
            !text(&app).contains("queue:"),
            "пустая очередь не должна занимать место: {}",
            text(&app)
        );
        app.message_queue.push(QueuedMessage::plain("первое"));
        app.message_queue.push(QueuedMessage::plain("второе"));
        assert!(
            text(&app).contains("queue:2"),
            "счётчика очереди нет: {}",
            text(&app)
        );
    }

    /// The chips bar is a separate design, and it was showing no queue at all:
    /// switching the look silently removed the counter.
    #[test]
    fn the_premium_bar_shows_the_queue_too() {
        use crate::app::QueuedMessage;
        let mut app = App::new();
        app.status.mode = "CHAT".into();
        app.status.cwd = "Argent".into();
        app.message_queue.push(QueuedMessage::plain("раз"));
        let (line, _, _) = crate::premium::toolbar(&app, 200);
        let text: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
        assert!(text.contains("queue:1"), "чиповый тулбар без счётчика: {text}");
    }
}
