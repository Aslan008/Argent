use ratatui::{
    style::{Color, Modifier},
    text::{Line, Span},
};
use unicode_width::UnicodeWidthStr;

use crate::ansi::{clip_line, line_width};
use crate::app::{App, AppStatus, ClickAction};
use crate::theme::toolbar_style;

// ── toolbar ─────────────────────────────────────────────────────────────────

/// `8600 -> 8.6k`, `900 -> 900` — the REPL toolbar's `_fmt_tokens`.
pub fn fmt_tokens(n: usize) -> String {
    if n >= 1000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

/// `$0.012` below ten cents, `$1.23` above — the same split as `_fmt_cost`.
pub fn fmt_cost(cost: f64) -> String {
    if cost <= 0.0 {
        return String::new();
    }
    if cost < 0.1 {
        format!("${cost:.4}")
    } else {
        format!("${cost:.2}")
    }
}

/// The running session total for the toolbar's right corner.
///
/// `session_summary` is the line the REPL prints, so it is preferred and both
/// frontends say the same thing. The fallback covers a state that carried the
/// raw totals but no summary yet (an older bridge, a partially applied update).
pub fn session_spend(st: &AppStatus) -> String {
    if !st.session_summary.is_empty() {
        return st.session_summary.clone();
    }
    let total = (st.session_prompt + st.session_completion).round() as usize;
    if total == 0 {
        return String::new();
    }
    let cost = fmt_cost(st.session_cost);
    if cost.is_empty() {
        format!("sum {} tok", fmt_tokens(total))
    } else {
        format!("sum {} tok · {cost}", fmt_tokens(total))
    }
}

pub(crate) fn uptime_label(app: &App) -> String {    let mins = app.status.start_time.elapsed().as_secs() / 60;
    let hours = mins / 60;
    if hours > 0 {
        format!("{hours}h {}m", mins % 60)
    } else {
        format!("{mins}m")
    }
}

fn ctx_color(pct: i64) -> Color {
    if pct < 50 {
        Color::Rgb(0x4c, 0xaf, 0x50)
    } else if pct < 80 {
        Color::Rgb(0xff, 0xb3, 0x00)
    } else {
        Color::Rgb(0xe5, 0x39, 0x35)
    }
}

/// The REPL's bottom toolbar (`cli_prompt.build_bottom_toolbar`), as one line
/// plus the click targets hidden inside it.
///
///  CHAT | provider:model | tier:cloud | think:AUTO | cwd:Argent | ctx:12% 3.1k/32.8k | sum … | uptime:5m | /help
pub fn toolbar(app: &App, width: u16) -> (Line<'static>, Vec<(u16, u16, ClickAction)>) {
    let base = toolbar_style();
    let st = &app.status;
    let sep = || Span::styled(" | ", base);
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut targets: Vec<(u16, u16, ClickAction)> = Vec::new();
    let mut x: u16 = 0;

    let push = |spans: &mut Vec<Span<'static>>, s: Span<'static>, x: &mut u16| {
        *x = x.saturating_add(UnicodeWidthStr::width(s.content.as_ref()) as u16);
        spans.push(s);
    };

    push(&mut spans, Span::styled(" ", base), &mut x);
    push(&mut spans, Span::styled(st.mode.clone(), base.add_modifier(Modifier::BOLD)), &mut x);
    if st.orchestrator_enabled {
        push(&mut spans, Span::styled(" ORCH", base.add_modifier(Modifier::BOLD)), &mut x);
    }
    push(&mut spans, sep(), &mut x);

    let pm = format!("{}:{}", st.provider, st.model);
    let x0 = x;
    push(&mut spans, Span::styled(pm, base), &mut x);
    targets.push((x0, x, ClickAction::OpenModelPicker));
    push(&mut spans, sep(), &mut x);

    push(&mut spans, Span::styled(format!("tier:{}", st.tier), base), &mut x);
    push(&mut spans, sep(), &mut x);

    let think = if st.thinking_label.is_empty() {
        st.thinking_level.to_uppercase()
    } else {
        st.thinking_label.clone()
    };
    if !think.is_empty() {
        let x0 = x;
        push(&mut spans, Span::styled(format!("think:{think}"), base), &mut x);
        targets.push((x0, x, ClickAction::OpenThinkingStudio));
        push(&mut spans, sep(), &mut x);
    }

    push(&mut spans, Span::styled(format!("cwd:{}", st.cwd), base), &mut x);

    // Two belts: what you ARE on the left, what it IS DOING on the right. The gap
    // below is the whole mechanism — it absorbs the slack width here, so the state
    // group ends up against the right edge instead of trailing off after the
    // working directory. Nothing is dropped when the window is narrow: the gap
    // simply shrinks to zero.
    let split_index = spans.len();
    let split_x = x;

    if st.ctx_tokens > 0 || st.ctx_percent > 0.0 {
        let x0 = x;
        push(&mut spans, sep(), &mut x);
        let pct = st.ctx_percent.round() as i64;
        push(&mut spans, Span::styled("ctx:", base), &mut x);
        push(&mut spans, Span::styled(format!("{pct}%"), base.fg(ctx_color(pct))), &mut x);
        if st.ctx_max > 0 {
            push(
                &mut spans,
                Span::styled(format!(" {}/{}", fmt_tokens(st.ctx_tokens), fmt_tokens(st.ctx_max)), base),
                &mut x,
            );
        }
        // A number with no way to ask what it means is a dead end: clicking the
        // gauge explains the tokens, the window and the model behind them.
        targets.push((x0, x, ClickAction::ShowContext));
    }
    if !st.session_summary.is_empty() {
        let x0 = x;
        push(&mut spans, sep(), &mut x);
        push(&mut spans, Span::styled(st.session_summary.clone(), base), &mut x);
        targets.push((x0, x, ClickAction::ShowSpend));
    }
    if !st.last_spend.is_empty() {
        let x0 = x;
        push(&mut spans, sep(), &mut x);
        push(&mut spans, Span::styled(st.last_spend.clone(), base), &mut x);
        targets.push((x0, x, ClickAction::ShowSpend));
    }
    // How many messages are waiting. Only when the queue has something in it, so
    // the bar still matches the REPL's (which has no queue concept) when empty.
    let queued = app.message_queue.len();
    if queued > 0 {
        push(&mut spans, sep(), &mut x);
        push(
            &mut spans,
            Span::styled(format!("queue:{queued}"), base.fg(Color::Rgb(0xE5, 0xC0, 0x7B))),
            &mut x,
        );
    }
    push(&mut spans, sep(), &mut x);
    push(&mut spans, Span::styled(format!("uptime:{}", uptime_label(app)), base), &mut x);
    push(&mut spans, sep(), &mut x);
    push(&mut spans, Span::styled("/help", base.fg(Color::Rgb(0x88, 0x88, 0x88))), &mut x);
    let px0 = x;
    let plbl = if app.side_panel_open { " ◧ " } else { " ◨ " };
    push(&mut spans, Span::styled(plbl, base), &mut x);
    targets.push((px0, x, ClickAction::ToggleSidePanel));

    let slack = (width as usize).saturating_sub(x as usize);
    if slack > 0 && split_index > 0 {
        spans.insert(split_index, Span::styled(" ".repeat(slack), base));
        // Everything after the gap moved right by its width.
        for (start, end, _) in targets.iter_mut() {
            if *start >= split_x {
                *start = start.saturating_add(slack as u16);
                *end = end.saturating_add(slack as u16);
            }
        }
    }

    let mut line = clip_line(Line::from(spans), width as usize);
    let used = line_width(&line);
    if used < width as usize {
        line.spans.push(Span::styled(" ".repeat(width as usize - used), base));
    }
    targets.retain(|(a, _, _)| *a < width);
    (line, targets)
}

