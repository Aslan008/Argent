use ratatui::style::Color;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BgTask {
    pub pid: String,
    pub command: String,
    pub elapsed: u64,
    pub pty: bool,
}

/// The commands running in the background: JSON text
/// (`[{"pid": .., "command": .., "elapsed": .., "pty": ..}, ..]`). Anything
/// unreadable is an empty list — a broken payload must not break the screen.
pub fn parse_background(raw: &str) -> Vec<BgTask> {
    let Ok(items) = serde_json::from_str::<Vec<serde_json::Value>>(raw.trim()) else {
        return Vec::new();
    };
    items
        .into_iter()
        .filter_map(|v| {
            let pid = match v.get("pid") {
                Some(serde_json::Value::String(s)) => s.trim().to_string(),
                Some(other) => other.to_string(),
                None => return None,
            };
            let command = v.get("command")?.as_str()?.trim().to_string();
            if pid.is_empty() || command.is_empty() {
                return None;
            }
            Some(BgTask {
                pid,
                command,
                elapsed: v.get("elapsed").and_then(|e| e.as_u64().or_else(|| e.as_f64().map(|f| f as u64))).unwrap_or(0),
                pty: v.get("pty").and_then(|p| p.as_bool()).unwrap_or(false),
            })
        })
        .collect()
}

/// One finished background command, kept for the panel's "Завершённые" fold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BgDone {
    pub pid: String,
    pub command: String,
    /// `None` when the exit code was never observed.
    pub code: Option<i64>,
    pub secs: u64,
}

impl BgDone {
    pub fn succeeded(&self) -> bool {
        self.code == Some(0)
    }
}

/// The finished commands, JSON text (`[{"pid": .., "command": .., "code": .., "secs": ..}, ..]`).
pub fn parse_background_done(raw: &str) -> Vec<BgDone> {
    let Ok(items) = serde_json::from_str::<Vec<serde_json::Value>>(raw.trim()) else {
        return Vec::new();
    };
    items
        .into_iter()
        .filter_map(|v| {
            let pid = match v.get("pid") {
                Some(serde_json::Value::String(s)) => s.trim().to_string(),
                Some(other) => other.to_string(),
                None => return None,
            };
            let command = v.get("command")?.as_str()?.trim().to_string();
            if pid.is_empty() || command.is_empty() {
                return None;
            }
            Some(BgDone {
                pid,
                command,
                code: v.get("code").and_then(|c| c.as_i64()),
                secs: v.get("secs").and_then(|s| s.as_u64()).unwrap_or(0),
            })
        })
        .collect()
}

/// An open window on one background command: its state and what it printed.
///
/// The panel under the checklist can only name the tasks — a row is one line, and a
/// build's output is hundreds. A click opens this instead: a small terminal of its
/// own, which follows the newest line while the process runs and can be scrolled
/// back, so a command that is still going can be watched without `read_background_command`
/// (which would take the output away from the agent).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BgView {
    pub pid: String,
    pub command: String,
    /// `running`, `done`, `stopped` or `unknown`.
    pub status: String,
    pub elapsed: u64,
    pub code: Option<i64>,
    pub output: String,
    /// Rows scrolled back from the newest line: 0 follows the tail.
    pub scroll: usize,
    /// The `status` line as the last refresh read it, kept while a refresh is in
    /// flight so the window never blinks blank.
    pub error: String,
}

impl BgView {
    pub fn placeholder(pid: &str) -> Self {
        BgView { pid: pid.to_string(), status: "opening".into(), ..Default::default() }
    }

    pub fn running(&self) -> bool {
        self.status == "running"
    }

    /// Which line of the window to draw — one line for the header of the panel.
    pub fn headline(&self) -> String {
        let mark = match self.status.as_str() {
            "running" => "▶",
            "done" => "✓",
            "stopped" => "■",
            _ => "·",
        };
        let mut text = format!("{mark} pid {} · {}", self.pid, self.command);
        match self.status.as_str() {
            "running" => text.push_str(&format!(" · выполняется {}", clock(self.elapsed))),
            "done" => {
                text.push_str(&format!(" · завершён, код {}", self.code.unwrap_or(-1)));
                text.push_str(&format!(" · {}", clock(self.elapsed)));
            }
            "stopped" => text.push_str(" · остановлен"),
            _ => {}
        }
        text
    }

    /// The lines the window shows, wrapped to `width` columns: the tail by default,
    /// the `scroll` rows above it when the wheel or PgUp moved back.
    pub fn window(&self, width: usize, height: usize) -> Vec<String> {
        let rows = wrap_output(&self.output, width.max(1));
        let total = rows.len();
        let visible = height.max(1);
        let back = self.scroll.min(total.saturating_sub(visible.min(total)));
        let end = total.saturating_sub(back);
        let start = end.saturating_sub(visible);
        rows[start..end].to_vec()
    }

    /// How far back the window can be scrolled at this size.
    pub fn max_scroll(&self, width: usize, height: usize) -> usize {
        let total = wrap_output(&self.output, width.max(1)).len();
        total.saturating_sub(height.max(1))
    }
}

fn clock(seconds: u64) -> String {
    if seconds >= 3600 {
        format!("{}ч {:02}м", seconds / 3600, (seconds % 3600) / 60)
    } else if seconds >= 60 {
        format!("{}м {:02}с", seconds / 60, seconds % 60)
    } else {
        format!("{seconds}с")
    }
}

/// Wrap text to `width` columns, keeping empty lines: a build's output is mostly
/// blank space and long lines, and losing either would misrepresent it.
fn wrap_output(text: &str, width: usize) -> Vec<String> {
    let mut rows = Vec::new();
    for raw in text.replace('\r', "").split('\n') {
        let mut rest = raw.trim_end();
        if rest.is_empty() {
            rows.push(String::new());
            continue;
        }
        while rest.chars().count() > width {
            let (head, tail) = split_at_chars(rest, width);
            rows.push(head.to_string());
            rest = tail.trim_start();
        }
        rows.push(rest.to_string());
    }
    while rows.last().map(|r| r.is_empty()).unwrap_or(false) {
        rows.pop();
    }
    rows
}

fn split_at_chars(text: &str, at: usize) -> (&str, &str) {
    let mut index = 0;
    for (count, (byte, _)) in text.char_indices().enumerate() {
        if count == at {
            return (&text[..byte], &text[byte..]);
        }
        index = byte;
    }
    let end = if index < text.len() { text.len() } else { index };
    (&text[..end], "")
}

/// The window's payload from the bridge: `{"pid": .., "status": .., "command": ..,
/// "elapsed": .., "code": .., "output": ..}`.
pub fn parse_bg_view(raw: &str) -> Option<BgView> {
    let value: serde_json::Value = serde_json::from_str(raw.trim()).ok()?;
    if !value.is_object() {
        return None;                       // a list or a number is not a window
    }
    let pid = match value.get("pid") {
        Some(serde_json::Value::String(s)) => s.trim().to_string(),
        Some(other) if !other.is_null() => other.to_string(),
        _ => String::new(),
    };
    let status = value.get("status").and_then(|s| s.as_str()).unwrap_or("unknown").trim().to_string();
    Some(BgView {
        pid,
        command: value.get("command").and_then(|c| c.as_str()).unwrap_or("").trim().to_string(),
        status,
        elapsed: value.get("elapsed").and_then(|e| e.as_u64().or_else(|| e.as_f64().map(|f| f as u64))).unwrap_or(0),
        code: value.get("code").and_then(|c| c.as_i64()),
        output: value.get("output").and_then(|o| o.as_str()).unwrap_or("").to_string(),
        error: value.get("error").and_then(|e| e.as_str()).unwrap_or("").to_string(),
        scroll: 0,
    })
}
// ── sub-agents ───────────────────────────────────────────────────────────────

/// Один субагент, как его отдаёт `state["subagents"]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubRun {
    pub id: u64,
    pub role: String,
    pub task: String,
    /// `running` | `done` | `failed` | `stopped`
    pub status: String,
    pub elapsed: u64,
    pub model: String,
    pub files: usize,
    /// Последняя строка его диалога: панель отвечает «чем он занят» без клика.
    pub last: String,
    pub patch: bool,
}

impl SubRun {
    pub fn running(&self) -> bool {
        self.status == "running"
    }

    pub fn mark(&self) -> &'static str {
        match self.status.as_str() {
            "running" => "●",
            "done" => "✓",
            "failed" => "✗",
            "stopped" => "■",
            _ => "·",
        }
    }

    /// `coder #3` — по этой строке агента узнают в списке и в окне.
    pub fn label(&self) -> String {
        format!("{} #{}", self.role, self.id)
    }
}

/// `[{"id": .., "role": .., "status": .., "elapsed": .., "last": ..}, ..]`.
/// Непонятное — пустой список: сломанная посылка не должна ломать экран.
pub fn parse_subagents(raw: &str) -> Vec<SubRun> {
    let Ok(items) = serde_json::from_str::<Vec<serde_json::Value>>(raw.trim()) else {
        return Vec::new();
    };
    items
        .into_iter()
        .filter_map(|v| {
            let id = v.get("id").and_then(|i| i.as_u64().or_else(|| i.as_str().and_then(|s| s.parse().ok())))?;
            Some(SubRun {
                id,
                role: v.get("role").and_then(|r| r.as_str()).unwrap_or("worker").to_string(),
                task: v.get("task").and_then(|t| t.as_str()).unwrap_or("").to_string(),
                status: v.get("status").and_then(|s| s.as_str()).unwrap_or("unknown").to_string(),
                elapsed: v.get("elapsed").and_then(|e| e.as_f64()).unwrap_or(0.0) as u64,
                model: v.get("model").and_then(|m| m.as_str()).unwrap_or("").to_string(),
                files: v.get("files").and_then(|f| f.as_u64()).unwrap_or(0) as usize,
                last: v.get("last").and_then(|l| l.as_str()).unwrap_or("").to_string(),
                patch: v.get("patch").and_then(|p| p.as_bool()).unwrap_or(false),
            })
        })
        .collect()
}

/// Открытое окно одного субагента: задача, итог и его собственный диалог.
///
/// Строки воркеров больше не идут в чат: они копятся у запуска и показываются
/// здесь — по одному агенту за раз, чтобы рой из четырёх не залил разговор.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SubView {
    pub id: u64,
    pub role: String,
    pub task: String,
    pub status: String,
    pub elapsed: u64,
    pub model: String,
    pub isolation: String,
    pub files: Vec<String>,
    pub patch: String,
    pub report: String,
    pub error: String,
    pub lines: Vec<String>,
    /// Строк отступа от конца: 0 — окно следит за хвостом.
    pub scroll: usize,
}

impl SubView {
    pub fn running(&self) -> bool {
        self.status == "running"
    }

    pub fn label(&self) -> String {
        format!("{} #{}", self.role, self.id)
    }

    pub fn headline(&self) -> String {
        let mark = match self.status.as_str() {
            "running" => "▶",
            "done" => "✓",
            "failed" => "✗",
            "stopped" => "■",
            _ => "·",
        };
        let mut text = format!("{mark} {}", self.label());
        match self.status.as_str() {
            "running" => text.push_str(&format!(" · работает {}", clock(self.elapsed))),
            "done" => text.push_str(&format!(" · готово · {}", clock(self.elapsed))),
            "failed" => text.push_str(&format!(" · не получился · {}", clock(self.elapsed))),
            "stopped" => text.push_str(" · остановлен"),
            _ => {}
        }
        if !self.model.is_empty() {
            text.push_str(&format!(" · {}", self.model));
        }
        text
    }

    /// Всё, что стоит над диалогом: задача, чем кончилось, файлы, патч, отчёт.
    pub fn body(&self) -> String {
        let mut out = String::new();
        if !self.task.is_empty() {
            out.push_str(&format!("Задача: {}\n\n", self.task));
        }
        if !self.error.is_empty() {
            out.push_str(&format!("Ошибка: {}\n\n", self.error));
        }
        if !self.files.is_empty() {
            out.push_str(&format!("Файлы ({}): {}\n\n", self.files.len(), self.files.join(", ")));
        }
        if !self.patch.is_empty() {
            out.push_str(&format!("Патч: {}\n\n", self.patch));
        }
        if !self.report.is_empty() {
            out.push_str(&format!("Отчёт:\n{}\n\n", self.report));
        }
        out.push_str("Диалог:\n");
        out.push_str(&self.lines.join("\n"));
        out
    }

    pub fn window(&self, width: usize, height: usize) -> Vec<String> {
        let rows = wrap_output(&self.body(), width.max(1));
        let total = rows.len();
        let visible = height.max(1);
        let back = self.scroll.min(total.saturating_sub(visible.min(total)));
        let end = total.saturating_sub(back);
        let start = end.saturating_sub(visible);
        rows[start..end].to_vec()
    }

    pub fn max_scroll(&self, width: usize, height: usize) -> usize {
        wrap_output(&self.body(), width.max(1)).len().saturating_sub(height.max(1))
    }
}

/// `{"id": .., "role": .., "task": .., "status": .., "lines": [..], ..}`.
pub fn parse_sub_view(raw: &str) -> Option<SubView> {
    let v: serde_json::Value = serde_json::from_str(raw.trim()).ok()?;
    if !v.is_object() {
        return None;
    }
    let strings = |key: &str| -> Vec<String> {
        v.get(key)
            .and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect())
            .unwrap_or_default()
    };
    Some(SubView {
        id: v.get("id").and_then(|i| i.as_u64()).unwrap_or(0),
        role: v.get("role").and_then(|r| r.as_str()).unwrap_or("worker").to_string(),
        task: v.get("task").and_then(|t| t.as_str()).unwrap_or("").to_string(),
        status: v.get("status").and_then(|s| s.as_str()).unwrap_or("unknown").to_string(),
        elapsed: v.get("elapsed").and_then(|e| e.as_f64()).unwrap_or(0.0) as u64,
        model: v.get("model").and_then(|m| m.as_str()).unwrap_or("").to_string(),
        isolation: v.get("isolation").and_then(|m| m.as_str()).unwrap_or("").to_string(),
        files: strings("files"),
        patch: v.get("patch").and_then(|p| p.as_str()).unwrap_or("").to_string(),
        report: v.get("report").and_then(|r| r.as_str()).unwrap_or("").to_string(),
        error: v.get("error").and_then(|r| r.as_str()).unwrap_or("").to_string(),
        lines: strings("lines"),
        scroll: 0,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbGrid {
    pub cols: usize,
    /// Cells, not pixels: the data holds `rows * 2` pixel rows.
    pub rows: usize,
    /// RGB, row-major, `cols * rows * 2 * 3` bytes.
    pub data: Vec<u8>,
}

impl RgbGrid {
    /// The colour of one pixel, `Reset` outside the grid.
    pub fn pixel(&self, x: usize, y: usize) -> Color {
        if x >= self.cols || y >= self.rows * 2 {
            return Color::Reset;
        }
        let i = (y * self.cols + x) * 3;
        match self.data.get(i..i + 3) {
            Some(px) => Color::Rgb(px[0], px[1], px[2]),
            None => Color::Reset,
        }
    }
}

/// Where the prompt's text sits on the screen, as of the last frame.
///
/// A mouse press is a pair of screen cells; the draft is a string and a caret.
/// Without this box the press cannot become a caret position, which is why
/// clicking in the prompt used to do nothing at all.
#[derive(Debug, Clone, Copy, Default)]
pub struct InputGeom {
    /// Screen row of the first visible text row.
    pub top: u16,
    /// Screen column of the prompt's left edge.
    pub left: u16,
    /// Columns of `❯ ` before the text.
    pub prefix: u16,
    /// Columns the text was wrapped at.
    pub avail: usize,
    /// Rows scrolled away above the visible ones.
    pub skip: usize,
    /// Text rows on screen. Zero when the prompt is not drawn at all.
    pub rows: usize,
    /// Rows between the block's top and the first text row (the panel's edge).
    pub pad: u16,
    /// How far the caret-following scroll had already gone: the wheel can peek
    /// back at most this far, so it never scrolls past the top of the draft.
    pub base_skip: usize,
}

/// A picture brought back by an image tool, ready for the screen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImagePreview {
    /// The bridge counts these: the same payload must not be attached twice.
    pub seq: u64,
    pub path: String,
    pub caption: String,
    pub thumb: RgbGrid,
    pub full: RgbGrid,
}

/// Standard base64, hand-rolled: one picture per turn does not justify a
/// dependency, and the decoding is twenty lines.
pub fn b64_decode(text: &str) -> Vec<u8> {
    fn val(c: u8) -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let mut acc: u32 = 0;
    let mut bits: u32 = 0;
    for &c in text.as_bytes() {
        let Some(v) = val(c) else { continue };
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
        }
    }
    out
}

/// A picture attached to the next message.
///
/// The thumbnail is a grid prepared by Python, ready for the half-block renderer:
/// the Rust side never decodes a picture, the same contract the image cards use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attachment {
    pub label: String,
    pub thumb: RgbGrid,
    /// The wide frame, when Python sent one: the strip draws from it so the
    /// preview matches the space it is given instead of stretching a thumb.
    pub full: Option<RgbGrid>,
}

/// `[{"index":0,"label":"…","thumb":{"cols","rows","rgb"}}]`.
/// Anything unreadable is skipped: a broken payload must not cost the message.
pub fn parse_attachments(raw: &str) -> Vec<Attachment> {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(raw.trim()) else {
        return Vec::new();
    };
    let Some(items) = v.as_array() else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|it| {
            let grid = |key: &str| -> Option<RgbGrid> {
                let g = it.get(key)?;
                let cols = g.get("cols")?.as_u64()? as usize;
                let rows = g.get("rows")?.as_u64()? as usize;
                let data = b64_decode(g.get("rgb")?.as_str()?);
                if cols == 0 || rows == 0 || data.len() < cols * rows * 2 * 3 {
                    return None;
                }
                Some(RgbGrid { cols, rows, data })
            };
            Some(Attachment {
                label: it.get("label").and_then(|l| l.as_str()).unwrap_or("").to_string(),
                thumb: grid("thumb")?,
                full: grid("full"),
            })
        })
        .collect()
}

/// `{"seq": .., "path": .., "thumb": {"cols", "rows", "rgb"}, "full": {..}}`.
/// Anything unreadable is `None`: a broken payload must not break the screen.
pub fn parse_image_preview(raw: &str) -> Option<ImagePreview> {
    let v: serde_json::Value = serde_json::from_str(raw.trim()).ok()?;
    let seq = v.get("seq")?.as_u64()?;
    let grid = |key: &str| -> Option<RgbGrid> {
        let g = v.get(key)?;
        let cols = g.get("cols")?.as_u64()? as usize;
        let rows = g.get("rows")?.as_u64()? as usize;
        let data = b64_decode(g.get("rgb")?.as_str()?);
        if cols == 0 || rows == 0 || data.len() < cols * rows * 2 * 3 {
            return None;
        }
        Some(RgbGrid { cols, rows, data })
    };
    Some(ImagePreview {
        seq,
        path: v.get("path").and_then(|p| p.as_str()).unwrap_or_default().to_string(),
        caption: v.get("caption").and_then(|c| c.as_str()).unwrap_or_default().to_string(),
        thumb: grid("thumb")?,
        full: grid("full")?,
    })
}
