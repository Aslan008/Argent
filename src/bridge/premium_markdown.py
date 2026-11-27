"""The premium look of an answer's markdown, for the TUI (``ui_style = premium``).

The REPL prints an answer's markdown with Rich's defaults: a centred underlined
heading, a bare ``── python ──`` rule over code, hyphens for a divider. That is
faithful and readable, and the classic look keeps it exactly. The premium look
dresses the same markdown as designed blocks — and only draws them differently:
the text, the order and the line breaks are the same, so nothing is lost by
switching.

* ``#`` / ``##`` / ``###`` get an accent bar and, for the first two, a rule under
  them; ``####`` and below are quiet bold;
* a fenced block is a card: a language label over syntax-highlighted code on a
  tinted panel, with a blank row of padding under it;
* a quote has an accent bar, a divider is a thin rule, a table has rounded
  corners and an accent header;
* ``- [x]`` / ``- [ ]`` become ``☑`` / ``☐``;
* inline code is a chip: its own colour on a slightly lighter background.

Colours follow the same palette as the native widgets in the Rust frontend
(``theme::Palette``), with the accent taken from the user's ``theme.yaml``.
"""

from __future__ import annotations

import re
from typing import List

from rich import box
from rich.console import Console, ConsoleOptions, RenderResult
from rich.markdown import BlockQuote, Heading, HorizontalRule, Markdown, TableElement
from rich.segment import Segment
from rich.style import Style
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

import argent.ui as ui

TEXT = "#e6edf3"
MUTED = "#8b949e"
BORDER = "#30363d"
SURFACE = "#161b22"
CODE_BG = "#242c38"
CHIP = "#1c2128"
CODE = "#79c0ff"


def _accent() -> str:
    """The theme's prompt colour, or the shipped blue when it is not a hex value."""
    for word in reversed(str(ui.c.get("user_prompt_symbol", "")).split()):
        if re.fullmatch(r"#[0-9a-fA-F]{6}", word):
            return word
    return "#58a6ff"


ACCENT = _accent()

THEME = Theme({
    "markdown.h1": f"bold {TEXT}",
    "markdown.h2": f"bold {TEXT}",
    "markdown.h3": f"bold {ACCENT}",
    "markdown.h4": f"bold {MUTED}",
    "markdown.h5": f"bold {MUTED}",
    "markdown.h6": f"italic {MUTED}",
    "markdown.code": f"{CODE} on {CHIP}",
    "markdown.link": f"underline {ACCENT}",
    "markdown.link_url": f"underline {ACCENT}",
    "markdown.block_quote": f"italic {MUTED}",
    "markdown.item.bullet": f"bold {ACCENT}",
    "markdown.item.number": f"bold {ACCENT}",
    "markdown.hr": BORDER,
    "markdown.table.header": f"bold {ACCENT}",
    "markdown.table.border": BORDER,
})


def _rule_width(options: ConsoleOptions) -> int:
    return max(8, min(options.max_width, int(ui.s.get("content_width", 110))))


class _Heading(Heading):
    """A heading with an accent bar instead of centring and underlining."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        level = int(self.tag[1:]) if self.tag[1:].isdigit() else 3
        body = self.text.copy()
        body.justify = "left"
        # Markdown already puts a blank row between blocks; none is added here.
        if level <= 2:
            yield Text.assemble(("▌ " if level == 1 else "▎ ", f"bold {ACCENT}"), body)
            yield Text(("━" if level == 1 else "─") * _rule_width(options), style=BORDER)
        elif level == 3:
            yield Text.assemble(("› ", f"bold {ACCENT}"), body)
        else:
            yield Text.assemble(("  ", ""), body)


_CALLOUTS = {
    "[!NOTE]": (ACCENT, "ℹ Примечание"),
    "[!TIP]": ("#3fb950", "✦ Совет"),
    "[!IMPORTANT]": ("#a371f7", "◈ Важно"),
    "[!WARNING]": ("#d29922", "▲ Внимание"),
    "[!CAUTION]": ("#f85149", "✖ Критично"),
}


class _Quote(BlockQuote):
    """A quote or GitHub-style callout: an accent bar down the left, muted/coloured text."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        render_options = options.update(width=options.max_width - 3)
        lines = console.render_lines(self.elements, render_options, style=self.style)
        first_text = "".join(seg.text for seg in lines[0]).strip() if lines else ""
        callout = next(
            ((tag, color, title) for tag, (color, title) in _CALLOUTS.items() if first_text.startswith(tag)),
            None,
        )
        new_line = Segment("\n")
        if callout is not None:
            tag, color, title = callout
            bar = Segment("▎ ", Style(color=color))
            yield bar
            yield Segment(title, Style(color=color, bold=True))
            rest = first_text[len(tag):].strip()
            if rest:
                yield Segment(f"  {rest}", Style(color=TEXT))
            yield new_line
            for line in lines[1:]:
                yield bar
                yield from [Segment(seg.text, Style(color=TEXT)) for seg in line]
                yield new_line
            return

        bar = Segment("▎ ", Style(color=ACCENT))
        for line in lines:
            yield bar
            yield from line
            yield new_line


class _Rule(HorizontalRule):
    """A divider: a thin rule, not a row of hyphens."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        yield Text("─" * _rule_width(options), style=console.get_style("markdown.hr", default="none"))
        yield Text()


class _Table(TableElement):
    """A table with rounded corners; adapts wide tables into readable record cards."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        rows = [[element.content for element in row.cells] for row in (self.body.rows if self.body else [])]
        headings: List[Text] = []
        if self.header is not None and self.header.row is not None:
            for column in self.header.row.cells:
                heading = column.content.copy()
                heading.stylize("markdown.table.header")
                headings.append(heading)

        cols_n = max(len(headings), max((len(r) for r in rows), default=0))
        if cols_n > 2 and _table_natural_width(headings, rows, cols_n) > options.max_width:
            yield from _render_wide_table_cards(headings, rows, options.max_width)
            return

        table = Table(
            box=box.ROUNDED,
            pad_edge=False,
            style="markdown.table.border",
            show_edge=True,
            collapse_padding=False,
        )
        for i, heading in enumerate(headings):
            table.add_column(heading, justify="right" if _numeric_column(rows, i) else "left")
        for row in rows:
            table.add_row(*row)
        yield table


def _table_natural_width(headings: List[Text], rows: List[List[Text]], cols_n: int) -> int:
    widths = [0] * cols_n
    for i, h in enumerate(headings):
        widths[i] = max(widths[i], h.cell_len)
    for row in rows:
        for i, cell in enumerate(row):
            if i < cols_n:
                widths[i] = max(widths[i], cell.cell_len)
    return sum(widths) + 3 * cols_n + 1


def _render_wide_table_cards(
    headings: List[Text],
    rows: List[List[Text]],
    width: int,
) -> RenderResult:
    """Render a wide table as readable key-value cards instead of squashed 3-char columns."""
    yield Text("▄" * width, style=SURFACE)
    head = Text.assemble(
        (" ▍", f"bold {ACCENT}"),
        (f" Таблица · {len(headings)} колонок × {len(rows)} строк", f"bold {MUTED}"),
    )
    head.pad_right(max(0, width - head.cell_len))
    head.stylize(f"on {SURFACE}")
    yield head

    for idx, row in enumerate(rows):
        if idx > 0:
            sep = Text("   " + "─" * max(4, width - 6), style=BORDER)
            sep.pad_right(max(0, width - sep.cell_len))
            sep.stylize(f"on {SURFACE}")
            yield sep
        if row:
            first_label = headings[0].plain.strip() if headings else ""
            title_val = row[0].plain.strip()
            line = Text.assemble(
                (" ▎ ", f"bold {ACCENT}"),
                (f"{first_label}: " if first_label else "", f"{MUTED}"),
                (title_val, f"bold {TEXT}"),
            )
            line.pad_right(max(0, width - line.cell_len))
            line.stylize(f"on {SURFACE}")
            yield line
        for col_i in range(1, len(row)):
            col_name = headings[col_i].plain.strip() if col_i < len(headings) else f"#{col_i + 1}"
            val = row[col_i].plain.strip()
            entry = Text.assemble(("   ", ""), (f"{col_name}: ", MUTED), (val, TEXT))
            entry.pad_right(max(0, width - entry.cell_len))
            entry.stylize(f"on {SURFACE}")
            yield entry

    yield Text("▀" * width, style=SURFACE)


def _numeric_column(rows: List[List[object]], index: int) -> bool:
    """True when every cell in the column is a number, a duration or a percent."""
    values = []
    for row in rows:
        if index >= len(row):
            return False
        text = str(row[index]).strip()
        if not text:
            continue
        if not any(ch.isdigit() for ch in text):
            return False
        if not _NUMBERISH.fullmatch(text):
            return False
        values.append(text)
    return bool(values)


#: `188.3k`, `17m 40s`, `16%`, `-2`, `1/3`, `$0.0100` — a digit, then units only.
_NUMBERISH = re.compile(r"[+\-\u2212$]?\d[\w\s.,:%/\u00b0]*", re.UNICODE)


class PremiumMarkdown(Markdown):
    """Rich's Markdown with the premium blocks swapped in."""

    elements = {
        **Markdown.elements,
        "heading_open": _Heading,
        "blockquote_open": _Quote,
        "hr": _Rule,
        "table_open": _Table,
    }


class CodeCard:
    """A fenced block as a tinted card with soft half-cell edges and no side borders."""

    def __init__(self, lang: str, code: str):
        self.lang = lang or "text"
        self.code = code

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        width = options.max_width
        yield Text("▄" * width, style=CODE_BG)
        if self.lang and self.lang != "text":
            label = Text(f"  {self.lang}", style=f"bold {MUTED}")
            label.pad_right(max(0, width - label.cell_len))
            label.stylize(f"on {CODE_BG}")
            yield label
        yield Syntax(
            self.code.expandtabs(4),
            self.lang,
            theme=ui.s["syntax_theme"],
            line_numbers=False,
            word_wrap=True,
            background_color=CODE_BG,
            padding=(0, 2),
        )
        yield Text("▀" * width, style=CODE_BG)


# The language is the first word of the info string: ``c++``, ``c#`` and ``objective-c``
# are all real, and whatever follows it (``python title=x``) stays out of the label.
_FENCE = re.compile(r"```([\w+#.-]*)[^\n]*\n(.*?)```", re.DOTALL)
_TASK = re.compile(r"(?m)^(\s*(?:[-*+]|\d+[.)])\s+)\[( |x|X)\](?=\s)")


def _task_boxes(text: str) -> str:
    """``- [x] done`` -> ``- ☑ done``; Rich's markdown has no task lists of its own."""
    return _TASK.sub(lambda m: m.group(1) + ("☐" if m.group(2) == " " else "☑"), text)


def renderables(md: str) -> List[object]:
    """What to print for one committed chunk of an answer: prose, and a card per fence."""
    md = md.strip("\n")
    # Formulas first: `$…$` is not Markdown, and Rich would print the LaTeX as written
    # (and eat `\f` in `\frac` as a control character). Code fences are left alone.
    from src.bridge.latex_unicode import render_math

    md = render_math(md)
    out: List[object] = []
    last = 0
    for match in _FENCE.finditer(md):
        before = md[last:match.start()]
        if before.strip():
            out.append(PremiumMarkdown(_task_boxes(before.strip()), code_theme=ui.s["syntax_theme"]))
        out.append(CodeCard(match.group(1) or "text", match.group(2).rstrip("\n")))
        last = match.end()
    rest = md[last:]
    if rest.strip():
        out.append(PremiumMarkdown(_task_boxes(rest.strip()), code_theme=ui.s["syntax_theme"]))
    return out


# Rich starts some blocks (a list, a table) with a blank row of their own. Every chunk
# already ends with one, so printed back to back they leave two; the premium look
# keeps the single row between blocks.
_LEADING_BLANK_ROWS = re.compile(r"\A(?: *\n)+")
_TRAILING_BLANK_ROWS = re.compile(r"\n(?: *\n)*\Z")


def print_committed(md: str, out: Console) -> None:
    """The premium counterpart of ``ui.print_committed_markdown``."""
    if not md.strip("\n"):
        return
    with out.capture() as captured:
        with out.use_theme(THEME):
            for element in renderables(md):
                ui.safe_print(element, out=out)
    body = _LEADING_BLANK_ROWS.sub("", captured.get(), count=1)
    # A divider asks for a blank row of its own; the one printed below is enough.
    out.file.write(_TRAILING_BLANK_ROWS.sub("\n", body, count=1))
    ui.safe_print("", out=out)


__all__ = ["CodeCard", "PremiumMarkdown", "renderables", "print_committed", "THEME", "ACCENT"]
