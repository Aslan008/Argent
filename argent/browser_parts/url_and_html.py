"""URL safety validation, normalization, and HTML-to-Markdown conversion."""

import re
import urllib.parse
from pathlib import Path

_ALLOWED_URL_SCHEMES = {"http", "https"}
_LOCAL_PAGE_SUFFIXES = {".html", ".htm", ".xhtml", ".svg"}


def file_url_problem(raw: str) -> str | None:
    """Why this file:// URL must not be opened, or None when it may."""
    parsed = urllib.parse.urlparse(raw)
    path = urllib.parse.unquote(parsed.path or "")
    if parsed.netloc:
        return "a network host (\\\\server\\share) is not a local page"
    if not path:
        return "the URL has no path to a file"
    if re.match(r"^/[A-Za-z]:", path):
        path = path[1:]
    try:
        target = Path(path).resolve()
        root = Path.cwd().resolve()
    except Exception:
        return f"the path in '{raw}' cannot be read"
    if not target.is_file():
        return f"no such file: {target.as_posix()}"
    if target.suffix.lower() not in _LOCAL_PAGE_SUFFIXES:
        return f"only rendered pages are opened (.html/.htm/.xhtml/.svg) — '{target.name}' is not one"
    try:
        target.relative_to(root)
    except ValueError:
        return f"it is outside the project folder ({root.as_posix()}))"
    return None


def blocked_url_reason(url: str) -> str | None:
    """Error string when this URL must not be opened, else None."""
    if not isinstance(url, str):
        return f"Error: URL must be a string, got {type(url).__name__}"
    if not url or not url.strip():
        return "Error: no URL provided."
    raw = url.strip()
    if raw.startswith(("\\\\", "//")) and not raw.lower().startswith(("http://", "https://")):
        return "Error: refusing to open UNC or protocol-relative network paths in the browser."
    if raw.lower() in ("about:blank", "about:"):
        return None
    scheme = urllib.parse.urlparse(raw).scheme.lower()
    if not scheme:
        return None
    if scheme in _ALLOWED_URL_SCHEMES:
        return None
    if scheme == "file":
        why = file_url_problem(raw)
        if why is None:
            return None
        return (
            f"Error: refusing to open a 'file:' URL in the browser — {why}. "
            "To read a local file use read_file, not the browser."
        )
    return (
        f"Error: refusing to open a '{scheme}:' URL in the browser — only http/https "
        "are allowed. To read a local file use read_file, not the browser."
    )


def normalize_url(url: str) -> str:
    """Normalize user/model input URL for browser navigation."""
    raw = str(url).strip()
    if raw.lower() in ("about:blank", "about:"):
        return "about:blank"
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        return f"http://{raw}"
    return raw


def html_to_markdown(html: str) -> str:
    """Convert HTML to readable Markdown using BeautifulSoup."""
    if not html:
        return ""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        html = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.IGNORECASE | re.DOTALL)
        html = re.sub(r"<style[^>]*>.*?</style>", "", html, flags=re.IGNORECASE | re.DOTALL)
        return html

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "path"]):
        tag.decompose()
    for level in range(1, 7):
        for h in soup.find_all(f"h{level}"):
            h.replace_with(f"\n{'#' * level} {h.get_text(strip=True)}\n")
    for a in soup.find_all("a"):
        href = a.get("href", "")
        text = a.get_text(strip=True)
        if href and text:
            a.replace_with(f"[{text}]({href})")
        elif text:
            a.replace_with(text)
    for tag in soup.find_all(["strong", "b"]):
        tag.replace_with(f"**{tag.get_text(strip=True)}**")
    for tag in soup.find_all(["em", "i"]):
        tag.replace_with(f"*{tag.get_text(strip=True)}*")
    for pre in soup.find_all("pre"):
        code = pre.find("code")
        lang = ""
        if code and code.get("class"):
            for cls in code.get("class", []):
                if cls.startswith("language-"):
                    lang = cls[9:]
                    break
        pre.replace_with(f"\n```{lang}\n{pre.get_text()}\n```\n")
    for code in soup.find_all("code"):
        code.replace_with(f"`{code.get_text()}`")
    for img in soup.find_all("img"):
        img.replace_with(f"![{img.get('alt', 'image')}]({img.get('src', '')})")
    for li in soup.find_all("li"):
        li.replace_with(f"\n- {li.get_text(strip=True)}")
    for p in soup.find_all("p"):
        p.replace_with(f"\n{p.get_text(strip=True)}\n")
    for br in soup.find_all("br"):
        br.replace_with("\n")

    text = re.sub(r"\n{3,}", "\n\n", soup.get_text())
    return text.strip()
