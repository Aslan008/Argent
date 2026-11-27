"""
/doctor — environment self-diagnostics.

Fast, side-effect-free checks of everything Argent depends on: provider
connectivity, model tier and which automatic adaptations are active,
optional dependency stacks, browser automation, MCP configuration.
Each check returns (status, detail) where status is "ok" / "warn" / "fail".
"""

import importlib.util
import platform
import argent.host_os as host_os
import sys
from pathlib import Path

from src.agent.shell import run_text

from rich.table import Table

from argent.config import (
    CONFIG_FILE, get_current_model, get_provider, get_context_window,
    get_model_size_category, get_model_category_override, get_browser_mode,
    get_browser_name, get_mcp_servers, get_hooks_dir, get_skills_dir,
    get_embedding_provider, get_auto_rag,
)

OK, WARN, FAIL = "ok", "warn", "fail"

# ASCII-only markers: must render on legacy Windows consoles (cp1251) too.
_STATUS_STYLE = {
    OK: "[bold green]OK[/bold green]",
    WARN: "[bold yellow]WARN[/bold yellow]",
    FAIL: "[bold red]FAIL[/bold red]",
}


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _check_version():
    try:
        from argent.version import __version__
    except Exception:
        return (WARN, "version unknown")
    # Which extension is loaded matters as much as the number: a wheel built at 22:41 and
    # a .pyd from 18:19 look identical in `pip list`, and "the new feature does not work"
    # has twice turned out to be the old build still on disk.
    try:
        import argparse  # noqa: F401 - keeps this import cheap and side-effect free
        from datetime import datetime
        from pathlib import Path

        import argent_tui

        pyd = Path(argent_tui.__file__)
        built = datetime.fromtimestamp(pyd.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        return (OK, f"Argent v{__version__}; расширение TUI собрано {built}")
    except Exception:
        return (OK, f"Argent v{__version__}; расширение TUI не загружено (запуск без TUI)")


def _check_python():
    v = sys.version_info
    detail = f"Python {v.major}.{v.minor}.{v.micro} on {host_os.system()}"
    return (OK if v >= (3, 10) else WARN, detail)


def _check_provider():
    provider_name = get_provider()
    try:
        from argent.providers import create_provider
        provider = create_provider()
        error = provider.validate_config()
        if error:
            return (FAIL, f"{provider_name}: {error}")
        return (OK, f"{provider_name}: connected")
    except Exception as e:
        return (FAIL, f"{provider_name}: {e}")


def _check_model_tier():
    model = get_current_model()
    provider = get_provider()
    category = get_model_size_category(model)
    override = get_model_category_override()

    from src.agent.strategy import get_model_strategy
    strategy = get_model_strategy(model, provider)

    adaptations = []
    if strategy.wants_constrained_decoding():
        adaptations.append("constrained-decoding")
    if strategy.wants_objective_anchor():
        adaptations.append("objective-anchor")
    adaptations.append("native-tools" if strategy.supports_native_tools() else "json-steps")

    detail = (
        f"{model} -> tier '{category}'"
        + (f" (manual override)" if override else "")
        + f", {type(strategy).__name__}, ctx {get_context_window()}, "
        + ", ".join(adaptations)
    )
    return (OK, detail)


def _check_auxiliary_model():
    from argent.config import get_auxiliary_model, get_auxiliary_provider, get_provider as _gp
    aux = get_auxiliary_model()
    if not aux:
        return (OK, "not set - service tasks use the main model")
    return (OK, f"{get_auxiliary_provider() or _gp()}:{aux} (summarization, /commit)")


def _check_browser():
    if not _module_available("playwright"):
        return (WARN, "playwright not installed — browser tools unavailable")
    try:
        from argent.browser_detect import bundled_chromium_status, detect_browsers, find_obscura
        from argent.config import get_browser_engine
        browsers = detect_browsers()
        mode = get_browser_mode()
        engine = get_browser_engine()
        obscura = find_obscura()
        if mode == "user" and not browsers:
            return (WARN, "mode 'user' but no CDP-capable browser detected")
        names = ", ".join(b.key for b in browsers) if browsers else "none detected"
        obscura_desc = obscura.exe_path if obscura else "not found"
        detail = f"mode '{mode}' (engine '{engine}', obscura: {obscura_desc}, user: {get_browser_name()}); detected: {names}"
        # The isolated mode (and the fallback of 'user' / 'headed=True') uses Playwright's Chromium, whose revision is
        # pinned to the installed Playwright. A stale download means "Executable doesn't exist" at first use.
        bundled = bundled_chromium_status()
        if bundled["known"] and bundled["missing"]:
            have = ", ".join(bundled["installed"]) or "none"
            return (WARN, detail + f"; the bundled Chromium this Playwright needs is missing "
                    f"({', '.join(bundled['missing'])}; installed: {have}) - run: playwright install chromium")
        return (OK, detail)
    except Exception as e:
        return (WARN, f"playwright ok, browser detection failed: {e}")


def _check_rag():
    if not _module_available("chromadb"):
        return (WARN, "chromadb not installed — RAG (/rag_toggle) unavailable")
    emb = get_embedding_provider()
    if emb == "sentence_transformers" and not _module_available("sentence_transformers"):
        return (WARN, "chromadb ok, but sentence-transformers missing "
                      "(set embedding_provider to 'ollama' in the config?)")
    from argent.config import get_auto_retrieve, get_external_kbs
    flags = []
    if get_auto_rag():
        flags.append("auto-RAG")
    if get_auto_retrieve():
        flags.append("auto-retrieve")
    kbs = [kb.get("name", kb.get("id")) for kb in get_external_kbs() if kb.get("enabled", True)]
    detail = f"chromadb + {emb}"
    if flags:
        detail += f" ({', '.join(flags)})"
    if kbs:
        detail += f"; KBs: {', '.join(kbs)}"
    # all-MiniLM is weaker on technical docs; recommend nomic for doc-heavy KBs.
    if kbs and emb != "ollama":
        detail += " — tip: for docs, nomic-embed-text via Ollama beats MiniLM"
    return (OK, detail)


def _check_web_search():
    """Which search engines this session will actually federate."""
    from src.research.search import engine_labels
    active = engine_labels()
    detail = ", ".join(active)

    # Query language and reranker language must match, or the pipeline fights
    # itself: non-English pages get retrieved and then scored so low by an
    # English-only reranker that they never survive into the answer.
    from argent.config import get_search_languages
    from src.research.rerank import active_model_name, _DEFAULT_MODEL
    langs = get_search_languages()
    multilingual_reranker = active_model_name() != _DEFAULT_MODEL
    detail += f"; query languages: {', '.join(langs)}"
    if langs != ["en"] and not multilingual_reranker:
        return (WARN, detail + " — but the reranker is English-only, so non-English "
                "results get buried even when relevant (set 'reranker_model')")
    if multilingual_reranker and langs == ["en"]:
        detail += " (multilingual reranker loaded but queries are English-only)"

    if "Brave" not in active:
        # Brave is a second INDEPENDENT index (DuckDuckGo's results are largely
        # Bing's), so adding it widens recall rather than reshuffling the same
        # pages — and it replaces a scraper with a contracted API.
        detail += (" — optional: add a Brave Search API key for a second "
                   "independent index (config key 'brave_api_key')")
    return (OK, detail)


def _check_optional_deps():
    deps = {
        "json5": "tolerant JSON parsing for weak models",
        "tiktoken": "precise token counting fallback",
        "jedi": "code navigation fallback in grep_search",
        "ddgs": "web search",
    }
    missing = [f"{name} ({why})" for name, why in deps.items() if not _module_available(name)]
    if missing:
        return (WARN, "missing: " + "; ".join(missing))
    return (OK, ", ".join(deps))


def _check_mcp():
    servers = get_mcp_servers()
    if not servers:
        return (OK, "no servers configured")

    import shutil
    import socket

    status = OK
    details = []

    for s in servers:
        name = s["name"]
        stype = s.get("type", "stdio")
        cmd = s.get("command")
        if stype == "stdio" and cmd and not shutil.which(cmd):
            status = WARN
            details.append(f"{name} ({stype}: '{cmd}' not in PATH)")
            continue

        if name == "blender":
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            probe.settimeout(0.2)
            try:
                is_listening = (probe.connect_ex(("localhost", 9876)) == 0)
            except Exception:
                is_listening = False
            finally:
                probe.close()

            if is_listening:
                details.append(f"{name} ({stype}, Blender online :9876)")
            else:
                details.append(f"{name} ({stype}, Blender not running on :9876)")
        else:
            details.append(f"{name} ({stype})")

    return (status, f"{len(servers)} configured: " + ", ".join(details))


def _check_lsp():
    """LSP (multilspy) provides instant diagnostics after edits and cross-
    language code navigation inside grep_search (target=definition, references,
    implementations, call_hierarchy). Without it, Argent falls back to Jedi
    (Python only) and the model discovers errors only at runtime."""
    if not _module_available("multilspy"):
        return (WARN, "multilspy not installed — LSP diagnostics unavailable "
                      "(pip install multilspy or pip install argent-coder[lsp])")
    try:
        from src.lsp.manager import lsp_manager
        if lsp_manager.is_available():
            exts = sorted(lsp_manager.supported_extensions())
            ops = ("post-edit diagnostics; grep_search target=definition / references / "
                   "implementations / call_hierarchy / symbol")
            return (OK, f"multilspy ready — {len(exts)} extensions: "
                        + ", ".join(exts[:8]) + ("…" if len(exts) > 8 else "")
                        + f"; used for: {ops}")
        return (WARN, "multilspy installed but no language server could start")
    except Exception as e:
        return (WARN, f"multilspy check failed: {e}")


def worktree_summary() -> dict:
    """What is uncommitted: counts plus the top-level dirs git does not track.

    Does not measure sizes on purpose — walking a 180 MB data folder to print one
    number costs more than the answer is worth, and naming the directory is enough
    for a person to look. Both `doctor` and `/status` show this line, because it is
    the first thing anyone needs to know about somebody else's tree.
    """
    try:
        inside = run_text(["git", "rev-parse", "--is-inside-work-tree"],
                          capture_output=True, timeout=5)
        if inside.returncode != 0:
            return {"inside": False}
        out = run_text(["git", "status", "--porcelain"], capture_output=True, timeout=5).stdout
    except FileNotFoundError:
        return {"inside": False, "error": "git executable not found"}
    except Exception as e:
        return {"inside": False, "error": f"git check failed: {e}"}

    lines = [line for line in out.splitlines() if line.strip()]
    untracked = [line[3:].strip('"') for line in lines if line.startswith("??")]
    dirs = sorted({path.split("/")[0].rstrip("/") for path in untracked
                   if "/" in path or path.endswith("/")})
    return {"inside": True, "tracked": len(lines) - len(untracked),
            "untracked": len(untracked), "dirs": dirs}


def _check_git():
    summary = worktree_summary()
    if not summary.get("inside"):
        reason = summary.get("error")
        if reason:
            return (FAIL if "not found" in reason else WARN, reason)
        return (WARN, "not a git repository — /commit, checkpoints and rollback unavailable")
    tracked, untracked = summary["tracked"], summary["untracked"]
    if not tracked and not untracked:
        return (OK, "repository detected, clean")
    text = f"repository detected, {tracked} tracked change(s), {untracked} untracked"
    if summary["dirs"]:
        names = ", ".join(summary["dirs"][:5])
        text += f"; untracked dirs: {names} — check .gitignore if that is data"
    return (OK, text)


def _check_extensions():
    hooks_dir = Path(get_hooks_dir())
    skills_dir = Path(get_skills_dir())
    plugins = len(list(hooks_dir.glob("*.py"))) if hooks_dir.exists() else 0
    skills = len(list(skills_dir.glob("*.md"))) if skills_dir.exists() else 0
    return (OK, f"{plugins} plugin(s) in {hooks_dir.name}/, {skills} skill(s) in {skills_dir.name}/")


def _check_local_server():
    """Is the main model on this PC, and if so: is the request queue on and is the PC under load?"""
    from src.agent import governor
    from src.agent.local_backend import classify
    provider = get_provider()
    backend = classify(provider, get_current_model())
    if not backend.local:
        return (OK, f"{provider} is not on this PC - no local load")
    cfg = governor.settings()
    queue = f"queue on (parallelism {cfg['parallelism']})" if cfg["enabled"] else "queue OFF (/lanes on)"
    try:
        from src.agent.pressure import monitor
        mon = monitor()
        if mon.sample():
            return (WARN, f"{backend.family} on port {backend.port}, {queue}; the PC is busy: {mon.reason}")
    except Exception:
        pass
    return (OK, f"{backend.family} on port {backend.port}, {queue}")


def _check_config():
    return (OK, str(CONFIG_FILE))


CHECKS = [
    ("Argent version", _check_version),
    ("Python", _check_python),
    ("Provider", _check_provider),
    ("Model & tier", _check_model_tier),
    ("Auxiliary model", _check_auxiliary_model),
    ("Local model server", _check_local_server),
    ("Browser automation", _check_browser),
    ("RAG / semantic search", _check_rag),
    ("Web search engines", _check_web_search),
    ("Optional deps", _check_optional_deps),
    ("MCP servers", _check_mcp),
    ("LSP diagnostics", _check_lsp),
    ("Git", _check_git),
    ("Plugins & skills", _check_extensions),
    ("Config file", _check_config),
]


def run_diagnostics() -> list:
    """Run all checks, return [(name, status, detail)]. Never raises."""
    results = []
    for name, check in CHECKS:
        try:
            status, detail = check()
        except Exception as e:
            status, detail = FAIL, f"check crashed: {e}"
        results.append((name, status, detail))
    return results


def print_diagnostics():
    """Render the diagnostics table to the console."""
    from argent.ui import console
    results = run_diagnostics()

    table = Table(title="Argent Doctor", show_lines=False, expand=False)
    table.add_column("Check", style="bold cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Details", overflow="fold")

    for name, status, detail in results:
        table.add_row(name, _STATUS_STYLE[status], detail)

    console.print(table)

    fails = sum(1 for _, s, _ in results if s == FAIL)
    warns = sum(1 for _, s, _ in results if s == WARN)
    if fails:
        console.print(f"[bold red]{fails} critical issue(s) found.[/bold red]")
    elif warns:
        console.print(f"[bold yellow]{warns} warning(s) — Argent works, some features are limited.[/bold yellow]")
    else:
        console.print("[bold green]All systems operational.[/bold green]")
