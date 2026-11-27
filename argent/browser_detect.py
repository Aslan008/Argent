"""
browser_detect.py — Detect installed Chromium-based browsers on Windows.

Supports: Chrome, Yandex Browser, Edge, Brave.
All of these support Chrome DevTools Protocol (CDP) for remote automation.
"""

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from argent.logger import get_logger

log = get_logger("browser_detect")


@dataclass
class BrowserInfo:
    """Information about a detected browser installation."""
    name: str            # Human-readable name (e.g. "Yandex Browser")
    key: str             # Short key for config (e.g. "yandex")
    exe_path: str        # Full path to browser executable
    user_data_dir: str   # Path to user profile data directory


# Known Chromium-based browser locations on Windows.
# Each entry: (key, display_name, list_of_possible_exe_paths, user_data_dir_relative_to_LOCALAPPDATA)
_BROWSER_REGISTRY = [
    (
        "chrome",
        "Google Chrome",
        [
            os.path.join(os.environ.get("PROGRAMFILES", ""), "Google", "Chrome", "Application", "chrome.exe"),
            os.path.join(os.environ.get("PROGRAMFILES(X86)", ""), "Google", "Chrome", "Application", "chrome.exe"),
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Google", "Chrome", "Application", "chrome.exe"),
        ],
        os.path.join("Google", "Chrome", "User Data"),
    ),
    (
        "yandex",
        "Yandex Browser",
        [
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Yandex", "YandexBrowser", "Application", "browser.exe"),
            os.path.join(os.environ.get("PROGRAMFILES", ""), "Yandex", "YandexBrowser", "Application", "browser.exe"),
            os.path.join(os.environ.get("PROGRAMFILES(X86)", ""), "Yandex", "YandexBrowser", "Application", "browser.exe"),
        ],
        os.path.join("Yandex", "YandexBrowser", "User Data"),
    ),
    (
        "edge",
        "Microsoft Edge",
        [
            os.path.join(os.environ.get("PROGRAMFILES(X86)", ""), "Microsoft", "Edge", "Application", "msedge.exe"),
            os.path.join(os.environ.get("PROGRAMFILES", ""), "Microsoft", "Edge", "Application", "msedge.exe"),
        ],
        os.path.join("Microsoft", "Edge", "User Data"),
    ),
    (
        "brave",
        "Brave Browser",
        [
            os.path.join(os.environ.get("PROGRAMFILES", ""), "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
            os.path.join(os.environ.get("PROGRAMFILES(X86)", ""), "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
        ],
        os.path.join("BraveSoftware", "Brave-Browser", "User Data"),
    ),
]


def detect_browsers() -> list[BrowserInfo]:
    """Detect all installed Chromium-based browsers.

    Scans known installation paths and returns a list of BrowserInfo
    for each browser found. Order matches _BROWSER_REGISTRY priority.
    """
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if not local_app_data:
        local_app_data = str(Path.home() / "AppData" / "Local")
    found: list[BrowserInfo] = []

    for key, display_name, exe_candidates, data_dir_rel in _BROWSER_REGISTRY:
        for exe_path in exe_candidates:
            if not exe_path or not os.path.isfile(exe_path):
                continue

            user_data_dir = os.path.join(local_app_data, data_dir_rel)
            info = BrowserInfo(
                name=display_name,
                key=key,
                exe_path=exe_path,
                user_data_dir=user_data_dir,
            )
            found.append(info)
            log.info("Detected %s at %s", display_name, exe_path)
            break  # Take first valid path for this browser

    return found


def find_browser(name: str) -> Optional[BrowserInfo]:
    """Find a specific browser by its key (chrome, yandex, edge, brave).

    Returns None if the browser is not installed.
    """
    if not name or not isinstance(name, str):
        return None
    name_lower = name.lower().strip()
    for browser in detect_browsers():
        if browser.key == name_lower:
            return browser
    return None


def get_default_browser() -> Optional[BrowserInfo]:
    """Get the first detected browser (priority: Chrome > Yandex > Edge > Brave).

    Returns None if no Chromium-based browser is found.
    """
    browsers = detect_browsers()
    return browsers[0] if browsers else None


def resolve_obscura_executable(raw_path: str) -> Optional[str]:
    """Resolve an explicit file or directory path to the Obscura executable."""
    if not raw_path or not isinstance(raw_path, str):
        return None
    cleaned = raw_path.strip().strip('"').strip("'")
    if not cleaned:
        return None
    expanded = Path(os.path.expandvars(cleaned)).expanduser()
    exe_name = "obscura.exe" if os.name == "nt" else "obscura"
    if expanded.is_dir():
        candidate = expanded / exe_name
        return str(candidate) if candidate.is_file() else None
    if expanded.is_file():
        return str(expanded)
    return None


def find_obscura(custom_path: Optional[str] = None) -> Optional[BrowserInfo]:
    """Locate the Obscura headless browser executable.

    Search order:
    1. Explicit custom_path (or config obscura_path)
    2. OBSCURA_PATH / ARGENT_OBSCURA_PATH environment variables
    3. System PATH (obscura.exe / obscura)
    4. Known default install locations (including D:\\Obscura)
    """
    candidates: list[str] = []

    if custom_path is None:
        try:
            from argent.config import get_obscura_path
            custom_path = get_obscura_path()
        except Exception:
            custom_path = ""
    if custom_path:
        resolved = resolve_obscura_executable(custom_path)
        if resolved:
            candidates.append(resolved)

    for env_key in ("OBSCURA_PATH", "ARGENT_OBSCURA_PATH"):
        env_val = os.environ.get(env_key, "")
        resolved = resolve_obscura_executable(env_val)
        if resolved:
            candidates.append(resolved)

    for bin_name in (("obscura.exe", "obscura") if os.name == "nt" else ("obscura",)):
        which_hit = shutil.which(bin_name)
        if which_hit:
            candidates.append(which_hit)

    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "") or str(Path.home() / "AppData" / "Local")
        program_files = os.environ.get("PROGRAMFILES", "")
        candidates.extend([
            os.path.join("D:\\", "Obscura", "obscura.exe"),
            os.path.join(local_app_data, "Obscura", "obscura.exe"),
            os.path.join(program_files, "Obscura", "obscura.exe") if program_files else "",
            str(Path.home() / "Obscura" / "obscura.exe"),
        ])
    else:
        candidates.extend([
            "/usr/local/bin/obscura",
            "/usr/bin/obscura",
            str(Path.home() / ".local" / "bin" / "obscura"),
            str(Path.home() / "Obscura" / "obscura"),
        ])

    for exe_path in candidates:
        if exe_path and os.path.isfile(exe_path):
            storage_dir = str(Path.home() / ".argent" / "obscura_storage")
            return BrowserInfo(
                name="Obscura",
                key="obscura",
                exe_path=exe_path,
                user_data_dir=storage_dir,
            )
    return None


def _playwright_browsers_dir() -> Optional[Path]:
    """Where Playwright keeps the browsers it downloads (None when it lives inside the package)."""
    env = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
    if env == "0":
        return None
    if env:
        return Path(env)
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA", "")) / "ms-playwright"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "ms-playwright"
    return Path.home() / ".cache" / "ms-playwright"


def bundled_chromium_status() -> dict:
    """Is the Chromium that THIS Playwright version asks for installed? Reads files only (no driver start).

    Playwright pins an exact browser revision to its version; after `pip install -U playwright` the old
    download no longer matches and a launch fails with "Executable doesn't exist". Returns
    {"known": bool, "missing": [folder names], "needed": {name: revision}, "installed": [revisions]}."""
    out = {"known": False, "missing": [], "needed": {}, "installed": []}
    try:
        import json
        import playwright
        manifest = Path(playwright.__file__).parent / "driver" / "package" / "browsers.json"
        revisions = {b["name"]: str(b["revision"]) for b in json.loads(manifest.read_text(encoding="utf-8"))["browsers"]}
        root = _playwright_browsers_dir()
        if root is None:
            root = Path(playwright.__file__).parent / "driver" / "package" / ".local-browsers"
        # The window opens as `chromium`, headless as `chromium-headless-shell`.
        for name in ("chromium", "chromium-headless-shell"):
            rev = revisions.get(name)
            if not rev:
                continue
            folder = name.replace("-", "_") if name == "chromium-headless-shell" else name
            out["needed"][name] = rev
            if not (root / f"{folder}-{rev}" / "INSTALLATION_COMPLETE").is_file():
                out["missing"].append(f"{folder}-{rev}")
        if root.is_dir():
            out["installed"] = sorted(p.name for p in root.iterdir() if p.name.startswith("chromium"))
        out["known"] = True
    except Exception as e:  # a layout we do not know: say nothing rather than guess
        log.debug("bundled_chromium_status: %s", e)
    return out
