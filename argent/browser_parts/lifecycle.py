"""Browser launch, CDP connection, Obscura management, session contexts, and shutdown."""

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any, Optional

from argent.logger import get_logger

log = get_logger("browser")


class SessionContext:
    """Holds a browser context + the active page for one named session."""

    __slots__ = ("context", "page")

    def __init__(self, context, page):
        self.context = context
        self.page = page


def get_stagehand_extension_dir() -> Optional[str]:
    """Dynamically locate Stagehand's built-in extension if installed."""
    try:
        clean_dir = Path.home() / ".argent" / "stagehand_extension"
        if clean_dir.is_dir() and (clean_dir / "manifest.json").is_file():
            return str(clean_dir)
        import stagehand.extension_assets
        ext_dir = stagehand.extension_assets.extension_directory()
        if ext_dir and (ext_dir / "manifest.json").is_file():
            return str(ext_dir)
    except Exception:
        pass
    return None


def browser_alive(browser) -> bool:
    """Return whether a Playwright Browser object is currently connected."""
    probe = getattr(browser, "is_connected", None)
    try:
        return bool(probe() if callable(probe) else probe)
    except Exception:
        return False


def extension_launch_options(ext_dir: Optional[str], headed: bool) -> dict:
    """Options for chromium.launch so Playwright loads an unpacked extension."""
    if not ext_dir:
        return {"args": []}
    options = {
        "args": [f"--disable-extensions-except={ext_dir}", f"--load-extension={ext_dir}"],
        "ignore_default_args": ["--disable-extensions"],
    }
    if not headed:
        options["channel"] = "chromium"
    return options


async def launch_obscura(engine) -> None:
    """Launch Argent-managed Obscura headless CDP server and connect Playwright to it."""
    from argent.browser_detect import find_obscura

    info = find_obscura()
    if not info:
        log.warning("Obscura executable not found, falling back to Playwright Chromium")
        engine._last_fallback_notice = (
            "Notice: Obscura executable not found. Switched to Playwright Chromium. "
            "Configure it with: /browser obscura <path_to_obscura.exe>"
        )
        await engine._launch_isolated(headed=False)
        return

    port = engine._find_free_port(9222)
    storage_dir = Path(info.user_data_dir) if info.user_data_dir else (Path.home() / ".argent" / "obscura_storage")
    storage_dir.mkdir(parents=True, exist_ok=True)
    ready_file = storage_dir / f"ready_{port}.json"
    try:
        ready_file.unlink(missing_ok=True)
    except OSError:
        pass

    cmd = [
        info.exe_path,
        "serve",
        "--port", str(port),
        "--allow-private-network",
        "--stealth",
        "--quiet",
        "--storage-dir", str(storage_dir),
        "--ready-file", str(ready_file),
    ]
    popen_kwargs: dict[str, Any] = {
        "cwd": str(Path(info.exe_path).parent),
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if create_no_window:
        popen_kwargs["creationflags"] = create_no_window

    log.info("Launching Obscura CDP server on port %s: %s", port, info.exe_path)
    try:
        engine._obscura_process = subprocess.Popen(cmd, **popen_kwargs)
    except OSError as e:
        log.warning("Could not start Obscura (%s): %s", info.exe_path, e)
        engine._obscura_process = None
        engine._last_fallback_notice = f"Notice: Could not start Obscura ({e}). Switched to Playwright Chromium."
        await engine._launch_isolated(headed=False)
        return

    ready_port = port
    connected = False
    for _ in range(100):
        if engine._obscura_process.poll() is not None:
            break
        if ready_file.is_file():
            try:
                data = json.loads(ready_file.read_text(encoding="utf-8"))
                ready_port = int(data.get("port") or port)
                connected = True
                break
            except Exception:
                pass
        try:
            _, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), timeout=0.15)
            writer.close()
            await writer.wait_closed()
            connected = True
            break
        except Exception:
            pass
        await asyncio.sleep(0.1)

    try:
        ready_file.unlink(missing_ok=True)
    except OSError:
        pass

    if not connected:
        log.warning("Obscura failed to expose CDP on 127.0.0.1:%s; falling back to Playwright", port)
        engine._terminate_obscura_process()
        engine._last_fallback_notice = (
            f"Notice: Obscura did not start CDP on port {port} in time. Switched to Playwright Chromium."
        )
        await engine._launch_isolated(headed=False)
        return

    try:
        engine._browser = await engine._playwright.chromium.connect_over_cdp(
            f"http://127.0.0.1:{ready_port}", timeout=5000
        )
    except Exception as e:
        log.error("Failed to connect_over_cdp to Obscura: %s, falling back to Playwright", e)
        engine._terminate_obscura_process()
        engine._last_fallback_notice = (
            f"Notice: Failed to connect to Obscura over CDP ({e}). Switched to Playwright Chromium."
        )
        await engine._launch_isolated(headed=False)
        return

    engine._cdp_port = ready_port
    engine._headed = False
    engine._cdp_mode = False
    engine._engine_name = "obscura"
    log.info("Obscura browser connected (cdp_port=%s)", ready_port)


async def launch_isolated(engine, headed: bool = False, *, get_ext_dir_fn=get_stagehand_extension_dir) -> None:
    """Launch Playwright's bundled Chromium (isolated, no user data)."""
    port = engine._find_free_port(9222)
    launch_args = [
        "--disable-blink-features=AutomationControlled",
        "--no-first-run",
        "--no-default-browser-check",
        f"--remote-debugging-port={port}",
        "--remote-allow-origins=*",
        "--enable-unsafe-extension-debugging",
    ]
    launch_kwargs = extension_launch_options(get_ext_dir_fn(), headed)
    launch_args += launch_kwargs.pop("args")

    try:
        try:
            engine._browser = await engine._playwright.chromium.launch(
                headless=not headed, args=launch_args, **launch_kwargs
            )
        except Exception as e:
            if "channel" not in launch_kwargs or "Executable doesn't exist" not in str(e):
                raise
            log.warning(
                "Full Chromium for the new headless mode is not installed; Stagehand's extension will not load: %s",
                str(e).splitlines()[0],
            )
            launch_kwargs.pop("channel")
            engine._browser = await engine._playwright.chromium.launch(
                headless=not headed, args=launch_args, **launch_kwargs
            )
    except Exception as e:
        if "Executable doesn't exist" in str(e):
            from argent.browser_detect import bundled_chromium_status
            missing = ", ".join(bundled_chromium_status()["missing"]) or "the bundled Chromium"
            raise RuntimeError(
                f"Playwright's Chromium is not installed for this Playwright version ({missing}). "
                "Run: playwright install chromium (or set browser mode 'user' to drive your own browser)."
            ) from e
        raise
    engine._cdp_port = port
    engine._headed = headed
    engine._cdp_mode = False
    engine._engine_name = "chromium"
    log.info("Isolated browser launched (headed=%s, cdp_port=%s)", headed, port)


def is_browser_running(exe_name: str) -> bool:
    """Check if a browser process is already running."""
    import argent.host_os as host_os
    from src.agent.shell import run_text
    if host_os.system() != "Windows":
        try:
            result = run_text(["pgrep", "-f", exe_name], capture_output=True)
            return result.returncode == 0
        except Exception:
            return False

    try:
        import psutil
        for proc in psutil.process_iter(["name"]):
            try:
                pname = proc.info.get("name") if proc.info else None
                if pname and pname.lower() == exe_name.lower():
                    return True
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        return False
    except ImportError:
        try:
            result = run_text(["tasklist", "/FI", f"IMAGENAME eq {exe_name}", "/NH"], capture_output=True, timeout=5)
            return exe_name.lower() in result.stdout.lower()
        except Exception:
            return False


async def connect_user_browser(engine, headed: bool = False, initial_url: Optional[str] = None,
                               *, get_ext_dir_fn=get_stagehand_extension_dir) -> None:
    """Connect to the user's real browser via Chrome DevTools Protocol."""
    from argent.browser_detect import find_browser, get_default_browser
    from argent.config import get_browser_name

    if not headed:
        log.info("Headless requested in user mode — CDP requires a visible browser window, falling back to isolated headless")
        engine._last_fallback_notice = (
            "Notice: Headless mode requested in 'user' browser mode. The user's real browser "
            "cannot run headlessly without disrupting open sessions, so Argent automatically "
            "switched to isolated headless Chromium."
        )
        await engine._launch_isolated(headed)
        return

    try:
        engine._browser = await engine._playwright.chromium.connect_over_cdp("http://127.0.0.1:9222", timeout=2000)
        engine._cdp_port = 9222
        engine._cdp_mode = True
        engine._headed = True
        engine._engine_name = "user"
        log.info("Connected to existing browser via CDP on port 9222")
        return
    except Exception:
        log.info("No existing CDP endpoint found, will launch browser")

    browser_name = get_browser_name()
    info = get_default_browser() if browser_name == "auto" else find_browser(browser_name)

    if not info:
        log.warning("No user browser found, falling back to isolated mode")
        engine._last_fallback_notice = (
            "Notice: No supported Chromium-based user browser (Chrome, Yandex, Edge, Brave) "
            "was found installed. Switched to isolated Chromium."
        )
        await engine._launch_isolated(headed)
        return

    argent_user_data = Path.home() / ".argent" / "browser_profiles" / info.key
    argent_user_data.mkdir(parents=True, exist_ok=True)

    try:
        pref_file = argent_user_data / "Default" / "Preferences"
        pref_file.parent.mkdir(parents=True, exist_ok=True)
        prefs = {}
        if pref_file.is_file():
            prefs = json.loads(pref_file.read_text(encoding="utf-8", errors="ignore"))
        ext_prefs = prefs.setdefault("extensions", {})
        ext_prefs.setdefault("ui", {})["developer_mode"] = True
        allowed = ext_prefs.setdefault("allowed_install_sites", [])
        for site in [
            "https://chromewebstore.google.com/*",
            "https://chrome.google.com/*",
            "https://addons.opera.com/*",
            "<all_urls>",
        ]:
            if site not in allowed:
                allowed.append(site)
        prefs.setdefault("safebrowsing", {})["enabled"] = False
        pref_file.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
    except Exception as e:
        log.debug("Could not pre-configure profile Preferences: %s", e)

    cdp_args = [
        info.exe_path,
        "--remote-debugging-port=9222",
        "--remote-allow-origins=*",
        f"--user-data-dir={argent_user_data}",
        "--no-first-run",
        "--no-default-browser-check",
        "--test-type",
        "--enable-unsafe-extension-debugging",
        "--whitelisted-extension-id=kmgeemlmoiohlehomoligkpelnhjbahl,kbllhomkfighlohagocmnjkhfehkombc,knkbjekpciapkagiphkcfdmhgaggjilb,hjkgacheefjckdpkhppjbhldfpdmbbmh",
        "--disable-features=SafeBrowsing,YandexProtect,DisableLoadExtensionCommandLineSwitch",
    ]
    ext_dir = get_ext_dir_fn()
    if ext_dir:
        cdp_args.append(f"--load-extension={ext_dir}")
    if initial_url:
        cdp_args.append(initial_url)
    log.info("Launching %s with CDP (Variant 3): %s (url=%s)", info.name, info.exe_path, initial_url)

    try:
        engine._cdp_process = subprocess.Popen(cdp_args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as e:
        log.warning("Could not start %s (%s): %s", info.name, info.exe_path, e)
        engine._cdp_process = None
        engine._last_fallback_notice = f"Notice: Could not start {info.name} ({e}). Switched to isolated Chromium."
        await engine._launch_isolated(headed)
        return

    connected = False
    for _ in range(48):
        try:
            _, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", 9222), timeout=0.25)
            writer.close()
            await writer.wait_closed()
            connected = True
            break
        except Exception:
            pass
        await asyncio.sleep(0.25)

    if not connected:
        log.warning("Failed to connect to %s CDP on 127.0.0.1:9222 after 12s", info.name)
        engine._cdp_process = None
        log.warning("Falling back to isolated mode")
        engine._last_fallback_notice = (
            f"Notice: Could not connect to {info.name} via CDP on 127.0.0.1:9222 after 12s. "
            "Switched to isolated Chromium."
        )
        await engine._launch_isolated(headed)
        return

    try:
        engine._browser = await engine._playwright.chromium.connect_over_cdp("http://127.0.0.1:9222", timeout=5000)
        engine._cdp_port = 9222
        engine._cdp_mode = True
        engine._headed = True
        engine._engine_name = "user"
        log.info("Connected to %s via CDP", info.name)
    except Exception as e:
        log.error("Failed to connect_over_cdp to %s: %s, falling back to isolated", info.name, e)
        engine._last_fallback_notice = (
            f"Notice: Failed to connect to {info.name} over CDP ({e}). Switched to isolated Chromium."
        )
        await engine._launch_isolated(headed)


async def shutdown_engine(engine) -> None:
    """Close all sessions and disconnect from the browser."""
    for name in list(engine._sessions.keys()):
        try:
            ctx = engine._sessions.pop(name)
            if not engine._cdp_mode:
                try:
                    state_dir = Path.home() / ".argent" / "browser_sessions"
                    state_dir.mkdir(parents=True, exist_ok=True)
                    state_file = state_dir / f"{name}_storage.json"
                    await ctx.context.storage_state(path=str(state_file))
                    log.info("Saved storage state to %s", state_file)
                except Exception as e:
                    log.warning("Failed to save storage state in shutdown: %s", e)
                await ctx.context.close()
        except Exception:
            pass

    if engine._browser:
        try:
            await engine._browser.close()
        except Exception:
            pass
        engine._browser = None

    if engine._playwright:
        try:
            await engine._playwright.stop()
        except Exception:
            pass
        engine._playwright = None

    try:
        from argent.tools.stagehand_tools import reset_stagehand
        reset_stagehand()
    except ImportError:
        pass
    except Exception as e:
        log.warning("Failed to reset Stagehand in shutdown: %s", e)

    engine._cdp_process = None
    engine._terminate_obscura_process()
    engine._element_frames.clear()
    engine._cdp_mode = False
    engine._cdp_port = None
    engine._engine_name = None
    engine._stealth_applied = False
    engine._last_fallback_notice = None
    log.info("Browser engine shut down")


async def apply_stealth(page) -> None:
    """Apply anti-detection patches to a page."""
    try:
        from playwright_stealth import stealth_async
        await stealth_async(page)
        return
    except ImportError:
        pass

    await page.add_init_script("""
        Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
        window.chrome = { runtime: {} };
        const originalQuery = window.navigator.permissions.query;
        window.navigator.permissions.query = (parameters) => (
            parameters.name === 'notifications' ?
            Promise.resolve({ state: Notification.permission }) :
            originalQuery(parameters)
        );
        Object.defineProperty(navigator, 'plugins', { get: () => [1, 2, 3, 4, 5] });
        Object.defineProperty(navigator, 'languages', { get: () => ['en-US', 'en'] });
    """)


async def get_session(engine, session: str = "default") -> SessionContext:
    """Get an existing session or auto-attach in user CDP mode."""
    if session in engine._sessions:
        sc = engine._sessions[session]
        if sc.page.is_closed():
            alive = [p for p in sc.context.pages if not p.is_closed()]
            content_pages = [
                p for p in alive if p.url not in ("about:blank", "chrome://newtab/", "chrome://new-tab-page/")
            ]
            if content_pages:
                sc.page = content_pages[-1]
                log.info("Recovered active content page from context for session '%s': %s", session, sc.page.url)
            elif alive:
                sc.page = alive[-1]
                log.info("Recovered alive page from context for session '%s': %s", session, sc.page.url)
            else:
                try:
                    sc.page = await sc.context.new_page()
                    await engine._apply_stealth(sc.page)
                except Exception:
                    log.warning("Session '%s' context is dead, recreating.", session)
                    del engine._sessions[session]
                    return await engine._create_session(session)
        return sc

    from argent.config import get_browser_mode
    if get_browser_mode() == "user":
        try:
            await engine._ensure_browser()
            if engine._cdp_mode and engine._browser:
                contexts = engine._browser.contexts
                if contexts:
                    context = contexts[0]
                    pages = context.pages
                    if pages:
                        page = pages[-1]
                        sc = SessionContext(context=context, page=page)
                        engine._sessions[session] = sc
                        log.info("Auto-attached to existing tab for session '%s'", session)
                        return sc
        except Exception as e:
            log.warning("Failed to auto-attach to existing CDP page: %s", e)

    raise KeyError(f"Session '{session}' does not exist. Use browser_open first.")


async def create_session_inner(
    engine, session: str, headed: bool = False, initial_url: Optional[str] = None, mode: Optional[str] = None
) -> SessionContext:
    """Inner session creation logic."""
    await engine._ensure_browser(headed, initial_url=initial_url, mode_override=mode)

    if engine._cdp_mode:
        contexts = engine._browser.contexts
        context = contexts[0] if contexts else await engine._browser.new_context()
        page = None
        if context.pages:
            active = context.pages[-1]
            try:
                if active.url in ("about:blank", "chrome://newtab/", "chrome://new-tab-page/"):
                    page = active
            except Exception:
                pass
        if page is None:
            page = await context.new_page()
    else:
        state_dir = Path.home() / ".argent" / "browser_sessions"
        state_file = state_dir / f"{session}_storage.json"
        kwargs = {
            "viewport": {"width": 1280, "height": 720},
            "user_agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            "locale": "en-US",
            "timezone_id": "America/New_York",
            "java_script_enabled": True,
            "accept_downloads": True,
        }
        if state_file.exists():
            kwargs["storage_state"] = str(state_file)
            log.info("Loading storage state from %s for session %s", state_file, session)

        context = await engine._browser.new_context(**kwargs)
        page = await context.new_page()
        if engine._engine_name != "obscura":
            await engine._apply_stealth(page)

    sc = SessionContext(context=context, page=page)
    engine._sessions[session] = sc
    log.info("Session '%s' created (cdp=%s)", session, engine._cdp_mode)

    async def handle_download(download):
        try:
            downloads_dir = Path.home() / "Downloads"
            downloads_dir.mkdir(exist_ok=True)
            final_path = downloads_dir / (download.suggested_filename or "downloaded_file")
            log.info("Downloading to %s...", final_path)
            await download.save_as(str(final_path))
            log.info("Successfully downloaded: %s", final_path)
        except Exception as e:
            log.error("Download failed: %s", e)

    page.on("download", handle_download)

    def on_initial_close():
        if sc.page == page or sc.page.is_closed():
            alive = [p for p in sc.context.pages if not p.is_closed() and p != page]
            content = [
                p for p in alive if p.url not in ("about:blank", "chrome://newtab/", "chrome://new-tab-page/")
            ]
            if content:
                sc.page = content[-1]
            elif alive:
                sc.page = alive[-1]
            log.info("Initial page closed; session '%s' active tab is now: %s", session, getattr(sc.page, "url", "none"))

    page.on("close", on_initial_close)

    def make_page_handler(session_ctx):
        def handle_page(new_page):
            prev_page = session_ctx.page
            session_ctx.page = new_page
            new_page.on("download", handle_download)
            log.info("Auto-switched session to new tab: %s", new_page.url)

            def on_tab_close():
                if session_ctx.page == new_page or session_ctx.page.is_closed():
                    alive = [p for p in session_ctx.context.pages if not p.is_closed() and p != new_page]
                    content = [
                        p for p in alive if p.url not in ("about:blank", "chrome://newtab/", "chrome://new-tab-page/")
                    ]
                    if content:
                        session_ctx.page = content[-1]
                    elif alive:
                        session_ctx.page = alive[-1]
                    elif prev_page and not prev_page.is_closed():
                        session_ctx.page = prev_page
                    log.info(
                        "Active tab closed; session reverted to: %s",
                        getattr(session_ctx.page, "url", "none"),
                    )

            new_page.on("close", on_tab_close)

        return handle_page

    context.on("page", make_page_handler(sc))
    return sc
