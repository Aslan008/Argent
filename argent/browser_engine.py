"""
browser_engine.py — Playwright-based browser automation engine for Argent.

Provides BrowserEngine (facade over argent.browser_parts.*) and a module-level
singleton `browser_engine`.
"""

import asyncio
import os
import socket
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from argent.browser_parts import actions as _actions
from argent.browser_parts import content_and_tabs as _content_tabs
from argent.browser_parts import lifecycle as _lifecycle
from argent.browser_parts import state_extractor as _state
from argent.browser_parts.dom_scripts import (
    BLOCK_CONTEXT_JS as _BLOCK_CONTEXT_JS,
)
from argent.browser_parts.dom_scripts import (
    BLOCKS_LIB_JS as _BLOCKS_LIB_JS,
)
from argent.browser_parts.dom_scripts import (
    CLEAR_MARKERS_JS as _CLEAR_MARKERS_JS,
)
from argent.browser_parts.dom_scripts import (
    COLLECT_IDX_JS as _COLLECT_IDX_JS,
)
from argent.browser_parts.dom_scripts import (
    TEXT_BLOCKS_JS as _TEXT_BLOCKS_JS,
)
from argent.browser_parts.dom_scripts import (
    WAIT_RAF_JS as _WAIT_RAF_JS,
)
from argent.browser_parts.lifecycle import (
    SessionContext as _SessionContext,
)
from argent.browser_parts.lifecycle import (
    apply_stealth as _apply_stealth_fn,
)
from argent.browser_parts.lifecycle import (
    browser_alive as _browser_alive,
)
from argent.browser_parts.lifecycle import (
    get_stagehand_extension_dir as _get_stagehand_extension_dir,
)
from argent.browser_parts.url_and_html import (
    blocked_url_reason as _blocked_url_reason,
)
from argent.browser_parts.url_and_html import (
    html_to_markdown as _html_to_markdown,
)
from argent.browser_parts.url_and_html import (
    normalize_url as _normalize_url,
)
from argent.logger import get_logger

log = get_logger("browser")


class BrowserEngine:
    """Thread-safe Playwright + Obscura browser manager with named persistent sessions."""

    _NOISE_A11Y_ROLES = _state.NOISE_A11Y_ROLES
    _NOISE_IF_UNNAMED_A11Y_ROLES = _state.NOISE_IF_UNNAMED_A11Y_ROLES
    _INTERACTIVE_A11Y_ROLES = _state.INTERACTIVE_A11Y_ROLES
    _INTERESTING_A11Y_PROPS = _state.INTERESTING_A11Y_PROPS
    _WAIT_RAF_JS = _WAIT_RAF_JS
    _CLEAR_MARKERS_JS = _CLEAR_MARKERS_JS
    _COLLECT_IDX_JS = _COLLECT_IDX_JS
    _BLOCKS_LIB_JS = _BLOCKS_LIB_JS
    _TEXT_BLOCKS_JS = _TEXT_BLOCKS_JS
    _BLOCK_CONTEXT_JS = _BLOCK_CONTEXT_JS

    def __init__(self):
        self._lock = threading.Lock()
        self._playwright = None
        self._browser = None
        self._sessions: Dict[str, _SessionContext] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._headed = False
        self._stealth_applied = False
        self._cdp_mode = False
        self._cdp_process = None
        self._obscura_process = None
        self._engine_name: Optional[str] = None
        self._cdp_port: Optional[int] = None
        self._element_frames = {}
        self._element_metadata = {}
        self._last_fallback_notice: Optional[str] = None

    # -----------------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------------

    @staticmethod
    def _find_free_port(preferred: int = 9222) -> int:
        """Find an available TCP port for CDP, preferring 9222."""
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", preferred))
                return preferred
        except OSError:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                return s.getsockname()[1]

    async def _ensure_browser(
        self,
        headed: bool = False,
        initial_url: Optional[str] = None,
        mode_override: Optional[str] = None,
    ) -> None:
        """Lazy-initialize browser. Routes to Obscura, Playwright isolated, or user CDP mode."""
        from argent.config import get_browser_engine, get_browser_mode

        if mode_override is not None:
            normalized_override = str(mode_override).strip().lower()
            if normalized_override not in ("auto", "user", "isolated"):
                raise ValueError(
                    f"Invalid browser mode '{mode_override}'. Allowed modes: 'auto', 'user', 'isolated'."
                )
            mode = normalized_override if normalized_override != "auto" else get_browser_mode()
        else:
            mode = get_browser_mode()

        desired_cdp = (mode == "user")
        configured_engine = get_browser_engine()
        if mode == "user":
            desired_engine = "user"
        elif configured_engine == "obscura" and not headed:
            desired_engine = "obscura"
        else:
            desired_engine = "chromium"

        if self._browser and (
            self._headed != headed
            or self._cdp_mode != desired_cdp
            or (self._engine_name is not None and self._engine_name != desired_engine)
            or not _browser_alive(self._browser)
        ):
            await self.shutdown()

        if self._browser:
            return

        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError(
                f"Playwright cannot be imported by this interpreter: {sys.executable} ({exc}). "
                f"Install it into that exact environment: \"{sys.executable}\" -m pip install "
                f"playwright && \"{sys.executable}\" -m playwright install chromium"
            ) from exc

        os.environ.setdefault("NODE_OPTIONS", "--no-deprecation")
        if not self._playwright:
            self._playwright = await async_playwright().start()

        if mode == "user":
            await self._connect_user_browser(headed, initial_url=initial_url)
        elif desired_engine == "obscura":
            await self._launch_obscura()
        else:
            if configured_engine == "obscura" and headed:
                self._last_fallback_notice = (
                    "Notice: Obscura is headless-only, so Argent opened a visible Playwright "
                    "Chromium window for headed=True."
                )
            await self._launch_isolated(headed)

    async def _launch_obscura(self) -> None:
        await _lifecycle.launch_obscura(self)

    def _terminate_obscura_process(self) -> None:
        """Terminate Argent-managed Obscura CDP server process if we spawned one."""
        proc = getattr(self, "_obscura_process", None)
        self._obscura_process = None
        if not proc:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except Exception:
                    proc.kill()
        except Exception as e:
            log.debug("Failed to terminate Obscura process: %s", e)

    async def _launch_isolated(self, headed: bool = False) -> None:
        await _lifecycle.launch_isolated(self, headed=headed, get_ext_dir_fn=_get_stagehand_extension_dir)

    def _is_browser_running(self, exe_name: str) -> bool:
        return _lifecycle.is_browser_running(exe_name)

    async def _connect_user_browser(self, headed: bool = False, initial_url: Optional[str] = None) -> None:
        await _lifecycle.connect_user_browser(
            self, headed=headed, initial_url=initial_url, get_ext_dir_fn=_get_stagehand_extension_dir
        )

    async def shutdown(self) -> None:
        await _lifecycle.shutdown_engine(self)

    def get_cdp_url(self) -> Optional[str]:
        """Return the CDP URL of the running browser if available."""
        if self._cdp_port and self._browser:
            return f"http://127.0.0.1:{self._cdp_port}"
        return None

    async def get_page(self, session: str = "default"):
        """Get the active Playwright Page object for a session."""
        sc = await self._get_session(session)
        return sc.page

    def run(self, coro, timeout: int = 120):
        """Run an async coroutine using a persistent background event loop."""
        with self._lock:
            if self._loop is None or self._loop.is_closed():
                self._loop = asyncio.new_event_loop()
                t = threading.Thread(target=self._loop.run_forever, daemon=True)
                t.start()

        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            future.cancel()
            raise TimeoutError(f"Browser operation timed out after {timeout}s")

    # -----------------------------------------------------------------------
    # Session Management
    # -----------------------------------------------------------------------

    async def _get_session(self, session: str = "default") -> _SessionContext:
        return await _lifecycle.get_session(self, session)

    async def _create_session(
        self, session: str, headed: bool = False, initial_url: Optional[str] = None, mode: Optional[str] = None
    ) -> _SessionContext:
        try:
            return await self._create_session_inner(session, headed, initial_url, mode=mode)
        except Exception as e:
            if "Connection closed" in str(e) or "Target closed" in str(e):
                log.warning("Playwright driver appears dead (%s), restarting...", e)
                await self.shutdown()
                return await self._create_session_inner(session, headed, initial_url, mode=mode)
            raise

    async def _create_session_inner(
        self, session: str, headed: bool = False, initial_url: Optional[str] = None, mode: Optional[str] = None
    ) -> _SessionContext:
        return await _lifecycle.create_session_inner(
            self, session, headed=headed, initial_url=initial_url, mode=mode
        )

    async def _apply_stealth(self, page) -> None:
        await _apply_stealth_fn(page)

    async def _wait_for_page_settle(self, page, timeout_ms: int = 1500) -> None:
        """Wait for page DOM content to load and network to settle down."""
        for state in ("domcontentloaded", "networkidle"):
            try:
                await page.wait_for_load_state(state, timeout=timeout_ms)
            except Exception:
                pass
        try:
            await page.wait_for_timeout(500)
        except Exception:
            pass

    async def _format_action_result(
        self, action_msg: str, session: str, return_state: bool = True, max_state_lines: int = 50
    ) -> str:
        """Format an action result, optionally appending current compact page state."""
        if not return_state:
            return action_msg
        try:
            state_text = await self.get_state(session=session)
            lines = state_text.splitlines()
            header_idx = next((i for i, l in enumerate(lines) if l.strip() == "---"), -1)
            if header_idx != -1 and len(lines) - (header_idx + 1) > max_state_lines:
                header = lines[:header_idx + 1]
                elements = lines[header_idx + 1: header_idx + 1 + max_state_lines]
                remaining = len(lines) - (header_idx + 1 + max_state_lines)
                elements.append(
                    f"... ({remaining} more elements off-screen. Call browser_inspect(mode='dom_interactive') for the full list)"
                )
                state_text = "\n".join(header + elements)
            return f"{action_msg}\n\n[Current Page State]:\n{state_text}"
        except Exception as e:
            log.warning("Failed to get auto-state after action: %s", e)
            return f"{action_msg}\n(Call browser_inspect(mode='dom_interactive') to inspect the page)"

    # -----------------------------------------------------------------------
    # Public API: Navigation
    # -----------------------------------------------------------------------

    async def open_page(
        self, url: str, session: str = "default", headed: Optional[bool] = False,
        return_state: bool = True, mode: Optional[str] = None,
    ) -> str:
        """Open a URL in a session. Creates the session if it doesn't exist."""
        blocked = _blocked_url_reason(url)
        if blocked:
            return blocked
        target_url = _normalize_url(url)
        if headed is None:
            running = self._browser is not None and _browser_alive(self._browser)
            headed = bool(self._headed) if running else False
        desired_user = (mode == "user") if (mode and mode != "auto") else None
        if session in self._sessions:
            sc = self._sessions[session]
            mode_mismatch = (desired_user is not None and desired_user != self._cdp_mode)
            if sc.page.is_closed():
                try:
                    sc.page = await sc.context.new_page()
                    await self._apply_stealth(sc.page)
                except Exception:
                    sc = await self._create_session(session, headed, initial_url=target_url, mode=mode)
            elif headed != self._headed or mode_mismatch:
                await self.shutdown()
                sc = await self._create_session(session, headed, initial_url=target_url, mode=mode)
        else:
            sc = await self._create_session(session, headed, initial_url=target_url, mode=mode)

        try:
            if sc.page.url.rstrip("/") != target_url.rstrip("/"):
                await sc.page.goto(target_url, wait_until="domcontentloaded", timeout=30000)
                await sc.page.wait_for_timeout(1000)
        except Exception as e:
            fallback_part = f"\n[{self._last_fallback_notice}]" if self._last_fallback_notice else ""
            self._last_fallback_notice = None
            return f"Error navigating to {target_url}: {e}{fallback_part}"

        title = await sc.page.title()
        current_url = sc.page.url
        if self._cdp_mode:
            mode_label = "CDP (user browser)"
        elif self._engine_name == "obscura":
            mode_label = "isolated (Obscura)"
        else:
            mode_label = "isolated (Playwright)"
        window_status = (
            "VISIBLE (window is open on user's desktop)"
            if self._headed
            else "HEADLESS (background process — no visible window on screen)"
        )
        msg_parts = [
            f"Opened: {current_url}",
            f"Title: {title}",
            f"Mode: {mode_label}",
            f"Window: {window_status}",
        ]
        if self._last_fallback_notice:
            msg_parts.append(f"[{self._last_fallback_notice}]")
            self._last_fallback_notice = None

        return await self._format_action_result("\n".join(msg_parts), session, return_state=return_state)

    async def navigate(self, url: str, session: str = "default", return_state: bool = True) -> str:
        """Navigate the current session to a new URL."""
        blocked = _blocked_url_reason(url)
        if blocked:
            return blocked
        target_url = _normalize_url(url)
        sc = await self._get_session(session)
        try:
            await sc.page.goto(target_url, wait_until="domcontentloaded", timeout=30000)
            await sc.page.wait_for_timeout(1000)
        except Exception as e:
            return f"Error navigating to {target_url}: {e}"

        title = await sc.page.title()
        window_status = (
            "VISIBLE (window is open on user's desktop)"
            if self._headed
            else "HEADLESS (background process — no visible window on screen)"
        )
        msg = f"Navigated to: {sc.page.url}\nTitle: {title}\nWindow: {window_status}"
        return await self._format_action_result(msg, session, return_state=return_state)

    async def go_back(self, session: str = "default", return_state: bool = True) -> str:
        """Go back in browser history."""
        sc = await self._get_session(session)
        await sc.page.go_back(wait_until="domcontentloaded", timeout=15000)
        title = await sc.page.title()
        return await self._format_action_result(
            f"Went back to: {sc.page.url}\nTitle: {title}", session, return_state=return_state
        )

    async def reload(self, session: str = "default", return_state: bool = True) -> str:
        """Reload the current page."""
        sc = await self._get_session(session)
        if sc.page.url in ("about:blank", "chrome://newtab/", "chrome://new-tab-page/"):
            alive_content = [
                p for p in sc.context.pages
                if not p.is_closed() and p.url not in ("about:blank", "chrome://newtab/", "chrome://new-tab-page/")
            ]
            if alive_content:
                sc.page = alive_content[-1]
                log.info("Reload: switched from blank tab to active content page: %s", sc.page.url)
        await sc.page.reload(wait_until="domcontentloaded", timeout=15000)
        title = await sc.page.title()
        msg = f"Reloaded: {sc.page.url}\nTitle: {title}"
        if sc.page.url == "about:blank":
            msg += "\n[Warning]: Current tab is about:blank. Use browser_open or browser_action(action='switch_tab') to target your web page."
        return await self._format_action_result(msg, session, return_state=return_state)

    # -----------------------------------------------------------------------
    # Public API: State Extraction & Accessibility Tree
    # -----------------------------------------------------------------------

    async def get_state(self, session: str = "default", query: Optional[str] = None,
                        scroll_depth: int = 0, mode: Optional[str] = None) -> str:
        return await _state.get_state(self, session=session, query=query, scroll_depth=scroll_depth, mode=mode)

    async def _get_dom_state(self, session: str = "default", query: Optional[str] = None, scroll_depth: int = 0) -> str:
        return await _state.get_dom_state(self, session=session, query=query, scroll_depth=scroll_depth)

    async def get_interactive_elements_raw(self, session: str = "default") -> List[Dict]:
        return await _state.get_interactive_elements_raw(self, session=session)

    @staticmethod
    def _a11y_node_name(node: dict) -> str:
        return _state.a11y_node_name(node)

    @staticmethod
    def _a11y_node_role(node: dict) -> str:
        return _state.a11y_node_role(node)

    @staticmethod
    def _a11y_node_value(node: dict) -> str:
        return _state.a11y_node_value(node)

    @staticmethod
    def _a11y_interesting_props(node: dict) -> list:
        return _state.a11y_interesting_props(node)

    def _a11y_is_interesting(self, role: str, name: str, props: list) -> bool:
        return _state.a11y_is_interesting(role, name, props)

    async def get_accessibility_tree(self, session: str = "default", query: Optional[str] = None, scroll_depth: int = 0) -> str:
        return await _state.get_accessibility_tree(self, session=session, query=query, scroll_depth=scroll_depth)

    async def get_select_options(self, indices: list, session: str = "default") -> Dict[int, List[str]]:
        return await _state.get_select_options(self, indices=indices, session=session)

    async def get_text_blocks(self, session: str = "default", max_blocks: int = 200,
                              min_chars: int = 25, max_chars: int = 600) -> List[Dict]:
        return await _state.get_text_blocks(self, session=session, max_blocks=max_blocks, min_chars=min_chars, max_chars=max_chars)

    async def get_block_contexts(self, session: str = "default", min_chars: int = 25) -> Dict[int, str]:
        return await _state.get_block_contexts(self, session=session, min_chars=min_chars)

    # -----------------------------------------------------------------------
    # Public API: Interaction & Tabs & Extraction
    # -----------------------------------------------------------------------

    async def _click_locator(self, locator, sc, force: bool = False) -> str:
        return await _actions.click_locator(self, locator, sc, force=force)

    async def _fill_locator(self, locator, text: str, sc) -> str:
        return await _actions.fill_locator(self, locator, text, sc)

    async def _resolve_target_locator(
        self, sc, index: Optional[int] = None, selector: Optional[str] = None, text: Optional[str] = None
    ) -> tuple[Optional[Any], Optional[Any], str, str]:
        return await _actions.resolve_target_locator(self, sc, index=index, selector=selector, text=text)

    async def click(self, index: Optional[int] = None, selector: Optional[str] = None, text: Optional[str] = None,
                    session: str = "default", force: bool = False, return_state: bool = True) -> str:
        return await _actions.click(self, index=index, selector=selector, text=text, session=session, force=force, return_state=return_state)

    async def switch_tab(self, index: int, session: str = "default") -> str:
        return await _content_tabs.switch_tab(self, index=index, session=session)

    async def list_tabs(self, session: str = "default") -> str:
        return await _content_tabs.list_tabs(self, session=session)

    async def close_tab(self, index: Optional[int] = None, text: Optional[str] = None,
                        session: str = "default") -> str:
        return await _content_tabs.close_tab(self, index=index, text=text, session=session)

    async def fill_input(self, index: Optional[int] = None, text: str = "", selector: Optional[str] = None,
                         session: str = "default", return_state: bool = True) -> str:
        return await _actions.fill_input(self, index=index, text=text, selector=selector, session=session, return_state=return_state)

    async def select_option(self, index: Optional[int] = None, selector: Optional[str] = None, value: Optional[str] = None,
                            label: Optional[str] = None, session: str = "default", return_state: bool = True) -> str:
        return await _actions.select_option(self, index=index, selector=selector, value=value, label=label, session=session, return_state=return_state)

    async def scroll(self, direction: str = "down", amount: int = 500, index: Optional[int] = None,
                     selector: Optional[str] = None, session: str = "default", return_state: bool = True) -> str:
        return await _actions.scroll(self, direction=direction, amount=amount, index=index, selector=selector, session=session, return_state=return_state)

    async def press_key(self, key: str, session: str = "default", return_state: bool = True) -> str:
        return await _actions.press_key(self, key=key, session=session, return_state=return_state)

    async def fill_form(self, fields: list[dict] | str, submit_index: Optional[int] = None,
                        submit_selector: Optional[str] = None, session: str = "default", return_state: bool = True) -> str:
        return await _actions.fill_form(self, fields=fields, submit_index=submit_index, submit_selector=submit_selector, session=session, return_state=return_state)

    async def upload_file(self, file_path: str | list, index: Optional[int] = None, selector: Optional[str] = None,
                          session: str = "default", return_state: bool = True) -> str:
        return await _actions.upload_file(self, file_path=file_path, index=index, selector=selector, session=session, return_state=return_state)

    async def screenshot(self, path: Optional[str] = None, full_page: bool = False, session: str = "default") -> str:
        return await _content_tabs.screenshot(self, path=path, full_page=full_page, session=session)

    async def get_text(self, index: Optional[int] = None, selector: Optional[str] = None, text: Optional[str] = None, session: str = "default") -> str:
        return await _content_tabs.get_text(self, index=index, selector=selector, text=text, session=session)

    async def get_markdown(self, selector: Optional[str] = None, index: Optional[int] = None, text: Optional[str] = None, session: str = "default") -> str:
        return await _content_tabs.get_markdown(
            self, selector=selector, index=index, text=text, session=session, html_to_markdown_fn=_html_to_markdown
        )

    async def get_html(self, selector: Optional[str] = None, index: Optional[int] = None, text: Optional[str] = None, session: str = "default") -> str:
        return await _content_tabs.get_html(self, selector=selector, index=index, text=text, session=session)

    async def eval_js(self, expression: str, session: str = "default",
                      timeout: float = 15.0, return_state: bool = False) -> str:
        return await _content_tabs.eval_js(self, expression=expression, session=session, timeout=timeout, return_state=return_state)

    async def wait_stable(self, timeout: int = 30000, session: str = "default") -> str:
        return await _actions.wait_stable(self, timeout=timeout, session=session)

    async def wait_for(self, text: Optional[str] = None, selector: Optional[str] = None, expression: Optional[str] = None,
                       state: str = "visible", timeout: float = 15.0, session: str = "default",
                       return_state: bool = True) -> str:
        return await _actions.wait_for(self, text=text, selector=selector, expression=expression, state=state, timeout=timeout, session=session, return_state=return_state)

    # -----------------------------------------------------------------------
    # Public API: Session Cleanup
    # -----------------------------------------------------------------------

    async def close_session(self, session: str = "default") -> str:
        """Close a named browser session."""
        if session not in self._sessions:
            return f"Session '{session}' is not active."

        sc = self._sessions.pop(session)
        if not self._cdp_mode:
            try:
                state_dir = Path.home() / ".argent" / "browser_sessions"
                state_dir.mkdir(parents=True, exist_ok=True)
                state_file = state_dir / f"{session}_storage.json"
                await sc.context.storage_state(path=str(state_file))
                log.info("Saved storage state to %s", state_file)
            except Exception as e:
                log.warning("Failed to save storage state for session %s: %s", session, e)
            try:
                await sc.context.close()
            except Exception:
                pass
        else:
            try:
                await sc.page.close()
            except Exception:
                pass

        if not self._sessions and not self._cdp_mode:
            await self.shutdown()

        return f"Session '{session}' closed."

    async def list_sessions(self) -> str:
        """List active browser sessions."""
        if not self._sessions:
            return "No active browser sessions."
        lines = ["Active browser sessions:"]
        for name, sc in self._sessions.items():
            try:
                url = sc.page.url
                title = await sc.page.title()
            except Exception:
                url = "?"
                title = "?"
            lines.append(f"  - {name}: {url} ({title})")
        return "\n".join(lines)


browser_engine = BrowserEngine()
