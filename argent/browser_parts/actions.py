"""Playwright locator resolution, DOM interaction (click, fill, select, scroll, upload), and waits."""

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Optional

from argent.logger import get_logger

log = get_logger("browser")


async def wait_for_page_settle(page, timeout_ms: int = 1500) -> None:
    """Wait for page DOM content to load and network to settle down."""
    try:
        await page.wait_for_load_state("domcontentloaded", timeout=timeout_ms)
    except Exception:
        pass
    try:
        await page.wait_for_load_state("networkidle", timeout=timeout_ms)
    except Exception:
        pass
    try:
        await page.wait_for_timeout(500)
    except Exception:
        pass


async def click_locator(engine, locator, sc, force: bool = False) -> str:
    """Click a locator with cascading resilient fallbacks for overlays and pointer interception."""
    tag = ""
    try:
        tag = (await locator.evaluate("el => (el.tagName || '').toLowerCase()")) or ""
    except Exception:
        pass

    if tag == "option":
        res = await locator.evaluate("""el => {
            const select = el.closest('select');
            if (select) {
                select.value = el.value;
                select.dispatchEvent(new Event('input', { bubbles: true }));
                select.dispatchEvent(new Event('change', { bubbles: true }));
                return el.text || el.value;
            }
            return null;
        }""")
        await engine._wait_for_page_settle(sc.page)
        if res is not None:
            return f"Selected option '{res}' in dropdown."
        return "Error: Could not find enclosing <select> for option."

    err_l1 = None
    if force:
        try:
            await locator.click(timeout=3000, force=True)
            await engine._wait_for_page_settle(sc.page)
            return ""
        except Exception as e:
            err_l1 = e
    else:
        try:
            await locator.click(timeout=2500, force=False)
            await engine._wait_for_page_settle(sc.page)
            return ""
        except Exception as e:
            err_l1 = e
            log.debug("Standard click failed (%s), escalating to force click", e)

    err_l2 = None
    try:
        await locator.click(timeout=2000, force=True)
        await engine._wait_for_page_settle(sc.page)
        return ""
    except Exception as e:
        err_l2 = e
        log.debug("Force click failed (%s), escalating to DOM JS dispatch click", e)

    try:
        js_res = await locator.evaluate("""el => {
            if (!el) return false;
            const opts = { bubbles: true, cancelable: true, view: window, buttons: 1 };
            el.dispatchEvent(new MouseEvent('mousedown', opts));
            el.dispatchEvent(new MouseEvent('mouseup', opts));
            el.dispatchEvent(new MouseEvent('click', opts));
            if (typeof el.click === 'function') {
                el.click();
            }
            return true;
        }""")
        if js_res:
            await engine._wait_for_page_settle(sc.page)
            return ""
    except Exception as e:
        log.debug("DOM JS click failed: %s", e)

    try:
        delegated = await locator.evaluate("""el => {
            if (!el) return false;
            const clickable = el.closest('[role="button"], [role="link"], li, tr, [class*="item"], [class*="row"]') || el.firstElementChild;
            if (clickable && clickable !== el) {
                const opts = { bubbles: true, cancelable: true, view: window, buttons: 1 };
                clickable.dispatchEvent(new MouseEvent('mousedown', opts));
                clickable.dispatchEvent(new MouseEvent('mouseup', opts));
                clickable.dispatchEvent(new MouseEvent('click', opts));
                if (typeof clickable.click === 'function') {
                    clickable.click();
                }
                return true;
            }
            return false;
        }""")
        if delegated:
            await engine._wait_for_page_settle(sc.page)
            return ""
    except Exception as e:
        log.debug("Delegated click failed: %s", e)

    raise err_l2 or err_l1 or RuntimeError("Failed to click element across all resilient strategies.")


async def fill_locator(engine, locator, text: str, sc) -> str:
    """Fill an input locator or select option if target is a <select> element."""
    tag = ""
    try:
        tag = (await locator.evaluate("el => (el.tagName || '').toLowerCase()")) or ""
    except Exception:
        pass

    if tag == "select":
        res = await locator.evaluate("""(select, val) => {
            let matched = null;
            for (let opt of select.options) {
                if (opt.value === val || opt.text.trim() === val.trim() || opt.value.toLowerCase() === val.toLowerCase() || opt.text.trim().toLowerCase() === val.trim().toLowerCase()) {
                    select.value = opt.value;
                    matched = opt.text || opt.value;
                    break;
                }
            }
            if (matched !== null) {
                select.dispatchEvent(new Event('input', { bubbles: true }));
                select.dispatchEvent(new Event('change', { bubbles: true }));
                return matched;
            }
            return null;
        }""", text)
        await engine._wait_for_page_settle(sc.page)
        if res is not None:
            return f"Selected option '{res}' in <select>."
        return f"Warning: Option '{text}' not found in <select> dropdown."

    try:
        await locator.click(timeout=2000, force=False)
    except Exception:
        try:
            await locator.click(timeout=1000, force=True)
        except Exception:
            try:
                await locator.focus(timeout=1000)
            except Exception:
                pass

    try:
        await locator.fill(str(text), timeout=3000)
    except Exception:
        await locator.evaluate("""(el, val) => {
            if (typeof el.focus === 'function') el.focus();
            el.value = val;
            el.dispatchEvent(new Event('input', { bubbles: true }));
            el.dispatchEvent(new Event('change', { bubbles: true }));
        }""", str(text))

    await engine._wait_for_page_settle(sc.page)
    return ""


async def resolve_target_locator(
    engine, sc, index: Optional[int] = None, selector: Optional[str] = None, text: Optional[str] = None
) -> tuple[Optional[Any], Optional[Any], str, str]:
    """Resolve a target element across index, selector, or text with resilient recovery."""
    if index is not None:
        try:
            index = int(index)
        except (TypeError, ValueError):
            return None, sc.page, f"[{index}]", f"Error: Invalid index {index!r}."

        frame = engine._element_frames.get(index, sc.page)
        el = frame.locator(f'[data-argent-idx="{index}"]')
        try:
            if await el.count() > 0:
                return el.first, frame, f"element [{index}]", ""
        except Exception:
            pass

        meta = engine._element_metadata.get(index)
        if meta:
            name = (meta.get("name") or "").strip()
            role = (meta.get("role") or "").strip()
            if role and name and role.lower() in (
                "button", "link", "checkbox", "radio", "textbox", "combobox", "tab", "menuitem", "heading"
            ):
                try:
                    by_role = frame.get_by_role(role.lower(), name=name)
                    if await by_role.count() > 0:
                        log.info("Recovered element [%d] via role '%s' and name '%s'", index, role, name)
                        return by_role.first, frame, f"element [{index}]", f" (recovered by role '{role}' and name '{name}')"
                except Exception:
                    pass
            if name:
                try:
                    by_text = frame.get_by_text(name, exact=False)
                    if await by_text.count() > 0:
                        log.info("Recovered element [%d] via text '%s'", index, name)
                        return by_text.first, frame, f"element [{index}]", f" (recovered by text '{name}')"
                except Exception:
                    pass
            return None, frame, f"element [{index}]", (
                f"Error: Element [{index}] ('{name}') not found. "
                "The page appears to have re-rendered. Call browser_inspect(mode='dom_interactive') for fresh indices, "
                f"or target by text='{name}'."
            )

        return None, frame, f"element [{index}]", (
            f"Error: Element [{index}] not found. "
            "The page may have changed — call browser_inspect(mode='dom_interactive') to get fresh indices."
        )

    if selector is not None:
        target_locator = None
        target_frame = sc.page
        for frame in sc.page.frames:
            try:
                el = frame.locator(selector)
                if await el.count() > 0:
                    target_locator = el.first
                    target_frame = frame
                    break
            except Exception:
                pass
        if not target_locator:
            target_locator = sc.page.locator(selector).first
            target_frame = sc.page
            try:
                if await target_locator.count() == 0:
                    return None, target_frame, f"selector '{selector}'", f"Error: Element matching selector '{selector}' not found."
            except Exception:
                pass
        return target_locator, target_frame, f"element matching selector '{selector}'", ""

    if text is not None:
        target_locator = None
        target_frame = sc.page
        for frame in sc.page.frames:
            try:
                el = frame.get_by_text(text, exact=False)
                if await el.count() > 0:
                    target_locator = el.first
                    target_frame = frame
                    break
            except Exception:
                pass
        if not target_locator:
            target_locator = sc.page.get_by_text(text, exact=False).first
            target_frame = sc.page
            try:
                if await target_locator.count() == 0:
                    return None, target_frame, f"text '{text}'", f"Error: Element matching text '{text}' not found."
            except Exception:
                pass
        return target_locator, target_frame, f"element matching text '{text}'", ""

    return None, sc.page, "none", "Error: You must specify index, selector, or text."


async def click(
    engine, index: Optional[int] = None, selector: Optional[str] = None, text: Optional[str] = None,
    session: str = "default", force: bool = False, return_state: bool = True
) -> str:
    """Click element by its state index, CSS selector, or visible text."""
    sc = await engine._get_session(session)
    locator, frame, display_name, note = await engine._resolve_target_locator(
        sc, index=index, selector=selector, text=text
    )
    if not locator:
        return note
    try:
        msg = await engine._click_locator(locator, sc, force=force)
        final_msg = msg if msg else f"Clicked {display_name}{note}."
        return await engine._format_action_result(final_msg, session, return_state=return_state)
    except Exception as e:
        return f"Error clicking {display_name}: {e}"


async def fill_input(
    engine, index: Optional[int] = None, text: str = "", selector: Optional[str] = None,
    session: str = "default", return_state: bool = True
) -> str:
    """Clear and fill text into an input element by its state index or CSS selector."""
    sc = await engine._get_session(session)
    text_str = "" if text is None else str(text)
    locator, frame, display_name, note = await engine._resolve_target_locator(sc, index=index, selector=selector)
    if not locator:
        return note
    try:
        msg = await engine._fill_locator(locator, text_str, sc)
        final_msg = f"{msg} ({display_name}{note})" if msg else f"Filled {display_name}{note} with text."
        return await engine._format_action_result(final_msg, session, return_state=return_state)
    except Exception as e:
        return f"Error filling {display_name}: {e}"


async def select_option(
    engine, index: Optional[int] = None, selector: Optional[str] = None, value: Optional[str] = None, label: Optional[str] = None,
    session: str = "default", return_state: bool = True
) -> str:
    """Select an option in a <select> dropdown by index, selector, value, or visible label."""
    sc = await engine._get_session(session)
    locator, frame, display_name, note = await engine._resolve_target_locator(sc, index=index, selector=selector)
    if not locator:
        return note
    target_locator = locator

    try:
        tag = (await target_locator.evaluate("el => (el.tagName || '').toLowerCase()")) or ""
        if tag == "option":
            res = await target_locator.evaluate("""el => {
                const select = el.closest('select');
                if (select) {
                    select.value = el.value;
                    select.dispatchEvent(new Event('input', { bubbles: true }));
                    select.dispatchEvent(new Event('change', { bubbles: true }));
                    return el.text || el.value;
                }
                return null;
            }""")
            await engine._wait_for_page_settle(sc.page)
            if res is not None:
                return await engine._format_action_result(f"Selected option '{res}'.", session, return_state=return_state)
            return "Error: Could not find enclosing <select> for option."

        if tag == "select":
            res = await target_locator.evaluate("""(select, [val, lbl]) => {
                let matched = null;
                for (let opt of select.options) {
                    const valMatch = val && (opt.value === val || opt.value.toLowerCase() === val.toLowerCase());
                    const lblMatch = lbl && (opt.text.trim() === lbl.trim() || opt.text.trim().toLowerCase() === lbl.trim().toLowerCase());
                    if (valMatch || lblMatch || (!val && !lbl)) {
                        select.value = opt.value;
                        matched = opt.text || opt.value;
                        break;
                    }
                }
                if (matched !== null) {
                    select.dispatchEvent(new Event('input', { bubbles: true }));
                    select.dispatchEvent(new Event('change', { bubbles: true }));
                    return matched;
                }
                return null;
            }""", [value, label])
            await engine._wait_for_page_settle(sc.page)
            if res is not None:
                return await engine._format_action_result(
                    f"Selected option '{res}' in <select>.", session, return_state=return_state
                )
            return f"Error: No matching option found in <select> for value='{value}', label='{label}'."

        kwargs = {}
        if value is not None:
            kwargs["value"] = value
        if label is not None:
            kwargs["label"] = label
        await target_locator.select_option(**kwargs)
        await engine._wait_for_page_settle(sc.page)
        return await engine._format_action_result(
            f"Selected option in '{selector or index}'.", session, return_state=return_state
        )
    except Exception as e:
        return f"Error selecting option: {e}"


async def scroll(
    engine, direction: str = "down", amount: int = 500, index: Optional[int] = None,
    selector: Optional[str] = None, session: str = "default", return_state: bool = True
) -> str:
    """Scroll the page or scroll a specific element into view."""
    sc = await engine._get_session(session)

    if index is not None or selector is not None:
        locator, frame, display_name, note = await engine._resolve_target_locator(sc, index=index, selector=selector)
        if not locator:
            return note
        try:
            await locator.scroll_into_view_if_needed(timeout=5000)
            await engine._wait_for_page_settle(sc.page)
            return await engine._format_action_result(
                f"Scrolled {display_name}{note} into view.", session, return_state=return_state
            )
        except Exception as e:
            return f"Error scrolling {display_name}: {e}"

    try:
        amount = abs(int(amount))
    except (TypeError, ValueError):
        amount = 500

    dir_lower = (direction or "down").lower()
    deltas = {"up": (0, -amount), "left": (-amount, 0), "right": (amount, 0)}
    dx, dy = deltas.get(dir_lower, (0, amount))

    await sc.page.evaluate(f"window.scrollBy({dx}, {dy})")
    await engine._wait_for_page_settle(sc.page)
    scroll_x = await sc.page.evaluate("window.scrollX")
    scroll_y = await sc.page.evaluate("window.scrollY")
    page_height = await sc.page.evaluate(
        "Math.max(document.body.scrollHeight, document.documentElement.scrollHeight)"
    )
    final_msg = f"Scrolled {dir_lower} by {amount}px. Position: ({scroll_x}, {scroll_y}) / height: {page_height}px."
    return await engine._format_action_result(final_msg, session, return_state=return_state)


async def press_key(engine, key: str, session: str = "default", return_state: bool = True) -> str:
    """Press a keyboard key (Enter, Escape, Tab, etc.)."""
    sc = await engine._get_session(session)
    try:
        await sc.page.keyboard.press(key)
        await engine._wait_for_page_settle(sc.page)
        return await engine._format_action_result(f"Pressed key: {key}", session, return_state=return_state)
    except Exception as e:
        return f"Error pressing key '{key}': {e}"


async def fill_form(
    engine, fields: list[dict] | str, submit_index: Optional[int] = None,
    submit_selector: Optional[str] = None, session: str = "default", return_state: bool = True
) -> str:
    """Batch-fill multiple form fields and optionally submit the form in one step."""
    await engine._get_session(session)
    if isinstance(fields, str):
        try:
            fields = json.loads(fields)
        except Exception as e:
            return f"Error: Invalid JSON for fields: {e}"
    if not isinstance(fields, list):
        return "Error: fields must be a list of field specifications."

    filled_summary = []
    for item in fields:
        if not isinstance(item, dict):
            continue
        idx = item.get("index")
        sel = item.get("selector")
        val = item.get("value", "")
        ftype = str(item.get("type", "input")).lower()

        if idx is None and sel is None:
            continue

        if ftype == "select":
            res = await engine.select_option(index=idx, selector=sel, value=val, session=session, return_state=False)
            filled_summary.append(f"Select [{idx if idx is not None else sel}] -> {res}")
        else:
            res = await engine.fill_input(text=val, index=idx, selector=sel, session=session, return_state=False)
            filled_summary.append(f"Field [{idx if idx is not None else sel}] -> {res}")

    if submit_index is not None or submit_selector is not None:
        click_res = await engine.click(index=submit_index, selector=submit_selector, session=session, return_state=False)
        filled_summary.append(f"Submit [{submit_index if submit_index is not None else submit_selector}] -> {click_res}")

    final_msg = "Form filled:\n" + "\n".join(filled_summary)
    return await engine._format_action_result(final_msg, session, return_state=return_state)


async def upload_file(
    engine, file_path: str | list, index: Optional[int] = None, selector: Optional[str] = None,
    session: str = "default", return_state: bool = True
) -> str:
    """Upload one or more local files to a file input or trigger a file chooser dialog."""
    raw_paths = []
    if isinstance(file_path, (str, Path)):
        s = str(file_path).strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                raw_paths = parsed if isinstance(parsed, list) else [file_path]
            except Exception:
                try:
                    import ast
                    parsed = ast.literal_eval(s)
                    raw_paths = parsed if isinstance(parsed, list) else [file_path]
                except Exception:
                    raw_paths = [file_path]
        else:
            raw_paths = [file_path]
    else:
        raw_paths = list(file_path or [])

    resolved_paths = []
    for p in raw_paths:
        rp = Path(p).expanduser().resolve()
        if not rp.exists():
            return f"Error: Local file '{p}' does not exist."
        resolved_paths.append(rp)

    if not resolved_paths:
        return "Error: No valid file paths provided for upload."

    sc = await engine._get_session(session)
    file_payload = [str(rp) for rp in resolved_paths]
    names_str = ", ".join(f"'{rp.name}'" for rp in resolved_paths)

    display_name = "input[type=file]"
    note = ""
    if index is not None or selector is not None:
        locator, frame, display_name, note = await engine._resolve_target_locator(sc, index=index, selector=selector)
        if not locator:
            return note
        target_locator = locator
    else:
        file_input = sc.page.locator('input[type="file"]')
        if await file_input.count() > 0:
            target_locator = file_input.first
        else:
            return "Error: You must specify either index or selector for file upload (no <input type='file'> found on page)."

    direct_err = None
    try:
        await target_locator.set_input_files(file_payload, timeout=3000)
        await engine._wait_for_page_settle(sc.page)
        return await engine._format_action_result(
            f"Uploaded {names_str} to {display_name}{note}.", session, return_state=return_state
        )
    except Exception as e:
        direct_err = e
        log.debug("Direct set_input_files failed on [%s]: %s; trying expect_file_chooser", index or selector, e)

    fc_err = None
    try:
        async with sc.page.expect_file_chooser(timeout=5000) as fc_info:
            await target_locator.click(force=True, timeout=5000)
        file_chooser = await fc_info.value
        await file_chooser.set_files(file_payload)
        await engine._wait_for_page_settle(sc.page)
        return await engine._format_action_result(
            f"Uploaded {names_str} via file chooser on {display_name}{note}.", session, return_state=return_state
        )
    except Exception as e:
        fc_err = e

    try:
        hidden_input = target_locator.locator('xpath=.//input[@type="file"] | ./following::input[@type="file"][1]').first
        if await hidden_input.count() > 0:
            await hidden_input.set_input_files(file_payload)
            await engine._wait_for_page_settle(sc.page)
            return await engine._format_action_result(
                f"Uploaded {names_str} via nearby file input for {display_name}{note}.",
                session, return_state=return_state,
            )
    except Exception:
        pass

    return f"Error uploading file: direct upload failed ({direct_err}), and file chooser click failed ({fc_err})"


async def wait_stable(engine, timeout: int = 30000, session: str = "default") -> str:
    """Wait for the page to be fully loaded and network idle."""
    sc = await engine._get_session(session)
    try:
        await sc.page.wait_for_load_state("networkidle", timeout=timeout)
        return "Page is stable (network idle)."
    except Exception:
        return "Timeout waiting for page stability. The page may still be loading."


async def wait_for(
    engine, text: Optional[str] = None, selector: Optional[str] = None, expression: Optional[str] = None,
    state: str = "visible", timeout: float = 15.0, session: str = "default", return_state: bool = True
) -> str:
    """Wait for an element or JavaScript expression to satisfy a target state."""
    if not text and not selector and not expression:
        return "Error: You must specify either 'text', 'selector', or 'expression' to wait for."

    valid_states = ("visible", "attached", "detached", "hidden", "enabled", "disabled")
    state_clean = (state or "visible").lower().strip()
    if state_clean not in valid_states:
        return f"Error: Invalid state '{state}'. Valid options: {', '.join(valid_states)}."

    try:
        timeout_ms = max(100, int(float(timeout) * 1000))
    except (TypeError, ValueError):
        timeout_ms = 15000

    sc = await engine._get_session(session)

    if expression:
        try:
            await sc.page.wait_for_function(expression, timeout=timeout_ms)
            await engine._wait_for_page_settle(sc.page)
            return await engine._format_action_result(
                f"JavaScript condition '{expression}' satisfied.", session, return_state=return_state
            )
        except Exception as e:
            err_str = str(e)
            if "Timeout" in err_str or "timed out" in err_str.lower():
                return f"Timeout waiting {timeout}s for JavaScript expression '{expression}' to become truthy."
            return f"Error waiting for JavaScript expression '{expression}': {e}"

    if selector:
        target_locator = sc.page.locator(selector).first
        desc = f"selector '{selector}'"
    else:
        target_locator = sc.page.get_by_text(text, exact=False).first
        desc = f"text '{text}'"

    try:
        if state_clean in ("visible", "attached", "detached", "hidden"):
            await target_locator.wait_for(state=state_clean, timeout=timeout_ms)
        elif state_clean in ("enabled", "disabled"):
            await target_locator.wait_for(state="visible", timeout=timeout_ms)
            want_disabled = (state_clean == "disabled")
            deadline = time.monotonic() + (timeout_ms / 1000.0)
            while time.monotonic() < deadline:
                if bool(await target_locator.is_disabled()) == want_disabled:
                    break
                await asyncio.sleep(0.15)
            else:
                if bool(await target_locator.is_disabled()) != want_disabled:
                    return f"Timeout waiting {timeout}s for element matching {desc} to become {state_clean}."

        await engine._wait_for_page_settle(sc.page)
        return await engine._format_action_result(
            f"Element matching {desc} reached state '{state_clean}'.", session, return_state=return_state
        )
    except Exception as e:
        err_str = str(e)
        if "Timeout" in err_str or "timed out" in err_str.lower():
            return f"Timeout waiting {timeout}s for element matching {desc} to become {state_clean}."
        return f"Error waiting for element matching {desc}: {e}"
