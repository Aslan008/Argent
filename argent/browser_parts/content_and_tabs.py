"""Content extraction (screenshot, text, markdown, HTML, JS eval) and tab management."""

import asyncio
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from argent.browser_parts.url_and_html import html_to_markdown

_CONTAINER_XPATH = (
    "xpath=./ancestor-or-self::*[self::section or self::article or self::fieldset or self::form "
    "or @role='region' or @role='group' or contains(@class, 'card') or contains(@class, 'section')][1]"
)


async def _expand_short_text_container(locator, text: Optional[str]):
    """Expand short text-matched locators to their enclosing card/section/form container."""
    if not text:
        return locator
    try:
        cur_text = await locator.inner_text()
        if len(cur_text.strip()) < 60:
            container = locator.locator(_CONTAINER_XPATH)
            if await container.count() > 0:
                return container.first
    except Exception:
        pass
    return locator


async def switch_tab(engine, index: int, session: str = "default") -> str:
    """Switch the active tab/page of a named session by its 1-based index."""
    sc = await engine._get_session(session)
    pages = sc.context.pages
    if not pages:
        return "Error: No open tabs in browser context."
    try:
        index = int(index)
    except (TypeError, ValueError):
        return f"Error: Invalid tab index {index!r}. Must be an integer."
    if not (1 <= index <= len(pages)):
        return f"Error: Invalid tab index {index}. Available indices: 1-{len(pages)}."

    target_page = pages[index - 1]
    await target_page.bring_to_front()
    sc.page = target_page
    title = "?"
    try:
        title = await target_page.title()
    except Exception:
        pass
    return f"Switched to tab [{index}]: {target_page.url} ({title})"


async def list_tabs(engine, session: str = "default") -> str:
    """List all open tabs in the browser context."""
    sc = await engine._get_session(session)
    pages = [p for p in sc.context.pages if not p.is_closed()]
    if not pages:
        return "No open tabs in browser session."

    lines = [f"Open browser tabs ({len(pages)}):"]
    for idx, page in enumerate(pages, 1):
        is_active = " (Active)" if page == sc.page else ""
        title = "?"
        try:
            title = await page.title()
        except Exception:
            pass
        lines.append(f"[{idx}]{is_active} {page.url} (\"{title}\")")
    return "\n".join(lines)


async def close_tab(
    engine, index: Optional[int] = None, text: Optional[str] = None, session: str = "default"
) -> str:
    """Close a specific browser tab by 1-based index, URL/title match, or the active tab."""
    sc = await engine._get_session(session)
    pages = [p for p in sc.context.pages if not p.is_closed()]
    if not pages:
        return "Error: No open tabs to close."

    target_page = None
    target_desc = ""

    if index is not None:
        try:
            idx = int(index)
            if 1 <= idx <= len(pages):
                target_page = pages[idx - 1]
                target_desc = f"tab [{idx}]"
            else:
                return f"Error: Invalid tab index {idx}. Available indices: 1-{len(pages)}."
        except (TypeError, ValueError):
            return f"Error: Invalid tab index {index!r}. Must be an integer."
    elif text:
        query = text.strip().lower()
        if query.isdigit():
            try:
                idx = int(query)
                if 1 <= idx <= len(pages):
                    target_page = pages[idx - 1]
                    target_desc = f"tab [{idx}]"
            except (TypeError, ValueError):
                pass
        if not target_page:
            for idx, page in enumerate(pages, 1):
                p_title = ""
                try:
                    p_title = await page.title()
                except Exception:
                    pass
                if query in page.url.lower() or query in p_title.lower():
                    target_page = page
                    target_desc = f"tab [{idx}] matching '{text}'"
                    break
        if not target_page:
            return f"Error: No tab found matching '{text}'. Call browser_inspect(mode='tabs') to view open tabs."
    else:
        target_page = sc.page if not sc.page.is_closed() else pages[-1]
        idx = pages.index(target_page) + 1 if target_page in pages else 1
        target_desc = f"active tab [{idx}]"

    closed_url = target_page.url
    try:
        await target_page.close()
    except Exception as e:
        return f"Error closing {target_desc}: {e}"

    remaining = [p for p in sc.context.pages if not p.is_closed()]
    if remaining:
        if target_page == sc.page:
            sc.page = remaining[-1]
            try:
                await sc.page.bring_to_front()
            except Exception:
                pass
        new_title = "?"
        try:
            new_title = await sc.page.title()
        except Exception:
            pass
        return (
            f"Closed {target_desc} ({closed_url}). Active tab is now: "
            f"{sc.page.url} (\"{new_title}\"). {len(remaining)} tab(s) remaining."
        )

    sc.page = await sc.context.new_page()
    return f"Closed {target_desc} ({closed_url}). All tabs were closed; opened new blank tab."


async def screenshot(engine, path: Optional[str] = None, full_page: bool = False, session: str = "default") -> str:
    """Take a screenshot and save to disk."""
    sc = await engine._get_session(session)
    if not path:
        from argent.config import get_visuals_dir
        visuals_dir = Path(get_visuals_dir()).expanduser().resolve()
        visuals_dir.mkdir(parents=True, exist_ok=True)
        path = str(visuals_dir / f"browser_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
    else:
        path_obj = Path(path).expanduser().resolve()
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        path = str(path_obj)

    try:
        await sc.page.screenshot(path=path, full_page=full_page)
        return f"Screenshot saved to: {path}"
    except Exception as e:
        return f"Error taking screenshot: {e}"


async def get_text(
    engine, index: Optional[int] = None, selector: Optional[str] = None, text: Optional[str] = None, session: str = "default"
) -> str:
    """Get text content of an element or the full page."""
    sc = await engine._get_session(session)
    if index is not None or selector is not None or text is not None:
        try:
            locator, _frame, display_name, note = await engine._resolve_target_locator(
                sc, index=index, selector=selector, text=text
            )
            if not locator:
                return note
            locator = await _expand_short_text_container(locator, text)
            extracted = await locator.inner_text()
            if len(extracted) > 15000:
                extracted = extracted[:15000] + "\n... [Content Truncated]"
            return f"Content of {display_name}{note}:\n{extracted}"
        except Exception as e:
            target_desc = (
                f"element [{index}]" if index is not None else (f"selector '{selector}'" if selector else f"text '{text}'")
            )
            return f"Error getting text for {target_desc}: {e}"

    try:
        page_text = await sc.page.inner_text("body")
        if len(page_text) > 15000:
            page_text = page_text[:15000] + "\n... [Content Truncated]"
        return page_text
    except Exception as e:
        return f"Error getting page text: {e}"


async def get_markdown(
    engine, selector: Optional[str] = None, index: Optional[int] = None, text: Optional[str] = None, session: str = "default",
    html_to_markdown_fn=html_to_markdown,
) -> str:
    """Get page or element content converted to Markdown."""
    sc = await engine._get_session(session)
    try:
        if index is not None or selector is not None or text is not None:
            locator, _frame, _display_name, note = await engine._resolve_target_locator(
                sc, index=index, selector=selector, text=text
            )
            if not locator:
                return note
            locator = await _expand_short_text_container(locator, text)
            html = await locator.inner_html()
        else:
            html = await sc.page.content()
        md = await asyncio.to_thread(html_to_markdown_fn, html)
        if len(md) > 15000:
            md = md[:15000] + "\n... [Content Truncated]"
        return md
    except Exception as e:
        return f"Error converting page to markdown: {e}"


async def get_html(
    engine, selector: Optional[str] = None, index: Optional[int] = None, text: Optional[str] = None, session: str = "default"
) -> str:
    """Get raw HTML of the page or a specific element."""
    sc = await engine._get_session(session)
    try:
        if index is not None or selector is not None or text is not None:
            locator, _frame, _display_name, note = await engine._resolve_target_locator(
                sc, index=index, selector=selector, text=text
            )
            if not locator:
                return note
            locator = await _expand_short_text_container(locator, text)
            html = await locator.inner_html()
        else:
            html = await sc.page.content()
        if len(html) > 20000:
            html = html[:20000] + "\n... [Content Truncated]"
        return html
    except Exception as e:
        return f"Error getting page HTML: {e}"


async def eval_js(
    engine, expression: str, session: str = "default", timeout: float = 15.0, return_state: bool = False
) -> str:
    """Evaluate a JavaScript expression in the page context with safety bounds and serialization."""
    expr = (expression or "").strip()
    if not expr:
        return "Error: 'expression' cannot be empty."

    sc = await engine._get_session(session)
    eval_target = f"(async () => {{\n{expr}\n}})()" if re.search(r"\breturn\b", expr) else expr
    try:
        timeout_sec = max(0.5, float(timeout)) if timeout else 15.0
    except (TypeError, ValueError):
        timeout_sec = 15.0

    try:
        handle = await asyncio.wait_for(sc.page.evaluate_handle(eval_target), timeout=timeout_sec)
    except TimeoutError:
        return (
            f"Error evaluating JS: Execution timed out after {timeout_sec}s. "
            "Ensure your script does not contain infinite loops or unresolved Promises."
        )
    except Exception as e:
        return f"Error evaluating JS: {e}"

    try:
        element = handle.as_element()
        if element:
            info = {
                "__type": "Element",
                "tagName": await element.evaluate("el => (el.tagName || '').toLowerCase()"),
                "id": (await element.evaluate("el => el.id || ''")) or None,
                "className": (await element.evaluate("el => el.className || ''")) or None,
                "text": await element.evaluate("el => (el.textContent || '').trim().slice(0, 200)"),
                "outerHTML": await element.evaluate("el => (el.outerHTML || '').slice(0, 300)"),
            }
            serialized = {k: v for k, v in info.items() if v is not None}
        else:
            is_node_collection = False
            try:
                is_node_collection = await handle.evaluate(
                    "h => Boolean(h && (Array.isArray(h) || h instanceof NodeList || h instanceof HTMLCollection) "
                    "&& h.length > 0 && h[0] instanceof Node)"
                )
            except Exception:
                pass
            if is_node_collection:
                serialized = await handle.evaluate("""h => {
                    return Array.from(h).slice(0, 20).map(el => {
                        if (el instanceof Element) {
                            return {
                                __type: "Element",
                                tagName: (el.tagName || '').toLowerCase(),
                                id: el.id || undefined,
                                className: el.className || undefined,
                                text: (el.textContent || '').trim().slice(0, 100)
                            };
                        }
                        return String(el);
                    });
                }""")
            else:
                serialized = await handle.json_value()
    except Exception as e:
        serialized = f"[Unserializable Result: {e}]"
    finally:
        try:
            await handle.dispose()
        except Exception:
            pass

    try:
        json_str = json.dumps(serialized, ensure_ascii=False, default=str)
    except Exception:
        json_str = str(serialized)

    max_output = 15000
    if len(json_str) > max_output:
        json_str = (
            f"[Output truncated at {max_output} of {len(json_str)} chars. Narrow down your JS query or target specific properties]\n"
            f"{json_str[:max_output]}\n..."
        )

    res_msg = f"JS result: {json_str}"
    if return_state:
        return await engine._format_action_result(res_msg, session, return_state=True)
    return res_msg
