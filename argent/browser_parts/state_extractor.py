"""DOM interactive element extraction, CDP Accessibility Tree snapshot, and text block analysis."""

import asyncio
from typing import Dict, List, Optional

from argent.browser_parts.dom_scripts import (
    BLOCK_CONTEXT_JS,
    BLOCKS_LIB_JS,
    CLEAR_MARKERS_JS,
    COLLECT_IDX_JS,
    STATE_EXTRACTION_JS,
    TEXT_BLOCKS_JS,
    WAIT_RAF_JS,
)
from argent.logger import get_logger

log = get_logger("browser")

NOISE_A11Y_ROLES = frozenset({
    "generic", "InlineTextBox", "line break", "none", "LineBreak",
})

NOISE_IF_UNNAMED_A11Y_ROLES = frozenset({
    "list", "listitem", "paragraph", "strong", "LabelText", "Legend",
    "div", "span", "group",
})

INTERACTIVE_A11Y_ROLES = frozenset({
    "link", "button", "textbox", "checkbox", "radio", "combobox",
    "listbox", "menuitem", "menuitemcheckbox", "menuitemradio",
    "option", "switch", "tab", "slider", "spinbutton", "searchbox",
    "menu", "menubar", "treeitem", "tree", "treegrid",
})

INTERESTING_A11Y_PROPS = frozenset({
    "checked", "selected", "expanded", "level", "disabled", "pressed",
    "readonly", "required", "invalid",
})


def a11y_node_name(node: dict) -> str:
    """Extract the accessible name from an AX node."""
    name = node.get("name")
    if name and isinstance(name, dict):
        return name.get("value", "")
    return ""


def a11y_node_role(node: dict) -> str:
    """Extract the role from an AX node."""
    role = node.get("role")
    if role and isinstance(role, dict):
        return role.get("value", "")
    return ""


def a11y_node_value(node: dict) -> str:
    """Extract the value from an AX node."""
    val = node.get("value")
    if val and isinstance(val, dict):
        v = val.get("value")
        return "" if v is None else str(v)
    return ""


def a11y_interesting_props(node: dict) -> list:
    """Extract interesting properties (checked, level, etc.) from an AX node."""
    props = []
    for prop in node.get("properties", []):
        pname = prop.get("name", "")
        if pname in INTERESTING_A11Y_PROPS:
            pval = prop.get("value", {})
            pval_v = pval.get("value", "") if isinstance(pval, dict) else ""
            props.append((pname, pval_v))
    return props


def a11y_is_interesting(role: str, name: str, props: list) -> bool:
    """Determine whether an AX node should appear in the output tree."""
    if role in NOISE_A11Y_ROLES:
        return False
    if role in INTERACTIVE_A11Y_ROLES:
        return True
    if role in ("heading", "img", "image"):
        return True
    if role in NOISE_IF_UNNAMED_A11Y_ROLES:
        return bool(name) or bool(props)
    return bool(name) or bool(props)


async def _format_open_tabs(sc) -> list[str]:
    """Build compact summary entries for open tabs in a session context."""
    tabs_list: list[str] = []
    try:
        pages = sc.context.pages
        for i, p in enumerate(pages):
            active_mark = " (active)" if p == sc.page else ""
            try:
                t_title = await p.title()
            except Exception:
                t_title = "Untitled"
            tabs_list.append(f"[{i+1}] {p.url} ({t_title}){active_mark}")
    except Exception:
        pass
    return tabs_list


async def _collect_elements_across_frames(
    engine, sc, query: Optional[str] = None
) -> tuple[list[dict], str, str, int]:
    """Run DOM extraction across all frames and populate engine element caches."""
    engine._element_frames.clear()
    engine._element_metadata.clear()
    combined_elements: list[dict] = []
    page_url = "?"
    page_title = "?"
    idx = 1
    total_filtered = 0

    for frame in sc.page.frames:
        try:
            result = await frame.evaluate(STATE_EXTRACTION_JS, {"startIdx": idx, "query": query})
            if result:
                frame_elements = result.get("elements", [])
                for el in frame_elements:
                    engine._element_frames[el["idx"]] = frame
                    engine._element_metadata[el["idx"]] = {
                        "tag": el.get("tag", ""),
                        "role": el.get("tag", ""),
                        "name": el.get("label", ""),
                        "value": el.get("value", ""),
                        "disabled": el.get("disabled", False),
                        "frame": frame,
                    }
                    combined_elements.append(el)
                idx = result.get("nextIdx", idx)
                total_filtered += result.get("totalFiltered", 0)
                if frame == sc.page.main_frame:
                    page_url = result.get("url", "?")
                    page_title = result.get("title", "?")
        except Exception as e:
            log.debug("Frame evaluation skipped for frame: %s", e)

    return combined_elements, page_url, page_title, total_filtered


async def get_state(
    engine, session: str = "default", query: Optional[str] = None,
    scroll_depth: int = 0, mode: Optional[str] = None,
) -> str:
    """Extract page state as numbered interactive elements ('a11y' or 'dom')."""
    if mode is None:
        from argent.config import get_effective_browser_state_mode
        mode = get_effective_browser_state_mode()
    if mode == "a11y":
        return await engine.get_accessibility_tree(session, query, scroll_depth)
    return await engine._get_dom_state(session, query, scroll_depth)


async def get_dom_state(
    engine, session: str = "default", query: Optional[str] = None, scroll_depth: int = 0
) -> str:
    """Extract interactive elements from the DOM via JS injection."""
    sc = await engine._get_session(session)

    try:
        scroll_depth = int(scroll_depth or 0)
    except (TypeError, ValueError):
        scroll_depth = 0

    if scroll_depth > 0:
        log.info("Pre-scrolling page for session %s with depth %d", session, scroll_depth)
        for _ in range(scroll_depth):
            try:
                await sc.page.evaluate("window.scrollBy(0, window.innerHeight);")
                await sc.page.wait_for_timeout(600)
            except Exception:
                break

    try:
        combined_elements, page_url, page_title, total_filtered = await _collect_elements_across_frames(
            engine, sc, query=query
        )
    except Exception as e:
        return f"Error extracting state: {e}"

    tabs_list = await _format_open_tabs(sc)
    lines = [f"Page: {page_url} | Title: {page_title}"]
    if tabs_list:
        lines.append("Open Tabs: " + ", ".join(tabs_list))
    lines.append("---")

    if not combined_elements:
        lines.append("(No interactive elements found on this page)")
    else:
        for el in combined_elements:
            parts = [f"[{el['idx']}]", el["tag"]]
            if el.get("label"):
                parts.append(f'"{el["label"][:60]}"')
            if el.get("value"):
                parts.append(f'value="{el["value"]}"')
            if el.get("checked") is not None:
                parts.append(f'checked={el["checked"]}')
            if el.get("disabled"):
                parts.append("[disabled]")
            if el.get("href"):
                href = el["href"]
                if len(href) > 60:
                    href = href[:57] + "..."
                parts.append(f"-> {href}")
            lines.append(" ".join(parts))

    if query and total_filtered > 0:
        lines.append(
            f"\n(Note: {total_filtered} interactive elements were filtered out by query '{query}'. "
            "If you cannot find the element you need, call browser_inspect(mode='dom_interactive') "
            "without a query or with a different keyword.)"
        )

    return "\n".join(lines)


async def get_interactive_elements_raw(engine, session: str = "default") -> List[Dict]:
    """Return raw interactive elements for fast programmatic ranking and routing."""
    sc = await engine._get_session(session)
    try:
        combined_elements, _, _, _ = await _collect_elements_across_frames(engine, sc, query=None)
        return combined_elements
    except Exception as e:
        log.warning("get_interactive_elements_raw error: %s", e)
        return []


async def get_accessibility_tree(
    engine, session: str = "default", query: Optional[str] = None, scroll_depth: int = 0
) -> str:
    """Extract the browser's accessibility tree via CDP with numbered clickable indices."""
    sc = await engine._get_session(session)

    try:
        scroll_depth = int(scroll_depth or 0)
    except (TypeError, ValueError):
        scroll_depth = 0

    if scroll_depth > 0:
        log.info("Pre-scrolling page for a11y tree, depth %d", scroll_depth)
        for _ in range(scroll_depth):
            try:
                await sc.page.evaluate("window.scrollBy(0, window.innerHeight);")
                await sc.page.wait_for_timeout(400)
            except Exception:
                break
        try:
            await sc.page.evaluate(WAIT_RAF_JS)
        except Exception:
            pass

    try:
        await sc.page.evaluate(CLEAR_MARKERS_JS)
    except Exception:
        pass
    engine._element_frames.clear()
    engine._element_metadata.clear()

    client = None
    try:
        client = await sc.context.new_cdp_session(sc.page)
        ax_result = await client.send("Accessibility.getFullAXTree")
    except Exception as e:
        log.warning("CDP Accessibility.getFullAXTree failed: %s — falling back to DOM extraction", e)
        if client:
            try:
                await client.detach()
            except Exception:
                pass
        return await engine._get_dom_state(session, query, scroll_depth)

    nodes = ax_result.get("nodes", [])
    if not nodes:
        if client:
            try:
                await client.detach()
            except Exception:
                pass
        return await engine._get_dom_state(session, query, scroll_depth)

    node_map = {n["nodeId"]: n for n in nodes}
    root_id = nodes[0]["nodeId"]
    for n in nodes:
        pid = n.get("parentId")
        if pid and pid not in node_map:
            root_id = n["nodeId"]
            break

    candidates = []
    idx_counter = [1]
    MAX_NODES = 600

    def walk(node_id: str, depth: int):
        if len(candidates) >= MAX_NODES:
            return
        node = node_map.get(node_id)
        if not node:
            return

        role = a11y_node_role(node)
        name = a11y_node_name(node)
        value = a11y_node_value(node)
        props = a11y_interesting_props(node)
        backend_id = node.get("backendDOMNodeId")
        is_interesting = engine._a11y_is_interesting(role, name, props)

        if is_interesting:
            c_idx = idx_counter[0]
            candidates.append({
                "idx": c_idx,
                "role": role,
                "name": name,
                "value": value,
                "props": props,
                "depth": depth,
                "backend_dom_node_id": backend_id,
            })
            engine._element_metadata[c_idx] = {
                "role": role,
                "name": name,
                "value": value,
                "tag": "",
            }
            idx_counter[0] += 1

        for child_id in node.get("childIds", []):
            walk(child_id, depth + 1 if is_interesting else depth)

    walk(root_id, 0)

    if not candidates:
        if client:
            try:
                await client.detach()
            except Exception:
                pass
        return await engine._get_dom_state(session, query, scroll_depth)

    taggable = [c for c in candidates if c["backend_dom_node_id"]][:250]
    tagged_indices = set()

    if taggable:
        try:
            await client.send("DOM.enable")
            await client.send("Runtime.enable")
            BATCH_SIZE = 50

            async def tag_one(cand):
                try:
                    resolve_result = await asyncio.wait_for(
                        client.send("DOM.resolveNode", {"backendNodeId": cand["backend_dom_node_id"]}),
                        timeout=1.0,
                    )
                    object_id = resolve_result.get("object", {}).get("objectId")
                    if not object_id:
                        return None
                    await asyncio.wait_for(
                        client.send("Runtime.callFunctionOn", {
                            "objectId": object_id,
                            "functionDeclaration": (
                                "function(idx) { "
                                "this.setAttribute('data-argent-idx', String(idx)); "
                                "return this.getAttribute('data-argent-idx'); "
                                "}"
                            ),
                            "arguments": [{"value": cand["idx"]}],
                            "returnByValue": True,
                        }),
                        timeout=1.0,
                    )
                    return cand["idx"]
                except Exception:
                    return None

            for i in range(0, len(taggable), BATCH_SIZE):
                results = await asyncio.gather(*[tag_one(c) for c in taggable[i:i + BATCH_SIZE]])
                for r in results:
                    if r is not None:
                        tagged_indices.add(r)
        except Exception as e:
            log.warning("CDP DOM tagging failed: %s — some elements may not be clickable", e)

    try:
        for frame in sc.page.frames:
            try:
                found_indices = await frame.evaluate(COLLECT_IDX_JS)
                for fi in found_indices:
                    if fi not in engine._element_frames:
                        engine._element_frames[fi] = frame
                    if fi in engine._element_metadata:
                        engine._element_metadata[fi]["frame"] = frame
            except Exception:
                pass
    except Exception:
        pass

    query_keywords = [q.strip().lower() for q in query.split(",") if q.strip()] if query else []
    tabs_list = await _format_open_tabs(sc)
    lines = [f"Page: {sc.page.url} | Title: {await sc.page.title() if sc.page else '?'}"]
    if tabs_list:
        lines.append("Open Tabs: " + ", ".join(tabs_list))
    lines.append("---")

    total_filtered_by_query = 0
    for c in candidates:
        if query_keywords:
            haystack = " ".join([c["role"].lower(), c["name"].lower(), c["value"].lower()])
            if not any(kw in haystack for kw in query_keywords):
                total_filtered_by_query += 1
                continue

        indent = "  " * c["depth"]
        is_tagged = c["idx"] in tagged_indices or c["idx"] in engine._element_frames
        idx_prefix = f"[{c['idx']}]" if is_tagged else "   "
        parts = [f"{indent}{idx_prefix}", c["role"]]

        if c["name"]:
            parts.append(f'"{c["name"][:60]}"')
        if c["value"]:
            parts.append(f'value="{c["value"][:50]}"')
        for pname, pval in c["props"]:
            parts.append(f"{pname}={pval}")
        lines.append(" ".join(parts))

    if query and total_filtered_by_query > 0:
        lines.append(
            f"\n(Note: {total_filtered_by_query} nodes were filtered out by query '{query}'. "
            "Call without a query to see the full tree.)"
        )

    if client:
        try:
            await client.detach()
        except Exception:
            pass

    return "\n".join(lines)


async def get_select_options(engine, indices: list, session: str = "default") -> Dict[int, List[str]]:
    """Visible option texts of the <select> elements with the given state indices."""
    sc = await engine._get_session(session)
    out: Dict[int, List[str]] = {}
    for idx in indices:
        try:
            locator, _frame, _name, _note = await engine._resolve_target_locator(sc, index=idx)
            if not locator:
                continue
            opts = await locator.evaluate(
                "el => (el.tagName || '').toLowerCase() === 'select' "
                "? Array.from(el.options).slice(0, 300).map(o => (o.text || '').trim()) : null"
            )
        except Exception as e:
            log.debug("get_select_options [%s]: %s", idx, e)
            continue
        if opts:
            out[int(idx)] = [str(o) for o in opts]
    return out


async def get_text_blocks(
    engine, session: str = "default", max_blocks: int = 200, min_chars: int = 25, max_chars: int = 600
) -> List[Dict]:
    """Repeated text containers of the page (posts, cards, rows, comments)."""
    sc = await engine._get_session(session)
    js = TEXT_BLOCKS_JS.replace("__LIB__", BLOCKS_LIB_JS)
    out: List[Dict] = []
    for frame in sc.page.frames:
        try:
            rows = await frame.evaluate(
                js, {"minChars": int(min_chars), "maxChars": int(max_chars), "limit": int(max_blocks)}
            )
        except Exception as e:
            log.debug("get_text_blocks frame: %s", e)
            continue
        out.extend(rows or [])
        if len(out) >= max_blocks:
            break
    return out[: int(max_blocks)]


async def get_block_contexts(engine, session: str = "default", min_chars: int = 25) -> Dict[int, str]:
    """{state index: first 80 characters of the post/row that contains the element}."""
    sc = await engine._get_session(session)
    js = BLOCK_CONTEXT_JS.replace("__LIB__", BLOCKS_LIB_JS)
    out: Dict[int, str] = {}
    for frame in sc.page.frames:
        try:
            rows = await frame.evaluate(js, {"minChars": int(min_chars)})
        except Exception as e:
            log.debug("get_block_contexts frame: %s", e)
            continue
        for k, v in (rows or {}).items():
            try:
                out[int(k)] = str(v)
            except (TypeError, ValueError):
                continue
    return out
