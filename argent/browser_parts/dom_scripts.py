"""Browser-side JavaScript snippets for DOM/block extraction and marker management."""

STATE_EXTRACTION_JS = """
(args) => {
    const startIdx = args.startIdx || 1;
    const query = args.query || null;
    const MAX_ELEMENTS = 600;

    function removeMarkers(root) {
        try {
            root.querySelectorAll('[data-argent-idx]').forEach(el => {
                el.removeAttribute('data-argent-idx');
            });
            root.querySelectorAll('*').forEach(el => {
                if (el.shadowRoot) removeMarkers(el.shadowRoot);
            });
        } catch(e) {}
    }
    removeMarkers(document);

    const interactiveTags = new Set([
        'A', 'BUTTON', 'INPUT', 'TEXTAREA', 'SELECT', 'DETAILS', 'SUMMARY'
    ]);

    const interactiveRoles = new Set([
        'button', 'link', 'textbox', 'checkbox', 'radio', 'combobox',
        'listbox', 'menuitem', 'option', 'searchbox', 'switch', 'tab',
        'slider', 'spinbutton', 'menuitemcheckbox', 'menuitemradio'
    ]);

    function getParentNode(node) {
        if (node.parentNode) return node.parentNode;
        if (node.parentNode === null && node.host) return node.host;
        const root = node.getRootNode ? node.getRootNode() : null;
        if (root && root.host) return root.host;
        return null;
    }

    function isVisible(node, style) {
        if (!style) return false;
        if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
            return false;
        }
        const rect = node.getBoundingClientRect();
        if (rect.width === 0 && rect.height === 0) return false;
        return true;
    }

    function hasInteractiveParent(node, candidatesSet) {
        let parent = getParentNode(node);
        while (parent) {
            if (candidatesSet.has(parent)) {
                const tag = node.tagName;
                if (interactiveTags.has(tag) || (node.getAttribute && interactiveRoles.has(node.getAttribute('role')))) {
                    return false;
                }
                return true;
            }
            parent = getParentNode(parent);
        }
        return false;
    }

    const genericLabels = new Set([
        'слушать', 'play', 'воспроизвести', 'открыть', 'open', 'купить', 'buy',
        'подробнее', 'more', 'details', 'нажать', 'click', 'show', 'показать',
        'кнопка', 'button', 'delete', 'удалить', 'edit', 'изменить', 'запустить',
        'начать прослушивание', 'воспроизведение', 'play music', 'слушать музыку'
    ]);

    function contextualizeLabel(node, label) {
        const norm = (label || '').toLowerCase().trim();
        if (!norm || genericLabels.has(norm)) {
            let parent = getParentNode(node);
            for (let i = 0; i < 7 && parent; i++) {
                const heading = parent.querySelector('h1, h2, h3, h4, h5, h6, [class*="title" i], [class*="name" i]');
                if (heading) {
                    const headingText = (heading.innerText || heading.textContent || '').trim();
                    if (headingText && headingText.toLowerCase() !== norm) {
                        return label ? `${label} (${headingText.substring(0, 45)})` : headingText.substring(0, 45);
                    }
                }
                parent = getParentNode(parent);
            }
            parent = getParentNode(node);
            for (let i = 0; i < 4 && parent; i++) {
                const bold = parent.querySelector('strong, b');
                if (bold) {
                    const boldText = (bold.innerText || bold.textContent || '').trim();
                    if (boldText && boldText.toLowerCase() !== norm) {
                        return label ? `${label} (${boldText.substring(0, 45)})` : boldText.substring(0, 45);
                    }
                }
                const parentText = (parent.innerText || parent.textContent || '').trim();
                const lines = parentText.split('\\n').map(l => l.trim()).filter(l => l.length > 0 && l.toLowerCase() !== norm);
                if (lines.length > 0) {
                    return label ? `${label} (${lines[0].substring(0, 45)})` : lines[0].substring(0, 45);
                }
                parent = getParentNode(parent);
            }
        }
        return label;
    }

    function extractLabel(node) {
        const ariaLabelledBy = node.getAttribute && node.getAttribute('aria-labelledby');
        if (ariaLabelledBy) {
            const labelEl = document.getElementById(ariaLabelledBy.trim());
            if (labelEl) {
                const lblText = labelEl.innerText || labelEl.textContent;
                if (lblText && lblText.trim()) return lblText.trim();
            }
        }
        const ariaLabel = node.getAttribute && node.getAttribute('aria-label');
        if (ariaLabel && ariaLabel.trim()) return ariaLabel.trim();
        if (node.placeholder && node.placeholder.trim()) return node.placeholder.trim();
        if (node.title && node.title.trim()) return node.title.trim();

        if (node.id) {
            const labelFor = document.querySelector(`label[for="${node.id}"]`);
            if (labelFor) {
                const lblText = labelFor.innerText || labelFor.textContent;
                if (lblText && lblText.trim()) return lblText.trim();
            }
        }
        try {
            const wrap = node.closest ? node.closest('label') : null;
            if (wrap) {
                const wrapText = (wrap.innerText || wrap.textContent || '').trim();
                if (wrapText) return wrapText.substring(0, 80);
            }
        } catch (e) {}

        let text = (node.innerText || node.textContent || '').trim();
        if (text) return text.substring(0, 80);

        try {
            for (const img of node.querySelectorAll('img')) {
                const alt = img.getAttribute('alt');
                if (alt && alt.trim()) return alt.trim();
                const title = img.getAttribute('title');
                if (title && title.trim()) return title.trim();
            }
            for (const svg of node.querySelectorAll('svg')) {
                const svgAria = svg.getAttribute('aria-label');
                if (svgAria && svgAria.trim()) return svgAria.trim();
                const titleTag = svg.querySelector('title');
                if (titleTag && titleTag.textContent && titleTag.textContent.trim()) {
                    return titleTag.textContent.trim();
                }
            }
        } catch (e) {}

        let parent = getParentNode(node);
        for (let i = 0; i < 3 && parent; i++) {
            if (parent.getAttribute) {
                const pAria = parent.getAttribute('aria-label');
                if (pAria && pAria.trim()) return pAria.trim() + " (parent)";
                const pTitle = parent.getAttribute('title');
                if (pTitle && pTitle.trim()) return pTitle.trim() + " (parent)";
            }
            parent = getParentNode(parent);
        }

        if (node.tagName === 'A' && node.href) {
            try {
                const url = new URL(node.href);
                if (url.pathname && url.pathname !== '/') {
                    return url.pathname + (url.search ? url.search : '');
                }
            } catch(e) {}
        }
        return '';
    }

    function isInViewport(node) {
        try {
            const rect = node.getBoundingClientRect();
            const windowHeight = (window.innerHeight || document.documentElement.clientHeight);
            const windowWidth = (window.innerWidth || document.documentElement.clientWidth);
            return (
                rect.top < windowHeight &&
                rect.bottom > 0 &&
                rect.left < windowWidth &&
                rect.right > 0
            );
        } catch (e) {
            return false;
        }
    }

    const candidates = [];
    const candidatesSet = new Set();

    function processNode(node) {
        if (!node.tagName) return;
        let style = null;
        try {
            style = window.getComputedStyle(node);
        } catch (e) {
            return;
        }
        if (!isVisible(node, style)) return;

        const tag = node.tagName;
        const role = node.getAttribute && node.getAttribute('role');
        const isClickable = node.onclick != null || (node.getAttribute && node.getAttribute('onclick'));
        const tabindex = node.getAttribute && node.getAttribute('tabindex');
        const contentEditable = node.isContentEditable && node.getAttribute('contenteditable') !== 'false';
        const isPointerCursor = style && style.cursor === 'pointer';

        const isInteractive = interactiveTags.has(tag) ||
                              interactiveRoles.has(role) ||
                              isClickable ||
                              contentEditable ||
                              isPointerCursor ||
                              (tabindex !== null && tabindex !== '-1');

        if (isInteractive) {
            if (hasInteractiveParent(node, candidatesSet)) return;
            candidatesSet.add(node);

            let descriptor = tag.toLowerCase();
            const type = node.getAttribute('type');
            if (type) descriptor += `[type=${type}]`;

            let label = extractLabel(node);
            label = contextualizeLabel(node, label);

            let value = '';
            if (tag === 'INPUT' || tag === 'TEXTAREA') {
                value = (node.value || '').substring(0, 50);
            } else if (tag === 'SELECT') {
                const selected = node.options && node.options[node.selectedIndex];
                value = selected ? selected.text : '';
            }

            let checked = null;
            if (type === 'checkbox' || type === 'radio') checked = node.checked;
            let disabled = Boolean(node.disabled || (node.getAttribute && node.getAttribute('aria-disabled') === 'true'));

            candidates.push({
                node: node,
                tag: descriptor,
                label: label,
                value: value,
                checked: checked,
                disabled: disabled,
                href: tag === 'A' ? (node.href || '') : '',
                text: ((node.innerText || node.textContent || '') + '').trim().substring(0, 80),
                name: (type === 'radio' && node.getAttribute('name')) || '',
                inViewport: isInViewport(node)
            });
        }
    }

    function walkDOM(root) {
        let allElements;
        try {
            allElements = root.querySelectorAll('*');
        } catch(e) {
            return;
        }
        for (const el of allElements) {
            processNode(el);
            if (el.shadowRoot) walkDOM(el.shadowRoot);
        }
    }

    walkDOM(document);

    const inViewport = [];
    const outOfViewport = [];
    candidates.forEach(c => (c.inViewport ? inViewport : outOfViewport).push(c));

    const finalElements = inViewport.concat(outOfViewport).slice(0, MAX_ELEMENTS);
    const elementsResult = [];
    finalElements.forEach((el, index) => {
        const idxVal = startIdx + index;
        try { el.node.setAttribute('data-argent-idx', idxVal); } catch (e) {}
        elementsResult.push({
            idx: idxVal,
            tag: el.tag,
            label: el.label,
            value: el.value,
            checked: el.checked,
            disabled: el.disabled,
            href: el.href,
            text: el.text,
            name: el.name
        });
    });

    let filteredElements = elementsResult;
    let totalFiltered = 0;
    if (query) {
        const keywords = query.split(',').map(s => s.trim().toLowerCase()).filter(s => s.length > 0);
        if (keywords.length > 0) {
            filteredElements = elementsResult.filter(c => {
                const matches = keywords.some(q => (
                    (c.label || '').toLowerCase().includes(q) ||
                    c.tag.toLowerCase().includes(q) ||
                    (c.value || '').toLowerCase().includes(q) ||
                    (c.href || '').toLowerCase().includes(q)
                ));
                if (!matches) totalFiltered++;
                return matches;
            });
        }
    }

    return {
        url: window.location.href,
        title: document.title,
        elements: filteredElements,
        nextIdx: startIdx + finalElements.length,
        totalFiltered: totalFiltered
    };
}
"""

WAIT_RAF_JS = """
new Promise(resolve => {
    requestAnimationFrame(() => requestAnimationFrame(resolve));
})
"""

CLEAR_MARKERS_JS = """
() => {
    function clear(root) {
        try {
            root.querySelectorAll('[data-argent-idx]').forEach(el => {
                el.removeAttribute('data-argent-idx');
            });
            root.querySelectorAll('*').forEach(el => {
                if (el.shadowRoot) clear(el.shadowRoot);
            });
        } catch(e) {}
    }
    clear(document);
}
"""

COLLECT_IDX_JS = """
() => {
    return Array.from(document.querySelectorAll('[data-argent-idx]'))
        .map(el => parseInt(el.getAttribute('data-argent-idx'), 10))
        .filter(n => !isNaN(n));
}
"""

BLOCKS_LIB_JS = """
    const norm = s => (s || '').replace(/\\s+/g, ' ').trim();
    const visible = el => {
        const r = el.getBoundingClientRect();
        if (r.width < 2 || r.height < 2) return false;
        const st = getComputedStyle(el);
        return st.visibility !== 'hidden' && st.display !== 'none';
    };
    const chrome = el => !!el.closest('nav, footer, [role="navigation"], [role="banner"], [role="contentinfo"]');
    function argentBlocks(MIN) {
        const usable = el => visible(el) && !chrome(el) && norm(el.innerText).length >= MIN;
        const leaves = els => {
            els = els.slice(0, 2000);
            const set = new Set(els);
            return els.filter(el => {
                let inner = 0;
                for (const o of set) { if (o !== el && el.contains(o)) { inner++; if (inner >= 2) return false; } }
                return true;
            });
        };
        const bySelector = sel => leaves(Array.from(document.querySelectorAll(sel)).filter(usable));
        const runs = () => {
            const found = [];
            const parents = [];
            document.querySelectorAll('body *').forEach(el => { if (el.children.length >= 3) parents.push(el); });
            const cls = x => Array.from(x.classList).filter(n => !/\\d/.test(n));
            for (const p of parents) {
                const byTag = new Map();
                for (const c of p.children) {
                    if (!c.tagName || /^(SCRIPT|STYLE|LINK|META|BR|HR|NOSCRIPT)$/.test(c.tagName)) continue;
                    if (!byTag.has(c.tagName)) byTag.set(c.tagName, []);
                    byTag.get(c.tagName).push(c);
                }
                const groups = [];
                for (const g of byTag.values()) {
                    if (g.length < 3) continue;
                    const freq = new Map();
                    for (const c of g) for (const n of new Set(cls(c))) freq.set(n, (freq.get(n) || 0) + 1);
                    const common = new Set(Array.from(freq).filter(kv => kv[1] >= g.length * 0.6).map(kv => kv[0]));
                    groups.push(common.size ? g.filter(c => cls(c).some(n => common.has(n))) : g.filter(c => cls(c).length === 0));
                    const exact = new Map();
                    for (const c of g) {
                        const k = cls(c).sort().join('.');
                        if (!exact.has(k)) exact.set(k, []);
                        exact.get(k).push(c);
                    }
                    for (const e of exact.values()) { if (e.length >= 3) groups.push(e); }
                }
                for (const g of groups) {
                    if (g.length < 3) continue;
                    const ok = g.filter(usable);
                    if (ok.length < 3 || ok.length < g.length * 0.6) continue;
                    found.push({els: ok, score: ok.reduce((a, c) => a + Math.min(norm(c.innerText).length, 600), 0)});
                }
            }
            found.sort((a, b) => b.score - a.score);
            found.length = Math.min(found.length, 60);
            const holdsFiner = (r) => {
                const mine = new Set(r.els);
                return found.some(s => {
                    if (s === r || s.els.some(e => mine.has(e))) return false;
                    let hit = 0;
                    for (const m of r.els) { if (s.els.filter(e => m.contains(e)).length >= 2) hit++; }
                    return hit * 2 >= r.els.length;
                });
            };
            let best = [], bestScore = 0;
            for (const r of found) {
                if (holdsFiner(r)) continue;
                if (r.score > bestScore) { bestScore = r.score; best = r.els; }
            }
            return best;
        };
        const tries = [
            () => bySelector('article'),
            () => bySelector('[role="article"]'),
            runs,
            () => bySelector('li'),
            () => bySelector('tr'),
            () => bySelector('[class*="post" i], [class*="card" i], [class*="item" i], [class*="comment" i], [class*="entry" i], [class*="tweet" i], [class*="message" i]'),
            () => leaves(Array.from(document.querySelectorAll('p, blockquote')).filter(usable)),
        ];
        for (const t of tries) {
            const b = t();
            if (b.length >= 2) return b;
        }
        return [];
    }
"""

TEXT_BLOCKS_JS = """
(opts) => {
    __LIB__
    const MAXC = opts.maxChars, LIMIT = opts.limit;
    const out = [];
    for (const el of argentBlocks(opts.minChars)) {
        if (out.length >= LIMIT) break;
        const text = norm(el.innerText);
        let a = el.querySelector('h1 a[href], h2 a[href], h3 a[href], h4 a[href]');
        if (!a) {
            let bestLen = 5;
            for (const x of el.querySelectorAll('a[href]')) {
                const h = x.getAttribute('href') || '';
                if (!h || h[0] === '#' || /^javascript:/i.test(h)) continue;
                const n = norm(x.innerText).length;
                if (n > bestLen) { bestLen = n; a = x; }
            }
            if (!a) {
                a = Array.from(el.querySelectorAll('a[href]')).find(x => {
                    const h = x.getAttribute('href') || '';
                    return h && h[0] !== '#' && !/^javascript:/i.test(h);
                }) || null;
            }
        }
        const idxs = [];
        if (el.hasAttribute && el.hasAttribute('data-argent-idx')) idxs.push(parseInt(el.getAttribute('data-argent-idx'), 10));
        el.querySelectorAll('[data-argent-idx]').forEach(n => {
            if (idxs.length < 16) idxs.push(parseInt(n.getAttribute('data-argent-idx'), 10));
        });
        out.push({text: text.slice(0, MAXC), href: a ? a.href : '', idxs: idxs.filter(n => !isNaN(n)),
                  y: Math.round(el.getBoundingClientRect().top + window.scrollY)});
    }
    return out;
}
"""

BLOCK_CONTEXT_JS = """
(opts) => {
    __LIB__
    const out = {};
    for (const b of argentBlocks(opts.minChars)) {
        const key = norm(b.innerText).slice(0, 80);
        const own = (b.hasAttribute && b.hasAttribute('data-argent-idx')) ? [b] : [];
        for (const n of own.concat(Array.from(b.querySelectorAll('[data-argent-idx]')))) {
            out[n.getAttribute('data-argent-idx')] = key;
        }
    }
    return out;
}
"""
