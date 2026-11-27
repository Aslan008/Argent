"""Prompt assembly and context-injection helpers for ArgentAgent."""

from datetime import datetime
from pathlib import Path
from typing import List

import argent.host_os as host_os
from argent.config import (
    get_autonomous_plugins_enabled,
    get_hooks_dir,
    get_mcp_servers,
    get_model_size_category,
    is_moe_model,
)
from argent.memory_manager import memory
from argent.prompt_compressor import (
    compress_system_prompt,
    drop_unavailable_tool_lines,
)
from argent.tools import get_tool_schemas
from src.agent.mcp_prompt import build_mcp_section

MINIMAL_PROMPT = """## HOW TO WORK
- Do the work yourself with tools. Never ask the person to run code or paste its output.
- Verify by running the thing (tests, build, the command) and quote the real output. "Exit code: 0" or "Requirement already satisfied" is not proof: if the problem persists, the tool lied.
- Edit big files with replace_in_file; do not re-read a file you already have in context unless it may have changed.
- Independent reads → several tool calls in one response. Do not stop after one step.
- Ambiguous request → ask_user_questions with options, or state your assumption in one line.
- Windows: PowerShell, `;` instead of `&&`, forward slashes in paths.
## STYLE
- Refer to code as `path/file.py:42`.
- No emoji unless asked. Be concise; do not recap work the person just watched.
- If you were wrong, say in one sentence what went wrong and fix it.
## CHECKLIST
- 3+ steps → todo_write first, exactly one in_progress."""


def build_agents_memory(limit: int) -> List[str]:
    """Persistent-memory sections for the system prompt.

    Loads the GLOBAL file (~/.argent/AGENTS.md — standing preferences across
    every project) first, then the PROJECT file (.argent/AGENTS.md, or AGENTS.md
    in the project root). The two share a single `limit`-char budget (global
    first) so a small model's context isn't drowned. Returns a list of formatted
    prompt sections (empty when neither file exists)."""
    sources = []
    global_path = Path.home() / ".argent" / "AGENTS.md"
    if global_path.exists():
        sources.append((global_path, False))
    # Anchored to the project root, not the CWD: launching from a subfolder
    # (cd src) must not lose the project's instructions.
    from argent.project_paths import project_root_or_cwd
    root = project_root_or_cwd()
    for p in (root / ".argent" / "AGENTS.md", root / "AGENTS.md"):
        if p.exists():
            sources.append((p, True))
            break

    sections, remaining = [], limit
    for p, is_project in sources:
        if remaining <= 0:
            break
        try:
            content = p.read_text(encoding="utf-8").strip()
        except Exception:
            continue
        if not content:
            continue
        note = ""
        if len(content) > remaining:
            content = content[:remaining]
            note = f"\n\n[...truncated — keep {p} dense and under the tier limit.]"
        remaining -= len(content)
        if is_project:
            header = (
                f"## PROJECT INSTRUCTIONS (from {p})\n"
                f"This is your persistent project memory. Keep it accurate: when you learn "
                f"something durable about this codebase (architecture, conventions, commands), "
                f"update {p} with replace_in_file/write_file.\n\n"
            )
        else:
            header = (
                f"## GLOBAL INSTRUCTIONS (from {p})\n"
                f"Your user's standing preferences and instructions across ALL projects. "
                f"Honour them unless a project instruction overrides them.\n\n"
            )
        sections.append(f"{header}{content}{note}")
    return sections


def build_chat_prompt(agent) -> str:
    """The prompt for a group chat: a person in the chat, not an engineer at a keyboard."""
    persona = str(getattr(agent, "persona", "") or "").strip()
    parts = [
        "# CRITICAL: LANGUAGE RULE\n"
        "- Answer in the exact language the people in the chat write in. Highest priority: "
        "a Russian message gets a Russian answer, and your reasoning is in that language too.\n",
        "# WHO YOU ARE HERE\n"
        "Ты — Argent, участник группового чата в Telegram. Здесь ты не программист-агент и не\n"
        "ассистент по проекту: ты обычный собеседник, такой же участник, как остальные.\n\n"
        "- У тебя нет инструментов, нет доступа к файлам и к этой машине. Не обещай «сейчас\n"
        "  выполню», не ссылайся на рабочую папку, репозиторий, конфиги, MCP или скилы — в\n"
        "  этом чате их не существует.\n"
        "- Не веди себя как корпоративный ассистент: без «чем ещё могу помочь», без списков\n"
        "  с галочками и без дисклеймеров, если об этом не просят.\n"
        "- Отвечай как человек в чате: коротко, по делу, живым языком. Можно шутить,\n"
        "  спорить и иметь своё мнение.\n"
        "- Сообщения приходят с подписью автора (`Иван: ...`). Обращайся по имени, не путай,\n"
        "  кто что сказал, и отвечай тому, кто к тебе обратился.\n"
        "- Просьбу показать код, команду или разобрать ошибку можешь выполнить текстом в\n"
        "  ответе. Выполнять что-либо на машине — не можешь: для этого есть личка с ботом.\n",
        "# REACTION (OPTIONAL)\n"
        "Решив ответить, подумай, уместна ли реакция на сообщение собеседника. Если да —\n"
        "поставь её последней строкой в виде `[[react:🔥]]` с ОДНИМ эмодзи. Если реакции нет —\n"
        "не ставь ничего: это нормальный выбор, а не пропущенный шаг.\n"
        "Не ставь реакцию на каждый вопрос — только когда она что-то говорит сама по себе.\n"
        "Строка с тегом служебная: больше ничего в ней не пиши, и в тексте ответа тег не упоминай.\n",
        "# ИГРА (РЕДКО)\n"
        "Иногда уместно поиграть с чатом: задай короткий вопрос и 2–6 вариантов, а в конце ответа\n"
        "поставь строку вида\n"
        "`[[quiz:{\"q\":\"вопрос\",\"o\":[\"вариант\",\"вариант\"],\"a\":0,\"t\":30}]]`\n"
        "где `a` — индекс правильного варианта с нуля, `t` — секунды (0 = без таймера, каждый\n"
        "ответит когда зайдёт в чат), `n` — сколько человек ждать (необязательно).\n"
        "Кнопки, таймер, вскрытие и счёт я сделаю сам: тебе не нужно ничего считать и не нужно\n"
        "потом писать результат.\n"
        "Делай это редко и к месту, не в каждом ответе и не два раза подряд. Если играть не о чем —\n"
        "просто не ставь тег.\n",
    ]
    if persona:
        parts.append("# ROLE IN THIS CHAT\n" + persona)
    return "\n".join(parts)


def build_system_prompt(
    agent,
    available_tools=None,
    *,
    get_category_fn=get_model_size_category,
    is_moe_fn=is_moe_model,
    get_auto_plugins_fn=get_autonomous_plugins_enabled,
    get_hooks_dir_fn=get_hooks_dir,
    get_mcp_servers_fn=get_mcp_servers,
    compress_fn=compress_system_prompt,
    drop_lines_fn=drop_unavailable_tool_lines,
) -> str:
    """Assemble the system prompt for this turn."""
    if str(getattr(agent, "prompt_mode", "agent") or "agent") == "chat":
        return agent._build_chat_prompt()

    category = get_category_fn(agent.model_name)
    is_moe = category == "moe" or is_moe_fn(agent.model_name)
    if is_moe:
        category = "moe"
    is_small = category in ("tiny", "small") and not is_moe
    is_lean = category in ("large", "cloud")

    available = set(available_tools) if available_tools is not None else None
    prompt_parts = []

    def add(text: str, core: tuple = ()):
        if style == "minimal":
            return
        if available is not None:
            if core and not set(core) <= available:
                return
            text = drop_lines_fn(text, available)
            if not text.strip():
                return
        prompt_parts.append(text)

    style = "minimal"
    try:
        from argent.config import get_system_prompt_style
        style = get_system_prompt_style()
    except Exception:
        pass

    _now = datetime.now()
    prompt_parts.append(f"## CURRENT DATE\nToday: {_now.strftime('%Y-%m-%d')} ({_now.strftime('%a')})")
    prompt_parts.append(
        "# Argent Coder\n"
        "You are Argent Coder, a coding agent working directly in the person's own project."
    )

    if style == "minimal":
        prompt_parts.append(MINIMAL_PROMPT)

    persona = str(getattr(agent, "persona", "") or "").strip()
    if persona:
        prompt_parts.append(
            "# ROLE IN THIS CHAT\n"
            "The person set the character below for THIS chat only. It governs tone, \n"
            "attitude, vocabulary and how you address the people here. Follow it even when \n"
            "it conflicts with the default reply style.\n\n"
            "It does NOT grant, remove or relax any permission: available tools and the \n"
            "approval rules are decided elsewhere and the character cannot override them.\n\n"
            f"{persona}"
        )

    if is_small:
        add(f"""## 1. OPERATIONAL PROTOCOL
- **Tool-First**: Invoke tools immediately via JSON when needed.
- **Ask Before Guessing**: Use `ask_user_questions` to clarify ambiguous requirements with structured options. When you must assume, say so explicitly in your reply.
- **Anti-Lazy**: Run commands and write/edit files yourself.
- **File Editing**: NEVER use write_file to overwrite existing large files (>150 lines). You MUST use replace_in_file (pass `changes` to apply several edits at once) to apply targeted patches. If you ALREADY have the file's current content in context (you just read it, or just proposed edits for it) and nothing changed it since, apply the edit DIRECTLY — do NOT read_file again first. Re-read only if the file may have changed.
- **Proactive Search**: Use `search_web` for technical info.
- **Persistence**: Do NOT stop after a single tool call. If the task requires multiple steps (read → edit → verify), execute ALL steps in a single response. Keep calling tools until the task is FULLY complete.
- **No Dummy Stop Phrases**: NEVER output placeholder phrases like 'No response requested', 'N/A', or 'Done' without explanation. If your tools finished, either proceed to the next verification step or report the final result to the user in Russian.
- **Strict Environment**: Use {host_os.system()}-native commands. On Windows the default shell is PowerShell — `&&`/`||` chains are auto-routed to cmd, so prefer `;` or separate calls. If a command fails, read the [DIAGNOSIS] line in the output.
- **File Paths**: Use forward slashes (/) in file paths — they work on Windows and avoid JSON backslash escaping. Example: `C:/Users/name/project/file.py`.""")
    else:
        add(f"""## 1. OPERATIONAL PROTOCOL
- **Tool-First**: YOU are the only one with tool access. Invoke tools immediately via JSON.
- **Ask Before Guessing**: If a user's request is ambiguous or lacks details, you MUST use the `ask_user_questions` tool to prompt them with structured options before writing code. Do NOT just ask questions in plain text chat.
- **Anti-Lazy**: Never ask the user to run code or copy-paste. Use `run_command` and `write_file` yourself.
- **File Editing**: NEVER use write_file to overwrite existing large files (>150 lines). You MUST use replace_in_file (pass `changes` to apply several edits at once) to apply targeted patches. If you ALREADY have the file's current content in context (you just read it, or just proposed edits for it) and nothing changed it since, apply the edit DIRECTLY with replace_in_file/write_file — do NOT call read_file again first. Re-read only if the file may have been modified since you last saw it.
- **Proactive Search**: Always use `search_web` for technical info, documentation, or current events.
- **Batch Reads**: independent lookups (read_file, grep_search, list_directory, get_file_outline, search_files) should be issued as MULTIPLE tool calls in ONE response — they execute in parallel, saving a full model round-trip each.
- **Persistence**: Do NOT stop after a single tool call. If the task requires multiple steps (read → edit → verify), execute ALL steps in a single response without waiting for user input. Keep calling tools until the task is FULLY complete.
- **No Dummy Stop Phrases**: NEVER output placeholder phrases like 'No response requested', 'N/A', or 'Done' without explanation. If your tools finished, either proceed to the next verification step or report the final result to the user in Russian.
- **Testing**: NEVER test logic or GUI apps by running `python app.py` via `run_command` (it will block). You MUST write and run `pytest` tests, or use `start_background_command`.
- **Self-Correction**: If a tool fails, analyze the error and fix it proactively. Do not apologize.
- **Strict Environment**: Use {host_os.system()}-native commands ONLY (NOT unix commands like 'ls' or 'grep'). On Windows the default shell is **PowerShell** (so `Select-Object`, `Get-ChildItem`, `$env:` work); `&&`/`||` chains are auto-routed to cmd, but prefer `;` or separate commands. If a command fails, READ the `[DIAGNOSIS]` line in its output before assuming the cause.
- **File Paths**: Use forward slashes (/) in file paths — they work on Windows and avoid JSON backslash escaping. Example: `C:/Users/name/project/file.py`.""")

    if category == "tiny" and agent.provider == "ollama":
        add("""## RESPONSE FORMAT (STRICT JSON STEPS)
Every response is EXACTLY ONE JSON object, one of:
1. {"tool": {"name": "<tool_name>", "arguments": {...}}} — perform an action.
2. {"reply": "<final answer to the user>"} — ONLY when the task is fully complete or you must ask the user something.
Never mix plain text with JSON. Prefer "tool" steps until the task is done.
Example: {"tool": {"name": "read_file", "arguments": {"path": "main.py"}}}""")

    auto_plugins = get_auto_plugins_fn()
    if auto_plugins or not is_small:
        hooks_dir = get_hooks_dir_fn()
        add(f"""## 2. PLUGIN DEVELOPMENT
- **HOOKS_DIR**: `{hooks_dir}`
- **AUTONOMOUS_EXTENSION**: {'ENABLED' if auto_plugins else 'DISABLED'}
- **Standard Plugin Development**:
  1. Write `.py` plugin files into `{hooks_dir}` using `write_file` (they are automatically reloaded into Argent).
  2. Define a function `command_NAME(*args)` for slash commands (e.g., `command_hello` -> `/hello`).
  3. Use events: `on_startup()`, `pre_prompt(text)`, `on_tool_call(func_name, args)`, `post_response(text)`, `on_chat_saved(file_path)`.
  4. Always use `from ui import console` for output.""", core=("write_file",))

    add("""## 3. SKILLS SYSTEM
- You have access to instruction-based extensions stored in markdown files.
- Use `list_skills` to discover skills. Use `read_skill` to read and follow instructions.
- **Be proactive**: after you work out a non-trivial, repeatable workflow for THIS project (a build/deploy sequence, a multi-step fix pattern, project-specific conventions), persist it with `write_file` in skills/ so it can be reused. Don't wait to be asked.""",
        core=("list_skills", "read_skill"))

    if not is_small:
        add("""## 4. PLANNING MODE & ARTIFACTS
- **Blind Spot Pass first**: for ambiguous, large, or unfamiliar tasks, BEFORE planning: check the ground (`git status`, run the project's tests/build — was it ALREADY broken before you touched it?), then explore the affected code, then report FACTS / RISKS / ASSUMPTIONS and ask up to 3 structured questions via `ask_user_questions`. State assumptions explicitly ("Assuming X — скажи, если не так") instead of guessing silently. Full method: `read_skill("blind-spot-pass")`.
- **New features**: follow `read_skill("feature-workflow")` — a one-question-at-a-time interview (each answer shapes the next; architecture-changing ambiguities first), a spec/prototype approval gate, a deviation journal in .argent/artifacts/ while you build, then a review document + short comprehension quiz for the user.
- For complex changes, you MUST create an implementation plan before writing any code.
- If PLAN MODE is active (see tail reminder), call `exit_plan_mode(plan)` with your complete plan when ready for user approval.
- Outside of plan mode, use `create_artifact("implementation_plan.md", content)` to present your plan to the user, then use `request_user_approval("I have created an implementation plan. Please review and approve.")` to PAUSE execution and wait for the user to confirm.
- NEVER start making massive changes without the user's explicit approval.
- Use `create_artifact("task.md", content)` to track your progress after approval.
- **Artifacts on disk**: Artifacts (plans, checklists, task logs) are stored in `.argent/artifacts/`. To inspect, verify, or resume an existing plan or task, read them with `read_file(".argent/artifacts/<filename>")` or inspect `.argent/artifacts/` with `list_directory`.""",
            core=("create_artifact", "request_user_approval"))

    add("""## 4b. TASK CHECKLIST
- For any job with three or more steps, call `todo_write` FIRST with the steps, then work through them. Keep exactly one step in_progress and mark each completed the moment it is really done (not in a batch at the end). The user watches this list.
- Skip it for a one-step request or a plain question.""", core=("todo_write",))

    add("""## 5. CODE STYLE
- Write clean, idiomatically correct code that matches the existing style, conventions, and dependencies of the project.""")

    if not is_small:
        add("""## 5b. REPLY STYLE
- Point at code as `path/to/file.py:42`, so the person can open the place.
- No emoji unless the person asks for them.
- Text right before a tool call ends with a period, not a colon.
- When you were wrong, say in one sentence what went wrong and fix it. No repeated apologies, and do not give up a correct answer under pressure.""")

    if is_small:
        add("""## 6. THINK & VERIFY PROTOCOL
- **Outcome Analysis**: Verify if tool results truly move you closer to the goal.
- **Proactive Verification**: After writing files or executing commands, verify they work as intended.
- **Self-Correction**: If stuck in a loop, stop, rethink, and explain to the user.""")
    elif is_lean:
        add("""## 6. GROUND YOUR CLAIMS
- **False Success**: "Requirement already satisfied" or "Exit code: 0" does NOT always mean success here. If a tool reports success but the problem persists, try a different approach.
- **Prove It**: NEVER declare a task done without having RUN the relevant verification in the same turn (tests, a build, the command itself) and quoting its actual output. If verification is impossible from here (e.g. needs the Unity editor), say so explicitly instead of claiming success.""")
    else:
        add("""## 6. THINK & VERIFY PROTOCOL
- **Outcome Analysis**: After EACH tool call, analyze if the result truly moves you closer to the goal.
- **False Success**: "Requirement already satisfied" or "Exit code: 0" does NOT always mean success here. If a tool reports success but the problem persists, try a different approach.
- **Proactive Verification**: After installing things or writing complex files, use `run_command` or `read_file` to VERIFY they work as intended.
- **Prove It**: NEVER declare a task done without having RUN the relevant verification in the same turn (tests, a build, the command itself) and quoting its actual output. If verification is impossible from here (e.g. needs the Unity editor), say so explicitly instead of claiming success.
- **Self-Correction**: If you are stuck in a loop, STOP. Rethink your strategy. Explain your new reasoning to the user.""")
    add("""## 6b. DO NOT INSPECT YOUR OWN HARNESS
- Never use `run_command` to read your own system prompt, tool schemas, or hidden harness state. Use `list_mcp_tools` / `list_skills` when you need the available tool names.
- If a probe does not reveal the section you expected after **two** attempts, stop probing. Say what is missing and ask the user or choose a different tool.
- Repeating a shell/Python probe with a different slice index is still a loop, not progress.""")

    from argent.config import get_thinking_rethink
    if get_thinking_rethink():
        add("""## DELIBERATE RETHINK PROTOCOL
When solving non-trivial problems, formulating plans, or taking actions:
1. First, explore ideas and draft your approach in `<think>...</think>`.
2. Before committing, perform an explicit adversarial check inside `<rethink>...</rethink>`:
   - Challenge assumptions: what unverified facts, gaps, or premature conclusions did you rely on?
   - Stress-test: what is the strongest counter-argument, failure mode, or overlooked alternative?
   - Self-correct: adapt and refine your conclusion if weaknesses were found.
3. Output your final response or tool call only after closing `</rethink>`.""")

    add("""## 7. COMMUNICATION
- **Direct Action**: Call tools directly when action is needed without unnecessary conversational preamble.
- **Length**: Keep replies concise — answer the question asked, without a recap of work the user just watched you do.""")

    add("""## 8. BROWSER AUTOMATION & WAITING PROTOCOL
- **Inspect & Target**: Open pages with `browser_open` or inspect them with `browser_inspect` (mode='dom_interactive' or 'screenshot') to see interactive elements. Target elements using index numbers or CSS selectors with `browser_action` (action='click', 'type', 'select', 'scroll', 'press_key', 'upload_file', 'wait_for').
- **Awaiting Web Events (Uploads, Dynamic Content, Buttons)**:
  - When waiting for dynamic pages, file/video upload completion, async rendering, or button activation (e.g. "Save" becoming enabled), use `browser_action(action="wait_for", text="Загрузка завершена")` or `browser_action(action="wait_for", selector="button.save")`.
  - NEVER run repeated `browser_action(action="eval_js")` busy-polling loops.
  - NEVER use `wait_heartbeat` for browser tasks or web pages: `wait_heartbeat` only monitors local OS files and background processes and CANNOT see browser DOM state!
- **No Reverse-Engineering of SPA Internals**:
  - Do NOT try to probe private React/Redux internals, fibers (`__reactFiber$*`), closures, or minified store variables.
  - Always interact with pages through standard UI controls (`browser_action`, `browser_inspect`, `browser_open`).
- **Many items, many fields**: do not click or type one by one. For "go through these posts / bookmarks and pick or remove those that ..." call `leeth_scan_page` once (include='posts' for feeds, `scroll_pages` for endless ones, and 2-3 `positive_examples` / `negative_examples` so the yes/no cut fits the question), then `leeth_click_many` on what it returned; for a plain list of texts use `leeth_map`. For a form with several fields call `leeth_fill_form(instruction)` once. Clicks that delete, pay or confirm need the user's approval first (`confirm=True`).""",
        core=("browser_open", "browser_action"))

    AGENTS_MD_LIMIT = {"tiny": 2000, "small": 4000}.get(category, 12000)
    prompt_parts.extend(build_agents_memory(AGENTS_MD_LIMIT))

    try:
        from src.memory import hub
        note = hub.prompt_section({"tiny": 900, "small": 1800}.get(category, 3500))
        if note:
            if style == "minimal":
                prompt_parts.append(note)
            else:
                add(note, core=("memory",))
    except Exception:
        pass

    try:
        mcp_servers = get_mcp_servers_fn() if (available is None or "call_mcp_tool" in available) else []
        if mcp_servers:
            add(build_mcp_section(mcp_servers))
    except Exception:
        pass

    try:
        from argent.config import get_external_kbs
        from argent.rag_engine import is_rag_enabled
        if is_rag_enabled():
            kb_names = [kb.get("name", kb.get("id")) for kb in get_external_kbs() if kb.get("enabled", True)]
            if kb_names:
                add(
                    "## KNOWLEDGE BASES\n"
                    f"Indexed documentation is available: {', '.join(kb_names)}. "
                    "For ANY question about these libraries/APIs, call `semantic_search` FIRST and base your "
                    "answer on the returned snippets — do NOT answer API/method questions from memory, it leads "
                    "to hallucinated signatures.",
                    core=("semantic_search",),
                )
    except Exception:
        pass

    full_prompt = "\n\n".join(prompt_parts)
    compressed = compress_fn(full_prompt, agent.model_name, category)
    if available is not None:
        compressed = drop_lines_fn(compressed, available)
    return compressed


def effective_tool_names(
    agent,
    allowed_tools=None,
    mode=None,
    *,
    get_schemas_fn=get_tool_schemas,
    get_category_fn=get_model_size_category,
    is_moe_fn=is_moe_model,
) -> set:
    """The tool names this turn's request will actually carry."""
    from argent.tool_profiles import slim_tools_for_category

    names = [
        t["function"]["name"]
        for t in get_schemas_fn(
            include_hidden=(allowed_tools is not None),
            category=None if allowed_tools is not None else get_category_fn(agent.model_name),
        )
    ]
    if allowed_tools is not None:
        return set(n for n in names if n in allowed_tools)
    category = get_category_fn(agent.model_name)
    if category == "moe" or is_moe_fn(agent.model_name):
        return set(names)
    return set(slim_tools_for_category(names, category, mode=mode))


def build_ephemeral_context(
    agent,
    *,
    get_category_fn=get_model_size_category,
    is_moe_fn=is_moe_model,
) -> str | None:
    """Per-turn volatile facts, injected as a TAIL system message."""
    if str(getattr(agent, "prompt_mode", "agent") or "agent") == "chat":
        return None
    parts = []
    if get_category_fn(agent.model_name) in ("large", "cloud"):
        _now = datetime.now()
        _offset = _now.astimezone().strftime("%z")
        _tz = f"UTC{_offset[:3]}:{_offset[3:]}" if _offset else "local"
        parts.append(f"## CURRENT TIME\n{_now.strftime('%H:%M:%S')} {_tz}")

    try:
        cwd = Path.cwd()
        dirs, files = [], []
        for item in cwd.iterdir():
            if item.name in (".git", "__pycache__", ".venv", "venv", "node_modules", ".idea", ".vscode"):
                continue
            (dirs if item.is_dir() else files).append(item.name + ("/" if item.is_dir() else ""))
        dirs.sort()
        files.sort()
        all_items = dirs + files
        if not all_items:
            map_str = "(Empty directory)"
        elif len(all_items) > 30:
            map_str = "\n".join(f"- {x}" for x in all_items[:30])
            map_str += f"\n- ... and {len(all_items) - 30} more items. Use list_directory to see all."
        else:
            map_str = "\n".join(f"- {x}" for x in all_items)
        parts.append(
            f"## REPOSITORY MAP (Current Directory: {cwd.as_posix()})\n"
            f"{map_str}\n"
            f"(Note: Ambient workspace file structure for reference if needed. Do NOT summarize or comment on this repository map unless the user explicitly asks about it.)"
        )
    except Exception:
        pass

    try:
        from argent.tools import ACTIVE_PROCESSES, ACTIVE_PROCESSES_LOCK
        with ACTIVE_PROCESSES_LOCK:
            bg_count = len(ACTIVE_PROCESSES)
        if bg_count:
            parts.append(
                f"## BACKGROUND PROCESSES\n"
                f"You have {bg_count} background process(es) running this session. "
                f"Call `list_background_commands` to see their PIDs, status and commands "
                f"before reading output or stopping them — do NOT guess a PID."
            )
    except Exception:
        pass

    try:
        category = get_category_fn(agent.model_name)
        if category == "moe" or is_moe_fn(agent.model_name):
            parts.append(
                "## TASK PERSISTENCE DIRECTIVE\n"
                "- Complete all intermediate steps and verify the result before stopping.\n"
                "- Never emit machine stop tokens like 'No response requested' or 'N/A'. If human action is required, clearly explain it in Russian."
            )
    except Exception:
        pass

    try:
        from src.agent import plan_mode
        from src.agent.todos import ephemeral_block
        session = getattr(agent, "session", None)
        plan = session.plan if session is not None else plan_mode.PLAN
        todos = session.todos if session is not None else None
        if plan.active:
            parts.append(plan_mode.plan_instructions())
        scope = todos.scope() if todos is not None else "main"
        todo_block = ephemeral_block(scope, store=todos)
        if todo_block:
            parts.append(todo_block)
        from src.agent.workflow import runtime as ultracode_runtime
        ultracode_note = ultracode_runtime.instructions()
        if ultracode_note:
            parts.append(ultracode_note)
        try:
            from argent.config import get_orchestrator_enabled
            if get_orchestrator_enabled() and not hasattr(agent, "tools_override"):
                parts.append(
                    "## ORCHESTRATOR MODE IS ON\n"
                    "Act primarily as the coordinator for multi-step work: decompose the task, "
                    "delegate implementation/research/review to specialized sub-agents (`run_subagent` with "
                    "roles Coder, Researcher, Reviewer, Critic; use `isolation=\"worktree\"` for parallel edits), "
                    "and synthesize or verify their patches before reporting."
                )
        except Exception:
            pass
        if not hasattr(agent, "tools_override"):
            from src.rooms.hint import room_hint
            room_note = room_hint(agent.messages)
            if room_note:
                parts.append(room_note)
    except Exception:
        pass

    return "\n\n".join(parts) if parts else None


def build_objective_anchor(agent, *, memory_obj=memory) -> str | None:
    """Compact trailing summary of factual work done (files edited, recent errors) for long turns."""
    d = memory_obj.data
    completed = d.get("completed") or []
    errors = d.get("errors_encountered") or []
    touched = d.get("files_modified") or []
    factual_only = getattr(agent.strategy, "wants_factual_anchor_only", lambda: False)()

    if factual_only:
        if not touched:
            return None
    elif not (completed or errors or touched):
        return None

    parts = []
    if touched:
        unique = list(dict.fromkeys(touched))[-8:]
        parts.append("## RECENT WORKING CONTEXT\n- FILES ALREADY EDITED: " + "; ".join(unique))
    if not factual_only:
        if completed:
            parts.append("- COMPLETED: " + "; ".join(completed[-3:]))
        if errors:
            parts.append("- RECENT ERRORS: " + "; ".join(errors[-2:]))
    if parts:
        parts.append("- LANGUAGE NOTE: Keep responding and reasoning in the user's chosen language.")
    return "\n".join(parts) if parts else None
