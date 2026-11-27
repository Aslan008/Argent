 знак @# Argent — Terminal AI Coding Agent

[![CI](https://github.com/Aslan008/Argent/actions/workflows/ci.yml/badge.svg)](https://github.com/Aslan008/Argent/actions/workflows/ci.yml) [![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml) [![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](pyproject.toml)

> [Русская версия ниже](#-argent--терминальный-ии-агент-для-разработки)

**Argent** is a terminal-first AI coding agent with a native Rust TUI (`argent-tui`), tier-adaptive prompting, safety gates, MCP support, and an optional built-in CDCL/SMT solver.

---

## 🏗 Architecture

```mermaid
flowchart TD
    User(["You — Terminal / TUI"]) -->|"prompt / slash-command"| REPL["argent/main.py"]
    REPL --> Agent["ArgentAgent (argent/agent.py)"]
    Agent --> Tier["Tier Strategy (tiny · small · medium · cloud)"]
    Tier --> Provider["Providers: Ollama · KoboldCPP · OpenRouter · Claude · Gemini · DeepSeek · Z.AI · XKiro · WormSoft · OpenAI-compat"]
    Provider -->|"tool call"| Gate["Approval & Risk Gate (argent/approval.py)"]
    Gate -->|"approved"| Tools["Lazy Tools + load_tools Gateway"]
    Tools -->|"bounded output"| Agent
```

---

## 🔌 Supported Providers

- **Local / Self-hosted:** `Ollama`, `KoboldCPP`, any `OpenAI-compatible` endpoint
- **Cloud:** `Anthropic Claude`, `Google Gemini`, `OpenRouter` (free & paid models), `DeepSeek`, `Z.AI`, `XKiro`, `WormSoft`

---

## 🚀 Quick Start

**Windows (1-click):**
```powershell
git clone https://github.com/Aslan008/Argent.git
cd Argent
.\install.bat
```

**Manual (Windows / Linux / macOS, Python 3.11–3.12):**
```bash
python3.11 -m venv .venv
.venv/bin/pip install -e . maturin
.venv/bin/python -m maturin develop --release --manifest-path crates/argent-tui/Cargo.toml
```

**Launch modes:**
- `Argent.bat` or `.venv/Scripts/argent.exe` — native Rust TUI
- `ArgentSafe.bat` or `python -m argent.main` — plain terminal REPL
- `argent --ask "..."` — one-shot non-interactive CLI mode
- `argent --mcp` — stdio JSON-RPC 2.0 MCP server (`argent_ask`, `argent_sessions`, `argent_run_room`)

---

## ✨ Core Capabilities

- **Autonomy & Planning:** `/vibe` (auto-approved edits with per-turn git checkpoints and `/trash` recovery), `/plan` (read-only planning gate), `/ultracode` (planned multi-step execution with critic review), `/tasks` (scheduled background automations), and `rooms` (structured multi-agent recipes).
- **Bidirectional Agent Integration:** run Argent as an MCP server (`argent --mcp` with `readonly` default, explicit `edit` + `allowed_paths`, and `ARGENT_CALL_DEPTH` recursion guard) or consult external CLIs (`claude`, `codex`, `gemini`) via `consult_external_agent`.
- **Optional CDCL/SMT Solver & Planner (`load_tools("solver")`):**
  - `solve_constraints` — SAT/SMT solving (`satisfy`), invariant proving with vacuous-premise guard (`prove`), binary-search optimization + weighted `soft` rules (`optimize`), enumeration (`enumerate`), `unsat_core` localization, `SMTLIB2` and `DIMACS`.
  - `solve_plan` — shortest action-plan synthesis (`reach`) and bounded safety verification (`verify_safety`).
  - Works out of the box via built-in pure-Python CDCL and accelerates automatically with native `sat_solver` / `physics_cdcl` (`ARGENT_SOLVER_PATH` or `solver_path` in config).
- **Context & Token Efficiency:**
  - `load_tools` gateway keeps heavy tool groups (`browser`, `desktop`, `web`, `agents`, `integrations`, `solver`) out of context until needed.
  - `@file` mentions inline small text files (`<= 12 KB` / `<= 250` lines, `32 KB` message cap) and attach compact metadata + head preview for large or binary files.
  - Background context compaction (including free `:free` OpenRouter models via `/aux`) and automatic secret redaction.
- **Browser, Desktop, RAG & Skills:**
  - **Browser (CDP / Playwright):** attaches to your live Chrome/Brave/Edge/Yandex session or runs headless.
  - **RAG & Docs (`/kb`):** local semantic search over codebases and documentation.
  - **Skills (`SKILL.md`):** import community skill packs directly from GitHub:
    ```text
    /skill import obra/superpowers
    /skill import https://github.com/obra/superpowers
    ```
  - **Safety & Git:** centralized risk gate (`rm`, `git reset --hard`, etc. require confirmation), `/rewind`, `/back`, and `/status`.

---

## 🛠 Key Commands

- `/model` · `/setup` — switch provider/model or configure API keys
- `/vibe` · `/plan` · `/ultracode` · `/tasks` — autonomy and workflow modes
- `/mcp` · `/hooks` · `/tools` · `/skill` — MCP servers, plugins, tool groups, and skills
- `/stats` · `/aux` · `/compact` — context budget and compaction settings
- `/rewind` · `/back` · `/sessions` · `/help` — checkpoints, session management, full command list

---

## 🧑‍💻 Development

```bash
pytest -q
ruff check argent/ src/ tests/
cargo test --lib --test test_premium_ui --manifest-path crates/argent-tui/Cargo.toml
```

---
---

# Argent — терминальный ИИ-агент для разработки

**Argent** — консольный ИИ-агент для программирования с нативным Rust TUI (`argent-tui`), адаптацией под размер модели, защитой от опасных действий, поддержкой MCP и встроенным CDCL/SMT-решателем.

---

## 🔌 Поддерживаемые провайдеры

- **Локальные / Self-hosted:** `Ollama`, `KoboldCPP`, любой `OpenAI-compatible` эндпоинт
- **Облачные:** `Anthropic Claude`, `Google Gemini`, `OpenRouter` (бесплатные и платные модели), `DeepSeek`, `Z.AI`, `XKiro`, `WormSoft`

---

## 🚀 Быстрый старт

**Windows (в 1 клик):**
```powershell
git clone https://github.com/Aslan008/Argent.git
cd Argent
.\install.bat
```

**Вручную (Windows / Linux / macOS, Python 3.11–3.12):**
```bash
python3.11 -m venv .venv
.venv/bin/pip install -e . maturin
.venv/bin/python -m maturin develop --release --manifest-path crates/argent-tui/Cargo.toml
```

**Режимы запуска:**
- `Argent.bat` или `.venv\Scripts\argent.exe` — нативный Rust TUI
- `ArgentSafe.bat` или `python -m argent.main` — обычный консольный REPL
- `argent --ask "..."` — одноразовый неинтерактивный CLI-запрос
- `argent --mcp` — stdio JSON-RPC 2.0 MCP-сервер (`argent_ask`, `argent_sessions`, `argent_run_room`)

---

## ✨ Основные возможности

- **Автономность и планирование:** `/vibe` (автоподтверждение безопасных действий с чекпоинтами на каждый ход и корзиной `/trash`), `/plan` (режим планирования без правок), `/ultracode` (многошаговое выполнение с проверками и критиком), `/tasks` (фоновые задачи по расписанию) и `rooms` (структурированные мультиагентные сценарии).
- **Двусторонняя интеграция агентов:** Argent работает и как MCP-сервер (`argent --mcp` с режимом `readonly` по умолчанию, явным `edit` + `allowed_paths` и защитой от рекурсии `ARGENT_CALL_DEPTH`), и умеет вызывать внешние CLI (`claude`, `codex`, `gemini`) через `consult_external_agent`.
- **Опциональный CDCL/SMT-решатель и планировщик (`load_tools("solver")`):**
  - `solve_constraints` — решение ограничений (`satisfy`), доказательство инвариантов (`prove` с защитой от противоречивых предпосылок), оптимизация с весовыми `soft`-правилами (`optimize`), перебор моделей (`enumerate`), локализация `unsat_core`, `SMTLIB2` и `DIMACS`.
  - `solve_plan` — синтез кратчайшего плана действий (`reach`) и поиск нарушений безопасности (`verify_safety`).
  - Работает из коробки через встроенный pure-Python CDCL и автоматически ускоряется при наличии `sat_solver` / `physics_cdcl` (`ARGENT_SOLVER_PATH` или `solver_path` в конфиге).
- **Экономия контекста и безопасность:**
  - Шлюз `load_tools` скрывает тяжёлые группы (`browser`, `desktop`, `web`, `agents`, `integrations`, `solver`) до момента, пока они не понадобятся.
  - `@file`-упоминания в чате полностью вставляют только небольшие текстовые файлы (`<= 12 KB` / `<= 250` строк, лимит `32 KB` на сообщение), а для крупных и бинарных файлов передают метаданные и превью.
  - Сжатие контекста (включая бесплатные модели `:free` на OpenRouter через `/aux`) и автоматическое скрытие секретов в выводе.
- **Браузер, RAG и навыки:**
  - **Браузер (CDP / Playwright):** подключение к вашему браузеру (Chrome, Brave, Edge, Яндекс) или headless-режим.
  - **RAG и документация (`/kb`):** локальный семантический поиск по проекту и базам знаний.
  - **Навыки (`SKILL.md`):** импорт готовых наборов навыков прямо с GitHub:
    ```text
    /skill import obra/superpowers
    /skill import https://github.com/obra/superpowers
    ```
  - **Git и откат:** централизованная проверка опасных команд, `/rewind`, `/back` и `/status`.

---

## 🛠 Основные команды

- `/model` · `/setup` — выбор провайдера, модели и настройка API-ключей
- `/vibe` · `/plan` · `/ultracode` · `/tasks` — режимы автономности и фоновые задачи
- `/mcp` · `/hooks` · `/tools` · `/skill` — MCP-серверы, плагины, инструменты и навыки
- `/stats` · `/aux` · `/compact` — статистика и сжатие контекста
- `/rewind` · `/back` · `/sessions` · `/help` — чекпоинты, сессии и полная справка
