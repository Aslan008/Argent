# Argent tools

<!-- GENERATED FILE — do not edit by hand.
     Regenerate: .venv\Scripts\python.exe scripts/gen_tools_doc.py
     Source: argent/tools/schemas.py + argent/tools/TOOL_GROUPS. -->

63 tools in 11 groups. The model is given one line per tool; the long form — `ops` for rooms, the checks `wait_heartbeat` accepts, the operators `search_web` understands — lives in `skills/argent-tools-reference/SKILL.md` and is read with `read_skill`.

Total description budget: **16108 characters** (paid in every request; `tests/test_tool_contracts.py` keeps it from growing).

## files (10)

| tool | what it does | required |
|---|---|---|
| `copy_file` | Copies a file from one path to another. | `source`, `destination` |
| `create_directory` | Creates a new directory and all parent directories if needed. | `path` |
| `delete_file` | Deletes a file from the file system. | `path` |
| `get_file_outline` | Get the structural outline (classes, functions, methods, or headings/sections) of a source or config file (.py, .cs… | `path` |
| `list_directory` | Lists all files and subdirectories within a given directory. | `path` |
| `move_file` | Moves or renames a file from one path to another. | `source`, `destination` |
| `read_file` | Reads file content. | `path` |
| `replace_in_file` | Replaces a specific text block in a file with new content, or applies a batch of replacements across one or more… | `path` |
| `run_deep_linter` | Run a deep static analysis (Pylint) on a file or directory. | — |
| `write_file` | Writes content to a file. | `path`, `content` |

## search (3)

| tool | what it does | required |
|---|---|---|
| `analyze_project` | Analyze the current project structure in one call: directory tree, detected languages/frameworks, entry points… | — |
| `grep_search` | Search file contents or navigate symbols. | `pattern` |
| `search_files` | Recursively find files BY NAME or glob (e.g., '*.cs') under a directory, no confirmation needed. | — |

## processes (9)

| tool | what it does | required |
|---|---|---|
| `git_checkpoint` | Save a snapshot of the current files to return to later (git_rollback). | `message` |
| `git_rollback` | Revert all changes to an 'Argent Checkpoint'. | — |
| `list_background_commands` | List the background processes you started this session, with their PID, status (running/exited) and command. | — |
| `read_background_command` | Reads newer output (stdout/stderr) from a currently running background process by PID. | `pid` |
| `read_git_diff` | Read the current unstaged and staged Git differences in the project. | — |
| `run_command` | Runs a CLI shell command on the user's system and returns the stdout and stderr. | `command` |
| `send_background_command` | Sends input to a background process; its reply arrives in the same result, so send+read is one call. | `pid`, `input_string` |
| `start_background_command` | Starts a command in the background (e.g. | `command` |
| `stop_background_command` | Terminates a background process. | `pid` |

## agents (10)

| tool | what it does | required |
|---|---|---|
| `consult_external_agent` | Consult Claude Code, Codex, or Gemini CLI (or agent='list'). | `agent` |
| `delegate_to_leeth` | Delegates a routine subtask or chain of simple actions (reading files, directory listings, grep search, terminal… | `task` |
| `leeth_click_many` | Click the elements that the LAST leeth_scan_page returned, one after another; each is re-found by label + link before… | `indices` |
| `leeth_fill_form` | Fill the form on the CURRENT browser page from ONE instruction in a single pass with the local Leeth model: text… | `instruction` |
| `leeth_map` | Answer ONE question about MANY texts at once with the local Leeth model (milliseconds per item, 0 API tokens): filter… | `items`, `criterion` |
| `leeth_scan_page` | Read-only: classify the clickable elements (links / buttons) of the CURRENT browser page against a criterion in one… | `criterion` |
| `rooms` | Run a bounded recipe ('room': fix_bug, debug_loop, code_review, implement_feature, release_check, research… | `action` |
| `run_subagent` | Spawn an isolated sub-agent (cannot ask user, run unapproved commands, or see this chat). | `role`, `task` |
| `subagents` | Manage the sub-agents started with run_subagent: 'list' (all), 'models' (available provider:model targets and… | `action` |
| `ultracode` | Run a large multi-module job as a planned, checked workflow with isolated workers and critic review (NOT for… | `action` |

## planning (5)

| tool | what it does | required |
|---|---|---|
| `ask_user_questions` | Ask the user a series of structured questions. | `questions` |
| `create_artifact` | Create a Markdown artifact in the .argent/artifacts/ directory. | `filename`, `content` |
| `exit_plan_mode` | ONLY while plan mode is on: hand the finished plan to the user for approval. | `plan` |
| `request_user_approval` | Pause until the person answers. | `message` |
| `todo_write` | Keep a checklist and show it to the person. | — |

## memory (3)

| tool | what it does | required |
|---|---|---|
| `list_skills` | Lists all available markdown-based skills. | — |
| `memory` | Long-term memory: notes kept between sessions, for this project and for the user in general. | `action` |
| `read_skill` | Reads the full instructions of a specific skill. | `name` |

## web (3)

| tool | what it does | required |
|---|---|---|
| `read_webpage` | Reads and extracts the main text content from a specific webpage URL. | `url` |
| `run_deep_research` | Starts an autonomous Deep Research Sub-Agent that deeply researches an objective using search engines, reads top web… | `objective` |
| `search_web` | Universal search and semantic code navigation. | `query` |

## browser (4)

| tool | what it does | required |
|---|---|---|
| `browser_action` | Execute an action on the active browser page. | `action` |
| `browser_close` | Close an open browser session and release all associated processes, or close a specific tab if 'index' or 'text' is… | — |
| `browser_inspect` | Inspect the active browser page state, list open tabs, take a screenshot, check console errors, or extract content. | — |
| `browser_open` | Open a URL in the browser. | `url` |

## desktop (7)

| tool | what it does | required |
|---|---|---|
| `capture_desktop_screen` | Screenshot of the whole screen (primary or all monitors). | — |
| `capture_desktop_window` | Screenshot of ONE window by title substring or HWND. | `target` |
| `desktop_act` | Act in a desktop window (click, type, set_value, hotkey, focus, scroll, drag) using element ids from the latest… | `action`, `window` |
| `desktop_inspect` | See another program's window as text (Windows UI Automation): its buttons, fields and labels, each with an id like e3. | `action` |
| `get_clipboard_image` | Retrieve an image or screenshot currently stored in the system clipboard (e.g. | — |
| `list_desktop_windows` | List visible top-level windows (HWND, PID, title, geometry). | — |
| `view_image` | LOOK at an image file — a screenshot, a mockup, a diagram, a photo the user pointed at. | `path` |

## integrations (7)

| tool | what it does | required |
|---|---|---|
| `calculate` | Evaluates exact rational, decimal, list `[a, b]`, or symbolic math (`integrate`, `solve`, `diff`, `limit`, complex). | `expression` |
| `call_mcp_tool` | Call a tool on an external MCP server (Unity, GitHub, Slack…), listed in MCP SERVERS below. | `server_name`, `tool_name` |
| `filter_new_items` | Filter a list of items (URLs, IDs, or titles) to return only those not previously reported by this automated or… | `items` |
| `list_mcp_tools` | Look up what an MCP server can do. | — |
| `load_tools` | Load a tool group whose schemas are not in context yet (browser, desktop, web, agents, integrations, solver), then… | `group` |
| `manage_automations` | Scheduled work while the person is away: monitoring, a digest, a recurring check, a reminder. | `action` |
| `wait_heartbeat` | Wait for a local file, OS process, or subagent (NOT browser/web pages — use browser_action(action="wait_for")). | — |

## solver (2)

| tool | what it does | required |
|---|---|---|
| `solve_constraints` | CDCL/SMT solver: find models, prove invariants, optimize, enumerate, or diagnose UNSAT cores. | — |
| `solve_plan` | CDCL/SMT bounded planner & safety verifier: find shortest valid action plan or safety violation. | `state_vars`, `init`, `actions` |

---

See also: `docs/TOOLS.md` is generated; behaviour rules live in `ARGENT_BACKLOG.md`, the plan in `.argent/artifacts/tools-plan.md`.
