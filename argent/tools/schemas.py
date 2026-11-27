from argent.tools.lazy_registry import LazyToolRegistry, DEFAULT_TOOL_LOADERS

AVAILABLE_TOOLS = LazyToolRegistry(DEFAULT_TOOL_LOADERS)


# Tools that take over the terminal to ask the user something. The CLI must not
# run its "Выполнение…" spinner around these: Rich's status display owns the
# same lines questionary draws on, so the question is rendered and immediately
# overwritten — the user sees the preamble, no prompt, and a program that will
# not continue. request_user_approval sat outside this set and did exactly
# that; git_rollback was one report away from the same.
#
# Declared here, beside the registry, because the list lived in the CLI and
# fell behind every tool added since. test_interactive_tools derives the true
# set from the sources and fails if this one drifts again.
INTERACTIVE_TOOLS = frozenset({
    "ask_user_questions", "request_user_approval", "exit_plan_mode",
    "run_command", "start_background_command",
    "delete_file", "git_rollback", "desktop_act",
})

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "delegate_to_leeth",
            "description": "Delegates a routine subtask or chain of simple actions (reading files, directory listings, grep search, terminal command execution, calculations, checking background tasks) to the local ultra-fast Leeth coprocessor (10–25 ms, 0 API tokens). Returns an aggregated report of all executed steps.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Natural language instruction for the routine action or chain (e.g. 'read config.py', 'grep for LeethModel in src/', 'check background tasks')."
                    }
                },
                "required": ["task"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "leeth_map",
            "description": "Answer ONE question about MANY texts at once with the local Leeth model (milliseconds per item, 0 API tokens): filter ('yesno': is this a complaint? is this a recipe?) or categorise ('categories') a list of posts, bookmarks, file names, tickets. State the criterion once. Returns index lists plus the items Leeth is unsure about -- judge those yourself.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {"type": "string", "description": "The texts: a JSON list or one per line."},
                    "criterion": {"type": "string", "description": "mode='yesno': a yes/no question about one item. mode='categories': an optional question ('What is this about?')."},
                    "mode": {"type": "string", "enum": ["yesno", "categories"], "description": "Default 'yesno'."},
                    "categories": {"type": "string", "description": "For mode='categories': 2+ allowed categories, a JSON list or one per line."},
                    "accept_above": {"type": "number", "description": "yesno: probability from which an item is 'yes' (default 0.7)."},
                    "reject_below": {"type": "number", "description": "yesno: probability up to which an item is 'no' (default 0.3); in between it is 'unsure'."}
                },
                "required": ["items", "criterion"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "leeth_scan_page",
            "description": "Read-only: classify the clickable elements (links / buttons) of the CURRENT browser page against a criterion in one batched pass with the local Leeth model. Returns the matching elements (index, label, link, probability) and the unsure ones; changes nothing. Follow with leeth_click_many to act. Use for 'find / remove all bookmarks about X', 'open every post that ...', 'which posts in this feed are about Y' (include='posts', scroll_pages for endless feeds).",
            "parameters": {
                "type": "object",
                "properties": {
                    "criterion": {"type": "string", "description": "A yes/no question about one element ('Is this a recipe?'), or for mode='categories' the question."},
                    "mode": {"type": "string", "enum": ["yesno", "categories"]},
                    "categories": {"type": "string", "description": "For mode='categories': the categories (JSON list or one per line)."},
                    "include": {"type": "string", "enum": ["links", "buttons", "all", "posts"], "description": "What to judge (default 'links'). 'posts' = the repeated text blocks of the page (posts, cards, rows, comments): their text is judged and each reported post lists its own buttons for leeth_click_many."},
                    "scroll_pages": {"type": "integer", "description": "Scroll the page down up to this many times and judge what appears too (endless feeds). Default 0, max 30."},
                    "max_items": {"type": "integer", "description": "How many items are judged at most (default 300)."},
                    "session": {"type": "string"}
                },
                "required": ["criterion"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "leeth_click_many",
            "description": "Click the elements that the LAST leeth_scan_page returned, one after another; each is re-found by label + link before its click, so a list that re-renders after a delete does not misdirect later clicks. Destructive-looking elements (delete, pay, confirm, purchase) are NOT clicked without confirm=True -- ask the user for approval first and tell them how many items there are.",
            "parameters": {
                "type": "object",
                "properties": {
                    "indices": {"type": "string", "description": "Element indices from the last leeth_scan_page: a JSON list or comma-separated."},
                    "confirm": {"type": "boolean", "description": "The user has approved clicking destructive elements."},
                    "session": {"type": "string"}
                },
                "required": ["indices"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "leeth_fill_form",
            "description": "Fill the form on the CURRENT browser page from ONE instruction in a single pass with the local Leeth model: text fields, dropdowns (matched by meaning: 'Гонконг' -> 'Hong Kong') and checkboxes, then re-read the page to verify. A field whose value is not in the instruction is left empty and reported, never invented. Payment / delete / confirm buttons are never pressed. Use instead of typing field by field.",
            "parameters": {
                "type": "object",
                "properties": {
                    "instruction": {"type": "string", "description": "What to enter, in the user's own words (e.g. 'логин Валера, рост 175 см, возраст 29, город Гонконг')."},
                    "dry_run": {"type": "boolean", "description": "Only show the plan; change nothing."},
                    "submit": {"type": "boolean", "description": "Also press the submit button when it is not a payment / delete / confirm one."},
                    "min_confidence": {"type": "number", "description": "A value below it is not entered (default 0.55)."},
                    "session": {"type": "string"}
                },
                "required": ["instruction"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_desktop_windows",
            "description": "List visible top-level windows (HWND, PID, title, geometry). desktop_inspect, desktop_act and capture_desktop_window accept a name directly; this is for the full list or an HWND.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "capture_desktop_window",
            "description": "Screenshot of ONE window by title substring or HWND. The result reports its title, pid, rectangle and how the frame was obtained — read it before trusting the picture. For the whole screen or a fullscreen game use capture_desktop_screen.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "Window title substring, executable name or numeric HWND. For a browser pass the executable ('browser', 'chrome.exe'): its title is the page it shows, not the browser."
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Optional custom path to save PNG image. Defaults to .argent/artifacts/desktop/."
                    },
                    "region": {
                        "type": "string",
                        "description": "Optional strip of the window instead of all of it: 'bottom:200', 'top:120', 'left:300', 'right:400' or 'x,y,w,h' in pixels. Use it to look at one part closely (a panel near a terminal prompt, a dialog's buttons)."
                    }
                },
                "required": ["target"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "capture_desktop_screen",
            "description": "Screenshot of the whole screen (primary or all monitors). It does not report a window rectangle; when you need one window, use capture_desktop_window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "monitor": {
                        "type": "string",
                        "description": "'primary' (default) for main display, or 'all' for the full multi-monitor virtual desktop.",
                        "default": "primary"
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Optional custom path to save PNG image. Defaults to .argent/artifacts/desktop/."
                    },
                    "region": {
                        "type": "string",
                        "description": "Optional strip of the screen: 'bottom:400', 'top:300', 'left:500', 'right:500' or 'x,y,w,h' in pixels."
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_clipboard_image",
            "description": "Retrieve an image or screenshot currently stored in the system clipboard (e.g. copied via Win+Shift+S, PrintScreen, or image copy).",
            "parameters": {
                "type": "object",
                "properties": {
                    "output_path": {
                        "type": "string",
                        "description": "Optional custom path to save PNG image. Defaults to .argent/artifacts/desktop/."
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_artifact",
            "description": "Create a Markdown artifact in the .argent/artifacts/ directory. Useful for documenting plans, research, or long text. To inspect or resume an artifact, use read_file with path '.argent/artifacts/<filename>'.",

            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "The name of the file (e.g. implementation_plan.md)"
                    },
                    "content": {
                        "type": "string",
                        "description": "The markdown content of the artifact."
                    }
                },
                "required": ["filename", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "request_user_approval",
            "description": "Pause until the person answers. The result's first line is the verdict: APPROVED, REJECTED: <reason>, or CANCELLED (nobody answered — treat as NO).",
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "A short summary of what you want the user to approve."
                    }
                },
                "required": ["message"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "call_mcp_tool",
            "description": (
                "Call a tool on an external MCP server (Unity, GitHub, Slack…), listed in MCP SERVERS below. "
                "If you do not know the exact tool name or its arguments, call list_mcp_tools first — "
                "guessing a signature wastes a turn."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "server_name": { "type": "string", "description": "The name of the MCP server (e.g., 'unity')." },
                    "tool_name": { "type": "string", "description": "Exact tool name, as returned by list_mcp_tools." },
                    "arguments": {
                        "type": "object",
                        "description": "The tool's arguments as an OBJECT, as its schema describes them (e.g. {\"path\": \"a.py\"}). A JSON string is still accepted; never encode an object twice."
                    }
                },
                "required": ["server_name", "tool_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_mcp_tools",
            "description": (
                "Look up what an MCP server can do. A single server can expose well over a "
                "hundred tools, so their signatures are NOT in your instructions — you fetch "
                "the ones you need, when you need them.\n"
                "  list_mcp_tools() — which servers exist and how many tools each has\n"
                "  list_mcp_tools('unity', 'navmesh') — signatures of the matching tools\n"
                "Filter by what you are trying to do ('scene', 'animation', 'build'); an "
                "unfiltered list on a big server gives names only."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "server_name": { "type": "string", "description": "Server to inspect. Omit to list the servers themselves." },
                    "filter": { "type": "string", "description": "Substring matched against tool names and descriptions." }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_subagent",
            "description": (
                "Spawn an isolated sub-agent (cannot ask user, run unapproved commands, or see this "
                "chat). background=true returns immediately (launch up to 4 in one turn). Use "
                "isolation='worktree' whenever writing code — changes return as a patch for "
                "subagents(action='apply'). Pick cheaper model/provider/thinking for routine work. "
                "Details: read_skill('argent-tools-reference')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "role": { "type": "string", "description": "The role of the sub-agent: 'Coder', 'Researcher', 'Reviewer', 'DocWriter', 'Critic' (adversarial reviewer of plans/ideas)." },
                    "task": { "type": "string", "description": "The specific, self-contained task instructions for the sub-agent." },
                    "tools_json": { "type": "string", "description": "Optional JSON list of tool names allowed for this sub-agent (e.g., '[\"read_file\", \"write_file\"]')." },
                    "background": { "type": "boolean", "description": "Return immediately; the sub-agent keeps running. Default false (wait for its report)." },
                    "isolation": { "type": "string", "enum": ["none", "worktree"], "description": "'worktree' = work in a private git worktree copy; the result is a patch. Default 'none'." },
                    "model": { "type": "string", "description": "Model this helper runs on. Empty = the configured subagent_model, else your own model. Use a cheap/local one for routine reading, listing, boilerplate." },
                    "provider": { "type": "string", "description": "Provider for that model ('ollama', 'openrouter', 'zai', 'deepseek', 'claude', 'koboldcpp'…). Only providers that are configured are accepted. Empty = the configured subagent_provider, else your own provider." },
                    "thinking": { "type": "string", "enum": ["off", "low", "medium", "high", "xhigh", "auto"], "description": "Thinking level for this helper: 'low' for routine work, 'off' for mechanical steps, 'high' where a mistake would be expensive. 'auto' or empty = as the main agent." }
                },
                "required": ["role", "task"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Reads file content. Every line is prefixed with its line number and a tab — that gutter is NOT part of the file: never include it in target_text or in content you write back. Long files are truncated; use start_line/end_line to read specific sections.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The absolute or relative path to the file to read."
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Optional. First line to read (1-indexed). Omit to start from the beginning."
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Optional. Last line to read (1-indexed, inclusive). Omit to read to the end."
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Writes content to a file. WARNING: DO NOT USE THIS TO EDIT EXISTING FILES >150 LINES! It will be blocked to prevent truncation. Use replace_in_file instead (it also takes a `changes` list to apply several edits at once). This tool is ONLY for creating NEW files or writing very small scripts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The path to the file to write."
                    },
                    "content": {
                        "type": "string",
                        "description": "The string content to write into the file."
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "Optional. Set to true ONLY if you want to completely DESTROY and replace a large existing file. Defaults to false to prevent accidental corruption."
                    }
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_skills",
            "description": "Lists all available markdown-based skills. Use this to discover specialized instructions you or the user have created.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_skill",
            "description": "Reads the full instructions of a specific skill. Use this to follow complex workflows or expert guidelines. SKILL.md folder skills also list bundled scripts/references/assets and their folder path — read or run those with read_file / run_command when the instructions call for them.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "The name of the skill to read (e.g., 'SQL_Expert')."
                    }
                },
                "required": ["name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "replace_in_file",
            "description": "Replaces a specific text block in a file with new content, or applies a batch of replacements across one or more files with atomic rollback if any edit fails. For single replacement, provide 'path', 'target_text', 'replacement_text' (and optional 'start_line', 'end_line' 1-indexed). For batch/multi-diff replacements, provide 'changes' list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The path to the file to edit."
                    },
                    "target_text": {
                        "type": "string",
                        "description": "The exact text block to be replaced. Must match exactly, including indentation and newlines."
                    },
                    "replacement_text": {
                        "type": "string",
                        "description": "The new text to insert in place of the target_text."
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Optional starting line number (1-indexed) to narrow the search range. Omit to search the entire file."
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Optional ending line number (1-indexed, inclusive) to narrow the search range. Omit to search the entire file."
                    },
                    "changes": {
                        "type": "array",
                        "description": "Optional batch of edits to apply atomically. Each item can contain {'file_path', 'target_text', 'replacement_text', 'start_line', 'end_line'}.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "file_path": {"type": "string"},
                                "target_text": {"type": "string"},
                                "replacement_text": {"type": "string"},
                                "start_line": {"type": "integer"},
                                "end_line": {"type": "integer"}
                            }
                        }
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Deletes a file from the file system.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The path to the file to delete."
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_directory",
            "description": "Creates a new directory and all parent directories if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The path of the directory to create."
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "move_file",
            "description": "Moves or renames a file from one path to another.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "The current path of the file."
                    },
                    "destination": {
                        "type": "string",
                        "description": "The new path for the file."
                    }
                },
                "required": ["source", "destination"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "copy_file",
            "description": "Copies a file from one path to another. Creates parent directories if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "The path of the file to copy."
                    },
                    "destination": {
                        "type": "string",
                        "description": "The destination path for the copy."
                    }
                },
                "required": ["source", "destination"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "Lists all files and subdirectories within a given directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The path to the directory to list."
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Recursively find files BY NAME or glob (e.g., '*.cs') under a directory, no confirmation needed. It searches names, not content: to search inside files use grep_search; list_directory shows one level only.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The root directory to start the search from. Default is '.'."
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern for file matching (e.g., '*.py', '**/*.cs'). Default is '*'."
                    },
                    "name_contains": {
                        "type": "string",
                        "description": "Case-insensitive substring that must be in the filename."
                    },
                    "content_contains": {
                        "type": "string",
                        "description": "Case-insensitive substring that must be inside the file's content."
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of files to return. Default is 50."
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": (
                "Search file contents or navigate symbols. Default target='all' runs "
                "case-insensitive regex ripgrep across any file type; set whole_word=true for exact "
                "words, literal=true for special chars like '(', '.', '[', case_sensitive=true for "
                "exact case. Semantic target ('definition', 'references', 'implementations', "
                "'call_hierarchy') uses LSP automatically. For filenames use search_files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Search string, regular expression pattern, or symbol name."
                    },
                    "query": {
                        "type": "string",
                        "description": "Alias for pattern. Search string or symbol name."
                    },
                    "path": {
                        "type": "string",
                        "description": "The file or directory to search in. Default is the current directory ('.')."
                    },
                    "file_pattern": {
                        "type": "string",
                        "description": "Optional glob pattern to filter files (e.g., '*.py', '*.cs'). Default searches all files."
                    },
                    "target": {
                        "type": "string",
                        "enum": ["all", "definition", "references", "implementations", "call_hierarchy"],
                        "description": "Search mode: 'all' (default ripgrep fulltext), 'definition' (jump to definition via LSP/AST), 'references' (find all symbol usages), 'implementations' (find interface/trait implementations), 'call_hierarchy' (caller/callee tree)."
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["incoming", "outgoing"],
                        "description": "Direction for target='call_hierarchy': 'incoming' (who calls this function, default) or 'outgoing' (who this function calls)."
                    },
                    "symbol": {
                        "type": "string",
                        "description": "Optional explicit symbol name when navigating code via LSP."
                    },
                    "line": {
                        "type": "integer",
                        "description": "Optional 1-indexed line number of the symbol for precise LSP navigation."
                    },
                    "column": {
                        "type": "integer",
                        "description": "Optional 0-indexed column number of the symbol for precise LSP navigation."
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of matches to return. Default is 30."
                    },
                    "whole_word": {
                        "type": "boolean",
                        "description": "target='all' only: match the pattern only as a whole word, with no letter, digit or underscore right before or after it. 'rea' finds 'rea' but not 'read' or 'area'. Default false."
                    },
                    "case_sensitive": {
                        "type": "boolean",
                        "description": "target='all' only: letter case must match exactly ('Rea' does not find 'rea'). Default false (case ignored)."
                    },
                    "literal": {
                        "type": "boolean",
                        "description": "target='all' only: search the pattern as plain text, not as a regular expression ('read(' or 'a.b' are found as written). Default false."
                    }
                },
                "required": ["pattern"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Runs a CLI shell command on the user's system and returns the stdout and stderr. Always prefer non-interactive flags (e.g. `npx -y ...`, `npm init -y`, `pip install --no-input ...`, `--no-pager`) so tools do not hang awaiting interactive input. If this machine has `rtk` (Rust Token Killer), wrapping git/grep/find/ls with it (`rtk git status`) cuts the output dramatically — worth it for noisy commands; skip it otherwise.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command string to execute in the shell."
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Optional working directory in which to run the command. Defaults to the current working directory."
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Optional silence timeout in seconds (defaults to 180). Terminate command early if no output is produced for this duration."
                    },
                    "admin": {
                        "type": "boolean",
                        "description": "Run elevated (Windows UAC). Only when it really needs it: registry, services, system install. Default false."
                    }
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Universal search and semantic code navigation. Default target=all: fast ripgrep across "
                "any file type; the pattern is a regex, case ignored. whole_word, literal and "
                "case_sensitive tune the match. "
                "target=definition|references|implementations|call_hierarchy uses LSP, no coordinates "
                "needed. To find a file BY NAME use search_files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query, optionally with operators (see the description)."
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of search results to return. Default is 5."
                    },
                    "engine": {
                        "type": "string",
                        "description": "Optional: specify a single search engine to query ('duckduckgo', 'brave', 'ollama', 'github', 'stackoverflow', 'wikipedia') or 'all' for federated meta-search across all active engines. Default is 'all'.",
                        "enum": ["all", "duckduckgo", "brave", "ollama", "github", "stackoverflow", "wikipedia"]
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_webpage",
            "description": "Reads and extracts the main text content from a specific webpage URL. Use this to dive deeper into results found via search_web.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL of the webpage to read."
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Request timeout in seconds. Default is 15."
                    },
                    "raw_mode": {
                        "type": "boolean",
                        "description": "If true, bypasses smart text extraction and returns all text from the body. Use this if the default extraction returns incomplete or chopped text (e.g. on forums)."
                    }
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "start_background_command",
            "description": "Starts a command in the background (e.g. dev servers, infinite loops) and returns a PID. Use this instead of run_command for long-running processes. For a program that asks questions (npm init, ssh, python -i, an installer) set pty=true: it gets a real terminal; read its questions with read_background_command and answer with send_background_command.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command string to execute in the background."
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Optional working directory in which to run the background command. Defaults to the current working directory."
                    },
                    "pty": {
                        "type": "boolean",
                        "description": "Run on a real terminal so the program can ask questions. Default false."
                    }
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_project",
            "description": "Analyze the current project structure in one call: directory tree, detected languages/frameworks, entry points, build/test commands and file statistics. Use this FIRST when onboarding to a codebase or writing/updating AGENTS.md.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Project root to analyze. Defaults to the current directory."
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_background_commands",
            "description": "List the background processes you started this session, with their PID, status (running/exited) and command. Use this to recover a PID you forgot before reading output or stopping a process.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_background_command",
            "description": "Reads newer output (stdout/stderr) from a currently running background process by PID. If there is no new output, do NOT keep calling this in a loop — use wait_heartbeat(until='process_finished(\"PID\")') to sleep until the process finishes, or proceed with other work.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pid": {
                        "type": "string",
                        "description": "The Process ID (PID) to read from."
                    }
                },
                "required": ["pid"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "send_background_command",
            "description": "Sends input to a background process; its reply arrives in the same result, so send+read is one call. Batch: \"y\\ny\\ny\\n\".",
            "parameters": {
                "type": "object",
                "properties": {
                    "pid": {
                        "type": "string",
                        "description": "The Process ID (PID)."
                    },
                    "input_string": {
                        "type": "string",
                        "description": "The text to send to the command. Must include newline if you want to submit it."
                    }
                },
                "required": ["pid", "input_string"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "stop_background_command",
            "description": "Terminates a background process.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pid": {
                        "type": "string",
                        "description": "The Process ID (PID) to terminate."
                    }
                },
                "required": ["pid"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_file_outline",
            "description": "Get the structural outline (classes, functions, methods, or headings/sections) of a source or config file (.py, .cs, .c/.cpp/.h/.hpp, .js/.ts/.tsx, .rs, .go, .java/.kt, .md, .json/.toml/.yaml) without reading the entire file body. Ideal for exploring large projects.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The path to the file."
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_git_diff",
            "description": "Read the current unstaged and staged Git differences in the project. Use this to understand what has changed compared to the last commit.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_deep_research",
            "description": "Starts an autonomous Deep Research Sub-Agent that deeply researches an objective using search engines, reads top web pages, extracts data, and returns a massive synthesized technical report. Use this instead of search_web for broad topics. You can guide the research with focus/context parameters and control depth with max_rounds.",
            "parameters": {
                "type": "object",
                "properties": {
                    "objective": {
                        "type": "string",
                        "description": "The specific research objective or question (e.g., 'Best Unity DOTS optimizations for CPU spikes')."
                    },
                    "focus": {
                        "type": "string",
                        "description": "Optional: aspect to prioritise in the research. The report will lean toward this angle. E.g., 'memory usage' or 'CPU profiling'."
                    },
                    "context": {
                        "type": "string",
                        "description": "Optional: already-known facts. The pipeline avoids re-searching these and the extractor focuses on NEW information beyond this context. Pass a summary of what you already know."
                    },
                    "max_rounds": {
                        "type": "integer",
                        "description": "Total rounds including the initial one. 1 = no gap-filling (fastest), 2 = one gap-filling pass (default), 3 = two gap-filling passes (most thorough). Default: 2.",
                        "default": 2
                    },
                    "max_sources": {
                        "type": "integer",
                        "description": "Maximum new sources to fetch per round. Default: 15. Increase for broader topics, decrease for faster runs.",
                        "default": 15
                    }
                },
                "required": ["objective"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "git_checkpoint",
            "description": "Save a snapshot of the current files to return to later (git_rollback). It is kept off the branch: no commit appears in git log and nothing is pushed. Use this before making risky changes or running experiments.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message": { "type": "string", "description": "Brief description of why you are checkpointing." }
                },
                "required": ["message"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "git_rollback",
            "description": "Revert all changes to an 'Argent Checkpoint'. Use this if an experiment failed, logic is broken beyond simple repair, or the user asks to undo/return to an earlier state. Argent auto-creates a checkpoint before the first edit of each turn, so recent states are usually available.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to_checkpoint": {
                        "type": "string",
                        "description": "Optional: pick an OLDER checkpoint by short sha or a substring of its message (e.g. 'before: fix menu'). Omit to roll back to the most recent checkpoint. On no match the tool lists available checkpoints."
                    }
                }
            }
        }
    },
        {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Evaluates exact rational, decimal, list `[a, b]`, or symbolic math (`integrate`, "
                "`solve`, `diff`, `limit`, complex). Returns `<expr> = <result>` (exact fractions "
                "for rationals, decimals for roots/trig/pi). Rules: explicit `*` (`2*x`, not `2x`); "
                "`^` and `**` both mean power. Guards: |exponent|<=10000, n!<=20000, results >2000 "
                "digits are summarized."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to evaluate (e.g., '(15 * 4) + sqrt(144)', 'integrate(x**2, x)', 'solve(x**2 - 4, x)')."
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user_questions",
            "description": "Ask the user a series of structured questions. Use this when you need clarification, preferences, or decisions on multiple points before proceeding.",
            "parameters": {
                "type": "object",
                "properties": {
                    "questions": {
                        "type": "array",
                        "description": "A list of question objects.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": ["text", "single_choice", "multi_choice"],
                                    "description": "The type of question."
                                },
                                "question": {
                                    "type": "string",
                                    "description": "The question text."
                                },
                                "options": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": (
                                        "Required for single_choice/multi_choice. An array of PLAIN "
                                        'STRINGS: ["Only critical paths", "Full coverage"]. NOT objects '
                                        '— {"label": ..., "description": ...} is wrong and the user will '
                                        "see an unusable menu. Put any explanation inside the string itself."
                                    )
                                }
                            },
                            "required": ["type", "question"]
                        }
                    }
                },
                "required": ["questions"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "wait_heartbeat",
            "description": (
                "Wait for a local file, OS process, or subagent (NOT browser/web pages — use "
                "browser_action(action=\"wait_for\")). Prefer `until` over `delay_seconds`: "
                "`file_exists(p)`, `file_missing(p)`, `file_contains(p, t)`, `process_finished(pid)`, "
                "`process_running(pid)`, `subagent_finished(id)` with `and`/`or`/`not`. Timeout is "
                "NOT success — re-check. If a watch is registered, end turn and wait to be woken."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "until": {
                        "type": "string",
                        "description": "Condition to wait for, e.g. 'file_contains(\"build.log\", \"Done\")'. Preferred over delay_seconds."
                    },
                    "timeout_seconds": {
                        "type": "integer",
                        "description": "Maximum wait for `until` before giving up and waking anyway. Default 600."
                    },
                    "delay_seconds": {
                        "type": "integer",
                        "description": "Fixed sleep in seconds. Use only when no condition can express what you are waiting for."
                    },
                    "condition_to_check": {
                        "type": "string",
                        "description": "Human-readable note on WHY you are waiting; sent back to you on wake-up."
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "view_image",
            "description": (
                "LOOK at an image file — a screenshot, a mockup, a diagram, a photo "
                "the user pointed at. Use it when the answer depends on what something LOOKS "
                "like: verifying a layout you just changed, reading a chart, checking a "
                "rendered page.\n"
                "The image arrives in the NEXT message, not in this tool's result, so "
                "continue after calling it and describe what you actually see. Do not claim "
                "to have seen anything before that.\n"
                "Text is still cheaper: for the CONTENT of a web page use read_webpage."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the image (png, jpg, gif, webp, bmp)."},
                    "question": {"type": "string", "description": "Optional: what you are trying to find out, echoed back to keep you on task."},
                    "crop": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Optional bounding box [ymin, xmin, ymax, xmax] normalized to [0..1000] to crop and focus on a specific region."
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "browser_open",
            "description": "Open a URL in the browser. Creates a browser session if needed. Automatically returns initial page state (URL, title, and interactive elements).\n\nVISIBILITY: By default, the browser runs silently in the background (headed=false). If the user asks you to OPEN, SHOW, VIEW, or DISPLAY a website on their desktop screen, you MUST set headed=true so a real visible browser window appears.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL to navigate to (e.g. 'https://example.com' or 'http://localhost:3000')."
                    },
                    "session": {
                        "type": "string",
                        "description": "Name of the browser session. Default: 'default'."
                    },
                    "headed": {
                        "type": "boolean",
                        "description": "true: a visible browser window on the desktop. false: background (headless). Omit it to keep the browser as it is (a new browser starts in the background)."
                    },
                    "return_state": {
                        "type": "boolean",
                        "description": "If true (default), returns updated page state."
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["auto", "user", "isolated"],
                        "description": "Browser environment: 'user' (user's real browser profile with logins/cookies), 'isolated' (clean temporary Chromium), or 'auto' (default)."
                    }
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "browser_action",
            "description": "Execute an action on the active browser page. PREFER action='act' with instruction for navigating, clicking, and typing (runs in 15ms via local Leeth coprocessor, 0 tokens, avoiding large DOM dumps). Use manual click/type only as fallback.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["act", "click", "type", "select", "scroll", "press_key", "upload_file", "wait_for", "back", "reload", "switch_tab", "close_tab", "eval_js"],
                        "description": "Action type. Preferred: 'act' with instruction for fast semantic execution via Leeth. Deterministic: click, type, select, scroll, press_key, wait_for, etc."
                    },
                    "selector": {
                        "type": "string",
                        "description": "CSS selector or element text/label to target."
                    },
                    "text": {
                        "type": "string",
                        "description": "The text an action works with: what to type, the element label to click, the value to set, the JavaScript source for eval_js, the absolute file path for upload_file, the text to wait for in wait_for, or the URL/title match for close_tab."
                    },
                    "value": {
                        "type": "string",
                        "description": "Alias for text: input value or dropdown option."
                    },
                    "key": {
                        "type": "string",
                        "description": "Key name for press_key action (e.g. 'Enter', 'Tab', 'Escape')."
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["down", "up"],
                        "description": "Scroll direction: 'down' (default) or 'up'."
                    },
                    "amount": {
                        "type": "integer",
                        "description": "Scroll distance in pixels (scroll) or the timeout in seconds (wait_for). Default is 500."
                    },
                    "index": {
                        "type": "integer",
                        "description": "Optional numeric index of the interactive element, or tab index for switch_tab / close_tab."
                    },
                    "instruction": {
                        "type": "string",
                        "description": "Natural language instruction for action='act' (e.g. 'click login', 'type python in search and press Enter', 'select filter Комплект'). Handled instantly by Leeth."
                    },
                    "session": {
                        "type": "string",
                        "description": "Browser session name. Default: 'default'."
                    },
                    "return_state": {
                        "type": "boolean",
                        "description": "If true (default), returns updated page state after the action."
                    }
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "browser_inspect",
            "description": "Inspect the active browser page state, list open tabs, take a screenshot, check console errors, or extract content. Prefer browser_action(action='act') over dumping dom_interactive repeatedly to manually click elements.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["dom_interactive", "tabs", "screenshot", "console_errors", "text_content", "html", "observe", "extract"],
                        "description": "Inspection target: 'dom_interactive' (compact accessibility tree of buttons/inputs/links, max 15KB), 'tabs' (list all open browser tabs with indices, titles, and URLs), 'screenshot' (captures visual PNG), 'console_errors' (DevTools JS logs/errors), 'text_content' (readable text), 'html' (markup), 'observe' (semantic element discovery via Stagehand), 'extract' (semantic structured data extraction via Stagehand)."
                    },
                    "selector": {
                        "type": "string",
                        "description": "Optional CSS selector to scope text/html inspection."
                    },
                    "index": {
                        "type": "integer",
                        "description": "Optional numeric element index to inspect."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional custom file path to save screenshot PNG."
                    },
                    "instruction": {
                        "type": "string",
                        "description": "Guidance instruction or data description for 'observe' or 'extract' modes."
                    },
                    "query": {
                        "type": "string",
                        "description": "Filter keyword for dom_interactive or instruction alias."
                    },
                    "session": {
                        "type": "string",
                        "description": "Browser session name. Default: 'default'."
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "browser_close",
            "description": "Close an open browser session and release all associated processes, or close a specific tab if 'index' or 'text' is provided.",
            "parameters": {
                "type": "object",
                "properties": {
                    "session": {
                        "type": "string",
                        "description": "Browser session name to close. Default: 'default'."
                    },
                    "index": {
                        "type": "integer",
                        "description": "Optional 1-based index of a specific tab to close. If provided, only this tab is closed instead of the whole browser session."
                    },
                    "text": {
                        "type": "string",
                        "description": "Optional title or URL substring to match and close a specific tab."
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_deep_linter",
            "description": "Run a deep static analysis (Pylint) on a file or directory. This is a heavy operation (~5-10s) but it catches complex issues like shadowing, unused variables, and control flow errors that fast AST linters miss. Use this when you've finished major architectural changes or if you suspect hidden bugs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to a file or directory to lint. Defaults to the current project directory ('.')."
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "filter_new_items",
            "description": "Filter a list of items (URLs, IDs, or titles) to return only those not previously reported by this automated or monitoring task.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of item identifiers to check against historical run memory."
                    },
                    "label": {
                        "type": "string",
                        "description": "Optional category or description label for the reported batch."
                    }
                },
                "required": ["items"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "manage_automations",
            "description": (
                "Scheduled work while the person is away: monitoring, a digest, a recurring check, a "
                "reminder. Use for every day, every hour, remind me. Modes: agent (a model runs task with "
                "tools), command (shell, cheapest), remind (a message). Unattended runs cannot ask or "
                "approve: list allowed commands exactly. Actions: list, show, create, update, remove, "
                "enable, disable, run, runs, templates (morning, tests, command, page, releases, news, "
                "todo, deps). Details: read_skill(argent-tools-reference)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string",
                               "enum": ["list", "show", "create", "update", "remove", "enable", "disable",
                                        "run", "runs", "templates"]},
                    "name": {"type": "string", "description": "Automation name (for create: a short readable one)."},
                    "schedule": {"type": "string", "description": "When it runs, e.g. 'weekdays at 09:00'."},
                    "task": {"type": "string",
                             "description": "What to do (agent), the command line (command), or the message (remind)."},
                    "mode": {"type": "string", "enum": ["agent", "command", "remind"]},
                    "notify": {"type": "string", "enum": ["auto", "failures", "changes", "always", "never"],
                               "description": "When to tell the user: auto = failure or something new; "
                                              "changes = report differs from last time; always = every run."},
                    "tools": {"type": "array", "items": {"type": "string"},
                              "description": "Tools an agent run may use (narrow is safer)."},
                    "commands": {"type": "array", "items": {"type": "string"},
                                 "description": "Shell commands the agent run may execute without approval."},
                    "channels": {"type": "array", "items": {"type": "string"},
                                 "description": "Extra delivery besides the desktop: ['telegram']."},
                    "report_file": {"type": "string",
                                    "description": "Append each report to this .md/.txt/.log/.jsonl file inside the project; "
                                                   "{date} {name} {datetime} are filled in."},
                    "timeout_minutes": {"type": "integer"},
                    "max_turns": {"type": "integer"},
                    "retries": {"type": "integer"},
                    "template": {"type": "string", "description": "For create: start from a ready-made template."},
                    "template_arg": {"type": "string", "description": "The template's argument (URL, repo, command, topic)."},
                    "limit": {"type": "integer", "description": "For runs: how many entries."},
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "subagents",
            "description": (
                "Manage the sub-agents started with run_subagent: 'list' (all), 'models' (available "
                "provider:model targets and thinking levels), 'result' (its report; wait=true blocks), "
                "'stop', 'apply' (put an isolated worktree's changes into the tree), 'discard'. Read a "
                "patch before applying it, and run the tests afterwards."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "models", "result", "stop", "apply", "discard"]},
                    "id": {"type": "integer", "description": "The sub-agent number (#N) from run_subagent."},
                    "wait": {"type": "boolean", "description": "With action='result': block until it is finished."},
                    "timeout_seconds": {"type": "integer", "description": "Longest wait for wait=true (default 600)."}
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "ultracode",
            "description": (
                "Run a large multi-module job as a planned, checked workflow with isolated workers "
                "and critic review (NOT for questions or small edits; requires /ultracode on). "
                "Blocks until done and returns a report. Put the complete task, requirements, and "
                "verification checks into `goal`; use action='resume' to continue a stopped run."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["start", "resume", "status", "stop", "add_step"]},
                    "goal": {"type": "string", "description": "For start: the complete job, with how to verify it. For add_step: what the extra step must achieve."},
                    "run_id": {"type": "string", "description": "For resume: a workflow id (default: the last one)."},
                    "role": {"type": "string", "description": "For add_step: coder | researcher | reviewer | docwriter (default coder)."},
                    "title": {"type": "string", "description": "For add_step: a short title."},
                    "files": {"type": "string", "description": "For add_step: the files it may touch, comma-separated."},
                    "checks": {"type": "string", "description": "For add_step: a command that fails when the step is wrong (semicolon-separated)."},
                    "verify": {"type": "string", "description": "For add_step: what a second agent should do to see the result with its own eyes."}
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "rooms",
            "description": (
                "Run a bounded recipe ('room': fix_bug, debug_loop, code_review, implement_feature, "
                "release_check, research, explain_repo, analyze) with hard limits and approval "
                "gates. Actions: list, show, run (blocking), build/edit, patch/create (via `ops`). "
                "Ops schema: read_skill('argent-tools-reference')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "show", "run", "resume", "build", "edit", "patch", "create", "last", "history"]},
                    "room": {"type": "string", "description": "Room name (for show / run / edit / patch; for build and create the name of the new room)."},
                    "task": {"type": "string", "description": "For run: the task in the person's words, complete. For build: what the new room must do and what to do in each case (on failure, on a 'no'). For edit: what to change."},
                    "params": {"type": "object", "description": "For run: parameters of the room, e.g. {\"test_command\": \"python -m pytest tests/unit -q\"}."},
                    "ops": {"type": "array", "items": {"type": "object"}, "description": "For patch / create: the point operations, applied in order to a copy of the room (at most 40). Example: [{\"op\":\"insert_node\",\"node\":{\"id\":\"lint\",\"type\":\"tool\",\"tool\":\"run_command\",\"args\":{\"command\":\"ruff check .\"},\"sets\":{\"lint_ok\":\"ok\"}},\"between\":[\"plan\",\"code\"]},{\"op\":\"set_param\",\"node\":\"critic\",\"field\":\"sampling.temperature\",\"value\":0.2}]"},
                    "save_as": {"type": "string", "description": "For patch: save the changed copy under this name instead of replacing the room (a packaged room is always saved as <name>_custom)."}
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "desktop_inspect",
            "description": (
                "See another program's window as text (Windows UI Automation): its buttons, fields and labels, each "
                "with an id like e3. action='windows' lists the windows, 'tree' shows one window's controls, "
                "'find' filters them by words, 'wait' waits for a window or control to appear. A title "
                "fragment, executable name or title words are enough; the window is brought to the front "
                "automatically. Needs desktop control on. Always inspect before desktop_act: "
                "its ids come from here."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["windows", "tree", "find", "wait"]},
                    "window": {"type": "string", "description": "Title fragment, executable name ('chrome.exe', 'browser') or words from the title."},
                    "query": {"type": "string", "description": "For find/wait: words in a control's name, id or value."},
                    "role": {"type": "string", "description": "Optional control type filter: Button, Edit, CheckBox..."},
                    "timeout": {"type": "integer", "description": "For wait: seconds, up to 60 (default 10)."}
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "desktop_act",
            "description": (
                "Act in a desktop window (click, type, set_value, hotkey, focus, scroll, drag) using "
                "element ids from the latest desktop_inspect. Focuses window automatically; "
                "capture=true attaches post-action screenshot. Requires desktop control ON and "
                "approval (/vibe blocks Delete/Pay/Send/Удалить). Never use for passwords, payments, "
                "or security dialogs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string",
                               "enum": ["click", "double_click", "right_click", "type", "set_value", "hotkey", "focus",
                                        "scroll", "drag"]},
                    "window": {"type": "string", "description": "Title fragment, executable name ('chrome.exe', 'browser') or words from the title."},
                    "element": {"type": "string", "description": "Element id from desktop_inspect, e.g. e3."},
                    "text": {"type": "string", "description": "For type / set_value: the text."},
                    "keys": {"type": "string", "description": "For hotkey: e.g. ctrl+s, alt+f4, enter."},
                    "x": {"type": "integer", "description": "For a click without an element: screen x."},
                    "y": {"type": "integer", "description": "For a click without an element: screen y."},
                    "direction": {"type": "string", "enum": ["up", "down", "left", "right"],
                                  "description": "For scroll (element = the list or pane; none = the window's middle)."},
                    "amount": {"type": "integer", "description": "For scroll: small steps, 1-20 (default 3)."},
                    "to_element": {"type": "string", "description": "For drag: the element to drop it on."},
                    "to_x": {"type": "integer", "description": "For drag: screen x to drop at."},
                    "to_y": {"type": "integer", "description": "For drag: screen y to drop at."},
                    "dry_run": {"type": "boolean", "description": "Report what would be pressed (control, rect, freshness) and do nothing. No approval needed."},
                    "capture": {"type": "boolean", "description": "Also take a screenshot of the window after the action and attach it — one step instead of a separate capture_desktop_window call."}
                },
                "required": ["action", "window"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "memory",
            "description": (
                "Long-term memory: notes kept between sessions, for this project and for the user in general. "
                "action='list' shows the index, 'read' opens a note, 'search' finds notes by words, 'write' saves "
                "one (name, description = one line saying what it is for, body), 'forget' moves one to the trash. "
                "Save what will matter in a later session and cannot be read from the code: the user's preferences "
                "and corrections, a decision and its reason, a hidden constraint. Never progress notes or secrets."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "read", "search", "write", "forget"]},
                    "name": {"type": "string", "description": "Note name (letters, digits, '-'); 'global:name' for a global one."},
                    "query": {"type": "string", "description": "For search: the words to look for."},
                    "description": {"type": "string", "description": "For write: one line, what the note is for."},
                    "body": {"type": "string", "description": "For write: the text; link other notes as [[name]]."},
                    "type": {"type": "string", "enum": ["user", "feedback", "project", "reference"],
                             "description": "For write: user = who the person is, feedback = how to work with them, "
                                            "project = decisions/goals, reference = where things are."},
                    "scope": {"type": "string", "enum": ["project", "global"],
                              "description": "For write: 'global' only for what holds in EVERY project."}
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "todo_write",
            "description": (
                "Keep a checklist and show it to the person. Use it for any job with 3+ steps or "
                "several separate asks: write the steps FIRST, then work through them. Pass `todos` to "
                "write or replace the plan, or `index` + `status`/`content` to change ONE item — a tick "
                "should not resend the list. Exactly one item is in_progress at a time; mark done only "
                "when it is really done (tests passed, file written), not in a batch at the end. Not for "
                "a one-step request or a plain question."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "description": ("The complete list, in the order the work will happen. Omit it when you only "
                                        "want to change one item."),
                        "items": {
                            "type": "object",
                            "properties": {
                                "content": {"type": "string",
                                            "description": "One concrete step, e.g. 'Add the retry to fetch_page()'."},
                                "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}
                            },
                            "required": ["content", "status"]
                        }
                    },
                    "index": {
                        "type": "integer",
                        "description": ("Number of the item to change, counted from 1 as printed in the list. "
                                        "Use instead of `todos` for a single change.")
                    },
                    "status": {
                        "type": "string",
                        "enum": ["pending", "in_progress", "completed"],
                        "description": "New status for the item at `index`."
                    },
                    "content": {
                        "type": "string",
                        "description": "New wording for the item at `index`, when the step itself changed."
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "exit_plan_mode",
            "description": (
                "ONLY while plan mode is on: hand the finished plan to the user for approval. Plan mode means you "
                "may look but not change anything. Explore the code, then call this with the COMPLETE plan — goal, "
                "files to change and how, order of steps, how you will verify, risks. If the user approves, plan mode "
                "ends and you can start the work; if not, revise the plan and call it again."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "plan": {"type": "string", "description": "The full plan in Markdown."}
                },
                "required": ["plan"]
            }
        }
    }
]

# Dynamically add the semantic search tool to the list of available tools ONLY if RAG is enabled.
try:
    from argent.rag_engine import semantic_search, is_rag_enabled
    # We use a getter function that returns the tools, rather than a static list, 
    # to account for runtime changes (like enabling RAG mid-session).
except ImportError:
    pass

# Temporarily disabled tools: kept in static registry/docs, hidden from runtime
# schemas, tool execution, and gateway listings until re-enabled.
TEMPORARILY_DISABLED_TOOLS: frozenset[str] = frozenset({"delegate_to_leeth"})


def _effective_disabled_tools() -> set[str]:
    from argent.config import get_disabled_tools
    return set(get_disabled_tools() or ()) | TEMPORARILY_DISABLED_TOOLS


def get_available_tools() -> dict:
    """Returns the dictionary of Python functions the LLM can call."""
    disabled = _effective_disabled_tools()

    tools = {k: v for k, v in AVAILABLE_TOOLS.items() if k not in disabled}
    try:
        from argent.rag_engine import semantic_search, is_rag_enabled
        if is_rag_enabled() and "semantic_search" not in disabled:
            tools["semantic_search"] = semantic_search
    except ImportError:
        pass
    try:
        from argent.config import is_local_agent_enabled
        if is_local_agent_enabled() and "delegate_local" not in disabled:
            from argent.local_inference import delegate_local
            tools["delegate_local"] = delegate_local
    except Exception:
        pass
    return tools

def get_tool_schemas(include_hidden: bool = False, category: str = None) -> list[dict]:
    """Returns the JSON schemas for the available tools, dynamically adding RAG if enabled.

    `category` (the model's size class) turns the gateway on: core groups now, the rest
    behind `load_tools`. Left None — the whole registry, which is what tests and
    diagnostics want.
    """
    disabled = _effective_disabled_tools()
    
    from src.agent.plan_mode import hides
    schemas = [s for s in TOOL_SCHEMAS
               if s["function"]["name"] not in disabled and not hides(s["function"]["name"])]
    try:
        from argent.rag_engine import is_rag_enabled
        if is_rag_enabled() and "semantic_search" not in disabled:
            # Tell the model which indexed documentation/KBs are actually
            # searchable, so it knows to consult them (the old description only
            # mentioned "the project's codebase").
            kb_note = ""
            kb_ids = []
            try:
                from argent.config import get_external_kbs
                kb_list = [kb for kb in get_external_kbs() if kb.get("enabled", True)]
                kb_names = [kb.get("name", kb.get("id")) for kb in kb_list]
                kb_ids = [kb.get("id") for kb in kb_list]
                if kb_names:
                    kb_note = f" Indexed documentation available: {', '.join(kb_names)}. Target KB IDs: {', '.join(kb_ids)}."
            except Exception:
                pass
            schemas.append({
                "type": "function",
                "function": {
                    "name": "semantic_search",
                    "description": (
                        "Searches the project's codebase AND any indexed documentation / knowledge bases "
                        "(library, framework or API docs) using AI embeddings + keywords. "
                        "ALWAYS call this BEFORE answering a question about an external library, engine or API "
                        "that has indexed docs — it returns exact, sourced snippets instead of relying on memory, "
                        "which prevents hallucinated method names/signatures." + kb_note
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Use 2-4 keywords or a short natural query (e.g. 'Rigidbody.AddForce' or 'where does the player take damage?'). NEVER use a long list of 10+ words (keyword stuffing) as it ruins search relevance."
                            },
                            "n_results": {
                                "type": "integer",
                                "description": "Number of snippets to return (default is 5, recommend keeping under 10)."
                            },
                            "target_kb": {
                                "type": "string",
                                "description": f"Target specific knowledge base to search. 'all' searches everything. 'local' searches only the project code. To search ONLY external docs, use the exact ID (e.g. {kb_ids[0] if kb_ids else 'unity'}). Default is 'all'."
                            }
                        },
                        "required": ["query"]
                    }
                }
            })
    except ImportError:
        pass

    try:
        from argent.config import is_local_agent_enabled
        if is_local_agent_enabled() and "delegate_local" not in disabled:
            from argent.local_inference import DELEGATE_LOCAL_SCHEMA
            schemas.append(DELEGATE_LOCAL_SCHEMA)
    except Exception:
        pass

    if category is not None and gateway_enabled():
        return _apply_gateway(schemas)
    return schemas


# ── the tool gateway: schemas arrive when a group is actually needed ─────────

#: Groups sent without asking.
CORE_GROUPS: tuple = ("files", "search", "processes", "planning", "memory")

#: Groups only opened on demand: a chat turn needs none of them.
LATE_GROUPS: tuple = ("browser", "desktop", "web", "agents", "integrations", "solver")

_OPEN_GROUPS: set = set()


def opened_groups() -> set:
    return set(_OPEN_GROUPS)


def gateway_enabled() -> bool:
    """Is the tool gateway on? Enabled by default (`tool_gateway: false` in config disables it)."""
    try:
        from argent.config import get_tool_gateway_enabled

        return bool(get_tool_gateway_enabled())
    except Exception:
        return True


def reset_opened_groups() -> None:
    _OPEN_GROUPS.clear()


def load_tools(group: str) -> str:
    """Open a group of tool schemas for the rest of the session.

    The point is the context, not permissions: fifty-four schemas cost ~13k tokens on
    every request whether the turn touches a browser or not.
    """
    name = str(group or "").strip().lower()
    if name not in LATE_GROUPS:
        return (f"Нет такой группы: {group!r}. Доступны: {', '.join(LATE_GROUPS)}. "
                f"Группы {', '.join(CORE_GROUPS)} уже загружены.")
    _OPEN_GROUPS.add(name)
    from argent.tools import TOOL_GROUPS

    disabled = _effective_disabled_tools()
    names = sorted(t for t in TOOL_GROUPS.get(name, ()) if t not in disabled)
    return (f"Группа '{name}' открыта: {', '.join(names)}. Схемы этих инструментов "
            f"появятся на следующем шаге — вызывай их напрямую.")


AVAILABLE_TOOLS["load_tools"] = load_tools

TOOL_SCHEMAS.append({
    "type": "function",
    "function": {
        "name": "load_tools",
        "description": (
            "Load a tool group whose schemas are not in context yet "
            "(browser, desktop, web, agents, integrations, solver), then use it next step."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "group": {
                    "type": "string",
                    "enum": list(LATE_GROUPS),
                    "description": "The group to open.",
                }
            },
            "required": ["group"],
        },
    },
})

TOOL_SCHEMAS.append({
    "type": "function",
    "function": {
        "name": "consult_external_agent",
        "description": (
            "Consult Claude Code, Codex, or Gemini CLI (or agent='list'). Default: readonly."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "agent": {
                    "type": "string",
                    "enum": ["claude", "codex", "gemini", "list"],
                    "description": "External agent to consult, or 'list' to check installed CLIs.",
                },
                "prompt": {
                    "type": "string",
                    "description": "Question or task for the external agent (not required when agent='list').",
                },
                "mode": {
                    "type": "string",
                    "enum": ["readonly", "edit"],
                    "default": "readonly",
                    "description": "Access mode for the external agent (default: readonly).",
                },
                "cwd": {
                    "type": "string",
                    "description": "Working directory for the external agent.",
                },
                "timeout_sec": {
                    "type": "integer",
                    "default": 120,
                    "description": "Timeout in seconds (10..600).",
                },
            },
            "required": ["agent"],
        },
    },
})

TOOL_SCHEMAS.append({
    "type": "function",
    "function": {
        "name": "solve_constraints",
        "description": (
            "CDCL/SMT solver: find models, prove invariants, optimize, enumerate, or diagnose UNSAT cores."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "variables": {
                    "type": "array",
                    "description": "Variable specs: {name, type: bool|int|bv|enum, min?, max?, width?, values?}.",
                },
                "hard": {
                    "type": "array",
                    "description": "Hard constraint strings or {name, expr} (implies(a,b), iff(a,b), xor, ite, distinct(...), at_most_k([bools], k), at_least_k([bools], k), exactly_k([bools], k)).",
                },
                "mode": {
                    "type": "string",
                    "enum": ["satisfy", "prove", "optimize", "enumerate"],
                    "default": "satisfy",
                    "description": "Solve mode: satisfy, prove target, optimize objective/soft, or enumerate models.",
                },
                "target": {
                    "type": "string",
                    "description": "Invariant expression to prove/falsify when mode='prove'.",
                },
                "soft": {
                    "type": "array",
                    "description": "Soft constraints [{expr, weight, name?}] penalized when violated in mode='optimize'.",
                },
                "objective": {
                    "type": "object",
                    "description": "Optimization target {expr, direction: 'min'|'max'} for mode='optimize'.",
                },
                "max_solutions": {
                    "type": "integer",
                    "default": 5,
                    "description": "Max models to return when mode='enumerate' (1..50).",
                },
                "raw_input": {
                    "type": "string",
                    "description": "Raw SMT-LIB2 or DIMACS CNF text when format != 'dsl'.",
                },
                "format": {
                    "type": "string",
                    "enum": ["dsl", "smtlib2", "dimacs"],
                    "default": "dsl",
                    "description": "Input format: structured 'dsl' (default), 'smtlib2', or 'dimacs'.",
                },
                "timeout_sec": {
                    "type": "number",
                    "default": 15.0,
                    "description": "Wall-clock timeout in seconds.",
                },
            },
        },
    },
})

TOOL_SCHEMAS.append({
    "type": "function",
    "function": {
        "name": "solve_plan",
        "description": (
            "CDCL/SMT bounded planner & safety verifier: find shortest valid action plan or safety violation."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "state_vars": {
                    "type": "array",
                    "description": "State variable specs: [{name, type: bool|int|enum, min?, max?, values?}].",
                },
                "init": {
                    "type": "object",
                    "description": "Initial state dict {var: value} or list of step-0 constraint strings.",
                },
                "actions": {
                    "type": "array",
                    "description": "Actions [{name, pre?: str|list, eff: {var: expr}}]; unchanged vars keep values automatically.",
                },
                "goal": {
                    "type": "string",
                    "description": "Goal condition (mode='reach') or bad-state trigger (mode='verify_safety').",
                },
                "invariants": {
                    "type": "array",
                    "description": "Global safety invariants checked across steps.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["reach", "verify_safety"],
                    "default": "reach",
                    "description": "Mode: 'reach' (shortest plan to goal) or 'verify_safety' (bounded counterexample search).",
                },
                "max_steps": {
                    "type": "integer",
                    "default": 12,
                    "description": "Maximum planning/BMC horizon (0..30).",
                },
                "allow_parallel": {
                    "type": "boolean",
                    "default": False,
                    "description": "Allow multiple non-conflicting actions per step.",
                },
                "timeout_sec": {
                    "type": "number",
                    "default": 15.0,
                    "description": "Total wall-clock timeout in seconds.",
                },
            },
            "required": ["state_vars", "init", "actions"],
        },
    },
})


def _group_of(tool_name: str) -> str:
    from argent.tools import group_of          # tools/__init__ imports this module

    return group_of(tool_name)


def _gateway_schema(closed: list) -> dict:
    from argent.tools import TOOL_GROUPS
    from src.agent.plan_mode import hides

    disabled = _effective_disabled_tools()
    listing_parts = []
    for g in closed:
        visible = sorted(
            t for t in TOOL_GROUPS.get(g, ())
            if t not in disabled and not hides(t)
        )
        if visible:
            listing_parts.append(f"{g}: {', '.join(visible)}")
    listing = "; ".join(listing_parts)
    return {
        "type": "function",
        "function": {
            "name": "load_tools",
            "description": (
                "Open a group of tools whose schemas are NOT in context yet. "
                f"Available — {listing}. Call once, then use them next step."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "group": {
                        "type": "string",
                        "enum": list(closed),
                        "description": "The group to open.",
                    }
                },
                "required": ["group"],
            },
        },
    }


def _apply_gateway(schemas: list) -> list:
    """Hide the late groups behind one `load_tools` line.

    Tier slimming (which tools a weak model may choose) is a different question and
    lives in `argent/tool_profiles.py`. A tool whose group is unknown is never
    hidden by accident.
    """
    keep: list = []
    closed: list = []
    orch_open = False
    try:
        from argent.config import get_orchestrator_enabled
        orch_open = get_orchestrator_enabled()
    except Exception:
        pass
    for schema in schemas:
        group = _group_of(schema["function"]["name"])
        if group == "" or group in CORE_GROUPS or group in _OPEN_GROUPS or (orch_open and group == "agents"):
            keep.append(schema)
        elif group in LATE_GROUPS:
            if group not in closed:
                closed.append(group)
        else:
            keep.append(schema)
    # The static gateway schema is in the registry; here it is either replaced by one
    # listing only what is still closed, or dropped when everything is open.
    keep = [s for s in keep if s["function"]["name"] != "load_tools"]
    if closed:
        keep.append(_gateway_schema(closed))
    return keep
