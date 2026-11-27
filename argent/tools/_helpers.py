import difflib
import os
import py_compile
import re
import subprocess
from pathlib import Path

from rich.panel import Panel
from rich.syntax import Syntax

import argent.config as config
from argent.logger import get_logger
from argent.ui import console
from src.agent.shell import run_text


def get_hooks_dir() -> str:
    return config.get_hooks_dir()

log = get_logger("tools")

def _resolve_path(file_path: str) -> Path:
    """Resolve a path against the working directory.

    This used to fall back to a configured Obsidian vault when the file did not
    exist locally — the last living piece of an integration whose tools and
    /obsidian command were both removed. Every file tool runs through here,
    delete_file included, so a relative name absent from the project but present
    in the vault silently retargeted the operation into an unrelated directory
    tree. Removed with the rest of the feature.
    """
    # Windows' path APIs stop at a NUL byte, and Path(...).resolve() follows them:
    # "bad\x00dir" becomes ".../bad". create_directory then made that other folder
    # and answered "Successfully created directory 'bad\x00dir'" — a directory that
    # was never asked for, reported as the one that was. Refuse the path instead.
    if "\x00" in str(file_path):
        raise ValueError("the path contains a NUL byte")
    return Path(file_path).expanduser().resolve()

def _is_inside_dir(child_path: str, parent_dir: str) -> bool:
    """True if child_path is strictly inside parent_dir."""
    try:
        c = Path(child_path).resolve()
        p = Path(parent_dir).resolve()
        return c.is_relative_to(p)
    except Exception:
        return False


def _is_plugin_path_restricted(file_path: str) -> str | None:
    """Checks if the path is inside the plugins directory and returns an error if restricted.

    Restricted for small/tiny models to prevent broken partial edits.
    For medium/large/cloud models, direct edits are allowed (and automatically reloaded).
    """
    try:
        hooks_dir = get_hooks_dir()
        if _is_inside_dir(file_path, hooks_dir):
            basename = os.path.basename(file_path)
            if not basename.endswith('.py'):
                # Non-Python files (like .md, .txt) should not go in plugins/
                cwd = os.getcwd()
                return (
                    f"Error: The 'plugins/' directory is for Python plugins only. "
                    f"For documents and notes, write to the current project directory instead. "
                    f"Example: use file_path='{basename}' or file_path='{cwd}/{basename}'."
                )

            # Check model category
            from argent.config import get_current_model, get_model_size_category, is_moe_model
            current_model = get_current_model()
            if is_moe_model(current_model):
                return None
            category = get_model_size_category(current_model)
            if category in ("tiny", "small"):
                return (
                    f"Error: Direct modification of files in the plugins directory is restricted for {category} models."
                )
    except Exception:
        pass
    return None


def _maybe_reload_plugin(file_path: str) -> None:
    """If file_path is inside plugins/, reload plugins in hook_manager."""
    try:
        hooks_dir = get_hooks_dir()
        if _is_inside_dir(file_path, hooks_dir) and str(file_path).endswith('.py'):
            from argent.hook_manager import hook_manager
            hook_manager.reload_plugins()
            log.info("Auto-reloaded plugins after modifying %s", file_path)
    except Exception as e:
        log.warning("Failed to auto-reload plugin %s: %s", file_path, e)




def _is_unity_meta_restricted(file_path: str) -> str | None:
    """Refuse edits to Unity .meta files — Unity generates and manages them, and
    hand-editing corrupts asset GUIDs/import settings."""
    if str(file_path).strip().lower().endswith(".meta"):
        return (
            "Error: Refusing to modify a Unity .meta file. Unity generates and manages "
            ".meta files automatically; editing them by hand corrupts asset GUIDs and "
            "import settings. Edit the asset itself (the .cs/.prefab/.asset), not its .meta — "
            "Unity will regenerate the .meta on its own."
        )
    return None


def _is_unity_project_file(file_path: str) -> bool:
    """True when a file lives inside a Unity project. Unity generates a .meta for
    every asset and keeps scripts under an Assets/ folder — either is a reliable,
    cheap signal."""
    try:
        if os.path.exists(str(file_path) + ".meta"):
            return True
        parts = {p.lower() for p in Path(file_path).resolve().parts}
        return "assets" in parts
    except Exception:
        return False


def _unity_project_root(file_path) -> Path | None:
    """Nearest ancestor that looks like a Unity project root — one holding BOTH
    an Assets/ and a ProjectSettings/ folder. Returns the root Path or None."""
    try:
        for anc in Path(str(file_path)).resolve().parents:
            if (anc / "Assets").is_dir() and (anc / "ProjectSettings").is_dir():
                return anc
    except Exception:
        pass
    return None


# Unity only imports assets living under <project>/Assets or <project>/Packages.
_UNITY_IMPORTED_EXTS = (".cs", ".shader", ".asmdef", ".compute")


def _unity_script_placement_error(file_path) -> str | None:
    """Refuse to CREATE a Unity script where the editor will never see it.

    A .cs (or .shader/.asmdef) written anywhere inside a Unity project but
    OUTSIDE Assets/ (and Packages/) exists on disk yet is invisible in Unity —
    even after Reimport All — because Unity's importer only scans those roots.
    That is exactly the "file is there in Explorer but not in Unity" trap.
    """
    fp = str(file_path)
    if not fp.lower().endswith(_UNITY_IMPORTED_EXTS):
        return None
    root = _unity_project_root(fp)
    if root is None:
        return None
    try:
        resolved = Path(fp).resolve()
        if (resolved.is_relative_to((root / "Assets").resolve())
                or resolved.is_relative_to((root / "Packages").resolve())):
            return None
    except Exception:
        return None
    suggested = root / "Assets" / "Scripts" / Path(fp).name
    return (
        f"Error: '{fp}' is inside a Unity project ({root}) but OUTSIDE the Assets/ "
        f"folder, so Unity will NEVER import or show this script — even after "
        f"Reimport All. Unity only compiles C# under <project>/Assets or "
        f"<project>/Packages. Write it under Assets/ instead, for example "
        f"'{suggested}'."
    )


def _validate_code_syntax(file_path: str) -> str | None:
    """Quietly checks if the written Python, C#, JS, TS, or JSON file has syntax errors.
    Returns the error string if failed, or None if passed.

    Only the diagnosis: the caller knows whether the change was kept, reverted or never written, so the caller says what to
    do next (advice from here once told the model to patch a file that had just been deleted)."""
    if not file_path:
        return None
    file_path = str(file_path).strip()
    lower_path = file_path.lower()
    
    if lower_path.endswith('.py'):
        try:
            py_compile.compile(file_path, doraise=True)
            try:
                import sys
                # Check for critical syntax/parse errors (E999, F822, F831) rather than F821 (undefined name)
                # to allow multi-file and multi-step refactoring without premature aborts.
                result = run_text([sys.executable, "-m", "flake8", "--select=E999,F822,F831", file_path], capture_output=True, timeout=5)
                if result.returncode != 0 and result.stdout.strip():
                    return f"Syntax is correct, but CRITICAL LINTER ERRORS DETECTED:\n{result.stdout.strip()}"
            except Exception:
                pass 
            return None
        except py_compile.PyCompileError as e:
            return f"SyntaxError in your Python code:\n{e.msg}"
        except Exception as e:
            return f"Validation Error: {e}"
            
    if lower_path.endswith('.cs'):
        # Unity compiles via its own pipeline; a plain `dotnet build` on a
        # Unity-generated .csproj is slow AND resolves Unity assemblies wrongly,
        # producing false compiler errors that would revert a valid edit. Skip
        # the build for anything inside a Unity project (fast + no false revert).
        if _is_unity_project_file(file_path):
            return None
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
                if "UnityEngine" in content or "UnityEditor" in content:
                    return None  # Skip standard dotnet build for Unity files to prevent false MSBuild reference errors
        except Exception:
            pass

        path_obj = Path(file_path).resolve()
        csproj_file = None
        for p in path_obj.parents:
            cs_files = list(p.glob("*.csproj"))
            if cs_files:
                csproj_file = cs_files[0]
                break
                
        if csproj_file:
            try:
                result = run_text(["dotnet", "build", str(csproj_file), "-v", "q", "/nologo"], capture_output=True, timeout=15)
                if result.returncode != 0:
                    file_basename = Path(file_path).name
                    syntax_errors = []
                    for ln in (result.stdout or "").splitlines():
                        if file_basename in ln:
                            # Filter for syntax errors (CS1001-CS1099, CS1513, CS1514, CS1519, CS1525)
                            if re.search(r"error CS(10\d{2}|1513|1514|1519|1525)\b", ln):
                                syntax_errors.append(ln)
                    if syntax_errors:
                        return "C# Syntax Error:\n" + "\n".join(syntax_errors)
            except subprocess.TimeoutExpired:
                pass
            except Exception:
                pass
                
    if lower_path.endswith('.json'):
        try:
            import json

            from argent.text_codec import read_text
            json.loads(read_text(file_path)[0])     # whatever encoding the file is in (a UTF-16 JSON is valid)
            return None
        except Exception as e:
            return f"JSON Syntax Error in your file:\n{e}"

    if lower_path.endswith(('.js', '.jsx')):
        try:
            result = run_text(["node", "--check", file_path], capture_output=True, timeout=5, shell=(os.name == 'nt'))
            if result.returncode != 0:
                return f"JavaScript Syntax Error:\n{result.stderr or result.stdout}"
        except Exception as e:
            pass

    if lower_path.endswith(('.ts', '.tsx')):
        try:
            # Find the nearest tsconfig.json for proper project context
            path_obj = Path(file_path).resolve()
            tsconfig_dir = None
            for p in path_obj.parents:
                if (p / "tsconfig.json").exists():
                    tsconfig_dir = p
                    break

            if tsconfig_dir is None:
                return None  # No project config — can't validate meaningfully

            import json as _json
            rel_path = os.path.relpath(file_path, tsconfig_dir).replace("\\", "/")
            temp_config = {
                "extends": "./tsconfig.json",
                "include": [rel_path],
                "compilerOptions": {
                    "noEmit": True,
                    "skipLibCheck": True,
                    "strict": False,
                    "noUnusedLocals": False,
                    "noUnusedParameters": False,
                    "noImplicitAny": False,
                    "noImplicitReturns": False,
                    "noFallthroughCasesInSwitch": False,
                    "allowUnreachableCode": True,
                    "allowUnusedLabels": True,
                }
            }

            temp_tsconfig = tsconfig_dir / ".tsconfig.argent-check.json"
            try:
                with open(temp_tsconfig, "w", encoding="utf-8") as f:
                    _json.dump(temp_config, f)

                # --no-install: without it npx offers to DOWNLOAD tsc and waits for
                # "Ok to proceed? (y)" on a captured pipe nobody can see or answer.
                # Validation must never install anything, and a project without a
                # local tsc simply goes unchecked rather than blocking an edit.
                result = run_text(
                    ["npx", "--no-install", "tsc", "--project", str(temp_tsconfig)],
                    capture_output=True, timeout=20, shell=(os.name == 'nt')
                )
                if result.returncode != 0:
                    err_out = result.stderr or result.stdout
                    file_basename = Path(file_path).name
                    # Only catch actual SYNTAX / parse grammar errors (TS1000-TS1999).
                    # Semantic type mismatches (TS2xxx), unused locals/params (TS6xxx),
                    # and unresolved cross-file references during multi-file refactoring
                    # must NOT revert the file and deadlock the agent.
                    syntax_errors = []
                    for ln in err_out.splitlines():
                        if "error TS" in ln and (file_basename in ln or rel_path in ln):
                            if re.search(r"error TS(1\d{3})\b", ln):
                                syntax_errors.append(ln)
                    if syntax_errors:
                        return (
                            "TypeScript Syntax Error:\n"
                            + "\n".join(syntax_errors)
                        )
            finally:
                try:
                    temp_tsconfig.unlink(missing_ok=True)
                except Exception:
                    pass
        except Exception:
            pass

    return None

_CS_TYPE_RE = None
_CS_METHOD_RE = None
_CS_METHOD_SKIP = {
    "return", "if", "for", "while", "switch", "using", "new", "throw", "else",
    "catch", "lock", "fixed", "foreach", "do", "yield", "await", "in", "is", "as",
}


def _csharp_outline(source: str) -> list:
    """Best-effort structural outline for a C# file (regex, no compiler).

    Unity scripts are routinely >500 lines; without this the model must read the
    whole file just to locate a method. Catches class/struct/interface/enum and
    method declarations with line numbers — conservative, so it may miss exotic
    forms but avoids flooding the outline with false positives.
    """
    import re
    global _CS_TYPE_RE, _CS_METHOD_RE
    if _CS_TYPE_RE is None:
        _CS_TYPE_RE = re.compile(
            r"^\s*(?:\[[^\]]*\]\s*)*"
            r"(?:(?:public|private|protected|internal|static|sealed|abstract|partial|readonly)\s+)*"
            r"\b(class|struct|interface|enum)\s+([A-Za-z_]\w*)"
        )
        # <returnType> <name>( ... ) then a body opener ({, =>) or line end.
        _CS_METHOD_RE = re.compile(
            r"^\s*(?:\[[^\]]*\]\s*)*"
            r"(?:(?:public|private|protected|internal|static|virtual|override|async|"
            r"sealed|abstract|extern|unsafe|new|partial)\s+)*"
            r"([\w<>\[\],\.\?]+)\s+([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:\{|=>|$)"
        )
    out = []
    for i, line in enumerate(source.splitlines(), 1):
        m = _CS_TYPE_RE.match(line)
        if m:
            out.append(f"{m.group(1)} {m.group(2)} (line {i})")
            continue
        mm = _CS_METHOD_RE.match(line)
        if mm and mm.group(1) not in _CS_METHOD_SKIP:
            out.append(f"    {mm.group(1)} {mm.group(2)}(...) (line {i})")
    return out


_OUTLINE_CODE_EXTS = frozenset({
    ".py", ".pyw", ".pyi",
    ".cs",
    ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx",
    ".js", ".jsx", ".mjs", ".cjs",
    ".ts", ".tsx", ".mts", ".cts",
    ".rs",
    ".go",
    ".java", ".kt", ".kts",
    ".md", ".mdx", ".markdown",
    ".json", ".toml", ".yaml", ".yml",
})

_C_STYLE_SKIP = _CS_METHOD_SKIP | {
    "case", "default", "sizeof", "alignof", "typeof", "decltype",
    "delete", "co_await", "co_return", "co_yield", "static_assert",
}


def _strip_block_comments_lines(lines: list[str]) -> list[tuple[int, str]]:
    """Return (1-based lineno, code_without_block_or_line_comments) for C-style sources."""
    import re
    cleaned: list[tuple[int, str]] = []
    in_block = False
    for idx, raw in enumerate(lines, 1):
        line = raw
        if in_block:
            end = line.find("*/")
            if end == -1:
                cleaned.append((idx, ""))
                continue
            line = line[end + 2:]
            in_block = False
        while "/*" in line:
            start = line.find("/*")
            end = line.find("*/", start + 2)
            if end == -1:
                line = line[:start]
                in_block = True
                break
            line = line[:start] + " " + line[end + 2:]
        line = re.sub(r"//.*$", "", line)
        cleaned.append((idx, line))
    return cleaned


def _cpp_outline(source: str) -> list[str]:
    import re
    type_re = re.compile(
        r"^\s*(?:template\s*<[^>]*>\s*)?"
        r"(?:typedef\s+)?\b(namespace|class|struct|enum(?:\s+class)?|union)\s+"
        r"([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)"
    )
    func_re = re.compile(
        r"^\s*(?:template\s*<[^>]*>\s*)?"
        r"(?:(?:inline|static|virtual|explicit|constexpr|consteval|extern|friend|override|final|__forceinline)\s+)*"
        r"([A-Za-z_~][\w:<>\s\*&\[\]]*?)\s+"
        r"([A-Za-z_~][\w:~]*)\s*\([^;]*\)"
        r"(?:\s*(?:const|noexcept|override|final|->\s*[\w:<>\*&]+))*\s*(?:\{|$)"
    )
    out: list[str] = []
    for idx, line in _strip_block_comments_lines(source.splitlines()):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = type_re.match(line)
        if m:
            out.append(f"{m.group(1)} {m.group(2)} (line {idx})")
            continue
        mm = func_re.match(line)
        if mm:
            ret_head = mm.group(1).strip().split()[0] if mm.group(1).strip() else ""
            name = mm.group(2)
            if ret_head in _C_STYLE_SKIP or name in _C_STYLE_SKIP:
                continue
            indent = "    " if line.startswith((" ", "\t")) and "::" not in name else ""
            out.append(f"{indent}{name}(...) (line {idx})")
    return out


def _js_ts_outline(source: str) -> list[str]:
    import re
    decl_re = re.compile(
        r"^\s*(?:export\s+(?:default\s+)?)?(?:declare\s+|abstract\s+)?"
        r"\b(class|interface|type|enum)\s+([A-Za-z_$][\w$]*)"
    )
    fn_re = re.compile(
        r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*\("
    )
    const_fn_re = re.compile(
        r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
        r"(?:async\s+)?(?:function\b|\([^)]*\)\s*=>|[A-Za-z_$][\w$]*\s*=>)"
    )
    method_re = re.compile(
        r"^\s+(?:(?:public|private|protected|static|async|readonly|override|get|set)\s+)*"
        r"([A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*\([^;]*\)\s*(?::\s*[^\{=]+)?\{"
    )
    out: list[str] = []
    for idx, line in _strip_block_comments_lines(source.splitlines()):
        if not line.strip():
            continue
        if m := decl_re.match(line):
            out.append(f"{m.group(1)} {m.group(2)} (line {idx})")
        elif m := fn_re.match(line):
            out.append(f"function {m.group(1)}(...) (line {idx})")
        elif m := const_fn_re.match(line):
            out.append(f"const {m.group(1)}(...) (line {idx})")
        elif m := method_re.match(line):
            name = m.group(1)
            if name not in _C_STYLE_SKIP:
                out.append(f"    {name}(...) (line {idx})")
    return out


def _rust_outline(source: str) -> list[str]:
    import re
    item_re = re.compile(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?"
        r"\b(mod|struct|enum|trait|impl(?:<[^>]*>)?)\s+([^\s\{;]+(?:\s+for\s+[^\s\{]+)?)"
    )
    fn_re = re.compile(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+\"[^\"]+\"\s+)?"
        r"\bfn\s+([A-Za-z_]\w*)"
    )
    macro_re = re.compile(r"^\s*macro_rules!\s+([A-Za-z_]\w*)")
    out: list[str] = []
    for idx, line in _strip_block_comments_lines(source.splitlines()):
        if not line.strip():
            continue
        if m := item_re.match(line):
            out.append(f"{m.group(1)} {m.group(2)} (line {idx})")
        elif m := fn_re.match(line):
            indent = "    " if line.startswith((" ", "\t")) else ""
            out.append(f"{indent}fn {m.group(1)}(...) (line {idx})")
        elif m := macro_re.match(line):
            out.append(f"macro_rules! {m.group(1)} (line {idx})")
    return out


def _go_outline(source: str) -> list[str]:
    import re
    type_re = re.compile(r"^\s*type\s+([A-Za-z_]\w*)\s+(struct|interface)\b")
    func_re = re.compile(r"^\s*func\s+(?:\(([^)]+)\)\s*)?([A-Za-z_]\w*)\s*\(")
    out: list[str] = []
    for idx, line in _strip_block_comments_lines(source.splitlines()):
        if m := type_re.match(line):
            out.append(f"type {m.group(1)} {m.group(2)} (line {idx})")
        elif m := func_re.match(line):
            recv = f"({m.group(1)}) " if m.group(1) else ""
            out.append(f"func {recv}{m.group(2)}(...) (line {idx})")
    return out


def _java_kt_outline(source: str) -> list[str]:
    import re
    type_re = re.compile(
        r"^\s*(?:(?:public|private|protected|internal|abstract|final|sealed|open|data|enum|static)\s+)*"
        r"\b(class|interface|enum|record|object)\s+([A-Za-z_]\w*)"
    )
    kt_fun_re = re.compile(
        r"^\s*(?:(?:public|private|protected|internal|override|suspend|inline|open|final)\s+)*"
        r"\bfun\s+(?:<[^>]*>\s*)?([A-Za-z_]\w*)\s*\("
    )
    java_method_re = re.compile(
        r"^\s+(?:(?:public|private|protected|static|final|synchronized|abstract|native|default)\s+)*"
        r"([\w<>\[\],\.\?]+)\s+([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:throws\s+[\w,\s]+)?\{"
    )
    out: list[str] = []
    for idx, line in _strip_block_comments_lines(source.splitlines()):
        if m := type_re.match(line):
            out.append(f"{m.group(1)} {m.group(2)} (line {idx})")
        elif m := kt_fun_re.match(line):
            indent = "    " if line.startswith((" ", "\t")) else ""
            out.append(f"{indent}fun {m.group(1)}(...) (line {idx})")
        elif m := java_method_re.match(line):
            if m.group(1) not in _C_STYLE_SKIP and m.group(2) not in _C_STYLE_SKIP:
                out.append(f"    {m.group(1)} {m.group(2)}(...) (line {idx})")
    return out


def _markdown_outline(source: str) -> list[str]:
    import re
    heading_re = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
    out: list[str] = []
    in_fence = False
    for idx, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if m := heading_re.match(line):
            indent = "  " * (len(m.group(1)) - 1)
            out.append(f"{indent}{m.group(1)} {m.group(2)} (line {idx})")
    return out


def _structured_config_outline(source: str, suffix: str) -> list[str]:
    import re
    out: list[str] = []
    if suffix == ".json":
        for idx, line in enumerate(source.splitlines(), 1):
            if m := re.match(r'^  "([^"]+)"\s*:', line):
                out.append(f"{m.group(1)} (line {idx})")
    elif suffix == ".toml":
        for idx, line in enumerate(source.splitlines(), 1):
            if m := re.match(r"^\s*(\[\[?[^\]]+\]\]?)\s*(?:#.*)?$", line):
                out.append(f"{m.group(1)} (line {idx})")
    elif suffix in (".yaml", ".yml"):
        for idx, line in enumerate(source.splitlines(), 1):
            if m := re.match(r"^([A-Za-z0-9_.\-]+)\s*:(?:\s|$)", line):
                out.append(f"{m.group(1)} (line {idx})")
    return out


def _generic_outline(source: str, suffix: str) -> list[str]:
    """Return structural outline lines for supported non-Python/non-C# files."""
    ext = suffix.lower()
    if ext in (".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx"):
        return _cpp_outline(source)
    if ext in (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts"):
        return _js_ts_outline(source)
    if ext == ".rs":
        return _rust_outline(source)
    if ext == ".go":
        return _go_outline(source)
    if ext in (".java", ".kt", ".kts"):
        return _java_kt_outline(source)
    if ext in (".md", ".mdx", ".markdown"):
        return _markdown_outline(source)
    if ext in (".json", ".toml", ".yaml", ".yml"):
        return _structured_config_outline(source, ext)
    return []


def _maybe_unescape_content(text: str) -> str:
    r"""Undo leaked JSON double-escaping (\n, \t, \\) — but ONLY when unambiguous.

    A small model sometimes emits file content with the escaping still literal,
    so the whole payload arrives as one physical line: "line1\nline2". But real
    source code legitimately contains a literal \n inside a string
    (Debug.Log("a\nb"), a regex like "\d+"), and rewriting THAT corrupts the
    file — which the C# validator does NOT catch, so the corruption reaches disk.
    The reliable fingerprint of a leaked-escaping payload is: NO real line breaks
    yet literal \n / \t markers present. If real newlines already exist the
    content is decoded — leave every literal \n untouched.

    Auto-detect: after unescaping, if any resulting line has an odd number of
    unescaped quotes, the \n markers are likely literal code inside a string
    (e.g. print("a\nb")), not leaked JSON escaping — leave them alone.
    """
    if not text or "\n" in text or "\r" in text:
        return text
    if "\\n" in text or "\\t" in text:
        candidate = text.replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\")
        # Auto-detect: if unescaping would split a string literal across lines
        # (any resulting line has an odd number of unescaped quotes), the \n
        # markers are literal code, not leaked JSON escaping — leave them alone.
        for line in candidate.splitlines():
            # Comments and docstrings often contain English apostrophes (don't, it's)
            # which are not unclosed string literal delimiters.
            stripped = line.strip()
            if stripped.startswith(("#", "//", "/*", "*", "--", ";")):
                continue
            quotes = 0
            i = 0
            while i < len(line):
                if line[i] == '\\' and i + 1 < len(line):
                    i += 2
                    continue
                if line[i] == '"':
                    quotes += 1
                elif line[i] == "'":
                    prev_char = line[i - 1] if i > 0 else " "
                    next_char = line[i + 1] if i + 1 < len(line) else " "
                    if not (prev_char.isalpha() and next_char.isalpha()):
                        quotes += 1
                i += 1
            if quotes % 2 != 0:
                return text
        return candidate
    return text


_LINE_NUMBER_PREFIX = None


def _strip_read_line_numbers(text: str) -> str:
    """Drop the gutter read_file adds, when the model has pasted it back.

    read_file returns "  412\\tcode" so the model can cite a line without
    counting. The predictable cost is that it then quotes those lines verbatim
    as an edit target, which matches nothing in the file — and the failure
    reads as "the text isn't there", sending the model off to re-read.

    Three signals together, because any one of them alone has a false positive
    that costs real data. "1\\tAlice\\n2\\tBob" is a tab-separated table, not a
    gutter, and stripping it would silently mangle the file:

      * every non-blank line carries a number and a tab;
      * the numbers run consecutively;
      * the column is right-aligned — at least one line has padding before its
        digits, which read_file emits and a hand-written table does not.
    """
    global _LINE_NUMBER_PREFIX
    if not text or "\t" not in text:
        return text
    if _LINE_NUMBER_PREFIX is None:
        import re
        _LINE_NUMBER_PREFIX = re.compile(r"^(\s{0,8})(\d+)\t")

    # A blank source line still gets a number ("    2\t"), so only a genuinely
    # empty string — the tail left by a trailing newline — is skipped here.
    lines = text.split("\n")
    matches = [_LINE_NUMBER_PREFIX.match(ln) for ln in lines if ln != ""]
    if len(matches) < 2 or not all(matches):
        return text

    numbers = [int(m.group(2)) for m in matches]
    if any(b - a != 1 for a, b in zip(numbers, numbers[1:])):
        return text
    if not any(m.group(1) for m in matches):
        return text

    return "\n".join(_LINE_NUMBER_PREFIX.sub("", ln) if ln != "" else ln
                     for ln in lines)


def _changed_region_preview(new_content: str, start_line: int, new_line_count: int,
                            context: int = 3, max_lines: int = 30) -> str:
    """Numbered excerpt of the just-edited region so the model can verify the
    result WITHOUT a follow-up read_file. start_line is 0-indexed; the changed
    span is marked with an arrow."""
    lines = new_content.splitlines()
    if not lines:
        return ""
    span = max(1, new_line_count)
    start_line = max(0, min(start_line, len(lines) - 1))
    lo = max(0, start_line - context)
    hi = min(len(lines), start_line + span + context)
    truncated = False
    if hi - lo > max_lines:
        hi = lo + max_lines
        truncated = True
    width = len(str(hi))
    out = []
    for i in range(lo, hi):
        marker = "→" if start_line <= i < start_line + span else " "
        out.append(f"{marker} {str(i + 1).rjust(width)} | {lines[i]}")
    if truncated:
        out.append("    … (region truncated)")
    return "\n".join(out)


# GUI side-channel: every rendered diff is also queued as plain text; the
# agent drains this after each tool call and forwards {"type": "diff"} chunks
# (the terminal already got its Rich panel directly from _print_diff).
# Bounded so a consumer that never drains can't grow it without limit.
_PENDING_DIFFS: list = []
_PENDING_DIFFS_MAX = 20


def drain_diff_events() -> list:
    """Take (and clear) the diffs produced by file editors since the last drain."""
    out = _PENDING_DIFFS[:]
    _PENDING_DIFFS.clear()
    return out


def _print_diff(old_text, new_text, filename):
    """Show a beautiful unified diff in the console."""
    diff = list(difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}"
    ))
    if diff:
        diff_str = "".join(diff)
        if len(_PENDING_DIFFS) < _PENDING_DIFFS_MAX:
            _PENDING_DIFFS.append({"file": str(filename), "diff": diff_str})
        # The TUI draws this diff itself from the queued event (its own card with
        # colours and counts), so printing the Rich panel as well showed every edit
        # twice: a "Changes in …" block and then the card. The plain REPL has no
        # such card, and there the panel is the only thing the person sees.
        import os as _os

        if _os.environ.get("ARGENT_TUI") != "1":
            syntax = Syntax(diff_str, "diff", theme="monokai", background_color="default")
            console.print(Panel(syntax, title=f"Changes in {filename}", border_style="green"))

def _shift_indent(text: str, old_indent: str, new_indent: str) -> str:
    """Re-base the indentation of a block: every line carrying old_indent gets
    it swapped for new_indent; relative depth inside the block is preserved.
    Lines that don't carry old_indent are left untouched."""
    if old_indent == new_indent:
        return text
    out = []
    for line in text.splitlines():
        if not line.strip():
            out.append("")
        elif line.startswith(old_indent):
            out.append(new_indent + line[len(old_indent):])
        else:
            out.append(line)
    return "\n".join(out)


def _build_match_hint(target_text: str, content: str) -> str:
    """Build a helpful hint when target text is not found, showing the closest match."""
    lines = target_text.strip().split('\n')
    if not lines:
        return ""
    first_line = lines[0].strip()
    if not first_line or len(first_line) <= 3:
        return ""
    
    idx = content.find(first_line)
    if idx != -1:
        line_start = content.rfind('\n', 0, idx)
        start_idx = 0 if line_start == -1 else line_start + 1
        end_idx = min(len(content), idx + len(first_line) + 300)
        actual_snippet = content[start_idx:end_idx]
        return f"\n\nHint: We found a partial match for your target_text. Here is the EXACT text from the file (including whitespaces/newlines):\n```\n{actual_snippet}\n```\nCopy the exact text from this snippet for your target_text."
    
    content_lines = content.split('\n')
    start_snippet = target_text[:30].strip()
    for i, line in enumerate(content_lines):
        if start_snippet in line:
            context = '\n'.join(content_lines[max(0, i-2):min(len(content_lines), i+10)])
            return f"\n\nHINT: Found something similar around line {i+1}:\n```\n{context}\n```\nMake sure your `target_text` has the EXACT spacing and indentation shown in this snippet."
    
    return ""
