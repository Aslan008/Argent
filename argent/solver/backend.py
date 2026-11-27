"""CDCL backend discovery and execution for Argent solver tools.

Resolution order ("auto"):
1. Explicit external `sat_solver` CLI binary (`ARGENT_SOLVER_PATH`, config `solver_path`,
   bundled bin dir, PATH, or local `P = PN` checkout if present) — fast C++20 CDCL with
   strict OS subprocess timeout.
2. Compiled `physics_cdcl` Python extension module if importable in this Python runtime.
3. Built-in pure-Python CDCL (`py_cdcl.py`) — zero-dependency portable fallback that works
   out of the box on every fresh installation of Argent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence

from argent.solver.py_cdcl import solve_cnf_python


@dataclass
class BackendResult:
    status: str  # "SAT" | "UNSAT" | "UNKNOWN"
    conflicts: int = 0
    time_s: float = 0.0
    model: List[int] = field(default_factory=list)
    backend: str = ""
    error: str = ""


def _configured_solver_path() -> Optional[str]:
    env_path = os.environ.get("ARGENT_SOLVER_PATH", "").strip()
    if env_path:
        return env_path
    try:
        from argent import config as cfg
        val = cfg._get("solver_path", "")
        if isinstance(val, str) and val.strip():
            return val.strip()
    except Exception:
        pass
    return None


def _candidate_dirs() -> List[Path]:
    dirs: List[Path] = []
    cfg_path = _configured_solver_path()
    if cfg_path:
        p = Path(cfg_path).expanduser()
        dirs.append(p.parent if p.is_file() else p)

    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    dirs.extend([
        here / "bin",
        repo_root / "bin",
        repo_root / "cpp_solver" / "build" / "Release",
        repo_root / "cpp_solver" / "build",
    ])

    # Known local development location for `P = PN` (sibling of repo or under Desktop),
    # checked purely as an optional accelerator if present on disk.
    for base in (repo_root.parent, Path.home() / "Desktop"):
        dev_p_eq_pn = base / "P = PN"
        if dev_p_eq_pn.exists():
            dirs.extend([
                dev_p_eq_pn / "cpp_solver" / "build" / "Release",
                dev_p_eq_pn / "cpp_solver" / "build",
                dev_p_eq_pn,
            ])
    return dirs


def find_sat_solver_binary() -> Optional[str]:
    """Locate the native `sat_solver` CLI executable if available."""
    cfg_path = _configured_solver_path()
    if cfg_path:
        p = Path(cfg_path).expanduser()
        if p.is_file() and p.name.lower().startswith("sat_solver"):
            return str(p.resolve())

    exe_names = ("sat_solver.exe", "sat_solver") if sys.platform == "win32" else ("sat_solver", "sat_solver.exe")
    for d in _candidate_dirs():
        if not d.exists():
            continue
        for name in exe_names:
            cand = d / name
            if cand.is_file():
                return str(cand.resolve())

    which = shutil.which("sat_solver")
    return which


def find_physics_cdcl_module() -> Any:
    """Import `physics_cdcl` extension if compatible with this Python interpreter."""
    try:
        import physics_cdcl  # type: ignore
        return physics_cdcl
    except ImportError:
        pass

    for d in _candidate_dirs():
        if not d.is_dir():
            continue
        s = str(d)
        inserted = False
        if s not in sys.path:
            sys.path.insert(0, s)
            inserted = True
        try:
            import physics_cdcl  # type: ignore
            return physics_cdcl
        except ImportError:
            if inserted and s in sys.path:
                sys.path.remove(s)
    return None


def discover_backends() -> Dict[str, Any]:
    """Inspect available CDCL backends on the current machine."""
    cli_bin = find_sat_solver_binary()
    native_mod = find_physics_cdcl_module()
    return {
        "cli_binary": cli_bin,
        "native_module": getattr(native_mod, "__file__", None) if native_mod is not None else None,
        "python_fallback": True,
        "default": "cli_cdcl" if cli_bin else ("native_cdcl" if native_mod is not None else "python_cdcl"),
    }


def _solve_via_cli(
    solver_bin: str,
    num_vars: int,
    clauses: Sequence[Sequence[int]],
    threads: int,
    max_conflicts: int,
    timeout_sec: float,
) -> BackendResult:
    tmp_name = ""
    with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False, encoding="ascii") as f:
        tmp_name = f.name
        f.write(f"p cnf {num_vars} {len(clauses)}\n")
        for cl in clauses:
            f.write(" ".join(str(int(x)) for x in cl) + " 0\n")

    cmd = [
        solver_bin,
        tmp_name,
        f"--threads={max(1, int(threads))}",
        f"--conflicts={max(0, int(max_conflicts))}",
        "--model",
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_sec if timeout_sec and timeout_sec > 0 else None,
        )
        t_total = time.perf_counter() - t0
        raw_out = proc.stdout or ""
    except subprocess.TimeoutExpired:
        return BackendResult(
            status="UNKNOWN",
            conflicts=0,
            time_s=time.perf_counter() - t0,
            backend="cli_cdcl",
            error=f"sat_solver timed out after {timeout_sec}s",
        )
    except OSError as exc:
        return BackendResult(
            status="UNKNOWN",
            conflicts=0,
            time_s=time.perf_counter() - t0,
            backend="cli_cdcl",
            error=f"failed to execute sat_solver: {exc}",
        )
    finally:
        if tmp_name:
            try:
                os.remove(tmp_name)
            except OSError:
                pass

    status = "UNKNOWN"
    for line in raw_out.splitlines():
        s = line.strip()
        if s == "s SATISFIABLE":
            status = "SAT"
            break
        if s == "s UNSATISFIABLE":
            status = "UNSAT"
            break

    model = [0] * (num_vars + 1)
    if status == "SAT":
        for line in raw_out.splitlines():
            s = line.strip()
            if s.startswith("v ") or s == "v":
                for tok in s[1:].split():
                    try:
                        lit = int(tok)
                    except ValueError:
                        continue
                    if lit != 0:
                        v = abs(lit)
                        if v <= num_vars:
                            model[v] = 1 if lit > 0 else -1

    conflicts = 0
    for line in raw_out.splitlines():
        if "Conflicts:" in line:
            try:
                conflicts = int(line.split("Conflicts:", 1)[1].split()[0].strip())
            except (ValueError, IndexError):
                pass

    return BackendResult(
        status=status,
        conflicts=conflicts,
        time_s=t_total,
        model=model if status == "SAT" else [],
        backend="cli_cdcl",
    )


def _solve_via_native(
    mod: Any,
    num_vars: int,
    clauses: Sequence[Sequence[int]],
    threads: int,
    max_conflicts: int,
) -> BackendResult:
    t0 = time.perf_counter()
    res = mod.solve_cnf(
        num_vars=num_vars,
        clauses=[list(cl) for cl in clauses],
        threads=max(1, int(threads)),
        max_conflicts=max(0, int(max_conflicts)),
    )
    t_total = time.perf_counter() - t0
    return BackendResult(
        status=str(res.status).upper(),
        conflicts=int(getattr(res, "conflicts", 0)),
        time_s=t_total,
        model=list(getattr(res, "model", []) or []),
        backend="native_cdcl",
    )


def solve_cnf(
    num_vars: int,
    clauses: Sequence[Sequence[int]],
    threads: int = 4,
    max_conflicts: int = 300000,
    timeout_sec: float = 15.0,
    backend: str = "auto",
) -> BackendResult:
    """Solve a CNF formula using the best available CDCL backend."""
    choice = (backend or "auto").strip().lower()
    nv = max(int(num_vars), 1)

    if choice == "python":
        res = solve_cnf_python(nv, clauses, max_conflicts=max_conflicts, timeout_sec=timeout_sec)
        return BackendResult(res.status, res.conflicts, res.time_s, res.model, backend="python_cdcl")

    if choice == "native":
        mod = find_physics_cdcl_module()
        if mod is None:
            raise RuntimeError("Native 'physics_cdcl' Python extension is not available.")
        return _solve_via_native(mod, nv, clauses, threads, max_conflicts)

    if choice == "cli":
        cli_bin = find_sat_solver_binary()
        if not cli_bin:
            raise RuntimeError("External 'sat_solver' executable was not found.")
        return _solve_via_cli(cli_bin, nv, clauses, threads, max_conflicts, timeout_sec)

    # auto: prefer CLI sat_solver (OS timeout + C++20 speed), then native extension, then Python CDCL
    cli_bin = find_sat_solver_binary()
    if cli_bin:
        res = _solve_via_cli(cli_bin, nv, clauses, threads, max_conflicts, timeout_sec)
        if not res.error or res.error.startswith("sat_solver timed out"):
            return res

    mod = find_physics_cdcl_module()
    if mod is not None:
        return _solve_via_native(mod, nv, clauses, threads, max_conflicts)

    res_py = solve_cnf_python(nv, clauses, max_conflicts=max_conflicts, timeout_sec=timeout_sec)
    return BackendResult(res_py.status, res_py.conflicts, res_py.time_s, res_py.model, backend="python_cdcl")
