"""serve/py_sandbox.py - Hardened rootless Python sandbox for `-deep` Tool-Integrated Reasoning (`run_python`).

Security layers (defense-in-depth):
  1. Rootless Linux namespace isolation via `bwrap` (`--unshare-all --die-with-parent --new-session --clearenv`):
     - No network namespace (blocks host loopback `:18000`, `:3790`, `:22`, and all external traffic).
     - No `/home`, no `/etc/passwd`, no host `/tmp` (only minimal read-only `/usr`, `/lib`, `/lib64`, `/bin` + ephemeral `--tmpfs /tmp`).
     - Fixed `cwd=/tmp` and minimal clean env (`PATH=/usr/bin:/bin`, no `HOME`, no tokens/secrets).
  2. Fallback on hosts without `bwrap`: `unshare -rn` (when available) + ephemeral tempdir + clean `env` (`env -i` equivalent).
  3. In-process `resource.setrlimit` caps before executing untrusted code:
     - `RLIMIT_CPU` (default 5s CPU time), `RLIMIT_AS` (256 MiB), `RLIMIT_FSIZE` (1 MiB),
       `RLIMIT_NOFILE` (32), `RLIMIT_NPROC` (32, blocks fork bombs), `os.umask(0o077)`.
  4. `stdin=DEVNULL`, strict wall-clock timeout, and hard stdout/stderr output cap.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

DEFAULT_CPU_LIMIT_S = 5
DEFAULT_WALL_TIMEOUT_S = 6.5
DEFAULT_MEM_LIMIT_MB = 256
DEFAULT_NPROC_LIMIT = 32
DEFAULT_NOFILE_LIMIT = 32
DEFAULT_FSIZE_LIMIT_BYTES = 1024 * 1024
DEFAULT_MAX_OUTPUT_CHARS = 2500

RUN_PYTHON_TOOL = {
    "name": "run_python",
    "description": (
        "Execute Python 3 code in an isolated math/logic sandbox (stdlib: math, fractions, decimal, "
        "statistics, itertools, cmath, collections, re, json) and return stdout plus the final expression value. "
        "Use this to verify calculations, algebra, finance, probabilities, unit conversions, and logic."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python 3 code to execute."},
        },
        "required": ["code"],
    },
}

_RUNNER_SCRIPT = r"""
import ast, contextlib, io, os, sys
try:
    import resource
except ImportError:
    resource = None

os.umask(0o077)
cpu_s = int(os.environ.get("_SB_CPU", "5"))
mem_b = int(os.environ.get("_SB_MEM", str(256 * 1024 * 1024)))
nproc = int(os.environ.get("_SB_NPROC", "32"))
nofile = int(os.environ.get("_SB_NOFILE", "32"))
fsize = int(os.environ.get("_SB_FSIZE", str(1024 * 1024)))
max_out = int(os.environ.get("_SB_MAX_OUT", "2500"))
code = os.environ.pop("_SB_CODE", "")
for _k in list(os.environ.keys()):
    if _k.startswith("_SB_"):
        os.environ.pop(_k, None)

if resource is not None:
    def _cap(lim, val):
        try:
            soft, hard = resource.getrlimit(lim)
            if hard != resource.RLIM_INFINITY:
                val = min(val, hard)
            resource.setrlimit(lim, (val, val))
        except (OSError, ValueError):
            pass
    _cap(resource.RLIMIT_CPU, cpu_s)
    _cap(resource.RLIMIT_AS, mem_b)
    _cap(resource.RLIMIT_FSIZE, fsize)
    _cap(resource.RLIMIT_NOFILE, nofile)
    if hasattr(resource, "RLIMIT_NPROC"):
        _cap(resource.RLIMIT_NPROC, nproc)

import cmath, collections, decimal, fractions, functools, itertools, json, math, re, statistics

out = io.StringIO()
err = io.StringIO()
ns = {
    "__builtins__": __builtins__,
    "math": math,
    "cmath": cmath,
    "fractions": fractions,
    "decimal": decimal,
    "statistics": statistics,
    "itertools": itertools,
    "collections": collections,
    "functools": functools,
    "re": re,
    "json": json,
}
try:
    tree = ast.parse(code, mode="exec")
    last_val = None
    has_last_expr = bool(tree.body) and isinstance(tree.body[-1], ast.Expr)
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        if has_last_expr:
            body_mod = ast.Module(body=tree.body[:-1], type_ignores=[])
            expr_mod = ast.Expression(body=tree.body[-1].value)
            exec(compile(body_mod, "<sandbox>", "exec"), ns, ns)
            last_val = eval(compile(expr_mod, "<sandbox>", "eval"), ns, ns)
        else:
            exec(compile(tree, "<sandbox>", "exec"), ns, ns)
    res = out.getvalue()
    if has_last_expr and last_val is not None:
        res += ("" if (not res or res.endswith("\n")) else "\n") + repr(last_val)
    if err.getvalue():
        res += ("\n" if res else "") + "STDERR: " + err.getvalue()
    text = res.strip()
    sys.stdout.write(text[:max_out] if text else "(no output)")
except BaseException as exc:
    sys.stdout.write(f"ERROR: {type(exc).__name__}: {exc}"[:max_out])
"""

_BWRAP_OK: bool | None = None
_UNSHARE_OK: bool | None = None


def _system_python() -> str:
    """Prefer system Python under /usr/bin so bwrap never needs to bind /home."""
    for cand in ("/usr/bin/python3", "/bin/python3"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return sys.executable


def _probe_bwrap() -> bool:
    global _BWRAP_OK
    if _BWRAP_OK is not None:
        return _BWRAP_OK
    bwrap = shutil.which("bwrap")
    py = _system_python()
    if not bwrap or not py.startswith(("/usr/", "/bin/")):
        _BWRAP_OK = False
        return False
    cmd = _bwrap_prefix(bwrap) + [py, "-I", "-c", "print(1)"]
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=3)
        _BWRAP_OK = (r.returncode == 0 and r.stdout.strip() == "1")
    except Exception:
        _BWRAP_OK = False
    return _BWRAP_OK


def _probe_unshare() -> bool:
    global _UNSHARE_OK
    if _UNSHARE_OK is not None:
        return _UNSHARE_OK
    unshare = shutil.which("unshare")
    if not unshare:
        _UNSHARE_OK = False
        return False
    try:
        r = subprocess.run([unshare, "-rn", "true"], stdin=subprocess.DEVNULL, capture_output=True, timeout=3)
        _UNSHARE_OK = (r.returncode == 0)
    except Exception:
        _UNSHARE_OK = False
    return _UNSHARE_OK


def _bwrap_prefix(bwrap: str) -> list[str]:
    cmd = [
        bwrap,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
    ]
    for d in ("/usr", "/lib", "/lib64", "/bin"):
        if os.path.exists(d):
            cmd += ["--ro-bind", d, d]
    cmd += [
        "--proc", "/proc",
        "--dev", "/dev",
        "--size", "67108864",
        "--tmpfs", "/tmp",
        "--chdir", "/tmp",
    ]
    return cmd


def run_python_sandboxed(
    code: str,
    *,
    cpu_limit_s: int = DEFAULT_CPU_LIMIT_S,
    wall_timeout_s: float = DEFAULT_WALL_TIMEOUT_S,
    mem_limit_mb: int = DEFAULT_MEM_LIMIT_MB,
    nproc_limit: int = DEFAULT_NPROC_LIMIT,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> str:
    """Execute Python `code` in a rootless isolated sandbox and return capped output."""
    if not isinstance(code, str) or not code.strip():
        return "ERROR: empty code"
    if len(code) > 32768:
        return "ERROR: code exceeds 32KB limit"

    clean_env = {
        "PATH": "/usr/bin:/bin",
        "TMPDIR": "/tmp",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONSAFEPATH": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "_SB_CPU": str(int(cpu_limit_s)),
        "_SB_MEM": str(int(mem_limit_mb) * 1024 * 1024),
        "_SB_NPROC": str(int(nproc_limit)),
        "_SB_NOFILE": str(DEFAULT_NOFILE_LIMIT),
        "_SB_FSIZE": str(DEFAULT_FSIZE_LIMIT_BYTES),
        "_SB_MAX_OUT": str(int(max_output_chars)),
        "_SB_CODE": code,
    }

    if _probe_bwrap():
        bwrap = shutil.which("bwrap") or "/usr/bin/bwrap"
        py = _system_python()
        cmd = _bwrap_prefix(bwrap)
        for k, v in clean_env.items():
            cmd += ["--setenv", k, v]
        cmd += [py, "-I", "-c", _RUNNER_SCRIPT]
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=wall_timeout_s,
                env={},
            )
            return _format_proc(proc, max_output_chars)
        except subprocess.TimeoutExpired:
            return f"ERROR: Execution timed out after {wall_timeout_s:.1f}s"
        except Exception as exc:
            return f"ERROR: Sandbox launch failed: {exc}"

    # Fallback without bwrap (e.g. non-Linux or restricted CI container)
    py = sys.executable
    with tempfile.TemporaryDirectory(prefix="ik2_sb_") as td:
        clean_env["TMPDIR"] = td
        cmd = ([shutil.which("unshare") or "unshare", "-rn"] if _probe_unshare() else []) + [
            py, "-I", "-c", _RUNNER_SCRIPT
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=wall_timeout_s,
                cwd=td,
                env=clean_env,
            )
            return _format_proc(proc, max_output_chars)
        except subprocess.TimeoutExpired:
            return f"ERROR: Execution timed out after {wall_timeout_s:.1f}s"
        except Exception as exc:
            return f"ERROR: Sandbox launch failed: {exc}"


def _format_proc(proc: subprocess.CompletedProcess[str], max_output_chars: int) -> str:
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode != 0 and not out:
        if proc.returncode in (-24, 152):  # SIGXCPU
            return "ERROR: CPU time limit exceeded"
        if proc.returncode in (-9, 137):   # SIGKILL (OOM / limit)
            return "ERROR: Process killed (memory or resource limit exceeded)"
        return f"ERROR: exit {proc.returncode}" + (f": {err}" if err else "")[:max_output_chars]
    combined = out + (f"\nSTDERR: {err}" if err and "STDERR:" not in out else "")
    return (combined.strip() or "(no output)")[:max_output_chars]
