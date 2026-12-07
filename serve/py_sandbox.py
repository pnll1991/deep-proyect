"""serve/py_sandbox.py - Hardened rootless Python sandbox for `-deep` Tool-Integrated Reasoning (`run_python`).

Security layers (defense-in-depth):
  1. Fail-closed rootless Linux namespace isolation via `bwrap` (`--unshare-all --die-with-parent --new-session --clearenv`):
     - No network namespace (blocks host loopback `:18000`, `:3790`, `:22`, and all external traffic).
     - No `/home` listing, no `/etc/passwd`, no host `/tmp` (minimal read-only `/usr`, `/lib`, `/lib64`, `/bin`,
       plus read-only `sys.base_prefix` / `sys.prefix` when running inside virtualenvs/uv/mise + ephemeral `--tmpfs /tmp`).
     - Fixed `cwd=/tmp` and minimal clean env (`PATH=/usr/bin:/bin`, no `HOME`, no tokens/secrets).
     - Refuses execution if `bwrap` is unavailable unless `DEEP_ALLOW_UNSAFE_NO_SANDBOX=1` is explicitly set.
  2. Code delivered via `stdin` (`sys.stdin.read()`) rather than environment/argv (no `/proc/<pid>/cmdline` leak or `E2BIG`).
  3. In-process `resource.setrlimit` caps before executing untrusted code:
     - `RLIMIT_CPU` (default 5s CPU time), `RLIMIT_AS` (256 MiB), `RLIMIT_FSIZE` (1 MiB),
       `RLIMIT_NOFILE` (32), `RLIMIT_NPROC` (32, blocks fork bombs), `os.umask(0o077)`.
  4. `subprocess.Popen(..., start_new_session=True)` with strict wall-clock timeout, hard per-pipe byte cap (128 KiB)
     against direct `os.write(1/2, ...)` OOM attacks, and full process-group kill (`os.killpg(..., SIGKILL)`).
"""
from __future__ import annotations

import math
import os
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time

DEFAULT_CPU_LIMIT_S = 5
DEFAULT_WALL_TIMEOUT_S = 6.5
DEFAULT_MEM_LIMIT_MB = 256
DEFAULT_NPROC_LIMIT = 32
DEFAULT_NOFILE_LIMIT = 32
DEFAULT_FSIZE_LIMIT_BYTES = 1024 * 1024
DEFAULT_MAX_OUTPUT_CHARS = 2500
DEFAULT_MAX_PIPE_BYTES = 128 * 1024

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
for _k in list(os.environ.keys()):
    if _k.startswith("_SB_"):
        os.environ.pop(_k, None)
code = sys.stdin.read()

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
    """Prefer system Python under /usr/bin; otherwise resolve active virtualenv/uv/mise interpreter."""
    for cand in ("/usr/bin/python3", "/bin/python3"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    real_exe = os.path.realpath(sys.executable)
    if real_exe and os.path.isfile(real_exe) and os.access(real_exe, os.X_OK):
        return real_exe
    return sys.executable


def _extra_ro_python_prefixes() -> list[str]:
    """Collect distinct read-only Python prefixes outside `/usr` (for virtualenvs, uv, mise, hostedtoolcache)."""
    forbidden = {"/", "/home", "/root", "/etc", "/var", "/tmp", "/proc", "/dev", "/usr", "/bin", "/lib", "/lib64"}
    out: list[str] = []
    seen: set[str] = set()
    for raw in (sys.base_prefix, os.path.realpath(sys.base_prefix), sys.prefix, os.path.realpath(sys.prefix)):
        if not raw:
            continue
        p = os.path.abspath(raw)
        if p in seen or p in forbidden or not os.path.isdir(p):
            continue
        if p.startswith(("/usr/", "/bin/", "/lib/", "/lib64/")):
            continue
        if p.startswith("/home/") and p.count("/") < 3:
            continue
        seen.add(p)
        out.append(p)
    return out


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
    extra_prefixes = _extra_ro_python_prefixes()
    locked_dirs: set[str] = set()
    for p in extra_prefixes:
        if p.startswith("/home/"):
            parts = p.split("/")
            for depth in (2, 3):  # /home and /home/<user> execute-only (0111) so /home cannot be listed
                if len(parts) > depth:
                    parent = "/".join(parts[:depth])
                    if parent and parent not in locked_dirs:
                        cmd += ["--perms", "0111", "--dir", parent]
                        locked_dirs.add(parent)
        cmd += ["--ro-bind", p, p]
    cmd += [
        "--proc", "/proc",
        "--dev", "/dev",
        "--size", "67108864",
        "--tmpfs", "/tmp",
        "--chdir", "/tmp",
    ]
    return cmd


def _bwrap_cmd(
    bwrap: str,
    clean_env: dict[str, str] | None = None,
    *,
    py: str | None = None,
    script: str | None = None,
) -> list[str]:
    cmd = _bwrap_prefix(bwrap)
    for k, v in (clean_env or {}).items():
        cmd += ["--setenv", k, v]
    cmd += [py or _system_python(), "-I", "-c", _RUNNER_SCRIPT if script is None else script]
    return cmd


def _probe_bwrap() -> bool:
    global _BWRAP_OK
    if _BWRAP_OK is not None:
        return _BWRAP_OK
    bwrap = shutil.which("bwrap")
    py = _system_python()
    if not bwrap or not py or not os.path.isfile(py):
        _BWRAP_OK = False
        return False
    cmd = _bwrap_cmd(bwrap, py=py, script="import sys; print(sys.stdin.read().strip())")
    try:
        rc, out, _, timed_out, overflow = _exec_bounded(cmd, b"1\n", wall_timeout_s=3.0, max_pipe_bytes=4096, env={})
        _BWRAP_OK = (not timed_out and not overflow and rc == 0 and out.strip() == "1")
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
        rc, _, _, timed_out, overflow = _exec_bounded([unshare, "-rn", "true"], b"", wall_timeout_s=3.0, max_pipe_bytes=4096)
        _UNSHARE_OK = (not timed_out and not overflow and rc == 0)
    except Exception:
        _UNSHARE_OK = False
    return _UNSHARE_OK


def _kill_pgroup(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except PermissionError:
        try:
            proc.kill()
        except ProcessLookupError:
            return


def _exec_bounded(
    cmd: list[str],
    stdin_bytes: bytes,
    *,
    wall_timeout_s: float,
    max_pipe_bytes: int,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str, bool, bool]:
    """Run `cmd` in a new session/process-group, streaming `stdin_bytes` and capping stdout/stderr bytes."""
    deadline = time.monotonic() + max(0.1, float(wall_timeout_s))
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        cwd=cwd,
        env=env,
    )
    out_buf = bytearray()
    err_buf = bytearray()
    timed_out = False
    overflow = False
    sel = selectors.DefaultSelector()
    try:
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        os.set_blocking(proc.stdout.fileno(), False)
        os.set_blocking(proc.stderr.fileno(), False)
        sel.register(proc.stdout, selectors.EVENT_READ)
        sel.register(proc.stderr, selectors.EVENT_READ)

        in_view = memoryview(stdin_bytes)
        in_off = 0
        if len(in_view) == 0:
            proc.stdin.close()
        else:
            os.set_blocking(proc.stdin.fileno(), False)
            sel.register(proc.stdin, selectors.EVENT_WRITE)

        while sel.get_map():
            rem = deadline - time.monotonic()
            if rem <= 0:
                timed_out = True
                break
            events = sel.select(timeout=min(rem, 0.1))
            if not events and (deadline - time.monotonic()) <= 0:
                timed_out = True
                break
            for key, _ in events:
                fobj = key.fileobj
                if fobj is proc.stdin:
                    try:
                        written = os.write(proc.stdin.fileno(), in_view[in_off:])
                    except (BlockingIOError, InterruptedError):
                        continue
                    except BrokenPipeError:
                        sel.unregister(proc.stdin)
                        proc.stdin.close()
                        continue
                    in_off += written
                    if in_off >= len(in_view):
                        sel.unregister(proc.stdin)
                        proc.stdin.close()
                else:
                    target = out_buf if fobj is proc.stdout else err_buf
                    try:
                        chunk = os.read(fobj.fileno(), 16384)
                    except (BlockingIOError, InterruptedError):
                        continue
                    except OSError:
                        chunk = b""
                    if not chunk:
                        sel.unregister(fobj)
                        fobj.close()
                    else:
                        target.extend(chunk)
                        if len(target) > max_pipe_bytes:
                            overflow = True
                            break
            if overflow:
                break

        if timed_out or overflow:
            _kill_pgroup(proc)
            proc.wait()
        else:
            rem = max(0.05, deadline - time.monotonic())
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_pgroup(proc)
                proc.wait()
    except BaseException:
        _kill_pgroup(proc)
        proc.wait()
        raise
    finally:
        sel.close()
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None and not pipe.closed:
                try:
                    pipe.close()
                except OSError:
                    pass

    rc = proc.returncode if proc.returncode is not None else -9
    return (
        rc,
        out_buf.decode("utf-8", errors="replace"),
        err_buf.decode("utf-8", errors="replace"),
        timed_out,
        overflow,
    )


def run_python_sandboxed(
    code: str,
    *,
    cpu_limit_s: int | float = DEFAULT_CPU_LIMIT_S,
    wall_timeout_s: float = DEFAULT_WALL_TIMEOUT_S,
    mem_limit_mb: int = DEFAULT_MEM_LIMIT_MB,
    nproc_limit: int = DEFAULT_NPROC_LIMIT,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    max_pipe_bytes: int = DEFAULT_MAX_PIPE_BYTES,
) -> str:
    """Execute Python `code` in a fail-closed rootless `bwrap` sandbox and return capped output."""
    if not isinstance(code, str) or not code.strip():
        return "ERROR: empty code"
    if len(code) > 32768:
        return "ERROR: code exceeds 32KB limit"

    cpu_int = max(1, int(math.ceil(float(cpu_limit_s))))
    clean_env = {
        "PATH": "/usr/bin:/bin",
        "TMPDIR": "/tmp",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONSAFEPATH": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "_SB_CPU": str(cpu_int),
        "_SB_MEM": str(int(mem_limit_mb) * 1024 * 1024),
        "_SB_NPROC": str(int(nproc_limit)),
        "_SB_NOFILE": str(DEFAULT_NOFILE_LIMIT),
        "_SB_FSIZE": str(DEFAULT_FSIZE_LIMIT_BYTES),
        "_SB_MAX_OUT": str(int(max_output_chars)),
    }
    stdin_bytes = code.encode("utf-8", errors="replace")

    if _probe_bwrap():
        bwrap = shutil.which("bwrap") or "/usr/bin/bwrap"
        cmd = _bwrap_cmd(bwrap, clean_env)
        try:
            rc, out, err, timed_out, overflow = _exec_bounded(
                cmd,
                stdin_bytes,
                wall_timeout_s=wall_timeout_s,
                max_pipe_bytes=max_pipe_bytes,
                env={},
            )
            if timed_out:
                return f"ERROR: Execution timed out after {wall_timeout_s:.1f}s"
            if overflow:
                return f"ERROR: Output exceeded {max_pipe_bytes} bytes limit"
            return _format_output(rc, out, err, max_output_chars)
        except Exception as exc:
            return f"ERROR: Sandbox launch failed: {exc}"

    if os.environ.get("DEEP_ALLOW_UNSAFE_NO_SANDBOX") != "1":
        return "ERROR: bubblewrap (bwrap) sandbox unavailable"

    # Explicit opt-in unsafe fallback (`DEEP_ALLOW_UNSAFE_NO_SANDBOX=1` only)
    py = sys.executable
    with tempfile.TemporaryDirectory(prefix="ik2_sb_") as td:
        clean_env["TMPDIR"] = td
        cmd = ([shutil.which("unshare") or "unshare", "-rn"] if _probe_unshare() else []) + [
            py, "-I", "-c", _RUNNER_SCRIPT
        ]
        try:
            rc, out, err, timed_out, overflow = _exec_bounded(
                cmd,
                stdin_bytes,
                wall_timeout_s=wall_timeout_s,
                max_pipe_bytes=max_pipe_bytes,
                cwd=td,
                env=clean_env,
            )
            if timed_out:
                return f"ERROR: Execution timed out after {wall_timeout_s:.1f}s"
            if overflow:
                return f"ERROR: Output exceeded {max_pipe_bytes} bytes limit"
            return _format_output(rc, out, err, max_output_chars)
        except Exception as exc:
            return f"ERROR: Sandbox launch failed: {exc}"


def _format_output(returncode: int, stdout: str, stderr: str, max_output_chars: int) -> str:
    out = (stdout or "").strip()
    err = (stderr or "").strip()
    if returncode != 0 and not out:
        if returncode in (-24, 152):  # SIGXCPU
            return "ERROR: CPU time limit exceeded"
        if returncode in (-9, 137):   # SIGKILL (OOM / limit)
            return "ERROR: Process killed (memory or resource limit exceeded)"
        return f"ERROR: exit {returncode}" + (f": {err}" if err else "")[:max_output_chars]
    combined = out + (f"\nSTDERR: {err}" if err and "STDERR:" not in out else "")
    return (combined.strip() or "(no output)")[:max_output_chars]


def _format_proc(proc: subprocess.CompletedProcess[str], max_output_chars: int) -> str:
    return _format_output(proc.returncode, proc.stdout or "", proc.stderr or "", max_output_chars)
