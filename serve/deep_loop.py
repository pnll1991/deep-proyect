"""serve/deep_loop.py - DeepConf + Best-of-N + Verifier test-time compute loop (`<model>-deep`, v6).

Combines native GPU top-k logprobs from `maya-ik2` with Meta AI / UCSD DeepConf (ICLR 2026),
CISC softmax confidence voting, Adaptive Ladder (`1 -> 2..N`), live optimistic `<think>` streaming,
AST/JSON/CodeT/prose consensus clustering, and debiased first-principles Verifier arbitration:
  - Greedy baseline (temp=0.0, 1 pass):      74.29% (MMLU-Pro paired A/B, N=70)
  - Official sampling (temp=1.0, 1 pass):    76.29% (+2.0 pts)
  - Best-of-3 majority vote (temp=1.0):      78.57% (+4.3 pts)
  - Best-of-3 + Verifier on disagreements:   81.43% (+7.1 pts)

How v6 DeepConf works:
  1. Triggered when a request names `<model>-deep` (or passes `"deep_loop": true` / `{...}`).
  2. Internally enables `logprobs=True, top_logprobs=5` and `min_p=0.05` per candidate pass
     (stripped before emitting to clients that did not request logprobs).
  3. Tracks softcap-calibrated token confidence over a 128-token sliding window (`min_group_conf`),
     penalizing 2-way coin-flip ties under `logit_softcap=30` where tail slots hit the `-20` floor.
  4. **Adaptive Ladder (`1 -> 2..N`) + Live `<think>` Streaming:** runs Pass 0 solo at full single-stream
     GPU speed while streaming `<think>` tokens live at ~0.15s TTFT to SSE clients. Rock-solid traces
     (`min_group_conf >= solo_exit_conf`) exit in 1 pass (`solo-1/1`); uncertain traces arm `ref_conf`
     from token 0 and launch Passes `1..N-1` in parallel with DeepConf online early-abort + 4-gram
     spiral detection.
  5. **CISC Exponential Voting + AST/JSON/CodeT/Prose Consensus + Inverse Verifier:** surviving
     candidates vote via `exp(beta * (conf_i - max_conf))`. High-posterior majorities (`>= 88%`) skip
     redundant verification; genuine disagreements invoke a KV-prefix-preserving First-Principles &
     Inverse-Check Verifier (with sandboxed `run_python` access on math/code turns).
"""
from __future__ import annotations

import ast
from collections import Counter, deque
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
from typing import Any, Iterator

from serve.frontend import Event
from serve import py_sandbox

DEEP_SUFFIX = "-deep"
DEFAULT_N = 3
MIN_N = 2
MAX_N = 5
DEFAULT_TEMP = 1.0
DEFAULT_TOP_P = 1.0
DEFAULT_MIN_P = 0.05
DEFAULT_VERIFIER_TEMP = 0.3
DEFAULT_MAX_SNIPPET_CHARS = 2400
DEFAULT_MAX_REASONING_CHARS = 800
DEFAULT_THINK_BUDGET_RATIO = 0.75
DEFAULT_THINK_BUDGET_CAP = 3072
DEFAULT_PARALLEL_MAX_PROMPT = 114688
DEFAULT_MAX_PYTHON_ROUNDS = 2
HEARTBEAT_S = 2.0

# DeepConf + CISC defaults (calibrated empirically on Inkling-2-Mini softcap=30, vocab=200K)
DEEPCONF_TOP_K = 5
DEEPCONF_WINDOW = 128
DEEPCONF_WARMUP = 512
DEEPCONF_ABORT_RATIO = 0.78
DEEPCONF_EARLY_EXIT_CONF = 3.85
DEEPCONF_SOLO_EXIT_CONF = 5.50
DEEPCONF_LP_FLOOR = -20.0
DEEPCONF_MIN_WEIGHT = 0.05
CISC_BETA = 0.65
CISC_HIGH_POSTERIOR = 0.88
TEMP_LADDER_MULTS = (1.0, 0.92, 1.06, 0.88, 1.10)

_MC_RE = re.compile(
    r"(?:answer\s+is|respuesta(?:\s+correcta)?\s+es)\s*[:*]*\s*\(?([A-J])\)?[\*\.]?",
    re.IGNORECASE,
)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]{1,120})\}")
_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
_NUM_RE = re.compile(r"(?<![a-zA-Z_])-?\d+(?:,\d{3})*(?:\.\d+)?(?![a-zA-Z_])")
_WORD_RE = re.compile(r"[a-zA-ZáéíóúñüÁÉÍÓÚÑÜ0-9_]{3,}")
_COMPACTION_RE = re.compile(
    r"(?:compaction|compact\s+(?:the\s+|this\s+)?(?:context|conversation|history|thread)"
    r"|summariz(?:e|ing|ation)|conversation\s+summary|structured\s+summary|detailed\s+summary"
    r"|update\s+(?:the\s+|this\s+)?summary|previous\s+summary|summary\s+for\s+(?:the\s+)?next"
    r"|context\s+window|handoff\s+summary|resumen\s+de\s+la\s+conversaci[oó]n|compactar\s+el\s+contexto)",
    re.IGNORECASE,
)
_TRIVIAL_CHAT_RE = re.compile(
    r"^\s*(?:hola|hi|hello|hey|buenas|buen\s+d[ií]a|buenas\s+(?:tardes|noches)|c[oó]mo\s+est[aá]s"
    r"|qu[eé]\s+tal|todo\s+bien|ok|okay|dale|listo|gracias|muchas\s+gracias|thanks|thank\s+you|thx"
    r"|joya|genial|perfecto|excelente|si|s[ií]|no|entendido|got\s+it)[\s!?.¡¿]*$",
    re.IGNORECASE,
)
_PY_CUE_RE = re.compile(
    r"(?:\b(?:calcul\w*|comput\w*|solv\w*|resuelv\w*|ecuaci\w*|equation\w*|deriv\w*|integr\w*"
    r"|matrix|matrices|matriz|probab\w*|estad[ií]st\w*|statistic\w*|prime\w*|primo\w*|modular"
    r"|combinat\w*|permut\w*|factorial|fibonacci|gcd|lcm|mcm|mcd|logar\w*|trigon\w*"
    r"|algorithm\w*|algoritm\w*|python|script|code|c[oó]digo|function|funci[oó]n|bug|debug"
    r"|regex|json|csv|sql|sha256|md5|base64|cipher|cripto\w*|physics|f[ií]sica|chem\w*|qu[ií]mic\w*"
    r"|financ\w*|interest|inter[eé]s|amortiz\w*|npv|irr|tir|van|cu[aá]nto\s+es|how\s+many|how\s+much)\b"
    r"|\\(?:frac|sqrt|sum|int|prod|binom|boxed)\b"
    r"|\d+\s*(?:[\+\-\*\/\^%=]|%|km|kg|m/s|mol|hz|gb|mb|mib|gib|usd|ars|eur|\$)\s*\d*)",
    re.IGNORECASE,
)
_PY_UNSAFE_IMPORT_RE = re.compile(
    r"^\s*(?:import|from)\s+(?:os|sys|subprocess|socket|http|urllib|requests|pathlib|shutil|ctypes|multiprocessing|threading|torch|numpy|scipy|pandas)\b",
    re.MULTILINE,
)
_POLARITY_YES_RE = re.compile(r"^\s*(?:yes|s[ií]|true|correct|verdadero)\b", re.IGNORECASE)
_POLARITY_NO_RE = re.compile(r"^\s*(?:no|false|incorrect|falso)\b", re.IGNORECASE)
_ES_WORD_RE = re.compile(
    r"\b(?:el|la|los|las|un|una|que|qué|por|para|con|como|cómo|donde|dónde|pero|más|sin|sobre|todo|esta|este"
    r"|estos|estas|eso|esto|porque|cuando|también|puede|puedes|gratis|juego|respuesta|instalar|tengo|tiene)\b",
    re.IGNORECASE,
)
_EN_WORD_RE = re.compile(
    r"\b(?:the|and|that|this|with|from|your|have|has|had|been|will|would|should|could|can|is|are|was|were|not"
    r"|for|but|though|although|based|only|also|into|than|most|some|any|other|about|there|their|which|when|where"
    r"|because|however|therefore|actually|reasonable|claim|candidate|says|accurate|check)\b",
    re.IGNORECASE,
)
_VERIFIER_RUBRIC_LEAK_RE = re.compile(
    r"(?:"
    r"\bfirst-principles\s+check\b"
    r"|\binverse\s*/?\s*backward\s+check\b"
    r"|\blet\s+me\s+adjudicate\b"
    r"|\badjudicat(?:e|ing)\s+the\s+(?:three|two|\d+)\s+candidates\b"
    r"|\bcheck\s+(?:each\s+candidate|for\s+contradictions)\b"
    r"|\bcandidate\s+[1-5]\s+is\s+the\s+most\s+(?:accurate|complete)\b"
    r"|(?:^|\n)\s*(?:#{1,4}|\*\*)\s*Candidate\s+[1-5]\b"
    r")",
    re.IGNORECASE,
)
_VERIFIER_LEAD_PREFIX_RE = re.compile(
    r"^\s*(?:Candidate\s+[1-5]\s+is\s+(?:right|correct|accurate|best)[.!:]\s+)",
    re.IGNORECASE,
)


def is_compaction_request(messages: list[dict] | None) -> bool:
    """True when the request is an internal thread compaction / conversation summarization turn."""
    if not messages:
        return False
    # Inspect BOTH head and tail of the last user message and system prompt (transcripts can be 100K+ chars).
    parts: list[str] = []
    for m in reversed(messages):
        if m.get("role") == "user":
            txt = _content_to_text(m.get("content"))
            if _TRIVIAL_CHAT_RE.match(txt):
                return True
            parts.append(txt[:2500])
            if len(txt) > 2500:
                parts.append(txt[-2500:])
            break
    for m in messages:
        if m.get("role") == "system":
            stxt = _content_to_text(m.get("content"))
            parts.append(stxt[:2500])
            if len(stxt) > 2500:
                parts.append(stxt[-2500:])
            break
    return any(_COMPACTION_RE.search(p) for p in parts if p)


def should_use_python_tool(messages: list[dict] | None) -> bool:
    """Deterministic <0.05ms router for transparent `run_python`, with multi-turn KV-prefix stickiness."""
    if not messages:
        return False
    # Multi-turn stickiness: if `run_python` already appeared earlier in the thread, keep the tool schema
    # active so the system prompt prefix never flips mid-conversation.
    for m in messages:
        if m.get("role") == "tool" and m.get("name") == "run_python":
            return True
        for tc in m.get("tool_calls") or ():
            fn = tc.get("function") if isinstance(tc, dict) else None
            if (isinstance(fn, dict) and fn.get("name") == "run_python") or (isinstance(tc, dict) and tc.get("name") == "run_python"):
                return True
    for m in reversed(messages):
        if m.get("role") == "user":
            txt = _content_to_text(m.get("content"))
            if not txt:
                return False
            sample = txt if len(txt) <= 8000 else (txt[:4000] + "\n" + txt[-4000:])
            if "```" in sample or _PY_CUE_RE.search(sample):
                return True
            # Multiple numbers (>= 2 distinct numbers) in a question strongly benefit from exact arithmetic check
            if len(_NUM_RE.findall(sample)) >= 2:
                return True
            return False
    return False


def deep_alias_setting(cfg: dict | None = None) -> bool:
    """Whether GET /v1/models advertises `<model>-deep` alongside `<model>`."""
    env = os.environ.get("MAYA_DEEP_ALIAS")
    if env is not None:
        return env.strip().lower() in ("1", "true", "yes", "on")
    return bool((cfg or {}).get("deep_alias") is True)


def deep_model_name(model_name: str) -> str:
    return model_name if model_name.endswith(DEEP_SUFFIX) else f"{model_name}{DEEP_SUFFIX}"


def is_deep_request(req: dict | None, model_name: str) -> bool:
    """True when the request opted into deep-loop via model alias `<model>-deep` or `deep_loop`."""
    if not isinstance(req, dict):
        return False
    flag = req.get("deep_loop")
    if flag is False:
        return False
    if flag is True or isinstance(flag, dict):
        return True
    req_model = req.get("model")
    if isinstance(req_model, str):
        m = req_model.strip()
        return m == deep_model_name(model_name) or m.endswith(DEEP_SUFFIX)
    return False


def _client_logprobs_k(req: dict | None) -> int | None:
    if not isinstance(req, dict) or req.get("logprobs") is not True:
        return None
    top = req.get("top_logprobs")
    if isinstance(top, int) and not isinstance(top, bool) and top >= 0:
        return top
    return 0


def _engine_logprobs_cap(svc: Any) -> int:
    eng = getattr(svc, "engine", None)
    info = getattr(eng, "info", None) if eng is not None else None
    cap = info.get("logprobs") if isinstance(info, dict) else None
    return cap if isinstance(cap, int) and cap > 0 else 0


def _engine_multi(svc: Any) -> int:
    eng = getattr(svc, "engine", None)
    m = getattr(eng, "multi", 0) if eng is not None else 0
    return int(m) if isinstance(m, int) and m > 0 else 0


def _safe_float(val: Any, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return f if math.isfinite(f) else default


def _safe_int(val: Any, default: int) -> int:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    try:
        if isinstance(val, float):
            return int(val) if math.isfinite(val) else default
        s = str(val).strip()
        if not s:
            return default
        return int(s)
    except (TypeError, ValueError, OverflowError):
        try:
            f = float(val)
            return int(f) if math.isfinite(f) else default
        except (TypeError, ValueError, OverflowError):
            return default


def _safe_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off", ""):
            return False
    if isinstance(val, (int, float)):
        if isinstance(val, float) and not math.isfinite(val):
            return default
        return bool(val)
    return bool(val)


@dataclass
class DeepConfig:
    n: int = DEFAULT_N
    temperature: float = DEFAULT_TEMP
    top_p: float = DEFAULT_TOP_P
    min_p: float = DEFAULT_MIN_P
    verifier: bool = True
    verifier_temperature: float = DEFAULT_VERIFIER_TEMP
    max_snippet_chars: int = DEFAULT_MAX_SNIPPET_CHARS
    max_reasoning_chars: int = DEFAULT_MAX_REASONING_CHARS
    think_budget_ratio: float = DEFAULT_THINK_BUDGET_RATIO
    think_budget_cap: int = DEFAULT_THINK_BUDGET_CAP
    confidence: bool = True
    top_logprobs: int = DEEPCONF_TOP_K
    window: int = DEEPCONF_WINDOW
    abort_warmup: int = DEEPCONF_WARMUP
    abort_ratio: float = DEEPCONF_ABORT_RATIO
    early_exit_conf: float = DEEPCONF_EARLY_EXIT_CONF
    solo_exit_conf: float = DEEPCONF_SOLO_EXIT_CONF
    parallel: bool = True
    ladder: bool = True
    hedge_delay_s: float = 1.2
    python_tool: bool | None = None
    max_python_rounds: int = DEFAULT_MAX_PYTHON_ROUNDS
    cisc_beta: float = CISC_BETA

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> DeepConfig:
        if not isinstance(data, dict):
            req: dict[str, Any] = {}
            raw: dict[str, Any] = {}
        elif isinstance(data.get("deep_loop"), dict):
            req = data
            raw = data["deep_loop"]
        elif "deep_loop" in data or "model" in data or "messages" in data:
            req = data
            raw = {}
        else:
            req = {}
            raw = data

        n = max(MIN_N, min(MAX_N, _safe_int(raw.get("n"), DEFAULT_N)))

        temp: float | None = None
        if "temperature" in raw and raw["temperature"] is not None:
            cand_t = _safe_float(raw["temperature"], -1.0)
            if cand_t > 0.0:
                temp = min(5.0, cand_t)
        if temp is None:
            req_temp = _safe_float(req.get("temperature"), -1.0)
            # In deep mode, default/greedy (None or 0) upgrades to official Inkling sampling (1.0)
            # so the N candidates actually explore distinct reasoning paths.
            temp = min(5.0, req_temp) if req_temp > 0.0 else DEFAULT_TEMP

        top_p: float | None = None
        if "top_p" in raw and raw["top_p"] is not None:
            cand_tp = _safe_float(raw["top_p"], -1.0)
            if 0.0 < cand_tp <= 1.0:
                top_p = cand_tp
        if top_p is None:
            req_tp = _safe_float(req.get("top_p"), -1.0)
            top_p = req_tp if 0.0 < req_tp <= 1.0 else DEFAULT_TOP_P

        min_p: float | None = None
        if "min_p" in raw and raw["min_p"] is not None:
            cand_mp = _safe_float(raw["min_p"], -1.0)
            if cand_mp >= 0.0:
                min_p = max(0.0, min(0.99, cand_mp))
        if min_p is None:
            req_mp = _safe_float(req.get("min_p"), -1.0)
            min_p = req_mp if 0.0 <= req_mp < 1.0 else DEFAULT_MIN_P

        v_temp = max(0.0, min(2.0, _safe_float(raw.get("verifier_temperature"), DEFAULT_VERIFIER_TEMP)))
        verifier = _safe_bool(raw.get("verifier"), True)
        max_snippet = max(400, min(8000, _safe_int(raw.get("max_snippet_chars"), DEFAULT_MAX_SNIPPET_CHARS)))
        max_reasoning = max(0, min(4000, _safe_int(raw.get("max_reasoning_chars"), DEFAULT_MAX_REASONING_CHARS)))
        think_budget_ratio = max(
            0.0, min(0.95, _safe_float(raw.get("think_budget_ratio"), DEFAULT_THINK_BUDGET_RATIO))
        )
        think_budget_cap = max(256, _safe_int(raw.get("think_budget_cap"), DEFAULT_THINK_BUDGET_CAP))
        confidence = _safe_bool(raw.get("confidence"), True)
        top_k = max(1, min(20, _safe_int(raw.get("top_logprobs"), DEEPCONF_TOP_K)))
        window = max(8, min(1024, _safe_int(raw.get("window"), DEEPCONF_WINDOW)))
        abort_warmup = max(window, min(4096, _safe_int(raw.get("abort_warmup"), DEEPCONF_WARMUP)))
        abort_ratio = max(0.0, min(0.95, _safe_float(raw.get("abort_ratio"), DEEPCONF_ABORT_RATIO)))
        early_exit_conf = max(0.0, _safe_float(raw.get("early_exit_conf"), DEEPCONF_EARLY_EXIT_CONF))
        solo_exit_conf = max(0.0, _safe_float(raw.get("solo_exit_conf"), DEEPCONF_SOLO_EXIT_CONF))
        parallel = _safe_bool(raw.get("parallel"), True)
        ladder = _safe_bool(raw.get("ladder"), True)
        hedge_delay_s = max(0.0, min(30.0, _safe_float(raw.get("hedge_delay_s"), 1.2)))
        python_tool = (
            _safe_bool(raw["python_tool"], False)
            if ("python_tool" in raw and raw["python_tool"] is not None)
            else None
        )
        max_python_rounds = max(0, min(4, _safe_int(raw.get("max_python_rounds"), DEFAULT_MAX_PYTHON_ROUNDS)))
        cisc_beta = max(0.05, min(3.0, _safe_float(raw.get("cisc_beta"), CISC_BETA)))

        return cls(
            n=n,
            temperature=temp,
            top_p=top_p,
            min_p=min_p,
            verifier=verifier,
            verifier_temperature=v_temp,
            max_snippet_chars=max_snippet,
            max_reasoning_chars=max_reasoning,
            think_budget_ratio=think_budget_ratio,
            think_budget_cap=think_budget_cap,
            confidence=confidence,
            top_logprobs=top_k,
            window=window,
            abort_warmup=abort_warmup,
            abort_ratio=abort_ratio,
            early_exit_conf=early_exit_conf,
            solo_exit_conf=solo_exit_conf,
            parallel=parallel,
            ladder=ladder,
            hedge_delay_s=hedge_delay_s,
            python_tool=python_tool,
            max_python_rounds=max_python_rounds,
            cisc_beta=cisc_beta,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "verifier": self.verifier,
            "verifier_temperature": self.verifier_temperature,
            "max_snippet_chars": self.max_snippet_chars,
            "max_reasoning_chars": self.max_reasoning_chars,
            "think_budget_ratio": self.think_budget_ratio,
            "think_budget_cap": self.think_budget_cap,
            "confidence": self.confidence,
            "top_logprobs": self.top_logprobs,
            "window": self.window,
            "abort_warmup": self.abort_warmup,
            "abort_ratio": self.abort_ratio,
            "early_exit_conf": self.early_exit_conf,
            "solo_exit_conf": self.solo_exit_conf,
            "parallel": self.parallel,
            "ladder": self.ladder,
            "hedge_delay_s": self.hedge_delay_s,
            "python_tool": self.python_tool,
            "max_python_rounds": self.max_python_rounds,
            "cisc_beta": self.cisc_beta,
        }


def deep_options(req: dict) -> dict[str, Any]:
    """Resolve effective deep-loop + DeepConf parameters from a request."""
    return DeepConfig.from_dict(req).to_dict()


def token_confidence(entry: dict[str, Any]) -> float | None:
    """Softcap-calibrated DeepConf per-token confidence.

    Base score is `c_t = -(1/k) * sum_j max(-20, top_lp_j)`.
    Under `logit_softcap=30`, a 50%/50% 2-way tie (`[-0.693, -0.693, -20, -20, -20]`) has a steep
    tail cliff (`v_1 - v_{k-1} > 1.5`) that would falsely inflate `-mean(vals)` to `12.28` despite
    zero top-1/top-2 margin. Capping by `-v_1 + 0.5 * (v_0 - v_1)` restores exact calibration
    (`0.69` on a 50/50 coin flip, unchanged on truly peaked distributions and uniform test vectors).
    """
    if not isinstance(entry, dict):
        return None
    tops = entry.get("top_logprobs")
    if isinstance(tops, list) and tops:
        vals: list[float] = []
        for t in tops:
            v = t.get("logprob") if isinstance(t, dict) else None
            if isinstance(v, (int, float)) and math.isfinite(v):
                vals.append(max(DEEPCONF_LP_FLOOR, min(0.0, float(v))))
        if vals:
            raw_c = -sum(vals) / len(vals)
            if len(vals) >= 3:
                vs = sorted(vals, reverse=True)
                if vs[1] - vs[-1] > 1.5:
                    tie_cap = -vs[1] + 0.5 * (vs[0] - vs[1])
                    if tie_cap < raw_c:
                        return tie_cap
            return raw_c
    lp = entry.get("logprob")
    if isinstance(lp, (int, float)) and math.isfinite(lp):
        return -max(DEEPCONF_LP_FLOOR, min(0.0, float(lp)))
    return None


class ConfidenceTracker:
    """Streaming O(1)-per-token DeepConf sliding-window confidence tracker."""

    def __init__(self, window: int = DEEPCONF_WINDOW):
        self.window = max(1, int(window))
        self._buf: deque[float] = deque()
        self._win_sum = 0.0
        self._total_sum = 0.0
        self.n_tokens = 0
        self.current_group_conf: float | None = None
        self.min_group_conf: float | None = None

    def update(self, entries: list[dict[str, Any]] | None) -> float | None:
        if not entries:
            return self.current_group_conf
        for e in entries:
            c = token_confidence(e)
            if c is None:
                continue
            self.n_tokens += 1
            self._total_sum += c
            self._buf.append(c)
            self._win_sum += c
            if len(self._buf) > self.window:
                self._win_sum -= self._buf.popleft()
            if len(self._buf) == self.window:
                g = self._win_sum / self.window
                self.current_group_conf = g
                if self.min_group_conf is None or g < self.min_group_conf:
                    self.min_group_conf = g
        return self.current_group_conf

    @property
    def mean_conf(self) -> float | None:
        return (self._total_sum / self.n_tokens) if self.n_tokens > 0 else None

    @property
    def effective_min_conf(self) -> float | None:
        """Lowest full-window confidence, or global mean when trace is shorter than `window`."""
        if self.min_group_conf is not None:
            return self.min_group_conf
        return self.mean_conf


class _LinkedEvent:
    """Per-pass/per-scope cancel event that fires when any parent cancel OR local early-abort triggers."""

    def __init__(self, *parents: Any):
        self._parents = tuple(p for p in parents if p is not None)
        self._local = threading.Event()

    def is_set(self) -> bool:
        return self._local.is_set() or any(p.is_set() for p in self._parents)

    def set(self) -> None:
        self._local.set()

    def clear(self) -> None:
        self._local.clear()

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        return self._local.wait(timeout)


@dataclass
class Candidate:
    index: int
    content: str = ""
    reasoning: str = ""
    tool_calls: list[Any] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    finish: str = "stop"
    completion_tokens: int = 0
    prompt_tokens: int = 0
    reused: int = 0
    timings: dict | None = None
    stop_sequence: str | None = None
    # DeepConf telemetry
    min_group_conf: float | None = None
    mean_conf: float | None = None
    confidence_tokens: int = 0
    aborted: bool = False
    abort_reason: str | None = None
    content_logprobs: list[dict[str, Any]] = field(default_factory=list)
    reasoning_logprobs: list[dict[str, Any]] = field(default_factory=list)


def _tool_signature(tool_calls: list[Any]) -> tuple[tuple[str, str], ...] | None:
    if not tool_calls:
        return None
    sig = []
    for tc in tool_calls:
        args = tc.arguments
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        try:
            canon = json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except TypeError:
            canon = str(args)
        sig.append((str(tc.name), canon))
    return tuple(sig)


def _canon_num_str(s: str) -> str:
    clean = re.sub(r"\s+", "", s).strip()
    m = re.fullmatch(r"(-?\d+(?:,\d{3})*(?:\.\d+)?)", clean)
    if m:
        raw = m.group(1).replace(",", "")
        try:
            val = float(raw)
            if val.is_integer():
                return str(int(val))
            return f"{val:.10g}"
        except ValueError:
            pass
    return clean.lower()


class _AstNormalizer(ast.NodeTransformer):
    """Strip docstrings and type annotations so functionally identical ASTs hash identically."""

    def _strip_docstring(self, body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(getattr(body[0], "value", None), ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            return body[1:] or [ast.Pass()]
        return body

    def visit_Module(self, node: ast.Module) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_docstring(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.returns = None
        node.body = self._strip_docstring(node.body)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.returns = None
        node.body = self._strip_docstring(node.body)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_docstring(node.body)
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.annotation = None
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        self.generic_visit(node)
        if node.value is not None:
            return ast.Assign(targets=[node.target], value=node.value)
        return node


def _extract_single_code_block(text: str) -> tuple[str, str] | None:
    blocks = _FENCED_BLOCK_RE.findall(text)
    if len(blocks) == 1:
        lang, body = blocks[0]
        return lang.strip().lower(), body.strip()
    if not blocks and text.startswith(("def ", "class ", "import ", "from ", "{", "[")):
        return "", text.strip()
    return None


def _try_json_key(text: str) -> str | None:
    candidate = text
    blk = _extract_single_code_block(text)
    if blk is not None and blk[0] in ("", "json"):
        outside = _FENCED_BLOCK_RE.sub("", text).strip()
        if not outside:
            candidate = blk[1]
    if len(candidate) > 8000 or not candidate or candidate[0] not in ("{", "["):
        return None
    try:
        parsed = json.loads(candidate)
    except ValueError:
        return None
    if not isinstance(parsed, (dict, list)):
        return None
    try:
        return json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except TypeError:
        return None


def _try_python_ast_key(text: str) -> str | None:
    blk = _extract_single_code_block(text)
    if blk is None:
        return None
    lang, code = blk
    if lang not in ("", "py", "python", "python3") or len(code) > 6000 or not code:
        return None
    # Only treat as pure-code consensus when prose outside the single fenced block is short/boilerplate.
    outside = _FENCED_BLOCK_RE.sub("", text).strip()
    if len(outside) > 280:
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    has_struct = any(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Return))
        for n in ast.walk(tree)
    )
    if not has_struct:
        return None
    norm_tree = _AstNormalizer().visit(tree)
    return ast.dump(norm_tree, annotate_fields=True, include_attributes=False)


def extract_consensus_key(cand: Candidate) -> tuple[str, Any] | None:
    """Canonical equality key for unanimity / weighted voting, or None for open-ended long text."""
    tsig = _tool_signature(cand.tool_calls)
    if tsig is not None:
        return ("tools", tsig)
    text = (cand.content or "").strip()
    if not text:
        return None
    mc = _MC_RE.findall(text)
    if mc:
        return ("mc", mc[-1].upper())
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return ("boxed", _canon_num_str(boxed[-1]))
    jkey = _try_json_key(text)
    if jkey is not None:
        return ("json", jkey)
    akey = _try_python_ast_key(text)
    if akey is not None:
        return ("py_ast", akey)
    if len(text) <= 120 and "\n" not in text:
        norm = re.sub(r"\s+", " ", text).strip(" .").lower()
        return ("short", norm)
    return None


def _extract_pure_py_func(text: str) -> tuple[str, int, str] | None:
    """Extract `(func_name, arity, code)` when `text` contains a safe pure-Python function."""
    blocks = _FENCED_BLOCK_RE.findall(text)
    code = ""
    for lang, body in blocks:
        if lang.strip().lower() in ("", "py", "python", "python3") and "def " in body:
            code = body.strip()
            break
    if not code and text.lstrip().startswith(("def ", "from typing", "import math")):
        code = text.strip()
    if not code or len(code) > 3500 or _PY_UNSAFE_IMPORT_RE.search(code):
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not funcs:
        return None
    fn = funcs[-1]
    if fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg:
        return None
    arity = len(fn.args.args) - len(fn.args.defaults)
    if arity < 0 or len(fn.args.args) > 3:
        return None
    return fn.name, len(fn.args.args), code


def _codet_behavioral_keys(cands: list[Candidate]) -> dict[int, tuple[str, Any]]:
    """Cluster Python-function candidates by actual input/output equivalence inside `py_sandbox`."""
    if not py_sandbox._probe_bwrap() or len(cands) < 2:
        return {}
    extracted: list[tuple[int, str, int, str]] = []
    for c in cands:
        info = _extract_pure_py_func(c.content or "")
        if info is not None:
            extracted.append((c.index, info[0], info[1], info[2]))
    if len(extracted) < 2:
        return {}
    # Require same function name and arg count across at least 2 candidates.
    sig_counts = Counter((name, nargs) for _, name, nargs, _ in extracted)
    (target_name, nargs), cnt = sig_counts.most_common(1)[0]
    if cnt < 2:
        return {}
    group = [(idx, code) for idx, name, na, code in extracted if name == target_name and na == nargs]
    probe_vectors = {
        0: ["()"],
        1: ["(0,)", "(1,)", "(5,)", "(-2,)", "('',)", "('aba',)", "([3, 1, 2],)"],
        2: ["(0, 0)", "(2, 3)", "(10, -4)", "('abc', 'bc')", "([1, 2], 2)"],
        3: ["(1, 2, 3)", "(0, 5, 10)", "('abc', 'a', 'x')"],
    }[nargs]

    harness_lines = ["import json", "results = {}"]
    for idx, code in group:
        harness_lines.append(f"ns_{idx} = {{}}")
        harness_lines.append(f"exec({code!r}, ns_{idx})")
        harness_lines.append(f"fn_{idx} = ns_{idx}.get({target_name!r})")
        harness_lines.append(f"out_{idx} = []")
        for pv in probe_vectors:
            harness_lines.append(
                f"try:\n    out_{idx}.append(('ok', repr(fn_{idx}(*{pv}))[:120]))\n"
                f"except Exception as e:\n    out_{idx}.append(('err', type(e).__name__))"
            )
        harness_lines.append(f"results[{idx!r}] = out_{idx}")
    harness_lines.append("print(json.dumps(results))")
    raw = py_sandbox.run_python_sandboxed("\n".join(harness_lines), cpu_limit_s=1.5, wall_timeout_s=3.0)
    if not raw or raw.startswith("ERROR:"):
        return {}
    try:
        parsed = json.loads(raw.splitlines()[-1])
    except ValueError:
        return {}
    out_map: dict[int, tuple[str, Any]] = {}
    for idx, _ in group:
        vec = parsed.get(str(idx))
        if isinstance(vec, list) and any(item[0] == "ok" for item in vec if isinstance(item, list) and len(item) == 2):
            out_map[idx] = ("py_codet", (target_name, tuple(tuple(x) for x in vec)))
    return out_map


def _codet_consensus_pick(cands: list[Candidate], *, cisc_beta: float = CISC_BETA) -> Candidate | None:
    """Pick the winning candidate when >= 2 Python-function candidates share behavioral I/O equivalence."""
    codet_map = _codet_behavioral_keys(cands)
    if not codet_map:
        return None
    counts = Counter(codet_map.values())
    top_key, top_cnt = counts.most_common(1)[0]
    if top_cnt < 2:
        return None
    # Rank behavioral clusters of size >= 2 (or CISC-weighted across clusters when >= 2 agree)
    matching_keys = {k for k, cnt in counts.items() if cnt >= 2}
    use_conf = any(
        c.min_group_conf is not None and c.confidence_tokens > 0
        for c in cands
        if codet_map.get(c.index) in matching_keys
    )
    best_key = top_key
    if use_conf and len(matching_keys) > 1:
        confs = [
            float(c.min_group_conf)
            for c in cands
            if codet_map.get(c.index) in matching_keys and c.min_group_conf is not None and c.confidence_tokens > 0
        ]
        max_c = max(confs) if confs else 0.0
        weights: dict[tuple[str, Any], float] = {}
        for c in cands:
            k = codet_map.get(c.index)
            if k not in matching_keys:
                continue
            if c.min_group_conf is not None and c.confidence_tokens > 0:
                w = math.exp(cisc_beta * (float(c.min_group_conf) - max_c))
            else:
                w = math.exp(cisc_beta * (0.0 - max_c))
            weights[k] = weights.get(k, 0.0) + max(DEEPCONF_MIN_WEIGHT * 1e-3, w)
        best_key = max(weights.items(), key=lambda kv: (kv[1], counts[kv[0]]))[0]
    resolved = {id(c): codet_map.get(c.index) for c in cands}
    return pick_best_candidate(cands, best_key, resolved_keys=resolved)


def _prose_signature(text: str) -> tuple[set[str], set[str], set[str], str]:
    low = text.lower()
    words = set(_WORD_RE.findall(low))
    compact = re.sub(r"\s+", " ", low)
    grams = {compact[i:i + 4] for i in range(0, max(0, len(compact) - 3), 3)} if len(compact) >= 4 else {compact}
    # Extract tail conclusion numbers (last 35% of text) for numeric veto.
    tail = low[int(len(low) * 0.65):]
    nums = {_canon_num_str(x) for x in _NUM_RE.findall(tail)}
    head = low[:80]
    pol = "yes" if _POLARITY_YES_RE.match(head) else ("no" if _POLARITY_NO_RE.match(head) else "")
    return words, grams, nums, pol


def _prose_similar(sig_a: tuple[set[str], set[str], set[str], str], sig_b: tuple[set[str], set[str], set[str], str]) -> bool:
    wa, ga, na, pa = sig_a
    wb, gb, nb, pb = sig_b
    # Polarity veto (Yes vs No opening)
    if pa and pb and pa != pb:
        return False
    # Numeric conclusion veto: if either states tail numbers and they don't match, never merge!
    if (na or nb) and na != nb:
        return False
    if not wa or not wb:
        return False
    w_jac = len(wa & wb) / max(1, len(wa | wb))
    g_jac = len(ga & gb) / max(1, len(ga | gb))
    return (0.55 * w_jac + 0.45 * g_jac) >= 0.62


def _augment_open_ended_keys(
    surviving: list[Candidate], keys: list[tuple[str, Any] | None]
) -> list[tuple[str, Any] | None]:
    """Resolve `None` (or non-unanimous `py_ast`) consensus keys via CodeT behavioral equivalence or prose clustering."""
    has_unanimous_key = all(k is not None for k in keys) and len(set(keys)) == 1
    if has_unanimous_key:
        return keys
    code_candidates = [c for c, k in zip(surviving, keys) if k is None or k[0] == "py_ast"]
    out = list(keys)
    if len(code_candidates) >= 2:
        codet_map = _codet_behavioral_keys(code_candidates)
        if codet_map:
            codet_counts = Counter(codet_map.values())
            for i, c in enumerate(surviving):
                ck = codet_map.get(c.index)
                if ck is not None and (out[i] is None or codet_counts[ck] >= 2):
                    out[i] = ck
    still_none = [i for i, k in enumerate(out) if k is None and len((surviving[i].content or "").strip()) > 120]
    if len(still_none) >= 2:
        sigs = {i: _prose_signature(surviving[i].content) for i in still_none}
        clusters: list[list[int]] = []
        for i in still_none:
            placed = False
            for cl in clusters:
                if all(_prose_similar(sigs[i], sigs[j]) for j in cl):
                    cl.append(i)
                    placed = True
                    break
            if not placed:
                clusters.append([i])
        for cid, cl in enumerate(clusters):
            if len(cl) >= 2:
                for i in cl:
                    out[i] = ("prose", cid)
    return out


def _is_usable(cand: Candidate) -> bool:
    return (not cand.aborted) and (bool(cand.content and cand.content.strip()) or bool(cand.tool_calls))


def pick_best_candidate(
    cands: list[Candidate],
    preferred_key: tuple[str, Any] | None = None,
    resolved_keys: dict[int, tuple[str, Any] | None] | None = None,
) -> Candidate:
    """Choose the cleanest, highest-confidence candidate (optionally filtered to `preferred_key`)."""
    pool = cands
    if preferred_key is not None:
        matched = [
            c for c in cands
            if (resolved_keys.get(id(c)) if resolved_keys is not None else extract_consensus_key(c)) == preferred_key
        ]
        if matched:
            pool = matched
    usable = [c for c in pool if _is_usable(c)]
    if usable:
        pool = usable
    else:
        non_empty = [c for c in pool if (c.content and c.content.strip()) or c.tool_calls]
        if non_empty:
            pool = non_empty
    has_conf = any(c.min_group_conf is not None and c.confidence_tokens > 0 for c in pool)
    if has_conf:
        return min(
            pool,
            key=lambda c: (
                0 if not c.aborted else 1,
                0 if c.finish == "stop" else 1,
                -(c.min_group_conf if c.min_group_conf is not None else -1.0),
                -len(c.content.strip()),
                c.index,
            ),
        )
    # Prefer clean stop finish, then non-empty content/tool calls, then earliest stable index.
    return min(pool, key=lambda c: (0 if not c.aborted else 1, 0 if c.finish == "stop" else 1, -len(c.content.strip()), c.index))


def select_majority_candidate(
    cands: list[Candidate],
    *,
    cisc_beta: float = CISC_BETA,
    return_posterior: bool = False,
) -> Any:
    """CISC exponential softmax confidence-weighted vote over surviving usable candidates.

    Returns `(best_candidate, is_unanimous, winning_key)` by default, or
    `(best_candidate, is_unanimous, winning_key, top_posterior, top_count)` when `return_posterior=True`.
    """
    surviving = [c for c in cands if _is_usable(c)]
    if not surviving:
        surviving = [c for c in cands if not c.aborted] or cands

    use_conf = any(c.min_group_conf is not None and c.confidence_tokens > 0 for c in surviving)
    raw_keys = [extract_consensus_key(c) for c in surviving]
    keys = _augment_open_ended_keys(surviving, raw_keys)
    key_by_id = {id(c): k for c, k in zip(surviving, keys)}
    valid_pairs = [(c, k) for c, k in zip(surviving, keys) if k is not None]

    # Unanimous across all non-aborted surviving candidates (note: prose similarity clusters only skip
    # Verifier when backed by DeepConf confidence, preserving Verifier synthesis on uncalibrated prose).
    if valid_pairs and len(valid_pairs) == len(surviving) and len({k for _, k in valid_pairs}) == 1:
        only_key = valid_pairs[0][1]
        if only_key[0] != "prose" or use_conf:
            best = pick_best_candidate(surviving, only_key, resolved_keys=key_by_id)
            return (best, True, only_key, 1.0, len(valid_pairs)) if return_posterior else (best, True, only_key)

    if valid_pairs:
        if use_conf:
            confs = [
                float(c.min_group_conf)
                for c, _ in valid_pairs
                if not c.aborted and c.min_group_conf is not None and c.confidence_tokens > 0
            ]
            max_c = max(confs) if confs else 0.0
            weights: dict[tuple[str, Any], float] = {}
            counts: Counter[tuple[str, Any]] = Counter()
            for c, k in valid_pairs:
                if c.aborted:
                    w = 0.0
                elif c.min_group_conf is not None and c.confidence_tokens > 0:
                    w = math.exp(cisc_beta * (float(c.min_group_conf) - max_c))
                else:
                    w = math.exp(cisc_beta * (0.0 - max_c))
                weights[k] = weights.get(k, 0.0) + max(DEEPCONF_MIN_WEIGHT * 1e-3, w)
                counts[k] += 1
            total_w = sum(weights.values()) or 1.0
            ranked = sorted(weights.items(), key=lambda kv: (-kv[1], -counts[kv[0]]))
            top_key, top_w = ranked[0]
            posterior = top_w / total_w
            is_tie = len(ranked) > 1 and abs(top_w - ranked[1][1]) <= 1e-6
            # If some candidates are open-ended (`key is None`) and `top_key` is a singleton (`counts == 1`),
            # do not exclude higher-confidence open-ended candidates from competing in `pick_best_candidate`.
            if not is_tie and (len(valid_pairs) == len(surviving) or counts[top_key] >= 2):
                best = pick_best_candidate(surviving, top_key, resolved_keys=key_by_id)
                return (best, False, top_key, posterior, counts[top_key]) if return_posterior else (best, False, top_key)
        else:
            counts = Counter(k for _, k in valid_pairs)
            top_key, top_cnt = counts.most_common(1)[0]
            is_tie = len(counts) > 1 and counts.most_common(2)[0][1] == counts.most_common(2)[1][1]
            if not is_tie and top_cnt >= 2:
                best = pick_best_candidate(surviving, top_key, resolved_keys=key_by_id)
                post = top_cnt / max(1, len(valid_pairs))
                return (best, False, top_key, post, top_cnt) if return_posterior else (best, False, top_key)

    best = pick_best_candidate(surviving, resolved_keys=key_by_id)
    return (best, False, None, 0.0, 1) if return_posterior else (best, False, None)


def _clip_snippet(text: str, limit: int) -> str:
    s = (text or "").strip()
    if not s:
        return "[empty — hit token limit]"
    if len(s) <= limit:
        return s
    head = limit // 2
    tail = limit - head - 20
    return f"{s[:head].rstrip()}\n\n[...]\n\n{s[-tail:].lstrip()}"


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and p.get("type") in (None, "text", "input_text"):
                parts.append(str(p.get("text") or ""))
        return "\n".join(x for x in parts if x)
    return str(content or "")


def _lang_scores(text: str) -> tuple[int, int]:
    """Return `(es_score, en_score)` stopword/diacritic counts for fast language-drift detection."""
    if not text:
        return 0, 0
    sample = text[:4000]
    es = len(_ES_WORD_RE.findall(sample)) + 2 * len(re.findall(r"[áéíóúñ¿¡ÁÉÍÓÚÑ]", sample))
    en = len(_EN_WORD_RE.findall(sample))
    return es, en


def _is_spanish_context(messages: list[dict] | None, cands: list[Candidate]) -> bool:
    user_txt = ""
    for m in reversed(messages or []):
        if m.get("role") == "user":
            user_txt = _content_to_text(m.get("content"))
            break
    u_es, u_en = _lang_scores(user_txt)
    c_es = sum(1 for c in cands if c.content and _lang_scores(c.content)[0] > _lang_scores(c.content)[1])
    if u_es >= 2 and u_es > u_en:
        return True
    return u_es >= 1 and c_es >= max(1, len(cands) // 2 + 1)


def _needs_objective_verification(
    messages: list[dict] | None,
    surviving: list[Candidate],
    deepconf_on: bool,
) -> bool:
    """True when candidates disagree on an objectively verifiable claim (MC, boxed, JSON, AST/code, short fact,
    polarity, or math/code query). Pure open-ended conversational prose (>240 chars, no code/math/polarity conflict)
    is better served directly by CISC confidence selection without risking English meta-rubric spillover."""
    if len(surviving) < 2:
        return False
    if should_use_python_tool(messages):
        return True
    structured = [extract_consensus_key(c) for c in surviving]
    if any(k is not None and k[0] in ("mc", "boxed", "json", "py_ast", "py_codet") for k in structured):
        return True
    # Only treat "short" keys as objective factual disagreement when candidates are genuinely concise (<= 160 chars),
    # not multi-sentence conversational paragraphs hovering around 200-350 chars.
    if all(k is not None and k[0] == "short" for k in structured) and all(len((c.content or "").strip()) <= 160 for c in surviving):
        return True
    if any("```" in (c.content or "") for c in surviving):
        return True
    polarities = {_prose_signature(c.content or "")[3] for c in surviving if (c.content or "").strip()}
    polarities.discard("")
    if len(polarities) >= 2:
        return True
    # When DeepConf confidence is unavailable (e.g., mock/non-logprob engines), keep Verifier active.
    if not deepconf_on:
        return True
    return False


def _has_repetitive_answer_loop(text: str) -> bool:
    if _is_repetitive_spiral(text):
        return True
    paras = [re.sub(r"\s+", " ", p).strip() for p in text.split("\n\n")]
    long_paras = [p for p in paras if len(p) >= 80]
    if long_paras:
        most_common_n = Counter(long_paras).most_common(1)[0][1]
        if most_common_n >= 3:
            return True
    return False


def _sanitize_and_validate_verifier(
    v_cand: Candidate,
    messages: list[dict] | None,
    cands: list[Candidate],
) -> str | None:
    """Return clean user-facing `v_cand.content`, or `None` if Verifier leaked rubric scaffolding, looped, or drifted language."""
    if v_cand.tool_calls:
        return None
    raw = (v_cand.content or "").strip()
    if not raw:
        return None
    if _VERIFIER_RUBRIC_LEAK_RE.search(raw):
        return None
    cleaned = _VERIFIER_LEAD_PREFIX_RE.sub("", raw).strip() or raw
    if _has_repetitive_answer_loop(cleaned):
        return None
    if len(cleaned) >= 60 and _is_spanish_context(messages, cands):
        v_es, v_en = _lang_scores(cleaned)
        if v_en >= 4 and v_en > max(2, int(v_es * 1.5)):
            return None
    return cleaned


def build_verifier_messages(
    messages: list[dict],
    cands: list[Candidate],
    max_snippet: int,
    max_reasoning: int = DEFAULT_MAX_REASONING_CHARS,
) -> list[dict]:
    """Build a KV-prefix-preserving First-Principles & Inverse-Verification prompt.

    Preserves `messages` verbatim as the leading prefix so the engine reuses 100% of the hot KV cache
    of the conversation (>3,800 tok/s) instead of re-prefilling from token 0.
    """
    pool = [c for c in cands if not c.aborted and c.content and c.content.strip()]
    if not pool:
        pool = [c for c in cands if not c.aborted] or cands
    if any(c.min_group_conf is not None for c in pool):
        pool = sorted(pool, key=lambda c: (-(c.min_group_conf if c.min_group_conf is not None else -1.0), c.index))

    cand_blocks = []
    seen_keys: Counter[Any] = Counter()
    for idx, c in enumerate(pool, 1):
        key = extract_consensus_key(c)
        tag = ""
        if key and key[0] in ("mc", "boxed"):
            seen_keys[key] += 1
            dup_note = " — duplicate conclusion, check for shared premise error" if seen_keys[key] > 1 else ""
            tag = f" [extracted: {key[1]}{dup_note}]"
        parts = []
        if max_reasoning > 0 and c.reasoning and c.reasoning.strip():
            parts.append(f"Reasoning excerpt:\n{_clip_snippet(c.reasoning, max_reasoning)}")
        parts.append(f"Answer:\n{_clip_snippet(c.content, max_snippet)}")
        cand_blocks.append(f"### Candidate {idx}{tag}\n" + "\n\n".join(parts))

    spanish_lock = (
        "\nIMPORTANTE: El usuario escribió en ESPAÑOL. Tu respuesta final DEBE estar escrita 100% en español natural "
        "(JAMÁS en inglés) y PROHIBIDO mencionar 'Candidate 1/2/3', 'First-Principles Check' o que estás verificando.\n"
        if _is_spanish_context(messages, pool)
        else ""
    )
    verifier_turn = (
        f"Verification task: Below are {len(pool)} independent candidate answers to the request above.\n"
        "In your <think> block ONLY (keep thinking concise, under 500 words — do NOT re-summarize earlier context):\n"
        "1. First-Principles Check: Verify calculations, edge cases, definitions, and code logic before trusting frequency.\n"
        "2. Inverse Check: Test each distinct conclusion against the original constraints.\n"
        "3. Clean Final Output: Close your thinking and output ONLY the single strictly correct final answer in the EXACT "
        "language used by the user (preserving any required format like JSON, code, or 'the answer is (X)'). "
        "Do NOT invoke any tools, and NEVER output 'Candidate 1/2/3', 'First-Principles Check', or verification notes in the answer.\n"
        + spanish_lock
        + "\n"
        + "\n\n".join(cand_blocks)
    )
    prefix = [dict(m) for m in messages]
    if prefix and prefix[-1].get("role") == "user":
        prefix.append({
            "role": "assistant",
            "content": "(Comparing independent candidate answers for verification.)",
        })
    prefix.append({"role": "user", "content": verifier_turn})
    return prefix


def _trim_logprobs(entries: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    out = []
    for e in entries:
        item = dict(e)
        if "top_logprobs" in item and isinstance(item["top_logprobs"], list):
            item["top_logprobs"] = item["top_logprobs"][:top_k]
        out.append(item)
    return out


def _is_repetitive_spiral(text: str) -> bool:
    """Detect collapsed repetitive reasoning loops via word 4-gram uniqueness over the tail."""
    words = text[-600:].split()
    if len(words) < 64:
        return False
    tail = words[-64:]
    grams = {tuple(tail[i:i + 4]) for i in range(len(tail) - 3)}
    return (len(grams) / (len(tail) - 3)) < 0.42


def _collect_run(
    svc,
    ids,
    thinking,
    tools,
    max_new,
    sampling,
    cancel,
    cand_index: int,
    *,
    conf_window: int = DEEPCONF_WINDOW,
    abort_threshold: float | None = None,
    abort_threshold_fn: Any = None,
    abort_warmup: int = DEEPCONF_WARMUP,
    spiral_guard: bool = False,
    keep_logprobs: bool = False,
    live_reasoning: bool = False,
    pass_cancel: _LinkedEvent | None = None,
) -> Iterator[tuple[str, Any]]:
    """Run one engine pass with live DeepConf confidence tracking, spiral guard & optional live `<think>` stream."""
    cand = Candidate(index=cand_index, prompt_tokens=len(ids))
    tracker = ConfidenceTracker(window=conf_window)
    if pass_cancel is None:
        pass_cancel = _LinkedEvent(cancel)
    last_ping = time.monotonic()
    text_parts, reason_parts = [], []
    reason_tail = ""
    done = None

    for kind, x in svc.run(ids, thinking, tools, max_new, sampling, pass_cancel):
        now = time.monotonic()
        if kind == "ping":
            if now - last_ping >= HEARTBEAT_S:
                yield "ping", None
                last_ping = now
            continue
        if kind == "event":
            ev: Event = x
            cand.events.append(ev)
            if ev.kind == "content" and ev.text:
                text_parts.append(ev.text)
                if keep_logprobs and ev.logprobs:
                    cand.content_logprobs.extend(ev.logprobs)
            elif ev.kind == "reasoning" and ev.text:
                reason_parts.append(ev.text)
                reason_tail = (reason_tail + ev.text)[-700:]
                if keep_logprobs and ev.logprobs:
                    cand.reasoning_logprobs.extend(ev.logprobs)
                if live_reasoning:
                    yield "event", Event("reasoning", ev.text)
                    last_ping = now
            elif ev.kind == "tool_call" and ev.call is not None:
                cand.tool_calls.append(ev.call)

            if ev.logprobs:
                cur_g = tracker.update(ev.logprobs)
                thresh = abort_threshold_fn() if abort_threshold_fn is not None else abort_threshold
                if (
                    thresh is not None
                    and not cand.aborted
                    and not pass_cancel.is_set()
                    and cur_g is not None
                    and tracker.n_tokens >= abort_warmup
                    and (not text_parts or tracker.n_tokens >= abort_warmup * 2)
                    and cur_g < thresh
                ):
                    cand.aborted = True
                    cand.abort_reason = f"low_conf({cur_g:.2f}<{thresh:.2f}@{tracker.n_tokens})"
                    pass_cancel.set()
                elif (
                    spiral_guard
                    and not cand.aborted
                    and not pass_cancel.is_set()
                    and cur_g is not None
                    and tracker.n_tokens >= max(512, abort_warmup)
                    and not text_parts
                    and cur_g < 1.15
                    and _is_repetitive_spiral(reason_tail)
                ):
                    cand.aborted = True
                    cand.abort_reason = f"spiral({cur_g:.2f}@{tracker.n_tokens})"
                    pass_cancel.set()

            if now - last_ping >= HEARTBEAT_S:
                yield "ping", None
                last_ping = now
        elif kind == "done":
            done = x

    cand.content = "".join(text_parts)
    cand.reasoning = "".join(reason_parts)
    cand.confidence_tokens = tracker.n_tokens
    cand.min_group_conf = tracker.effective_min_conf
    cand.mean_conf = tracker.mean_conf
    if done:
        cand.finish = done.get("finish", "stop")
        cand.completion_tokens = int(done.get("completion_tokens") or 0)
        cand.prompt_tokens = int(done.get("prompt_tokens") or len(ids))
        cand.reused = int(done.get("reused") or 0)
        cand.timings = done.get("timings")
        cand.stop_sequence = done.get("stop_sequence")
    yield "_cand", cand


def _extract_python_code(tc: Any) -> str:
    args = getattr(tc, "arguments", None)
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return args
    if isinstance(args, dict):
        return str(args.get("code") or "")
    return ""


def _collect_run_with_python(
    svc,
    messages,
    kw,
    ids,
    thinking,
    max_new,
    sampling,
    cancel,
    cand_index: int,
    *,
    max_python_rounds: int = DEFAULT_MAX_PYTHON_ROUNDS,
    conf_window: int = DEEPCONF_WINDOW,
    abort_threshold: float | None = None,
    abort_threshold_fn: Any = None,
    abort_warmup: int = DEEPCONF_WARMUP,
    spiral_guard: bool = False,
    keep_logprobs: bool = False,
    live_reasoning: bool = False,
    pass_cancel: _LinkedEvent | None = None,
) -> Iterator[tuple[str, Any]]:
    """Run one candidate/verifier pass with transparent sandboxed `run_python` execution."""
    py_tools = [py_sandbox.RUN_PYTHON_TOOL]
    cur_msgs = [dict(m) for m in messages]
    cur_kw = {k: v for k, v in (kw or {}).items() if not k.startswith("_")}
    cur_ids, cur_thinking, cur_max = svc.prepare(
        cur_msgs, py_tools, cur_kw, max_new, guard=svc._loop_guard_on(sampling)
    )
    total_toks = 0
    first_reused = 0
    all_reason_parts: list[str] = []
    last_cand: Candidate | None = None

    for rnd in range(max_python_rounds + 1):
        round_tools = py_tools if rnd < max_python_rounds else None
        if rnd > 0:
            cur_kw = {k: v for k, v in (kw or {}).items() if not k.startswith("_")}
            cur_ids, cur_thinking, cur_max = svc.prepare(
                cur_msgs, round_tools, cur_kw, max_new, guard=svc._loop_guard_on(sampling)
            )
        round_sampling = dict(sampling)
        local_emb = getattr(getattr(svc, "embeddings", None), "path", None)
        emb_path = sampling.get("_embeddings") or local_emb
        keep_parent_emb = bool(emb_path and emb_path == sampling.get("_embeddings") and sampling.get("_keep_embeddings"))
        round_sampling.pop("_embeddings", None)
        round_sampling.pop("_keep_embeddings", None)
        if local_emb and local_emb != emb_path:
            Path(local_emb).unlink(missing_ok=True)
            if getattr(getattr(svc, "embeddings", None), "path", None) == local_emb:
                svc.embeddings.path = None
        if emb_path:
            round_sampling["_embeddings"] = emb_path
            if keep_parent_emb or rnd < max_python_rounds:
                round_sampling["_keep_embeddings"] = True
        round_sampling["_blocked"] = cur_kw.get("_blocked")
        round_sampling["_think_resume"] = cur_kw.get("_think_resume")
        round_sampling["_think_max"] = cur_kw.get("_think_max")

        cand = None
        for kind, payload in _collect_run(
            svc,
            cur_ids,
            cur_thinking,
            round_tools,
            cur_max,
            round_sampling,
            cancel,
            cand_index,
            conf_window=conf_window,
            abort_threshold=abort_threshold,
            abort_threshold_fn=abort_threshold_fn,
            abort_warmup=abort_warmup,
            spiral_guard=spiral_guard,
            keep_logprobs=keep_logprobs,
            live_reasoning=live_reasoning,
            pass_cancel=pass_cancel,
        ):
            if kind == "_cand":
                cand = payload
            else:
                yield kind, payload
        if cand is None:
            break
        total_toks += cand.completion_tokens
        if cand.reasoning:
            all_reason_parts.append(cand.reasoning)
        if rnd == 0:
            first_reused = cand.reused
        last_cand = cand
        if cand.aborted or cancel.is_set() or (pass_cancel is not None and pass_cancel.is_set()):
            break
        py_tcs = [tc for tc in cand.tool_calls if getattr(tc, "name", "") == "run_python"]
        if not py_tcs or rnd >= max_python_rounds:
            break

        # Execute each sandboxed run_python call and feed results back transparently.
        asst_tcs = []
        tool_msgs = []
        for idx_tc, tc in enumerate(py_tcs[:3]):
            code = _extract_python_code(tc)
            result = py_sandbox.run_python_sandboxed(code)
            tc_id = getattr(tc, "id", None) or f"py_{cand_index}_{rnd}_{idx_tc}"
            asst_tcs.append({
                "id": tc_id,
                "type": "function",
                "function": {"name": "run_python", "arguments": json.dumps({"code": code})},
            })
            tool_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "run_python", "content": result})
        cur_msgs.append({"role": "assistant", "content": cand.content or "", "tool_calls": asst_tcs})
        cur_msgs.extend(tool_msgs)

    if last_cand is not None:
        last_cand.completion_tokens = total_toks
        last_cand.reused = first_reused
        if len(all_reason_parts) > 1:
            last_cand.reasoning = "\n".join(all_reason_parts)
        # Internal run_python calls are never leaked to the external client.
        last_cand.tool_calls = [tc for tc in last_cand.tool_calls if getattr(tc, "name", "") != "run_python"]
    yield "_cand", last_cand


def _emit_candidate(
    cand: Candidate,
    client_lp_k: int | None = None,
    *,
    streamed_pass0_reasoning: bool = False,
    is_verifier: bool = False,
) -> Iterator[tuple[str, Any]]:
    """Replay a collected Candidate as standard Service.run events (clean tool calls, no duplicate reasoning)."""
    if cand.reasoning:
        if not streamed_pass0_reasoning:
            if not is_verifier:
                rlp = (
                    _trim_logprobs(cand.reasoning_logprobs, client_lp_k)
                    if (client_lp_k is not None and cand.reasoning_logprobs)
                    else None
                )
                yield "event", Event("reasoning", cand.reasoning, logprobs=rlp)
        elif cand.index != 0 and not is_verifier:
            # Pass 0 reasoning already streamed live; append winning candidate's reasoning (never internal verifier rubric).
            yield "event", Event("reasoning", "\n\n---\n" + cand.reasoning)
    if cand.content:
        clp = (
            _trim_logprobs(cand.content_logprobs, client_lp_k)
            if (client_lp_k is not None and cand.content_logprobs)
            else None
        )
        yield "event", Event("content", cand.content, logprobs=clp)
    for tc in cand.tool_calls:
        yield "event", Event("tool_call", call=tc)


def run_deep(svc, messages, tools, kw, ids, thinking, max_new, sampling, cancel) -> Iterator[tuple[str, Any]]:
    """DeepConf + Best-of-N + Verifier generator matching `Service.run`'s `(kind, payload)` contract."""
    emb_local = getattr(svc, "embeddings", None)
    initial_emb = (sampling or {}).get("_embeddings") or (getattr(emb_local, "path", None) if emb_local is not None else None)
    own_emb = bool(initial_emb and not (sampling or {}).get("_keep_embeddings"))
    if own_emb and emb_local is not None and getattr(emb_local, "path", None) == initial_emb:
        emb_local.path = None
    try:
        yield from _run_deep_inner(svc, messages, tools, kw, ids, thinking, max_new, sampling, cancel, initial_emb)
    finally:
        if own_emb and initial_emb:
            Path(initial_emb).unlink(missing_ok=True)
            if emb_local is not None and getattr(emb_local, "path", None) == initial_emb:
                emb_local.path = None


def _run_deep_inner(
    svc, messages, tools, kw, ids, thinking, max_new, sampling, cancel, initial_emb=None
) -> Iterator[tuple[str, Any]]:
    disconnect_cancel = threading.Event()
    scope_cancel = _LinkedEvent(cancel, disconnect_cancel)
    spawned_threads: list[threading.Thread] = []
    try:
        yield from _run_deep_core(
            svc,
            messages,
            tools,
            kw,
            ids,
            thinking,
            max_new,
            sampling,
            scope_cancel,
            spawned_threads,
            initial_emb=initial_emb,
        )
    finally:
        disconnect_cancel.set()
        for th in spawned_threads:
            if th.is_alive():
                th.join(timeout=1.0)


def _run_deep_core(
    svc,
    messages,
    tools,
    kw,
    ids,
    thinking,
    max_new,
    sampling,
    cancel,
    spawned_threads: list[threading.Thread],
    initial_emb=None,
) -> Iterator[tuple[str, Any]]:
    t0 = time.monotonic()
    opts = deep_options(sampling or {})
    n = opts["n"]

    # Fast single-pass streaming for internal thread compaction / trivial greeting turns:
    # avoids running 3x+1 full passes (~40K+ tokens) on housekeeping summaries while keeping -deep
    # active on all substantive chat turns.
    raw_dl = sampling.get("deep_loop") if isinstance((sampling or {}).get("deep_loop"), dict) else {}
    if not raw_dl.get("force") and is_compaction_request(messages):
        single_sampling = dict(sampling or {})
        if initial_emb:
            single_sampling["_embeddings"] = initial_emb
            single_sampling["_keep_embeddings"] = True
        if thinking and max_new and int(max_new) >= 512 and opts["think_budget_ratio"] > 0.0:
            single_sampling["_req_think_budget"] = max(
                256, min(1024, opts["think_budget_cap"], int(int(max_new) * opts["think_budget_ratio"]))
            )
        print(
            f"[maya] deep_loop: compaction/trivial turn detected ({len(ids)} prompt tok) -> 1-pass fast stream",
            file=sys.stderr,
            flush=True,
        )
        yield from svc.run(ids, thinking, tools, max_new, single_sampling, cancel)
        return

    client_lp_k = _client_logprobs_k(sampling)
    engine_lp_cap = _engine_logprobs_cap(svc)
    engine_multi = _engine_multi(svc)
    deepconf_on = bool(opts["confidence"] and engine_lp_cap >= 1)
    internal_top_k = min(engine_lp_cap, max(opts["top_logprobs"], client_lp_k or 0)) if deepconf_on else None

    if opts["python_tool"] is not None:
        py_enabled = bool(opts["python_tool"])
    else:
        py_enabled = bool(getattr(svc, "deep_python_tool", False) and should_use_python_tool(messages))
    use_python = bool(py_enabled and not tools and opts["max_python_rounds"] > 0)

    raw_blocked = sampling.get("_blocked") if isinstance((sampling or {}).get("_blocked"), dict) else {}
    blocked_tool_names = {k[0] for k in raw_blocked if k != "_keep" and isinstance(k, tuple) and k}
    has_blocked_tools = bool(blocked_tool_names)

    use_parallel = bool(
        opts["parallel"]
        and engine_multi >= 2
        and n >= 2
        and len(ids) <= DEFAULT_PARALLEL_MAX_PROMPT
    )
    # When loop_guard is actively blocking a repeated tool call, hold Pass 0 reasoning until selection
    # so rejected pre-block loop chatter is never leaked to streaming clients.
    live_stream_on = bool((sampling or {}).get("stream") and client_lp_k is None and thinking and not has_blocked_tools)

    base_sampling = dict(sampling or {})
    if initial_emb:
        base_sampling["_embeddings"] = initial_emb
        base_sampling["_keep_embeddings"] = True
    base_sampling["temperature"] = opts["temperature"]
    base_sampling["top_p"] = opts["top_p"]
    if opts["min_p"] > 0.0:
        base_sampling["min_p"] = opts["min_p"]
    if thinking and max_new and int(max_new) >= 512 and opts["think_budget_ratio"] > 0.0:
        base_sampling["_req_think_budget"] = max(
            256, min(opts["think_budget_cap"], int(int(max_new) * opts["think_budget_ratio"]))
        )
    if deepconf_on:
        base_sampling["logprobs"] = True
        base_sampling["top_logprobs"] = internal_top_k
    base_seed = base_sampling.get("seed")
    spiral_guard_on = bool(deepconf_on and opts["abort_ratio"] > 0.0)

    cands: list[Candidate] = []
    total_tokens = 0
    first_reused = 0
    solo_conf_exit = False
    early_tool_agree = False
    early_conf_agree = False
    ref_conf: float | None = None
    streamed_pass0_reasoning = False

    def _run_one_pass(
        i: int,
        pass_cancel: _LinkedEvent,
        abort_fn: Any,
        *,
        live_reasoning: bool = False,
    ) -> Iterator[tuple[str, Any]]:
        pass_sampling = dict(base_sampling)
        # Mild temperature diversity on passes 1..N-1 reduces correlated errors without degrading quality.
        if i > 0 and opts["temperature"] >= 0.6:
            mult = TEMP_LADDER_MULTS[i % len(TEMP_LADDER_MULTS)]
            pass_sampling["temperature"] = round(min(1.25, max(0.5, opts["temperature"] * mult)), 3)
        if isinstance(base_seed, int) and base_seed > 0:
            pass_sampling["seed"] = base_seed + i
        else:
            pass_sampling.pop("seed", None)
        if use_python:
            yield from _collect_run_with_python(
                svc,
                messages,
                kw,
                ids,
                thinking,
                max_new,
                pass_sampling,
                cancel,
                i,
                max_python_rounds=opts["max_python_rounds"],
                conf_window=opts["window"],
                abort_threshold_fn=abort_fn,
                abort_warmup=opts["abort_warmup"],
                spiral_guard=spiral_guard_on,
                keep_logprobs=(client_lp_k is not None),
                live_reasoning=live_reasoning,
                pass_cancel=pass_cancel,
            )
        else:
            yield from _collect_run(
                svc,
                ids,
                thinking,
                tools,
                max_new,
                pass_sampling,
                cancel,
                i,
                conf_window=opts["window"],
                abort_threshold_fn=abort_fn,
                abort_warmup=opts["abort_warmup"],
                spiral_guard=spiral_guard_on,
                keep_logprobs=(client_lp_k is not None),
                live_reasoning=live_reasoning,
                pass_cancel=pass_cancel,
            )

    if use_parallel and not cancel.is_set():
        # Delayed Ladder Hedge + Parallel CoW Batching:
        # Start Pass 0 solo at t=0 (uncontended prefill + peak single-stream tok/s + ~0.15s live <think> TTFT).
        # - If Pass 0 finishes within `hedge_delay_s` (1.2s) with `conf >= solo_exit_conf`, exit in 1 solo pass (`solo-1/1`)
        #   without ever launching Passes 1..N-1.
        # - If Pass 0 is still thinking past `hedge_delay_s` (hard multi-step / `run_python` problem), immediately
        #   join Passes 1..N-1 in parallel via zero-copy CoW Snap cloning so all N run in a single wave!
        use_hedge = bool(
            opts["ladder"]
            and ((deepconf_on and opts["early_exit_conf"] > 0.0 and opts["solo_exit_conf"] > 0.0) or live_stream_on)
        )
        hedge_delay_s = float(opts.get("hedge_delay_s", 1.2)) if use_hedge else 0.0
        min_conf_toks = min(16, opts["window"])

        lock = threading.Lock()
        live_q: queue.Queue[tuple[str, Any] | None] = queue.Queue()
        shared: dict[str, Any] = {
            "ref_conf": ref_conf,
            "completed": [],
            "solo_exit": False,
            "early_tool": False,
            "early_conf": False,
        }
        pass_cancels = [_LinkedEvent(cancel) for _ in range(n)]
        results: list[Candidate | None] = [None] * n
        errors: list[BaseException] = []

        def _abort_fn() -> float | None:
            if not deepconf_on or opts["abort_ratio"] <= 0.0:
                return None
            with lock:
                rc = shared["ref_conf"]
            return (rc * opts["abort_ratio"]) if rc is not None else None

        def _worker(idx: int, stream_live: bool = False) -> None:
            try:
                cand = None
                for kind, payload in _run_one_pass(idx, pass_cancels[idx], _abort_fn, live_reasoning=stream_live):
                    if kind == "_cand":
                        cand = payload
                    elif stream_live:
                        live_q.put((kind, payload))
                results[idx] = cand
                if cand is None:
                    return
                with lock:
                    shared["completed"].append(cand)
                    if (
                        deepconf_on
                        and not cand.aborted
                        and cand.finish == "stop"
                        and _is_usable(cand)
                        and cand.min_group_conf is not None
                        and cand.confidence_tokens >= min_conf_toks
                    ):
                        if shared["ref_conf"] is None or cand.min_group_conf > shared["ref_conf"]:
                            shared["ref_conf"] = cand.min_group_conf

                    if (
                        idx == 0
                        and opts["ladder"]
                        and deepconf_on
                        and not tools
                        and opts["early_exit_conf"] > 0.0
                        and opts["solo_exit_conf"] > 0.0
                        and not cand.aborted
                        and cand.finish == "stop"
                        and _is_usable(cand)
                        and cand.min_group_conf is not None
                        and cand.confidence_tokens >= min_conf_toks
                        and cand.min_group_conf >= opts["solo_exit_conf"]
                    ):
                        shared["solo_exit"] = True
                        for j in range(1, n):
                            if results[j] is None:
                                pass_cancels[j].set()

                    # Live 2/2 early exit across parallel slots: cancel remaining in-flight slots via STOP <rid>.
                    done_ok = [c for c in shared["completed"] if not c.aborted and _is_usable(c)]
                    if len(done_ok) >= 2 and not shared["solo_exit"] and not shared["early_tool"] and not shared["early_conf"]:
                        if tools:
                            sigs = [_tool_signature(c.tool_calls) for c in done_ok]
                            if any(
                                s is not None
                                and not any(name in blocked_tool_names for name, _ in s)
                                and sigs.count(s) >= 2
                                for s in sigs
                            ):
                                shared["early_tool"] = True
                                for j in range(n):
                                    if results[j] is None:
                                        pass_cancels[j].set()
                        elif deepconf_on and opts["early_exit_conf"] > 0.0:
                            hc = [
                                c for c in done_ok
                                if c.finish == "stop"
                                and c.confidence_tokens >= min_conf_toks
                                and c.min_group_conf is not None
                                and c.min_group_conf >= opts["early_exit_conf"]
                            ]
                            if len(hc) >= 2:
                                keys = [extract_consensus_key(c) for c in hc]
                                if any(k is not None and keys.count(k) >= 2 for k in keys):
                                    shared["early_conf"] = True
                                    for j in range(n):
                                        if results[j] is None:
                                            pass_cancels[j].set()
            except BaseException as exc:
                with lock:
                    errors.append(exc)
            finally:
                if stream_live:
                    live_q.put(None)

        def _drain_live_q(block_timeout: float = 0.0) -> bool:
            nonlocal streamed_pass0_reasoning
            saw_eof = False
            if block_timeout > 0.0:
                try:
                    item = live_q.get(timeout=block_timeout)
                except queue.Empty:
                    return False
                items = [item]
            else:
                items = []
            while True:
                try:
                    items.append(live_q.get_nowait())
                except queue.Empty:
                    break
            for it in items:
                if it is None:
                    saw_eof = True
                else:
                    ev_k, ev_p = it
                    if ev_k == "event" and getattr(ev_p, "kind", None) == "reasoning":
                        streamed_pass0_reasoning = True
                    events_out.append((ev_k, ev_p))
            return saw_eof

        events_out: list[tuple[str, Any]] = []
        p0_live = bool(live_stream_on)
        th0 = threading.Thread(target=_worker, args=(0, p0_live), daemon=True)
        spawned_threads.append(th0)
        t_p0 = time.monotonic()
        th0.start()
        p0_eof = not p0_live

        while th0.is_alive() and (time.monotonic() - t_p0) < hedge_delay_s and not cancel.is_set():
            if p0_live and not p0_eof:
                if _drain_live_q(block_timeout=0.04):
                    p0_eof = True
                while events_out:
                    yield events_out.pop(0)
            else:
                th0.join(timeout=0.04)

        if not th0.is_alive():
            th0.join()
            if p0_live and not p0_eof:
                _drain_live_q(block_timeout=0.0)
                p0_eof = True
                while events_out:
                    yield events_out.pop(0)
            if errors:
                raise errors[0]

        if not shared["solo_exit"] and not cancel.is_set() and n > 1:
            # Launch Passes 1..N-1 in waves respecting `engine_multi` (allowing Pass 0 alongside Wave 1 if still active)
            first_wave_cap = max(1, engine_multi - (1 if th0.is_alive() else 0))
            idx_cursor = 1
            while idx_cursor < n:
                if cancel.is_set() or shared["solo_exit"] or shared["early_tool"] or shared["early_conf"]:
                    break
                cap_now = first_wave_cap if idx_cursor == 1 else engine_multi
                wave_idxs = list(range(idx_cursor, min(n, idx_cursor + cap_now)))
                idx_cursor += len(wave_idxs)
                threads = [threading.Thread(target=_worker, args=(idx, False), daemon=True) for idx in wave_idxs]
                spawned_threads.extend(threads)
                for th in threads:
                    th.start()
                watch = ([th0] if th0.is_alive() else []) + threads
                last_ping = time.monotonic()
                while any(th.is_alive() for th in watch):
                    if p0_live and not p0_eof:
                        if _drain_live_q(block_timeout=0.05):
                            p0_eof = True
                        while events_out:
                            yield events_out.pop(0)
                    else:
                        for th in watch:
                            th.join(timeout=0.05)
                    if time.monotonic() - last_ping >= 0.2:
                        yield "ping", None
                        last_ping = time.monotonic()
                if errors:
                    raise errors[0]

        if th0.is_alive():
            while th0.is_alive():
                if p0_live and not p0_eof:
                    if _drain_live_q(block_timeout=0.05):
                        p0_eof = True
                    while events_out:
                        yield events_out.pop(0)
                else:
                    th0.join(timeout=0.05)
        if p0_live and not p0_eof:
            _drain_live_q(block_timeout=0.0)
            while events_out:
                yield events_out.pop(0)
        if errors:
            raise errors[0]

        solo_conf_exit = bool(shared["solo_exit"])
        early_tool_agree = bool(shared["early_tool"])
        early_conf_agree = bool(shared["early_conf"])
        for idx in range(n):
            cand = results[idx]
            if cand is not None and not (solo_conf_exit and idx > 0):
                cands.append(cand)
                total_tokens += cand.completion_tokens
                if idx == 0:
                    first_reused = cand.reused
    elif not use_parallel:
        for i in range(n):
            if cancel.is_set():
                break
            abort_thresh = (
                (ref_conf * opts["abort_ratio"])
                if (deepconf_on and ref_conf is not None and opts["abort_ratio"] > 0.0)
                else None
            )
            pass_cancel = _LinkedEvent(cancel)
            cand = None
            stream_this = bool(live_stream_on and i == 0)
            for kind, payload in _run_one_pass(i, pass_cancel, (lambda t=abort_thresh: t), live_reasoning=stream_this):
                if kind == "_cand":
                    cand = payload
                else:
                    if kind == "event" and getattr(payload, "kind", None) == "reasoning":
                        streamed_pass0_reasoning = True
                    yield kind, payload
            if cand is None:
                break
            cands.append(cand)
            total_tokens += cand.completion_tokens
            if i == 0:
                first_reused = cand.reused

            # Establish / update online early-abort reference from cleanly completed traces.
            if (
                deepconf_on
                and not cand.aborted
                and cand.finish == "stop"
                and _is_usable(cand)
                and cand.min_group_conf is not None
                and cand.confidence_tokens >= min(64, opts["window"])
            ):
                if ref_conf is None or cand.min_group_conf > ref_conf:
                    ref_conf = cand.min_group_conf

            # Solo Pass-0 rock-solid confidence exit (`>= solo_exit_conf`) when enabled.
            if (
                deepconf_on
                and not tools
                and i == 0
                and opts["ladder"]
                and opts["early_exit_conf"] > 0.0
                and opts["solo_exit_conf"] > 0.0
                and _is_usable(cand)
                and cand.finish == "stop"
                and cand.confidence_tokens >= min(16, opts["window"])
                and cand.min_group_conf is not None
                and cand.min_group_conf >= opts["solo_exit_conf"]
            ):
                solo_conf_exit = True
                break

            # Tool-call fast path: if 2/2 passes produce identical non-blocked tool calls, no need for pass 3.
            if tools and i == 1 and len(cands) == 2 and not cands[0].aborted and not cands[1].aborted:
                sig0 = _tool_signature(cands[0].tool_calls)
                sig1 = _tool_signature(cands[1].tool_calls)
                if (
                    sig0 is not None
                    and sig0 == sig1
                    and not any(name in blocked_tool_names for name, _ in sig0)
                ):
                    early_tool_agree = True
                    break

            # High-confidence 2/2 early exit on text: when Pass 1 & Pass 2 agree on the exact consensus key
            # with strong DeepConf confidence (>= early_exit_conf over >= 1 full window), Pass 3 is redundant.
            if (
                deepconf_on
                and not tools
                and i == 1
                and n >= 3
                and len(cands) == 2
                and opts["early_exit_conf"] > 0.0
                and _is_usable(cands[0])
                and _is_usable(cands[1])
                and cands[0].finish == "stop"
                and cands[1].finish == "stop"
                and cands[0].confidence_tokens >= opts["window"]
                and cands[1].confidence_tokens >= opts["window"]
                and cands[0].min_group_conf is not None
                and cands[1].min_group_conf is not None
                and cands[0].min_group_conf >= opts["early_exit_conf"]
                and cands[1].min_group_conf >= opts["early_exit_conf"]
            ):
                k0 = extract_consensus_key(cands[0])
                k1 = extract_consensus_key(cands[1])
                if k0 is not None and k0 == k1:
                    early_conf_agree = True
                    break

    if cancel.is_set() or not cands:
        yield "done", {
            "finish": "cancel" if cancel.is_set() else "stop",
            "completion_tokens": total_tokens,
            "prompt_tokens": len(ids),
            "reused": first_reused,
        }
        return

    pool_for_vote = cands
    if has_blocked_tools:
        # If loop_guard was actively blocking a looping tool and at least one surviving pass broke out cleanly
        # (either with a direct final text answer or with a non-blocked tool), never let a stuck tool-name pass win.
        escaped = [
            c for c in cands
            if _is_usable(c) and not any(getattr(tc, "name", None) in blocked_tool_names for tc in c.tool_calls)
        ]
        if escaped:
            pool_for_vote = escaped

    winner, unanimous, win_key, win_posterior, win_count = select_majority_candidate(
        pool_for_vote, cisc_beta=opts["cisc_beta"], return_posterior=True
    )
    any_tools = any(c.tool_calls for c in pool_for_vote if not c.aborted)
    surviving_usable = [c for c in pool_for_vote if _is_usable(c)]
    high_posterior_agree = bool(
        deepconf_on
        and win_key is not None
        and win_count >= 2
        and win_posterior >= CISC_HIGH_POSTERIOR
        and winner.min_group_conf is not None
        and opts["early_exit_conf"] > 0.0
        and winner.min_group_conf >= opts["early_exit_conf"]
    )
    use_verifier = (
        opts["verifier"]
        and not solo_conf_exit
        and not unanimous
        and not early_tool_agree
        and not early_conf_agree
        and not high_posterior_agree
        and not any_tools
        and len(surviving_usable) >= 2
        and (bool(raw_dl.get("force_verifier")) or _needs_objective_verification(messages, surviving_usable, deepconf_on))
        and not cancel.is_set()
    )

    verifier_used = False
    verifier_won = False
    final_cand = winner

    if use_verifier:
        verifier_used = True
        verify_messages = build_verifier_messages(
            messages, cands, opts["max_snippet_chars"], max_reasoning=opts["max_reasoning_chars"]
        )
        verify_kw = {k: v for k, v in (kw or {}).items() if not k.startswith("_")}
        verify_sampling = {
            k: v for k, v in (sampling or {}).items()
            if k not in (
                "_prefill", "_blocked", "_think_resume", "_think_max", "_req_think_budget",
                "_embeddings", "_keep_embeddings",
                "stop", "stop_sequences", "seed", "logprobs", "top_logprobs",
            )
        }
        verify_sampling["temperature"] = opts["verifier_temperature"]
        verify_sampling["top_p"] = opts["top_p"]
        if opts["min_p"] > 0.0:
            verify_sampling["min_p"] = opts["min_p"]
        if thinking and max_new and int(max_new) >= 512 and opts["think_budget_ratio"] > 0.0:
            verify_sampling["_req_think_budget"] = max(
                256, min(opts["think_budget_cap"], int(int(max_new) * opts["think_budget_ratio"]))
            )
        if client_lp_k is not None:
            verify_sampling["logprobs"] = True
            verify_sampling["top_logprobs"] = client_lp_k

        v_cand = None
        if use_python:
            # Share exact `[RUN_PYTHON_TOOL]` prompt prefix with candidate passes AND let Verifier run Python!
            for kind, payload in _collect_run_with_python(
                svc,
                verify_messages,
                verify_kw,
                ids,
                thinking,
                max_new,
                verify_sampling,
                cancel,
                len(cands),
                max_python_rounds=min(2, opts["max_python_rounds"]),
                keep_logprobs=(client_lp_k is not None),
            ):
                if kind == "_cand":
                    v_cand = payload
                else:
                    yield kind, payload
        else:
            v_ids, v_thinking, v_max_new = svc.prepare(
                verify_messages, tools, verify_kw, max_new, guard=svc._loop_guard_on(verify_sampling)
            )
            verify_sampling["_blocked"] = verify_kw.get("_blocked")
            verify_sampling["_think_resume"] = verify_kw.get("_think_resume")
            verify_sampling["_think_max"] = verify_kw.get("_think_max")
            for kind, payload in _collect_run(
                svc,
                v_ids,
                v_thinking,
                None,
                v_max_new,
                verify_sampling,
                cancel,
                len(cands),
                keep_logprobs=(client_lp_k is not None),
            ):
                if kind == "_cand":
                    v_cand = payload
                else:
                    yield kind, payload

        if v_cand is not None:
            total_tokens += v_cand.completion_tokens
            # Validate Verifier output: reject tool calls, leaked 'Candidate 1/2/3' / 'First-Principles Check'
            # rubric spillover, repetitive answer loops, and English language drift on Spanish turns.
            cleaned_v = _sanitize_and_validate_verifier(v_cand, messages, pool_for_vote)
            if cleaned_v is not None:
                v_cand.content = cleaned_v
                final_cand = v_cand
                verifier_won = True

    if cancel.is_set():
        yield "done", {
            "finish": "cancel",
            "completion_tokens": total_tokens,
            "prompt_tokens": len(ids),
            "reused": first_reused,
        }
        return

    elapsed = time.monotonic() - t0
    aborted_n = sum(1 for c in cands if c.aborted)
    mode_tag = (
        "solo-1/1" if solo_conf_exit else
        "tool-2/2" if early_tool_agree else
        "deepconf-2/2" if early_conf_agree else
        "cisc-posterior" if high_posterior_agree else
        "unanimous" if unanimous else
        "verifier" if verifier_won else
        "verifier-fallback" if verifier_used else
        "cisc-vote" if deepconf_on else
        "majority"
    )
    conf_str = ""
    if deepconf_on:
        items = []
        for c in cands:
            v = f"{c.min_group_conf:.2f}" if c.min_group_conf is not None else "-"
            items.append(v + ("*" if c.aborted else ""))
        conf_str = f" conf=[{','.join(items)}] aborted={aborted_n}"
    print(
        f"[maya] deep_loop: n={len(cands)}/{n} mode={mode_tag}{conf_str} "
        f"tokens={total_tokens} ({elapsed:.1f}s)",
        file=sys.stderr,
        flush=True,
    )

    yield from _emit_candidate(
        final_cand,
        client_lp_k=client_lp_k,
        streamed_pass0_reasoning=streamed_pass0_reasoning,
        is_verifier=verifier_won,
    )
    done_payload = {
        "finish": final_cand.finish,
        "completion_tokens": total_tokens,
        "prompt_tokens": len(ids),
        "reused": first_reused,
    }
    if final_cand.timings is not None:
        done_payload["timings"] = final_cand.timings
    if final_cand.stop_sequence is not None:
        done_payload["stop_sequence"] = final_cand.stop_sequence
    yield "done", done_payload
