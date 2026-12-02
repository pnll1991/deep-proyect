"""serve/deep_loop.py - DeepConf + Best-of-N + Verifier test-time compute loop (`<model>-deep`).

Combines native GPU top-k logprobs from `maya-ik2` with Meta AI / UCSD DeepConf (ICLR 2026)
and empirical Best-of-3 + Verifier test-time scaling calibrated on Inkling-2-Mini:
  - Greedy baseline (temp=0.0, 1 pass):      74.29% (MMLU-Pro paired A/B, N=70)
  - Official sampling (temp=1.0, 1 pass):    76.29% (+2.0 pts)
  - Best-of-3 majority vote (temp=1.0):      78.57% (+4.3 pts)
  - Best-of-3 + Verifier on disagreements:   81.43% (+7.1 pts)

How v3 DeepConf works:
  1. Triggered when a request names `<model>-deep` (or passes `"deep_loop": true` / `{...}`).
  2. When the engine advertises native logprobs (`engine.info["logprobs"] >= 1`), internally
     enables `logprobs=True, top_logprobs=5` per candidate pass (stripped before emitting to
     clients that did not request logprobs).
  3. Tracks streaming token confidence `c_t = -(1/k) * sum(max(-20, top_lp_j))` over a
     128-token sliding window (`min_group_conf`, DeepConf's Lowest Group Confidence).
  4. **DeepConf-online early abort:** once a prior pass completes cleanly with reference
     confidence `ref_conf`, any subsequent pass whose 128-token window drops below
     `abort_ratio * ref_conf` after warmup (256 tokens) is aborted immediately via a per-pass
     cancel handle — stopping low-confidence / spiraling traces mid-stream.
  5. **DeepConf-offline confidence-weighted voting:** surviving completed candidates vote
     weighted by `min_group_conf`. Unanimous surviving candidates skip the Verifier; on tool
     turns, 2/2 identical tool calls exit early; on text disagreements or open-ended answers,
     a focused Verifier (`temperature=0.3`, `tools=None`, non-aborted candidates ordered by
     confidence) adjudicates, with safe fallback to the confidence-weighted winner on empty
     verifier output.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import json
import math
import os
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
DEFAULT_VERIFIER_TEMP = 0.3
DEFAULT_MAX_SNIPPET_CHARS = 2400
DEFAULT_MAX_REASONING_CHARS = 800
DEFAULT_THINK_BUDGET_RATIO = 0.75
DEFAULT_THINK_BUDGET_CAP = 3072
DEFAULT_PARALLEL_MAX_PROMPT = 8192
DEFAULT_MAX_PYTHON_ROUNDS = 2
HEARTBEAT_S = 2.0

# DeepConf defaults (calibrated empirically on Inkling-2-Mini softcap=30, vocab=200K)
DEEPCONF_TOP_K = 5
DEEPCONF_WINDOW = 128
DEEPCONF_WARMUP = 512
DEEPCONF_ABORT_RATIO = 0.78
DEEPCONF_EARLY_EXIT_CONF = 3.85
DEEPCONF_LP_FLOOR = -20.0
DEEPCONF_MIN_WEIGHT = 0.05

_MC_RE = re.compile(r"answer\s+is\s*[:*]*\s*\(?([A-J])\)?[\*\.]?", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]{1,120})\}")
_COMPACTION_RE = re.compile(
    r"(?:compaction|compact\s+(?:the\s+|this\s+)?(?:context|conversation|history|thread)"
    r"|summariz(?:e|ing|ation)|conversation\s+summary|structured\s+summary|detailed\s+summary"
    r"|update\s+(?:the\s+|this\s+)?summary|previous\s+summary|summary\s+for\s+(?:the\s+)?next"
    r"|context\s+window|handoff\s+summary|resumen\s+de\s+la\s+conversaci[oó]n|compactar\s+el\s+contexto)",
    re.IGNORECASE,
)
_TRIVIAL_CHAT_RE = re.compile(
    r"^\s*(?:hola|hi|hello|hey|buenas|buen\s+d[ií]a|ok|okay|dale|listo|gracias|thanks|thx|joya|genial|perfecto|si|s[ií]|no)[\s!?.¡¿]*$",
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


def deep_options(req: dict) -> dict[str, Any]:
    """Resolve effective deep-loop + DeepConf parameters from a request."""
    raw = req.get("deep_loop") if isinstance(req.get("deep_loop"), dict) else {}
    try:
        n = int(raw.get("n", DEFAULT_N))
    except (TypeError, ValueError):
        n = DEFAULT_N
    n = max(MIN_N, min(MAX_N, n))

    req_temp = req.get("temperature")
    if "temperature" in raw and raw["temperature"] is not None:
        temp = float(raw["temperature"])
    elif isinstance(req_temp, (int, float)) and req_temp > 0:
        temp = float(req_temp)
    else:
        # In deep mode, default/greedy (None or 0) upgrades to official Inkling sampling (1.0)
        # so the N candidates actually explore distinct reasoning paths.
        temp = DEFAULT_TEMP

    req_top_p = req.get("top_p")
    if "top_p" in raw and raw["top_p"] is not None:
        top_p = float(raw["top_p"])
    elif isinstance(req_top_p, (int, float)) and 0 < req_top_p <= 1.0:
        top_p = float(req_top_p)
    else:
        top_p = DEFAULT_TOP_P

    v_temp = float(raw.get("verifier_temperature", DEFAULT_VERIFIER_TEMP))
    verifier = bool(raw.get("verifier", True))
    max_snippet = max(400, min(8000, int(raw.get("max_snippet_chars", DEFAULT_MAX_SNIPPET_CHARS))))
    max_reasoning = max(0, min(4000, int(raw.get("max_reasoning_chars", DEFAULT_MAX_REASONING_CHARS))))
    think_budget_ratio = max(0.0, min(0.95, float(raw.get("think_budget_ratio", DEFAULT_THINK_BUDGET_RATIO))))
    think_budget_cap = max(256, int(raw.get("think_budget_cap", DEFAULT_THINK_BUDGET_CAP)))
    confidence = bool(raw.get("confidence", True))
    top_k = max(1, min(20, int(raw.get("top_logprobs", DEEPCONF_TOP_K))))
    window = max(8, min(1024, int(raw.get("window", DEEPCONF_WINDOW))))
    abort_warmup = max(window, min(4096, int(raw.get("abort_warmup", DEEPCONF_WARMUP))))
    abort_ratio = max(0.0, min(0.95, float(raw.get("abort_ratio", DEEPCONF_ABORT_RATIO))))
    early_exit_conf = max(0.0, float(raw.get("early_exit_conf", DEEPCONF_EARLY_EXIT_CONF)))
    parallel = bool(raw.get("parallel", True))
    python_tool = raw.get("python_tool") if "python_tool" in raw else None
    max_python_rounds = max(0, min(4, int(raw.get("max_python_rounds", DEFAULT_MAX_PYTHON_ROUNDS))))
    return {
        "n": n,
        "temperature": temp,
        "top_p": top_p,
        "verifier": verifier,
        "verifier_temperature": v_temp,
        "max_snippet_chars": max_snippet,
        "max_reasoning_chars": max_reasoning,
        "think_budget_ratio": think_budget_ratio,
        "think_budget_cap": think_budget_cap,
        "confidence": confidence,
        "top_logprobs": top_k,
        "window": window,
        "abort_warmup": abort_warmup,
        "abort_ratio": abort_ratio,
        "early_exit_conf": early_exit_conf,
        "parallel": parallel,
        "python_tool": python_tool,
        "max_python_rounds": max_python_rounds,
    }


def token_confidence(entry: dict[str, Any]) -> float | None:
    """DeepConf per-token confidence c_t = -(1/k) * sum_j max(-20, top_lp_j).

    Higher values indicate a sharper (more confident) distribution over the vocabulary;
    lower values indicate flat/uncertain next-token probabilities.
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
            return -sum(vals) / len(vals)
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
    """Per-pass cancel event that fires when either parent cancel OR online early-abort triggers."""

    def __init__(self, parent: Any):
        self._parent = parent
        self._local = threading.Event()

    def is_set(self) -> bool:
        return self._local.is_set() or (self._parent is not None and self._parent.is_set())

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
        norm = re.sub(r"\s+", "", boxed[-1]).lower()
        return ("boxed", norm)
    if len(text) <= 240:
        norm = re.sub(r"\s+", " ", text).strip(" .").lower()
        return ("short", norm)
    return None


def _candidate_weight(cand: Candidate, use_conf: bool) -> float:
    if cand.aborted:
        return 0.0
    if use_conf and cand.min_group_conf is not None and cand.confidence_tokens > 0:
        return max(DEEPCONF_MIN_WEIGHT, float(cand.min_group_conf))
    return 1.0


def _is_usable(cand: Candidate) -> bool:
    return (not cand.aborted) and (bool(cand.content and cand.content.strip()) or bool(cand.tool_calls))


def pick_best_candidate(cands: list[Candidate], preferred_key: tuple[str, Any] | None = None) -> Candidate:
    """Choose the cleanest, highest-confidence candidate (optionally filtered to `preferred_key`)."""
    pool = cands
    if preferred_key is not None:
        matched = [c for c in cands if extract_consensus_key(c) == preferred_key]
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


def select_majority_candidate(cands: list[Candidate]) -> tuple[Candidate, bool, tuple[str, Any] | None]:
    """DeepConf confidence-weighted vote over surviving usable candidates.

    Returns `(best_candidate, is_unanimous, winning_key)`.
    Truncated empty passes (`content == ""` and no tool calls) and online-aborted passes are excluded
    from the quorum when at least one usable candidate exists, preventing empty truncations from
    triggering unnecessary Verifier passes.
    When no candidate carries logprob confidence, reduces identically to unweighted majority vote.
    """
    surviving = [c for c in cands if _is_usable(c)]
    if not surviving:
        surviving = [c for c in cands if not c.aborted] or cands

    use_conf = any(c.min_group_conf is not None and c.confidence_tokens > 0 for c in surviving)
    keys = [extract_consensus_key(c) for c in surviving]
    valid_pairs = [(c, k) for c, k in zip(surviving, keys) if k is not None]

    # Unanimous across all non-aborted surviving candidates (including single high-conf survivor
    # when every competing pass was pruned by DeepConf online early-abort).
    if valid_pairs and len(valid_pairs) == len(surviving) and len({k for _, k in valid_pairs}) == 1:
        only_key = valid_pairs[0][1]
        return pick_best_candidate(surviving, only_key), True, only_key

    if valid_pairs:
        if use_conf:
            weights: dict[tuple[str, Any], float] = {}
            counts: Counter[tuple[str, Any]] = Counter()
            for c, k in valid_pairs:
                weights[k] = weights.get(k, 0.0) + _candidate_weight(c, True)
                counts[k] += 1
            ranked = sorted(weights.items(), key=lambda kv: (-kv[1], -counts[kv[0]]))
            top_key, top_w = ranked[0]
            is_tie = len(ranked) > 1 and abs(top_w - ranked[1][1]) <= 1e-6
            if not is_tie:
                return pick_best_candidate(surviving, top_key), False, top_key
        else:
            counts = Counter(k for _, k in valid_pairs)
            top_key, top_cnt = counts.most_common(1)[0]
            is_tie = len(counts) > 1 and counts.most_common(2)[0][1] == counts.most_common(2)[1][1]
            if not is_tie and top_cnt >= 2:
                return pick_best_candidate(surviving, top_key), False, top_key

    return pick_best_candidate(surviving), False, None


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


def build_verifier_messages(
    messages: list[dict],
    cands: list[Candidate],
    max_snippet: int,
    max_reasoning: int = DEFAULT_MAX_REASONING_CHARS,
) -> list[dict]:
    """Build a KV-prefix-preserving adversarial verifier prompt from original messages + surviving candidates.

    Preserves `messages` verbatim as the leading prefix so the engine reuses 100% of the hot KV cache
    of the conversation (>3,800 tok/s) instead of re-prefilling from token 0.
    """
    # Drop aborted / low-confidence pruned traces from verifier context so the verifier stays crisp.
    pool = [c for c in cands if not c.aborted and c.content and c.content.strip()]
    if not pool:
        pool = [c for c in cands if not c.aborted] or cands
    if any(c.min_group_conf is not None for c in pool):
        pool = sorted(pool, key=lambda c: (-(c.min_group_conf if c.min_group_conf is not None else -1.0), c.index))

    cand_blocks = []
    for idx, c in enumerate(pool, 1):
        key = extract_consensus_key(c)
        tag = f" [extracted: {key[1]}]" if (key and key[0] in ("mc", "boxed")) else ""
        parts = []
        if max_reasoning > 0 and c.reasoning and c.reasoning.strip():
            parts.append(f"Reasoning excerpt:\n{_clip_snippet(c.reasoning, max_reasoning)}")
        parts.append(f"Answer:\n{_clip_snippet(c.content, max_snippet)}")
        cand_blocks.append(f"### Candidate {idx}{tag}\n" + "\n\n".join(parts))

    verifier_turn = (
        f"Verification task: Below are {len(pool)} independent candidate answers to the request above. "
        "Carefully verify every fact, calculation, logical step, and code detail from first principles. "
        "Do NOT blindly follow a majority vote if you spot an error.\n"
        "Output ONLY the single best, strictly correct final answer, strictly preserving the language, tone, "
        "and output format requested above (e.g., exact JSON, code, or multiple-choice ending like "
        '"the answer is (X)"). Do NOT refer to the candidates or mention that you are verifying.\n\n'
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
    keep_logprobs: bool = False,
    pass_cancel: _LinkedEvent | None = None,
) -> Iterator[tuple[str, Any]]:
    """Run one engine pass with live DeepConf confidence tracking & optional online early abort."""
    cand = Candidate(index=cand_index, prompt_tokens=len(ids))
    tracker = ConfidenceTracker(window=conf_window)
    if pass_cancel is None:
        pass_cancel = _LinkedEvent(cancel)
    last_ping = time.monotonic()
    text_parts, reason_parts = [], []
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
                if keep_logprobs and ev.logprobs:
                    cand.reasoning_logprobs.extend(ev.logprobs)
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
    keep_logprobs: bool = False,
    pass_cancel: _LinkedEvent | None = None,
) -> Iterator[tuple[str, Any]]:
    """Run one candidate pass with transparent sandboxed `run_python` execution (up to `max_python_rounds`)."""
    py_tools = [py_sandbox.RUN_PYTHON_TOOL]
    cur_msgs = [dict(m) for m in messages]
    cur_kw = {k: v for k, v in (kw or {}).items() if not k.startswith("_")}
    cur_ids, cur_thinking, cur_max = svc.prepare(
        cur_msgs, py_tools, cur_kw, max_new, guard=svc._loop_guard_on(sampling)
    )
    total_toks = 0
    first_reused = 0
    py_calls = 0
    last_cand: Candidate | None = None

    for rnd in range(max_python_rounds + 1):
        round_tools = py_tools if rnd < max_python_rounds else None
        if rnd > 0:
            cur_kw = {k: v for k, v in (kw or {}).items() if not k.startswith("_")}
            cur_ids, cur_thinking, cur_max = svc.prepare(
                cur_msgs, round_tools, cur_kw, max_new, guard=svc._loop_guard_on(sampling)
            )
        round_sampling = dict(sampling)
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
            keep_logprobs=keep_logprobs,
            pass_cancel=pass_cancel,
        ):
            if kind == "_cand":
                cand = payload
            else:
                yield kind, payload
        if cand is None:
            break
        total_toks += cand.completion_tokens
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
            py_calls += 1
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
        # Internal run_python calls are never leaked to the external client.
        last_cand.tool_calls = [tc for tc in last_cand.tool_calls if getattr(tc, "name", "") != "run_python"]
    yield "_cand", last_cand


def _emit_candidate(cand: Candidate, client_lp_k: int | None = None) -> Iterator[tuple[str, Any]]:
    """Replay a collected Candidate as standard Service.run events (clean tool calls, no duplicate partials)."""
    if cand.reasoning:
        rlp = _trim_logprobs(cand.reasoning_logprobs, client_lp_k) if (client_lp_k is not None and cand.reasoning_logprobs) else None
        yield "event", Event("reasoning", cand.reasoning, logprobs=rlp)
    if cand.content:
        clp = _trim_logprobs(cand.content_logprobs, client_lp_k) if (client_lp_k is not None and cand.content_logprobs) else None
        yield "event", Event("content", cand.content, logprobs=clp)
    for tc in cand.tool_calls:
        yield "event", Event("tool_call", call=tc)


def run_deep(svc, messages, tools, kw, ids, thinking, max_new, sampling, cancel) -> Iterator[tuple[str, Any]]:
    """DeepConf + Best-of-N + Verifier generator matching `Service.run`'s `(kind, payload)` contract."""
    t0 = time.monotonic()
    opts = deep_options(sampling or {})
    n = opts["n"]

    # Fast single-pass streaming for internal thread compaction / conversation summarization turns:
    # avoids running 3x+1 full passes (~40K+ tokens) on housekeeping summaries while keeping -deep
    # active on all normal chat turns.
    raw_dl = sampling.get("deep_loop") if isinstance((sampling or {}).get("deep_loop"), dict) else {}
    if not raw_dl.get("force") and is_compaction_request(messages):
        single_sampling = dict(sampling or {})
        if thinking and max_new and int(max_new) >= 512 and opts["think_budget_ratio"] > 0.0:
            single_sampling["_req_think_budget"] = max(
                256, min(1024, opts["think_budget_cap"], int(int(max_new) * opts["think_budget_ratio"]))
            )
        print(f"[maya] deep_loop: compaction/summary detected ({len(ids)} prompt tok) -> 1-pass fast stream",
              file=sys.stderr, flush=True)
        yield from svc.run(ids, thinking, tools, max_new, single_sampling, cancel)
        return

    client_lp_k = _client_logprobs_k(sampling)
    engine_lp_cap = _engine_logprobs_cap(svc)
    engine_multi = _engine_multi(svc)
    deepconf_on = bool(opts["confidence"] and engine_lp_cap >= 1)
    internal_top_k = min(engine_lp_cap, max(opts["top_logprobs"], client_lp_k or 0)) if deepconf_on else None
    use_python = bool(
        (opts["python_tool"] if opts["python_tool"] is not None else getattr(svc, "deep_python_tool", False))
        and not tools
        and opts["max_python_rounds"] > 0
    )
    use_parallel = bool(
        opts["parallel"]
        and engine_multi >= 2
        and n >= 2
        and len(ids) <= DEFAULT_PARALLEL_MAX_PROMPT
    )

    base_sampling = dict(sampling or {})
    base_sampling["temperature"] = opts["temperature"]
    base_sampling["top_p"] = opts["top_p"]
    if thinking and max_new and int(max_new) >= 512 and opts["think_budget_ratio"] > 0.0:
        base_sampling["_req_think_budget"] = max(
            256, min(opts["think_budget_cap"], int(int(max_new) * opts["think_budget_ratio"]))
        )
    if deepconf_on:
        base_sampling["logprobs"] = True
        base_sampling["top_logprobs"] = internal_top_k
    base_seed = base_sampling.get("seed")

    cands: list[Candidate] = []
    total_tokens = 0
    first_reused = 0
    early_tool_agree = False
    early_conf_agree = False
    ref_conf: float | None = None

    def _run_one_pass(i: int, pass_cancel: _LinkedEvent, abort_fn: Any) -> Iterator[tuple[str, Any]]:
        pass_sampling = dict(base_sampling)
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
                keep_logprobs=(client_lp_k is not None),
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
                keep_logprobs=(client_lp_k is not None),
                pass_cancel=pass_cancel,
            )

    if use_parallel:
        # Parallel multi-slot batching (e.g. --parallel 3): launch up to min(n, engine_multi) passes together
        # so the GPU shares dense projections & MoE reads across all slots, while preserving per-slot STOP <rid>
        # for both DeepConf online early-abort and live 2/2 high-confidence early-exit.
        lock = threading.Lock()
        shared: dict[str, Any] = {
            "ref_conf": None,
            "completed": [],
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

        def _worker(idx: int) -> None:
            try:
                cand = None
                for kind, payload in _run_one_pass(idx, pass_cancels[idx], _abort_fn):
                    if kind == "_cand":
                        cand = payload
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
                        and cand.confidence_tokens >= min(64, opts["window"])
                    ):
                        if shared["ref_conf"] is None or cand.min_group_conf > shared["ref_conf"]:
                            shared["ref_conf"] = cand.min_group_conf

                    # Live 2/2 early exit across parallel slots: cancel remaining in-flight slots via STOP <rid>.
                    done_ok = [c for c in shared["completed"] if not c.aborted and _is_usable(c)]
                    if len(done_ok) >= 2 and not shared["early_tool"] and not shared["early_conf"]:
                        if tools:
                            sigs = [_tool_signature(c.tool_calls) for c in done_ok]
                            if any(s is not None and sigs.count(s) >= 2 for s in sigs):
                                shared["early_tool"] = True
                                for j in range(n):
                                    if results[j] is None:
                                        pass_cancels[j].set()
                        elif deepconf_on and opts["early_exit_conf"] > 0.0:
                            hc = [
                                c for c in done_ok
                                if c.finish == "stop"
                                and c.confidence_tokens >= opts["window"]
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

        wave_size = min(n, engine_multi)
        for wave_start in range(0, n, wave_size):
            if cancel.is_set() or shared["early_tool"] or shared["early_conf"]:
                break
            wave_idxs = list(range(wave_start, min(n, wave_start + wave_size)))
            threads = [threading.Thread(target=_worker, args=(idx,), daemon=True) for idx in wave_idxs]
            for th in threads:
                th.start()
            while any(th.is_alive() for th in threads):
                for th in threads:
                    th.join(timeout=0.2)
                yield "ping", None
            if errors:
                raise errors[0]

        early_tool_agree = bool(shared["early_tool"])
        early_conf_agree = bool(shared["early_conf"])
        for idx, cand in enumerate(results):
            if cand is not None:
                cands.append(cand)
                total_tokens += cand.completion_tokens
                if idx == 0:
                    first_reused = cand.reused
    else:
        for i in range(n):
            if cancel.is_set():
                break
            abort_thresh = (ref_conf * opts["abort_ratio"]) if (deepconf_on and ref_conf is not None and opts["abort_ratio"] > 0.0) else None
            pass_cancel = _LinkedEvent(cancel)
            cand = None
            for kind, payload in _run_one_pass(i, pass_cancel, (lambda t=abort_thresh: t)):
                if kind == "_cand":
                    cand = payload
                else:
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

            # Tool-call fast path: if 2/2 passes produce identical tool calls, no need for pass 3.
            if tools and i == 1 and len(cands) == 2 and not cands[0].aborted and not cands[1].aborted:
                sig0 = _tool_signature(cands[0].tool_calls)
                sig1 = _tool_signature(cands[1].tool_calls)
                if sig0 is not None and sig0 == sig1:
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

    winner, unanimous, win_key = select_majority_candidate(cands)
    any_tools = any(c.tool_calls for c in cands if not c.aborted)
    surviving_usable = [c for c in cands if _is_usable(c)]
    use_verifier = (
        opts["verifier"]
        and not unanimous
        and not early_tool_agree
        and not early_conf_agree
        and not any_tools
        and len(surviving_usable) >= 2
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
                "stop", "stop_sequences", "seed", "logprobs", "top_logprobs",
            )
        }
        verify_sampling["temperature"] = opts["verifier_temperature"]
        verify_sampling["top_p"] = opts["top_p"]
        if thinking and max_new and int(max_new) >= 512 and opts["think_budget_ratio"] > 0.0:
            verify_sampling["_req_think_budget"] = max(
                256, min(opts["think_budget_cap"], int(int(max_new) * opts["think_budget_ratio"]))
            )
        if client_lp_k is not None:
            verify_sampling["logprobs"] = True
            verify_sampling["top_logprobs"] = client_lp_k

        v_ids, v_thinking, v_max_new = svc.prepare(
            verify_messages, tools, verify_kw, max_new, guard=svc._loop_guard_on(verify_sampling)
        )
        verify_sampling["_blocked"] = verify_kw.get("_blocked")
        verify_sampling["_think_resume"] = verify_kw.get("_think_resume")
        verify_sampling["_think_max"] = verify_kw.get("_think_max")

        v_cand = None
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
            if v_cand.content and v_cand.content.strip():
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
        "tool-2/2" if early_tool_agree else
        "deepconf-2/2" if early_conf_agree else
        "unanimous" if unanimous else
        "verifier" if verifier_won else
        "verifier-fallback" if verifier_used else
        "deepconf-vote" if deepconf_on else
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

    yield from _emit_candidate(final_cand, client_lp_k=client_lp_k)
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
