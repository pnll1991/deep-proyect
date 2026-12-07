"""Unit tests for serve/deep_loop.py (DeepConf + Best-of-N + Verifier test-time compute loop)."""
from __future__ import annotations

from dataclasses import dataclass
import os
import threading
from types import SimpleNamespace
import unittest

from serve import deep_loop
from serve.frontend import Event


@dataclass
class FakeToolCall:
    id: str
    name: str
    arguments: dict


def _mk_lp_entries(n: int, avg_top_lp: float, k: int = 5) -> list[dict]:
    """Create `n` synthetic OpenAI logprob entries whose DeepConf c_t == -avg_top_lp."""
    tops = [{"token": f"t{j}", "logprob": avg_top_lp} for j in range(k)]
    return [{"token": "x", "logprob": avg_top_lp, "top_logprobs": list(tops)} for _ in range(n)]


class FakeService:
    def __init__(self, scripted_runs, engine_logprobs: int | None = None, engine_multi: int = 0):
        self.scripted = list(scripted_runs)
        self.calls = []
        self.prepare_calls = []
        self.aborted_passes = []
        self.embeddings = threading.local()
        self._lock = threading.Lock()
        if engine_logprobs is not None or engine_multi:
            info = {"logprobs": engine_logprobs} if engine_logprobs is not None else {}
            self.engine = SimpleNamespace(info=info, multi=engine_multi)

    def _loop_guard_on(self, req):
        return True

    def prepare(self, messages, tools, kw, max_new, guard=True):
        self.prepare_calls.append({"messages": [dict(m) for m in messages], "tools": tools, "max_new": max_new})
        return [1, 2, 3], True, max_new

    def run(self, ids, thinking, tools, max_new, sampling, cancel):
        emb = (sampling or {}).get("_embeddings") or getattr(self.embeddings, "path", None)
        emb_exists = bool(emb and os.path.exists(emb))
        try:
            with self._lock:
                idx = len(self.calls)
                self.calls.append({
                    "ids": ids,
                    "tools": tools,
                    "sampling": dict(sampling or {}),
                    "emb": emb,
                    "emb_exists": emb_exists,
                })
                step = self.scripted[idx]
            if emb and not emb_exists:
                raise ValueError("cannot read the pictures' file")
            emitted_tokens = 0
            # Optional multi-chunk stream for testing online early abort mid-generation
            if "chunks" in step:
                for ch_kind, ch_text, ch_lp in step["chunks"]:
                    if cancel.is_set():
                        self.aborted_passes.append((idx, emitted_tokens))
                        yield "done", {
                            "finish": "cancel",
                            "completion_tokens": emitted_tokens,
                            "prompt_tokens": len(ids),
                            "reused": 0,
                        }
                        return
                    emitted_tokens += len(ch_lp or []) or 1
                    yield "event", Event(ch_kind, ch_text, logprobs=ch_lp)
                yield "done", {
                    "finish": step.get("finish", "stop"),
                    "completion_tokens": step.get("tokens", emitted_tokens),
                    "prompt_tokens": len(ids),
                    "reused": 0,
                }
                return

            if step.get("reasoning"):
                yield "event", Event("reasoning", step["reasoning"], logprobs=step.get("reasoning_lp"))
            if step.get("content"):
                yield "event", Event("content", step["content"], logprobs=step.get("content_lp"))
            for tc in step.get("tool_calls", []):
                yield "event", Event("tool_call", call=tc)
            yield "done", {
                "finish": step.get("finish", "stop"),
                "completion_tokens": step.get("tokens", 10),
                "prompt_tokens": len(ids),
                "reused": 0,
            }
        finally:
            if emb and not (sampling or {}).get("_keep_embeddings"):
                try:
                    os.unlink(emb)
                except FileNotFoundError:
                    pass
                if getattr(self.embeddings, "path", None) == emb:
                    self.embeddings.path = None


class DeepLoopTests(unittest.TestCase):
    def test_activation_and_options(self):
        self.assertTrue(deep_loop.is_deep_request({"model": "inkling-2-mini-deep"}, "inkling-2-mini"))
        self.assertTrue(deep_loop.is_deep_request({"model": "inkling-2-mini", "deep_loop": True}, "inkling-2-mini"))
        self.assertFalse(deep_loop.is_deep_request({"model": "inkling-2-mini"}, "inkling-2-mini"))
        self.assertFalse(deep_loop.is_deep_request({"model": "inkling-2-mini-deep", "deep_loop": False}, "inkling-2-mini"))

        opts = deep_loop.deep_options({"model": "inkling-2-mini-deep", "temperature": 0.0})
        self.assertEqual(opts["n"], 3)
        self.assertEqual(opts["temperature"], 1.0)
        self.assertTrue(opts["verifier"])
        self.assertTrue(opts["confidence"])
        self.assertEqual(opts["top_logprobs"], 5)

        opts2 = deep_loop.deep_options({
            "deep_loop": {"n": 5, "temperature": 0.8, "verifier": False, "confidence": False, "abort_ratio": 0.5}
        })
        self.assertEqual(opts2["n"], 5)
        self.assertEqual(opts2["temperature"], 0.8)
        self.assertFalse(opts2["verifier"])
        self.assertFalse(opts2["confidence"])
        self.assertAlmostEqual(opts2["abort_ratio"], 0.5)

    def test_unanimous_skips_verifier(self):
        svc = FakeService([
            {"content": "Steps... the answer is (G)", "tokens": 20},
            {"content": "Other steps... the answer is (G)", "tokens": 25},
            {"content": "Short... the answer is (G)", "tokens": 15},
        ])
        msgs = [{"role": "user", "content": "Solve Q"}]
        cancel = threading.Event()
        out = list(deep_loop.run_deep(svc, msgs, None, {}, [1, 2], True, 1024, {"model": "inkling-2-mini-deep"}, cancel))
        self.assertEqual(len(svc.calls), 3)
        self.assertEqual(len(svc.prepare_calls), 0)
        self.assertNotIn("logprobs", svc.calls[0]["sampling"])
        contents = [x.text for k, x in out if k == "event" and x.kind == "content"]
        self.assertIn("(G)", "".join(contents))
        done = [x for k, x in out if k == "done"][0]
        self.assertEqual(done["completion_tokens"], 60)

    def test_disagreement_runs_verifier_and_overturns_wrong_majority(self):
        svc = FakeService([
            {"content": "Wrong path... the answer is (E)", "tokens": 20},
            {"content": "Right path... the answer is (G)", "tokens": 20},
            {"content": "Wrong path... the answer is (E)", "tokens": 20},
            {"reasoning": "Checked all 3", "content": "Candidate 2 is right. the answer is (G)", "tokens": 30},
        ])
        msgs = [{"role": "user", "content": "Solve hard law Q"}]
        cancel = threading.Event()
        out = list(deep_loop.run_deep(svc, msgs, None, {}, [1, 2], True, 1024, {"model": "inkling-2-mini-deep"}, cancel))
        self.assertEqual(len(svc.calls), 4)
        self.assertEqual(len(svc.prepare_calls), 1)
        self.assertIsNone(svc.prepare_calls[0]["tools"])
        self.assertAlmostEqual(svc.calls[3]["sampling"]["temperature"], 0.3)
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("the answer is (G)", contents)
        done = [x for k, x in out if k == "done"][0]
        self.assertEqual(done["completion_tokens"], 90)

    def test_verifier_empty_falls_back_to_majority(self):
        svc = FakeService([
            {"content": "the answer is (B)", "tokens": 20},
            {"content": "the answer is (B)", "tokens": 20},
            {"content": "the answer is (C)", "tokens": 20},
            {"content": "", "finish": "length", "tokens": 100},  # verifier truncated!
        ])
        msgs = [{"role": "user", "content": "Solve Q"}]
        out = list(deep_loop.run_deep(svc, msgs, None, {}, [1, 2], True, 1024, {"model": "inkling-2-mini-deep"}, threading.Event()))
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("(B)", contents)

    def test_tool_call_two_of_two_fast_path(self):
        tc1 = FakeToolCall("call_1", "read_file", {"path": "a.py"})
        tc2 = FakeToolCall("call_2", "read_file", {"path": "a.py"})
        svc = FakeService([
            {"tool_calls": [tc1], "tokens": 12},
            {"tool_calls": [tc2], "tokens": 14},
            {"tool_calls": [FakeToolCall("call_3", "other", {})], "tokens": 10},  # should NOT run
        ])
        tools = [{"name": "read_file", "parameters": {}}]
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "Read a.py"}], tools, {}, [1], True, 1024,
                                      {"model": "inkling-2-mini-deep"}, threading.Event()))
        self.assertEqual(len(svc.calls), 2)
        emitted_calls = [x.call for k, x in out if k == "event" and x.kind == "tool_call"]
        self.assertEqual(len(emitted_calls), 1)
        self.assertEqual(emitted_calls[0].name, "read_file")

    def test_token_confidence_and_sliding_window(self):
        # Floor clipping at -20.0 prevents -9999 / -inf from distorting confidence
        c_clipped = deep_loop.token_confidence({
            "logprob": 0.0,
            "top_logprobs": [{"logprob": 0.0}, {"logprob": -9999.0}],
        })
        self.assertAlmostEqual(c_clipped, 10.0)

        tracker = deep_loop.ConfidenceTracker(window=4)
        tracker.update(_mk_lp_entries(4, -6.0))   # window avg = 6.0
        self.assertAlmostEqual(tracker.current_group_conf, 6.0)
        self.assertAlmostEqual(tracker.min_group_conf, 6.0)
        tracker.update(_mk_lp_entries(4, -2.0))   # window drops to 2.0
        self.assertAlmostEqual(tracker.current_group_conf, 2.0)
        self.assertAlmostEqual(tracker.min_group_conf, 2.0)
        tracker.update(_mk_lp_entries(4, -8.0))   # recovers to 8.0, min stays 2.0
        self.assertAlmostEqual(tracker.current_group_conf, 8.0)
        self.assertAlmostEqual(tracker.min_group_conf, 2.0)

    def test_confidence_weighted_vote_overturns_shaky_majority(self):
        # Two low-confidence (1.5 each = 3.0) traces say (E), one rock-solid (6.5) trace says (G).
        svc = FakeService([
            {"reasoning": "hmm", "reasoning_lp": _mk_lp_entries(16, -1.5), "content": "the answer is (E)", "tokens": 20},
            {"reasoning": "clear", "reasoning_lp": _mk_lp_entries(16, -6.5), "content": "the answer is (G)", "tokens": 20},
            {"reasoning": "unsure", "reasoning_lp": _mk_lp_entries(16, -1.5), "content": "the answer is (E)", "tokens": 20},
        ], engine_logprobs=20)
        req = {"model": "inkling-2-mini-deep", "deep_loop": {"verifier": False, "window": 8, "abort_ratio": 0.0}}
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "Q"}], None, {}, [1, 2], True, 1024, req, threading.Event()))
        self.assertTrue(svc.calls[0]["sampling"].get("logprobs"))
        self.assertEqual(svc.calls[0]["sampling"].get("top_logprobs"), 5)
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("the answer is (G)", contents)
        # Client did NOT ask for logprobs -> emitted events must NOT leak internal logprobs.
        for k, ev in out:
            if k == "event":
                self.assertIsNone(ev.logprobs)

    def test_online_early_abort_stops_spiraling_pass_and_skips_verifier(self):
        # Pass 0 & 1 finish cleanly at conf=6.0 with (G). Pass 2 spirals at conf=2.0 -> aborted mid-stream!
        # Surviving passes are 2/2 unanimous (G) -> Verifier is skipped!
        spiral_chunks = [("reasoning", f"step {i} ", _mk_lp_entries(4, -2.0)) for i in range(10)]
        spiral_chunks.append(("content", "the answer is (H)", _mk_lp_entries(4, -2.0)))
        svc = FakeService([
            {"reasoning": "solid", "reasoning_lp": _mk_lp_entries(16, -6.0), "content": "the answer is (G)", "tokens": 20},
            {"reasoning": "solid2", "reasoning_lp": _mk_lp_entries(16, -5.5), "content": "the answer is (G)", "tokens": 20},
            {"chunks": spiral_chunks},
        ], engine_logprobs=20)
        cancel = threading.Event()
        req = {"model": "inkling-2-mini-deep", "deep_loop": {"window": 8, "abort_warmup": 8, "abort_ratio": 0.65, "early_exit_conf": 0.0}}
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "Hard Q"}], None, {}, [1, 2], True, 1024, req, cancel))
        self.assertFalse(cancel.is_set())
        self.assertEqual(len(svc.calls), 3)           # verifier NOT called!
        self.assertEqual(len(svc.aborted_passes), 1)  # pass 2 aborted mid-stream!
        aborted_idx, aborted_toks = svc.aborted_passes[0]
        self.assertEqual(aborted_idx, 2)
        self.assertLess(aborted_toks, 20)             # stopped well before all 44 tokens!
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("the answer is (G)", contents)

    def test_client_logprobs_preserved_and_trimmed_when_asked(self):
        svc = FakeService([
            {"content": "the answer is (A)", "content_lp": _mk_lp_entries(4, -5.0, k=5), "tokens": 4},
            {"content": "the answer is (A)", "content_lp": _mk_lp_entries(4, -7.0, k=5), "tokens": 4},
            {"content": "the answer is (A)", "content_lp": _mk_lp_entries(4, -4.0, k=5), "tokens": 4},
        ], engine_logprobs=20)
        req = {"model": "inkling-2-mini-deep", "logprobs": True, "top_logprobs": 2, "deep_loop": {"window": 8}}
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "Q"}], None, {}, [1], True, 256, req, threading.Event()))
        content_evs = [ev for k, ev in out if k == "event" and ev.kind == "content"]
        self.assertEqual(len(content_evs), 1)
        self.assertIsNotNone(content_evs[0].logprobs)
        self.assertEqual(len(content_evs[0].logprobs), 4)
        # Winner is pass 1 (highest conf=7.0) and top_logprobs trimmed to client's requested 2!
        self.assertEqual(len(content_evs[0].logprobs[0]["top_logprobs"]), 2)
        self.assertAlmostEqual(content_evs[0].logprobs[0]["logprob"], -7.0)

    def test_empty_truncated_pass_ignored_for_unanimity(self):
        # Two usable passes agree on (E), third hit length with empty content -> unanimous (E), skip Verifier!
        svc = FakeService([
            {"content": "the answer is (E)", "tokens": 100},
            {"content": "the answer is (E)", "tokens": 90},
            {"content": "", "finish": "length", "tokens": 8192},
        ])
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "Econ Q"}], None, {}, [1, 2], True, 8192,
                                      {"model": "inkling-2-mini-deep"}, threading.Event()))
        self.assertEqual(len(svc.calls), 3)
        self.assertEqual(len(svc.prepare_calls), 0)
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("(E)", contents)

    def test_high_conf_two_of_two_early_exit(self):
        # Pass 0 & 1 agree on (D) with conf >= 4.0 over >= window tokens -> Pass 2 skipped!
        svc = FakeService([
            {"reasoning": "clean1", "reasoning_lp": _mk_lp_entries(16, -5.2), "content": "the answer is (D)", "tokens": 20},
            {"reasoning": "clean2", "reasoning_lp": _mk_lp_entries(16, -4.8), "content": "the answer is (D)", "tokens": 20},
            {"reasoning": "unused", "reasoning_lp": _mk_lp_entries(16, -5.0), "content": "the answer is (X)", "tokens": 20},
        ], engine_logprobs=20)
        req = {"model": "inkling-2-mini-deep", "deep_loop": {"window": 8, "early_exit_conf": 4.0}}
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "Q"}], None, {}, [1, 2], True, 1024, req, threading.Event()))
        self.assertEqual(len(svc.calls), 2)
        self.assertEqual(len(svc.prepare_calls), 0)
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("(D)", contents)

        # Low-confidence 2/2 agreement (3.2 < 4.0) MUST still run Pass 3!
        svc_low = FakeService([
            {"reasoning": "shaky1", "reasoning_lp": _mk_lp_entries(16, -3.2), "content": "the answer is (D)", "tokens": 20},
            {"reasoning": "shaky2", "reasoning_lp": _mk_lp_entries(16, -3.3), "content": "the answer is (D)", "tokens": 20},
            {"reasoning": "pass3", "reasoning_lp": _mk_lp_entries(16, -5.0), "content": "the answer is (D)", "tokens": 20},
        ], engine_logprobs=20)
        list(deep_loop.run_deep(svc_low, [{"role": "user", "content": "Q"}], None, {}, [1, 2], True, 1024, req, threading.Event()))
        self.assertEqual(len(svc_low.calls), 3)

    def test_verifier_preserves_prefix_and_includes_reasoning(self):
        msgs = [
            {"role": "system", "content": "You are a concise tutor."},
            {"role": "user", "content": "Compute 17 * 23."},
        ]
        cands = [
            deep_loop.Candidate(index=0, reasoning="17*20=340, 17*3=51, sum=391", content="the answer is (A)", min_group_conf=5.1),
            deep_loop.Candidate(index=1, reasoning="17*23=381", content="the answer is (B)", min_group_conf=3.4),
        ]
        vmsgs = deep_loop.build_verifier_messages(msgs, cands, max_snippet=1000, max_reasoning=400)
        # Prefix matches original `msgs` verbatim so KV prefix cache is 100% reused!
        self.assertEqual(vmsgs[:2], msgs)
        self.assertEqual(vmsgs[2]["role"], "assistant")
        self.assertEqual(vmsgs[-1]["role"], "user")
        self.assertIn("Reasoning excerpt:", vmsgs[-1]["content"])
        self.assertIn("17*20=340", vmsgs[-1]["content"])

    def test_think_budget_ratio_propagated(self):
        svc = FakeService([
            {"content": "the answer is (A)", "tokens": 20},
            {"content": "the answer is (B)", "tokens": 20},
            {"content": "the answer is (A)", "tokens": 20},
            {"content": "the answer is (A)", "tokens": 20},
        ])
        list(deep_loop.run_deep(svc, [{"role": "user", "content": "Q"}], None, {}, [1, 2], True, 8192,
                                {"model": "inkling-2-mini-deep"}, threading.Event()))
        self.assertEqual(svc.calls[0]["sampling"].get("_req_think_budget"), 3072)
        self.assertEqual(svc.calls[3]["sampling"].get("_req_think_budget"), 3072)

    def test_parallel_multi_slot_runs_all_three_and_aggregates(self):
        svc = FakeService([
            {"reasoning": "p0", "reasoning_lp": _mk_lp_entries(16, -5.0), "content": "the answer is (C)", "tokens": 20},
            {"reasoning": "p1", "reasoning_lp": _mk_lp_entries(16, -5.2), "content": "the answer is (C)", "tokens": 22},
            {"reasoning": "p2", "reasoning_lp": _mk_lp_entries(16, -4.9), "content": "the answer is (C)", "tokens": 18},
        ], engine_logprobs=20, engine_multi=3)
        req = {"model": "inkling-2-mini-deep", "deep_loop": {"window": 8, "early_exit_conf": 0.0}}
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "Q"}], None, {}, [1, 2], True, 1024, req, threading.Event()))
        self.assertEqual(len(svc.calls), 3)
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("(C)", contents)
        done = [x for k, x in out if k == "done"][0]
        self.assertEqual(done["completion_tokens"], 60)

    def test_transparent_run_python_sandbox_in_deep_loop(self):
        py_call = FakeToolCall("py_1", "run_python", {"code": "17 * 23"})
        svc = FakeService([
            # Pass 0: calls run_python -> receives 391 -> outputs final answer
            {"tool_calls": [py_call], "tokens": 15},
            {"content": "Verified: 391. the answer is (A)", "tokens": 12},
            # Pass 1: answers directly
            {"content": "the answer is (A)", "tokens": 10},
            # Pass 2: answers directly
            {"content": "the answer is (A)", "tokens": 10},
        ])
        req = {"model": "inkling-2-mini-deep", "deep_loop": {"python_tool": True, "max_python_rounds": 1}}
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "17*23?"}], None, {}, [1], True, 1024, req, threading.Event()))
        # Tool result "391" must have been injected into prepare() for round 2!
        tool_msgs = [m for pc in svc.prepare_calls for m in pc["messages"] if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0]["content"], "391")
        # External client receives ONLY the clean final answer, ZERO leaked run_python tool_call events!
        emitted_tools = [x for k, x in out if k == "event" and x.kind == "tool_call"]
        self.assertEqual(emitted_tools, [])
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("the answer is (A)", contents)

    def test_compaction_summary_runs_single_fast_pass(self):
        svc = FakeService([
            {"content": "Summary of the conversation so far...", "tokens": 40},
            {"content": "should not run", "tokens": 10},
        ])
        msgs = [{"role": "user", "content": "Please provide a detailed summary of the conversation for compaction."}]
        out = list(deep_loop.run_deep(svc, msgs, None, {}, [1, 2, 3], True, 16384,
                                      {"model": "inkling-2-mini-deep"}, threading.Event()))
        self.assertEqual(len(svc.calls), 1)
        self.assertEqual(svc.calls[0]["sampling"].get("_req_think_budget"), 1024)
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("Summary of the conversation", contents)

        # Also detect when summarization instruction is at the HEAD of a huge user transcript.
        huge_transcript = "Summarize the following conversation transcript:\n\n" + ("word " * 10000)
        self.assertTrue(deep_loop.is_compaction_request([{"role": "user", "content": huge_transcript}]))

    def test_softcap_two_way_tie_confidence_cap(self):
        # Under logit_softcap=30, a 50%/50% coin-flip [-0.693, -0.693, -20, -20, -20] used to score 12.28!
        # Calibrated tie-cap bounds it to ~0.693 while keeping a peaked 99.3% token [-0.007, -5.0, -6.5, -7.0, -7.2] at 5.14.
        tie_entry = {
            "logprob": -0.6931,
            "top_logprobs": [
                {"logprob": -0.6931},
                {"logprob": -0.6931},
                {"logprob": -20.0},
                {"logprob": -20.0},
                {"logprob": -20.0},
            ],
        }
        peaked_entry = {
            "logprob": -0.007,
            "top_logprobs": [
                {"logprob": -0.007},
                {"logprob": -5.0},
                {"logprob": -6.5},
                {"logprob": -7.0},
                {"logprob": -7.2},
            ],
        }
        c_tie = deep_loop.token_confidence(tie_entry)
        c_peaked = deep_loop.token_confidence(peaked_entry)
        self.assertAlmostEqual(c_tie, 0.6931, places=3)
        self.assertGreater(c_peaked, 5.0)
        self.assertLess(c_tie, c_peaked)

    def test_cisc_softmax_voting_and_high_posterior_skip(self):
        # Linear sum would pick shaky majority 2.2 + 2.2 = 4.4 > 4.3; CISC exp(0.65 * d_conf) picks crisp 4.3!
        cands = [
            deep_loop.Candidate(index=0, content="the answer is (E)", min_group_conf=2.2, confidence_tokens=32),
            deep_loop.Candidate(index=1, content="the answer is (G)", min_group_conf=4.3, confidence_tokens=32),
            deep_loop.Candidate(index=2, content="the answer is (E)", min_group_conf=2.2, confidence_tokens=32),
        ]
        winner, unanimous, key, post, cnt = deep_loop.select_majority_candidate(cands, return_posterior=True)
        self.assertFalse(unanimous)
        self.assertEqual(key, ("mc", "G"))
        self.assertEqual(winner.index, 1)
        self.assertGreater(post, 0.65)
        self.assertEqual(cnt, 1)

        # High-posterior 2/3 majority (two 5.0 traces vs one 1.8 trace -> >95% CISC posterior) skips Verifier!
        svc = FakeService([
            {"reasoning": "r0", "reasoning_lp": _mk_lp_entries(16, -5.0), "content": "the answer is (B)", "tokens": 20},
            {"reasoning": "r1", "reasoning_lp": _mk_lp_entries(16, -1.8), "content": "the answer is (C)", "tokens": 20},
            {"reasoning": "r2", "reasoning_lp": _mk_lp_entries(16, -5.1), "content": "the answer is (B)", "tokens": 20},
            {"content": "verifier should not run", "tokens": 20},
        ], engine_logprobs=20)
        req = {"model": "inkling-2-mini-deep", "deep_loop": {"window": 8, "abort_ratio": 0.0}}
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "Q"}], None, {}, [1, 2], True, 1024, req, threading.Event()))
        self.assertEqual(len(svc.calls), 3)  # Verifier skipped via cisc-posterior!
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("(B)", contents)

    def test_adaptive_ladder_solo_exit_and_live_reasoning_stream(self):
        # Rock-solid Pass 0 (conf=6.2 >= solo_exit_conf=5.5) exits in 1 solo pass and streams <think> live without duplication!
        svc = FakeService([
            {"reasoning": "Step 1. Step 2.", "reasoning_lp": _mk_lp_entries(16, -6.2), "content": "the answer is (A)", "tokens": 24},
            {"content": "should not run", "tokens": 20},
            {"content": "should not run", "tokens": 20},
        ], engine_logprobs=20, engine_multi=3)
        req = {"model": "inkling-2-mini-deep", "stream": True, "deep_loop": {"window": 8}}
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "Easy math Q"}], None, {}, [1, 2], True, 1024, req, threading.Event()))
        self.assertEqual(len(svc.calls), 1)
        self.assertAlmostEqual(svc.calls[0]["sampling"].get("min_p"), 0.05)
        reason_evs = [ev.text for k, ev in out if k == "event" and ev.kind == "reasoning"]
        self.assertEqual("".join(reason_evs), "Step 1. Step 2.")

    def test_python_router_and_ast_json_consensus(self):
        self.assertTrue(deep_loop.should_use_python_tool([{"role": "user", "content": "Calcula 37 * 49 + 12"}]))
        self.assertFalse(deep_loop.should_use_python_tool([{"role": "user", "content": "Write a haiku about autumn leaves."}]))
        # Sticky once run_python appeared in history:
        sticky_msgs = [
            {"role": "user", "content": "17*23"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "run_python", "arguments": "{}"}}]},
            {"role": "tool", "name": "run_python", "content": "391"},
            {"role": "user", "content": "Explain that result in plain words."},
        ]
        self.assertTrue(deep_loop.should_use_python_tool(sticky_msgs))

        # AST normalization matches functions despite different docstrings, whitespace, and type annotations!
        c1 = deep_loop.Candidate(index=0, content='```python\ndef add(a: int, b: int) -> int:\n    """Sum."""\n    return a + b\n```')
        c2 = deep_loop.Candidate(index=1, content="```python\ndef add(a, b):\n    return a+b\n```")
        self.assertEqual(deep_loop.extract_consensus_key(c1), deep_loop.extract_consensus_key(c2))

        # Canonical JSON matches regardless of key order or formatting!
        j1 = deep_loop.Candidate(index=0, content='```json\n{"b": 2, "a": [1, 3]}\n```')
        j2 = deep_loop.Candidate(index=1, content='{"a":[1,3],"b":2}')
        self.assertEqual(deep_loop.extract_consensus_key(j1), deep_loop.extract_consensus_key(j2))

    def test_multimodal_geni_embeddings_preserved_across_passes(self):
        import tempfile
        # 1) Sequential mode (>114K or engine_multi=1): Pass 0 must NOT unlink `.sve` before Pass 1 & 2!
        with tempfile.NamedTemporaryFile(suffix=".sve", delete=False) as tf:
            tf.write(b"SVE1dummy")
            sve_seq = tf.name
        svc_seq = FakeService([
            {"content": "ans A", "tokens": 10},
            {"content": "ans B", "tokens": 10},
            {"content": "ans A", "tokens": 10},
            {"content": "verified ans A", "tokens": 10},
        ], engine_logprobs=20, engine_multi=0)
        svc_seq.embeddings.path = sve_seq
        out_seq = list(deep_loop.run_deep(
            svc_seq, [{"role": "user", "content": "See screenshot"}], None, {}, [1, 2], True, 256,
            {"model": "inkling-2-mini-deep"}, threading.Event()
        ))
        self.assertEqual(len(svc_seq.calls), 4)
        self.assertTrue(all(c["emb_exists"] for c in svc_seq.calls[:3]))
        self.assertFalse(os.path.exists(sve_seq))  # Cleaned up after run_deep finishes!
        self.assertTrue(any(k == "done" for k, _ in out_seq))

        # 2) Parallel mode (engine_multi=3): worker threads must inherit `_embeddings` despite threading.local()!
        with tempfile.NamedTemporaryFile(suffix=".sve", delete=False) as tf:
            tf.write(b"SVE1dummy")
            sve_par = tf.name
        svc_par = FakeService([
            {"reasoning": "r0", "reasoning_lp": _mk_lp_entries(16, -4.5), "content": "ans (C)", "tokens": 20},
            {"reasoning": "r1", "reasoning_lp": _mk_lp_entries(16, -4.6), "content": "ans (D)", "tokens": 20},
            {"reasoning": "r2", "reasoning_lp": _mk_lp_entries(16, -4.8), "content": "ans (C)", "tokens": 20},
            {"content": "verified ans (C)", "tokens": 10},
        ], engine_logprobs=20, engine_multi=3)
        svc_par.embeddings.path = sve_par
        out_par = list(deep_loop.run_deep(
            svc_par, [{"role": "user", "content": "See screenshot"}], None, {}, [1, 2], True, 256,
            {"model": "inkling-2-mini-deep", "deep_loop": {"window": 8}}, threading.Event()
        ))
        self.assertGreaterEqual(len(svc_par.calls), 3)
        self.assertTrue(all(c["emb"] == sve_par and c["emb_exists"] for c in svc_par.calls[:3]))
        self.assertFalse(os.path.exists(sve_par))
        self.assertTrue(any(k == "done" for k, _ in out_par))

    def test_verifier_never_leaks_tool_call_and_blocked_loop_prefers_escaped_text(self):
        tools = [{"name": "bash", "parameters": {}}]
        # 1) All 3 candidates answer in text (disagree -> Verifier runs), Verifier hallucinates a bash call:
        #    run_deep MUST reject v_cand and return the tool-free winner!
        svc_v = FakeService([
            {"content": "Detailed final answer version A with more details.", "tokens": 20},
            {"content": "Detailed final answer version B with different angle.", "tokens": 20},
            {"content": "Detailed final answer version C with third angle.", "tokens": 20},
            {"content": "I have all the data I need. Let me give the final answer now.",
             "tool_calls": [FakeToolCall("v1", "bash", {"command": 'echo "answer"'})], "tokens": 15},
        ], engine_logprobs=0, engine_multi=0)
        out_v = list(deep_loop.run_deep(
            svc_v, [{"role": "user", "content": "Give the answer."}], tools, {}, [1, 2], True, 256,
            {"model": "inkling-2-mini-deep"}, threading.Event()
        ))
        emitted_calls = [ev.call for k, ev in out_v if k == "event" and ev.kind == "tool_call"]
        emitted_text = "".join(ev.text for k, ev in out_v if k == "event" and ev.kind == "content")
        self.assertEqual(emitted_calls, [])
        self.assertIn("Detailed final answer", emitted_text)

        # 2) Active `_blocked` for `bash`: suppress live reasoning stream, do not early-exit tool-2/2 on `bash`,
        #    and prefer the candidate that broke out with a tool-free final answer!
        svc_b = FakeService([
            {"reasoning": "loop chatter", "content": "I have all the data I need.",
             "tool_calls": [FakeToolCall("b1", "bash", {"command": 'echo "v1"'})], "tokens": 20},
            {"reasoning": "loop chatter 2", "content": "I have all the data I need.",
             "tool_calls": [FakeToolCall("b2", "bash", {"command": 'echo "v1"'})], "tokens": 20},
            {"reasoning": "escaping cleanly", "content": "Here is the complete final answer.", "tokens": 20},
        ], engine_logprobs=0, engine_multi=0)
        req_b = {
            "model": "inkling-2-mini-deep",
            "stream": True,
            "_blocked": {("bash", "*"): ("rep", [1], True)},
        }
        out_b = list(deep_loop.run_deep(
            svc_b, [{"role": "user", "content": "Give the answer."}], tools, {}, [1, 2], True, 256,
            req_b, threading.Event()
        ))
        self.assertEqual(len(svc_b.calls), 3)  # did NOT early-exit on 2/2 blocked bash!
        emitted_calls_b = [ev.call for k, ev in out_b if k == "event" and ev.kind == "tool_call"]
        emitted_text_b = "".join(ev.text for k, ev in out_b if k == "event" and ev.kind == "content")
        emitted_reason_b = "".join(ev.text for k, ev in out_b if k == "event" and ev.kind == "reasoning")
        self.assertEqual(emitted_calls_b, [])
        self.assertEqual(emitted_text_b, "Here is the complete final answer.")
        self.assertNotIn("loop chatter", emitted_reason_b)

    def test_open_ended_spanish_prose_skips_verifier_and_picks_highest_confidence(self):
        # Exact reproduction of TrueFootMods ordinal:6: 3 long (>240 chars) open-ended Spanish answers
        # with incidental numbers (FC 26, FC 27, 100%) and DeepConf scores [4.01, 3.84, 2.92].
        # Must NOT run a 4th Verifier pass — selects highest-confidence Spanish candidate directly!
        es_a = (
            "El sitio oficial de TrueFoot no indica dónde conseguir el juego gratis porque EA Sports FC 26 y FC 27 "
            "son juegos pagos de Electronic Arts. La opción más realista para jugarlo sin comprarlo completo es "
            "Xbox Game Pass (que incluye EA Play y suele ofrecer prueba gratuita para cuentas nuevas), o esperar "
            "alguna promoción temporal en Epic Games Store o Steam."
        )
        es_b = (
            "Las mods en Nexus Mods son gratuitas, pero el juego base EA Sports FC 27 es de pago. Podés probarlo "
            "con el trial de Xbox Game Pass para PC o EA Play, donde a veces habilitan pruebas de 10 horas antes "
            "de decidir si comprarlo en oferta."
        )
        es_c = (
            "Lo que te confirmo al 100% es que instalar TrueFoot no cuesta nada en Nexus Mods, pero el juego de "
            "PC sí es pago. Fijate en Xbox Game Pass o en rebajas de temporada de Steam y Epic Games Store."
        )
        svc = FakeService([
            {"reasoning": "r1", "reasoning_lp": _mk_lp_entries(16, -4.01), "content": es_a, "tokens": 80},
            {"reasoning": "r2", "reasoning_lp": _mk_lp_entries(16, -3.84), "content": es_b, "tokens": 75},
            {"reasoning": "r3", "reasoning_lp": _mk_lp_entries(16, -2.92), "content": es_c, "tokens": 70},
            {"content": "SHOULD_NEVER_RUN", "tokens": 50},
        ], engine_logprobs=20, engine_multi=0)
        msgs = [{"role": "user", "content": "Si ya se pero donde consigo el fifa gratis porque no lo tengo comprado o pirateado"}]
        req = {"model": "inkling-2-mini-deep", "deep_loop": {"window": 8, "early_exit_conf": 4.5, "abort_ratio": 0.0}}
        out = list(deep_loop.run_deep(svc, msgs, None, {}, [1, 2], True, 1024, req, threading.Event()))
        self.assertEqual(len(svc.calls), 3)
        text = "".join(ev.text for k, ev in out if k == "event" and ev.kind == "content")
        self.assertEqual(text, es_a)

    def test_verifier_rejects_candidate_rubric_leak_and_english_drift_on_spanish_turn(self):
        msgs = [{"role": "user", "content": "¿Cuál opción responde mejor dónde conseguir el juego gratis?"}]
        # Structured short/MC disagreement so Verifier runs:
        cands_for_prompt = [
            deep_loop.Candidate(index=0, content="Xbox Game Pass ofrece prueba gratis; la respuesta es (A)"),
            deep_loop.Candidate(index=1, content="No existe ninguna prueba; la respuesta es (B)"),
        ]
        vmsgs = deep_loop.build_verifier_messages(msgs, cands_for_prompt, max_snippet=800)
        self.assertIn("IMPORTANTE: El usuario escribió en ESPAÑOL", vmsgs[-1]["content"])

        # 1) Verifier spills '**First-Principles Check:** / **Candidate 1:** / **Candidate 2:**' into content -> REJECTED!
        leaked_rubric = (
            "I have all the facts verified from the site. Let me adjudicate the three candidates.\n\n"
            "**First-Principles Check:**\n"
            "**Candidate 1:** Says Xbox Game Pass is realistic — This is a reasonable claim.\n"
            "**Candidate 2:** Says Epic Games Store — This is a reasonable claim.\n"
            "**Candidate 3:** Says Steam — This is a reasonable claim.\n"
        )
        svc_leak = FakeService([
            {"content": "Xbox Game Pass incluye EA Play con prueba gratis; la respuesta es (A)", "tokens": 20},
            {"content": "No existe prueba alguna; la respuesta es (B)", "tokens": 20},
            {"content": "Xbox Game Pass incluye EA Play con prueba gratis; la respuesta es (A)", "tokens": 20},
            {"reasoning": "Verifier internal rubric", "content": leaked_rubric, "tokens": 120},
        ], engine_logprobs=0, engine_multi=0)
        out_leak = list(deep_loop.run_deep(svc_leak, msgs, None, {}, [1, 2], True, 1024,
                                           {"model": "inkling-2-mini-deep"}, threading.Event()))
        text_leak = "".join(ev.text for k, ev in out_leak if k == "event" and ev.kind == "content")
        self.assertNotIn("Candidate 1", text_leak)
        self.assertNotIn("First-Principles Check", text_leak)
        self.assertIn("Xbox Game Pass incluye EA Play", text_leak)

        # 2) Verifier replies in pure English on a Spanish turn (without rubric headers) -> REJECTED!
        english_drift = (
            "Based on the official store policies, EA Sports FC is a paid game from Electronic Arts, "
            "and there is no permanent free edition, though new subscribers can use a trial."
        )
        svc_en = FakeService([
            {"content": "EA Sports FC es un juego de pago, aunque podés usar la prueba de Game Pass; la respuesta es (A)", "tokens": 25},
            {"content": "Es totalmente gratis para siempre en Steam; la respuesta es (B)", "tokens": 20},
            {"content": "EA Sports FC es un juego de pago, aunque podés usar la prueba de Game Pass; la respuesta es (A)", "tokens": 25},
            {"reasoning": "Check in English", "content": english_drift, "tokens": 40},
        ], engine_logprobs=0, engine_multi=0)
        out_en = list(deep_loop.run_deep(svc_en, msgs, None, {}, [1, 2], True, 1024,
                                         {"model": "inkling-2-mini-deep"}, threading.Event()))
        text_en = "".join(ev.text for k, ev in out_en if k == "event" and ev.kind == "content")
        self.assertIn("juego de pago", text_en)
        self.assertNotIn("Based on the official store policies", text_en)

    def test_deep_config_from_dict_handles_nan_inf_and_invalid_strings(self):
        import math
        bad_payload = {
            "n": "not-an-int",
            "temperature": "NaN",
            "top_p": "inf",
            "min_p": "-inf",
            "verifier_temperature": float("nan"),
            "max_snippet_chars": "abc",
            "max_reasoning_chars": float("inf"),
            "think_budget_ratio": "NaN",
            "think_budget_cap": "oops",
            "top_logprobs": True,
            "window": "NaN",
            "abort_warmup": "bad",
            "abort_ratio": float("nan"),
            "early_exit_conf": "NaN",
            "solo_exit_conf": float("inf"),
            "hedge_delay_s": "NaN",
            "max_python_rounds": "bad",
            "cisc_beta": "NaN",
        }
        cfg = deep_loop.DeepConfig.from_dict(bad_payload)
        self.assertEqual(cfg.n, deep_loop.DEFAULT_N)
        self.assertEqual(cfg.temperature, deep_loop.DEFAULT_TEMP)
        self.assertEqual(cfg.top_p, deep_loop.DEFAULT_TOP_P)
        self.assertEqual(cfg.min_p, deep_loop.DEFAULT_MIN_P)
        self.assertEqual(cfg.top_logprobs, deep_loop.DEEPCONF_TOP_K)
        for k, v in cfg.to_dict().items():
            if isinstance(v, float):
                self.assertTrue(math.isfinite(v), f"{k}={v} is not finite")

        opts = deep_loop.deep_options({"model": "inkling-2-mini-deep", "temperature": "NaN", "deep_loop": bad_payload})
        for k, v in opts.items():
            if isinstance(v, float):
                self.assertTrue(math.isfinite(v), f"opts[{k}]={v} is not finite")

    def test_codet_consensus_pick_clusters_behaviorally_equivalent_functions(self):
        from unittest import mock
        # Three distinct ASTs for `def sum_sq(n)`: C0 & C1 compute sum of squares 0..n, C2 is buggy.
        c0 = deep_loop.Candidate(
            index=0,
            content="```python\ndef sum_sq(n):\n    return sum(i * i for i in range(max(0, n) + 1))\n```",
            min_group_conf=4.2,
            confidence_tokens=32,
        )
        c1 = deep_loop.Candidate(
            index=1,
            content=(
                "```python\ndef sum_sq(n):\n"
                "    acc = 0\n"
                "    k = 0\n"
                "    while k <= max(0, n):\n"
                "        acc += k ** 2\n"
                "        k += 1\n"
                "    return acc\n```"
            ),
            min_group_conf=5.1,
            confidence_tokens=32,
        )
        c2 = deep_loop.Candidate(
            index=2,
            content="```python\ndef sum_sq(n):\n    return n * n + 1\n```",
            min_group_conf=4.8,
            confidence_tokens=32,
        )
        # Raw AST keys differ between generator comprehension and while-loop:
        self.assertNotEqual(deep_loop.extract_consensus_key(c0), deep_loop.extract_consensus_key(c1))

        picked = deep_loop._codet_consensus_pick([c0, c1, c2])
        self.assertIsNotNone(picked)
        self.assertEqual(picked.index, 1)  # Higher-confidence member of the 2/3 functionally-equivalent cluster

        winner, _, win_key = deep_loop.select_majority_candidate([c0, c1, c2])
        self.assertIsNotNone(win_key)
        self.assertEqual(win_key[0], "py_codet")
        self.assertEqual(winner.index, 1)

        # If sandbox returns ERROR:, _codet_consensus_pick fails closed cleanly with None
        with mock.patch.object(deep_loop.py_sandbox, "run_python_sandboxed", return_value="ERROR: sandbox timeout"):
            self.assertIsNone(deep_loop._codet_consensus_pick([c0, c1, c2]))

    def test_multimodal_embeddings_preserved_in_collect_run_with_python(self):
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".sve", delete=False) as tf:
            tf.write(b"SVE1multimodal_py")
            sve_path = tf.name
        py_call = FakeToolCall("py_1", "run_python", {"code": "6 * 7"})
        svc = FakeService([
            {"tool_calls": [py_call], "tokens": 10},
            {"content": "42. the answer is (B)", "tokens": 10},
            {"content": "the answer is (B)", "tokens": 10},
            {"content": "the answer is (B)", "tokens": 10},
        ], engine_logprobs=20, engine_multi=3)
        svc.embeddings.path = sve_path
        req = {"model": "inkling-2-mini-deep", "deep_loop": {"python_tool": True, "max_python_rounds": 1, "window": 8}}
        out = list(deep_loop.run_deep(
            svc, [{"role": "user", "content": "Read numbers in image: 6 * 7"}], None, {}, [1, 2], True, 512,
            req, threading.Event(),
        ))
        self.assertEqual(len(svc.calls), 4)
        self.assertTrue(all(c["emb"] == sve_path and c["emb_exists"] for c in svc.calls))
        self.assertFalse(os.path.exists(sve_path))
        self.assertIn("(B)", "".join(ev.text for k, ev in out if k == "event" and ev.kind == "content"))

    def test_sse_disconnect_generator_exit_cancels_gpu_threads(self):
        import time
        started_all = threading.Event()
        active_count = 0
        count_lock = threading.Lock()

        class SlowParallelService(FakeService):
            def run(self, ids, thinking, tools, max_new, sampling, cancel):
                nonlocal active_count
                with count_lock:
                    active_count += 1
                    if active_count >= 2:
                        started_all.set()
                try:
                    for step_i in range(40):
                        if cancel.is_set():
                            with self._lock:
                                self.aborted_passes.append(step_i)
                            yield "done", {"finish": "cancel", "completion_tokens": step_i, "prompt_tokens": 2, "reused": 0}
                            return
                        yield "event", Event("reasoning", f"t{step_i} ", logprobs=_mk_lp_entries(1, -4.0))
                        time.sleep(0.02)
                    yield "done", {"finish": "stop", "completion_tokens": 40, "prompt_tokens": 2, "reused": 0}
                finally:
                    with count_lock:
                        active_count -= 1

        svc = SlowParallelService([], engine_logprobs=20, engine_multi=3)
        caller_cancel = threading.Event()
        req = {
            "model": "inkling-2-mini-deep",
            "stream": True,
            "deep_loop": {"hedge_delay_s": 0.01, "solo_exit_conf": 0.0, "early_exit_conf": 0.0},
        }
        gen = deep_loop.run_deep(svc, [{"role": "user", "content": "Hard problem"}], None, {}, [1, 2], True, 512, req, caller_cancel)
        for _ in range(10):
            nxt = next(gen)
            if started_all.is_set():
                break
        # Simulate SSE client disconnect (`GeneratorExit`)
        gen.close()
        self.assertEqual(active_count, 0, "all parallel GPU threads must terminate on GeneratorExit")
        self.assertGreaterEqual(len(svc.aborted_passes), 1)
        self.assertFalse(caller_cancel.is_set())


if __name__ == "__main__":
    unittest.main()
