#!/usr/bin/env python3
"""Reproducible MMLU-Pro paired A/B evaluator for `<model>-deep` (DeepConf + Best-of-N + Verifier).

Usage:
  python benchmarks/deepconf/run_deepconf_ab.py \
    --url http://127.0.0.1:18000/v1/chat/completions \
    --model inkling-2-mini-deep \
    --samples-glob "/path/to/samples_mmlu_pro_*.jsonl" \
    --out benchmarks/deepconf/results/custom_ab.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
import urllib.request

REGEX = re.compile(r"answer is \(?([ABCDEFGHIJ])\)?", re.IGNORECASE)


def extract_answer(text: str) -> str | None:
    if not text:
        return None
    m = REGEX.search(text)
    return m.group(1).upper() if m else None


def call_api(url: str, model: str, messages: list[dict], max_tokens: int, deep_opts: dict | None = None) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if deep_opts:
        payload["deep_loop"] = deep_opts
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=360) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    content = body["choices"][0]["message"].get("content") or ""
    usage = body.get("usage") or {}
    return {
        "answer": extract_answer(content),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "finish_reason": body["choices"][0].get("finish_reason"),
        "elapsed_s": round(dt, 2),
    }


def load_tasks(samples_glob: str, stride: int = 4, only_keys: set[str] | None = None) -> list[dict]:
    tasks = []
    for path in sorted(glob.glob(samples_glob)):
        base = os.path.basename(path)
        subject = base.split("samples_mmlu_pro_")[1].rsplit("_20", 1)[0] if "samples_mmlu_pro_" in base else base
        with open(path, encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if stride > 1 and idx % stride != 0:
                    continue
                d = json.loads(line)
                key = f"{subject}:{d['doc_id']}"
                if only_keys is not None and key not in only_keys:
                    continue
                raw_arg0 = d["arguments"]["gen_args_0"]["arg_0"]
                messages = json.loads(raw_arg0[0] if isinstance(raw_arg0, list) else raw_arg0)
                tasks.append({
                    "key": key,
                    "subject": subject,
                    "doc_id": d["doc_id"],
                    "target": d["target"].upper(),
                    "baseline_correct": float(d.get("exact_match", 0.0)) == 1.0,
                    "messages": messages,
                })
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:18000/v1/chat/completions")
    ap.add_argument("--model", default="inkling-2-mini-deep")
    ap.add_argument("--samples-glob", required=True, help="Glob to lm-eval MMLU-Pro samples_*.jsonl files")
    ap.add_argument("--stride", type=int, default=4, help="Subsample stride per subject (4 -> 5/20 = 70 questions)")
    ap.add_argument("--keys", default="", help="Comma-separated subset of keys (e.g. physics:0,health:16)")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--out", default="deepconf_ab_results.json")
    args = ap.parse_args()

    only_keys = {k.strip() for k in args.keys.split(",") if k.strip()} or None
    tasks = load_tasks(args.samples_glob, stride=args.stride, only_keys=only_keys)
    if not tasks:
        raise SystemExit(f"No tasks matched {args.samples_glob!r}")

    rows = []
    ok_n = 0
    total_toks = 0
    for t in tasks:
        res = call_api(args.url, args.model, t["messages"], args.max_tokens)
        ok = res["answer"] == t["target"]
        ok_n += int(ok)
        total_toks += res["completion_tokens"]
        row = {
            "key": t["key"],
            "gold": t["target"],
            "base_ok": t["baseline_correct"],
            "ans": res["answer"],
            "ok": ok,
            "tokens": res["completion_tokens"],
            "elapsed_s": res["elapsed_s"],
        }
        rows.append(row)
        print(
            f"{t['key']:22s} gold={t['target']} | ans={str(res['answer']):4s} "
            f"{'OK' if ok else 'NO'} ({res['completion_tokens']:5d} tok, {res['elapsed_s']:5.1f}s)",
            flush=True,
        )

    summary = {
        "model": args.model,
        "n": len(rows),
        "correct": ok_n,
        "accuracy": round(ok_n / len(rows), 4),
        "total_tokens": total_toks,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nDONE: {ok_n}/{len(rows)} ({ok_n / len(rows) * 100:.2f}%), total_tokens={total_toks} -> {args.out}")


if __name__ == "__main__":
    main()
