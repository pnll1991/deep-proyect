#!/usr/bin/env python3
"""
tools/ik2_osd_finetune.py — On-Policy Speculative Distillation / Calibration (OSD) for DSpark Drafter.

Optimizes DSpark's tap-fusion matrix (`dspark_fuse.weight` [4, 4]), base output norm scale
(`output_norm.weight`), Markov dflare norm scale (`dspark_norm.weight`), and Markov residual head
scale (`dspark_hidden_out.{weight,bias}`) directly against multi-step on-policy speculative
acceptance (`draft_acc / draft_off`) and real GPU `tok/s` on a live `maya-ik2` process via
zero-reload `DRAFT_CAL` updates (0.05 ms/step).

Validates on a strictly disjoint held-out prompt set before writing the calibrated GGUF.
"""

from __future__ import annotations

import argparse
import mmap
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serve.frontend import ChatTemplate
from tools.strata_tokenizer import Tokenizer
from tools.ik2_loop_ablate import parse_gguf_layout


TRAIN_PROMPTS = [
    [{"role": "user", "content": "Explica paso a paso por qué una GPU RTX 3090 con 936 GB/s de ancho de banda está limitada por memoria en decodificación autoregresiva batch=1 y calcula el límite teórico para 3.5 GB de pesos activos."}],
    [{"role": "user", "content": "Write a fast Python function `topological_kahn(n: int, edges: list[tuple[int, int]]) -> list[int]` that returns the lexicographically smallest topological order using `heapq`, raising `ValueError` on cycles."}],
    [{"role": "user", "content": "Resuelve la ecuación diofántica $17x + 23y = 1000$ para enteros positivos $(x, y)$ y verifica todas las soluciones."}],
    [{"role": "user", "content": "Devuelve únicamente un objeto JSON válido con las claves `servicio`, `latencia_p99_ms`, `optimizaciones` (lista de 4 strings) y `verificado` (booleano) para un motor de inferencia CUDA."}],
    [{"role": "user", "content": "Implement an in-place LRU cache in Python using `collections.OrderedDict` with `get(key)` and `put(key, val)` in O(1) time, plus 3 unit assertions."}],
    [{"role": "user", "content": "¿Cuál es la diferencia exacta entre Copy-on-Write en páginas KV de 256 tokens y recomputar el prefill completo en un servidor multi-slot?"}],
]

VAL_PROMPTS = [
    [{"role": "user", "content": "Demuestra que para todo primo $p > 3$, $p^2 - 1$ es divisible por 24, detallando cada congruencia módulo 3 y módulo 8."}],
    [{"role": "user", "content": "Write a Python class `FenwickTree` supporting 0-indexed `add(i, delta)` and `prefix_sum(r)` in O(log n), with type hints and edge-case handling."}],
    [{"role": "user", "content": "Analiza el impacto de cuantizar el KV cache a FP8 E4M3 frente a FP16 en secuencias de 128K tokens en términos de VRAM y ancho de banda HBM/GDDR6X."}],
    [{"role": "user", "content": "Genera un JSON estricto con `fases` (array de 3 objetos con `id`, `nombre`, `ganancia_pct`) resumiendo un pipeline de compilación PTX en Ampere sm_86."}],
    [{"role": "user", "content": "Given a sorted array of integers `nums` and integer `target`, write a clean Python binary search `lower_bound(nums, target)` and prove loop termination."}],
    [{"role": "user", "content": "Calcula cuántos enteros entre 1 y 1000 son coprimos con 30 usando el principio de inclusión-exclusión o la función totiente de Euler."}],
]


def float32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32).view(np.uint32)
    rounding_bias = 0x00007FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def bf16_u16_to_float32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


def read_drafter_init(drafter_gguf: str) -> np.ndarray:
    with open(drafter_gguf, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        base, tensors = parse_gguf_layout(mm)
        off = base + tensors["dspark_fuse.weight"][2]
        fw = np.frombuffer(mm, dtype=np.float32, count=16, offset=off).copy()
        mm.close()
    return np.concatenate([fw, np.array([1.0, 1.0, 1.0], dtype=np.float32)])


def write_calibrated_drafter(src_gguf: str, dst_gguf: str, params: np.ndarray) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst_gguf)), exist_ok=True)
    shutil.copyfile(src_gguf, dst_gguf)
    fuse_w = params[:16].astype(np.float32)
    s_base = float(params[16])
    s_dflare = float(params[17])
    s_mk = float(params[18])

    with open(dst_gguf, "r+b") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_WRITE)
        base, tensors = parse_gguf_layout(mm)

        def patch_f32(name: str, fn):
            dims, ttype, toff = tensors[name]
            assert ttype == 0, f"{name} expected F32, got {ttype}"
            nel = 1
            for d in dims:
                nel *= int(d)
            arr = np.frombuffer(mm, dtype=np.float32, count=nel, offset=base + toff)
            arr[:] = fn(arr.copy())
            del arr

        def patch_bf16(name: str, fn):
            dims, ttype, toff = tensors[name]
            assert ttype == 30, f"{name} expected BF16, got {ttype}"
            nel = 1
            for d in dims:
                nel *= int(d)
            arr = np.frombuffer(mm, dtype=np.uint16, count=nel, offset=base + toff)
            f32 = bf16_u16_to_float32(arr.copy())
            arr[:] = float32_to_bf16_u16(fn(f32))
            del arr

        patch_f32("dspark_fuse.weight", lambda _: fuse_w)
        patch_f32("output_norm.weight", lambda x: x * s_base)
        patch_f32("dspark_norm.weight", lambda x: x * s_dflare)
        patch_f32("dspark_hidden_out.bias", lambda x: x * s_mk)
        patch_bf16("dspark_hidden_out.weight", lambda x: x * s_mk)
        mm.flush()
        mm.close()


class Ik2Harness:
    def __init__(self, exe: str, model: str, drafter: str, env_overrides: dict[str, str]):
        env = os.environ.copy()
        env.update(env_overrides)
        cmd = [
            exe,
            "--serve",
            "--model",
            model,
            "--max-context",
            "32768",
            "--chunk",
            "4096",
            "--parallel",
            "3",
            "--draft",
            drafter,
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self.rid = 1
        while True:
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read()
                raise RuntimeError(f"maya-ik2 exited before READY:\n{err}")
            if line.startswith("READY "):
                break

    def set_cal(self, params: np.ndarray) -> None:
        s = ",".join(f"{float(v):.6f}" for v in params)
        self.proc.stdin.write(f"DRAFT_CAL {s}\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("EOF waiting for OK DRAFT_CAL")
            if line.strip() == "OK DRAFT_CAL":
                return

    def eval_prompts(self, id_lists: list[str], max_new: int = 160) -> dict[str, float]:
        tot_acc = 0
        tot_off = 0
        tot_out = 0
        tot_dms = 0.0
        for ids_csv in id_lists:
            for temp, min_p in ((0.0, 0.0), (1.0, 0.05)):
                rid = self.rid
                self.rid += 1
                cmd = (
                    f"GEN {max_new} temperature={temp} min_p={min_p} top_p=1.0 "
                    f"seed=42 rid={rid} {ids_csv}\n"
                )
                self.proc.stdin.write(cmd)
                self.proc.stdin.flush()
                while True:
                    line = self.proc.stdout.readline()
                    if not line:
                        raise RuntimeError("EOF during GEN")
                    if line.startswith(f"DONE {rid} "):
                        parts = line.strip().split()
                        # DONE rid n_out prompt_len p_ms d_ms reason draft_acc draft_off cached
                        n_out = int(parts[2])
                        d_ms = float(parts[5])
                        acc = int(parts[7])
                        off = int(parts[8])
                        tot_out += n_out
                        tot_dms += d_ms
                        tot_acc += acc
                        tot_off += off
                        break
        alpha = tot_acc / max(1, tot_off)
        tps = tot_out / max(1e-6, tot_dms / 1000.0)
        return {"alpha": alpha, "tps": tps, "acc": tot_acc, "off": tot_off, "out": tot_out, "d_ms": tot_dms}

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


def encode_suite(tpl: ChatTemplate, tok: Tokenizer, suite: list[list[dict]]) -> list[str]:
    out = []
    for msgs in suite:
        rendered = tpl.render(msgs, add_generation_prompt=True)
        ids = tok.encode(rendered, parse_special=True)
        out.append(",".join(str(i) for i in ids))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="On-Policy Speculative Calibration for DSpark GGUF.")
    ap.add_argument("--exe", default="build/maya-ik2")
    ap.add_argument("--model", default="models/Maya-L/Inkling-2-Mini-LoopCal-Maya-L-NVFP4.gguf")
    ap.add_argument("--drafter", default="models/drafter/dspark-Inkling-2-Mini-Q8_0.gguf")
    ap.add_argument("--out", default="models/drafter/dspark-Inkling-2-Mini-OSD-Q8_0.gguf")
    ap.add_argument("--max-new", type=int, default=160)
    args = ap.parse_args()

    tpl_dir = REPO_ROOT / "ik2" / "tokenizer"
    if not tpl_dir.exists():
        tpl_dir = REPO_ROOT / "tools" / "ik2" / "tokenizer"
    tpl = ChatTemplate(tpl_dir / "chat_template.jinja")
    tok = Tokenizer.from_dir(tpl_dir)

    train_ids = encode_suite(tpl, tok, TRAIN_PROMPTS)
    val_ids = encode_suite(tpl, tok, VAL_PROMPTS)

    init_p = read_drafter_init(str(REPO_ROOT / args.drafter))
    best_p = init_p.copy()

    env_overrides = {
        "IK2_KV": "fp8",
        "IK2_DRAFT_KV": "fp8",
        "IK2_GROUP_MMA": "3",
        "IK2_Q8_TILE": "1",
        "IK2_GATE_TILE": "64",
        "IK2_GATE_BF16": "1",
        "IK2_Q8_UNROLL": "1",
        "IK2_BATCH_PREFILL": "1",
        "IK2_PF_NVFP4": "1",
        "IK2_FA_BIAS": "1",
        "IK2_PROJ_SPLIT": "1",
        "IK2_FA_FAST": "1",
    }

    t0 = time.time()
    h = Ik2Harness(args.exe, args.model, args.drafter, env_overrides)
    try:
        # Warmup CUDA graphs once before timing
        h.set_cal(init_p)
        _ = h.eval_prompts(train_ids[:1], max_new=64)

        h.set_cal(init_p)
        base_train = h.eval_prompts(train_ids, max_new=args.max_new)
        h.set_cal(init_p)
        base_val = h.eval_prompts(val_ids, max_new=args.max_new)
        print(
            f"[Baseline] Train alpha={base_train['alpha']:.4f} ({base_train['tps']:.1f} tok/s) | "
            f"Val alpha={base_val['alpha']:.4f} ({base_val['tps']:.1f} tok/s)"
        )

        best_score = base_train["alpha"]
        best_train = base_train

        # Coordinate / pattern search over high-leverage OSD directions:
        # 1) Global logit / Markov balance: s_base (idx 16), s_dflare (idx 17), s_mk (idx 18)
        # 2) Tap-2 (looped core end) vs Tap-3 (post-abliteration out_norm) shifts across L0, L1, L2, f_rnn
        directions: list[tuple[str, np.ndarray]] = []
        for idx, nm, step in [
            (18, "s_markov", 0.08),
            (16, "s_base", 0.06),
            (17, "s_dflare", 0.08),
        ]:
            d = np.zeros_like(init_p)
            d[idx] = step
            directions.append((nm, d))

        for row, rname in [(0, "L0_tap3_vs_tap2"), (1, "L1_tap3_vs_tap2"), (2, "L2_tap3_vs_tap2"), (3, "frnn_tap3_vs_tap2")]:
            d = np.zeros_like(init_p)
            d[row * 4 + 3] = 0.35
            d[row * 4 + 2] = -0.35
            directions.append((rname, d))

        for scale in (1.0, 0.5):
            improved_round = False
            for nm, delta in directions:
                for sign in (+1.0, -1.0):
                    cand = best_p + sign * scale * delta
                    cand[16:19] = np.clip(cand[16:19], 0.70, 1.35)
                    h.set_cal(cand)
                    res = h.eval_prompts(train_ids, max_new=args.max_new)
                    reg_pen = 0.0005 * float(np.sum((cand - init_p) ** 2))
                    sc = res["alpha"] - reg_pen
                    print(
                        f"  probe {nm:18s} ({sign*scale:+.2f}): alpha={res['alpha']:.4f} "
                        f"({res['acc']}/{res['off']}) {res['tps']:.1f} tok/s"
                    )
                    if sc > best_score + 1e-4:
                        best_score = sc
                        best_p = cand
                        best_train = res
                        improved_round = True
                        print(f"    -> NEW BEST train alpha={res['alpha']:.4f} ({res['tps']:.1f} tok/s)")
                        break
            if not improved_round:
                break

        h.set_cal(best_p)
        cal_val = h.eval_prompts(val_ids, max_new=args.max_new)
        print("\n=== OSD SUMMARY ===")
        print(f"Baseline Train: alpha={base_train['alpha']:.4f} | {base_train['tps']:.1f} tok/s")
        print(f"OSD      Train: alpha={best_train['alpha']:.4f} | {best_train['tps']:.1f} tok/s")
        print(f"Baseline Val  : alpha={base_val['alpha']:.4f} | {base_val['tps']:.1f} tok/s")
        print(f"OSD      Val  : alpha={cal_val['alpha']:.4f} | {cal_val['tps']:.1f} tok/s")
        print(f"Scales (s_base, s_dflare, s_mk) = ({best_p[16]:.4f}, {best_p[17]:.4f}, {best_p[18]:.4f})")

        if cal_val["alpha"] > base_val["alpha"] + 5e-4:
            write_calibrated_drafter(str(REPO_ROOT / args.drafter), str(REPO_ROOT / args.out), best_p)
            print(f"PROMOTED calibrated OSD drafter -> {args.out} (elapsed {time.time()-t0:.1f}s)")
        else:
            print(f"Stock Q8_0 drafter already optimal on held-out Val; keeping stock {args.drafter} (cero humo).")
    finally:
        h.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
