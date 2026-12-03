#!/usr/bin/env python3
"""
tools/ik2_loop_ablate.py — Looped-Core Norm-Preserving Weight Calibration for Inkling-2-Mini.

Forensic background:
  Inkling-2-Mini loops physical layers blk.6..17 three times (`num_loops = 3`, 48 total visits).
  Standard single-pass abliteration modifies `blk.{4..23}.attn_output.weight` without accounting
  for 3-pass recurrent amplification in `blk.6..17` (3 x ~7.6% = ~22.8% cumulative perturbation vs
  ~11.5% in outer layers) and shrinks row L2 norms (`||W - P_r W||_2 < ||W||_2`).

  This tool constructs a calibrated GGUF by blending:
      W_blend = W_off + alpha_l * (W_unc - W_off)
  with `alpha_l = loop_alpha` (default 0.45 -> 3 * 0.45 * 7.6% ~= 10.3% effective budget) inside
  `blk.[core_start..core_end)` and `outer_alpha` (default 1.0) outside, followed by row-wise L2
  norm restoration (`||W_cal[r]||_2 == ||W_off[r]||_2`) and FP16-scale-aware Q8_0 quantization.
"""

from __future__ import annotations

import argparse
import mmap
import os
import shutil
import subprocess
import struct
import sys
import time
import numpy as np

GGML_TYPE_Q8_0 = 8
Q8_BLOCK_VALS = 32
Q8_BLOCK_BYTES = 34


def parse_gguf_layout(mm: mmap.mmap) -> tuple[int, dict[str, tuple[tuple[int, ...], int, int]]]:
    if mm[:4] != b"GGUF":
        raise ValueError("Not a GGUF file")
    _ver, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, 4)
    off = 24
    alignment = 32

    def read_str() -> str:
        nonlocal off
        (ln,) = struct.unpack_from("<Q", mm, off)
        off += 8
        s = mm[off : off + ln].decode("utf-8")
        off += ln
        return s

    def read_val(vtype: int):
        nonlocal off
        fixed = {
            0: "<B",
            1: "<b",
            2: "<H",
            3: "<h",
            4: "<I",
            5: "<i",
            6: "<f",
            7: "<B",
            10: "<Q",
            11: "<q",
            12: "<d",
        }
        if vtype in fixed:
            fmt = fixed[vtype]
            (val,) = struct.unpack_from(fmt, mm, off)
            off += struct.calcsize(fmt)
            return val
        if vtype == 8:
            return read_str()
        if vtype == 9:
            atype, alen = struct.unpack_from("<IQ", mm, off)
            off += 12
            for _ in range(alen):
                read_val(atype)
            return None
        raise ValueError(f"Unsupported GGUF metadata type {vtype}")

    for _ in range(n_kv):
        k = read_str()
        (vtype,) = struct.unpack_from("<I", mm, off)
        off += 4
        val = read_val(vtype)
        if k == "general.alignment" and isinstance(val, int) and val > 0:
            alignment = val

    tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
    for _ in range(n_tensors):
        name = read_str()
        (ndims,) = struct.unpack_from("<I", mm, off)
        off += 4
        dims = struct.unpack_from("<" + "Q" * ndims, mm, off)
        off += 8 * ndims
        ttype, toff = struct.unpack_from("<IQ", mm, off)
        off += 12
        tensors[name] = (dims, ttype, toff)

    data_base = (off + alignment - 1) // alignment * alignment
    return data_base, tensors


def decode_q8_0(buf: memoryview | mmap.mmap, byte_offset: int, rows: int, cols: int) -> np.ndarray:
    n_blocks = (rows * cols) // Q8_BLOCK_VALS
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_blocks * Q8_BLOCK_BYTES, offset=byte_offset).reshape(
        n_blocks, Q8_BLOCK_BYTES
    )
    scales = raw[:, :2].view(np.float16).astype(np.float32)  # [n_blocks, 1]
    quants = raw[:, 2:].view(np.int8).astype(np.float32)     # [n_blocks, 32]
    return (scales * quants).reshape(rows, cols)


def encode_q8_0(mat: np.ndarray) -> np.ndarray:
    blocks = mat.reshape(-1, Q8_BLOCK_VALS)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    d_f16 = (amax / 127.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
    qs = np.clip(np.rint(blocks * inv_d), -127.0, 127.0).astype(np.int8)
    out = np.empty((blocks.shape[0], Q8_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8)
    out[:, 2:] = qs.view(np.uint8)
    return out


def clone_file_fast(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    if os.path.exists(dst):
        os.unlink(dst)
    rc = subprocess.call(["cp", "--reflink=auto", src, dst])
    if rc != 0:
        shutil.copyfile(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate looped-core abliterated weights in Inkling-2-Mini GGUF.")
    ap.add_argument("--official", required=True, help="Official un-abliterated GGUF path")
    ap.add_argument("--uncensored", required=True, help="Uncensored abliterated GGUF path")
    ap.add_argument("--out", required=True, help="Output calibrated GGUF path")
    ap.add_argument("--loop-alpha", type=float, default=0.45, help="Delta scale inside looped core [core_start, core_end)")
    ap.add_argument("--outer-alpha", type=float, default=1.0, help="Delta scale outside looped core")
    ap.add_argument("--core-start", type=int, default=6, help="First looped core layer index (inclusive)")
    ap.add_argument("--core-end", type=int, default=18, help="End looped core layer index (exclusive)")
    ap.add_argument("--no-norm-preserve", action="store_true", help="Disable row-wise L2 norm restoration")
    ap.add_argument("--dry-run", action="store_true", help="Inspect norms and deltas without writing output file")
    args = ap.parse_args()

    t0 = time.time()
    norm_preserve = not args.no_norm_preserve

    with open(args.official, "rb") as f_off, open(args.uncensored, "rb") as f_unc:
        mm_off = mmap.mmap(f_off.fileno(), 0, access=mmap.ACCESS_READ)
        mm_unc = mmap.mmap(f_unc.fileno(), 0, access=mmap.ACCESS_READ)
        base_off, t_off = parse_gguf_layout(mm_off)
        base_unc, t_unc = parse_gguf_layout(mm_unc)
        if base_off != base_unc or len(mm_off) != len(mm_unc):
            raise RuntimeError("Official and Uncensored GGUF layouts do not match byte-for-byte")

        targets: list[tuple[int, str, tuple[int, ...], int]] = []
        for l in range(64):
            nm = f"blk.{l}.attn_output.weight"
            if nm not in t_off or nm not in t_unc:
                continue
            dims, ttype, toff = t_unc[nm]
            if ttype != GGML_TYPE_Q8_0 or len(dims) != 2:
                continue
            cols, rows = int(dims[0]), int(dims[1])
            nbytes = (rows * cols // Q8_BLOCK_VALS) * Q8_BLOCK_BYTES
            a_u8 = np.frombuffer(mm_off, dtype=np.uint8, count=nbytes, offset=base_off + t_off[nm][2])
            b_u8 = np.frombuffer(mm_unc, dtype=np.uint8, count=nbytes, offset=base_unc + toff)
            if not np.array_equal(a_u8, b_u8):
                targets.append((l, nm, dims, toff))
            del a_u8, b_u8

        print(f"Found {len(targets)} modified attn_output.weight tensors (loop_alpha={args.loop_alpha}, "
              f"outer_alpha={args.outer_alpha}, norm_preserve={norm_preserve})")

        if not args.dry_run:
            print(f"Cloning {args.uncensored} -> {args.out} ...")
            clone_file_fast(args.uncensored, args.out)

        f_out = open(args.out, "r+b") if not args.dry_run else None
        mm_out = mmap.mmap(f_out.fileno(), 0, access=mmap.ACCESS_WRITE) if f_out else None

        try:
            for l, nm, dims, toff in targets:
                cols, rows = int(dims[0]), int(dims[1])
                w_off = decode_q8_0(mm_off, base_off + t_off[nm][2], rows, cols)
                w_unc = decode_q8_0(mm_unc, base_unc + toff, rows, cols)
                in_core = args.core_start <= l < args.core_end
                alpha = args.loop_alpha if in_core else args.outer_alpha

                w_cal = w_off + alpha * (w_unc - w_off)
                norm_off = np.linalg.norm(w_off, axis=1, keepdims=True)
                norm_unc = np.linalg.norm(w_unc, axis=1, keepdims=True)
                ratio_before = float(np.mean(norm_unc / np.maximum(norm_off, 1e-12)))

                if norm_preserve:
                    norm_cal = np.linalg.norm(w_cal, axis=1, keepdims=True)
                    w_cal = w_cal * (norm_off / np.maximum(norm_cal, 1e-12))

                rel_after = float(np.linalg.norm(w_cal - w_off) / np.linalg.norm(w_off))
                tag = "COREx3" if in_core else "OUTER "
                print(
                    f"  [{tag}] {nm:28s} alpha={alpha:.2f}  row_norm_unc/off={ratio_before:.6f}  "
                    f"||dW_cal||/||W_off||={rel_after:.5f}"
                )

                if mm_out is not None:
                    enc = encode_q8_0(w_cal)
                    nbytes = enc.size
                    dst = np.frombuffer(mm_out, dtype=np.uint8, count=nbytes, offset=base_unc + toff)
                    dst[:] = enc.ravel()
                    del dst
            if mm_out is not None:
                mm_out.flush()
        finally:
            if mm_out is not None:
                mm_out.close()
            if f_out is not None:
                f_out.close()
            mm_off.close()
            mm_unc.close()

    print(f"Done in {time.time() - t0:.2f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
