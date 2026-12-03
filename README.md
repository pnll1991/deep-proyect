<div align="center">

# `deep-proyect`

### High-Performance CUDA Inference Engine + **DeepConf** Test-Time Compute for **Inkling 2 Mini (26B Looped MoE)** on a Single 24 GB GPU

🌐 **English** · [**Español (`README.es.md`)**](README.es.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-sm__80%2B%20%7C%20RTX%203090%20tuned-76B900.svg)](#quick-start)
[![MMLU-Pro](https://img.shields.io/badge/MMLU--Pro-74.3%25%20%E2%86%92%2081.4%25%2B-8A2BE2.svg)](#test-time-intelligence-scaling-inkling-2-mini-deep--deepconf)
[![DeepConf](https://img.shields.io/badge/DeepConf%20v6.1-0.18s%20TTFT%20%7C%20CoW%20%2B%20CISC-00B894.svg)](#4-v61-phases-14-q8_0fp8-131k-drafter-graphed-gumbel-max-crn-cow-kv-quest-sparse-kv--live-think-ladder)
[![Context](https://img.shields.io/badge/Context-131K%20Full%20Spec%20--%20344K-informational.svg)](#cuda-engine-performance-on-rtx-3090-before-vs-after)
[![Parity](https://img.shields.io/badge/KL%20Parity-0.0%20%2F%200.0%20%2F%200.0-brightgreen.svg)](#parity-determinism--test-matrix)
[![Hot Kernels](https://img.shields.io/badge/Hot%20Kernels-0%20spills%20%7C%20Split--V%20%2B%20Quest-brightgreen.svg)](#kernel--register-audit)
[![Tests](https://img.shields.io/badge/Unit%20Tests-142%2F142%20%2B%20CUDA%20OK-brightgreen.svg)](#parity-determinism--test-matrix)

**Direct evolution of `pproyect` and [pnll1991/maya-inkling-mini](https://github.com/pnll1991/maya-inkling-mini) (`maya-ik2`, derived from [Project Maya](https://github.com/mw00/project-maya))**: combines **register-tuned Ampere (`sm_86`) CUDA kernels** with **native GPU `top-k logprobs`** and **DeepConf (ICLR 2026) + Adversarial Verification** to boost reasoning accuracy at inference time while cutting wasted tokens by a third.

[DeepConf & MMLU-Pro](#test-time-intelligence-scaling-inkling-2-mini-deep--deepconf) ·
[Architecture](#two-layer-architecture) ·
[RTX 3090 CUDA Benchmarks](#cuda-engine-performance-on-rtx-3090-before-vs-after) ·
[API Usage](#api-usage-openai--anthropic) ·
[Parity & Tests](#parity-determinism--test-matrix) ·
[Quick Start](#quick-start)

</div>

---

## Executive Summary

`deep-proyect` runs the full **Inkling 2 Mini** model (`26.4B` looped MoE: 24 physical layers with core layers 6–17 iterated 3 times = **48 logical visits per token**, 128 NVFP4/Q8_0 experts, hybrid sliding-window + global relative-bias attention, and short convolutions) alongside the **Q8_0 DSpark** speculative drafter (`dspark-Inkling-2-Mini-Q8_0.gguf` + **FP8 E4M3** `131,072` context cache) **100% resident in 24 GB of VRAM** (`1,464 MiB` free at `--parallel 3`), serving two models side-by-side over `/v1`:

1. **`inkling-2-mini` (ultra-fast direct mode, 0.0% overhead):**
   - **69.7 TFLOPS** FP8 Flash Attention at 131K (**+57.0%** vs baseline), **251.7 tok/s** decode at 55K context (**+78.8%**), **106.8 tok/s** speculative decode at **~70K** (`66,373` tokens, **>2.1×** vs old 65K drafter cap), **28.65 W** true **P8** loaded idle power (**−82.7%**), **1,464 MiB** free VRAM (**−297 MiB** footprint with `fold_q8` eliminating the `0.92 GiB` startup spike), and **0 register spills**.
   - **100% CUDA-Graphed Gumbel-Max CRN Speculative Sampling** (`0.000000 KL` exact with `min_p=0.05` / `top_p`, zero inner stream syncs) + **2-Stage Split-V GPU `logprobs`** (`64` CTAs/row across all 82 SMs with zero-copy mapped host memory).
2. **`inkling-2-mini-deep` (Test-Time Compute mode with CUDA + DeepConf v6.1):**
   - Scales **MMLU-Pro** accuracy from **`74.29%` (greedy)** to **`81.43%+`** via **Copy-on-Write (`page_ref`) shared KV pages** (`0.0 ms` duplicate prefill), **CISC exponential softmax confidence voting**, **AST / JSON / `CodeT` behavioral equivalence consensus**, **live `<think>` SSE streaming (`0.18s` TTFT — `111×` faster than buffered v5)**, **Delayed Ladder Hedge (`solo-1/1` in `1.09s` on concise queries)**, and a debiased First-Principles & Inverse Verifier with sandboxed `run_python`.
   - On the **5 hardest contested split questions** in MMLU-Pro, **CUDA + DeepConf** climbs from **`4/5` (80%) to `5/5` (100%)** while spending **−33.5% fewer tokens** (`64,959 → 43,175` tokens) compared to blind v1 Best-of-3 + Verifier.

<p align="center">
  <img src="docs/assets/hero-deepconf-en.svg" alt="Test-Time Intelligence Scaling & DeepConf Token Savings" width="100%">
</p>

---

## Test-Time Intelligence Scaling: `inkling-2-mini-deep` + DeepConf

### 1. Empirical MMLU-Pro Progression (RTX 3090 · NVFP4 + KV FP8)

Reproducible evaluation with [`lm-eval 0.4.13`](benchmarks/deepconf/run_deepconf_ab.py) (`280` stratified questions = `74.64% ± 2.52%`, achieving **100% Physics**, **90% Health**, and **85% Math / Biology / Chemistry / Psychology**) and exact paired A/B testing on the same `N = 70` questions (`5` per subject; raw summaries in [`benchmarks/deepconf/results/`](benchmarks/deepconf/results/)):

| Mode / Strategy | MMLU-Pro (`N=70`) | Delta vs Greedy | Key Empirical Finding |
|---|---:|---:|---|
| **`inkling-2-mini` Greedy (`temp=0.0`, 1 pass)** | `52 / 70` (**74.29%**) | — | Exact tie across KV FP8, KV FP16, and Official vs Uncensored NVFP4 (`52/70` on all 3) |
| **Official Sampling (`temp=1.0, top_p=1.0`, 5-pass mean)** | **76.29%** | `+2.00 pts` | Reduces `<think>` loop stalls and unlocks multi-path exploration |
| **Best-of-3 Majority Vote (`temp=1.0`)** | `55 / 70` (**78.57%**) | `+4.28 pts` | Saturates identically to Best-of-5 (`55/70 = 78.57%`) at 40% lower cost |
| **`inkling-2-mini-deep` v1 (Best-of-3 + Verifier)** | `57 / 70` (**81.43%**) | **`+7.14 pts`** | `83%` are 3/3 unanimous (0 judge overhead); Verifier runs on only `17%` |
| **Tool-Integrated Prototype (`deep` + `run_python` REPL)** | `59 / 70` (**84.29%** proj.) | **`+10.00 pts`** | Rescues algebraic/financial derivations (`Oracle pass@5+REPL = 87.1%`) |

### 2. v3 CUDA `top-k logprobs` + DeepConf: Contested Split A/B

By equipping `maya-ik2` with exact GPU `logprobs` and integrating **DeepConf** (Fu et al., Meta AI / UCSD, ICLR 2026) into [`serve/deep_loop.py`](serve/deep_loop.py), we re-ran live paired A/B evaluations on the hardest split questions where v1 required arbitration ([`v3_deepconf_5split_ab.json`](benchmarks/deepconf/results/v3_deepconf_5split_ab.json)):

| MMLU-Pro Question | Gold | v1 (Blind Vote + Verif.) | v1 Tokens | v3 (CUDA + DeepConf) | v3 Tokens | v3 Savings |
|---|:---:|:---:|---:|:---:|---:|---:|
| `physics:0` | `I` | OK | `11,013` | **OK (`I`)** | `9,558` | **−13.2%** |
| `philosophy:16` | `I` | OK | `7,987` | **OK (`I`)** | `7,943` | **−0.6%** |
| `law:16` | `G` | OK | `12,425` | **OK (`G`)** | `11,879` | **−4.4%** |
| `health:16` | `A` | **FAIL** | `11,084` | **OK (`A`)** | `3,712` | **−66.5%** |
| `economics:16` | `E` | OK | `22,450` | **OK (`E`)** | `10,083` | **−55.1%** |
| **Total (5 splits)** | — | **`4 / 5` (80%)** | **`64,959`** | **`5 / 5` (100%)** | **`43,175`** | **−33.5%** |

> On extreme long-reasoning items (`biology:12`, `business:16`), v3 also cut generated tokens by **−35.6%** (`24,214 → 15,594`) and **−25.0%** (`32,768 → 24,576`). Read the full research monograph in [`docs/DEEPCONF_RESEARCH.en.md`](docs/DEEPCONF_RESEARCH.en.md) ([Español](docs/DEEPCONF_RESEARCH.md)).

### 3. v4 & v5 Upgrades: Lossless `temp > 0` Speculative Sampling, `--parallel 3` Multi-Slot `logprobs`, Budget-Forcing & Sandboxed `run_python`

- **CUDA Lossless Speculative Sampling (`temp > 0`):** replaced argmax point-mass acceptance (`q=1`) in `spec_step` with exact Leviathan et al. (2023) rejection sampling (`min(1, p(d)/q(d))` + normalized residual `max(0, p - q)`) via in-place `gemv_q8_softcap_logits` (`REG:40, STACK:0, LOCAL:0`, 0 extra VRAM). Measured on RTX 3090: `temp=1.0` jumped **`131.0 → 154.0 tok/s` (+17.6%, acceptance `44.8% → 49.3%`)**, while `temp=0.0` remains **100% bit-exact (`0.0 KL`)**.
- **Native Inkling-2 `<think>` Budget-Forcing + KV-Prefix Verifier + High-Conf `2/2` Early Exit:** closing Inkling-2's native `<|end_message|><|message_model|><|content_text|>` at 75% budget eliminated **100% of empty 8K truncations** (`6/18 → 0/18` passes) and rescued `business:16` (`None → F OK`, −43.2% tokens) and `law:4` (`G → E OK`) in [`v4_deepconf_ab_6q.json`](benchmarks/deepconf/results/v4_deepconf_ab_6q.json).
- **v5 `--parallel 3` Multi-Slot Batched `logprobs` + Hardened `run_python` Sandbox (`serve/py_sandbox.py`):** wired batched GPU `logprobs` (`LP <rid>`) into `serve_multi` (`131K` ctx + `--parallel 3` + drafter in `22.97 / 24.58 GiB` VRAM, `1.20 GiB` free), lifting `-deep` aggregate throughput from `129.3 → 167.4 tok/s` end-to-end (**+29.5%**, peak `185–205 tok/s` across 3 slots, solo path preserves full lossless speculative decoding) with rootless `bwrap --unshare-all` Python verification ([`v5_deepconf_ab_8q.json`](benchmarks/deepconf/results/v5_deepconf_ab_8q.json)).

### 4. v6.1 (Phases 1–4): Q8_0+FP8 131K Drafter, Graphed Gumbel-Max CRN, CoW KV, Quest Sparse KV & Live `<think>` Ladder

Implemented across [`serve/deep_loop.py`](serve/deep_loop.py), [`src/ik2/ik2_draft.cu`](src/ik2/ik2_draft.cu), [`src/ik2/ik2_kernels.cu`](src/ik2/ik2_kernels.cu), and [`src/ik2/ik2_main.cu`](src/ik2/ik2_main.cu):

- **Phase 1 (`deep_loop` v6.1 + Serving):** softcap-calibrated 2-way tie margin cap in `token_confidence`, **CISC** exponential softmax voting (`beta=0.65`, skipping redundant Verifier calls when cluster posterior `>= 0.88`), `min_p=0.05`, `<0.05 ms` deterministic `should_use_python_tool` router, **live `<think>` SSE streaming (`~0.18s` TTFT)** + **Delayed Ladder Hedge (`1.2s`)** (`solo-1/1` fast exit on rock-solid answers without serializing hard multi-step problems), **AST / canonical JSON / `CodeT` sandbox behavioral equivalence clustering**, debiased First-Principles & Inverse Verifier, incremental `InklingRewriter._stream()` tool-call deltas, `MAYA_DEER_EXIT`, thread-safe `_generate_multi` prompt memoization, and zero-stall NVML telemetry (gating RM-locking `nvmlDeviceGetPcieThroughput` behind `MAYA_NVML_PCIE_THROUGHPUT=1`).
- **Phase 2 (Q8_0 Planar Drafter + FP8 131K Context + Graphed Gumbel-Max CRN + Split-V Logprobs):** unified GGUF `dspark-Inkling-2-Mini-Q8_0.gguf` loader with fused `wqkv`/`wgu` on Tensor Cores (`q8_tile`), **FP8 E4M3** global drafter KV (`256 MiB` covering the full `131,072` context instead of capping at `65,536`), direct `fold_q8` eliminating the `0.92 GiB` startup temp allocation, **100% CUDA-Graphed Gumbel-Max Common Random Numbers** speculative sampling (`0` inner `cudaStreamSynchronize`, `0.000000 KL` exact with `min_p`/`top_p`), and 2-stage **Split-V `logprobs`** (`64` CTAs/row + `cudaHostAllocMapped` zero-copy).
- **Phase 3 (Ref-Counted Copy-on-Write KV + Multi-Slot Drafter + Quest Sparse KV):** `page_ref` Copy-on-Write global KV pool (`5 µs` D2D `cow_page` only on diverging tail pages), cross-slot `Snap` cloning (`0.0 ms` duplicate prefill + `0` extra prompt KV pages up to `98K`), in-flight prefill coalescing, per-slot `Slot::draft_dev` (`16 MiB` D2D swap preserving speculative decode across multi-turn `>1024`-token chats and multi-slot decode), and optional CUDA-Graph-capturable **Quest** page-level `[min_k, max_k]` bounding-box sparse KV attention (`IK2_SPARSE_KV=1`, pinning Page 0 + 10 local pages `>= 2048` extent).
- **Phase 4 (Weight Forensics & Hot OSD Calibration Tools):** [`tools/ik2_loop_ablate.py`](tools/ik2_loop_ablate.py) (row-norm-preserving `DO-abliteration` inspection/blending across `blk.{4..23}.attn_output.weight`) and [`tools/ik2_osd_finetune.py`](tools/ik2_osd_finetune.py) (`0.05 ms` live `DRAFT_CAL` IPC calibration with held-out validation gating).

| Live `:18000` Metric (`RTX 3090`, `--parallel 3`, `ctx=131K`) | v5 Baseline | v6.1 (Phases 1–4) | Improvement |
|---|---|---|---|
| **VRAM Used (`nvidia-smi`, loaded + 3 slots)** | `23,003 MiB` (`1,168 MiB` free) | **`22,706 MiB` (`1,464 MiB` free)** | **`−297 MiB` used (`+296 MiB` free)** |
| **Drafter Speculative Context Cap** | `65,536` (`FP16`) | **`131,072` (`IK2_DRAFT_KV=fp8`)** | **`2.0×` full-context coverage** |
| **Long Context `~70K` (`66,373` tok NIAH + Decode)** | Drafter off `>65K` (`~50 tok/s`) | **`106.8 tok/s` + `100%` exact NIAH** | **`>2.1×` decode above 65K** |
| **`inkling-2-mini` (`temp=0` / `temp=1.0`, E2E Tarjan 384 tok)** | `111.4` / `114.2 tok/s` | **`117.7` / `119.8 tok/s`** (`173.9` code peak) | **`+5.7%` / `+4.9%` E2E (`0.0 KL`)** |
| **`inkling-2-mini-deep` Concise (`19 * 23`, SSE)** | `2.04 s` · **`TTFT = 2.04 s`** | **`1.09 s` · `TTFT = 0.243 s`** (`solo-1/1`) | **`1.87×` faster · `8.4×` better TTFT** |
| **`inkling-2-mini-deep` Diophantine + `run_python` (SSE)** | `20.29 s` · **`TTFT = 20.28 s`** | **`21.89 s` (6 rounds+Py) · `TTFT = 0.183 s`** | **`111×` better TTFT (`20.3s → 0.18s`)** |

---

## Two-Layer Architecture

### Layer 1 · Test-Time Compute Orchestrator (`serve/deep_loop.py` v6.1)

```mermaid
flowchart TD
    Req["Request /v1/chat/completions or /v1/messages (model: inkling-2-mini-deep)"] --> Hedge["Pass 0 starts solo at t=0 (live <think> SSE ~0.18s TTFT)"]
    Hedge -->|"Finishes <1.2s with conf >= 5.50"| SoloExit["Instant solo-1/1 exit (0 extra passes)"]
    Hedge -->|"Still thinking at 1.2s"| CoW["Passes 1..N-1 join via CoW Snap clone (0.0 ms prefill)"]
    CoW --> GPU_LP["maya-ik2 Split-V Logprobs (64 CTAs/row, softcap-calibrated c_t)"]
    GPU_LP --> Abort{"window_conf < 0.78 * ref_conf or 4-gram spiral?"}
    Abort -->|"Yes"| Stop["Live Early Abort: STOP <rid> -> clean DONE"]
    Abort -->|"No"| Quorum["AST / JSON / CodeT / Numeric Consensus + CISC Softmax Vote"]
    Quorum --> HighPost{"2/2 early agree or CISC posterior >= 88%?"}
    HighPost -->|"Yes (0 Verifier cost)"| Emit["Emit clean response (without duplicating streamed <think>)"]
    HighPost -->|"Real split"| Verifier["Debiased First-Principles & Inverse Verifier (+ run_python)"]
    Verifier --> Emit
```

### Layer 2 · Native CUDA Engine `maya-ik2` (`src/ik2/`)

```mermaid
flowchart TD
    Engine["build/maya-ik2 (--serve --parallel 3, CoW Paged KV)"] --> PF["Chunked Prefill + Prefill Coalescing + CoW Snap"]
    PF --> FA["attn_flash FP8 (69.7 TFLOPS) + optional Quest bbox build"]
    PF --> K23["experts_pf_nvfp4 k23 (128-tiles, NVFP4 -> Tensor Cores)"]

    Engine --> CTL{"Per-Slot SpecCtl + 16 MiB D2D draft_dev swap (P < 131K)"}
    CTL -->|"Plain / Multi-slot batch"| FT["fast_token / fast_slots (CUDA Graph + optional Quest select)"]
    CTL -->|"B = 2..8 (speculative)"| DR["Q8_0 DSpark + FP8 131K KV + Graphed Gumbel-Max CRN"]
    DR --> FB["fast_block (verify B tokens in 1 graph + optional Quest select)"]

    FT --> LPCheck{"GEN requests logprobs=k?"}
    FB --> LPCheck
    LPCheck -->|"No (0.0 overhead)"| OutT["Emit T <rid> <id>"]
    LPCheck -->|"Yes (0..20)"| LPK["Split-V 2-stage logprobs (64 CTAs/row, mapped zero-copy)"]
    LPK --> OutTLP["Emit T <rid> <id> + LP <rid> <id> <lp> <top0>:<lp0> ..."]
```

### How CUDA `logprobs` + DeepConf Work Under the Hood

1. **Zero-Regressions Full-Vocab GPU Logprobs ([`src/ik2/ik2_main.cu`](src/ik2/ik2_main.cu)):**
   - `ik2_logprob_rows_kernel` reuses `strata::ds4::LpStride` (online per-thread `log-sum-exp` + `top-k` with deterministic lower-ID tie-breaking) across row stride `c.n_rows` and valid vocabulary `c.n_vocab = 200,064`, leaving **all 82 audited hot kernels** in `ik2_kernels.cu` completely untouched.
   - During speculative decoding (`spec_step`), `fast_block` already leaves all `m` accepted softcapped rows in `dev_work(0).logits`; a single batched `<<<m, 256>>>` launch before `block_rollback` computes all `m` full-vocabulary distributions in ~25 µs. On greedy paths (`OutMode::kArgmax`, which skips `softcap` by monotonicity), `k::softcap` runs right before the logprob kernel only when `logprobs >= 0`.
2. **Sliding-Window Lowest Group Confidence:**
   - At each token $t$, $c_t = -\frac{1}{5}\sum_{j=1}^5 \max(-20, \log P(v_j))$. Confident reasoning steps score `5–11`; sustained drops (`< 3.6`) over a $W = 128$ sliding window expose confused or looping traces in real time.
3. **Live Early Abort (`_LinkedEvent` + `STOP/DONE`) & Usable Quorum:**
   - Once a prior pass finishes cleanly with `ref_conf`, any subsequent pass whose 128-token window drops below `0.78 × ref_conf` after warmup (`512` tokens) triggers a per-pass cancel event, sending `STOP\n` to `maya-ik2` and draining cleanly to `DONE` without dropping the client stream.
   - Aborted or empty-truncated passes are excluded from the voting quorum when valid candidates exist, preventing wasted 8K Verifier passes when surviving passes already agree.

---

## CUDA Engine Performance on RTX 3090: Before vs After

<p align="center">
  <img src="docs/assets/hero-cuda-en.svg" alt="CUDA Engine maya-ik2 on 1x RTX 3090: Baseline vs deep-proyect" width="100%">
</p>

Reference hardware: **1× NVIDIA RTX 3090 (24 GB GDDR6X, `sm_86`, 310 W power limit, PCIe Gen3 x16)**, `Inkling-2-Mini-Maya-L-NVFP4.gguf` + `mtp.safetensors`, `IK2_KV=fp8`.

### End-to-End HTTP Workloads (`/v1/chat/completions`, `temperature=0`)

| Workload | Baseline R0 (tok/s) | 5x Median (GPU idle) | Peak (headless) | Gain vs R0 |
|---|---:|---:|---:|---:|
| **`structured_json`** (schema valid) | `242.1` | **`272.0`** (`1.136 J/tok`) | **`284.2`** (`1.084 J/tok`) | **+12.4% (+17.4% peak)** |
| **`long_ctx_55k`** (needle + JSON, `c=687`) | `140.8` | **`251.7`** (`1.226 J/tok`) | **`264.1`** | **+78.8%** |
| **`code_python`** (module + pytest, `c=1190`) | `219.8` | **`229.8`** (`1.345 J/tok`) | **`235.4`** (`1.249 J/tok`) | **+4.5% (+7.1% peak)** |
| **`prose_spanish`** (free-form prose, `c=333`) | `112.0` | **`123.4`** (`2.493 J/tok`) | **`124.8`** (`2.460 J/tok`) | **+10.2% (+11.4% peak)** |
| **`ctx_130k`** (`p=130K, c=262`) | `77.4` | **`92.0`** (`3.340 J/tok`) | **`92.0`** | **+18.9%** |
| **Deep Prefill `130.3K` (TTFT)** | `2,645.9` (`49.3 s`) | **`3,197.0`** (`40.8 s`, −8.5 s) | **`3,865.5`** (@ 55K) | **+20.8%** |

---

## API Usage (OpenAI & Anthropic)

With `"deep_alias": true` in [`docs/inkling2-mini/deep-proyect.json`](docs/inkling2-mini/deep-proyect.json), `GET /v1/models` advertises both **`inkling-2-mini`** and **`inkling-2-mini-deep`**.

### 1. Deep Reasoning with DeepConf (`inkling-2-mini-deep`)

```bash
curl -s http://127.0.0.1:18000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini-deep",
    "messages": [
      {"role": "user", "content": "Prove why there are infinitely many primes of the form 4k + 3."}
    ],
    "max_tokens": 4096
  }'
```

Server logs report per-pass DeepConf telemetry in real time (`*` marks a pass pruned mid-stream by online early abort):

```text
[maya] deep_loop: n=3/3 mode=unanimous conf=[8.40,8.98,10.92] aborted=0 tokens=137 (1.2s)
[maya] deep_loop: n=3/3 mode=deepconf-vote conf=[4.25,3.97*,3.95*] aborted=2 tokens=856 (7.1s)
```

### 2. Per-Request `deep_loop` Tuning Knobs

```json
{
  "model": "inkling-2-mini-deep",
  "messages": [{"role": "user", "content": "..."}],
  "deep_loop": {
    "n": 3,
    "temperature": 1.0,
    "min_p": 0.05,
    "ladder": true,
    "solo_exit_conf": 5.5,
    "cisc_beta": 0.65,
    "verifier": true,
    "verifier_temperature": 0.3,
    "confidence": true,
    "top_logprobs": 5,
    "window": 128,
    "abort_warmup": 512,
    "abort_ratio": 0.78
  }
}
```

### 3. Standard OpenAI `logprobs` & Anthropic `/v1/messages`

```bash
# Native GPU top-k logprobs on OpenAI /v1/chat/completions
curl -s http://127.0.0.1:18000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "What is 17 * 23 + 19?"}],
    "temperature": 0.0,
    "logprobs": true,
    "top_logprobs": 5,
    "max_tokens": 256
  }'

# Native Anthropic /v1/messages with DeepConf
curl -s http://127.0.0.1:18000/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini-deep",
    "max_tokens": 2048,
    "messages": [{"role": "user", "content": "Audit this lock-free queue for ABA hazards..."}]
  }'
```

---

## Parity, Determinism & Test Matrix

### Kernel & Register Audit
- **`cuobjdump -res-usage`:** **`82 / 82`** hot kernels in `ik2_kernels.cu` compile with **`STACK:0` and `LOCAL:0`** (`mv_q8p_block_kernel<4,2,8>` `REG:64`, `attn_decode_mma_kernel<uint8_t>` `REG:96`, `experts_down_mma_combine_conv` `REG:56`, `argmax_gemv_q8_part_kernel` `REG:40`, `draft_ctx_kv_store_kernel` `REG:22`).

| Suite / Check | Result | Coverage |
|---|---|---|
| `./build/ik2_kernels_test` + `ds4_logprobs_test` | **`all passed`** | FP8 Flash, `q8_tile_f32` `T=1..8`, `argmax_gemv_q8` Gumbel CRN, Quest sparse KV, Split-V logprobs |
| `serve.test_deep_loop` | **`20 / 20 OK`** | Softcap tie cap, CISC posterior skip, Delayed Ladder `solo-1/1` + live SSE `<think>`, AST/JSON/`CodeT`, early abort |
| `serve.test_logprobs` + `serve.test_inkling2_frontend` | **`40 / 40 OK`** | `GEN logprobs=<k>` / `LP` wire protocol, incremental `InklingRewriter._stream()` tool deltas, `minimal` effort |
| `serve.test_multi` + `serve.test_loop_guard` | **`82 / 82 OK`** | Multi-slot CoW routing, `<\|content_invoke_tool_json\|>` safe guard, repetition/tool loop guards |
| Greedy & CRN parity | **`Bit-exact / 0.0 KL`** | `0.000000 KL` across plain, Gumbel-Max CRN speculative (`temp>0`), and CoW `--parallel 3` up to 131K |

---

## Quick Start

### Requirements
- **Linux** or **Windows (MSVC)**, CMake `>= 3.24`, Ninja, and Python `>= 3.10`.
- **NVIDIA CUDA** `12.8+ / 13.x`, GPU `sm_80+` (24 GB for full VRAM-resident model + drafter, or 8 GB+ via `docs/inkling2-mini/ik2-mini-8gb.json`).

### 1. Clone & Set Up Python Environment

```bash
git clone https://github.com/pnll1991/deep-proyect.git
cd deep-proyect
python3 -m venv .venv && source .venv/bin/activate
pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5" huggingface_hub
```

### 2. Build CUDA Engine & Kernel Tests

Adjust `CMAKE_CUDA_ARCHITECTURES` for your GPU (`86` RTX 3090, `89` RTX 4090, `120` RTX 5090):

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_BUILD_TESTS=ON

cmake --build build -j "$(nproc)" --target deep-proyect ik2_kernels_test
```

### 3. Download Weights & Build Tokenizer

```bash
# GGUF weights + official DSpark speculative drafter
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf --local-dir models
hf download thinkingmachines/Inkling-2-Mini mtp.safetensors --local-dir models

# Build local tokenizer bundle
python tools/strata_tokenizer.py \
  --gguf models/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --out ik2 \
  --chat-template tools/ik2/chat_template.jinja \
  --check
```

> Using `Maya-L` NVFP4 weights? [`docs/inkling2-mini/deep-proyect.json`](docs/inkling2-mini/deep-proyect.json) works out of the box. With `UD-Q4_K_XL.gguf`, update `--model` in the JSON or pass `DEEP_PROYECT_CONFIG=docs/inkling2-mini/ik2-mini.json`.

### 4. Launch Server & Run Tests

```bash
# Start OpenAI + Anthropic server on http://127.0.0.1:18000/v1
./deep-proyect.sh

# Verify advertised models (inkling-2-mini + inkling-2-mini-deep)
curl -s http://127.0.0.1:18000/v1/models | python3 -m json.tool

# Run full CUDA + Python test suites (124 unit tests)
./build/ik2_kernels_test
python -m unittest serve.test_deep_loop serve.test_logprobs serve.test_telemetry serve.test_loop_guard
```

---

## Repository Map

| Path | Description |
|---|---|
| [`src/ik2/ik2_main.cu`](src/ik2/ik2_main.cu) | Resident + CoW paged `maya-ik2` engine, `Slot::draft_dev`, Split-V GPU `logprobs`, Quest sparse KV & `DRAFT_CAL` |
| [`src/ik2/ik2_kernels.cu`](src/ik2/ik2_kernels.cu) | Zero-spill CUDA kernels (FP8 Flash, NVFP4/Q8 MoE, Tensor-Core draft MMA, Gumbel CRN, Quest `[min_k, max_k]`) |
| [`src/ik2/ik2_draft.cu`](src/ik2/ik2_draft.cu) | Unified GGUF `Q8_0` / `safetensors` DSpark drafter with `FP8` 131K KV, `fold_q8`, and graphed Gumbel-Max CRN |
| [`serve/deep_loop.py`](serve/deep_loop.py) | v6.1 Test-Time Compute: CISC voting, Delayed Ladder Hedge + live `<think>`, AST/JSON/`CodeT` consensus & Verifier |
| [`serve/py_sandbox.py`](serve/py_sandbox.py) | Rootless `bwrap --unshare-all` sandboxed Python execution for `run_python` and `CodeT` behavioral clustering |
| [`tools/ik2_loop_ablate.py`](tools/ik2_loop_ablate.py) | Looped-core (`blk.6..17`) row-norm-preserving `DO-abliteration` GGUF forensic & calibration tool |
| [`tools/ik2_osd_finetune.py`](tools/ik2_osd_finetune.py) | On-policy speculative distillation/calibration harness using zero-reload `DRAFT_CAL` + held-out validation gate |
| [`serve/server.py`](serve/server.py) | OpenAI (`/v1/chat/completions`, `/v1/responses`) + Anthropic (`/v1/messages`) HTTP server + `-deep` alias |
| [`serve/test_deep_loop.py`](serve/test_deep_loop.py) | Unit tests for DeepConf confidence, early pruning, usable quorum, and `logprobs` trimming/isolation |
| [`docs/DEEPCONF_RESEARCH.en.md`](docs/DEEPCONF_RESEARCH.en.md) | Technical research monograph ([Español](docs/DEEPCONF_RESEARCH.md)) |
| [`benchmarks/deepconf/`](benchmarks/deepconf/) | Reproducible MMLU-Pro paired A/B evaluator and experimental JSON summaries |
| [`tools/gen_readme_charts.py`](tools/gen_readme_charts.py) | Deterministic XML-validated SVG chart generator (EN/ES) |

---

## Credits, References & License

`deep-proyect` builds upon:
- **[Project Maya](https://github.com/mw00/project-maya)** (`v1.1.70`) by Peasant Smith ([@mw00](https://github.com/mw00)) & contributors, and **[Strata](https://github.com/Niko1221/Strata)** by [@Niko1221](https://github.com/Niko1221).
- **[pnll1991/maya-inkling-mini](https://github.com/pnll1991/maya-inkling-mini)** and the Ampere optimization rounds (`pproyect`).
- **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** by Thinking Machines Lab and GGUF quantizations by **[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)**.
- **Deep Think with Confidence (DeepConf)** — Yichao Fu et al., Meta AI & UCSD (ICLR 2026, `arXiv:2508.15260`).

Distributed under the **MIT License** ([LICENSE](LICENSE)). Model weights are governed by their **Apache 2.0** license.
