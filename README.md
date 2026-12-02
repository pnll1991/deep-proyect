<div align="center">

# `deep-proyect`

### High-Performance CUDA Inference Engine + **DeepConf** Test-Time Compute for **Inkling 2 Mini (26B Looped MoE)** on a Single 24 GB GPU

🌐 **English** · [**Español (`README.es.md`)**](README.es.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-sm__80%2B%20%7C%20RTX%203090%20tuned-76B900.svg)](#quick-start)
[![MMLU-Pro](https://img.shields.io/badge/MMLU--Pro-74.3%25%20%E2%86%92%2081.4%25%2B-8A2BE2.svg)](#test-time-intelligence-scaling-inkling-2-mini-deep--deepconf)
[![DeepConf](https://img.shields.io/badge/DeepConf%20v3-5%2F5%20splits%20%7C%20--33.5%25%20tokens-00B894.svg)](#v3-cuda-top-k-logprobs--deepconf-contested-split-ab)
[![Context](https://img.shields.io/badge/Context-131K%20--%20344K-informational.svg)](#cuda-engine-performance-on-rtx-3090-before-vs-after)
[![Parity](https://img.shields.io/badge/KL%20Parity-0.0%20%2F%200.0%20%2F%200.0-brightgreen.svg)](#parity-determinism--test-matrix)
[![Hot Kernels](https://img.shields.io/badge/Hot%20Kernels-82%2F82%20%7C%200%20spills-brightgreen.svg)](#kernel--register-audit)
[![Tests](https://img.shields.io/badge/Unit%20Tests-124%2F124%20%2B%20CUDA%20OK-brightgreen.svg)](#parity-determinism--test-matrix)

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

`deep-proyect` runs the full **Inkling 2 Mini** model (`26.4B` looped MoE: 24 physical layers with core layers 6–17 iterated 3 times = **48 logical visits per token**, 128 NVFP4/Q8_0 experts, hybrid sliding-window + global relative-bias attention, and short convolutions) alongside the official **DSpark** speculative drafter (`mtp.safetensors`) **100% resident in 24 GB of VRAM**, serving two models side-by-side over `/v1`:

1. **`inkling-2-mini` (ultra-fast direct mode, 0.0% overhead):**
   - **69.7 TFLOPS** FP8 Flash Attention at 131K (**+57.0%** vs baseline), **251.7 tok/s** decode at 55K context (**+78.8%**), **92.0 tok/s** at 130K (**+18.9%**), **28.65 W** true **P8** loaded idle power (**−82.7%**), **+1,183 MiB** free VRAM, and **0 register spills** across all `82/82` hot kernels.
   - Native OpenAI `logprobs` / `top_logprobs` (`0..20`) computed directly on GPU across all **200,064** vocabulary columns in **~25 µs**, sustaining **~159 tok/s** with speculative decoding active and **bit-exact greedy parity (`0.0 KL`)**.
2. **`inkling-2-mini-deep` (Test-Time Compute mode with CUDA + DeepConf v3):**
   - Scales **MMLU-Pro** accuracy from **`74.29%` (greedy)** to **`81.43%` (+7.14 pts)** via sequential official sampling over a hot KV prefix cache, confidence-weighted voting (*DeepConf*), online early abort of low-confidence spirals (`STOP/DONE`), and selective adversarial verification.
   - On the **5 hardest contested split questions** in MMLU-Pro, **v3 CUDA + DeepConf** climbs from **`4/5` (80%) to `5/5` (100%)** while spending **−33.5% fewer tokens and wall-clock time** (`64,959 → 43,175` tokens) compared to blind v1 Best-of-3 + Verifier.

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

---

## Two-Layer Architecture

### Layer 1 · Test-Time Compute Orchestrator (`serve/deep_loop.py`)

```mermaid
flowchart TD
    Req["Request /v1/chat/completions or /v1/messages (model: inkling-2-mini-deep)"] --> PassLoop["N=3 sequential passes (temp=1.0, hot KV prefix cache >3800 tok/s)"]
    PassLoop --> GPU_LP["maya-ik2 CUDA: ik2_logprob_rows_kernel (top_logprobs=5 in ~25 µs)"]
    GPU_LP --> Conf["O(1) ConfidenceTracker: c_t = -mean(top5_lp), W=128 sliding window -> min_group_conf"]
    Conf --> Abort{"window_conf < 0.78 * ref_conf after warmup (512 tok)?"}
    Abort -->|"Yes (low-conf spiral)"| Stop["Live Early Abort: STOP -> clean DONE drain"]
    Abort -->|"No (healthy trace)"| Quorum["Usable Quorum (excludes aborted or empty-truncated passes)"]
    Quorum --> ToolFast{"2/2 identical tool calls?"}
    ToolFast -->|"Yes"| Emit["Emit clean response (internal logprobs stripped unless client asked)"]
    ToolFast -->|"No"| Unan{"Unanimous across surviving quorum?"}
    Unan -->|"Yes (0 Verifier cost)"| PickBest["Select candidate with highest min_group_conf"]
    PickBest --> Emit
    Unan -->|"Real split (>=2 usable candidates)"| Verifier["Adversarial Verifier (temp=0.3, clean candidates ranked by confidence)"]
    Verifier --> SafeFallback["Verified answer (or DeepConf weighted-vote fallback on empty truncation)"]
    SafeFallback --> Emit
```

### Layer 2 · Native CUDA Engine `maya-ik2` (`src/ik2/`)

```mermaid
flowchart TD
    Engine["build/maya-ik2 (--serve, INFO logprobs=20)"] --> PF["Chunked Prefill (chunk=4096)"]
    PF --> FA["attn_flash FP8 (swizzled reg unpack + e4m3x4_h4_s8, 69.7 TFLOPS)"]
    PF --> K23["experts_pf_nvfp4 k23 (128-tiles, NVFP4 -> Tensor Cores)"]

    Engine --> CTL{"SpecCtl (P < draft_max_p & deterministic when temp<=0)"}
    CTL -->|"B = 1 (plain or P >= 65K)"| FT["fast_token (CUDA Graph, REG:96 attn + fused MoE down/conv)"]
    CTL -->|"B = 2..8 (speculative)"| DR["DSpark Drafter (fold_w_q8 INT8 -51 MiB + CUDA Graphs)"]
    DR --> FB["fast_block (verify B tokens in 1 graph, mv_q8p_block REG:64, 0.0 ULP)"]

    FT --> LPCheck{"GEN requests logprobs=k?"}
    FB --> LPCheck
    LPCheck -->|"No (0.0 overhead)"| OutT["Emit T <id>"]
    LPCheck -->|"Yes (0..20)"| LPK["ik2_logprob_rows_kernel<<<m, 256>>> over [m][200,064] FP32"]
    LPK --> OutTLP["Emit T <id> + LP <id> <lp> <top0>:<lp0> ..."]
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
| `./build/ik2_kernels_test` | **`all passed`** | FP8 Flash, `q8_tile_f32` `T=1..8`, `argmax_gemv_q8`, fused MoE, FP64 RoPE wrap at `pos=130014`, `rms_multi` |
| `serve.test_deep_loop` | **`10 / 10 OK`** | `c_t` math, sliding window, weighted vote overturning shaky majority, live early abort, usable quorum, logprob isolation |
| `serve.test_logprobs` | **`19 / 19 OK`** | `GEN logprobs=<k>` / `LP` wire protocol, SSE streaming, JSON mode, Responses API, multi-slot routing |
| `serve.test_telemetry` + `serve.test_loop_guard` | **`95 / 95 OK`** | P8 GPU idle downclock, clean `SIGTERM` shutdown, repetition/tool loop guards |
| Greedy parity `logprobs=false` vs `logprobs=true` | **`Bit-exact`** | `0.0 KL`, `top-1 == chosen token` at 100% of positions, `sum(exp(top_lp)) <= 1.0` |
| `kl_128` / `kl_16k` / `kl_65k` & `greedy_512` | **`0.0 KL` · `512/512`** | Exact equivalence across plain, speculative, and `--parallel 2` up to 130K |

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
| [`src/ik2/ik2_main.cu`](src/ik2/ik2_main.cu) | Resident/paged `maya-ik2` engine, `SpecCtl`, `ik2_logprob_rows_kernel`, and `LP` wire protocol |
| [`src/ik2/ik2_kernels.cu`](src/ik2/ik2_kernels.cu) | `82` zero-spill CUDA hot kernels (FP8 Flash Attention, NVFP4/Q8 MoE, MMA decode, exact Q8 blocks) |
| [`src/ik2/ik2_draft.cu`](src/ik2/ik2_draft.cu) | DSpark speculative drafter with INT8 `fold_w_q8`, CUDA Graphs, and FP64 RoPE |
| [`serve/deep_loop.py`](serve/deep_loop.py) | v3 Test-Time Compute loop: `ConfidenceTracker`, live early abort, DeepConf weighted vote & Verifier |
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
