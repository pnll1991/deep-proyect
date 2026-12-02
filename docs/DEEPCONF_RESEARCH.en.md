# Empirical Research & Systems Design of `deep-proyect`: Test-Time Intelligence Scaling with CUDA `logprobs` + DeepConf on RTX 3090

🌐 **English** · [**Español (`DEEPCONF_RESEARCH.md`)**](DEEPCONF_RESEARCH.md)

This document summarizes our empirical benchmarks on **Inkling 2 Mini** (`26.4B` total / `3.4B` active across 3 loops = 48 logical layer visits per token) running 100% locally on an **NVIDIA RTX 3090 (24 GB GDDR6X)**, and the engineering path from baseline inference to **`inkling-2-mini-deep` v3 (CUDA `top-k logprobs` + Meta AI DeepConf + Verifier)**.

---

## 1. First Principles on Inkling 2 Mini's Architecture

1. **NVFP4 is native pretraining, not post-hoc quantization:**
   - Thinking Machines trained Inkling 2 Mini *end-to-end* with **NVFP4** expert weights and **MXFP8** late layers.
   - Our paired MMLU-Pro ablation (`N = 70`, [`checkpoint_kv_ab_summary.json`](../benchmarks/deepconf/results/checkpoint_kv_ab_summary.json)) measured **the exact same `52/70 = 74.29%`** across all three configurations:
     - `Uncensored NVFP4 + KV FP8 (131K)` → **74.29%**
     - `Official NVFP4 + KV FP8 (131K)` → **74.29%** (`148.1 tok/s`)
     - `Official NVFP4 + KV FP16 (32K)` → **74.29%** (`145.2 tok/s`)
   - **Takeaway:** neither `KV FP8` nor the `Uncensored` LoRA sacrifices a single point of reasoning quality.

2. **Three internal loops buy algorithmic depth, not encyclopedic memory:**
   - Stratified MMLU-Pro (`280` questions, 20 across each of 14 subjects): **74.64% ± 2.52%**, hitting **100% in Physics**, **90% in Health**, and **85% in Math / Biology / Chemistry / Psychology**, versus 50–55% in History / Law / Philosophy.
   - On a 1-slot VRAM-resident engine, firing concurrent HTTP requests thrashes the KV cache (5.7× slower). Running passes **sequentially** reuses the hot KV prefix cache at **>3,800 tok/s**, making prefill virtually free on passes `2..N`.

---

## 2. Exact Paired MMLU-Pro Progression

| Configuration | Accuracy (`N=70`) | Delta vs Greedy | Key Observation |
|---|---:|---:|---|
| **Greedy Baseline (`temp=0.0`, 1 pass)** | `52/70` (**74.29%**) | — | 7 responses truncated inside `<think>` loops |
| **Official Sampling (`temp=1.0`, 5-pass mean)** | **76.29%** | `+2.00 pts` | Unlocks multi-path reasoning exploration |
| **Best-of-3 Majority Vote (`temp=1.0`)** | `55/70` (**78.57%**) | `+4.28 pts` | Saturates identically to Best-of-5 (`55/70 = 78.57%`) |
| **v1: Best-of-3 + Verifier on splits** | `57/70` (**81.43%**) | **`+7.14 pts`** | `58/70` (83%) are 3/3 unanimous; judge runs on only 17% |
| **Tool-Integrated Prototype (`run_python` + Judge)** | `59/70` (**84.29%** proj.) | **`+10.00 pts`** | Rescues algebraic/financial derivations (`Oracle = 87.1%`) |

### Why Best-of-5 + Verifier Dropped to `80.00%`
In [`best_of_5_70q_summary.json`](../benchmarks/deepconf/results/best_of_5_70q_summary.json), feeding 5 long candidate traces into the Verifier crowded the 8K output budget and caused judge truncations. **N = 3** is the Pareto optimum across diversity, verifier prompt compactness, and wall-clock latency.

---

## 3. The Jump to v3: Native CUDA `logprobs` + DeepConf (Meta AI / UCSD, ICLR 2026)

### Limitations of Blind v1
1. Two hesitant guesses (`E, E`) outvoted one rock-solid derivation (`G`) or forced an expensive 4th Verifier pass.
2. When a trace entered a low-confidence spiral, the engine kept burning up to 8,192 tokens.
3. When 2 passes agreed (`E, E`) and the 3rd hit `finish="length"` empty, v1 missed unanimity and triggered a redundant 8,192-token Verifier pass.

### How `deep-proyect` Solves All Three

1. **CUDA `ik2_logprob_rows_kernel` in [`src/ik2/ik2_main.cu`](../src/ik2/ik2_main.cu):**
   - Computes exact full-vocabulary `log-sum-exp` and `top-k` (`k <= 20`) across **200,064** FP32 columns directly on GPU (`256` threads/block, warp `__shfl_xor_sync` + shared memory, **0 changes** to the 82 audited hot kernels in `ik2_kernels.cu`).
   - In speculative decoding (`spec_step`, window `B=2..8`), scores all `m` accepted rows in **one batched launch** (`~25 µs`) before `block_rollback`, sustaining **~159 tok/s** with `top_logprobs=5` and **0.0 overhead** when `logprobs` is not requested.

2. **Streaming DeepConf Metric in [`serve/deep_loop.py`](../serve/deep_loop.py):**
   - Per-token confidence over both `<think>` and content tokens:
     $$c_t = -\frac{1}{k}\sum_{j=1}^{k} \max(-20, \log P(v_j)), \quad k = 5$$
   - An $O(1)$ `ConfidenceTracker` maintains a $W = 128$ sliding window and tracks **`min_group_conf`** (*Lowest Group Confidence*).
   - Empirically calibrated on Inkling 2 Mini (`softcap = 30`): clean traces score `min_group_conf ≈ 4.0 – 9.2`; confused/spiraling traces drop to `2.9 – 3.7`.

3. **Live Online Early Abort (`STOP/DONE`) & Usable Quorum:**
   - Once a prior pass completes cleanly with `ref_conf`, any subsequent pass dropping below `0.78 × ref_conf` after warmup (`512` tokens) triggers a per-pass `_LinkedEvent`, sending `STOP\n` to `maya-ik2` and draining cleanly to `DONE`.
   - Aborted and empty-truncated passes are excluded from the voting quorum when usable candidates exist.

### Paired A/B on the 5 Hardest Contested Splits ([`v3_deepconf_5split_ab.json`](../benchmarks/deepconf/results/v3_deepconf_5split_ab.json))

| Question | Gold | v1 (Blind Vote + Verif.) | v1 Tokens | v3 (CUDA + DeepConf) | v3 Tokens | Token Delta |
|---|:---:|:---:|---:|:---:|---:|---:|
| `physics:0` | `I` | OK | `11,013` | **OK (`I`)** | `9,558` | **−13.2%** |
| `philosophy:16` | `I` | OK | `7,987` | **OK (`I`)** | `7,943` | **−0.6%** |
| `law:16` | `G` | OK | `12,425` | **OK (`G`)** | `11,879` | **−4.4%** |
| `health:16` | `A` | **FAIL** | `11,084` | **OK (`A`)** | `3,712` | **−66.5%** |
| `economics:16` | `E` | OK | `22,450` | **OK (`E`)** | `10,083` | **−55.1%** |
| **TOTAL (5 splits)** | — | **`4 / 5` (80%)** | **`64,959`** | **`5 / 5` (100%)** | **`43,175`** | **−33.5%** |

---

## 4. v4 & v5 Evolution: Lossless `temp > 0` Speculative Sampling, `--parallel 3`, and Sandboxed `run_python`

1. **Lossless Speculative Sampling at `temp > 0` (`src/ik2/ik2_kernels.cu`, `ik2_draft.cu`, `ik2_main.cu`):**
   - `gemv_q8_softcap_logits` (`REG:40, STACK:0, LOCAL:0`, 0 extra VRAM) computes softcapped draft logits in-place in `d->base` and extracts top-64 candidates (`cand_topk`) for exact Leviathan et al. acceptance `min(1, p(d)/q(d))` + residual `norm(max(0, p - q))`.
   - On RTX 3090: `temp=1.0` jumped from `131.03 → 154.03 tok/s` (**+17.6%**, acceptance `44.8% → 49.3%`) while `temp=0.0` stays bit-exact (`0.0 KL`).
2. **Native `<think>` Budget-Forcing + KV-Prefix Verifier + High-Conf `2/2` Early Exit (`serve/deep_loop.py` v4/v5):**
   - Closing Inkling-2's native `<|end_message|><|message_model|><|content_text|>` at 75% budget eliminated 100% of empty 8K truncations (`6/18 → 0/18` in [`v4_deepconf_ab_6q.json`](../benchmarks/deepconf/results/v4_deepconf_ab_6q.json)), rescuing `business:16` (`None → F OK`, `−43.2%` tokens) and `law:4` (`G → E OK`).
   - `build_verifier_messages` preserves `messages` verbatim for 100% hot KV prefix reuse and includes compact `Reasoning excerpt`s.
3. **Multi-Slot `--parallel 3` + `logprobs` in `serve_multi` + Hardened `run_python` Sandbox (`serve/py_sandbox.py`):**
   - `131K` context + `--parallel 3` + drafter fit 100% resident in `22,974 / 24,576 MiB` VRAM (`1,196 MiB` free).
   - In [`v5_deepconf_ab_8q.json`](../benchmarks/deepconf/results/v5_deepconf_ab_8q.json), end-to-end `-deep` throughput climbed from `129.3 → 167.4 tok/s` (**+29.5%**, peak `185–205 tok/s` across 3 slots with per-slot `STOP <rid>`), while `run_python` runs inside `bwrap --unshare-all --clearenv` with zero network, no `/home`, no `/etc/passwd`, and strict CPU/RAM/NPROC `rlimit`s.
