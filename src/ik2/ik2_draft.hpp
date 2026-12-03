// src/ik2/ik2_draft.hpp - maya-ik2's drafter: Inkling 2's DSpark draft model (mtp.safetensors BF16, or GGUF Q8_0
// dflash / inkling2-mtp such as dspark-Inkling-2-Mini-Q8_0.gguf) with Tensor-Core Q8_0 GEMMs, FP8 global context KV,
// INT8 Markov fold table, and 100% CUDA-graphed Gumbel-Max Common Random Numbers speculative sampling.
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ik2::draft {

struct Drafter;

/// The target's layers whose stream is a tap (at their start), the final normed hidden being tap 7.
const std::vector<int>& tap_layers();
constexpr int kTaps = 8, kBlock = 8;

struct Noise {
    uint64_t salt = 0;
    float inv_temp = 0.0f;
    float cap = 30.0f;
};

/// Loads mtp.safetensors (BF16) or a dflash/inkling2-mtp GGUF (Q8_0 / BF16) onto the current device.
/// When kv8 is true, the global (non-sliding) draft layer stores K/V in FP8 E4M3 (2 KiB/pos instead of 4 KiB/pos).
Drafter* load(const std::string& path, int C, int ctx, cublasHandle_t blas, cudaStream_t s, bool kv8 = true);
void destroy(Drafter* d);
bool matrices_q8(const Drafter* d);
bool context_fp8(const Drafter* d);

/// The Markov head's bias folded through the target's output head (FP16 [n_rows][C] or planar Q8_0 without temp copy).
void fold(Drafter* d, const uint16_t* lm_f16, int n_rows);
void fold_q8(Drafter* d, const int8_t* q8, const uint16_t* q8d, int n_rows);

/// Context caches for positions pos0 .. pos0 + m - 1 from tap rows r0 .. r0 + m - 1 (taps [taps][ld][C] F32).
void write_context(Drafter* d, const float* taps, int ld, int r0, int m, int pos0, int total_end = 0);
/// Largest context ring capacity across layers.
int max_cap(const Drafter* d);
/// f_rnn from tap row `row`.
void set_f_rnn(Drafter* d, const float* taps, int ld, int row);

/// Drafts `proposals` tokens (out, host) after `anchor` at position `P`.
/// When `noise` is non-null (temp > 0), runs Gumbel-Max CRN sampling directly inside the captured CUDA Graph.
void propose(Drafter* d, int anchor, const float* anchor_h, int P, const uint16_t* lm_f16, int n_rows, int n_vocab,
             int* out, int proposals = kBlock - 1, const Noise* noise = nullptr);

/// Legacy Leviathan candidate-topk proposal fallback (`IK2_DRAFT_COUPLE=0`).
void propose_sample(Drafter* d, int anchor, const float* anchor_h, int P, const uint16_t* lm_f16, int n_rows,
                    int n_vocab, float logit_cap, int proposals,
                    const std::function<int(int, const int*, const float*, int)>& pick_fn, int* out);

/// Base logits through target's planar Q8_0 head.
void set_head_q8(Drafter* d, const int8_t* q8, const uint16_t* q8d);
/// Zero-reload OSD hot calibration of tap fusion weights + base/dflare/Markov scales.
void set_calibration(Drafter* d, const float* fuse_w, int n_fuse, float s_base, float s_dflare, float s_mk);
/// VRAM held by drafter weights + KV caches + tables, bytes.
size_t bytes(const Drafter* d);

/// Local-layer rings + f_rnn snapshot (host RAM or fast device-to-device swap for multi-slot speculative decode).
size_t local_context_bytes(const Drafter* d);
void save_local_context(Drafter* d, uint8_t* out);
void load_local_context(Drafter* d, const uint8_t* in);
void copy_local_device(Drafter* d, uint8_t* dev_buf, bool save);

/// Full conversation parking to/from host RAM (`IK2_SLOT_KEEP` / session cache).
size_t context_bytes(const Drafter* d, int P);
void save_context(Drafter* d, int P, uint8_t* out, const uint8_t* local_snap = nullptr);
void load_context(Drafter* d, int P, const uint8_t* in);

}  // namespace ik2::draft
