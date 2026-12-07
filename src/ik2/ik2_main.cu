// src/ik2/ik2_main.cu - maya-ik2: Inkling 2 (thinkingmachines/Inkling-2-Small, 594B / ~17B active) on one or two
// GPUs, from an `inkling2` GGUF in llama.cpp PR #32187's layout (docs/INKLING2.md; unsloth/Inkling-2-Small-GGUF's
// files: NVFP4, IQ3_XXS / IQ4_XS and Q*_K experts).
//
//   * The dense weights (attention, router, head) decoded once to FP16 in VRAM (the router in F32); cuBLAS' FP16 GEMMs
//     with F32 sums.  The attention (relative bias, sinks, sliding window, L2 clips) fused: an mma.sync kernel, and a
//     wgmma one on Hopper (sm_90a); the KV cache in FP16 (IK2_KV=fp8: E4M3).
//   * The routed experts as the GGUF holds them, all in pinned host memory (~323 GiB for UD-Q4_K_XL), and a cache of
//     them in VRAM (--cache-gb, at most what the GPU has room for).  A prompt goes through layer by layer in passes of
//     up to 16384 tokens, so each pass streams every expert it misses once, the next layer's prefetched while this one
//     runs; a scan-resistant eviction keeps a pass from flushing the cache.  IK2_WARM fills the cache at load with the
//     experts tokens pick most (a profile written with IK2_POP_OUT).
//   * Decode a token at a time; with IK2_CPU=1 a missing expert is computed on the CPU (AVX-512) when that is sooner
//     than its copy.  Two GPUs (--gpus 2): IK2_EP=1 deals each layer's experts to both (expert parallel - each with its
//     own cache and PCIe link), else the layers are split between them.
//
//   maya-ik2 --model FIRST-SHARD.gguf --serve [--max-context 262144] [--cache-gb 60] [--gpus 1] [--threads 8]
//            [--eos a,b]
//   maya-ik2 --model FIRST-SHARD.gguf --tokens 1,2,3|@FILE [--gen N] [--chunk 2048] [--dump DIR]
// --serve: Maya's engine protocol on stdin / stdout (serve/server.py's StrataEngine: INFO / READY, GEN, PP, T, DONE,
// STOP); --serve-ik2 the older @-line one.  --dump: each layer's output (blk.L.out) and the log-probabilities of every
// prompt position, F32 raw files ([T][C], [T][n_vocab]) - what tools/ik2_compare.py holds against ref/inkling2.py's
// seams.  Settings (IK2_*): docs/SETTINGS.md.
#include "ik2_cpu.hpp"
#include "ik2_cpu_deep.hpp"
#include "ik2_draft.hpp"
#include "ik2_kernels.cuh"
#include "../ds4/ds4_logprobs.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
static inline cudaError_t memPrefetchAsyncCompat(const void* devPtr, size_t count, int dstDevice, cudaStream_t stream = 0) {
    cudaMemLocation loc{};
    if (dstDevice < 0) {
        loc.type = cudaMemLocationTypeHost;
        loc.id = 0;
    } else {
        loc.type = cudaMemLocationTypeDevice;
        loc.id = dstDevice;
    }
    return cudaMemPrefetchAsync(devPtr, count, loc, 0, stream);
}
#define cudaMemPrefetchAsync memPrefetchAsyncCompat

static inline cudaError_t memAdviseCompat(const void* devPtr, size_t count, cudaMemoryAdvise advice, int device) {
    cudaMemLocation loc{};
    if (device < 0) {
        loc.type = cudaMemLocationTypeHost;
        loc.id = 0;
    } else {
        loc.type = cudaMemLocationTypeDevice;
        loc.id = device;
    }
    return cudaMemAdvise(devPtr, count, advice, loc);
}
#define cudaMemAdvise memAdviseCompat
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <fstream>
#include <functional>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <unordered_map>
#include <numeric>
#include <memory>
#include <string>
#include <thread>
#include <csignal>
#include <iostream>
#include <random>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

namespace k = ik2::k;

#define CU(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "maya-ik2: %s: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)
#define CB(x)                                                                                              \
    do {                                                                                                   \
        cublasStatus_t e_ = (x);                                                                           \
        if (e_ != CUBLAS_STATUS_SUCCESS) {                                                                 \
            std::fprintf(stderr, "maya-ik2: %s: cuBLAS status %d (line %d)\n", #x, (int) e_, __LINE__);    \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "maya-ik2: %s\n", m.c_str());
    std::exit(1);
}

std::string fmt_gib(size_t b) {
    char m[32];
    std::snprintf(m, sizeof m, "%.2f GiB", b / 1073741824.0);
    return m;
}
std::string g_fit_hint;   // the start's note when the experts did not fit, for the late check
bool g_serve_note = false;   // --serve (Maya's protocol): notes also as NOTE lines, which serve/server.py prints
// a line for the log, and under --serve the same as a NOTE (the server relays NOTE, INFO and VRAM lines only)
void note(const std::string& m) {
    std::printf("%s\n", m.c_str());
    if (g_serve_note) std::printf("NOTE maya-ik2: %s\n", m.c_str());
    std::fflush(stdout);
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- the files

struct Shards {
    std::vector<std::unique_ptr<strata::GgufFile>> files;
    std::vector<std::string> paths;
    std::map<std::string, std::pair<int, const strata::TensorInfo*>> by_name;

    explicit Shards(const std::string& first) {
        std::vector<std::string> ps{first};
        const size_t at = first.find("-00001-of-");
        if (at != std::string::npos) {
            const int n = std::atoi(first.c_str() + at + 10);
            for (int i = 2; i <= n; ++i) {
                char num[16];
                std::snprintf(num, sizeof num, "%05d", i);
                std::string p = first;
                p.replace(at + 1, 5, num);
                ps.push_back(p);
            }
        }
        for (const auto& p : ps) {
            files.emplace_back(new strata::GgufFile(p));
            paths.push_back(p);
            for (const auto& t : files.back()->tensors()) by_name[t.name] = {(int) files.size() - 1, &t};
        }
    }
    const strata::TensorInfo* info(const std::string& n) const {
        auto it = by_name.find(n);
        return it == by_name.end() ? nullptr : it->second.second;
    }
    const uint8_t* data(const std::string& n) const {
        auto it = by_name.find(n);
        if (it == by_name.end()) die("no tensor " + n);
        return files[it->second.first]->tensor_data(*it->second.second);
    }
    uint64_t file_offset(const std::string& n) const {
        auto it = by_name.find(n);
        return files[it->second.first]->data_start() + it->second.second->offset;
    }
    int file_of(const std::string& n) const { return by_name.at(n).first; }
    double num(const std::string& key) const {
        const auto* v = files[0]->get(key);
        if (!v) die("no key " + key);
        return v->num();
    }
    const strata::MetaValue* get(const std::string& key) const { return files[0]->get(key); }
};

size_t tensor_bytes(const strata::TensorInfo& t) {
    // (the blocks decoded here first: strata's block_geometry names NVFP4 but has no geometry for it)
    if (k::block_values((int) t.type)) return (size_t) (t.elements() / k::block_values((int) t.type)) * k::block_bytes((int) t.type);
    int e = 0, b = 0;
    if (!strata::block_geometry(t.type, e, b)) die(std::string("type ") + t.type_name() + " of " + t.name);
    return (size_t) (t.elements() / e) * b;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---- the model

struct Config {
    int n_layer, C, H, KV, D, E, K, F, window, d_rel, extent, extent_swa, block, n_vocab, n_rows;
    // A looped model (Inkling-2-Mini): the layers core0 .. core1 - 1 (whole blocks) run n_pass times a token, so a
    // token is n_visit layer visits (n_layer without a loop).  rank: the rank of the loop's message gates.
    int n_visit = 0, n_pass = 1, core0 = 0, core1 = 0, rank = 0;
    float eps, route_scale, qk_clip, rel_clip, alpha, n_floor, gate_cap, up_cap, logit_cap;
    std::vector<bool> sliding;   // by layer
};

// a dense matrix as the GGUF holds it, in VRAM: its blocks [N][K]
struct Mat {
    // (IK2_DENSE=q8 with Q8_0 blocks and K a multiple of 128: the blocks taken apart - the int8 values [N][K] and the
    //  blocks' FP16 scales [N][K / 32] - which a warp reads 128 values an instruction; raw is then null)
    int8_t* q8 = nullptr;
    uint16_t* q8d = nullptr;
    uint8_t* raw = nullptr;     // IK2_DENSE=q8: the blocks, one token's products straight over them
    uint16_t* f16 = nullptr;    // else (the default): an FP16 copy, every product a cuBLAS GEMM - measured faster on an
    int type = 0, N = 0, K = 0; // RTX PRO 6000 (16 against 21 ms a token), for 4 GiB more VRAM
};

struct Layer {
    int dev = 0;   // the GPU it runs on (--gpus: the layers in equal runs)
    bool sliding;
    // FP16 [out][in] (fused projections on !g_dense_q8, or when quant types match on g_dense_q8)
    Mat wq, wk, wv, wr, wgate, wo;
    Mat wqkvrg, wqrg, wk_dyn, wv_dyn;
    uint16_t *sink16 = nullptr;                    // F16 [H][C] (used in g_dense_q8; fused in !g_dense_q8)
    uint16_t *router16 = nullptr;                  // F16 [E][C]
    float *probs_b;                                // F32 [E]
    float *attn_norm, *q_in_norm, *k_in_norm, *v_in_norm, *ffn_norm;
    float *q_clip, *r_clip, *rel_proj;             // [H][D], [H][d_rel], [extent][d_rel]
    float *res_score, *ffn_res_score;              // [nq][C], [C]
    int n_res_q;
    float *sc_k, *sc_v, *sc_attn, *sc_mlp;         // [C'][4]
    uint16_t *sc_k_dyn16 = nullptr, *sc_v_dyn16 = nullptr;   // F16 [KV * 4][C] (used in g_dense_q8; fused in !g_dense_q8)
    // the experts: types, bytes an expert, host blocks, scales (host)
    int ty[3];
    size_t eb[3];            // bytes of a role's part of an expert
    size_t stride[3];        // bytes between two experts' parts in host[r] (eb, or 2 eb in a fused gate_up, or slot_bytes)
    const uint8_t* host[3];
    bool host_contig = false;
    size_t slot_bytes = 0;
    std::vector<float> scale[3];                   // empty: 1
    // a looped core's layer: its later passes' message gates by module (0 q's, 1 k's, 2 v's, 3 the MoE's) -
    // down [rank][2 C], forget and gain [rank][C] - and the four messages' queries [4][C] in that order (F32)
    float *lp_down[4] = {}, *lp_forget[4] = {}, *lp_gain[4] = {}, *lp_query = nullptr;
    uint16_t* lp_bf[4][3] = {};
    // the resident token path (every expert in VRAM): where each expert's blocks are, and the experts' scales, on the
    // device ([E] each; a scale's null: 1)
    uint8_t* tier_cold = nullptr;
    const uint8_t** tab_blob = nullptr;
    float* tab_sc[3] = {};
    std::vector<const uint8_t*> tab_h;             // (tab_blob on the host: a short prompt's groups)
    // the state: of the visit being run (bind_visit)
    uint16_t *kc = nullptr, *vc = nullptr;         // FP16 [kv_cap][KV * D] (IK2_KV=f16)
    uint8_t *kc8 = nullptr, *vc8 = nullptr;        // FP8 E4M3 [kv_cap][KV * D] (IK2_KV=fp8)
    uint32_t* bbox = nullptr;                      // Quest [n_pages][KV * D] FP16x2 (min_k, max_k)
    int kv_cap = 0;
    const int* page_table = nullptr;               // device [g_kv_max_pages] for paged global KV (null if unpaged/sliding)
    float *h_k, *h_v, *h_attn, *h_mlp;             // conv histories [3][C']
    float *rec_old[4] = {}, *rec_x[4] = {};        // (speculative) the convs' histories and inputs of a verify window
};

// Multi-slot serving (--parallel N): global visits share a paged KV pool (kKvPageSize = 256 positions/page),
// while sliding visits and conv histories are contiguous [g_parallel][...] per slot.
constexpr int kMaxParallel = 8;
int g_parallel = 1;
int g_kv_total_pages = 0;       // physical pages in shared global KV pool (0 when g_parallel == 1)
int g_kv_max_pages = 0;         // max logical pages per slot
int* g_kv_pt_d = nullptr;       // device [g_parallel][g_kv_max_pages] page tables (null when g_parallel == 1)
bool g_sparse_kv = false;       // IK2_SPARSE_KV=1: Quest page-level [min_k, max_k] sparse FP8 KV attention
int g_sparse_budget_pages = 64; // IK2_SPARSE_BUDGET_PAGES: Top-K pages kept per decode/verify step (default 64 = 16,384 tokens)
int g_sparse_max_lp = 0;        // allocated logical page capacity of g_sparse_pt_d
int* g_sparse_pt_d = nullptr;   // device [g_sparse_max_lp] temporary selected page table (CUDA-Graph-capturable)
int* g_sparse_pos_d = nullptr;  // device [kBlockMax] remapped effective positions (CUDA-Graph-capturable)

// A layer visit and its own state.  Without a loop a visit is a layer; a looped core's layer is visited once a pass,
// each time with that visit's K / V cache and conv histories (the weights, and the experts in the cache, are the
// layer's).  bind_visit() points the layer's state at a visit's (and slot's) before it runs.
struct Visit {
    int l = 0;        // the layer
    int pass = 0;     // the core's pass (0: its first, or a layer outside the core)
    uint16_t *kc = nullptr, *vc = nullptr;
    uint8_t *kc8 = nullptr, *vc8 = nullptr;
    uint32_t* bbox = nullptr;
    int kv_cap = 0;
    float *h_k = nullptr, *h_v = nullptr, *h_attn = nullptr, *h_mlp = nullptr;
    float *rec_old[4] = {}, *rec_x[4] = {};
};

struct Model {
    Config c;
    std::vector<Layer> L;
    std::vector<Visit> V;   // the visits of a token, in order
    Mat out_w;            // [n_rows][C]
    float *out_norm, *out_res_score, *embd_norm;
    float* lp_query_all = nullptr;   // a looped core's message queries, layer by layer ([n_core][4][C]: Layer::lp_query's)
    const uint8_t* embd;  // host Q8_0 [n_rows][C]
    int embd_type;
};

inline Layer& bind_visit(Model& M, int v, int slot = 0) {
    const Visit& Vi = M.V[v];
    Layer& Ly = M.L[Vi.l];
    const size_t C = M.c.C, KD = (size_t) M.c.KV * M.c.D;
    const size_t kv_off = (Ly.sliding && slot > 0) ? (size_t) slot * Vi.kv_cap * KD : 0;
    Ly.kc = Vi.kc ? Vi.kc + kv_off : nullptr;
    Ly.vc = Vi.vc ? Vi.vc + kv_off : nullptr;
    Ly.kc8 = Vi.kc8 ? Vi.kc8 + kv_off : nullptr;
    Ly.vc8 = Vi.vc8 ? Vi.vc8 + kv_off : nullptr;
    Ly.bbox = Vi.bbox;
    Ly.kv_cap = Vi.kv_cap;
    Ly.page_table = (!Ly.sliding && g_kv_pt_d) ? (g_kv_pt_d + (size_t) slot * g_kv_max_pages) : nullptr;
    Ly.h_k = Vi.h_k + (size_t) slot * 3 * KD;
    Ly.h_v = Vi.h_v + (size_t) slot * 3 * KD;
    Ly.h_attn = Vi.h_attn + (size_t) slot * 3 * C;
    Ly.h_mlp = Vi.h_mlp + (size_t) slot * 3 * C;
    for (int i = 0; i < 4; ++i) Ly.rec_old[i] = Vi.rec_old[i], Ly.rec_x[i] = Vi.rec_x[i];
    return Ly;
}

// ---- the device helpers

cublasHandle_t g_blas;
cudaStream_t g_s;
cudaStream_t g_cs;          // the experts' copies of the token path, beside the compute stream
cudaEvent_t g_ev;
bool g_overlap = true;      // IK2_OVERLAP=0: the copies on the compute stream, before the experts
// The CPU lane (IK2_CPU=1: on): a missing NVFP4 expert computed in host memory by the pool while the others' blocks
// are copied; its own blocks follow on the copy stream without being waited for ("lazy"), so it is in VRAM next time.
ik2::cpu::Pool* g_pool = nullptr;
double g_t_cpu_f[2] = {0.5e-3, 1.0e-3};   // seconds an expert on the pool, NVFP4 and Q8_0 (measured as it runs)
double& g_t_cpu = g_t_cpu_f[0];
bool g_cpu_q8 = false;                     // IK2_CPU_Q8=1: Q8_0 experts on the CPU lane too
double g_t_up = 0.36e-3;   // seconds an expert: the pool's (measured as it runs), the link's
uint64_t g_n_cpu = 0, g_n_wait = 0;
double g_cpu_busy = 0;   // the CPU lane's batches: their time in all, how many
long g_cpu_batches = 0;
bool g_lazy_cpu = false;   // IK2_LAZY_CPU=1: an expert still arriving from a lazy copy computed on the CPU
int g_lazy_max = 0, g_lazy_per = 0;   // IK2_LAZY_MAX, IK2_LAZY_PER: lazy batches in flight, lazy copies a call (0: any)
cudaStream_t g_ls = nullptr;          // IK2_LAZY_STREAM=1: lazy copies on their own stream
bool g_cpu_lazy = true;   // IK2_CPU_LAZY=0: a CPU-computed expert is not copied in afterwards (the link carries less)
constexpr int kRing = 256;
cudaEvent_t g_ring[kRing];                   // a lazy batch's end on the copy stream, by sequence number
uint64_t g_seq_next = 1, g_seq_done = 0;
void lazy_poll() {
    while (g_seq_done + 1 < g_seq_next && cudaEventQuery(g_ring[(g_seq_done + 1) % kRing]) == cudaSuccess) ++g_seq_done;
}

// IK2_PROF=1: the stream waited for at each phase's end, its time added to the phase (slower, but where it goes)
bool g_prof = false;
bool g_mv = true;   // IK2_MV=0: a few tokens' experts through the FP16 GEMMs too
// How often each expert is picked by a token (prefill and decode), [n_layer * E]: IK2_POP_OUT=FILE writes it at
// the end (int32 n_layer, int32 E, then uint64 counts); IK2_WARM=FILE fills the expert cache with the most picked
// experts at load, so the first requests do not start from an empty cache.
std::vector<uint64_t> g_pop;
int g_pop_E = 0;
void pop_count(int l, const int* top, int S) {
    if (g_pop.empty()) return;
    for (int i = 0; i < S; ++i) ++g_pop[(size_t) l * g_pop_E + top[i]];
}
void pop_dump() {
    const char* f = getenv("IK2_POP_OUT");
    if (!f || g_pop.empty()) return;
    FILE* o = std::fopen(f, "wb");
    if (!o) return;
    const int32_t hdr[2] = {(int32_t) (g_pop.size() / g_pop_E), (int32_t) g_pop_E};
    std::fwrite(hdr, 4, 2, o);
    std::fwrite(g_pop.data(), 8, g_pop.size(), o);
    std::fclose(o);
}
int g_pop_E_ep = 0;
// IK2_EP=1 with --gpus 2: expert parallel. Every layer's attention and dense weights (and the KV cache) on GPU 0;
// expert e of every layer belongs to GPU e & 1, each GPU with its own cache over all layers and its own PCIe link.
// In decode a layer's picks go to their GPUs at once, both links copying the misses side by side.
bool g_ep = false;
cudaEvent_t g_ep_x, g_ep_cp[2], g_ep_done;
// IK2_TP=1 with --gpus 2: the experts tensor-parallel instead. GPU d holds half of every expert: rows [d F/2, ..) of
// gate and up and rows [d C/2, ..) of down, so every miss is half on each link. A layer: each GPU its half of h
// (gate/up/SwiGLU), the halves swapped (P2P), each GPU its half of the output rows (down), concatenated on GPU 0.
// Attention, dense weights and the KV cache on GPU 0 as with IK2_EP.
bool g_tp = false;
cudaEvent_t g_tp_h[2];
int g_tp_F = 0, g_tp_C = 0;
inline bool dual() { return g_ep || g_tp; }
// which GPU an expert belongs to, [n_layer * E]: IK2_EP_SPLIT = GPU 1's share of the picks (0.5; GPU 0 also holds the
// attention, the dense weights and the KV cache). With IK2_WARM's profile each layer's experts are dealt by how often
// they are picked, so the two GPUs' shares come out as asked; without it by a hash of the expert.
std::vector<uint8_t> g_ep_own;
inline int ep_owner(int l, int e) { return g_ep_own[(size_t) l * g_pop_E_ep + e]; }
bool g_flash = true;   // IK2_FLASH=0: the prefill's attention (FP16 KV) through the logits in memory and cuBLAS, not fused
int g_n_sm = 0;
bool g_group = true;   // IK2_GROUP=0: 2 .. 8 tokens' experts a slot at a time, their attention a head at a time
bool g_group_exp = true, g_group_attn = true;   // (IK2_GROUP=1: the experts grouped only, 2: the attention only)
FILE* g_trace = nullptr;   // IK2_TRACE=FILE: each layer's picks, records of int32 (layer, T, K, T x K experts)
struct Prof {
    double attn = 0, route = 0, upload = 0, experts = 0, rest = 0;
    double core = 0;   // (in attn's place: the attention itself - the relative bias and the attention kernels)
    double pre = 0, proj = 0, prep = 0, post = 0;   // (in attn's place too: run_layer_attn's other parts)
    double t = 0;
    void start() {
        if (g_prof) cudaStreamSynchronize(g_s), t = now();
    }
    void lap(double& acc) {
        if (!g_prof) return;
        cudaStreamSynchronize(g_s);
        const double n = now();
        acc += n - t;
        t = n;
    }
} g_pf;

template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CU(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
    return p;
}

// Y [T][N] (ldy) = X [T][K] FP16 . W [N][K]^T FP16, F32 sums
void gemm16(const uint16_t* W, int N, int Kd, const uint16_t* X, int T, float* Y, int ldy, float beta = 0.0f) {
    const float one = 1.0f;
    CB(cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, Kd, &one, W, CUDA_R_16F, Kd, X, CUDA_R_16F, Kd, &beta, Y,
                    CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

uint8_t* g_stage = nullptr;   // a raw tensor on its way to its FP16 decode
size_t g_stage_bytes = 0;

bool g_dense_q8 = false;
// IK2_DENSE_MV=1: keep a layer's dense matrices as planar Q8_0 (int8 values + FP16 block scales) *as well as* the
// FP16 copy, and take a token's product over the planar form (k::mv_q8p, a warp a row) instead of a hipBLAS f16
// GEMM.  A Q8_0 matrix is 34 / 32 = 1.0625 bytes a value against FP16's 2, so at T = 1 - where the GEMM's macro tile
// is 16 rows deep and 1 is live - the product both reads half the weight bytes and skips the tensor cores.  Measured
// (tests/ik2_dense_bench.cu, the decode shapes): 27-48% less GPU time a call than the f16 GEMM.  The FP16 copy stays
// for T > 1 (prefill and the block path run GEMMs over it), so this costs VRAM: +0.55 GiB of dense weights here.
bool g_dense_mv = false;
// The KV cache in FP16 (IK2_KV=fp8: E4M3, half the bytes).  Against ref/inkling2.py over 48 tokens FP16 kept every
// top-1 token (KL mean 8.5e-4) and FP8 changed 5 (KL 8.3e-3): Inkling's router is full of near-ties, so FP8's 1.5% in
// layer 0's attention output already moves 7 of 48 tokens' experts.  The full layers' cache is 32 KB a token in FP16.
bool g_kv_fp8 = false;
bool g_kv_managed = false;
bool g_managed_experts = false;
size_t g_kv_room = 0;

struct PrefillTail {
    uint8_t* begin;
    size_t bytes;
};
std::vector<PrefillTail> prefill_tails;
size_t parked_bytes = 0;
bool tails_parked = false;

template <class T> T* work_alloc(size_t count, size_t hot_bytes = 2ULL << 20) {
    const size_t n = count * sizeof(T);
    if (!g_managed_experts || !(getenv("IK2_PARK_WORK") && atoi(getenv("IK2_PARK_WORK"))) ||
        n <= hot_bytes + (2ULL << 20))
        return dalloc<T>(count);
    T* p = nullptr;
    CU(cudaMallocManaged(&p, n));
    CU(cudaMemPrefetchAsync(p, n, 0, g_s));
    const size_t first = (hot_bytes + 65535) & ~size_t(65535);
    prefill_tails.push_back({(uint8_t*)p + first, n - first});
    parked_bytes += n - first;
    return p;
}
void place_tails(bool host) {
    if (prefill_tails.empty() || tails_parked == host) return;
    CU(cudaStreamSynchronize(g_s));
    for (auto tail : prefill_tails)
        CU(cudaMemPrefetchAsync(tail.begin, tail.bytes, host ? cudaCpuDeviceId : 0, g_s));
    CU(cudaStreamSynchronize(g_s));
    tails_parked = host;
    std::fprintf(stderr, "scratch tails: %.3f GiB moved to %s\n", double(parked_bytes) / (1ULL << 30),
                 host ? "host" : "GPU");
}
template <class T> T* kv_alloc(size_t n, bool sliding) {
    if (sliding || !g_kv_managed) return dalloc<T>(n);
    T* ptr = nullptr;
    CU(cudaMallocManaged(&ptr, n * sizeof(T)));
    return ptr;
}
// Reusable double-buffered pinned staging for fast GPU Q8_0 planar unpack (freed after dense weights load)
uint8_t* g_dense_pin[2] = {nullptr, nullptr};
size_t g_dense_pin_bytes = 0;

// Q8_0 blocks (2 bytes of FP16 scale, 32 int8 values) taken apart into m.q8 / m.q8d on the device; false if the
// matrix cannot be kept so (another type, or K not a multiple of 128)
bool upload_planar(Mat& m, const std::vector<const uint8_t*>& parts, const std::vector<size_t>& part_values) {
    if (m.type != k::kQ8_0 || m.K % 128) return false;
    size_t n = 0;
    for (size_t v : part_values) n += v;
    const size_t nb_tot = n / 32;
    m.q8 = dalloc<int8_t>(n);
    m.q8d = dalloc<uint16_t>(nb_tot);
    constexpr size_t kChunkBlks = 512ULL * 1024;   // 512K blocks = 17.4 MiB raw per stage
    constexpr size_t kChunkRaw = kChunkBlks * 34;
    constexpr size_t kPinRingBytes = 64ULL << 20;  // 64 MiB/slot reused for dense unpack + resident preload
    if (!g_dense_pin[0]) {
        g_dense_pin_bytes = kPinRingBytes;
        for (int i = 0; i < 2; ++i) CU(cudaHostAlloc(&g_dense_pin[i], g_dense_pin_bytes, cudaHostAllocPortable));
    }
    if (g_stage_bytes < 2 * kChunkRaw) {
        if (g_stage) cudaFree(g_stage);
        g_stage = dalloc<uint8_t>(g_stage_bytes = 2 * kChunkRaw);
    }
    cudaEvent_t ev[2];
    for (int i = 0; i < 2; ++i) CU(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming));
    int cur = 0;
    size_t b_off = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        const uint8_t* p = parts[i];
        size_t rem = part_values[i] / 32;
        while (rem > 0) {
            const size_t take = std::min(rem, kChunkBlks);
            const size_t bytes = take * 34;
            CU(cudaEventSynchronize(ev[cur]));
            std::memcpy(g_dense_pin[cur], p, bytes);
            uint8_t* dst_raw = g_stage + (size_t) cur * kChunkRaw;
            CU(cudaMemcpyAsync(dst_raw, g_dense_pin[cur], bytes, cudaMemcpyHostToDevice, g_s));
            k::unpack_q8_planar(dst_raw, take, m.q8 + b_off * 32, m.q8d + b_off, g_s);
            CU(cudaEventRecord(ev[cur], g_s));
            p += bytes;
            b_off += take;
            rem -= take;
            cur ^= 1;
        }
    }
    CU(cudaStreamSynchronize(g_s));
    for (int i = 0; i < 2; ++i) cudaEventDestroy(ev[i]);
    return true;
}

// (IK2_DENSE_MV) the FP16 copy of a matrix that is also kept planar: T > 1's products are GEMMs over it, a token's
// are the planar GEMV.  Built from the blocks the matrix itself holds, so the GGUF is still read once; call it after
// upload_planar / try_load_fused_raw, never instead of them.
void add_f16_shadow(Mat& m) {
    if (m.f16 || !(m.q8 || m.raw)) return;
    m.f16 = dalloc<uint16_t>((size_t) m.N * m.K);
    if (m.q8) k::decode_q8p_f16(m.q8, m.q8d, (size_t) m.N * m.K, m.f16, g_s);
    else k::decode_f16(m.type, m.raw, (size_t) m.N * m.K, m.f16, g_s);
}

Mat load_mat(const Shards& S, const std::string& n, int N, int Kd) {
    const auto* t = S.info(n);
    if (!t) die("no tensor " + n);
    if (t->elements() != (uint64_t) N * Kd) die(n + ": " + std::to_string(t->elements()) + " values");
    if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
        die(n + ": type " + t->type_name() + " not read here");
    Mat m;
    m.type = (int) t->type, m.N = N, m.K = Kd;
    const size_t nb = tensor_bytes(*t);
    if (g_dense_q8) {
        if (upload_planar(m, {S.data(n)}, {(size_t) N * Kd})) return m;
        m.raw = dalloc<uint8_t>(nb);
        CU(cudaMemcpy(m.raw, S.data(n), nb, cudaMemcpyHostToDevice));
        return m;
    }
    if (nb > g_stage_bytes) {
        if (g_stage) cudaFree(g_stage);
        g_stage = dalloc<uint8_t>(g_stage_bytes = nb);
    }
    CU(cudaMemcpy(g_stage, S.data(n), nb, cudaMemcpyHostToDevice));
    m.f16 = dalloc<uint16_t>((size_t) N * Kd);
    k::decode_f16(m.type, g_stage, (size_t) N * Kd, m.f16, g_s);
    CU(cudaStreamSynchronize(g_s));
    return m;
}

struct SegPack {
    float* dst[6];
    int off[7];
    int n;
};
// (float4 a thread when every width is a multiple of 4 - the segments' lookup unrolled, so the parameters stay in
// the constant bank instead of being copied to local memory for a dynamic index)
__global__ void unpack_segments4_kernel(const float4* __restrict__ src, int T, SegPack p) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    const int stride4 = p.off[p.n] >> 2;
    if (c4 >= stride4 || t >= T) return;
    const float4 v = src[(size_t) t * stride4 + c4];
    const int col = c4 << 2;
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < p.n && col >= p.off[s] && col < p.off[s + 1]) {
            const int w = p.off[s + 1] - p.off[s];
            *(float4*) (p.dst[s] + (size_t) t * w + (col - p.off[s])) = v;
        }
    }
}
__global__ void unpack_segments_kernel(const float* __restrict__ src, int T, SegPack p) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int stride = p.off[p.n];
    if (col >= stride || t >= T) return;
    const float v = src[(size_t) t * stride + col];
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < p.n && col >= p.off[s] && col < p.off[s + 1]) {
            const int w = p.off[s + 1] - p.off[s];
            p.dst[s][(size_t) t * w + (col - p.off[s])] = v;
        }
    }
}
void unpack_segments(const float* src, int T, const std::initializer_list<std::pair<float*, int>>& segs, cudaStream_t s) {
    SegPack p{};
    p.n = (int) segs.size();
    int off = 0, idx = 0;
    bool vec = ((uintptr_t) src & 15) == 0;
    p.off[0] = 0;
    for (const auto& sg : segs) {
        p.dst[idx] = sg.first;
        vec = vec && (sg.second & 3) == 0 && ((uintptr_t) sg.first & 15) == 0;
        off += sg.second;
        p.off[++idx] = off;
    }
    if (vec) {
        const dim3 grid((unsigned) ((off / 4 + 255) / 256), (unsigned) T);
        unpack_segments4_kernel<<<grid, 256, 0, s>>>((const float4*) src, T, p);
    } else {
        const dim3 grid((unsigned) ((off + 255) / 256), (unsigned) T);
        unpack_segments_kernel<<<grid, 256, 0, s>>>(src, T, p);
    }
}

struct MatPart {
    std::string name;
    int N = 0;
    std::vector<float> f32;
};

void ensure_stage(size_t nb) {
    if (nb > g_stage_bytes) {
        if (g_stage) cudaFree(g_stage);
        g_stage = dalloc<uint8_t>(g_stage_bytes = nb);
    }
}

Mat load_fused_f16(const Shards& S, const std::vector<MatPart>& parts, int Kd) {
    int N_tot = 0;
    for (const auto& pt : parts) N_tot += pt.N;
    Mat m;
    m.N = N_tot;
    m.K = Kd;
    m.f16 = dalloc<uint16_t>((size_t) N_tot * Kd);
    int row = 0;
    for (const auto& pt : parts) {
        if (pt.f32.empty()) {
            const auto* t = S.info(pt.name);
            if (!t) die("no tensor " + pt.name);
            if (t->elements() != (uint64_t) pt.N * Kd) die(pt.name + ": " + std::to_string(t->elements()) + " values");
            if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
                die(pt.name + ": type " + t->type_name() + " not read here");
            const size_t nb = tensor_bytes(*t);
            ensure_stage(nb);
            CU(cudaMemcpy(g_stage, S.data(pt.name), nb, cudaMemcpyHostToDevice));
            k::decode_f16((int) t->type, g_stage, (size_t) pt.N * Kd, m.f16 + (size_t) row * Kd, g_s);
        } else {
            const size_t nb = pt.f32.size() * 4;
            ensure_stage(nb);
            CU(cudaMemcpy(g_stage, pt.f32.data(), nb, cudaMemcpyHostToDevice));
            k::to_f16((const float*) g_stage, pt.f32.size(), m.f16 + (size_t) row * Kd, g_s);
        }
        row += pt.N;
    }
    CU(cudaStreamSynchronize(g_s));
    return m;
}

bool try_load_fused_raw(const Shards& S, const std::vector<MatPart>& parts, int Kd, Mat& out) {
    int ty = -1, N_tot = 0;
    size_t nb_tot = 0;
    for (const auto& pt : parts) {
        if (!pt.f32.empty()) return false;
        const auto* t = S.info(pt.name);
        if (!t) die("no tensor " + pt.name);
        if (t->elements() != (uint64_t) pt.N * Kd) die(pt.name + ": " + std::to_string(t->elements()) + " values");
        if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
            die(pt.name + ": type " + t->type_name() + " not read here");
        if (ty < 0) ty = (int) t->type;
        else if (ty != (int) t->type) return false;
        N_tot += pt.N;
        nb_tot += tensor_bytes(*t);
    }
    out = Mat{};
    out.type = ty;
    out.N = N_tot;
    out.K = Kd;
    {
        std::vector<const uint8_t*> ps;
        std::vector<size_t> vs;
        for (const auto& pt : parts) ps.push_back(S.data(pt.name)), vs.push_back((size_t) pt.N * Kd);
        if (upload_planar(out, ps, vs)) return true;
    }
    out.raw = dalloc<uint8_t>(nb_tot);
    size_t off = 0;
    for (const auto& pt : parts) {
        const size_t nb = tensor_bytes(*S.info(pt.name));
        CU(cudaMemcpy(out.raw + off, S.data(pt.name), nb, cudaMemcpyHostToDevice));
        off += nb;
    }
    return true;
}

// one token's product over a dense matrix kept as the GGUF's blocks, or planar
void mv1(const Mat& m, const float* x, float* y) {
    if (m.q8) k::mv_q8p(m.q8, m.q8d, m.N, m.K, x, y, g_s);
    else k::mv_blocks(m.type, m.raw, m.N, m.K, x, y, g_s);
}
// ... with up to two short convs on its rows: the planar Q8 product has them as its epilogue (a launch less each;
// those rows of y are then not written), any other matrix gets the product and then the convs
void mv1c(const Mat& m, const float* x, float* y, const k::MvConv& c0, const k::MvConv& c1 = k::MvConv{}) {
    if (m.q8) {
        k::mv_q8p_conv(m.q8, m.q8d, m.N, m.K, x, y, c0, c1, g_s);
        return;
    }
    k::mv_blocks(m.type, m.raw, m.N, m.K, x, y, g_s);
    for (const k::MvConv* cv : {&c0, &c1})
        if (cv->n) k::conv4_res(y + cv->r0, cv->hist, cv->w, cv->dyn, cv->heads, 1, cv->n, cv->res, cv->y, g_s);
}

bool g_rec = false;
bool allow_short_batch_products() {
    static const bool verify_only = getenv("IK2_VERIFY_ONLY") && atoi(getenv("IK2_VERIFY_ONLY"));
    return !verify_only || g_rec;
}
uint16_t* g_w16 = nullptr;   // a matrix's FP16 decode for the prompt path's GEMMs (the largest of a layer's)
size_t g_w16_n = 0;          // values it holds
// Y [T][N] = X [T][K] . W^T: one token straight over the blocks (x32), more through an FP16 decode and a GEMM (x16).
// A matrix larger than the decode buffer (the head: its few rows of logits) goes a token at a time over its blocks.
void matmul(const Mat& m, const float* x32, const uint16_t* x16, int T, float* Y, int ldy) {
    if (m.f16) {
        gemm16(m.f16, m.N, m.K, x16, T, Y, ldy);
        return;
    }
    static const bool use_q8_tile = !(getenv("IK2_Q8_TILE") && !atoi(getenv("IK2_Q8_TILE")));
    if (use_q8_tile && allow_short_batch_products() && m.q8 && T >= 2 && T <= 16 && m.K % 32 == 0) {
        k::q8_tile(m.q8, m.q8d, m.N, m.K, x16, T, Y, ldy, g_s);
        return;
    }
    if (m.q8 && T >= 4 && (size_t)m.N * m.K > g_w16_n && g_w16_n >= (size_t)m.K) {
        const int rows = (int)(g_w16_n / m.K);
        for (int r = 0; r < m.N; r += rows) {
            const int n = std::min(rows, m.N - r);
            k::decode_q8p_f16(m.q8 + (size_t)r * m.K, m.q8d + (size_t)r * (m.K / 32), (size_t)n * m.K, g_w16, g_s);
            gemm16(g_w16, n, m.K, x16, T, Y + r, ldy);
        }
        return;
    }
    if (m.K <= 8192 && (T == 1 || (size_t) m.N * m.K > g_w16_n)) {
        for (int t = 0; t < T; ++t) mv1(m, x32 + (size_t) t * m.K, Y + (size_t) t * ldy);
        return;
    }
    if (m.q8) k::decode_q8p_f16(m.q8, m.q8d, (size_t) m.N * m.K, g_w16, g_s);
    else k::decode_f16(m.type, m.raw, (size_t) m.N * m.K, g_w16, g_s);
    gemm16(g_w16, m.N, m.K, x16, T, Y, ldy);
}

std::vector<float> host_f32(const Shards& S, const std::string& n, size_t expect) {
    const auto* t = S.info(n);
    if (!t) die("no tensor " + n);
    if (t->elements() != expect) die(n + ": " + std::to_string(t->elements()) + " values, expected " + std::to_string(expect));
    std::vector<float> v(expect);
    const uint8_t* p = S.data(n);
    if (t->type == 0) {
        std::memcpy(v.data(), p, expect * 4);
    } else if (t->type == 30) {
        for (size_t i = 0; i < expect; ++i) v[i] = bf16_to_f32((uint16_t) (p[2 * i] | (p[2 * i + 1] << 8)));
    } else if (k::block_values((int) t->type)) {
        k::decode_host((int) t->type, p, expect, v.data());
    } else {
        die(n + ": type " + t->type_name());
    }
    return v;
}
float* dev_f32(const std::vector<float>& v) {
    float* p = dalloc<float>(v.size());
    CU(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return p;
}
uint16_t* dev_f16(const std::vector<float>& v) {
    const size_t nb = v.size() * 4;
    ensure_stage(nb);
    CU(cudaMemcpy(g_stage, v.data(), nb, cudaMemcpyHostToDevice));
    uint16_t* p = dalloc<uint16_t>(v.size());
    k::to_f16((const float*) g_stage, v.size(), p, g_s);
    CU(cudaStreamSynchronize(g_s));
    return p;
}
// The GGUF can store expanded BF16 in nominal F32 tensors. Only build the
// compact decode copy when every discarded bit is zero.
uint16_t* exact_bf16(const std::vector<float>& values) {
    std::vector<uint16_t> bits(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        uint32_t word;
        std::memcpy(&word, &values[i], sizeof(word));
        if (word & 0xffffu) return nullptr;
        bits[i] = word >> 16;
    }
    uint16_t* device = dalloc<uint16_t>(bits.size());
    CU(cudaMemcpy(device, bits.data(), bits.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    return device;
}

float* load_f32(const Shards& S, const std::string& n, size_t expect) { return dev_f32(host_f32(S, n, expect)); }
uint16_t* load_f16(const Shards& S, const std::string& n, size_t expect) { return dev_f16(host_f32(S, n, expect)); }

// ---- loading the experts into pinned host memory: pread from the files, several at once

#ifdef _WIN32
inline void* ik2_anon_alloc(size_t bytes) {
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}
inline void ik2_anon_free(void* p, size_t) {
    if (p) VirtualFree(p, 0, MEM_RELEASE);
}
#else
inline void* ik2_anon_alloc(size_t bytes) {
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
}
inline void ik2_anon_free(void* p, size_t bytes) {
    if (p) ::munmap(p, bytes);
}
#endif

struct Pinned {
    struct Block {
        void* ptr = nullptr;
        size_t bytes = 0;
        bool mapped = false;
        bool registered = false;
    };
    std::vector<Block> blocks;
    ~Pinned() {
        for (const auto& b : blocks) {
            if (b.mapped) {
                if (b.registered) cudaHostUnregister(b.ptr);
                ik2_anon_free(b.ptr, b.bytes);
            } else if (b.ptr) {
                cudaFreeHost(b.ptr);
            }
        }
    }
};

void read_into_strided(const std::string& path, uint64_t off, int n_exp, size_t exp_bytes, size_t dst_stride,
                       uint8_t* dst) {
#ifdef _WIN32
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) die("cannot open " + path);
    const size_t chunk = 64ull << 20;
    for (int e = 0; e < n_exp; ++e) {
        size_t done = 0;
        uint8_t* ep = dst + (size_t) e * dst_stride;
        const uint64_t eoff = off + (uint64_t) e * exp_bytes;
        while (done < exp_bytes) {
            const DWORD want = (DWORD) std::min(chunk, exp_bytes - done);
            OVERLAPPED ov{};
            const uint64_t pos = eoff + done;
            ov.Offset = (DWORD) (pos & 0xFFFFFFFFull);
            ov.OffsetHigh = (DWORD) (pos >> 32);
            DWORD got = 0;
            if (!ReadFile(h, ep + done, want, &got, &ov) || got == 0) {
                CloseHandle(h);
                die("read failed: " + path);
            }
            done += (size_t) got;
        }
    }
    CloseHandle(h);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open " + path);
    const size_t chunk = 64ull << 20;
    for (int e = 0; e < n_exp; ++e) {
        size_t done = 0;
        uint8_t* ep = dst + (size_t) e * dst_stride;
        const uint64_t eoff = off + (uint64_t) e * exp_bytes;
        while (done < exp_bytes) {
            const ssize_t r = ::pread(fd, ep + done, std::min(chunk, exp_bytes - done), (off_t) (eoff + done));
            if (r <= 0) die("read failed: " + path);
            done += (size_t) r;
        }
    }
    posix_fadvise(fd, (off_t) off, (off_t) ((uint64_t) n_exp * exp_bytes), POSIX_FADV_DONTNEED);
    ::close(fd);
#endif
}

// ---- the expert cache in VRAM: per-size-class pools, O(1) S3-FIFO with ghost history

// GPU d's half of role r (0 gate, 1 up, 2 down) of an expert: offset in the role's part, bytes (IK2_TP)
inline void tp_part(const Layer& Ly, int d, int r, size_t& off, size_t& bytes) {
    const size_t rows = r < 2 ? (size_t) g_tp_F : (size_t) g_tp_C, rb = Ly.eb[r] / rows, half = rows / 2;
    off = (size_t) d * half * rb, bytes = half * rb;
}
inline size_t tp_bytes(const Layer& Ly, int d) {
    size_t o, b, t = 0;
    for (int r = 0; r < 3; ++r) tp_part(Ly, d, r, o, b), t += b;
    return t;
}
struct ExpertCache {
    static constexpr uint8_t kMaxFreq = 7;
    struct Pool {
        size_t slot_bytes = 0;
        int n_slots = 0, prob_cap = 0, n_layers = 0;
        int n_active = 0;               // slots in use as cache; [n_active, n_slots) lent out (lend)
        uint8_t* data = nullptr;
        std::vector<int> owner;         // slot -> expert idx (l * E + e), -1 if free
        std::vector<uint64_t> used;     // slot -> last tick
        std::vector<uint64_t> sseq;     // slot -> lazy batch seq (0: none)
        std::vector<uint8_t> qid;       // 0=free, 1=prob, 2=main
        std::vector<uint8_t> freq;      // saturating access counter [0..kMaxFreq]
        std::vector<int> prev, next;
        int prob_head = -1, prob_tail = -1, prob_sz = 0;
        int main_head = -1, main_tail = -1, main_sz = 0;
        int free_head = -1;
        uint64_t ghost_seq = 1;
    };

    int n_layers = 0, E = 0;
    std::vector<Pool> pools;
    std::vector<int> layer_pool;       // layer l -> pool index (-1 if on another GPU)
    std::vector<int> loc;              // l * E + e -> slot in pools[layer_pool[l]], or -1
    std::vector<uint64_t> ghost_at;    // l * E + e -> ghost_seq when evicted in decode (0: none)
    int last_handle = -1;
    bool scan = false;   // a long prefill's pass (evict_scan; IK2_SCAN=0: off)
    int tp = -1;         // IK2_TP: this GPU's half of every expert (its index), not whole experts
    uint64_t tick = 0, hits = 0, misses = 0, bytes_up = 0;
    double t_up = 0;

    static void push_back(Pool& P, int q, int s) {
        P.qid[s] = (uint8_t) q;
        P.prev[s] = -1;
        P.next[s] = -1;
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        if (tl < 0) hd = tl = s;
        else P.next[tl] = s, P.prev[s] = tl, tl = s;
        ++sz;
    }
    static int pop_front(Pool& P, int q) {
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        const int s = hd;
        if (s < 0) return -1;
        hd = P.next[s];
        if (hd >= 0) P.prev[hd] = -1;
        else tl = -1;
        P.prev[s] = P.next[s] = -1;
        P.qid[s] = 0;
        --sz;
        return s;
    }
    static int evict_from_prob(Pool& P, uint64_t t, bool& saw_busy_lazy) {
        const int n = P.prob_sz;
        for (int i = 0; i < n; ++i) {
            const int s = pop_front(P, 1);
            if (P.used[s] >= t) {
                push_back(P, 1, s);
                continue;
            }
            if (P.sseq[s] > g_seq_done) {
                lazy_poll();
                if (P.sseq[s] > g_seq_done) {
                    saw_busy_lazy = true;
                    push_back(P, 1, s);
                    continue;
                }
            }
            if (P.freq[s] > 0) {
                P.freq[s] = std::min<uint8_t>(P.freq[s] - 1, 1);
                push_back(P, 2, s);
                continue;
            }
            return s;
        }
        return -1;
    }
    static int evict_from_main(Pool& P, uint64_t t, bool& saw_busy_lazy) {
        int pinned_run = 0;
        while (P.main_sz > 0 && pinned_run < P.main_sz) {
            const int s = pop_front(P, 2);
            if (P.used[s] >= t) {
                ++pinned_run;
                push_back(P, 2, s);
                continue;
            }
            if (P.sseq[s] > g_seq_done) {
                lazy_poll();
                if (P.sseq[s] > g_seq_done) {
                    saw_busy_lazy = true;
                    ++pinned_run;
                    push_back(P, 2, s);
                    continue;
                }
            }
            pinned_run = 0;
            if (P.freq[s] > 0) {
                --P.freq[s];
                push_back(P, 2, s);
                continue;
            }
            return s;
        }
        return -1;
    }
    // A pass that streams nearly every expert of every layer in order (a long prefill), once the cache is full:
    // the victim is the most recently taken probation slot that is free to go (in practice an expert of the layer
    // just computed), not the oldest. Under the usual order such a pass, larger than the cache, evicts the experts of
    // the layers it is about to reach, and the next pass finds none of them (32k after other prompts: 9% hits);
    // like this, the streamed experts take turns in a few slots and the rest of the cache stays for the next pass.
    static int evict_scan(Pool& P, uint64_t t) {
        for (int s = P.prob_tail; s >= 0; s = P.prev[s]) {
            if (P.used[s] >= t) continue;
            if (P.sseq[s] > g_seq_done) {
                lazy_poll();
                if (P.sseq[s] > g_seq_done) continue;
            }
            unlink(P, s);
            return s;
        }
        return -1;
    }
    static int alloc_slot(Pool& P, uint64_t t, bool scan = false) {
        if (P.free_head >= 0) {
            const int s = P.free_head;
            P.free_head = P.next[s];
            P.next[s] = P.prev[s] = -1;
            return s;
        }
        if (scan) {
            const int s = evict_scan(P, t);
            if (s >= 0) return s;
        }
        for (int attempt = 0; attempt < 2; ++attempt) {
            bool saw_busy_lazy = false;
            int s = -1;
            if (P.prob_sz > P.prob_cap || P.main_sz == 0) {
                s = evict_from_prob(P, t, saw_busy_lazy);
                if (s < 0) s = evict_from_main(P, t, saw_busy_lazy);
            } else {
                s = evict_from_main(P, t, saw_busy_lazy);
                if (s < 0) {
                    const int prev_main = P.main_sz;
                    s = evict_from_prob(P, t, saw_busy_lazy);
                    if (s < 0 && P.main_sz > prev_main) s = evict_from_main(P, t, saw_busy_lazy);
                }
            }
            if (s >= 0) return s;
            if (attempt == 0 && saw_busy_lazy) {
                CU(cudaStreamSynchronize(g_cs));
                if (g_ls) CU(cudaStreamSynchronize(g_ls));
                g_seq_done = g_seq_next - 1;
                continue;
            }
            break;
        }
        die("expert cache: no slot free");
    }

    void init(const std::vector<Layer>& L, int dev, int n_layers_in, int E_in, size_t budget) {
        n_layers = n_layers_in;
        E = E_in;
        layer_pool.assign(n_layers, -1);
        loc.assign((size_t) n_layers * E, -1);
        ghost_at.assign((size_t) n_layers * E, 0);
        struct Group {
            size_t sb;
            std::vector<int> layers;
        };
        std::map<size_t, std::vector<int>> by_sb;
        for (int l = 0; l < n_layers; ++l) {
            if (dev >= 0 && L[l].dev != dev) continue;   // (dev -1: every layer, an expert-parallel GPU)
            const size_t eb = tp >= 0 ? tp_bytes(L[l], tp) : L[l].eb[0] + L[l].eb[1] + L[l].eb[2];
            const size_t sb = (eb + 255) / 256 * 256;
            by_sb[sb].push_back(l);
        }
        std::vector<Group> grps;
        for (auto& kv : by_sb) grps.push_back({kv.first, std::move(kv.second)});
        auto min_req_bytes = [&]() {
            size_t s = 0;
            for (const auto& g : grps) s += (size_t) std::min(E, (int) g.layers.size() * E) * g.sb;
            return s;
        };
        while (grps.size() > 1 && (min_req_bytes() > budget || grps.size() > 4)) {
            size_t best_waste = SIZE_MAX;
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < grps.size(); ++i) {
                const size_t w = grps[i].layers.size() * (grps[i + 1].sb - grps[i].sb);
                if (w < best_waste) best_waste = w, best_i = i;
            }
            grps[best_i + 1].layers.insert(grps[best_i + 1].layers.end(), grps[best_i].layers.begin(),
                                           grps[best_i].layers.end());
            grps.erase(grps.begin() + (ptrdiff_t) best_i);
        }
        const size_t hard_min = min_req_bytes();
        if (hard_min > budget)
            die("--cache-gb too small: need at least " + std::to_string((hard_min + (1 << 20) - 1) >> 20) + " MiB");
        size_t soft_min = 0;
        for (const auto& g : grps) soft_min += (size_t) std::min(E + 16, (int) g.layers.size() * E) * g.sb;
        const int min_base = soft_min <= budget ? E + 16 : E;

        pools.resize(grps.size());
        std::vector<int> pmin(grps.size()), pmax(grps.size());
        for (size_t p = 0; p < grps.size(); ++p) {
            pools[p].slot_bytes = grps[p].sb;
            pools[p].n_layers = (int) grps[p].layers.size();
            for (int l : grps[p].layers) layer_pool[l] = (int) p;
            pmax[p] = pools[p].n_layers * E;
            pmin[p] = std::min(min_base, pmax[p]);
        }
        auto used_for = [&](double spl) {
            size_t u = 0;
            for (size_t p = 0; p < pools.size(); ++p) {
                const int ns = std::clamp((int) std::floor(pools[p].n_layers * spl), pmin[p], pmax[p]);
                u += (size_t) ns * pools[p].slot_bytes;
            }
            return u;
        };
        double lo = 0.0, hi = (double) E;
        for (int it = 0; it < 60; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (used_for(mid) <= budget) lo = mid;
            else hi = mid;
        }
        size_t used = 0;
        for (size_t p = 0; p < pools.size(); ++p) {
            pools[p].n_slots = std::clamp((int) std::floor(pools[p].n_layers * lo), pmin[p], pmax[p]);
            used += (size_t) pools[p].n_slots * pools[p].slot_bytes;
        }
        size_t rem = budget - used;
        bool grew = true;
        while (grew) {
            grew = false;
            for (size_t p = 0; p < pools.size(); ++p) {
                if (pools[p].n_slots < pmax[p] && pools[p].slot_bytes <= rem) {
                    ++pools[p].n_slots;
                    rem -= pools[p].slot_bytes;
                    grew = true;
                }
            }
        }
        for (size_t p = 0; p < pools.size(); ++p) {
            Pool& P = pools[p];
            P.prob_cap = std::max(1, P.n_slots / 5);
            P.data = dalloc<uint8_t>((size_t) P.n_slots * P.slot_bytes);
            P.owner.assign(P.n_slots, -1);
            P.used.assign(P.n_slots, 0);
            P.sseq.assign(P.n_slots, 0);
            P.qid.assign(P.n_slots, 0);
            P.freq.assign(P.n_slots, 0);
            P.prev.assign(P.n_slots, -1);
            P.next.assign(P.n_slots, -1);
            for (int s = 0; s < P.n_slots - 1; ++s) P.next[s] = s + 1;
            P.free_head = P.n_slots > 0 ? 0 : -1;
            P.n_active = P.n_slots;
        }
    }
    int total_slots() const {
        int s = 0;
        for (const auto& P : pools) s += P.n_slots;
        return s;
    }
    size_t total_bytes() const {
        size_t b = 0;
        for (const auto& P : pools) b += (size_t) P.n_slots * P.slot_bytes;
        return b;
    }
    uint64_t& slot_sseq(int handle) { return pools[handle >> 20].sseq[handle & 0xfffff]; }
    // the slot of expert e of layer l, its blocks copied in if missing; pinned for this tick (not evicted in it)
    // st: the stream the copy is queued on; *missed (given): whether it was copied in now
    // copy false: the slot is taken but its blocks are the caller's to copy in (copy_in)
    uint8_t* get(const Layer& Ly, int l, int e, uint64_t t, cudaStream_t st = nullptr, bool* missed = nullptr,
                 bool copy = true, bool is_prefill = false) {
        if (!st) st = g_s;
        if (missed) *missed = false;
        const int idx = l * E + e;
        const int p = layer_pool[l];
        Pool& P = pools[p];
        if (loc[idx] >= 0) {
            const int s = loc[idx];
            ++hits;
            P.used[s] = t;
            if (P.freq[s] < kMaxFreq) ++P.freq[s];
            last_handle = (p << 20) | s;
            return P.data + (size_t) s * P.slot_bytes;
        }
        ++misses;
        if (missed) *missed = true;
        const int best = alloc_slot(P, t, scan);
        if (P.owner[best] >= 0) {
            const int old_idx = P.owner[best];
            loc[old_idx] = -1;
            if (!is_prefill) ghost_at[old_idx] = P.ghost_seq;
        }
        if (!is_prefill) ++P.ghost_seq;
        const bool is_ghost = !is_prefill && ghost_at[idx] != 0 && (P.ghost_seq - ghost_at[idx]) <= (uint64_t) P.n_slots;
        P.owner[best] = idx;
        P.used[best] = t;
        P.sseq[best] = 0;
        P.freq[best] = is_ghost ? 1 : 0;
        push_back(P, is_ghost ? 2 : 1, best);
        loc[idx] = best;
        last_handle = (p << 20) | best;
        uint8_t* dst = P.data + (size_t) best * P.slot_bytes;
        if (copy) copy_in(Ly, e, dst, st);
        return dst;
    }
    static void unlink(Pool& P, int s) {
        const int q = P.qid[s];
        if (!q) return;
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        if (P.prev[s] >= 0) P.next[P.prev[s]] = P.next[s];
        else hd = P.next[s];
        if (P.next[s] >= 0) P.prev[P.next[s]] = P.prev[s];
        else tl = P.prev[s];
        P.prev[s] = P.next[s] = -1;
        P.qid[s] = 0;
        --sz;
    }
    static void rebuild_free(Pool& P) {
        P.free_head = -1;
        for (int s = P.n_active - 1; s >= 0; --s)
            if (P.owner[s] < 0 && P.qid[s] == 0) P.next[s] = P.free_head, P.prev[s] = -1, P.free_head = s;
    }
    // Lends the last k cache slots of pool p as one block of scratch (the experts in them are dropped), for a long
    // prefill whose passes stream the experts anyway; give_back() makes them cache slots again. Nothing may be in
    // flight on those slots (the caller synchronizes first).
    uint8_t* lend(int p, int k) {
        Pool& P = pools[p];
        if (k <= 0 || k > P.n_active) return nullptr;
        const int s0 = P.n_active - k;
        for (int s = s0; s < P.n_active; ++s) {
            unlink(P, s);
            if (P.owner[s] >= 0) loc[P.owner[s]] = -1, P.owner[s] = -1;
            P.used[s] = 0, P.sseq[s] = 0, P.freq[s] = 0;
        }
        P.n_active = s0;
        rebuild_free(P);
        return P.data + (size_t) s0 * P.slot_bytes;
    }
    void give_back(int p) {
        Pool& P = pools[p];
        P.n_active = P.n_slots;
        rebuild_free(P);
    }
    bool has(int l, int e) const { return loc[l * E + e] >= 0; }
    void copy_in(const Layer& Ly, int e, uint8_t* dst, cudaStream_t st) {
        if (tp >= 0) {   // (gate's half, up's half, down's half, packed)
            size_t off = 0;
            for (int r = 0; r < 3; ++r) {
                size_t o, b;
                tp_part(Ly, tp, r, o, b);
                CU(cudaMemcpyAsync(dst + off, Ly.host[r] + (size_t) e * Ly.stride[r] + o, b, cudaMemcpyHostToDevice, st));
                off += b, bytes_up += b;
            }
            return;
        }
        if (Ly.host_contig) {
            CU(cudaMemcpyAsync(dst, Ly.host[0] + (size_t) e * Ly.slot_bytes, Ly.slot_bytes, cudaMemcpyHostToDevice, st));
            bytes_up += Ly.slot_bytes;
            return;
        }
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            CU(cudaMemcpyAsync(dst + off, Ly.host[r] + (size_t) e * Ly.stride[r], Ly.eb[r], cudaMemcpyHostToDevice, st));
            off += Ly.eb[r];
            bytes_up += Ly.eb[r];
        }
    }
};

// ---- the forward

struct Work {
    static constexpr int kPackRing = 4;
    static constexpr int kMissBatch = 24;
    int Tm, ctx, nk_max, T_sup = 0;
    size_t blk_ld = 0, lg_cap = 0, fa_lg_cap = 0;
    float *h, *r, *tmp, *xq, *xk, *xv, *q, *kk, *vv, *rr, *gate, *sink, *dyn, *kconv, *vconv, *o, *lg;
    float *qkv;         // fused projection staging (aliases gu32)
    float *blocks;      // [n_blk][blk_ld][C]
    uint16_t *x16, *xk16, *xv16, *xq16_sup = nullptr;
    uint16_t *kv_k16 = nullptr, *kv_v16 = nullptr;
    int kv_tmp_cap = 0;
    int* pos;
    float* rlog;
    int* route_d;       // contiguous [S] top (int) followed by [S] weights (float)
    // the experts
    uint16_t *ex16, *w16, *h16;
    float *gu32, *y32, *sg, *su, *wt;
    int *gidx, *inv;
    const uint8_t** blob;
    int* tok;
    uint8_t *pack_h[kPackRing] = {}, *pack_d[kPackRing] = {};   // ring-buffered token path tables
    uint16_t* tp_h = nullptr;   // IK2_TP: the whole h, [S][F] FP16 (each GPU fills its half, then the other's)
    uint8_t* tp_pk = nullptr;   // (the decode's tables of this layer on the device: canonical blobs at +1536)
    float *y_h[kPackRing] = {};                                 // ring-buffered CPU lane outputs [64][C]
    int pack_slot = 0;
    float *x_h = nullptr;                                       // CPU lane inputs [8][C], pinned
    float *emb_h = nullptr;                                     // pinned host staging
    int *pos_h = nullptr, *route_h = nullptr;
    int *gidx_h[2] = {}, *inv_h[2] = {};
    float *sg_h[2] = {}, *su_h[2] = {}, *wt_h[2] = {};
    int *argmax_d = nullptr, *argmax_h = nullptr;
    std::vector<cudaEvent_t> miss_ev;
    // prefill: the next layer's experts copied in while this one runs (prefetch_layer)
    // the prefetches in flight, a ring by layer: their batches' events, expert -> its batch
    // (-1: not prefetched), the layer each slot is for
    static constexpr int kPfRing = 4;
    std::vector<cudaEvent_t> pf_evs[kPfRing];
    std::vector<int> pf_bs[kPfRing];
    int pf_layers[kPfRing] = {-1, -1, -1, -1};
    std::vector<int> miss_pos;   // expert -> its index among this layer's misses (-1: not one)
    std::vector<uint32_t> use;   // [layer * E + e] how many tokens each expert ran in prefills so far
    std::vector<uint64_t> use_tot;   // [layer] their sum
    float* wtr = nullptr;        // [S] the routing weight of each expert-sorted row
    float* wtr_h[2] = {nullptr, nullptr};
    // prefill attention: the relative bias of up to kRelbRows queries x heads, [rows * H][extent] (IK2_RELB=0: off)
    static constexpr int kRelbRows = 512;
    float* relb = nullptr;
    int relb_ext = 0;
    uint16_t* lg16 = nullptr;   // the prefill attention's probabilities (FP16, lg_cap of them; aliases gu32)
    size_t gu32_bytes = 0;   // (gu32's size: a lent scratch only replaces it when it needs more)
    int T_host = 0;          // tokens the pinned host staging (pos_h, route_h, gidx_h, ..) holds
    std::vector<int> cnt, start, fill, hit_exps, miss_exps;
    std::vector<uint8_t*> slot_ptrs;
    std::vector<uint32_t> seen_stamp, gi_stamp;
    std::vector<char> seen_late;
    std::vector<int> gi_idx;
    uint32_t stamp = 0;
    float* logits;
    // A looped core's passes ([Tm][C] each): the stream the core was first given; the bank of the pass before (the
    // blocks it added after its first, then its final stream); a layer's four messages (q's, k's, v's, the MoE's);
    // its three attention inputs before the messages.
    float *lp_pre = nullptr, *lp_bank = nullptr, *lp_msg = nullptr, *lp_msg3 = nullptr, *lp_in = nullptr;
    float* lp_msg_all = nullptr;   // a token's messages of a pass, every core layer's ([n_core][4][C]): one launch a pass
    float* lp_g = nullptr;   // the message gates' scratch [3][Tm][2 rank + 2]
    int* sync_d = nullptr;       // self-resetting atomic arrival counters for fused decode kernels [1024]
    float *lp_a = nullptr, *lp_f = nullptr;   // ... of a chunk's: [3][Tm][rank] and [2][Tm][C]
    float* logits_h = nullptr;   // the resident token path's logits, pinned [n_vocab]
    int *cand_d = nullptr, *cand_h = nullptr, *cand_part = nullptr;   // ... its candidates (k::cand_topk's out), scratch
    // a short prompt's experts by groups, every expert in VRAM (forward): the tables, pinned and on the device -
    // [rg_groups] pointers | n [rg_groups] | tok, row [rg_groups][kGroupMax] | sg, su, wt, id [rg_slots]
    uint8_t *rg_h = nullptr, *rg_d = nullptr;
    int rg_slots = 0, rg_groups = 0;
    size_t rg_bytes = 0;
};

// --serve: SIGUSR1 asks the request running to stop (its client went away) at its next token or prompt chunk
volatile std::sig_atomic_t g_cancel = 0;
// IK2_STATS=1: per request, how many tokens the prefill's experts each ran ([0] 1, [1] 2, [2] 3-7, [3] 8+)
uint64_t g_cnt_hist[4] = {0, 0, 0, 0};
// IK2_STATS: a request's experts by where they came from: used and already cached / used and prefetched for this
// pass / used and copied after the routing / prefetched and not used
uint64_t g_src_hist[4] = {0, 0, 0, 0};
extern "C" void on_usr1(int) { g_cancel = 1; }

// Speculative decoding: g_taps [8][g_taps_ld][C] gets the drafter's taps of every position a forward call runs (the
// stream at the start of layers 5, 11, .., 41, the final normed hidden); with g_rec each short conv's history and
// inputs are kept, so that a verify window's rejected part can be taken back (rollback()).
float* g_taps = nullptr;
bool g_taps_active = true;          // false during dead prefill chunks overwritten before drafter reads
int g_taps_ld = 0, g_final_tap = 7;   // (the final normed hidden: tap 7, a looped model's 3)
// the drafter's tap a visit's stream (at its start) is, or -1
inline int draft_tap(const Config& c, int l, int vis) {
    if (c.n_pass == 1) return (l % 6 == 5 && l < c.n_layer - 1) ? l / 6 : -1;
    return vis == 5 ? 0 : vis == 23 ? 1 : vis == 41 ? 2 : -1;
}
void conv_rec(Layer& Ly, int which, const float* x, const float* hist, int T, int Cc) {
    if (!g_rec) return;
    CU(cudaMemcpyAsync(Ly.rec_old[which], hist, (size_t) 3 * Cc * 4, cudaMemcpyDeviceToDevice, g_s));
    CU(cudaMemcpyAsync(Ly.rec_x[which], x, (size_t) T * Cc * 4, cudaMemcpyDeviceToDevice, g_s));
}

// The pictures of the request running (GENI): the image encoder's rows (maya-vision's SVE1 records, [n][C] F32), each
// in place of one image token of the prompt - the model reads them as they are, without the embedding's norm.
struct Pictures {
    std::vector<float> rows;
    std::vector<int> row_at;   // a prompt position's row (-1: a token)
    int n = 0;
    void clear() { rows.clear(), row_at.clear(), n = 0; }
    int at(int pos) const { return n && pos < (int) row_at.size() ? row_at[pos] : -1; }
};
Pictures g_img;
// the rows of `path` for the image tokens of ids in order; sig[i]: a hash of position i's row (0: a token), the
// kept state's key beside the ids.  -> an error's text, or empty
std::string load_pictures(const std::string& path, const std::vector<int>& ids, int image_token, int C, Pictures& P,
                          std::vector<uint64_t>& sig) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot read the pictures' file";
    for (;;) {
        int32_t h[5];
        if (std::fread(h, 4, 5, f) != 5) break;
        if (h[0] != 0x31455653 || h[1] <= 0 || h[4] != C) {
            std::fclose(f);
            return "the pictures' file is not the image encoder's for this model";
        }
        const size_t at = P.rows.size(), n = (size_t) h[1] * C;
        P.rows.resize(at + n);
        if (std::fread(P.rows.data() + at, 4, n, f) != n) {
            std::fclose(f);
            return "the pictures' file is cut short";
        }
    }
    std::fclose(f);
    const int n_rows = (int) (P.rows.size() / C);
    P.row_at.assign(ids.size(), -1);
    int k = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != image_token) continue;
        if (k >= n_rows) return "the prompt has more image tokens than its pictures have rows";
        P.row_at[i] = k;
        uint64_t hsh = 1469598103934665603ull;   // FNV-1a over the row's bytes
        const uint8_t* b = (const uint8_t*) (P.rows.data() + (size_t) k * C);
        for (size_t j = 0; j < (size_t) C * 4; ++j) hsh = (hsh ^ b[j]) * 1099511628211ull;
        sig[i] = hsh | 1;
        ++k;
    }
    if (k != n_rows) return "the prompt's image tokens and its pictures' rows do not match";
    P.n = n_rows;
    return "";
}
// the pictures' rows of positions pos0 .. pos0 + T - 1 over their tokens' embeddings in h [T][C]
void place_pictures(float* h, int T, int pos0, int C, cudaStream_t s) {
    if (!g_img.n) return;
    for (int t = 0; t < T;) {
        const int r = g_img.at(pos0 + t);
        if (r < 0) {
            ++t;
            continue;
        }
        int n = 1;
        while (t + n < T && g_img.at(pos0 + t + n) == r + n) ++n;
        CU(cudaMemcpyAsync(h + (size_t) t * C, g_img.rows.data() + (size_t) r * C, (size_t) n * C * 4,
                           cudaMemcpyHostToDevice, s));
        t += n;
    }
}

// a GPU's own: its streams and cuBLAS handle, work buffers and expert cache; use_dev() makes it the current one (the
// globals g_s, g_cs, g_ev, g_blas the kernels and copies go to)
struct DevCtx {
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t ev = nullptr;
    cublasHandle_t blas = nullptr;
    Work W{};
    ExpertCache EC;
};
std::vector<DevCtx> g_dev;
int g_cur = -1;
Work& dev_work(int d) { return g_dev[d].W; }
ExpertCache& dev_cache(int d) { return g_dev[d].EC; }
void use_dev(int d) {
    if (d == g_cur) return;
    if (g_stage) cudaFree(g_stage), g_stage = nullptr, g_stage_bytes = 0;
    for (int i = 0; i < 2; ++i)
        if (g_dense_pin[i]) cudaFreeHost(g_dense_pin[i]), g_dense_pin[i] = nullptr;
    g_dense_pin_bytes = 0;   // (the previous device's)
    CU(cudaSetDevice(d));
    g_cur = d;
    g_s = g_dev[d].s, g_cs = g_dev[d].cs, g_ev = g_dev[d].ev, g_blas = g_dev[d].blas;
}

// (kCand: sampling's candidates - the resident token path finds the largest logits on the device, g_cand; any other
// path gives the logits as kLogits does and leaves g_cand.n at -1)
enum class OutMode { kNone, kArgmax, kLogits, kCand };
constexpr int kCandK = 1000, kCandCap = 4096;   // the largest logits sampling looks at; the candidates a token keeps
struct Cand {
    int n = -1;                    // candidates of the last kCand token (-1: its logits were given instead)
    const int* idx = nullptr;      // [n] token ids, in no order
    const float* val = nullptr;    // [n] their logits
} g_cand;

__global__ void gather_f16_16_kernel(const uint16_t* __restrict__ x16, const int* __restrict__ idx, int n, int C,
                                     uint16_t* __restrict__ y16) {
    const int row = blockIdx.x;
    if (row >= n) return;
    const uint4* src = (const uint4*) (x16 + (size_t) idx[row] * C);
    uint4* dst = (uint4*) (y16 + (size_t) row * C);
    const int n4 = C >> 3;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dst[i] = src[i];
}

// out[idx[row]] += wr[row] * y[row] over rows (one expert's tokens: each token at most once, so no two rows collide)
__global__ void scatter_add_rows_kernel(const float* __restrict__ y, const int* __restrict__ idx,
                                        const float* __restrict__ wr, int C, float* __restrict__ out, int ld) {
    const int row = blockIdx.x;
    const float w = wr[row];
    const float4* src = (const float4*) (y + (size_t) row * C);
    float4* dst = (float4*) (out + (size_t) idx[row] * ld);
    for (int i = threadIdx.x; i < (C >> 2); i += blockDim.x) {
        const float4 a = src[i];
        float4 b = dst[i];
        b.x += w * a.x, b.y += w * a.y, b.z += w * a.z, b.w += w * a.w;
        dst[i] = b;
    }
}

// Y [T] rows (ldy) = rows [r0, r0 + n) of a dense matrix over X: a fused projection's part that takes its own input
Mat mat_rows(const Mat& m, int r0, int n) {   // the rows [r0, r0 + n) of a matrix
    Mat p = m;
    p.N = n;
    if (m.f16) p.f16 = m.f16 + (size_t) r0 * m.K;
    else if (m.q8) p.q8 = m.q8 + (size_t) r0 * m.K, p.q8d = m.q8d + (size_t) r0 * (m.K >> 5);
    else p.raw = m.raw + (size_t) r0 * (m.K / k::block_values(m.type)) * k::block_bytes(m.type);
    return p;
}
void matmul_rows(const Mat& m, int r0, int n, const float* x32, const uint16_t* x16, int T, float* Y, int ldy) {
    matmul(mat_rows(m, r0, n), x32, x16, T, Y, ldy);
}

// A looped layer's message gates over a chunk of tokens.  A gate is two matrix products - g = D [rms(x); rms(m)],
// then F g and G g - and k::loop_gates' kernels take them a token at a time: over a prefill chunk that was a quarter
// of the prefill.  Here the products go through cuBLAS and the kernels are what is left around them.
constexpr int kLoopGemmMin = 32;   // tokens from which the products are cuBLAS's
void loop_gates_chunk(Work& W, const k::LoopGate* gt, int n, int T, int C, int R, float eps) {
    if (T < kLoopGemmMin) {
        k::loop_gates(gt, n, T, C, R, eps, W.lp_g, g_s);
        return;
    }
    const float one = 1.0f, zero = 0.0f;
    float *a1 = W.lp_a, *a2 = a1 + (size_t) T * R, *g = a2 + (size_t) T * R;
    float *f = W.lp_f, *gn = f + (size_t) T * C;
    // When F32 shadows were dropped (IK2_GATE_BF16=1, saving 108 MiB VRAM), expand the exact-BF16 weight tiles
    // (~1.1 MiB each) into dead scratch W.w16 (~10 MiB) on the fly so activations x/m/g stay full FP32 (0.0 KL drift!).
    float* wtmp = (float*) W.w16;
    for (int j = 0; j < n; ++j) {
        const float* Dp = gt[j].D;
        if (!Dp && gt[j].compact[0]) {
            k::bf16_to_f32(gt[j].compact[0], (size_t) R * 2 * C, wtmp, g_s);
            Dp = wtmp;
        }
        // a1 [T][R] = x D_x^T, a2 = m D_m^T (D [R][2 C]: its rows' halves)
        CB(cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, R, T, C, &one, Dp, 2 * C, gt[j].x, C, &zero, a1, R));
        CB(cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, R, T, C, &one, Dp + C, 2 * C, gt[j].m, C, &zero, a2, R));
        k::loop_gate_mix(gt[j].x, gt[j].m, a1, a2, T, C, R, eps, g, g_s);
        const float* Fp = gt[j].F;
        const float* Gp = gt[j].G;
        if (!Fp && gt[j].compact[1]) {
            k::bf16_to_f32(gt[j].compact[1], (size_t) R * C, wtmp, g_s);
            Fp = wtmp;
        }
        if (!Gp && gt[j].compact[2]) {
            k::bf16_to_f32(gt[j].compact[2], (size_t) R * C, wtmp + (size_t) R * C, g_s);
            Gp = wtmp + (size_t) R * C;
        }
        // f [T][C] = g F, gn = g G (F, G [R][C])
        CB(cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, C, T, R, &one, Fp, C, g, R, &zero, f, C));
        CB(cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, C, T, R, &one, Gp, C, g, R, &zero, gn, C));
        k::loop_gate_blend(gt[j].x, gt[j].m, f, gn, (size_t) T * C, gt[j].y, g_s);
    }
}

// One layer's attention + post-attention conv + residual into r_out ([T][C]).
// h_in ([T][C]) is unmodified and acts as the residual input; when l % c.block == 0, it is saved to blk(nb).
// msg: a looped core's later pass - the layer's messages [4][T][C] (q's, k's, v's, the MoE's), which gate its q, k and
// v inputs before their norms (so a sliding layer too projects each from its own input).
void run_layer_attn(const Model& M, Layer& Ly, int l, int T, int pos0, const float* h_in, const int* pos_p, int nb,
                    size_t blk_off, float* r_out, Work& W, const float* msg = nullptr) {
    const Config& c = M.c;
    const int C = c.C;
    const size_t TC = (size_t) T * C;
    auto blk = [&](int i) { return W.blocks + ((size_t) i * W.blk_ld + blk_off) * C; };

    const bool need_x32 = g_dense_q8 && T == 1;
    const uint16_t* xk16 = W.x16;
    const uint16_t* xv16 = W.x16;
    const float *in_q = h_in, *in_k = h_in, *in_v = h_in;
    if (msg) {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = h_in;
        k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, W.lp_in, g_s);
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
        float* y32[3] = {W.xq, W.xk, W.xv};
        k::LoopGate gt[3];
        for (int j = 0; j < 3; ++j)
            gt[j] = {W.lp_in + (size_t) (Ly.n_res_q == 3 ? j : 0) * TC, msg + (size_t) j * TC, Ly.lp_down[j],
                     Ly.lp_forget[j], Ly.lp_gain[j], y32[j], {Ly.lp_bf[j][0], Ly.lp_bf[j][1], Ly.lp_bf[j][2]}};
        loop_gates_chunk(W, gt, 3, T, C, c.rank, 1e-6f);
        for (int j = 0; j < 3; ++j)
            k::rms_f16(y32[j], nw[j], T, C, c.eps, y16[j], need_x32 ? y32[j] : nullptr, g_s);
        in_q = W.xq, in_k = W.xk, in_v = W.xv;
        xk16 = W.xk16, xv16 = W.xv16;
    } else if (l > 0) {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = h_in;
        k::RmsOuts outs{};
        if (Ly.sliding) {
            outs.w[0] = Ly.attn_norm;
            outs.y16[0] = W.x16;
            outs.y32[0] = need_x32 ? W.xq : nullptr;
            k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, c.eps, outs, g_s);
            in_q = in_k = in_v = W.xq;
        } else {
            outs.w[0] = Ly.q_in_norm, outs.w[1] = Ly.k_in_norm, outs.w[2] = Ly.v_in_norm;
            outs.y16[0] = W.x16, outs.y16[1] = W.xk16, outs.y16[2] = W.xv16;
            if (need_x32) outs.y32[0] = W.xq, outs.y32[1] = W.xk, outs.y32[2] = W.xv;
            k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, c.eps, outs, g_s);
            in_q = W.xq, in_k = W.xk, in_v = W.xv;
            xk16 = W.xk16, xv16 = W.xv16;
        }
    } else if (Ly.sliding) {
        k::rms_f16(in_q, Ly.attn_norm, T, C, c.eps, W.x16, need_x32 ? W.xq : nullptr, g_s);
        in_q = in_k = in_v = W.xq;
    } else {
        k::rms_f16(in_q, Ly.q_in_norm, T, C, c.eps, W.x16, need_x32 ? W.xq : nullptr, g_s);
        k::rms_f16(in_k, Ly.k_in_norm, T, C, c.eps, W.xk16, need_x32 ? W.xk : nullptr, g_s);
        k::rms_f16(in_v, Ly.v_in_norm, T, C, c.eps, W.xv16, need_x32 ? W.xv : nullptr, g_s);
        in_q = W.xq, in_k = W.xk, in_v = W.xv;
        xk16 = W.xk16, xv16 = W.xv16;
    }
    g_pf.lap(g_pf.pre);
    const int HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel;
    float *q_p = W.q, *k_p = W.kk, *v_p = W.vv, *r_p = W.rr, *gate_p = W.gate, *sink_p = W.sink;
    float *kd_p = W.dyn, *vd_p = W.dyn;
    // IK2_PROJ_SPLIT=1 (a prompt: T > 1): each part of a fused projection by its own rows of the matrix straight into
    // its buffer (q, k, v, r, gate, sink) - no [T][N] F32 product written and copied apart again
    static const bool proj_split = getenv("IK2_PROJ_SPLIT") && atoi(getenv("IK2_PROJ_SPLIT"));
    const bool split = proj_split && T > 1;
    if (Ly.sliding && Ly.wqkvrg.N > 0 && split) {
        const int N = Ly.wqkvrg.N, rest = N - HD - 2 * KD - HR - HD;   // (rest: the sink's rows, c.H, or none)
        matmul_rows(Ly.wqkvrg, 0, HD, in_q, W.x16, T, W.q, HD);
        matmul_rows(Ly.wqkvrg, HD, KD, in_k, msg ? xk16 : W.x16, T, W.kk, KD);
        matmul_rows(Ly.wqkvrg, HD + KD, KD, in_v, msg ? xv16 : W.x16, T, W.vv, KD);
        matmul_rows(Ly.wqkvrg, HD + 2 * KD, HR, in_q, W.x16, T, W.rr, HR);
        matmul_rows(Ly.wqkvrg, HD + 2 * KD + HR, HD, in_q, W.x16, T, W.gate, HD);
        if (rest == c.H) matmul_rows(Ly.wqkvrg, N - c.H, c.H, in_q, W.x16, T, W.sink, c.H);
        else gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        conv_rec(Ly, 0, k_p, Ly.h_k, T, KD);
        conv_rec(Ly, 1, v_p, Ly.h_v, T, KD);
        k::conv4(k_p, Ly.h_k, Ly.sc_k, nullptr, 0, T, KD, W.kconv, g_s);
        k::conv4(v_p, Ly.h_v, Ly.sc_v, nullptr, 0, T, KD, W.vconv, g_s);
    } else if (Ly.sliding) {
        if (Ly.wqkvrg.N > 0) {
            if (msg) {   // the fused rows by the input they take: q | k | v | r, gate (and the sink)
                const int N = Ly.wqkvrg.N;
                matmul_rows(Ly.wqkvrg, 0, HD, in_q, W.x16, T, W.qkv, N);
                matmul_rows(Ly.wqkvrg, HD, KD, in_k, xk16, T, W.qkv + HD, N);
                matmul_rows(Ly.wqkvrg, HD + KD, KD, in_v, xv16, T, W.qkv + HD + KD, N);
                matmul_rows(Ly.wqkvrg, HD + 2 * KD, N - HD - 2 * KD, in_q, W.x16, T, W.qkv + HD + 2 * KD, N);
            } else {
                matmul(Ly.wqkvrg, in_q, W.x16, T, W.qkv, Ly.wqkvrg.N);
            }
            const bool has_sink = !g_dense_q8;
            if (T == 1) {
                q_p = W.qkv;
                k_p = q_p + HD;
                v_p = k_p + KD;
                r_p = v_p + KD;
                gate_p = r_p + HR;
                if (has_sink) sink_p = gate_p + HD;
            } else {
                if (has_sink)
                    unpack_segments(W.qkv, T,
                                    {{W.q, HD}, {W.kk, KD}, {W.vv, KD}, {W.rr, HR}, {W.gate, HD}, {W.sink, c.H}}, g_s);
                else
                    unpack_segments(W.qkv, T, {{W.q, HD}, {W.kk, KD}, {W.vv, KD}, {W.rr, HR}, {W.gate, HD}}, g_s);
            }
            if (!has_sink) gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        } else {
            matmul(Ly.wq, in_q, W.x16, T, q_p, HD);
            matmul(Ly.wk, in_k, xk16, T, k_p, KD);
            matmul(Ly.wv, in_v, xv16, T, v_p, KD);
            matmul(Ly.wr, in_q, W.x16, T, r_p, HR);
            matmul(Ly.wgate, in_q, W.x16, T, gate_p, HD);
            gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        }
        conv_rec(Ly, 0, k_p, Ly.h_k, T, KD);
        conv_rec(Ly, 1, v_p, Ly.h_v, T, KD);
        k::conv4(k_p, Ly.h_k, Ly.sc_k, nullptr, 0, T, KD, W.kconv, g_s);
        k::conv4(v_p, Ly.h_v, Ly.sc_v, nullptr, 0, T, KD, W.vconv, g_s);
    } else {
        if (Ly.wqrg.N > 0 && split) {
            const int N = Ly.wqrg.N;
            matmul_rows(Ly.wqrg, 0, HD, in_q, W.x16, T, W.q, HD);
            matmul_rows(Ly.wqrg, HD, HR, in_q, W.x16, T, W.rr, HR);
            matmul_rows(Ly.wqrg, HD + HR, HD, in_q, W.x16, T, W.gate, HD);
            if (N - 2 * HD - HR == c.H) matmul_rows(Ly.wqrg, N - c.H, c.H, in_q, W.x16, T, W.sink, c.H);
            else gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        } else if (Ly.wqrg.N > 0) {
            matmul(Ly.wqrg, in_q, W.x16, T, W.qkv, Ly.wqrg.N);
            const bool has_sink = !g_dense_q8;
            if (T == 1) {
                q_p = W.qkv;
                r_p = q_p + HD;
                gate_p = r_p + HR;
                if (has_sink) sink_p = gate_p + HD;
            } else {
                if (has_sink)
                    unpack_segments(W.qkv, T, {{W.q, HD}, {W.rr, HR}, {W.gate, HD}, {W.sink, c.H}}, g_s);
                else
                    unpack_segments(W.qkv, T, {{W.q, HD}, {W.rr, HR}, {W.gate, HD}}, g_s);
            }
            if (!has_sink) gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        } else {
            matmul(Ly.wq, in_q, W.x16, T, q_p, HD);
            matmul(Ly.wr, in_q, W.x16, T, r_p, HR);
            matmul(Ly.wgate, in_q, W.x16, T, gate_p, HD);
            gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        }
        if (!g_dense_q8) {
            const int off_k = T == 1 ? Ly.wqrg.N : 0;
            const int off_v = T == 1 ? Ly.wqrg.N + Ly.wk_dyn.N : 0;
            if (split) {
                matmul_rows(Ly.wk_dyn, 0, KD, in_k, xk16, T, W.kk, KD);
                matmul_rows(Ly.wk_dyn, KD, Ly.wk_dyn.N - KD, in_k, xk16, T, W.dyn, Ly.wk_dyn.N - KD);
            } else
            matmul(Ly.wk_dyn, in_k, xk16, T, W.qkv + off_k, Ly.wk_dyn.N);
            if (T == 1) {
                k_p = W.qkv + off_k;
                kd_p = k_p + KD;
            } else if (!split) {
                unpack_segments(W.qkv + off_k, T, {{W.kk, KD}, {W.dyn, c.KV * 4}}, g_s);
            }
            conv_rec(Ly, 0, k_p, Ly.h_k, T, KD);
            k::conv4(k_p, Ly.h_k, Ly.sc_k, kd_p, c.KV, T, KD, W.kconv, g_s);

            if (split) {
                matmul_rows(Ly.wv_dyn, 0, KD, in_v, xv16, T, W.vv, KD);
                matmul_rows(Ly.wv_dyn, KD, Ly.wv_dyn.N - KD, in_v, xv16, T, W.dyn, Ly.wv_dyn.N - KD);
            } else
            matmul(Ly.wv_dyn, in_v, xv16, T, W.qkv + off_v, Ly.wv_dyn.N);
            if (T == 1) {
                v_p = W.qkv + off_v;
                vd_p = v_p + KD;
            } else if (!split) {
                unpack_segments(W.qkv + off_v, T, {{W.vv, KD}, {W.dyn, c.KV * 4}}, g_s);
            }
            conv_rec(Ly, 1, v_p, Ly.h_v, T, KD);
            k::conv4(v_p, Ly.h_v, Ly.sc_v, vd_p, c.KV, T, KD, W.vconv, g_s);
        } else {
            matmul(Ly.wk, in_k, xk16, T, k_p, KD);
            gemm16(Ly.sc_k_dyn16, c.KV * 4, C, xk16, T, kd_p, c.KV * 4);
            conv_rec(Ly, 0, k_p, Ly.h_k, T, KD);
            k::conv4(k_p, Ly.h_k, Ly.sc_k, kd_p, c.KV, T, KD, W.kconv, g_s);

            matmul(Ly.wv, in_v, xv16, T, v_p, KD);
            gemm16(Ly.sc_v_dyn16, c.KV * 4, C, xv16, T, vd_p, c.KV * 4);
            conv_rec(Ly, 1, v_p, Ly.h_v, T, KD);
            k::conv4(v_p, Ly.h_v, Ly.sc_v, vd_p, c.KV, T, KD, W.vconv, g_s);
        }
    }
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f;
    const float v_scale = 32.0f;
    const float k_inv = 1.0f / k_scale, v_inv = 1.0f / v_scale;
    // Long prefill revisits a whole global K/V span. Migrate it in bulk before
    // the flash kernel so warps never have to fault it in one page at a time.
    if (g_kv_managed && !Ly.sliding && T > 8 && pos0 + T > 196608) {
        const size_t bytes = (size_t)(pos0 + T) * KD * (g_kv_fp8 ? 1 : 2);
        CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)Ly.kc8 : (void*)Ly.kc, bytes, Ly.dev, g_s));
        CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)Ly.vc8 : (void*)Ly.vc, bytes, Ly.dev, g_s));
    }
    g_pf.lap(g_pf.proj);
    if (g_kv_fp8) {
        k::prep_qkv_r_fp8(q_p, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, Ly.r_clip, T, c.H, c.KV, c.D, c.d_rel,
                          c.qk_clip, c.rel_clip, c.eps, Ly.sliding ? nullptr : pos_p, c.alpha, c.n_floor, pos0,
                          Ly.kv_cap, k_scale, v_scale, g_s, Ly.page_table);
        if (Ly.bbox && !Ly.sliding) {
            k::quest_build_pages_fp8(Ly.kc8, Ly.page_table, pos0, T, c.KV, c.D, k_inv, Ly.bbox, g_s);
        }
    } else {
        k::prep_qkv_r_f16(q_p, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, Ly.r_clip, T, c.H, c.KV, c.D, c.d_rel,
                          c.qk_clip, c.rel_clip, c.eps, Ly.sliding ? nullptr : pos_p, c.alpha, c.n_floor, pos0,
                          Ly.kv_cap, g_s, Ly.page_table);
    }

    g_pf.lap(g_pf.prep);
    const int extent = Ly.sliding ? c.extent_swa : c.extent;
    const int window = Ly.sliding ? c.window : (1 << 30);
    const int k0 = Ly.sliding ? std::max(0, pos0 - c.window + 1) : 0;
    const int nk = pos0 + T - k0;
    const float one = 1.0f, zero = 0.0f;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const int attn_kv_cap = Ly.sliding ? Ly.kv_cap : 0;
    if (T == 1) {
        if (g_kv_fp8) {
            k::attn_decode_fp8(q_p, r_p, sink_p, Ly.kc8, Ly.vc8, attn_kv_cap, c.H, c.KV, c.D, k0, nk, pos0,
                               qk_scale * k_inv, v_inv, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s,
                               Ly.page_table);
        } else {
            k::attn_decode_f16(q_p, r_p, sink_p, Ly.kc, Ly.vc, attn_kv_cap, c.H, c.KV, c.D, k0, nk, pos0, qk_scale,
                               Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s, Ly.page_table);
        }
    } else if (T <= 8 && g_group && g_group_attn) {
        if (g_kv_fp8) {
            k::attn_multi_fp8(q_p, r_p, sink_p, Ly.kc8, Ly.vc8, attn_kv_cap, T, c.H, c.KV, k0, nk, pos0,
                              qk_scale * k_inv, v_inv, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s,
                              Ly.page_table);
        } else {
            k::attn_multi_f16(q_p, r_p, sink_p, Ly.kc, Ly.vc, attn_kv_cap, T, c.H, c.KV, k0, nk, pos0, qk_scale,
                              Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s, Ly.page_table);
        }
    } else {
        k::to_f16(q_p, (size_t) T * HD, W.x16, g_s);
        uint16_t* lg16 = W.lg16;
        const int GQA = c.H / c.KV;
        // softmax rows (with the relative bias and the sink) -> lg16: the bias as one small GEMM (K = d_rel) first
        auto attn_probs = [&](int Tq, int nk_s, int ts, int k0_s) {
            if (W.relb && extent <= W.relb_ext) {
                const float one_f = 1.0f, zero_f = 0.0f;
                CB(cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, extent, Tq * c.H, c.d_rel, &one_f, Ly.rel_proj,
                                CUDA_R_32F, c.d_rel, r_p + (size_t) ts * HR, CUDA_R_32F, c.d_rel, &zero_f, W.relb,
                                CUDA_R_32F, extent, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
                k::attn_probs_bias_f16(W.lg, lg16, c.H, Tq, nk_s, pos0 + ts, k0_s, qk_scale, W.relb, extent, window,
                                       sink_p + (size_t) ts * c.H, g_s);
            } else {
                k::attn_probs_f16(W.lg, lg16, c.H, Tq, nk_s, pos0 + ts, k0_s, qk_scale, r_p + (size_t) ts * HR,
                                  c.d_rel, Ly.rel_proj, extent, window, sink_p + (size_t) ts * c.H, g_s);
            }
        };
        // IK2_FA_BIAS=1: the relative bias made inside the flash kernel from r and rel_proj (no [Tq * H][extent]
        // table written and read again a chunk of queries; works even when W.relb is null / IK2_RELB=0)
        static const bool fa_bias = getenv("IK2_FA_BIAS") && atoi(getenv("IK2_FA_BIAS"));
        const bool fused_bias = fa_bias && c.d_rel == 16 && (g_kv_fp8 || !k::fa_wgmma());
        if ((g_flash || Ly.page_table) && c.D == 128 && (fused_bias || (W.relb && extent <= W.relb_ext))) {
            if (!g_n_sm) CU(cudaDeviceGetAttribute(&g_n_sm, cudaDevAttrMultiProcessorCount, Ly.dev));
            for (int ts = 0; ts < T; ts += Work::kRelbRows) {
                const int Tq = std::min(Work::kRelbRows, T - ts);
                const float one_f = 1.0f, zero_f = 0.0f;
                if (!fused_bias)
                    CB(cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, extent, Tq * c.H, c.d_rel, &one_f, Ly.rel_proj,
                                    CUDA_R_32F, c.d_rel, r_p + (size_t) ts * HR, CUDA_R_32F, c.d_rel, &zero_f, W.relb,
                                    CUDA_R_32F, extent, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
                const float* rq = fused_bias ? r_p + (size_t) ts * HR : nullptr;
                const float* relp = fused_bias ? Ly.rel_proj : nullptr;
                const int k_lo = Ly.sliding ? std::max(0, pos0 + ts - c.window + 1) : 0;
                const int ns = k::attn_flash_splits(Tq, c.H, pos0 + ts + Tq - k_lo, g_n_sm);
                const size_t fa_cap = W.fa_lg_cap ? W.fa_lg_cap : W.lg_cap;
                if (g_kv_fp8)
                    k::attn_flash_fp8(W.x16 + (size_t) ts * HD, HD, Ly.kc8, Ly.vc8, attn_kv_cap, c.H, c.KV, c.D, Tq,
                                      pos0 + ts, qk_scale * k_inv, v_inv, W.relb, extent, window,
                                      sink_p + (size_t) ts * c.H, W.o + (size_t) ts * HD, HD, W.lg, fa_cap, ns, g_s,
                                      Ly.page_table, rq, relp);
                else
                    k::attn_flash_f16(W.x16 + (size_t) ts * HD, HD, Ly.kc, Ly.vc, attn_kv_cap, c.H, c.KV, c.D, Tq,
                                      pos0 + ts, qk_scale, W.relb, extent, window, sink_p + (size_t) ts * c.H,
                                      W.o + (size_t) ts * HD, HD, W.lg, fa_cap, ns, g_s, Ly.page_table, rq, relp);
            }
        } else
        for (int ts = 0; ts < T;) {
            const int k0_s = Ly.sliding ? std::max(0, pos0 + ts - c.window + 1) : 0;
            const int nk_ub = pos0 + T - k0_s;
            int Tq = std::max(1, std::min(T - ts, (int) (W.lg_cap / ((size_t) c.H * nk_ub))));
            if (W.relb) Tq = std::min(Tq, Work::kRelbRows);
            const int nk_s = pos0 + ts + Tq - k0_s;
            const long long qn = (long long) Tq * nk_s;
            if (g_kv_fp8) {
                for (int k_off = 0; k_off < nk_s; k_off += W.kv_tmp_cap) {
                    const int nk_c = std::min(W.kv_tmp_cap, nk_s - k_off);
                    k::unpack_kv_fp8_to_f16(Ly.kc8, Ly.vc8, attn_kv_cap, k0_s + k_off, nk_c, KD, k_inv, v_inv, W.kv_k16,
                                            W.kv_v16, g_s, Ly.page_table);
                    for (int g = 0; g < c.KV; ++g) {
                        const uint16_t* Kp = W.kv_k16 + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_T, CUBLAS_OP_N, nk_c, Tq, c.D, &one, Kp, CUDA_R_16F, KD, 0,
                            W.x16 + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_16F, HD, (long long) c.D, &zero,
                            W.lg + (size_t) g * GQA * qn + k_off, CUDA_R_32F, nk_s, qn, GQA, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
                    }
                }
                attn_probs(Tq, nk_s, ts, k0_s);
                for (int k_off = 0; k_off < nk_s; k_off += W.kv_tmp_cap) {
                    const int nk_c = std::min(W.kv_tmp_cap, nk_s - k_off);
                    if (nk_s > W.kv_tmp_cap) {
                        k::unpack_kv_fp8_to_f16(Ly.kc8, Ly.vc8, attn_kv_cap, k0_s + k_off, nk_c, KD, k_inv, v_inv,
                                                W.kv_k16, W.kv_v16, g_s, Ly.page_table);
                    }
                    const float beta = k_off == 0 ? zero : one;
                    for (int g = 0; g < c.KV; ++g) {
                        const uint16_t* Vp = W.kv_v16 + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_N, CUBLAS_OP_N, c.D, Tq, nk_c, &one, Vp, CUDA_R_16F, KD, 0,
                            lg16 + (size_t) g * GQA * qn + k_off, CUDA_R_16F, nk_s, qn, &beta,
                            W.o + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_32F, HD, (long long) c.D, GQA,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    }
                }
            } else {
                const int start = attn_kv_cap > 0 ? (k0_s % attn_kv_cap) : k0_s;
                const int n1 = attn_kv_cap > 0 ? std::min(nk_s, attn_kv_cap - start) : nk_s;
                const int n2 = nk_s - n1;
                for (int g = 0; g < c.KV; ++g) {
                    const uint16_t* Kp1 = Ly.kc + (size_t) start * KD + (size_t) g * c.D;
                    CB(cublasGemmStridedBatchedEx(
                        g_blas, CUBLAS_OP_T, CUBLAS_OP_N, n1, Tq, c.D, &one, Kp1, CUDA_R_16F, KD, 0,
                        W.x16 + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_16F, HD, (long long) c.D, &zero,
                        W.lg + (size_t) g * GQA * qn, CUDA_R_32F, nk_s, qn, GQA, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT));
                    if (n2 > 0) {
                        const uint16_t* Kp2 = Ly.kc + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_T, CUBLAS_OP_N, n2, Tq, c.D, &one, Kp2, CUDA_R_16F, KD, 0,
                            W.x16 + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_16F, HD, (long long) c.D, &zero,
                            W.lg + (size_t) g * GQA * qn + n1, CUDA_R_32F, nk_s, qn, GQA, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
                    }
                }
                attn_probs(Tq, nk_s, ts, k0_s);
                for (int g = 0; g < c.KV; ++g) {
                    const uint16_t* Vp1 = Ly.vc + (size_t) start * KD + (size_t) g * c.D;
                    CB(cublasGemmStridedBatchedEx(
                        g_blas, CUBLAS_OP_N, CUBLAS_OP_N, c.D, Tq, n1, &one, Vp1, CUDA_R_16F, KD, 0,
                        lg16 + (size_t) g * GQA * qn, CUDA_R_16F, nk_s, qn, &zero,
                        W.o + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_32F, HD, (long long) c.D, GQA,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    if (n2 > 0) {
                        const uint16_t* Vp2 = Ly.vc + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_N, CUBLAS_OP_N, c.D, Tq, n2, &one, Vp2, CUDA_R_16F, KD, 0,
                            lg16 + (size_t) g * GQA * qn + n1, CUDA_R_16F, nk_s, qn, &one,
                            W.o + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_32F, HD, (long long) c.D, GQA,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    }
                }
            }
            ts += Tq;
        }
    }
    g_pf.lap(g_pf.core);
    k::gate_mul_f16(W.o, gate_p, (size_t) T * HD, W.x16, g_dense_q8 && T == 1, g_s);
    matmul(Ly.wo, W.o, W.x16, T, W.tmp, C);
    conv_rec(Ly, 2, W.tmp, Ly.h_attn, T, C);
    if (l % c.block == 0) {
        CU(cudaMemcpyAsync(blk(nb), h_in, TC * 4, cudaMemcpyDeviceToDevice, g_s));
        k::conv4(W.tmp, Ly.h_attn, Ly.sc_attn, nullptr, 0, T, C, r_out, g_s);
    } else {
        k::conv4_res(W.tmp, Ly.h_attn, Ly.sc_attn, nullptr, 0, T, C, h_in, r_out, g_s);
    }
    g_pf.lap(g_pf.post);
}

// A layer-major prefill pass of many tokens uses nearly every expert of a layer, so the ones not in VRAM can be
// copied in before the layer's routing is known: while the previous layer's experts and this layer's attention run.
// The copy stream then has no idle gap between layers. Slots are taken at the current tick, which keeps the previous
// layer's slots (still being computed) from being evicted; only done when the pool holds both layers with room.
void prefetch_layer(Model& M, int l, Work& W, ExpertCache& EC, int T, const Work* Wpop = nullptr, int own = -1, int ahead = 1) {
    const int pr = ((l % Work::kPfRing) + Work::kPfRing) % Work::kPfRing;
    W.pf_layers[pr] = -1;
    if (getenv("IK2_PREFETCH") && !std::atoi(getenv("IK2_PREFETCH"))) return;
    if (!g_overlap || g_prof || l >= M.c.n_layer || (!dual() && M.L[l].dev != g_cur)) return;
    const Work& U = Wpop ? *Wpop : W;   // (whose picks so far: under EP, GPU 0's)
    const int E = M.c.E, pi = EC.layer_pool[l];
    if (pi < 0 || EC.pools[pi].n_active < (ahead + 1) * E + 64) return;
    Layer& Ly = M.L[l];
    const uint64_t t = EC.tick + (uint64_t) ahead;   // (the tick its layer will run in: kept till then)
    W.pf_bs[pr].assign(E, -1);
    // Only the experts this pass will likely use: P(used) = 1 - (1 - p_e)^(T K) from the prefills so far (p_e the
    // expert's share of the layer's tokens); with little history yet, all of them (IK2_PF_P: the threshold)
    const bool known = !U.use_tot.empty() && U.use_tot[l] >= (uint64_t) 16 * E;
    // (0.999, not 0.5: a request's tokens are alike, so the independent-picks estimate is far too high - at 0.5 a
    // fifth of the prefetched experts went unused; 500 / 800 new tokens 4.2 / 4.3 -> 3.5 / 3.6 s, 21.8k unchanged)
    const double thr = getenv("IK2_PF_P") ? std::atof(getenv("IK2_PF_P")) : 0.999;
    const double picks = (double) T * M.c.K;
    int n = 0;
    for (int e = 0; e < E; ++e) {
        if (EC.has(l, e) || (own >= 0 && ep_owner(l, e) != own)) continue;
        if (known) {
            const double pe = (U.use[(size_t) l * E + e] + 0.5) / (U.use_tot[l] + 0.5 * E);
            if (1.0 - std::pow(1.0 - pe, picks) < thr) continue;
        }
        uint8_t* dst = EC.get(Ly, l, e, t, g_cs, nullptr, false, true);
        EC.copy_in(Ly, e, dst, g_cs);
        W.pf_bs[pr][e] = n / Work::kMissBatch;
        if (++n % Work::kMissBatch == 0) CU(cudaEventRecord(W.pf_evs[pr][n / Work::kMissBatch - 1], g_cs));
    }
    if (n % Work::kMissBatch) CU(cudaEventRecord(W.pf_evs[pr][n / Work::kMissBatch], g_cs));
    W.pf_layers[pr] = l;
}

// Each token sums its experts in ascending expert order, exactly as the scalar scatter loop.
__global__ void combine_prefill_groups(const float* y, const int* rows, const float* weights, int C, int K,
                                       float* out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < C / 4; j += blockDim.x) {
        float4 sum = make_float4(0, 0, 0, 0);
        for (int k = 0; k < K; ++k) {
            const int row = rows[t * K + k];
            const float w = weights[row];
            const float4 v = ((const float4*)(y + (size_t)row * C))[j];
            sum.x += w * v.x;
            sum.y += w * v.y;
            sum.z += w * v.z;
            sum.w += w * v.w;
        }
        ((float4*)(out + (size_t)t * C))[j] = sum;
    }
}

void run_prefill_moe(const Model& M, Layer& Ly, int l, int T, const uint16_t* xq16, const int* top, const float* w,
                     const float* r_in, float* h_out, Work& W, ExpertCache& EC, double& t_exp) {
    const Config& c = M.c;
    const int C = c.C, F = c.F, S = T * c.K;
    const double te0 = now();
    if (g_seq_done + 1 < g_seq_next) {
        CU(cudaStreamSynchronize(g_cs));
        if (g_ls) CU(cudaStreamSynchronize(g_ls));
        g_seq_done = g_seq_next - 1;
    }
    std::fill(W.cnt.begin(), W.cnt.end(), 0);
    for (int i = 0; i < S; ++i) ++W.cnt[top[i]];
    if (W.use.empty()) W.use.assign((size_t) c.n_layer * c.E, 0), W.use_tot.assign(c.n_layer, 0);
    const int prl = l % Work::kPfRing;
    const bool pf_here = W.pf_layers[prl] == l && (int) W.pf_bs[prl].size() == c.E;
    for (int e = 0; e < c.E; ++e) {
        W.use[(size_t) l * c.E + e] += W.cnt[e];
        const int k = W.cnt[e];
        if (k) ++g_cnt_hist[k == 1 ? 0 : k == 2 ? 1 : k < 8 ? 2 : 3];
        const bool pfd = pf_here && W.pf_bs[prl][e] >= 0;
        if (k) ++g_src_hist[pfd ? 1 : EC.has(l, e) ? 0 : 2];
        else if (pfd) ++g_src_hist[3];
    }
    W.use_tot[l] += S;
    W.start[0] = 0;
    for (int e = 0; e < c.E; ++e) W.start[e + 1] = W.start[e] + W.cnt[e];
    for (int e = 0; e < c.E; ++e) W.fill[e] = W.start[e];

    const int ps = l & 1;
    int* gidx = W.gidx_h[ps];
    int* inv = W.inv_h[ps];
    float* sg = W.sg_h[ps];
    float* su = W.su_h[ps];
    float* wt = W.wt_h[ps];
    float* wtr = W.wtr_h[ps];
    for (int i = 0; i < S; ++i) {
        const int e = top[i], row = W.fill[e]++;
        gidx[row] = i / c.K;
        inv[i] = row;
        sg[row] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
        su[row] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
        wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][e]);
        wtr[row] = wt[i];
    }

    // the experts on a GPU: d -1 all of them (one GPU), else the ones it owns (IK2_EP), into X.tmp
    auto exec = [&](int d, Work& X, ExpertCache& XC, const uint16_t* xin) {
        const uint64_t tick = ++XC.tick;
        const cudaStream_t cst = g_overlap && !g_prof ? g_cs : g_s;
        X.hit_exps.clear();
        X.miss_exps.clear();
        const double tu = now();
        for (int e = 0; e < c.E; ++e) {
            if (!W.cnt[e] || (d >= 0 && ep_owner(l, e) != d)) {
                X.slot_ptrs[e] = nullptr;
                continue;
            }
            if (XC.has(l, e)) {
                X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);
                X.hit_exps.push_back(e);
            } else {
                X.slot_ptrs[e] = nullptr;
                X.miss_exps.push_back(e);
            }
        }
        for (int e : X.miss_exps) X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);

        const int n_miss = (int) X.miss_exps.size();
        const int n_batches = (n_miss + Work::kMissBatch - 1) / Work::kMissBatch;
        for (int b = 0; b < n_batches; ++b) {
            const int b0 = b * Work::kMissBatch, b1 = std::min(n_miss, b0 + Work::kMissBatch);
            for (int m = b0; m < b1; ++m) {
                const int e = X.miss_exps[m];
                XC.copy_in(Ly, e, X.slot_ptrs[e], cst);
            }
            if (cst != g_s) CU(cudaEventRecord(X.miss_ev[b], cst));
        }
        XC.t_up += now() - tu;
        g_pf.lap(g_pf.upload);

        static const bool batch_prefill = getenv("IK2_BATCH_PREFILL") && atoi(getenv("IK2_BATCH_PREFILL"));
        // sorted_input [S][max(C,F)] FP16 lives in X.lg; sorted_out [S][C] F32 aliases X.gu32 (dead right after
        // swiglu_cap_f32), cutting X.lg requirement 3x (432 -> 144 MiB) so --chunk 4096 takes the single-launch path!
        const bool batch = batch_prefill && d == -1 && !Ly.tab_h.empty() && n_miss == 0 && T >= 32 && C % 8 == 0 &&
                           (size_t)S * 2 * std::max(C, F) <= X.lg_cap * 4 &&
                           (size_t)S * std::max((size_t)2 * F, (size_t)C) * sizeof(float) <= X.gu32_bytes;
        if (batch) {
            for (int t = 0; t < T; ++t)
                std::sort(inv + t * c.K, inv + (t + 1) * c.K);
        }
        CU(cudaMemcpyAsync(X.gidx, gidx, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.inv, inv, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.sg, sg, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.su, su, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.wtr, wtr, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        auto gate_up_product = [&](int e, const uint16_t* input, float* output) {
            const uint8_t* blob = X.slot_ptrs[e];
            if (Ly.ty[0] == Ly.ty[1]) {
                k::decode_f16(Ly.ty[0], blob, (size_t)2 * F * C, X.w16, g_s);
            } else {
                k::decode_f16(Ly.ty[0], blob, (size_t)F * C, X.w16, g_s);
                k::decode_f16(Ly.ty[1], blob + Ly.eb[0], (size_t)F * C, X.w16 + (size_t)F * C, g_s);
            }
            gemm16(X.w16, 2 * F, C, input, W.cnt[e], output, 2 * F);
        };
        auto down_product = [&](int e, const uint16_t* hidden, float* output) {
            const uint8_t* down = X.slot_ptrs[e] + Ly.eb[0] + Ly.eb[1];
            k::decode_f16(Ly.ty[2], down, (size_t)C * F, X.w16, g_s);
            gemm16(X.w16, C, F, hidden, W.cnt[e], output, C);
        };
        // IK2_PF_NVFP4=1: an NVFP4 layer's experts as one grouped GEMM each way (k::experts_pf_nvfp4: the weights
        // decoded in shared memory), instead of each expert decoded to FP16 in VRAM and a cuBLAS GEMM
        static const bool pf_nvfp4 = getenv("IK2_PF_NVFP4") && atoi(getenv("IK2_PF_NVFP4"));
        const bool grouped = pf_nvfp4 && Ly.ty[0] == k::kNVFP4 && Ly.ty[1] == k::kNVFP4 &&
                             Ly.ty[2] == k::kNVFP4 && Ly.eb[0] == (size_t) F * C / 64 * 36 &&
                             k::experts_pf_nvfp4_fits(C, 2 * F) && k::experts_pf_nvfp4_fits(F, C);
        // the tiles of experts [e0, e1) - at most pf_bm rows each, their rows counted from row r0 - written to the host
        // array at off (pf_add: how many), then the array's first n sent to the device in one copy (pf_send).  The host
        // array is a ring of two by the layer's parity: a layer's copy is done before the layer after next writes it
        static k::PfTile* tiles_h[2] = {nullptr, nullptr};
        static k::PfTile* tiles_d[2] = {nullptr, nullptr};
        static int tiles_cap = 0;
        const int pf_bm = grouped ? k::experts_pf_nvfp4_bm() : 0;
        if (grouped && c.E + S / 64 + 1 > tiles_cap) {
            const int need = c.E + S / 64 + 1;
            CU(cudaDeviceSynchronize());
            for (int b = 0; b < 2; ++b) {
                if (tiles_h[b]) {
                    CU(cudaFreeHost(tiles_h[b]));
                    CU(cudaFree(tiles_d[b]));
                }
                CU(cudaHostAlloc(&tiles_h[b], (size_t) need * sizeof(k::PfTile), cudaHostAllocPortable));
                CU(cudaMalloc(&tiles_d[b], (size_t) need * sizeof(k::PfTile)));
            }
            tiles_cap = need;
        }
        auto pf_add = [&](int e0, int e1, int r0, int off) -> int {
            k::PfTile* th = tiles_h[ps] + off;
            int n = 0;
            for (int e = e0; e < e1; ++e)
                for (int m = 0; m < W.cnt[e]; m += pf_bm)
                    th[n++] = {{X.slot_ptrs[e], X.slot_ptrs[e] + Ly.eb[0] + Ly.eb[1]}, W.start[e] + m - r0,
                               std::min(pf_bm, W.cnt[e] - m)};
            return n;
        };
        auto pf_send = [&](int n) -> const k::PfTile* {
            CU(cudaMemcpyAsync(tiles_d[ps], tiles_h[ps], (size_t) n * sizeof(k::PfTile), cudaMemcpyHostToDevice, g_s));
            return tiles_d[ps];
        };
        if (batch) {
            // Attention has finished; sorted_input sits in X.lg, and sorted_out aliases X.gu32 (dead after swiglu).
            uint16_t* sorted_input = (uint16_t*)X.lg;
            float* sorted_out = X.gu32;
            gather_f16_16_kernel<<<S, 256, 0, g_s>>>(xin, X.gidx, S, C, sorted_input);
            if (grouped) {
                const int nt = pf_add(0, c.E, 0, 0);
                const k::PfTile* td = pf_send(nt);
                k::experts_pf_nvfp4(td, nt, pf_bm, 0, sorted_input, C, 2 * F, X.gu32, g_s);
                k::swiglu_cap_f32(X.gu32, S, F, X.sg, X.su, c.gate_cap, c.up_cap, sorted_input, g_s);
                k::experts_pf_nvfp4(td, nt, pf_bm, 1, sorted_input, F, C, sorted_out, g_s);
            } else {
                for (int e : X.hit_exps) {
                    const size_t offset = W.start[e];
                    gate_up_product(e, sorted_input + offset * C, X.gu32 + offset * 2 * F);
                }
                k::swiglu_cap_f32(X.gu32, S, F, X.sg, X.su, c.gate_cap, c.up_cap, sorted_input, g_s);
                for (int e : X.hit_exps) {
                    const size_t offset = W.start[e];
                    down_product(e, sorted_input + offset * F, sorted_out + offset * C);
                }
            }
            combine_prefill_groups<<<T, 256, 0, g_s>>>(sorted_out, X.inv, X.wtr, C, c.K, X.tmp);
            X.pf_layers[l % Work::kPfRing] = -1;
            return;
        }
        CU(cudaMemsetAsync(X.tmp, 0, (size_t) T * C * 4, g_s));
        if (grouped && n_miss == 0 && d == -1 && X.pf_layers[l % Work::kPfRing] != l) {
            // the grouped GEMMs where the whole visit's rows do not fit the batch path's scratch (--chunk 4096): runs of
            // experts of at most T rows - the per-expert buffers' size - each gathered, both products, then added into
            // tmp an expert at a time in index order, as run_exp does
            struct Run {
                int e0, e1, r0, rows, t0, nt;
            };
            std::vector<Run> runs;
            int nt_all = 0;
            for (int e0 = 0; e0 < c.E;) {
                int e1 = e0, rows = 0;
                while (e1 < c.E && rows + W.cnt[e1] <= T) rows += W.cnt[e1++];
                if (e1 == e0) ++e1;   // (cannot happen: an expert has at most T rows)
                if (rows) {
                    const int n = pf_add(e0, e1, W.start[e0], nt_all);
                    runs.push_back({e0, e1, W.start[e0], rows, nt_all, n});
                    nt_all += n;
                }
                e0 = e1;
            }
            const k::PfTile* td = pf_send(nt_all);
            for (const Run& r : runs) {
                gather_f16_16_kernel<<<r.rows, 256, 0, g_s>>>(xin, X.gidx + r.r0, r.rows, C, X.ex16);
                k::experts_pf_nvfp4(td + r.t0, r.nt, pf_bm, 0, X.ex16, C, 2 * F, X.gu32, g_s);
                k::swiglu_cap_f32(X.gu32, r.rows, F, X.sg + r.r0, X.su + r.r0, c.gate_cap, c.up_cap, X.h16, g_s);
                k::experts_pf_nvfp4(td + r.t0, r.nt, pf_bm, 1, X.h16, F, C, X.y32, g_s);
                for (int e = r.e0; e < r.e1; ++e)
                    if (W.cnt[e])
                        scatter_add_rows_kernel<<<W.cnt[e], 256, 0, g_s>>>(X.y32 + (size_t) (W.start[e] - r.r0) * C,
                                                                           X.gidx + W.start[e], X.wtr + W.start[e],
                                                                           C, X.tmp, C);
            }
            X.pf_layers[l % Work::kPfRing] = -1;
            return;
        }

        // Each expert: its tokens gathered, gate/up, SwiGLU, down, then added into tmp with their weights. The experts run
        // in index order whatever is cached (each waiting for its copies), so the sums' order and the result do not
        // depend on the cache. Only [T][C] of scratch: no [T * K][C] copies of the inputs or the outputs.
        auto run_exp = [&](int e) {
            const int cnt_e = W.cnt[e], st_e = W.start[e];
            gather_f16_16_kernel<<<cnt_e, 256, 0, g_s>>>(xin, X.gidx + st_e, cnt_e, C, X.ex16);
            gate_up_product(e, X.ex16, X.gu32);
            k::swiglu_cap_f32(X.gu32, cnt_e, F, X.sg + st_e, X.su + st_e, c.gate_cap, c.up_cap, X.h16, g_s);
            down_product(e, X.h16, X.y32);
            scatter_add_rows_kernel<<<cnt_e, 256, 0, g_s>>>(X.y32, X.gidx + st_e, X.wtr + st_e, C, X.tmp, C);
        };
        const bool pf = X.pf_layers[l % Work::kPfRing] == l;
        X.miss_pos.assign(c.E, -1);
        for (int m = 0; m < n_miss; ++m) X.miss_pos[X.miss_exps[m]] = m;
        int pf_waited = -1, miss_waited = -1;
        for (int e = 0; e < c.E; ++e) {
            if (!W.cnt[e] || (d >= 0 && ep_owner(l, e) != d)) continue;
            if (pf && X.pf_bs[l % Work::kPfRing][e] >= 0 && X.pf_bs[l % Work::kPfRing][e] > pf_waited)
                CU(cudaStreamWaitEvent(g_s, X.pf_evs[l % Work::kPfRing][pf_waited = X.pf_bs[l % Work::kPfRing][e]], 0));
            if (X.miss_pos[e] >= 0 && cst != g_s && X.miss_pos[e] / Work::kMissBatch > miss_waited)
                CU(cudaStreamWaitEvent(g_s, X.miss_ev[miss_waited = X.miss_pos[e] / Work::kMissBatch], 0));
            run_exp(e);
        }
        X.pf_layers[l % Work::kPfRing] = -1;
    };
    if (g_ep) {   // GPU 1's experts on GPU 1 (the input over, its sums back), GPU 0's meanwhile
        CU(cudaEventRecord(g_ep_x, g_s));
        use_dev(1);
        Work& X1 = dev_work(1);
        CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
        CU(cudaMemcpyPeerAsync(X1.xq16_sup, 1, xq16, 0, (size_t) T * C * 2, g_s));
        exec(1, X1, dev_cache(1), X1.xq16_sup);
        CU(cudaEventRecord(g_ep_done, g_s));
        use_dev(0);
        exec(0, W, EC, xq16);
        CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
        CU(cudaMemcpyPeerAsync(W.y32, 0, X1.tmp, 1, (size_t) T * C * 4, g_s));
        k::add(W.tmp, W.y32, (size_t) T * C, W.tmp, g_s);
    } else if (g_tp) {
        // tensor-parallel experts: (1) each GPU its half of every expert's h into tp_h (GPU 1 with the input copied
        // over), (2) the halves swapped, (3) each GPU its half of the output rows, GPU 1's columns copied to GPU 0
        const int Fd = F / 2, Cd = C / 2;
        auto tp_gu = [&](int d, Work& X, ExpertCache& XC, const uint16_t* xin) {
            const uint64_t tick = ++XC.tick;
            const cudaStream_t cst = g_overlap && !g_prof ? g_cs : g_s;
            X.hit_exps.clear();
            X.miss_exps.clear();
            for (int e = 0; e < c.E; ++e) {
                if (!W.cnt[e]) {
                    X.slot_ptrs[e] = nullptr;
                    continue;
                }
                if (XC.has(l, e)) {
                    X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);
                    X.hit_exps.push_back(e);
                } else {
                    X.slot_ptrs[e] = nullptr;
                    X.miss_exps.push_back(e);
                }
            }
            for (int e : X.miss_exps) X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);
            const int n_miss = (int) X.miss_exps.size();
            const int n_batches = (n_miss + Work::kMissBatch - 1) / Work::kMissBatch;
            for (int b = 0; b < n_batches; ++b) {
                const int b0 = b * Work::kMissBatch, b1 = std::min(n_miss, b0 + Work::kMissBatch);
                for (int m = b0; m < b1; ++m) XC.copy_in(Ly, X.miss_exps[m], X.slot_ptrs[X.miss_exps[m]], cst);
                if (cst != g_s) CU(cudaEventRecord(X.miss_ev[b], cst));
            }
            CU(cudaMemcpyAsync(X.gidx, gidx, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            CU(cudaMemcpyAsync(X.sg, sg, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            CU(cudaMemcpyAsync(X.su, su, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            CU(cudaMemcpyAsync(X.wtr, wtr, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            size_t o0, b0g, o1, b1u;
            tp_part(Ly, d, 0, o0, b0g);
            tp_part(Ly, d, 1, o1, b1u);
            const bool pf = X.pf_layers[l % Work::kPfRing] == l;
            X.miss_pos.assign(c.E, -1);
            for (int m = 0; m < n_miss; ++m) X.miss_pos[X.miss_exps[m]] = m;
            int pf_waited = -1, miss_waited = -1;
            for (int e = 0; e < c.E; ++e) {
                if (!W.cnt[e]) continue;
                if (pf && X.pf_bs[l % Work::kPfRing][e] >= 0 && X.pf_bs[l % Work::kPfRing][e] > pf_waited)
                    CU(cudaStreamWaitEvent(g_s, X.pf_evs[l % Work::kPfRing][pf_waited = X.pf_bs[l % Work::kPfRing][e]], 0));
                if (X.miss_pos[e] >= 0 && cst != g_s && X.miss_pos[e] / Work::kMissBatch > miss_waited)
                    CU(cudaStreamWaitEvent(g_s, X.miss_ev[miss_waited = X.miss_pos[e] / Work::kMissBatch], 0));
                const int cnt_e = W.cnt[e], st_e = W.start[e];
                const uint8_t* sl = X.slot_ptrs[e];
                gather_f16_16_kernel<<<cnt_e, 256, 0, g_s>>>(xin, X.gidx + st_e, cnt_e, C, X.ex16);
                if (Ly.ty[0] == Ly.ty[1]) {
                    k::decode_f16(Ly.ty[0], sl, (size_t) 2 * Fd * C, X.w16, g_s);
                } else {
                    k::decode_f16(Ly.ty[0], sl, (size_t) Fd * C, X.w16, g_s);
                    k::decode_f16(Ly.ty[1], sl + b0g, (size_t) Fd * C, X.w16 + (size_t) Fd * C, g_s);
                }
                gemm16(X.w16, 2 * Fd, C, X.ex16, cnt_e, X.gu32, 2 * Fd);
                k::swiglu_cap_f32(X.gu32, cnt_e, Fd, X.sg + st_e, X.su + st_e, c.gate_cap, c.up_cap, X.h16, g_s);
                CU(cudaMemcpy2DAsync(X.tp_h + (size_t) st_e * F + (size_t) d * Fd, (size_t) F * 2, X.h16, (size_t) Fd * 2,
                                     (size_t) Fd * 2, cnt_e, cudaMemcpyDeviceToDevice, g_s));
            }
            X.pf_layers[l % Work::kPfRing] = -1;
            CU(cudaEventRecord(g_tp_h[d], g_s));
        };
        auto tp_dn = [&](int d, Work& X, const Work& O) {
            // the other GPU's half of h in, then this GPU's rows of down for every expert
            CU(cudaStreamWaitEvent(g_s, g_tp_h[1 - d], 0));
            CU(cudaMemcpy2DAsync(X.tp_h + (size_t) (1 - d) * Fd, (size_t) F * 2, O.tp_h + (size_t) (1 - d) * Fd,
                                 (size_t) F * 2, (size_t) Fd * 2, S, cudaMemcpyDefault, g_s));
            CU(cudaMemsetAsync(X.tmp, 0, (size_t) T * C * 4, g_s));
            size_t o, b0g, b1u;
            tp_part(Ly, d, 0, o, b0g);
            tp_part(Ly, d, 1, o, b1u);
            for (int e = 0; e < c.E; ++e) {
                if (!W.cnt[e]) continue;
                const int cnt_e = W.cnt[e], st_e = W.start[e];
                k::decode_f16(Ly.ty[2], X.slot_ptrs[e] + b0g + b1u, (size_t) Cd * F, X.w16, g_s);
                gemm16(X.w16, Cd, F, X.tp_h + (size_t) st_e * F, cnt_e, X.y32, Cd);
                scatter_add_rows_kernel<<<cnt_e, 256, 0, g_s>>>(X.y32, X.gidx + st_e, X.wtr + st_e, Cd,
                                                               X.tmp + (size_t) d * Cd, C);
            }
        };
        Work& X1 = dev_work(1);
        CU(cudaEventRecord(g_ep_x, g_s));
        use_dev(1);
        CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
        CU(cudaMemcpyPeerAsync(X1.xq16_sup, 1, xq16, 0, (size_t) T * C * 2, g_s));
        tp_gu(1, X1, dev_cache(1), X1.xq16_sup);
        use_dev(0);
        tp_gu(0, W, EC, xq16);
        use_dev(1);
        tp_dn(1, X1, W);
        CU(cudaEventRecord(g_ep_done, g_s));
        use_dev(0);
        tp_dn(0, W, X1);
        CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
        CU(cudaMemcpy2DAsync(W.tmp + Cd, (size_t) C * 4, X1.tmp + Cd, (size_t) C * 4, (size_t) Cd * 4, T,
                             cudaMemcpyDefault, g_s));
    } else {
        exec(-1, W, EC, xq16);
    }
    g_pf.lap(g_pf.experts);
    t_exp += now() - te0;
    conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
    k::conv4_res(W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, r_in, h_out, g_s);
}

void run_head(const Model& M, int T, bool all_logits, OutMode out_mode, int nb, const float* h_in, Work& W,
              std::vector<float>& logits_out, std::vector<int>* argmax_out) {
    const Config& c = M.c;
    const int C = c.C;
    const size_t TC = (size_t) T * C;
    g_pf.start();
    const bool need_taps = g_taps && g_taps_active;
    if (out_mode != OutMode::kNone || need_taps) {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = W.blocks + (size_t) i * W.blk_ld * C;
        st.st[nb] = h_in;
        if (out_mode != OutMode::kNone && (all_logits || T == 1)) {
            k::RmsOuts outs{};
            outs.w[0] = M.out_norm;
            outs.y16[0] = W.x16;
            outs.y32[0] = (need_taps || g_dense_q8) ? W.xq : nullptr;
            k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
            if (need_taps)
                CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, TC * 4, cudaMemcpyDeviceToDevice, g_s));
        } else {
            k::attn_res(st, nb + 1, M.out_res_score, 1, T, C, 1e-6f, W.tmp, g_s);
            k::rms(W.tmp, M.out_norm, T, C, c.eps, W.xq, g_s);
            if (need_taps)
                CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, TC * 4, cudaMemcpyDeviceToDevice, g_s));
            if (out_mode != OutMode::kNone) k::to_f16(W.xq + (size_t) (T - 1) * C, (size_t) C, W.x16, g_s);
        }
        if (out_mode != OutMode::kNone) {
            const int t0 = all_logits ? 0 : T - 1, nt = T - t0;
            if (out_mode == OutMode::kArgmax) {
                argmax_out->resize(nt);
                for (int i = 0; i < nt; i += 16) {
                    const int n = std::min(16, nt - i);
                    matmul(M.out_w, W.xq + (size_t) (t0 + i) * C, W.x16 + (size_t) i * C, n, W.logits, c.n_rows);
                    if (n == 1) k::argmax_sum(W.logits, nullptr, nullptr, c.n_vocab, W.argmax_d + i, g_s);
                    else k::argmax_rows(W.logits, c.n_rows, n, c.n_vocab, W.argmax_d + i, g_s);
                }
                CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) nt * 4, cudaMemcpyDeviceToHost, g_s));
                CU(cudaStreamSynchronize(g_s));
                for (int i = 0; i < nt; ++i) (*argmax_out)[i] = W.argmax_h[i];
            } else {
                for (int i = 0; i < nt; i += 16) {   // (W.logits holds 16 rows)
                    const int n = std::min(16, nt - i);
                    matmul(M.out_w, W.xq + (size_t) (t0 + i) * C, W.x16 + (size_t) i * C, n, W.logits, c.n_rows);
                    k::softcap(W.logits, (size_t) n * c.n_rows, c.logit_cap, g_s);
                    const size_t at = logits_out.size();
                    logits_out.resize(at + (size_t) n * c.n_vocab);
                    CU(cudaMemcpy2DAsync(logits_out.data() + at, (size_t) c.n_vocab * 4, W.logits,
                                         (size_t) c.n_rows * 4, (size_t) c.n_vocab * 4, n, cudaMemcpyDeviceToHost,
                                         g_s));
                }
                CU(cudaStreamSynchronize(g_s));
            }
        }
    }
    g_pf.lap(g_pf.rest);
}

// ---- the resident token path
// When the cache holds every expert of the model (Inkling-2-Mini on a 24 GB card) none is ever missing or evicted, so
// an expert's blocks are found on the device (Layer::tab_blob) and a token needs nothing from the host between its
// embedding and its logits: no routing round trip a layer, no table upload.  The position is read on the device too
// (W.pos), so a token's launches do not change from one token to the next and are replayed as one CUDA graph.  The
// dense weights are the GGUF's blocks (IK2_DENSE=q8, the default when the experts fit), one product a launch.
bool g_fast = false;        // set at load: every expert resident, one GPU, the dense weights as blocks (IK2_FAST=0: no)
bool g_fast_want = false;
bool g_graph = true;        // IK2_GRAPH=0: the resident path's launches one by one
bool g_block = true;        // IK2_BLOCK=0: a verify window through forward() instead of the block path
int g_attn_mma = 1;         // a token's attention on the tensor cores (IK2_ATTN_MMA=0: the scalar kernels; 2: the
                            // layers without a window only)
int g_mma_split = 1;        // its blocks a K / V head (k::attn_decode_mma_blocks: the device filled once)
struct FastGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};
bool tier_active = false;
bool stage_cold = false;
FastGraph g_fgraph[2][4]; // by tier, OutMode (single active slot, evicted on slot switch)
int g_fgraph_slot = -1;

struct HostExpertPlan {
    ik2::cpu::TransferBuffers buffers;
    std::vector<std::shared_ptr<ik2::cpu::PackedLayer>> packed;
    std::vector<uint8_t> active;
    bool forced = false;
};
HostExpertPlan host_plan;

void prepare_host_experts(Model& model, size_t bytes_needed, int depth) {
#if defined(IK2_HOST_AVX2) && !defined(_MSC_VER)
    static int threads = getenv("IK2_DEEP_CPU_THREADS") ? std::max(0, atoi(getenv("IK2_DEEP_CPU_THREADS"))) : 0;
    if (!threads || !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c"))
        return;
    if (model.c.C % 64 || model.c.F % 64) return;
    const int limit = getenv("IK2_DEEP_CPU_MIN") ? std::max(0, atoi(getenv("IK2_DEEP_CPU_MIN"))) : 524288;
    host_plan.forced = getenv("IK2_DEEP_CPU_TEST") && atoi(getenv("IK2_DEEP_CPU_TEST"));
    const auto& c = model.c;
    if ((!host_plan.forced && (depth < limit || !bytes_needed))) {
        if (host_plan.active.empty()) return;
        bytes_needed = 0;
    }
    struct Choice {
        int layer;
        double visits_per_byte;
        size_t bytes;
        bool q8;
    };
    std::vector<Choice> choices;
    for (int l = 0; l < c.n_layer; ++l) {
        const auto& layer = model.L[l];
        const bool q8 = layer.ty[0] == k::kQ8_0;
        if (layer.ty[1] != layer.ty[0] || layer.ty[2] != layer.ty[0] || (!q8 && layer.ty[0] != k::kNVFP4)) continue;
        const size_t bytes = (size_t)c.E * (layer.eb[0] + layer.eb[1] + layer.eb[2]);
        const int visits = (l >= c.core0 && l < c.core1) ? c.n_pass : 1;
        choices.push_back({l, (double)visits / bytes, bytes, q8});
    }
    std::stable_sort(choices.begin(), choices.end(),
                     [](const Choice& a, const Choice& b) { return a.visits_per_byte < b.visits_per_byte; });
    std::vector<uint8_t> active(c.n_layer);
    size_t placed = 0;
    for (const auto& choice : choices) {
        if (!host_plan.forced && placed >= bytes_needed) break;
        active[choice.layer] = 1;
        placed += choice.bytes;
    }
    if (active == host_plan.active) return;
    auto& buffers = host_plan.buffers;
    if (placed && !buffers.picks) {
        CU(cudaHostAlloc(&buffers.picks, c.K * sizeof(int), cudaHostAllocPortable));
        CU(cudaHostAlloc(&buffers.input, c.C * sizeof(float), cudaHostAllocPortable));
        CU(cudaHostAlloc(&buffers.gate_up, c.K * 2 * c.F * sizeof(float), cudaHostAllocPortable));
        CU(cudaHostAlloc(&buffers.hidden, c.K * c.F * sizeof(uint16_t), cudaHostAllocPortable));
        CU(cudaHostAlloc(&buffers.output, c.K * c.C * sizeof(float), cudaHostAllocPortable));
        host_plan.packed.resize(c.n_layer);
    }
    const double start = now();
    try {
        for (const auto& choice : choices) {
            const int l = choice.layer;
            if (!active[l] || host_plan.packed[l]) continue;
            auto& layer = model.L[l];
            host_plan.packed[l] =
                ik2::cpu::pack_layer(c.C, c.F, c.K, c.E, layer.host, layer.stride, threads, choice.q8, buffers);
        }
    } catch (const std::bad_alloc&) {
        threads = 0;
        active.assign(c.n_layer, 0);
        std::fprintf(stderr, "host expert allocation failed, using GPU staging\n");
    }
    // A captured host node owns a stable pointer to each selected packed layer.
    // Synchronize before replacing the graph for a different placement.
    CU(cudaStreamSynchronize(g_s));
    for (auto& graph : g_fgraph[1]) {
        if (graph.exec) CU(cudaGraphExecDestroy(graph.exec));
        if (graph.graph) CU(cudaGraphDestroy(graph.graph));
        graph = {};
    }
    host_plan.active = std::move(active);
    if (!threads) host_plan.packed.clear();
    std::fprintf(stderr, "deep CPU: %zu layers, %d threads, placement %.2f s\n",
                 (size_t)std::count(host_plan.active.begin(), host_plan.active.end(), uint8_t(1)), threads,
                 now() - start);
#endif
}

// one token's launches: its embedding row in W.emb_h and its position in W.pos_h[0] (pinned host; copied first)
// Stage only remote expert blobs with long, coalesced PCIe reads.
__global__ void stage_selected_experts(const uint8_t* const* table, const uint8_t* remote, const int* indices,
                                       const uint8_t** selected, size_t nvec, uint4* scratch) {
    const int slot = blockIdx.y, e = indices[slot];
    if (!remote[e])
        return;
    const uint4* src = (const uint4*)table[e];
    uint4* dst = scratch + (size_t)slot * nvec;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nvec; i += blockDim.x * gridDim.x)
        dst[i] = src[i];
    if (!blockIdx.x && !threadIdx.x)
        selected[slot] = (const uint8_t*)dst;
}

void fast_token_launches(Model& M, Work& W, OutMode out_mode, int slot = 0) {
    const Config& c = M.c;
    const int C = c.C, HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel;
    const size_t Cb = (size_t) C * 4;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f, v_scale = 32.0f;
    // the attention's key splits: fixed, so that the launches are the same at every position
    const int P_sl = std::min(128, std::max(1, (c.window + 63) / 64)), P_full = 128;
    CU(cudaMemcpyAsync(W.tmp, W.emb_h, Cb, cudaMemcpyHostToDevice, g_s));
    k::rms(W.tmp, M.embd_norm, 1, C, c.eps, W.h, g_s);
    CU(cudaMemcpyAsync(W.pos, W.pos_h, 4, cudaMemcpyHostToDevice, g_s));
    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    int nb = 0, nb_pre = 0, n_bank = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = M.V[vis].l;
        Layer& Ly = bind_visit(M, vis, slot);
        // a looped core's passes (as forward()'s)
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (M.V[vis].pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * C, blk(i), Cb, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * C, W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, Cb, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
                // the pass's messages, every core layer's at once: the bank stays as it is until the pass ends, and a
                // layer's launch of its own was 7 us on one SM (a job a block: the same sums, 24 launches less a token)
                k::ResStates st{};
                for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * C;
                k::attn_res_jobs(st, n_bank, M.lp_query_all, 2, 2 * (c.core1 - c.core0), C, 1e-6f, W.lp_msg_all, g_s);
            }
        }
        if (M.V[vis].pass > 0) msg = W.lp_msg_all + (size_t) (l - c.core0) * 4 * C;   // (q, k | v, MoE)
        if (g_taps) {   // (the drafter's taps of the token: row 0)
            const int tap = draft_tap(c, l, vis);
            if (tap >= 0)
                CU(cudaMemcpyAsync(g_taps + (size_t) tap * g_taps_ld * C, W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
        }
        // the attention's inputs, normed, in F32: W.xq, W.xk, W.xv (sep: q, k and v each have their own)
        float* x3[3] = {W.xq, W.xk, W.xv};
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        bool sep = !Ly.sliding;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.h;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, 1, C, 1e-6f, W.lp_in, g_s);
                k::LoopGate gt[3];
                for (int j = 0; j < 3; ++j)
                    gt[j] = {W.lp_in + (size_t)(Ly.n_res_q == 3 ? j : 0) * C,
                             msg + (size_t)j * C,
                             Ly.lp_down[j],
                             Ly.lp_forget[j],
                             Ly.lp_gain[j],
                             x3[j],
                             {Ly.lp_bf[j][0], Ly.lp_bf[j][1], Ly.lp_bf[j][2]}};
                k::loop_gates(gt, 3, 1, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms_multi(k::RmsJobs{{x3[0], x3[1], x3[2]}, {nw[0], nw[1], nw[2]}, {x3[0], x3[1], x3[2]}}, 3, C, c.eps,
                             g_s);
                sep = true;
            } else if (l > 0) {
                k::RmsOuts outs{};
                uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
                for (int j = 0; j < Ly.n_res_q; ++j) outs.w[j] = nw[j], outs.y16[j] = y16[j], outs.y32[j] = x3[j];
                k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, 1, C, 1e-6f, c.eps, outs, g_s);
            } else {
                for (int j = 0; j < (sep ? 3 : 1); ++j) k::rms(W.h, nw[j], 1, C, c.eps, x3[j], g_s);
            }
        }
        // the projections, straight over the blocks
        float *q_p, *k_p, *v_p, *r_p, *gate_p, *kd_p = nullptr, *vd_p = nullptr;
        // (k's and v's short convs ride their products' launches - mv1c - and the sinks the clips' launch below)
        if (Ly.sliding) {
            const Mat& m = Ly.wqkvrg;   // q | k | v | r | gate
            q_p = W.qkv, k_p = q_p + HD, v_p = k_p + KD, r_p = v_p + KD, gate_p = r_p + HR;
            if (!sep) {
                mv1c(m, W.xq, W.qkv, k::MvConv{HD, KD, Ly.h_k, Ly.sc_k, nullptr, 0, nullptr, W.kconv},
                     k::MvConv{HD + KD, KD, Ly.h_v, Ly.sc_v, nullptr, 0, nullptr, W.vconv});
            } else if (m.q8) {   // (q, k and v each with its input: k's and v's rows take theirs, one launch)
                k::mv_q8p_conv(m.q8, m.q8d, m.N, m.K, W.xq, W.qkv,
                               k::MvConv{HD, KD, Ly.h_k, Ly.sc_k, nullptr, 0, nullptr, W.kconv},
                               k::MvConv{HD + KD, KD, Ly.h_v, Ly.sc_v, nullptr, 0, nullptr, W.vconv}, g_s,
                               k::MvAlt{W.xk, HD, KD}, k::MvAlt{W.xv, HD + KD, KD});
            } else {
                mv1(mat_rows(m, 0, HD), W.xq, W.qkv);
                mv1c(mat_rows(m, HD, KD), W.xk, k_p, k::MvConv{0, KD, Ly.h_k, Ly.sc_k, nullptr, 0, nullptr, W.kconv});
                mv1c(mat_rows(m, HD + KD, KD), W.xv, v_p,
                     k::MvConv{0, KD, Ly.h_v, Ly.sc_v, nullptr, 0, nullptr, W.vconv});
                mv1(mat_rows(m, HD + 2 * KD, m.N - HD - 2 * KD), W.xq, W.qkv + HD + 2 * KD);
            }
        } else {
            const Mat& m = Ly.wqrg;     // q | r | gate
            mv1(m, W.xq, W.qkv);
            q_p = W.qkv, r_p = q_p + HD, gate_p = r_p + HR;
            k_p = W.kk, v_p = W.vv, kd_p = W.dyn, vd_p = W.dyn + (size_t) c.KV * 4;
            k::mv_f16(Ly.sc_k_dyn16, c.KV * 4, C, W.xk, kd_p, g_s);
            k::mv_f16(Ly.sc_v_dyn16, c.KV * 4, C, W.xv, vd_p, g_s);
            mv1c(Ly.wk, W.xk, k_p, k::MvConv{0, KD, Ly.h_k, Ly.sc_k, kd_p, c.KV, nullptr, W.kconv});
            mv1c(Ly.wv, W.xv, v_p, k::MvConv{0, KD, Ly.h_v, Ly.sc_v, vd_p, c.KV, nullptr, W.vconv});
        }
        // the clips, the token's K and V into the cache at its position, the attention
        const int extent = Ly.sliding ? c.extent_swa : c.extent;
        const int window = Ly.sliding ? c.window : (1 << 30);
        const int P = Ly.sliding ? P_sl : P_full;
        // the attention on the tensor cores, from an FP16 copy of q (IK2_ATTN_MMA=0: the scalar kernels - a layer
        // without a window, its keys the whole context, is bound by their arithmetic)
        const bool mma = g_attn_mma == 1 || (g_attn_mma == 2 && !Ly.sliding);
        const int ring = Ly.sliding ? Ly.kv_cap : 0;
        const int ns = Ly.sliding ? std::min(g_mma_split, std::max(1, (c.window + 63) / 64)) : g_mma_split;
        uint16_t* q16 = mma ? W.x16 : nullptr;
        if (g_kv_fp8) {
            k::prep_qkv_r_fp8_at(q_p, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, Ly.r_clip, c.H, c.KV, c.D, c.d_rel,
                                 c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha, c.n_floor, Ly.kv_cap,
                                 k_scale, v_scale, q16, g_s, Ly.sink16, W.xq, C, W.sink, Ly.page_table);
            if (mma) {
                const int* attn_pt = Ly.page_table;
                const int* attn_pos = W.pos;
                if (Ly.bbox && !Ly.sliding) {
                    k::quest_update_tokens_fp8(Ly.kc8, Ly.page_table, W.pos, 1, c.KV, c.D, 1.0f / k_scale, Ly.bbox, g_s);
                    k::quest_select_pages(q16, HD, 1, c.H, c.KV, c.D, Ly.bbox, Ly.page_table, W.pos,
                                          g_sparse_budget_pages, g_sparse_pt_d, g_sparse_pos_d, g_s, g_sparse_max_lp);
                    attn_pt = g_sparse_pt_d;
                    attn_pos = g_sparse_pos_d;
                }
                k::attn_decode_mma_fp8(q16, r_p, W.sink, Ly.kc8, Ly.vc8, ring, c.H, c.KV, attn_pos, 0, ns,
                                       qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg,
                                       W.o, gate_p, W.x16, g_s, attn_pt);
            } else {
                if (Ly.bbox && !Ly.sliding) {
                    k::quest_update_tokens_fp8(Ly.kc8, Ly.page_table, W.pos, 1, c.KV, c.D, 1.0f / k_scale, Ly.bbox, g_s);
                }
                k::attn_decode_fp8_at(q_p, r_p, W.sink, Ly.kc8, Ly.vc8, Ly.sliding ? Ly.kv_cap : 0, c.H, c.KV, W.pos, P,
                                      qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg,
                                      W.o, g_s, Ly.page_table);
            }
        } else {
            k::prep_qkv_r_f16_at(q_p, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, Ly.r_clip, c.H, c.KV, c.D, c.d_rel,
                                 c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha, c.n_floor, Ly.kv_cap, q16,
                                 g_s, Ly.sink16, W.xq, C, W.sink, Ly.page_table);
            if (mma)
                k::attn_decode_mma_f16(q16, r_p, W.sink, Ly.kc, Ly.vc, ring, c.H, c.KV, W.pos, 0, ns, qk_scale,
                                       Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p, W.x16, g_s,
                                       Ly.page_table);
            else
                k::attn_decode_f16_at(q_p, r_p, W.sink, Ly.kc, Ly.vc, Ly.sliding ? Ly.kv_cap : 0, c.H, c.KV, W.pos, P,
                                      qk_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s, Ly.page_table);
        }
        if (!mma) k::gate_mul_f16(W.o, gate_p, (size_t) HD, W.x16, true, g_s);   // (the tensor cores' merge has it)
        // the output projection with its short conv (and the stream added, but where a block starts: there the
        // stream joins the blocks and starts again)
        const bool first = l % c.block == 0;
        if (first) CU(cudaMemcpyAsync(blk(nb), W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
        mv1c(Ly.wo, W.o, W.tmp, k::MvConv{0, C, Ly.h_attn, Ly.sc_attn, nullptr, 0, first ? nullptr : W.h, W.r});
        if (first) ++nb;
        // the MoE: its input, the router and the picks' tables on the device, the experts
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, 1, C, 1e-6f, W.xq, g_s);
                const k::LoopGate gt{W.xq,
                                     msg + (size_t)3 * C,
                                     Ly.lp_down[3],
                                     Ly.lp_forget[3],
                                     Ly.lp_gain[3],
                                     W.xq,
                                     {Ly.lp_bf[3][0], Ly.lp_bf[3][1], Ly.lp_bf[3][2]}};
                k::loop_gates(&gt, 1, 1, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms(W.xq, Ly.ffn_norm, 1, C, c.eps, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, 1, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        k::mv_f16(Ly.router16, c.E, C, W.xq, W.rlog, g_s);
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + c.K);
        static const int limb = getenv("IK2_EXPERT_LIMB") ? atoi(getenv("IK2_EXPERT_LIMB")) : 0;
        const bool q8_gate = Ly.ty[0] == k::kQ8_0 && Ly.ty[1] == k::kQ8_0;
        const bool fast_gate =
            C % 64 == 0 && (((limb & 1) && Ly.ty[0] == k::kNVFP4 && Ly.ty[1] == k::kNVFP4) || ((limb & 4) && q8_gate));
        const bool fast_down =
            c.F % 64 == 0 && (((limb & 2) && Ly.ty[2] == k::kNVFP4) || ((limb & 8) && Ly.ty[2] == k::kQ8_0));
        static const int exp_mma = getenv("IK2_EXPERT_MMA") ? atoi(getenv("IK2_EXPERT_MMA")) : 1;
        const bool exp_tc = exp_mma && !fast_gate && !fast_down && k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, c.F);
        k::route_token(W.rlog, Ly.probs_b, c.E, c.K, c.route_scale, Ly.tab_blob, Ly.tab_sc[0], Ly.tab_sc[1],
                       Ly.tab_sc[2], rtop, rw, W.blob, W.tok, W.inv, W.sg, W.su, W.wt, g_s, W.xq, C,
                       fast_gate ? W.gu32 : nullptr, q8_gate, exp_tc ? (uint16_t*) W.gu32 : nullptr);

#ifdef IK2_HOST_AVX2
        if ((tier_active || host_plan.forced) && !host_plan.active.empty() && host_plan.active[l]) {
            auto& buf = host_plan.buffers;
            auto* layer = host_plan.packed[l].get();
            // Keep routing and the nonlinear activation on the GPU. Only the
            // exact-order products run on the CPU, with activations crossing PCIe.
            CU(cudaMemcpyAsync(buf.picks, rtop, c.K * sizeof(int), cudaMemcpyDeviceToHost, g_s));
            CU(cudaMemcpyAsync(buf.input, W.xq, C * sizeof(float), cudaMemcpyDeviceToHost, g_s));
            CU(cudaLaunchHostFunc(g_s, ik2::cpu::gate_up_rows, layer));
            CU(cudaMemcpyAsync(W.gu32, buf.gate_up, c.K * 2 * c.F * sizeof(float), cudaMemcpyHostToDevice, g_s));
            k::swiglu_cap_f32(W.gu32, c.K, c.F, W.sg, W.su, c.gate_cap, c.up_cap, W.h16, g_s);
            CU(cudaMemcpyAsync(buf.hidden, W.h16, c.K * c.F * sizeof(uint16_t), cudaMemcpyDeviceToHost, g_s));
            CU(cudaLaunchHostFunc(g_s, ik2::cpu::down_rows, layer));
            CU(cudaMemcpyAsync(W.y32, buf.output, c.K * C * sizeof(float), cudaMemcpyHostToDevice, g_s));
        } else
#endif
        {
            const size_t exbytes = Ly.eb[0] + Ly.eb[1] + Ly.eb[2];
            if (stage_cold && tier_active && exbytes % 16 == 0 && exbytes * c.K <= W.lg_cap * sizeof(float))
                stage_selected_experts<<<dim3(128, c.K), 256, 0, g_s>>>(Ly.tab_blob, Ly.tier_cold, rtop, W.blob,
                                                                        exbytes / 16, (uint4*)W.lg);
            if (exp_tc) {
                k::experts_gate_up_swiglu_mma(W.blob, c.K, Ly.eb[0], (const uint16_t*) W.gu32, C, c.F, W.sg, W.su,
                                              c.gate_cap, c.up_cap, W.h16, g_s);
                k::experts_down_mma_combine_conv(W.blob, c.K, Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32, W.wt,
                                                 Ly.h_mlp, Ly.sc_mlp, W.r, W.h, W.sync_d + 64, g_s);
            } else {
                if (fast_gate)
                    k::expert_limb_mv(true, W.blob, Ly.eb[0], C, c.F, c.K, W.xq, W.h16, W.y32, W.sg, W.su, c.gate_cap,
                                      c.up_cap, W.gu32, g_s, q8_gate, true);
                else
                    k::experts_gate_up_swiglu(W.blob, W.tok, c.K, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq, C, c.F, W.sg, W.su,
                                              c.gate_cap, c.up_cap, W.h16, g_s);
                if (fast_down && C % 2 == 0)
                    k::expert_limb_mv(false, W.blob, Ly.eb[0] + Ly.eb[1], C, c.F, c.K, W.xq, W.h16, W.y32, W.sg, W.su,
                                      c.gate_cap, c.up_cap, W.gu32, g_s, Ly.ty[2] == k::kQ8_0, false);
                else
                    k::experts_down(W.blob, c.K, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32, g_s);
                k::moe_combine_conv(W.y32, W.inv, W.wt, c.K, C, Ly.h_mlp, Ly.sc_mlp, W.r, W.h, g_s);
            }
        }
#ifdef IK2_HOST_AVX2
        if ((tier_active || host_plan.forced) && !host_plan.active.empty() && host_plan.active[l]) {
            k::moe_combine_conv(W.y32, W.inv, W.wt, c.K, C, Ly.h_mlp, Ly.sc_mlp, W.r, W.h, g_s);
        }
#endif
    }
    if (out_mode == OutMode::kNone) return;
    {   // the head
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = W.h;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, 1, C, 1e-6f, c.eps, outs, g_s);
        if (g_taps)
            CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, Cb, cudaMemcpyDeviceToDevice, g_s));
        mv1(M.out_w, W.xq, W.logits);
        if (out_mode == OutMode::kArgmax) {
            k::argmax_sum(W.logits, nullptr, nullptr, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, 4, cudaMemcpyDeviceToHost, g_s));
        } else if (out_mode == OutMode::kCand) {   // (the softcap keeps the logits within +- logit_cap)
            k::softcap(W.logits, (size_t) c.n_rows, c.logit_cap, g_s);
            k::cand_topk(W.logits, c.n_vocab, -c.logit_cap, c.logit_cap, kCandK, kCandCap, W.cand_part, W.cand_d, g_s);
            CU(cudaMemcpyAsync(W.cand_h, W.cand_d, (size_t) (2 + 2 * kCandCap) * 4, cudaMemcpyDeviceToHost, g_s));
        } else {
            k::softcap(W.logits, (size_t) c.n_rows, c.logit_cap, g_s);
            CU(cudaMemcpyAsync(W.logits_h, W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
        }
    }
}

// one token through the resident path: its logits appended to logits_out (kLogits) or its argmax (kArgmax)
void fast_token(Model& M, int tok, int pos, OutMode out_mode, std::vector<float>& logits_out,
                std::vector<int>* argmax_out, int slot = 0) {
    const Config& c = M.c;
    Work& W = dev_work(0);
    const size_t rb = (size_t) c.C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
    k::decode_host(M.embd_type, M.embd + (size_t) tok * rb, c.C, W.emb_h);
    W.pos_h[0] = pos;
    if (!g_graph) {
        fast_token_launches(M, W, out_mode, slot);
    } else {
        if (g_fgraph_slot != slot) {
            CU(cudaStreamSynchronize(g_s));
            for (int t = 0; t < 2; ++t)
                for (int m = 0; m < 4; ++m) {
                    if (g_fgraph[t][m].exec) CU(cudaGraphExecDestroy(g_fgraph[t][m].exec));
                    if (g_fgraph[t][m].graph) CU(cudaGraphDestroy(g_fgraph[t][m].graph));
                    g_fgraph[t][m] = {};
                }
            g_fgraph_slot = slot;
        }
        FastGraph& G = g_fgraph
                               [(tier_active && (stage_cold || !host_plan.active.empty())) || host_plan.forced]
                               [(int) out_mode];
        if (!G.exec) {   // the first token of this kind: its launches recorded
            CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeGlobal));
            fast_token_launches(M, W, out_mode, slot);
            CU(cudaStreamEndCapture(g_s, &G.graph));
            CU(cudaGraphInstantiate(&G.exec, G.graph, 0));
        }
        CU(cudaGraphLaunch(G.exec, g_s));
    }
    CU(cudaStreamSynchronize(g_s));
    if (out_mode == OutMode::kArgmax) {
        argmax_out->assign(1, W.argmax_h[0]);
    } else if (out_mode == OutMode::kLogits) {
        logits_out.insert(logits_out.end(), W.logits_h, W.logits_h + c.n_vocab);
    } else if (out_mode == OutMode::kCand) {
        if (W.cand_h[0] <= kCandCap) {
            g_cand.n = W.cand_h[0], g_cand.idx = W.cand_h + 2, g_cand.val = (const float*) (W.cand_h + 2 + kCandCap);
        } else {   // (more than the buffer holds - logits flat past belief: the logits themselves, this once)
            CU(cudaMemcpy(W.logits_h, W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost));
            logits_out.insert(logits_out.end(), W.logits_h, W.logits_h + c.n_vocab);
            g_cand.n = -1;
        }
    }
}


// ---- the block path: the T tokens (2 .. 8) of a speculative step's verify window through the resident path in one
// go - fast_token_launches for several tokens: every position read from the device, the experts grouped on the
// device (an expert's blocks read once for the tokens that picked it), the attention a key's rows read once for the
// window's queries, the convs' histories and inputs kept for a rollback - and its launches replayed as one CUDA graph
// a window size.  The dense products are the tensor cores' (q8_tile, the prompt path's arithmetic).
constexpr int kBlockMax = 8;
struct BlockBufs {
    bool ready = false;
    float* emb_h = nullptr;      // pinned [kBlockMax][C]: the window's embedding rows
    int* pos_h = nullptr;        // pinned [kBlockMax]: its positions
    int* slot_ids_h = nullptr;   // pinned [kMaxParallel]: slot ids for fast_slots
    int* slot_ids_d = nullptr;   // device [kMaxParallel]: slot ids for fast_slots
    float* logits_h = nullptr;   // pinned [kBlockMax][n_vocab] (kLogits)
    const uint8_t** blob = nullptr;   // group_route's arrays, device
    int *n = nullptr, *tok = nullptr, *row = nullptr, *inv = nullptr;
    float *sg = nullptr, *su = nullptr, *wt = nullptr;
    float* lp_msg = nullptr;     // a pass's messages, [n_core][4][kBlockMax][C]
    k::ConvRec* recs[kMaxParallel] = {};   // per-slot visit conv records (rollback_block)
    int n_recs = 0;
    int *cand_d = nullptr, *cand_h = nullptr;   // kCand: each row's k::cand_topk out, [kBlockMax][2 + 2 kCandCap]
};
BlockBufs g_blk;
FastGraph g_bgraph[kBlockMax + 1][4];   // by window size and OutMode (single active slot, evicted on slot switch)
int g_bgraph_slot = -1;
FastGraph g_mgraph[kMaxParallel + 1][2][4];           // multi-slot batch: by B, context tier, and OutMode

void block_init(Model& M) {
    if (g_blk.ready) return;
    const Config& c = M.c;
    const int C = c.C, KD = c.KV * c.D, S = kBlockMax * c.K;
    CU(cudaHostAlloc(&g_blk.emb_h, (size_t) kBlockMax * C * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&g_blk.pos_h, (size_t) kBlockMax * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&g_blk.slot_ids_h, (size_t) kMaxParallel * 4, cudaHostAllocPortable));
    g_blk.slot_ids_d = dalloc<int>(kMaxParallel);
    CU(cudaHostAlloc(&g_blk.logits_h, (size_t) kBlockMax * c.n_vocab * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&g_blk.cand_h, (size_t) kBlockMax * (2 + 2 * kCandCap) * 4, cudaHostAllocPortable));
    g_blk.cand_d = dalloc<int>((size_t) kBlockMax * (2 + 2 * kCandCap));
    g_blk.blob = dalloc<const uint8_t*>(S);
    g_blk.n = dalloc<int>(S), g_blk.inv = dalloc<int>(S);
    g_blk.tok = dalloc<int>((size_t) S * k::kGroupMax), g_blk.row = dalloc<int>((size_t) S * k::kGroupMax);
    g_blk.sg = dalloc<float>(S), g_blk.su = dalloc<float>(S), g_blk.wt = dalloc<float>(S);
    if (c.n_pass > 1) g_blk.lp_msg = dalloc<float>((size_t) (c.core1 - c.core0) * 4 * kBlockMax * C);
    if (!M.V.empty() && M.V[0].rec_old[0] && M.V[0].rec_x[0]) {
        for (int sl = 0; sl < g_parallel; ++sl) {
            std::vector<k::ConvRec> recs;
            for (auto& Vi : M.V) {
                float* hist[4] = {Vi.h_k + (size_t) sl * 3 * KD, Vi.h_v + (size_t) sl * 3 * KD,
                                  Vi.h_attn + (size_t) sl * 3 * C, Vi.h_mlp + (size_t) sl * 3 * C};
                const int cc[4] = {KD, KD, C, C};
                for (int i = 0; i < 4; ++i) {
                    if (!Vi.rec_old[i] || !Vi.rec_x[i]) die("the block path: the convs' records are not allocated");
                    recs.push_back({Vi.rec_old[i], Vi.rec_x[i], hist[i], cc[i]});
                }
            }
            g_blk.n_recs = (int) recs.size();
            g_blk.recs[sl] = dalloc<k::ConvRec>(recs.size());
            CU(cudaMemcpy(g_blk.recs[sl], recs.data(), recs.size() * sizeof(k::ConvRec), cudaMemcpyHostToDevice));
        }
    }
    g_blk.ready = true;
}

// rows [r0, r0 + n) of a planar Q8_0 matrix times x16 [T][K] (FP16) or x32 [T][K] (FP32, 2-limb exact): y [T][ldy]
void tile_rows(const Mat& m, int r0, int n, const uint16_t* x16, int T, float* y, int ldy) {
    if (!m.q8) die("the block path: a dense matrix that is not planar Q8_0");
    k::q8_tile(m.q8 + (size_t) r0 * m.K, m.q8d + (size_t) r0 * (m.K >> 5), n, m.K, x16, T, y, ldy, g_s);
}
void tile_rows_f32(const Mat& m, int r0, int n, const float* x32, int T, float* y, int ldy) {
    if (!m.q8) die("the block path: a dense matrix that is not planar Q8_0");
    k::q8_tile_f32(m.q8 + (size_t) r0 * m.K, m.q8d + (size_t) r0 * (m.K >> 5), n, m.K, x32, T, y, ldy, g_s);
}

void fast_block_launches(Model& M, Work& W, int T, OutMode out_mode, int slot = 0) {
    const Config& c = M.c;
    const int C = c.C, HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel, S = T * c.K;
    const size_t TC = (size_t) T * C, TCb = TC * 4;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f, v_scale = 32.0f;
    CU(cudaMemcpyAsync(W.tmp, g_blk.emb_h, TCb, cudaMemcpyHostToDevice, g_s));
    k::rms(W.tmp, M.embd_norm, T, C, c.eps, W.h, g_s);
    CU(cudaMemcpyAsync(W.pos, g_blk.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, g_s));
    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    int nb = 0, nb_pre = 0, n_bank = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = M.V[vis].l;
        Layer& Ly = bind_visit(M, vis, slot);
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (M.V[vis].pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, blk(i), TCb, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, TCb, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
                k::ResStates st{};
                for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * TC;
                k::attn_res_jobs_block(st, n_bank, M.lp_query_all, 2, 2 * (c.core1 - c.core0), T, C, 1e-6f,
                                       g_blk.lp_msg, g_s);
            }
        }
        if (M.V[vis].pass > 0) msg = g_blk.lp_msg + (size_t) (l - c.core0) * 4 * TC;   // [4][T][C]: q, k, v, MoE
        if (g_taps) {
            const int tap = draft_tap(c, l, vis);
            if (tap >= 0)
                CU(cudaMemcpyAsync(g_taps + (size_t) tap * g_taps_ld * C, W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
        }
        float* x3[3] = {W.xq, W.xk, W.xv};
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        bool sep = !Ly.sliding;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.h;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, W.lp_in, g_s);
                k::LoopGate gt[3];
                for (int j = 0; j < 3; ++j)
                    gt[j] = {W.lp_in + (size_t) (Ly.n_res_q == 3 ? j : 0) * TC, msg + (size_t) j * TC, Ly.lp_down[j],
                             Ly.lp_forget[j], Ly.lp_gain[j], x3[j], {Ly.lp_bf[j][0], Ly.lp_bf[j][1], Ly.lp_bf[j][2]}};
                k::loop_gates(gt, 3, T, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms_multi(k::RmsJobs{{x3[0], x3[1], x3[2]}, {nw[0], nw[1], nw[2]}, {x3[0], x3[1], x3[2]}}, 3, C, c.eps,
                             g_s, T);
                sep = true;
            } else if (l > 0) {
                k::RmsOuts outs{};
                for (int j = 0; j < Ly.n_res_q; ++j) outs.w[j] = nw[j], outs.y32[j] = x3[j];
                k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, c.eps, outs, g_s);
            } else {
                for (int j = 0; j < (sep ? 3 : 1); ++j) k::rms(W.h, nw[j], T, C, c.eps, x3[j], g_s);
            }
        }
        // the projections (the tensor cores), the k and v short convs (their histories and inputs recorded)
        float *q_p, *r_p, *gate_p;
        int q_ld, r_ld, gate_ld;
        if (Ly.sliding) {
            const Mat& m = Ly.wqkvrg;   // q | k | v | r | gate
            const int N = m.N;
            if (!sep) {
                tile_rows_f32(m, 0, N, W.xq, T, W.qkv, N);
            } else {
                k::q8_tile_f32(m.q8, m.q8d, N, m.K, W.xq, T, W.qkv, N, g_s,
                               k::MvAlt{W.xk, HD, KD}, k::MvAlt{W.xv, HD + KD, KD});
            }
            q_p = W.qkv, r_p = W.qkv + HD + 2 * KD, gate_p = r_p + HR;
            q_ld = r_ld = gate_ld = N;
            k::conv_block(W.qkv + HD, N, Ly.h_k, Ly.sc_k, nullptr, 0, 0, T, KD, nullptr, 0, W.kconv, KD, Ly.rec_old[0],
                          Ly.rec_x[0], g_s);
            k::conv_block(W.qkv + HD + KD, N, Ly.h_v, Ly.sc_v, nullptr, 0, 0, T, KD, nullptr, 0, W.vconv, KD,
                          Ly.rec_old[1], Ly.rec_x[1], g_s);
        } else {
            const Mat& m = Ly.wqrg;     // q | r | gate
            const int N = m.N;
            tile_rows_f32(m, 0, N, W.xq, T, W.qkv, N);
            q_p = W.qkv, r_p = W.qkv + HD, gate_p = r_p + HR;
            q_ld = r_ld = gate_ld = N;
            const int DL = c.KV * 4;
            float *kd = W.dyn, *vd = W.dyn + (size_t) T * DL;
            k::mv_f16_rows(Ly.sc_k_dyn16, DL, C, W.xk, C, T, kd, DL, g_s);
            k::mv_f16_rows(Ly.sc_v_dyn16, DL, C, W.xv, C, T, vd, DL, g_s);
            tile_rows_f32(Ly.wk, 0, KD, W.xk, T, W.kk, KD);
            tile_rows_f32(Ly.wv, 0, KD, W.xv, T, W.vv, KD);
            k::conv_block(W.kk, KD, Ly.h_k, Ly.sc_k, kd, DL, c.KV, T, KD, nullptr, 0, W.kconv, KD, Ly.rec_old[0],
                          Ly.rec_x[0], g_s);
            k::conv_block(W.vv, KD, Ly.h_v, Ly.sc_v, vd, DL, c.KV, T, KD, nullptr, 0, W.vconv, KD, Ly.rec_old[1],
                          Ly.rec_x[1], g_s);
        }
        // the clips, the window's K and V into the cache at its positions, the attention of its queries
        const int extent = Ly.sliding ? c.extent_swa : c.extent;
        const int window = Ly.sliding ? c.window : (1 << 30);
        const int ring = Ly.sliding ? Ly.kv_cap : 0;
        static const int swa_blk_cap = getenv("IK2_SWA_SPLIT") ? std::max(1, atoi(getenv("IK2_SWA_SPLIT"))) : 16;
        const int ns = Ly.sliding ? std::min({g_mma_split, swa_blk_cap, std::max(1, (c.window + 63) / 64)}) : g_mma_split;
        uint16_t* q16 = W.x16;
        if (g_kv_fp8) {
            k::prep_qkv_r_fp8_block(q_p, q_ld, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, r_ld, Ly.r_clip, T, c.H,
                                    c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha,
                                    c.n_floor, Ly.kv_cap, k_scale, v_scale, q16, g_s, Ly.sink16, W.xq, C, W.sink,
                                    Ly.page_table);
            const int* attn_pt = Ly.page_table;
            const int* attn_pos = W.pos;
            if (Ly.bbox && !Ly.sliding) {
                k::quest_update_tokens_fp8(Ly.kc8, Ly.page_table, W.pos, T, c.KV, c.D, 1.0f / k_scale, Ly.bbox, g_s);
                k::quest_select_pages(q16, HD, T, c.H, c.KV, c.D, Ly.bbox, Ly.page_table, W.pos,
                                      g_sparse_budget_pages, g_sparse_pt_d, g_sparse_pos_d, g_s, g_sparse_max_lp);
                attn_pt = g_sparse_pt_d;
                attn_pos = g_sparse_pos_d;
            }
            k::attn_block_fp8(q16, r_p, r_ld, W.sink, Ly.kc8, Ly.vc8, ring, c.H, c.KV, attn_pos, T, ns, qk_scale / k_scale,
                              1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p, gate_ld, nullptr,
                              g_s, attn_pt);
        } else {
            k::prep_qkv_r_f16_block(q_p, q_ld, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, r_ld, Ly.r_clip, T, c.H,
                                    c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha,
                                    c.n_floor, Ly.kv_cap, q16, g_s, Ly.sink16, W.xq, C, W.sink, Ly.page_table);
            k::attn_block_f16(q16, r_p, r_ld, W.sink, Ly.kc, Ly.vc, ring, c.H, c.KV, W.pos, T, ns, qk_scale,
                              Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p, gate_ld, nullptr, g_s,
                              Ly.page_table);
        }
        // the output projection and its short conv (the stream added, but where a block starts)
        const bool first = l % c.block == 0;
        if (first) CU(cudaMemcpyAsync(blk(nb), W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
        tile_rows_f32(Ly.wo, 0, C, W.o, T, W.tmp, C);
        k::conv_block(W.tmp, C, Ly.h_attn, Ly.sc_attn, nullptr, 0, 0, T, C, first ? nullptr : W.h, C, W.r, C,
                      Ly.rec_old[2], Ly.rec_x[2], g_s);
        if (first) ++nb;
        // the MoE: its input, the router, the picks grouped by expert on the device, the experts
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, W.xq, g_s);
                const k::LoopGate gt{W.xq, msg + (size_t) 3 * TC, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], W.xq,
                                     {Ly.lp_bf[3][0], Ly.lp_bf[3][1], Ly.lp_bf[3][2]}};
                k::loop_gates(&gt, 1, T, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms(W.xq, Ly.ffn_norm, T, C, c.eps, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm, outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        k::mv_f16_rows(Ly.router16, c.E, C, W.xq, C, T, W.rlog, c.E, g_s);
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        k::route_rows(W.rlog, Ly.probs_b, T, c.E, c.K, c.route_scale, rtop, rw, g_s);
        k::group_route(rtop, rw, S, c.K, Ly.tab_blob, Ly.tab_sc[0], Ly.tab_sc[1], Ly.tab_sc[2], g_blk.blob, g_blk.n,
                       g_blk.tok, g_blk.row, g_blk.sg, g_blk.su, g_blk.wt, g_blk.inv, g_s);
        if (k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, c.F)) {
            uint16_t* limbs = (uint16_t*) W.gu32;
            k::f16_limbs_rows(W.xq, T, C, limbs, g_s);
            k::experts_block_gu(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, T, Ly.eb[0], C, c.F, limbs, g_blk.sg,
                                g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_block_down(g_blk.blob, g_blk.n, g_blk.row, S, Ly.eb[0] + Ly.eb[1], C, c.F, W.h16, W.y32, g_s);
        } else if (!(getenv("IK2_BLK_Q8_MMA") && !atoi(getenv("IK2_BLK_Q8_MMA"))) &&
                   Ly.ty[0] == k::kQ8_0 && Ly.ty[1] == k::kQ8_0 && Ly.ty[2] == k::kQ8_0 && C % 32 == 0 && c.F % 32 == 0) {
            uint16_t* limbs = (uint16_t*) W.gu32;
            k::f16_limbs_rows(W.xq, T, C, limbs, g_s);
            k::experts_block_gu_q8(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, T, Ly.eb[0], C, c.F, limbs, g_blk.sg,
                                   g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_block_down_q8(g_blk.blob, g_blk.n, g_blk.row, S, Ly.eb[0] + Ly.eb[1], C, c.F, W.h16, W.y32, g_s);
        } else {
            k::experts_gate_up_swiglu_g(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq,
                                        C, c.F, g_blk.sg, g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_down_g(g_blk.blob, g_blk.n, g_blk.row, S, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32,
                              g_s);
        }
        k::moe_combine_f32(W.y32, g_blk.inv, g_blk.wt, T, c.K, C, W.tmp, false, g_s);
        k::conv_block(W.tmp, C, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, 0, T, C, W.r, C, W.h, C, Ly.rec_old[3], Ly.rec_x[3],
                      g_s);
    }
    if (out_mode == OutMode::kNone) return;
    {   // the head: every token's logits
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = W.h;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm, outs.y32[0] = W.xq;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
        if (g_taps)
            CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, TCb, cudaMemcpyDeviceToDevice, g_s));
        tile_rows_f32(M.out_w, 0, c.n_rows, W.xq, T, W.logits, c.n_rows);
        if (out_mode == OutMode::kArgmax) {
            k::argmax_rows(W.logits, c.n_rows, T, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) T * 4, cudaMemcpyDeviceToHost, g_s));
        } else if (out_mode == OutMode::kCand) {   // (each row's candidates, as the token path's)
            const size_t cs = 2 + 2 * (size_t) kCandCap;
            k::softcap(W.logits, (size_t) T * c.n_rows, c.logit_cap, g_s);
            for (int t = 0; t < T; ++t)
                k::cand_topk(W.logits + (size_t) t * c.n_rows, c.n_vocab, -c.logit_cap, c.logit_cap, kCandK, kCandCap,
                             W.cand_part, g_blk.cand_d + t * cs, g_s);
            CU(cudaMemcpyAsync(g_blk.cand_h, g_blk.cand_d, (size_t) T * cs * 4, cudaMemcpyDeviceToHost, g_s));
        } else {
            k::softcap(W.logits, (size_t) T * c.n_rows, c.logit_cap, g_s);
            for (int t = 0; t < T; ++t)
                CU(cudaMemcpyAsync(g_blk.logits_h + (size_t) t * c.n_vocab, W.logits + (size_t) t * c.n_rows,
                                   (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
        }
    }
}

// The window tok [T] at positions pos0 .. pos0 + T - 1 through the block path: argmax_out [T] (kArgmax) or logits_out
// [T][n_vocab] appended (kLogits).  The convs' records then hold the window (block_rollback takes it back).
void fast_block(Model& M, const int* tok, int T, int pos0, OutMode out_mode, std::vector<float>& logits_out,
                std::vector<int>* argmax_out, int slot = 0) {
    const Config& c = M.c;
    if (T < 1 || T > kBlockMax) die("fast_block: a window of 1 .. 8 tokens");
    if (!g_blk.ready) block_init(M);
    Work& W = dev_work(0);
    const size_t rb = (size_t) c.C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
    for (int t = 0; t < T; ++t) {
        k::decode_host(M.embd_type, M.embd + (size_t) tok[t] * rb, c.C, g_blk.emb_h + (size_t) t * c.C);
        g_blk.pos_h[t] = pos0 + t;
    }
    if (!g_graph) {
        fast_block_launches(M, W, T, out_mode, slot);
    } else {
        if (g_bgraph_slot != slot) {
            CU(cudaStreamSynchronize(g_s));
            for (int k = 0; k <= kBlockMax; ++k)
                for (int m = 0; m < 4; ++m) {
                    if (g_bgraph[k][m].exec) CU(cudaGraphExecDestroy(g_bgraph[k][m].exec));
                    if (g_bgraph[k][m].graph) CU(cudaGraphDestroy(g_bgraph[k][m].graph));
                    g_bgraph[k][m] = {};
                }
            g_bgraph_slot = slot;
        }
        FastGraph& G = g_bgraph[T][(int) out_mode];
        if (!G.exec) {
            CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeGlobal));
            fast_block_launches(M, W, T, out_mode, slot);
            CU(cudaStreamEndCapture(g_s, &G.graph));
            CU(cudaGraphInstantiate(&G.exec, G.graph, 0));
        }
        CU(cudaGraphLaunch(G.exec, g_s));
    }
    CU(cudaStreamSynchronize(g_s));
    if (out_mode == OutMode::kArgmax) {
        argmax_out->assign(W.argmax_h, W.argmax_h + T);
    } else if (out_mode == OutMode::kLogits) {
        logits_out.insert(logits_out.end(), g_blk.logits_h, g_blk.logits_h + (size_t) T * c.n_vocab);
    }
}
// row t's candidates of the last kCand window (logit, token); false: more than kept (the row's logits then)
bool block_cands(const Model& M, int t, std::vector<std::pair<float, int>>& cd) {
    const int* r = g_blk.cand_h + (size_t) t * (2 + 2 * kCandCap);
    if (r[0] > kCandCap) return false;
    const int* idx = r + 2;
    const float* val = (const float*) (r + 2 + kCandCap);
    cd.resize(r[0]);
    for (int i = 0; i < r[0]; ++i) cd[i] = {val[i], idx[i]};
    return true;
}
// every conv's history as after the first n tokens of the last window (fast_block's records)
void block_rollback(int n, int slot = 0) {
    k::rollback_block(g_blk.recs[slot], g_blk.n_recs, n, g_s);
}

// ---- multi-slot batched decode path: B concurrent requests (2 .. g_parallel), each on its own slot and position,
// sharing tensor-core dense projections, grouped MoE experts, and a single CUDA graph per (B, tier, OutMode).
void fast_slots_launches(Model& M, Work& W, int B, int tier, OutMode out_mode) {
    const Config& c = M.c;
    const int C = c.C, HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel, S = B * c.K;
    const size_t BC = (size_t) B * C, BCb = BC * 4;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f, v_scale = 32.0f;
    const int ns_cap = std::max(1, (int) (W.lg_cap / ((size_t) B * 4 * c.H * 130)));
    const int ns_full = std::min(ns_cap, tier == 0 ? std::max(2, g_mma_split / std::max(1, B / 2))
                                                   : std::max(g_mma_split, 16));
    const int ns_sl = std::min(ns_full, std::max(1, (c.window + 255) / 256));

    CU(cudaMemcpyAsync(W.tmp, g_blk.emb_h, BCb, cudaMemcpyHostToDevice, g_s));
    k::rms(W.tmp, M.embd_norm, B, C, c.eps, W.h, g_s);
    CU(cudaMemcpyAsync(W.pos, g_blk.pos_h, (size_t) B * 4, cudaMemcpyHostToDevice, g_s));
    CU(cudaMemcpyAsync(g_blk.slot_ids_d, g_blk.slot_ids_h, (size_t) B * 4, cudaMemcpyHostToDevice, g_s));

    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    int nb = 0, nb_pre = 0, n_bank = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const Visit& Vi = M.V[vis];
        const int l = Vi.l;
        Layer& Ly = bind_visit(M, vis, 0);   // base pointers (slot 0) for multi-slot kernels
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (Vi.pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, BCb, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * BC, blk(i), BCb, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * BC, W.h, BCb, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, BCb, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
                k::ResStates st{};
                for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * BC;
                k::attn_res_jobs_block(st, n_bank, M.lp_query_all, 2, 2 * (c.core1 - c.core0), B, C, 1e-6f,
                                       g_blk.lp_msg, g_s);
            }
        }
        if (Vi.pass > 0) msg = g_blk.lp_msg + (size_t) (l - c.core0) * 4 * BC;
        float* x3[3] = {W.xq, W.xk, W.xv};
        uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        bool sep = !Ly.sliding;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.h;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, B, C, 1e-6f, W.lp_in, g_s);
                k::LoopGate gt[3];
                for (int j = 0; j < 3; ++j)
                    gt[j] = {W.lp_in + (size_t) (Ly.n_res_q == 3 ? j : 0) * BC, msg + (size_t) j * BC, Ly.lp_down[j],
                             Ly.lp_forget[j], Ly.lp_gain[j], x3[j], {Ly.lp_bf[j][0], Ly.lp_bf[j][1], Ly.lp_bf[j][2]}};
                k::loop_gates(gt, 3, B, C, c.rank, 1e-6f, W.lp_g, g_s);
                for (int j = 0; j < 3; ++j) k::rms_f16(x3[j], nw[j], B, C, c.eps, y16[j], x3[j], g_s);
                sep = true;
            } else if (l > 0) {
                k::RmsOuts outs{};
                for (int j = 0; j < Ly.n_res_q; ++j) outs.w[j] = nw[j], outs.y16[j] = y16[j], outs.y32[j] = x3[j];
                k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, B, C, 1e-6f, c.eps, outs, g_s);
            } else {
                for (int j = 0; j < (sep ? 3 : 1); ++j) k::rms_f16(W.h, nw[j], B, C, c.eps, y16[j], x3[j], g_s);
            }
        }
        float *q_p, *r_p, *gate_p;
        int q_ld, r_ld, gate_ld;
        if (Ly.sliding) {
            const Mat& m = Ly.wqkvrg;
            const int N = m.N;
            if (!sep) {
                tile_rows(m, 0, N, W.x16, B, W.qkv, N);
            } else {
                tile_rows(m, 0, HD, W.x16, B, W.qkv, N);
                tile_rows(m, HD, KD, W.xk16, B, W.qkv + HD, N);
                tile_rows(m, HD + KD, KD, W.xv16, B, W.qkv + HD + KD, N);
                tile_rows(m, HD + 2 * KD, N - HD - 2 * KD, W.x16, B, W.qkv + HD + 2 * KD, N);
            }
            q_p = W.qkv, r_p = W.qkv + HD + 2 * KD, gate_p = r_p + HR;
            q_ld = r_ld = gate_ld = N;
            k::conv_slots(W.qkv + HD, N, Vi.h_k, g_blk.slot_ids_d, Ly.sc_k, nullptr, 0, 0, B, KD, nullptr, 0, W.kconv,
                          KD, g_s);
            k::conv_slots(W.qkv + HD + KD, N, Vi.h_v, g_blk.slot_ids_d, Ly.sc_v, nullptr, 0, 0, B, KD, nullptr, 0,
                          W.vconv, KD, g_s);
        } else {
            const Mat& m = Ly.wqrg;
            const int N = m.N;
            tile_rows(m, 0, N, W.x16, B, W.qkv, N);
            q_p = W.qkv, r_p = W.qkv + HD, gate_p = r_p + HR;
            q_ld = r_ld = gate_ld = N;
            const int DL = c.KV * 4;
            float *kd = W.dyn, *vd = W.dyn + (size_t) B * DL;
            k::mv_f16_rows(Ly.sc_k_dyn16, DL, C, W.xk, C, B, kd, DL, g_s);
            k::mv_f16_rows(Ly.sc_v_dyn16, DL, C, W.xv, C, B, vd, DL, g_s);
            tile_rows(Ly.wk, 0, KD, W.xk16, B, W.kk, KD);
            tile_rows(Ly.wv, 0, KD, W.xv16, B, W.vv, KD);
            k::conv_slots(W.kk, KD, Vi.h_k, g_blk.slot_ids_d, Ly.sc_k, kd, DL, c.KV, B, KD, nullptr, 0, W.kconv, KD,
                          g_s);
            k::conv_slots(W.vv, KD, Vi.h_v, g_blk.slot_ids_d, Ly.sc_v, vd, DL, c.KV, B, KD, nullptr, 0, W.vconv, KD,
                          g_s);
        }
        const int extent = Ly.sliding ? c.extent_swa : c.extent;
        const int window = Ly.sliding ? c.window : (1 << 30);
        const int ring = Ly.sliding ? Vi.kv_cap : 0;
        const int* pts = Ly.sliding ? nullptr : g_kv_pt_d;
        const int ns = Ly.sliding ? ns_sl : ns_full;
        uint16_t* q16 = W.x16;
        if (g_kv_fp8) {
            k::prep_qkv_r_fp8_slots(q_p, q_ld, Ly.q_clip, W.kconv, Vi.kc8, W.vconv, Vi.vc8, r_p, r_ld, Ly.r_clip, B,
                                    c.H, c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, g_blk.slot_ids_d, pts,
                                    g_kv_max_pages, !Ly.sliding, c.alpha, c.n_floor, ring, k_scale, v_scale, q16, g_s,
                                    Ly.sink16, W.xq, C, W.sink);
            if (Vi.bbox && !Ly.sliding) {
                k::quest_update_tokens_fp8(Vi.kc8, pts, W.pos, B, c.KV, c.D, 1.0f / k_scale, Vi.bbox, g_s,
                                           g_blk.slot_ids_d, g_kv_max_pages);
            }
            k::attn_slots_fp8(q16, r_p, r_ld, W.sink, Vi.kc8, Vi.vc8, ring, c.H, c.KV, W.pos, g_blk.slot_ids_d, pts,
                              g_kv_max_pages, B, ns, qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj, c.d_rel, extent,
                              window, W.lg, W.o, gate_p, gate_ld, W.x16, g_s);
        } else {
            k::prep_qkv_r_f16_slots(q_p, q_ld, Ly.q_clip, W.kconv, Vi.kc, W.vconv, Vi.vc, r_p, r_ld, Ly.r_clip, B, c.H,
                                    c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, g_blk.slot_ids_d, pts,
                                    g_kv_max_pages, !Ly.sliding, c.alpha, c.n_floor, ring, q16, g_s, Ly.sink16, W.xq, C,
                                    W.sink);
            k::attn_slots_f16(q16, r_p, r_ld, W.sink, Vi.kc, Vi.vc, ring, c.H, c.KV, W.pos, g_blk.slot_ids_d, pts,
                              g_kv_max_pages, B, ns, qk_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p,
                              gate_ld, W.x16, g_s);
        }
        const bool first = l % c.block == 0;
        if (first) CU(cudaMemcpyAsync(blk(nb), W.h, BCb, cudaMemcpyDeviceToDevice, g_s));
        tile_rows(Ly.wo, 0, C, W.x16, B, W.tmp, C);
        k::conv_slots(W.tmp, C, Vi.h_attn, g_blk.slot_ids_d, Ly.sc_attn, nullptr, 0, 0, B, C, first ? nullptr : W.h, C,
                      W.r, C, g_s);
        if (first) ++nb;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, B, C, 1e-6f, W.xq, g_s);
                const k::LoopGate gt{W.xq, msg + (size_t) 3 * BC, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], W.xq,
                                     {Ly.lp_bf[3][0], Ly.lp_bf[3][1], Ly.lp_bf[3][2]}};
                k::loop_gates(&gt, 1, B, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms(W.xq, Ly.ffn_norm, B, C, c.eps, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, B, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        k::mv_f16_rows(Ly.router16, c.E, C, W.xq, C, B, W.rlog, c.E, g_s);
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        k::route_rows(W.rlog, Ly.probs_b, B, c.E, c.K, c.route_scale, rtop, rw, g_s);
        k::group_route(rtop, rw, S, c.K, Ly.tab_blob, Ly.tab_sc[0], Ly.tab_sc[1], Ly.tab_sc[2], g_blk.blob, g_blk.n,
                       g_blk.tok, g_blk.row, g_blk.sg, g_blk.su, g_blk.wt, g_blk.inv, g_s);
        if (k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, c.F)) {
            uint16_t* limbs = (uint16_t*) W.gu32;
            k::f16_limbs_rows(W.xq, B, C, limbs, g_s);
            k::experts_block_gu(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, B, Ly.eb[0], C, c.F, limbs, g_blk.sg,
                                g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_block_down(g_blk.blob, g_blk.n, g_blk.row, S, Ly.eb[0] + Ly.eb[1], C, c.F, W.h16, W.y32, g_s);
        } else if (Ly.ty[0] == k::kQ8_0 && Ly.ty[1] == k::kQ8_0 && Ly.ty[2] == k::kQ8_0 && C % 32 == 0 &&
                   c.F % 32 == 0) {
            uint16_t* limbs = (uint16_t*) W.gu32;
            k::f16_limbs_rows(W.xq, B, C, limbs, g_s);
            k::experts_block_gu_q8(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, B, Ly.eb[0], C, c.F, limbs, g_blk.sg,
                                   g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_block_down_q8(g_blk.blob, g_blk.n, g_blk.row, S, Ly.eb[0] + Ly.eb[1], C, c.F, W.h16, W.y32, g_s);
        } else {
            k::experts_gate_up_swiglu_g(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq,
                                        C, c.F, g_blk.sg, g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_down_g(g_blk.blob, g_blk.n, g_blk.row, S, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32,
                              g_s);
        }
        k::moe_combine_f32(W.y32, g_blk.inv, g_blk.wt, B, c.K, C, W.tmp, false, g_s);
        k::conv_slots(W.tmp, C, Vi.h_mlp, g_blk.slot_ids_d, Ly.sc_mlp, nullptr, 0, 0, B, C, W.r, C, W.h, C, g_s);
    }
    if (out_mode == OutMode::kNone) return;
    {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = W.h;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, B, C, 1e-6f, c.eps, outs, g_s);
        tile_rows(M.out_w, 0, c.n_rows, W.x16, B, W.logits, c.n_rows);
        if (out_mode == OutMode::kArgmax) {
            k::argmax_rows(W.logits, c.n_rows, B, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) B * 4, cudaMemcpyDeviceToHost, g_s));
        } else if (out_mode == OutMode::kCand) {
            // Also compute exact argmax before softcap so mixed greedy+sampled batches get exact greedy tokens.
            k::argmax_rows(W.logits, c.n_rows, B, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) B * 4, cudaMemcpyDeviceToHost, g_s));
            const size_t cs = 2 + 2 * (size_t) kCandCap;
            k::softcap(W.logits, (size_t) B * c.n_rows, c.logit_cap, g_s);
            for (int b = 0; b < B; ++b)
                k::cand_topk(W.logits + (size_t) b * c.n_rows, c.n_vocab, -c.logit_cap, c.logit_cap, kCandK, kCandCap,
                             W.cand_part, g_blk.cand_d + b * cs, g_s);
            CU(cudaMemcpyAsync(g_blk.cand_h, g_blk.cand_d, (size_t) B * cs * 4, cudaMemcpyDeviceToHost, g_s));
        } else {
            k::softcap(W.logits, (size_t) B * c.n_rows, c.logit_cap, g_s);
            for (int b = 0; b < B; ++b)
                CU(cudaMemcpyAsync(g_blk.logits_h + (size_t) b * c.n_vocab, W.logits + (size_t) b * c.n_rows,
                                   (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
        }
    }
}

void fast_slots(Model& M, const int* tok, const int* pos, const int* slot_ids, int B, OutMode out_mode,
                std::vector<float>& logits_out, std::vector<int>* argmax_out) {
    const Config& c = M.c;
    if (B < 1 || B > kMaxParallel) die("fast_slots: batch size out of range");
    if (!g_blk.ready) block_init(M);
    Work& W = dev_work(0);
    const size_t rb = (size_t) c.C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
    int max_pos = 0;
    for (int b = 0; b < B; ++b) {
        k::decode_host(M.embd_type, M.embd + (size_t) tok[b] * rb, c.C, g_blk.emb_h + (size_t) b * c.C);
        g_blk.pos_h[b] = pos[b];
        g_blk.slot_ids_h[b] = slot_ids[b];
        if (pos[b] > max_pos) max_pos = pos[b];
    }
    const int tier = max_pos >= 4096 ? 1 : 0;
    if (!g_graph) {
        fast_slots_launches(M, W, B, tier, out_mode);
    } else {
        FastGraph& G = g_mgraph[B][tier][(int) out_mode];
        if (!G.exec) {
            CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeGlobal));
            fast_slots_launches(M, W, B, tier, out_mode);
            CU(cudaStreamEndCapture(g_s, &G.graph));
            CU(cudaGraphInstantiate(&G.exec, G.graph, 0));
        }
        CU(cudaGraphLaunch(G.exec, g_s));
    }
    CU(cudaStreamSynchronize(g_s));
    if (out_mode == OutMode::kArgmax && argmax_out) {
        argmax_out->assign(W.argmax_h, W.argmax_h + B);
    } else if (out_mode == OutMode::kCand && argmax_out) {
        argmax_out->assign(W.argmax_h, W.argmax_h + B);
    } else if (out_mode == OutMode::kLogits) {
        logits_out.insert(logits_out.end(), g_blk.logits_h, g_blk.logits_h + (size_t) B * c.n_vocab);
    }
}


// ---- speculative decoding on the resident path: the drafter's tokens verified as one window (fast_block)

void embed_row(Model& M, int t, float* raw, float* out);

struct SampleCfg {   // temp <= 0: greedy
    double temp = 0, top_p = 1, min_p = 0;
    double pen_rep = 1.0, pen_freq = 0.0, pen_pres = 0.0;
    int top_k = 0, pen_last_n = 64;
    uint64_t salt = 0;
    std::mt19937_64* rng = nullptr;
    bool has_penalties() const {
        return pen_last_n != 0 && (pen_rep != 1.0 || pen_freq != 0.0 || pen_pres != 0.0);
    }
};
int gumbel_pick(const std::vector<std::pair<int, double>>& dist, uint64_t salt, int pos) {
    double best = -INFINITY;
    int tok = dist.empty() ? 0 : dist[0].first;
    for (const auto& e : dist) {
        if (e.second <= 0.0) continue;
        const double v = std::log(e.second) + (double) k::gumbel_noise(salt, pos, e.first);
        if (v > best || (v == best && e.first < tok)) best = v, tok = e.first;
    }
    return tok;
}
// Apply llama.cpp / Maya repetition, frequency, and presence penalties over the last pen_last_n tokens
void apply_penalties_row(float* row, int n_vocab, const std::vector<int>& hist, const std::vector<int>& extra,
                         const SampleCfg& sc) {
    if (!sc.has_penalties()) return;
    const size_t total = hist.size() + extra.size();
    const size_t win = sc.pen_last_n < 0 ? total : std::min<size_t>(total, (size_t) sc.pen_last_n);
    const size_t start = total - win;
    std::unordered_map<int, int> cnt;
    cnt.reserve(std::min<size_t>(win, 256));
    for (size_t idx = start; idx < total; ++idx) {
        const int t = idx < hist.size() ? hist[idx] : extra[idx - hist.size()];
        if (t >= 0 && t < n_vocab) ++cnt[t];
    }
    for (const auto& kv : cnt) {
        float& v = row[kv.first];
        if (sc.pen_rep != 1.0) v = v > 0.0f ? (float) (v / sc.pen_rep) : (float) (v * sc.pen_rep);
        if (sc.pen_freq != 0.0 || sc.pen_pres != 0.0) v -= (float) (kv.second * sc.pen_freq + sc.pen_pres);
    }
}
// the serve loop's sampling distribution over candidates cd (logit, token): softmax(logit / temp) over top_k, min_p,
// and top_p mass of the min(top_k, kCandK) largest (ties: the lower token first) as (token, probability)
std::vector<std::pair<int, double>> sample_dist(std::vector<std::pair<float, int>>& cd, const SampleCfg& sc) {
    int kk = std::min((int) cd.size(), sc.top_k > 0 ? std::min(sc.top_k, kCandK) : kCandK);
    std::partial_sort(cd.begin(), cd.begin() + kk, cd.end(),
                      [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                          return a.first > b.first || (a.first == b.first && a.second < b.second);
                      });
    std::vector<double> pr(kk);
    for (int j = 0; j < kk; ++j) pr[j] = std::exp((cd[j].first - cd[0].first) / sc.temp);
    if (sc.min_p > 0.0) {
        int mp_keep = 1;
        while (mp_keep < kk && pr[mp_keep] >= sc.min_p) ++mp_keep;
        kk = mp_keep;
    }
    double z = 0;
    for (int j = 0; j < kk; ++j) z += pr[j];
    double acc = 0;
    int keep = kk;
    for (int j = 0; j < kk; ++j) {
        acc += pr[j] / z;
        if (acc >= sc.top_p) {
            keep = j + 1;
            break;
        }
    }
    double zk = 0;
    for (int j = 0; j < keep; ++j) zk += pr[j];
    std::vector<std::pair<int, double>> out(keep);
    for (int j = 0; j < keep; ++j) out[j] = {cd[j].second, pr[j] / zk};
    return out;
}
int sample_from(const std::vector<std::pair<int, double>>& d, std::mt19937_64& rng, int skip = -1) {
    double z = 0;
    for (const auto& e : d)
        if (e.first != skip) z += e.second;
    if (z <= 0) return d[0].first;
    double u = std::uniform_real_distribution<double>(0, z)(rng);
    for (const auto& e : d) {
        if (e.first == skip) continue;
        u -= e.second;
        if (u <= 0) return e.first;
    }
    for (auto it = d.rbegin(); it != d.rend(); ++it)
        if (it->first != skip) return it->first;
    return d[0].first;
}

// When to draft and how wide (IK2_DRAFT_WIDTH the widest; IK2_DRAFT_ADAPT=0: always that wide): context-bucketed
// latency model with per-position decayed acceptance tracking (blended smoothly toward global geometric rate) and
// CUDA-graph warmup spike suppression so optimal widths B=2..8 converge rapidly with low variance.
struct SpecCtl {
    static constexpr int kBuckets = 4;   // 0: <8K, 1: 8K-32K, 2: 32K-65K, 3: >=65K
    int wmax = kBlockMax;                // up to 7 drafts (verify window B = 8)
    bool adapt = true;
    int bucket = 0;
    bool graph_warm_plain = false;
    bool graph_warm_blk[kBlockMax + 1] = {};
    bool plain_seen[kBuckets] = {};
    bool width_seen[kBuckets][kBlockMax + 1] = {};
    double c_plain_bk[kBuckets] = {};
    double c_bk[kBuckets][kBlockMax + 1] = {};
    bool req_det = false;
    bool req_plain_seen = false;
    double req_c_plain = 0.0;
    double req_clock_scale = 1.0;
    double S = 1.8, F = 1.0;                        // decayed global accepted / rejected counts
    double pos_acc[kBlockMax - 1] = {};             // decayed per-position acceptances (drafts 0 .. 6)
    double pos_att[kBlockMax - 1] = {};             // decayed per-position attempts (drafts 0 .. 6)
    int plain_run = 0;
    int probe_base = getenv("IK2_DRAFT_PROBE") ? atoi(getenv("IK2_DRAFT_PROBE")) : 8;
    int probe_cur = 8;
    int probe_w = 3;
    double decay = getenv("IK2_DRAFT_DECAY") ? atof(getenv("IK2_DRAFT_DECAY")) : 0.88;
    uint64_t steps = 0, plain = 0, drafted = 0, accepted = 0;
    uint64_t hist[kBlockMax] = {};
    static constexpr double kPlainPrior[kBuckets] = {7.9e-3, 8.8e-3, 10.0e-3, 10.9e-3};
    static constexpr double kPrior[kBlockMax + 1] = {0, 7.9e-3, 13.2e-3, 14.5e-3, 15.7e-3, 17.4e-3, 19.2e-3, 21.1e-3, 23.1e-3};
    static double init_c(int bk, int b) {
        return kPrior[b] + (kPlainPrior[bk] - kPlainPrior[0]) * 1.15;
    }
    SpecCtl() {
        probe_cur = probe_base;
        for (int k = 0; k < kBuckets; ++k) {
            c_plain_bk[k] = kPlainPrior[k];
            for (int b = 0; b <= kBlockMax; ++b) c_bk[k][b] = init_c(k, b);
        }
    }
    static int bucket_of(int P) { return P < 8192 ? 0 : P < 32768 ? 1 : P < 65536 ? 2 : 3; }
    void begin_request(int P, bool deterministic = false) {
        S = 1.8, F = 1.0, plain_run = 0;
        req_det = deterministic;
        req_plain_seen = false, req_c_plain = 0.0, req_clock_scale = 1.0;
        for (int j = 0; j < kBlockMax - 1; ++j) pos_acc[j] = 0.0, pos_att[j] = 0.0;
        bucket = bucket_of(P);
        probe_cur = bucket >= 3 ? std::max(probe_base, 16) : probe_base;
    }
    double meas_plain(int bk) const {
        if (req_plain_seen) return req_c_plain;
        // Scale baseline plain latency by current request's live thermal/clock ratio so stale high-boost
        // plain timings from an earlier low-power turn never bias a power-capped spec turn.
        const double scaled = kPlainPrior[bk] * req_clock_scale;
        return plain_seen[bk] ? std::max(c_plain_bk[bk], scaled) : scaled;
    }
    double meas_c(int bk, int b) const {
        if (width_seen[bk][b]) return c_bk[bk][b];
        // Linear interpolation / extrapolation from measured widths in this context bucket (or kPrior slope).
        int lo = -1, hi = -1;
        for (int k = 2; k <= kBlockMax; ++k) {
            if (!width_seen[bk][k]) continue;
            if (k < b) lo = k;
            else if (hi < 0) hi = k;
        }
        if (lo > 0 && hi > 0) {
            const double t = (double) (b - lo) / (double) (hi - lo);
            return c_bk[bk][lo] + t * (c_bk[bk][hi] - c_bk[bk][lo]);
        }
        const int ref = lo > 0 ? lo : hi;
        if (ref > 0) {
            return std::max(meas_plain(bk) * 1.05, c_bk[bk][ref] + (kPrior[b] - kPrior[ref]));
        }
        return init_c(bk, b) + std::max(0.0, meas_plain(bk) - kPlainPrior[bk]);
    }
    double eff_plain(int bk) const { return req_det ? kPlainPrior[bk] : meas_plain(bk); }
    double est_c(int bk, int b) const { return req_det ? init_c(bk, b) : meas_c(bk, b); }
    double cur_plain() const { return meas_plain(std::clamp(bucket, 0, kBuckets - 1)); }
    double cur_c(int b) const { return meas_c(std::clamp(bucket, 0, kBuckets - 1), b); }
    int choose(int room, int P = 0) {   // room: the widest a step may be (1: plain)
        const int bmax = std::min(wmax, room);
        if (bmax < 2) return 1;
        if (!adapt) return bmax;
        const int bk = bucket_of(P);
        bucket = bk;
        if (bk >= 3 && !req_det && !plain_seen[bk]) return 1;   // anchor steady-state >=65K plain latency first if enabled
        const double a_glob = std::min(0.98, (S + 0.5) / (S + F + 1.0));
        double p_pos[kBlockMax - 1];
        for (int j = 0; j < kBlockMax - 1; ++j)
            p_pos[j] = std::min(0.985, (pos_acc[j] + 1.5 * a_glob) / (pos_att[j] + 1.5));
        int best = 1;
        double vb = 1.0 / eff_plain(bk);
        double e = 1.0, prod = 1.0;
        for (int b = 2; b <= bmax; ++b) {
            prod *= p_pos[b - 2];
            e += prod;
            const double v = e / est_c(bk, b);
            if (v > vb) vb = v, best = b;
        }
        if (best == 1 && plain_run >= probe_cur) best = std::min(probe_w, bmax);
        return best;
    }
    void took_plain(double t, int P = 0) {
        const int bk = bucket_of(P);
        bucket = bk;
        if (!graph_warm_plain) {
            graph_warm_plain = true;
        } else if (plain_run >= 1) {   // skip 1st plain after spec so async write_context overlap is included
            c_plain_bk[bk] = plain_seen[bk] ? (0.85 * c_plain_bk[bk] + 0.15 * t) : t;
            plain_seen[bk] = true;
            req_c_plain = req_plain_seen ? (0.8 * req_c_plain + 0.2 * t) : t;
            req_plain_seen = true;
        }
        ++plain, ++plain_run;
    }
    void took_spec(int B, int acc, double t, int P = 0) {
        const int bk = bucket_of(P);
        bucket = bk;
        if (!graph_warm_blk[B]) {
            graph_warm_blk[B] = true;
        } else {
            c_bk[bk][B] = width_seen[bk][B] ? (0.8 * c_bk[bk][B] + 0.2 * t) : t;
            width_seen[bk][B] = true;
            const double ratio = std::clamp(t / init_c(bk, B), 0.85, 1.5);
            req_clock_scale = 0.75 * req_clock_scale + 0.25 * ratio;
            if (!plain_seen[bk]) c_plain_bk[bk] = kPlainPrior[bk] * req_clock_scale;
            // Relax other widths toward live slope from B so transient GPU contention never permanently locks out B=8.
            for (int k = 2; k <= kBlockMax; ++k) {
                if (k == B || !width_seen[bk][k]) continue;
                const double est = std::max(eff_plain(bk) * 1.05, c_bk[bk][B] + (kPrior[k] - kPrior[B]));
                c_bk[bk][k] = 0.85 * c_bk[bk][k] + 0.15 * est;
            }
        }
        S = decay * S + acc, F = decay * F + (acc < B - 1 ? 1 : 0);
        for (int j = 0; j < kBlockMax - 1; ++j) pos_acc[j] *= decay, pos_att[j] *= decay;
        for (int j = 0; j < acc && j < kBlockMax - 1; ++j) pos_acc[j] += 1.0, pos_att[j] += 1.0;
        if (acc < B - 1 && acc < kBlockMax - 1) pos_att[acc] += 1.0;
        ++steps, drafted += B - 1, accepted += acc, ++hist[acc];
        const double cp = eff_plain(bk);
        const double te = req_det ? init_c(bk, B) : t;
        const bool was_probe = plain_run >= probe_cur;
        if (was_probe) {
            if (acc >= std::min(2, B - 1) && (1.0 + acc) / te > 1.0 / cp)
                probe_cur = bk >= 3 ? std::max(probe_base, 16) : probe_base;
            else
                probe_cur = std::min(64, probe_cur * 2);
        } else if ((1.0 + acc) / te > 1.0 / cp) {
            probe_cur = bk >= 3 ? std::max(probe_base, 16) : probe_base;
        }
        plain_run = 0;
    }
};

// Exact 2-stage Split-V (64 CTAs/row -> saturates all 82 SMs!) log-probabilities + top-k with fused softcap
// and mapped pinned host buffers (zero H2D/D2H cudaMemcpyAsync staging).
constexpr int kIk2LpThreads = 256;
constexpr int kIk2LpSplits = 64;

struct Ik2LpChunk {
    float m;
    float s;
    int32_t tn;
    int32_t pad;
    float tv[strata::ds4::kTopLogprobs];
    int32_t ti[strata::ds4::kTopLogprobs];
};

__global__ void __launch_bounds__(kIk2LpThreads)
ik2_logprob_splitv_stage1_kernel(const float* __restrict__ logits, int ld, int V, int k, float softcap_val,
                                 Ik2LpChunk* __restrict__ parts) {
    __shared__ float sm[8], ss[8];
    __shared__ int si[8];
    __shared__ float wv_sh;
    __shared__ int wi_sh;
    const int sp = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nw = kIk2LpThreads >> 5;
    const int per4 = (((V + 3) >> 2) + kIk2LpSplits - 1) / kIk2LpSplits;
    const int v0 = sp * per4 * 4;
    const int v1 = min(V, v0 + per4 * 4);
    const float* l = logits + (size_t) t * ld;
    auto eval = [&](float x) { return softcap_val > 0.0f ? (softcap_val * tanhf(x / softcap_val)) : x; };

    strata::ds4::LpStride st;
    const bool aligned = (((uintptr_t) l & 15) == 0);
    if (aligned && v0 < v1) {
        int v = v0 + tid * 4;
        for (; v + 3 < v1; v += kIk2LpThreads * 4) {
            const float4 f = __ldg((const float4*) (l + v));
            st.push(eval(f.x), v + 0, k);
            st.push(eval(f.y), v + 1, k);
            st.push(eval(f.z), v + 2, k);
            st.push(eval(f.w), v + 3, k);
        }
        for (; v < v1; ++v) st.push(eval(__ldg(l + v)), v, k);
    } else {
        for (int v = v0 + tid; v < v1; v += kIk2LpThreads) st.push(eval(__ldg(l + v)), v, k);
    }

    float m = st.m, s = st.s;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        strata::ds4::lse_merge(m, s, __shfl_xor_sync(0xffffffffu, m, o), __shfl_xor_sync(0xffffffffu, s, o));
    if (lane == 0) sm[w] = m, ss[w] = s;
    __syncthreads();
    Ik2LpChunk& dst = parts[(size_t) t * kIk2LpSplits + sp];
    if (tid == 0) {
        for (int i = 1; i < nw; ++i) strata::ds4::lse_merge(m, s, sm[i], ss[i]);
        dst.m = m;
        dst.s = s;
    }
    int n = 0, hp = 0;
    for (; n < k; ++n) {
        float bv = hp < st.tn ? st.tv[hp] : -INFINITY;
        int bi = hp < st.tn ? st.ti[hp] : 0x7fffffff;
#pragma unroll
        for (int q = 16; q > 0; q >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, q);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, q);
            if (strata::ds4::lp_before(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (lane == 0) sm[w] = bv, si[w] = bi;
        __syncthreads();
        if (tid == 0) {
            for (int i = 1; i < nw; ++i)
                if (strata::ds4::lp_before(sm[i], si[i], bv, bi)) bv = sm[i], bi = si[i];
            wv_sh = bv, wi_sh = bi;
        }
        __syncthreads();
        bv = wv_sh, bi = wi_sh;
        if (bi == 0x7fffffff) break;
        if (tid == 0) dst.tv[n] = bv, dst.ti[n] = bi;
        if (hp < st.tn && st.ti[hp] == bi) ++hp;
    }
    if (tid == 0) dst.tn = n;
}

__global__ void __launch_bounds__(kIk2LpSplits)
ik2_logprob_splitv_stage2_kernel(const float* __restrict__ logits, int ld, int V,
                                 const int* __restrict__ ids, int k, float softcap_val,
                                 const Ik2LpChunk* __restrict__ parts,
                                 strata::ds4::LogprobRow* __restrict__ out) {
    __shared__ float sm[2], ss[2];
    __shared__ int si[2];
    __shared__ float lse_sh, wv_sh;
    __shared__ int wi_sh;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const Ik2LpChunk& ch = parts[(size_t) t * kIk2LpSplits + tid];
    float m = ch.m, s = ch.s;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        strata::ds4::lse_merge(m, s, __shfl_xor_sync(0xffffffffu, m, o), __shfl_xor_sync(0xffffffffu, s, o));
    if (lane == 0) sm[w] = m, ss[w] = s;
    __syncthreads();
    if (tid == 0) {
        strata::ds4::lse_merge(m, s, sm[1], ss[1]);
        lse_sh = m == -INFINITY ? -INFINITY : m + logf(s);
    }
    __syncthreads();
    const float lse = lse_sh;
    strata::ds4::LogprobRow& o = out[t];
    if (tid == 0) {
        const int id = ids[t];
        o.id = id;
        if (id >= 0 && id < V) {
            float lv = __ldg(logits + (size_t) t * ld + id);
            if (softcap_val > 0.0f) lv = softcap_val * tanhf(lv / softcap_val);
            o.lp = lv - lse;
        } else {
            o.lp = __int_as_float(0x7fc00000);
        }
    }
    const int tn = ch.tn;
    int n = 0, hp = 0;
    for (; n < k; ++n) {
        float bv = hp < tn ? ch.tv[hp] : -INFINITY;
        int bi = hp < tn ? ch.ti[hp] : 0x7fffffff;
#pragma unroll
        for (int q = 16; q > 0; q >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, q);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, q);
            if (strata::ds4::lp_before(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (lane == 0) sm[w] = bv, si[w] = bi;
        __syncthreads();
        if (tid == 0) {
            if (strata::ds4::lp_before(sm[1], si[1], bv, bi)) bv = sm[1], bi = si[1];
            wv_sh = bv, wi_sh = bi;
        }
        __syncthreads();
        bv = wv_sh, bi = wi_sh;
        if (bi == 0x7fffffff) break;
        if (tid == 0) o.top[n] = bi, o.top_lp[n] = bv - lse;
        if (hp < tn && ch.ti[hp] == bi) ++hp;
    }
    if (tid == 0) o.n = n;
}

struct Ik2LpScratch {
    int cap = 0;
    int* ids_h = nullptr;
    int* ids_d = nullptr;
    strata::ds4::LogprobRow* out_h = nullptr;
    strata::ds4::LogprobRow* out_d = nullptr;
    Ik2LpChunk* part_d = nullptr;
};

static Ik2LpScratch& ik2_lp_buf(int T) {
    int dev = 0;
    CU(cudaGetDevice(&dev));
    static Ik2LpScratch sc[8];
    Ik2LpScratch& buf = sc[dev & 7];
    if (buf.cap < T) {
        if (buf.ids_h) CU(cudaFreeHost(buf.ids_h));
        if (buf.out_h) CU(cudaFreeHost(buf.out_h));
        if (buf.part_d) CU(cudaFree(buf.part_d));
        const int ncap = std::max(T, kBlockMax * 4);
        CU(cudaHostAlloc(&buf.ids_h, (size_t) ncap * sizeof(int), cudaHostAllocMapped));
        CU(cudaHostGetDevicePointer(&buf.ids_d, buf.ids_h, 0));
        CU(cudaHostAlloc(&buf.out_h, (size_t) ncap * sizeof(strata::ds4::LogprobRow), cudaHostAllocMapped));
        CU(cudaHostGetDevicePointer(&buf.out_d, buf.out_h, 0));
        buf.part_d = dalloc<Ik2LpChunk>((size_t) ncap * kIk2LpSplits);
        buf.cap = ncap;
    }
    return buf;
}

static Ik2LpScratch* ik2_launch_logprobs_gpu(const float* logits_d, int ld, int V, int T,
                                             const int* ids_h, int k, float softcap_val, cudaStream_t stream) {
    if (T <= 0) return nullptr;
    k = std::clamp(k, 0, strata::ds4::kTopLogprobs);
    Ik2LpScratch& buf = ik2_lp_buf(T);
    std::memcpy(buf.ids_h, ids_h, (size_t) T * sizeof(int));
    ik2_logprob_splitv_stage1_kernel<<<dim3(kIk2LpSplits, (unsigned) T), kIk2LpThreads, 0, stream>>>(
        logits_d, ld, V, k, softcap_val, buf.part_d);
    ik2_logprob_splitv_stage2_kernel<<<(unsigned) T, kIk2LpSplits, 0, stream>>>(
        logits_d, ld, V, buf.ids_d, k, softcap_val, buf.part_d, buf.out_d);
    CU(cudaGetLastError());
    return &buf;
}

static void ik2_compute_logprobs_gpu(const float* logits_d, int ld, int V, int T,
                                     const int* ids_h, int k,
                                     strata::ds4::LogprobRow* out_h, cudaStream_t stream,
                                     float softcap_val = 0.0f) {
    Ik2LpScratch* buf = ik2_launch_logprobs_gpu(logits_d, ld, V, T, ids_h, k, softcap_val, stream);
    if (!buf) return;
    CU(cudaStreamSynchronize(stream));
    std::memcpy(out_h, buf->out_h, (size_t) T * sizeof(strata::ds4::LogprobRow));
}

// One speculative step: the anchor (the last chosen token, not run yet) at position P, B - 1 drafts after it, the B
// verified as one window.  next: the tokens chosen after the anchor - the accepted drafts and the target's own next
// token (the last: not run yet, the next step's anchor), cut after a stop token.  The anchor and next but its last
// are then in the cache, the convs' histories taken back to them and the drafter's context written for them.
void spec_step(Model& M, ik2::draft::Drafter* drafter, int anchor, int P, int B, const SampleCfg& sc,
               const std::vector<int>& stops, std::vector<int>& next, int slot = 0,
               int lp_k = -1, std::vector<strata::ds4::LogprobRow>* lp_out = nullptr) {
    const Config& c = M.c;
    static float *raw = nullptr, *anchor_h = nullptr;
    if (!raw) raw = dalloc<float>(c.C), anchor_h = dalloc<float>(c.C);
    embed_row(M, anchor, raw, anchor_h);
    int dr[kBlockMax];
    static const bool pointmass_spec = getenv("IK2_SPEC_POINTMASS") && atoi(getenv("IK2_SPEC_POINTMASS"));
    static const bool couple_spec = !(getenv("IK2_DRAFT_COUPLE") && !atoi(getenv("IK2_DRAFT_COUPLE")));
    static const double couple_t = getenv("IK2_DRAFT_COUPLE_T") ? std::atof(getenv("IK2_DRAFT_COUPLE_T")) : 1.0;
    const bool use_gumbel_couple = (sc.temp > 0) && couple_spec && !pointmass_spec;
    const bool use_dist_spec = (sc.temp > 0) && !couple_spec && !pointmass_spec;
    std::vector<std::vector<std::pair<int, double>>> q_dists;
    if (use_gumbel_couple) {
        ik2::draft::Noise nz;
        nz.salt = sc.salt;
        nz.inv_temp = (float) (1.0 / (sc.temp * couple_t));
        nz.cap = c.logit_cap;
        ik2::draft::propose(drafter, anchor, anchor_h, P, nullptr, c.n_rows, c.n_vocab, dr, B - 1, &nz);
    } else if (use_dist_spec) {
        q_dists.resize((size_t) (B - 1));
        auto pick_fn = [&](int t, const int* idx, const float* val, int cnt) -> int {
            if (cnt <= 0) {
                q_dists[(size_t) t] = {{0, 1.0}};
                return 0;
            }
            std::vector<std::pair<float, int>> dcd((size_t) cnt);
            for (int i = 0; i < cnt; ++i) dcd[(size_t) i] = {val[i], idx[i]};
            q_dists[(size_t) t] = sample_dist(dcd, sc);
            return sample_from(q_dists[(size_t) t], *sc.rng);
        };
        ik2::draft::propose_sample(drafter, anchor, anchor_h, P, nullptr, c.n_rows, c.n_vocab, c.logit_cap,
                                   B - 1, pick_fn, dr);
    } else {
        ik2::draft::propose(drafter, anchor, anchor_h, P, nullptr, c.n_rows, c.n_vocab, dr, B - 1);
    }
    int tk[kBlockMax];
    tk[0] = anchor;
    for (int j = 1; j < B; ++j) tk[j] = dr[j - 1];
    next.clear();
    std::vector<float> lo;
    if (sc.temp <= 0) {
        std::vector<int> g;
        fast_block(M, tk, B, P, OutMode::kArgmax, lo, &g, slot);
        int n = 0;
        while (n < B - 1 && dr[n] == g[n]) ++n;
        for (int j = 0; j < n; ++j) next.push_back(dr[j]);
        next.push_back(g[n]);
    } else {
        // Lossless speculative sampling (0.0 KL):
        //   - When use_gumbel_couple (default): Common Random Numbers Gumbel-Max over exact target distribution
        //     (supports min_p, top_p, top_k, and penalties with 0 inner syncs in drafter CUDA Graph!).
        //   - Fallbacks: Leviathan et al. (2023) residual sampling or point-mass sampling.
        fast_block(M, tk, B, P, OutMode::kCand, lo, nullptr, slot);
        for (int j = 0; j < B; ++j) {
            std::vector<std::pair<float, int>> cd;
            if (!block_cands(M, j, cd)) {
                std::vector<float> row((size_t) c.n_vocab);
                CU(cudaMemcpy(row.data(), dev_work(0).logits + (size_t) j * c.n_rows, (size_t) c.n_vocab * 4,
                              cudaMemcpyDeviceToHost));
                cd.resize(c.n_vocab);
                for (int v = 0; v < c.n_vocab; ++v) cd[v] = {row[v], v};
            }
            const auto dist = sample_dist(cd, sc);
            if (use_gumbel_couple) {
                const int tok = gumbel_pick(dist, sc.salt, P + j + 1);
                next.push_back(tok);
                if (j == B - 1 || tok != dr[j]) break;
                continue;
            }
            if (j == B - 1) {
                next.push_back(sample_from(dist, *sc.rng));
                break;
            }
            double pd = 0.0;
            for (const auto& e : dist)
                if (e.first == dr[j]) {
                    pd = e.second;
                    break;
                }
            if (use_dist_spec) {
                const auto& q = q_dists[(size_t) j];
                double qd = 0.0;
                for (const auto& e : q)
                    if (e.first == dr[j]) {
                        qd = e.second;
                        break;
                    }
                const double acc_p = (qd > 0.0) ? std::min(1.0, pd / qd) : 0.0;
                if (std::uniform_real_distribution<double>(0, 1)(*sc.rng) < acc_p) {
                    next.push_back(dr[j]);
                } else {
                    std::vector<std::pair<int, double>> res;
                    res.reserve(dist.size());
                    for (const auto& pe : dist) {
                        double qv = 0.0;
                        for (const auto& qe : q)
                            if (qe.first == pe.first) {
                                qv = qe.second;
                                break;
                            }
                        const double diff = pe.second - qv;
                        if (diff > 0.0) res.push_back({pe.first, diff});
                    }
                    next.push_back(res.empty() ? sample_from(dist, *sc.rng) : sample_from(res, *sc.rng));
                    break;
                }
            } else {
                if (std::uniform_real_distribution<double>(0, 1)(*sc.rng) < pd) {
                    next.push_back(dr[j]);
                } else {
                    next.push_back(sample_from(dist, *sc.rng, dr[j]));
                    break;
                }
            }
        }
    }
    for (size_t j = 0; j + 1 < next.size(); ++j)
        if (std::find(stops.begin(), stops.end(), next[j]) != stops.end()) {
            next.resize(j + 1);
            break;
        }
    const int m = (int) next.size();
    Ik2LpScratch* lp_buf = nullptr;
    if (lp_k >= 0 && lp_out) {
        lp_buf = ik2_launch_logprobs_gpu(dev_work(0).logits, c.n_rows, c.n_vocab, m, next.data(), lp_k,
                                         sc.temp <= 0 ? c.logit_cap : 0.0f, g_s);
    }
    if (m < B) block_rollback(m, slot);
    ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, m, P);
    ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, m - 1);
    if (lp_buf && lp_out) {
        lp_out->resize((size_t) m);
        CU(cudaStreamSynchronize(g_s));
        std::memcpy(lp_out->data(), lp_buf->out_h, (size_t) m * sizeof(strata::ds4::LogprobRow));
    }
}

void forward(Model& M, const int* tok, int T, int pos0, bool all_logits, OutMode out_mode, const std::string& dump,
             std::vector<float>& logits_out, std::vector<int>* argmax_out, double& t_exp, int slot = 0) {
    k::enable_grouped_tensor_products(allow_short_batch_products());
    const Config& c = M.c;
    const int C = c.C;
    if (g_fast && T == 1 && dump.empty() && !g_prof && !g_rec && !g_trace && g_pop.empty() && g_img.at(pos0) < 0) {
        fast_token(M, tok[0], pos0, out_mode, logits_out, argmax_out, slot);
        return;
    }
    if (out_mode == OutMode::kCand) out_mode = OutMode::kLogits, g_cand.n = -1;   // (this path: the logits)
    use_dev(M.L[0].dev);
    Work* Wp = &dev_work(g_cur);
    ExpertCache* ECp = &dev_cache(g_cur);
#define W (*Wp)
#define EC (*ECp)
    // the embedding rows, normed (pinned host staging, no stream sync needed)
    {
        const size_t rb = (size_t) C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
        for (int t = 0; t < T; ++t)
            k::decode_host(M.embd_type, M.embd + (size_t) tok[t] * rb, C, W.emb_h + (size_t) t * C);
        CU(cudaMemcpyAsync(W.tmp, W.emb_h, (size_t) T * C * 4, cudaMemcpyHostToDevice, g_s));
        k::rms(W.tmp, M.embd_norm, T, C, c.eps, W.h, g_s);
        place_pictures(W.h, T, pos0, C, g_s);
        for (int t = 0; t < T; ++t) W.pos_h[t] = pos0 + t;
        CU(cudaMemcpyAsync(W.pos, W.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, g_s));
    }
    int nb = 0;
    const size_t TC = (size_t) T * C;
    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    auto dump_f = [&](const std::string& name, const float* d, size_t n) {
        if (dump.empty()) return;
        std::vector<float> h(n);
        CU(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
        FILE* f = std::fopen((dump + "/" + name + ".f32").c_str(), "wb");
        if (!f) die("cannot write in " + dump);
        std::fwrite(h.data(), 4, n, f);
        std::fclose(f);
    };

    int nb_pre = 0, n_bank = 0;   // (a looped core: the blocks before it, the states of the pass before's bank)
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = M.V[vis].l;   // (the layer: its weights, its experts in the cache; the state is the visit's)
        Layer& Ly = bind_visit(M, vis, slot);
        if (Ly.dev != g_cur) {   // the next GPU's layers: the stream and the block states go along
            const int from = g_cur;
            Work& F = dev_work(from);
            Work& Tn = dev_work(Ly.dev);
            CU(cudaStreamSynchronize(g_dev[from].s));
            CU(cudaMemcpyPeer(Tn.h, Ly.dev, F.h, from, TC * 4));
            for (int i = 0; i < nb; ++i)
                CU(cudaMemcpyPeer(Tn.blocks + (size_t) i * Tn.blk_ld * C, Ly.dev, F.blocks + (size_t) i * F.blk_ld * C,
                                  from, TC * 4));
            CU(cudaMemcpyPeer(Tn.pos, Ly.dev, F.pos, from, (size_t) T * 4));
            use_dev(Ly.dev);
            Wp = &dev_work(g_cur);
            ECp = &dev_cache(g_cur);
        }
        g_pf.start();
        // A looped core.  Its first pass: the stream it is given is kept.  A later pass starts again from that stream
        // and the blocks before the core, and reads the pass before through messages: that pass's bank is the blocks
        // it added after its first (the first is the kept stream) and its final stream.
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (M.V[vis].pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, TC * 4, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, blk(i), TC * 4, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, W.h, TC * 4, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, TC * 4, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
            }
        }
        if (M.V[vis].pass > 0) {   // the layer's messages: q's, k's, v's, the MoE's
            k::ResStates st{};
            for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * TC;
            // (two queries a launch: the kernel takes at most three; keep msg[3] at fixed W.lp_msg3 when aliased)
            k::attn_res(st, n_bank, Ly.lp_query, 2, T, C, 1e-6f, W.lp_msg, g_s);
            if (W.lp_msg3) {
                k::attn_res(st, n_bank, Ly.lp_query + (size_t) 2 * C, 1, T, C, 1e-6f, W.lp_msg + 2 * TC, g_s);
                k::attn_res(st, n_bank, Ly.lp_query + (size_t) 3 * C, 1, T, C, 1e-6f, W.lp_msg3, g_s);
            } else {
                k::attn_res(st, n_bank, Ly.lp_query + (size_t) 2 * C, 2, T, C, 1e-6f, W.lp_msg + 2 * TC, g_s);
            }
            msg = W.lp_msg;
        }
        // (the drafter's taps: the stream at the start of layers 5, 11, .., 41 - and of a looped model's visits 5, 23
        // and 41, its mtp_config's target_layer_ids)
        if (g_taps && g_taps_active) {
            const int tap = draft_tap(c, l, vis);
            if (tap >= 0)
                CU(cudaMemcpyAsync(g_taps + (size_t) tap * g_taps_ld * C, W.h, TC * 4, cudaMemcpyDeviceToDevice, g_s));
        }
        run_layer_attn(M, Ly, l, T, pos0, W.h, W.pos, nb, 0, W.r, W, msg);
        dump_f("blk." + std::to_string(vis) + ".attn_out", W.r, TC);
        if (l % c.block == 0) ++nb;
        // the MoE
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {   // (its message gates the input before the norm)
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, W.xq, g_s);
                const float* msg3 = W.lp_msg3 ? W.lp_msg3 : msg + (size_t) 3 * TC;
                const k::LoopGate gt{W.xq, msg3, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], W.xq,
                                     {Ly.lp_bf[3][0], Ly.lp_bf[3][1], Ly.lp_bf[3][2]}};
                loop_gates_chunk(W, &gt, 1, T, C, c.rank, 1e-6f);
                k::rms_f16(W.xq, Ly.ffn_norm, T, C, c.eps, W.x16, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm;
                outs.y16[0] = W.x16;
                outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        g_pf.lap(g_pf.attn);
        gemm16(Ly.router16, c.E, C, W.x16, T, W.rlog, c.E);
        const int S = T * c.K;
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        k::route(W.rlog, Ly.probs_b, T, c.E, c.K, c.route_scale, rtop, rw, g_s);
        CU(cudaMemcpyAsync(W.route_h, W.route_d, (size_t) S * 8, cudaMemcpyDeviceToHost, g_s));
        // (Q8_0 experts too with IK2_CPU_Q8=1: the last layers of unsloth's UD-Q4_K_XL)
        const bool lane_q8 = g_cpu_q8 && Ly.ty[0] == k::kQ8_0 && Ly.ty[1] == k::kQ8_0 && Ly.ty[2] == k::kQ8_0;
        const bool cpu_lane = g_pool && g_overlap && !g_prof && T <= 8 &&
                              (lane_q8 || (Ly.ty[0] == k::kNVFP4 && Ly.ty[1] == k::kNVFP4 && Ly.ty[2] == k::kNVFP4));
        double& t_cpu = g_t_cpu_f[lane_q8 ? 1 : 0];
        const double t_up = lane_q8 ? g_t_up * (34.0 / 32.0) / (36.0 / 64.0) : g_t_up;   // (the blocks' bytes a value)
        if (cpu_lane) CU(cudaMemcpyAsync(W.x_h, W.xq, TC * 4, cudaMemcpyDeviceToHost, g_s));
        CU(cudaStreamSynchronize(g_s));
        const int* top = W.route_h;
        const float* w = (const float*) (W.route_h + S);
        pop_count(l, top, S);
        g_pf.lap(g_pf.route);
        if (!dump.empty()) {   // the experts picked, [T][K] int32 (compare with the reference's blk.L.picks)
            FILE* f = std::fopen((dump + "/blk." + std::to_string(vis) + ".picks.i32").c_str(), "wb");
            if (f) std::fwrite(top, 4, (size_t) S, f), std::fclose(f);
        }
        if (g_trace) {
            const int hdr[3] = {l, T, c.K};
            std::fwrite(hdr, 4, 3, g_trace);
            std::fwrite(top, 4, S, g_trace);
        }
        if (g_tp && T == 1 && g_overlap && !g_prof) {   // tensor-parallel experts, one token
            const double te0 = now();
            const int F = c.F, Fd = F / 2, Cd = C / 2;
            CU(cudaEventRecord(g_ep_x, g_dev[0].s));
            const uint8_t* canon[2][16];
            // (1) each GPU: its halves in (hits run first), its half of h for every pick into tp_h (row = the pick)
            for (int d = 1; d >= 0; --d) {
                use_dev(d);
                Work& Wd = dev_work(d);
                ExpertCache& Ed = dev_cache(d);
                const uint64_t tick = ++Ed.tick;
                int ord[16], nhit = 0, nmis = 0, mis[16];
                for (int i = 0; i < S; ++i) {
                    bool missed = false;
                    canon[d][i] = Ed.get(Ly, l, top[i], tick, g_cs, &missed, true, false);
                    if (missed) mis[nmis++] = i;
                    else ord[nhit++] = i;
                }
                for (int j = 0; j < nmis; ++j) ord[nhit + j] = mis[j];
                CU(cudaEventRecord(g_ep_cp[d], g_cs));
                const int ps = Wd.pack_slot;
                Wd.pack_slot = (Wd.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = Wd.pack_h[ps];
                uint8_t* pk_d = Wd.pack_d[ps];
                const uint8_t* blob[16];
                int zeros[16] = {}, orow[16];
                float sgv[16], suv[16];
                for (int j = 0; j < S; ++j) {
                    const int i = ord[j], e = top[i];
                    blob[j] = canon[d][i], orow[j] = i;
                    sgv[j] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                    suv[j] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                }
                std::memcpy(pk, blob, S * sizeof(void*));
                std::memcpy(pk + 512, zeros, S * 4);
                std::memcpy(pk + 768, orow, S * 4);
                std::memcpy(pk + 1024, sgv, S * 4);
                std::memcpy(pk + 1280, suv, S * 4);
                std::memcpy(pk + 1536, canon[d], S * sizeof(void*));
                CU(cudaMemcpyAsync(pk_d, pk, 1600, cudaMemcpyHostToDevice, g_s));
                const auto* pb = (const uint8_t* const*) pk_d;
                const int* ptk = (const int*) (pk_d + 512);
                const int* por = (const int*) (pk_d + 768);
                const float* psg = (const float*) (pk_d + 1024);
                const float* psu = (const float*) (pk_d + 1280);
                if (d == 1) {
                    CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
                    CU(cudaMemcpyPeerAsync(Wd.xq, 1, dev_work(0).xq, 0, (size_t) C * 4, g_s));
                }
                size_t o, b0g;
                tp_part(Ly, d, 0, o, b0g);
                for (int part = 0; part < 2; ++part) {
                    const int p0 = part ? nhit : 0, m = part ? nmis : nhit;
                    if (part) CU(cudaStreamWaitEvent(g_s, g_ep_cp[d], 0));
                    if (!m) continue;
                    k::experts_gate_up_swiglu_rows(pb + p0, ptk + p0, m, Ly.ty[0], Ly.ty[1], b0g, Wd.xq, C, Fd,
                                                   psg + p0, psu + p0, c.gate_cap, c.up_cap, Wd.tp_h + (size_t) d * Fd,
                                                   por + p0, F, g_s);
                }
                CU(cudaEventRecord(g_tp_h[d], g_s));
                Wd.tp_pk = pk_d;
            }
            // (2) each GPU: the other's half of h in, its rows of down; GPU 1's rows to GPU 0, combined there
            for (int d = 1; d >= 0; --d) {
                use_dev(d);
                Work& Wd = dev_work(d);
                const Work& O = dev_work(1 - d);
                CU(cudaStreamWaitEvent(g_s, g_tp_h[1 - d], 0));
                CU(cudaMemcpy2DAsync(Wd.tp_h + (size_t) (1 - d) * Fd, (size_t) F * 2, O.tp_h + (size_t) (1 - d) * Fd,
                                     (size_t) F * 2, (size_t) Fd * 2, S, cudaMemcpyDefault, g_s));
                size_t o, b0g, b1u;
                tp_part(Ly, d, 0, o, b0g);
                tp_part(Ly, d, 1, o, b1u);
                k::experts_down((const uint8_t* const*) (Wd.tp_pk + 1536), S, Ly.ty[2], b0g + b1u, Wd.tp_h, Cd, F,
                                Wd.y32, g_s);
                if (d == 1) {
                    CU(cudaMemcpyPeerAsync(dev_work(0).y32 + (size_t) 8 * C, 0, Wd.y32, 1, (size_t) S * Cd * 4, g_s));
                    CU(cudaEventRecord(g_ep_done, g_s));
                }
            }
            CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
            {
                const int ps = W.pack_slot;
                W.pack_slot = (W.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = W.pack_h[ps];
                uint8_t* pk_d = W.pack_d[ps];
                int id[16];
                float wt[16];
                for (int i = 0; i < S; ++i) {
                    id[i] = i;
                    wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][top[i]]);
                }
                std::memcpy(pk + 768, id, S * 4);
                std::memcpy(pk + 1536, wt, S * 4);
                CU(cudaMemcpyAsync(pk_d + 768, pk + 768, 1024, cudaMemcpyHostToDevice, g_s));
                k::moe_combine_f32(W.y32, (const int*) (pk_d + 768), (const float*) (pk_d + 1536), 1, c.K, Cd, W.tmp,
                                   false, g_s);
                k::moe_combine_f32(W.y32 + (size_t) 8 * C, (const int*) (pk_d + 768), (const float*) (pk_d + 1536), 1,
                                   c.K, Cd, W.tmp + Cd, false, g_s);
            }
            t_exp += now() - te0;
            conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
            k::conv4_res(W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, W.r, W.h, g_s);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        if (g_ep && T == 1 && g_overlap && !g_prof) {
            const double te0 = now();
            const int F = c.F;
            int row_of[16], n_d[2] = {0, 0};
            const uint8_t* blob_d[2][16];
            float sg_d[2][16], su_d[2][16];
            int dev_of[16];
            for (int i = 0; i < S; ++i) dev_of[i] = ep_owner(l, top[i]);
            // GPU 1 first (it has the farther to go): x over, its picks (hits first, then the copied ones), y back
            CU(cudaEventRecord(g_ep_x, g_dev[0].s));
            for (int d = 1; d >= 0; --d) {
                use_dev(d);
                Work& Wd = dev_work(d);
                ExpertCache& Ed = dev_cache(d);
                const uint64_t tick = ++Ed.tick;
                int hit[16], mis[16], nhit = 0, nmis = 0;
                const uint8_t* where[16];
                for (int i = 0; i < S; ++i) {
                    if (dev_of[i] != d) continue;
                    bool missed = false;
                    where[i] = Ed.get(Ly, l, top[i], tick, g_cs, &missed, true, false);
                    (missed ? mis[nmis++] : hit[nhit++]) = i;
                }
                CU(cudaEventRecord(g_ep_cp[d], g_cs));
                int n = 0;
                for (int pass = 0; pass < 2; ++pass)
                    for (int j = 0; j < (pass ? nmis : nhit); ++j) {
                        const int i = pass ? mis[j] : hit[j], e = top[i];
                        blob_d[d][n] = where[i];
                        sg_d[d][n] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                        su_d[d][n] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                        row_of[i] = n++;
                    }
                n_d[d] = n;
                if (d == 1) CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
                if (!n) continue;
                const int ps = Wd.pack_slot;
                Wd.pack_slot = (Wd.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = Wd.pack_h[ps];
                uint8_t* pk_d = Wd.pack_d[ps];
                const int zeros[16] = {};
                std::memcpy(pk, blob_d[d], n * sizeof(void*));
                std::memcpy(pk + 512, zeros, n * 4);
                std::memcpy(pk + 1024, sg_d[d], n * 4);
                std::memcpy(pk + 1280, su_d[d], n * 4);
                CU(cudaMemcpyAsync(pk_d, pk, 1536, cudaMemcpyHostToDevice, g_s));
                const auto* pb = (const uint8_t* const*) pk_d;
                const int* ptk = (const int*) (pk_d + 512);
                const float* psg = (const float*) (pk_d + 1024);
                const float* psu = (const float*) (pk_d + 1280);
                if (d == 1) CU(cudaMemcpyPeerAsync(Wd.xq, 1, dev_work(0).xq, 0, (size_t) C * 4, g_s));
                for (int part = 0; part < 2; ++part) {
                    const int p0 = part ? nhit : 0, m = part ? nmis : nhit;
                    if (part) CU(cudaStreamWaitEvent(g_s, g_ep_cp[d], 0));
                    if (!m) continue;
                    k::experts_gate_up_swiglu(pb + p0, ptk + p0, m, Ly.ty[0], Ly.ty[1], Ly.eb[0], Wd.xq, C, F, psg + p0,
                                              psu + p0, c.gate_cap, c.up_cap, Wd.h16 + (size_t) p0 * F, g_s);
                    k::experts_down(pb + p0, m, Ly.ty[2], Ly.eb[0] + Ly.eb[1], Wd.h16 + (size_t) p0 * F, C, F,
                                    Wd.y32 + (size_t) p0 * C, g_s);
                }
                if (d == 1) {
                    CU(cudaMemcpyPeerAsync(dev_work(0).y32 + (size_t) 8 * C, 0, Wd.y32, 1, (size_t) n * C * 4, g_s));
                    CU(cudaEventRecord(g_ep_done, g_s));
                }
            }
            // on GPU 0 (current): the combine over both GPUs' rows (GPU 1's from row 8)
            if (n_d[1]) CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
            {
                const int ps = W.pack_slot;
                W.pack_slot = (W.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = W.pack_h[ps];
                uint8_t* pk_d = W.pack_d[ps];
                int id[16];
                float wt[16];
                for (int i = 0; i < S; ++i) {
                    id[i] = (dev_of[i] ? 8 : 0) + row_of[i];
                    wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][top[i]]);
                }
                std::memcpy(pk + 768, id, S * 4);
                std::memcpy(pk + 1536, wt, S * 4);
                CU(cudaMemcpyAsync(pk_d + 768, pk + 768, 1024, cudaMemcpyHostToDevice, g_s));
                k::moe_combine_f32(W.y32, (const int*) (pk_d + 768), (const float*) (pk_d + 1536), T, c.K, C, W.tmp,
                                   false, g_s);
            }
            t_exp += now() - te0;
            conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
            k::conv4_res(W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, W.r, W.h, g_s);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        if (g_fast && T > 1 && S <= W.rg_slots && !Ly.tab_h.empty()) {
            // Every expert in VRAM and a prompt of a few tokens (a chat turn): the experts straight over their
            // blocks, an expert's blocks read once for up to kGroupMax of the tokens that picked it.  (The GEMM path
            // below decodes a whole expert to FP16 for the two or three tokens it has: a 47-token prompt took 0.34 s.)
            const double te0 = now();
            const int GM = W.rg_groups;
            const size_t o_n = (size_t) GM * 8, o_tok = o_n + (size_t) GM * 4, o_row = o_tok + (size_t) GM * k::kGroupMax * 4,
                         o_sg = o_row + (size_t) GM * k::kGroupMax * 4, o_su = o_sg + (size_t) W.rg_slots * 4,
                         o_wt = o_su + (size_t) W.rg_slots * 4, o_id = o_wt + (size_t) W.rg_slots * 4;
            auto** gb = (const uint8_t**) W.rg_h;
            int *gn = (int*) (W.rg_h + o_n), *gtok = (int*) (W.rg_h + o_tok), *grow = (int*) (W.rg_h + o_row);
            float *sg = (float*) (W.rg_h + o_sg), *su = (float*) (W.rg_h + o_su), *wt = (float*) (W.rg_h + o_wt);
            int* id = (int*) (W.rg_h + o_id);
            if (++W.stamp == 0) {
                std::fill(W.seen_stamp.begin(), W.seen_stamp.end(), 0);
                std::fill(W.gi_stamp.begin(), W.gi_stamp.end(), 0);
                W.stamp = 1;
            }
            const uint32_t stp = W.stamp;
            int G = 0;
            for (int i = 0; i < S; ++i) {   // slot i (token i / K, one of its picks): row i of h16 and y32
                const int e = top[i];
                int g = W.gi_stamp[e] == stp ? W.gi_idx[e] : -1;
                if (g < 0 || gn[g] == k::kGroupMax) {   // the expert's first group, or its next
                    g = G++;
                    W.gi_stamp[e] = stp, W.gi_idx[e] = g;
                    gb[g] = Ly.tab_h[e], gn[g] = 0;
                }
                gtok[(size_t) g * k::kGroupMax + gn[g]] = i / c.K;
                grow[(size_t) g * k::kGroupMax + gn[g]] = i;
                ++gn[g];
                sg[i] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                su[i] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][e]);
                id[i] = i;
            }
            // (the stream was synchronised after the routing: the copy of the last layer's tables is done)
            CU(cudaMemcpyAsync(W.rg_d, W.rg_h, W.rg_bytes, cudaMemcpyHostToDevice, g_s));
            k::experts_gate_up_swiglu_g((const uint8_t* const*)W.rg_d, (const int*)(W.rg_d + o_n),
                                        (const int*)(W.rg_d + o_tok), (const int*)(W.rg_d + o_row), G, Ly.ty[0],
                                        Ly.ty[1], Ly.eb[0], W.xq, C, c.F, (const float*)(W.rg_d + o_sg),
                                        (const float*)(W.rg_d + o_su), c.gate_cap, c.up_cap, W.h16, g_s, W.x16);
            k::experts_down_g((const uint8_t* const*) W.rg_d, (const int*) (W.rg_d + o_n), (const int*) (W.rg_d + o_row),
                              G, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32, g_s);
            k::moe_combine_f32(W.y32, (const int*) (W.rg_d + o_id), (const float*) (W.rg_d + o_wt), T, c.K, C, W.tmp,
                               false, g_s);
            g_pf.lap(g_pf.experts);
            t_exp += now() - te0;
            conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
            k::conv4_res(W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, W.r, W.h, g_s);
            g_pf.lap(g_pf.rest);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        if (g_mv && S <= 64) {
            const double te0 = now();
            // the token path: each slot (token t's pick i) its expert's blob straight from the cache
            // The slots already in VRAM first, then the ones copied in now: the first group's experts run while the
            // second's blocks are on their way (the copies on a stream of their own).
            const uint8_t* blob[64];
            int tk[64], id[64];
            float sg[64], su[64], wt[64];
            const uint64_t tick = ++EC.tick;
            const cudaStream_t cst = g_overlap && !g_prof ? g_cs : g_s;
            const uint8_t* where[64];
            char late[64] = {};
            int slot_of[64];
            if (++W.stamp == 0) {
                std::fill(W.seen_stamp.begin(), W.seen_stamp.end(), 0);
                std::fill(W.gi_stamp.begin(), W.gi_stamp.end(), 0);
                W.stamp = 1;
            }
            const uint32_t stp = W.stamp;
            lazy_poll();
            double acc_up = 0, acc_cpu = 0;
            int urgent[64], lazy[64];
            int n_urgent = 0, n_lazy = 0;
            for (int i = 0; i < S; ++i) {
                const int e = top[i];
                if (W.seen_stamp[e] == stp) {   // a second token of this call on an expert missing in it
                    late[i] = W.seen_late[e];
                    where[i] = EC.has(l, e) ? EC.get(Ly, l, e, tick, cst, nullptr, false, false) : nullptr;
                    slot_of[i] = where[i] ? EC.last_handle : -1;
                    continue;
                }
                if (EC.has(l, e)) {
                    where[i] = EC.get(Ly, l, e, tick, cst, nullptr, false, false);
                    slot_of[i] = EC.last_handle;
                    if (EC.slot_sseq(EC.last_handle) > g_seq_done) {   // still arriving from a lazy copy
                        // (IK2_LAZY_CPU=1: the CPU computes it from host memory instead of the GPU waiting)
                        if (cpu_lane && g_lazy_cpu) late[i] = 2, acc_cpu += t_cpu;
                        else late[i] = 1;
                    }
                    continue;
                }
                // a miss: the CPU's or the link's, whichever is free first
                if (cpu_lane && acc_cpu + t_cpu <= acc_up + t_up) {
                    late[i] = 2, acc_cpu += t_cpu;
                    // (IK2_LAZY_MAX / IK2_LAZY_PER: at most that many lazy batches in flight and copies a call, so
                    //  a narrow link is not queued up with them; past either the expert is only computed)
                    const bool lazy_ok = g_cpu_lazy && (g_lazy_max <= 0 || (int) (g_seq_next - 1 - g_seq_done) < g_lazy_max) &&
                                         (g_lazy_per <= 0 || n_lazy < g_lazy_per);
                    if (lazy_ok) {   // a slot for its blocks, copied in afterwards
                        where[i] = EC.get(Ly, l, e, tick, cst, nullptr, false, false);
                        slot_of[i] = EC.last_handle;
                        lazy[n_lazy++] = i;
                    } else {            // no slot taken: nothing in VRAM is evicted for it
                        ++EC.misses;
                        where[i] = nullptr, slot_of[i] = -1;
                    }
                } else {
                    late[i] = 1, acc_up += t_up;
                    where[i] = EC.get(Ly, l, e, tick, cst, nullptr, false, false);
                    slot_of[i] = EC.last_handle;
                    urgent[n_urgent++] = i;
                }
                W.seen_stamp[e] = stp;
                W.seen_late[e] = late[i];
            }
            int nh = 0, nw = 0;
            for (int i = 0; i < S; ++i) nh += late[i] == 0, nw += late[i] == 1;
            for (int ui = 0; ui < n_urgent; ++ui) {
                const int i = urgent[ui];
                EC.copy_in(Ly, top[i], (uint8_t*) where[i], cst);
            }
            if (nw && cst != g_s) CU(cudaEventRecord(g_ev, g_cs));
            if (n_lazy > 0) {
                const uint64_t seq = g_seq_next++;
                if (seq > g_seq_done + kRing - 1) {   // the ring's entry is still an unfinished batch's
                    CU(cudaStreamSynchronize(g_cs));
                    if (g_ls) CU(cudaStreamSynchronize(g_ls));
                    g_seq_done = seq - 1;
                }
                const cudaStream_t lst = g_ls ? g_ls : g_cs;   // (IK2_LAZY_STREAM=1: a stream of their own)
                for (int li = 0; li < n_lazy; ++li) {
                    const int i = lazy[li];
                    EC.copy_in(Ly, top[i], (uint8_t*) where[i], lst);
                    EC.slot_sseq(slot_of[i]) = seq;
                }
                CU(cudaEventRecord(g_ring[seq % kRing], lst));
            }
            const int ps = W.pack_slot;
            W.pack_slot = (W.pack_slot + 1) % Work::kPackRing;
            uint8_t* pk = W.pack_h[ps];
            uint8_t* pk_d = W.pack_d[ps];
            float* yh = W.y_h[ps];
            int ph = 0, pm = nh, pc = nh + nw;
            ik2::cpu::ExpertJob jobs[64];
            const int n_jobs = S - nh - nw;
            const double tc0 = now();
            for (int i = 0; i < S; ++i) {
                const int e = top[i], p = late[i] == 2 ? pc++ : late[i] ? pm++ : ph++;
                blob[p] = where[i];
                tk[p] = i / c.K;
                id[i] = p;
                sg[p] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                su[p] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][e]);
                if (late[i] == 2) {
                    auto& J = jobs[p - nh - nw];
                    J.gate = Ly.host[0] + (size_t) e * Ly.stride[0];
                    J.up = Ly.host[1] + (size_t) e * Ly.stride[1];
                    J.down = Ly.host[2] + (size_t) e * Ly.stride[2];
                    J.x = W.x_h + (size_t) (i / c.K) * C;
                    J.sg = sg[p], J.su = su[p];
                    J.q8 = lane_q8;
                    J.y = yh + (size_t) (p - nh - nw) * C;
                    ik2::cpu::post_expert(*g_pool, &J, C, c.F, c.gate_cap, c.up_cap);
                }
            }
            g_n_cpu += n_jobs, g_n_wait += nw;
            // the groups: a part's (0: in VRAM, 1: waited for) slots by expert, each expert's blocks read once
            int ng[2] = {0, 0};
            const uint8_t* gb[64];
            int gn[64];
            int gtok[64 * k::kGroupMax];
            int grow[64 * k::kGroupMax];
            int G = 0;
            for (int part = 0; part < 2; ++part) {
                if (++W.stamp == 0) {
                    std::fill(W.seen_stamp.begin(), W.seen_stamp.end(), 0);
                    std::fill(W.gi_stamp.begin(), W.gi_stamp.end(), 0);
                    W.stamp = 1;
                }
                const uint32_t gstp = W.stamp;
                for (int i = 0; i < S; ++i) {
                    if (late[i] != part) continue;
                    const int e = top[i];
                    int g;
                    if (W.gi_stamp[e] != gstp) {
                        W.gi_stamp[e] = gstp;
                        g = G++;
                        W.gi_idx[e] = g;
                        gb[g] = where[i];
                        gn[g] = 0;
                        ++ng[part];
                    } else {
                        g = W.gi_idx[e];
                    }
                    gtok[(size_t) g * k::kGroupMax + gn[g]] = i / c.K;
                    grow[(size_t) g * k::kGroupMax + gn[g]] = id[i];
                    ++gn[g];
                }
            }
            g_pf.lap(g_pf.upload);
            // one copy of the tables from pinned memory: [64] pointers, then tok, inv, sg, su, wt [64] each
            std::memcpy(pk, blob, S * sizeof(void*));
            std::memcpy(pk + 512, tk, S * 4);
            std::memcpy(pk + 768, id, S * 4);
            std::memcpy(pk + 1024, sg, S * 4);
            std::memcpy(pk + 1280, su, S * 4);
            std::memcpy(pk + 1536, wt, S * 4);
            // ... and the groups: [64] pointers, n [64], tok [64][8], row [64][8]
            std::memcpy(pk + 1792, gb, G * sizeof(void*));
            std::memcpy(pk + 2304, gn, G * 4);
            std::memcpy(pk + 2560, gtok, (size_t) G * k::kGroupMax * 4);
            std::memcpy(pk + 4608, grow, (size_t) G * k::kGroupMax * 4);
            CU(cudaMemcpyAsync(pk_d, pk, 6656, cudaMemcpyHostToDevice, g_s));
            const auto* pgb = (const uint8_t* const*) (pk_d + 1792);
            const int* pgn = (const int*) (pk_d + 2304);
            const int* pgt = (const int*) (pk_d + 2560);
            const int* pgr = (const int*) (pk_d + 4608);
            const auto* pb = (const uint8_t* const*) pk_d;
            const int* ptk = (const int*) (pk_d + 512);
            const int* pid = (const int*) (pk_d + 768);
            const float* psg = (const float*) (pk_d + 1024);
            const float* psu = (const float*) (pk_d + 1280);
            const float* pwt = (const float*) (pk_d + 1536);
            const int F = c.F;
            // (one token: its NVFP4 experts on the tensor cores, as the resident path runs them; IK2_EXPERT_MMA=0: no)
            static const int exp_mma_c = getenv("IK2_EXPERT_MMA") ? atoi(getenv("IK2_EXPERT_MMA")) : 1;
            const bool tc = exp_mma_c && T == 1 && nh + nw > 0 && k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, F);
            if (tc) k::to_f16_limbs(W.xq, C, (uint16_t*) W.gu32, g_s);
            for (int part = 0; part < 2; ++part) {
                const int p0 = part ? nh : 0, n = part ? nw : nh;
                if (part && cst != g_s) CU(cudaStreamWaitEvent(g_s, g_ev, 0));
                if (!n) continue;
                if (tc) {
                    k::experts_gate_up_swiglu_mma(pb + p0, n, Ly.eb[0], (const uint16_t*) W.gu32, C, F, psg + p0,
                                                  psu + p0, c.gate_cap, c.up_cap, W.h16 + (size_t) p0 * F, g_s);
                    k::experts_down_mma(pb + p0, n, Ly.eb[0] + Ly.eb[1], W.h16 + (size_t) p0 * F, C, F,
                                        W.y32 + (size_t) p0 * C, g_s);
                    continue;
                }
                if (g_group && g_group_exp && T > 1) {
                    const int g0 = part ? ng[0] : 0, gc = ng[part];
                    k::experts_gate_up_swiglu_g(pgb + g0, pgn + g0, pgt + (size_t) g0 * k::kGroupMax,
                                                pgr + (size_t) g0 * k::kGroupMax, gc, Ly.ty[0], Ly.ty[1], Ly.eb[0],
                                                W.xq, C, F, psg, psu, c.gate_cap, c.up_cap, W.h16, g_s);
                    k::experts_down_g(pgb + g0, pgn + g0, pgr + (size_t) g0 * k::kGroupMax, gc, Ly.ty[2],
                                      Ly.eb[0] + Ly.eb[1], W.h16, C, F, W.y32, g_s);
                    continue;
                }
                k::experts_gate_up_swiglu(pb + p0, ptk + p0, n, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq, C, F, psg + p0,
                                          psu + p0, c.gate_cap, c.up_cap, W.h16 + (size_t) p0 * F, g_s);
                k::experts_down(pb + p0, n, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16 + (size_t) p0 * F, C, F,
                                W.y32 + (size_t) p0 * C, g_s);
            }
            if (n_jobs > 0) {
                g_pool->wait();
                g_cpu_busy += now() - tc0, ++g_cpu_batches;
                t_cpu = 0.9 * t_cpu + 0.1 * (now() - tc0) / n_jobs;
                CU(cudaMemcpyAsync(W.y32 + (size_t) (nh + nw) * C, yh, (size_t) n_jobs * C * 4, cudaMemcpyHostToDevice,
                                   g_s));
            }
            k::moe_combine_f32(W.y32, pid, pwt, T, c.K, C, W.tmp, false, g_s);
            g_pf.lap(g_pf.experts);
            t_exp += now() - te0;
            conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
            k::conv4_res(W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, W.r, W.h, g_s);
            g_pf.lap(g_pf.rest);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        run_prefill_moe(M, Ly, l, T, W.x16, top, w, W.r, W.h, W, EC, t_exp);
        g_pf.lap(g_pf.rest);
        dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
    }
    run_head(M, T, all_logits, out_mode, nb, W.h, W, logits_out, argmax_out);
#undef W
#undef EC
}

// Layer-major super-chunk prefill (single GPU, no dump, no drafter):
// A long prompt in fewer passes: the prefill scratch for a pass of T tokens (~256 KB a token) is lent by the expert
// cache (ExpertCache::lend), which a long prefill streams through anyway, and given back afterwards - so the passes
// can be as long as the cache allows without the decode's cache being smaller (IK2_BORROW=0: off).
struct BigScratch {
    int pool = -1, T_sup = 0;
    size_t blk_ld = 0;
    float *h = nullptr, *r = nullptr, *tmp = nullptr, *blocks = nullptr, *gu32 = nullptr, *qkv = nullptr,
          *y32 = nullptr, *sg = nullptr, *su = nullptr, *wt = nullptr, *wtr = nullptr, *rlog = nullptr;
    uint16_t *xq16_sup = nullptr, *ex16 = nullptr, *h16 = nullptr;
    int *pos = nullptr, *route_d = nullptr, *gidx = nullptr, *inv = nullptr;
    float* lg = nullptr;
    uint16_t* lg16 = nullptr;
    size_t lg_cap = 0;
};
// the scratch of a T-token pass, carved from base (or only its size, base null)
size_t big_carve(const Config& c, int T, size_t gu32_have, size_t lg_want, size_t lg_have, Work* W, uint8_t* base) {
    const size_t C = c.C, F = c.F, S = (size_t) T * c.K, nblk = c.n_layer / c.block + 1;
    const size_t Tr = std::max<size_t>(64, T);
    size_t off = 0;
    auto take = [&](size_t bytes) {
        uint8_t* p = base ? base + off : nullptr;
        off += (bytes + 255) / 256 * 256;
        return p;
    };
    float* h = (float*) take(T * C * 4);
    float* r = (float*) take(T * C * 4);
    float* tmp = (float*) take(T * C * 4);
    float* blocks = (float*) take(nblk * T * C * 4);
    uint16_t* xq = (uint16_t*) take(T * C * 2);
    int* pos = (int*) take((size_t) T * 4);
    float* rlog = (float*) take((size_t) T * c.E * 4);
    int* route = (int*) take(S * 8);
    uint16_t* ex16 = (uint16_t*) take(T * C * 2);
    uint16_t* h16 = (uint16_t*) take(Tr * F * 2);
    const bool new_gu = (size_t) T * 2 * F * 4 > gu32_have;
    float* gu32 = new_gu ? (float*) take((size_t) T * 2 * F * 4) : nullptr;
    float* y32 = (float*) take(Tr * C * 4);
    float* sg = (float*) take(S * 4);
    float* su = (float*) take(S * 4);
    float* wt = (float*) take(S * 4);
    float* wtr = (float*) take(S * 4);
    int* gidx = (int*) take(S * 4);
    int* inv = (int*) take(S * 4);
    // the attention's logits and probabilities, room for kAttnRows queries at the prompt's end (lg_want of each)
    const bool new_lg = lg_want > lg_have;
    float* lg = new_lg ? (float*) take(lg_want * 4) : nullptr;
    uint16_t* lg16 = new_lg ? (uint16_t*) take(lg_want * 2) : nullptr;
    if (W && base) {
        W->h = h, W->r = r, W->tmp = tmp, W->blocks = blocks, W->xq16_sup = xq, W->pos = pos, W->rlog = rlog;
        W->route_d = route, W->ex16 = ex16, W->h16 = h16, W->y32 = y32;
        W->sg = sg, W->su = su, W->wt = wt, W->wtr = wtr, W->gidx = gidx, W->inv = inv;
        if (new_gu) W->gu32 = gu32, W->qkv = gu32, W->lg16 = (uint16_t*) gu32;
        if (new_lg) W->lg = lg, W->lg16 = lg16, W->lg_cap = lg_want;
        W->blk_ld = (size_t) T;
        W->T_sup = T;
    }
    return off;
}
// Tokens a pass for a prompt of n new tokens: W.T_sup, or more with a lent scratch (then big_end gives it back).
int big_begin(const Model& M, Work& W, ExpertCache& EC, int n, int ctx_end, BigScratch& bs) {
    bs.pool = -1;
    if (W.T_sup <= 0 || dual() || (getenv("IK2_BORROW") && !std::atoi(getenv("IK2_BORROW")))) return W.T_sup;
    const Config& c = M.c;
    // the attention's scratch for 256 queries against the whole context: few, large GEMMs (the default ~400 MB left
    // room for only ~20 queries a step at 100k tokens) - also lent for a short prompt at the end of a long context
    const size_t lg_want = (g_flash && !g_kv_fp8 && c.D == 128) ? 0 : (size_t) c.H * 256 * (size_t) ctx_end;
    const bool long_ctx = lg_want > W.lg_cap;
    if (n <= W.T_sup && !long_ctx) return W.T_sup;
    int p = -1;
    size_t most = 0;
    for (size_t i = 0; i < EC.pools.size(); ++i) {
        const size_t b = (size_t) EC.pools[i].n_active * EC.pools[i].slot_bytes;
        if (b > most) most = b, p = (int) i;
    }
    if (p < 0) return W.T_sup;
    const auto& P = EC.pools[p];
    const int k_max = P.n_active - (2 * c.E + 80);   // (prefetch_layer still needs two layers' slots)
    if (k_max <= 0) return W.T_sup;
    const size_t avail = (size_t) k_max * P.slot_bytes;
    const size_t lg_bytes = long_ctx ? (lg_want * 4 + 255) / 256 * 256 + lg_want * 2 + 256 : 0;
    if (lg_bytes >= avail) return W.T_sup;
    int T = W.T_sup;
    if (n > W.T_sup) {
        const size_t per_tok = big_carve(c, 1 << 14, W.gu32_bytes, 0, 0, nullptr, nullptr) >> 14;
        const int T_cap = (int) std::min<size_t>((size_t) W.T_host, (avail - lg_bytes) / (per_tok + 1));
        if (T_cap > W.T_sup) {
            const int passes = (n + T_cap - 1) / T_cap;
            T = (n + passes - 1) / passes;
            while (T > W.T_sup && big_carve(c, T, W.gu32_bytes, lg_want, W.lg_cap, nullptr, nullptr) > avail) T -= 256;
            if (T < W.T_sup) T = W.T_sup;
        }
    }
    if (T == W.T_sup && !long_ctx) return W.T_sup;
    const size_t bytes = T > W.T_sup ? big_carve(c, T, W.gu32_bytes, lg_want, W.lg_cap, nullptr, nullptr) : lg_bytes;
    const int k = (int) ((bytes + P.slot_bytes - 1) / P.slot_bytes);
    CU(cudaStreamSynchronize(g_cs));
    if (g_ls) CU(cudaStreamSynchronize(g_ls));
    CU(cudaStreamSynchronize(g_s));
    g_seq_done = g_seq_next - 1;
    uint8_t* base = EC.lend(p, k);
    if (!base) return W.T_sup;
    bs.h = W.h, bs.r = W.r, bs.tmp = W.tmp, bs.blocks = W.blocks, bs.gu32 = W.gu32, bs.qkv = W.qkv, bs.y32 = W.y32;
    bs.sg = W.sg, bs.su = W.su, bs.wt = W.wt, bs.wtr = W.wtr, bs.rlog = W.rlog, bs.xq16_sup = W.xq16_sup;
    bs.ex16 = W.ex16, bs.h16 = W.h16, bs.pos = W.pos, bs.route_d = W.route_d, bs.gidx = W.gidx, bs.inv = W.inv;
    bs.blk_ld = W.blk_ld, bs.T_sup = W.T_sup;
    bs.lg = W.lg, bs.lg16 = W.lg16, bs.lg_cap = W.lg_cap;
    if (T > W.T_sup) {
        big_carve(c, T, W.gu32_bytes, lg_want, W.lg_cap, &W, base);
    } else {   // only the attention's scratch
        W.lg = (float*) base;
        W.lg16 = (uint16_t*) (base + (lg_want * 4 + 255) / 256 * 256);
        W.lg_cap = lg_want;
    }
    bs.pool = p;
    return T;
}
void big_end(Work& W, ExpertCache& EC, BigScratch& bs) {
    if (bs.pool < 0) return;
    CU(cudaStreamSynchronize(g_cs));
    CU(cudaStreamSynchronize(g_s));
    W.h = bs.h, W.r = bs.r, W.tmp = bs.tmp, W.blocks = bs.blocks, W.gu32 = bs.gu32, W.qkv = bs.qkv, W.y32 = bs.y32;
    W.sg = bs.sg, W.su = bs.su, W.wt = bs.wt, W.wtr = bs.wtr, W.rlog = bs.rlog, W.xq16_sup = bs.xq16_sup;
    W.ex16 = bs.ex16, W.h16 = bs.h16, W.pos = bs.pos, W.route_d = bs.route_d, W.gidx = bs.gidx, W.inv = bs.inv;
    W.blk_ld = bs.blk_ld, W.T_sup = bs.T_sup;
    W.lg = bs.lg, W.lg16 = bs.lg16, W.lg_cap = bs.lg_cap;
    EC.give_back(bs.pool);
    bs.pool = -1;
}

// Sweeps each layer once across up to W.T_sup tokens (sub-chunked attention for KV/attention scratch, then one combined MoE pass).
void forward_prefill_sup(Model& M, const int* tok, int T, int pos0, int sub_chunk, OutMode out_mode,
                         std::vector<float>& logits_out, std::vector<int>* argmax_out, double& t_exp, int slot = 0) {
    const Config& c = M.c;
    const int C = c.C;
    use_dev(M.L[0].dev);
    Work& W = dev_work(g_cur);
    ExpertCache& EC = dev_cache(g_cur);

    // Embed and norm all T tokens in sub-chunks of <= W.Tm
    {
        const size_t rb = (size_t) C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
        for (int off = 0; off < T; off += W.Tm) {
            const int ts = std::min(W.Tm, T - off);
            for (int t = 0; t < ts; ++t)
                k::decode_host(M.embd_type, M.embd + (size_t) tok[off + t] * rb, C, W.emb_h + (size_t) t * C);
            CU(cudaMemcpyAsync(W.tmp, W.emb_h, (size_t) ts * C * 4, cudaMemcpyHostToDevice, g_s));
            k::rms(W.tmp, M.embd_norm, ts, C, c.eps, W.h + (size_t) off * C, g_s);
            place_pictures(W.h + (size_t) off * C, ts, pos0 + off, C, g_s);
            if (off + ts < T) CU(cudaStreamSynchronize(g_s));   // (W.emb_h reused on next iteration)
        }
        for (int t = 0; t < T; ++t) W.pos_h[t] = pos0 + t;
        CU(cudaMemcpyAsync(W.pos, W.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, g_s));
    }

    // (enough tokens that a layer uses most of its experts; below, the misses copied after the routing cost less than
    // prefetching experts that turn out unused - a 119-token turn took 3.4 s with 2E, 1.9 s without)
    const bool pf = (size_t) T * c.K >= (size_t) 8 * c.E;
    EC.scan = pf && !(getenv("IK2_SCAN") && !std::atoi(getenv("IK2_SCAN")));
    if (dual()) dev_cache(1).scan = EC.scan;
    // (under EP each GPU prefetches the experts it owns, by GPU 0's picks so far)
    // One layer ahead: two or three layers in flight cost more than they hide - their slots squeeze the cache (2x RTX
    // PRO 6000, a 21.8k prompt: copies 244 -> 328 GiB, 8.05 -> 9.73 s); the next layer's prefetch issued before this
    // layer's routing round trip instead of after its experts are queued was slower too
    const int depth = 1;
    auto prefetch = [&](int ll, int ahead) {
        if (!dual()) {
            prefetch_layer(M, ll, W, EC, T, nullptr, -1, ahead);
            return;
        }
        use_dev(1);
        prefetch_layer(M, ll, dev_work(1), dev_cache(1), T, &W, g_tp ? -1 : 1, ahead);
        use_dev(0);
        prefetch_layer(M, ll, W, EC, T, nullptr, g_tp ? -1 : 0, ahead);
    };
    if (pf)
        for (int ll = 0; ll < depth; ++ll) prefetch(ll, ll + 1);
    int nb = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {   // (no loop here: a looped model's prompts go through forward())
        const int l = M.V[vis].l;
        Layer& Ly = bind_visit(M, vis, slot);
        g_pf.start();
        for (int off = 0; off < T; off += sub_chunk) {
            const int ts = std::min(sub_chunk, T - off);
            run_layer_attn(M, Ly, l, ts, pos0 + off, W.h + (size_t) off * C, W.pos + off, nb, off,
                           W.r + (size_t) off * C, W);
        }
        if (l % c.block == 0) ++nb;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = W.blocks + (size_t) i * W.blk_ld * C;
            st.st[nb] = W.r;
            k::RmsOuts outs{};
            outs.w[0] = Ly.ffn_norm;
            outs.y16[0] = W.xq16_sup;
            k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
        }
        g_pf.lap(g_pf.attn);
        gemm16(Ly.router16, c.E, C, W.xq16_sup, T, W.rlog, c.E);
        const int S = T * c.K;
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        k::route(W.rlog, Ly.probs_b, T, c.E, c.K, c.route_scale, rtop, rw, g_s);
        CU(cudaMemcpyAsync(W.route_h, W.route_d, (size_t) S * 8, cudaMemcpyDeviceToHost, g_s));
        CU(cudaStreamSynchronize(g_s));
        const int* top_h = W.route_h;
        const float* w_h = (const float*) (W.route_h + S);
        pop_count(l, top_h, S);
        g_pf.lap(g_pf.route);
        if (g_trace) {
            const int hdr[3] = {l, T, c.K};
            std::fwrite(hdr, 4, 3, g_trace);
            std::fwrite(top_h, 4, S, g_trace);
        }
        run_prefill_moe(M, Ly, l, T, W.xq16_sup, top_h, w_h, W.r, W.h, W, EC, t_exp);
        if (pf) prefetch(l + depth, depth);
        g_pf.lap(g_pf.rest);
    }
    EC.scan = false;
    if (dual()) dev_cache(1).scan = false;

    if (out_mode != OutMode::kNone) {
        g_pf.start();
        const int last = T - 1;
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = W.blocks + ((size_t) i * W.blk_ld + last) * C;
        st.st[nb] = W.h + (size_t) last * C;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm;
        outs.y16[0] = W.x16;
        outs.y32[0] = g_dense_q8 ? W.xq : nullptr;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, 1, C, 1e-6f, c.eps, outs, g_s);
        matmul(M.out_w, W.xq, W.x16, 1, W.logits, c.n_rows);
        if (out_mode == OutMode::kArgmax) {
            argmax_out->resize(1);
            k::argmax_sum(W.logits, nullptr, nullptr, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, 4, cudaMemcpyDeviceToHost, g_s));
            CU(cudaStreamSynchronize(g_s));
            (*argmax_out)[0] = W.argmax_h[0];
        } else {
            k::softcap(W.logits, (size_t) c.n_rows, c.logit_cap, g_s);
            const size_t at = logits_out.size();
            logits_out.resize(at + (size_t) c.n_vocab);
            CU(cudaMemcpyAsync(logits_out.data() + at, W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
            CU(cudaStreamSynchronize(g_s));
        }
        g_pf.lap(g_pf.rest);
    } else {
        CU(cudaStreamSynchronize(g_s));
    }
}

// every short conv's history as after the first n of the verify window's tokens
void rollback(Model& M, int n, int slot = 0) {
    const int C = M.c.C, KD = M.c.KV * M.c.D;
    for (int vis = 0; vis < (int) M.V.size(); ++vis) {
        Layer& Ly = bind_visit(M, vis, slot);
        float* hist[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
        const int cc[4] = {KD, KD, C, C};
        for (int i = 0; i < 4; ++i) k::conv_hist_after(Ly.rec_old[i], Ly.rec_x[i], n, cc[i], hist[i], g_s);
    }
}

// Cold prefill sweeps all experts. Keep its physical GPU allocation until an
// actual deep decode needs the room, then change the backing of the pools. The
// GPU pointer tables themselves are stable, including inside captured graphs.
constexpr int kPlacementInterval = 8192;
int tier_depth = 0;
std::map<uint8_t*, bool> tier_host_groups;

void replace_expert_pools(Model& M, bool managed) {
    ExpertCache& ec = dev_cache(0);
    CU(cudaStreamSynchronize(g_s));
    CU(cudaStreamSynchronize(g_cs));
    if (!managed) {
        // Give back the global pages first so regular cudaMalloc has room.
        const size_t row_bytes = (size_t)M.c.KV * M.c.D * (g_kv_fp8 ? 1 : 2);
        for (auto& v : M.V) {
            if (M.L[v.l].sliding) continue;
            const size_t bytes = (size_t)std::min(tier_depth, v.kv_cap) * row_bytes;
            if (!bytes) continue;
            CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)v.kc8 : (void*)v.kc, bytes, cudaCpuDeviceId, g_s));
            CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)v.vc8 : (void*)v.vc, bytes, cudaCpuDeviceId, g_s));
        }
        CU(cudaStreamSynchronize(g_s));
    }
    for (auto& pool : ec.pools) {
        const size_t bytes = (size_t)pool.n_slots * pool.slot_bytes;
        CU(cudaFree(pool.data));
        if (managed)
            CU(cudaMallocManaged(&pool.data, bytes));
        else
            pool.data = dalloc<uint8_t>(bytes);
        for (int i = 0; i < pool.n_slots; ++i) {
            const int owner = pool.owner[i];
            if (owner < 0) continue;
            const int l = owner / M.c.E, e = owner % M.c.E;
            const Layer& ly = M.L[l];
            auto* dst = pool.data + (size_t)i * pool.slot_bytes;
            if (managed) {
                // First touch on the CPU. Copy only the serialized tensor bytes.
                for (int part = 0; part < 3; ++part) {
                    std::memcpy(dst, ly.host[part] + (size_t)e * ly.stride[part], ly.eb[part]);
                    dst += ly.eb[part];
                }
            } else
                ec.copy_in(ly, e, dst, g_cs);
        }
        if (managed) CU(cudaMemAdvise(pool.data, bytes, cudaMemAdviseSetAccessedBy, 0));
    }
    CU(cudaStreamSynchronize(g_cs));
    for (int l = 0; l < M.c.n_layer; ++l) {
        Layer& ly = M.L[l];
        const auto& pool = ec.pools[ec.layer_pool[l]];
        for (int e = 0; e < M.c.E; ++e) {
            const int slot = ec.loc[(size_t)l * M.c.E + e];
            ly.tab_h[e] = pool.data + (size_t)slot * pool.slot_bytes;
        }
        CU(cudaMemcpy(ly.tab_blob, ly.tab_h.data(), ly.tab_h.size() * sizeof(void*), cudaMemcpyHostToDevice));
    }
    if (!managed) place_tails(false);
    tier_host_groups.clear();
    tier_active = managed;
}

// For deep decode, eight full K/V visits can be many times larger than the
// routed weights read in one step. Keep the live K/V on the GPU and move the
// least used expert ranges to host memory. The graph keeps the same pointers.
void place_decode(Model& M, int depth) {
    if (!g_managed_experts || !g_fast) return;
    Work& W = dev_work(0);
    ExpertCache& ec = dev_cache(0);
    const int elements = M.c.KV * M.c.D;
    const int token_bytes = elements * (g_kv_fp8 ? 1 : 2);
    size_t live = 0;
    for (const auto& v : M.V) {
        if (!M.L[v.l].sliding) live += (size_t)2 * std::min(v.kv_cap, depth + kPlacementInterval) * token_bytes;
    }
    if (live > g_kv_room + parked_bytes && parked_bytes) place_tails(true);
    const size_t room = g_kv_room + (tails_parked ? parked_bytes : 0);
    const size_t need = live > room ? live - room : 0;
    struct Group {
        uint8_t* ptr;
        size_t bytes;
        double score;
    };
    prepare_host_experts(M, need, depth);
    if (!need) {
        if (tier_active) replace_expert_pools(M, false);
        return;
    }
    const bool just_converted = !tier_active;
    if (just_converted) replace_expert_pools(M, true);
    tier_depth = depth;
    std::vector<Group> groups;
    for (auto& pool : ec.pools) {
        // These slot sizes end on half an OS page. Two slots have disjoint
        // page ranges, and preserve more of the routing profile than large groups.
        const int span = pool.slot_bytes % 4096 == 0 ? 1 : 4096 / std::gcd(pool.slot_bytes, size_t(4096));
        for (int i = 0; i < pool.n_slots; i += span) {
            const int n = std::min(span, pool.n_slots - i);
            uint64_t score = 0;
            for (int j = 0; j < n; ++j) {
                const int idx = pool.owner[i + j];
                if (idx < 0) continue;
                const int l = idx / M.c.E;
                if (!host_plan.active.empty() && host_plan.active[l]) continue;
                if (!host_plan.active.empty()) ++score;
                score += W.use.empty() ? ((l >= M.c.core0 && l < M.c.core1) ? M.c.n_pass : 1) : W.use[idx];
            }
            groups.push_back({pool.data + i * pool.slot_bytes, n * pool.slot_bytes, (double)score / n});
        }
    }
    std::stable_sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) { return a.score < b.score; });
    size_t cold = 0;
    for (auto& group : groups) {
        const bool host = cold < need;
        if (host) cold += group.bytes;
        if (!just_converted && (tier_host_groups.count(group.ptr) != 0) == host) continue;
        const int loc = host ? cudaCpuDeviceId : 0;
        CU(cudaMemAdvise(group.ptr, group.bytes, cudaMemAdviseSetPreferredLocation, loc));
        CU(cudaMemPrefetchAsync(group.ptr, group.bytes, loc, g_s));
        if (host)
            tier_host_groups[group.ptr] = true;
        else
            tier_host_groups.erase(group.ptr);
    }
    if (stage_cold) {
        std::vector<uint8_t> flags(M.c.E);
        for (int l = 0; l < M.c.n_layer; ++l) {
            auto& ly = M.L[l];
            auto& pool = ec.pools[ec.layer_pool[l]];
            const size_t span = 4096 / std::gcd(pool.slot_bytes, size_t(4096));
            for (int e = 0; e < M.c.E; ++e) {
                const size_t slot = ec.loc[(size_t)l * M.c.E + e];
                flags[e] = tier_host_groups.count(pool.data + (slot / span) * span * pool.slot_bytes) != 0;
            }
            CU(cudaMemcpy(ly.tier_cold, flags.data(), flags.size(), cudaMemcpyHostToDevice));
        }
    }
    if (cold) {
        for (auto& v : M.V) {
            if (M.L[v.l].sliding) continue;
            const size_t bytes = (size_t)std::min(depth, v.kv_cap) * token_bytes;
            if (!bytes) continue;
            CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)v.kc8 : (void*)v.kc, bytes, 0, g_s));
            CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)v.vc8 : (void*)v.vc, bytes, 0, g_s));
        }
    }
    CU(cudaStreamSynchronize(g_s));
    std::fprintf(stderr, "decode placement: depth %d, %.2f GiB of expert weights on host\n", depth,
                 cold / 1073741824.0);
}

// A repeated suffix proposes tokens already present earlier in this request. Every proposed
// token is checked against the full target; the first mismatch supplies the next anchor.
int suffix_window = 0;
struct SuffixStats {
    int forwards = 0;
    int inputs = 0;
    int offered = 0;
    int accepted = 0;
};
using RowSampler = std::function<int(const float*)>;
int verify_suffix(Model& M, const std::vector<int>& hist, int anchor, int remaining, const std::vector<int>& stops,
                  std::vector<int>& next, double& t_exp, SuffixStats& stats, const RowSampler& sample = {}) {
    constexpr int match = 12;
    const int end = (int)hist.size();
    if (!g_fast || !suffix_window || remaining < match || end < 2 * match) return 0;
    int src = end - match;
    const int floor = std::max(match - 1, end - 65536);
    for (; src >= floor; --src) {
        if (hist[src] == anchor &&
            std::equal(hist.begin() + src - match + 1, hist.begin() + src, hist.end() - match + 1))
            break;
    }
    if (src < floor) return 0;
    int matched = match;
    while (matched < suffix_window && src >= matched && hist[src - matched] == hist[end - matched])
        ++matched;
    const int n = std::min({suffix_window, remaining, end - src, 2 * matched - 8});
    if (n < match) return 0;
    std::vector<float> logits;
    std::vector<int> predicted;
    ++stats.forwards;
    stats.offered += n - 1;
    g_rec = true;
    forward(M, hist.data() + src, n, end, true, sample ? OutMode::kLogits : OutMode::kArgmax, std::string(), logits,
            &predicted, t_exp);
    g_rec = false;
    // Sample from the target once per committed next token. No random numbers
    // are consumed for positions beyond a rejected proposal.
    for (int i = 0; i < n; ++i) {
        const int picked = sample ? sample(logits.data() + (size_t)i * M.c.n_vocab) : predicted[i];
        next.push_back(picked);
        if (i + 1 == n || picked != hist[src + i + 1]) break;
        ++stats.accepted;
        if (std::find(stops.begin(), stops.end(), picked) != stops.end()) break;
    }
    const int used = (int)next.size();
    stats.inputs += used;
    if (used < n) rollback(M, used);
    return used;
}

// the embedding row of token t, normed as the model's input, into out (device [C])
void embed_row(Model& M, int t, float* raw, float* out) {
    const int C = M.c.C;
    float* e = dev_work(M.L[0].dev).emb_h;
    const size_t rb = (size_t) C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
    k::decode_host(M.embd_type, M.embd + (size_t) t * rb, C, e);
    CU(cudaMemcpyAsync(raw, e, (size_t) C * 4, cudaMemcpyHostToDevice, g_s));
    k::rms(raw, M.embd_norm, 1, C, M.c.eps, out, g_s);
}

}  // namespace

int main(int argc, char** argv) {
#ifndef _WIN32
    setenv("IK2_GROUP_MMA", "3", 0);
    setenv("IK2_Q8_TILE", "1", 0);
#endif
    std::string model, toks, dump, draft_path;
    int gen = 16, chunk = 2048, ctx = 262144, threads = 8, n_gpu = 1;
    bool serve = false, serve_maya = true;   // (--serve: Maya's engine protocol; --serve-ik2: the @-line one)
    std::vector<int> eos_ids;                 // --eos a,b: the tokens a request ends at (Maya's protocol)
    double cache_gb = 60;
    int image_token = 200054;   // --image-token: Inkling 2's <|unused_200054|>, the template's placeholder of a picture
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value of " + a);
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--tokens") {   // (--tokens @FILE: the ids from a file - a long prompt passes a shell's limit)
            toks = next();
            if (!toks.empty() && toks[0] == '@') {
                std::ifstream in(toks.substr(1));
                toks.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
                while (!toks.empty() && std::isspace((unsigned char) toks.back())) toks.pop_back();
            }
        }
        else if (a == "--gen") gen = std::atoi(next().c_str());
        else if (a == "--chunk") chunk = std::atoi(next().c_str());
        else if (a == "--ctx" || a == "--max-context") ctx = std::atoi(next().c_str());   // (--max-context: serve/server.py's name)
        else if (a == "--cache-gb") cache_gb = std::atof(next().c_str());
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--gpus") n_gpu = std::atoi(next().c_str());
        else if (a == "--parallel") {
            g_parallel = std::atoi(next().c_str());
            if (g_parallel < 1 || g_parallel > kMaxParallel)
                die("--parallel must be between 1 and " + std::to_string(kMaxParallel));
        }
        else if (a == "--draft") draft_path = next();
        else if (a == "--serve") serve = true;
        else if (a == "--serve-ik2") serve = true, serve_maya = false;
        else if (a == "--eos") {
            const std::string v = next();
            for (const char* p = v.c_str(); *p;) {
                eos_ids.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
        }
        else if (a == "--image-token") image_token = std::atoi(next().c_str());
        else if (a == "--dump") dump = next();
        else die("unknown argument " + a);
    }
    g_prof = getenv("IK2_PROF") && std::atoi(getenv("IK2_PROF"));
    g_flash = !(getenv("IK2_FLASH") && !std::atoi(getenv("IK2_FLASH")));
    g_mv = !getenv("IK2_MV") || std::atoi(getenv("IK2_MV"));
    g_group = !getenv("IK2_GROUP") || std::atoi(getenv("IK2_GROUP"));
    if (getenv("IK2_GROUP")) {
        const int v = std::atoi(getenv("IK2_GROUP"));
        g_group_exp = v == 1 || v >= 3, g_group_attn = v >= 2;
    }
    g_dense_q8 = getenv("IK2_DENSE") && std::string(getenv("IK2_DENSE")) == "q8";
    if (getenv("IK2_KV")) {
        const std::string kv = getenv("IK2_KV");
        if (kv == "f16" || kv == "fp16") g_kv_fp8 = false;
        else if (kv == "fp8" || kv == "e4m3") g_kv_fp8 = true;
        else die("unknown IK2_KV=" + kv + " (expected fp8 or f16)");
    }
    if (getenv("IK2_TRACE") && *getenv("IK2_TRACE")) {
        g_trace = std::fopen(getenv("IK2_TRACE"), "wb");
        if (!g_trace) die(std::string("cannot write ") + getenv("IK2_TRACE"));
    }
    g_serve_note = serve && serve_maya;
    if (model.empty() || (toks.empty() && !serve))
        die("usage: maya-ik2 --model FIRST.gguf (--tokens 1,2,3 [--gen N] | --serve) [--chunk 2048] [--ctx N] ...");
    std::vector<int> prompt;
    for (const char* p = toks.c_str(); *p;) {
        prompt.push_back(std::atoi(p));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    const double t_start = now();
    Shards S(model);
    Model M;
    Config& c = M.c;
    const std::string a = "inkling2.";
    // a key under PR #32187's name, else under llama.cpp master's; a value master writes a visit (an array of equal
    // values) read as one
    auto key = [&](const char* k1, const char* k2 = nullptr) -> double {
        const auto* v = S.get(a + k1);
        if (!v && k2) v = S.get(a + k2);
        if (!v) die(std::string("no key ") + a + k1);
        return v->items.empty() ? v->num() : v->items[0].num();
    };
    c.n_visit = (int) key("block_count");
    c.C = (int) key("embedding_length");
    c.H = (int) key("attention.head_count");
    c.KV = (int) key("attention.head_count_kv");
    c.D = (int) key("attention.key_length");
    c.E = (int) key("expert_count");
    c.K = (int) key("expert_used_count");
    c.F = (int) key("expert_feed_forward_length");
    c.window = (int) key("attention.sliding_window");
    c.d_rel = (int) key("d_rel", "attention.relative_length");
    c.extent = (int) key("rel_extent", "attention.relative_extent");
    c.extent_swa = S.get(a + "rel_extent_swa") ? (int) key("rel_extent_swa") : c.window;   // (master: the window)
    c.block = (int) key("attn_res.block_size");
    c.n_vocab = (int) key("unpadded_vocab_size", "vocab_size_unpadded");
    c.eps = (float) key("attention.layer_norm_rms_epsilon");
    c.route_scale = (float) key("expert_weights_scale");
    c.qk_clip = (float) key("qk_clip_threshold", "attention.qk_clip");
    c.rel_clip = (float) key("rel_clip_threshold", "attention.relative_clip");
    c.alpha = (float) key("log_scaling_alpha", "attention.log_scale_alpha");
    c.n_floor = (float) key("log_scaling_n_floor", "attention.log_scale_floor");
    c.gate_cap = (float) key("mlp_gate_softcap", "activation.situ_beta");
    c.up_cap = (float) key("mlp_up_softcap", "activation.situ_linear_beta");
    c.logit_cap = (float) key("final_logit_softcapping");
    // the loop (Inkling-2-Mini): block_count counts the layer visits, the core's layers once a pass
    if (S.get(a + "num_loops")) c.n_pass = (int) key("num_loops");
    if (c.n_pass > 1) {
        c.core0 = (int) key("loop.core_start"), c.core1 = (int) key("loop.core_end"), c.rank = (int) key("loop.gate_rank");
        if (c.core0 <= 0 || c.core1 <= c.core0 || c.core0 % c.block || (c.core1 - c.core0) % c.block || c.rank <= 0)
            die("the looped core must start after the first block and span whole blocks");
    }
    const int n_core = c.core1 - c.core0;
    c.n_layer = c.n_visit - (c.n_pass - 1) * n_core;
    {   // the pattern is a visit's; a layer's is its first visit's (the same in every pass)
        const auto* sp = S.get(a + "attention.sliding_window_pattern");
        if (!sp || (int) sp->items.size() != c.n_visit) die("sliding_window_pattern");
        for (int l = 0; l < c.n_layer; ++l)
            c.sliding.push_back(sp->items[l < c.core1 ? l : l + (c.n_pass - 1) * n_core].u != 0);
    }
    // (a row of an expert is whole blocks of its type: checked per tensor below; 64 covers NVFP4 and Q8_0)
    if (c.D != 128 || c.H % c.KV || c.C % 64 || c.F % 64) die("unexpected shapes");
    const int n_sliding = (int) std::count(c.sliding.begin(), c.sliding.end(), true);
    std::printf("maya-ik2: %d layers (%d sliding), %d experts (%d a token), width %d, vocab %d; %zu shards\n",
                c.n_layer, n_sliding, c.E, c.K, c.C, c.n_vocab, S.files.size());
    if (c.n_pass > 1) {
        std::printf("looped: layers %d .. %d run %d times - %d layer visits a token; message gates of rank %d\n", c.core0,
                    c.core1 - 1, c.n_pass, c.n_visit, c.rank);
        // if (n_gpu != 1) die("a looped model: one GPU so far (--gpus 1)");
        if (!draft_path.empty() && (c.C != 2304 || c.n_visit != 48)) die("--draft: a looped model other than Inkling-2-Mini");
    }
    if (getenv("IK2_POP_OUT")) g_pop.assign((size_t) c.n_layer * c.E, 0), g_pop_E = c.E;
    g_tp_F = c.F, g_tp_C = c.C;
    if (n_gpu == 2 && getenv("IK2_EP") && std::atoi(getenv("IK2_EP"))) {
        const double share = getenv("IK2_EP_SPLIT") ? std::atof(getenv("IK2_EP_SPLIT")) : 0.5;
        g_pop_E_ep = c.E;
        g_ep_own.assign((size_t) c.n_layer * c.E, 0);
        std::vector<uint64_t> cnt;
        if (const char* wf = getenv("IK2_WARM"); wf && *wf) {
            FILE* in = std::fopen(wf, "rb");
            int32_t hdr[2] = {0, 0};
            if (in && std::fread(hdr, 4, 2, in) == 2 && hdr[0] == c.n_layer && hdr[1] == c.E) {
                cnt.resize((size_t) c.n_layer * c.E);
                if (std::fread(cnt.data(), 8, cnt.size(), in) != cnt.size()) cnt.clear();
            }
            if (in) std::fclose(in);
        }
        for (int l = 0; l < c.n_layer; ++l) {
            if (cnt.empty()) {
                for (int e = 0; e < c.E; ++e)
                    g_ep_own[(size_t) l * c.E + e] = ((uint32_t) (e * 2654435761u + l * 40503u) >> 8) % 10000 < share * 10000;
                continue;
            }
            std::vector<int> ord(c.E);
            for (int e = 0; e < c.E; ++e) ord[e] = e;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return cnt[(size_t) l * c.E + a] > cnt[(size_t) l * c.E + b]; });
            double got[2] = {0, 0};
            const double want[2] = {1.0 - share, share};
            for (int e : ord) {   // (the GPU furthest below its share takes the next most picked)
                const double v = (double) cnt[(size_t) l * c.E + e] + 1.0;
                const int d = got[0] / want[0] <= got[1] / want[1] ? 0 : 1;
                g_ep_own[(size_t) l * c.E + e] = (uint8_t) d;
                got[d] += v;
            }
        }
    }

    {
        int nd = 0;
        CU(cudaGetDeviceCount(&nd));
        if (n_gpu < 1 || n_gpu > nd) die("--gpus " + std::to_string(n_gpu) + ": " + std::to_string(nd) + " visible");
    }
    g_dev.resize(n_gpu);
    for (int d = 0; d < n_gpu; ++d) {
        CU(cudaSetDevice(d));
        CU(cudaStreamCreate(&g_dev[d].s));
        CU(cudaStreamCreate(&g_dev[d].cs));
        CU(cudaEventCreateWithFlags(&g_dev[d].ev, cudaEventDisableTiming));
        CB(cublasCreate(&g_dev[d].blas));
        CB(cublasSetStream(g_dev[d].blas, g_dev[d].s));
        CB(cublasSetMathMode(g_dev[d].blas, CUBLAS_DEFAULT_MATH));
    }
    g_ep = n_gpu == 2 && getenv("IK2_EP") && std::atoi(getenv("IK2_EP"));
    g_tp = n_gpu == 2 && !g_ep && getenv("IK2_TP") && std::atoi(getenv("IK2_TP"));
    if (dual()) {
        int p01 = 0, p10 = 0;
        CU(cudaDeviceCanAccessPeer(&p01, 0, 1));
        CU(cudaDeviceCanAccessPeer(&p10, 1, 0));
        if (p01 && p10) {
            CU(cudaSetDevice(0));
            CU(cudaDeviceEnablePeerAccess(1, 0));
            CU(cudaSetDevice(1));
            CU(cudaDeviceEnablePeerAccess(0, 0));
        }
        CU(cudaSetDevice(0));
        CU(cudaEventCreateWithFlags(&g_ep_x, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&g_ep_cp[0], cudaEventDisableTiming));
        CU(cudaSetDevice(1));
        CU(cudaEventCreateWithFlags(&g_ep_cp[1], cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&g_ep_done, cudaEventDisableTiming));
        CU(cudaSetDevice(0));
        CU(cudaEventCreateWithFlags(&g_tp_h[0], cudaEventDisableTiming));
        CU(cudaSetDevice(1));
        CU(cudaEventCreateWithFlags(&g_tp_h[1], cudaEventDisableTiming));
        std::printf("%s over 2 GPUs (peer access %s)\n", g_tp ? "experts tensor-parallel" : "expert parallel",
                    p01 && p10 ? "on" : "off: copies through the host");
    }
    use_dev(0);
    g_overlap = !getenv("IK2_OVERLAP") || std::atoi(getenv("IK2_OVERLAP"));
    for (auto& e : g_ring) CU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    // (off by default: on an RTX PRO 6000 node's Xeon 6737P an NVFP4 expert takes 0.73 ms on 7 threads against 0.33 ms
    //  over PCIe, and the lane measured 16.4 against 16.8 tok/s - IK2_CPU=1 to try it)
    if (getenv("IK2_CPU") && std::atoi(getenv("IK2_CPU")) && ik2::cpu::available() && threads > 1 && n_gpu == 1)
        g_pool = new ik2::cpu::Pool(threads - 1);
    if (getenv("IK2_CPU_Q8")) g_cpu_q8 = std::atoi(getenv("IK2_CPU_Q8")) != 0;
    if (getenv("IK2_UP_MS")) g_t_up = std::atof(getenv("IK2_UP_MS")) * 1e-3;
    g_cpu_lazy = !getenv("IK2_CPU_LAZY") || std::atoi(getenv("IK2_CPU_LAZY"));
    g_lazy_cpu = getenv("IK2_LAZY_CPU") && std::atoi(getenv("IK2_LAZY_CPU"));
    g_lazy_max = getenv("IK2_LAZY_MAX") ? std::atoi(getenv("IK2_LAZY_MAX")) : 0;
    g_lazy_per = getenv("IK2_LAZY_PER") ? std::atoi(getenv("IK2_LAZY_PER")) : 0;
    if (getenv("IK2_LAZY_STREAM") && std::atoi(getenv("IK2_LAZY_STREAM")) && n_gpu == 1) {
        int lo = 0, hi = 0;
        CU(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CU(cudaStreamCreateWithPriority(&g_ls, cudaStreamNonBlocking, lo));
    }
    if (n_gpu > 1 && getenv("IK2_DENSE")) die("IK2_DENSE with --gpus > 1");

    // Do the experts all fit in VRAM beside the dense weights and the K / V cache (Inkling-2-Mini's 14.7 GiB on a 24 GB
    // card)?  Then they all stay there: the dense weights are kept as the GGUF's blocks unless IK2_DENSE says otherwise
    // (half an FP16 copy's bytes, a token's products straight over them) and tokens take the resident path
    // (IK2_FAST=0: off; IK2_GRAPH=0: its launches one by one instead of a CUDA graph a token).
    g_graph = !(getenv("IK2_GRAPH") && !std::atoi(getenv("IK2_GRAPH")));
    g_block = !(getenv("IK2_BLOCK") && !std::atoi(getenv("IK2_BLOCK")));
    g_attn_mma = c.D == 128 && c.H / c.KV <= 8 ? (getenv("IK2_ATTN_MMA") ? std::atoi(getenv("IK2_ATTN_MMA")) : 1) : 0;
    g_mma_split = k::attn_decode_mma_blocks(c.KV);
    if (g_parallel > 1 && n_gpu > 1) die("--parallel > 1 requires --gpus 1");
    if (n_gpu == 1 && getenv("IK2_KV_MANAGED") && atoi(getenv("IK2_KV_MANAGED"))) {
        if (g_parallel > 1) die("--parallel > 1 is not supported with IK2_KV_MANAGED");
        int concurrent = 0;
        CU(cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, 0));
        if (!concurrent) die("IK2_KV_MANAGED requires concurrent managed memory");
        g_kv_managed = true;
        std::printf("global KV: on-demand managed pages, sliding KV in VRAM\n");
    }
    if (n_gpu == 1 && !g_pool) {
        size_t exp_b = 0, dense_b = 0, kv_b = 0;
        for (const auto& kv : S.by_name) {
            const auto& t = *kv.second.second;
            if (!k::block_values((int) t.type)) continue;
            if (t.name.find("_exps.weight") != std::string::npos) exp_b += tensor_bytes(t);
            else if (t.name != "token_embd.weight") dense_b += tensor_bytes(t);
        }
        const size_t global_cap = g_parallel > 1
            ? (size_t) ((ctx + k::kKvPageSize - 1) / k::kKvPageSize) * k::kKvPageSize
            : (size_t) ctx;
        for (int l = 0; l < c.n_layer; ++l) {
            const size_t cap = c.sliding[l] ? (size_t) std::min(ctx, c.window + std::max(chunk, ik2::draft::kBlock)) : global_cap;
            const size_t mult = c.sliding[l] ? (size_t) g_parallel : 1;
            if (!g_kv_managed || c.sliding[l])
                kv_b += mult * (l >= c.core0 && l < c.core1 ? c.n_pass : 1) * cap * c.KV * c.D * (g_kv_fp8 ? 1 : 2) * 2;
        }
        size_t fr0 = 0, tot0 = 0;
        CU(cudaMemGetInfo(&fr0, &tot0));
        const size_t reserve = (size_t) 3 << 29;   // (the work buffers and a quarter of a GiB of room: 1.5 GiB)
        // the drafter (--draft, loaded before the expert cache): its weights as FP16 (the file's BF16 bytes), its
        // global layer's FP16 K / V for IK2_DRAFT_CTX positions (default the context), its windowed layers' F32 rings
        // and its work buffers - left out, a context that fit without it pushed experts out of VRAM with it
        size_t draft_b = 0, draft_tok = 0;
        if (!draft_path.empty()) {
            if (FILE* df = std::fopen(draft_path.c_str(), "rb")) {
                std::fseek(df, 0, SEEK_END);
                draft_b = (size_t) std::max<long>(0, std::ftell(df));
                std::fclose(df);
            }
            const int want = getenv("IK2_DRAFT_CTX") ? std::atoi(getenv("IK2_DRAFT_CTX")) : 0;
            const size_t per = (size_t) c.KV * c.D * 2 * 2;   // (a position of the global layer: K and V in FP16)
            if (want > 0) draft_b += (size_t) std::min(ctx, std::max(want, 2048)) * per;
            else draft_tok = per;                             // (the whole context: grows with it)
            draft_b += (size_t) 2 * std::min(ctx, 2048) * c.KV * c.D * 8 + ((size_t) 256 << 20);
        }
        size_t kv_tok = 0, kv_fixed = 0;   // (the K / V bytes a context position costs, and those that do not grow)
        for (int l = 0; l < c.n_layer; ++l) {
            if (g_kv_managed && !c.sliding[l]) continue;
            const size_t visit = (size_t) (l >= c.core0 && l < c.core1 ? c.n_pass : 1) * c.KV * c.D * (g_kv_fp8 ? 1 : 2) * 2;
            if (c.sliding[l])
                kv_fixed += (size_t) g_parallel * visit * (size_t) std::min(ctx, c.window + std::max(chunk, ik2::draft::kBlock));
            else kv_tok += visit;
        }
        size_t par_fixed = 0;   // (--parallel > 1: extra slots' conv histories and multi-slot CUDA graphs)
        if (g_parallel > 1) {
            const size_t conv_slot = (size_t) c.n_visit * 3 * (2 * (size_t) c.KV * c.D + 2 * (size_t) c.C) * 4;
            par_fixed = (size_t) (g_parallel - 1) * (conv_slot + (g_graph ? (48ULL << 20) : 0));
        }
        const bool fits = exp_b + dense_b + kv_b + par_fixed + draft_b + (size_t) ctx * draft_tok + reserve <= fr0 &&
                          exp_b <= (size_t) (cache_gb * 1073741824.0);
        if (fits && !getenv("IK2_DENSE")) g_dense_q8 = true;
        g_fast_want = fits && g_dense_q8 && !(getenv("IK2_FAST") && !std::atoi(getenv("IK2_FAST")));
        stage_cold = getenv("IK2_STAGE_COLD") && atoi(getenv("IK2_STAGE_COLD"));
        g_managed_experts = g_fast_want && g_kv_managed && getenv("IK2_TIER") && atoi(getenv("IK2_TIER"));
        std::printf("experts %.1f GiB, dense weights %.1f GiB as blocks, K / V cache %.1f GiB%s, %.1f GiB free: %s\n",
                    exp_b / 1073741824.0, dense_b / 1073741824.0, kv_b / 1073741824.0,
                    draft_path.empty() ? "" : (", the drafter " + fmt_gib(draft_b + (size_t) ctx * draft_tok)).c_str(),
                    fr0 / 1073741824.0, fits ? "every expert stays in VRAM" : "the experts in host memory, a cache of them in VRAM");
        if (!fits && exp_b <= (size_t) (cache_gb * 1073741824.0) && !(getenv("IK2_FAST") && !std::atoi(getenv("IK2_FAST")))) {
            // the largest context (a multiple of 4096) that would keep every expert in VRAM, if any
            // (half a GiB more than the estimate: what the dense weights, the work buffers and the drafter take in the
            //  end ran up to a quarter of a GiB past it on a 3090 with another process holding 1 GB of it)
            const size_t fixed = exp_b + dense_b + kv_fixed + par_fixed + draft_b + reserve + ((size_t) 1 << 29), per = kv_tok + draft_tok;
            const long fit_ctx = fr0 > fixed && per ? (long) ((fr0 - fixed) / per) / 4096 * 4096 : 0;
            char m[400];
            if (fit_ctx >= 4096)
                std::snprintf(m, sizeof m, "%.1f GiB of VRAM free, %.1f GiB needed: the experts stay in host memory and "
                              "decode runs at about half speed. --max-context %ld or lower keeps them all in VRAM",
                              fr0 / 1073741824.0, (exp_b + dense_b + kv_b + par_fixed + draft_b + (size_t) ctx * draft_tok + reserve) /
                              1073741824.0, fit_ctx);
            else
                std::snprintf(m, sizeof m, "%.1f GiB of VRAM free: too little to keep every expert in VRAM at any "
                              "context; the experts stay in host memory and decode runs at about half speed",
                              fr0 / 1073741824.0);
            note(m);
            g_fit_hint = m;
        }
    }

    // the dense weights
    const double t_dense = now();
    const size_t C = c.C, HD = (size_t) c.H * c.D, KD = (size_t) c.KV * c.D;
    M.L.resize(c.n_layer);
    // two layouts: llama.cpp PR #32187's (ref/inkling2.py's: the short convs folded, gate and up apart) and unsloth's
    // "GGUF_shard_rewrite" one that llama.cpp's master reads (names of its own, the convs' residual and scale outside
    // their weights, gate and up fused - gate's rows first - with one scale): the second's folded here as it loads
    const bool rw = S.info("blk.0.ffn_gate_up_exps.weight") != nullptr;
    auto nm = [&](const std::string& b, const char* old_name) -> std::string {
        static const std::map<std::string, std::string> m = {
            {"attn_r.weight", "attn_rel.weight"}, {"attn_r_clip.weight", "attn_rel_clip.weight"},
            {"attn_rel_proj.weight", "attn_rel_bias.weight"}, {"attn_res_score.weight", "attn_res_query.weight"},
            {"ffn_res_score.weight", "ffn_res_query.weight"}, {"output_res_score.weight", "output_res_query.weight"},
            {"attn_q_in_norm.weight", "attn_q_inp_norm.weight"}, {"attn_k_in_norm.weight", "attn_k_inp_norm.weight"},
            {"attn_v_in_norm.weight", "attn_v_inp_norm.weight"}, {"shortconv_k.weight", "attn_k_conv.weight"},
            {"shortconv_v.weight", "attn_v_conv.weight"}, {"shortconv_attn.weight", "attn_post_conv.weight"},
            {"shortconv_mlp.weight", "ffn_post_conv.weight"}, {"shortconv_k_dyn.weight", "attn_k_conv_proj.weight"},
            {"shortconv_v_dyn.weight", "attn_v_conv_proj.weight"}};
        auto it = m.find(old_name);
        return b + (rw && it != m.end() ? it->second : std::string(old_name));
    };
    // a conv's weights [C'][4] with the residual (tap 3: the current token) and the output scale folded in
    auto conv_w = [&](const std::string& b, const char* n, size_t Cc, bool dynamic) -> float* {
        auto w = host_f32(S, nm(b, n), Cc * 4);
        if (rw) {
            const float sc = 1.0f / std::sqrt((float) ((dynamic ? 2 : 1) * 4 + 1));
            for (size_t i = 0; i < Cc; ++i) {
                for (int j = 0; j < 4; ++j) w[i * 4 + j] *= sc;
                w[i * 4 + 3] += sc;
            }
        }
        return dev_f32(w);
    };
    auto dyn_host = [&](const std::string& b, const char* n) -> std::vector<float> {
        auto w = host_f32(S, nm(b, n), (size_t) c.KV * 4 * C);
        if (rw)
            for (auto& x : w) x *= 1.0f / std::sqrt(9.0f);
        return w;
    };
    std::printf("layout: %s\n", rw ? "unsloth's GGUF_shard_rewrite (llama.cpp master)" : "llama.cpp PR #32187");
    struct ExpJob {
        int l;
        std::string name;   // a tensor read whole into pinned memory
        std::vector<int> roles;
    };
    std::vector<ExpJob> exp_jobs;
    size_t host_total = 0;
    M.embd_norm = load_f32(S, "token_embd_norm.weight", C);   // (on GPU 0, where the embedding rows go)
    std::vector<float> lp_q, lp_kv;   // a looped core's message queries, [2 n_core][C] each
    std::vector<float> lp_all;
    if (c.n_pass > 1) {
        lp_q = host_f32(S, "loop_res_query.weight", (size_t) 2 * n_core * C);
        lp_kv = host_f32(S, "loop_kv_res_query.weight", (size_t) 2 * n_core * C);
    }
    for (int l = 0; l < c.n_layer; ++l) {
        Layer& Ly = M.L[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        Ly.dev = dual() ? 0 : l * n_gpu / c.n_layer;
        use_dev(Ly.dev);
        Ly.sliding = c.sliding[l];
        auto sink_v = host_f32(S, b + "attn_sink_proj.weight", (size_t) c.H * C);
        if (Ly.sliding) {
            std::vector<MatPart> qkv_parts = {
                {b + "attn_q.weight", (int) HD, {}},
                {b + "attn_k.weight", (int) KD, {}},
                {b + "attn_v.weight", (int) KD, {}},
                {nm(b, "attn_r.weight"), c.H * c.d_rel, {}},
                {b + "attn_gate.weight", (int) HD, {}},
            };
            if (!g_dense_q8) {
                qkv_parts.push_back({"", c.H, std::move(sink_v)});
                Ly.wqkvrg = load_fused_f16(S, qkv_parts, (int) C);
            } else {
                if (!try_load_fused_raw(S, qkv_parts, (int) C, Ly.wqkvrg)) {
                    Ly.wq = load_mat(S, b + "attn_q.weight", (int) HD, (int) C);
                    Ly.wk = load_mat(S, b + "attn_k.weight", (int) KD, (int) C);
                    Ly.wv = load_mat(S, b + "attn_v.weight", (int) KD, (int) C);
                    Ly.wr = load_mat(S, nm(b, "attn_r.weight"), c.H * c.d_rel, (int) C);
                    Ly.wgate = load_mat(S, b + "attn_gate.weight", (int) HD, (int) C);
                }
                Ly.sink16 = dev_f16(sink_v);
            }
        } else {
            std::vector<MatPart> qrg_parts = {
                {b + "attn_q.weight", (int) HD, {}},
                {nm(b, "attn_r.weight"), c.H * c.d_rel, {}},
                {b + "attn_gate.weight", (int) HD, {}},
            };
            auto kd_v = dyn_host(b, "shortconv_k_dyn.weight");
            auto vd_v = dyn_host(b, "shortconv_v_dyn.weight");
            if (!g_dense_q8) {
                qrg_parts.push_back({"", c.H, std::move(sink_v)});
                Ly.wqrg = load_fused_f16(S, qrg_parts, (int) C);
                Ly.wk_dyn = load_fused_f16(S, {{b + "attn_k.weight", (int) KD, {}}, {"", c.KV * 4, std::move(kd_v)}},
                                           (int) C);
                Ly.wv_dyn = load_fused_f16(S, {{b + "attn_v.weight", (int) KD, {}}, {"", c.KV * 4, std::move(vd_v)}},
                                           (int) C);
            } else {
                if (!try_load_fused_raw(S, qrg_parts, (int) C, Ly.wqrg)) {
                    Ly.wq = load_mat(S, b + "attn_q.weight", (int) HD, (int) C);
                    Ly.wr = load_mat(S, nm(b, "attn_r.weight"), c.H * c.d_rel, (int) C);
                    Ly.wgate = load_mat(S, b + "attn_gate.weight", (int) HD, (int) C);
                }
                Ly.wk = load_mat(S, b + "attn_k.weight", (int) KD, (int) C);
                Ly.wv = load_mat(S, b + "attn_v.weight", (int) KD, (int) C);
                Ly.sink16 = dev_f16(sink_v);
                Ly.sc_k_dyn16 = dev_f16(kd_v);
                Ly.sc_v_dyn16 = dev_f16(vd_v);
            }
        }
        Ly.wo = load_mat(S, b + "attn_output.weight", (int) C, (int) HD);
        Ly.router16 = load_f16(S, b + "ffn_gate_inp.weight", (size_t) c.E * C);
        Ly.probs_b = load_f32(S, b + "exp_probs_b.bias", c.E);
        Ly.ffn_norm = load_f32(S, b + "ffn_norm.weight", C);
        if (Ly.sliding) {
            Ly.attn_norm = load_f32(S, b + "attn_norm.weight", C);
        } else {
            Ly.q_in_norm = load_f32(S, nm(b, "attn_q_in_norm.weight"), C);
            Ly.k_in_norm = load_f32(S, nm(b, "attn_k_in_norm.weight"), C);
            Ly.v_in_norm = load_f32(S, nm(b, "attn_v_in_norm.weight"), C);
        }
        Ly.q_clip = load_f32(S, b + "attn_q_clip.weight", HD);
        Ly.r_clip = load_f32(S, nm(b, "attn_r_clip.weight"), (size_t) c.H * c.d_rel);
        {   // [extent][d_rel]: PR #32187's attn_rel_proj is [d_rel][extent], the rewrite's attn_rel_bias already this
            const int ext = Ly.sliding ? c.extent_swa : c.extent;
            const auto v = host_f32(S, nm(b, "attn_rel_proj.weight"), (size_t) ext * c.d_rel);
            std::vector<float> t(v.size());
            if (rw) {
                t = v;
            } else {
                for (int r = 0; r < c.d_rel; ++r)
                    for (int e = 0; e < ext; ++e) t[(size_t) e * c.d_rel + r] = v[(size_t) r * ext + e];
            }
            Ly.rel_proj = dev_f32(t);
        }
        if (l > 0) {
            const std::string rn = nm(b, "attn_res_score.weight");
            const auto* ti = S.info(rn);
            if (!ti) die(rn);
            Ly.n_res_q = (int) (ti->elements() / C);
            Ly.res_score = load_f32(S, rn, (size_t) Ly.n_res_q * C);
        }
        Ly.ffn_res_score = load_f32(S, nm(b, "ffn_res_score.weight"), C);
        Ly.sc_k = conv_w(b, "shortconv_k.weight", KD, !Ly.sliding);
        Ly.sc_v = conv_w(b, "shortconv_v.weight", KD, !Ly.sliding);
        Ly.sc_attn = conv_w(b, "shortconv_attn.weight", C, false);
        Ly.sc_mlp = conv_w(b, "shortconv_mlp.weight", C, false);
        // the experts: (role tensor, its roles); a fused gate_up is gate's F rows then up's, an expert's 2 F rows
        std::vector<std::pair<std::string, std::vector<int>>> parts;
        if (rw) parts = {{"gate_up", {0, 1}}, {"down", {2}}};
        else parts = {{"gate", {0}}, {"up", {1}}, {"down", {2}}};
        for (const auto& pr : parts) {
            const std::string n = b + "ffn_" + pr.first + "_exps.weight";
            const auto* ti = S.info(n);
            if (!ti) die("no " + n);
            const int nr = (int) pr.second.size();
            if (ti->elements() != (uint64_t) c.E * c.F * C * nr) die(n + ": shape");
            if (!k::block_values((int) ti->type)) die(n + ": type " + ti->type_name() + " not decoded here");
            if (C % k::block_values((int) ti->type) || c.F % k::block_values((int) ti->type))
                die(n + ": a row is not whole " + ti->type_name() + " blocks");
            const size_t per = tensor_bytes(*ti) / c.E;
            std::vector<float> sc;
            const std::string sn = b + "ffn_" + pr.first + "_exps.scale";
            if (S.info(sn)) sc = host_f32(S, sn, c.E);
            else if (ti->type == k::kNVFP4) die(n + ": NVFP4 without its .scale");
            for (int i = 0; i < nr; ++i) {
                const int r = pr.second[i];
                Ly.ty[r] = (int) ti->type;
                Ly.eb[r] = per / nr;
                Ly.stride[r] = per;
                Ly.scale[r] = sc;
            }
            host_total += tensor_bytes(*ti);
            exp_jobs.push_back({l, n, pr.second});
        }
        if (c.n_pass > 1 && l >= c.core0 && l < c.core1) {   // the core: its later passes' message gates and queries
            static const char* mod[4] = {"attn", "k", "v", "mlp"};
            for (int m = 0; m < 4; ++m) {
                const std::string p = b + "loop_" + mod[m] + "_";
                const bool compact = g_fast_want && getenv("IK2_GATE_BF16") && atoi(getenv("IK2_GATE_BF16"));
                const auto down = host_f32(S, p + "down.weight", (size_t)c.rank * 2 * C);
                if (compact) Ly.lp_bf[m][0] = exact_bf16(down);
                if (!Ly.lp_bf[m][0]) Ly.lp_down[m] = dev_f32(down);
                for (int fg = 0; fg < 2; ++fg) {   // (the file's [C][rank] by rank, [rank][C]: k::loop_gate's layout)
                    const auto w = host_f32(S, p + (fg ? "gain.weight" : "forget.weight"), C * c.rank);
                    std::vector<float> t(w.size());
                    for (size_t ch = 0; ch < C; ++ch)
                        for (int r = 0; r < c.rank; ++r) t[(size_t) r * C + ch] = w[ch * c.rank + r];
                    if (compact) Ly.lp_bf[m][fg + 1] = exact_bf16(t);
                    if (!Ly.lp_bf[m][fg + 1]) (fg ? Ly.lp_gain[m] : Ly.lp_forget[m]) = dev_f32(t);
                }
            }
            // loop_res_query: rows 2 i (q's) and 2 i + 1 (the MoE's) of core layer i; loop_kv_res_query: k's and v's
            const size_t i = (size_t) (l - c.core0);
            std::vector<float> q(4 * C);
            std::memcpy(q.data(), lp_q.data() + 2 * i * C, C * 4);
            std::memcpy(q.data() + C, lp_kv.data() + 2 * i * C, C * 4);
            std::memcpy(q.data() + 2 * C, lp_kv.data() + (2 * i + 1) * C, C * 4);
            std::memcpy(q.data() + 3 * C, lp_q.data() + (2 * i + 1) * C, C * 4);
            Ly.lp_query = dev_f32(q);
            lp_all.insert(lp_all.end(), q.begin(), q.end());
            if (l == c.core1 - 1) M.lp_query_all = dev_f32(lp_all);
        }
    }
    // the visits of a token and their state (FP8 E4M3 or FP16 KV; sliding layers ring-buffered in both CLI and --serve)
    g_sparse_kv = g_kv_fp8 && !g_kv_managed && n_gpu == 1 && getenv("IK2_SPARSE_KV") && std::atoi(getenv("IK2_SPARSE_KV")) != 0;
    g_sparse_budget_pages = getenv("IK2_SPARSE_BUDGET_PAGES")
                                ? std::clamp(std::atoi(getenv("IK2_SPARSE_BUDGET_PAGES")), 16, 2048)
                                : 64;
    if (g_sparse_kv) {
        use_dev(0);
        const int max_lp = std::max(2048, (ctx + k::kKvPageSize - 1) / k::kKvPageSize);
        g_sparse_max_lp = max_lp;
        g_sparse_pt_d = dalloc<int>((size_t) max_lp);
        g_sparse_pos_d = dalloc<int>((size_t) kBlockMax);
        CU(cudaMemset(g_sparse_pt_d, 0, (size_t) max_lp * sizeof(int)));
        CU(cudaMemset(g_sparse_pos_d, 0, (size_t) kBlockMax * sizeof(int)));
    }
    if (g_parallel > 1) {
        use_dev(0);
        g_kv_max_pages = (ctx + k::kKvPageSize - 1) / k::kKvPageSize;
        g_kv_total_pages = g_kv_max_pages;
        g_kv_pt_d = dalloc<int>((size_t) g_parallel * g_kv_max_pages);
        CU(cudaMemset(g_kv_pt_d, 0, (size_t) g_parallel * g_kv_max_pages * sizeof(int)));
    }
    M.V.resize(c.n_visit);
    for (int v = 0; v < c.n_visit; ++v) {
        Visit& Vi = M.V[v];
        if (c.n_pass == 1 || v < c.core0) Vi.l = v;
        else if (v < c.core0 + c.n_pass * n_core) Vi.l = c.core0 + (v - c.core0) % n_core, Vi.pass = (v - c.core0) / n_core;
        else Vi.l = v - (c.n_pass - 1) * n_core;
        const Layer& Ly = M.L[Vi.l];
        use_dev(Ly.dev);
        Vi.kv_cap = Ly.sliding ? std::min(ctx, c.window + std::max(chunk, ik2::draft::kBlock))
                               : (g_parallel > 1 ? g_kv_total_pages * k::kKvPageSize : ctx);
        const size_t kv_rows = Ly.sliding ? (size_t) g_parallel * Vi.kv_cap : (size_t) Vi.kv_cap;
        if (g_kv_fp8) {
            Vi.kc8 = kv_alloc<uint8_t>(kv_rows * KD, Ly.sliding);
            Vi.vc8 = kv_alloc<uint8_t>(kv_rows * KD, Ly.sliding);
            if (g_sparse_kv && !Ly.sliding) {
                const size_t n_bbox_pages = (size_t) ((Vi.kv_cap + k::kKvPageSize - 1) / k::kKvPageSize);
                Vi.bbox = dalloc<uint32_t>(n_bbox_pages * KD);
                CU(cudaMemset(Vi.bbox, 0, n_bbox_pages * KD * sizeof(uint32_t)));
            }
        } else {
            Vi.kc = kv_alloc<uint16_t>(kv_rows * KD, Ly.sliding);
            Vi.vc = kv_alloc<uint16_t>(kv_rows * KD, Ly.sliding);
        }
        Vi.h_k = dalloc<float>((size_t) g_parallel * 3 * KD);
        Vi.h_v = dalloc<float>((size_t) g_parallel * 3 * KD);
        Vi.h_attn = dalloc<float>((size_t) g_parallel * 3 * C);
        Vi.h_mlp = dalloc<float>((size_t) g_parallel * 3 * C);
    }
    c.n_rows = (int) (S.info("output.weight")->elements() / C);
    M.out_w = load_mat(S, "output.weight", c.n_rows, (int) C);
    if (g_dense_q8) {   // (a layer's largest; the head's logits go a token at a time over its blocks)
        g_w16_n = (2 * HD + 2 * KD + (size_t) c.H * c.d_rel) * C;
        g_w16 = dalloc<uint16_t>(g_w16_n);
    }
    M.out_norm = load_f32(S, "output_norm.weight", C);
    M.out_res_score = load_f32(S, rw ? "output_res_query.weight" : "output_res_score.weight", C);
    M.embd = S.data("token_embd.weight");
    M.embd_type = (int) S.info("token_embd.weight")->type;
    if (!k::block_values(M.embd_type)) die("token_embd's type");
    if (g_stage) cudaFree(g_stage), g_stage = nullptr, g_stage_bytes = 0;
    if (!g_fast_want) {   // keep g_dense_pin[2] (2x32 MiB) alive to reuse for resident preload, freeing right after
        for (int i = 0; i < 2; ++i)
            if (g_dense_pin[i]) cudaFreeHost(g_dense_pin[i]), g_dense_pin[i] = nullptr;
        g_dense_pin_bytes = 0;
    }
    {
        size_t kv_bytes = 0;
        for (const auto& Vi : M.V) {
            const size_t mult = M.L[Vi.l].sliding ? (size_t) g_parallel : 1;
            kv_bytes += mult * (size_t) Vi.kv_cap * KD * (g_kv_fp8 ? 1 : 2) * 2;
        }
        if (g_parallel > 1)
            std::printf("kv cache: %s (%.2f GiB across %d layer%s, parallel=%d, paged global pool=%d pages x %d)\n",
                        g_kv_fp8 ? "FP8 E4M3" : "FP16", kv_bytes / 1073741824.0, c.n_visit,
                        c.n_pass > 1 ? " visits" : "s", g_parallel, g_kv_total_pages, k::kKvPageSize);
        else
            std::printf("kv cache: %s (%.2f GiB across %d layer%s)\n", g_kv_fp8 ? "FP8 E4M3" : "FP16",
                        kv_bytes / 1073741824.0, c.n_visit, c.n_pass > 1 ? " visits" : "s");
        std::fflush(stdout);
    }
    size_t fr = 0, tot = 0;
    for (int d = 0; d < n_gpu; ++d) {
        use_dev(d);
        CU(cudaMemGetInfo(&fr, &tot));
        std::printf("dense weights in VRAM: %.1f s; GPU %d: %.1f GiB of %.1f free\n", now() - t_dense, d,
                    fr / 1073741824.0, tot / 1073741824.0);
        std::fflush(stdout);
    }

    // the experts into pinned host memory: the allocations, then the reads, several files at once.  IK2_HOST=mmap:
    // read where the files are mapped instead (pageable: slower copies, no 323 GiB of host memory - for several
    // GPUs whose caches hold most of the experts)
    const double t_host = now();
    Pinned pin;
    double t_alloc = 0;
    // (the resident path keeps every expert in VRAM, so no pinned host copy is needed: the experts go from where the
    //  files are mapped straight to their slots, and stay in the page cache for the next load - IK2_HOST=pinned: as
    //  for the other models)
    const bool host_mmap = getenv("IK2_HOST") ? std::string(getenv("IK2_HOST")) == "mmap" : g_fast_want;
    if (host_mmap) {
        if (g_pool) die("IK2_HOST=mmap with the CPU lane");
        for (const auto& J : exp_jobs) {
            Layer& Ly = M.L[J.l];
            const uint8_t* p = S.data(J.name);
            for (size_t i = 0; i < J.roles.size(); ++i) Ly.host[J.roles[i]] = p + i * Ly.eb[J.roles[i]];
        }
        std::printf("experts: read where the files are mapped (IK2_HOST=mmap)\n");
        std::fflush(stdout);
    } else {
        // Pinned host memory: anonymous mappings read into and then registered with CUDA, a layer as soon as its
        // reads are done (323 GiB in ~60 s from VAST); IK2_ALLOC=hostalloc: cudaHostAlloc instead, which pins at
        // ~3 GiB/s (the driver serializes it; 110-190 s)
        bool use_mmap_reg = !(getenv("IK2_ALLOC") && std::string(getenv("IK2_ALLOC")) == "hostalloc");
        if (use_mmap_reg) {
            const size_t probe_bytes = 2ULL << 20;
            void* mp = ik2_anon_alloc(probe_bytes);
            if (!mp) {
                use_mmap_reg = false;
            } else {
                *((volatile uint8_t*) mp) = 0;
                if (cudaHostRegister(mp, probe_bytes, cudaHostRegisterPortable) != cudaSuccess) {
                    cudaGetLastError();
                    use_mmap_reg = false;
                } else {
                    CU(cudaHostUnregister(mp));
                }
                ik2_anon_free(mp, probe_bytes);
            }
        }
        pin.blocks.resize(c.n_layer);
        if (use_mmap_reg) {
            for (int l = 0; l < c.n_layer; ++l) {
                const Layer& Ly = M.L[l];
                const size_t slot_bytes = Ly.eb[0] + Ly.eb[1] + Ly.eb[2];
                const size_t layer_bytes = (size_t) c.E * slot_bytes;
                void* p = ik2_anon_alloc(layer_bytes);
                if (!p) {
                    for (int k = 0; k < l; ++k) ik2_anon_free(pin.blocks[k].ptr, pin.blocks[k].bytes);
                    pin.blocks.assign(c.n_layer, {});
                    use_mmap_reg = false;
                    break;
                }
                pin.blocks[l] = {p, layer_bytes, true, false};
            }
        }
        // (pinned: the allocations and the reads overlap - a layer's reads start as soon as its buffer exists;
        // IK2_ALLOC_THREADS threads allocate, default 1)
        std::vector<std::atomic<int>> ready(c.n_layer);
        for (auto& r : ready) r.store(use_mmap_reg ? 1 : 0);
        for (int l = 0; l < c.n_layer; ++l) {
            Layer& Ly = M.L[l];
            const size_t slot_bytes = Ly.eb[0] + Ly.eb[1] + Ly.eb[2];
            Ly.host_contig = true;
            Ly.slot_bytes = slot_bytes;
            Ly.stride[0] = Ly.stride[1] = Ly.stride[2] = slot_bytes;
        }
        std::vector<std::thread> alloc_th;
        std::atomic<int> next_alloc{0};
        double t_alloc_end = 0;
        std::atomic<int> alloc_left{use_mmap_reg ? 0 : c.n_layer};
        if (!use_mmap_reg) {
            const int na = std::max(1, getenv("IK2_ALLOC_THREADS") ? std::atoi(getenv("IK2_ALLOC_THREADS")) : 1);
            for (int t = 0; t < na; ++t)
                alloc_th.emplace_back([&]() {
                    for (;;) {
                        const int l = next_alloc++;
                        if (l >= c.n_layer) return;
                        const size_t layer_bytes = (size_t) c.E * M.L[l].slot_bytes;
                        void* p = nullptr;
                        CU(cudaHostAlloc(&p, layer_bytes, cudaHostAllocPortable));
                        pin.blocks[l] = {p, layer_bytes, false, false};
                        ready[l].store(1, std::memory_order_release);
                        if (--alloc_left == 0) t_alloc_end = now();
                    }
                });
        }
        auto wait_layer = [&](int l) {
            while (!ready[l].load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            Layer& Ly = M.L[l];
            uint8_t* buf = (uint8_t*) pin.blocks[l].ptr;
            Ly.host[0] = buf;
            Ly.host[1] = buf + Ly.eb[0];
            Ly.host[2] = buf + Ly.eb[0] + Ly.eb[1];
        };
        std::vector<std::atomic<int>> jobs_left(c.n_layer);
        for (auto& v : jobs_left) v.store(0);
        for (const auto& J : exp_jobs) ++jobs_left[J.l];
        std::mutex reg_m;
        std::condition_variable reg_cv;
        std::deque<int> reg_q;
        int reg_fail = 0;
        std::thread reg_th;
        if (use_mmap_reg)
            reg_th = std::thread([&]() {   // registers each layer once its reads are done, while the others are read
                for (int done = 0; done < c.n_layer; ++done) {
                    int l;
                    {
                        std::unique_lock<std::mutex> lk(reg_m);
                        reg_cv.wait(lk, [&] { return !reg_q.empty(); });
                        l = reg_q.front();
                        reg_q.pop_front();
                    }
                    if (cudaHostRegister(pin.blocks[l].ptr, pin.blocks[l].bytes, cudaHostRegisterPortable) == cudaSuccess)
                        pin.blocks[l].registered = true;
                    else
                        cudaGetLastError(), ++reg_fail;
                }
            });
        auto layer_read = [&](int l) {
            if (!use_mmap_reg) return;
            {
                std::lock_guard<std::mutex> lk(reg_m);
                reg_q.push_back(l);
            }
            reg_cv.notify_one();
        };
        for (int l = 0; l < c.n_layer; ++l)
            if (jobs_left[l].load() == 0) layer_read(l);
        std::vector<std::thread> th;
        std::atomic<int> next{0};
        for (int t = 0; t < threads; ++t)
            th.emplace_back([&]() {
                for (;;) {
                    const int j = next++;
                    if (j >= (int) exp_jobs.size()) return;
                    const auto& J = exp_jobs[j];
                    wait_layer(J.l);
                    const Layer& Ly = M.L[J.l];
                    const size_t role_off = J.roles[0] == 0 ? 0 : (J.roles[0] == 1 ? Ly.eb[0] : Ly.eb[0] + Ly.eb[1]);
                    const size_t exp_bytes = tensor_bytes(*S.info(J.name)) / c.E;
                    uint8_t* dst = (uint8_t*) pin.blocks[J.l].ptr + role_off;
                    read_into_strided(S.paths[S.file_of(J.name)], S.file_offset(J.name), c.E, exp_bytes,
                                      Ly.slot_bytes, dst);
                    if (--jobs_left[J.l] == 0) layer_read(J.l);
                }
            });
        for (auto& t : alloc_th) t.join();
        for (auto& t : th) t.join();
        for (int l = 0; l < c.n_layer; ++l) wait_layer(l);   // (host[] of layers no job read)
        t_alloc = (use_mmap_reg ? 0.0 : t_alloc_end - t_host);
        const double t_read = now() - t_host - t_alloc;   // (the reads left after the last allocation)
        double t_pin = 0;
        if (use_mmap_reg) {
            const double tp0 = now();
            reg_th.join();   // (the layers read last are still registering)
            t_pin = now() - tp0;
            if (reg_fail > 0)
                std::fprintf(stderr, "maya-ik2: warning: cudaHostRegister failed on %d layers (running pageable)\n",
                             reg_fail);
        }
        if (use_mmap_reg) {
            std::printf("experts in pinned (mmap+register) memory: %.1f GiB; allocating %.1f s, reading %.1f s "
                        "(%.2f GiB/s), pinning %.1f s\n",
                        host_total / 1073741824.0, t_alloc, t_read, host_total / 1073741824.0 / t_read, t_pin);
        } else {
            std::printf("experts in pinned memory: %.1f GiB; allocating %.1f s, reading %.1f s (%.2f GiB/s)\n",
                        host_total / 1073741824.0, t_alloc, t_read, host_total / 1073741824.0 / t_read);
        }
        std::fflush(stdout);
    }

    // the drafter (before the expert cache takes what VRAM is left)
    ik2::draft::Drafter* drafter = nullptr;
    uint16_t* draft_head = M.out_w.f16;
    if (!draft_path.empty()) {
        if (n_gpu != 1) die("--draft: one GPU only so far");
        if (!draft_head && !M.out_w.q8) die("--draft: the output head is neither FP16 nor planar Q8_0");
        g_final_tap = c.n_pass == 1 ? 7 : 3;
        const bool draft_kv8 = !(getenv("IK2_DRAFT_KV") && std::string(getenv("IK2_DRAFT_KV")) == "f16");
        const double t0 = now();
        try {
            drafter = ik2::draft::load(draft_path, c.C, ctx, g_blas, g_s, draft_kv8);
            if (M.out_w.q8 && !draft_head) {
                ik2::draft::fold_q8(drafter, M.out_w.q8, M.out_w.q8d, c.n_rows);
                ik2::draft::set_head_q8(drafter, M.out_w.q8, M.out_w.q8d);
            } else {
                ik2::draft::fold(drafter, draft_head, c.n_rows);
            }
        } catch (const std::exception& e) {
            die(e.what());
        }
        g_taps_ld = std::max(chunk, ik2::draft::kBlock);
        g_taps = dalloc<float>((size_t) (g_final_tap + 1) * g_taps_ld * c.C);
        for (auto& Vi : M.V) {
            const size_t cc[4] = {KD, KD, C, C};
            for (int i = 0; i < 4; ++i) {
                Vi.rec_old[i] = dalloc<float>(3 * cc[i]);
                Vi.rec_x[i] = dalloc<float>((size_t) ik2::draft::kBlock * cc[i]);
            }
        }
        std::printf("drafter: %s (%s, KV %s), %.2f GiB of VRAM, %.1f s\n", draft_path.c_str(),
                    ik2::draft::matrices_q8(drafter) ? "Q8_0" : "BF16",
                    ik2::draft::context_fp8(drafter) ? "FP8" : "FP16",
                    ik2::draft::bytes(drafter) / 1073741824.0, now() - t0);
    }

    if (getenv("IK2_SUFFIX") && n_gpu == 1 && g_fast_want && !drafter)
        suffix_window = std::min({std::max(0, atoi(getenv("IK2_SUFFIX"))), chunk, 128});
    if (suffix_window >= 8) {
        for (auto& v : M.V) {
            const size_t cc[] = {KD, KD, C, C};
            for (int j = 0; j < 4; ++j) {
                v.rec_old[j] = dalloc<float>(3 * cc[j]);
                v.rec_x[j] = dalloc<float>((size_t)suffix_window * cc[j]);
            }
        }
        std::printf("suffix verification: up to %d inputs per target forward\n", suffix_window);
    } else
        suffix_window = 0;

    // the work buffers and the expert cache, a set a GPU
    for (int d = 0; d < n_gpu; ++d) {
    use_dev(d);
    CU(cudaMemGetInfo(&fr, &tot));
    Work& W = g_dev[d].W;
    W.Tm = std::max(chunk, 1);
    W.ctx = ctx;
    W.nk_max = std::min(ctx, ctx);
    // Tokens a layer-major prefill pass (every expert not in VRAM streams in once a pass): 16384 when there is room
    // (a pass's scratch is ~280 KB a token: 4.6 GB, taken from the expert cache), else 4096.
    // (a looped model's prompts go through forward(): forward_prefill_sup has no loop yet)
    // ... nor the resident path's models: a pass borrows cache slots, which would evict experts
    W.T_sup = ((n_gpu == 1 || dual()) && draft_path.empty() && c.n_pass == 1 && !g_fast_want && fr >= (20ULL << 30)) ? (fr >= (60ULL << 30) ? 16384 : 4096) : 0;
    // IK2_SUP=N: tokens a layer-major prefill pass (each pass streams every expert not in the cache once)
    if (W.T_sup > 0 && getenv("IK2_SUP")) W.T_sup = std::max(W.Tm, std::atoi(getenv("IK2_SUP")));
    const size_t Tm = W.Tm, S8 = Tm * c.K;
    const size_t T_buf = std::max(Tm, (size_t) W.T_sup), S_buf = T_buf * c.K;
    W.blk_ld = T_buf;
    for (float** p : {&W.h, &W.r, &W.tmp})
        *p = work_alloc<float>(T_buf * C);
    for (float** p : {&W.xq, &W.xk, &W.xv})
        *p = work_alloc<float>(Tm * C);
    W.sink = work_alloc<float>(Tm * c.H);
    W.dyn =
        work_alloc<float>(2 * Tm * c.KV * 4); // (a full layer's dynamic taps: k's, and on the resident path v's beside)
    W.lg_cap = std::max((size_t) 8 * c.H * (size_t) ctx + (size_t) 8 * c.H * 128 * 130, (size_t) 64 << 20);
    const bool fa_bias_on = getenv("IK2_FA_BIAS") && atoi(getenv("IK2_FA_BIAS")) && c.d_rel == 16 && (g_kv_fp8 || !k::fa_wgmma());
    const bool relb_want = !getenv("IK2_RELB") || std::atoi(getenv("IK2_RELB"));
    const bool flash_only = g_flash && c.D == 128 && (fa_bias_on || relb_want);
    if (flash_only && g_fast_want) {
        static const bool batch_pf = getenv("IK2_BATCH_PREFILL") && atoi(getenv("IK2_BATCH_PREFILL"));
        const size_t batch_lg = batch_pf ? (size_t) Tm * c.K * std::max(C, (size_t) c.F) / 2 : 0;
        const size_t min_lg = std::max({(size_t) 16 << 20, batch_lg, k::attn_block_scratch(c.H, kBlockMax, g_mma_split),
                                        (size_t) std::max(1, g_parallel) * k::attn_decode_mma_scratch(c.H, g_mma_split),
                                        (size_t) 8 * c.H * 128 * 130});
        W.lg_cap = stage_cold ? std::max((size_t) 64 << 20, min_lg) : min_lg;
    }
    W.lg = work_alloc<float>(W.lg_cap, 72ULL << 20);
    W.gu32_bytes = 4 * std::max({S8 * 2 * (size_t) c.F,
                  Tm * std::max<size_t>(2 * HD + 2 * KD + (size_t) c.H * c.d_rel + c.H,
                                        (2 * HD + (size_t) c.H * c.d_rel + c.H) + 2 * (KD + (size_t) c.KV * 4)),
                  T_buf * 2 * (size_t) c.F, (W.lg_cap + 1) / 2});
    W.gu32 = work_alloc<float>(W.gu32_bytes / 4);
    W.qkv = W.gu32;
    W.lg16 = (uint16_t*) W.gu32;
    // Non-overlapping phase aliasing on single-GPU resident flash path (reclaims ~376 MiB VRAM -> >2 GiB free at 130K):
    //   * W.q/gate/o live only during attention after W.qkv (strictly disjoint upper half of W.gu32, dead during MoE).
    //   * W.kk/vv/kconv/vconv/rr live only during attention [32..102 MiB) of W.lg (disjoint from [0..32 MiB) flash
    //     scratch AND [108..144 MiB) W.lp_msg[3], and dead during MoE batch_pf sorted_input).
    //   * W.ex16 aliases W.q (never live during attention).
    const size_t qkv_max_f = Tm * std::max<size_t>(
        2 * HD + 2 * KD + (size_t) c.H * c.d_rel + c.H,
        (2 * HD + (size_t) c.H * c.d_rel + c.H) + 2 * (KD + (size_t) c.KV * 4));
    const size_t qkv_pad_f = (qkv_max_f + 63) & ~(size_t) 63;
    const bool alias_qgo = flash_only && g_fast_want && W.T_sup == 0 && !dual() &&
                           W.gu32_bytes >= (qkv_pad_f + 3 * Tm * HD) * sizeof(float);
    if (alias_qgo) {
        W.q = W.gu32 + qkv_pad_f;
        W.gate = W.q + Tm * HD;
        W.o = W.gate + Tm * HD;
    } else {
        W.q = work_alloc<float>(Tm * HD);
        W.gate = work_alloc<float>(Tm * HD);
        W.o = work_alloc<float>(Tm * HD);
    }
    const size_t fa_res_f = 8ULL << 20;   // 32 MiB reserved at W.lg[0..32 MiB) for attn_flash / attn_block_mma
    const size_t kv_alias_f = 4 * Tm * KD + Tm * (size_t) c.H * c.d_rel;
    const bool alias_lg_kv = flash_only && g_fast_want && W.T_sup == 0 && !dual() && !stage_cold &&
                             W.lg_cap >= fa_res_f + kv_alias_f + (c.n_pass > 1 ? Tm * C : 0) &&
                             fa_res_f >= k::attn_block_scratch(c.H, kBlockMax, g_mma_split) &&
                             fa_res_f >= (size_t) std::max(1, g_parallel) * k::attn_decode_mma_scratch(c.H, g_mma_split);
    if (alias_lg_kv) {
        W.fa_lg_cap = fa_res_f;
        W.kk = W.lg + fa_res_f;
        W.vv = W.kk + Tm * KD;
        W.kconv = W.vv + Tm * KD;
        W.vconv = W.kconv + Tm * KD;
        W.rr = W.vconv + Tm * KD;
    } else {
        W.fa_lg_cap = W.lg_cap;
        W.kk = work_alloc<float>(Tm * KD);
        W.vv = work_alloc<float>(Tm * KD);
        W.kconv = work_alloc<float>(Tm * KD);
        W.vconv = work_alloc<float>(Tm * KD);
        W.rr = work_alloc<float>(Tm * c.H * c.d_rel);
    }
    W.blocks = work_alloc<float>((size_t)(c.n_layer / c.block + 1) * T_buf * C);
    W.x16 = work_alloc<uint16_t>(Tm * std::max(C, HD)), W.xk16 = work_alloc<uint16_t>(Tm * C),
    W.xv16 = work_alloc<uint16_t>(Tm * C);
    if (W.T_sup > 0 || dual()) W.xq16_sup = work_alloc<uint16_t>(T_buf * C);
    if (relb_want && !(flash_only && fa_bias_on)) {
        W.relb_ext = std::max(c.extent, c.extent_swa);
        W.relb = work_alloc<float>((size_t)Work::kRelbRows * c.H * W.relb_ext);
    }
    if (g_kv_fp8 && !(flash_only && g_fast_want)) {
        W.kv_tmp_cap = std::min(ctx, 32768);
        W.kv_k16 = work_alloc<uint16_t>((size_t)W.kv_tmp_cap * KD);
        W.kv_v16 = work_alloc<uint16_t>((size_t)W.kv_tmp_cap * KD);
    }
    W.pos = work_alloc<int>(T_buf);
    W.rlog = work_alloc<float>(T_buf * c.E), W.route_d = work_alloc<int>(S_buf * 2);
    if (alias_qgo && W.lg_cap * sizeof(float) >= T_buf * C * sizeof(uint16_t))
        W.ex16 = (uint16_t*) W.lg;
    else
        W.ex16 = work_alloc<uint16_t>(T_buf * C);
    W.w16 = work_alloc<uint16_t>((size_t)2 * c.F * C); // (one expert's tokens)
    W.h16 = work_alloc<uint16_t>(std::max<size_t>(64, T_buf) * c.F);
    W.y32 = work_alloc<float>(std::max<size_t>(64, T_buf) * C);
    if (g_tp)
        W.tp_h = work_alloc<uint16_t>(std::max<size_t>(64, S_buf) *
                                      c.F); // (one expert's tokens; the token path's <= 64 rows)
    W.wtr = work_alloc<float>(S_buf);
    W.sg = work_alloc<float>(S_buf), W.su = work_alloc<float>(S_buf), W.wt = work_alloc<float>(S_buf);
    W.gidx = work_alloc<int>(S_buf), W.inv = work_alloc<int>(S_buf);
    W.blob = work_alloc<const uint8_t*>(S8), W.tok = work_alloc<int>(S8);
    for (int i = 0; i < Work::kPackRing; ++i) {
        CU(cudaHostAlloc(&W.pack_h[i], 8192, cudaHostAllocPortable));
        W.pack_d[i] = work_alloc<uint8_t>(8192);
        if (g_pool) CU(cudaHostAlloc(&W.y_h[i], (size_t) 64 * C * 4, cudaHostAllocPortable));
    }
    W.T_host = (int) std::max<size_t>(T_buf, W.T_sup > 0 ? (size_t) ctx : 0);   // (a lent scratch can take up to ctx)
    const size_t S_host = (size_t) W.T_host * c.K;
    for (int i = 0; i < 2; ++i) {
        CU(cudaHostAlloc(&W.gidx_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.inv_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.sg_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.su_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.wt_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.wtr_h[i], S_host * 4, cudaHostAllocPortable));
    }
    CU(cudaHostAlloc(&W.x_h, (size_t) 8 * C * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.emb_h, Tm * C * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.pos_h, (size_t) W.T_host * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.route_h, S_host * 8, cudaHostAllocPortable));
    W.argmax_d = work_alloc<int>(Tm);
    CU(cudaHostAlloc(&W.argmax_h, Tm * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.logits_h, (size_t) c.n_rows * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.cand_h, (size_t) (2 + 2 * kCandCap) * 4, cudaHostAllocPortable));
    {   // (IK2_RG_SLOTS: the slots - tokens x picks - up to which a prompt's experts go by groups; 0: never)
        // (96 tokens by default: past ~128 the FP16 GEMMs are the faster way)
        const int want = getenv("IK2_RG_SLOTS") ? std::atoi(getenv("IK2_RG_SLOTS")) : 96 * c.K;
        W.rg_slots = std::max(0, std::min(want, (int) std::max<size_t>(64, T_buf)));
        W.rg_groups = c.E + W.rg_slots / k::kGroupMax;
        W.rg_bytes = (size_t) W.rg_groups * (8 + 4 + 8 * k::kGroupMax) + (size_t) W.rg_slots * 16;
        CU(cudaHostAlloc(&W.rg_h, W.rg_bytes, cudaHostAllocPortable));
        W.rg_d = work_alloc<uint8_t>(W.rg_bytes);
    }
    W.cand_d = work_alloc<int>(2 + 2 * kCandCap);
    W.cand_part = work_alloc<int>(k::cand_scratch(c.n_vocab));
    const int n_ev = (c.E + Work::kMissBatch - 1) / Work::kMissBatch;
    W.miss_ev.resize(n_ev);
    for (int i = 0; i < n_ev; ++i) CU(cudaEventCreateWithFlags(&W.miss_ev[i], cudaEventDisableTiming));
    for (int r = 0; r < Work::kPfRing; ++r) {
        W.pf_evs[r].resize(n_ev);
        for (int i = 0; i < n_ev; ++i) CU(cudaEventCreateWithFlags(&W.pf_evs[r][i], cudaEventDisableTiming));
    }
    W.cnt.assign(c.E + 1, 0);
    W.start.assign(c.E + 1, 0);
    W.fill.assign(c.E + 1, 0);
    W.hit_exps.reserve(c.E);
    W.miss_exps.reserve(c.E);
    W.slot_ptrs.assign(c.E, nullptr);
    W.seen_stamp.assign(c.E, 0);
    W.gi_stamp.assign(c.E, 0);
    W.seen_late.assign(c.E, 0);
    W.gi_idx.assign(c.E, 0);
    W.logits = dalloc<float>((size_t) 16 * c.n_rows);
    if (c.n_pass > 1) {
        W.lp_pre = work_alloc<float>(Tm * C);
        W.lp_bank = work_alloc<float>((size_t)(n_core / c.block) * Tm *
                                      C); // (the pass's blocks after its first, its final stream)
        // W.lp_msg [4*Tm*C]: [0..2] consumed before QKV/attn; [3] at [3*Tm*C .. 4*Tm*C) strictly above W.lg attention
        // scratch [0..32 MiB) and aliased kk/vv/kconv/vconv/rr [32..102 MiB), consumed before MoE batch_pf.
        if (alias_lg_kv && W.lg_cap >= 4 * Tm * C && 3 * Tm * C >= fa_res_f + kv_alias_f) {
            W.lp_msg = W.lg;
            W.lp_msg3 = W.lg + 3 * Tm * C;
        } else {
            W.lp_msg = work_alloc<float>(4 * Tm * C);
            W.lp_msg3 = nullptr;
        }
        W.lp_msg_all = dalloc<float>((size_t) n_core * 4 * C);
        W.lp_g = work_alloc<float>(3 * Tm * (2 * (size_t)c.rank + 2));
        // lp_in [3*Tm*C], lp_f [2*Tm*C], lp_a [3*Tm*rank] never overlap with gu32/qkv (used before QKV/MoE GEMMs)
        const size_t lp_alias_floats = 5 * Tm * C + 3 * Tm * (size_t) c.rank;
        if (W.gu32_bytes >= lp_alias_floats * sizeof(float)) {
            W.lp_in = W.gu32;
            W.lp_f = W.lp_in + 3 * Tm * C;
            W.lp_a = W.lp_f + 2 * Tm * C;
        } else {
            W.lp_in = work_alloc<float>(3 * Tm * C);
            W.lp_a = work_alloc<float>(3 * Tm * (size_t)c.rank);
            W.lp_f = work_alloc<float>(2 * Tm * C);
        }
    }
    W.sync_d = dalloc<int>(1024);
    CU(cudaMemset(W.sync_d, 0, 1024 * sizeof(int)));
    for (auto& Vi : M.V) {   // the conv histories start at zero
        if (M.L[Vi.l].dev != d) continue;
        CU(cudaMemset(Vi.h_k, 0, (size_t) g_parallel * 3 * KD * 4));
        CU(cudaMemset(Vi.h_v, 0, (size_t) g_parallel * 3 * KD * 4));
        CU(cudaMemset(Vi.h_attn, 0, (size_t) g_parallel * 3 * C * 4));
        CU(cudaMemset(Vi.h_mlp, 0, (size_t) g_parallel * 3 * C * 4));
    }
    ExpertCache& EC = g_dev[d].EC;
    CU(cudaMemGetInfo(&fr, &tot));
    // (what is left free: 2 GiB beside a cache that streams experts in and out; a quarter of one when every expert
    //  stays in VRAM - nothing more is allocated but a token's graph)
    // (IK2_ROOM_MIB overrides the streaming reserve: an 8 GB card has no 2 GiB to spare beside the cache)
    const size_t room = getenv("IK2_ROOM_MIB") ? (size_t) std::max(0, atoi(getenv("IK2_ROOM_MIB"))) << 20
                        : g_fast_want         ? (size_t) 256 << 20
                                              : (size_t) 2 << 30;
    const size_t budget = std::min((size_t) (cache_gb * 1073741824.0), fr > room ? fr - room : (size_t) 0);
    EC.tp = g_tp ? d : -1;
    EC.init(M.L, dual() ? -1 : d, c.n_layer, c.E, budget);
    std::printf("expert cache, GPU %d: %d slots across %zu pools (%.1f GiB); load %.1f s in all\n", d, EC.total_slots(),
                EC.pools.size(), EC.total_bytes() / 1073741824.0, now() - t_start);
    for (size_t p = 0; p < EC.pools.size(); ++p)
        std::printf("  pool %zu: %d slots of %.1f MiB (%.1f GiB, %d layers)\n", p, EC.pools[p].n_slots,
                    EC.pools[p].slot_bytes / 1048576.0,
                    (double) EC.pools[p].n_slots * EC.pools[p].slot_bytes / 1073741824.0, EC.pools[p].n_layers);
    const char* wf = getenv("IK2_WARM");
    if ((wf && *wf) || g_ep) {   // the cache filled with the most picked experts (IK2_POP_OUT's file or all owned for EP)
        FILE* in = (wf && *wf) ? std::fopen(wf, "rb") : nullptr;
        int32_t hdr[2] = {0, 0};
        std::vector<uint64_t> cnt;
        if (in && std::fread(hdr, 4, 2, in) == 2 && hdr[0] == c.n_layer && hdr[1] == c.E) {
            cnt.resize((size_t) c.n_layer * c.E);
            if (std::fread(cnt.data(), 8, cnt.size(), in) != cnt.size()) cnt.clear();
        }
        if (in) std::fclose(in);
        if (cnt.empty() && g_ep) cnt.assign((size_t) c.n_layer * c.E, 1);
        if (cnt.empty()) {
            std::printf("warm: the cache starts empty\n");
        } else {
            const double tw = now();
            const uint64_t m0 = EC.misses, b0 = EC.bytes_up;
            int n = 0;
            for (size_t p = 0; p < EC.pools.size(); ++p) {
                std::vector<int> idx;
                for (int l = 0; l < c.n_layer; ++l)
                    if (EC.layer_pool[l] == (int) p)
                        for (int e = 0; e < c.E; ++e)
                            if (!g_ep || ep_owner(l, e) == d) idx.push_back(l * c.E + e);
                // the most picked first; the chosen ones then go in least picked first, so that the evictions that
                // start from the oldest take the least picked
                std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
                const int k = std::min((int) idx.size(), EC.pools[p].n_active);
                for (int i = k - 1; i >= 0; --i) {
                    const int l = idx[i] / c.E, e = idx[i] % c.E;
                    EC.get(M.L[l], l, e, EC.tick, g_cs, nullptr, true, true);
                    ++n;
                }
            }
            CU(cudaStreamSynchronize(g_cs));
            ++EC.tick;   // (taken in the tick the first prefetch uses, they would all count as in use: none evictable)
            // the profile also seeds the prefetch's picture of which experts a pass uses (W.use, as 100k picks a
            // layer): without it the first long-enough request prefetches all 18k experts
            W.use.assign((size_t) c.n_layer * c.E, 0), W.use_tot.assign(c.n_layer, 0);
            for (int l = 0; l < c.n_layer; ++l) {
                long double sum = 0;
                for (int e = 0; e < c.E; ++e) sum += cnt[(size_t) l * c.E + e];
                if (sum <= 0) continue;
                for (int e = 0; e < c.E; ++e) {
                    W.use[(size_t) l * c.E + e] = (uint64_t) (100000.0L * cnt[(size_t) l * c.E + e] / sum + 0.5L);
                    W.use_tot[l] += W.use[(size_t) l * c.E + e];
                }
            }
            std::printf("warm: %d experts (%.1f GiB) copied in %.1f s\n", n, (EC.bytes_up - b0) / 1073741824.0,
                        now() - tw);
            EC.misses = m0, EC.bytes_up = b0;
        }
    }
    if (g_fast_want && d == 0) {   // the resident path: every expert in now, and where each is on the device
        auto blocks = [](const Mat& m) { return m.raw || m.q8; };   // (kept as the GGUF's blocks, whole or planar)
        bool all = !EC.pools.empty(), raw = blocks(M.out_w);
        for (const auto& P : EC.pools) all = all && P.n_active >= P.n_layers * c.E;
        for (const auto& Ly : M.L)
            raw = raw && blocks(Ly.wo) && (Ly.sliding ? blocks(Ly.wqkvrg) : (blocks(Ly.wqrg) && blocks(Ly.wk) && blocks(Ly.wv)));
        if (all && raw) {
            const double tw = now();
            const uint64_t m0 = EC.misses, b0 = EC.bytes_up;
            struct LoadJob {
                int l, e;
                uint8_t* dst;
                size_t sb;
            };
            std::vector<LoadJob> jobs;
            jobs.reserve((size_t) c.n_layer * c.E);
            for (int l = 0; l < c.n_layer; ++l) {
                const size_t sb = EC.pools[EC.layer_pool[l]].slot_bytes;
                for (int e = 0; e < c.E; ++e) {
                    if (!EC.has(l, e)) {
                        uint8_t* dst = EC.get(M.L[l], l, e, EC.tick, g_cs, nullptr, false, true);
                        jobs.push_back({l, e, dst, sb});
                    }
                }
            }
            const int n = (int) jobs.size();
            if (n > 0 && host_mmap && EC.tp < 0) {
                // Double-buffered pinned staging ring (2 x 64 MiB, reusing g_dense_pin) filled sequentially per tensor
                // role by 3 persistent worker threads and scattered into expert slots via cudaMemcpy2DAsync (~11.5-12.5
                // GB/s H2D vs ~6.8 GB/s with 3-role scattered memcpy across 180 MiB tensor offsets).
                constexpr size_t kStageB = 64ULL << 20;
                uint8_t* stg[2] = {nullptr, nullptr};
                bool own_stg[2] = {false, false};
                cudaEvent_t ev[2] = {nullptr, nullptr};
                bool pinned_ok = true;
                for (int i = 0; i < 2; ++i) {
                    if (g_dense_pin[i] && g_dense_pin_bytes >= kStageB) {
                        stg[i] = g_dense_pin[i];
                    } else if (cudaHostAlloc(&stg[i], kStageB, cudaHostAllocPortable) == cudaSuccess) {
                        own_stg[i] = true;
                    } else {
                        cudaGetLastError();
                        pinned_ok = false;
                        break;
                    }
                    CU(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming));
                }
                if (pinned_ok) {
                    const int n_th = std::min(3, std::max(1, threads));
                    std::mutex mtx;
                    std::condition_variable cv_go, cv_done;
                    int gen = 0, busy = 0;
                    bool stop_pool = false;
                    const uint8_t* cur_src = nullptr;
                    uint8_t* cur_stg = nullptr;
                    size_t cur_bytes = 0;
                    int cur_th = 1;
                    auto run_seq = [&](int t_id) {
                        const size_t a = (cur_bytes * (size_t) t_id) / (size_t) cur_th;
                        const size_t b = (cur_bytes * (size_t) (t_id + 1)) / (size_t) cur_th;
                        if (b > a) std::memcpy(cur_stg + a, cur_src + a, b - a);
                    };
                    std::vector<std::thread> pool;
                    pool.reserve(n_th > 1 ? n_th - 1 : 0);
                    for (int t = 1; t < n_th; ++t) {
                        pool.emplace_back([&, t]() {
                            int seen = 0;
                            while (true) {
                                std::unique_lock<std::mutex> lk(mtx);
                                cv_go.wait(lk, [&] { return stop_pool || gen != seen; });
                                if (stop_pool) return;
                                seen = gen;
                                const int active = cur_th;
                                lk.unlock();
                                if (t < active) run_seq(t);
                                lk.lock();
                                if (--busy == 0) cv_done.notify_one();
                            }
                        });
                    }
                    auto parallel_copy = [&](uint8_t* dst_stg, const uint8_t* src, size_t bytes) {
                        cur_stg = dst_stg;
                        cur_src = src;
                        cur_bytes = bytes;
                        cur_th = (bytes >= (1ULL << 20)) ? n_th : 1;
                        if (cur_th > 1) {
                            {
                                std::lock_guard<std::mutex> lk(mtx);
                                busy = n_th - 1;
                                ++gen;
                            }
                            cv_go.notify_all();
                            run_seq(0);
                            std::unique_lock<std::mutex> lk(mtx);
                            cv_done.wait(lk, [&] { return busy == 0; });
                        } else {
                            run_seq(0);
                        }
                    };
                    int cur = 0;
                    for (int i0 = 0; i0 < n;) {
                        // Group contiguous runs of experts within the same layer so each role tensor is copied sequentially
                        const int l = jobs[i0].l;
                        const size_t sb = jobs[i0].sb;
                        const int e_start = jobs[i0].e;
                        uint8_t* dst0 = jobs[i0].dst;
                        int i1 = i0 + 1;
                        while (i1 < n && jobs[i1].l == l && jobs[i1].e == e_start + (i1 - i0) &&
                               jobs[i1].dst == dst0 + (size_t) (i1 - i0) * sb) {
                            ++i1;
                        }
                        const int run_e = i1 - i0;
                        const Layer& Ly = M.L[l];
                        struct Span { const uint8_t* src; size_t row_b; size_t dst_off; };
                        Span spans[3];
                        int n_spans = 0;
                        bool span_ok = true;
                        if (Ly.host[1] == Ly.host[0] + Ly.eb[0] && Ly.stride[0] == Ly.eb[0] + Ly.eb[1] &&
                            Ly.stride[1] == Ly.stride[0] && Ly.stride[2] == Ly.eb[2]) {
                            spans[n_spans++] = {Ly.host[0] + (size_t) e_start * Ly.stride[0], Ly.eb[0] + Ly.eb[1], 0};
                            spans[n_spans++] = {Ly.host[2] + (size_t) e_start * Ly.stride[2], Ly.eb[2], Ly.eb[0] + Ly.eb[1]};
                        } else if (Ly.stride[0] == Ly.eb[0] && Ly.stride[1] == Ly.eb[1] && Ly.stride[2] == Ly.eb[2]) {
                            spans[n_spans++] = {Ly.host[0] + (size_t) e_start * Ly.stride[0], Ly.eb[0], 0};
                            spans[n_spans++] = {Ly.host[1] + (size_t) e_start * Ly.stride[1], Ly.eb[1], Ly.eb[0]};
                            spans[n_spans++] = {Ly.host[2] + (size_t) e_start * Ly.stride[2], Ly.eb[2], Ly.eb[0] + Ly.eb[1]};
                        } else {
                            span_ok = false;
                        }
                        if (!span_ok) {
                            for (int k = i0; k < i1; ++k) EC.copy_in(Ly, jobs[k].e, jobs[k].dst, g_cs);
                            i0 = i1;
                            continue;
                        }
                        for (int sp = 0; sp < n_spans; ++sp) {
                            const size_t row_b = spans[sp].row_b;
                            const size_t per_b = std::max<size_t>(1, kStageB / row_b);
                            for (int oe = 0; oe < run_e; oe += (int) per_b) {
                                const int cnt = std::min((int) per_b, run_e - oe);
                                const size_t chunk_b = (size_t) cnt * row_b;
                                CU(cudaEventSynchronize(ev[cur]));
                                parallel_copy(stg[cur], spans[sp].src + (size_t) oe * row_b, chunk_b);
                                CU(cudaMemcpy2DAsync(dst0 + (size_t) oe * sb + spans[sp].dst_off, sb, stg[cur], row_b,
                                                     row_b, (size_t) cnt, cudaMemcpyHostToDevice, g_cs));
                                CU(cudaEventRecord(ev[cur], g_cs));
                                EC.bytes_up += chunk_b;
                                cur ^= 1;
                            }
                        }
                        i0 = i1;
                    }
                    CU(cudaStreamSynchronize(g_cs));
                    if (!pool.empty()) {
                        {
                            std::lock_guard<std::mutex> lk(mtx);
                            stop_pool = true;
                        }
                        cv_go.notify_all();
                        for (auto& w : pool) w.join();
                    }
                } else {
                    for (const auto& jb : jobs) EC.copy_in(M.L[jb.l], jb.e, jb.dst, g_cs);
                    CU(cudaStreamSynchronize(g_cs));
                }
                for (int i = 0; i < 2; ++i) {
                    if (ev[i]) cudaEventDestroy(ev[i]);
                    if (own_stg[i] && stg[i]) cudaFreeHost(stg[i]);
                }
            } else {
                for (const auto& jb : jobs) EC.copy_in(M.L[jb.l], jb.e, jb.dst, g_cs);
                CU(cudaStreamSynchronize(g_cs));
            }
            const double dt_res = now() - tw;
            const double copied_bytes = (double) (EC.bytes_up - b0);
            ++EC.tick;
            for (int l = 0; l < c.n_layer; ++l) {
                Layer& Ly = M.L[l];
                const auto& P = EC.pools[EC.layer_pool[l]];
                std::vector<const uint8_t*> tab(c.E);
                for (int e = 0; e < c.E; ++e) tab[e] = P.data + (size_t) EC.loc[(size_t) l * c.E + e] * P.slot_bytes;
                if (stage_cold)
                    Ly.tier_cold = dalloc<uint8_t>(c.E);
                Ly.tab_blob = dalloc<const uint8_t*>(c.E);
                CU(cudaMemcpy(Ly.tab_blob, tab.data(), (size_t) c.E * sizeof(void*), cudaMemcpyHostToDevice));
                Ly.tab_h = tab;
                for (int r = 0; r < 3; ++r)
                    if (!Ly.scale[r].empty()) Ly.tab_sc[r] = dev_f32(Ly.scale[r]);
            }
            EC.misses = m0, EC.bytes_up = b0;
            g_fast = true;
            std::printf("resident: every expert in VRAM (%d copied, %.2f GiB in %.2f s, %.2f GB/s H2D); tokens take the resident path%s\n",
                        n, copied_bytes / 1073741824.0, dt_res, dt_res > 0 ? copied_bytes / (dt_res * 1e9) : 0.0,
                        g_graph ? ", a CUDA graph each" : "");
        } else {
            if (!all) {   // (the estimate said yes, the VRAM left after the dense weights and the drafter said no)
                size_t short_b = 0;
                int have = 0, want = 0;
                for (const auto& P : EC.pools) {
                    have += P.n_active, want += P.n_layers * c.E;
                    if (P.n_active < P.n_layers * c.E) short_b += (size_t) (P.n_layers * c.E - P.n_active) * P.slot_bytes;
                }
                size_t per = 0;   // (the K / V bytes of a context position)
                for (int l = 0; l < c.n_layer; ++l)
                    if (!c.sliding[l] && !g_kv_managed)
                        per += (size_t) (l >= c.core0 && l < c.core1 ? c.n_pass : 1) * c.KV * c.D * (g_kv_fp8 ? 1 : 2) * 2;
                const long less = per ? (long) ((short_b + ((size_t) 256 << 20)) / per + 4095) / 4096 * 4096 : 0;
                char m[400];
                std::snprintf(m, sizeof m, "resident path off: the expert cache holds %d of %d experts (%.2f GiB short)%s;"
                              " decode runs at about half speed%s. --max-context %ld or lower keeps them all in VRAM",
                              have, want, short_b / 1073741824.0, drafter ? " beside the drafter" : "",
                              drafter ? " and the drafter is off" : "", std::max(4096L, (long) ctx - less));
                note(m);
            } else {
                std::printf("resident path off: a dense matrix is not kept as blocks\n");
            }
        }
    }
    std::fflush(stdout);
    }
    for (int i = 0; i < 2; ++i)
        if (g_dense_pin[i]) cudaFreeHost(g_dense_pin[i]), g_dense_pin[i] = nullptr;
    g_dense_pin_bytes = 0;
    if (g_managed_experts) {
        CU(cudaStreamSynchronize(g_s));
        size_t remaining = 0, total = 0;
        CU(cudaMemGetInfo(&remaining, &total));
        // An image encoder can start on demand after the engine comes up.
        const size_t reserve =
            (size_t)(getenv("IK2_HEADROOM_MIB") ? std::max(0, atoi(getenv("IK2_HEADROOM_MIB"))) : 1536) << 20;
        g_kv_room = remaining > reserve ? remaining - reserve : 0;
    }
    // the caches' counters, summed over the GPUs
    auto ec_sum = [&](auto f) {
        double v = 0;
        for (auto& D : g_dev) v += (double) f(D.EC);
        return v;
    };

    if (serve && serve_maya && g_parallel > 1) {
        // Multi-slot continuous batching server (--serve --parallel N): speaks Maya's multi protocol
        // ("READY <ctx> stop multi=<N>", GEN/GENI with rid=<id>, PP/T/DONE/ERR with <rid>, STOP <rid>, STOP, QUIT).
        // Global visits share a paged KV pool (g_kv_total_pages x 256 positions); sliding visits and conv histories
        // live per slot [0 .. g_parallel - 1].
        if (eos_ids.empty()) {
            if (const auto* e = S.get("tokenizer.ggml.eos_token_id")) eos_ids.push_back((int) e->u);
            eos_ids.push_back(199999);
        }
#ifndef _WIN32
        std::signal(SIGPIPE, SIG_IGN);
#endif
#ifdef SIGUSR1   // (Windows has no SIGUSR1: the single-request path guards it the same way)
        std::signal(SIGUSR1, on_usr1);
#endif

        auto parse_ints = [](const std::string& t) {
            std::vector<int> v;
            v.reserve(t.size() / 5 + 1);
            for (const char* p = t.c_str(); *p;) {
                if (*p == '-' && p[1] == 0) break;
                bool neg = false;
                if (*p == '-') {
                    neg = true;
                    ++p;
                }
                int val = 0;
                while ((unsigned) (*p - '0') < 10u) val = val * 10 + (*p++ - '0');
                v.push_back(neg ? -val : val);
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
            return v;
        };

        struct Snap {
            int pos = -1;
            std::vector<int> pages;
            std::vector<int> hist;
            std::vector<uint64_t> hist_sig;
            std::vector<float> last_logits;
            std::vector<uint8_t> draft_local;
            bool draft_valid = false;
            std::vector<std::vector<float>> h;
            std::vector<std::vector<uint8_t>> kv_k, kv_v;
        };
        struct Slot {
            bool busy = false;
            uint64_t last_used = 0;
            std::vector<int> pages;
            std::vector<int> hist;
            std::vector<uint64_t> hist_sig;
            std::vector<float> last_logits;
            std::vector<Snap> snaps;
            int snap_next = 0;
            uint8_t* draft_dev = nullptr;
            int draft_pos = -1;
            SpecCtl sctl;
            int sctl_rid = -1;
        };
        const size_t kv_elem_b = g_kv_fp8 ? 1 : 2;
        const size_t draft_local_b = drafter ? ik2::draft::local_context_bytes(drafter) : 0;
        const int snaps_per_slot = 4;
        const int cfg_wmax = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, kBlockMax) : kBlockMax;
        const bool cfg_adapt = !(getenv("IK2_DRAFT_ADAPT") && !atoi(getenv("IK2_DRAFT_ADAPT")));
        std::vector<Slot> slots((size_t) g_parallel);
        use_dev(0);
        for (int s = 0; s < g_parallel; ++s) {
            slots[s].sctl.wmax = cfg_wmax;
            slots[s].sctl.adapt = cfg_adapt;
            if (draft_local_b > 0) {
                slots[s].draft_dev = dalloc<uint8_t>(draft_local_b);
                CU(cudaMemsetAsync(slots[s].draft_dev, 0, draft_local_b, g_s));
            }
            slots[s].snaps.resize((size_t) snaps_per_slot);
            for (auto& sn : slots[s].snaps) {
                sn.kv_k.resize(M.V.size());
                sn.kv_v.resize(M.V.size());
                sn.h.reserve(M.V.size() * 4);
                for (size_t l = 0; l < M.V.size(); ++l) {
                    auto& Ly = bind_visit(M, (int) l, s);
                    const size_t cc[4] = {KD, KD, C, C};
                    for (int i = 0; i < 4; ++i) sn.h.emplace_back(3 * cc[i], 0.0f);
                    if (Ly.sliding && Ly.kv_cap < ctx) {
                        const size_t bytes = (size_t) c.window * KD * kv_elem_b;
                        sn.kv_k[l].resize(bytes);
                        sn.kv_v[l].resize(bytes);
                    }
                }
            }
        }
        std::vector<int> free_pages;
        free_pages.reserve((size_t) g_kv_total_pages);
        for (int p = g_kv_total_pages - 1; p >= 0; --p) free_pages.push_back(p);
        std::vector<int> page_ref((size_t) g_kv_total_pages, 0);

        int active_draft_slot = -1;
        std::vector<int> draft_global_hist;
        uint64_t lru_clock = 0;
        double t_exp = 0;

        auto retain_page = [&](int p) {
            if (p >= 0 && p < g_kv_total_pages) ++page_ref[(size_t) p];
        };
        auto release_page = [&](int p) {
            if (p >= 0 && p < g_kv_total_pages) {
                if (--page_ref[(size_t) p] == 0) free_pages.push_back(p);
            }
        };
        auto clear_snap = [&](Snap& sn) {
            if (sn.pos >= 0) {
                for (int p : sn.pages) release_page(p);
                sn.pages.clear();
                sn.hist.clear();
                sn.hist_sig.clear();
                sn.last_logits.clear();
                sn.draft_valid = false;
                sn.pos = -1;
            }
        };
        auto activate_slot_drafter = [&](int sl) {
            if (!drafter || sl < 0 || active_draft_slot == sl) return;
            use_dev(0);
            if (active_draft_slot >= 0 && slots[active_draft_slot].draft_pos >= 0 && slots[active_draft_slot].draft_dev) {
                ik2::draft::copy_local_device(drafter, slots[active_draft_slot].draft_dev, true);
            }
            if (slots[sl].draft_pos > 0 && slots[sl].draft_dev) {
                ik2::draft::copy_local_device(drafter, slots[sl].draft_dev, false);
            }
            active_draft_slot = sl;
        };
        auto draft_prefix_matches = [&](const std::vector<int>& ids, int n) -> bool {
            return n >= 0 && (int) draft_global_hist.size() >= n &&
                   (int) ids.size() >= n && std::equal(ids.begin(), ids.begin() + n, draft_global_hist.begin());
        };
        auto any_other_busy_drafter = [&](int exclude_s, int min_pos) -> bool {
            for (int s = 0; s < g_parallel; ++s) {
                if (s != exclude_s && slots[s].busy && slots[s].draft_pos > min_pos) return true;
            }
            return false;
        };

        auto sync_slot_pt = [&](int s) {
            if (!g_kv_pt_d || slots[s].pages.empty()) return;
            use_dev(0);
            CU(cudaMemcpyAsync(g_kv_pt_d + (size_t) s * g_kv_max_pages, slots[s].pages.data(),
                               slots[s].pages.size() * sizeof(int), cudaMemcpyHostToDevice, g_s));
        };
        auto trim_slot_pages = [&](int s, int keep_tokens) {
            const int keep_pages = keep_tokens > 0 ? (keep_tokens + k::kKvPageSize - 1) / k::kKvPageSize : 0;
            bool changed = false;
            while ((int) slots[s].pages.size() > keep_pages) {
                release_page(slots[s].pages.back());
                slots[s].pages.pop_back();
                changed = true;
            }
            if (changed) sync_slot_pt(s);
        };
        auto snap_copy = [&](int s, Snap& sn, bool save) {
            const size_t cc[4] = {KD, KD, C, C};
            const cudaMemcpyKind kv_dir = save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
            const size_t row_b = (size_t) KD * kv_elem_b;
            for (size_t l = 0; l < M.V.size(); ++l) {
                Layer& Ly = bind_visit(M, (int) l, s);
                use_dev(Ly.dev);
                float* hs[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                for (int i = 0; i < 4; ++i) {
                    float* sv = sn.h[l * 4 + i].data();
                    CU(cudaMemcpyAsync(save ? sv : hs[i], save ? hs[i] : sv, 3 * cc[i] * 4, kv_dir, g_s));
                }
                if (sn.pos > 0 && Ly.sliding && Ly.kv_cap < ctx) {
                    const int w = std::min(sn.pos, c.window);
                    const int k_start = sn.pos - w;
                    const int s0 = k_start % Ly.kv_cap;
                    const int n1 = std::min(w, Ly.kv_cap - s0);
                    const int n2 = w - n1;
                    uint8_t* dk = g_kv_fp8 ? Ly.kc8 : (uint8_t*) Ly.kc;
                    uint8_t* dv = g_kv_fp8 ? Ly.vc8 : (uint8_t*) Ly.vc;
                    uint8_t* hk = sn.kv_k[l].data();
                    uint8_t* hv = sn.kv_v[l].data();
                    CU(cudaMemcpyAsync(save ? hk : dk + (size_t) s0 * row_b, save ? dk + (size_t) s0 * row_b : hk,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    CU(cudaMemcpyAsync(save ? hv : dv + (size_t) s0 * row_b, save ? dv + (size_t) s0 * row_b : hv,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    if (n2 > 0) {
                        CU(cudaMemcpyAsync(save ? hk + (size_t) n1 * row_b : dk,
                                           save ? dk : hk + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                        CU(cudaMemcpyAsync(save ? hv + (size_t) n1 * row_b : dv,
                                           save ? dv : hv + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                    }
                }
            }
            for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
        };
        auto slot_holds_any_pages = [&](int s) -> bool {
            if (!slots[s].pages.empty()) return true;
            for (const auto& sn : slots[s].snaps)
                if (sn.pos >= 0 && !sn.pages.empty()) return true;
            return false;
        };
        auto reset_slot = [&](int s) {
            for (auto& sn : slots[s].snaps) clear_snap(sn);
            for (int vis = 0; vis < (int) M.V.size(); ++vis) {
                Layer& Ly = bind_visit(M, vis, s);
                use_dev(Ly.dev);
                CU(cudaMemsetAsync(Ly.h_k, 0, 3 * KD * 4, g_s));
                CU(cudaMemsetAsync(Ly.h_v, 0, 3 * KD * 4, g_s));
                CU(cudaMemsetAsync(Ly.h_attn, 0, 3 * C * 4, g_s));
                CU(cudaMemsetAsync(Ly.h_mlp, 0, 3 * C * 4, g_s));
            }
            slots[s].hist.clear();
            slots[s].hist_sig.clear();
            slots[s].last_logits.clear();
            trim_slot_pages(s, 0);
            slots[s].draft_pos = -1;
            if (active_draft_slot == s) active_draft_slot = -1;
        };
        auto evict_idle_slot = [&](int exclude_slot) -> bool {
            int victim = -1;
            for (int s = 0; s < g_parallel; ++s) {
                if (s == exclude_slot || slots[s].busy || !slot_holds_any_pages(s)) continue;
                if (victim < 0 || slots[s].last_used < slots[victim].last_used) victim = s;
            }
            if (victim < 0) return false;
            reset_slot(victim);
            return true;
        };
        auto alloc_fresh_page = [&](int exclude_slot) -> int {
            while (free_pages.empty() && evict_idle_slot(exclude_slot)) {}
            if (free_pages.empty()) {
                for (int pass = 0; pass < 2 && free_pages.empty(); ++pass) {
                    for (int s = 0; s < g_parallel && free_pages.empty(); ++s) {
                        if (pass == 0 && s == exclude_slot) continue;
                        for (auto& sn : slots[s].snaps) {
                            if (sn.pos >= 0) {
                                clear_snap(sn);
                                if (!free_pages.empty()) break;
                            }
                        }
                    }
                }
            }
            if (free_pages.empty()) return -1;
            const int p = free_pages.back();
            free_pages.pop_back();
            page_ref[(size_t) p] = 1;
            return p;
        };
        auto cow_page = [&](int s, int lp) -> bool {
            if (lp < 0 || lp >= (int) slots[s].pages.size()) return false;
            const int old_p = slots[s].pages[(size_t) lp];
            if (page_ref[(size_t) old_p] <= 1) return true;
            const int new_p = alloc_fresh_page(s);
            if (page_ref[(size_t) old_p] <= 1) {
                if (new_p >= 0) release_page(new_p);
                return true;
            }
            if (new_p < 0) return false;
            const size_t page_b = (size_t) k::kKvPageSize * KD * kv_elem_b;
            for (int vis = 0; vis < (int) M.V.size(); ++vis) {
                Visit& Vi = M.V[vis];
                if (M.L[Vi.l].sliding) continue;
                use_dev(M.L[Vi.l].dev);
                uint8_t* bk = g_kv_fp8 ? Vi.kc8 : (uint8_t*) Vi.kc;
                uint8_t* bv = g_kv_fp8 ? Vi.vc8 : (uint8_t*) Vi.vc;
                CU(cudaMemcpyAsync(bk + (size_t) new_p * page_b, bk + (size_t) old_p * page_b, page_b,
                                   cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(bv + (size_t) new_p * page_b, bv + (size_t) old_p * page_b, page_b,
                                   cudaMemcpyDeviceToDevice, g_s));
                if (Vi.bbox) {
                    CU(cudaMemcpyAsync(Vi.bbox + (size_t) new_p * KD, Vi.bbox + (size_t) old_p * KD,
                                       (size_t) KD * sizeof(uint32_t), cudaMemcpyDeviceToDevice, g_s));
                }
            }
            use_dev(0);
            release_page(old_p);
            slots[s].pages[(size_t) lp] = new_p;
            return true;
        };
        auto ensure_slot_writable = [&](int s, int write_pos0, int write_pos1) -> bool {
            if (write_pos1 < 0) return true;
            const int need = (write_pos1 >> k::kKvPageShift) + 1;
            if (need > g_kv_max_pages) return false;
            bool changed = false;
            while ((int) slots[s].pages.size() < need) {
                const int p = alloc_fresh_page(s);
                if (p < 0) {
                    if (changed) sync_slot_pt(s);
                    return false;
                }
                slots[s].pages.push_back(p);
                changed = true;
            }
            const int lp0 = std::max(0, write_pos0) >> k::kKvPageShift;
            const int lp1 = write_pos1 >> k::kKvPageShift;
            for (int lp = lp0; lp <= lp1; ++lp) {
                if (page_ref[(size_t) slots[s].pages[(size_t) lp]] > 1) {
                    if (!cow_page(s, lp)) {
                        if (changed) sync_slot_pt(s);
                        return false;
                    }
                    changed = true;
                }
            }
            if (changed) sync_slot_pt(s);
            return true;
        };
        auto save_slot_snap = [&](int s, const std::vector<float>& lo) {
            Slot& sl = slots[s];
            Snap& sn = sl.snaps[(size_t) sl.snap_next];
            sl.snap_next = (sl.snap_next + 1) % (int) sl.snaps.size();
            clear_snap(sn);
            sn.pos = (int) sl.hist.size();
            sn.hist = sl.hist;
            sn.hist_sig = sl.hist_sig;
            sn.last_logits = lo;
            const int keep_pages = sn.pos > 0 ? (sn.pos + k::kKvPageSize - 1) / k::kKvPageSize : 0;
            sn.pages.assign(sl.pages.begin(), sl.pages.begin() + std::min<int>(keep_pages, (int) sl.pages.size()));
            for (int p : sn.pages) retain_page(p);
            snap_copy(s, sn, true);
            if (drafter && sl.draft_pos == sn.pos && draft_local_b > 0) {
                activate_slot_drafter(s);
                sn.draft_local.resize(draft_local_b);
                ik2::draft::save_local_context(drafter, sn.draft_local.data());
                sn.draft_valid = true;
            }
        };
        auto restore_snap_to_slot = [&](int dst_s, int src_s, int snap_i, int req_len) -> int {
            Snap& src_sn = slots[src_s].snaps[(size_t) snap_i];
            const int sp = src_sn.pos;
            snap_copy(dst_s, src_sn, false);
            Slot& dst = slots[dst_s];
            for (int p : dst.pages) release_page(p);
            dst.pages = src_sn.pages;
            for (int p : dst.pages) retain_page(p);
            sync_slot_pt(dst_s);
            dst.hist = src_sn.hist;
            dst.hist_sig = src_sn.hist_sig;
            if (sp == req_len && !src_sn.last_logits.empty()) dst.last_logits = src_sn.last_logits;
            else dst.last_logits.clear();
            if (drafter && src_sn.draft_valid && src_sn.draft_local.size() == draft_local_b &&
                draft_prefix_matches(src_sn.hist, sp)) {
                if (active_draft_slot == dst_s) active_draft_slot = -1;
                use_dev(0);
                CU(cudaMemcpyAsync(dst.draft_dev, src_sn.draft_local.data(), draft_local_b, cudaMemcpyHostToDevice, g_s));
                dst.draft_pos = sp;
            } else {
                if (active_draft_slot == dst_s) active_draft_slot = -1;
                dst.draft_pos = -1;
            }
            if (dst_s == src_s) {
                for (int i = 0; i < (int) dst.snaps.size(); ++i)
                    if (i != snap_i && dst.snaps[(size_t) i].pos > sp) clear_snap(dst.snaps[(size_t) i]);
            } else {
                for (auto& sn : dst.snaps) clear_snap(sn);
            }
            return sp;
        };

        std::printf("INFO engine=ik2 engine_kind=ik2 model=Inkling-2 kv=%s ctx=%d gpus=%d resident=%d parallel=%d logprobs=%d\n",
                    g_kv_fp8 ? "fp8" : "f16", ctx, n_gpu, g_fast ? 1 : 0, g_parallel, strata::ds4::kTopLogprobs);
        for (int s = 0; s < g_parallel; ++s) reset_slot(s);
        CU(cudaStreamSynchronize(g_s));
        std::printf("READY %d stop multi=%d\n", ctx, g_parallel);
        std::fflush(stdout);
        std::fprintf(stderr, "maya-ik2 serve_multi: parallel=%d, paged global KV=%d pages x %d tokens\n",
                     g_parallel, g_kv_total_pages, k::kKvPageSize);

        static std::mutex m_in;
        static std::condition_variable cv_in;
        static std::deque<std::string> q_in;
        static std::unordered_set<int> stop_rids;
        static std::atomic<bool> stop_all{false};
        static bool eof_in = false;
        std::thread([]() {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (l == "STOP") {
                    stop_all.store(true);
                    cv_in.notify_one();
                    continue;
                }
                if (l.rfind("STOP ", 0) == 0) {
                    const int rid = std::atoi(l.c_str() + 5);
                    {
                        std::lock_guard<std::mutex> lk(m_in);
                        stop_rids.insert(rid);
                    }
                    cv_in.notify_one();
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lk(m_in);
                    q_in.push_back(std::move(l));
                }
                cv_in.notify_one();
            }
            {
                std::lock_guard<std::mutex> lk(m_in);
                eof_in = true;
            }
            cv_in.notify_one();
        }).detach();

        struct Req {
            int rid = -1;
            int slot = -1;
            int max_new = 0, top_k = 0, pen_last_n = 64, lp_k = -1;
            double temp = 0, top_p = 1, min_p = 0;
            double pen_rep = 1.0, pen_freq = 0.0, pen_pres = 0.0;
            long long seed = -1;
            std::string emb_path;
            std::vector<int> ids;
            std::vector<uint64_t> sig;
            Pictures pics;
            std::mt19937_64 rng;
            uint64_t salt = 0;
            bool prefilling = true;
            int prefill_pos = 0;
            int cached = 0;
            int n_out = 0;
            int draft_acc = 0, draft_off = 0;
            int pending_tok = -1;
            bool has_pending_lp = false;
            strata::ds4::LogprobRow pending_lp;
            bool emitted = false;
            bool done = false;
            double t0 = 0, t1 = 0;
            const char* reason = "length";
            SampleCfg sc() {
                SampleCfg s;
                s.temp = temp, s.top_p = top_p, s.min_p = min_p, s.top_k = top_k;
                s.pen_rep = pen_rep, s.pen_freq = pen_freq, s.pen_pres = pen_pres, s.pen_last_n = pen_last_n;
                s.salt = salt;
                s.rng = &rng;
                return s;
            }
        };
        std::deque<std::unique_ptr<Req>> waiting;
        std::vector<std::unique_ptr<Req>> active;
        bool quit_req = false;

        auto is_stopped = [&](int rid) -> bool {
            if (stop_all.load() || g_cancel) return true;
            std::lock_guard<std::mutex> lk(m_in);
            return stop_rids.count(rid) > 0;
        };
        auto clear_stopped = [&](int rid) {
            std::lock_guard<std::mutex> lk(m_in);
            stop_rids.erase(rid);
        };

        auto pick_top_r = [&](std::vector<std::pair<float, int>>& cd, Req& r) -> int {
            const SampleCfg sc = r.sc();
            const auto dist = sample_dist(cd, sc);
            return sample_from(dist, r.rng);
        };
        auto compute_host_lp_r = [&](const float* row, int t_id, Req& r) -> strata::ds4::LogprobRow {
            strata::ds4::LogprobRow out;
            const SampleCfg sc = r.sc();
            const int32_t* hp = nullptr;
            int hn = 0;
            if (sc.has_penalties() && r.slot >= 0 && !slots[r.slot].hist.empty()) {
                const auto& h = slots[r.slot].hist;
                const size_t win = sc.pen_last_n < 0 ? h.size() : std::min<size_t>(h.size(), (size_t) sc.pen_last_n);
                hp = reinterpret_cast<const int32_t*>(h.data() + (h.size() - win));
                hn = (int) win;
            }
            strata::ds4::logprob_row_host(row, c.n_vocab, hp, hn, (float) sc.pen_rep,
                                          (float) sc.pen_freq, (float) sc.pen_pres, t_id, r.lp_k, out);
            return out;
        };

        auto pick_row = [&](const float* row, Req& r) -> int {
            const SampleCfg sc = r.sc();
            const float* rp = row;
            std::vector<float> adj;
            if (sc.has_penalties() && r.slot >= 0) {
                adj.assign(row, row + c.n_vocab);
                apply_penalties_row(adj.data(), c.n_vocab, slots[r.slot].hist, {}, sc);
                rp = adj.data();
            }
            if (r.temp <= 0) return (int) (std::max_element(rp, rp + c.n_vocab) - rp);
            std::vector<std::pair<float, int>> cd(c.n_vocab);
            for (int v = 0; v < c.n_vocab; ++v) cd[v] = {rp[v], v};
            return pick_top_r(cd, r);
        };

        auto finish_req = [&](Req& r, const char* why) {
            if (r.done) return;
            r.reason = why;
            r.done = true;
            const double t2 = now();
            const double p_ms = r.prefilling ? (t2 - r.t0) * 1e3 : (r.t1 - r.t0) * 1e3;
            const double d_ms = r.prefilling ? 0.0 : (t2 - r.t1) * 1e3;
            std::printf("DONE %d %d %zu %.1f %.1f %s %d %d %d\n", r.rid, r.n_out, r.ids.size(), p_ms, d_ms, r.reason,
                        r.draft_acc, r.draft_off, r.cached);
            std::fflush(stdout);
            if (r.slot >= 0) {
                if (r.prefilling) reset_slot(r.slot);
                slots[r.slot].busy = false;
                slots[r.slot].last_used = ++lru_clock;
            }
            clear_stopped(r.rid);
        };

        auto parse_line = [&](const std::string& line) {
            std::istringstream in(line);
            std::string cmd, ids_s, emb_path;
            in >> cmd;
            if (cmd.empty()) return;
            if (cmd == "QUIT") {
                quit_req = true;
                return;
            }
            if (cmd == "DRAFT_CAL") {
                std::string vals_s;
                in >> vals_s;
                std::vector<float> vals;
                for (const char* p = vals_s.c_str(); *p;) {
                    char* endp = nullptr;
                    const float v = std::strtof(p, &endp);
                    if (endp == p) break;
                    vals.push_back(v);
                    p = endp;
                    if (*p == ',') ++p;
                }
                if (drafter && vals.size() >= 19) {
                    ik2::draft::set_calibration(drafter, vals.data(), 16, vals[16], vals[17], vals[18]);
                    active_draft_slot = -1;
                    draft_global_hist.clear();
                    for (int s = 0; s < g_parallel; ++s) reset_slot(s);
                    CU(cudaStreamSynchronize(g_s));
                }
                std::printf("OK DRAFT_CAL\n");
                std::fflush(stdout);
                return;
            }
            const bool geni = (cmd == "GENI");
            if (cmd != "GEN" && !geni) return;
            auto rq = std::make_unique<Req>();
            in >> rq->max_new;
            if (rq->max_new < 0) rq->max_new = 0;
            std::string w;
            while (in >> w) {
                const size_t eq = w.find('=');
                if (eq == std::string::npos) {
                    if (geni && emb_path.empty() && ids_s.empty() &&
                        w.find_first_not_of("0123456789,-") != std::string::npos)
                        emb_path = w;
                    else
                        ids_s = w;
                    continue;
                }
                const std::string k = w.substr(0, eq), v = w.substr(eq + 1);
                if (k == "temperature") rq->temp = std::atof(v.c_str());
                else if (k == "top_p") rq->top_p = std::atof(v.c_str());
                else if (k == "min_p") rq->min_p = std::atof(v.c_str());
                else if (k == "top_k") rq->top_k = std::atoi(v.c_str());
                else if (k == "penalty_repeat") rq->pen_rep = std::atof(v.c_str());
                else if (k == "penalty_freq") rq->pen_freq = std::atof(v.c_str());
                else if (k == "penalty_present") rq->pen_pres = std::atof(v.c_str());
                else if (k == "penalty_last_n") rq->pen_last_n = std::atoi(v.c_str());
                else if (k == "seed") rq->seed = std::atoll(v.c_str());
                else if (k == "rid") rq->rid = std::atoi(v.c_str());
                else if (k == "logprobs") rq->lp_k = std::clamp(std::atoi(v.c_str()), 0, strata::ds4::kTopLogprobs);
            }
            rq->emb_path = emb_path;
            rq->ids = parse_ints(ids_s);
            if (rq->ids.empty() || (int) rq->ids.size() + rq->max_new > ctx) {
                std::printf("ERR %d %s\nDONE %d 0 %zu 0 0 cancel 0 0 0\n", rq->rid,
                            rq->ids.empty() ? "an empty prompt"
                                            : ("the prompt and max_tokens pass the context (" + std::to_string(ctx) + ")").c_str(),
                            rq->rid, rq->ids.size());
                std::fflush(stdout);
                return;
            }
            rq->sig.assign(rq->ids.size(), 0);
            if (!rq->emb_path.empty()) {
                const std::string err = load_pictures(rq->emb_path, rq->ids, image_token, c.C, rq->pics, rq->sig);
                if (!err.empty()) {
                    std::printf("ERR %d %s\nDONE %d 0 %zu 0 0 cancel 0 0 0\n", rq->rid, err.c_str(), rq->rid,
                                rq->ids.size());
                    std::fflush(stdout);
                    return;
                }
            }
            rq->rng.seed(rq->seed >= 0 ? (uint64_t) rq->seed
                                       : (1234ULL ^ ((uint64_t) rq->rid * 0x9e3779b97f4a7c15ULL)));
            rq->salt = rq->rng();
            waiting.push_back(std::move(rq));
        };

        auto drain_stdin = [&](bool block_if_empty) {
            std::deque<std::string> batch;
            {
                std::unique_lock<std::mutex> lk(m_in);
                if (block_if_empty) {
                    cv_in.wait(lk, [&] { return !q_in.empty() || eof_in || stop_all.load() || !stop_rids.empty(); });
                }
                batch.swap(q_in);
                if (eof_in && batch.empty()) quit_req = true;
            }
            while (!batch.empty()) {
                parse_line(batch.front());
                batch.pop_front();
            }
        };

        auto common_prefix_len = [](const std::vector<int>& a, const std::vector<uint64_t>& asig,
                                    const std::vector<int>& b, const std::vector<uint64_t>& bsig) -> int {
            size_t L = 0;
            const size_t lim = std::min(a.size(), b.size());
            while (L < lim && a[L] == b[L] &&
                   (L < asig.size() ? asig[L] : (uint64_t) 0) == (L < bsig.size() ? bsig[L] : (uint64_t) 0)) {
                ++L;
            }
            return (int) L;
        };

        // Compute direct idle-slot reuse (-2 = exact match, -3 = pure append, -1 = none)
        auto match_idle_direct = [&](int s, const Req& r, int& mode) -> int {
            const Slot& sl = slots[s];
            const int L = common_prefix_len(sl.hist, sl.hist_sig, r.ids, r.sig);
            if (L > 0 && L == (int) sl.hist.size() && L < (int) r.ids.size()) {
                mode = -3;
                return L;
            }
            if (L > 0 && L == (int) sl.hist.size() && L == (int) r.ids.size() && !sl.last_logits.empty()) {
                mode = -2;
                return L;
            }
            mode = -1;
            return 0;
        };

        auto try_admit = [&]() {
            while (!waiting.empty()) {
                if (is_stopped(waiting.front()->rid)) {
                    auto rq = std::move(waiting.front());
                    waiting.pop_front();
                    std::printf("DONE %d 0 %zu 0 0 cancel 0 0 0\n", rq->rid, rq->ids.size());
                    std::fflush(stdout);
                    clear_stopped(rq->rid);
                    continue;
                }
                const Req& cand = *waiting.front();
                int best_s = -1, best_reuse = -1, best_mode = -1, best_src_s = -1, best_snap_i = -1;
                for (int s = 0; s < g_parallel; ++s) {
                    if (slots[s].busy) continue;
                    int dm = -1;
                    const int dr = match_idle_direct(s, cand, dm);
                    if (best_s < 0 || dr > best_reuse ||
                        (dr == best_reuse && slots[s].last_used < slots[best_s].last_used)) {
                        best_s = s, best_reuse = dr, best_mode = dm, best_src_s = s, best_snap_i = -1;
                    }
                }
                if (best_s < 0) break;   // all slots busy

                // Search snaps across ALL slots (including busy slots!) for zero-copy CoW prefix/exact cloning
                for (int src_s = 0; src_s < g_parallel; ++src_s) {
                    const Slot& src = slots[src_s];
                    for (int i = 0; i < (int) src.snaps.size(); ++i) {
                        const Snap& sn = src.snaps[(size_t) i];
                        if (sn.pos <= 0 || sn.pos > (int) cand.ids.size()) continue;
                        if (sn.pos == (int) cand.ids.size() && sn.last_logits.empty()) continue;
                        const int L = common_prefix_len(sn.hist, sn.hist_sig, cand.ids, cand.sig);
                        if (L < sn.pos) continue;
                        if (sn.pos > best_reuse || (sn.pos == best_reuse && best_mode == -1)) {
                            best_reuse = sn.pos;
                            best_mode = 0;
                            best_src_s = src_s;
                            best_snap_i = i;
                            if (!slots[src_s].busy) best_s = src_s;
                        }
                    }
                }

                // Prefill coalescing: if an in-flight prefill shares >= 256 more tokens than any saved snap,
                // wait for that prefill to save its Snap so we clone it in 0.0 ms with 0 duplicate KV pages!
                bool wait_inflight_pf = false;
                for (const auto& ar : active) {
                    if (!ar->done && ar->prefilling) {
                        const int Lc = common_prefix_len(ar->ids, ar->sig, cand.ids, cand.sig);
                        if (Lc >= std::max(best_reuse + k::kKvPageSize, k::kKvPageSize) &&
                            (Lc < (int) ar->ids.size() || Lc == (int) cand.ids.size())) {
                            wait_inflight_pf = true;
                            break;
                        }
                    }
                }
                if (wait_inflight_pf) break;

                // CoW-aware backpressure check: only pages actively held by BUSY slots (or the retained
                // shared prefix pages of `cand`) are un-evictable; all pages held solely by idle slots
                // and/or `Snap`s (even when `page_ref >= 2` across idle slots + snaps!) are reclaimable.
                const int prompt_pages = ((int) cand.ids.size() + k::kKvPageSize - 1) / k::kKvPageSize;
                const int full_shared_pages = best_reuse > 0 ? (best_reuse / k::kKvPageSize) : 0;
                const int new_pages_needed = std::max(0, prompt_pages - full_shared_pages) + (active.empty() ? 0 : 1);
                std::vector<uint8_t> pinned((size_t) g_kv_total_pages, 0);
                for (int s = 0; s < g_parallel; ++s) {
                    if (!slots[s].busy) continue;
                    for (int p : slots[s].pages)
                        if (p >= 0 && p < g_kv_total_pages) pinned[(size_t) p] = 1;
                }
                if (full_shared_pages > 0) {
                    const std::vector<int>* shared_src = nullptr;
                    if (best_mode == -2 || best_mode == -3) {
                        shared_src = &slots[best_s].pages;
                    } else if (best_mode == 0 && best_snap_i >= 0) {
                        shared_src = &slots[best_src_s].snaps[(size_t) best_snap_i].pages;
                    }
                    if (shared_src) {
                        const int n_sh = std::min(full_shared_pages, (int) shared_src->size());
                        for (int i = 0; i < n_sh; ++i) {
                            const int p = (*shared_src)[(size_t) i];
                            if (p >= 0 && p < g_kv_total_pages) pinned[(size_t) p] = 1;
                        }
                    }
                }
                int pinned_cnt = 0;
                for (int p = 0; p < g_kv_total_pages; ++p) pinned_cnt += pinned[(size_t) p];
                const int avail = g_kv_total_pages - pinned_cnt;
                if (avail < new_pages_needed) {
                    if (!active.empty()) break;   // wait for an active request to free pages
                    auto rq = std::move(waiting.front());
                    waiting.pop_front();
                    std::printf("ERR %d prompt exceeds paged KV capacity\nDONE %d 0 %zu 0 0 cancel 0 0 0\n",
                                rq->rid, rq->rid, rq->ids.size());
                    std::fflush(stdout);
                    continue;
                }

                auto rq = std::move(waiting.front());
                waiting.pop_front();
                rq->slot = best_s;
                rq->t0 = now();
                Slot& sl = slots[best_s];
                sl.busy = true;

                int L = best_reuse;
                if (best_mode == -2) {
                    // Exact prompt cache hit on idle best_s with valid last_logits
                    if (!(drafter && sl.draft_pos == L && draft_prefix_matches(rq->ids, L))) {
                        if (active_draft_slot == best_s) active_draft_slot = -1;
                        sl.draft_pos = -1;
                    }
                } else if (best_mode == -3) {
                    // Pure append on top of sl.hist (L == sl.hist.size() < rq->ids.size())
                    sl.last_logits.clear();
                    if (!(drafter && sl.draft_pos == L && draft_prefix_matches(rq->ids, L))) {
                        if (active_draft_slot == best_s) active_draft_slot = -1;
                        sl.draft_pos = -1;
                    }
                } else if (best_mode == 0 && best_snap_i >= 0) {
                    L = restore_snap_to_slot(best_s, best_src_s, best_snap_i, (int) rq->ids.size());
                } else {
                    reset_slot(best_s);
                    L = 0;
                    if (drafter && !any_other_busy_drafter(best_s, 0)) {
                        draft_global_hist.clear();
                        sl.draft_pos = 0;
                    }
                }

                rq->cached = L;
                rq->prefill_pos = L;
                if (L < (int) rq->ids.size()) {
                    if (!ensure_slot_writable(best_s, L, (int) rq->ids.size() - 1)) {
                        reset_slot(best_s);
                        sl.busy = false;
                        std::printf("ERR %d failed to allocate KV pages\nDONE %d 0 %zu 0 0 cancel 0 0 0\n",
                                    rq->rid, rq->rid, rq->ids.size());
                        std::fflush(stdout);
                        continue;
                    }
                }

                if (L == (int) rq->ids.size()) {
                    rq->prefilling = false;
                    rq->t1 = rq->t0;
                    if (rq->max_new == 0) {
                        finish_req(*rq, "length");
                        continue;
                    }
                    rq->pending_tok = pick_row(sl.last_logits.data(), *rq);
                    if (rq->lp_k >= 0) {
                        rq->pending_lp = compute_host_lp_r(sl.last_logits.data(), rq->pending_tok, *rq);
                        rq->has_pending_lp = true;
                    }
                    rq->emitted = false;
                } else {
                    rq->prefilling = true;
                }
                active.push_back(std::move(rq));
            }
        };

        const bool use_cand = !(getenv("IK2_CAND") && !std::atoi(getenv("IK2_CAND")));
        const int slots_check = getenv("IK2_SLOTS_CHECK") ? std::atoi(getenv("IK2_SLOTS_CHECK")) : 0;
        const bool multi_spec = !(getenv("IK2_MULTI_SPEC") && !std::atoi(getenv("IK2_MULTI_SPEC")));
        int slots_checked = 0;
        const bool spec_on = drafter && g_fast && g_block;
        const int draft_cap = drafter ? ik2::draft::max_cap(drafter) : 0;
        // IK2_DRAFT_MAX_P: disable speculation at or above this context length (default: drafter's global KV cap,
        // where truncation lowers acceptance and zero-overhead plain decode is faster and 100% deterministic).
        const int draft_max_p = drafter
            ? (getenv("IK2_DRAFT_MAX_P") ? std::max(0, atoi(getenv("IK2_DRAFT_MAX_P"))) : draft_cap)
            : 0;
        int pf_rr = 0;

        while (true) {
            drain_stdin(active.empty() && waiting.empty() && !quit_req);

            // Cancel any active requests that received STOP
            for (auto& rp : active) {
                if (!rp->done && is_stopped(rp->rid)) finish_req(*rp, "cancel");
            }
            active.erase(std::remove_if(active.begin(), active.end(), [](const std::unique_ptr<Req>& p) { return p->done; }),
                         active.end());

            // Cancel any queued requests that received STOP (even behind a page-blocked head)
            for (auto it = waiting.begin(); it != waiting.end();) {
                if (is_stopped((*it)->rid)) {
                    std::printf("DONE %d 0 %zu 0 0 cancel 0 0 0\n", (*it)->rid, (*it)->ids.size());
                    std::fflush(stdout);
                    clear_stopped((*it)->rid);
                    it = waiting.erase(it);
                } else {
                    ++it;
                }
            }

            try_admit();

            if (active.empty()) {
                if (waiting.empty()) {
                    stop_all.store(false);
                    g_cancel = 0;
                    {
                        std::lock_guard<std::mutex> lk(m_in);
                        if (q_in.empty()) stop_rids.clear();
                    }
                    if (quit_req) {
                        pop_dump();
                        std::fflush(stdout);
                        std::fflush(stderr);
                        std::_Exit(0);
                    }
                }
                continue;
            }

            // 1) Interleaved chunked prefill: run one chunk for one prefilling request per step
            {
                Req* pf_req = nullptr;
                for (size_t off = 0; off < active.size(); ++off) {
                    Req& r = *active[(pf_rr + off) % active.size()];
                    if (!r.done && r.prefilling) {
                        pf_req = &r;
                        pf_rr = (int) ((pf_rr + off + 1) % active.size());
                        break;
                    }
                }
                if (pf_req) {
                    Req& r = *pf_req;
                    Slot& sl = slots[r.slot];
                    const int p0 = r.prefill_pos;
                    const int n = std::min(chunk, (int) r.ids.size() - p0);
                    const bool last_c = (p0 + n == (int) r.ids.size());
                    const int total_end = (int) r.ids.size();
                    const bool can_draft_pf = drafter && sl.draft_pos == p0 && total_end < draft_max_p &&
                                              !any_other_busy_drafter(r.slot, p0);
                    const bool want_draft = can_draft_pf &&
                                            (last_c || total_end - (p0 + n) < ik2::draft::max_cap(drafter));
                    std::vector<float> lo;
                    if (!r.emb_path.empty()) std::swap(g_img, r.pics);
                    g_taps_active = want_draft;
                    forward(M, r.ids.data() + p0, n, p0, false, last_c ? OutMode::kLogits : OutMode::kNone,
                            std::string(), lo, nullptr, t_exp, r.slot);
                    g_taps_active = true;
                    if (!r.emb_path.empty()) std::swap(g_img, r.pics);
                    if (drafter && sl.draft_pos >= 0) {
                        if (can_draft_pf) {
                            activate_slot_drafter(r.slot);
                            if (want_draft) {
                                ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, n, p0, total_end);
                                if (last_c) ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
                            }
                            sl.draft_pos = p0 + n;
                            draft_global_hist.resize((size_t) p0);
                            draft_global_hist.insert(draft_global_hist.end(), r.ids.begin() + p0, r.ids.begin() + p0 + n);
                        } else {
                            if (active_draft_slot == r.slot) active_draft_slot = -1;
                            sl.draft_pos = -1;
                        }
                    }
                    r.prefill_pos = p0 + n;
                    if ((int) r.ids.size() - r.cached > chunk) {
                        const double ms = (now() - r.t0) * 1e3;
                        std::printf("PP %d %d %zu %.0f %.1f %d\n", r.rid, r.prefill_pos, r.ids.size(), ms,
                                    (r.prefill_pos - r.cached) / std::max(1e-3, ms / 1e3), r.cached);
                        std::fflush(stdout);
                    }
                    if (last_c) {
                        sl.hist = r.ids;
                        sl.hist_sig = r.sig;
                        sl.last_logits = lo;
                        save_slot_snap(r.slot, lo);
                        r.t1 = now();
                        r.prefilling = false;
                        if (r.max_new == 0) {
                            finish_req(r, "length");
                        } else {
                            r.pending_tok = pick_row(lo.data(), r);
                            if (r.lp_k >= 0) {
                                r.pending_lp = compute_host_lp_r(lo.data(), r.pending_tok, r);
                                r.has_pending_lp = true;
                            }
                            r.emitted = false;
                        }
                    }
                }
            }

            // 2) Emit any newly produced tokens for decoding requests, and finish stopped/maxed ones
            std::vector<Req*> dec;
            bool flushed = false;
            for (auto& rp : active) {
                Req& r = *rp;
                if (r.done || r.prefilling) continue;
                if (!r.emitted) {
                    if (is_stopped(r.rid)) {
                        finish_req(r, "cancel");
                        continue;
                    }
                    std::printf("T %d %d\n", r.rid, r.pending_tok);
                    if (r.lp_k >= 0 && r.has_pending_lp) {
                        std::printf("%s\n", strata::ds4::lp_line(r.rid, r.pending_lp).c_str());
                        r.has_pending_lp = false;
                    }
                    flushed = true;
                    ++r.n_out;
                    r.emitted = true;
                    if (std::find(eos_ids.begin(), eos_ids.end(), r.pending_tok) != eos_ids.end()) {
                        finish_req(r, "stop");
                        continue;
                    }
                    if (r.n_out >= r.max_new || (int) slots[r.slot].hist.size() >= ctx) {
                        finish_req(r, "length");
                        continue;
                    }
                }
                dec.push_back(&r);
            }
            if (flushed) std::fflush(stdout);

            // 3) Advance decoding requests (per-slot DSpark speculative decode + CUDA-graphed batched fast_slots)
            if (!dec.empty()) {
                // Ensure writable KV pages (CoW on first divergence) for all decoding requests
                std::vector<Req*> dec_ok;
                dec_ok.reserve(dec.size());
                for (Req* rp : dec) {
                    const int P = (int) slots[rp->slot].hist.size();
                    if (!ensure_slot_writable(rp->slot, P, P)) {
                        std::printf("NOTE maya-ik2: rid %d stopped early: paged KV pool full (%d pages)\n",
                                    rp->rid, g_kv_total_pages);
                        std::fflush(stdout);
                        finish_req(*rp, "length");
                        continue;
                    }
                    dec_ok.push_back(rp);
                }

                const bool allow_spec_here = spec_on && (dec_ok.size() == 1 || (multi_spec && slots_checked >= slots_check));
                std::vector<std::pair<Req*, int>> spec_reqs;
                std::vector<Req*> plain_reqs;
                for (Req* rp : dec_ok) {
                    Req& r = *rp;
                    Slot& sl = slots[r.slot];
                    const int P = (int) sl.hist.size();
                    sl.last_logits.clear();
                    const bool has_pen = r.sc().has_penalties();
                    const bool can_spec = allow_spec_here && !has_pen && P < draft_max_p && sl.draft_pos == P;
                    if (can_spec && r.rid != sl.sctl_rid) {
                        sl.sctl.begin_request(P, r.temp <= 0);
                        sl.sctl_rid = r.rid;
                    }
                    int B = can_spec ? sl.sctl.choose(std::min(r.max_new - r.n_out, ctx - P), P) : 1;
                    if (B >= 2 && !ensure_slot_writable(r.slot, P, P + B - 1)) B = 1;
                    if (B >= 2) spec_reqs.push_back({&r, B});
                    else plain_reqs.push_back(&r);
                }

                for (const auto& sp_item : spec_reqs) {
                    Req& r = *sp_item.first;
                    const int B = sp_item.second;
                    const int sl_idx = r.slot;
                    Slot& sl = slots[sl_idx];
                    const int P = (int) sl.hist.size();
                    activate_slot_drafter(sl_idx);
                    SampleCfg sc = r.sc();
                    std::vector<int> next;
                    std::vector<strata::ds4::LogprobRow> spec_lps;
                    const double ts = now();
                    spec_step(M, drafter, r.pending_tok, P, B, sc, eos_ids, next, sl_idx,
                              r.lp_k, r.lp_k >= 0 ? &spec_lps : nullptr);
                    const int acc = (int) next.size() - 1;
                    sl.sctl.took_spec(B, acc, now() - ts, P);
                    r.draft_acc += acc;
                    r.draft_off += B - 1;
                    const bool sole_drafter = !any_other_busy_drafter(sl_idx, P) && (int) draft_global_hist.size() == P;
                    if (!sole_drafter && (int) draft_global_hist.size() > P) draft_global_hist.resize((size_t) P);
                    sl.hist.push_back(r.pending_tok);
                    if (sole_drafter) draft_global_hist.push_back(r.pending_tok);
                    for (size_t j = 0; j + 1 < next.size(); ++j) {
                        std::printf("T %d %d\n", r.rid, next[j]);
                        if (r.lp_k >= 0 && j < spec_lps.size())
                            std::printf("%s\n", strata::ds4::lp_line(r.rid, spec_lps[j]).c_str());
                        sl.hist.push_back(next[j]);
                        if (sole_drafter) draft_global_hist.push_back(next[j]);
                        ++r.n_out;
                    }
                    if (next.size() > 1) std::fflush(stdout);
                    sl.draft_pos = (int) sl.hist.size();
                    r.pending_tok = next.back();
                    if (r.lp_k >= 0 && !spec_lps.empty()) {
                        r.pending_lp = spec_lps.back();
                        r.has_pending_lp = true;
                    }
                    r.emitted = false;
                }

                if (plain_reqs.size() == 1) {
                    Req& r = *plain_reqs[0];
                    const int sl_idx = r.slot;
                    Slot& sl = slots[sl_idx];
                    const int P = (int) sl.hist.size();
                    const bool has_pen = r.sc().has_penalties();
                    const bool can_spec = spec_on && !has_pen && P < draft_max_p && sl.draft_pos == P;
                    const double ts = now();
                    const OutMode om = has_pen ? OutMode::kLogits
                                       : (r.temp <= 0 ? OutMode::kArgmax : (use_cand ? OutMode::kCand : OutMode::kLogits));
                    std::vector<float> lo;
                    std::vector<int> ag;
                    g_cand.n = -1;
                    forward(M, &r.pending_tok, 1, P, false, om, std::string(), lo, &ag, t_exp, sl_idx);
                    sl.hist.push_back(r.pending_tok);
                    if (drafter && P < draft_max_p && sl.draft_pos == P) {
                        activate_slot_drafter(sl_idx);
                        ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, 1, P);
                        ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, 0);
                        sl.draft_pos = P + 1;
                        if (!any_other_busy_drafter(sl_idx, P) && (int) draft_global_hist.size() == P)
                            draft_global_hist.push_back(r.pending_tok);
                        else if ((int) draft_global_hist.size() > P)
                            draft_global_hist.resize((size_t) P);
                    } else if (sl.draft_pos >= 0) {
                        if (active_draft_slot == sl_idx) active_draft_slot = -1;
                        sl.draft_pos = -1;
                    }
                    if (can_spec) sl.sctl.took_plain(now() - ts, P);
                    if (has_pen) {
                        r.pending_tok = pick_row(lo.data(), r);
                    } else if (r.temp <= 0) {
                        r.pending_tok = ag[0];
                    } else if (g_cand.n >= 0) {
                        std::vector<std::pair<float, int>> cd(g_cand.n);
                        for (int i = 0; i < g_cand.n; ++i) cd[i] = {g_cand.val[i], g_cand.idx[i]};
                        r.pending_tok = pick_top_r(cd, r);
                    } else {
                        r.pending_tok = pick_row(lo.data(), r);
                    }
                    if (r.lp_k >= 0) {
                        if (has_pen || !g_fast || !lo.empty()) {
                            r.pending_lp = compute_host_lp_r(lo.data(), r.pending_tok, r);
                        } else {
                            Work& Wlp = dev_work(0);
                            ik2_compute_logprobs_gpu(Wlp.logits, c.n_rows, c.n_vocab, 1, &r.pending_tok, r.lp_k,
                                                     &r.pending_lp, g_s, om == OutMode::kArgmax ? c.logit_cap : 0.0f);
                        }
                        r.has_pending_lp = true;
                    }
                    r.emitted = false;
                } else if (plain_reqs.size() >= 2) {
                    const int B = (int) plain_reqs.size();
                    std::vector<int> toks(B), poss(B), sids(B);
                    bool any_sample = false, any_pen = false;
                    for (int b = 0; b < B; ++b) {
                        Req& r = *plain_reqs[b];
                        toks[b] = r.pending_tok;
                        poss[b] = (int) slots[r.slot].hist.size();
                        sids[b] = r.slot;
                        if (r.temp > 0) any_sample = true;
                        if (r.sc().has_penalties()) any_pen = true;
                        if (active_draft_slot == r.slot) active_draft_slot = -1;
                        slots[r.slot].draft_pos = -1;
                    }
                    if (g_fast) {
                        if (slots_checked < slots_check) {
                            // (IK2_SLOTS_CHECK=n: compare fast_slots logits against solo forward() on identical state)
                            const size_t cc[4] = {KD, KD, C, C};
                            std::vector<std::vector<std::vector<float>>> saved_h((size_t) B);
                            CU(cudaStreamSynchronize(g_s));
                            for (int b = 0; b < B; ++b) {
                                saved_h[b].reserve(M.V.size() * 4);
                                for (size_t l = 0; l < M.V.size(); ++l) {
                                    Layer& Ly = bind_visit(M, (int) l, sids[b]);
                                    float* hs[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                                    for (int i = 0; i < 4; ++i) {
                                        saved_h[b].emplace_back(3 * cc[i]);
                                        CU(cudaMemcpy(saved_h[b].back().data(), hs[i], 3 * cc[i] * 4,
                                                      cudaMemcpyDeviceToHost));
                                    }
                                }
                            }
                            std::vector<float> lb;
                            fast_slots(M, toks.data(), poss.data(), sids.data(), B, OutMode::kLogits, lb, nullptr);
                            CU(cudaStreamSynchronize(g_s));
                            for (int b = 0; b < B; ++b) {
                                for (size_t l = 0; l < M.V.size(); ++l) {
                                    Layer& Ly = bind_visit(M, (int) l, sids[b]);
                                    float* hs[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                                    for (int i = 0; i < 4; ++i) {
                                        CU(cudaMemcpy(hs[i], saved_h[b][l * 4 + i].data(), 3 * cc[i] * 4,
                                                      cudaMemcpyHostToDevice));
                                    }
                                }
                            }
                            double mx = 0, kl = 0;
                            int dis = 0;
                            for (int b = 0; b < B; ++b) {
                                std::vector<float> ref_row;
                                forward(M, &toks[b], 1, poss[b], false, OutMode::kLogits, std::string(), ref_row,
                                        nullptr, t_exp, sids[b]);
                                const float* a = ref_row.data();
                                const float* br = lb.data() + (size_t) b * c.n_vocab;
                                double ma = -1e30, mb = -1e30, sa = 0, sb = 0;
                                for (int v = 0; v < c.n_vocab; ++v)
                                    ma = std::max(ma, (double) a[v]), mb = std::max(mb, (double) br[v]);
                                for (int v = 0; v < c.n_vocab; ++v)
                                    sa += std::exp(a[v] - ma), sb += std::exp(br[v] - mb);
                                for (int v = 0; v < c.n_vocab; ++v) {
                                    mx = std::max(mx, (double) std::fabs(a[v] - br[v]));
                                    const double pa = std::exp(a[v] - ma) / sa;
                                    if (pa > 0)
                                        kl += pa * ((a[v] - ma - std::log(sa)) - (br[v] - mb - std::log(sb)));
                                }
                                const int aa = (int) (std::max_element(a, a + c.n_vocab) - a);
                                const int ab = (int) (std::max_element(br, br + c.n_vocab) - br);
                                dis += aa != ab;
                                Req& r = *plain_reqs[b];
                                slots[r.slot].hist.push_back(r.pending_tok);
                                r.pending_tok = pick_row(a, r);
                                r.emitted = false;
                            }
                            std::fprintf(stderr,
                                         "slots check, step %d (B=%d): max |dlogit| %.4f, KL %.2e a row, argmax differs in %d\n",
                                         slots_checked, B, mx, kl / B, dis);
                            std::fflush(stderr);
                            ++slots_checked;
                        } else {
                        const OutMode om = any_pen ? OutMode::kLogits : (any_sample ? (use_cand ? OutMode::kCand : OutMode::kLogits) : OutMode::kArgmax);
                        std::vector<float> lo;
                        std::vector<int> ag;
                        fast_slots(M, toks.data(), poss.data(), sids.data(), B, om, lo, &ag);
                        int max_gpu_lp_k = -1;
                        std::vector<int> batch_toks(B, 0);
                        for (int b = 0; b < B; ++b) {
                            Req& r = *plain_reqs[b];
                            slots[r.slot].hist.push_back(r.pending_tok);
                            if (r.sc().has_penalties() || om == OutMode::kLogits) {
                                r.pending_tok = pick_row(lo.data() + (size_t) b * c.n_vocab, r);
                            } else if (r.temp <= 0) {
                                r.pending_tok = ag[b];
                            } else if (om == OutMode::kCand) {
                                std::vector<std::pair<float, int>> cd;
                                if (block_cands(M, b, cd)) {
                                    r.pending_tok = pick_top_r(cd, r);
                                } else {
                                    std::vector<float> row((size_t) c.n_vocab);
                                    CU(cudaMemcpy(row.data(), dev_work(0).logits + (size_t) b * c.n_rows,
                                                  (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost));
                                    r.pending_tok = pick_row(row.data(), r);
                                }
                            } else {
                                r.pending_tok = pick_row(lo.data() + (size_t) b * c.n_vocab, r);
                            }
                            batch_toks[b] = r.pending_tok;
                            if (r.lp_k >= 0) {
                                if (r.sc().has_penalties()) {
                                    r.pending_lp = compute_host_lp_r(lo.data() + (size_t) b * c.n_vocab, r.pending_tok, r);
                                    r.has_pending_lp = true;
                                } else if (r.lp_k > max_gpu_lp_k) {
                                    max_gpu_lp_k = r.lp_k;
                                }
                            }
                            r.emitted = false;
                        }
                        if (max_gpu_lp_k >= 0) {
                            Work& Wlp = dev_work(0);
                            std::vector<strata::ds4::LogprobRow> batch_lps((size_t) B);
                            ik2_compute_logprobs_gpu(Wlp.logits, c.n_rows, c.n_vocab, B, batch_toks.data(),
                                                     max_gpu_lp_k, batch_lps.data(), g_s,
                                                     om == OutMode::kArgmax ? c.logit_cap : 0.0f);
                            for (int b = 0; b < B; ++b) {
                                Req& r = *plain_reqs[b];
                                if (r.lp_k >= 0 && !r.sc().has_penalties()) {
                                    if (batch_lps[b].n > r.lp_k) batch_lps[b].n = r.lp_k;
                                    r.pending_lp = std::move(batch_lps[b]);
                                    r.has_pending_lp = true;
                                }
                            }
                        }
                        }
                    } else {
                        for (int b = 0; b < B; ++b) {
                            Req& r = *plain_reqs[b];
                            const OutMode om = r.temp <= 0 ? OutMode::kArgmax : OutMode::kLogits;
                            std::vector<float> lo;
                            std::vector<int> ag;
                            forward(M, &toks[b], 1, poss[b], false, om, std::string(), lo, &ag, t_exp, sids[b]);
                            slots[r.slot].hist.push_back(r.pending_tok);
                            r.pending_tok = r.temp <= 0 ? ag[0] : pick_row(lo.data(), r);
                            if (r.lp_k >= 0 && !lo.empty()) {
                                r.pending_lp = compute_host_lp_r(lo.data(), r.pending_tok, r);
                                r.has_pending_lp = true;
                            }
                            r.emitted = false;
                        }
                    }
                }
            }

            // Sweep finished requests
            active.erase(std::remove_if(active.begin(), active.end(), [](const std::unique_ptr<Req>& p) { return p->done; }),
                         active.end());
            if (active.empty() && waiting.empty()) {
                stop_all.store(false);
                g_cancel = 0;
            }
        }
        return 0;
    }

    if (serve) {
        // --serve: requests on stdin, a line each - "GEN max_new temperature top_p seed stop,stop ids,ids,..." - and
        // the answer on stdout as "@TOK id" lines then "@END reason prompt_tokens cached_tokens prompt_s gen_s".  The
        // tokens whose state the model holds are kept: a request that starts with them runs only what follows.
        std::vector<int> hist;
        std::vector<uint64_t> hist_sig;   // a picture row's hash at its position (shorter than hist: the rest are tokens)
        std::vector<float> last;
        double t_exp = 0;
        // Snapshots of every short conv's history (plus sliding-layer KV windows in host RAM) at the end of a
        // request's prompt (before its generation): an agent's next turn usually agrees with the last one up to
        // there and no further (the model's own reply comes back re-rendered, its thinking dropped), so the state
        // goes back to that point instead of the start. Full-layer KV needs nothing: positions rewrite cleanly.
        struct Snap {
            int pos = -1;
            std::vector<std::vector<float>> h;   // [visit * 4 + conv] in host RAM (saves ~29 MiB VRAM)
            std::vector<std::vector<uint8_t>> kv_k, kv_v;
            std::vector<uint8_t> draft_local;    // drafter local rings + f_rnn at pos (exact rollback/park)
        };
        const size_t kv_elem_b = g_kv_fp8 ? 1 : 2;
        const size_t draft_loc_b = drafter ? ik2::draft::local_context_bytes(drafter) : 0;
        int draft_max_pos = 0;   // highest position written to drafter since reset/restore
        std::vector<Snap> snaps(8);
        auto ensure_snap = [&](Snap& sn) {
            if (!sn.h.empty()) return;
            sn.h.reserve(M.V.size() * 4);
            sn.kv_k.resize(M.V.size());
            sn.kv_v.resize(M.V.size());
            if (draft_loc_b) sn.draft_local.resize(draft_loc_b);
            for (size_t l = 0; l < M.V.size(); ++l) {   // (l: a visit)
                auto& Ly = bind_visit(M, (int) l);
                const size_t cc[4] = {KD, KD, C, C};
                for (int i = 0; i < 4; ++i) sn.h.emplace_back(3 * cc[i], 0.0f);
                if (Ly.sliding && Ly.kv_cap < ctx) {
                    const size_t bytes = (size_t) c.window * KD * kv_elem_b;
                    sn.kv_k[l].resize(bytes);
                    sn.kv_v[l].resize(bytes);
                }
            }
        };
        int snap_next = 0;
        auto snap_copy = [&](Snap& sn, bool save) {
            ensure_snap(sn);
            const size_t cc[4] = {KD, KD, C, C};
            const cudaMemcpyKind kv_dir = save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
            const size_t row_b = (size_t) KD * kv_elem_b;
            for (size_t l = 0; l < M.V.size(); ++l) {   // (l: a visit)
                Layer& Ly = bind_visit(M, (int) l);
                use_dev(Ly.dev);
                float* hs[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                for (int i = 0; i < 4; ++i) {
                    float* sv = sn.h[l * 4 + i].data();
                    CU(cudaMemcpyAsync(save ? sv : hs[i], save ? hs[i] : sv, 3 * cc[i] * 4, kv_dir, g_s));
                }
                if (sn.pos > 0 && Ly.sliding && Ly.kv_cap < ctx) {
                    const int w = std::min(sn.pos, c.window);
                    const int k_start = sn.pos - w;
                    const int s0 = k_start % Ly.kv_cap;
                    const int n1 = std::min(w, Ly.kv_cap - s0);
                    const int n2 = w - n1;
                    uint8_t* dk = g_kv_fp8 ? Ly.kc8 : (uint8_t*) Ly.kc;
                    uint8_t* dv = g_kv_fp8 ? Ly.vc8 : (uint8_t*) Ly.vc;
                    uint8_t* hk = sn.kv_k[l].data();
                    uint8_t* hv = sn.kv_v[l].data();
                    CU(cudaMemcpyAsync(save ? hk : dk + (size_t) s0 * row_b, save ? dk + (size_t) s0 * row_b : hk,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    CU(cudaMemcpyAsync(save ? hv : dv + (size_t) s0 * row_b, save ? dv + (size_t) s0 * row_b : hv,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    if (n2 > 0) {
                        CU(cudaMemcpyAsync(save ? hk + (size_t) n1 * row_b : dk,
                                           save ? dk : hk + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                        CU(cudaMemcpyAsync(save ? hv + (size_t) n1 * row_b : dv,
                                           save ? dv : hv + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                    }
                }
            }
            for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
            if (drafter && !sn.draft_local.empty()) {
                if (save) ik2::draft::save_local_context(drafter, sn.draft_local.data());
                else ik2::draft::load_local_context(drafter, sn.draft_local.data());
            }
        };
        auto reset = [&]() {
            for (auto& sn : snaps) sn.pos = -1;
            draft_max_pos = 0;
            for (int vis = 0; vis < (int) M.V.size(); ++vis) {
                Layer& Ly = bind_visit(M, vis);
                use_dev(Ly.dev);
                CU(cudaMemset(Ly.h_k, 0, 3 * KD * 4));
                CU(cudaMemset(Ly.h_v, 0, 3 * KD * 4));
                CU(cudaMemset(Ly.h_attn, 0, 3 * C * 4));
                CU(cudaMemset(Ly.h_mlp, 0, 3 * C * 4));
            }
            hist.clear();
            hist_sig.clear();
            last.clear();
        };
        // IK2_SLOT_KEEP (8; 0: off): conversations kept in host RAM.  The state above is one conversation's; a request
        // from another (an agent's side call: a summary, a sub-task, a picture's description) threw it away, and the
        // next turn of the first read its whole prompt again (10-20 s at 100k tokens).  Now the conversation held is
        // parked first, at its latest snapshot (the full layers' KV rows before it, the snapshot's conv histories and
        // sliding windows, the drafter's context), and a request that continues a parked one gets it back in a copy
        // instead of a read.  The parked take at most half of the RAM free now over a 4 GiB reserve, counting what
        // they hold (IK2_SLOT_RAM_GB: at most that), and at most IK2_SLOT_KEEP; the least recently used is given up first.
        struct Park {
            std::vector<int> ids;                               // the tokens before its point
            std::vector<uint64_t> sig;                          // their pictures' hashes (as hist_sig: may be shorter)
            std::vector<std::vector<uint8_t>> h, kv_k, kv_v;    // conv histories [visit * 4 + conv]; K / V [visit]
            std::vector<uint8_t> draft;                         // the drafter's context caches
            size_t bytes = 0;
            uint64_t tick = 0;
        };
        std::vector<std::unique_ptr<Park>> parks;
        const size_t kParkMax = getenv("IK2_SLOT_KEEP") ? (size_t) std::clamp(atoi(getenv("IK2_SLOT_KEEP")), 0, 64) : 8;
        const bool park_on = kParkMax > 0;
        const double park_cap_gib = getenv("IK2_SLOT_RAM_GB") ? std::atof(getenv("IK2_SLOT_RAM_GB")) : 0.0;
        constexpr int kParkLeast = 2048;   // a shorter conversation is read again in about a second
        constexpr int kParkGain = 1024;    // a parked one comes back when it gives a request this many more tokens
        uint64_t park_tick = 0;
        double park_trimmed = -1e9;   // (when the working set was last handed back: see park_live)
        auto ram_free_now = []() -> double {   // bytes the OS can give now (Windows: RAM and commit both), 0: unknown
#ifdef _WIN32
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof(ms);
            return GlobalMemoryStatusEx(&ms) ? (double) std::min(ms.ullAvailPhys, ms.ullAvailPageFile) : 0.0;
#else
            double kb = 0;
            if (FILE* f = std::fopen("/proc/meminfo", "r")) {
                char line[256];
                while (std::fgets(line, sizeof line, f))
                    if (std::sscanf(line, "MemAvailable: %lf kB", &kb) == 1) break;
                std::fclose(f);
            }
            return kb * 1024;
#endif
        };
        // a's tokens and pictures are where b starts
        auto starts = [](const std::vector<int>& a, const std::vector<uint64_t>& as, const std::vector<int>& b,
                         const std::vector<uint64_t>& bs) {
            if (a.size() > b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i)
                if (a[i] != b[i] || (i < as.size() ? as[i] : 0) != (i < bs.size() ? bs[i] : 0)) return false;
            return true;
        };
        auto ring = [&](int v) { return M.L[M.V[v].l].sliding && M.V[v].kv_cap < ctx; };
        auto park_live = [&](const Snap& sn, const Park* keep) {
            const double t0 = now(), G = 1073741824.0;
            const int pos = sn.pos;
            if (drafter && draft_max_pos - pos > ik2::draft::max_cap(drafter)) return;
            const size_t row_b = (size_t) KD * kv_elem_b, cc[4] = {KD, KD, C, C};
            size_t need = drafter ? ik2::draft::context_bytes(drafter, pos) : 0;
            for (int v = 0; v < (int) M.V.size(); ++v)
                need += (size_t) 3 * (2 * KD + 2 * C) * 4 + 2 * (size_t) (ring(v) ? std::min(pos, c.window) : pos) * row_b;
            // (the same conversation parked at an earlier point: this one replaces it)
            for (size_t i = 0; i < parks.size();)
                if (parks[i].get() != keep && starts(parks[i]->ids, parks[i]->sig, hist, hist_sig) &&
                    parks[i]->ids.size() <= (size_t) pos)
                    parks.erase(parks.begin() + (long) i);
                else
                    ++i;
            size_t held = 0;
            for (auto& p : parks) held += p->bytes;
            double free_b = ram_free_now();
#ifdef _WIN32
            // The model file's pages stay in the engine's working set after the load, though the weights are in
            // VRAM, and Windows counts them as taken.  Handed back to its standby list (a page used again comes
            // back from there) they are free for this - about the model's size.
            if ((double) need > ((double) held + free_b - 4 * G) / 2 - (double) held && now() - park_trimmed > 60) {
                park_trimmed = now();
                SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
                free_b = ram_free_now();
            }
#endif
            double room = ((double) held + free_b - 4 * G) / 2;
            if (park_cap_gib > 0) room = std::min(room, park_cap_gib * G);
            while (!parks.empty() && ((double) (held + need) > room || parks.size() >= kParkMax)) {
                int lru = -1;
                for (int i = 0; i < (int) parks.size(); ++i)
                    if (parks[i].get() != keep && (lru < 0 || parks[i]->tick < parks[lru]->tick)) lru = i;
                if (lru < 0) break;
                held -= parks[lru]->bytes;
                parks.erase(parks.begin() + lru);
            }
            if ((double) (held + need) > room || parks.size() >= kParkMax) {
                std::fprintf(stderr, "ik2 slots: a conversation of %d tokens not kept (%.2f GiB; room for %.2f GiB)\n", pos,
                             need / G, std::max(0.0, room - held) / G);
                return;
            }
            auto p = std::make_unique<Park>();
            try {
                p->ids.assign(hist.begin(), hist.begin() + pos);
                p->sig.assign(hist_sig.begin(), hist_sig.begin() + (long) std::min(hist_sig.size(), (size_t) pos));
                p->h.resize(M.V.size() * 4);
                p->kv_k.resize(M.V.size());
                p->kv_v.resize(M.V.size());
                for (int v = 0; v < (int) M.V.size(); ++v) {
                    Layer& Ly = bind_visit(M, v);
                    use_dev(Ly.dev);
                    for (int i = 0; i < 4; ++i) {
                        p->h[v * 4 + i].resize(3 * cc[i] * 4);
                        std::memcpy(p->h[v * 4 + i].data(), sn.h[v * 4 + i].data(), 3 * cc[i] * 4);
                    }
                    if (ring(v)) {   // (the snapshot's window, in host RAM already)
                        const size_t n = (size_t) std::min(pos, c.window) * row_b;
                        p->kv_k[v].assign(sn.kv_k[v].begin(), sn.kv_k[v].begin() + (long) n);
                        p->kv_v[v].assign(sn.kv_v[v].begin(), sn.kv_v[v].begin() + (long) n);
                    } else {         // (the rows of positions 0 .. pos - 1)
                        const size_t n = (size_t) pos * row_b;
                        p->kv_k[v].resize(n);
                        p->kv_v[v].resize(n);
                        CU(cudaMemcpyAsync(p->kv_k[v].data(), g_kv_fp8 ? (void*) Ly.kc8 : (void*) Ly.kc, n, cudaMemcpyDefault, g_s));
                        CU(cudaMemcpyAsync(p->kv_v[v].data(), g_kv_fp8 ? (void*) Ly.vc8 : (void*) Ly.vc, n, cudaMemcpyDefault, g_s));
                    }
                }
                for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
                if (drafter) {
                    p->draft.resize(ik2::draft::context_bytes(drafter, pos));
                    ik2::draft::save_context(drafter, pos, p->draft.data(),
                                             sn.draft_local.empty() ? nullptr : sn.draft_local.data());
                }
            } catch (const std::bad_alloc&) {
                std::fprintf(stderr, "ik2 slots: a conversation of %d tokens not kept (no RAM for %.2f GiB)\n", pos, need / G);
                return;
            }
            p->bytes = need;
            p->tick = ++park_tick;
            parks.push_back(std::move(p));
            std::fprintf(stderr, "ik2 slots: kept a conversation of %d tokens (%.2f GiB) in %.0f ms; %zu kept, %.2f GiB\n",
                         pos, need / G, (now() - t0) * 1e3, parks.size(), (held + need) / G);
        };
        auto park_restore = [&](Park& p) {
            const double t0 = now();
            const int pos = (int) p.ids.size();
            const size_t row_b = (size_t) KD * kv_elem_b, cc[4] = {KD, KD, C, C};
            for (auto& sn : snaps) sn.pos = -1;   // (they were the other conversation's)
            Snap& sn = snaps[snap_next];
            ensure_snap(sn);
            snap_next = (snap_next + 1) % (int) snaps.size();
            for (int v = 0; v < (int) M.V.size(); ++v) {
                Layer& Ly = bind_visit(M, v);
                use_dev(Ly.dev);
                for (int i = 0; i < 4; ++i)
                    std::memcpy(sn.h[v * 4 + i].data(), p.h[v * 4 + i].data(), 3 * cc[i] * 4);
                if (ring(v)) {
                    std::copy(p.kv_k[v].begin(), p.kv_k[v].end(), sn.kv_k[v].begin());
                    std::copy(p.kv_v[v].begin(), p.kv_v[v].end(), sn.kv_v[v].begin());
                } else {
                    const size_t n = (size_t) pos * row_b;
                    CU(cudaMemcpyAsync(g_kv_fp8 ? (void*) Ly.kc8 : (void*) Ly.kc, p.kv_k[v].data(), n, cudaMemcpyDefault, g_s));
                    CU(cudaMemcpyAsync(g_kv_fp8 ? (void*) Ly.vc8 : (void*) Ly.vc, p.kv_v[v].data(), n, cudaMemcpyDefault, g_s));
                }
            }
            for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
            sn.pos = pos;
            if (drafter && !p.draft.empty()) {
                ik2::draft::load_context(drafter, pos, p.draft.data());
                if (!sn.draft_local.empty()) ik2::draft::save_local_context(drafter, sn.draft_local.data());
                draft_max_pos = pos;
            }
            snap_copy(sn, false);   // (the conv histories and sliding windows into the visits; the snapshot stays)
            hist = p.ids;
            hist_sig = p.sig;
            last.clear();
            p.tick = ++park_tick;
            std::fprintf(stderr, "ik2 slots: back to a conversation of %d tokens in %.0f ms\n", pos, (now() - t0) * 1e3);
        };
        auto parse_ints = [](const std::string& t) {
            std::vector<int> v;
            v.reserve(t.size() / 5 + 1);
            for (const char* p = t.c_str(); *p;) {
                if (*p == '-' && p[1] == 0) break;
                bool neg = false;
                if (*p == '-') {
                    neg = true;
                    ++p;
                }
                int val = 0;
                while ((unsigned) (*p - '0') < 10u) val = val * 10 + (*p++ - '0');
                v.push_back(neg ? -val : val);
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
            return v;
        };
#ifdef SIGUSR1
        std::signal(SIGUSR1, on_usr1);
#endif
        // Maya's protocol (serve/server.py's StrataEngine): "GEN <max_new> [key=value ...] <ids>" in; "PP ..." per
        // prompt pass, "T <id>" per token and "DONE <generated> <prompt> <prompt_ms> <decode_ms> <stop|length|cancel>
        // 0 0 <reused>" out; "STOP" mid-request ends it at the next token (or between the prompt's passes), "QUIT"
        // ends the engine.  The tokens a request ends at: --eos, else the GGUF's eos and <|endoftext|>.
        if (eos_ids.empty()) {
            if (const auto* e = S.get("tokenizer.ggml.eos_token_id")) eos_ids.push_back((int) e->u);
            eos_ids.push_back(199999);   // (Inkling 2's <|endoftext|>)
        }
        if (serve_maya) {
            std::printf("INFO engine=ik2 engine_kind=ik2 model=Inkling-2 kv=%s ctx=%d gpus=%d resident=%d logprobs=%d\n",
                        g_kv_fp8 ? "fp8" : "f16", ctx, n_gpu, g_fast ? 1 : 0, strata::ds4::kTopLogprobs);
            std::printf("READY %d stop\n", ctx);
        } else {
            std::printf("@READY ctx %d\n", ctx);
        }
        std::fflush(stdout);
        // stdin on a thread: a STOP while a request runs is seen at once (the request loop looks at g_cancel)
        // (static: the reader thread is detached and may outlive this scope at QUIT)
        static std::mutex in_m;
        static std::condition_variable in_cv;
        static std::deque<std::string> in_q;
        static bool in_eof = false;
        static std::atomic<bool> busy{false};
        std::thread([]() {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (l == "STOP" || l.rfind("STOP ", 0) == 0) {
                    if (busy) g_cancel = 1;
                    continue;
                }
                std::lock_guard<std::mutex> lk(in_m);
                in_q.push_back(l);
                in_cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(in_m);
            in_eof = true;
            in_cv.notify_one();
        }).detach();
        auto next_line = [&](std::string& l) {
            std::unique_lock<std::mutex> lk(in_m);
            in_cv.wait(lk, [&] { return !in_q.empty() || in_eof; });
            if (in_q.empty()) return false;
            l = std::move(in_q.front());
            in_q.pop_front();
            return true;
        };
        std::string line;
        std::mt19937_64 rng(1234);
        // speculative decoding (--draft, the resident path): the controller decides each step; IK2_DRAFT_WIDTH the
        // widest window, IK2_DRAFT_ADAPT=0 always that wide
        SpecCtl sctl;
        const bool spec_on = drafter && g_fast && g_block;
        const int draft_cap = drafter ? ik2::draft::max_cap(drafter) : 0;
        // IK2_DRAFT_MAX_P: disable speculation at or above this context length (default: drafter's global KV cap,
        // where truncation lowers acceptance and zero-overhead plain decode is faster and 100% deterministic).
        const int draft_max_p = drafter
            ? (getenv("IK2_DRAFT_MAX_P") ? std::max(0, atoi(getenv("IK2_DRAFT_MAX_P"))) : draft_cap)
            : 0;
        sctl.wmax = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, kBlockMax) : kBlockMax;
        sctl.adapt = !(getenv("IK2_DRAFT_ADAPT") && !atoi(getenv("IK2_DRAFT_ADAPT")));
        while (next_line(line)) {
            std::istringstream in(line);
            std::string cmd, stops_s, ids_s, emb_path;
            int max_new = 0, top_k = 0, pen_last_n = 64, req_lp_k = -1;
            double temp = 0, top_p = 1, min_p = 0;
            double pen_rep = 1.0, pen_freq = 0.0, pen_pres = 0.0;
            long long seed = -1;
            in >> cmd;
            if (cmd == "QUIT") {
                pop_dump();
                std::fflush(stdout);
                std::fflush(stderr);
                std::_Exit(0);
            }
            // GENI: GEN with the request's pictures - "GENI <max_new> [key=value ...] <pictures file> <ids>", the file
            // the image encoder's rows (SVE1 records back to back), one row an image token of the ids in order
            const bool geni = cmd == "GENI";
            if (cmd != "GEN" && !geni) {   // (Maya's PAUSE / WRAP and the like: not offered in READY, so not sent)
                if (!serve_maya) {
                    std::printf("@END error unknown_command 0 0 0 0\n");
                    std::fflush(stdout);
                }
                continue;
            }
            std::vector<int> stops;
            if (serve_maya) {
                in >> max_new;
                std::string w;
                while (in >> w) {
                    const size_t eq = w.find('=');
                    if (eq == std::string::npos) {
                        if (geni && emb_path.empty() && ids_s.empty() && w.find_first_not_of("0123456789,-") != std::string::npos)
                            emb_path = w;   // (the pictures' file comes before the ids)
                        else
                            ids_s = w;
                        continue;
                    }
                    const std::string k = w.substr(0, eq), v = w.substr(eq + 1);
                    if (k == "temperature") temp = std::atof(v.c_str());
                    else if (k == "top_p") top_p = std::atof(v.c_str());
                    else if (k == "min_p") min_p = std::atof(v.c_str());
                    else if (k == "top_k") top_k = std::atoi(v.c_str());
                    else if (k == "penalty_repeat") pen_rep = std::atof(v.c_str());
                    else if (k == "penalty_freq") pen_freq = std::atof(v.c_str());
                    else if (k == "penalty_present") pen_pres = std::atof(v.c_str());
                    else if (k == "penalty_last_n") pen_last_n = std::atoi(v.c_str());
                    else if (k == "seed") seed = std::atoll(v.c_str());
                    else if (k == "logprobs") req_lp_k = std::clamp(std::atoi(v.c_str()), 0, strata::ds4::kTopLogprobs);
                }
                stops = eos_ids;
            } else {
                in >> max_new >> temp >> top_p >> seed >> stops_s >> ids_s;
                stops = parse_ints(stops_s);
            }
            const std::vector<int> ids = parse_ints(ids_s);
            if (ids.empty() || (int) ids.size() + max_new > ctx) {
                if (serve_maya)
                    std::printf("ERR %s\nDONE 0 %zu 0 0 cancel 0 0 0\n",
                                ids.empty() ? "an empty prompt" :
                                    ("the prompt and max_tokens pass the context (" + std::to_string(ctx) + ")").c_str(),
                                ids.size());
                else
                    std::printf("@END error %s %zu 0 0 0\n", ids.empty() ? "empty_prompt" : "context_length", ids.size());
                std::fflush(stdout);
                continue;
            }
            g_img.clear();
            std::vector<uint64_t> sig(ids.size(), 0);
            if (!emb_path.empty()) {
                const std::string err = load_pictures(emb_path, ids, image_token, c.C, g_img, sig);
                if (!err.empty()) {
                    g_img.clear();
                    std::printf("ERR %s\nDONE 0 %zu 0 0 cancel 0 0 0\n", err.c_str(), ids.size());
                    std::fflush(stdout);
                    continue;
                }
            }
            busy = true;
            if (seed >= 0) rng.seed((uint64_t) seed);
            g_cancel = 0;
            size_t L = 0;   // (a picture's position is the same only with the same rows: its hash beside its token)
            auto hsig = [&](size_t i) { return i < hist_sig.size() ? hist_sig[i] : (uint64_t) 0; };
            while (L < hist.size() && L < ids.size() && hist[L] == ids[L] && hsig(L) == sig[L]) ++L;
            if (park_on && (hist.size() >= (size_t) kParkLeast || !parks.empty())) {
                int live = 0;   // what the state held gives this request (as below: L, or a snapshot at or before it)
                if (L == hist.size() && (L < ids.size() || !last.empty())) live = (int) L;
                else
                    for (auto& sn : snaps)
                        if (sn.pos >= 0 && sn.pos <= (int) L && sn.pos < (int) ids.size()) live = std::max(live, sn.pos);
                int top = -1;   // the held conversation's latest snapshot: what parking it keeps
                for (int i = 0; i < (int) snaps.size(); ++i)
                    if (snaps[i].pos >= 0 && (top < 0 || snaps[i].pos > snaps[top].pos)) top = i;
                Park* back = nullptr;   // the parked conversation this request goes on from the furthest
                for (auto& p : parks)
                    if (p->ids.size() < ids.size() && (int) p->ids.size() > live + kParkGain &&
                        (!back || p->ids.size() > back->ids.size()) && starts(p->ids, p->sig, ids, sig))
                        back = p.get();
                if (top >= 0 && snaps[top].pos >= kParkLeast && snaps[top].pos > live + kParkGain)
                    park_live(snaps[top], back);
                if (back) {
                    park_restore(*back);
                    L = hist.size();
                }
            }
            if (L < hist.size() || L == ids.size()) {
                // back to the latest snapshot at or before L that leaves a token to run (one past it is dropped:
                // its position's state follows from a prefix the request does not share; also verify drafter's global
                // ring has not overwritten sn.pos since it was captured)
                const int dcap = drafter ? ik2::draft::max_cap(drafter) : (1 << 30);
                int best = -1;
                for (int i = 0; i < (int) snaps.size(); ++i)
                    if (snaps[i].pos >= 0 && snaps[i].pos <= (int) L && snaps[i].pos < (int) ids.size() &&
                        (!drafter || draft_max_pos - snaps[i].pos <= dcap) &&
                        (best < 0 || snaps[i].pos > snaps[best].pos))
                        best = i;
                if (L == hist.size() && L == ids.size() && !last.empty()) {
                    // (the same tokens again: the last logits answer)
                } else if (best >= 0) {
                    const int sp = snaps[best].pos;
                    snap_copy(snaps[best], false);
                    for (auto& sn : snaps)
                        if (sn.pos > sp) sn.pos = -1;
                    hist.resize(sp);
                    if (hist_sig.size() > (size_t) sp) hist_sig.resize(sp);
                    last.clear();
                    L = sp;
                } else {
                    reset(), L = 0;
                }
            }
            const int cached = (int) L;
            const double t0 = now();
            const uint64_t miss0 = dev_cache(0).misses, bytes0 = dev_cache(0).bytes_up;
            for (auto& v : g_cnt_hist) v = 0;
            for (auto& v : g_src_hist) v = 0;
            bool cancelled = false;
            if (tier_active && ids.size() - L >= (size_t)2 * chunk) replace_expert_pools(M, false);
            if (L < ids.size()) {
                const int T_sup = g_dev[0].W.T_sup;
                const int sub_chunk = std::min(g_dev[0].W.Tm, 512);
                if (T_sup > 0 && (n_gpu == 1 || dual()) && (int) (ids.size() - L) > 64) {
                    BigScratch bs;
                    const int T_pass = big_begin(M, g_dev[0].W, dev_cache(0), (int) (ids.size() - L), (int) ids.size(), bs);
                    for (size_t p0 = L; p0 < ids.size(); p0 += T_pass) {
                        if (g_cancel) {   // (a prompt half run: nothing of it is kept)
                            cancelled = true;
                            break;
                        }
                        const int n = (int) std::min<size_t>(T_pass, ids.size() - p0);
                        const bool last_c = p0 + n == ids.size();
                        std::vector<float> lo;
                        forward_prefill_sup(M, ids.data() + p0, n, (int) p0, sub_chunk,
                                            last_c ? OutMode::kLogits : OutMode::kNone, lo, nullptr, t_exp);
                        if (last_c) last = std::move(lo);
                        if (serve_maya) {   // (read, total, ms, tok/s, reused)
                            const double ms = (now() - t0) * 1e3;
                            std::printf("PP %zu %zu %.0f %.1f %d\n", p0 + n, ids.size(), ms,
                                        (p0 + n - L) / std::max(1e-3, ms / 1e3), (int) L);
                            std::fflush(stdout);
                        }
                    }
                    big_end(g_dev[0].W, dev_cache(0), bs);
                } else {
                    for (size_t p0 = L; p0 < ids.size(); p0 += chunk) {
                        if (g_cancel) {   // (a prompt half run: nothing of it is kept)
                            cancelled = true;
                            break;
                        }
                        const int n = (int) std::min<size_t>(chunk, ids.size() - p0);
                        const bool last_c = p0 + n == ids.size();
                        const int total_end = (int) ids.size();
                        const bool want_draft = drafter && total_end < draft_max_p &&
                                                (last_c || total_end - ((int) p0 + n) < draft_cap);
                        std::vector<float> lo;
                        g_taps_active = want_draft;
                        forward(M, ids.data() + p0, n, (int) p0, false, last_c ? OutMode::kLogits : OutMode::kNone,
                                std::string(), lo, nullptr, t_exp);
                        g_taps_active = true;
                        if (last_c) last = std::move(lo);
                        if (want_draft) {   // (the drafter's context for these positions, from their taps)
                            ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, n, (int) p0, total_end);
                            if (last_c) ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
                            draft_max_pos = std::max(draft_max_pos, (int) p0 + n);
                        }
                        if (serve_maya && ids.size() - L > (size_t)chunk) {
                            const double ms = (now() - t0) * 1e3;
                            std::printf("PP %zu %zu %.0f %.1f %d\n", p0 + n, ids.size(), ms,
                                        (p0 + n - L) / std::max(1e-3, ms / 1e3), cached);
                            std::fflush(stdout);
                        }
                    }
                }
            }
            if (cancelled) {
                reset();
                if (serve_maya) std::printf("DONE 0 %zu %.1f 0 cancel 0 0 %d\n", ids.size(), (now() - t0) * 1e3, cached);
                else std::printf("@END cancelled %zu %d %.3f %.3f\n", ids.size(), cached, now() - t0, 0.0);
                std::fflush(stdout);
                busy = false;
                continue;
            }
            if (L < ids.size()) {
                hist = ids;
                hist_sig = sig;
                Snap& sn = snaps[snap_next];
                snap_next = (snap_next + 1) % (int) snaps.size();
                sn.pos = (int) hist.size();
                snap_copy(sn, true);
            }
            place_decode(M, (int)ids.size());
            const double t1 = now();
            if (getenv("IK2_STATS"))
                std::printf("prefill stats: %zu tokens run, %llu expert copies (%.1f GiB) in %.2f s; experts that ran 1 / 2 / 3-7 / 8+ "
                            "tokens: %llu / %llu / %llu / %llu\n",
                            ids.size() - (size_t) cached, (unsigned long long) (dev_cache(0).misses - miss0),
                            (dev_cache(0).bytes_up - bytes0) / 1073741824.0, t1 - t0,
                            (unsigned long long) g_cnt_hist[0], (unsigned long long) g_cnt_hist[1],
                            (unsigned long long) g_cnt_hist[2], (unsigned long long) g_cnt_hist[3]);
            if (getenv("IK2_STATS"))
                std::printf("prefill sources: used and cached %llu, used and prefetched %llu, used and copied after the "
                            "routing %llu, prefetched and unused %llu\n",
                            (unsigned long long) g_src_hist[0], (unsigned long long) g_src_hist[1],
                            (unsigned long long) g_src_hist[2], (unsigned long long) g_src_hist[3]);
            SampleCfg req_sc;
            req_sc.temp = temp, req_sc.top_p = top_p, req_sc.min_p = min_p, req_sc.top_k = top_k;
            req_sc.pen_rep = pen_rep, req_sc.pen_freq = pen_freq, req_sc.pen_pres = pen_pres, req_sc.pen_last_n = pen_last_n;
            req_sc.salt = rng();
            req_sc.rng = &rng;
            const bool has_pen = req_sc.has_penalties();
            const bool turn_spec = spec_on && (int) hist.size() < draft_max_p;
            if (turn_spec) sctl.begin_request((int) hist.size(), temp <= 0);
            const uint64_t sctl_acc0 = sctl.accepted, sctl_dr0 = sctl.drafted;
            auto pick_top = [&](std::vector<std::pair<float, int>>& cd) -> int {
                const auto dist = sample_dist(cd, req_sc);
                return sample_from(dist, rng);
            };
            auto pick = [&](const float* r) -> int {
                const float* rp = r;
                std::vector<float> adj;
                if (has_pen) {
                    adj.assign(r, r + c.n_vocab);
                    apply_penalties_row(adj.data(), c.n_vocab, hist, {}, req_sc);
                    rp = adj.data();
                }
                if (temp <= 0) return (int) (std::max_element(rp, rp + c.n_vocab) - rp);
                std::vector<std::pair<float, int>> cd(c.n_vocab);
                for (int v = 0; v < c.n_vocab; ++v) cd[v] = {rp[v], v};
                return pick_top(cd);
            };
            auto pick_cand = [&]() -> int {
                std::vector<std::pair<float, int>> cd(g_cand.n);
                for (int i = 0; i < g_cand.n; ++i) cd[i] = {g_cand.val[i], g_cand.idx[i]};
                return pick_top(cd);
            };
            // IK2_CAND=0: sampling takes the whole vocabulary's logits from the device every token
            const bool use_cand = !has_pen && !(getenv("IK2_CAND") && !std::atoi(getenv("IK2_CAND")));
            bool cand = false;   // the last token's logits came as candidates (g_cand), not in `last`
            auto compute_host_lp = [&](const float* row, int t_id) -> strata::ds4::LogprobRow {
                strata::ds4::LogprobRow r;
                const int32_t* hp = nullptr;
                int hn = 0;
                if (has_pen && !hist.empty()) {
                    const size_t win = pen_last_n < 0 ? hist.size() : std::min<size_t>(hist.size(), (size_t) pen_last_n);
                    hp = reinterpret_cast<const int32_t*>(hist.data() + (hist.size() - win));
                    hn = (int) win;
                }
                strata::ds4::logprob_row_host(row, c.n_vocab, hp, hn, (float) pen_rep, (float) pen_freq,
                                              (float) pen_pres, t_id, req_lp_k, r);
                return r;
            };
            strata::ds4::LogprobRow pending_lp;
            bool has_pending_lp = false;
            const char* reason = "length";
            int n_out = 0;
            int greedy_tok = temp <= 0 && !last.empty() ? pick(last.data()) : -1;
            int pending_sample = -1;
            const RowSampler suffix_sample = temp > 0 ? RowSampler(pick) : RowSampler{};
            int suffix_at = 0;
            SuffixStats suffix_stats;
            size_t next_placement = hist.size() + kPlacementInterval;
            for (int i = 0; i < max_new; ++i) {
                if (g_managed_experts && hist.size() >= next_placement) {
                    place_decode(M, (int)hist.size());
                    next_placement = hist.size() + kPlacementInterval;
                }
                if (g_cancel) {
                    reason = "cancelled";
                    break;
                }
                const int tok = temp <= 0             ? greedy_tok
                                : pending_sample >= 0 ? pending_sample
                                : cand                ? pick_cand()
                                                      : pick(last.data());
                pending_sample = -1;
                ++n_out;
                std::printf(serve_maya ? "T %d\n" : "@TOK %d\n", tok);
                if (serve_maya && req_lp_k >= 0) {
                    strata::ds4::LogprobRow lp_row;
                    if (has_pending_lp) {
                        lp_row = pending_lp;
                        has_pending_lp = false;
                    } else if (cand) {
                        Work& Wlp = dev_work(g_fast ? 0 : g_cur);
                        ik2_compute_logprobs_gpu(Wlp.logits, c.n_rows, c.n_vocab, 1, &tok, req_lp_k, &lp_row, g_s);
                    } else if (!last.empty()) {
                        lp_row = compute_host_lp(last.data(), tok);
                    }
                    std::printf("%s\n", strata::ds4::lp_line(-1, lp_row).c_str());
                }
                std::fflush(stdout);
                if (std::find(stops.begin(), stops.end(), tok) != stops.end()) {
                    reason = "stop";
                    break;
                }
                if (i + 1 == max_new) break;
                if (suffix_window && !has_pen && req_lp_k < 0 && i >= suffix_at) {
                    std::vector<int> next;
                    const int n =
                        verify_suffix(M, hist, tok, max_new - i - 1, stops, next, t_exp, suffix_stats, suffix_sample);
                    if (n) {
                        hist.push_back(tok);
                        if (g_cancel) {
                            if (n > 1) rollback(M, 1);
                            last.clear();
                            reason = "cancelled";
                            break;
                        }
                        for (int j = 0; j < n - 1; ++j) {
                            std::printf(serve_maya ? "T %d\n" : "@TOK %d\n", next[j]);
                            hist.push_back(next[j]);
                        }
                        std::fflush(stdout);
                        n_out += n - 1;
                        i += n - 1;
                        if (temp <= 0)
                            greedy_tok = next.back();
                        else
                            pending_sample = next.back();
                        last.clear();
                        if (n < 8) suffix_at = i + 16;
                        continue;
                    }
                }
                const int cur_P = (int) hist.size();
                const bool step_spec = turn_spec && cur_P < draft_max_p;
                const int B = (step_spec && !has_pen) ? sctl.choose(std::min(max_new - i - 1, ctx - cur_P), cur_P) : 1;
                if (B >= 2) {
                    std::vector<int> next;
                    std::vector<strata::ds4::LogprobRow> spec_lps;
                    const double ts = now();
                    spec_step(M, drafter, tok, cur_P, B, req_sc, stops, next, 0,
                              serve_maya ? req_lp_k : -1, (serve_maya && req_lp_k >= 0) ? &spec_lps : nullptr);
                    sctl.took_spec(B, (int) next.size() - 1, now() - ts, cur_P);
                    hist.push_back(tok);
                    for (size_t j = 0; j + 1 < next.size(); ++j) {
                        std::printf(serve_maya ? "T %d\n" : "@TOK %d\n", next[j]);
                        if (serve_maya && req_lp_k >= 0 && j < spec_lps.size())
                            std::printf("%s\n", strata::ds4::lp_line(-1, spec_lps[j]).c_str());
                        hist.push_back(next[j]);
                    }
                    draft_max_pos = std::max(draft_max_pos, (int) hist.size());
                    std::fflush(stdout);
                    n_out += (int) next.size() - 1;
                    i += (int) next.size() - 1;
                    if (temp <= 0) greedy_tok = next.back();
                    else pending_sample = next.back();
                    if (serve_maya && req_lp_k >= 0 && !spec_lps.empty()) {
                        pending_lp = spec_lps.back();
                        has_pending_lp = true;
                    }
                    last.clear();
                    cand = false;
                    if (g_cancel) {
                        reason = "cancelled";
                        break;
                    }
                    continue;
                }
                const double tp0 = now();
                if (temp <= 0 && !has_pen) {
                    std::vector<float> lo;
                    std::vector<int> ag;
                    forward(M, &tok, 1, cur_P, false, OutMode::kArgmax, std::string(), lo, &ag, t_exp);
                    greedy_tok = ag[0];
                    if (serve_maya && req_lp_k >= 0) {
                        Work& Wlp = dev_work(g_fast ? 0 : g_cur);
                        ik2_compute_logprobs_gpu(Wlp.logits, c.n_rows, c.n_vocab, 1, &greedy_tok, req_lp_k,
                                                 &pending_lp, g_s, c.logit_cap);
                        has_pending_lp = true;
                    }
                    last.clear();
                } else {
                    std::vector<float> lo;
                    forward(M, &tok, 1, cur_P, false, use_cand ? OutMode::kCand : OutMode::kLogits,
                            std::string(), lo, nullptr, t_exp);
                    cand = use_cand && g_cand.n >= 0;
                    last = std::move(lo);
                }
                if (step_spec) {   // async on g_s: overlaps drafter context update with CPU token emit & next embed
                    ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, 1, cur_P);
                    ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, 0);
                    draft_max_pos = std::max(draft_max_pos, cur_P + 1);
                    if (!has_pen) sctl.took_plain(now() - tp0, cur_P);
                }
                hist.push_back(tok);
                if (temp <= 0 && has_pen) greedy_tok = pick(last.data());
            }
            if (suffix_stats.forwards)
                std::fprintf(stderr, "suffix: %d target forwards verified %d inputs, accepted %d/%d proposals\n",
                             suffix_stats.forwards, suffix_stats.inputs, suffix_stats.accepted, suffix_stats.offered);
            if (spec_on && getenv("IK2_STATS"))
                std::fprintf(stderr, "speculative: %llu windows, %llu of %llu drafts accepted, %llu plain tokens\n",
                             (unsigned long long) sctl.steps, (unsigned long long) sctl.accepted,
                             (unsigned long long) sctl.drafted, (unsigned long long) sctl.plain);
            const int rep_acc = suffix_stats.accepted + (int) (sctl.accepted - sctl_acc0);
            const int rep_off = suffix_stats.offered + (int) (sctl.drafted - sctl_dr0);
            if (serve_maya)
                std::printf("DONE %d %zu %.1f %.1f %s %d %d %d\n", n_out, ids.size(), (t1 - t0) * 1e3,
                            (now() - t1) * 1e3, std::strcmp(reason, "cancelled") == 0 ? "cancel" : reason,
                            rep_acc, rep_off, cached);
            else
                std::printf("@END %s %zu %d %.3f %.3f\n", reason, ids.size(), cached, t1 - t0, now() - t1);
            std::fflush(stdout);
            busy = false;
        }
        return 0;
    }
    if ((int) prompt.size() + gen > ctx) die("prompt + gen past --ctx");
    // the prompt
    std::vector<float> logits;
    double t_exp = 0;
    const double tp = now();
    const bool all = !dump.empty();
    int first_best = -1;
    const int T_sup = g_dev[0].W.T_sup;
    const int sub_chunk = std::min(g_dev[0].W.Tm, 512);
    if (T_sup > 0 && (n_gpu == 1 || dual()) && !drafter && !all && (int) prompt.size() > 64) {
        BigScratch bs;
        const int T_pass = big_begin(M, g_dev[0].W, dev_cache(0), (int) prompt.size(), (int) prompt.size(), bs);
        if (T_pass != T_sup) std::printf("prefill passes of %d tokens (scratch lent by the expert cache)\n", T_pass);
        for (int p0 = 0; p0 < (int) prompt.size(); p0 += T_pass) {
            const int n = std::min(T_pass, (int) prompt.size() - p0);
            const bool last = p0 + n == (int) prompt.size();
            const OutMode om = (last && gen > 0) ? OutMode::kArgmax : OutMode::kNone;
            std::vector<float> lo;
            std::vector<int> ag;
            forward_prefill_sup(M, prompt.data() + p0, n, p0, sub_chunk, om, lo, &ag, t_exp);
            if (last && !ag.empty()) first_best = ag[0];
        }
        big_end(g_dev[0].W, dev_cache(0), bs);
    } else {
        const int cli_draft_cap = drafter ? ik2::draft::max_cap(drafter) : 0;
        const int cli_draft_max_p = drafter
            ? (getenv("IK2_DRAFT_MAX_P") ? std::max(0, atoi(getenv("IK2_DRAFT_MAX_P"))) : cli_draft_cap)
            : 0;
        for (int p0 = 0; p0 < (int) prompt.size(); p0 += chunk) {
            const int n = std::min(chunk, (int) prompt.size() - p0);
            const bool last = p0 + n == (int) prompt.size();
            const int total_end = (int) prompt.size();
            const bool want_draft = drafter && total_end < cli_draft_max_p &&
                                    (last || total_end - (p0 + n) < cli_draft_cap);
            const OutMode om = all ? OutMode::kLogits : (!last ? OutMode::kNone : ((gen > 0 || drafter) ? OutMode::kArgmax : OutMode::kNone));
            std::vector<float> lo;
            std::vector<int> ag;
            g_taps_active = want_draft;
            forward(M, prompt.data() + p0, n, p0, all, om, all ? dump : std::string(), lo, &ag, t_exp);
            g_taps_active = true;
            if (all) logits.insert(logits.end(), lo.begin(), lo.end());
            else if (last && !ag.empty()) first_best = ag[0];
            if (want_draft) {
                ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, n, p0, total_end);
                if (last) ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
            }
        }
    }
    const double prompt_s = now() - tp;
    std::printf("prompt: %zu tokens in %.2f s (%.1f tok/s); experts %.2f s of it, uploads %.2f s; cache %llu hits, "
                "%llu misses, %.1f GiB copied\n",
                prompt.size(), prompt_s, prompt.size() / prompt_s, t_exp, ec_sum([](ExpertCache& e) { return e.t_up; }),
                (unsigned long long) ec_sum([](ExpertCache& e) { return e.hits; }),
                (unsigned long long) ec_sum([](ExpertCache& e) { return e.misses; }),
                ec_sum([](ExpertCache& e) { return e.bytes_up; }) / 1073741824.0);
    std::fflush(stdout);
    if (all) {
        // log-probabilities of every prompt position
        std::vector<float> lp(logits.size());
        for (size_t t = 0; t < prompt.size(); ++t) {
            const float* r = logits.data() + t * c.n_vocab;
            double m = -1e30, s = 0;
            for (int v = 0; v < c.n_vocab; ++v) m = std::max(m, (double) r[v]);
            for (int v = 0; v < c.n_vocab; ++v) s += std::exp(r[v] - m);
            const double ls = m + std::log(s);
            for (int v = 0; v < c.n_vocab; ++v) lp[t * c.n_vocab + v] = (float) (r[v] - ls);
        }
        FILE* f = std::fopen((dump + "/logprobs.f32").c_str(), "wb");
        std::fwrite(lp.data(), 4, lp.size(), f);
        std::fclose(f);
        const float* r_last = logits.data() + (prompt.size() - 1) * c.n_vocab;
        first_best = (int) (std::max_element(r_last, r_last + c.n_vocab) - r_last);
        logits.clear();
    }
    if (gen) place_decode(M, (int)prompt.size());
    if (g_prof)   // (IK2_PROF=1: every phase synchronised - slower, but each one's GPU time)
        std::printf("prompt profile: attention %.2f s - the loop's banks, residuals and norms in %.2f s, q k v r gate products and convs "
                    "%.2f s, q k v prepared and cached %.2f s, the attention kernels %.2f s, the output's product and "
                    "conv %.2f s, the MoE's residual and norm %.2f s; router %.2f s, uploads %.2f "
                    "s, experts %.2f s, rest %.2f s\n",
                    g_pf.attn + g_pf.core + g_pf.pre + g_pf.proj + g_pf.prep + g_pf.post, g_pf.pre, g_pf.proj,
                    g_pf.prep, g_pf.core, g_pf.post, g_pf.attn, g_pf.route, g_pf.upload, g_pf.experts, g_pf.rest);
    if (g_prof)
        std::printf("attention: %d heads, %d kv heads of %d, relative states %d, extent %d (sliding %d), window %d\n",
                    c.H, c.KV, c.D, c.d_rel, c.extent, c.extent_swa, c.window);
    // greedy generation
    g_pf = Prof{};
    std::vector<int> out;
    const double tg = now();
    const uint64_t h0 = (uint64_t) ec_sum([](ExpertCache& e) { return e.hits; }),
                   m0 = (uint64_t) ec_sum([](ExpertCache& e) { return e.misses; });
    int n_steps = 0;
    const int verify_check = getenv("IK2_VERIFY_CHECK") ? std::atoi(getenv("IK2_VERIFY_CHECK")) : 0;
    const int block_check = getenv("IK2_BLOCK_CHECK") ? std::atoi(getenv("IK2_BLOCK_CHECK")) : 0;
    double t_draft = 0, t_verify = 0;
    std::vector<int> acc_hist(ik2::draft::kBlock, 0);
    // IK2_FORCE=FILE (comma-separated ids): the tokens fed are these instead of the model's own picks, and how often
    // its pick agrees with the next one is counted - two builds then run the same tokens (a fair speed comparison)
    // and the agreement measures their numerics on real text
    std::vector<int> force;
    int agree = 0;
    if (getenv("IK2_FORCE")) {
        FILE* ff = std::fopen(getenv("IK2_FORCE"), "r");
        if (!ff) die("IK2_FORCE: cannot read the file");
        int v;
        while (std::fscanf(ff, "%d,", &v) == 1) force.push_back(v);
        std::fclose(ff);
    }
    // IK2_LOGITS_OUT=FILE: every generated token's logits [n_vocab] F32 appended there (with IK2_FORCE: two builds'
    // logits over the same tokens, to compare)
    FILE* lo = getenv("IK2_LOGITS_OUT") ? std::fopen(getenv("IK2_LOGITS_OUT"), "wb") : nullptr;
    const bool use_suffix = suffix_window && !lo && force.empty() && !drafter;
    std::vector<int> suffix_hist;
    if (use_suffix) suffix_hist = prompt;
    int suffix_at = 0;
    SuffixStats suffix_stats;
    int next_placement = kPlacementInterval;
    for (int i = 0, best = first_best; i < gen && !drafter; ++i) {
        if (g_managed_experts && i >= next_placement) {
            place_decode(M, (int)prompt.size() + i);
            next_placement = i + kPlacementInterval;
        }
        const int tok = i < (int) force.size() ? force[i] : best;
        if (i < (int) force.size()) agree += best == force[i];
        out.push_back(tok);
        std::printf("%d%s", tok, i + 1 < gen ? "," : "\n");
        std::fflush(stdout);
        if (i + 1 == gen) break;
        if (use_suffix) {
            std::vector<int> next;
            const int n =
                i < suffix_at ? 0 : verify_suffix(M, suffix_hist, tok, gen - i - 1, {}, next, t_exp, suffix_stats);
            suffix_hist.push_back(tok);
            if (n) {
                for (int j = 0; j < n - 1; ++j) {
                    out.push_back(next[j]);
                    suffix_hist.push_back(next[j]);
                    std::printf("%d,", next[j]);
                }
                i += n - 1;
                best = next.back();
                if (n < 8) suffix_at = i + 16;
                continue;
            }
        }
        std::vector<int> ag;
        if (lo) logits.clear();
        forward(M, &tok, 1, (int) prompt.size() + i, false, lo ? OutMode::kLogits : OutMode::kArgmax, std::string(),
                logits, &ag, t_exp);
        if (lo) {
            std::fwrite(logits.data(), sizeof(float), (size_t) c.n_vocab, lo);
            best = (int) (std::max_element(logits.begin(), logits.begin() + c.n_vocab) - logits.begin());
        } else {
            best = ag[0];
        }
    }
    if (lo) std::fclose(lo);
    if (!force.empty())
        std::printf("forced: %d tokens fed, the model's pick agreed with the next one %d times (%.2f%%)\n",
                    (int) std::min<size_t>(force.size(), out.size()), agree,
                    100.0 * agree / std::max<size_t>(1, std::min<size_t>(force.size(), out.size())));

    if (suffix_stats.forwards)
        std::fprintf(stderr, "suffix: %d target forwards verified %d inputs, accepted %d/%d proposals\n",
                     suffix_stats.forwards, suffix_stats.inputs, suffix_stats.accepted, suffix_stats.offered);
    SpecCtl ctl;
    if (drafter && g_fast && g_block && !block_check && !verify_check) {
        // (the resident path: the controller picks plain tokens or a window; greedy, as the CLI's generation is)
        ctl.wmax = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, kBlockMax) : kBlockMax;
        ctl.adapt = !(getenv("IK2_DRAFT_ADAPT") && !atoi(getenv("IK2_DRAFT_ADAPT")));
        const int cli_draft_max_p = getenv("IK2_DRAFT_MAX_P") ? std::max(0, atoi(getenv("IK2_DRAFT_MAX_P")))
                                                              : ik2::draft::max_cap(drafter);
        const bool cli_turn_spec = (int) prompt.size() < cli_draft_max_p;
        int anchor = first_best, P = (int) prompt.size();
        if (cli_turn_spec) ctl.begin_request(P, true);
        out.push_back(anchor);
        const SampleCfg sc;
        std::vector<int> next;
        while ((int) out.size() < gen && P < ctx) {
            const int room = std::min(gen - (int) out.size(), ctx - P);
            const bool step_spec = cli_turn_spec && P < cli_draft_max_p;
            const int B = step_spec ? ctl.choose(room, P) : 1;
            const double ts = now();
            if (B < 2) {
                std::vector<float> lo;
                std::vector<int> ag;
                forward(M, &anchor, 1, P, false, OutMode::kArgmax, std::string(), lo, &ag, t_exp);
                if (step_spec) {
                    ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, 1, P);
                    ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, 0);
                    ctl.took_plain(now() - ts, P);
                }
                anchor = ag[0], P += 1;
                out.push_back(anchor);
                continue;
            }
            spec_step(M, drafter, anchor, P, B, sc, std::vector<int>{}, next);
            ctl.took_spec(B, (int) next.size() - 1, now() - ts, P);
            for (int j = 0; j < (int) next.size() && (int) out.size() < gen; ++j) out.push_back(next[j]);
            P += (int) next.size();
            anchor = next.back();
        }
        for (size_t j = 0; j < out.size(); ++j) std::printf("%d%s", out[j], j + 1 < out.size() ? "," : "\n");
    } else if (drafter) {
        // draft 7 after the anchor, verify the 8 in one call, keep the agreeing prefix and the target's next token
        float *raw = dalloc<float>(c.C), *anchor_h = dalloc<float>(c.C);
        auto argmax_row = [&](const float* r) { return (int) (std::max_element(r, r + c.n_vocab) - r); };
        int anchor = first_best, P = (int) prompt.size();
        out.push_back(anchor);
        // IK2_DRAFT_WIDTH: the tokens a step verifies, the anchor and width - 1 drafts (2 .. 8)
        const int width = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, ik2::draft::kBlock)
                                                    : ik2::draft::kBlock;
        const bool margin_check = getenv("IK2_MARGIN") != nullptr;
        while ((int) out.size() < gen && P < ctx) {
            const int B = std::min(width, ctx - P);
            const double t0 = now();
            embed_row(M, anchor, raw, anchor_h);
            int dr[ik2::draft::kBlock - 1];
            if (B > 1) ik2::draft::propose(drafter, anchor, anchor_h, P, draft_head, c.n_rows, c.n_vocab, dr, B - 1);
            const double t1 = now();
            int tk[ik2::draft::kBlock];
            tk[0] = anchor;
            for (int j = 1; j < B; ++j) tk[j] = dr[j - 1];
            g_rec = true;
            logits.clear();
            std::vector<int> ag;
            const bool need_logits = n_steps < verify_check || margin_check;
            const bool use_block = g_fast && g_block && !need_logits;
            if (use_block && n_steps < block_check) {
                // (IK2_BLOCK_CHECK=n: the first n windows through both paths, their logits compared; forward()'s
                //  then taken)
                std::vector<float> lb;
                fast_block(M, tk, B, P, OutMode::kLogits, lb, nullptr);
                block_rollback(0);
                forward(M, tk, B, P, true, OutMode::kLogits, std::string(), logits, nullptr, t_exp);
                double mx = 0, kl = 0;
                int dis = 0;
                for (int j = 0; j < B; ++j) {
                    const float* a = logits.data() + (size_t) j * c.n_vocab;
                    const float* b = lb.data() + (size_t) j * c.n_vocab;
                    double ma = -1e30, mb = -1e30, sa = 0, sb = 0;
                    for (int v = 0; v < c.n_vocab; ++v) ma = std::max(ma, (double) a[v]), mb = std::max(mb, (double) b[v]);
                    for (int v = 0; v < c.n_vocab; ++v) sa += std::exp(a[v] - ma), sb += std::exp(b[v] - mb);
                    for (int v = 0; v < c.n_vocab; ++v) {
                        mx = std::max(mx, (double) std::fabs(a[v] - b[v]));
                        const double pa = std::exp(a[v] - ma) / sa;
                        if (pa > 0) kl += pa * ((a[v] - ma - std::log(sa)) - (b[v] - mb - std::log(sb)));
                    }
                    dis += argmax_row(a) != argmax_row(b);
                }
                std::printf("block check, step %d (%d tokens at %d): max |dlogit| %.4f, KL %.2e a row, argmax differs in %d\n",
                            n_steps, B, P, mx, kl / B, dis);
                ag.clear();
                for (int j = 0; j < B; ++j) ag.push_back(argmax_row(logits.data() + (size_t) j * c.n_vocab));
            } else if (use_block)
                fast_block(M, tk, B, P, OutMode::kArgmax, logits, &ag);
            else
                forward(M, tk, B, P, true, need_logits ? OutMode::kLogits : OutMode::kArgmax, std::string(), logits,
                        &ag, t_exp);
            if (n_steps < verify_check) {
                // the same window again through each other path (the convs' history taken back first): the
                // logits' largest difference and the argmax disagreements against the grouped run
                const bool ge = g_group_exp, ga = g_group_attn;
                const int modes[3][2] = {{0, 0}, {1, 0}, {0, 1}};
                const char* names[3] = {"neither grouped", "experts grouped only", "attention grouped only"};
                for (int m = 0; m < 3; ++m) {
                    rollback(M, 0);
                    g_group_exp = modes[m][0], g_group_attn = modes[m][1];
                    std::vector<float> lb;
                    forward(M, tk, B, P, true, OutMode::kLogits, std::string(), lb, nullptr, t_exp);
                    double mx = 0;
                    int dis = 0;
                    for (int j = 0; j < B; ++j) {
                        const float* a = logits.data() + (size_t) j * c.n_vocab;
                        const float* b = lb.data() + (size_t) j * c.n_vocab;
                        for (int v = 0; v < c.n_vocab; ++v) mx = std::max(mx, (double) std::fabs(a[v] - b[v]));
                        dis += argmax_row(a) != argmax_row(b);
                    }
                    std::printf("verify check, step %d, grouped vs %s: max |dlogit| %.4f, argmax differs in %d of %d rows\n",
                                n_steps, names[m], mx, dis, B);
                }
                g_group_exp = ge, g_group_attn = ga;
                rollback(M, 0);
                logits.clear();
                forward(M, tk, B, P, true, OutMode::kLogits, std::string(), logits, nullptr, t_exp);
            }
            g_rec = false;
            int g[ik2::draft::kBlock];
            if (need_logits) {
                for (int j = 0; j < B; ++j) g[j] = argmax_row(logits.data() + (size_t) j * c.n_vocab);
            } else {
                for (int j = 0; j < B; ++j) g[j] = ag[j];
            }
            if (margin_check) {   // the target's top-2 margin at each verified position (near ties flip)
                for (int j = 0; j < B; ++j) {
                    const float* r = logits.data() + (size_t) j * c.n_vocab;
                    float b1 = -1e30f, b2 = -1e30f;
                    int i1 = -1, i2 = -1;
                    for (int v = 0; v < c.n_vocab; ++v) {
                        if (r[v] > b1) b2 = b1, i2 = i1, b1 = r[v], i1 = v;
                        else if (r[v] > b2) b2 = r[v], i2 = v;
                    }
                    if (b1 - b2 < 0.05f)
                        std::printf("near tie at position %d: %d %.4f, %d %.4f\n", P + j, i1, b1, i2, b2);
                }
            }
            int n = 0;
            while (n < B - 1 && dr[n] == g[n]) ++n;
            if (n + 1 < B) {
                if (use_block && n_steps >= block_check) block_rollback(n + 1);
                else rollback(M, n + 1);
            }
            ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, n + 1, P);
            ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n);
            for (int j = 0; j < n && (int) out.size() < gen; ++j) out.push_back(dr[j]);
            if ((int) out.size() < gen) out.push_back(g[n]);
            anchor = g[n];
            P += n + 1;
            ++n_steps;
            ++acc_hist[n];
            t_draft += t1 - t0;
            t_verify += now() - t1;
        }
        for (size_t j = 0; j < out.size(); ++j) std::printf("%d%s", out[j], j + 1 < out.size() ? "," : "\n");
    }
    const double gen_s = now() - tg;
    if (drafter && (ctl.steps || ctl.plain)) {
        std::printf("speculative: %llu windows (%llu drafts, %llu accepted: %.2f tokens a window; accepted drafts:",
                    (unsigned long long) ctl.steps, (unsigned long long) ctl.drafted, (unsigned long long) ctl.accepted,
                    ctl.steps ? 1.0 + (double) ctl.accepted / ctl.steps : 0.0);
        for (int j = 0; j < kBlockMax; ++j) std::printf(" %llu", (unsigned long long) ctl.hist[j]);
        std::printf("), %llu plain tokens; a window %.1f ms (widths 2 .. %d:", (unsigned long long) ctl.plain,
                    ctl.cur_c(std::min(ctl.wmax, kBlockMax)) * 1e3, std::min(ctl.wmax, kBlockMax));
        for (int b = 2; b <= std::min(ctl.wmax, kBlockMax); ++b) std::printf(" %.1f", ctl.cur_c(b) * 1e3);
        std::printf("), a plain token %.1f ms\n", ctl.cur_plain() * 1e3);
    }
    if (drafter && n_steps) {
        std::printf("speculative: %d steps, %.2f tokens a step (accepted drafts: ", n_steps,
                    (double) (out.size() - 1) / n_steps);
        for (int j = 0; j < ik2::draft::kBlock; ++j) std::printf("%d%s", acc_hist[j], j + 1 < ik2::draft::kBlock ? " " : "");
        std::printf("); drafting %.1f ms a step, verifying %.1f ms\n", t_draft * 1e3 / n_steps, t_verify * 1e3 / n_steps);
    }
    if (g_pool)
        std::printf("CPU lane: %d threads, %llu experts computed on the CPU (%.2f ms each at the end), %llu waited for\n",
                    g_pool->size(), (unsigned long long) g_n_cpu, g_t_cpu * 1e3, (unsigned long long) g_n_wait);
    if (g_pool && g_cpu_batches)
        std::printf("CPU lane batches: %ld, %.1f us each, Q8_0 %.2f ms a job\n", g_cpu_batches,
                    g_cpu_busy / g_cpu_batches * 1e6, g_t_cpu_f[1] * 1e3);
    if (g_prof)
        std::printf("profile (all calls): attention %.2f s, router %.2f s, uploads %.2f s, experts %.2f s, rest %.2f s\n",
                    g_pf.attn, g_pf.route, g_pf.upload, g_pf.experts, g_pf.rest);
    if (out.size() > 1)
        std::printf("generation: %d tokens in %.2f s (%.2f tok/s); cache %llu hits, %llu misses in it\n",
                    (int) out.size() - 1, gen_s, (out.size() - 1) / gen_s, (unsigned long long) (ec_sum([](ExpertCache& e) { return e.hits; }) - h0),
                    (unsigned long long) (ec_sum([](ExpertCache& e) { return e.misses; }) - m0));
    std::printf("generated:");
    for (int t : out) std::printf(" %d", t);
    std::printf("\n");
    std::fflush(stdout);
    if (g_trace) std::fclose(g_trace);
    pop_dump();
    return 0;
}
