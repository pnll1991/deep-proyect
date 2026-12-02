// src/ik2/ik2_draft.cu - maya-ik2's drafter (the design: ik2_draft.hpp).
#include "ik2_draft.hpp"
#include "ik2_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>

namespace ik2::draft {
namespace {

namespace k = ik2::k;

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("drafter: ") + what + ": " + cudaGetErrorString(e));
}
void cb(cublasStatus_t e, const char* what) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("drafter: ") + what + ": cuBLAS " +
                                                             std::to_string((int) e));
}
template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    cu(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)), "cudaMalloc");
    return p;
}
float bf(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---- safetensors: the header's tensors (name -> dtype, shape, byte range)
struct StTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;
};
struct StFile {
    std::string path;
    uint64_t data0 = 0;
    std::map<std::string, StTensor> t;
#ifndef _WIN32
    const uint8_t* mapped = nullptr;
    size_t mapped_size = 0;
#endif
    ~StFile() {
#ifndef _WIN32
        if (mapped && mapped != MAP_FAILED) ::munmap(const_cast<uint8_t*>(mapped), mapped_size);
#endif
    }
    StFile() = default;
    StFile(const StFile&) = delete;
    StFile& operator=(const StFile&) = delete;
    StFile(StFile&& o) noexcept
        : path(std::move(o.path)), data0(o.data0), t(std::move(o.t))
#ifndef _WIN32
          , mapped(o.mapped), mapped_size(o.mapped_size)
#endif
    {
#ifndef _WIN32
        o.mapped = nullptr;
        o.mapped_size = 0;
#endif
    }
};

StFile st_open(const std::string& path) {
    StFile f;
    f.path = path;
#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("drafter: cannot open " + path);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        throw std::runtime_error("drafter: stat failed " + path);
    }
    void* mp = ::mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mp == MAP_FAILED) throw std::runtime_error("drafter: mmap failed " + path);
    f.mapped = (const uint8_t*) mp;
    f.mapped_size = (size_t) st.st_size;
    uint64_t n = 0;
    std::memcpy(&n, f.mapped, 8);
    if (n > (64u << 20) || 8 + n > f.mapped_size) throw std::runtime_error("drafter: not a safetensors file");
    std::string h((const char*) (f.mapped + 8), n);
#else
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("drafter: cannot open " + path);
    uint64_t n = 0;
    if (std::fread(&n, 8, 1, fp) != 1 || n > (64u << 20)) throw std::runtime_error("drafter: not a safetensors file");
    std::string h(n, '\0');
    if (std::fread(&h[0], 1, n, fp) != n) throw std::runtime_error("drafter: short header");
    std::fclose(fp);
#endif
    f.data0 = 8 + n;
    // {"name":{"dtype":"BF16","shape":[a,b],"data_offsets":[x,y]}, ...}: a flat scan is enough for this header
    size_t i = h.find('{') + 1;
    while (true) {
        const size_t q0 = h.find('"', i);
        if (q0 == std::string::npos) break;
        const size_t q1 = h.find('"', q0 + 1);
        const std::string name = h.substr(q0 + 1, q1 - q0 - 1);
        const size_t ob = h.find('{', q1), oe = h.find('}', ob);
        const std::string body = h.substr(ob, oe - ob);
        i = oe + 1;
        if (name == "__metadata__") continue;
        StTensor t;
        const size_t d0 = body.find("\"dtype\"");
        const size_t d1 = body.find('"', body.find(':', d0) + 1), d2 = body.find('"', d1 + 1);
        t.dtype = body.substr(d1 + 1, d2 - d1 - 1);
        auto ints = [&](const char* key) {
            std::vector<int64_t> v;
            const size_t a = body.find(key);
            const size_t b0 = body.find('[', a), b1 = body.find(']', b0);
            const std::string list = body.substr(b0 + 1, b1 - b0 - 1);
            for (const char* p = list.c_str(); *p;) {
                while (*p == ' ' || *p == ',') ++p;
                if (!*p) break;
                v.push_back(std::strtoll(p, (char**) &p, 10));
            }
            return v;
        };
        t.shape = ints("\"shape\"");
        const auto off = ints("\"data_offsets\"");
        if (off.size() != 2) throw std::runtime_error("drafter: bad entry " + name);
        t.begin = (uint64_t) off[0], t.end = (uint64_t) off[1];
        f.t[name] = t;
    }
    return f;
}

const uint16_t* st_bf16_ptr(const StFile& f, const std::string& name, const std::vector<int64_t>& shape, size_t& n_out,
                            std::vector<uint16_t>& fallback) {
    auto it = f.t.find(name);
    if (it == f.t.end()) throw std::runtime_error("drafter: no tensor " + name);
    if (it->second.dtype != "BF16") throw std::runtime_error("drafter: " + name + " is " + it->second.dtype);
    if (it->second.shape != shape) throw std::runtime_error("drafter: " + name + ": unexpected shape");
    n_out = (it->second.end - it->second.begin) / 2;
#ifndef _WIN32
    if (f.mapped && (((uintptr_t) (f.mapped + f.data0 + it->second.begin)) & 1) == 0)
        return (const uint16_t*) (f.mapped + f.data0 + it->second.begin);
#endif
    fallback.resize(n_out);
#ifdef _WIN32
    FILE* fp = std::fopen(f.path.c_str(), "rb");
    if (!fp) throw std::runtime_error("drafter: cannot open " + f.path);
    if (_fseeki64(fp, (int64_t) (f.data0 + it->second.begin), SEEK_SET) != 0 ||
        std::fread(fallback.data(), 2, n_out, fp) != n_out) {
        std::fclose(fp);
        throw std::runtime_error("drafter: read failed");
    }
    std::fclose(fp);
#else
    if (f.mapped) {
        std::memcpy(fallback.data(), f.mapped + f.data0 + it->second.begin, n_out * 2);
    } else {
        const int fd = ::open(f.path.c_str(), O_RDONLY);
        size_t done = 0;
        while (done < n_out * 2) {
            const ssize_t r = ::pread(fd, (char*) fallback.data() + done, n_out * 2 - done,
                                      (off_t) (f.data0 + it->second.begin + done));
            if (r <= 0) throw std::runtime_error("drafter: read failed");
            done += (size_t) r;
        }
        ::close(fd);
    }
#endif
    return fallback.data();
}

std::vector<uint16_t> st_bf16(const StFile& f, const std::string& name, const std::vector<int64_t>& shape) {
    size_t n = 0;
    std::vector<uint16_t> tmp;
    const uint16_t* p = st_bf16_ptr(f, name, shape, n, tmp);
    if (!tmp.empty()) return tmp;
    return std::vector<uint16_t>(p, p + n);
}

}  // namespace

struct DLayer {
    bool local = false;
    float *in_norm, *post_norm, *dflare, *q_norm, *k_norm, *k_norm_ctx;
    uint16_t *wqkv, *wo, *wkc, *wvc, *wgu, *wd;            // BF16 [out][in] (wqkv fused: q | k | v)
    float *kc = nullptr, *vc = nullptr;                    // the context caches, F32 [cap][KV * 128] (a window's
    uint16_t *kc16 = nullptr, *vc16 = nullptr;             //  layer) or FP16 (the layer that sees the whole context)
    int cap = 0;                                           // their rows: a ring of the last cap positions
};

struct DraftGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};

struct Drafter {
    int taps = 8, C = 4608, H = 48, KV = 8, F = 18432, R = 256, V = 0, ctx = 0;
    int cap = 0;   // the rows of the layer without a window's context cache (IK2_DRAFT_CTX, default the context)
    float* ctx_tmp = nullptr;   // write_context's K and V rows before an FP16 cache, [2][kMixRows][KV * 128]
    float eps = 1e-6f, theta = 1e6f;
    std::vector<DLayer> L;
    float *alpha, *norm, *mask, *mk_dflare, *rnn_b;
    uint16_t *w1, *rnn_w;
    std::vector<uint16_t> hout_w, hout_b;   // host BF16, for the fold
    uint16_t *fold_w = nullptr, *fold_b = nullptr;   // FP16 [R][fold_ld] (shortlist), [fold_ld] (8-aligned for LDG)
    int8_t* fold_w_q8 = nullptr;                     // Per-row INT8 [R][fold_ld] (halves Markov VRAM & DRAM traffic)
    float* fold_scale = nullptr;                     // Per-row scale [R] for fold_w_q8
    int n_rows = 0, fold_ld = 0;
    const int8_t* head_q8 = nullptr;      // the target's head as planar Q8_0 (set_head_q8): the base logits through it
    const uint16_t* head_q8d = nullptr;
    int* shortlist = nullptr;
    float* shortlist_scores = nullptr;
    cublasHandle_t blas;
    cudaStream_t s;
    size_t vram = 0;
    // work
    float *x, *res, *h, *qkv, *q, *kk, *vv, *o, *gu, *f_rnn, *base, *state, *latent, *proj, *scratch, *mix;
    uint16_t *hb, *hb2, *rnn_in;
    __half* x16;
    int *pos, *ctx_pos, *toks;
    int* h_out = nullptr;      // pinned host [kBlock - 1]
    int* h_meta = nullptr;     // pinned host [2]: {P, anchor}
    int* d_meta = nullptr;     // device [2]: {P, anchor}
    int* h_ctx_pos = nullptr;  // pinned host [1]: {pos0} for graphed write_context
    int* d_ctx_pos = nullptr;  // device [1]: {pos0}
    // Unified context-length CUDA Graphs for propose(): 1 graph per proposal width (1..kBlock-1), zero tier-switch stalls
    DraftGraph graphs[kBlock];
    DraftGraph base_graphs[kBlock];   // 5-layer + base head prefix graph for propose_sample (temp > 0)
    // Candidate extraction buffers for lossless speculative sampling (allocated lazily on first temp > 0 call)
    int* cand_part = nullptr;
    int* cand_d = nullptr;
    int* cand_h = nullptr;
    int cand_vocab = 0;
    // CUDA Graphs for decode write_context (m = 1..kBlock): eliminates 36 ungraphed launches per plain/spec step
    DraftGraph ctx_graphs[kBlock + 1];
    const float* ctx_graph_taps = nullptr;
    int ctx_graph_ld = 0;
    bool cublas_warmed = false;
    const float* graph_anchor_h = nullptr;
    const int8_t* graph_head_q8 = nullptr;
    int graph_n_rows = 0, graph_n_vocab = 0;
};

namespace {

constexpr int kMixRows = 512;
constexpr int kFoldChunk = 4096;

__global__ void iota_kernel(int* out, int start, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = start + i;
}

__global__ void init_block_kernel_d(const float* anchor_h, const float* mask, float* res, int* pos, int* toks,
                                    const int* meta, int T, int C) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t == 0 && blockIdx.x == 0) {
        const int P = meta[0];
        if (threadIdx.x < T) pos[threadIdx.x] = P + threadIdx.x;
        if (threadIdx.x == 0) toks[0] = meta[1];
    }
    if (c < C) res[(size_t) t * C + c] = (t == 0 ? anchor_h : mask)[c];
}

// Fused residual add + RMSNorm -> BF16 (replaces add + rms + to_bf16 = 3 launches -> 1 launch!)
__global__ void draft_add_rms_bf16_kernel(const float* __restrict__ x, float* __restrict__ res,
                                          const float* __restrict__ w, int C, float eps, float* __restrict__ h_out,
                                          uint16_t* __restrict__ hb_out) {
    __shared__ float sh[8];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float* r = res + (size_t) t * C;
    const float* xr = x ? (x + (size_t) t * C) : nullptr;
    float sq = 0.0f;
    for (int c = tid; c < C; c += 256) {
        float v = r[c];
        if (xr) {
            v += xr[c];
            r[c] = v;
        }
        sq += v * v;
    }
#pragma unroll
    for (int shf = 16; shf > 0; shf >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, shf);
    if (lane == 0) sh[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float s = lane < 8 ? sh[lane] : 0.0f;
#pragma unroll
        for (int shf = 4; shf > 0; shf >>= 1) s += __shfl_xor_sync(0xffffffffu, s, shf);
        if (lane == 0) sh[0] = rsqrtf(s / (float) C + eps);
    }
    __syncthreads();
    const float sc = sh[0];
    float* ho = h_out ? (h_out + (size_t) t * C) : nullptr;
    uint16_t* hbo = hb_out ? (hb_out + (size_t) t * C) : nullptr;
    for (int c = tid; c < C; c += 256) {
        const float y = r[c] * sc * w[c];
        if (ho) ho[c] = y;
        if (hbo) {
            uint32_t u = __float_as_uint(y);
            u += 0x7FFFu + ((u >> 16) & 1u);
            hbo[c] = (uint16_t) (u >> 16);
        }
    }
}

// Fused split of [T][HD + 2*KD] QKV GEMM output + per-head RMSNorm (Q, K) + NeoX RoPE (Q, K) -> q, kk, vv.
__global__ void draft_qkv_rms_rope_kernel(const float* __restrict__ qkv, const float* __restrict__ q_norm,
                                          const float* __restrict__ k_norm, const int* __restrict__ pos, int H, int KV,
                                          float eps, float theta, float* __restrict__ q_out, float* __restrict__ k_out,
                                          float* __restrict__ v_out) {
    __shared__ float sm[4];
    __shared__ float sv[128];
    const int t = blockIdx.x, hb = blockIdx.y, d = threadIdx.x;   // 128 threads
    const int HD = H * 128, KD = KV * 128, stride = HD + 2 * KD;
    const float* row = qkv + (size_t) t * stride;
    if (hb >= H + KV) {
        const int kv = hb - H - KV;
        v_out[((size_t) t * KV + kv) * 128 + d] = row[HD + KD + (size_t) kv * 128 + d];
        return;
    }
    const bool is_q = hb < H;
    const int h = is_q ? hb : (hb - H);
    const float v = row[(is_q ? 0 : HD) + (size_t) h * 128 + d];
    float sq = v * v;
#pragma unroll
    for (int shf = 16; shf > 0; shf >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, shf);
    if ((d & 31) == 0) sm[d >> 5] = sq;
    __syncthreads();
    if (d < 32) {
        float s = d < 4 ? sm[d] : 0.0f;
#pragma unroll
        for (int shf = 2; shf > 0; shf >>= 1) s += __shfl_xor_sync(0xffffffffu, s, shf);
        if (d == 0) sm[0] = rsqrtf(s / 128.0f + eps);
    }
    __syncthreads();
    const float* nw = is_q ? q_norm : k_norm;
    sv[d] = v * sm[0] * nw[d];
    __syncthreads();
    if (d < 64) {
        const float inv = 1.0f / powf(theta, (float) (2 * d) / 128.0f);
        const float ang = (float) pos[t] * inv;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        const float a = sv[d], b = sv[d + 64];
        float* dst = is_q ? (q_out + ((size_t) t * H + h) * 128) : (k_out + ((size_t) t * KV + h) * 128);
        dst[d] = a * cs - b * sn;
        dst[d + 64] = b * cs + a * sn;
    }
}

__global__ void f16_to_f32_kernel(const uint16_t* src, size_t n, float* dst) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(__ushort_as_half(src[i]));
}

__global__ void pack_f16_strided_kernel(const float* src, int m, int n_rows, int r0, uint16_t* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i < m) dst[(size_t) r * n_rows + r0 + i] = __half_as_ushort(__float2half_rn(src[(size_t) r * m + i]));
}

// Per-row symmetric INT8 quantization of FP16 [R][ld] (active columns 0..n_rows) -> int8 [R][ld] + float scale[R].
__global__ void quantize_f16_rows_q8_kernel(const uint16_t* __restrict__ src, int ld, int n_rows,
                                            int8_t* __restrict__ dst, float* __restrict__ row_scale) {
    __shared__ float sm[8];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint16_t* srow = src + (size_t) r * ld;
    int8_t* drow = dst + (size_t) r * ld;
    float mx = 0.0f;
    for (int i = tid; i < n_rows; i += 256)
        mx = fmaxf(mx, fabsf(__half2float(__ushort_as_half(srow[i]))));
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, sh));
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float m = lane < 8 ? sm[lane] : 0.0f;
#pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, sh));
        if (lane == 0) sm[0] = m;
    }
    __syncthreads();
    const float amax = sm[0];
    const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    if (tid == 0) row_scale[r] = scale;
    for (int i = tid; i < ld; i += 256) {
        if (i < n_rows && amax > 0.0f) {
            int q = __float2int_rn(__half2float(__ushort_as_half(srow[i])) * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            drow[i] = (int8_t) q;
        } else {
            drow[i] = 0;
        }
    }
}

// Each warp keeps the strongest base candidate among 32 vocabulary entries.
// Only the drafter uses this shortlist; the target still verifies the full vocabulary.
__global__ void draft_shortlist(const float* base, int ld, int vocab, int stride, int* picks) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    float val = token < vocab ? base[(size_t)row * ld + token] : -INFINITY;
    int idx = token;
    for (int step = 16; step; step >>= 1) {
        float v = __shfl_down_sync(0xffffffff, val, step);
        int j = __shfl_down_sync(0xffffffff, idx, step);
        if (v > val || (v == val && j < idx)) val = v, idx = j;
    }
    if (!(threadIdx.x & 31) && token < vocab) picks[row * stride + token / 32] = idx;
}
__global__ void fold_vocab_rows(const float* src, int m, int r0, int R, uint16_t* dst) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * R) {
        const int i = idx / R, r = idx % R;
        dst[(size_t)(r0 + i) * R + r] = __half_as_ushort(__float2half_rn(src[(size_t)r * m + i]));
    }
}
__global__ void shortlist_gemv(const int* ids, int n, const uint16_t* W, const float* x, const float* base,
                               const uint16_t* bias, int R, float* scores) {
    const int lane = threadIdx.x & 31;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    const int token = ids[i];
    float dot = 0.0f;
    for (int r = lane; r < R; r += 32)
        dot = fmaf(__half2float(__ushort_as_half(W[(size_t)token * R + r])), x[r], dot);
    for (int step = 16; step; step >>= 1) dot += __shfl_down_sync(0xffffffff, dot, step);
    if (lane == 0) scores[i] = dot + base[token] + __half2float(__ushort_as_half(bias[token]));
}
__global__ void shortlist_pick(int* out, const int* ids) { *out = ids[*out]; }

uint16_t* up16(Drafter* d, const std::vector<uint16_t>& v) {
    uint16_t* p = dalloc<uint16_t>(v.size());
    cu(cudaMemcpy(p, v.data(), v.size() * 2, cudaMemcpyHostToDevice), "upload");
    d->vram += v.size() * 2;
    return p;
}
float* up32(Drafter* d, const std::vector<uint16_t>& v) {
    std::vector<float> f(v.size());
    for (size_t i = 0; i < v.size(); ++i) f[i] = bf(v[i]);
    float* p = dalloc<float>(f.size());
    cu(cudaMemcpy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice), "upload");
    d->vram += f.size() * 4;
    return p;
}

// Y [T][N] (ldy) = X [T][K] BF16 . W [N][K]^T BF16, F32 sums
void gemm_bf(Drafter* d, const uint16_t* W, int N, int K, const uint16_t* X, int T, float* Y, int ldy) {
    const float one = 1.0f, zero = 0.0f;
    cb(cublasGemmEx(d->blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &one, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &zero, Y,
                    CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "gemm_bf");
}
void gemm_h(Drafter* d, const uint16_t* W, int N, int K, const void* X, int T, float* Y, int ldy) {
    const float one = 1.0f, zero = 0.0f;
    cb(cublasGemmEx(d->blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &one, W, CUDA_R_16F, K, X, CUDA_R_16F, K, &zero, Y,
                    CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "gemm_h");
}

void layer_attn_g(Drafter* d, DLayer& l, float* out) {
    const int T = kBlock, HD = d->H * 128, KD = d->KV * 128;
    // d->hb already populated by draft_add_rms_bf16_kernel!
    gemm_bf(d, l.wqkv, HD + 2 * KD, d->C, d->hb, T, d->qkv, HD + 2 * KD);
    draft_qkv_rms_rope_kernel<<<dim3((unsigned) T, (unsigned) (d->H + 2 * d->KV)), 128, 0, d->s>>>(
        d->qkv, l.q_norm, l.k_norm, d->pos, d->H, d->KV, d->eps, d->theta, d->q, d->kk, d->vv);
    const int window = l.local ? 1023 : l.cap;
    const int S = l.local ? 4 : 32;
    k::draft_attn_f16_d(d->q, l.kc16, l.vc16, d->d_meta, window, S, d->kk, d->vv, T, d->H, d->KV,
                        1.0f / std::sqrt(128.0f), d->scratch, d->o, d->s, l.cap);
    k::to_bf16(d->o, (size_t) T * HD, d->hb, d->s);
    gemm_bf(d, l.wo, d->C, HD, d->hb, T, out, d->C);
}

void layer_mlp_g(Drafter* d, DLayer& l, float* out) {
    const int T = kBlock;
    // d->hb already populated by draft_add_rms_bf16_kernel!
    gemm_bf(d, l.wgu, 2 * d->F, d->C, d->hb, T, d->gu, 2 * d->F);
    k::silu_mul_bf16(d->gu, T, d->F, d->hb2, d->s);
    gemm_bf(d, l.wd, d->C, d->F, d->hb2, T, out, d->C);
}

}  // namespace

const std::vector<int>& tap_layers() {
    static const std::vector<int> v = {5, 11, 17, 23, 29, 35, 41};
    return v;
}

Drafter* load(const std::string& path, int C, int ctx, cublasHandle_t blas, cudaStream_t s) {
    const StFile f = st_open(path);
    auto* d = new Drafter;
    d->C = C, d->ctx = ctx, d->blas = blas, d->s = s;
    {
        // (IK2_DRAFT_CTX: the positions the layer without a window sees, the last ones; default the whole context)
        const int want = getenv("IK2_DRAFT_CTX") ? std::atoi(getenv("IK2_DRAFT_CTX")) : ctx;
        d->cap = std::min(ctx, std::max(want, 2048));
    }
    const bool mini = C == 2304;
    if (mini) {
        d->H = 24;
        d->F = 9216;
        d->taps = 4;
    } else if (C != 4608) {
        throw std::runtime_error("drafter: unsupported target width");
    }
    const int layers = mini ? 3 : 5;
    const int64_t H = d->H, KV = d->KV, F = d->F, R = d->R;
    {
        auto it = f.t.find("markov_head.markov_w1.weight");
        if (it == f.t.end() || it->second.shape.size() != 2) throw std::runtime_error("drafter: no markov_w1");
        d->V = (int) it->second.shape[0];
    }
    // fuse_weight [6][8] -> softmax over each row
    {
        const auto fw = st_bf16(f, "fuse_weight", {layers + 1, d->taps});
        std::vector<float> a(fw.size());
        for (int r = 0; r <= layers; ++r) {
            float m = -1e30f, sum = 0;
            for (int t = 0; t < d->taps; ++t) m = std::max(m, bf(fw[r * d->taps + t]));
            for (int t = 0; t < d->taps; ++t) sum += (a[r * d->taps + t] = std::exp(bf(fw[r * d->taps + t]) - m));
            for (int t = 0; t < d->taps; ++t) a[r * d->taps + t] /= sum;
        }
        d->alpha = dalloc<float>(a.size());
        cu(cudaMemcpy(d->alpha, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "alpha");
    }
    const int local_ids[] = {0, 1, 3, 4};
    d->L.resize(layers);
    for (int i = 0; i < layers; ++i) {
        DLayer& l = d->L[i];
        const std::string b = "layers." + std::to_string(i) + ".";
        l.local = mini ? i != 1 : std::find(std::begin(local_ids), std::end(local_ids), i) != std::end(local_ids);
        l.in_norm = up32(d, st_bf16(f, b + "input_layernorm.weight", {C}));
        l.post_norm = up32(d, st_bf16(f, b + "post_attention_layernorm.weight", {C}));
        l.dflare = up32(d, st_bf16(f, b + "dflare_norm.weight", {C}));
        l.q_norm = up32(d, st_bf16(f, b + "self_attn.q_norm.weight", {128}));
        l.k_norm = up32(d, st_bf16(f, b + "self_attn.k_norm.weight", {128}));
        l.k_norm_ctx = up32(d, st_bf16(f, b + "self_attn.k_norm_ctx.weight", {128}));
        {
            const auto q = st_bf16(f, b + "self_attn.q_proj.weight", {H * 128, C});
            const auto k = st_bf16(f, b + "self_attn.k_proj.weight", {KV * 128, C});
            const auto v = st_bf16(f, b + "self_attn.v_proj.weight", {KV * 128, C});
            std::vector<uint16_t> qkv;
            qkv.reserve(q.size() + k.size() + v.size());
            qkv.insert(qkv.end(), q.begin(), q.end());
            qkv.insert(qkv.end(), k.begin(), k.end());
            qkv.insert(qkv.end(), v.begin(), v.end());
            l.wqkv = up16(d, qkv);
        }
        l.wo = up16(d, st_bf16(f, b + "self_attn.o_proj.weight", {C, H * 128}));
        l.wkc = up16(d, st_bf16(f, b + "self_attn.k_proj_ctx.weight", {KV * 128, C}));
        l.wvc = up16(d, st_bf16(f, b + "self_attn.v_proj_ctx.weight", {KV * 128, C}));
        {
            auto g = st_bf16(f, b + "mlp.gate_proj.weight", {F, C});
            const auto u = st_bf16(f, b + "mlp.up_proj.weight", {F, C});
            g.insert(g.end(), u.begin(), u.end());   // gate's rows, then up's
            l.wgu = up16(d, g);
        }
        l.wd = up16(d, st_bf16(f, b + "mlp.down_proj.weight", {C, F}));
        if (l.local) {   // (a window of 1024: a ring of 2048 rows, FP16 - halves bandwidth and VRAM)
            l.cap = std::min(ctx, 2048);
            l.kc16 = dalloc<uint16_t>((size_t) l.cap * KV * 128);
            l.vc16 = dalloc<uint16_t>((size_t) l.cap * KV * 128);
            d->vram += (size_t) l.cap * KV * 128 * 4;
        } else {         // (the whole context, or IK2_DRAFT_CTX's last positions: FP16)
            l.cap = d->cap;
            l.kc16 = dalloc<uint16_t>((size_t) l.cap * KV * 128);
            l.vc16 = dalloc<uint16_t>((size_t) l.cap * KV * 128);
            d->vram += (size_t) l.cap * KV * 128 * 4;
        }
    }
    d->norm = up32(d, st_bf16(f, "norm.weight", {C}));
    d->mask = up32(d, st_bf16(f, "mask_embed", {C}));
    d->mk_dflare = up32(d, st_bf16(f, "markov_head.dflare_norm.weight", {C}));
    d->w1 = up16(d, st_bf16(f, "markov_head.markov_w1.weight", {d->V, R}));
    d->rnn_w = up16(d, st_bf16(f, "markov_head.rnn_proj.weight", {3 * R, 2 * R + 2 * C}));
    d->rnn_b = up32(d, st_bf16(f, "markov_head.rnn_proj.bias", {3 * R}));
    d->hout_w = st_bf16(f, "markov_head.hidden_out.weight", {C, R});
    d->hout_b = st_bf16(f, "markov_head.hidden_out.bias", {C});
    // work buffers
    const size_t T = kBlock;
    d->x = dalloc<float>(T * C), d->res = dalloc<float>(T * C), d->h = dalloc<float>(T * C);
    d->qkv = dalloc<float>(T * (H + 2 * KV) * 128);
    d->q = dalloc<float>(T * H * 128), d->o = dalloc<float>(T * H * 128);
    d->kk = dalloc<float>(std::max<size_t>(T, kMixRows) * KV * 128), d->vv = dalloc<float>(T * KV * 128);
    d->gu = dalloc<float>(T * 2 * F);
    d->hb = dalloc<uint16_t>(std::max<size_t>(T * std::max<int64_t>(C, H * 128), (size_t) kMixRows * C));
    d->hb2 = dalloc<uint16_t>(T * F);
    // (draft_attn's online-softmax chunks' outputs [64][H][8][128] and (max, sum) — no global logits buffer!)
    d->ctx_tmp = dalloc<float>((size_t) 2 * kMixRows * KV * 128);
    d->scratch = dalloc<float>((size_t) 64 * H * 8 * 130);
    d->mix = dalloc<float>((size_t) kMixRows * C);
    d->f_rnn = dalloc<float>(C);
    d->state = dalloc<float>(R), d->latent = dalloc<float>(R), d->proj = dalloc<float>(3 * R);
    d->rnn_in = dalloc<uint16_t>(2 * R + 2 * C);
    d->x16 = dalloc<__half>((kBlock - 1) * (size_t) C);
    d->pos = dalloc<int>(T), d->ctx_pos = dalloc<int>(kMixRows), d->toks = dalloc<int>(kBlock);
    d->d_meta = dalloc<int>(2);
    d->d_ctx_pos = dalloc<int>(1);
    cu(cudaHostAlloc(&d->h_out, (kBlock - 1) * sizeof(int), cudaHostAllocDefault), "h_out");
    cu(cudaHostAlloc(&d->h_meta, 2 * sizeof(int), cudaHostAllocPortable), "h_meta");
    cu(cudaHostAlloc(&d->h_ctx_pos, sizeof(int), cudaHostAllocPortable), "h_ctx_pos");
    return d;
}

void fold(Drafter* d, const uint16_t* lm_f16, int n_rows) {
    const int C = d->C, R = d->R;
    const int fold_ld = (n_rows + 7) & ~7;   // 16-byte aligned row stride for 128-bit vec8 argmax_gemv_f16 loads
    d->n_rows = n_rows;
    d->fold_ld = fold_ld;
    if (getenv("IK2_DRAFT_SHORTLIST") && atoi(getenv("IK2_DRAFT_SHORTLIST"))) {
        const int stride = (n_rows + 31) / 32;
        d->shortlist = dalloc<int>((kBlock - 1) * stride);
        d->shortlist_scores = dalloc<float>(stride);
    }
    // fold_w [R][fold_ld] = (lm . hidden_out)^T, fold_b [fold_ld] = lm . b (stored as FP16 to halve Markov traffic).
    // Compute chunked in F32 (like inkling2_mtp.py's 4096-row double() fold) so BF16 hout_w/b never underflow FP16
    // before the C=4608 inner product, then round once to FP16.
    std::vector<float> ht((size_t) R * C), hb(C);
    for (int c = 0; c < C; ++c)
        for (int r = 0; r < R; ++r) ht[(size_t) r * C + c] = bf(d->hout_w[(size_t) c * R + r]);
    for (int c = 0; c < C; ++c) hb[c] = bf(d->hout_b[c]);
    float *dht = dalloc<float>(ht.size()), *dhb = dalloc<float>(hb.size());
    cu(cudaMemcpy(dht, ht.data(), ht.size() * sizeof(float), cudaMemcpyHostToDevice), "fold");
    cu(cudaMemcpy(dhb, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice), "fold");
    const int chunk = std::min(kFoldChunk, std::max(1, n_rows));
    float* dlm = dalloc<float>((size_t) chunk * C);
    float* dfw = dalloc<float>((size_t) R * chunk);
    float* dfb = dalloc<float>(chunk);
    const bool use_fold_q8 = !d->shortlist;
    uint16_t* fw_f16 = dalloc<uint16_t>((size_t) R * fold_ld);
    d->fold_b = dalloc<uint16_t>(fold_ld);
    d->base = dalloc<float>((size_t) (kBlock - 1) * fold_ld);
    cu(cudaMemsetAsync(fw_f16, 0, (size_t) R * fold_ld * sizeof(uint16_t), d->s), "fold zero w");
    cu(cudaMemsetAsync(d->fold_b, 0, (size_t) fold_ld * sizeof(uint16_t), d->s), "fold zero b");
    const float one = 1.0f, zero = 0.0f;
    for (int r0 = 0; r0 < n_rows; r0 += chunk) {
        const int m = std::min(chunk, n_rows - r0);
        const size_t elems = (size_t) m * C;
        f16_to_f32_kernel<<<(unsigned) ((elems + 255) / 256), 256, 0, d->s>>>(lm_f16 + (size_t) r0 * C, elems, dlm);
        cb(cublasSgemm(d->blas, CUBLAS_OP_T, CUBLAS_OP_N, m, R, C, &one, dlm, C, dht, C, &zero, dfw, m), "fold w");
        cb(cublasSgemv(d->blas, CUBLAS_OP_T, C, m, &one, dlm, C, dhb, 1, &zero, dfb, 1), "fold b");
        if (d->shortlist)
            fold_vocab_rows<<<(m * R + 255) / 256, 256, 0, d->s>>>(dfw, m, r0, R, fw_f16);
        else
            pack_f16_strided_kernel<<<dim3((unsigned) ((m + 255) / 256), (unsigned) R), 256, 0, d->s>>>(
                dfw, m, fold_ld, r0, fw_f16);
        k::to_f16(dfb, (size_t) m, d->fold_b + r0, d->s);
    }
    if (use_fold_q8) {
        d->fold_w_q8 = dalloc<int8_t>((size_t) R * fold_ld);
        d->fold_scale = dalloc<float>(R);
        quantize_f16_rows_q8_kernel<<<(unsigned) R, 256, 0, d->s>>>(fw_f16, fold_ld, n_rows, d->fold_w_q8,
                                                                    d->fold_scale);
        cu(cudaStreamSynchronize(d->s), "fold q8");
        cudaFree(fw_f16);
        d->vram += (size_t) R * fold_ld + (size_t) R * 4 + (size_t) fold_ld * 2 + (size_t) (kBlock - 1) * fold_ld * 4;
    } else {
        d->fold_w = fw_f16;
        cu(cudaStreamSynchronize(d->s), "fold");
        d->vram += ((size_t) R + 1) * fold_ld * 2 + (size_t) (kBlock - 1) * fold_ld * 4;
    }
    cudaFree(dht), cudaFree(dhb), cudaFree(dlm), cudaFree(dfw), cudaFree(dfb);
}

int max_cap(const Drafter* d) { return d ? d->cap : 0; }

static void write_context_small_launches(Drafter* d, const float* taps, int ld, int m) {
    const int C = d->C, KD = d->KV * 128;
    cu(cudaMemcpyAsync(d->d_ctx_pos, d->h_ctx_pos, sizeof(int), cudaMemcpyHostToDevice, d->s), "ctx_pos");
    float* kd = d->ctx_tmp;
    float* vd = d->ctx_tmp + (size_t) kMixRows * KD;
    for (auto& l : d->L) {
        const int li = (int) (&l - d->L.data());
        k::mix_rms(taps, d->taps, (size_t) ld * C, m, C, d->alpha + li * d->taps, l.dflare, d->eps, d->mix, d->s);
        if (m <= 4) {
            k::draft_mv_bf16_block(l.wkc, KD, C, d->mix, m, kd, KD, d->s);
            k::draft_mv_bf16_block(l.wvc, KD, C, d->mix, m, vd, KD, d->s);
        } else {
            k::to_bf16(d->mix, (size_t) m * C, d->hb, d->s);
            gemm_bf(d, l.wkc, KD, C, d->hb, m, kd, KD);
            gemm_bf(d, l.wvc, KD, C, d->hb, m, vd, KD);
        }
        k::draft_ctx_kv_store(kd, vd, l.k_norm_ctx, d->d_ctx_pos, m, l.cap, d->KV, d->eps, d->theta, l.kc16, l.vc16,
                              l.kc, l.vc, d->s);
    }
}

void write_context(Drafter* d, const float* taps, int ld, int r0, int m, int pos0, int total_end) {
    const int C = d->C, KD = d->KV * 128;
    static const bool graph_on = !getenv("IK2_GRAPH") || atoi(getenv("IK2_GRAPH")) != 0;
    if (graph_on && total_end == 0 && r0 == 0 && m >= 1 && m <= kBlock && (C & 7) == 0 && (KD & 7) == 0) {
        if (d->ctx_graph_taps != taps || d->ctx_graph_ld != ld) {
            cu(cudaStreamSynchronize(d->s), "ctx graph reset");
            for (int k = 0; k <= kBlock; ++k) {
                if (d->ctx_graphs[k].exec) cudaGraphExecDestroy(d->ctx_graphs[k].exec);
                if (d->ctx_graphs[k].graph) cudaGraphDestroy(d->ctx_graphs[k].graph);
                d->ctx_graphs[k] = {};
            }
            d->ctx_graph_taps = taps;
            d->ctx_graph_ld = ld;
        }
        d->h_ctx_pos[0] = pos0;
        DraftGraph& G = d->ctx_graphs[m];
        if (!G.exec) {
            if (m > 4 && !d->cublas_warmed) {
                write_context_small_launches(d, taps, ld, m);
                cu(cudaStreamSynchronize(d->s), "ctx warm");
                d->cublas_warmed = true;
                cu(cudaStreamBeginCapture(d->s, cudaStreamCaptureModeGlobal), "ctx capture begin");
                write_context_small_launches(d, taps, ld, m);
                cu(cudaStreamEndCapture(d->s, &G.graph), "ctx capture end");
                cu(cudaGraphInstantiate(&G.exec, G.graph, 0), "ctx graph inst");
                return;
            }
            cu(cudaStreamBeginCapture(d->s, cudaStreamCaptureModeGlobal), "ctx capture begin");
            write_context_small_launches(d, taps, ld, m);
            cu(cudaStreamEndCapture(d->s, &G.graph), "ctx capture end");
            cu(cudaGraphInstantiate(&G.exec, G.graph, 0), "ctx graph inst");
        }
        cu(cudaGraphLaunch(G.exec, d->s), "ctx graph launch");
        return;
    }
    for (auto& l : d->L) {
        const int li = (int) (&l - d->L.data());
        int a = 0;
        if (total_end > pos0 + m) {
            const int keep_from = total_end > l.cap ? total_end - l.cap : 0;
            if (pos0 + m <= keep_from) continue;
            if (pos0 < keep_from) a = keep_from - pos0;
        }
        for (; a < m;) {
            const int at = (pos0 + a) % l.cap;
            const int n = std::min({kMixRows, m - a, l.cap - at});   // (a ring: a chunk ends where it wraps)
            iota_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, d->s>>>(d->ctx_pos, pos0 + a, n);
            k::mix_rms(taps + (size_t) (r0 + a) * C, d->taps, (size_t) ld * C, n, C, d->alpha + li * d->taps, l.dflare,
                       d->eps, d->mix, d->s);
            k::to_bf16(d->mix, (size_t) n * C, d->hb, d->s);
            float* kd = l.kc16 ? d->ctx_tmp : l.kc + (size_t) at * KD;
            float* vd = l.kc16 ? d->ctx_tmp + (size_t) kMixRows * KD : l.vc + (size_t) at * KD;
            gemm_bf(d, l.wkc, KD, C, d->hb, n, kd, KD);
            gemm_bf(d, l.wvc, KD, C, d->hb, n, vd, KD);
            k::rms(kd, l.k_norm_ctx, n * d->KV, 128, d->eps, kd, d->s);
            k::rope_neox(kd, n, d->KV, d->ctx_pos, d->theta, d->s);
            if (l.kc16) {
                k::to_f16(kd, (size_t) n * KD, l.kc16 + (size_t) at * KD, d->s);
                k::to_f16(vd, (size_t) n * KD, l.vc16 + (size_t) at * KD, d->s);
            }
            a += n;
        }
    }
}

void set_f_rnn(Drafter* d, const float* taps, int ld, int row) {
    k::mix_rms(taps + (size_t) row * d->C, d->taps, (size_t) ld * d->C, 1, d->C, d->alpha + d->L.size() * d->taps, d->mk_dflare,
               d->eps, d->f_rnn, d->s);
}

static void propose_base_launches(Drafter* d, const float* anchor_h, const uint16_t* lm_f16, int n_rows,
                                  int proposals) {
    const int C = d->C, T = kBlock;
    cu(cudaMemcpyAsync(d->d_meta, d->h_meta, 2 * sizeof(int), cudaMemcpyHostToDevice, d->s), "meta");
    init_block_kernel_d<<<dim3((unsigned) ((C + 255) / 256), (unsigned) T), 256, 0, d->s>>>(
        anchor_h, d->mask, d->res, d->pos, d->toks, d->d_meta, T, C);
    for (size_t i = 0; i < d->L.size(); ++i) {
        DLayer& l = d->L[i];
        draft_add_rms_bf16_kernel<<<T, 256, 0, d->s>>>(i > 0 ? d->x : nullptr, d->res, l.in_norm, C, d->eps, nullptr,
                                                       d->hb);
        layer_attn_g(d, l, d->x);
        draft_add_rms_bf16_kernel<<<T, 256, 0, d->s>>>(d->x, d->res, l.post_norm, C, d->eps, nullptr, d->hb);
        layer_mlp_g(d, l, d->x);
    }
    draft_add_rms_bf16_kernel<<<T, 256, 0, d->s>>>(d->x, d->res, d->norm, C, d->eps, d->h, nullptr);
    // base logits of rows 1 .. proposals through the target's head (16-byte aligned stride fold_ld).
    // Drafter-only: 1-limb FP16 Tensor Core MMA (q8_tile) maximizes throughput with zero effect on target parity.
    const int fld = d->fold_ld > 0 ? d->fold_ld : n_rows;
    k::to_f16(d->h + C, (size_t) proposals * C, (uint16_t*) d->x16, d->s);
    if (d->head_q8) {
        k::q8_tile(d->head_q8, d->head_q8d, n_rows, C, (const uint16_t*) d->x16, proposals, d->base, fld, d->s);
    } else {
        gemm_h(d, lm_f16, n_rows, C, d->x16, proposals, d->base, fld);
    }
}

static void propose_launches(Drafter* d, const float* anchor_h, const uint16_t* lm_f16, int n_rows,
                             int n_vocab, int proposals) {
    const int C = d->C;
    const int fld = d->fold_ld > 0 ? d->fold_ld : n_rows;
    propose_base_launches(d, anchor_h, lm_f16, n_rows, proposals);
    const int shortlist_n = (n_vocab + 31) / 32;
    if (d->shortlist)
        draft_shortlist<<<dim3((n_vocab + 127) / 128, proposals), 128, 0, d->s>>>(
            d->base, fld, n_vocab, shortlist_n, d->shortlist);
    // the Markov head, a token at a time
    cu(cudaMemsetAsync(d->state, 0, d->R * 4, d->s), "state");
    const int rnn_n = 3 * d->R, rnn_k = 2 * d->R + 2 * C;
    for (int t = 0; t < proposals; ++t) {
        k::rnn_inputs(d->state, d->w1, d->toks + t, d->h + (size_t) (t + 1) * C, d->f_rnn, d->R, C, d->rnn_in, d->s);
        if ((rnn_k & 7) == 0)
            k::draft_mv_bf16_bf16(d->rnn_w, rnn_n, rnn_k, d->rnn_in, d->proj, d->s);
        else
            gemm_bf(d, d->rnn_w, rnn_n, rnn_k, d->rnn_in, 1, d->proj, rnn_n);
        k::rnn_gates(d->proj, d->rnn_b, d->R, d->state, d->latent, d->s);
        if (d->shortlist) {
            const int* ids = d->shortlist + t * shortlist_n;
            shortlist_gemv<<<(shortlist_n + 3) / 4, 128, 0, d->s>>>(ids, shortlist_n, d->fold_w, d->latent,
                d->base + (size_t)t * fld, d->fold_b, d->R, d->shortlist_scores);
            k::argmax_sum(d->shortlist_scores, nullptr, nullptr, shortlist_n, d->toks + t + 1, d->s);
            shortlist_pick<<<1, 1, 0, d->s>>>(d->toks + t + 1, ids);
        } else if (d->fold_w_q8) {
            k::argmax_gemv_q8(d->fold_w_q8, fld, d->fold_scale, d->latent, d->base + (size_t) t * fld, d->fold_b,
                              d->R, n_vocab, d->toks + t + 1, d->s);
        } else {
            k::argmax_gemv_f16(d->fold_w, fld, d->latent, d->base + (size_t) t * fld, d->fold_b, d->R, n_vocab,
                               d->toks + t + 1, d->s);
        }
    }
    cu(cudaMemcpyAsync(d->h_out, d->toks + 1, proposals * 4, cudaMemcpyDeviceToHost, d->s), "tokens");
}

void propose(Drafter* d, int anchor, const float* anchor_h, int P, const uint16_t* lm_f16, int n_rows, int n_vocab,
             int* out, int proposals) {
    d->h_meta[0] = P;
    d->h_meta[1] = anchor;
    static const bool graph_on = !getenv("IK2_GRAPH") || atoi(getenv("IK2_GRAPH")) != 0;
    const bool use_graph = graph_on && !lm_f16 && d->head_q8 && proposals >= 1 && proposals < kBlock;
    if (use_graph) {
        if (d->graph_anchor_h != anchor_h || d->graph_head_q8 != d->head_q8 || d->graph_n_rows != n_rows ||
            d->graph_n_vocab != n_vocab) {
            cu(cudaStreamSynchronize(d->s), "graph reset");
            for (int p = 0; p < kBlock; ++p) {
                if (d->graphs[p].exec) cudaGraphExecDestroy(d->graphs[p].exec);
                if (d->graphs[p].graph) cudaGraphDestroy(d->graphs[p].graph);
                d->graphs[p] = {};
                if (d->base_graphs[p].exec) cudaGraphExecDestroy(d->base_graphs[p].exec);
                if (d->base_graphs[p].graph) cudaGraphDestroy(d->base_graphs[p].graph);
                d->base_graphs[p] = {};
            }
            d->graph_anchor_h = anchor_h;
            d->graph_head_q8 = d->head_q8;
            d->graph_n_rows = n_rows;
            d->graph_n_vocab = n_vocab;
        }
        DraftGraph& G = d->graphs[proposals];
        if (!G.exec) {
            // Warm up cuBLAS handle outside capture once per drafter so cuBLAS plans/workspaces are initialized
            if (!d->cublas_warmed) {
                propose_launches(d, anchor_h, lm_f16, n_rows, n_vocab, proposals);
                cu(cudaStreamSynchronize(d->s), "propose warm");
                d->cublas_warmed = true;
                cu(cudaStreamBeginCapture(d->s, cudaStreamCaptureModeGlobal), "propose capture begin");
                propose_launches(d, anchor_h, lm_f16, n_rows, n_vocab, proposals);
                cu(cudaStreamEndCapture(d->s, &G.graph), "propose capture end");
                cu(cudaGraphInstantiate(&G.exec, G.graph, 0), "propose graph inst");
                std::memcpy(out, d->h_out, proposals * sizeof(int));
                return;
            }
            cu(cudaStreamBeginCapture(d->s, cudaStreamCaptureModeGlobal), "propose capture begin");
            propose_launches(d, anchor_h, lm_f16, n_rows, n_vocab, proposals);
            cu(cudaStreamEndCapture(d->s, &G.graph), "propose capture end");
            cu(cudaGraphInstantiate(&G.exec, G.graph, 0), "propose graph inst");
        }
        cu(cudaGraphLaunch(G.exec, d->s), "propose graph launch");
    } else {
        propose_launches(d, anchor_h, lm_f16, n_rows, n_vocab, proposals);
    }
    cu(cudaStreamSynchronize(d->s), "propose");
    std::memcpy(out, d->h_out, proposals * sizeof(int));
}

void propose_sample(Drafter* d, int anchor, const float* anchor_h, int P, const uint16_t* lm_f16, int n_rows,
                    int n_vocab, float logit_cap, int proposals,
                    const std::function<int(int, const int*, const float*, int)>& pick_fn, int* out) {
    constexpr int kDraftCandK = 64;
    constexpr int kDraftCandCap = 256;
    if (!d->cand_d || d->cand_vocab < n_vocab) {
        if (d->cand_part) cudaFree(d->cand_part);
        if (d->cand_d) cudaFree(d->cand_d);
        if (d->cand_h) cudaFreeHost(d->cand_h);
        d->cand_part = dalloc<int>(k::cand_scratch(n_vocab));
        d->cand_d = dalloc<int>(2 + 2 * kDraftCandCap);
        cu(cudaHostAlloc(&d->cand_h, (size_t) (2 + 2 * kDraftCandCap) * sizeof(int), cudaHostAllocPortable),
           "draft cand_h");
        d->cand_vocab = n_vocab;
    }

    d->h_meta[0] = P;
    d->h_meta[1] = anchor;
    static const bool graph_on = !getenv("IK2_GRAPH") || atoi(getenv("IK2_GRAPH")) != 0;
    const bool use_graph = graph_on && !lm_f16 && d->head_q8 && proposals >= 1 && proposals < kBlock;
    if (use_graph) {
        if (d->graph_anchor_h != anchor_h || d->graph_head_q8 != d->head_q8 || d->graph_n_rows != n_rows ||
            d->graph_n_vocab != n_vocab) {
            cu(cudaStreamSynchronize(d->s), "graph reset");
            for (int p = 0; p < kBlock; ++p) {
                if (d->graphs[p].exec) cudaGraphExecDestroy(d->graphs[p].exec);
                if (d->graphs[p].graph) cudaGraphDestroy(d->graphs[p].graph);
                d->graphs[p] = {};
                if (d->base_graphs[p].exec) cudaGraphExecDestroy(d->base_graphs[p].exec);
                if (d->base_graphs[p].graph) cudaGraphDestroy(d->base_graphs[p].graph);
                d->base_graphs[p] = {};
            }
            d->graph_anchor_h = anchor_h;
            d->graph_head_q8 = d->head_q8;
            d->graph_n_rows = n_rows;
            d->graph_n_vocab = n_vocab;
        }
        DraftGraph& G = d->base_graphs[proposals];
        if (!G.exec) {
            if (!d->cublas_warmed) {
                propose_base_launches(d, anchor_h, lm_f16, n_rows, proposals);
                cu(cudaStreamSynchronize(d->s), "propose_base warm");
                d->cublas_warmed = true;
                cu(cudaStreamBeginCapture(d->s, cudaStreamCaptureModeGlobal), "propose_base capture begin");
                propose_base_launches(d, anchor_h, lm_f16, n_rows, proposals);
                cu(cudaStreamEndCapture(d->s, &G.graph), "propose_base capture end");
                cu(cudaGraphInstantiate(&G.exec, G.graph, 0), "propose_base graph inst");
            } else {
                cu(cudaStreamBeginCapture(d->s, cudaStreamCaptureModeGlobal), "propose_base capture begin");
                propose_base_launches(d, anchor_h, lm_f16, n_rows, proposals);
                cu(cudaStreamEndCapture(d->s, &G.graph), "propose_base capture end");
                cu(cudaGraphInstantiate(&G.exec, G.graph, 0), "propose_base graph inst");
                cu(cudaGraphLaunch(G.exec, d->s), "propose_base graph launch");
            }
        } else {
            cu(cudaGraphLaunch(G.exec, d->s), "propose_base graph launch");
        }
    } else {
        propose_base_launches(d, anchor_h, lm_f16, n_rows, proposals);
    }

    const int C = d->C;
    const int fld = d->fold_ld > 0 ? d->fold_ld : n_rows;
    const float bound = logit_cap > 0.0f ? logit_cap : 64.0f;
    cu(cudaMemsetAsync(d->state, 0, d->R * 4, d->s), "state");
    const int rnn_n = 3 * d->R, rnn_k = 2 * d->R + 2 * C;
    for (int t = 0; t < proposals; ++t) {
        k::rnn_inputs(d->state, d->w1, d->toks + t, d->h + (size_t) (t + 1) * C, d->f_rnn, d->R, C, d->rnn_in, d->s);
        if ((rnn_k & 7) == 0)
            k::draft_mv_bf16_bf16(d->rnn_w, rnn_n, rnn_k, d->rnn_in, d->proj, d->s);
        else
            gemm_bf(d, d->rnn_w, rnn_n, rnn_k, d->rnn_in, 1, d->proj, rnn_n);
        k::rnn_gates(d->proj, d->rnn_b, d->R, d->state, d->latent, d->s);
        float* row_logits = d->base + (size_t) t * fld;
        if (d->fold_w_q8) {
            k::gemv_q8_softcap_logits(d->fold_w_q8, fld, d->fold_scale, d->latent, row_logits, d->fold_b,
                                      d->R, n_vocab, logit_cap, row_logits, d->s);
        } else {
            k::gemv_f16_softcap_logits(d->fold_w, fld, d->latent, row_logits, d->fold_b,
                                       d->R, n_vocab, logit_cap, row_logits, d->s);
        }
        k::cand_topk(row_logits, n_vocab, -bound, bound, kDraftCandK, kDraftCandCap, d->cand_part, d->cand_d, d->s);
        cu(cudaMemcpyAsync(d->cand_h, d->cand_d, (size_t) (2 + 2 * kDraftCandCap) * sizeof(int),
                           cudaMemcpyDeviceToHost, d->s),
           "draft cand_h d2h");
        cu(cudaStreamSynchronize(d->s), "propose_sample step");
        const int cnt = std::min(d->cand_h[0], kDraftCandCap);
        const int* idx = d->cand_h + 2;
        const float* val = (const float*) (d->cand_h + 2 + kDraftCandCap);
        const int tok = pick_fn(t, idx, val, cnt);
        out[t] = tok;
        d->h_out[t] = tok;
        if (t + 1 < proposals) {
            cu(cudaMemcpyAsync(d->toks + t + 1, d->h_out + t, sizeof(int), cudaMemcpyHostToDevice, d->s),
               "draft tok h2d");
        }
    }
}

size_t bytes(const Drafter* d) { return d->vram; }

size_t local_context_bytes(const Drafter* d) {
    const size_t KD = (size_t) d->KV * 128;
    size_t b = (size_t) d->C * 4;
    for (const auto& l : d->L)
        if (l.local) b += 2 * (size_t) l.cap * KD * (l.kc16 ? 2 : 4);
    return b;
}
void save_local_context(Drafter* d, uint8_t* out) {
    const size_t KD = (size_t) d->KV * 128;
    cu(cudaStreamSynchronize(d->s), "drafter local save");
    size_t at = 0;
    for (auto& l : d->L) {
        if (!l.local) continue;
        const size_t n = (size_t) l.cap * KD * (l.kc16 ? 2 : 4);
        cu(cudaMemcpy(out + at, l.kc16 ? (void*) l.kc16 : (void*) l.kc, n, cudaMemcpyDefault), "drafter local save");
        at += n;
        cu(cudaMemcpy(out + at, l.kc16 ? (void*) l.vc16 : (void*) l.vc, n, cudaMemcpyDefault), "drafter local save");
        at += n;
    }
    cu(cudaMemcpy(out + at, d->f_rnn, (size_t) d->C * 4, cudaMemcpyDefault), "drafter local save");
}
void load_local_context(Drafter* d, const uint8_t* in) {
    const size_t KD = (size_t) d->KV * 128;
    cu(cudaStreamSynchronize(d->s), "drafter local load");
    size_t at = 0;
    for (auto& l : d->L) {
        if (!l.local) continue;
        const size_t n = (size_t) l.cap * KD * (l.kc16 ? 2 : 4);
        cu(cudaMemcpy(l.kc16 ? (void*) l.kc16 : (void*) l.kc, in + at, n, cudaMemcpyDefault), "drafter local load");
        at += n;
        cu(cudaMemcpy(l.kc16 ? (void*) l.vc16 : (void*) l.vc, in + at, n, cudaMemcpyDefault), "drafter local load");
        at += n;
    }
    cu(cudaMemcpy(d->f_rnn, in + at, (size_t) d->C * 4, cudaMemcpyDefault), "drafter local load");
}

// A conversation parked in host RAM (the serve loop's IK2_SLOT_KEEP): each layer's context cache, slots 0 .. min(P, cap)
// - 1 (the positions themselves before a ring wraps, the whole ring after), K then V, and f_rnn last.
size_t context_bytes(const Drafter* d, int P) {
    const size_t KD = (size_t) d->KV * 128;
    size_t b = (size_t) d->C * 4;
    for (const auto& l : d->L) b += 2 * (size_t) std::min(P, l.cap) * KD * (l.kc16 ? 2 : 4);
    return b;
}
static void copy_context(Drafter* d, int P, uint8_t* host, bool save, const uint8_t* local_snap = nullptr) {
    const size_t KD = (size_t) d->KV * 128;
    cu(cudaStreamSynchronize(d->s), "drafter park");
    size_t at = 0, lat = 0;
    auto one = [&](void* dev, size_t n) {
        cu(save ? cudaMemcpy(host + at, dev, n, cudaMemcpyDefault) : cudaMemcpy(dev, host + at, n, cudaMemcpyDefault),
           "drafter park");
        at += n;
    };
    for (auto& l : d->L) {
        const size_t elem_b = l.kc16 ? 2 : 4;
        const size_t n = (size_t) std::min(P, l.cap) * KD * elem_b;
        const size_t full_n = (size_t) l.cap * KD * elem_b;
        if (save && local_snap && l.local) {
            std::memcpy(host + at, local_snap + lat, n);
            at += n;
            lat += full_n;
            std::memcpy(host + at, local_snap + lat, n);
            at += n;
            lat += full_n;
        } else {
            one(l.kc16 ? (void*) l.kc16 : (void*) l.kc, n);
            one(l.kc16 ? (void*) l.vc16 : (void*) l.vc, n);
        }
    }
    if (save && local_snap)
        std::memcpy(host + at, local_snap + lat, (size_t) d->C * 4);
    else
        one(d->f_rnn, (size_t) d->C * 4);
}
void save_context(Drafter* d, int P, uint8_t* out, const uint8_t* local_snap) {
    copy_context(d, P, out, true, local_snap);
}
void load_context(Drafter* d, int P, const uint8_t* in) { copy_context(d, P, const_cast<uint8_t*>(in), false); }

void set_head_q8(Drafter* d, const int8_t* q8, const uint16_t* q8d) { d->head_q8 = q8, d->head_q8d = q8d; }

}  // namespace ik2::draft
