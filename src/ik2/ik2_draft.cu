// src/ik2/ik2_draft.cu - maya-ik2's drafter (design: ik2_draft.hpp).
#include "ik2_draft.hpp"
#include "ik2_kernels.cuh"
#include "strata/artifact/gguf_reader.hpp"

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
#include <memory>
#include <stdexcept>

namespace ik2::draft {
namespace {

namespace k = ik2::k;

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("drafter: ") + what + ": " + cudaGetErrorString(e));
}
void cb(cublasStatus_t e, const char* what) {
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("drafter: ") + what + ": cuBLAS " + std::to_string((int) e));
}

std::vector<void*>* g_track = nullptr;
template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    cu(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)), "cudaMalloc");
    if (g_track) g_track->push_back(p);
    return p;
}
struct Track {
    std::vector<void*>* prev;
    explicit Track(std::vector<void*>* t) : prev(g_track) { g_track = t; }
    ~Track() { g_track = prev; }
};

float bf(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float h2f_host(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 31) u = s | 0x7f800000u | (m << 13);
    else if (e) u = s | ((e + 112) << 23) | (m << 13);
    else if (!m) u = s;
    else {
        int kk = -1;
        uint32_t mm = m;
        do { mm <<= 1, ++kk; } while (!(mm & 1024));
        u = s | ((uint32_t) (112 - kk) << 23) | ((mm & 1023) << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f2bf_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}

// ---- safetensors reader (mmap on Linux)
#ifndef _WIN32
struct FdGuard {
    int fd = -1;
    explicit FdGuard(int f) : fd(f) {}
    ~FdGuard() {
        if (fd >= 0) ::close(fd);
    }
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
};
#endif

struct FileGuard {
    FILE* fp = nullptr;
    explicit FileGuard(FILE* f) : fp(f) {}
    ~FileGuard() {
        if (fp) std::fclose(fp);
    }
    FileGuard(const FileGuard&) = delete;
    FileGuard& operator=(const FileGuard&) = delete;
};

struct StTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;
};
struct StFile {
    std::string path;
    uint64_t data0 = 0;
    uint64_t file_size = 0;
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
        : path(std::move(o.path)), data0(o.data0), file_size(o.file_size), t(std::move(o.t))
#ifndef _WIN32
          , mapped(o.mapped), mapped_size(o.mapped_size)
#endif
    {
#ifndef _WIN32
        o.mapped = nullptr;
        o.mapped_size = 0;
#endif
        o.file_size = 0;
    }
    StFile& operator=(StFile&& o) noexcept {
        if (this != &o) {
#ifndef _WIN32
            if (mapped && mapped != MAP_FAILED) ::munmap(const_cast<uint8_t*>(mapped), mapped_size);
            mapped = o.mapped;
            mapped_size = o.mapped_size;
            o.mapped = nullptr;
            o.mapped_size = 0;
#endif
            path = std::move(o.path);
            data0 = o.data0;
            file_size = o.file_size;
            o.file_size = 0;
            t = std::move(o.t);
        }
        return *this;
    }
};

StFile st_open(const std::string& path) {
    StFile f;
    f.path = path;
#ifndef _WIN32
    void* mp = MAP_FAILED;
    size_t msz = 0;
    {
        FdGuard fg(::open(path.c_str(), O_RDONLY));
        if (fg.fd < 0) throw std::runtime_error("drafter: cannot open " + path);
        struct stat st{};
        if (::fstat(fg.fd, &st) != 0 || st.st_size < 8)
            throw std::runtime_error("drafter: stat failed " + path);
        msz = (size_t) st.st_size;
        mp = ::mmap(nullptr, msz, PROT_READ, MAP_PRIVATE, fg.fd, 0);
    }
    if (mp == MAP_FAILED) throw std::runtime_error("drafter: mmap failed " + path);
    f.mapped = (const uint8_t*) mp;
    f.mapped_size = msz;
    f.file_size = (uint64_t) msz;
    uint64_t n = 0;
    std::memcpy(&n, f.mapped, 8);
    if (n > (64u << 20) || 8 + n > f.mapped_size) throw std::runtime_error("drafter: not a safetensors file");
    std::string h((const char*) (f.mapped + 8), n);
#else
    uint64_t n = 0;
    std::string h;
    {
        FileGuard fg(std::fopen(path.c_str(), "rb"));
        if (!fg.fp) throw std::runtime_error("drafter: cannot open " + path);
        if (_fseeki64(fg.fp, 0, SEEK_END) != 0) throw std::runtime_error("drafter: seek failed " + path);
        const int64_t fsz = _ftelli64(fg.fp);
        if (fsz < 8 || _fseeki64(fg.fp, 0, SEEK_SET) != 0) throw std::runtime_error("drafter: stat failed " + path);
        f.file_size = (uint64_t) fsz;
        if (std::fread(&n, 8, 1, fg.fp) != 1 || n > (64u << 20) || 8 + n > f.file_size)
            throw std::runtime_error("drafter: not a safetensors file");
        h.resize((size_t) n, '\0');
        if (std::fread(&h[0], 1, (size_t) n, fg.fp) != (size_t) n) throw std::runtime_error("drafter: short header");
    }
#endif
    f.data0 = 8 + n;
    const size_t root_b = h.find('{');
    if (root_b == std::string::npos) throw std::runtime_error("drafter: bad safetensors header");
    size_t i = root_b + 1;
    while (true) {
        const size_t q0 = h.find('"', i);
        if (q0 == std::string::npos) break;
        const size_t q1 = h.find('"', q0 + 1);
        if (q1 == std::string::npos) throw std::runtime_error("drafter: bad safetensors header");
        const std::string name = h.substr(q0 + 1, q1 - q0 - 1);
        const size_t ob = h.find('{', q1);
        const size_t oe = ob == std::string::npos ? std::string::npos : h.find('}', ob);
        if (ob == std::string::npos || oe == std::string::npos)
            throw std::runtime_error("drafter: bad safetensors entry " + name);
        const std::string body = h.substr(ob, oe - ob);
        i = oe + 1;
        if (name == "__metadata__") continue;
        StTensor t;
        const size_t d0 = body.find("\"dtype\"");
        const size_t dc = d0 == std::string::npos ? std::string::npos : body.find(':', d0);
        const size_t d1 = dc == std::string::npos ? std::string::npos : body.find('"', dc + 1);
        const size_t d2 = d1 == std::string::npos ? std::string::npos : body.find('"', d1 + 1);
        if (d2 == std::string::npos) throw std::runtime_error("drafter: bad dtype for " + name);
        t.dtype = body.substr(d1 + 1, d2 - d1 - 1);
        auto ints = [&](const char* key) {
            std::vector<int64_t> v;
            const size_t a = body.find(key);
            const size_t b0 = a == std::string::npos ? std::string::npos : body.find('[', a);
            const size_t b1 = b0 == std::string::npos ? std::string::npos : body.find(']', b0);
            if (b1 == std::string::npos) throw std::runtime_error("drafter: bad " + std::string(key) + " for " + name);
            const std::string list = body.substr(b0 + 1, b1 - b0 - 1);
            for (const char* p = list.c_str(); *p;) {
                while (*p == ' ' || *p == ',') ++p;
                if (!*p) break;
                char* endp = nullptr;
                v.push_back(std::strtoll(p, &endp, 10));
                if (endp == p) throw std::runtime_error("drafter: bad integer in " + name);
                p = endp;
            }
            return v;
        };
        t.shape = ints("\"shape\"");
        const auto off = ints("\"data_offsets\"");
        if (off.size() != 2 || off[0] < 0 || off[1] < off[0])
            throw std::runtime_error("drafter: bad entry " + name);
        t.begin = (uint64_t) off[0], t.end = (uint64_t) off[1];
#ifndef _WIN32
        if (t.end > f.mapped_size || f.data0 > f.mapped_size - t.end || f.data0 + t.end > f.mapped_size)
            throw std::runtime_error("drafter: tensor offsets out of bounds for " + name);
#else
        if (f.file_size > 0 && (t.end > f.file_size || f.data0 > f.file_size - t.end))
            throw std::runtime_error("drafter: tensor offsets out of bounds for " + name);
#endif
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
    const uint64_t begin = it->second.begin, end = it->second.end;
    if (end < begin || ((end - begin) & 1u) != 0)
        throw std::runtime_error("drafter: " + name + ": invalid data_offsets");
    uint64_t expected_elems = 1;
    for (int64_t dim : shape) {
        if (dim < 0 || (dim > 0 && expected_elems > ((uint64_t) -1) / 2 / (uint64_t) dim))
            throw std::runtime_error("drafter: " + name + ": invalid shape");
        expected_elems *= (uint64_t) dim;
    }
    if ((end - begin) != expected_elems * 2)
        throw std::runtime_error("drafter: " + name + ": byte size mismatch");
#ifndef _WIN32
    if (f.mapped && (end > f.mapped_size || f.data0 > f.mapped_size - end || f.data0 + end > f.mapped_size))
        throw std::runtime_error("drafter: " + name + ": data_offsets exceed mapped_size");
#else
    if (f.file_size > 0 && (end > f.file_size || f.data0 > f.file_size - end))
        throw std::runtime_error("drafter: " + name + ": data_offsets exceed file_size");
#endif
    n_out = (size_t) ((end - begin) / 2);
#ifndef _WIN32
    if (f.mapped && (((uintptr_t) (f.mapped + f.data0 + begin)) & 1) == 0)
        return (const uint16_t*) (f.mapped + f.data0 + begin);
#endif
    fallback.resize(n_out);
#ifdef _WIN32
    FileGuard fg(std::fopen(f.path.c_str(), "rb"));
    if (!fg.fp) throw std::runtime_error("drafter: cannot open " + f.path);
    if (_fseeki64(fg.fp, (int64_t) (f.data0 + begin), SEEK_SET) != 0 ||
        std::fread(fallback.data(), 2, n_out, fg.fp) != n_out) {
        throw std::runtime_error("drafter: read failed");
    }
#else
    if (f.mapped) {
        std::memcpy(fallback.data(), f.mapped + f.data0 + begin, n_out * 2);
    } else {
        FdGuard fg(::open(f.path.c_str(), O_RDONLY));
        if (fg.fd < 0) throw std::runtime_error("drafter: cannot open " + f.path);
        size_t done = 0;
        while (done < n_out * 2) {
            const ssize_t r = ::pread(fg.fd, (char*) fallback.data() + done, n_out * 2 - done,
                                      (off_t) (f.data0 + begin + done));
            if (r <= 0) throw std::runtime_error("drafter: read failed");
            done += (size_t) r;
        }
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

// ---- Unified source: mtp.safetensors (BF16) or dflash / inkling2-mtp GGUF (e.g. dspark-Inkling-2-Mini-Q8_0.gguf)
struct Src {
    StFile st;
    std::unique_ptr<strata::GgufFile> g;
    bool verbatim = false;
};

bool is_gguf(const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("drafter: cannot open " + path);
    char m[4] = {};
    const bool yes = std::fread(m, 1, 4, fp) == 4 && std::memcmp(m, "GGUF", 4) == 0;
    std::fclose(fp);
    return yes;
}

std::string gguf_name(const std::string& n, bool verbatim) {
    if (verbatim) return "mtp." + n;
    static const std::map<std::string, std::string> top = {
        {"fuse_weight", "dspark_fuse.weight"},
        {"mask_embed", "mask_embd.weight"},
        {"norm.weight", "output_norm.weight"},
        {"markov_head.dflare_norm.weight", "dspark_norm.weight"},
        {"markov_head.markov_w1.weight", "markov_w1.weight"},
        {"markov_head.rnn_proj.weight", "joint_proj.weight"},
        {"markov_head.rnn_proj.bias", "joint_proj.bias"},
        {"markov_head.hidden_out.weight", "dspark_hidden_out.weight"},
        {"markov_head.hidden_out.bias", "dspark_hidden_out.bias"}};
    static const std::map<std::string, std::string> layer = {
        {"input_layernorm.weight", "attn_norm.weight"},
        {"post_attention_layernorm.weight", "ffn_norm.weight"},
        {"dflare_norm.weight", "dflare_norm.weight"},
        {"self_attn.q_norm.weight", "attn_q_norm.weight"},
        {"self_attn.k_norm.weight", "attn_k_norm.weight"},
        {"self_attn.k_norm_ctx.weight", "attn_k_ctx_norm.weight"},
        {"self_attn.q_proj.weight", "attn_q.weight"},
        {"self_attn.k_proj.weight", "attn_k.weight"},
        {"self_attn.v_proj.weight", "attn_v.weight"},
        {"self_attn.o_proj.weight", "attn_output.weight"},
        {"self_attn.k_proj_ctx.weight", "attn_k_ctx.weight"},
        {"self_attn.v_proj_ctx.weight", "attn_v_ctx.weight"},
        {"mlp.gate_proj.weight", "ffn_gate.weight"},
        {"mlp.up_proj.weight", "ffn_up.weight"},
        {"mlp.down_proj.weight", "ffn_down.weight"}};
    if (const auto it = top.find(n); it != top.end()) return it->second;
    if (n.rfind("layers.", 0) == 0) {
        const size_t dot = n.find('.', 7);
        if (dot != std::string::npos)
            if (const auto it = layer.find(n.substr(dot + 1)); it != layer.end())
                return "blk." + n.substr(7, dot - 7) + "." + it->second;
    }
    throw std::runtime_error("drafter: no GGUF name for " + n);
}

const strata::TensorInfo& g_tensor(const Src& s, const std::string& n, const std::vector<int64_t>& shape) {
    const std::string gn = gguf_name(n, s.verbatim);
    const strata::TensorInfo* t = s.g->find(gn);
    if (!t) throw std::runtime_error("drafter: no tensor " + gn + " in the GGUF");
    bool same = t->shape.size() == shape.size();
    for (size_t i = 0; same && i < shape.size(); ++i) same = (int64_t) t->shape[shape.size() - 1 - i] == shape[i];
    if (!same) throw std::runtime_error("drafter: " + gn + ": unexpected shape");
    return *t;
}

int64_t src_dim0(const Src& s, const std::string& n) {
    if (s.g) {
        const strata::TensorInfo* t = s.g->find(gguf_name(n, s.verbatim));
        if (!t || t->shape.size() != 2) throw std::runtime_error("drafter: no 2-D " + gguf_name(n, s.verbatim));
        return (int64_t) t->shape[1];
    }
    const auto it = s.st.t.find(n);
    if (it == s.st.t.end() || it->second.shape.size() != 2) throw std::runtime_error("drafter: no 2-D " + n);
    return it->second.shape[0];
}

std::vector<float> src_f32(const Src& s, const std::string& n, const std::vector<int64_t>& shape) {
    if (!s.g) {
        const auto b = st_bf16(s.st, n, shape);
        std::vector<float> v(b.size());
        for (size_t i = 0; i < b.size(); ++i) v[i] = bf(b[i]);
        return v;
    }
    const auto& t = g_tensor(s, n, shape);
    const uint8_t* p = s.g->tensor_data(t);
    std::vector<float> v((size_t) t.elements());
    if (t.type == 0) {
        std::memcpy(v.data(), p, v.size() * 4);
    } else if (t.type == 1 || t.type == 30) {
        for (size_t i = 0; i < v.size(); ++i) {
            const uint16_t h = (uint16_t) (p[2 * i] | (p[2 * i + 1] << 8));
            v[i] = t.type == 1 ? h2f_host(h) : bf(h);
        }
    } else if (t.type == 8) {
        for (size_t b = 0; b < v.size() / 32; ++b, p += 34) {
            const float sc = h2f_host((uint16_t) (p[0] | (p[1] << 8)));
            for (int j = 0; j < 32; ++j) v[b * 32 + j] = sc * (float) (int8_t) p[2 + j];
        }
    } else {
        throw std::runtime_error("drafter: " + t.name + " is " + t.type_name() + " (BF16, F16, F32 or Q8_0 expected)");
    }
    return v;
}

std::vector<uint16_t> src_bf16(const Src& s, const std::string& n, const std::vector<int64_t>& shape) {
    if (!s.g) return st_bf16(s.st, n, shape);
    const auto& t = g_tensor(s, n, shape);
    if (t.type == 30) {
        std::vector<uint16_t> v((size_t) t.elements());
        std::memcpy(v.data(), s.g->tensor_data(t), v.size() * 2);
        return v;
    }
    const auto f = src_f32(s, n, shape);
    std::vector<uint16_t> v(f.size());
    for (size_t i = 0; i < f.size(); ++i) v[i] = f2bf_host(f[i]);
    return v;
}

void check_gguf(const strata::GgufFile& g, int C, int layers, int H, int KV, int F, int taps,
                const std::vector<bool>& local) {
    auto num = [&](const char* key) -> double {
        const auto* v = g.get(key);
        if (!v || !v->is_num()) throw std::runtime_error(std::string("drafter: the GGUF has no ") + key);
        return v->num();
    };
    const auto* arch = g.get("general.architecture");
    if (arch && arch->s == "inkling2-mtp") {
        auto want = [&](const char* key, double v) {
            if (num(key) != v)
                throw std::runtime_error(std::string("drafter: GGUF ") + key + " mismatch");
        };
        want("inkling2-mtp.block_size", kBlock);
        want("inkling2-mtp.hidden_size", C);
        want("inkling2-mtp.num_hidden_layers", layers);
        want("inkling2-mtp.num_attention_heads", H);
        want("inkling2-mtp.num_key_value_heads", KV);
        want("inkling2-mtp.intermediate_size", F);
        want("inkling2-mtp.head_dim", 128);
        want("inkling2-mtp.sliding_window_size", 1024);
        want("inkling2-mtp.rope_theta", 1e6);
        want("inkling2-mtp.markov_rank", 256);
        return;
    }
    if (!arch || arch->s != "dflash")
        throw std::runtime_error("drafter: GGUF architecture is not dflash or inkling2-mtp");
    if (!g.find("dspark_hidden_out.weight"))
        throw std::runtime_error("drafter: GGUF missing dspark_hidden_out.weight");
    auto want = [&](const char* key, double v) {
        if (num(key) != v)
            throw std::runtime_error(std::string("drafter: GGUF ") + key + " mismatch");
    };
    want("dflash.block_size", kBlock);
    want("dflash.embedding_length", C);
    want("dflash.block_count", layers);
    want("dflash.attention.head_count", H);
    want("dflash.attention.head_count_kv", KV);
    want("dflash.feed_forward_length", F);
    want("dflash.attention.key_length", 128);
    want("dflash.attention.sliding_window", 1024);
    want("dflash.rope.freq_base", 1e6);
    if (std::fabs(num("dflash.attention.layer_norm_rms_epsilon") - 1e-6) > 1e-9)
        throw std::runtime_error("drafter: GGUF RMS epsilon is not 1e-6");
    std::vector<uint64_t> expect;
    if (taps == 4) expect = {5, 23, 41, 48};
    else for (int l : {5, 11, 17, 23, 29, 35, 41, 48}) expect.push_back((uint64_t) l);
    const auto* tl = g.get("dflash.target_layers");
    bool ok = tl && tl->items.size() == expect.size();
    for (size_t i = 0; ok && i < expect.size(); ++i) ok = tl->items[i].u == expect[i];
    if (!ok) throw std::runtime_error("drafter: GGUF dflash.target_layers mismatch");
    const auto* pat = g.get("dflash.attention.sliding_window_pattern");
    ok = pat && pat->items.size() == local.size();
    for (size_t i = 0; ok && i < local.size(); ++i) ok = (pat->items[i].u != 0) == local[i];
    if (!ok) throw std::runtime_error("drafter: GGUF sliding_window_pattern mismatch");
}

}  // namespace

struct DMat {
    uint16_t* bf = nullptr;
    int8_t* q = nullptr;
    uint16_t* qd = nullptr;
};

struct DLayer {
    bool local = false;
    float *in_norm = nullptr, *post_norm = nullptr, *dflare = nullptr, *q_norm = nullptr, *k_norm = nullptr,
          *k_norm_ctx = nullptr;
    DMat wqkv, wo, wkc, wvc, wgu, wd;
    float *kc = nullptr, *vc = nullptr;
    uint16_t *kc16 = nullptr, *vc16 = nullptr;
    uint8_t *kc8 = nullptr, *vc8 = nullptr;
    int cap = 0;
};

struct DraftGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};

struct Drafter {
    int taps = 8, C = 4608, H = 48, KV = 8, F = 18432, R = 256, V = 0, ctx = 0;
    int cap = 0;
    float* ctx_tmp = nullptr;
    float eps = 1e-6f, theta = 1e6f;
    bool q8 = false;
    bool kv8 = false;
    float k_scale = 16.0f, v_scale = 4.0f;
    std::vector<void*> mem;
    std::vector<DLayer> L;
    float *alpha = nullptr, *norm = nullptr, *mask = nullptr, *mk_dflare = nullptr, *rnn_b = nullptr;
    uint16_t *w1 = nullptr, *rnn_w = nullptr;
    std::vector<uint16_t> hout_w;
    std::vector<float> hout_b;
    std::vector<float> orig_fuse, orig_norm, orig_mk_dflare, orig_fold_scale;
    std::vector<uint16_t> orig_fold_b;
    uint16_t *fold_w = nullptr, *fold_b = nullptr;
    int8_t* fold_w_q8 = nullptr;
    float* fold_scale = nullptr;
    int n_rows = 0, fold_ld = 0;
    const int8_t* head_q8 = nullptr;
    const uint16_t* head_q8d = nullptr;
    int* shortlist = nullptr;
    float* shortlist_scores = nullptr;
    cublasHandle_t blas = nullptr;
    cudaStream_t s = nullptr;
    size_t vram = 0;
    // work
    float *x = nullptr, *res = nullptr, *h = nullptr, *qkv = nullptr, *q = nullptr, *kk = nullptr, *vv = nullptr,
          *o = nullptr, *gu = nullptr, *f_rnn = nullptr, *base = nullptr, *state = nullptr, *latent = nullptr,
          *proj = nullptr, *scratch = nullptr, *mix = nullptr;
    uint16_t *hb = nullptr, *hb2 = nullptr, *rnn_in = nullptr;
    __half* x16 = nullptr;
    int *pos = nullptr, *ctx_pos = nullptr, *toks = nullptr;
    int* h_out = nullptr;
    int* h_meta = nullptr;     // pinned host [8]: {P, anchor, salt_lo, salt_hi, inv_t_bits, ...}
    int* d_meta = nullptr;     // device [8]
    int* h_ctx_pos = nullptr;  // pinned host [1]
    int* d_ctx_pos = nullptr;  // device [1]
    float noise_cap = 30.0f;
    DraftGraph graphs[kBlock];
    DraftGraph base_graphs[kBlock];
    int* cand_part = nullptr;
    int* cand_d = nullptr;
    int* cand_h = nullptr;
    int cand_vocab = 0;
    DraftGraph ctx_graphs[kBlock + 1];
    const float* ctx_graph_taps = nullptr;
    int ctx_graph_ld = 0;
    bool cublas_warmed = false;
    const float* graph_anchor_h = nullptr;
    const int8_t* graph_head_q8 = nullptr;
    int graph_n_rows = 0, graph_n_vocab = 0;
    float graph_cap = 30.0f;

    ~Drafter() {
        if (s) cudaStreamSynchronize(s);
        for (int i = 0; i < kBlock; ++i) {
            if (graphs[i].exec) cudaGraphExecDestroy(graphs[i].exec);
            if (graphs[i].graph) cudaGraphDestroy(graphs[i].graph);
            if (base_graphs[i].exec) cudaGraphExecDestroy(base_graphs[i].exec);
            if (base_graphs[i].graph) cudaGraphDestroy(base_graphs[i].graph);
        }
        for (int i = 0; i <= kBlock; ++i) {
            if (ctx_graphs[i].exec) cudaGraphExecDestroy(ctx_graphs[i].exec);
            if (ctx_graphs[i].graph) cudaGraphDestroy(ctx_graphs[i].graph);
        }
        if (cand_part) cudaFree(cand_part);
        if (cand_d) cudaFree(cand_d);
        if (cand_h) cudaFreeHost(cand_h);
        for (void* p : mem) cudaFree(p);
        if (h_out) cudaFreeHost(h_out);
        if (h_meta) cudaFreeHost(h_meta);
        if (h_ctx_pos) cudaFreeHost(h_ctx_pos);
    }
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

// Fused residual add + RMSNorm -> FP16 (for Q8_0 q8_tile) or BF16 (for BF16 cuBLAS).
template <bool OutF16>
__global__ void draft_add_rms_act_kernel(const float* __restrict__ x, float* __restrict__ res,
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
            if constexpr (OutF16) {
                hbo[c] = __half_as_ushort(__float2half_rn(y));
            } else {
                uint32_t u = __float_as_uint(y);
                u += 0x7FFFu + ((u >> 16) & 1u);
                hbo[c] = (uint16_t) (u >> 16);
            }
        }
    }
}

__global__ void draft_qkv_rms_rope_kernel(const float* __restrict__ qkv, const float* __restrict__ q_norm,
                                          const float* __restrict__ k_norm, const int* __restrict__ pos, int H, int KV,
                                          float eps, float theta, float* __restrict__ q_out, float* __restrict__ k_out,
                                          float* __restrict__ v_out) {
    __shared__ float sm[4];
    __shared__ float sv[128];
    const int t = blockIdx.x, hb = blockIdx.y, d = threadIdx.x;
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

__global__ void q8p_f32_kernel(const int8_t* q, const uint16_t* sc, size_t n, float* out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(__float2half_rn(__half2float(__ushort_as_half(sc[i >> 5])) * (float) q[i]));
}

__global__ void pack_f16_strided_kernel(const float* src, int m, int n_rows, int r0, uint16_t* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i < m) dst[(size_t) r * n_rows + r0 + i] = __half_as_ushort(__float2half_rn(src[(size_t) r * m + i]));
}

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

__global__ void draft_shortlist(const float* base, int ld, int vocab, int stride, int* picks) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    float val = token < vocab ? base[(size_t) row * ld + token] : -INFINITY;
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
        dst[(size_t) (r0 + i) * R + r] = __half_as_ushort(__float2half_rn(src[(size_t) r * m + i]));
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
        dot = fmaf(__half2float(__ushort_as_half(W[(size_t) token * R + r])), x[r], dot);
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
float* up32f(Drafter* d, const std::vector<float>& f) {
    float* p = dalloc<float>(f.size());
    cu(cudaMemcpy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice), "upload");
    d->vram += f.size() * 4;
    return p;
}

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
void gemm(Drafter* d, const DMat& W, int N, int K, const uint16_t* X, int T, float* Y, int ldy) {
    if (W.q) k::q8_tile(W.q, W.qd, N, K, X, T, Y, ldy, d->s);
    else gemm_bf(d, W.bf, N, K, X, T, Y, ldy);
}
void act(Drafter* d, const float* x, size_t n, uint16_t* y) {
    if (d->q8) k::to_f16(x, n, y, d->s);
    else k::to_bf16(x, n, y, d->s);
}
void add_rms_act(Drafter* d, const float* x, float* res, const float* w, int T, int C, float* h_out, uint16_t* hb_out) {
    if (d->q8) draft_add_rms_act_kernel<true><<<T, 256, 0, d->s>>>(x, res, w, C, d->eps, h_out, hb_out);
    else draft_add_rms_act_kernel<false><<<T, 256, 0, d->s>>>(x, res, w, C, d->eps, h_out, hb_out);
}

DMat load_mat(Drafter* d, const Src& s, const std::vector<std::string>& names, const std::vector<int64_t>& rows,
              int64_t K) {
    DMat m;
    if (d->q8) {
        size_t n = 0;
        for (int64_t r : rows) n += (size_t) r * K;
        std::vector<int8_t> q(n);
        std::vector<uint16_t> sc(n / 32);
        size_t b = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            const auto& t = g_tensor(s, names[i], {rows[i], K});
            if (t.type != 8)
                throw std::runtime_error("drafter: " + t.name + " is " + t.type_name() + ", Q8_0 expected");
            const uint8_t* p = s.g->tensor_data(t);
            for (size_t j = 0; j < (size_t) rows[i] * K / 32; ++j, ++b, p += 34) {
                std::memcpy(&sc[b], p, 2);
                std::memcpy(&q[b * 32], p + 2, 32);
            }
        }
        m.q = dalloc<int8_t>(n);
        m.qd = dalloc<uint16_t>(n / 32);
        cu(cudaMemcpy(m.q, q.data(), n, cudaMemcpyHostToDevice), "upload q8");
        cu(cudaMemcpy(m.qd, sc.data(), n / 32 * 2, cudaMemcpyHostToDevice), "upload q8d");
        d->vram += n + n / 16;
        return m;
    }
    std::vector<uint16_t> v;
    for (size_t i = 0; i < names.size(); ++i) {
        const auto part = src_bf16(s, names[i], {rows[i], K});
        v.insert(v.end(), part.begin(), part.end());
    }
    m.bf = up16(d, v);
    return m;
}

void layer_attn_g(Drafter* d, DLayer& l, float* out) {
    const int T = kBlock, HD = d->H * 128, KD = d->KV * 128;
    // d->hb already populated by add_rms_act!
    gemm(d, l.wqkv, HD + 2 * KD, d->C, d->hb, T, d->qkv, HD + 2 * KD);
    draft_qkv_rms_rope_kernel<<<dim3((unsigned) T, (unsigned) (d->H + 2 * d->KV)), 128, 0, d->s>>>(
        d->qkv, l.q_norm, l.k_norm, d->pos, d->H, d->KV, d->eps, d->theta, d->q, d->kk, d->vv);
    const int span = l.local ? 1023 : l.cap;
    const float sc = 1.0f / std::sqrt(128.0f);
    if (l.kc8) {
        k::draft_attn_dyn_fp8(d->q, l.kc8, l.vc8, d->d_meta, span, d->kk, d->vv, T, d->H, d->KV, sc,
                              1.0f / d->k_scale, 1.0f / d->v_scale, d->scratch, d->o, d->s, l.cap);
    } else {
        const int S = l.local ? 4 : 32;
        k::draft_attn_f16_d(d->q, l.kc16, l.vc16, d->d_meta, span, S, d->kk, d->vv, T, d->H, d->KV, sc, d->scratch,
                            d->o, d->s, l.cap);
    }
    act(d, d->o, (size_t) T * HD, d->hb);
    gemm(d, l.wo, d->C, HD, d->hb, T, out, d->C);
}

void layer_mlp_g(Drafter* d, DLayer& l, float* out) {
    const int T = kBlock;
    // d->hb already populated by add_rms_act!
    gemm(d, l.wgu, 2 * d->F, d->C, d->hb, T, d->gu, 2 * d->F);
    if (d->q8) k::silu_mul_f16(d->gu, T, d->F, d->hb2, d->s);
    else k::silu_mul_bf16(d->gu, T, d->F, d->hb2, d->s);
    gemm(d, l.wd, d->C, d->F, d->hb2, T, out, d->C);
}

}  // namespace

const std::vector<int>& tap_layers() {
    static const std::vector<int> v = {5, 11, 17, 23, 29, 35, 41};
    return v;
}

Drafter* load(const std::string& path, int C, int ctx, cublasHandle_t blas, cudaStream_t s, bool kv8) {
    Src f;
    if (is_gguf(path)) f.g = std::make_unique<strata::GgufFile>(path);
    else f.st = st_open(path);

    auto d = std::make_unique<Drafter>();
    Track track(&d->mem);
    d->C = C, d->ctx = ctx, d->blas = blas, d->s = s;
    d->kv8 = kv8 && (k::arch_class() >= 80);
    {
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
    const int local_ids[] = {0, 1, 3, 4};
    std::vector<bool> local(layers);
    for (int i = 0; i < layers; ++i)
        local[i] = mini ? i != 1 : std::find(std::begin(local_ids), std::end(local_ids), i) != std::end(local_ids);

    if (f.g) {
        const auto* arch = f.g->get("general.architecture");
        f.verbatim = arch && arch->s == "inkling2-mtp";
        check_gguf(*f.g, C, layers, d->H, d->KV, d->F, d->taps, local);
        bool all_q8 = true;
        for (const auto& t : f.g->tensors())
            if (t.name.rfind("blk.", 0) == 0 && t.shape.size() == 2) all_q8 = all_q8 && (t.type == 8);
        d->q8 = all_q8 && !f.verbatim && (k::arch_class() >= 80);
    }

    d->V = (int) src_dim0(f, "markov_head.markov_w1.weight");
    {
        const auto fw = src_f32(f, "fuse_weight", {layers + 1, d->taps});
        d->orig_fuse = fw;
        std::vector<float> a(fw.size());
        for (int r = 0; r <= layers; ++r) {
            float m = -1e30f, sum = 0;
            for (int t = 0; t < d->taps; ++t) m = std::max(m, fw[r * d->taps + t]);
            for (int t = 0; t < d->taps; ++t) sum += (a[r * d->taps + t] = std::exp(fw[r * d->taps + t] - m));
            for (int t = 0; t < d->taps; ++t) a[r * d->taps + t] /= sum;
        }
        d->alpha = dalloc<float>(a.size());
        cu(cudaMemcpy(d->alpha, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "alpha");
    }
    auto vec = [&](const std::string& n, int64_t len) { return up32f(d.get(), src_f32(f, n, {len})); };
    d->L.resize(layers);
    for (int i = 0; i < layers; ++i) {
        DLayer& l = d->L[i];
        const std::string b = "layers." + std::to_string(i) + ".";
        l.local = local[i];
        l.in_norm = vec(b + "input_layernorm.weight", C);
        l.post_norm = vec(b + "post_attention_layernorm.weight", C);
        l.dflare = vec(b + "dflare_norm.weight", C);
        l.q_norm = vec(b + "self_attn.q_norm.weight", 128);
        l.k_norm = vec(b + "self_attn.k_norm.weight", 128);
        l.k_norm_ctx = vec(b + "self_attn.k_norm_ctx.weight", 128);
        l.wqkv = load_mat(
            d.get(), f,
            {b + "self_attn.q_proj.weight", b + "self_attn.k_proj.weight", b + "self_attn.v_proj.weight"},
            {H * 128, KV * 128, KV * 128}, C);
        l.wo = load_mat(d.get(), f, {b + "self_attn.o_proj.weight"}, {C}, H * 128);
        l.wkc = load_mat(d.get(), f, {b + "self_attn.k_proj_ctx.weight"}, {KV * 128}, C);
        l.wvc = load_mat(d.get(), f, {b + "self_attn.v_proj_ctx.weight"}, {KV * 128}, C);
        l.wgu = load_mat(d.get(), f, {b + "mlp.gate_proj.weight", b + "mlp.up_proj.weight"}, {F, F}, C);
        l.wd = load_mat(d.get(), f, {b + "mlp.down_proj.weight"}, {C}, F);
        if (l.local) {
            l.cap = std::min(ctx, 2048);
            l.kc16 = dalloc<uint16_t>((size_t) l.cap * KV * 128);
            l.vc16 = dalloc<uint16_t>((size_t) l.cap * KV * 128);
            d->vram += (size_t) l.cap * KV * 128 * 4;
        } else if (d->kv8) {
            l.cap = d->cap;
            l.kc8 = dalloc<uint8_t>((size_t) l.cap * KV * 128);
            l.vc8 = dalloc<uint8_t>((size_t) l.cap * KV * 128);
            d->vram += (size_t) l.cap * KV * 128 * 2;
        } else {
            l.cap = d->cap;
            l.kc16 = dalloc<uint16_t>((size_t) l.cap * KV * 128);
            l.vc16 = dalloc<uint16_t>((size_t) l.cap * KV * 128);
            d->vram += (size_t) l.cap * KV * 128 * 4;
        }
    }
    d->orig_norm = src_f32(f, "norm.weight", {C});
    d->norm = up32f(d.get(), d->orig_norm);
    d->mask = vec("mask_embed", C);
    d->orig_mk_dflare = src_f32(f, "markov_head.dflare_norm.weight", {C});
    d->mk_dflare = up32f(d.get(), d->orig_mk_dflare);
    d->w1 = up16(d.get(), src_bf16(f, "markov_head.markov_w1.weight", {d->V, R}));
    d->rnn_w = up16(d.get(), src_bf16(f, "markov_head.rnn_proj.weight", {3 * R, 2 * R + 2 * C}));
    d->rnn_b = vec("markov_head.rnn_proj.bias", 3 * R);
    d->hout_w = src_bf16(f, "markov_head.hidden_out.weight", {C, R});
    d->hout_b = src_f32(f, "markov_head.hidden_out.bias", {C});

    // work buffers
    const size_t T = kBlock;
    d->x = dalloc<float>(T * C), d->res = dalloc<float>(T * C), d->h = dalloc<float>(T * C);
    d->qkv = dalloc<float>(T * (H + 2 * KV) * 128);
    d->q = dalloc<float>(T * H * 128), d->o = dalloc<float>(T * H * 128);
    d->kk = dalloc<float>(std::max<size_t>(T, kMixRows) * KV * 128), d->vv = dalloc<float>(T * KV * 128);
    d->gu = dalloc<float>(T * 2 * F);
    d->hb = dalloc<uint16_t>(std::max<size_t>(T * std::max<int64_t>(C, H * 128), (size_t) kMixRows * C));
    d->hb2 = dalloc<uint16_t>(T * F);
    d->ctx_tmp = dalloc<float>((size_t) 2 * kMixRows * KV * 128);
    d->scratch = dalloc<float>(k::draft_attn_scratch((int) H));
    d->mix = dalloc<float>((size_t) kMixRows * C);
    d->f_rnn = dalloc<float>(C);
    d->state = dalloc<float>(R), d->latent = dalloc<float>(R), d->proj = dalloc<float>(3 * R);
    d->rnn_in = dalloc<uint16_t>(2 * R + 2 * C);
    d->x16 = dalloc<__half>((kBlock - 1) * (size_t) C);
    d->pos = dalloc<int>(T), d->ctx_pos = dalloc<int>(kMixRows), d->toks = dalloc<int>(kBlock);
    d->d_meta = dalloc<int>(8);
    d->d_ctx_pos = dalloc<int>(1);
    cu(cudaHostAlloc(&d->h_out, (kBlock - 1) * sizeof(int), cudaHostAllocDefault), "h_out");
    cu(cudaHostAlloc(&d->h_meta, 8 * sizeof(int), cudaHostAllocPortable), "h_meta");
    cu(cudaHostAlloc(&d->h_ctx_pos, sizeof(int), cudaHostAllocPortable), "h_ctx_pos");
    std::memset(d->h_meta, 0, 8 * sizeof(int));
    d->h_ctx_pos[0] = 0;
    return d.release();
}

void destroy(Drafter* d) { delete d; }

bool matrices_q8(const Drafter* d) { return d && d->q8; }
bool context_fp8(const Drafter* d) { return d && d->kv8; }

namespace {
void fold_impl(Drafter* d, const uint16_t* lm_f16, const int8_t* q8, const uint16_t* q8d, int n_rows) {
    const int C = d->C, R = d->R;
    const int fold_ld = (n_rows + 7) & ~7;
    d->n_rows = n_rows;
    d->fold_ld = fold_ld;
    if (getenv("IK2_DRAFT_SHORTLIST") && atoi(getenv("IK2_DRAFT_SHORTLIST"))) {
        const int stride = (n_rows + 31) / 32;
        Track kept(&d->mem);
        d->shortlist = dalloc<int>((kBlock - 1) * stride);
        d->shortlist_scores = dalloc<float>(stride);
    }
    std::vector<float> ht((size_t) R * C), hb(C);
    for (int c = 0; c < C; ++c)
        for (int r = 0; r < R; ++r) ht[(size_t) r * C + c] = bf(d->hout_w[(size_t) c * R + r]);
    for (int c = 0; c < C; ++c) hb[c] = d->hout_b[c];

    Track temps(nullptr);
    float *dht = dalloc<float>(ht.size()), *dhb = dalloc<float>(hb.size());
    cu(cudaMemcpy(dht, ht.data(), ht.size() * sizeof(float), cudaMemcpyHostToDevice), "fold");
    cu(cudaMemcpy(dhb, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice), "fold");
    const int chunk = std::min(kFoldChunk, std::max(1, n_rows));
    float* dlm = dalloc<float>((size_t) chunk * C);
    float* dfw = dalloc<float>((size_t) R * chunk);
    float* dfb = dalloc<float>(chunk);
    const bool use_fold_q8 = !d->shortlist && !(getenv("IK2_DRAFT_FOLD") && std::string(getenv("IK2_DRAFT_FOLD")) == "f16");
    uint16_t* fw_f16 = nullptr;
    {
        Track maybe_keep(use_fold_q8 ? nullptr : &d->mem);
        fw_f16 = dalloc<uint16_t>((size_t) R * fold_ld);
    }
    {
        Track kept(&d->mem);
        d->fold_b = dalloc<uint16_t>(fold_ld);
        d->base = dalloc<float>((size_t) (kBlock - 1) * fold_ld);
    }
    cu(cudaMemsetAsync(fw_f16, 0, (size_t) R * fold_ld * sizeof(uint16_t), d->s), "fold zero w");
    cu(cudaMemsetAsync(d->fold_b, 0, (size_t) fold_ld * sizeof(uint16_t), d->s), "fold zero b");
    const float one = 1.0f, zero = 0.0f;
    for (int r0 = 0; r0 < n_rows; r0 += chunk) {
        const int m = std::min(chunk, n_rows - r0);
        const size_t elems = (size_t) m * C;
        if (lm_f16)
            f16_to_f32_kernel<<<(unsigned) ((elems + 255) / 256), 256, 0, d->s>>>(lm_f16 + (size_t) r0 * C, elems, dlm);
        else
            q8p_f32_kernel<<<(unsigned) ((elems + 255) / 256), 256, 0, d->s>>>(
                q8 + (size_t) r0 * C, q8d + (size_t) r0 * C / 32, elems, dlm);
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
        {
            Track kept(&d->mem);
            d->fold_w_q8 = dalloc<int8_t>((size_t) R * fold_ld);
            d->fold_scale = dalloc<float>(R);
        }
        quantize_f16_rows_q8_kernel<<<(unsigned) R, 256, 0, d->s>>>(fw_f16, fold_ld, n_rows, d->fold_w_q8,
                                                                    d->fold_scale);
        cu(cudaStreamSynchronize(d->s), "fold q8");
        d->orig_fold_scale.resize((size_t) R);
        cu(cudaMemcpy(d->orig_fold_scale.data(), d->fold_scale, (size_t) R * sizeof(float), cudaMemcpyDeviceToHost),
           "save fold_scale");
        cudaFree(fw_f16);
        d->vram += (size_t) R * fold_ld + (size_t) R * 4 + (size_t) fold_ld * 2 + (size_t) (kBlock - 1) * fold_ld * 4;
    } else {
        d->fold_w = fw_f16;
        cu(cudaStreamSynchronize(d->s), "fold");
        d->vram += ((size_t) R + 1) * fold_ld * 2 + (size_t) (kBlock - 1) * fold_ld * 4;
    }
    d->orig_fold_b.resize((size_t) fold_ld);
    cu(cudaMemcpy(d->orig_fold_b.data(), d->fold_b, (size_t) fold_ld * sizeof(uint16_t), cudaMemcpyDeviceToHost),
       "save fold_b");
    cudaFree(dht), cudaFree(dhb), cudaFree(dlm), cudaFree(dfw), cudaFree(dfb);
}
}  // namespace

void fold(Drafter* d, const uint16_t* lm_f16, int n_rows) { fold_impl(d, lm_f16, nullptr, nullptr, n_rows); }
void fold_q8(Drafter* d, const int8_t* q8, const uint16_t* q8d, int n_rows) { fold_impl(d, nullptr, q8, q8d, n_rows); }

int max_cap(const Drafter* d) { return d ? d->cap : 0; }

static void write_context_small_launches(Drafter* d, const float* taps, int ld, int m) {
    const int C = d->C, KD = d->KV * 128;
    cu(cudaMemcpyAsync(d->d_ctx_pos, d->h_ctx_pos, sizeof(int), cudaMemcpyHostToDevice, d->s), "ctx_pos");
    float* kd = d->ctx_tmp;
    float* vd = d->ctx_tmp + (size_t) kMixRows * KD;
    for (auto& l : d->L) {
        const int li = (int) (&l - d->L.data());
        k::mix_rms(taps, d->taps, (size_t) ld * C, m, C, d->alpha + li * d->taps, l.dflare, d->eps, d->mix, d->s);
        if (d->q8) {
            k::to_f16(d->mix, (size_t) m * C, d->hb, d->s);
            gemm(d, l.wkc, KD, C, d->hb, m, kd, KD);
            gemm(d, l.wvc, KD, C, d->hb, m, vd, KD);
        } else if (m <= 4) {
            k::draft_mv_bf16_block(l.wkc.bf, KD, C, d->mix, m, kd, KD, d->s);
            k::draft_mv_bf16_block(l.wvc.bf, KD, C, d->mix, m, vd, KD, d->s);
        } else {
            k::to_bf16(d->mix, (size_t) m * C, d->hb, d->s);
            gemm_bf(d, l.wkc.bf, KD, C, d->hb, m, kd, KD);
            gemm_bf(d, l.wvc.bf, KD, C, d->hb, m, vd, KD);
        }
        k::draft_ctx_kv_store(kd, vd, l.k_norm_ctx, d->d_ctx_pos, m, l.cap, d->KV, d->eps, d->theta, l.kc16, l.vc16,
                              l.kc, l.vc, d->s, l.kc8, l.vc8, d->k_scale, d->v_scale);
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
            if (!d->q8 && m > 4 && !d->cublas_warmed) {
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
            const int n = std::min({kMixRows, m - a, l.cap - at});
            iota_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, d->s>>>(d->ctx_pos, pos0 + a, n);
            k::mix_rms(taps + (size_t) (r0 + a) * C, d->taps, (size_t) ld * C, n, C, d->alpha + li * d->taps, l.dflare,
                       d->eps, d->mix, d->s);
            act(d, d->mix, (size_t) n * C, d->hb);
            const bool packed = l.kc16 || l.kc8;
            float* kd = packed ? d->ctx_tmp : l.kc + (size_t) at * KD;
            float* vd = packed ? d->ctx_tmp + (size_t) kMixRows * KD : l.vc + (size_t) at * KD;
            gemm(d, l.wkc, KD, C, d->hb, n, kd, KD);
            gemm(d, l.wvc, KD, C, d->hb, n, vd, KD);
            k::rms(kd, l.k_norm_ctx, n * d->KV, 128, d->eps, kd, d->s);
            k::rope_neox(kd, n, d->KV, d->ctx_pos, d->theta, d->s);
            if (l.kc8) {
                k::to_e4m3(kd, (size_t) n * KD, d->k_scale, l.kc8 + (size_t) at * KD, d->s);
                k::to_e4m3(vd, (size_t) n * KD, d->v_scale, l.vc8 + (size_t) at * KD, d->s);
            } else if (l.kc16) {
                k::to_f16(kd, (size_t) n * KD, l.kc16 + (size_t) at * KD, d->s);
                k::to_f16(vd, (size_t) n * KD, l.vc16 + (size_t) at * KD, d->s);
            }
            a += n;
        }
    }
}

void set_f_rnn(Drafter* d, const float* taps, int ld, int row) {
    k::mix_rms(taps + (size_t) row * d->C, d->taps, (size_t) ld * d->C, 1, d->C, d->alpha + d->L.size() * d->taps,
               d->mk_dflare, d->eps, d->f_rnn, d->s);
}

static void propose_base_launches(Drafter* d, const float* anchor_h, const uint16_t* lm_f16, int n_rows,
                                  int proposals) {
    const int C = d->C, T = kBlock;
    cu(cudaMemcpyAsync(d->d_meta, d->h_meta, 8 * sizeof(int), cudaMemcpyHostToDevice, d->s), "meta");
    init_block_kernel_d<<<dim3((unsigned) ((C + 255) / 256), (unsigned) T), 256, 0, d->s>>>(
        anchor_h, d->mask, d->res, d->pos, d->toks, d->d_meta, T, C);
    for (size_t i = 0; i < d->L.size(); ++i) {
        DLayer& l = d->L[i];
        add_rms_act(d, i > 0 ? d->x : nullptr, d->res, l.in_norm, T, C, nullptr, d->hb);
        layer_attn_g(d, l, d->x);
        add_rms_act(d, d->x, d->res, l.post_norm, T, C, nullptr, d->hb);
        layer_mlp_g(d, l, d->x);
    }
    add_rms_act(d, d->x, d->res, d->norm, T, C, d->h, nullptr);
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
                                                                     d->base + (size_t) t * fld, d->fold_b, d->R,
                                                                     d->shortlist_scores);
            k::argmax_sum(d->shortlist_scores, nullptr, nullptr, shortlist_n, d->toks + t + 1, d->s);
            shortlist_pick<<<1, 1, 0, d->s>>>(d->toks + t + 1, ids);
        } else if (d->fold_w_q8) {
            k::argmax_gemv_q8(d->fold_w_q8, fld, d->fold_scale, d->latent, d->base + (size_t) t * fld, d->fold_b,
                              d->R, n_vocab, d->toks + t + 1, d->s, d->d_meta, t + 1, d->noise_cap);
        } else {
            k::argmax_gemv_f16(d->fold_w, fld, d->latent, d->base + (size_t) t * fld, d->fold_b, d->R, n_vocab,
                               d->toks + t + 1, d->s, d->d_meta, t + 1, d->noise_cap);
        }
    }
    cu(cudaMemcpyAsync(d->h_out, d->toks + 1, proposals * 4, cudaMemcpyDeviceToHost, d->s), "tokens");
}

void propose(Drafter* d, int anchor, const float* anchor_h, int P, const uint16_t* lm_f16, int n_rows, int n_vocab,
             int* out, int proposals, const Noise* noise) {
    d->h_meta[0] = P;
    d->h_meta[1] = anchor;
    const uint64_t salt = noise ? noise->salt : 0ull;
    const float inv_t = noise ? noise->inv_temp : 0.0f;
    d->h_meta[2] = (int) (uint32_t) salt;
    d->h_meta[3] = (int) (uint32_t) (salt >> 32);
    std::memcpy(&d->h_meta[4], &inv_t, sizeof(float));
    if (noise) d->noise_cap = noise->cap;

    static const bool graph_on = !getenv("IK2_GRAPH") || atoi(getenv("IK2_GRAPH")) != 0;
    const bool use_graph = graph_on && !lm_f16 && d->head_q8 && proposals >= 1 && proposals < kBlock;
    if (use_graph) {
        if (d->graph_anchor_h != anchor_h || d->graph_head_q8 != d->head_q8 || d->graph_n_rows != n_rows ||
            d->graph_n_vocab != n_vocab || (noise && d->graph_cap != d->noise_cap)) {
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
            d->graph_cap = d->noise_cap;
        }
        DraftGraph& G = d->graphs[proposals];
        if (!G.exec) {
            if (!d->q8 && !d->cublas_warmed) {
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
        Track temps(nullptr);
        if (d->cand_part) cudaFree(d->cand_part);
        if (d->cand_d) cudaFree(d->cand_d);
        if (d->cand_h) cudaFreeHost(d->cand_h);
        d->cand_part = dalloc<int>(k::cand_scratch(n_vocab));
        d->cand_d = dalloc<int>(2 + 2 * kDraftCandCap);
        cu(cudaHostAlloc(&d->cand_h, (size_t) (2 + 2 * kDraftCandCap) * sizeof(int), cudaHostAllocPortable),
           "draft cand_h");
        d->cand_vocab = n_vocab;
    }

    std::memset(d->h_meta, 0, 8 * sizeof(int));
    d->h_meta[0] = P;
    d->h_meta[1] = anchor;
    propose_base_launches(d, anchor_h, lm_f16, n_rows, proposals);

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

size_t bytes(const Drafter* d) { return d ? d->vram : 0; }

size_t local_context_bytes(const Drafter* d) {
    if (!d) return 0;
    const size_t KD = (size_t) d->KV * 128;
    size_t b = (size_t) d->C * 4;
    for (const auto& l : d->L)
        if (l.local) b += 2 * (size_t) l.cap * KD * (l.kc8 ? 1 : l.kc16 ? 2 : 4);
    return b;
}
void save_local_context(Drafter* d, uint8_t* out) {
    const size_t KD = (size_t) d->KV * 128;
    cu(cudaStreamSynchronize(d->s), "drafter local save");
    size_t at = 0;
    for (auto& l : d->L) {
        if (!l.local) continue;
        const size_t elem_b = l.kc8 ? 1 : l.kc16 ? 2 : 4;
        const size_t n = (size_t) l.cap * KD * elem_b;
        const void* kp = l.kc8 ? (const void*) l.kc8 : l.kc16 ? (const void*) l.kc16 : (const void*) l.kc;
        const void* vp = l.kc8 ? (const void*) l.vc8 : l.kc16 ? (const void*) l.vc16 : (const void*) l.vc;
        cu(cudaMemcpy(out + at, kp, n, cudaMemcpyDefault), "drafter local save");
        at += n;
        cu(cudaMemcpy(out + at, vp, n, cudaMemcpyDefault), "drafter local save");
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
        const size_t elem_b = l.kc8 ? 1 : l.kc16 ? 2 : 4;
        const size_t n = (size_t) l.cap * KD * elem_b;
        void* kp = l.kc8 ? (void*) l.kc8 : l.kc16 ? (void*) l.kc16 : (void*) l.kc;
        void* vp = l.kc8 ? (void*) l.vc8 : l.kc16 ? (void*) l.vc16 : (void*) l.vc;
        cu(cudaMemcpy(kp, in + at, n, cudaMemcpyDefault), "drafter local load");
        at += n;
        cu(cudaMemcpy(vp, in + at, n, cudaMemcpyDefault), "drafter local load");
        at += n;
    }
    cu(cudaMemcpy(d->f_rnn, in + at, (size_t) d->C * 4, cudaMemcpyDefault), "drafter local load");
}
void copy_local_device(Drafter* d, uint8_t* dev_buf, bool save) {
    if (!d || !dev_buf) return;
    const size_t KD = (size_t) d->KV * 128;
    size_t at = 0;
    for (auto& l : d->L) {
        if (!l.local) continue;
        const size_t elem_b = l.kc8 ? 1 : l.kc16 ? 2 : 4;
        const size_t n = (size_t) l.cap * KD * elem_b;
        void* kp = l.kc8 ? (void*) l.kc8 : l.kc16 ? (void*) l.kc16 : (void*) l.kc;
        void* vp = l.kc8 ? (void*) l.vc8 : l.kc16 ? (void*) l.vc16 : (void*) l.vc;
        if (save) {
            cu(cudaMemcpyAsync(dev_buf + at, kp, n, cudaMemcpyDeviceToDevice, d->s), "d2d local save k");
            at += n;
            cu(cudaMemcpyAsync(dev_buf + at, vp, n, cudaMemcpyDeviceToDevice, d->s), "d2d local save v");
            at += n;
        } else {
            cu(cudaMemcpyAsync(kp, dev_buf + at, n, cudaMemcpyDeviceToDevice, d->s), "d2d local load k");
            at += n;
            cu(cudaMemcpyAsync(vp, dev_buf + at, n, cudaMemcpyDeviceToDevice, d->s), "d2d local load v");
            at += n;
        }
    }
    if (save) cu(cudaMemcpyAsync(dev_buf + at, d->f_rnn, (size_t) d->C * 4, cudaMemcpyDeviceToDevice, d->s), "d2d f_rnn");
    else cu(cudaMemcpyAsync(d->f_rnn, dev_buf + at, (size_t) d->C * 4, cudaMemcpyDeviceToDevice, d->s), "d2d f_rnn");
}

size_t context_bytes(const Drafter* d, int P) {
    if (!d) return 0;
    const size_t KD = (size_t) d->KV * 128;
    size_t b = (size_t) d->C * 4;
    for (const auto& l : d->L) {
        const size_t elem_b = l.kc8 ? 1 : l.kc16 ? 2 : 4;
        b += 2 * (size_t) std::min(P, l.cap) * KD * elem_b;
    }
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
        const size_t elem_b = l.kc8 ? 1 : l.kc16 ? 2 : 4;
        const size_t n = (size_t) std::min(P, l.cap) * KD * elem_b;
        const size_t full_n = (size_t) l.cap * KD * elem_b;
        void* kp = l.kc8 ? (void*) l.kc8 : l.kc16 ? (void*) l.kc16 : (void*) l.kc;
        void* vp = l.kc8 ? (void*) l.vc8 : l.kc16 ? (void*) l.vc16 : (void*) l.vc;
        if (save && local_snap && l.local) {
            std::memcpy(host + at, local_snap + lat, n);
            at += n;
            lat += full_n;
            std::memcpy(host + at, local_snap + lat, n);
            at += n;
            lat += full_n;
        } else {
            one(kp, n);
            one(vp, n);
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

void set_calibration(Drafter* d, const float* fuse_w, int n_fuse, float s_base, float s_dflare, float s_mk) {
    if (!d) return;
    cu(cudaStreamSynchronize(d->s), "set_calibration sync");
    const int rows = (int) d->L.size() + 1;
    if (fuse_w && n_fuse == rows * d->taps) {
        std::vector<float> a((size_t) n_fuse);
        for (int r = 0; r < rows; ++r) {
            float m = -1e30f, sum = 0.0f;
            for (int t = 0; t < d->taps; ++t) m = std::max(m, fuse_w[r * d->taps + t]);
            for (int t = 0; t < d->taps; ++t) sum += (a[(size_t) r * d->taps + t] = std::exp(fuse_w[r * d->taps + t] - m));
            for (int t = 0; t < d->taps; ++t) a[(size_t) r * d->taps + t] /= sum;
        }
        cu(cudaMemcpy(d->alpha, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice), "cal alpha");
    }
    if (!d->orig_norm.empty()) {
        std::vector<float> tmp(d->orig_norm.size());
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = d->orig_norm[i] * s_base;
        cu(cudaMemcpy(d->norm, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice), "cal norm");
    }
    if (!d->orig_mk_dflare.empty()) {
        std::vector<float> tmp(d->orig_mk_dflare.size());
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = d->orig_mk_dflare[i] * s_dflare;
        cu(cudaMemcpy(d->mk_dflare, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice), "cal dflare");
    }
    if (d->fold_scale && !d->orig_fold_scale.empty()) {
        std::vector<float> tmp(d->orig_fold_scale.size());
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = d->orig_fold_scale[i] * s_mk;
        cu(cudaMemcpy(d->fold_scale, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice), "cal fold_scale");
    }
    if (d->fold_b && !d->orig_fold_b.empty()) {
        std::vector<uint16_t> tmp(d->orig_fold_b.size());
        for (size_t i = 0; i < tmp.size(); ++i) {
            const float v = __half2float(__ushort_as_half(d->orig_fold_b[i])) * s_mk;
            tmp[i] = __half_as_ushort(__float2half_rn(v));
        }
        cu(cudaMemcpy(d->fold_b, tmp.data(), tmp.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cal fold_b");
    }
}

}  // namespace ik2::draft
