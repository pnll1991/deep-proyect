// CPU ASan/UBSan test for src/ik2/ik2_cpu_deep.cpp (odd/even Q8_0 sub-blocks & NVFP4 + OpenMP down_rows).
#include "../src/ik2/ik2_cpu_deep.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#if !defined(_MSC_VER) && defined(IK2_HOST_AVX2)
namespace {

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

uint16_t f32_to_f16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = (int) ((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    const uint32_t e = (h >> 10) & 31u;
    const uint32_t m = h & 1023u;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = sign;
        } else {
            int sh = 0;
            uint32_t mm = m;
            while (!(mm & 1024u)) {
                mm <<= 1;
                ++sh;
            }
            u = sign | ((uint32_t) (113 - sh) << 23) | ((mm & 1023u) << 13);
        }
    } else if (e == 31) {
        u = sign | 0x7F800000u | (m << 13);
    } else {
        u = sign | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void run_q8_case(int C, int F, int K, int E, int nt) {
    // Tight allocations: ASan immediately catches any 1-block OOB read when C/32 or F/32 is odd!
    const size_t stride0 = (size_t) F * (C / 32) * 34;
    const size_t stride1 = (size_t) F * (C / 32) * 34;
    const size_t stride2 = (size_t) C * (F / 32) * 34;
    std::vector<uint8_t> raw0((size_t) E * stride0);
    std::vector<uint8_t> raw1((size_t) E * stride1);
    std::vector<uint8_t> raw2((size_t) E * stride2);

    auto fill_q8 = [&](std::vector<uint8_t>& buf, int rows, int cols, size_t stride, int salt) {
        const int n_sb = cols / 32;
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < rows; ++r) {
                for (int sb = 0; sb < n_sb; ++sb) {
                    uint8_t* q = buf.data() + (size_t) e * stride + ((size_t) r * n_sb + sb) * 34;
                    const float sc = 0.0625f * (float) (1 + ((e + r + sb + salt) % 5));
                    const uint16_t h = f32_to_f16_bits(sc);
                    std::memcpy(q, &h, 2);
                    for (int z = 0; z < 32; ++z) {
                        const int v = ((e * 17 + r * 7 + sb * 13 + z * 3 + salt) % 21) - 10;
                        q[2 + z] = (uint8_t) (int8_t) v;
                    }
                }
            }
        }
    };
    fill_q8(raw0, F, C, stride0, 1);
    fill_q8(raw1, F, C, stride1, 3);
    fill_q8(raw2, C, F, stride2, 5);

    std::vector<int> picks(K);
    for (int i = 0; i < K; ++i) picks[i] = (i * 2 + 1) % E;

    std::vector<float> input(C);
    for (int c = 0; c < C; ++c) input[c] = 0.1f * (float) ((c % 11) - 5);

    std::vector<float> gate_up((size_t) K * 2 * F, 0.0f);
    std::vector<uint16_t> hidden((size_t) K * F);
    for (size_t i = 0; i < hidden.size(); ++i)
        hidden[i] = f32_to_f16_bits(0.125f * (float) (((int) i % 9) - 4));
    std::vector<float> output((size_t) K * C, 0.0f);

    const uint8_t* parts[3] = {raw0.data(), raw1.data(), raw2.data()};
    const size_t strides[3] = {stride0, stride1, stride2};
    ik2::cpu::TransferBuffers bufs{picks.data(), input.data(), gate_up.data(), output.data(), hidden.data()};

    auto layer = ik2::cpu::pack_layer(C, F, K, E, parts, strides, nt, true, bufs);
    ik2::cpu::gate_up_rows(layer.get());
    ik2::cpu::down_rows(layer.get());

    auto ref_dot_q8 = [&](const uint8_t* base, size_t stride, int expert, int row, int cols, const float* x) {
        const int n_sb = cols / 32;
        float acc = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* q = base + (size_t) expert * stride + ((size_t) row * n_sb + sb) * 34;
            uint16_t h = 0;
            std::memcpy(&h, q, 2);
            const float d = f16_bits_to_f32(h);
            float sub = 0.0f;
            for (int z = 0; z < 32; ++z) sub += (float) (int8_t) q[2 + z] * x[sb * 32 + z];
            acc += sub * d;
        }
        return acc;
    };

    for (int pick = 0; pick < K; ++pick) {
        const int ex = picks[pick];
        for (int part = 0; part < 2; ++part) {
            const uint8_t* base = part == 0 ? raw0.data() : raw1.data();
            const size_t st = part == 0 ? stride0 : stride1;
            for (int r = 0; r < F; ++r) {
                const float want = ref_dot_q8(base, st, ex, r, C, input.data());
                const float got = gate_up[((size_t) pick * 2 + part) * F + r];
                require(std::fabs(got - want) <= 1e-3f, "Q8 gate_up_rows numerical mismatch");
            }
        }
        std::vector<float> h32(F);
        for (int j = 0; j < F; ++j) h32[j] = f16_bits_to_f32(hidden[(size_t) pick * F + j]);
        for (int r = 0; r < C; ++r) {
            const float want = ref_dot_q8(raw2.data(), stride2, ex, r, F, h32.data());
            const float got = output[(size_t) pick * C + r];
            require(std::fabs(got - want) <= 1e-3f, "Q8 down_rows numerical mismatch");
        }
    }
}

void run_nvfp4_case(int C, int F, int K, int E, int nt) {
    const size_t stride0 = (size_t) F * (C / 64) * 36;
    const size_t stride1 = (size_t) F * (C / 64) * 36;
    const size_t stride2 = (size_t) C * (F / 64) * 36;
    std::vector<uint8_t> raw0((size_t) E * stride0, 0);
    std::vector<uint8_t> raw1((size_t) E * stride1, 0);
    std::vector<uint8_t> raw2((size_t) E * stride2, 0);

    auto fill_fp4 = [&](std::vector<uint8_t>& buf, int rows, int cols, size_t stride, int salt) {
        const size_t rb = (size_t) (cols / 64) * 36;
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < rows; ++r) {
                for (int g = 0; g < cols / 64; ++g) {
                    uint8_t* q = buf.data() + (size_t) e * stride + (size_t) r * rb + (size_t) g * 36;
                    for (int s = 0; s < 4; ++s) q[s] = (uint8_t) (0x38 + ((e + r + g + s + salt) % 4));
                    for (int b = 4; b < 36; ++b) {
                        const uint8_t lo = (uint8_t) ((e + r + b + salt) & 15);
                        const uint8_t hi = (uint8_t) ((e * 3 + r + b + salt) & 15);
                        q[b] = (uint8_t) (lo | (hi << 4));
                    }
                }
            }
        }
    };
    fill_fp4(raw0, F, C, stride0, 0);
    fill_fp4(raw1, F, C, stride1, 2);
    fill_fp4(raw2, C, F, stride2, 4);

    std::vector<int> picks(K);
    for (int i = 0; i < K; ++i) picks[i] = i % E;
    std::vector<float> input(C, 0.25f);
    std::vector<float> gate_up((size_t) K * 2 * F, 0.0f);
    std::vector<uint16_t> hidden((size_t) K * F, f32_to_f16_bits(0.5f));
    std::vector<float> output((size_t) K * C, 0.0f);

    const uint8_t* parts[3] = {raw0.data(), raw1.data(), raw2.data()};
    const size_t strides[3] = {stride0, stride1, stride2};
    ik2::cpu::TransferBuffers bufs{picks.data(), input.data(), gate_up.data(), output.data(), hidden.data()};

    auto layer = ik2::cpu::pack_layer(C, F, K, E, parts, strides, nt, false, bufs);
    ik2::cpu::gate_up_rows(layer.get());
    ik2::cpu::down_rows(layer.get());

    for (float v : gate_up) require(std::isfinite(v), "NVFP4 gate_up non-finite");
    for (float v : output) require(std::isfinite(v), "NVFP4 down_rows non-finite");
}

}  // namespace
#endif

int main() {
    try {
#if !defined(_MSC_VER) && defined(IK2_HOST_AVX2)
        // Odd n_sb: C = 96 -> n_sb = 3 (odd!), F = 160 -> n_sb = 5 (odd!)
        run_q8_case(96, 160, 4, 5, 3);
        // Single sub-block edge case: C = 32 -> n_sb = 1 (odd!), F = 32 -> n_sb = 1 (odd!)
        run_q8_case(32, 32, 2, 3, 2);
        // Even n_sb: C = 128 -> n_sb = 4, F = 64 -> n_sb = 2
        run_q8_case(128, 64, 2, 3, 2);
        // NVFP4 + OpenMP FP16->FP32 conversion
        run_nvfp4_case(64, 128, 3, 4, 2);
        std::puts("ik2_cpu_deep_test: odd/even Q8_0 and NVFP4 GEMV OK");
#else
        std::puts("ik2_cpu_deep_test: skipped (non-AVX2/MSVC target)");
#endif
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
