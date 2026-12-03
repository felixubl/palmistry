#pragma once
// Standalone C++17 + ARM64 NEON (and optional Apple AMX via -DUSE_ACCELERATE)
// inference engine for palmistry flop equity neural networks (.pmw format).
//
// Features:
//   - Loads any .pmw model from 1.5 KB nano models to 40 MB XL champions
//   - Supports fp32, fp16, and per-row symmetric int8 weight files
//   - Built-in S_4 x Z_2 canonicalization guaranteeing exact suit invariance,
//     exact Hero/Villain antisymmetry eq(H,V,B) + eq(V,H,B) == 1.0, and exact 0.5
//     on suit-isomorphic chops
//   - Pure portable ARM64 NEON: contiguous 4-wide panel-packed B=8 SoA microkernel
//     (zero strided weight loads, fp16 weight storage -> fp32 FMA accumulation)
//   - Optional Apple Silicon AMX backend (-DUSE_ACCELERATE -framework Accelerate):
//     B=256 row-major cblas_sgemm tapping the dedicated AMX matrix coprocessor

#include "features.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define PALMISTRY_ML_NEON 1
#else
#define PALMISTRY_ML_NEON 0
#endif

#ifdef USE_ACCELERATE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

namespace palmistry_ml {

enum class ModelMode : uint32_t {
    RAW        = 0,
    COMPACT    = 1,
    COMPACT_T1 = 2,
    STATIC     = 3,
    FULL       = 4,
    CARDS      = 5,
    MICRO44_T1 = 6,
};

struct PMWHeader {
    char magic[4];
    uint32_t mode;
    uint32_t quant;      // 0=fp32, 1=fp16, 2=int8_per_row
    uint32_t d_in;
    uint32_t width;
    uint32_t depth;
    uint32_t hidden;
    uint32_t has_cards;
    uint32_t shifted;
    uint32_t reserved;
};

static inline float fp16_to_f32(uint16_t h) {
#if PALMISTRY_ML_NEON && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 x;
    std::memcpy(&x, &h, 2);
    return float(x);
#else
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            exp = 1;
            while (!(mant & 0x0400u)) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            out = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
#endif
}

#if PALMISTRY_ML_NEON
static inline float32x4_t fast_exp_f32x4(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(80.0f)), vdupq_n_f32(-80.0f));
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo  = vdupq_n_f32(-2.12194440e-4f);

    float32x4_t fx = vrndnq_f32(vmulq_f32(x, inv_ln2));
    int32x4_t n = vcvtq_s32_f32(fx);
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);

    float32x4_t p = vdupq_n_f32(0.0083333333f);
    p = vfmaq_f32(vdupq_n_f32(0.0416666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.1666666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),          p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),          p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),          p, r);

    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

static inline float32x4_t fast_silu_f32x4(float32x4_t x) {
    float32x4_t emx = fast_exp_f32x4(vnegq_f32(x));
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), emx));
}
#endif

// Pack row-major [out_dim, in_dim] into sequential 4-row panels [ceil(out/4)][in_dim][4]
static inline std::vector<float> pack_panel4_f32(const std::vector<float>& m, int out_dim, int in_dim) {
    int np = (out_dim + 3) / 4;
    std::vector<float> p(size_t(np) * size_t(in_dim) * 4, 0.0f);
    for (int g = 0; g < np; ++g) {
        int o0 = g * 4;
        float* dst = p.data() + size_t(g) * size_t(in_dim) * 4;
        for (int i = 0; i < in_dim; ++i) {
            for (int r = 0; r < 4; ++r) {
                int o = o0 + r;
                dst[i * 4 + r] = (o < out_dim) ? m[size_t(o) * in_dim + i] : 0.0f;
            }
        }
    }
    return p;
}

// Contiguous 4-wide panel-packed B=8 GEMM (100% sequential L1 streaming!)
static inline void gemm_8_panel4(const float* __restrict__ X,
                                 const float* __restrict__ Wp,
                                 float* __restrict__ Y,
                                 int in_dim, int out_dim,
                                 const float* __restrict__ bias,
                                 bool add_to_y) {
#if PALMISTRY_ML_NEON
    int np = (out_dim + 3) / 4;
    for (int g = 0; g < np; ++g) {
        int o = g * 4;
        float32x4_t a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;
        if (add_to_y) {
            a0_lo = vld1q_f32(Y + (o + 0) * 8 + 0); a0_hi = vld1q_f32(Y + (o + 0) * 8 + 4);
            a1_lo = (o + 1 < out_dim) ? vld1q_f32(Y + (o + 1) * 8 + 0) : vdupq_n_f32(0.0f);
            a1_hi = (o + 1 < out_dim) ? vld1q_f32(Y + (o + 1) * 8 + 4) : vdupq_n_f32(0.0f);
            a2_lo = (o + 2 < out_dim) ? vld1q_f32(Y + (o + 2) * 8 + 0) : vdupq_n_f32(0.0f);
            a2_hi = (o + 2 < out_dim) ? vld1q_f32(Y + (o + 2) * 8 + 4) : vdupq_n_f32(0.0f);
            a3_lo = (o + 3 < out_dim) ? vld1q_f32(Y + (o + 3) * 8 + 0) : vdupq_n_f32(0.0f);
            a3_hi = (o + 3 < out_dim) ? vld1q_f32(Y + (o + 3) * 8 + 4) : vdupq_n_f32(0.0f);
        } else if (bias) {
            a0_lo = a0_hi = vdupq_n_f32(bias[o + 0]);
            a1_lo = a1_hi = vdupq_n_f32((o + 1 < out_dim) ? bias[o + 1] : 0.0f);
            a2_lo = a2_hi = vdupq_n_f32((o + 2 < out_dim) ? bias[o + 2] : 0.0f);
            a3_lo = a3_hi = vdupq_n_f32((o + 3 < out_dim) ? bias[o + 3] : 0.0f);
        } else {
            a0_lo = a0_hi = a1_lo = a1_hi = a2_lo = a2_hi = a3_lo = a3_hi = vdupq_n_f32(0.0f);
        }
        const float* wp = Wp + size_t(g) * size_t(in_dim) * 4;
        const float* xp = X;
        int i = 0;
        for (; i + 1 < in_dim; i += 2) {
            float32x4_t x0l = vld1q_f32(xp + 0),  x0h = vld1q_f32(xp + 4);
            float32x4_t w0  = vld1q_f32(wp + 0);
            float32x4_t x1l = vld1q_f32(xp + 8),  x1h = vld1q_f32(xp + 12);
            float32x4_t w1  = vld1q_f32(wp + 4);
            xp += 16; wp += 8;
            a0_lo = vfmaq_laneq_f32(a0_lo, x0l, w0, 0); a0_hi = vfmaq_laneq_f32(a0_hi, x0h, w0, 0);
            a1_lo = vfmaq_laneq_f32(a1_lo, x0l, w0, 1); a1_hi = vfmaq_laneq_f32(a1_hi, x0h, w0, 1);
            a2_lo = vfmaq_laneq_f32(a2_lo, x0l, w0, 2); a2_hi = vfmaq_laneq_f32(a2_hi, x0h, w0, 2);
            a3_lo = vfmaq_laneq_f32(a3_lo, x0l, w0, 3); a3_hi = vfmaq_laneq_f32(a3_hi, x0h, w0, 3);
            a0_lo = vfmaq_laneq_f32(a0_lo, x1l, w1, 0); a0_hi = vfmaq_laneq_f32(a0_hi, x1h, w1, 0);
            a1_lo = vfmaq_laneq_f32(a1_lo, x1l, w1, 1); a1_hi = vfmaq_laneq_f32(a1_hi, x1h, w1, 1);
            a2_lo = vfmaq_laneq_f32(a2_lo, x1l, w1, 2); a2_hi = vfmaq_laneq_f32(a2_hi, x1h, w1, 2);
            a3_lo = vfmaq_laneq_f32(a3_lo, x1l, w1, 3); a3_hi = vfmaq_laneq_f32(a3_hi, x1h, w1, 3);
        }
        if (i < in_dim) {
            float32x4_t x0l = vld1q_f32(xp + 0), x0h = vld1q_f32(xp + 4);
            float32x4_t w0  = vld1q_f32(wp + 0);
            a0_lo = vfmaq_laneq_f32(a0_lo, x0l, w0, 0); a0_hi = vfmaq_laneq_f32(a0_hi, x0h, w0, 0);
            a1_lo = vfmaq_laneq_f32(a1_lo, x0l, w0, 1); a1_hi = vfmaq_laneq_f32(a1_hi, x0h, w0, 1);
            a2_lo = vfmaq_laneq_f32(a2_lo, x0l, w0, 2); a2_hi = vfmaq_laneq_f32(a2_hi, x0h, w0, 2);
            a3_lo = vfmaq_laneq_f32(a3_lo, x0l, w0, 3); a3_hi = vfmaq_laneq_f32(a3_hi, x0h, w0, 3);
        }
        vst1q_f32(Y + (o + 0) * 8 + 0, a0_lo); vst1q_f32(Y + (o + 0) * 8 + 4, a0_hi);
        if (o + 1 < out_dim) { vst1q_f32(Y + (o + 1) * 8 + 0, a1_lo); vst1q_f32(Y + (o + 1) * 8 + 4, a1_hi); }
        if (o + 2 < out_dim) { vst1q_f32(Y + (o + 2) * 8 + 0, a2_lo); vst1q_f32(Y + (o + 2) * 8 + 4, a2_hi); }
        if (o + 3 < out_dim) { vst1q_f32(Y + (o + 3) * 8 + 0, a3_lo); vst1q_f32(Y + (o + 3) * 8 + 4, a3_hi); }
    }
#else
    int np = (out_dim + 3) / 4;
    for (int g = 0; g < np; ++g) {
        const float* wp = Wp + size_t(g) * size_t(in_dim) * 4;
        for (int r = 0; r < 4 && g * 4 + r < out_dim; ++r) {
            int o = g * 4 + r;
            float acc[8];
            if (add_to_y) std::memcpy(acc, Y + o * 8, 32);
            else { float b = bias ? bias[o] : 0.0f; for (int k = 0; k < 8; ++k) acc[k] = b; }
            for (int i = 0; i < in_dim; ++i) {
                float w = wp[i * 4 + r];
                for (int k = 0; k < 8; ++k) acc[k] += X[i * 8 + k] * w;
            }
            std::memcpy(Y + o * 8, acc, 32);
        }
    }
#endif
}

struct BlockWeights {
    std::vector<float> norm_w;
    std::vector<float> w_gu_rm;  // row-major [2*H, W] (for AMX cblas_sgemm)
    std::vector<float> w_dn_rm;  // row-major [W, H]   (for AMX cblas_sgemm)
    std::vector<float> w_gu_p4;  // panel-4 packed     (for pure NEON)
    std::vector<float> w_dn_p4;  // panel-4 packed     (for pure NEON)
};

class FlopEquityModel {
public:
    PMWHeader hdr{};
    size_t file_bytes = 0;
    std::vector<uint16_t> micro44_idx;
    std::vector<float> card_table; // [364][W]
    std::vector<float> stem_w_rm;  // row-major [W, d_in]
    std::vector<float> stem_w_p4;  // panel-4 packed
    std::vector<float> stem_b;     // [W]
    std::vector<BlockWeights> blocks;
    std::vector<float> final_norm_w;
    std::vector<float> head_w;
    std::vector<float> head_fn_w;  // pre-multiplied final_norm_w * head_w
    float head_b = 0.0f;

    static bool read_matrix_as_f32(FILE* f, int rows, int cols, uint32_t quant, std::vector<float>& out) {
        size_t n = size_t(rows) * size_t(cols);
        out.resize(n);
        if (quant == 0) {
            return std::fread(out.data(), sizeof(float), n, f) == n;
        } else if (quant == 1) {
            std::vector<uint16_t> tmp(n);
            if (std::fread(tmp.data(), sizeof(uint16_t), n, f) != n) return false;
            for (size_t i = 0; i < n; ++i) out[i] = fp16_to_f32(tmp[i]);
            return true;
        } else if (quant == 2) {
            std::vector<uint16_t> sc16(rows);
            std::vector<int8_t> q(n);
            if (std::fread(sc16.data(), sizeof(uint16_t), rows, f) != size_t(rows)) return false;
            if (std::fread(q.data(), sizeof(int8_t), n, f) != n) return false;
            for (int r = 0; r < rows; ++r) {
                float sc = fp16_to_f32(sc16[r]);
                for (int c = 0; c < cols; ++c) out[size_t(r) * cols + c] = float(q[size_t(r) * cols + c]) * sc;
            }
            return true;
        }
        return false;
    }

    bool load(const std::string& path, bool /*unused*/ = true) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        std::fseek(f, 0, SEEK_END);
        file_bytes = size_t(std::ftell(f));
        std::fseek(f, 0, SEEK_SET);

        if (std::fread(&hdr, sizeof(PMWHeader), 1, f) != 1 || std::memcmp(hdr.magic, "PMW1", 4) != 0) {
            std::fclose(f);
            return false;
        }
        int W = int(hdr.width), L = int(hdr.depth), H = int(hdr.hidden), D = int(hdr.d_in);
        if (hdr.mode == uint32_t(ModelMode::MICRO44_T1)) {
            micro44_idx.resize(D);
            if (std::fread(micro44_idx.data(), sizeof(uint16_t), D, f) != size_t(D)) { std::fclose(f); return false; }
        }
        if (hdr.has_cards) {
            if (!read_matrix_as_f32(f, 364, W, hdr.quant, card_table)) { std::fclose(f); return false; }
        }
        if (D > 0) {
            if (!read_matrix_as_f32(f, W, D, hdr.quant, stem_w_rm)) { std::fclose(f); return false; }
            stem_w_p4 = pack_panel4_f32(stem_w_rm, W, D);
        }
        stem_b.resize(W);
        if (std::fread(stem_b.data(), sizeof(float), W, f) != size_t(W)) { std::fclose(f); return false; }

        blocks.resize(L);
        for (int l = 0; l < L; ++l) {
            blocks[l].norm_w.resize(W);
            if (std::fread(blocks[l].norm_w.data(), sizeof(float), W, f) != size_t(W)) { std::fclose(f); return false; }
            if (!read_matrix_as_f32(f, 2 * H, W, hdr.quant, blocks[l].w_gu_rm)) { std::fclose(f); return false; }
            if (!read_matrix_as_f32(f, W, H, hdr.quant, blocks[l].w_dn_rm)) { std::fclose(f); return false; }
            blocks[l].w_gu_p4 = pack_panel4_f32(blocks[l].w_gu_rm, 2 * H, W);
            blocks[l].w_dn_p4 = pack_panel4_f32(blocks[l].w_dn_rm, W, H);
        }
        final_norm_w.resize(W);
        head_w.resize(W);
        if (std::fread(final_norm_w.data(), sizeof(float), W, f) != size_t(W) ||
            std::fread(head_w.data(), sizeof(float), W, f) != size_t(W) ||
            std::fread(&head_b, sizeof(float), 1, f) != 1) {
            std::fclose(f);
            return false;
        }
        std::fclose(f);
        head_fn_w.resize(W);
        for (int w = 0; w < W; ++w) head_fn_w[w] = final_norm_w[w] * head_w[w];
        return true;
    }

    struct Workspace {
        std::vector<float> x_buf;
        std::vector<float> h;
        std::vector<float> hn;
        std::vector<float> gu;
        std::vector<float> act;
        void ensure(int B, int d_in, int W, int H) {
            if (int(x_buf.size()) < d_in * B) x_buf.resize(size_t(d_in) * B);
            if (int(h.size()) < W * B) h.resize(size_t(W) * B);
            if (int(hn.size()) < W * B) hn.resize(size_t(W) * B);
            if (int(gu.size()) < 2 * H * B) gu.resize(size_t(2 * H) * B);
            if (int(act.size()) < H * B) act.resize(size_t(H) * B);
        }
    };

    inline void extract_one(const uint8_t c[7], uint8_t flg, float* dst) const {
        float tmp[DIM_FULL];
        switch (ModelMode(hdr.mode)) {
            case ModelMode::RAW:
                extract_static(c, flg, dst, nullptr, nullptr); break;
            case ModelMode::COMPACT:
                extract_static(c, flg, nullptr, dst, nullptr); break;
            case ModelMode::COMPACT_T1:
                extract_static(c, flg, nullptr, dst, nullptr);
                extract_turn1(c, dst + DIM_COMPACT); break;
            case ModelMode::MICRO44_T1:
                extract_static(c, flg, nullptr, tmp, nullptr);
                extract_turn1(c, tmp + DIM_COMPACT);
                for (uint32_t i = 0; i < hdr.d_in; ++i) dst[i] = tmp[micro44_idx[i]];
                break;
            case ModelMode::STATIC:
                extract_static(c, flg, nullptr, nullptr, dst); break;
            case ModelMode::FULL:
                extract_static(c, flg, nullptr, nullptr, dst);
                extract_turn1(c, dst + DIM_STATIC); break;
            default: break;
        }
    }

    // Pure portable ARM64 NEON B=8 path (panel-packed sequential streaming)
    inline void forward_canon_8_neon(const uint8_t c_canon[8][7], const uint8_t flags[8],
                                     float out_eq[8], Workspace& ws) const {
        const int W = int(hdr.width), L = int(hdr.depth), H = int(hdr.hidden), D = int(hdr.d_in);
        ws.ensure(8, std::max(D, 1), W, H);

        if (D > 0) {
            float tmp[DIM_FULL];
            for (int b = 0; b < 8; ++b) {
                extract_one(c_canon[b], flags[b], tmp);
                for (int i = 0; i < D; ++i) ws.x_buf[i * 8 + b] = tmp[i];
            }
            gemm_8_panel4(ws.x_buf.data(), stem_w_p4.data(), ws.h.data(), D, W, stem_b.data(), false);
        } else {
            for (int w = 0; w < W; ++w) {
                float b = stem_b[w];
                for (int k = 0; k < 8; ++k) ws.h[w * 8 + k] = b;
            }
        }
        if (hdr.has_cards) {
            for (int b = 0; b < 8; ++b) {
                const float* t0 = &card_table[(0 * 52 + c_canon[b][0]) * W];
                const float* t1 = &card_table[(1 * 52 + c_canon[b][1]) * W];
                const float* t2 = &card_table[(2 * 52 + c_canon[b][2]) * W];
                const float* t3 = &card_table[(3 * 52 + c_canon[b][3]) * W];
                const float* t4 = &card_table[(4 * 52 + c_canon[b][4]) * W];
                const float* t5 = &card_table[(5 * 52 + c_canon[b][5]) * W];
                const float* t6 = &card_table[(6 * 52 + c_canon[b][6]) * W];
                for (int w = 0; w < W; ++w)
                    ws.h[w * 8 + b] += t0[w] + t1[w] + t2[w] + t3[w] + t4[w] + t5[w] + t6[w];
            }
        }

        const float inv_W = 1.0f / float(W);
        for (int l = 0; l < L; ++l) {
#if PALMISTRY_ML_NEON
            float32x4_t sq_lo = vdupq_n_f32(0.0f), sq_hi = vdupq_n_f32(0.0f);
            for (int w = 0; w < W; ++w) {
                float32x4_t vlo = vld1q_f32(ws.h.data() + w * 8 + 0);
                float32x4_t vhi = vld1q_f32(ws.h.data() + w * 8 + 4);
                sq_lo = vfmaq_f32(sq_lo, vlo, vlo);
                sq_hi = vfmaq_f32(sq_hi, vhi, vhi);
            }
            float32x4_t m_lo = vfmaq_n_f32(vdupq_n_f32(1e-6f), sq_lo, inv_W);
            float32x4_t m_hi = vfmaq_n_f32(vdupq_n_f32(1e-6f), sq_hi, inv_W);
            float32x4_t r_lo = vrsqrteq_f32(m_lo);
            r_lo = vmulq_f32(r_lo, vrsqrtsq_f32(vmulq_f32(m_lo, r_lo), r_lo));
            r_lo = vmulq_f32(r_lo, vrsqrtsq_f32(vmulq_f32(m_lo, r_lo), r_lo));
            float32x4_t r_hi = vrsqrteq_f32(m_hi);
            r_hi = vmulq_f32(r_hi, vrsqrtsq_f32(vmulq_f32(m_hi, r_hi), r_hi));
            r_hi = vmulq_f32(r_hi, vrsqrtsq_f32(vmulq_f32(m_hi, r_hi), r_hi));
            const float* nw = blocks[l].norm_w.data();
            for (int w = 0; w < W; ++w) {
                float32x4_t gw = vdupq_n_f32(nw[w]);
                vst1q_f32(ws.hn.data() + w * 8 + 0, vmulq_f32(vmulq_f32(vld1q_f32(ws.h.data() + w * 8 + 0), r_lo), gw));
                vst1q_f32(ws.hn.data() + w * 8 + 4, vmulq_f32(vmulq_f32(vld1q_f32(ws.h.data() + w * 8 + 4), r_hi), gw));
            }
#else
            float rms[8] = {};
            for (int w = 0; w < W; ++w)
                for (int k = 0; k < 8; ++k) rms[k] += ws.h[w * 8 + k] * ws.h[w * 8 + k];
            for (int k = 0; k < 8; ++k) rms[k] = 1.0f / std::sqrt(rms[k] * inv_W + 1e-6f);
            for (int w = 0; w < W; ++w)
                for (int k = 0; k < 8; ++k) ws.hn[w * 8 + k] = ws.h[w * 8 + k] * rms[k] * blocks[l].norm_w[w];
#endif
            gemm_8_panel4(ws.hn.data(), blocks[l].w_gu_p4.data(), ws.gu.data(), W, 2 * H, nullptr, false);
#if PALMISTRY_ML_NEON
            for (int j = 0; j < H; ++j) {
                float32x4_t ulo = vld1q_f32(ws.gu.data() + j * 8 + 0);
                float32x4_t uhi = vld1q_f32(ws.gu.data() + j * 8 + 4);
                float32x4_t vlo = vld1q_f32(ws.gu.data() + (H + j) * 8 + 0);
                float32x4_t vhi = vld1q_f32(ws.gu.data() + (H + j) * 8 + 4);
                vst1q_f32(ws.act.data() + j * 8 + 0, vmulq_f32(fast_silu_f32x4(ulo), vlo));
                vst1q_f32(ws.act.data() + j * 8 + 4, vmulq_f32(fast_silu_f32x4(uhi), vhi));
            }
#else
            for (int j = 0; j < H; ++j)
                for (int k = 0; k < 8; ++k) {
                    float u = ws.gu[j * 8 + k], v = ws.gu[(H + j) * 8 + k];
                    ws.act[j * 8 + k] = (u / (1.0f + std::exp(-u))) * v;
                }
#endif
            gemm_8_panel4(ws.act.data(), blocks[l].w_dn_p4.data(), ws.h.data(), H, W, nullptr, true);
        }

        float sq[8] = {}, dots[8] = {};
        for (int w = 0; w < W; ++w) {
            float fw = head_fn_w[w];
            for (int k = 0; k < 8; ++k) {
                float v = ws.h[w * 8 + k];
                sq[k] += v * v;
                dots[k] += v * fw;
            }
        }
        for (int k = 0; k < 8; ++k) {
            float z = dots[k] / std::sqrt(sq[k] * inv_W + 1e-6f) + head_b;
            float s = 1.0f / (1.0f + std::exp(-z));
            float eq = hdr.shifted ? (1.04f * s - 0.02f) : s;
            eq = std::min(1.0f, std::max(0.0f, eq));
            if (flags[k] & 2) eq = 0.5f;
            out_eq[k] = eq;
        }
    }

#ifdef USE_ACCELERATE
    // High-throughput Apple AMX matrix-coprocessor batched path (B up to 256)
    inline void forward_canon_amx(const uint8_t* c_canon_7, const uint8_t* flags,
                                  float* out_eq, int B, Workspace& ws) const {
        const int W = int(hdr.width), L = int(hdr.depth), H = int(hdr.hidden), D = int(hdr.d_in);
        ws.ensure(B, std::max(D, 1), W, H);

        if (D > 0) {
            for (int b = 0; b < B; ++b) {
                extract_one(c_canon_7 + b * 7, flags ? flags[b] : 0, ws.x_buf.data() + b * D);
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        B, W, D, 1.0f, ws.x_buf.data(), D, stem_w_rm.data(), D, 0.0f, ws.h.data(), W);
            for (int b = 0; b < B; ++b) {
                float* row = ws.h.data() + b * W;
                int w = 0;
                for (; w + 3 < W; w += 4)
                    vst1q_f32(row + w, vaddq_f32(vld1q_f32(row + w), vld1q_f32(stem_b.data() + w)));
                for (; w < W; ++w) row[w] += stem_b[w];
            }
        } else {
            for (int b = 0; b < B; ++b)
                std::memcpy(ws.h.data() + b * W, stem_b.data(), size_t(W) * sizeof(float));
        }

        if (hdr.has_cards) {
            for (int b = 0; b < B; ++b) {
                const uint8_t* c = c_canon_7 + b * 7;
                float* row = ws.h.data() + b * W;
                const float* t0 = &card_table[(0 * 52 + c[0]) * W];
                const float* t1 = &card_table[(1 * 52 + c[1]) * W];
                const float* t2 = &card_table[(2 * 52 + c[2]) * W];
                const float* t3 = &card_table[(3 * 52 + c[3]) * W];
                const float* t4 = &card_table[(4 * 52 + c[4]) * W];
                const float* t5 = &card_table[(5 * 52 + c[5]) * W];
                const float* t6 = &card_table[(6 * 52 + c[6]) * W];
                int w = 0;
                for (; w + 3 < W; w += 4) {
                    float32x4_t s = vld1q_f32(row + w);
                    s = vaddq_f32(s, vaddq_f32(vld1q_f32(t0 + w), vld1q_f32(t1 + w)));
                    s = vaddq_f32(s, vaddq_f32(vld1q_f32(t2 + w), vld1q_f32(t3 + w)));
                    s = vaddq_f32(s, vaddq_f32(vld1q_f32(t4 + w), vld1q_f32(t5 + w)));
                    s = vaddq_f32(s, vld1q_f32(t6 + w));
                    vst1q_f32(row + w, s);
                }
                for (; w < W; ++w) row[w] += t0[w] + t1[w] + t2[w] + t3[w] + t4[w] + t5[w] + t6[w];
            }
        }

        const float inv_W = 1.0f / float(W);
        for (int l = 0; l < L; ++l) {
            const float* nw = blocks[l].norm_w.data();
            for (int b = 0; b < B; ++b) {
                const float* src = ws.h.data() + b * W;
                float* dst = ws.hn.data() + b * W;
                float32x4_t sqv = vdupq_n_f32(0.0f);
                int w = 0;
                for (; w + 3 < W; w += 4) {
                    float32x4_t v = vld1q_f32(src + w);
                    sqv = vfmaq_f32(sqv, v, v);
                }
                float sq = vaddvq_f32(sqv);
                for (; w < W; ++w) sq += src[w] * src[w];
                float32x4_t rinv = vdupq_n_f32(1.0f / std::sqrt(sq * inv_W + 1e-6f));
                w = 0;
                for (; w + 3 < W; w += 4)
                    vst1q_f32(dst + w, vmulq_f32(vmulq_f32(vld1q_f32(src + w), rinv), vld1q_f32(nw + w)));
                for (; w < W; ++w) dst[w] = src[w] * (1.0f / std::sqrt(sq * inv_W + 1e-6f)) * nw[w];
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        B, 2 * H, W, 1.0f, ws.hn.data(), W, blocks[l].w_gu_rm.data(), W, 0.0f, ws.gu.data(), 2 * H);
            for (int b = 0; b < B; ++b) {
                const float* u = ws.gu.data() + b * (2 * H);
                const float* v = u + H;
                float* a = ws.act.data() + b * H;
                int j = 0;
                for (; j + 3 < H; j += 4)
                    vst1q_f32(a + j, vmulq_f32(fast_silu_f32x4(vld1q_f32(u + j)), vld1q_f32(v + j)));
                for (; j < H; ++j) a[j] = (u[j] / (1.0f + std::exp(-u[j]))) * v[j];
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        B, W, H, 1.0f, ws.act.data(), H, blocks[l].w_dn_rm.data(), H, 1.0f, ws.h.data(), W);
        }

        for (int b = 0; b < B; ++b) {
            const float* src = ws.h.data() + b * W;
            float32x4_t sqv = vdupq_n_f32(0.0f), dv = vdupq_n_f32(0.0f);
            int w = 0;
            for (; w + 3 < W; w += 4) {
                float32x4_t v = vld1q_f32(src + w);
                sqv = vfmaq_f32(sqv, v, v);
                dv  = vfmaq_f32(dv, v, vld1q_f32(head_fn_w.data() + w));
            }
            float sq = vaddvq_f32(sqv), dot = vaddvq_f32(dv);
            for (; w < W; ++w) { sq += src[w] * src[w]; dot += src[w] * head_fn_w[w]; }
            float z = dot / std::sqrt(sq * inv_W + 1e-6f) + head_b;
            float s = 1.0f / (1.0f + std::exp(-z));
            float eq = hdr.shifted ? (1.04f * s - 0.02f) : s;
            eq = std::min(1.0f, std::max(0.0f, eq));
            if (flags && (flags[b] & 2)) eq = 0.5f;
            out_eq[b] = eq;
        }
    }
#endif

    void predict_batch_raw(const uint8_t* raw_cards_7, float* out_eq, size_t n, Workspace& ws) const {
#ifdef USE_ACCELERATE
        const int CH = (hdr.d_in <= 128 && hdr.width <= 96) ? 128 : 64;
        uint8_t canon[128 * 7];
        uint8_t flags[128];
        bool flipped[128];
        for (size_t i = 0; i < n; i += size_t(CH)) {
            int B = int(std::min<size_t>(size_t(CH), n - i));
            for (int b = 0; b < B; ++b)
                canonicalize_infer(raw_cards_7 + (i + b) * 7, canon + b * 7, flipped[b], flags[b]);
            forward_canon_amx(canon, flags, out_eq + i, B, ws);
            for (int b = 0; b < B; ++b)
                if (flipped[b]) out_eq[i + b] = 1.0f - out_eq[i + b];
        }
#else
        uint8_t canon[8][7];
        uint8_t flags[8];
        bool flipped[8];
        float eq8[8];
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            for (int b = 0; b < 8; ++b)
                canonicalize_infer(raw_cards_7 + (i + b) * 7, canon[b], flipped[b], flags[b]);
            forward_canon_8_neon(canon, flags, eq8, ws);
            for (int b = 0; b < 8; ++b) out_eq[i + b] = flipped[b] ? (1.0f - eq8[b]) : eq8[b];
        }
        if (i < n) {
            size_t rem = n - i;
            for (size_t b = 0; b < 8; ++b) {
                size_t src = (b < rem) ? (i + b) : (n - 1);
                canonicalize_infer(raw_cards_7 + src * 7, canon[b], flipped[b], flags[b]);
            }
            forward_canon_8_neon(canon, flags, eq8, ws);
            for (size_t b = 0; b < rem; ++b) out_eq[i + b] = flipped[b] ? (1.0f - eq8[b]) : eq8[b];
        }
#endif
    }

    void predict_batch_canon(const uint8_t* canon_cards_7, const uint8_t* flags_in,
                             float* out_eq, size_t n, Workspace& ws) const {
#ifdef USE_ACCELERATE
        const int CH = (hdr.d_in <= 128 && hdr.width <= 96) ? 128 : 64;
        for (size_t i = 0; i < n; i += size_t(CH)) {
            int B = int(std::min<size_t>(size_t(CH), n - i));
            forward_canon_amx(canon_cards_7 + i * 7, flags_in ? (flags_in + i) : nullptr, out_eq + i, B, ws);
        }
#else
        uint8_t canon[8][7];
        uint8_t flags[8];
        float eq8[8];
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            for (int b = 0; b < 8; ++b) {
                std::memcpy(canon[b], canon_cards_7 + (i + b) * 7, 7);
                flags[b] = flags_in ? flags_in[i + b] : 0;
            }
            forward_canon_8_neon(canon, flags, eq8, ws);
            std::memcpy(out_eq + i, eq8, 8 * sizeof(float));
        }
        if (i < n) {
            size_t rem = n - i;
            for (size_t b = 0; b < 8; ++b) {
                size_t src = (b < rem) ? (i + b) : (n - 1);
                std::memcpy(canon[b], canon_cards_7 + src * 7, 7);
                flags[b] = flags_in ? flags_in[src] : 0;
            }
            forward_canon_8_neon(canon, flags, eq8, ws);
            std::memcpy(out_eq + i, eq8, rem * sizeof(float));
        }
#endif
    }
};

} // namespace palmistry_ml
