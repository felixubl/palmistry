#pragma once
// Canonicalization and multi-tier zero-skew feature extraction for Texas Hold'em
// flop equity prediction. Shared verbatim between Python training (via ctypes)
// and the standalone C++/NEON inference engine.
//
// Card encoding: uint8_t c in [0, 51], suit = c / 13 (0..3), rank = c % 13 (0=2..12=A).
// Canonicalization group: S_4 (24 suit permutations) x Z_2 (eval5-ordered H/V swap).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace palmistry_ml {

// Feature dimensions for each tier
constexpr int DIM_RAW      = 119; // 7 cards * (13 rank + 4 suit)
constexpr int DIM_COMPACT  = 72;  // High-signal static bitwise summary (for micro/L1 models)
constexpr int DIM_STATIC   = 360; // Full static bitwise flop features (zero turn evals)
constexpr int DIM_TURN1    = 26;  // Exact collapsed 1-ply turn summary (13-rank + flush)
constexpr int DIM_FULL     = DIM_STATIC + DIM_TURN1; // 386

// 10 straight 5-rank masks (A2345 .. TJQKA)
static constexpr uint16_t kStraightMasks[10] = {
    0x100Fu, // A2345 (wheel)
    0x001Fu, // 23456
    0x003Eu, // 34567
    0x007Cu, // 45678
    0x00F8u, // 56789
    0x01F0u, // 6789T
    0x03E0u, // 789TJ
    0x07C0u, // 89TJQ
    0x0F80u, // 9TJQK
    0x1F00u  // TJQKA
};

static inline uint64_t card_hand_bit(uint32_t c) {
    return 1ull << ((c / 13) * 16 + (c % 13));
}

static inline uint16_t msb16(uint16_t x) {
    return x ? uint16_t(0x8000u >> __builtin_clz(uint32_t(x) << 16)) : 0u;
}

static inline int top_rank_from_mask(uint16_t m) {
    return m ? (31 - __builtin_clz(uint32_t(m))) : -1;
}

static inline int bot_rank_from_mask(uint16_t m) {
    return m ? __builtin_ctz(uint32_t(m)) : -1;
}

static inline uint16_t straight_bit16(uint16_t mask) {
    uint16_t m = uint16_t((mask << 1) | (mask >> 12));
    uint16_t a = m & (m >> 1);
    uint16_t b = a & (a >> 2);
    uint16_t tops = m & uint16_t(b << 4);
    return tops ? uint16_t(0x4000u >> __builtin_clz(uint32_t(tops) << 16)) : 0u;
}

// Exact 5-card evaluator (bit-identical score space to 7-card palmistry)
static inline uint32_t eval5(uint64_t hand5) {
    uint16_t s0 = uint16_t(hand5);
    uint16_t s1 = uint16_t(hand5 >> 16);
    uint16_t s2 = uint16_t(hand5 >> 32);
    uint16_t s3 = uint16_t(hand5 >> 48);
    uint16_t pa = s0 & s1, pb = s0 | s1;
    uint16_t pc = s2 & s3, pd = s2 | s3;
    uint16_t u = pa | pc, v = pb & pd;
    uint16_t r1 = pb | pd, r2 = u | v, r3 = u & v, r4 = pa & pc;

    bool is_fl = (__builtin_popcount(s0) == 5) | (__builtin_popcount(s1) == 5) |
                 (__builtin_popcount(s2) == 5) | (__builtin_popcount(s3) == 5);
    uint16_t st = (__builtin_popcount(r1) == 5) ? straight_bit16(r1) : 0u;
    if (is_fl) return (uint32_t(st ? 8 : 5) << 26) | (uint32_t(st ? st : r1) << 13);
    if (st)    return (4u << 26) | (uint32_t(st) << 13);
    if (r4)    return (7u << 26) | (uint32_t(r4) << 13) | uint32_t(r1 ^ r4);
    if (r3) {
        uint16_t pair = r2 ^ r3;
        if (pair) return (6u << 26) | (uint32_t(r3) << 13) | uint32_t(pair);
        return (3u << 26) | (uint32_t(r3) << 13) | uint32_t(r1 ^ r3);
    }
    if (r2) {
        uint16_t cat = (__builtin_popcount(r2) == 2) ? 2u : 1u;
        return (cat << 26) | (uint32_t(r2) << 13) | uint32_t(r1 ^ r2);
    }
    return uint32_t(r1);
}

// Exact 6-card evaluator from precomputed 5-card rank masks + optional flush mask
// Guaranteed exact for 6 cards (5 base + 1 turn card).
static inline uint32_t eval6_from_masks(uint16_t r1, uint16_t r2, uint16_t r3, uint16_t r4,
                                        bool is_fl, uint16_t fm, int fcnt) {
    if (r4) {
        uint16_t k = msb16(uint16_t(r1 ^ r4));
        return (7u << 26) | (uint32_t(r4) << 13) | uint32_t(k);
    }
    if (r3) {
        uint16_t lo_p = uint16_t(r2 ^ r3);
        // Possible 2 trips (6 cards): msb(r3) is trips, other r3 bit is pair!
        uint16_t t = msb16(r3);
        uint16_t rem_p = uint16_t(r2 ^ t);
        if (rem_p) {
            return (6u << 26) | (uint32_t(t) << 13) | uint32_t(msb16(rem_p));
        }
        if (is_fl) {
            uint16_t st = straight_bit16(fm);
            if (st) return (8u << 26) | (uint32_t(st) << 13);
            uint16_t ftop = (fcnt == 6) ? uint16_t(fm & (fm - 1)) : fm;
            return (5u << 26) | (uint32_t(ftop) << 13);
        }
        uint16_t st = straight_bit16(r1);
        if (st) return (4u << 26) | (uint32_t(st) << 13);
        // Trips + 2 kickers (drop lowest of 3 singletons)
        uint16_t k = uint16_t(r1 ^ t);
        k &= uint16_t(k - 1);
        (void)lo_p;
        return (3u << 26) | (uint32_t(t) << 13) | uint32_t(k);
    }
    if (is_fl) {
        uint16_t st = straight_bit16(fm);
        if (st) return (8u << 26) | (uint32_t(st) << 13);
        uint16_t ftop = (fcnt == 6) ? uint16_t(fm & (fm - 1)) : fm;
        return (5u << 26) | (uint32_t(ftop) << 13);
    }
    uint16_t st = straight_bit16(r1);
    if (st) return (4u << 26) | (uint32_t(st) << 13);
    if (r2) {
        uint16_t lo = uint16_t(r2 & (r2 - 1));
        uint16_t p3 = uint16_t(lo & (lo - 1));
        uint16_t pri = p3 ? lo : r2; // if 3 pairs, drop lowest pair
        uint16_t k = uint16_t(r1 ^ pri);
        // For 1 pair (4 singletons -> 3 kickers): drop lowest 1
        // For 2 pairs (2 singletons -> 1 kicker): drop lowest 1
        // For 3 pairs (0 singletons + dropped pair bit -> 1 kicker): k already has 1 bit!
        if (!p3) k &= uint16_t(k - 1);
        uint32_t cat = lo ? 2u : 1u;
        return (cat << 26) | (uint32_t(pri) << 13) | uint32_t(k);
    }
    // High card: 6 distinct ranks -> drop lowest
    uint16_t k = uint16_t(r1 & (r1 - 1));
    return uint32_t(k);
}

static inline bool card_before(uint8_t a, uint8_t b) {
    int ra = a % 13, rb = b % 13;
    if (ra != rb) return ra > rb;
    return (a / 13) < (b / 13);
}

static inline uint64_t canonicalize_s4(const uint8_t in[7], uint8_t out[7]) {
    uint16_t B[4] = {0, 0, 0, 0}, H[4] = {0, 0, 0, 0}, V[4] = {0, 0, 0, 0};
    H[in[0] / 13] |= uint16_t(1u << (in[0] % 13));
    H[in[1] / 13] |= uint16_t(1u << (in[1] % 13));
    V[in[2] / 13] |= uint16_t(1u << (in[2] % 13));
    V[in[3] / 13] |= uint16_t(1u << (in[3] % 13));
    B[in[4] / 13] |= uint16_t(1u << (in[4] % 13));
    B[in[5] / 13] |= uint16_t(1u << (in[5] % 13));
    B[in[6] / 13] |= uint16_t(1u << (in[6] % 13));

    uint64_t keys[4];
    int ord[4] = {0, 1, 2, 3};
    for (int s = 0; s < 4; ++s) {
        uint64_t cb = uint64_t(__builtin_popcount(B[s]));
        uint64_t ct = uint64_t(__builtin_popcount(B[s] | H[s] | V[s]));
        keys[s] = (cb << 42) | (uint64_t(B[s]) << 29) | (ct << 26) |
                  (uint64_t(H[s]) << 13) | uint64_t(V[s]);
    }
    auto cmp_swap = [&](int i, int j) {
        if (keys[ord[i]] < keys[ord[j]]) std::swap(ord[i], ord[j]);
    };
    cmp_swap(0, 1); cmp_swap(2, 3);
    cmp_swap(0, 2); cmp_swap(1, 3);
    cmp_swap(1, 2);

    uint8_t inv[4];
    for (int i = 0; i < 4; ++i) inv[ord[i]] = uint8_t(i);
    for (int i = 0; i < 7; ++i) out[i] = uint8_t(inv[in[i] / 13] * 13 + (in[i] % 13));
    if (!card_before(out[0], out[1])) std::swap(out[0], out[1]);
    if (!card_before(out[2], out[3])) std::swap(out[2], out[3]);
    if (!card_before(out[4], out[5])) std::swap(out[4], out[5]);
    if (!card_before(out[5], out[6])) std::swap(out[5], out[6]);
    if (!card_before(out[4], out[5])) std::swap(out[4], out[5]);

    uint64_t pack = 0;
    for (int i = 0; i < 7; ++i) pack = (pack << 6) | uint64_t(out[i]);
    return pack;
}

// Canonicalize raw (H0, H1, V0, V1, B0, B1, B2) under S_4 x Z_2.
// Sets flipped = true if Hero and Villain were swapped (so caller flips eq -> 1 - eq).
// Sets out_flags: bit 0 = eval5 tied, bit 1 = exact symmetric chop (eq is provably 0.5).
static inline void canonicalize_infer(const uint8_t raw[7], uint8_t out[7],
                                      bool& flipped, uint8_t& out_flags) {
    uint64_t fb = card_hand_bit(raw[4]) | card_hand_bit(raw[5]) | card_hand_bit(raw[6]);
    uint32_t sh = eval5(fb | card_hand_bit(raw[0]) | card_hand_bit(raw[1]));
    uint32_t sv = eval5(fb | card_hand_bit(raw[2]) | card_hand_bit(raw[3]));

    if (__builtin_expect(sh != sv, 1)) {
        out_flags = 0;
        flipped = (sh < sv);
        if (flipped) {
            uint8_t swapped[7] = {raw[2], raw[3], raw[0], raw[1], raw[4], raw[5], raw[6]};
            canonicalize_s4(swapped, out);
        } else {
            canonicalize_s4(raw, out);
        }
        return;
    }

    uint8_t swapped[7] = {raw[2], raw[3], raw[0], raw[1], raw[4], raw[5], raw[6]};
    uint8_t c_hv[7], c_vh[7];
    uint64_t k_hv = canonicalize_s4(raw, c_hv);
    uint64_t k_vh = canonicalize_s4(swapped, c_vh);

    bool sym_chop = (k_hv == k_vh);
    out_flags = uint8_t(1u | (sym_chop ? 2u : 0u));
    flipped = (k_vh < k_hv);
    std::memcpy(out, flipped ? c_vh : c_hv, 7);
}

// Helper: exact probability at least 1 of 2 cards hits k outs out of 45
static inline float prob_at_least_1_of_2(int k) {
    if (k <= 0) return 0.0f;
    if (k >= 45) return 1.0f;
    int m = 45 - k;
    return 1.0f - float(m * (m - 1)) / 1980.0f;
}

// Helper: exact probability BOTH of 2 cards hit k outs out of 45
static inline float prob_both_of_2(int k) {
    if (k < 2) return 0.0f;
    return float(k * (k - 1)) / 1980.0f;
}

// Extract exact collapsed 1-ply turn summary (26 floats).
// Mathematically identical to brute-force 45-card turn evaluation, but only runs
// 13 rank evaluations + flush-suit exceptions (~13-22 eval6 calls total).
static inline void extract_turn1(const uint8_t c[7], float* out) {
    uint16_t Hs[4] = {0, 0, 0, 0}, Vs[4] = {0, 0, 0, 0}, Bs[4] = {0, 0, 0, 0};
    Hs[c[0] / 13] |= uint16_t(1u << (c[0] % 13));
    Hs[c[1] / 13] |= uint16_t(1u << (c[1] % 13));
    Vs[c[2] / 13] |= uint16_t(1u << (c[2] % 13));
    Vs[c[3] / 13] |= uint16_t(1u << (c[3] % 13));
    Bs[c[4] / 13] |= uint16_t(1u << (c[4] % 13));
    Bs[c[5] / 13] |= uint16_t(1u << (c[5] % 13));
    Bs[c[6] / 13] |= uint16_t(1u << (c[6] % 13));

    uint16_t H5[4], V5[4], used_s[4];
    int h_fsuit = -1, v_fsuit = -1;
    int h_fcnt = 0, v_fcnt = 0;
    for (int s = 0; s < 4; ++s) {
        H5[s] = Hs[s] | Bs[s];
        V5[s] = Vs[s] | Bs[s];
        used_s[s] = Hs[s] | Vs[s] | Bs[s];
        int hc = __builtin_popcount(H5[s]);
        int vc = __builtin_popcount(V5[s]);
        if (hc >= 4) { h_fsuit = s; h_fcnt = hc; }
        if (vc >= 4) { v_fsuit = s; v_fcnt = vc; }
    }

    auto make_rmasks = [](const uint16_t s[4], uint16_t& r1, uint16_t& r2, uint16_t& r3, uint16_t& r4) {
        uint16_t pa = s[0] & s[1], pb = s[0] | s[1];
        uint16_t pc = s[2] & s[3], pd = s[2] | s[3];
        uint16_t u = pa | pc, v = pb & pd;
        r1 = pb | pd; r2 = u | v; r3 = u & v; r4 = pa & pc;
    };
    uint16_t hr1, hr2, hr3, hr4, vr1, vr2, vr3, vr4;
    make_rmasks(H5, hr1, hr2, hr3, hr4);
    make_rmasks(V5, vr1, vr2, vr3, vr4);

    int tw = 0, tt = 0, tl = 0;
    int h_cat[9] = {}, v_cat[9] = {};

    for (int r = 0; r < 13; ++r) {
        uint16_t rb = uint16_t(1u << r);
        int live_mask = 0;
        for (int s = 0; s < 4; ++s) {
            if (!(used_s[s] & rb)) live_mask |= (1 << s);
        }
        if (!live_mask) continue;

        uint16_t hr4n = hr4 | (hr3 & rb);
        uint16_t hr3n = hr3 | (hr2 & rb);
        uint16_t hr2n = hr2 | (hr1 & rb);
        uint16_t hr1n = hr1 | rb;

        uint16_t vr4n = vr4 | (vr3 & rb);
        uint16_t vr3n = vr3 | (vr2 & rb);
        uint16_t vr2n = vr2 | (vr1 & rb);
        uint16_t vr1n = vr1 | rb;

        // Special suits (at most h_fsuit and v_fsuit)
        int special_mask = 0;
        if (h_fsuit >= 0 && (live_mask & (1 << h_fsuit))) special_mask |= (1 << h_fsuit);
        if (v_fsuit >= 0 && (live_mask & (1 << v_fsuit))) special_mask |= (1 << v_fsuit);

        // 1) Non-special live suits: all produce the exact same 6-card scores!
        int norm_cnt = __builtin_popcount(live_mask & ~special_mask);
        if (norm_cnt > 0) {
            bool h_fl = (h_fcnt == 5);
            bool v_fl = (v_fcnt == 5);
            uint32_t sh = eval6_from_masks(hr1n, hr2n, hr3n, hr4n, h_fl, h_fl ? H5[h_fsuit] : 0, h_fcnt);
            uint32_t sv = eval6_from_masks(vr1n, vr2n, vr3n, vr4n, v_fl, v_fl ? V5[v_fsuit] : 0, v_fcnt);
            if (sh > sv) tw += norm_cnt;
            else if (sh == sv) tt += norm_cnt;
            else tl += norm_cnt;
            h_cat[sh >> 26] += norm_cnt;
            v_cat[sv >> 26] += norm_cnt;
        }
        // 2) Special flush-relevant suits (0, 1, or 2 suits max)
        while (special_mask) {
            int s = __builtin_ctz(special_mask);
            special_mask &= (special_mask - 1);
            bool h_hit = (s == h_fsuit);
            bool v_hit = (s == v_fsuit);
            int hfc = h_fcnt + int(h_hit);
            int vfc = v_fcnt + int(v_hit);
            bool h_fl = (hfc >= 5);
            bool v_fl = (vfc >= 5);
            uint16_t hfm = h_fl ? uint16_t(H5[h_fsuit] | (h_hit ? rb : 0)) : 0;
            uint16_t vfm = v_fl ? uint16_t(V5[v_fsuit] | (v_hit ? rb : 0)) : 0;
            uint32_t sh = eval6_from_masks(hr1n, hr2n, hr3n, hr4n, h_fl, hfm, hfc);
            uint32_t sv = eval6_from_masks(vr1n, vr2n, vr3n, vr4n, v_fl, vfm, vfc);
            if (sh > sv) ++tw;
            else if (sh == sv) ++tt;
            else ++tl;
            ++h_cat[sh >> 26];
            ++v_cat[sv >> 26];
        }
    }

    int idx = 0;
    out[idx++] = float(tw) / 45.0f;
    out[idx++] = float(tt) / 45.0f;
    out[idx++] = float(tl) / 45.0f;
    out[idx++] = (float(tw) + 0.5f * float(tt)) / 45.0f;
    out[idx++] = prob_at_least_1_of_2(tl);          // villain 2-street catchup prob from 1-card outs
    out[idx++] = prob_at_least_1_of_2(tw);          // hero 2-street win prob from 1-card outs
    out[idx++] = prob_at_least_1_of_2(tt);          // tie prob proxy
    out[idx++] = prob_both_of_2(tl);                // double-hit villain outs
    for (int k = 0; k < 9; ++k) out[idx++] = float(h_cat[k]) / 45.0f;
    for (int k = 0; k < 9; ++k) out[idx++] = float(v_cat[k]) / 45.0f;
    // Total: 8 + 9 + 9 = 26 floats
}

// Extract RAW (119), COMPACT (72), and/or STATIC (360) features from canonical c[7].
// Any pointer may be nullptr if that tier is not requested.
static inline void extract_static(const uint8_t c[7], uint8_t flags,
                                  float* out_raw, float* out_compact, float* out_static) {
    // 1) Basic card decompositions
    int rk[7], su[7];
    uint16_t Hs[4] = {}, Vs[4] = {}, Bs[4] = {};
    int H_rcnt[13] = {}, V_rcnt[13] = {}, B_rcnt[13] = {}, live_r[13];
    for (int i = 0; i < 7; ++i) {
        su[i] = c[i] / 13;
        rk[i] = c[i] % 13;
    }
    Hs[su[0]] |= uint16_t(1u << rk[0]); ++H_rcnt[rk[0]];
    Hs[su[1]] |= uint16_t(1u << rk[1]); ++H_rcnt[rk[1]];
    Vs[su[2]] |= uint16_t(1u << rk[2]); ++V_rcnt[rk[2]];
    Vs[su[3]] |= uint16_t(1u << rk[3]); ++V_rcnt[rk[3]];
    for (int i = 4; i < 7; ++i) { Bs[su[i]] |= uint16_t(1u << rk[i]); ++B_rcnt[rk[i]]; }
    for (int r = 0; r < 13; ++r) live_r[r] = 4 - H_rcnt[r] - V_rcnt[r] - B_rcnt[r];

    // Raw 119 floats (only construct if raw or static output is requested)
    if (out_raw) {
        std::memset(out_raw, 0, DIM_RAW * sizeof(float));
        for (int i = 0; i < 7; ++i) {
            out_raw[i * 17 + rk[i]] = 1.0f;
            out_raw[i * 17 + 13 + su[i]] = 1.0f;
        }
        if (!out_compact && !out_static) return;
    }

    // 2) Exact 5-card eval5
    uint64_t fb = card_hand_bit(c[4]) | card_hand_bit(c[5]) | card_hand_bit(c[6]);
    uint32_t sh = eval5(fb | card_hand_bit(c[0]) | card_hand_bit(c[1]));
    uint32_t sv = eval5(fb | card_hand_bit(c[2]) | card_hand_bit(c[3]));
    int cat_h = int(sh >> 26);
    int cat_v = int(sv >> 26);
    uint16_t pri_h = uint16_t((sh >> 13) & 0x1FFFu);
    uint16_t pri_v = uint16_t((sv >> 13) & 0x1FFFu);
    uint16_t kick_h = uint16_t(sh & 0x1FFFu);
    uint16_t kick_v = uint16_t(sv & 0x1FFFu);

    int h_pri1 = top_rank_from_mask(pri_h);
    int h_pri2 = (cat_h == 2) ? bot_rank_from_mask(pri_h)
                 : ((cat_h == 6) ? top_rank_from_mask(kick_h) : -1);
    int v_pri1 = top_rank_from_mask(pri_v);
    int v_pri2 = (cat_v == 2) ? bot_rank_from_mask(pri_v)
                 : ((cat_v == 6) ? top_rank_from_mask(kick_v) : -1);
    int h_k1 = top_rank_from_mask(kick_h);
    int h_k2 = top_rank_from_mask(uint16_t(kick_h & ~(h_k1 >= 0 ? (1u << h_k1) : 0u)));
    int v_k1 = top_rank_from_mask(kick_v);
    int v_k2 = top_rank_from_mask(uint16_t(kick_v & ~(v_k1 >= 0 ? (1u << v_k1) : 0u)));

    // Normalized intra-category score difference
    float intra_diff = 0.0f;
    if (cat_h == cat_v) {
        if (pri_h != pri_v) intra_diff = float(h_pri1 - v_pri1) / 12.0f;
        else if (kick_h != kick_v) intra_diff = float(h_k1 - v_k1) / 12.0f;
        if (intra_diff == 0.0f && sh != sv) intra_diff = (sh > sv) ? 0.04f : -0.04f;
    } else {
        intra_diff = float(cat_h - cat_v) / 8.0f;
    }

    // 3) Rank masks & board texture
    uint16_t rB = Bs[0] | Bs[1] | Bs[2] | Bs[3];
    uint16_t rH = rB | Hs[0] | Hs[1] | Hs[2] | Hs[3];
    uint16_t rV = rB | Vs[0] | Vs[1] | Vs[2] | Vs[3];
    int b_distinct = __builtin_popcount(rB);
    float b_paired = (b_distinct == 2) ? 1.0f : 0.0f;
    float b_trips  = (b_distinct == 1) ? 1.0f : 0.0f;

    int b_scnt[4], h_scnt[4], v_scnt[4], h5_scnt[4], v5_scnt[4], live_s[4];
    int b_max_suit = 0;
    for (int s = 0; s < 4; ++s) {
        b_scnt[s] = __builtin_popcount(Bs[s]);
        h_scnt[s] = __builtin_popcount(Hs[s]);
        v_scnt[s] = __builtin_popcount(Vs[s]);
        h5_scnt[s] = b_scnt[s] + h_scnt[s];
        v5_scnt[s] = b_scnt[s] + v_scnt[s];
        live_s[s] = 13 - b_scnt[s] - h_scnt[s] - v_scnt[s];
        if (b_scnt[s] > b_max_suit) b_max_suit = b_scnt[s];
    }

    // 4) Flush geometry & exact 2-street flush probabilities
    float p_h_fl = 0.0f, p_v_fl = 0.0f, p_h_bdfl = 0.0f, p_v_bdfl = 0.0f;
    float p_h_dom_fl = 0.0f, p_v_dom_fl = 0.0f;
    float h_nut_fd = 0.0f, v_nut_fd = 0.0f;
    float suit_feats[4][14];
    for (int s = 0; s < 4; ++s) {
        int top_h = top_rank_from_mask(Hs[s]);
        int top_v = top_rank_from_mask(Vs[s]);
        // Highest non-board rank in suit s
        int nut_r = 12;
        while (nut_r >= 0 && ((Bs[s] >> nut_r) & 1)) --nut_r;
        bool h_is_nut = (top_h == nut_r && h5_scnt[s] >= 4);
        bool v_is_nut = (top_v == nut_r && v5_scnt[s] >= 4);
        if (h_is_nut) h_nut_fd = 1.0f;
        if (v_is_nut) v_nut_fd = 1.0f;

        float ph = (h5_scnt[s] == 5) ? 1.0f : (h5_scnt[s] == 4 ? prob_at_least_1_of_2(live_s[s]) : (h5_scnt[s] == 3 ? prob_both_of_2(live_s[s]) : 0.0f));
        float pv = (v5_scnt[s] == 5) ? 1.0f : (v5_scnt[s] == 4 ? prob_at_least_1_of_2(live_s[s]) : (v5_scnt[s] == 3 ? prob_both_of_2(live_s[s]) : 0.0f));
        if (h5_scnt[s] >= 4) p_h_fl = std::max(p_h_fl, ph);
        else if (h5_scnt[s] == 3) p_h_bdfl += ph;
        if (v5_scnt[s] >= 4) p_v_fl = std::max(p_v_fl, pv);
        else if (v5_scnt[s] == 3) p_v_bdfl += pv;

        // Dominance in suit s if suit s flushes
        float dom = (top_h > top_v) ? 1.0f : ((top_h < top_v) ? -1.0f : 0.0f);
        if (ph > 0.0f && (pv == 0.0f || top_h > top_v || (h5_scnt[s] > v5_scnt[s] && b_scnt[s] < 3))) {
            p_h_dom_fl = std::max(p_h_dom_fl, ph);
        }
        if (pv > 0.0f && (ph == 0.0f || top_v > top_h || (v5_scnt[s] > h5_scnt[s] && b_scnt[s] < 3))) {
            p_v_dom_fl = std::max(p_v_dom_fl, pv);
        }

        int k = 0;
        suit_feats[s][k++] = float(b_scnt[s]) / 3.0f;
        suit_feats[s][k++] = float(h_scnt[s]) / 2.0f;
        suit_feats[s][k++] = float(v_scnt[s]) / 2.0f;
        suit_feats[s][k++] = (h5_scnt[s] == 3) ? 1.0f : 0.0f;
        suit_feats[s][k++] = (h5_scnt[s] == 4) ? 1.0f : 0.0f;
        suit_feats[s][k++] = (h5_scnt[s] == 5) ? 1.0f : 0.0f;
        suit_feats[s][k++] = (v5_scnt[s] == 3) ? 1.0f : 0.0f;
        suit_feats[s][k++] = (v5_scnt[s] == 4) ? 1.0f : 0.0f;
        suit_feats[s][k++] = (v5_scnt[s] == 5) ? 1.0f : 0.0f;
        suit_feats[s][k++] = float(live_s[s]) / 13.0f;
        suit_feats[s][k++] = float(top_h + 1) / 13.0f;
        suit_feats[s][k++] = float(top_v + 1) / 13.0f;
        suit_feats[s][k++] = dom;
        suit_feats[s][k++] = ph - pv;
    }

    // 5) Exact Straight Geometry (10 windows + unique live 1-card outs + dominance + backdoors)
    float have_H[10], have_V[10], have_B[10];
    int h_made_st = 0, v_made_st = 0;
    int h_best_st_on_rank[13], v_best_st_on_rank[13];
    for (int r = 0; r < 13; ++r) { h_best_st_on_rank[r] = 0; v_best_st_on_rank[r] = 0; }
    uint16_t h_bd_pairs[13] = {}, v_bd_pairs[13] = {};
    int b_max_st_have = 0;

    for (int w = 0; w < 10; ++w) {
        uint16_t wm = kStraightMasks[w];
        int hh = __builtin_popcount(rH & wm);
        int hv = __builtin_popcount(rV & wm);
        int hb = __builtin_popcount(rB & wm);
        have_H[w] = float(hh) / 5.0f;
        have_V[w] = float(hv) / 5.0f;
        have_B[w] = float(hb) / 3.0f;
        if (hb > b_max_st_have) b_max_st_have = hb;
        if (hh == 5) h_made_st = w + 1;
        if (hv == 5) v_made_st = w + 1;

        if (hh == 4) {
            int mr = __builtin_ctz(uint32_t(wm & ~rH));
            h_best_st_on_rank[mr] = w + 1;
        } else if (hh == 3) {
            uint16_t miss = uint16_t(wm & ~rH);
            int r1 = __builtin_ctz(uint32_t(miss));
            int r2 = __builtin_ctz(uint32_t(miss & (miss - 1)));
            h_bd_pairs[r1] |= uint16_t(1u << r2);
        }
        if (hv == 4) {
            int mr = __builtin_ctz(uint32_t(wm & ~rV));
            v_best_st_on_rank[mr] = w + 1;
        } else if (hv == 3) {
            uint16_t miss = uint16_t(wm & ~rV);
            int r1 = __builtin_ctz(uint32_t(miss));
            int r2 = __builtin_ctz(uint32_t(miss & (miss - 1)));
            v_bd_pairs[r1] |= uint16_t(1u << r2);
        }
    }
    int h_st1_outs = 0, v_st1_outs = 0, h_st1_win = 0, v_st1_win = 0, st1_tie = 0;
    for (int r = 0; r < 13; ++r) {
        int hs = std::max(h_made_st, h_best_st_on_rank[r]);
        int vs = std::max(v_made_st, v_best_st_on_rank[r]);
        if (h_best_st_on_rank[r] > h_made_st) h_st1_outs += live_r[r];
        if (v_best_st_on_rank[r] > v_made_st) v_st1_outs += live_r[r];
        if (h_best_st_on_rank[r] > 0 || v_best_st_on_rank[r] > 0) {
            if (hs > vs && h_best_st_on_rank[r] > h_made_st) h_st1_win += live_r[r];
            else if (vs > hs && v_best_st_on_rank[r] > v_made_st) v_st1_win += live_r[r];
            else if (hs == vs && hs > 0) st1_tie += live_r[r];
        }
    }
    int h_bd_combos = 0, v_bd_combos = 0;
    for (int r1 = 0; r1 < 13; ++r1) {
        uint16_t mh = h_bd_pairs[r1];
        while (mh) {
            int r2 = __builtin_ctz(uint32_t(mh));
            mh &= uint16_t(mh - 1);
            h_bd_combos += live_r[r1] * live_r[r2];
        }
        uint16_t mv = v_bd_pairs[r1];
        while (mv) {
            int r2 = __builtin_ctz(uint32_t(mv));
            mv &= uint16_t(mv - 1);
            v_bd_combos += live_r[r1] * live_r[r2];
        }
    }
    // Straight-flush 1-card outs
    int h_sf_outs = 0, v_sf_outs = 0;
    for (int s = 0; s < 4; ++s) {
        uint16_t hm = Hs[s] | Bs[s], vm = Vs[s] | Bs[s], used = hm | vm;
        if (__builtin_popcount(hm) >= 4) {
            uint16_t hit = 0;
            for (int w = 0; w < 10; ++w) {
                uint16_t m = kStraightMasks[w] & ~hm;
                if (__builtin_popcount(m) == 1 && !(used & m)) hit |= m;
            }
            h_sf_outs += __builtin_popcount(hit);
        }
        if (__builtin_popcount(vm) >= 4) {
            uint16_t hit = 0;
            for (int w = 0; w < 10; ++w) {
                uint16_t m = kStraightMasks[w] & ~vm;
                if (__builtin_popcount(m) == 1 && !(used & m)) hit |= m;
            }
            v_sf_outs += __builtin_popcount(hit);
        }
    }

    // 6) Hole-card dominance, overcard outs, pair/trips/boat/quads/counterfeit outs
    int h_top_ref = (cat_h >= 1) ? h_pri1 : std::max(rk[0], rk[4]);
    int v_top_ref = (cat_v >= 1) ? v_pri1 : std::max(rk[2], rk[4]);
    bool h0_ov = (rk[0] > v_top_ref);
    bool h1_ov = (rk[1] > v_top_ref);
    bool v0_ov = (rk[2] > h_top_ref);
    bool v1_ov = (rk[3] > h_top_ref);
    int h_ov_outs = (h0_ov ? live_r[rk[0]] : 0) + ((h1_ov && rk[1] != rk[0]) ? live_r[rk[1]] : 0);
    int v_ov_outs = (v0_ov ? live_r[rk[2]] : 0) + ((v1_ov && rk[3] != rk[2]) ? live_r[rk[3]] : 0);

    // Pair/trips/boat/quads 1-card outs
    auto count_mult_outs = [&](const int P_rcnt[13], int cat_p, int& out_fhq, int& out_trips, int& out_2p) {
        out_fhq = 0; out_trips = 0; out_2p = 0;
        for (int r = 0; r < 13; ++r) {
            int tot = P_rcnt[r] + B_rcnt[r];
            if (live_r[r] == 0) continue;
            if (tot == 3) out_fhq += live_r[r]; // makes quads
            else if (tot == 2) {
                if (cat_p == 2 || cat_p == 3 || cat_p == 6) out_fhq += live_r[r]; // 2p->FH or trips->FH
                else out_trips += live_r[r];
            } else if (tot == 1) {
                if (cat_p == 3) out_fhq += live_r[r]; // trips + pair -> FH
                else if (cat_p == 1) out_2p += live_r[r];
            }
        }
    };
    int h_fhq_outs, h_tr_outs, h_2p_outs;
    int v_fhq_outs, v_tr_outs, v_2p_outs;
    count_mult_outs(H_rcnt, cat_h, h_fhq_outs, h_tr_outs, h_2p_outs);
    count_mult_outs(V_rcnt, cat_v, v_fhq_outs, v_tr_outs, v_2p_outs);

    int bp_live = 0;
    for (int r = 0; r < 13; ++r) if (B_rcnt[r] == 1) bp_live += live_r[r];

    int h_clean_pair_outs = 0, v_clean_pair_outs = 0;
    if (rk[0] != rk[1]) {
        if (B_rcnt[rk[0]] == 0 && V_rcnt[rk[0]] == 0) h_clean_pair_outs += live_r[rk[0]];
        if (B_rcnt[rk[1]] == 0 && V_rcnt[rk[1]] == 0) h_clean_pair_outs += live_r[rk[1]];
    }
    if (rk[2] != rk[3]) {
        if (B_rcnt[rk[2]] == 0 && H_rcnt[rk[2]] == 0) v_clean_pair_outs += live_r[rk[2]];
        if (B_rcnt[rk[3]] == 0 && H_rcnt[rk[3]] == 0) v_clean_pair_outs += live_r[rk[3]];
    }
    int shared_hole = (rk[0] == rk[2] || rk[0] == rk[3]) + (rk[1] != rk[0] && (rk[1] == rk[2] || rk[1] == rk[3]));
    int h_hole_top_vs_v = (rk[0] > rk[2]) ? 1 : ((rk[0] < rk[2]) ? -1 : 0);
    int h_hole_bot_vs_v = (rk[1] > rk[3]) ? 1 : ((rk[1] < rk[3]) ? -1 : 0);
    int h_both_over_b = int(rk[0] > rk[4]) + int(rk[1] > rk[4]);
    int v_both_over_b = int(rk[2] > rk[4]) + int(rk[3] > rk[4]);
    int h_pairs_b = int(B_rcnt[rk[0]] > 0) + int(rk[1] != rk[0] && B_rcnt[rk[1]] > 0);
    int v_pairs_b = int(B_rcnt[rk[2]] > 0) + int(rk[3] != rk[2] && B_rcnt[rk[3]] > 0);

    // Approximate Villain "catch-up" outs and Hero "redraw/protection" outs
    int v_est_outs = v_st1_win + (cat_h <= 1 ? v_ov_outs : 0) + (cat_v >= 1 && cat_v < cat_h ? v_tr_outs : 0) + (cat_v >= 2 ? v_fhq_outs : 0);
    int h_est_outs = h_st1_win + h_fhq_outs + h_tr_outs;

    // --- Write COMPACT (72 floats) ---
    if (out_compact) {
        int idx = 0;
        // 0..17: cat_H(9) + cat_V(9)
        for (int k = 0; k < 9; ++k) out_compact[idx++] = (k == cat_h) ? 1.0f : 0.0f;
        for (int k = 0; k < 9; ++k) out_compact[idx++] = (k == cat_v) ? 1.0f : 0.0f;
        // 18..31: eval5 & made-hand strength (14)
        out_compact[idx++] = (flags & 1) ? 1.0f : 0.0f;
        out_compact[idx++] = (flags & 2) ? 1.0f : 0.0f;
        out_compact[idx++] = float(cat_h - cat_v) / 8.0f;
        out_compact[idx++] = intra_diff;
        out_compact[idx++] = float(h_pri1 + 1) / 13.0f;
        out_compact[idx++] = float(h_pri2 + 1) / 13.0f;
        out_compact[idx++] = float(v_pri1 + 1) / 13.0f;
        out_compact[idx++] = float(v_pri2 + 1) / 13.0f;
        out_compact[idx++] = float(h_k1 + 1) / 13.0f;
        out_compact[idx++] = float(v_k1 + 1) / 13.0f;
        out_compact[idx++] = float(h_pri1 - v_pri1) / 12.0f;
        out_compact[idx++] = float(h_k1 - v_k1) / 12.0f;
        out_compact[idx++] = (rk[0] == rk[1]) ? 1.0f : 0.0f;
        out_compact[idx++] = (rk[2] == rk[3]) ? 1.0f : 0.0f;
        // 32..43: Hole & board summary (12)
        out_compact[idx++] = float(rk[0]) / 12.0f;
        out_compact[idx++] = float(rk[1]) / 12.0f;
        out_compact[idx++] = float(rk[2]) / 12.0f;
        out_compact[idx++] = float(rk[3]) / 12.0f;
        out_compact[idx++] = float(rk[4]) / 12.0f;
        out_compact[idx++] = float(rk[5]) / 12.0f;
        out_compact[idx++] = float(rk[6]) / 12.0f;
        out_compact[idx++] = b_paired;
        out_compact[idx++] = b_trips;
        out_compact[idx++] = (b_max_suit == 3) ? 1.0f : 0.0f;
        out_compact[idx++] = (b_max_suit == 2) ? 1.0f : 0.0f;
        out_compact[idx++] = float(shared_hole) / 2.0f;
        // 44..55: Exact flush summary (12)
        out_compact[idx++] = p_h_fl;
        out_compact[idx++] = p_v_fl;
        out_compact[idx++] = p_h_bdfl;
        out_compact[idx++] = p_v_bdfl;
        out_compact[idx++] = p_h_dom_fl;
        out_compact[idx++] = p_v_dom_fl;
        out_compact[idx++] = h_nut_fd;
        out_compact[idx++] = v_nut_fd;
        out_compact[idx++] = suit_feats[0][12]; // dominance in primary suit 0
        out_compact[idx++] = suit_feats[0][9];  // live cards in suit 0
        out_compact[idx++] = suit_feats[0][4];  // H has FD in suit 0
        out_compact[idx++] = suit_feats[0][7];  // V has FD in suit 0
        // 56..71: Exact straight + pair/boat/overcard outs (16)
        out_compact[idx++] = prob_at_least_1_of_2(h_st1_win);
        out_compact[idx++] = prob_at_least_1_of_2(v_st1_win);
        out_compact[idx++] = prob_at_least_1_of_2(st1_tie);
        out_compact[idx++] = float(h_bd_combos) / 990.0f;
        out_compact[idx++] = float(v_bd_combos) / 990.0f;
        out_compact[idx++] = float(h_sf_outs) / 4.0f;
        out_compact[idx++] = float(v_sf_outs) / 4.0f;
        out_compact[idx++] = float(h_ov_outs) / 6.0f;
        out_compact[idx++] = float(v_ov_outs) / 6.0f;
        out_compact[idx++] = float(h_clean_pair_outs) / 6.0f;
        out_compact[idx++] = float(v_clean_pair_outs) / 6.0f;
        out_compact[idx++] = float(h_fhq_outs) / 12.0f;
        out_compact[idx++] = float(v_fhq_outs) / 12.0f;
        out_compact[idx++] = float(h_tr_outs) / 6.0f;
        out_compact[idx++] = float(v_tr_outs) / 6.0f;
        out_compact[idx++] = prob_at_least_1_of_2(v_est_outs);
        // Exactly 72 floats!
    }

    // --- Write STATIC (360 floats) ---
    if (out_static) {
        int idx = 0;
        // [0..118] Raw canonical 7-card one-hot (119)
        std::memset(out_static + idx, 0, DIM_RAW * sizeof(float));
        for (int i = 0; i < 7; ++i) {
            out_static[idx + i * 17 + rk[i]] = 1.0f;
            out_static[idx + i * 17 + 13 + su[i]] = 1.0f;
        }
        idx += DIM_RAW;

        // [119..170] Per-rank counts & live blockers (52)
        for (int r = 0; r < 13; ++r) out_static[idx++] = float(H_rcnt[r]) / 2.0f;
        for (int r = 0; r < 13; ++r) out_static[idx++] = float(V_rcnt[r]) / 2.0f;
        for (int r = 0; r < 13; ++r) out_static[idx++] = float(B_rcnt[r]) / 3.0f;
        for (int r = 0; r < 13; ++r) out_static[idx++] = float(live_r[r]) / 4.0f;

        // [171..192] Exact eval5 state (22)
        for (int k = 0; k < 9; ++k) out_static[idx++] = (k == cat_h) ? 1.0f : 0.0f;
        for (int k = 0; k < 9; ++k) out_static[idx++] = (k == cat_v) ? 1.0f : 0.0f;
        out_static[idx++] = (flags & 1) ? 1.0f : 0.0f;
        out_static[idx++] = (flags & 2) ? 1.0f : 0.0f;
        out_static[idx++] = float(cat_h - cat_v) / 8.0f;
        out_static[idx++] = intra_diff;

        // [193..224] Made-hand rank decomposition & board texture (32)
        out_static[idx++] = float(h_pri1 + 1) / 13.0f;
        out_static[idx++] = float(h_pri2 + 1) / 13.0f;
        out_static[idx++] = float(h_k1 + 1) / 13.0f;
        out_static[idx++] = float(h_k2 + 1) / 13.0f;
        out_static[idx++] = float(v_pri1 + 1) / 13.0f;
        out_static[idx++] = float(v_pri2 + 1) / 13.0f;
        out_static[idx++] = float(v_k1 + 1) / 13.0f;
        out_static[idx++] = float(v_k2 + 1) / 13.0f;
        out_static[idx++] = float(h_pri1 - v_pri1) / 12.0f;
        out_static[idx++] = float(h_pri2 - v_pri2) / 12.0f;
        out_static[idx++] = float(h_k1 - v_k1) / 12.0f;
        out_static[idx++] = float(h_k2 - v_k2) / 12.0f;
        out_static[idx++] = (rk[0] == rk[1]) ? 1.0f : 0.0f;
        out_static[idx++] = (rk[2] == rk[3]) ? 1.0f : 0.0f;
        out_static[idx++] = (su[0] == su[1]) ? 1.0f : 0.0f;
        out_static[idx++] = (su[2] == su[3]) ? 1.0f : 0.0f;
        out_static[idx++] = float(rk[0] - rk[1]) / 12.0f;
        out_static[idx++] = float(rk[2] - rk[3]) / 12.0f;
        out_static[idx++] = b_paired;
        out_static[idx++] = b_trips;
        out_static[idx++] = (b_max_suit == 3) ? 1.0f : 0.0f;
        out_static[idx++] = (b_max_suit == 2) ? 1.0f : 0.0f;
        out_static[idx++] = (b_max_suit == 1) ? 1.0f : 0.0f;
        out_static[idx++] = float(rk[4]) / 12.0f;
        out_static[idx++] = float(rk[5]) / 12.0f;
        out_static[idx++] = float(rk[6]) / 12.0f;
        out_static[idx++] = float(rk[4] - rk[6]) / 12.0f;
        out_static[idx++] = float(live_r[rk[0]]) / 3.0f;
        out_static[idx++] = float(live_r[rk[1]]) / 3.0f;
        out_static[idx++] = float(live_r[rk[2]]) / 3.0f;
        out_static[idx++] = float(live_r[rk[3]]) / 3.0f;
        out_static[idx++] = float(shared_hole) / 2.0f;

        // [225..240] Hole vs board/villain dominance (16)
        out_static[idx++] = h0_ov ? 1.0f : 0.0f;
        out_static[idx++] = h1_ov ? 1.0f : 0.0f;
        out_static[idx++] = float(h_both_over_b) / 2.0f;
        out_static[idx++] = float(h_pairs_b) / 2.0f;
        out_static[idx++] = float(h_ov_outs) / 6.0f;
        out_static[idx++] = float(h_clean_pair_outs) / 6.0f;
        out_static[idx++] = float(h_hole_top_vs_v);
        out_static[idx++] = float(h_hole_bot_vs_v);
        out_static[idx++] = v0_ov ? 1.0f : 0.0f;
        out_static[idx++] = v1_ov ? 1.0f : 0.0f;
        out_static[idx++] = float(v_both_over_b) / 2.0f;
        out_static[idx++] = float(v_pairs_b) / 2.0f;
        out_static[idx++] = float(v_ov_outs) / 6.0f;
        out_static[idx++] = float(v_clean_pair_outs) / 6.0f;
        out_static[idx++] = prob_at_least_1_of_2(v_ov_outs);
        out_static[idx++] = prob_at_least_1_of_2(h_ov_outs);

        // [241..296] Flush geometry per canonical suit (56)
        for (int s = 0; s < 4; ++s) {
            std::memcpy(out_static + idx, suit_feats[s], 14 * sizeof(float));
            idx += 14;
        }

        // [297..304] Aggregate exact flush probabilities (8)
        out_static[idx++] = p_h_fl;
        out_static[idx++] = p_v_fl;
        out_static[idx++] = p_h_bdfl;
        out_static[idx++] = p_v_bdfl;
        out_static[idx++] = p_h_dom_fl;
        out_static[idx++] = p_v_dom_fl;
        out_static[idx++] = h_nut_fd;
        out_static[idx++] = v_nut_fd;

        // [305..347] Exact straight geometry (43)
        for (int w = 0; w < 10; ++w) out_static[idx++] = have_H[w];
        for (int w = 0; w < 10; ++w) out_static[idx++] = have_V[w];
        for (int w = 0; w < 10; ++w) out_static[idx++] = have_B[w];
        out_static[idx++] = float(h_made_st) / 10.0f;
        out_static[idx++] = float(v_made_st) / 10.0f;
        out_static[idx++] = float(h_st1_outs) / 16.0f;
        out_static[idx++] = float(v_st1_outs) / 16.0f;
        out_static[idx++] = float(h_st1_win) / 16.0f;
        out_static[idx++] = float(v_st1_win) / 16.0f;
        out_static[idx++] = float(st1_tie) / 16.0f;
        out_static[idx++] = prob_at_least_1_of_2(h_st1_win);
        out_static[idx++] = prob_at_least_1_of_2(v_st1_win);
        out_static[idx++] = float(h_bd_combos) / 990.0f;
        out_static[idx++] = float(v_bd_combos) / 990.0f;
        out_static[idx++] = float(h_sf_outs) / 4.0f;
        out_static[idx++] = float(v_sf_outs) / 4.0f;

        // [348..359] Paired/boat/quads/counterfeit combinatorics (12)
        out_static[idx++] = float(b_max_st_have) / 3.0f;
        out_static[idx++] = float(h_fhq_outs) / 12.0f;
        out_static[idx++] = float(v_fhq_outs) / 12.0f;
        out_static[idx++] = float(h_tr_outs) / 6.0f;
        out_static[idx++] = float(v_tr_outs) / 6.0f;
        out_static[idx++] = float(h_2p_outs) / 9.0f;
        out_static[idx++] = float(v_2p_outs) / 9.0f;
        out_static[idx++] = float(bp_live) / 9.0f;
        out_static[idx++] = prob_at_least_1_of_2(h_fhq_outs);
        out_static[idx++] = prob_at_least_1_of_2(v_fhq_outs);
        out_static[idx++] = prob_at_least_1_of_2(v_est_outs);
        out_static[idx++] = prob_at_least_1_of_2(h_est_outs);
        // idx == 360 == DIM_STATIC!
    }
}

} // namespace palmistry_ml
