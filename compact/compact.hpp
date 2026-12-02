// Compact zero-lookup-table 7-card Texas Hold'em evaluators.
//
// All functions here use the same 64-bit Hand layout (four 16-bit suit lanes,
// bits 0..12 = ranks 2..A) and return the exact same bit-identical uint32_t
// Score as ../evaluator.hpp across all 133,784,560 7-card hands.
//
// Ordered from smallest source footprint to highest throughput:
//   1. eval_micro14         (14 LOC, portable C++, no popcount, no SIMD)
//   2. eval_fpu_portable    (17 LOC, pure standard C++20, zero __builtin_*)
//   3. eval_compact_scalar  (21 LOC, arm64 NEON flush + compact scalar body)
//   4. eval_autovec         (28 LOC, pure standard C++20 <bit>, auto-vectorizes)
//   5. eval_tiny_neon_batch (38 LOC, single-pass branchless 8-wide NEON)

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace palmistry_compact {

// ---------------------------------------------------------------------------
// 1. eval_micro14 (14 lines, portable C++, zero LUT, zero SIMD, zero popcount)
//
// Borrow-guarded 4-lane drop_low strips the lowest 4 cards from every suit in
// parallel: setting bit 15 of each lane prevents borrows from crossing suits,
// so any suit with >= 5 cards stays non-zero, and the number of leftover bits
// in f (1, 2, or 3) tells the flush trim loop how many low bits to clear.
// ---------------------------------------------------------------------------
[[gnu::always_inline]] inline uint32_t eval_micro14(uint64_t h) noexcept {
    auto msb = [](uint32_t x) { return 0x80000000u >> __builtin_clz(x); };
    auto str = [&](uint32_t m) { m = m << 1 | m >> 12; uint32_t b = m & m >> 1; return msb((m & (b & b >> 2) << 4) | 1u) >> 1; };
    uint64_t f = h;
    for (int i = 0; i < 4; ++i) f &= (f | 0x8000800080008000ull) - 0x0001000100010001ull;
    if (f) {
        int sh = __builtin_ctzll(f) & ~15; uint32_t s = uint16_t(h >> sh), g = uint16_t(f >> sh), sf = str(s);
        if (sf) return 8u << 26 | sf << 13;
        while ((g &= g - 1)) s &= s - 1;
        return 5u << 26 | s << 13;
    }
    uint64_t p = h & h >> 16, q = h | h >> 16;
    uint16_t a = p, c = p >> 32, b = q, d = q >> 32, u = a | c, v = b & d;
    uint32_t r1 = b | d, r2 = u | v, r3 = u & v, r4 = a & c, lo = r2 & (r2 - 1), p3 = lo & (lo - 1);
    if (r4 | (lo ? r3 : 0u)) { uint32_t t = r4 ? r4 : msb(r3); return (6u + !!r4) << 26 | t << 13 | msb((r4 ? r1 : r2) ^ t); }
    if (uint32_t st = str(r1)) return 4u << 26 | st << 13;
    uint32_t pri = p3 ? lo : r2, k = r1 ^ pri; k &= k - 1; k &= k - !p3;
    return (uint32_t(!!r2) + !!lo + 2u * !!r3) << 26 | pri << 13 | k;
}

// ---------------------------------------------------------------------------
// 2. eval_fpu_portable (17 lines, zero __builtin_*, zero SIMD, zero LUT)
//
// Uses the IEEE-754 float normalizer in the FPU as a hardware priority encoder:
// converting a positive 13-bit integer to float puts 127 + floor(log2(x)) into
// exponent bits 23..30, giving msb(x) without clz or any compiler builtin.
// ---------------------------------------------------------------------------
[[gnu::always_inline]] inline uint32_t eval_fpu_portable(uint64_t h) noexcept {
    auto msb = [](uint32_t x) { return 1u << ((std::bit_cast<uint32_t>(float(x)) >> 23) - 127u); };
    auto str = [&](uint32_t m) {
        m = m << 1 | m >> 12; uint32_t b = m & m >> 1;
        return msb((m & (b & b >> 2) << 4) | 1u) >> 1;
    };
    uint64_t f = h;
    for (int i = 0; i < 4; ++i) f &= (f | 0x8000800080008000ull) - 0x0001000100010001ull;
    if (f) {
        int sh = (f >> 32) ? ((f >> 48) ? 48 : 32) : ((f >> 16) ? 16 : 0);
        uint32_t s = uint16_t(h >> sh), g = uint16_t(f >> sh), sf = str(s);
        if (sf) return 8u << 26 | sf << 13;
        while ((g &= g - 1)) s &= s - 1;
        return 5u << 26 | s << 13;
    }
    uint64_t p = h & h >> 16, q = h | h >> 16;
    uint16_t a = p, c = p >> 32, b = q, d = q >> 32, u = a | c, v = b & d;
    uint32_t r1 = b | d, r2 = u | v, r3 = u & v, r4 = a & c, lo = r2 & (r2 - 1), p3 = lo & (lo - 1);
    if (r4 | (lo ? r3 : 0u)) { uint32_t t = r4 ? r4 : msb(r3); return (6u + !!r4) << 26 | t << 13 | msb((r4 ? r1 : r2) ^ t); }
    if (uint32_t st = str(r1)) return 4u << 26 | st << 13;
    uint32_t pri = p3 ? lo : r2, k = r1 ^ pri; k &= k - 1; k &= k - !p3;
    return (uint32_t(!!r2) + !!lo + 2u * !!r3) << 26 | pri << 13 | k;
}

// ---------------------------------------------------------------------------
// 3. eval_autovec (28 lines, 100% standard portable C++20, zero SIMD intrinsics)
//
// Keeps all lane math strictly in uint16_t, uses the 9-op bitwise-mux
// multiplicity circuit found by stochastic circuit search, runs straight
// detection once on (is_fl ? flush_mask : r1), and stores lo16/hi16 halfwords
// so Clang/GCC auto-vectorize end-to-end (ld4.8h + cnt + bif + st2.8h on arm64,
// or AVX2/AVX-512 on x86) without a single platform-specific intrinsic.
// ---------------------------------------------------------------------------
[[gnu::noinline]] inline void eval_autovec(const uint64_t* __restrict in,
                                           uint32_t* __restrict out,
                                           size_t n) noexcept {
    auto msb = [](uint16_t x) -> uint16_t { return x ? uint16_t(0x8000u >> std::countl_zero(x)) : 0; };
    auto str = [](uint16_t mask) -> uint16_t {
        uint16_t m = uint16_t((mask << 1) | (mask >> 12));
        uint16_t a = m & (m >> 1), b = a & (a >> 2), t = m & uint16_t(b << 4);
        return t ? uint16_t(0x4000u >> std::countl_zero(t)) : 0;
    };
    const uint16_t* p = reinterpret_cast<const uint16_t*>(in);
    uint16_t* o = reinterpret_cast<uint16_t*>(out);
    for (size_t i = 0; i < n; ++i) {
        uint16_t s0 = p[4 * i], s1 = p[4 * i + 1], s2 = p[4 * i + 2], s3 = p[4 * i + 3];
        uint16_t o01 = s0 | s1, a01 = s0 & s1, o013 = s3 | o01, a013 = s3 & a01;
        uint16_t m013 = uint16_t((s3 & o01) | (~s3 & a01));
        uint16_t r1 = s2 | o013, r2 = uint16_t((s2 & o013) | (~s2 & m013));
        uint16_t r3 = uint16_t((s2 & m013) | (~s2 & a013)), r4 = s2 & a013;
        uint16_t c0 = std::popcount(s0), c1 = std::popcount(s1), c2 = std::popcount(s2), c3 = std::popcount(s3);
        uint16_t m0 = c0 >= 5 ? 0xFFFFu : 0u, m1 = c1 >= 5 ? 0xFFFFu : 0u, m2 = c2 >= 5 ? 0xFFFFu : 0u;
        uint16_t is_fl = m0 | m1 | m2 | (c3 >= 5 ? 0xFFFFu : 0u);
        uint16_t fm = m0 ? s0 : (m1 ? s1 : (m2 ? s2 : s3)), fc = m0 ? c0 : (m1 ? c1 : (m2 ? c2 : c3));
        uint16_t f1 = fm & uint16_t(fm - 1), ftop = fc >= 7 ? uint16_t(f1 & (f1 - 1)) : (fc >= 6 ? f1 : fm);
        uint16_t st = str(is_fl ? fm : r1);
        uint16_t lo = r2 & uint16_t(r2 - 1), p3 = lo & uint16_t(lo - 1), pri = p3 ? lo : r2;
        uint16_t k = r1 ^ pri; k &= uint16_t(k - 1); k &= uint16_t(k - uint16_t(p3 == 0 ? 1 : 0));
        uint16_t cat = uint16_t((r2 ? 1u : 0u) + (lo ? 1u : 0u) + (r3 ? 2u : 0u));
        uint16_t sf_fl = st | is_fl;
        cat = sf_fl ? uint16_t(is_fl ? (st ? 8u : 5u) : 4u) : cat;
        pri = sf_fl ? (st ? st : ftop) : pri;
        k = sf_fl ? 0u : k;
        uint16_t is_fhq = (r3 && lo) || r4, t = r4 ? r4 : msb(r3);
        cat = is_fhq ? uint16_t(r4 ? 7u : 6u) : cat;
        pri = is_fhq ? t : pri;
        k = is_fhq ? msb(uint16_t((r4 ? r1 : r2) ^ t)) : k;
        o[2 * i] = uint16_t(k | (pri << 13));
        o[2 * i + 1] = uint16_t((pri >> 3) | (cat << 10));
    }
}

#if defined(__ARM_NEON)
// ---------------------------------------------------------------------------
// 4. eval_compact_scalar (21 lines, NEON flush check + compact scalar body)
// ---------------------------------------------------------------------------
[[gnu::always_inline]] inline uint32_t eval_compact_scalar(uint64_t h) noexcept {
    auto msb = [](uint32_t x) { return 0x80000000u >> __builtin_clz(x); };
    auto str = [&](uint32_t m) {
        m = (m << 1) | (m >> 12);
        uint32_t b = m & (m >> 1);
        return msb((m & ((b & (b >> 2)) << 4)) | 1u) >> 1;
    };
    uint16x4_t cnt = vpaddl_u8(vcnt_u8(vreinterpret_u8_u64(vcreate_u64(h))));
    if (uint64_t f = vget_lane_u64(vreinterpret_u64_u16(vcge_u16(cnt, vdup_n_u16(5))), 0)) {
        uint32_t s = uint16_t(h >> __builtin_ctzll(f));
        if (uint32_t sf = str(s)) return (8u << 26) | (sf << 13);
        while (__builtin_popcount(s) > 5) s &= s - 1;
        return (5u << 26) | (s << 13);
    }
    uint64_t p = h & (h >> 16), q = h | (h >> 16);
    uint16_t a = p, c = p >> 32, b = q, d = q >> 32, u = a | c, v = b & d;
    uint32_t r1 = b | d, r2 = u | v, r3 = u & v, r4 = a & c, lo = r2 & (r2 - 1);
    if (r4 | (lo ? r3 : 0u)) {
        uint32_t t = r4 ? r4 : msb(r3);
        return ((6u + (r4 != 0)) << 26) | (t << 13) | msb((r4 ? r1 : r2) ^ t);
    }
    if (uint32_t st = str(r1)) return (4u << 26) | (st << 13);
    uint32_t p3 = lo & (lo - 1), pri = p3 ? lo : r2, k = r1 ^ pri;
    k &= k - 1;
    k &= k - uint32_t(!p3);
    return ((uint32_t(r2 != 0) + (lo != 0) + 2u * (r3 != 0)) << 26) | (pri << 13) | k;
}

// ---------------------------------------------------------------------------
// 5. eval_tiny_neon_batch (38 lines, single-pass branchless 8-wide NEON)
//
// Breaks 1 billion hands/s on one core in 38 lines with no second pass.
// ---------------------------------------------------------------------------
[[gnu::noinline]] inline void eval_tiny_neon_batch(const uint64_t* __restrict in,
                                                   uint32_t* __restrict out,
                                                   size_t n) noexcept {
    auto vdrop = [](uint16x8_t x) { return vandq_u16(x, vsubq_u16(x, vdupq_n_u16(1))); };
    auto vpop = [](uint16x8_t x) { return vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u16(x))); };
    auto vmsb = [](uint16x8_t x) { return vshlq_u16(vdupq_n_u16(0x8000u), vnegq_s16(vreinterpretq_s16_u16(vclzq_u16(x)))); };
    auto vstr = [](uint16x8_t mask) {
        uint16x8_t m = vsliq_n_u16(vshrq_n_u16(mask, 12), mask, 1), a = vandq_u16(m, vshrq_n_u16(m, 1));
        uint16x8_t t = vandq_u16(m, vshlq_n_u16(vandq_u16(a, vshrq_n_u16(a, 2)), 4));
        return vshlq_u16(vdupq_n_u16(0x4000u), vnegq_s16(vreinterpretq_s16_u16(vclzq_u16(t))));
    };
    const uint16x8_t zero = vdupq_n_u16(0), two = vdupq_n_u16(2), four = vdupq_n_u16(4);
    const uint16x8_t five = vdupq_n_u16(5), six = vdupq_n_u16(6), seven = vdupq_n_u16(7), eight = vdupq_n_u16(8);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint16x8x4_t t = vld4q_u16(reinterpret_cast<const uint16_t*>(in + i));
        uint16x8_t s0 = t.val[0], s1 = t.val[1], s2 = t.val[2], s3 = t.val[3];
        uint16x8_t o01 = vorrq_u16(s0, s1), a01 = vandq_u16(s0, s1);
        uint16x8_t o013 = vorrq_u16(s3, o01), a013 = vandq_u16(s3, a01), m013 = vbslq_u16(s3, o01, a01);
        uint16x8_t r1 = vorrq_u16(s2, o013), r2 = vbslq_u16(s2, o013, m013);
        uint16x8_t r3 = vbslq_u16(s2, m013, a013), r4 = vandq_u16(s2, a013);
        uint16x8_t c0 = vpop(s0), c1 = vpop(s1), c2 = vpop(s2), c3 = vpop(s3);
        uint16x8_t m0 = vcgeq_u16(c0, five), m1 = vcgeq_u16(c1, five), m2 = vcgeq_u16(c2, five);
        uint16x8_t is_fl = vorrq_u16(vorrq_u16(m0, m1), vorrq_u16(m2, vcgeq_u16(c3, five)));
        uint16x8_t fm = vbslq_u16(m0, s0, vbslq_u16(m1, s1, vbslq_u16(m2, s2, s3)));
        uint16x8_t fc = vbslq_u16(m0, c0, vbslq_u16(m1, c1, vbslq_u16(m2, c2, c3)));
        uint16x8_t fd1 = vdrop(fm), ftop = vbslq_u16(vcgeq_u16(fc, six), vbslq_u16(vcgeq_u16(fc, seven), vdrop(fd1), fd1), fm);
        uint16x8_t st = vstr(vbslq_u16(is_fl, fm, r1)), is_st = vtstq_u16(st, st);
        uint16x8_t lo = vdrop(r2), has_lo = vtstq_u16(lo, lo), no3 = vceqq_u16(vdrop(lo), zero);
        uint16x8_t pri = vbslq_u16(no3, r2, lo), tr = vdrop(veorq_u16(r1, pri));
        uint16x8_t sec = vandq_u16(tr, vaddq_u16(tr, no3));
        uint16x8_t cat = vsubq_u16(vsubq_u16(vandq_u16(vtstq_u16(r3, r3), two), vtstq_u16(r2, r2)), has_lo);
        uint16x8_t sf_fl = vorrq_u16(is_st, is_fl);
        cat = vbslq_u16(sf_fl, vbslq_u16(is_fl, vbslq_u16(is_st, eight, five), four), cat);
        pri = vbslq_u16(sf_fl, vbslq_u16(is_st, st, ftop), pri);
        sec = vbicq_u16(sec, sf_fl);
        uint16x8_t is_q = vtstq_u16(r4, r4), is_fhq = vorrq_u16(vandq_u16(vtstq_u16(r3, r3), has_lo), is_q);
        uint16x8_t fp = vbslq_u16(is_q, r4, vmsb(r3)), fs = vmsb(veorq_u16(vbslq_u16(is_q, r1, r2), fp));
        cat = vbslq_u16(is_fhq, vbslq_u16(is_q, seven, six), cat);
        pri = vbslq_u16(is_fhq, fp, pri);
        sec = vbslq_u16(is_fhq, fs, sec);
        uint16x8x2_t pk; pk.val[0] = vsliq_n_u16(sec, pri, 13); pk.val[1] = vsliq_n_u16(vshrq_n_u16(pri, 3), cat, 10);
        vst2q_u16(reinterpret_cast<uint16_t*>(out + i), pk);
    }
    for (; i < n; ++i) out[i] = eval_micro14(in[i]);
}
#endif

} // namespace palmistry_compact
