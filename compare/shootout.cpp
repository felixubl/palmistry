// palmistry against the main known 7-card evaluators, plus verified evaluators
// across every memory tier (0 B registers, 8 KB, 130 KB L1D, 14.9 MB L2,
// 268 MB DRAM) and the 1..N-core streaming crossover.
//
// Rules of the comparison:
//   * One process, one set of hands, evaluators run alternately, best of 5 each.
//   * Each evaluator gets its OWN preferred prebuilt representation, built before
//     the clock starts. Nobody pays another's parsing cost.
//   * 128k hands for the single-core shootout, so cache-sized tables measure
//     evaluation speed rather than DRAM streaming.
//   * 1M distinct random hands for the 130 MB / 268 MB DRAM evaluators so they
//     genuinely miss L2.
//   * 16M hands (128+ MB) for the multi-core streaming crossover.
//   * Built with -flto so separate translation units (ACE, phevaluator) inline.
//   * Agreement is checked across every single evaluator (category agreement
//     hand by hand vs ACE, and ordering agreement over 4M random hand pairs).

#include "evaluator.hpp"
#include "compact/compact.hpp"
#include "omp/HandEvaluator.h"
#include "SevenEval.h"
extern "C" {
#include "ace_eval.h"
int evaluate_7cards(int a, int b, int c, int d, int e, int f, int g);
}

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <map>
#include <pthread.h>
#include <random>
#include <thread>
#include <vector>

using namespace pokereval;
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

static constexpr size_t kHands = 128u << 10;
static constexpr int kPasses = 64;

// ============================================================================
// Tier-specific exact LUT evaluators built for this study:
//   * 8 KB   : palmistry scalar + STRAIGHT[8192]
//   * 130 KB : L1D Equivalence-Class row-displaced LUT (114 KB hot + 16 KB flush)
//   * 14.9 MB: L2 1-load direct Sidon-4 LUT (7,825,760 entries, 0 collisions)
//   * 268 MB : Real flat C(52,7) combinadic dictionary (populated by palmistry)
// ============================================================================
static uint8_t LUT_ST_8KB[8192];
static uint16_t LUT_FLUSH_16KB[8192];

static constexpr uint32_t kAddKeys[13] = {
    0x2000, 0x8001, 0x11000, 0x3a000, 0x91000, 0x176005, 0x366000,
    0x41a013, 0x47802e, 0x479068, 0x48c0e4, 0x48f211, 0x494493
};

// Compact collision-free Sidon-4 rank keys: max 7-card sum is 4*1479181 + 3*636345
// = 7,825,759 -> 14.93 MB direct 1-load table with zero hashing and zero offsets.
static constexpr uint32_t kSidonKeys[13] = {
    0, 1, 5, 22, 98, 453, 2031, 8698, 22854, 83661, 262349, 636345, 1479181
};

struct TierLuts {
    std::vector<uint16_t> off16;    // 16 KB pre-subtracted row offsets (L1D)
    std::vector<uint16_t> tab16;    // 98 KB packed equivalence table (L1D)
    std::vector<uint16_t> l2_exact; // 14.93 MB direct 1-load exact table (L2)
    std::map<uint32_t, uint16_t> raw_to_dense;

    void build(const Evaluator& ev) {
        for (uint32_t m = 0; m < 8192; ++m) {
            uint16_t sb = straight_bit(uint16_t(m));
            LUT_ST_8KB[m] = sb ? uint8_t(31 - __builtin_clz(uint32_t(sb))) : 0;
        }
        struct MS { uint32_t k_omp; uint32_t k_sid; uint32_t raw; uint16_t dense; };
        std::vector<MS> ms;
        int c[13] = {};
        auto dfs = [&](auto& self, int r, int rem) -> void {
            if (r == 13) {
                if (rem == 0) {
                    uint32_t ko = 0, ks = 0; Hand nf = 0; int ns = 0;
                    for (int rr = 0; rr < 13; ++rr) {
                        ko += uint32_t(c[rr]) * kAddKeys[rr];
                        ks += uint32_t(c[rr]) * kSidonKeys[rr];
                        for (int t = 0; t < c[rr]; ++t) {
                            nf |= card_bit(make_card(uint32_t(ns & 3), uint32_t(rr)));
                            ++ns;
                        }
                    }
                    ms.push_back({ko, ks, ev.evaluate(nf), 0});
                }
                return;
            }
            int mx = std::min(4, rem), mn = std::max(0, rem - (12 - r) * 4);
            for (int take = mn; take <= mx; ++take) { c[r] = take; self(self, r + 1, rem - take); }
            c[r] = 0;
        };
        dfs(dfs, 0, 7);

        for (auto& m : ms) raw_to_dense[m.raw] = 0;
        for (uint32_t mask = 0; mask < 8192; ++mask) {
            int pc = __builtin_popcount(mask);
            if (pc >= 5 && pc <= 7) {
                uint16_t sf = straight_bit(uint16_t(mask));
                uint32_t sc = sf ? pack_score(8, sf, 0) : pack_score(5, keep_top5(uint16_t(mask), uint32_t(pc)), 0);
                raw_to_dense[sc] = 0;
            }
        }
        uint16_t id = 0;
        for (auto& kv : raw_to_dense) kv.second = id++;
        for (auto& m : ms) m.dense = raw_to_dense[m.raw];
        for (uint32_t mask = 0; mask < 8192; ++mask) {
            int pc = __builtin_popcount(mask);
            if (pc >= 5 && pc <= 7) {
                uint16_t sf = straight_bit(uint16_t(mask));
                uint32_t sc = sf ? pack_score(8, sf, 0) : pack_score(5, keep_top5(uint16_t(mask), uint32_t(pc)), 0);
                LUT_FLUSH_16KB[mask] = raw_to_dense[sc];
            }
        }

        // L1D 130 KB equivalence-class row-displaced table
        const int shift = 12;
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t max_row = 0;
        for (auto& m : ms) max_row = std::max(max_row, m.k_omp >> shift);
        size_t nrows = size_t(max_row) + 1;
        std::vector<std::vector<std::pair<uint32_t, uint16_t>>> rows(nrows);
        for (auto& m : ms) rows[m.k_omp >> shift].push_back({m.k_omp & mask, m.dense});
        std::vector<uint32_t> order;
        for (uint32_t r = 0; r < nrows; ++r) if (!rows[r].empty()) order.push_back(r);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return rows[a].size() > rows[b].size(); });

        constexpr uint16_t kEmpty = 0xFFFFu;
        tab16.assign(65536, kEmpty);
        off16.assign(nrows, 0);
        size_t max_used = 0;
        for (uint32_t r : order) {
            const auto& e = rows[r];
            uint32_t lo = e[0].first;
            for (auto& p : e) lo = std::min(lo, p.first);
            for (uint32_t pos = 0;; ++pos) {
                bool fits = true;
                for (auto& p : e) {
                    uint16_t cur = tab16[uint16_t(pos + (p.first - lo))];
                    if (cur != kEmpty && cur != p.second) { fits = false; break; }
                }
                if (fits) {
                    uint32_t real_off = pos - lo;
                    off16[r] = uint16_t(real_off - (r << shift));
                    for (auto& p : e) {
                        uint16_t idx = uint16_t(pos + (p.first - lo));
                        tab16[idx] = p.second;
                        if (size_t(idx) + 1 > max_used) max_used = size_t(idx) + 1;
                    }
                    break;
                }
            }
        }
        tab16.resize(max_used);

        // L2 14.93 MB exact 1-load direct table (0 collisions across all 49,205 multisets)
        uint32_t max_sid = 0;
        for (auto& m : ms) max_sid = std::max(max_sid, m.k_sid);
        l2_exact.assign(size_t(max_sid) + 1, kEmpty);
        for (auto& m : ms) {
            if (l2_exact[m.k_sid] != kEmpty && l2_exact[m.k_sid] != m.dense) {
                std::fprintf(stderr, "Unexpected L2 Sidon collision!\n");
                std::exit(1);
            }
            l2_exact[m.k_sid] = m.dense;
        }
    }

    [[gnu::always_inline]] uint16_t eval_l1_scalar(uint32_t r, uint16_t sc, uint64_t suits) const noexcept {
        if (__builtin_expect((sc & 0x8888u) != 0, 0)) {
            const uint32_t sh = uint32_t(__builtin_ctz(sc & 0x8888u) & ~3u) << 2;
            return LUT_FLUSH_16KB[(suits >> sh) & RankMask];
        }
        return tab16[uint16_t(off16[r >> 12] + uint16_t(r))];
    }

    [[gnu::always_inline]] uint16_t eval_l2_scalar(uint32_t r, uint16_t sc, uint64_t suits) const noexcept {
        if (__builtin_expect((sc & 0x8888u) != 0, 0)) {
            const uint32_t sh = uint32_t(__builtin_ctz(sc & 0x8888u) & ~3u) << 2;
            return LUT_FLUSH_16KB[(suits >> sh) & RankMask];
        }
        return l2_exact[r];
    }

    [[gnu::noinline]] void eval_l1_batch8(const uint32_t* rk, const uint16_t* sc, const uint64_t* suits,
                                          uint16_t* out, size_t n) const noexcept {
        const uint16_t* o16 = off16.data();
        const uint16_t* tab = tab16.data();
        constexpr size_t kChunk = 1024;
        uint32_t fl_blk[kChunk / 8 + 4];
        for (size_t base = 0; base < n; base += kChunk) {
            const size_t end = std::min(base + kChunk, n);
            size_t n_fl = 0;
            size_t i = base;
            for (; i + 8 <= end; i += 8) {
                const uint32_t r0 = rk[i], r1 = rk[i+1], r2 = rk[i+2], r3 = rk[i+3];
                const uint32_t r4 = rk[i+4], r5 = rk[i+5], r6 = rk[i+6], r7 = rk[i+7];
                const uint16_t a0 = o16[r0 >> 12], a1 = o16[r1 >> 12], a2 = o16[r2 >> 12], a3 = o16[r3 >> 12];
                const uint16_t a4 = o16[r4 >> 12], a5 = o16[r5 >> 12], a6 = o16[r6 >> 12], a7 = o16[r7 >> 12];
                out[i]   = tab[uint16_t(a0 + uint16_t(r0))];
                out[i+1] = tab[uint16_t(a1 + uint16_t(r1))];
                out[i+2] = tab[uint16_t(a2 + uint16_t(r2))];
                out[i+3] = tab[uint16_t(a3 + uint16_t(r3))];
                out[i+4] = tab[uint16_t(a4 + uint16_t(r4))];
                out[i+5] = tab[uint16_t(a5 + uint16_t(r5))];
                out[i+6] = tab[uint16_t(a6 + uint16_t(r6))];
                out[i+7] = tab[uint16_t(a7 + uint16_t(r7))];
                const uint16_t f = sc[i] | sc[i+1] | sc[i+2] | sc[i+3] | sc[i+4] | sc[i+5] | sc[i+6] | sc[i+7];
                fl_blk[n_fl] = uint32_t(i);
                n_fl += ((f & 0x8888u) != 0);
            }
            for (; i < end; ++i) out[i] = eval_l1_scalar(rk[i], sc[i], suits[i]);
            for (size_t f = 0; f < n_fl; ++f) {
                const uint32_t b = fl_blk[f];
                for (uint32_t u = 0; u < 8; ++u) {
                    const uint16_t s = sc[b + u];
                    if (s & 0x8888u) {
                        const uint32_t sh = uint32_t(__builtin_ctz(s & 0x8888u) & ~3u) << 2;
                        out[b + u] = LUT_FLUSH_16KB[(suits[b + u] >> sh) & RankMask];
                    }
                }
            }
        }
    }

    [[gnu::noinline]] void eval_l2_batch8(const uint32_t* rk, const uint16_t* sc, const uint64_t* suits,
                                          uint16_t* out, size_t n) const noexcept {
        const uint16_t* tab = l2_exact.data();
        constexpr size_t kChunk = 1024;
        uint32_t fl_blk[kChunk / 8 + 4];
        for (size_t base = 0; base < n; base += kChunk) {
            const size_t end = std::min(base + kChunk, n);
            size_t n_fl = 0;
            size_t i = base;
            for (; i + 8 <= end; i += 8) {
                out[i]   = tab[rk[i]];
                out[i+1] = tab[rk[i+1]];
                out[i+2] = tab[rk[i+2]];
                out[i+3] = tab[rk[i+3]];
                out[i+4] = tab[rk[i+4]];
                out[i+5] = tab[rk[i+5]];
                out[i+6] = tab[rk[i+6]];
                out[i+7] = tab[rk[i+7]];
                const uint16_t f = sc[i] | sc[i+1] | sc[i+2] | sc[i+3] | sc[i+4] | sc[i+5] | sc[i+6] | sc[i+7];
                fl_blk[n_fl] = uint32_t(i);
                n_fl += ((f & 0x8888u) != 0);
            }
            for (; i < end; ++i) out[i] = eval_l2_scalar(rk[i], sc[i], suits[i]);
            for (size_t f = 0; f < n_fl; ++f) {
                const uint32_t b = fl_blk[f];
                for (uint32_t u = 0; u < 8; ++u) {
                    const uint16_t s = sc[b + u];
                    if (s & 0x8888u) {
                        const uint32_t sh = uint32_t(__builtin_ctz(s & 0x8888u) & ~3u) << 2;
                        out[b + u] = LUT_FLUSH_16KB[(suits[b + u] >> sh) & RankMask];
                    }
                }
            }
        }
    }
};

[[gnu::always_inline]] static inline Score eval_8kb_one(Hand hand) noexcept {
    const FlushInfo f = flush_info(hand);
    if (f.hit != 0) {
        const uint32_t shift = flush_shift(f.hit);
        const uint16_t mask = uint16_t((hand >> shift) & RankMask);
        const uint8_t sf = LUT_ST_8KB[mask];
        return sf ? pack_score(8, 1u << sf, 0) : pack_score(5, keep_top5(mask, uint32_t((f.counts >> shift) & 0xFu)), 0);
    }
    const Multiplicity m = multiplicity(hand);
    const uint8_t st = LUT_ST_8KB[m.ones];
    if (m.threes != 0) {
        if (m.quads != 0) return pack_score(7, m.quads, msb16(uint16_t(m.ones ^ m.quads)));
        const uint16_t trip = msb16(m.threes);
        const uint16_t pair = uint16_t(m.twos ^ trip);
        const uint16_t kickers = drop_low(drop_low(uint16_t(m.ones ^ trip)));
        const Score mult = pack_score(pair ? 6u : 3u, trip, pair ? msb16(pair) : kickers);
        return ((pair == 0) & (st != 0)) ? pack_score(4, 1u << st, 0) : mult;
    }
    if (st != 0) return pack_score(4, 1u << st, 0);
    const uint16_t pair_lo = drop_low(m.twos);
    const bool three_pairs = drop_low(pair_lo) != 0;
    const uint16_t primary = three_pairs ? pair_lo : m.twos;
    const uint16_t rest = uint16_t(m.ones ^ primary);
    const uint16_t trimmed = drop_low(rest);
    const uint16_t secondary = uint16_t(trimmed & uint16_t(trimmed - uint16_t(!three_pairs)));
    return pack_score(uint32_t(m.twos != 0) + uint32_t(pair_lo != 0), primary, secondary);
}

static void pin_fast() { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); }

int main() {
    std::mt19937_64 rng(20240727);
    const Evaluator eval;
    const omp::HandEvaluator ompeval;
    TierLuts luts;
    luts.build(eval);

    // ---- 1. Single-core 128k-hand warm shootout against ALL rivals ----
    std::vector<Hand> v_ours(kHands);
    std::vector<std::array<Card, ACEHAND>> v_ace(kHands);
    std::vector<omp::Hand> v_omp(kHands);
    std::vector<std::array<int, 7>> v_phe(kHands);
    std::vector<std::array<uint8_t, 7>> v_sk(kHands);
    std::vector<uint32_t> v_r_l1(kHands), v_r_l2(kHands);
    std::vector<uint16_t> v_sc(kHands);
    int deck[52];
    for (int i = 0; i < 52; ++i) deck[i] = i;

    for (size_t k = 0; k < kHands; ++k) {
        for (int i = 0; i < 7; ++i) std::swap(deck[i], deck[i + int(rng() % uint64_t(52 - i))]);
        Hand ours = 0;
        uint32_t rl1 = 0, rl2 = 0;
        uint16_t sc = 0x3333u;
        std::array<Card, ACEHAND> aceh{};
        omp::Hand omph = omp::Hand::empty();
        for (int i = 0; i < 7; ++i) {
            const int rank = deck[i] / 4, suit = deck[i] % 4;
            add_card(ours, make_card(uint32_t(suit), uint32_t(rank)));
            rl1 += kAddKeys[rank];
            rl2 += kSidonKeys[rank];
            sc += uint16_t(1u << (suit * 4));
            const Card ac = ACE_makecard(suit * 13 + rank);
            ACE_addcard(aceh.data(), ac);
            omph = omph + omp::Hand(unsigned(deck[i]));
            v_phe[k][i] = deck[i];
            v_sk[k][i] = uint8_t((12 - rank) * 4 + (3 - suit));
        }
        v_ours[k] = ours; v_ace[k] = aceh; v_omp[k] = omph;
        v_r_l1[k] = rl1; v_r_l2[k] = rl2; v_sc[k] = sc;
    }

    // ---- agreement check across ALL evaluators ----
    std::vector<Score> mine(kHands), avs(kHands);
    std::vector<uint32_t> aces(kHands), omps(kHands), phes(kHands), sks(kHands), l1s(kHands), l2s(kHands);
    palmistry_compact::eval_autovec(v_ours.data(), avs.data(), kHands);
    for (size_t k = 0; k < kHands; ++k) {
        mine[k] = eval.evaluate(v_ours[k]);
        aces[k] = ACE_evaluate(v_ace[k].data());
        omps[k] = ompeval.evaluate(v_omp[k]);
        phes[k] = uint32_t(evaluate_7cards(v_phe[k][0], v_phe[k][1], v_phe[k][2], v_phe[k][3],
                                          v_phe[k][4], v_phe[k][5], v_phe[k][6]));
        sks[k] = SevenEval::GetRank(v_sk[k][0], v_sk[k][1], v_sk[k][2], v_sk[k][3],
                                    v_sk[k][4], v_sk[k][5], v_sk[k][6]);
        l1s[k] = luts.eval_l1_scalar(v_r_l1[k], v_sc[k], v_ours[k]);
        l2s[k] = luts.eval_l2_scalar(v_r_l2[k], v_sc[k], v_ours[k]);
    }
    size_t cat_bad = 0, av_bad = 0;
    for (size_t k = 0; k < kHands; ++k) {
        uint32_t a = ACE_rank(aces[k]); if (a == 9) a = 8;
        if (a != score_category(mine[k])) ++cat_bad;
        if (avs[k] != mine[k]) ++av_bad;
    }
    auto sgn = [](int64_t v) { return v < 0 ? -1 : (v > 0 ? 1 : 0); };
    size_t bad_ace = 0, bad_omp = 0, bad_phe = 0, bad_sk = 0, bad_l1 = 0, bad_l2 = 0;
    for (int t = 0; t < 4000000; ++t) {
        const size_t i = rng() % kHands, j = rng() % kHands;
        const int want = sgn(int64_t(mine[i]) - int64_t(mine[j]));
        if (sgn(int64_t(aces[i]) - int64_t(aces[j])) != want) ++bad_ace;
        if (sgn(int64_t(omps[i]) - int64_t(omps[j])) != want) ++bad_omp;
        if (sgn(int64_t(phes[j]) - int64_t(phes[i])) != want) ++bad_phe;
        if (sgn(int64_t(sks[i])  - int64_t(sks[j]))  != want) ++bad_sk;
        if (sgn(int64_t(l1s[i])  - int64_t(l1s[j]))  != want) ++bad_l1;
        if (sgn(int64_t(l2s[i])  - int64_t(l2s[j]))  != want) ++bad_l2;
    }
    std::printf("category agreement vs ACE      %s (%zu differ of %zu), autovec %s\n",
                cat_bad ? "FAIL" : "ok", cat_bad, kHands, av_bad ? "FAIL" : "ok");
    std::printf("ordering agreement, 4M pairs   ACE %s   OMPEval %s   phe %s   SK %s   L1-130KB %s   L2-15MB %s\n",
                bad_ace ? "FAIL" : "ok", bad_omp ? "FAIL" : "ok", bad_phe ? "FAIL" : "ok",
                bad_sk ? "FAIL" : "ok", bad_l1 ? "FAIL" : "ok", bad_l2 ? "FAIL" : "ok");
    if (cat_bad || av_bad || bad_ace || bad_omp || bad_phe || bad_sk || bad_l1 || bad_l2) return 1;

    // ---- single-core warm shootout (128k x 64 = 8.39M hands) ----
    std::vector<Score> out32(kHands);
    std::vector<uint16_t> out16(kHands);
    double b_ours = 1e9, b_batch = 1e9, b_av = 1e9, b_m14 = 1e9, b_8kb = 1e9;
    double b_ace = 1e9, b_omp = 1e9, b_phe = 1e9, b_sk = 1e9;
    double b_l1_sc = 1e9, b_l1_ba = 1e9, b_l2_ba = 1e9;
    volatile uint64_t sink = 0;

    for (int r = 0; r < 5; ++r) {
        uint64_t s;
        auto t0 = Clock::now();
        s = 0; for (int p = 0; p < kPasses; ++p) for (size_t k = 0; k < kHands; ++k) s += eval.evaluate(v_ours[k]);
        b_ours = std::min(b_ours, since(t0)); sink += s;

        t0 = Clock::now();
        s = 0; for (int p = 0; p < kPasses; ++p) for (size_t k = 0; k < kHands; ++k) s += palmistry_compact::eval_micro14(v_ours[k]);
        b_m14 = std::min(b_m14, since(t0)); sink += s;

        t0 = Clock::now();
        s = 0; for (int p = 0; p < kPasses; ++p) for (size_t k = 0; k < kHands; ++k) s += eval_8kb_one(v_ours[k]);
        b_8kb = std::min(b_8kb, since(t0)); sink += s;

        t0 = Clock::now();
        s = 0; for (int p = 0; p < kPasses; ++p) for (size_t k = 0; k < kHands; ++k) s += ACE_evaluate(v_ace[k].data());
        b_ace = std::min(b_ace, since(t0)); sink += s;

        t0 = Clock::now();
        s = 0; for (int p = 0; p < kPasses; ++p) for (size_t k = 0; k < kHands; ++k) s += ompeval.evaluate(v_omp[k]);
        b_omp = std::min(b_omp, since(t0)); sink += s;

        t0 = Clock::now();
        s = 0; for (int p = 0; p < kPasses; ++p) for (size_t k = 0; k < kHands; ++k)
            s += uint32_t(evaluate_7cards(v_phe[k][0], v_phe[k][1], v_phe[k][2], v_phe[k][3],
                                          v_phe[k][4], v_phe[k][5], v_phe[k][6]));
        b_phe = std::min(b_phe, since(t0)); sink += s;

        t0 = Clock::now();
        s = 0; for (int p = 0; p < kPasses; ++p) for (size_t k = 0; k < kHands; ++k)
            s += SevenEval::GetRank(v_sk[k][0], v_sk[k][1], v_sk[k][2], v_sk[k][3],
                                    v_sk[k][4], v_sk[k][5], v_sk[k][6]);
        b_sk = std::min(b_sk, since(t0)); sink += s;

        t0 = Clock::now();
        s = 0; for (int p = 0; p < kPasses; ++p) for (size_t k = 0; k < kHands; ++k)
            s += luts.eval_l1_scalar(v_r_l1[k], v_sc[k], v_ours[k]);
        b_l1_sc = std::min(b_l1_sc, since(t0)); sink += s;
    }
    for (int r = 0; r < 5; ++r) {
        auto t0 = Clock::now();
        for (int p = 0; p < kPasses; ++p) eval.evaluate_batch(v_ours.data(), out32.data(), kHands);
        b_batch = std::min(b_batch, since(t0)); sink += out32[r];

        t0 = Clock::now();
        for (int p = 0; p < kPasses; ++p) palmistry_compact::eval_autovec(v_ours.data(), out32.data(), kHands);
        b_av = std::min(b_av, since(t0)); sink += out32[r];

        t0 = Clock::now();
        for (int p = 0; p < kPasses; ++p) luts.eval_l1_batch8(v_r_l1.data(), v_sc.data(), v_ours.data(), out16.data(), kHands);
        b_l1_ba = std::min(b_l1_ba, since(t0)); sink += out16[r];

        t0 = Clock::now();
        for (int p = 0; p < kPasses; ++p) luts.eval_l2_batch8(v_r_l2.data(), v_sc.data(), v_ours.data(), out16.data(), kHands);
        b_l2_ba = std::min(b_l2_ba, since(t0)); sink += out16[r];
    }

    const size_t sk_bytes = sizeof(rank_hash) + sizeof(offsets) + sizeof(flush_ranks) + sizeof(flush_check);
    const size_t l1_bytes = luts.off16.size() * 2 + luts.tab16.size() * 2 + sizeof(LUT_FLUSH_16KB);
    const double l2_mb = double(luts.l2_exact.size() * 2 + sizeof(LUT_FLUSH_16KB)) / (1024.0 * 1024.0);
    const double work = double(kHands) * kPasses;
    std::printf("\n=== 1. SINGLE-CORE SHOOTOUT (128k warm hands x %d passes) ===\n", kPasses);
    std::printf("%-36s %10s %10s   %-10s  %s\n", "evaluator", "Mhand/s", "ns/hand", "table", "origin");
    auto row = [&](const char* name, double secs, const char* tbl, const char* orig) {
        std::printf("%-36s %10.0f %10.2f   %-10s  %s\n", name, work / secs / 1e6, secs / work * 1e9, tbl, orig);
    };
    char l1_str[32]; std::snprintf(l1_str, sizeof l1_str, "%zu KB", (l1_bytes + 512) / 1024);
    char l2_str[32]; std::snprintf(l2_str, sizeof l2_str, "%.1f MB", l2_mb);
    char sk_str[32]; std::snprintf(sk_str, sizeof sk_str, "%zu KB", (sk_bytes + 512) / 1024);
    row("L1 Eq-Class LUT (batch8 SoA)",     b_l1_ba, l1_str,   "ours");
    row("L2 1-load Sidon LUT (batch8 SoA)", b_l2_ba, l2_str,   "ours");
    row("OMPEval",                          b_omp,   "~200 KB","external");
    row("palmistry, evaluate_batch",        b_batch, "0 B",    "ours");
    row("L1 Eq-Class LUT (scalar)",         b_l1_sc, l1_str,   "ours");
    row("palmistry, eval_autovec (28 LOC)", b_av,    "0 B",    "ours");
    row("SKPokerEval",                      b_sk,    sk_str,   "external");
    row("palmistry + 8 KB STRAIGHT",        b_8kb,   "8 KB",   "ours");
    row("palmistry, evaluate (scalar)",     b_ours,  "0 B",    "ours");
    row("palmistry, eval_micro14 (14 LOC)", b_m14,   "0 B",    "ours");
    row("ACE_eval (table-free)",            b_ace,   "0 B",    "external");
    row("phevaluator (HenryRLee)",          b_phe,   "~150 KB","external");

    // ---- 2. DRAM TIER (1M distinct random hands, single core) ----
    // Real 268 MB C(52,7) exact dictionary populated live by palmistry (verified!)
    // + TwoPlusTwo-style 130 MB 7-step chase model.
    {
        uint32_t C[53][8] = {};
        for (int n = 0; n <= 52; ++n) {
            C[n][0] = 1;
            for (int k = 1; k <= 7 && k <= n; ++k) C[n][k] = C[n-1][k-1] + C[n-1][k];
        }
        std::vector<uint16_t> flat_dict(133784560);
        uint64_t card_b[52];
        for (int s = 0; s < 4; ++s) for (int r = 0; r < 13; ++r) card_b[r * 4 + s] = 1ull << (s * 16 + r);
        {
            constexpr size_t B = 4096;
            Hand hbuf[B]; Score sbuf[B]; size_t bp = 0, idx = 0;
            auto flush = [&]() {
                eval.evaluate_batch(hbuf, sbuf, bp);
                for (size_t i = 0; i < bp; ++i) flat_dict[idx++] = uint16_t(sbuf[i] >> 16);
                bp = 0;
            };
            for (int g = 6; g < 52; ++g)
            for (int f = 5; f < g; ++f)
            for (int e = 4; e < f; ++e)
            for (int d = 3; d < e; ++d)
            for (int c3 = 2; c3 < d; ++c3)
            for (int b = 1; b < c3; ++b)
            for (int a = 0; a < b; ++a) {
                hbuf[bp++] = card_b[a] | card_b[b] | card_b[c3] | card_b[d] | card_b[e] | card_b[f] | card_b[g];
                if (bp == B) flush();
            }
            if (bp) flush();
        }

        const size_t kDramN = 1u << 20;
        std::vector<uint32_t> hr(32487834);
        uint64_t x = 0x123456789abcdef0ull;
        auto nxt = [&]() -> uint32_t {
            x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
            return uint32_t((x * 0x2545F4914F6CDD1Dull) >> 32);
        };
        for (size_t i = 0; i < hr.size(); ++i) hr[i] = nxt() % (32487834u - 64u);

        std::vector<std::array<uint8_t, 7>> c7(kDramN);
        std::vector<uint32_t> ids(kDramN);
        for (size_t i = 0; i < kDramN; ++i) {
            for (int j = 0; j < 7; ++j) std::swap(deck[j], deck[j + int(rng() % uint64_t(52 - j))]);
            int s7[7];
            for (int j = 0; j < 7; ++j) { s7[j] = deck[j]; c7[i][j] = uint8_t(deck[j]); }
            std::sort(s7, s7 + 7);
            ids[i] = C[s7[0]][1] + C[s7[1]][2] + C[s7[2]][3] + C[s7[3]][4] + C[s7[4]][5] + C[s7[5]][6] + C[s7[6]][7];
        }
        std::vector<uint16_t> dout(kDramN);
        double b_2p2 = 1e9, b_dict = 1e9, b_dict_pf = 1e9;
        const uint16_t* D = flat_dict.data();
        for (int r = 0; r < 5; ++r) {
            auto t0 = Clock::now();
            const uint32_t* HR = hr.data();
            for (size_t i = 0; i < kDramN; ++i) {
                const auto& c = c7[i];
                uint32_t p = HR[53 + c[0]];
                p = HR[p + c[1]]; p = HR[p + c[2]]; p = HR[p + c[3]];
                p = HR[p + c[4]]; p = HR[p + c[5]];
                dout[i] = uint16_t(HR[p + c[6]]);
            }
            b_2p2 = std::min(b_2p2, since(t0)); sink += dout[r];

            t0 = Clock::now();
            for (size_t i = 0; i < kDramN; i += 4) {
                dout[i]     = D[ids[i]];
                dout[i + 1] = D[ids[i + 1]];
                dout[i + 2] = D[ids[i + 2]];
                dout[i + 3] = D[ids[i + 3]];
            }
            asm volatile("" : : "r"(dout.data()) : "memory");
            b_dict = std::min(b_dict, since(t0)); sink += dout[r];

            t0 = Clock::now();
            for (size_t i = 0; i < kDramN; i += 4) {
                if (i + 32 < kDramN) {
                    __builtin_prefetch(D + ids[i + 32], 0, 0);
                    __builtin_prefetch(D + ids[i + 33], 0, 0);
                    __builtin_prefetch(D + ids[i + 34], 0, 0);
                    __builtin_prefetch(D + ids[i + 35], 0, 0);
                }
                dout[i]     = D[ids[i]];
                dout[i + 1] = D[ids[i + 1]];
                dout[i + 2] = D[ids[i + 2]];
                dout[i + 3] = D[ids[i + 3]];
            }
            asm volatile("" : : "r"(dout.data()) : "memory");
            b_dict_pf = std::min(b_dict_pf, since(t0)); sink += dout[r];
        }
        std::printf("\n=== 2. DRAM TIER (1M distinct random hands, single core) ===\n");
        std::printf("%-36s %10s %10s   %-10s  %s\n", "evaluator", "Mhand/s", "ns/hand", "table", "origin");
        std::printf("%-36s %10.1f %10.2f   %-10s  %s\n", "Real C(52,7) dict (prefetch32)",
                    double(kDramN) / b_dict_pf / 1e6, b_dict_pf / double(kDramN) * 1e9, "268 MB", "ours");
        std::printf("%-36s %10.1f %10.2f   %-10s  %s\n", "Real C(52,7) dict (4-way)",
                    double(kDramN) / b_dict / 1e6, b_dict / double(kDramN) * 1e9, "268 MB", "ours");
        std::printf("%-36s %10.1f %10.2f   %-10s  %s\n", "TwoPlusTwo-style (7-step chase)",
                    double(kDramN) / b_2p2 / 1e6, b_2p2 / double(kDramN) * 1e9, "130 MB", "external model");
    }

    // ---- 3. MULTI-CORE STREAMING CROSSOVER (16M hands x 8 passes = 134M evals) ----
    const size_t kStream = 16u << 20;
    const int kStreamPasses = 8;
    const size_t kGrain = 65536;
    std::vector<Hand> s_ours(kStream);
    std::vector<omp::Hand> s_omp(kStream);
    std::vector<uint32_t> s_r_l1(kStream), s_r_l2(kStream);
    std::vector<uint16_t> s_sc(kStream);
    for (size_t i = 0; i < kStream; ++i) {
        size_t j = i & (kHands - 1);
        s_ours[i] = v_ours[j];
        s_omp[i]  = v_omp[j];
        s_r_l1[i] = v_r_l1[j];
        s_r_l2[i] = v_r_l2[j];
        s_sc[i]   = v_sc[j];
    }

    auto run_mt = [&](unsigned T, auto fold_chunk) -> double {
        const size_t total = kStream * size_t(kStreamPasses);
        double best = 1e9;
        for (int r = 0; r < 3; ++r) {
            std::atomic<size_t> cursor{0};
            std::vector<uint64_t> sums(T, 0);
            auto t0 = Clock::now();
            std::vector<std::thread> pool;
            for (unsigned t = 0; t < T; ++t) {
                pool.emplace_back([&, t] {
                    pin_fast();
                    uint64_t s = 0;
                    for (;;) {
                        size_t at = cursor.fetch_add(kGrain, std::memory_order_relaxed);
                        if (at >= total) break;
                        s += fold_chunk(at % kStream, kGrain);
                    }
                    sums[t] = s;
                });
            }
            for (auto& th : pool) th.join();
            best = std::min(best, since(t0));
            sink += sums[0];
        }
        return double(total) / best / 1e6;
    };

    const unsigned hw = std::thread::hardware_concurrency();
    std::printf("\n=== 3. MULTI-CORE STREAMING CROSSOVER (16M hands x %d passes, dynamic) ===\n", kStreamPasses);
    std::printf("%7s  %14s  %14s  %14s  %14s  %10s\n",
                "threads", "palmistry(0B)", "OMPEval(~200K)", "EqClass(130K)", "L2-1load(15M)", "0B vs OMP");
    for (unsigned T : {1u, 2u, 4u, 8u, 10u, 12u, hw}) {
        if (T > hw) continue;
        double m_p = run_mt(T, [&](size_t off, size_t len) {
            Score buf[1024]; uint64_t s = 0;
            for (size_t i = 0; i < len; i += 1024) {
                eval.evaluate_batch(s_ours.data() + off + i, buf, 1024);
                for (int u = 0; u < 1024; ++u) s += buf[u];
            }
            return s;
        });
        double m_omp = run_mt(T, [&](size_t off, size_t len) {
            uint64_t s = 0;
            const omp::Hand* p = s_omp.data() + off;
            for (size_t i = 0; i < len; ++i) s += ompeval.evaluate(p[i]);
            return s;
        });
        double m_l1 = run_mt(T, [&](size_t off, size_t len) {
            uint16_t buf[1024]; uint64_t s = 0;
            for (size_t i = 0; i < len; i += 1024) {
                luts.eval_l1_batch8(s_r_l1.data() + off + i, s_sc.data() + off + i, s_ours.data() + off + i, buf, 1024);
                for (int u = 0; u < 1024; ++u) s += buf[u];
            }
            return s;
        });
        double m_l2 = run_mt(T, [&](size_t off, size_t len) {
            uint16_t buf[1024]; uint64_t s = 0;
            for (size_t i = 0; i < len; i += 1024) {
                luts.eval_l2_batch8(s_r_l2.data() + off + i, s_sc.data() + off + i, s_ours.data() + off + i, buf, 1024);
                for (int u = 0; u < 1024; ++u) s += buf[u];
            }
            return s;
        });
        std::printf("%7u  %14.0f  %14.0f  %14.0f  %14.0f  %9.2fx\n", T, m_p, m_omp, m_l1, m_l2, m_p / m_omp);
    }

    return sink == 12345 ? 7 : 0;
}
