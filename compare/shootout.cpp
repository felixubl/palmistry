// palmistry against the main known 7-card evaluators, plus the 0 B -> 268 MB
// LUT-size Pareto curve and 1..N-core streaming crossover.
//
// Rules of the comparison, so it can be argued with:
//   * One process, one set of hands, evaluators run alternately, best of N each.
//   * Each evaluator gets its OWN preferred prebuilt representation, built before
//     the clock starts. Nobody pays another's parsing cost.
//   * 128k hands for the single-core shootout, so every representation stays in
//     cache and this measures evaluation cost rather than memory bandwidth.
//   * 16M hands (128+ MB) for the multi-core streaming crossover, so tables
//     compete realistically with streaming input for L1/L2 cache across cores.
//   * Built with -flto so separate translation units (ACE, phevaluator) inline.
//   * Agreement is checked, not assumed: category agreement hand by hand, and
//     pairwise ordering agreement over 4M random pairs. A fast wrong answer is
//     not a result.

#include "evaluator.hpp"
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
// Reference small-LUT points for the Pareto study (8 KB, 130 KB L1 Eq-Class,
// 4 MB 1-load L2, 130 MB 2+2-style, 268 MB flat C(52,7) dictionary)
// ============================================================================
static uint8_t LUT_ST_8KB[8192];
static uint16_t LUT_FLUSH_16KB[8192];

static constexpr uint32_t kAddKeys[13] = {
    0x2000, 0x8001, 0x11000, 0x3a000, 0x91000, 0x176005, 0x366000,
    0x41a013, 0x47802e, 0x479068, 0x48c0e4, 0x48f211, 0x494493
};

struct CompactL1Lut {
    std::vector<uint16_t> off16;   // 8,191 * 2B = 16 KB (pre-subtracted)
    std::vector<uint16_t> tab16;   // ~50,194 * 2B = 98 KB  -> 114 KB + 16 KB flush = 130 KB
    std::vector<uint16_t> dir4mb;  // 4 MB 1-load direct hash ceiling
    uint32_t dir_mul = 2654435761u;

    void build(const Evaluator& ev) {
        for (uint32_t m = 0; m < 8192; ++m) {
            uint16_t sb = straight_bit(uint16_t(m));
            LUT_ST_8KB[m] = sb ? uint8_t(31 - __builtin_clz(uint32_t(sb))) : 0;
        }
        struct MS { uint32_t key; uint32_t raw; uint16_t dense; };
        std::vector<MS> ms;
        int c[13] = {};
        auto dfs = [&](auto& self, int r, int rem) -> void {
            if (r == 13) {
                if (rem == 0) {
                    uint32_t k = 0; Hand nf = 0; int ns = 0;
                    for (int rr = 0; rr < 13; ++rr) {
                        k += uint32_t(c[rr]) * kAddKeys[rr];
                        for (int t = 0; t < c[rr]; ++t) {
                            nf |= card_bit(make_card(uint32_t(ns & 3), uint32_t(rr)));
                            ++ns;
                        }
                    }
                    ms.push_back({k, ev.evaluate(nf), 0});
                }
                return;
            }
            int mx = std::min(4, rem), mn = std::max(0, rem - (12 - r) * 4);
            for (int take = mn; take <= mx; ++take) { c[r] = take; self(self, r + 1, rem - take); }
            c[r] = 0;
        };
        dfs(dfs, 0, 7);

        std::map<uint32_t, uint16_t> raw_to_dense;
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

        const int shift = 12;
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t max_row = 0;
        for (auto& m : ms) max_row = std::max(max_row, m.key >> shift);
        size_t nrows = size_t(max_row) + 1;
        std::vector<std::vector<std::pair<uint32_t, uint16_t>>> rows(nrows);
        for (auto& m : ms) rows[m.key >> shift].push_back({m.key & mask, m.dense});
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

        dir4mb.assign(1u << 21, 0);
        for (auto& m : ms) dir4mb[(m.key * dir_mul) >> 11] = m.dense;
    }

    [[gnu::always_inline]] uint16_t eval_scalar(uint64_t k, uint64_t suits) const noexcept {
        if (__builtin_expect((k & 0x8888ull) != 0, 0)) {
            const uint32_t sh = uint32_t(__builtin_ctzll(k & 0x8888ull) & ~3u) << 2;
            return LUT_FLUSH_16KB[(suits >> sh) & RankMask];
        }
        const uint32_t r = uint32_t(k >> 32);
        return tab16[uint16_t(off16[r >> 12] + uint16_t(r))];
    }

    [[gnu::noinline]] void eval_batch4(const uint64_t* keys, const uint64_t* suits, uint16_t* out, size_t n) const noexcept {
        const uint16_t* o16 = off16.data();
        const uint16_t* tab = tab16.data();
        constexpr size_t kChunk = 1024;
        uint32_t fl_blk[kChunk / 4 + 4];
        for (size_t base = 0; base < n; base += kChunk) {
            const size_t end = std::min(base + kChunk, n);
            size_t n_fl = 0;
            size_t i = base;
            for (; i + 4 <= end; i += 4) {
                const uint64_t k0 = keys[i], k1 = keys[i + 1], k2 = keys[i + 2], k3 = keys[i + 3];
                const uint32_t r0 = uint32_t(k0 >> 32), r1 = uint32_t(k1 >> 32), r2 = uint32_t(k2 >> 32), r3 = uint32_t(k3 >> 32);
                const uint16_t o0 = o16[r0 >> 12], o1 = o16[r1 >> 12], o2 = o16[r2 >> 12], o3 = o16[r3 >> 12];
                out[i]     = tab[uint16_t(o0 + uint16_t(r0))];
                out[i + 1] = tab[uint16_t(o1 + uint16_t(r1))];
                out[i + 2] = tab[uint16_t(o2 + uint16_t(r2))];
                out[i + 3] = tab[uint16_t(o3 + uint16_t(r3))];
                fl_blk[n_fl] = uint32_t(i);
                n_fl += (((k0 | k1 | k2 | k3) & 0x8888ull) != 0);
            }
            for (; i < end; ++i) out[i] = eval_scalar(keys[i], suits[i]);
            for (size_t f = 0; f < n_fl; ++f) {
                const uint32_t b = fl_blk[f];
                for (uint32_t u = 0; u < 4; ++u) {
                    const uint64_t k = keys[b + u];
                    if (k & 0x8888ull) {
                        const uint32_t sh = uint32_t(__builtin_ctzll(k & 0x8888ull) & ~3u) << 2;
                        out[b + u] = LUT_FLUSH_16KB[(suits[b + u] >> sh) & RankMask];
                    }
                }
            }
        }
    }

    [[gnu::noinline]] void eval_4mb_batch4(const uint64_t* keys, const uint64_t* suits, uint16_t* out, size_t n) const noexcept {
        const uint16_t* tab = dir4mb.data();
        const uint32_t mul = dir_mul;
        constexpr size_t kChunk = 1024;
        uint32_t fl_blk[kChunk / 4 + 4];
        for (size_t base = 0; base < n; base += kChunk) {
            const size_t end = std::min(base + kChunk, n);
            size_t n_fl = 0;
            size_t i = base;
            for (; i + 4 <= end; i += 4) {
                const uint64_t k0 = keys[i], k1 = keys[i + 1], k2 = keys[i + 2], k3 = keys[i + 3];
                out[i]     = tab[(uint32_t(k0 >> 32) * mul) >> 11];
                out[i + 1] = tab[(uint32_t(k1 >> 32) * mul) >> 11];
                out[i + 2] = tab[(uint32_t(k2 >> 32) * mul) >> 11];
                out[i + 3] = tab[(uint32_t(k3 >> 32) * mul) >> 11];
                fl_blk[n_fl] = uint32_t(i);
                n_fl += (((k0 | k1 | k2 | k3) & 0x8888ull) != 0);
            }
            for (; i < end; ++i) out[i] = tab[(uint32_t(keys[i] >> 32) * mul) >> 11];
            for (size_t f = 0; f < n_fl; ++f) {
                const uint32_t b = fl_blk[f];
                for (uint32_t u = 0; u < 4; ++u) {
                    const uint64_t k = keys[b + u];
                    if (k & 0x8888ull) {
                        const uint32_t sh = uint32_t(__builtin_ctzll(k & 0x8888ull) & ~3u) << 2;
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
    CompactL1Lut l1lut;
    l1lut.build(eval);

    // ---- 1. Single-core 128k-hand warm shootout against ALL rivals ----
    std::vector<Hand> v_ours(kHands);
    std::vector<std::array<Card, ACEHAND>> v_ace(kHands);
    std::vector<omp::Hand> v_omp(kHands);
    std::vector<std::array<int, 7>> v_phe(kHands);
    std::vector<std::array<uint8_t, 7>> v_sk(kHands);
    std::vector<uint64_t> v_l1k(kHands), v_l1s(kHands);
    int deck[52];
    for (int i = 0; i < 52; ++i) deck[i] = i;

    for (size_t k = 0; k < kHands; ++k) {
        for (int i = 0; i < 7; ++i) std::swap(deck[i], deck[i + int(rng() % uint64_t(52 - i))]);
        Hand ours = 0;
        uint64_t l1k = 0x3333ull;
        std::array<Card, ACEHAND> aceh{};
        omp::Hand omph = omp::Hand::empty();
        for (int i = 0; i < 7; ++i) {
            const int rank = deck[i] / 4, suit = deck[i] % 4;
            add_card(ours, make_card(uint32_t(suit), uint32_t(rank)));
            l1k += (uint64_t(kAddKeys[rank]) << 32) + (1ull << (suit * 4));
            const Card ac = ACE_makecard(suit * 13 + rank);
            ACE_addcard(aceh.data(), ac);
            omph = omph + omp::Hand(unsigned(deck[i]));
            v_phe[k][i] = deck[i];
            v_sk[k][i] = uint8_t((12 - rank) * 4 + (3 - suit));
        }
        v_ours[k] = ours; v_ace[k] = aceh; v_omp[k] = omph;
        v_l1k[k] = l1k; v_l1s[k] = ours;
    }

    // ---- agreement check across ALL evaluators ----
    std::vector<Score> mine(kHands);
    std::vector<uint32_t> aces(kHands), omps(kHands), phes(kHands), sks(kHands), l1s(kHands);
    for (size_t k = 0; k < kHands; ++k) {
        mine[k] = eval.evaluate(v_ours[k]);
        aces[k] = ACE_evaluate(v_ace[k].data());
        omps[k] = ompeval.evaluate(v_omp[k]);
        phes[k] = uint32_t(evaluate_7cards(v_phe[k][0], v_phe[k][1], v_phe[k][2], v_phe[k][3],
                                          v_phe[k][4], v_phe[k][5], v_phe[k][6]));
        sks[k] = SevenEval::GetRank(v_sk[k][0], v_sk[k][1], v_sk[k][2], v_sk[k][3],
                                    v_sk[k][4], v_sk[k][5], v_sk[k][6]);
        l1s[k] = l1lut.eval_scalar(v_l1k[k], v_l1s[k]);
    }
    size_t cat_bad = 0;
    for (size_t k = 0; k < kHands; ++k) {
        uint32_t a = ACE_rank(aces[k]); if (a == 9) a = 8;
        if (a != score_category(mine[k])) ++cat_bad;
    }
    auto sgn = [](int64_t v) { return v < 0 ? -1 : (v > 0 ? 1 : 0); };
    size_t bad_ace = 0, bad_omp = 0, bad_phe = 0, bad_sk = 0, bad_l1 = 0;
    for (int t = 0; t < 4000000; ++t) {
        const size_t i = rng() % kHands, j = rng() % kHands;
        const int want = sgn(int64_t(mine[i]) - int64_t(mine[j]));
        if (sgn(int64_t(aces[i]) - int64_t(aces[j])) != want) ++bad_ace;
        if (sgn(int64_t(omps[i]) - int64_t(omps[j])) != want) ++bad_omp;
        if (sgn(int64_t(phes[j]) - int64_t(phes[i])) != want) ++bad_phe;
        if (sgn(int64_t(sks[i])  - int64_t(sks[j]))  != want) ++bad_sk;
        if (sgn(int64_t(l1s[i])  - int64_t(l1s[j]))  != want) ++bad_l1;
    }
    std::printf("category agreement vs ACE      %s (%zu differ of %zu)\n", cat_bad ? "FAIL" : "ok", cat_bad, kHands);
    std::printf("ordering agreement, 4M pairs   ACE %s   OMPEval %s   phe %s   SK %s   L1-130KB %s\n",
                bad_ace ? "FAIL" : "ok", bad_omp ? "FAIL" : "ok", bad_phe ? "FAIL" : "ok",
                bad_sk ? "FAIL" : "ok", bad_l1 ? "FAIL" : "ok");
    if (cat_bad || bad_ace || bad_omp || bad_phe || bad_sk || bad_l1) return 1;

    // ---- single-core warm shootout (128k x 64 = 8.39M hands) ----
    std::vector<Score> out32(kHands);
    std::vector<uint16_t> out16(kHands);
    double b_ours = 1e9, b_batch = 1e9, b_8kb = 1e9, b_ace = 1e9, b_omp = 1e9, b_phe = 1e9, b_sk = 1e9;
    double b_l1_sc = 1e9, b_l1_ba = 1e9, b_4mb = 1e9;
    volatile uint64_t sink = 0;

    for (int r = 0; r < 5; ++r) {
        uint64_t s;
        auto t0 = Clock::now();
        s = 0; for (int p = 0; p < kPasses; ++p) for (size_t k = 0; k < kHands; ++k) s += eval.evaluate(v_ours[k]);
        b_ours = std::min(b_ours, since(t0)); sink += s;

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
            s += l1lut.eval_scalar(v_l1k[k], v_l1s[k]);
        b_l1_sc = std::min(b_l1_sc, since(t0)); sink += s;
    }
    for (int r = 0; r < 5; ++r) {
        auto t0 = Clock::now();
        for (int p = 0; p < kPasses; ++p) eval.evaluate_batch(v_ours.data(), out32.data(), kHands);
        b_batch = std::min(b_batch, since(t0));
        sink += out32[r];

        t0 = Clock::now();
        for (int p = 0; p < kPasses; ++p) l1lut.eval_batch4(v_l1k.data(), v_l1s.data(), out16.data(), kHands);
        b_l1_ba = std::min(b_l1_ba, since(t0));
        sink += out16[r];

        t0 = Clock::now();
        for (int p = 0; p < kPasses; ++p) l1lut.eval_4mb_batch4(v_l1k.data(), v_l1s.data(), out16.data(), kHands);
        b_4mb = std::min(b_4mb, since(t0));
        sink += out16[r];
    }

    const size_t sk_bytes = sizeof(rank_hash) + sizeof(offsets) + sizeof(flush_ranks) + sizeof(flush_check);
    const size_t l1_bytes = l1lut.off16.size() * 2 + l1lut.tab16.size() * 2 + sizeof(LUT_FLUSH_16KB);
    const double work = double(kHands) * kPasses;
    std::printf("\n=== 1. SINGLE-CORE SHOOTOUT (128k warm hands x %d passes) ===\n", kPasses);
    std::printf("%-34s %10s %10s   %s\n", "evaluator", "Mhand/s", "ns/hand", "table");
    auto row = [&](const char* name, double secs, const char* tbl) {
        std::printf("%-34s %10.0f %10.2f   %s\n", name, work / secs / 1e6, secs / work * 1e9, tbl);
    };
    char l1_str[32]; std::snprintf(l1_str, sizeof l1_str, "%zu KB", (l1_bytes + 512) / 1024);
    char sk_str[32]; std::snprintf(sk_str, sizeof sk_str, "%zu KB", (sk_bytes + 512) / 1024);
    row("130 KB Eq-Class LUT (batch4 SoA)", b_l1_ba, l1_str);
    row("130 KB Eq-Class LUT (scalar)",     b_l1_sc, l1_str);
    row("palmistry, evaluate_batch",        b_batch, "0 B");
    row("OMPEval",                          b_omp,   "~200 KB");
    row("4 MB 1-load L2 hash (ceiling)",    b_4mb,   "4 MB");
    row("palmistry + 8 KB STRAIGHT",        b_8kb,   "8 KB");
    row("palmistry, evaluate",              b_ours,  "0 B");
    row("SKPokerEval",                      b_sk,    sk_str);
    row("ACE_eval (table-free)",            b_ace,   "0 B");
    row("phevaluator (HenryRLee)",          b_phe,   "~150 KB");

    // ---- 2. DRAM-CLIFF MODELS (1M random hands, single core) ----
    // Exact memory-access models for tables that exceed L2 cache:
    //   * TwoPlusTwo-style: 32,487,834 x 4B = 130 MB, 7 dependent loads/hand
    //   * Flat C(52,7) dict: 133,784,560 x 2B = 268 MB, 1 load/hand (free index)
    {
        const size_t kDramN = 1u << 20;
        std::vector<uint32_t> hr(32487834);
        uint64_t x = 0x123456789abcdef0ull;
        auto nxt = [&]() -> uint32_t {
            x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
            return uint32_t((x * 0x2545F4914F6CDD1Dull) >> 32);
        };
        for (size_t i = 0; i < hr.size(); ++i) hr[i] = nxt() % (32487834u - 64u);
        std::vector<uint16_t> flat_dict(133784560, 0);
        for (size_t i = 0; i < flat_dict.size(); i += 64) flat_dict[i] = uint16_t(i & 0xFFF);

        std::vector<std::array<uint8_t, 7>> c7(kDramN);
        std::vector<uint32_t> ids(kDramN);
        for (size_t i = 0; i < kDramN; ++i) {
            for (int j = 0; j < 7; ++j) c7[i][j] = uint8_t(nxt() % 52);
            ids[i] = nxt() % 133784560u;
        }
        std::vector<uint16_t> dout(kDramN);
        double b_2p2 = 1e9, b_dict = 1e9;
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
            const uint16_t* D = flat_dict.data();
            for (size_t i = 0; i < kDramN; i += 4) {
                dout[i]     = D[ids[i]];
                dout[i + 1] = D[ids[i + 1]];
                dout[i + 2] = D[ids[i + 2]];
                dout[i + 3] = D[ids[i + 3]];
            }
            b_dict = std::min(b_dict, since(t0)); sink += dout[r];
        }
        std::printf("\n=== 2. DRAM-CLIFF MODELS (1M random hands, single core) ===\n");
        std::printf("%-34s %10s %10s   %s\n", "model", "Mhand/s", "ns/hand", "table");
        std::printf("%-34s %10.1f %10.2f   %s\n", "Flat C(52,7) dict (1-load ceiling)",
                    double(kDramN) / b_dict / 1e6, b_dict / double(kDramN) * 1e9, "268 MB");
        std::printf("%-34s %10.1f %10.2f   %s\n", "TwoPlusTwo-style (7-step chase)",
                    double(kDramN) / b_2p2 / 1e6, b_2p2 / double(kDramN) * 1e9, "130 MB");
    }

    // ---- 3. MULTI-CORE STREAMING CROSSOVER (16M hands x 8 passes = 134M evals) ----
    //         palmistry (0 B) vs OMPEval (~200 KB) vs 130 KB Eq-Class LUT!
    const size_t kStream = 16u << 20;
    const int kStreamPasses = 8;
    const size_t kGrain = 65536;
    std::vector<Hand> s_ours(kStream);
    std::vector<omp::Hand> s_omp(kStream);
    std::vector<uint64_t> s_l1k(kStream), s_l1s(kStream);
    for (size_t i = 0; i < kStream; ++i) {
        size_t j = i & (kHands - 1);
        s_ours[i] = v_ours[j];
        s_omp[i] = v_omp[j];
        s_l1k[i] = v_l1k[j];
        s_l1s[i] = v_l1s[j];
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
    std::printf("%7s  %14s  %14s  %14s  %10s\n", "threads", "palmistry (0B)", "OMPEval(~200K)", "EqClass(130K)", "0B vs OMP");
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
                l1lut.eval_batch4(s_l1k.data() + off + i, s_l1s.data() + off + i, buf, 1024);
                for (int u = 0; u < 1024; ++u) s += buf[u];
            }
            return s;
        });
        std::printf("%7u  %14.0f  %14.0f  %14.0f  %9.2fx\n", T, m_p, m_omp, m_l1, m_p / m_omp);
    }

    return sink == 12345 ? 7 : 0;
}
