// Verification & speed benchmark for ml/features.hpp
#include "features.hpp"
#include "../evaluator.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace palmistry_ml;
using namespace pokereval;

static uint64_t rng_s = 0xabcdef1234567890ull;
static inline uint64_t next_u64() {
    uint64_t z = (rng_s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// Reference 6-card eval via brute-force C(6,5)=6 evaluations of eval5
static uint32_t eval6_ref(const uint8_t cards[6]) {
    uint32_t best = 0;
    for (int skip = 0; skip < 6; ++skip) {
        uint64_t h = 0;
        for (int i = 0; i < 6; ++i) if (i != skip) h |= card_hand_bit(cards[i]);
        uint32_t s = eval5(h);
        if (s > best) best = s;
    }
    return best;
}

int main() {
    // 1. Verify exact collapsed 13-rank turn1 against brute-force 45-card eval6_ref on 20,000 deals
    size_t mis = 0;
    for (int t = 0; t < 20000; ++t) {
        uint64_t used = 0;
        uint8_t raw[7], canon[7];
        int g = 0;
        while (g < 7) {
            uint32_t c = uint32_t(next_u64() % 52);
            if (!((used >> c) & 1ull)) { used |= (1ull << c); raw[g++] = uint8_t(c); }
        }
        bool fl; uint8_t flg;
        canonicalize_infer(raw, canon, fl, flg);

        float feat_t1[DIM_TURN1];
        extract_turn1(canon, feat_t1);

        // Brute-force 45 turn cards
        uint64_t cused = 0;
        for (int i = 0; i < 7; ++i) cused |= (1ull << canon[i]);
        int tw = 0, tt = 0, tl = 0;
        int hc[9] = {}, vc[9] = {};
        for (uint8_t tc = 0; tc < 52; ++tc) {
            if ((cused >> tc) & 1ull) continue;
            uint8_t h6[6] = {canon[0], canon[1], canon[4], canon[5], canon[6], tc};
            uint8_t v6[6] = {canon[2], canon[3], canon[4], canon[5], canon[6], tc};
            uint32_t sh = eval6_ref(h6);
            uint32_t sv = eval6_ref(v6);
            if (sh > sv) ++tw;
            else if (sh == sv) ++tt;
            else ++tl;
            ++hc[sh >> 26];
            ++vc[sv >> 26];
        }
        if (std::abs(feat_t1[0] - float(tw) / 45.0f) > 1e-6f ||
            std::abs(feat_t1[1] - float(tt) / 45.0f) > 1e-6f ||
            std::abs(feat_t1[2] - float(tl) / 45.0f) > 1e-6f) {
            ++mis;
        }
        for (int k = 0; k < 9; ++k) {
            if (std::abs(feat_t1[8 + k] - float(hc[k]) / 45.0f) > 1e-6f ||
                std::abs(feat_t1[17 + k] - float(vc[k]) / 45.0f) > 1e-6f) {
                ++mis;
            }
        }
    }
    std::printf("[verify] collapsed 13-rank turn1 vs brute-force 45-card eval6 (20,000 deals = 900,000 turn evals): %zu mismatches\n", mis);
    if (mis) return 1;

    // 2. Benchmark single-core latency of each feature tier on 1,000,000 deals
    constexpr size_t N = 1000000;
    std::vector<std::array<uint8_t, 7>> deals(N);
    for (size_t i = 0; i < N; ++i) {
        uint64_t used = 0;
        int g = 0;
        while (g < 7) {
            uint32_t c = uint32_t(next_u64() % 52);
            if (!((used >> c) & 1ull)) { used |= (1ull << c); deals[i][g++] = uint8_t(c); }
        }
    }

    auto bench = [&](const char* name, auto&& fn) {
        float sink = 0.0f;
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < N; ++i) sink += fn(deals[i].data());
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[bench 1-core] %-28s: %6.1f ns/matchup (%5.2f M/s) [sink=%.1f]\n",
                    name, (dt / double(N)) * 1e9, (double(N) / dt) / 1e6, sink);
    };

    float buf[DIM_FULL];
    bench("canonicalize S4xZ2 only", [&](const uint8_t* raw) {
        uint8_t c[7]; bool fl; uint8_t flg;
        canonicalize_infer(raw, c, fl, flg);
        return float(c[0] + fl);
    });
    bench("canon + COMPACT (72)", [&](const uint8_t* raw) {
        uint8_t c[7]; bool fl; uint8_t flg;
        canonicalize_infer(raw, c, fl, flg);
        extract_static(c, flg, nullptr, buf, nullptr);
        return buf[0] + buf[71];
    });
    bench("canon + STATIC (360)", [&](const uint8_t* raw) {
        uint8_t c[7]; bool fl; uint8_t flg;
        canonicalize_infer(raw, c, fl, flg);
        extract_static(c, flg, nullptr, nullptr, buf);
        return buf[0] + buf[359];
    });
    bench("canon + TURN1 (26, 13-rank)", [&](const uint8_t* raw) {
        uint8_t c[7]; bool fl; uint8_t flg;
        canonicalize_infer(raw, c, fl, flg);
        extract_turn1(c, buf);
        return buf[0] + buf[25];
    });
    bench("canon + FULL (386)", [&](const uint8_t* raw) {
        uint8_t c[7]; bool fl; uint8_t flg;
        canonicalize_infer(raw, c, fl, flg);
        extract_static(c, flg, nullptr, nullptr, buf);
        extract_turn1(c, buf + DIM_STATIC);
        return buf[0] + buf[385];
    });
    return 0;
}
