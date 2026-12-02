// Exhaustive verification (all 133,784,560 7-card hands) and same-sitting
// alternating benchmark for the compact evaluators in compact.hpp.

#include "compact.hpp"
#include "../evaluator.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace pokereval;
using namespace palmistry_compact;

// Non-inlined entry points solely for measuring compiled .text code size.
[[gnu::noinline]] uint32_t sym_micro14(uint64_t h) noexcept { return eval_micro14(h); }
[[gnu::noinline]] uint32_t sym_fpu_portable(uint64_t h) noexcept { return eval_fpu_portable(h); }
#if defined(__ARM_NEON)
[[gnu::noinline]] uint32_t sym_compact_scalar(uint64_t h) noexcept { return eval_compact_scalar(h); }
#endif

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static inline uint64_t splitmix64() {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static Hand random_hand() {
    uint64_t h = 0;
    int got = 0;
    while (got < 7) {
        uint32_t c = uint32_t(splitmix64() % 52);
        uint64_t bit = 1ull << ((c / 13) * 16 + (c % 13));
        if (!(h & bit)) { h |= bit; ++got; }
    }
    return h;
}

int main() {
    Evaluator ref;

    // 1. Exhaustive bit-identical check over all C(52, 7) = 133,784,560 hands.
    std::printf("Exhaustive check across all 133,784,560 7-card hands...\n");
    uint64_t deck[52];
    for (int s = 0; s < 4; ++s)
        for (int r = 0; r < 13; ++r)
            deck[s * 13 + r] = 1ull << (s * 16 + r);

    constexpr size_t B = 4096;
    std::vector<Hand> buf(B);
    std::vector<Score> o_ref(B), o_av(B), o_tn(B);
    size_t pos = 0, total = 0;
    size_t e_m14 = 0, e_fpu = 0, e_cs = 0, e_av = 0, e_tn = 0;

    auto flush_buf = [&]() {
        ref.evaluate_batch(buf.data(), o_ref.data(), pos);
        eval_autovec(buf.data(), o_av.data(), pos);
#if defined(__ARM_NEON)
        eval_tiny_neon_batch(buf.data(), o_tn.data(), pos);
#endif
        for (size_t i = 0; i < pos; ++i) {
            Score r = o_ref[i];
            if (eval_micro14(buf[i]) != r) ++e_m14;
            if (eval_fpu_portable(buf[i]) != r) ++e_fpu;
            if (o_av[i] != r) ++e_av;
#if defined(__ARM_NEON)
            if (eval_compact_scalar(buf[i]) != r) ++e_cs;
            if (o_tn[i] != r) ++e_tn;
#endif
        }
        total += pos;
        pos = 0;
    };

    for (int a = 0; a < 46; ++a) {
        uint64_t ha = deck[a];
        for (int b = a + 1; b < 47; ++b) {
            uint64_t hb = ha | deck[b];
            for (int c = b + 1; c < 48; ++c) {
                uint64_t hc = hb | deck[c];
                for (int d = c + 1; d < 49; ++d) {
                    uint64_t hd = hc | deck[d];
                    for (int e = d + 1; e < 50; ++e) {
                        uint64_t he = hd | deck[e];
                        for (int f = e + 1; f < 51; ++f) {
                            uint64_t hf = he | deck[f];
                            for (int g = f + 1; g < 52; ++g) {
                                buf[pos++] = hf | deck[g];
                                if (pos == B) flush_buf();
                            }
                        }
                    }
                }
            }
        }
    }
    if (pos) flush_buf();

    std::printf("Verified %zu hands: errors micro14=%zu fpu=%zu compact_scalar=%zu autovec=%zu tiny_neon=%zu\n\n",
                total, e_m14, e_fpu, e_cs, e_av, e_tn);
    if (e_m14 || e_fpu || e_cs || e_av || e_tn) return 1;

    // Touch size-measurement symbols so the linker keeps them.
    volatile uint32_t keep = sym_micro14(buf[0]) ^ sym_fpu_portable(buf[0]);
#if defined(__ARM_NEON)
    keep ^= sym_compact_scalar(buf[0]);
#endif
    (void)keep;

    // 2. Same-sitting alternating benchmark (128k random hands x 128 passes, 11 rounds).
    constexpr size_t N = 131072;
    constexpr int PASSES = 128;
    constexpr int ROUNDS = 11;
    std::vector<Hand> hands(N);
    std::vector<Score> out(N);
    for (size_t i = 0; i < N; ++i) hands[i] = random_hand();

    auto time_one = [&](auto fn) {
        auto t0 = std::chrono::steady_clock::now();
        for (int p = 0; p < PASSES; ++p) {
            const Hand* ip = hands.data();
            Score* op = out.data();
            asm volatile("" : "+r"(ip), "+r"(op) : : "memory");
            fn(ip, op, N);
            asm volatile("" : : "r"(op) : "memory");
        }
        auto t1 = std::chrono::steady_clock::now();
        return (double(N) * PASSES / std::chrono::duration<double>(t1 - t0).count()) / 1e6;
    };

    auto f_ref_batch  = [&](const Hand* in, Score* o, size_t n) { ref.evaluate_batch(in, o, n); };
    auto f_ref_scalar = [&](const Hand* in, Score* o, size_t n) { for (size_t i = 0; i < n; ++i) o[i] = ref.evaluate(in[i]); };
    auto f_m14        = [&](const Hand* in, Score* o, size_t n) { for (size_t i = 0; i < n; ++i) o[i] = eval_micro14(in[i]); };
    auto f_fpu        = [&](const Hand* in, Score* o, size_t n) { for (size_t i = 0; i < n; ++i) o[i] = eval_fpu_portable(in[i]); };
#if defined(__ARM_NEON)
    auto f_cs         = [&](const Hand* in, Score* o, size_t n) { for (size_t i = 0; i < n; ++i) o[i] = eval_compact_scalar(in[i]); };
#endif

    // Warmup
    time_one(f_ref_batch);
    time_one(eval_autovec);
    time_one(f_m14);

    std::vector<double> r_m14, r_fpu, r_cs, r_ref_s, r_av, r_tn, r_ref_b;
    for (int r = 0; r < ROUNDS; ++r) {
        r_m14.push_back(time_one(f_m14));
        r_fpu.push_back(time_one(f_fpu));
#if defined(__ARM_NEON)
        r_cs.push_back(time_one(f_cs));
#endif
        r_ref_s.push_back(time_one(f_ref_scalar));
        r_av.push_back(time_one(eval_autovec));
#if defined(__ARM_NEON)
        r_tn.push_back(time_one(eval_tiny_neon_batch));
#endif
        r_ref_b.push_back(time_one(f_ref_batch));
    }

    auto show = [](const char* label, int loc, std::vector<double> v) {
        std::sort(v.begin(), v.end());
        double med = v[v.size() / 2], best = v.back();
        std::printf("%-30s %3d LOC   median %7.1f Mhand/s   best %7.1f   (%4.2f ns)\n",
                    label, loc, med, best, 1e3 / med);
    };

    std::printf("=== Compact vs full evaluators (%zu random hands x %d passes, %d rounds) ===\n",
                N, PASSES, ROUNDS);
    show("eval_micro14 (portable)", 14, r_m14);
    show("eval_fpu_portable (no built.)", 17, r_fpu);
#if defined(__ARM_NEON)
    show("eval_compact_scalar (NEON fl)", 21, r_cs);
#endif
    show("palmistry evaluate (scalar)", 110, r_ref_s);
    show("eval_autovec (C++20 <bit>)", 28, r_av);
#if defined(__ARM_NEON)
    show("eval_tiny_neon_batch (NEON)", 38, r_tn);
#endif
    show("palmistry evaluate_batch", 220, r_ref_b);
    return 0;
}
