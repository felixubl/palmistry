// Standalone C++/NEON verifier and end-to-end latency/throughput benchmark for
// palmistry flop equity neural models vs exact 990-runout CPU & Monte Carlo.
//
// Usage:
//   ./build/bench_cpp <test.bin> <model1.pmw> [model2.pmw ...]

#include "flop_equity_eval.hpp"
#include "../evaluator.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace palmistry_ml;
using namespace pokereval;

struct FlopRecord {
    uint8_t c[7];
    uint8_t flags;
    uint16_t wins;
    uint16_t ties;
};

static uint64_t rng_s = 0xfeedfacecafebeefull;
static inline uint64_t next_u64() {
    uint64_t z = (rng_s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// Exact 990-runout flop equity on CPU using palmistry's 8-wide NEON evaluate_batch
static float exact_flop_cpu(const Evaluator& ev, const uint8_t raw[7]) {
    uint64_t fb = card_hand_bit(raw[4]) | card_hand_bit(raw[5]) | card_hand_bit(raw[6]);
    uint64_t h5 = fb | card_hand_bit(raw[0]) | card_hand_bit(raw[1]);
    uint64_t v5 = fb | card_hand_bit(raw[2]) | card_hand_bit(raw[3]);
    uint64_t dead = 0;
    for (int i = 0; i < 7; ++i) dead |= (1ull << raw[i]);
    uint64_t rem[45];
    int nr = 0;
    for (int c = 0; c < 52; ++c) if (!((dead >> c) & 1ull)) rem[nr++] = card_hand_bit(c);

    Hand h_buf[992], v_buf[992];
    Score hs[992], vs[992];
    int k = 0;
    for (int i = 0; i < 44; ++i)
        for (int j = i + 1; j < 45; ++j) {
            uint64_t tr = rem[i] | rem[j];
            h_buf[k] = h5 | tr;
            v_buf[k] = v5 | tr;
            ++k;
        }
    ev.evaluate_batch(h_buf, hs, 990);
    ev.evaluate_batch(v_buf, vs, 990);
    int w = 0, t = 0;
    for (int i = 0; i < 990; ++i) {
        w += (hs[i] > vs[i]);
        t += (hs[i] == vs[i]);
    }
    return (float(w) + 0.5f * float(t)) / 990.0f;
}

// Monte Carlo K-rollout CPU baseline using palmistry's 8-wide NEON evaluate_batch
static float mc_flop_cpu(const Evaluator& ev, const uint8_t raw[7], int K, uint64_t& st) {
    uint64_t fb = card_hand_bit(raw[4]) | card_hand_bit(raw[5]) | card_hand_bit(raw[6]);
    uint64_t h5 = fb | card_hand_bit(raw[0]) | card_hand_bit(raw[1]);
    uint64_t v5 = fb | card_hand_bit(raw[2]) | card_hand_bit(raw[3]);
    uint64_t dead = 0;
    for (int i = 0; i < 7; ++i) dead |= (1ull << raw[i]);
    uint64_t rem[45];
    int nr = 0;
    for (int c = 0; c < 52; ++c) if (!((dead >> c) & 1ull)) rem[nr++] = card_hand_bit(c);

    Hand h_buf[512], v_buf[512];
    Score hs[512], vs[512];
    auto rng = [&]() -> uint64_t {
        uint64_t z = (st += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    };
    int w = 0, t = 0;
    int done = 0;
    while (done < K) {
        int chunk = std::min(512, K - done);
        for (int i = 0; i < chunk; ++i) {
            uint64_t r = rng();
            int a = int(r % 45);
            int b = int((r >> 16) % 44);
            if (b >= a) ++b;
            uint64_t tr = rem[a] | rem[b];
            h_buf[i] = h5 | tr;
            v_buf[i] = v5 | tr;
        }
        ev.evaluate_batch(h_buf, hs, size_t(chunk));
        ev.evaluate_batch(v_buf, vs, size_t(chunk));
        for (int i = 0; i < chunk; ++i) {
            w += (hs[i] > vs[i]);
            t += (hs[i] == vs[i]);
        }
        done += chunk;
    }
    return (float(w) + 0.5f * float(t)) / float(K);
}

static std::string base_name(const std::string& p) {
    size_t s = p.find_last_of('/');
    return (s == std::string::npos) ? p : p.substr(s + 1);
}

int main(int argc, char** argv) {
    setenv("VECLIB_MAXIMUM_THREADS", "1", 1);
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <test.bin> <model1.pmw> [model2.pmw ...]\n", argv[0]);
        return 1;
    }

    // Load 1,000,000 test records
    FILE* fp = std::fopen(argv[1], "rb");
    if (!fp) { std::fprintf(stderr, "Cannot open %s\n", argv[1]); return 1; }
    std::fseek(fp, 0, SEEK_END);
    size_t n_test = size_t(std::ftell(fp)) / sizeof(FlopRecord);
    std::fseek(fp, 0, SEEK_SET);
    std::vector<FlopRecord> test_recs(n_test);
    if (std::fread(test_recs.data(), sizeof(FlopRecord), n_test, fp) != n_test) return 1;
    std::fclose(fp);

    // Prepare raw uncanonicalized deals for realistic end-to-end benchmarks (random suit perm + random H/V swap)
    constexpr size_t N_BENCH = 262144;
    std::vector<uint8_t> raw_bench(N_BENCH * 7);
    for (size_t i = 0; i < N_BENCH; ++i) {
        const uint8_t* src = test_recs[i % n_test].c;
        int perm[4] = {0, 1, 2, 3};
        for (int j = 3; j > 0; --j) std::swap(perm[j], perm[next_u64() % (j + 1)]);
        uint8_t tmp[7];
        for (int j = 0; j < 7; ++j) tmp[j] = uint8_t(perm[src[j] / 13] * 13 + (src[j] % 13));
        if (next_u64() & 1) {
            std::swap(tmp[0], tmp[2]);
            std::swap(tmp[1], tmp[3]);
        }
        std::memcpy(raw_bench.data() + i * 7, tmp, 7);
    }

    // Prepare flat test arrays for fast accuracy check
    std::vector<uint8_t> test_cards(n_test * 7);
    std::vector<uint8_t> test_flags(n_test);
    std::vector<float> test_y(n_test);
    for (size_t i = 0; i < n_test; ++i) {
        std::memcpy(test_cards.data() + i * 7, test_recs[i].c, 7);
        test_flags[i] = test_recs[i].flags;
        test_y[i] = (float(test_recs[i].wins) + 0.5f * float(test_recs[i].ties)) / 990.0f;
    }

    unsigned int hw_threads = std::thread::hardware_concurrency();
    std::printf("Hardware threads: %u | Test set: %zu matchups | NEON=%d\n\n",
                hw_threads, n_test, PALMISTRY_ML_NEON);

    // 1. CPU Exact 990-runout & Monte Carlo baselines (1-core & all-core)
    {
        Evaluator ev;
        auto bench_exact = [&](size_t n_m, int nt) -> double {
            std::atomic<size_t> cur{0};
            double sink = 0.0;
            auto t0 = std::chrono::steady_clock::now();
            if (nt == 1) {
                for (size_t i = 0; i < n_m; ++i) sink += exact_flop_cpu(ev, raw_bench.data() + i * 7);
            } else {
                std::vector<std::thread> ths;
                std::vector<double> ps(nt, 0.0);
                for (int t = 0; t < nt; ++t) {
                    ths.emplace_back([&, t]() {
                        double local = 0.0;
                        while (true) {
                            size_t s = cur.fetch_add(256, std::memory_order_relaxed);
                            if (s >= n_m) break;
                            size_t e = std::min(n_m, s + 256);
                            for (size_t i = s; i < e; ++i) local += exact_flop_cpu(ev, raw_bench.data() + i * 7);
                        }
                        ps[t] = local;
                    });
                }
                for (auto& th : ths) th.join();
                for (double v : ps) sink += v;
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            volatile double vsink = sink; (void)vsink;
            return dt;
        };
        double dt1 = bench_exact(32768, 1);
        double dtN = bench_exact(131072, int(hw_threads));
        std::printf("[BASELINE] Exact 990-runout CPU (palmistry NEON): 1-core %6.1f ns (%5.2f M/s) | %u-core %5.2f M/s\n",
                    (dt1 / 32768.0) * 1e9, (32768.0 / dt1) / 1e6, hw_threads, (131072.0 / dtN) / 1e6);

        for (int K : {100, 500}) {
            uint64_t st = 0x1234 + K;
            size_t nm = (K == 100) ? 65536 : 32768;
            double sink = 0.0;
            auto t0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < nm; ++i) sink += mc_flop_cpu(ev, raw_bench.data() + i * 7, K, st);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            volatile double vsink = sink; (void)vsink;
            std::printf("[BASELINE] Monte Carlo K=%-4d CPU (palmistry):    1-core %6.1f ns (%5.2f M/s)\n",
                        K, (dt / double(nm)) * 1e9, (double(nm) / dt) / 1e6);
        }
        std::printf("\n");
    }

    std::printf("%-28s | %8s | %8s | %7s | %6s | %9s | %8s | %9s\n",
                "Model (.pmw)", "Size KB", "1M MAE", "P99", "Max", "1c ns/m", "1c M/s", "All-c M/s");
    std::printf("------------------------------------------------------------------------------------------------------------\n");

    for (int argi = 2; argi < argc; ++argi) {
        std::string path = argv[argi];
        FlopEquityModel m;
        if (!m.load(path, true)) {
            std::fprintf(stderr, "Failed to load %s\n", path.c_str());
            continue;
        }

        // Verify S_4 x Z_2 exact symmetry on 2,000 deals (only first model or all models quickly)
        {
            FlopEquityModel::Workspace ws;
            float max_s4 = 0.0f, max_z2 = 0.0f;
            uint8_t a[8 * 7], b[8 * 7], c[8 * 7];
            float ea[8], eb[8], ec[8];
            for (int blk = 0; blk < 125; ++blk) {
                for (int k = 0; k < 8; ++k) {
                    const uint8_t* src = raw_bench.data() + (blk * 8 + k) * 7;
                    std::memcpy(a + k * 7, src, 7);
                    // Random suit perm
                    int perm[4] = {0, 1, 2, 3};
                    for (int j = 3; j > 0; --j) std::swap(perm[j], perm[next_u64() % (j + 1)]);
                    for (int j = 0; j < 7; ++j) b[k * 7 + j] = uint8_t(perm[src[j] / 13] * 13 + (src[j] % 13));
                    // Hero/Villain swap
                    std::memcpy(c + k * 7, src, 7);
                    std::swap(c[k * 7 + 0], c[k * 7 + 2]);
                    std::swap(c[k * 7 + 1], c[k * 7 + 3]);
                }
                m.predict_batch_raw(a, ea, 8, ws);
                m.predict_batch_raw(b, eb, 8, ws);
                m.predict_batch_raw(c, ec, 8, ws);
                for (int k = 0; k < 8; ++k) {
                    max_s4 = std::max(max_s4, std::abs(ea[k] - eb[k]));
                    max_z2 = std::max(max_z2, std::abs(ea[k] + ec[k] - 1.0f));
                }
            }
            if (max_s4 > 1e-6f || max_z2 > 1e-6f) {
                std::fprintf(stderr, "SYMMETRY FAILURE on %s: s4=%g z2=%g\n", path.c_str(), max_s4, max_z2);
                return 1;
            }
        }

        // Exact accuracy on ALL 1,000,000 test matchups (multi-threaded for speed)
        std::vector<float> preds(n_test);
        {
            std::atomic<size_t> cur{0};
            std::vector<std::thread> ths;
            for (unsigned t = 0; t < hw_threads; ++t) {
                ths.emplace_back([&]() {
                    FlopEquityModel::Workspace ws;
                    while (true) {
                        size_t s = cur.fetch_add(4096, std::memory_order_relaxed);
                        if (s >= n_test) break;
                        size_t cnt = std::min<size_t>(4096, n_test - s);
                        m.predict_batch_canon(test_cards.data() + s * 7, test_flags.data() + s, preds.data() + s, cnt, ws);
                    }
                });
            }
            for (auto& th : ths) th.join();
        }
        std::vector<float> errs(n_test);
        double sum_abs = 0.0;
        float max_e = 0.0f;
        for (size_t i = 0; i < n_test; ++i) {
            float e = std::abs(preds[i] - test_y[i]);
            errs[i] = e;
            sum_abs += double(e);
            if (e > max_e) max_e = e;
        }
        std::nth_element(errs.begin(), errs.begin() + size_t(0.99 * double(n_test)), errs.end());
        double mae = sum_abs / double(n_test);
        double p99 = double(errs[size_t(0.99 * double(n_test))]);

        // Benchmark 1-core end-to-end raw throughput (canonicalize + features + NEON forward)
        size_t n_b1 = (m.file_bytes > 2000000) ? 16384 : N_BENCH;
        std::vector<float> out_b(N_BENCH);
        FlopEquityModel::Workspace ws1;
        m.predict_batch_raw(raw_bench.data(), out_b.data(), std::min<size_t>(4096, n_b1), ws1); // warmup
        std::vector<double> t1s;
        for (int r = 0; r < 5; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            m.predict_batch_raw(raw_bench.data(), out_b.data(), n_b1, ws1);
            t1s.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(t1s.begin(), t1s.end());
        double ns_1c = (t1s[2] / double(n_b1)) * 1e9;
        double mps_1c = (double(n_b1) / t1s[2]) / 1e6;

        // Benchmark all-core end-to-end raw throughput
        size_t n_bN = (m.file_bytes > 2000000) ? 65536 : N_BENCH * 2;
        std::vector<double> tNs;
        for (int r = 0; r < 5; ++r) {
            std::atomic<size_t> cur{0};
            auto t0 = std::chrono::steady_clock::now();
            std::vector<std::thread> ths;
            for (unsigned t = 0; t < hw_threads; ++t) {
                ths.emplace_back([&]() {
                    FlopEquityModel::Workspace ws;
                    while (true) {
                        size_t s = cur.fetch_add(1024, std::memory_order_relaxed);
                        if (s >= n_bN) break;
                        size_t cnt = std::min<size_t>(1024, n_bN - s);
                        size_t off = s % N_BENCH;
                        size_t c1 = std::min(cnt, N_BENCH - off);
                        m.predict_batch_raw(raw_bench.data() + off * 7, out_b.data() + off, c1, ws);
                    }
                });
            }
            for (auto& th : ths) th.join();
            tNs.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(tNs.begin(), tNs.end());
        double mps_all = (double(n_bN) / tNs[2]) / 1e6;

        std::printf("%-28s | %7.2fK | %7.4f%% | %6.3f%% | %5.2f%% | %7.1f ns | %7.2f | %8.2f\n",
                    base_name(path).c_str(), double(m.file_bytes) / 1024.0,
                    mae * 100.0, p99 * 100.0, max_e * 100.0, ns_1c, mps_1c, mps_all);
        std::fflush(stdout);
    }
    return 0;
}
