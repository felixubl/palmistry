// Multi-threaded C ABI feature extractor shared library for Python/PyTorch training.
// Uses the exact same palmistry_ml::features.hpp header as the standalone C++ engine.

#include "features.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

struct FlopRecord {
    uint8_t c[7];
    uint8_t flags;
    uint16_t wins;
    uint16_t ties;
};

template <typename Fn>
static void parallel_for(size_t n, int num_threads, Fn&& fn) {
    if (n < 4096 || num_threads <= 1) {
        fn(0, n);
        return;
    }
    int nt = std::min<int>(num_threads, int(std::thread::hardware_concurrency()));
    if (nt <= 1) { fn(0, n); return; }
    std::vector<std::thread> ths;
    ths.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        size_t s = (n * size_t(t)) / size_t(nt);
        size_t e = (n * size_t(t + 1)) / size_t(nt);
        ths.emplace_back([&, s, e]() { fn(s, e); });
    }
    for (auto& th : ths) th.join();
}

extern "C" {

// mode:
//   0 = RAW (119)
//   1 = COMPACT (72)
//   2 = COMPACT + TURN1 (98)
//   3 = STATIC (360)
//   4 = FULL = STATIC + TURN1 (386)
void extract_features_batch(const uint8_t* raw_records, size_t n, int mode, int num_threads,
                            float* out_x, float* out_y_wtl) {
    const FlopRecord* recs = reinterpret_cast<const FlopRecord*>(raw_records);
    int dim = 0;
    if (mode == 0) dim = palmistry_ml::DIM_RAW;
    else if (mode == 1) dim = palmistry_ml::DIM_COMPACT;
    else if (mode == 2) dim = palmistry_ml::DIM_COMPACT + palmistry_ml::DIM_TURN1;
    else if (mode == 3) dim = palmistry_ml::DIM_STATIC;
    else dim = palmistry_ml::DIM_FULL;

    parallel_for(n, num_threads, [&](size_t s, size_t e) {
        for (size_t i = s; i < e; ++i) {
            float* dst = out_x + i * size_t(dim);
            if (mode == 0) {
                palmistry_ml::extract_static(recs[i].c, recs[i].flags, dst, nullptr, nullptr);
            } else if (mode == 1) {
                palmistry_ml::extract_static(recs[i].c, recs[i].flags, nullptr, dst, nullptr);
            } else if (mode == 2) {
                palmistry_ml::extract_static(recs[i].c, recs[i].flags, nullptr, dst, nullptr);
                palmistry_ml::extract_turn1(recs[i].c, dst + palmistry_ml::DIM_COMPACT);
            } else if (mode == 3) {
                palmistry_ml::extract_static(recs[i].c, recs[i].flags, nullptr, nullptr, dst);
            } else {
                palmistry_ml::extract_static(recs[i].c, recs[i].flags, nullptr, nullptr, dst);
                palmistry_ml::extract_turn1(recs[i].c, dst + palmistry_ml::DIM_STATIC);
            }
            if (out_y_wtl) {
                float w = float(recs[i].wins) / 990.0f;
                float t = float(recs[i].ties) / 990.0f;
                float l = float(990 - int(recs[i].wins) - int(recs[i].ties)) / 990.0f;
                out_y_wtl[i * 3 + 0] = w;
                out_y_wtl[i * 3 + 1] = t;
                out_y_wtl[i * 3 + 2] = l;
            }
        }
    });
}

// Compute Monte Carlo baseline MAE/RMSE for K random rollouts on test set
void eval_mc_baseline(const uint8_t* raw_records, size_t n, int K, uint64_t seed,
                      double* out_mae, double* out_rmse, double* out_p99) {
    const FlopRecord* recs = reinterpret_cast<const FlopRecord*>(raw_records);
    std::vector<float> errs(n);
    double sum_abs = 0.0, sum_sq = 0.0;
    uint64_t st = seed;
    auto rng = [&]() -> uint64_t {
        uint64_t z = (st += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    };
    for (size_t i = 0; i < n; ++i) {
        int w = recs[i].wins, t = recs[i].ties;
        double true_eq = (double(w) + 0.5 * double(t)) / 990.0;
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
            int r = int(rng() % 990);
            if (r < w) acc += 1.0;
            else if (r < w + t) acc += 0.5;
        }
        double err = std::abs(acc / double(K) - true_eq);
        errs[i] = float(err);
        sum_abs += err;
        sum_sq += err * err;
    }
    std::sort(errs.begin(), errs.end());
    *out_mae = sum_abs / double(n);
    *out_rmse = std::sqrt(sum_sq / double(n));
    *out_p99 = double(errs[size_t(0.99 * double(n))]);
}

} // extern "C"
