// Apple Metal GPU evaluator, exhaustive verifier, and benchmark for palmistry.
//
// Runs the exact same zero-LUT, 64-bit suit-lane (ushort4) algorithm on the
// Apple Silicon GPU over zero-copy unified memory (MTLResourceStorageModeShared):
//
//   Workload A: Stream 16M hands (128 MB in -> 64 MB out), bit-identical to CPU
//   Workload B: Stream 16M hands -> 9-category histogram (128 MB read-only)
//   Workload C: Exhaustive C(52,7) = 133,784,560 enumeration in GPU registers
//               (e-grouped 5-card prefixes, 5-card flush/FHQ pruning, 3x10-bit
//               native 32-bit packed counters)
//   Workload D: Exact flop equity rollout (262,144 matchups x 990 runouts x 2
//               hands = 519M evaluations), 1 simdgroup (32 threads) per matchup
//               with threadgroup SRAM live-card cache and uniform 5-card pruning.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../evaluator.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace pokereval;

static const char* kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

constant ushort4 DECK[52] = {
    ushort4(1<<0,0,0,0),  ushort4(1<<1,0,0,0),  ushort4(1<<2,0,0,0),  ushort4(1<<3,0,0,0),
    ushort4(1<<4,0,0,0),  ushort4(1<<5,0,0,0),  ushort4(1<<6,0,0,0),  ushort4(1<<7,0,0,0),
    ushort4(1<<8,0,0,0),  ushort4(1<<9,0,0,0),  ushort4(1<<10,0,0,0), ushort4(1<<11,0,0,0), ushort4(1<<12,0,0,0),
    ushort4(0,1<<0,0,0),  ushort4(0,1<<1,0,0),  ushort4(0,1<<2,0,0),  ushort4(0,1<<3,0,0),
    ushort4(0,1<<4,0,0),  ushort4(0,1<<5,0,0),  ushort4(0,1<<6,0,0),  ushort4(0,1<<7,0,0),
    ushort4(0,1<<8,0,0),  ushort4(0,1<<9,0,0),  ushort4(0,1<<10,0,0), ushort4(0,1<<11,0,0), ushort4(0,1<<12,0,0),
    ushort4(0,0,1<<0,0),  ushort4(0,0,1<<1,0),  ushort4(0,0,1<<2,0),  ushort4(0,0,1<<3,0),
    ushort4(0,0,1<<4,0),  ushort4(0,0,1<<5,0),  ushort4(0,0,1<<6,0),  ushort4(0,0,1<<7,0),
    ushort4(0,0,1<<8,0),  ushort4(0,0,1<<9,0),  ushort4(0,0,1<<10,0), ushort4(0,0,1<<11,0), ushort4(0,0,1<<12,0),
    ushort4(0,0,0,1<<0),  ushort4(0,0,0,1<<1),  ushort4(0,0,0,1<<2),  ushort4(0,0,0,1<<3),
    ushort4(0,0,0,1<<4),  ushort4(0,0,0,1<<5),  ushort4(0,0,0,1<<6),  ushort4(0,0,0,1<<7),
    ushort4(0,0,0,1<<8),  ushort4(0,0,0,1<<9),  ushort4(0,0,0,1<<10), ushort4(0,0,0,1<<11), ushort4(0,0,0,1<<12)
};

inline ushort msb16(ushort x) {
    return ushort(0x8000u >> uint(clz(x)));
}

inline ushort straight_bit(ushort mask) {
    ushort m = ushort((mask << 1) | (mask >> 12));
    ushort a = m & (m >> 1);
    ushort b = a & (a >> 2);
    ushort tops = m & ushort(b << 4);
    return ushort(0x4000u >> uint(clz(tops)));
}

// 100% branchless, zero-LUT 7-card evaluator in 16-bit GPU registers.
// Bit-identical to pokereval::Evaluator across all 133,784,560 hands.
// CanFl / CanFhq compile away dead flush or FH/quads work when a 5-card base
// mathematically rules them out (max_suit <= 2 or 5 distinct ranks).
template <bool CanFl = true, bool CanFhq = true>
inline uint eval_hand_t(ushort4 s) {
    ushort s0 = s.x, s1 = s.y, s2 = s.z, s3 = s.w;
    ushort pa = s0 & s1, pb = s0 | s1;
    ushort pc = s2 & s3, pd = s2 | s3;
    ushort u  = pa | pc, v  = pb & pd;
    ushort r1 = pb | pd, r2 = u | v, r3 = u & v;
    ushort r4 = CanFhq ? ushort(pa & pc) : ushort(0);

    bool is_fl = false;
    ushort fm = 0, ftop = 0;
    if (CanFl) {
        ushort4 cnt = popcount(s);
        bool m0 = cnt.x >= 5, m1 = cnt.y >= 5, m2 = cnt.z >= 5, m3 = cnt.w >= 5;
        is_fl = m0 | m1 | m2 | m3;
        fm = m0 ? s0 : (m1 ? s1 : (m2 ? s2 : s3));
        ushort fc = m0 ? cnt.x : (m1 ? cnt.y : (m2 ? cnt.z : cnt.w));
        ushort f1 = fm & ushort(fm - 1);
        ftop = (fc >= 7) ? ushort(f1 & ushort(f1 - 1)) : ((fc >= 6) ? f1 : fm);
    }

    ushort st = straight_bit(is_fl ? fm : r1);
    ushort lo = r2 & ushort(r2 - 1);
    ushort p3 = lo & ushort(lo - 1);
    ushort pri = p3 ? lo : r2;
    ushort k = r1 ^ pri;
    k &= ushort(k - 1);
    k &= ushort(k - ushort(p3 == 0));
    ushort cat = ushort((r2 != 0) + (lo != 0) + 2 * (r3 != 0));

    bool sf_fl = (st != 0) | is_fl;
    cat = sf_fl ? ushort(is_fl ? (st ? 8 : 5) : 4) : cat;
    pri = sf_fl ? (st ? st : ftop) : pri;
    k   = sf_fl ? ushort(0) : k;

    if (CanFhq) {
        bool is_fhq = ((r3 != 0) & (lo != 0)) | (r4 != 0);
        ushort t = r4 ? r4 : msb16(r3);
        cat = is_fhq ? ushort(r4 ? 7 : 6) : cat;
        pri = is_fhq ? t : pri;
        k   = is_fhq ? msb16(ushort((r4 ? r1 : r2) ^ t)) : k;
    }

    return (uint(cat) << 26) | (uint(pri) << 13) | uint(k);
}

// Native 32-bit 3x10-bit packed histogram helpers (max 1,023 per category/thread)
inline void accum_3x10(uint cat, thread uint& b0, thread uint& b1, thread uint& b2) {
    b0 += (cat < 3u) ? (1u << (cat * 10u)) : 0u;
    b1 += (cat >= 3u && cat < 6u) ? (1u << ((cat - 3u) * 10u)) : 0u;
    b2 += (cat >= 6u) ? (1u << ((cat - 6u) * 10u)) : 0u;
}

inline void reduce_3x10(uint b0, uint b1, uint b2,
                        threadgroup atomic_uint* sh,
                        device atomic_uint* hist,
                        uint tid) {
    uint c0 = simd_sum((b0 >>  0) & 0x3FFu);
    uint c1 = simd_sum((b0 >> 10) & 0x3FFu);
    uint c2 = simd_sum((b0 >> 20) & 0x3FFu);
    uint c3 = simd_sum((b1 >>  0) & 0x3FFu);
    uint c4 = simd_sum((b1 >> 10) & 0x3FFu);
    uint c5 = simd_sum((b1 >> 20) & 0x3FFu);
    uint c6 = simd_sum((b2 >>  0) & 0x3FFu);
    uint c7 = simd_sum((b2 >> 10) & 0x3FFu);
    uint c8 = simd_sum((b2 >> 20) & 0x3FFu);
    if (simd_is_first()) {
        if (c0) atomic_fetch_add_explicit(&sh[0], c0, memory_order_relaxed);
        if (c1) atomic_fetch_add_explicit(&sh[1], c1, memory_order_relaxed);
        if (c2) atomic_fetch_add_explicit(&sh[2], c2, memory_order_relaxed);
        if (c3) atomic_fetch_add_explicit(&sh[3], c3, memory_order_relaxed);
        if (c4) atomic_fetch_add_explicit(&sh[4], c4, memory_order_relaxed);
        if (c5) atomic_fetch_add_explicit(&sh[5], c5, memory_order_relaxed);
        if (c6) atomic_fetch_add_explicit(&sh[6], c6, memory_order_relaxed);
        if (c7) atomic_fetch_add_explicit(&sh[7], c7, memory_order_relaxed);
        if (c8) atomic_fetch_add_explicit(&sh[8], c8, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 9) {
        uint v = atomic_load_explicit(&sh[tid], memory_order_relaxed);
        if (v) atomic_fetch_add_explicit(&hist[tid], v, memory_order_relaxed);
    }
}

// Workload A: Stream Hand[N] -> Score[N] (4 hands/thread for 32-byte coalescing)
kernel void eval_stream_write(device const ushort4* in [[buffer(0)]],
                              device uint* out [[buffer(1)]],
                              constant uint& n [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    uint base = gid * 4;
    if (base + 3 < n) {
        out[base + 0] = eval_hand_t<true, true>(in[base + 0]);
        out[base + 1] = eval_hand_t<true, true>(in[base + 1]);
        out[base + 2] = eval_hand_t<true, true>(in[base + 2]);
        out[base + 3] = eval_hand_t<true, true>(in[base + 3]);
    } else {
        for (uint i = base; i < n && i < base + 4; ++i) out[i] = eval_hand_t<true, true>(in[i]);
    }
}

// Workload B: Stream Hand[N] -> 9-category histogram (read-only 8 B/hand)
kernel void eval_stream_hist(device const ushort4* in [[buffer(0)]],
                             device atomic_uint* hist [[buffer(1)]],
                             constant uint& n [[buffer(2)]],
                             uint gid [[thread_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]]) {
    threadgroup atomic_uint sh[9];
    if (tid < 9) atomic_store_explicit(&sh[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint b0 = 0, b1 = 0, b2 = 0;
    uint base = gid * 16;
    uint end = min(base + 16, n);
    for (uint i = base; i < end; ++i) {
        accum_3x10(eval_hand_t<true, true>(in[i]) >> 26, b0, b1, b2);
    }
    reduce_3x10(b0, b1, b2, sh, hist, tid);
}

// Workload C: Exhaustive C(52,7) = 133,784,560 enumeration in GPU registers
struct PrefixWork {
    ushort4 h;
    ushort f_start;
    ushort f_end;
    ushort flags;
    ushort pad;
};

kernel void eval_c52_7(device const PrefixWork* prefixes [[buffer(0)]],
                       device atomic_uint* hist [[buffer(1)]],
                       constant uint& num_prefixes [[buffer(2)]],
                       uint gid [[thread_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]]) {
    threadgroup atomic_uint sh[9];
    if (tid < 9) atomic_store_explicit(&sh[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint b0 = 0, b1 = 0, b2 = 0;
    if (gid < num_prefixes) {
        PrefixWork pw = prefixes[gid];
        ushort4 hv = pw.h;
        uint fs = pw.f_start, fe = pw.f_end, fl = pw.flags;
        if (fe == 52) {
            for (uint g = fs; g < 52; ++g)
                accum_3x10(eval_hand_t<true, true>(hv | DECK[g]) >> 26, b0, b1, b2);
        } else if (fl == 0) {
            for (uint f = fs; f < 51; ++f) {
                ushort4 h6 = hv | DECK[f];
                for (uint g = f + 1; g < 52; ++g) accum_3x10(eval_hand_t<false, false>(h6 | DECK[g]) >> 26, b0, b1, b2);
            }
        } else if (fl == 1) {
            for (uint f = fs; f < 51; ++f) {
                ushort4 h6 = hv | DECK[f];
                for (uint g = f + 1; g < 52; ++g) accum_3x10(eval_hand_t<true, false>(h6 | DECK[g]) >> 26, b0, b1, b2);
            }
        } else if (fl == 2) {
            for (uint f = fs; f < 51; ++f) {
                ushort4 h6 = hv | DECK[f];
                for (uint g = f + 1; g < 52; ++g) accum_3x10(eval_hand_t<false, true>(h6 | DECK[g]) >> 26, b0, b1, b2);
            }
        } else {
            for (uint f = fs; f < 51; ++f) {
                ushort4 h6 = hv | DECK[f];
                for (uint g = f + 1; g < 52; ++g) accum_3x10(eval_hand_t<true, true>(h6 | DECK[g]) >> 26, b0, b1, b2);
            }
        }
    }
    reduce_3x10(b0, b1, b2, sh, hist, tid);
}

// Workload D: Simdgroup-cooperative exact flop equity rollout (990 runouts x 2)
struct FlopMatchup {
    ushort4 hero5;
    ushort4 villain5;
    ulong dead_mask;
};

inline uint base5_flags(ushort4 s) {
    ushort4 c = popcount(s);
    bool can_fl = (max(max(c.x, c.y), max(c.z, c.w)) >= 3);
    ushort r2 = (s.x & s.y) | (s.z & s.w) | ((s.x | s.y) & (s.z | s.w));
    return uint(can_fl) | (uint(r2 != 0) << 1);
}

inline uint eval_with_flags(ushort4 s, uint fl) {
    if (fl == 0) return eval_hand_t<false, false>(s);
    if (fl == 1) return eval_hand_t<true, false>(s);
    if (fl == 2) return eval_hand_t<false, true>(s);
    return eval_hand_t<true, true>(s);
}

kernel void eval_flop_equity(device const FlopMatchup* jobs [[buffer(0)]],
                             constant uchar2* pairs [[buffer(1)]],
                             device uint4* results [[buffer(2)]],
                             constant uint& num_jobs [[buffer(3)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint sg_id [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort4 rem_tg[8][48];
    uint job_id = tgid * 8 + sg_id;
    if (job_id >= num_jobs) return;

    FlopMatchup job = jobs[job_id];
    ushort4 h5 = job.hero5;
    ushort4 v5 = job.villain5;
    ulong live = (~job.dead_mask) & ((1ul << 52) - 1ul);

    uint lo32 = uint(live);
    uint hi20 = uint(live >> 32);
    if (((lo32 >> lane) & 1u) != 0u) rem_tg[sg_id][popcount(lo32 & ((1u << lane) - 1u))] = DECK[lane];
    uint lo_cnt = popcount(lo32);
    if (lane < 20 && (((hi20 >> lane) & 1u) != 0u)) rem_tg[sg_id][lo_cnt + popcount(hi20 & ((1u << lane) - 1u))] = DECK[32 + lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint h_fl = base5_flags(h5);
    uint v_fl = base5_flags(v5);

    uint wins = 0, ties = 0, losses = 0;
    for (uint p = lane; p < 990; p += 32) {
        uchar2 ij = pairs[p];
        ushort4 tr = rem_tg[sg_id][ij.x] | rem_tg[sg_id][ij.y];
        uint sh = eval_with_flags(h5 | tr, h_fl);
        uint sv = eval_with_flags(v5 | tr, v_fl);
        wins   += uint(sh > sv);
        ties   += uint(sh == sv);
        losses += uint(sh < sv);
    }

    uint tw = simd_sum(wins), tt = simd_sum(ties), tl = simd_sum(losses);
    if (lane == 0) results[job_id] = uint4(tw, tt, tl, 0);
}
)METAL";

struct PrefixWork {
    uint16_t h[4];
    uint16_t f_start;
    uint16_t f_end;
    uint16_t flags;
    uint16_t pad;
};

struct FlopMatchup {
    uint16_t hero5[4];
    uint16_t villain5[4];
    uint64_t dead_mask;
};

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static inline uint64_t splitmix64() {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline uint64_t card_hand_bit(uint32_t c) {
    return 1ull << ((c / 13) * 16 + (c % 13));
}

static Hand random_hand() {
    uint64_t h = 0;
    int got = 0;
    while (got < 7) {
        uint32_t c = uint32_t(splitmix64() % 52);
        uint64_t bit = card_hand_bit(c);
        if (!(h & bit)) { h |= bit; ++got; }
    }
    return h;
}

static uint16_t host_base5_flags(uint64_t h5) {
    uint16_t s0 = h5, s1 = h5 >> 16, s2 = h5 >> 32, s3 = h5 >> 48;
    int mx = std::max({__builtin_popcount(s0), __builtin_popcount(s1),
                       __builtin_popcount(s2), __builtin_popcount(s3)});
    uint16_t r2 = (s0 & s1) | (s2 & s3) | ((s0 | s1) & (s2 | s3));
    return uint16_t((mx >= 3 ? 1 : 0) | (r2 != 0 ? 2 : 0));
}

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "No Metal GPU device available.\n");
            return 1;
        }
        std::printf("Metal GPU: %s (unified memory: %s)\n\n",
                    [[device name] UTF8String],
                    [device hasUnifiedMemory] ? "yes" : "no");

        NSError* err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:kMetalSource]
                                                  options:[[MTLCompileOptions alloc] init]
                                                    error:&err];
        if (!lib) {
            std::fprintf(stderr, "Metal shader compile error:\n%s\n",
                         [[err localizedDescription] UTF8String]);
            return 1;
        }

        auto make_pso = [&](const char* name) {
            NSError* pe = nil;
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&pe];
            if (!pso) {
                std::fprintf(stderr, "PSO error (%s): %s\n", name, [[pe localizedDescription] UTF8String]);
                std::exit(1);
            }
            return pso;
        };

        auto pso_write = make_pso("eval_stream_write");
        auto pso_hist  = make_pso("eval_stream_hist");
        auto pso_enum  = make_pso("eval_c52_7");
        auto pso_flop  = make_pso("eval_flop_equity");
        id<MTLCommandQueue> queue = [device newCommandQueue];
        Evaluator cpu;

        // Workload A: Streaming 16M hands (128 MB in -> 64 MB out)
        constexpr uint32_t N = 16u * 1024u * 1024u;
        id<MTLBuffer> buf_in  = [device newBufferWithLength:size_t(N) * sizeof(Hand) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_out = [device newBufferWithLength:size_t(N) * sizeof(Score) options:MTLResourceStorageModeShared];
        Hand* h_in = reinterpret_cast<Hand*>([buf_in contents]);
        Score* h_out = reinterpret_cast<Score*>([buf_out contents]);
        for (uint32_t i = 0; i < N; ++i) h_in[i] = random_hand();

        auto bench_write = [&](int reps) -> double {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_write];
            [enc setBuffer:buf_in offset:0 atIndex:0];
            [enc setBuffer:buf_out offset:0 atIndex:1];
            [enc setBytes:&N length:sizeof(N) atIndex:2];
            for (int r = 0; r < reps; ++r)
                [enc dispatchThreads:MTLSizeMake((N + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return (cb.GPUEndTime - cb.GPUStartTime) / reps;
        };
        bench_write(4);

        std::vector<Score> cpu_out(1048576);
        cpu.evaluate_batch(h_in, cpu_out.data(), cpu_out.size());
        size_t mis = 0;
        for (size_t i = 0; i < cpu_out.size(); ++i) if (h_out[i] != cpu_out[i]) ++mis;
        std::printf("[verify] streaming GPU vs CPU (1,048,576 random hands): %zu mismatches\n", mis);
        if (mis) return 1;

        std::vector<double> ta;
        for (int r = 0; r < 9; ++r) ta.push_back(bench_write(4));
        std::sort(ta.begin(), ta.end());
        std::printf("[A] stream 16M hands (128MB in + 64MB out):  median %5.2f Ghand/s (best %5.2f) | %.0f GB/s | %.2f ms\n",
                    (double(N) / ta[4]) / 1e9, (double(N) / ta[0]) / 1e9,
                    (double(N) * 12.0 / ta[4]) / 1e9, ta[4] * 1e3);

        // Workload B: Streaming 16M hands -> 9-category histogram (128 MB read-only)
        id<MTLBuffer> buf_hist = [device newBufferWithLength:9 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        auto bench_hist = [&](int reps) -> double {
            std::memset([buf_hist contents], 0, 9 * sizeof(uint32_t));
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_hist];
            [enc setBuffer:buf_in offset:0 atIndex:0];
            [enc setBuffer:buf_hist offset:0 atIndex:1];
            [enc setBytes:&N length:sizeof(N) atIndex:2];
            for (int r = 0; r < reps; ++r)
                [enc dispatchThreads:MTLSizeMake((N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return (cb.GPUEndTime - cb.GPUStartTime) / reps;
        };
        bench_hist(4);
        std::vector<double> tb;
        for (int r = 0; r < 9; ++r) tb.push_back(bench_hist(4));
        std::sort(tb.begin(), tb.end());
        std::printf("[B] stream 16M hands -> hist (128MB read):   median %5.2f Ghand/s (best %5.2f) | %.0f GB/s | %.2f ms\n",
                    (double(N) / tb[4]) / 1e9, (double(N) / tb[0]) / 1e9,
                    (double(N) * 8.0 / tb[4]) / 1e9, tb[4] * 1e3);

        // Workload C: Exhaustive C(52,7) = 133,784,560 enumeration in GPU registers
        std::vector<PrefixWork> pref;
        pref.reserve(2200000);
        for (uint32_t e = 4; e < 50; ++e) {
            uint64_t he = card_hand_bit(e);
            for (uint32_t a = 0; a < e - 3; ++a) {
                uint64_t ha = he | card_hand_bit(a);
                for (uint32_t b = a + 1; b < e - 2; ++b) {
                    uint64_t hb = ha | card_hand_bit(b);
                    for (uint32_t c = b + 1; c < e - 1; ++c) {
                        uint64_t hc = hb | card_hand_bit(c);
                        for (uint32_t d = c + 1; d < e; ++d) {
                            uint64_t hd = hc | card_hand_bit(d);
                            if (e <= 5) {
                                for (uint32_t f = e + 1; f < 51; ++f) {
                                    uint64_t hf = hd | card_hand_bit(f);
                                    PrefixWork pw{};
                                    std::memcpy(pw.h, &hf, 8);
                                    pw.f_start = uint16_t(f + 1);
                                    pw.f_end = 52;
                                    pw.flags = 3;
                                    pref.push_back(pw);
                                }
                            } else {
                                PrefixWork pw{};
                                std::memcpy(pw.h, &hd, 8);
                                pw.f_start = uint16_t(e + 1);
                                pw.f_end = 51;
                                pw.flags = host_base5_flags(hd);
                                pref.push_back(pw);
                            }
                        }
                    }
                }
            }
        }
        std::sort(pref.begin(), pref.end(), [](const PrefixWork& x, const PrefixWork& y) {
            if (x.f_end != y.f_end) return x.f_end < y.f_end;
            if (x.flags != y.flags) return x.flags < y.flags;
            return x.f_start < y.f_start;
        });
        uint32_t num_pref = uint32_t(pref.size());
        id<MTLBuffer> buf_pref = [device newBufferWithBytes:pref.data()
                                                     length:pref.size() * sizeof(PrefixWork)
                                                    options:MTLResourceStorageModeShared];

        auto run_enum = [&]() -> double {
            std::memset([buf_hist contents], 0, 9 * sizeof(uint32_t));
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_enum];
            [enc setBuffer:buf_pref offset:0 atIndex:0];
            [enc setBuffer:buf_hist offset:0 atIndex:1];
            [enc setBytes:&num_pref length:sizeof(num_pref) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(num_pref, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return cb.GPUEndTime - cb.GPUStartTime;
        };
        run_enum();
        const uint32_t expected[9] = {23294460, 58627800, 31433400, 6461620, 6180020, 4047644, 3473184, 224848, 41584};
        const uint32_t* gh = reinterpret_cast<const uint32_t*>([buf_hist contents]);
        bool ok = true;
        for (int i = 0; i < 9; ++i) if (gh[i] != expected[i]) ok = false;
        std::printf("[verify] exhaustive C(52,7) histogram (133,784,560 hands): %s\n", ok ? "exact match" : "MISMATCH");
        if (!ok) return 1;

        std::vector<double> tc;
        for (int r = 0; r < 11; ++r) tc.push_back(run_enum());
        std::sort(tc.begin(), tc.end());
        std::printf("[C] exhaustive C(52,7) (133.78M hands):      median %5.2f Ghand/s (best %5.2f) | %.2f ms\n",
                    (133784560.0 / tc[5]) / 1e9, (133784560.0 / tc[0]) / 1e9, tc[5] * 1e3);

        // Workload D: Simdgroup-cooperative exact flop equity rollout (262,144 matchups = 519M evals)
        uint8_t pairs_host[990 * 2];
        int pk = 0;
        for (int i = 0; i < 44; ++i)
            for (int j = i + 1; j < 45; ++j) {
                pairs_host[2 * pk] = uint8_t(i);
                pairs_host[2 * pk + 1] = uint8_t(j);
                ++pk;
            }
        id<MTLBuffer> buf_pairs = [device newBufferWithBytes:pairs_host length:sizeof(pairs_host) options:MTLResourceStorageModeShared];

        constexpr uint32_t NJOBS = 262144;
        std::vector<FlopMatchup> jobs(NJOBS);
        for (uint32_t i = 0; i < NJOBS; ++i) {
            uint64_t dead = 0;
            uint32_t cards[7];
            int got = 0;
            while (got < 7) {
                uint32_t c = uint32_t(splitmix64() % 52);
                if (!((dead >> c) & 1ull)) { dead |= (1ull << c); cards[got++] = c; }
            }
            uint64_t flop = card_hand_bit(cards[4]) | card_hand_bit(cards[5]) | card_hand_bit(cards[6]);
            uint64_t h5 = flop | card_hand_bit(cards[0]) | card_hand_bit(cards[1]);
            uint64_t v5 = flop | card_hand_bit(cards[2]) | card_hand_bit(cards[3]);
            std::memcpy(jobs[i].hero5, &h5, 8);
            std::memcpy(jobs[i].villain5, &v5, 8);
            jobs[i].dead_mask = dead;
        }
        id<MTLBuffer> buf_jobs = [device newBufferWithBytes:jobs.data() length:jobs.size() * sizeof(FlopMatchup) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_res  = [device newBufferWithLength:jobs.size() * 16 options:MTLResourceStorageModeShared];

        auto run_flop = [&]() -> double {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_flop];
            [enc setBuffer:buf_jobs offset:0 atIndex:0];
            [enc setBuffer:buf_pairs offset:0 atIndex:1];
            [enc setBuffer:buf_res offset:0 atIndex:2];
            [enc setBytes:&NJOBS length:sizeof(NJOBS) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NJOBS + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return cb.GPUEndTime - cb.GPUStartTime;
        };
        run_flop();

        const uint32_t* res = reinterpret_cast<const uint32_t*>([buf_res contents]);
        size_t ferr = 0;
        for (uint32_t m = 0; m < 100; ++m) {
            uint64_t h5 = 0, v5 = 0;
            std::memcpy(&h5, jobs[m].hero5, 8);
            std::memcpy(&v5, jobs[m].villain5, 8);
            uint64_t rem_c[45];
            int nr = 0;
            for (uint32_t c = 0; c < 52; ++c) if (!((jobs[m].dead_mask >> c) & 1ull)) rem_c[nr++] = card_hand_bit(c);
            uint32_t w = 0, t = 0, l = 0;
            for (int i = 0; i < 44; ++i)
                for (int j = i + 1; j < 45; ++j) {
                    Score sh = cpu.evaluate(h5 | rem_c[i] | rem_c[j]);
                    Score sv = cpu.evaluate(v5 | rem_c[i] | rem_c[j]);
                    w += (sh > sv); t += (sh == sv); l += (sh < sv);
                }
            if (res[4 * m] != w || res[4 * m + 1] != t || res[4 * m + 2] != l) ++ferr;
        }
        std::printf("[verify] flop equity rollout vs CPU (100 matchups = 198,000 hands): %zu mismatches\n", ferr);
        if (ferr) return 1;

        std::vector<double> td;
        for (int r = 0; r < 11; ++r) td.push_back(run_flop());
        std::sort(td.begin(), td.end());
        double total_d = double(NJOBS) * 990.0 * 2.0;
        std::printf("[D] flop equity rollout (262k = 519M evals): median %5.2f Ghand/s (best %5.2f) | %.2f ms (%.1fM matchups/s)\n",
                    (total_d / td[5]) / 1e9, (total_d / td[0]) / 1e9,
                    td[5] * 1e3, (double(NJOBS) / td[5]) / 1e6);
    }
    return 0;
}
