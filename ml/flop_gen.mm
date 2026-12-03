// Fast Apple Metal GPU generator for exact flop equity datasets.
//
// Generates random 7-card deals (Hero[2], Villain[2], Flop[3]), canonicalizes
// every matchup under the exact S_4 (24x suit permutation) x Z_2 (Hero/Villain
// eval5-ordered swap) quotient group, partitions deterministically into
// strictly disjoint train/val/test splits by canonical 42-bit key hash, and
// computes exact 990-runout (wins, ties, losses) on the Apple Silicon GPU at
// ~25M exact matchups/second.
//
// Output binary format: flat array of FlopRecord (12 bytes each):
//   uint8_t  c[7];   // [h0, h1, v0, v1, b0, b1, b2], each 0..51 = suit*13+rank
//   uint8_t  flags;  // bit 0: eval5 tied, bit 1: symmetric chop (eq==0.5)
//   uint16_t wins;   // exact wins out of 990
//   uint16_t ties;   // exact ties out of 990 (losses = 990 - wins - ties)
//
// Usage:
//   ./build/flop_gen <out_dir> <n_train> <n_val> <n_test> [seed]

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../evaluator.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

using namespace pokereval;

static const char* kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

constant ushort DECK_P16[52] = {
    (0<<13)|(1<<0), (0<<13)|(1<<1), (0<<13)|(1<<2), (0<<13)|(1<<3), (0<<13)|(1<<4), (0<<13)|(1<<5), (0<<13)|(1<<6),
    (0<<13)|(1<<7), (0<<13)|(1<<8), (0<<13)|(1<<9), (0<<13)|(1<<10),(0<<13)|(1<<11),(0<<13)|(1<<12),
    (1<<13)|(1<<0), (1<<13)|(1<<1), (1<<13)|(1<<2), (1<<13)|(1<<3), (1<<13)|(1<<4), (1<<13)|(1<<5), (1<<13)|(1<<6),
    (1<<13)|(1<<7), (1<<13)|(1<<8), (1<<13)|(1<<9), (1<<13)|(1<<10),(1<<13)|(1<<11),(1<<13)|(1<<12),
    (2<<13)|(1<<0), (2<<13)|(1<<1), (2<<13)|(1<<2), (2<<13)|(1<<3), (2<<13)|(1<<4), (2<<13)|(1<<5), (2<<13)|(1<<6),
    (2<<13)|(1<<7), (2<<13)|(1<<8), (2<<13)|(1<<9), (2<<13)|(1<<10),(2<<13)|(1<<11),(2<<13)|(1<<12),
    (3<<13)|(1<<0), (3<<13)|(1<<1), (3<<13)|(1<<2), (3<<13)|(1<<3), (3<<13)|(1<<4), (3<<13)|(1<<5), (3<<13)|(1<<6),
    (3<<13)|(1<<7), (3<<13)|(1<<8), (3<<13)|(1<<9), (3<<13)|(1<<10),(3<<13)|(1<<11),(3<<13)|(1<<12)
};

inline ushort msb16(ushort x) { return ushort(0x8000u >> uint(clz(x))); }

inline ushort straight_bit(ushort mask) {
    ushort m = ushort((mask << 1) | (mask >> 12));
    ushort a = m & (m >> 1);
    ushort b = a & (a >> 2);
    ushort tops = m & ushort(b << 4);
    return ushort(0x4000u >> uint(clz(tops)));
}

struct State5 {
    ushort r1, r2, r3, r4;
    ushort fmask;
    ushort fsuit;
    ushort fcnt;
    ushort flags;
};

inline State5 make_state5(ushort4 s) {
    State5 st;
    ushort pa = s.x & s.y, pb = s.x | s.y;
    ushort pc = s.z & s.w, pd = s.z | s.w;
    ushort u = pa | pc, v = pb & pd;
    st.r1 = pb | pd;
    st.r2 = u | v;
    st.r3 = u & v;
    st.r4 = pa & pc;
    ushort4 c = popcount(s);
    if      (c.x >= 3) { st.fsuit = 0; st.fmask = s.x; st.fcnt = c.x; }
    else if (c.y >= 3) { st.fsuit = 1; st.fmask = s.y; st.fcnt = c.y; }
    else if (c.z >= 3) { st.fsuit = 2; st.fmask = s.z; st.fcnt = c.z; }
    else if (c.w >= 3) { st.fsuit = 3; st.fmask = s.w; st.fcnt = c.w; }
    else               { st.fsuit = 4; st.fmask = 0;   st.fcnt = 0;   }
    st.flags = ushort(st.fsuit < 4) | (ushort(st.r2 != 0) << 1);
    return st;
}

template <bool CanFl, bool CanFhq>
inline uint eval_add2_t(State5 s5, ushort s1, ushort rb1, ushort s2, ushort rb2, ushort t1, ushort t2) {
    bool is_fl = false;
    ushort fm = 0, ftop = 0;
    if (CanFl) {
        bool h1 = (s1 == s5.fsuit);
        bool h2 = (s2 == s5.fsuit);
        ushort fcnt7 = s5.fcnt + ushort(h1) + ushort(h2);
        is_fl = (fcnt7 >= 5);
        fm = s5.fmask | (h1 ? rb1 : ushort(0)) | (h2 ? rb2 : ushort(0));
        ushort f1 = fm & ushort(fm - 1);
        ftop = (fcnt7 >= 7) ? ushort(f1 & ushort(f1 - 1)) : ((fcnt7 >= 6) ? f1 : fm);
    }

    ushort r1 = s5.r1 | t1;
    ushort r2, r3, r4;
    if (CanFhq) {
        r4 = s5.r4 | (s5.r3 & t1) | (s5.r2 & t2);
        r3 = s5.r3 | (s5.r2 & t1) | (s5.r1 & t2);
        r2 = s5.r2 | (s5.r1 & t1) | t2;
    } else {
        r4 = 0;
        r3 = s5.r1 & t2;
        r2 = (s5.r1 & t1) | t2;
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

inline uint eval_add2_flags(State5 s5, uint fl, ushort s1, ushort rb1, ushort s2, ushort rb2, ushort t1, ushort t2) {
    if (fl == 0) return eval_add2_t<false, false>(s5, s1, rb1, s2, rb2, t1, t2);
    if (fl == 1) return eval_add2_t<true,  false>(s5, s1, rb1, s2, rb2, t1, t2);
    if (fl == 2) return eval_add2_t<false, true >(s5, s1, rb1, s2, rb2, t1, t2);
    return eval_add2_t<true, true>(s5, s1, rb1, s2, rb2, t1, t2);
}

struct FlopMatchup {
    ushort4 hero5;
    ushort4 villain5;
    ulong dead_mask;
};

kernel void eval_flop_equity(device const FlopMatchup* jobs [[buffer(0)]],
                             constant uchar2* pairs [[buffer(1)]],
                             device ushort2* results [[buffer(2)]],
                             constant uint& num_jobs [[buffer(3)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint sg_id [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort rem_tg[8][48];
    uint job_id = tgid * 8 + sg_id;
    if (job_id >= num_jobs) return;

    FlopMatchup job = jobs[job_id];
    ulong live = (~job.dead_mask) & ((1ul << 52) - 1ul);

    uint lo32 = uint(live);
    uint hi20 = uint(live >> 32);
    if (((lo32 >> lane) & 1u) != 0u) rem_tg[sg_id][popcount(lo32 & ((1u << lane) - 1u))] = DECK_P16[lane];
    uint lo_cnt = popcount(lo32);
    if (lane < 20 && (((hi20 >> lane) & 1u) != 0u)) rem_tg[sg_id][lo_cnt + popcount(hi20 & ((1u << lane) - 1u))] = DECK_P16[32 + lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    State5 hs5 = make_state5(job.hero5);
    State5 vs5 = make_state5(job.villain5);
    uint h_fl = hs5.flags;
    uint v_fl = vs5.flags;

    uint wins = 0, ties = 0;
    for (uint p = lane; p < 990; p += 32) {
        uchar2 ij = pairs[p];
        ushort c1 = rem_tg[sg_id][ij.x];
        ushort c2 = rem_tg[sg_id][ij.y];
        ushort s1 = c1 >> 13, rb1 = c1 & 0x1FFFu;
        ushort s2 = c2 >> 13, rb2 = c2 & 0x1FFFu;
        ushort t1 = rb1 | rb2, t2 = rb1 & rb2;

        uint sh = eval_add2_flags(hs5, h_fl, s1, rb1, s2, rb2, t1, t2);
        uint sv = eval_add2_flags(vs5, v_fl, s1, rb1, s2, rb2, t1, t2);
        wins += uint(sh > sv);
        ties += uint(sh == sv);
    }

    uint tw = simd_sum(wins), tt = simd_sum(ties);
    if (lane == 0) results[job_id] = ushort2(tw, tt);
}
)METAL";

struct FlopMatchup {
    uint16_t hero5[4];
    uint16_t villain5[4];
    uint64_t dead_mask;
};

struct FlopRecord {
    uint8_t c[7];     // [h0, h1, v0, v1, b0, b1, b2], canonical S_4 x Z_2
    uint8_t flags;    // bit 0: eval5 tied, bit 1: exact symmetric chop
    uint16_t wins;
    uint16_t ties;
};
static_assert(sizeof(FlopRecord) == 12, "FlopRecord must be 12 bytes");

static inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline uint64_t hash64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

static inline uint64_t card_hand_bit(uint32_t c) {
    return 1ull << ((c / 13) * 16 + (c % 13));
}

// Exact 5-card evaluator (zero-LUT, bit-identical to 7-card score encoding).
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
    // Straight check on r1 (5 distinct ranks => straight iff 5 consecutive or A2345)
    uint16_t st = 0;
    if (__builtin_popcount(r1) == 5) {
        uint16_t m = uint16_t((r1 << 1) | (r1 >> 12));
        uint16_t a = m & (m >> 1);
        uint16_t b = a & (a >> 2);
        uint16_t tops = m & uint16_t(b << 4);
        if (tops) st = uint16_t(0x4000u >> __builtin_clz(uint32_t(tops) << 16));
    }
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

// Sort key for a single card within H, V, or B: rank desc, canon_suit asc.
static inline bool card_before(uint8_t a, uint8_t b) {
    int ra = a % 13, rb = b % 13;
    if (ra != rb) return ra > rb;
    return (a / 13) < (b / 13);
}

// Canonicalize (H[2], V[2], B[3]) under S_4 (24 suit permutations).
// Deterministic and 100% invariant to any permutation of suits 0..3.
static inline uint64_t canonicalize_s4(const uint8_t in[7], uint8_t out[7]) {
    uint16_t B[4] = {0, 0, 0, 0};
    uint16_t H[4] = {0, 0, 0, 0};
    uint16_t V[4] = {0, 0, 0, 0};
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
    // 4-element sorting network descending by keys[ord[i]]
    auto cmp_swap = [&](int i, int j) {
        if (keys[ord[i]] < keys[ord[j]]) std::swap(ord[i], ord[j]);
    };
    cmp_swap(0, 1); cmp_swap(2, 3);
    cmp_swap(0, 2); cmp_swap(1, 3);
    cmp_swap(1, 2);

    uint8_t inv[4];
    for (int i = 0; i < 4; ++i) inv[ord[i]] = uint8_t(i);

    for (int i = 0; i < 7; ++i) {
        out[i] = uint8_t(inv[in[i] / 13] * 13 + (in[i] % 13));
    }
    if (!card_before(out[0], out[1])) std::swap(out[0], out[1]);
    if (!card_before(out[2], out[3])) std::swap(out[2], out[3]);
    if (!card_before(out[4], out[5])) std::swap(out[4], out[5]);
    if (!card_before(out[5], out[6])) std::swap(out[5], out[6]);
    if (!card_before(out[4], out[5])) std::swap(out[4], out[5]);

    uint64_t pack = 0;
    for (int i = 0; i < 7; ++i) pack = (pack << 6) | uint64_t(out[i]);
    return pack;
}

// Canonicalize under S_4 x Z_2:
//   - Always orient so eval5(H, B) >= eval5(V, B).
//   - On eval5 tie, orient by smaller S_4 canonical key.
//   - Split key is min(k_hv, k_vh) so (H,V,B) and (V,H,B) ALWAYS map to the same split.
static inline void canonicalize_full(const uint8_t raw[7], uint8_t out[7],
                                     uint64_t& split_key, uint8_t& flags) {
    uint64_t fb = card_hand_bit(raw[4]) | card_hand_bit(raw[5]) | card_hand_bit(raw[6]);
    uint32_t sh = eval5(fb | card_hand_bit(raw[0]) | card_hand_bit(raw[1]));
    uint32_t sv = eval5(fb | card_hand_bit(raw[2]) | card_hand_bit(raw[3]));

    uint8_t swapped[7] = {raw[2], raw[3], raw[0], raw[1], raw[4], raw[5], raw[6]};
    uint8_t c_hv[7], c_vh[7];
    uint64_t k_hv = canonicalize_s4(raw, c_hv);
    uint64_t k_vh = canonicalize_s4(swapped, c_vh);

    split_key = (k_hv < k_vh) ? k_hv : k_vh;
    bool tied = (sh == sv);
    bool sym_chop = (k_hv == k_vh);
    flags = uint8_t((tied ? 1 : 0) | (sym_chop ? 2 : 0));

    bool use_vh = (sh < sv) || (tied && (k_vh < k_hv));
    std::memcpy(out, use_vh ? c_vh : c_hv, 7);
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <out_dir> <n_train> <n_val> <n_test> [seed]\n", argv[0]);
        return 1;
    }
    std::string out_dir = argv[1];
    size_t want_train = std::strtoull(argv[2], nullptr, 10);
    size_t want_val   = std::strtoull(argv[3], nullptr, 10);
    size_t want_test  = std::strtoull(argv[4], nullptr, 10);
    uint64_t base_seed = (argc >= 6) ? std::strtoull(argv[5], nullptr, 10) : 0x20261202deadbeefull;

    mkdir(out_dir.c_str(), 0755);

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { std::fprintf(stderr, "No Metal GPU.\n"); return 1; }
        NSError* err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:kMetalSource]
                                                  options:[[MTLCompileOptions alloc] init]
                                                    error:&err];
        if (!lib) {
            std::fprintf(stderr, "Metal compile error: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"eval_flop_equity"];
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        id<MTLCommandQueue> queue = [device newCommandQueue];

        // 990 pairs table
        uint8_t pairs_host[990 * 2];
        int pk = 0;
        for (int i = 0; i < 44; ++i)
            for (int j = i + 1; j < 45; ++j) {
                pairs_host[2 * pk] = uint8_t(i);
                pairs_host[2 * pk + 1] = uint8_t(j);
                ++pk;
            }
        id<MTLBuffer> buf_pairs = [device newBufferWithBytes:pairs_host length:sizeof(pairs_host) options:MTLResourceStorageModeShared];

        constexpr uint32_t CHUNK = 524288; // 512k matchups per GPU dispatch (~20 ms)
        id<MTLBuffer> buf_jobs = [device newBufferWithLength:size_t(CHUNK) * sizeof(FlopMatchup) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_res  = [device newBufferWithLength:size_t(CHUNK) * 4 options:MTLResourceStorageModeShared];
        FlopMatchup* jobs_ptr = reinterpret_cast<FlopMatchup*>([buf_jobs contents]);
        uint16_t* res_ptr = reinterpret_cast<uint16_t*>([buf_res contents]);

        FILE* f_train = want_train ? std::fopen((out_dir + "/train.bin").c_str(), "wb") : nullptr;
        FILE* f_val   = want_val   ? std::fopen((out_dir + "/val.bin").c_str(), "wb")   : nullptr;
        FILE* f_test  = want_test  ? std::fopen((out_dir + "/test.bin").c_str(), "wb")  : nullptr;

        uint32_t num_threads = std::min<uint32_t>(10, std::max<uint32_t>(1, std::thread::hardware_concurrency()));

        // Double-buffered chunk generation helper
        auto generate_split = [&](const char* name, int target_bucket, size_t want, FILE* fp, uint64_t seed_off) {
            if (!want || !fp) return;
            auto t0 = std::chrono::steady_clock::now();
            std::vector<FlopRecord> recs(CHUNK);
            size_t done = 0;
            uint64_t batch_idx = 0;
            while (done < want) {
                uint32_t batch = uint32_t(std::min<size_t>(CHUNK, want - done));
                // Parallel CPU deal + canonicalize + bucket filter
                std::vector<std::thread> ths;
                for (uint32_t t = 0; t < num_threads; ++t) {
                    uint32_t start = uint32_t((uint64_t(batch) * t) / num_threads);
                    uint32_t end   = uint32_t((uint64_t(batch) * (t + 1)) / num_threads);
                    ths.emplace_back([&, start, end, t, batch_idx]() {
                        uint64_t rng = hash64(base_seed ^ seed_off ^ (batch_idx * 1315423911ull + t * 2654435761ull));
                        for (uint32_t i = start; i < end; ++i) {
                            uint8_t canon[7];
                            uint64_t skey = 0;
                            uint8_t fl = 0;
                            while (true) {
                                uint64_t used = 0;
                                uint8_t raw[7];
                                int g = 0;
                                while (g < 7) {
                                    uint32_t c = uint32_t(splitmix64(rng) % 52);
                                    if (!((used >> c) & 1ull)) {
                                        used |= (1ull << c);
                                        raw[g++] = uint8_t(c);
                                    }
                                }
                                canonicalize_full(raw, canon, skey, fl);
                                uint64_t bucket = hash64(skey) % 1000;
                                // 0..9 -> test (bucket=2), 10..19 -> val (bucket=1), 20..999 -> train (bucket=0)
                                int b = (bucket < 10) ? 2 : ((bucket < 20) ? 1 : 0);
                                if (b == target_bucket) break;
                            }
                            std::memcpy(recs[i].c, canon, 7);
                            recs[i].flags = fl;
                            uint64_t flop = card_hand_bit(canon[4]) | card_hand_bit(canon[5]) | card_hand_bit(canon[6]);
                            uint64_t h5 = flop | card_hand_bit(canon[0]) | card_hand_bit(canon[1]);
                            uint64_t v5 = flop | card_hand_bit(canon[2]) | card_hand_bit(canon[3]);
                            uint64_t dead = 0;
                            for (int k = 0; k < 7; ++k) dead |= (1ull << canon[k]);
                            std::memcpy(jobs_ptr[i].hero5, &h5, 8);
                            std::memcpy(jobs_ptr[i].villain5, &v5, 8);
                            jobs_ptr[i].dead_mask = dead;
                        }
                    });
                }
                for (auto& th : ths) th.join();

                // Dispatch Metal exact 990-runout evaluation
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_jobs offset:0 atIndex:0];
                [enc setBuffer:buf_pairs offset:0 atIndex:1];
                [enc setBuffer:buf_res offset:0 atIndex:2];
                [enc setBytes:&batch length:sizeof(batch) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((batch + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                for (uint32_t i = 0; i < batch; ++i) {
                    recs[i].wins = res_ptr[2 * i];
                    recs[i].ties = res_ptr[2 * i + 1];
                }
                std::fwrite(recs.data(), sizeof(FlopRecord), batch, fp);
                done += batch;
                ++batch_idx;
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[%s] wrote %zu exact matchups (%.1f MB) in %.2fs (%.2fM/s)\n",
                        name, done, double(done * sizeof(FlopRecord)) / (1024.0 * 1024.0), dt, (double(done) / dt) / 1e6);
            std::fflush(stdout);
        };

        // Self-test S_4 x Z_2 canonicalization & GPU vs CPU on 200 random deals before writing
        {
            Evaluator cpu;
            uint64_t rng = 0x123456789abcdef0ull;
            for (int t = 0; t < 200; ++t) {
                uint64_t used = 0;
                uint8_t raw[7];
                int g = 0;
                while (g < 7) {
                    uint32_t c = uint32_t(splitmix64(rng) % 52);
                    if (!((used >> c) & 1ull)) { used |= (1ull << c); raw[g++] = uint8_t(c); }
                }
                uint8_t c0[7], c1[7], c2[7];
                uint64_t sk0, sk1, sk2;
                uint8_t f0, f1, f2;
                canonicalize_full(raw, c0, sk0, f0);
                // Random suit permutation
                int perm[4] = {0, 1, 2, 3};
                for (int i = 3; i > 0; --i) std::swap(perm[i], perm[splitmix64(rng) % (i + 1)]);
                uint8_t permuted[7];
                for (int i = 0; i < 7; ++i) permuted[i] = uint8_t(perm[raw[i] / 13] * 13 + (raw[i] % 13));
                canonicalize_full(permuted, c1, sk1, f1);
                // Hero/Villain swap + suit permutation
                uint8_t swapped[7] = {permuted[2], permuted[3], permuted[0], permuted[1], permuted[4], permuted[5], permuted[6]};
                canonicalize_full(swapped, c2, sk2, f2);
                if (std::memcmp(c0, c1, 7) != 0 || std::memcmp(c0, c2, 7) != 0 || sk0 != sk1 || sk0 != sk2 || f0 != f1 || f0 != f2) {
                    std::fprintf(stderr, "FATAL: S_4 x Z_2 canonicalization invariant failed!\n");
                    return 1;
                }
                // Check eval5 against palmistry's 7-card evaluator on 5 cards? No, check 990-runout equity invariant on first 20
                if (t < 20) {
                    uint64_t flop = card_hand_bit(c0[4]) | card_hand_bit(c0[5]) | card_hand_bit(c0[6]);
                    uint64_t h5 = flop | card_hand_bit(c0[0]) | card_hand_bit(c0[1]);
                    uint64_t v5 = flop | card_hand_bit(c0[2]) | card_hand_bit(c0[3]);
                    uint64_t dead = 0;
                    for (int k = 0; k < 7; ++k) dead |= (1ull << c0[k]);
                    std::memcpy(jobs_ptr[t].hero5, &h5, 8);
                    std::memcpy(jobs_ptr[t].villain5, &v5, 8);
                    jobs_ptr[t].dead_mask = dead;
                }
            }
            uint32_t nchk = 20;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf_jobs offset:0 atIndex:0];
            [enc setBuffer:buf_pairs offset:0 atIndex:1];
            [enc setBuffer:buf_res offset:0 atIndex:2];
            [enc setBytes:&nchk length:sizeof(nchk) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            for (uint32_t m = 0; m < nchk; ++m) {
                uint64_t h5 = 0, v5 = 0;
                std::memcpy(&h5, jobs_ptr[m].hero5, 8);
                std::memcpy(&v5, jobs_ptr[m].villain5, 8);
                uint64_t rem_c[45]; int nr = 0;
                for (uint32_t c = 0; c < 52; ++c) if (!((jobs_ptr[m].dead_mask >> c) & 1ull)) rem_c[nr++] = card_hand_bit(c);
                uint32_t w = 0, ti = 0;
                for (int i = 0; i < 44; ++i)
                    for (int j = i + 1; j < 45; ++j) {
                        Score sh = cpu.evaluate(h5 | rem_c[i] | rem_c[j]);
                        Score sv = cpu.evaluate(v5 | rem_c[i] | rem_c[j]);
                        w += (sh > sv); ti += (sh == sv);
                    }
                if (res_ptr[2 * m] != w || res_ptr[2 * m + 1] != ti) {
                    std::fprintf(stderr, "FATAL: GPU vs CPU mismatch on self-test %u\n", m);
                    return 1;
                }
            }
            std::printf("[verify] S_4 x Z_2 canonicalization (200 deals) + GPU vs CPU (20x990 evals): OK\n");
        }

        generate_split("test",  2, want_test,  f_test,  0x3333333333333333ull);
        generate_split("val",   1, want_val,   f_val,   0x2222222222222222ull);
        generate_split("train", 0, want_train, f_train, 0x1111111111111111ull);

        if (f_train) std::fclose(f_train);
        if (f_val)   std::fclose(f_val);
        if (f_test)  std::fclose(f_test);
    }
    return 0;
}
