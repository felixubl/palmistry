# palmistry

Disclaimer: After writing my own little hand evaluator I wanted to test what Claude can design. And well, it just took a few prompts and some slight corrections and one little thing I actually proposed (I was quite proud of that) and it wrote probably the fastest 7 Hand Poker Evaluator that does not use any look-up-tables there is... Later I handed it to Antigravity (Gemini), which pushed the batch path another 1.6x faster, wrote a collection of tiny evaluators down to 14 lines of portable C++, built fastest-possible table evaluators for L1, L2 and DRAM to map the whole speed-vs-memory curve, and ported the branchless core to Apple Metal up to 53 billion hands per second.

This repository started as a single zero-lookup-table 7-card Texas Hold'em hand
evaluator in C++ (`evaluator.hpp`) and grew into a complete study of how fast
poker hand evaluation can go across code sizes, CPU caches, multiple cores, and
an integrated GPU.

Most fast poker evaluators get their speed from precomputed lookup tables,
sometimes hundreds of megabytes of them. The core evaluator here uses **zero
bytes** of tables: a 7-card hand lives in one 64-bit integer, and both its
category and its kickers fall out of bit manipulation on that word. On an Apple
M4 Pro, that single algorithm runs from **320–420 million hands/s** one hand at
a time on one core, to **964 million hands/s** in 28 lines of pure standard
C++20, to **1.55–1.67 billion hands/s** in 8-wide NEON, to **15.1 billion
hands/s** across 14 CPU cores, and up to **53.2 billion hands/s** on the Metal
GPU (enumerating all 133,784,560 seven-card hands in **2.52 ms**).

Most of the underlying bit-manipulation techniques were invented before this
project. See [Prior art](#prior-art) at the end for the full attribution.

## Picking the right evaluator for your use case

Because different poker programs care about very different constraints, the repo
now includes several verified points along the size, memory, and hardware
trade-offs. Every one of them uses the same 64-bit `Hand` format (or an additive
key built from it) and has been checked against all 133,784,560 seven-card hands.

| use case | what to use | where it lives | table | M4 Pro throughput |
|---|---|---|---:|---:|
| Drop-in, tiny, runs on anything | `eval_micro14` (14 LOC, 472 B `.text`) | `compact/compact.hpp` | 0 B | 322–345 Mhand/s (1 core) |
| Zero compiler builtins, pure C++20 | `eval_fpu_portable` (17 LOC, FPU `clz`) | `compact/compact.hpp` | 0 B | 311–317 Mhand/s (1 core) |
| Small, portable batch (ARM64 or x86) | `eval_autovec` (28 LOC, C++20 `<bit>`) | `compact/compact.hpp` | 0 B | 927–969 Mhand/s (1 core) |
| Fastest single-hand scalar, no tables | `Evaluator::evaluate` | `evaluator.hpp` | 0 B | 382–426 Mhand/s (1 core) |
| Fastest table-free CPU batch / multi-core | `Evaluator::evaluate_batch` | `evaluator.hpp` | 0 B | 1,553–1,667 Mhand/s (1 core) / **15.1 B/s** (14 cores) |
| Fastest warm single-core (L1 budget) | `L1 Eq-Class LUT (batch8 SoA)` | `compare/shootout.cpp` | 130 KB | **2,181 Mhand/s** (1 core) |
| Simplest 1-load exact table (L2 budget) | `L2 1-load Sidon LUT (batch8 SoA)` | `compare/shootout.cpp` | 14.9 MB | 1,994 Mhand/s (1 core) |
| Bulk flop equity rollouts / `C(52,7)` | Metal GPU branchless / incremental | `gpu/metal_bench.mm` | 0 B | **51–53 B/s** (26M flop matchups/s) |

## Quick start

`evaluator.hpp` requires arm64 (NEON) for its flush test and batch path.
`compact/compact.hpp` works on any architecture with a C++20 compiler (x86 and
arm64 alike; only its two optional NEON functions are guarded by `__ARM_NEON`).

```
make                 # builds eval, test, compact and both CPU benches into build/
make run             # a handful of illustrative hands
make test            # exhaustive correctness across all 133,784,560 hands
make bench           # random hands and C(52,7) enumeration, scalar and batch
make bench-threads   # 1..14 thread scaling on a 128 MB stream
make compact         # exhaustive check and benchmark for compact/compact.hpp
make gpu             # Apple Metal GPU verifier and benchmark (macOS)
compare/run.sh       # clones 4 external evaluators and runs the full tier shootout
```

Pass seven cards as rank then suit, suits being `cdhs`:

```
$ ./build/eval Ah Kh Qh Jh Th 2c 3d
Ah Kh Qh Jh Th 2c 3d     -> straight flush A raw=0x22000000

$ ./build/eval 7c 7d 5c 5d 3h 3s Ac
7c 7d 5c 5d 3h 3s Ac     -> two pair 75 + A raw=0x8051000
```

As a library, include `evaluator.hpp` and pass a `Hand`:

```cpp
using namespace pokereval;

Hand hand = 0;
add_card(hand, make_card(/*suit=*/2, /*rank=*/12));   // Ah
// ... six more

const Evaluator eval;
const Score score = eval.evaluate(hand);   // compare directly with <, >, ==
```

Scores are directly comparable integers. A higher `Score` is a better hand, and
equal scores are genuine ties. Nothing needs to be unpacked before comparing.

---

## How the zero-table evaluator works

### A hand is one 64-bit word

Four lanes of 16 bits, one per suit. Within a lane, bit *r* is set if you hold
that rank in that suit (`0` = two through `12` = ace). Thirteen ranks need
thirteen bits, leaving three unused bits at the top of each lane. Those three
spare bits are what let most of the arithmetic below operate on all four suits
without carries leaking between them.

```
 bits 63..48    bits 47..32    bits 31..16    bits 15..0
   spades         hearts        diamonds        clubs
 ...A K Q J .   ...A K Q J .   ...A K Q J .   ...A K Q J .
```

A `Card` is `suit * 16 + rank`, which is its own bit index in that word. Adding
a card is a single shift and OR, with no division and no table:

```cpp
inline Hand card_bit(Card card) { return Hand(1) << card; }
```

### Counting rank multiplicities

You need to know which ranks appear at least once, twice, three times, or four
times. Rather than looping over seven cards and tallying, treat the four suit
lanes as four voters voting on all 13 ranks in parallel. The four thresholds
("at least 1, 2, 3, or 4 suits hold rank *r*") are the four symmetric threshold
functions of four inputs, which form a small sorting network:

```cpp
a = s0 & s1;  b = s0 | s1;   // both of {s0,s1}, either of {s0,s1}
c = s2 & s3;  d = s2 | s3;

ones = b | d;                quads = a & c;
twos = (a | c) | (b & d);    threes = (a | c) & (b & d);
```

Read `a` as "at least two of {s0,s1}" and `b` as "at least one of {s0,s1}". Two
copies overall means either one pair doubled up (`a | c`) or one from each pair
(`b & d`), and three copies means both at once. Because `twos` and `threes`
share those two operands (`u = a | c` and `v = b & d`), they are just `u | v`
and `u & v`.

In scalar code the lanes do not even need extracting one by one: pairing
`(s0,s1)` and `(s2,s3)` is a shift by 16, and pairing the pairs is a shift by
32:

```cpp
const Hand p = hand & (hand >> 16);   // lane 0 holds a, lane 2 holds c
const Hand q = hand | (hand >> 16);   // lane 0 holds b, lane 2 holds d
```

On arm64 a shifted second operand folds into `AND`/`ORR` for free, so all 13
ranks are resolved at once without ever inspecting an individual card.

### Straights without a lookup

Picture the 13-bit rank mask as a strip of tape with a hole punched at every
rank you hold. Slide four copies of the tape one position further along and
stack them. Anywhere light passes through all five layers is a five-card
straight.

To handle the wheel (`A-2-3-4-5`) without a separate branch, widen the mask into
a 14-bit frame where rank *r* sits at bit `r + 1` and the ace is repeated at bit
`0`. Now the wheel is an ordinary contiguous run:

```cpp
const uint32_t m = uint32_t(mask) << 1 | uint32_t(mask >> 12);
const uint32_t a = m & (m >> 1);        // two in a row
const uint32_t b = a & (a >> 2);        // four in a row
const uint32_t tops = (m & (b << 4)) | 1u;
```

Marking each run at its *top* rank leaves bit `0` permanently free (a run can
never be topped by the repeated low ace), so `| 1u` acts as a sentinel. That
keeps `__builtin_clz(tops)` defined even when there is no straight, shifting the
sentinel right back out to zero without a branch or a four-step shift-or smear.

### Flushes in a single pass

A flush means one of the four suit lanes has popcount >= 5. Asking for four
scalar `__builtin_popcount` calls on arm64 is surprisingly slow: each one compiles
to an `fmov`/`cnt`/`uaddlv`/`fmov` round trip through the vector unit. One NEON
`cnt` plus `uaddlp` counts all four 16-bit lanes at once, and comparing against
5 stays in the vector unit as well:

```cpp
const uint16x4_t counts = vpaddl_u8(vcnt_u8(v));
const uint64_t hit = vget_lane_u64(
    vreinterpret_u64_u16(vcge_u16(counts, vdup_n_u16(5))), 0);
```

Because 96.9% of hands are not flushes, everything else (finding which suit hit,
extracting its mask, checking for a straight flush, and trimming 6- or 7-card
flushes down to 5 cards) lives behind `if (hit != 0)`. A matching lane comes
back all-ones, so `ctzll(hit)` lands directly on the suit's bit offset (`0`,
`16`, `32`, or `48`).

### Bitmask score encoding

If a score stores tie-breaking kickers as rank indices, extracting five kickers
takes five serial `clz` steps. Storing them as **13-bit rank masks** avoids that
entirely. As long as two masks have the same popcount, integer comparison finds
the highest bit where they differ, which is identical to poker kicker order:

```
             A  K  Q  J  T  9  8  7  6  5  4  3  2
A K 9 5 2:   1  1  0  0  0  1  0  0  0  1  0  0  1   = 6281
A K 9 6 4:   1  1  0  0  0  1  0  0  1  0  1  0  0   = 6292
```

So a score packs a 4-bit category and two 13-bit rank masks into one `uint32_t`:

```
category << 26 | primary << 13 | secondary
```

| category | primary | secondary |
|---|---|---|
| straight flush | top card | |
| quads | quad rank | kicker |
| full house | trip rank | pair rank |
| flush | top 5 ranks | |
| straight | top card | |
| trips | trip rank | 2 kickers |
| two pair | 2 pair ranks | 1 kicker |
| one pair | pair rank | 3 kickers |
| high card | | top 5 ranks |

Because every field holds a fixed number of bits within its category, trimming a
mask to its top kickers is just clearing the lowest set bit (`mask & (mask - 1)`).

### Shared tail, trips, and scalar branches

Once flushes, quads, full houses, trips, and straights have been handled, 84.7%
of all hands remain: high card, one pair, and two pair. Written in terms of rank
masks, all three collapse into the exact same branchless block:

```cpp
const uint16_t pair_lo = drop_low(twos);
const bool three_pairs = drop_low(pair_lo) != 0;
const uint16_t primary = three_pairs ? pair_lo : twos;
const uint16_t rest = ones ^ primary;
const uint16_t trimmed = drop_low(rest);
const uint16_t secondary = trimmed & (trimmed - !three_pairs);
const uint32_t category = (twos != 0) + (pair_lo != 0);
return pack_score(category, primary, secondary);
```

The category falls out as the popcount of `primary` (0 for high card, 1 for one
pair, 2 for two pair). The only edge case is three pairs, where the lowest pair
is dropped from `primary` so its rank stays in `rest` as a valid kicker and one
fewer bit is trimmed from `secondary`.

Trips used to flow through this tail too, with an extra `2 * (threes != 0)` term
in `category`. Moving trips into the `if (m.threes != 0)` block alongside quads
and full house was faster on scalar code because inside `m.threes != 0`, full
house vs bare trips splits roughly two-to-one and cannot be predicted; resolving
both with conditional selects eliminates that branch misprediction. Meanwhile,
making the *entire* scalar evaluator branchless runs at less than half the speed
because the outer rare-category branches (`f.hit != 0`, `m.threes != 0`,
`straight != 0`) predict accurately and avoid wasted work.

### Batching eight hands in two-pass NEON

`evaluate_batch` runs the same bit logic eight hands wide in 128-bit NEON
registers and is roughly 4x faster per hand than scalar `evaluate`. Three
structural choices drive that speedup:

**1. One-instruction transpose (`vld4q_u16`).**
Vector code wants four `uint16x8_t` registers holding clubs, diamonds, hearts,
and spades across eight hands. Eight consecutive `Hand`s in memory are 32
consecutive `uint16_t`s with suit stride 4, so `vld4q_u16` loads and transposes
all eight hands in one instruction. That falls directly out of the 16-bit suit
lane layout. Feeding the same kernel four already-transposed suit-major arrays
via four plain `vld1q_u16` loads is another ~10% faster (~1,720 vs ~1,560
Mhand/s), which callers that generate their own hands can exploit; the public
API takes ordinary `Hand`s so callers do not have to manage four arrays.

**2. Two-pass deferred rare hands.**
In a single-pass 8-wide SIMD kernel, branching around flushes still mispredicts
on `1 - 0.9694^8 = 22%` of random batches, while computing full house and quads
inline burns ~19 vector ops on every batch for 2.76% of hands. Instead,
`evaluate_batch` processes L1-resident chunks of 1,024 hands in two passes. Pass
1 is completely branchless: it writes High Card, Pair, Two Pair, Trips, and
Straight (94.2% of hands) directly into `out`, and appends any batch containing
a flush (3.06%) or full house/quads (2.76%) onto two separate stack queues
without branching (`n += (mask != 0)`). Pass 2 compacts each queue separately
and scores them 8-wide with dedicated NEON kernels (`evaluate8_known_flush` and
`evaluate8_known_fhq`). Keeping the two queues separate avoids a ~50/50 branch
between flushes and full houses in Pass 2, which alone was worth ~250 Mhand/s.

**3. Packing scores in 16-bit lanes.**
Instead of widening `category`, `primary`, and `secondary` to 32-bit vectors,
`vstore_scores` builds the low and high 16-bit halfwords with two
shift-left-inserts (`vsliq_n_u16`) and interleaves them straight into memory
with one `vst2q_u16`.

---

## The smallest fast evaluators

The full `evaluator.hpp` batch engine is ~220 lines of NEON intrinsics. A
natural next question is how small the evaluator can get while staying fast and
table-free. [`compact/compact.hpp`](compact/compact.hpp) collects five minimal
variants (`make compact` checks all five bit-for-bit across all 133,784,560
hands and benchmarks them together against `evaluator.hpp`).

![Code size vs throughput for compact zero-table evaluators](assets/palmistry_compact.svg)

Measured on Apple M4 Pro (`make compact`, 128k random hands x 128 passes,
medians of 11 alternating rounds):

| evaluator | symbol | LOC | portability | `.text` | median Mhand/s | best Mhand/s | ns/hand |
|---|---|---:|---|---:|---:|---:|---:|
| **Palmistry-Thumbprint** | `eval_micro14` | 14 | pure C++ (no SIMD, no popcount) | 472 B | 338 | 345 | 2.96 |
| **Palmistry-Mantissa** | `eval_fpu_portable` | 17 | pure C++20 (zero `__builtin_*`) | 544 B | 311 | 317 | 3.22 |
| **Palmistry-Palmlet** | `eval_compact_scalar` | 21 | arm64 NEON flush + scalar body | 448 B | 389 | 398 | 2.57 |
| **Palmistry-Cleanhand** | `eval_autovec` | **28** | **pure standard C++20 (`<bit>`)** | — | **927** | **969** | **1.08** |
| **Palmistry-Flatline** | `eval_tiny_neon_batch` | 38 | single-pass branchless NEON | — | 968 | 1009 | 1.03 |
| **Palmistry** (scalar) | `evaluate` | 110 | arm64 NEON flush + scalar | — | 426 | 433 | 2.35 |
| **Palmistry** (batch) | `evaluate_batch` | 220 | two-pass deferred NEON | — | 1562 | 1664 | 0.64 |

### 14 lines, 472 bytes, no popcount (Palmistry-Thumbprint / `eval_micro14`)

To eliminate both NEON and `__builtin_popcount` from flush detection, set bit 15
of every 16-bit suit lane before subtracting `0x0001000100010001ull`. Because
ranks only use bits `0..12`, bit 15 blocks borrows from crossing suit
boundaries. Running `f &= (f | 0x8000800080008000ull) - 0x0001000100010001ull`
four times strips the lowest four cards from every suit in parallel. Any suit
with 5, 6, or 7 cards stays non-zero, and the number of leftover bits in `f` (1,
2, or 3) tells the flush trim loop directly how many low cards to clear:

```cpp
uint32_t eval_micro14(uint64_t h) noexcept {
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
```

That 14-line function compiles to 472 bytes of machine code with zero data and
runs faster than both `ACE_eval` (203 Mhand/s) and `phevaluator` (91 Mhand/s).

### Borrowing the FPU normalizer (Palmistry-Mantissa / `eval_fpu_portable`)

If you also want to remove `__builtin_clz` and `__builtin_ctzll`, every CPU's
floating-point unit already contains a dedicated priority encoder to normalize
IEEE-754 mantissas. Converting a positive 13-bit integer `x` to `float` writes
`127 + floor(log2(x))` into exponent bits `23..30`, so
`1u << ((std::bit_cast<uint32_t>(float(x)) >> 23) - 127u)` gives `msb(x)` using
standard C++20 alone. Paired with a three-ternary suit finder, `eval_fpu_portable`
uses zero compiler builtins and still hits **311 Mhand/s** in 17 lines.

### 28 lines of portable C++20 at nearly 1 billion hands/s (Palmistry-Cleanhand / `eval_autovec`)

The sharpest knee on the code-size curve is `eval_autovec` (33.1 Mhand/s per
line of code). It uses zero platform intrinsics, only `<bit>` (`std::popcount`,
`std::countl_zero`) and `<cstdint>`. Four details make modern compilers
auto-vectorize it end-to-end:

- Read the input buffer as strided `uint16_t` lanes (`p[4*i + 0..3]`) so the
  compiler recognizes the stride-4 de-interleaving load (`ld4.8h` on arm64).
- Keep every intermediate strictly in `uint16_t` so the vectorizer never widens
  to 32-bit halves mid-loop.
- Run the straight detector once on `(is_fl ? flush_mask : r1)` so straight,
  flush, and straight flush share the same straight chain.
- Write the 32-bit score back out as two `uint16_t` halfwords (`o[2*i]`,
  `o[2*i + 1]`), which lowers to `st2.8h`.

On M4 Pro that 28-line portable loop reaches **927–969 Mhand/s** (faster than
`SKPokerEval`'s 172 KB table and matching our earlier hand-written single-pass
NEON) and vectorizes cleanly to AVX2/AVX-512 on x86 as well.

---

## Every memory tier (0 B to 268 MB) and existing evaluators

Once a zero-table evaluator reaches ~1.6 billion hands/s, the natural question is
what the full speed-vs-table-size curve looks like, from zero bytes all the way
to a flat dictionary of every possible 7-card hand (`C(52, 7) = 133,784,560`, or
268 MB at two bytes per hand).

To make the comparison concrete rather than theoretical, we built and verified a
real, exact evaluator for **every memory tier** (0 B registers, 8 KB, 130 KB L1D,
14.9 MB L2, and 268 MB DRAM) and benchmarked them in one process alongside four
widely used external evaluators (`OMPEval`, `SKPokerEval`, `ACE_eval`,
`phevaluator`) plus a TwoPlusTwo-style 130 MB 7-step chase model.

![Throughput vs lookup table size and multi-core streaming crossover](assets/palmistry_memory_tiers.svg)

Reproduce everything in this section with `compare/run.sh`, which clones the
four external repositories, builds everything with `-O3 -mcpu=native -flto` so
separate translation units inline fairly, checks agreement across all evaluators
(0 category disagreements against ACE over 131,072 hands and 0 pairwise ordering
disagreements across 4M random pairs for every evaluator), and runs all three
sections in one sitting.

### Single-core shootout across all tiers

Warm 128k hands x 64 passes for cache-sized evaluators; 1M distinct random hands
for the DRAM-sized tables so they actually miss L2:

| evaluator | origin | table size | memory tier | Mhand/s | ns/hand |
|---|---|---:|---|---:|---:|
| **Palmistry-Cufflink** (L1 Eq-Class batch8) | **ours** | **130 KB** | L1D (114 KB hot) | **2,181** | **0.46** |
| **Palmistry-Sidon** (L2 1-load Sidon batch8) | **ours** | **14.9 MB** | L2 | **1,994** | **0.50** |
| **Palmistry** (`evaluate_batch`, NEON) | **ours** | **0 B** | registers | **1,667** | **0.60** |
| **Palmistry-Cufflink** (scalar) | **ours** | **130 KB** | L1D | **1,592** | **0.63** |
| [OMPEval](https://github.com/zekyll/OMPEval) | external | ~200 KB | L1D / L2 | 1,568 | 0.64 |
| **Palmistry-Cleanhand** (`eval_autovec`, 28 LOC) | **ours** | **0 B** | registers | **964** | **1.04** |
| [SKPokerEval](https://github.com/kennethshackleton/SKPokerEval) | external | 172 KB | L2 | 612 | 1.63 |
| **Palmistry** + 8 KB `STRAIGHT` | **ours** | **8 KB** | L1D | **537** | **1.86** |
| **Palmistry** (`evaluate`, scalar) | **ours** | **0 B** | registers | **422** | **2.37** |
| **Palmistry-Thumbprint** (`eval_micro14`, 14 LOC) | **ours** | **0 B** | registers | **322** | **3.11** |
| **Palmistry-Phonebook** (`C(52,7)` prefetch32) | **ours** | **268 MB** | DRAM | **312** | **3.20** |
| **Palmistry-Phonebook** (`C(52,7)` 4-way) | **ours** | **268 MB** | DRAM | **288** | **3.48** |
| [ACE_eval](https://github.com/ashelly/ACE_eval) | external | 0 B | registers | 203 | 4.93 |
| [phevaluator](https://github.com/HenryRLee/PokerHandEvaluator) | external | ~150 KB | L1D / L2 | 91 | 10.95 |
| TwoPlusTwo-style (7-step chase) | external model | 130 MB | DRAM | 26.1 | 38.35 |

What each memory tier actually looks like when you try to maximize it:

- **0 B (registers): Palmistry (`evaluate_batch`, 1,667 Mhand/s).**
  On this sitting it beats `ACE_eval` (the other table-free evaluator) by 8.2x,
  beats `SKPokerEval` (172 KB) by 2.7x, beats `phevaluator` (~150 KB) by 18.3x,
  and edges past `OMPEval` (~200 KB, 1,568 Mhand/s) with zero bytes of tables.
  The caveat is that `evaluate_batch` wants hands in blocks of eight; one hand
  at a time, scalar `evaluate` (422 Mhand/s) is still 3.7x behind OMPEval.

- **Small tables (8 KB–32 KB): helpful for scalar, unhelpful for SIMD.**
  Replacing `straight_bit()` with an 8 KB `STRAIGHT[8192]` array lifts scalar
  `palmistry` from 422 to 537 Mhand/s (+27%), still well behind 0 B NEON. ARM64
  NEON has no 13-bit gather instruction, so breaking eight vector lanes into
  eight scalar loads costs more than computing straights in four vector ops.

- **L1D tier (130 KB): Palmistry-Cufflink (2,181 Mhand/s).**
  To beat 0 B NEON on one warm core, a table has to replace the entire non-flush
  evaluation with one or two array reads and still fit in a 128 KB L1D cache.
  There are 49,205 distinct 7-card rank multisets (indexed by additive rank
  keys), but only 3,537 distinct non-flush hand scores (~13.9 multisets per
  score). Packing rows while allowing any two multisets with the exact same
  score to share a slot, and pre-subtracting the row base into 16-bit offsets
  (`tab16[uint16_t(off16[r >> 12] + uint16_t(r))]`), fits all non-flush hands
  into 114 KB (16 KB offsets + 98 KB values). Adding a 16 KB flush table
  (touched on 3.06% of hands) gives 130 KB total. Unrolled 8-wide over
  struct-of-arrays rank keys with deferred flushes, it hits **2,181 Mhand/s**
  (0.46 ns/hand), the fastest single-core CPU evaluator in the shootout.

- **L2 tier (14.9 MB): Palmistry-Sidon (1,994 Mhand/s).**
  If you allow L2 cache instead of L1, you can drop the offset table and row
  indirection completely. Using compact collision-free Sidon-4 rank keys
  (`{0, 1, 5, 22, 98, 453, 2031, 8698, 22854, 83661, 262349, 636345, 1479181}`),
  the maximum 7-card sum is `4*1,479,181 + 3*636,345 = 7,825,759`, so a flat
  `14.93 MB` array of `uint16_t` holds every non-flush hand with **zero
  collisions, zero hashing, and zero offsets**: non-flush evaluation is
  literally `l2_exact[rank_sum]`. Batched 8-wide to keep eight L2 reads in
  flight, it reaches **1,994 Mhand/s** (0.50 ns/hand) — fast, and still slightly
  slower than two L1 hits (2,181 Mhand/s).

- **DRAM tier (268 MB): Palmistry-Phonebook (312 Mhand/s).**
  A full dictionary of every 7-card hand is often assumed to be the theoretical
  speed ceiling. In `compare/shootout.cpp`, `palmistry` populates the actual
  133,784,560-entry (268 MB) combinadic table in ~0.23 seconds at startup. Even
  pretending the combinadic index is free and software-prefetching 32 hands
  ahead to maximize memory-level parallelism (`prefetch32`), random lookups peak
  at **312 Mhand/s** (3.20 ns/hand) — **5.3x slower than 0 B NEON** (and 288
  Mhand/s without prefetching). A
  [TwoPlusTwo](https://github.com/tangentforks/TwoPlusTwoHandEvaluator)-style
  130 MB table with seven dependent loads per hand drops to **26.1 Mhand/s**
  (64x slower than 0 B NEON). Huge tables only look fast in lexicographic
  enumeration because consecutive hands share six cards and keep hitting the
  same cache lines.

### Multi-core streaming crossover (1 to 14 threads)

Warm single-core benchmarks favor L1 and L2 tables. On a streaming workload
(16M hands = 128 MB, 8 passes, dynamic chunks from an atomic cursor), we ran all
four fast CPU designs from 1 to 14 threads (`compare/run.sh`):

| threads | Palmistry (0 B, ours) | Palmistry-Cufflink (130 KB, ours) | OMPEval (~200 KB, ext) | Palmistry-Sidon (14.9 MB, ours) | 0 B vs OMPEval |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,484 | 1,668 | 1,540 | 1,342 | 0.96x |
| 2 | 2,873 | 3,041 | 3,025 | 2,605 | 0.95x |
| 4 | 5,723 | 5,907 | 5,994 | 5,063 | 0.95x |
| 8 | **11,040** | 10,682 | 10,506 | 9,199 | **1.05x** |
| 10 | **13,103** | 11,890 | 11,643 | 10,882 | **1.13x** |
| 12 | **14,398** | 13,117 | 12,534 | 11,524 | **1.15x** |
| 14 | **15,128** | 13,457 | 12,560 | 11,747 | **1.20x** |

Mhand/s. Around five to six threads, `palmistry` passes all three lookup-table
evaluators and finishes at **15.13 billion hands/s** on 14 threads (10.2x
scaling vs 8.1x–8.8x for the tables).

Three hardware effects explain the crossover. First, when 14 cores stream 128 MB
of hands through memory, table-based evaluators split their caches and load
ports between the hand stream and random table reads; the 14.9 MB L2 table gets
hit hardest because the 128 MB stream constantly evicts it from shared L2,
dropping it from 1,994 Mhand/s warm to dead last on streaming. Second, a
`palmistry` `Hand` is 8 bytes whereas additive-key layouts (OMPEval, L1, L2)
store 14–16 bytes per hand for rank keys plus suit masks, nearly doubling input
memory traffic. Third, the four efficiency cores only have 64 KB of L1D each, so
even the 130 KB table spills into shared L2 on those cores while register-only
NEON does not care.

That is why `evaluator.hpp` stays strictly table-free and the L1/L2/DRAM tables
live in `compare/shootout.cpp`.

---

## On the GPU (Palmistry-Furnace, Apple Metal)

Lookup tables do poorly on GPUs because random reads thrash small per-core
caches and stall warps. The small 100% branchless zero-table evaluator (the same
~35-line core behind `Palmistry-Cleanhand` and `Palmistry-Flatline`) has the opposite
profile: every thread runs in 16-bit registers with no shared lookup memory and
no branch divergence. The 64-bit `Hand` layout also maps straight onto a Metal
`ushort4` (`s.x`, `s.y`, `s.z`, `s.w` are the four suits), so loading a hand
into four suit registers takes no shifts or masks.

[`gpu/metal_bench.mm`](gpu/metal_bench.mm) (`make gpu`) runs the bit-identical
algorithm on Apple Silicon over zero-copy unified memory and measures four
workloads, from memory-bound streaming up to pure in-register compute:

![CPU to Apple Metal GPU throughput scaling](assets/palmistry_gpu.svg)

Measured on Apple M4 Pro (`make gpu`, medians over 9–11 runs; every kernel
verified against the CPU evaluator with zero mismatches):

| workload | median Ghand/s | best Ghand/s | time | notes |
|---|---:|---:|---:|---|
| Stream 16M hands (128 MB in + 64 MB out) | 18.86 | 19.30 | 0.89 ms | 226 GB/s (DRAM-bound) |
| Stream 16M hands -> histogram (128 MB read) | 27.09 | 28.19 | 0.62 ms | 217 GB/s (DRAM-bound) |
| Exact flop equity rollouts (262k x 990 x 2) | **50.98** | **53.78** | **9.9–10.2 ms** | **25.7–26.5M matchups/s** |
| Exhaustive `C(52, 7)` (133,784,560 hands) | **53.17** | **53.31** | **2.52 ms** | exact 9-category histogram |

The gap between the first two rows and the last two is the physical memory wall:

- **Streaming prebuilt hands is capped by DRAM bandwidth.** M4 Pro unified
  memory tops out at 273 GB/s on paper (~225–240 GB/s sustained). At 12 bytes
  per hand (8 in, 4 out), 18.9–19.3 Ghand/s is ~95% of practical DRAM bandwidth
  (only ~1.25x faster than all 14 CPU cores, since both share the same memory
  controller). Dropping the 4-byte score writeback and reducing into a histogram
  lifts that to 27.1 Ghand/s (217 GB/s), still read-bandwidth-bound.
- **Combining hands in GPU registers removes the memory wall.** When the GPU
  enumerates `C(52, 7)` or rolls out all `C(45, 2) = 990` turn+river pairs of a
  flop matchup, per-hand DRAM traffic drops to zero and throughput jumps to
  **50–53 billion hands/s** (~67–70% of the M4 Pro GPU's bare-metal ALU issue
  rate). Four GPU optimizations mattered there:
  1. Sorting 5-card `C(52, 7)` prefixes by their fifth card so all 32 threads in
     a simdgroup share identical loop bounds (no intra-warp tail idle time).
  2. Packing all nine category counts into three 32-bit `uint`s (3 x 10 bits)
     instead of a spilled local array or emulated 64-bit shifts.
  3. Keeping a precomputed 5- or 6-card `State5` so incremental updates add the
     final 1–2 cards without rerunning `popcount` or the 4-suit sorting network
     (since at most one suit can hold >= 3 cards in any 5-card hand, flush
     tracking collapses to comparing one suit index).
  4. Pruning impossible flushes (`max_suit <= 2`, ~65% of 5-card bases) and full
     houses/quads (five distinct ranks, ~51%) uniformly across the simdgroup
     before entering the inner loop.

In practice, enumerating `C(52, 7)` in 2.52 ms is mainly a stress test and
correctness check, whereas **26 million exact 990-runout flop matchups per
second** is directly useful: a full ~1,000-by-1,000 range-vs-range flop equity
matrix takes ~40 ms exact on a laptop GPU instead of seconds on CPU.

---

## Hardware limits, offline search, and machine learning

### How close is this to the ceiling?

- **Streaming from DRAM:** 19.3 Ghand/s on 12 B/hand is ~95% of sustained M4 Pro
  bandwidth; going faster requires fewer bytes per hand, not faster code.
- **Single-core 128-bit NEON:** 1.67 Ghand/s is within ~15–20% of what is
  reachable on 128-bit registers without switching the public API to suit-major
  input (+10%). Much higher single-core speed comes from wider vectors (AVX-512
  is 4x wider at 32 hands per register).
- **M4 Pro GPU compute:** 51–53 Ghand/s sits at roughly two-thirds of raw ALU
  issue peak; running the 14 CPU cores alongside the GPU would add ~15 Ghand/s
  on the same chip (~65–70 Ghand/s combined), and the same zero-table kernel
  scales almost linearly onto larger discrete GPUs.

### Can machine learning improve this?

For **exact 7-card river evaluation at runtime**, no. `palmistry` takes ~0.60 ns
per hand on one CPU core (under three cycles) and ~0.02 ns on GPU. Even a tiny
quantized MLP (say `52 -> 64 -> 32 -> 1`) needs over 5,000 multiply-adds, and
exact river hand strength jumps discontinuously across 4,824 classes where one
card changes high card into a straight flush.

Where search and ML actually help is either **offline** or **one street earlier**:

- **Offline circuit and key search.** A simulated-annealing superoptimizer over
  ARM64's bitwise instructions (STOKE / AlphaDev style) found a **9-op, depth-3**
  multiplicity network for `(ones, twos, threes, quads)` using three `BSL`/`BIF`
  bitwise-select instructions instead of the 10-op AND/OR network in
  `evaluator.hpp`. Clang lowers all three to `bif.16b` with zero extra `mov`s
  (~0.5% faster in `evaluate_batch`, and used directly in `compact/compact.hpp`'s
  `eval_autovec` and `eval_tiny_neon_batch`). On the LUT side, equivalence-aware
  key search trimmed the 130 KB L1 table to 128 KB (16 KB offsets + 96 KB XOR
  table + 16 KB flush), close to the floor set by having 49,205 distinct rank
  multisets.
- **Learned flop equity models (`ml/`).** Exact heads-up flop equity averages
  over all `C(45, 2) = 990` turn+river runouts (~585 million canonical matchups
  after `S_4 × Z_2` symmetry, too big for a flat table) and is smooth enough to
  learn directly from exact ground-truth labels generated by `palmistry`'s
  Metal GPU rollout kernel (`~17–26M` exact matchups/s). We trained and
  benchmarked a full suite of models in [`ml/`](ml/README.md) targeting two
  separate goals: maximum accuracy and minimum size/latency on CPU.

### Cartomancy: learned flop equity (`ml/`)

If `Palmistry` reads the finished 7-card hand, `Cartomancy` reads the two cards
that have not been dealt yet. Every matchup `(H0, H1, V0, V1, B0, B1, B2)` is
canonicalized under the full 48x symmetry group `S_4 × Z_2` before splitting,
training, or inference: suits are relabeled canonically (`S_4`), and the two
players are oriented so `eval5(H, B) >= eval5(V, B)` (`Z_2`, flipping
`eq -> 1 - eq` on return). Suit-isomorphic chops return exact `0.5` directly.
Train (200M exact matchups across two Metal GPU shards), val (500k), and test
(1,000,000) are partitioned by canonical 42-bit key hash so no suit permutation
or Hero/Villain swap of a test matchup ever enters training.

![Cartomancy Pareto frontier and CPU latency](assets/cartomancy_pareto.svg)

Controlled ablations on 4M matchups (~1.7M params each) established what matters
before scaling:

- **Loss and conditioning:** direct `L1 + MSE` on a shifted sigmoid
  (`1.04 * sigmoid(z) - 0.02`, letting drawing-dead `1.0000` hands reach exact
  `1.0` at finite logits) beat 3-way win/tie/loss cross-entropy by 2.55x on MAE
  (`0.1024%` vs `0.2615%`). Safe per-feature standardization (`std` floored at
  `0.25`) plus fused per-slot card embeddings (`7 × 52` table = 7 vector adds)
  cut error another third (`0.0692%` pure static, `0.0670%` with Turn1).
- **Architecture:** pre-RMSNorm SwiGLU residual networks beat ResMLP by 1.57x
  (`0.0670%` vs `0.1052%`) and a 7-card Transformer hybrid by 1.39x (`0.0929%`)
  while training 2.6x faster. Multiplicative gating maps directly onto
  combinatorial draw/blocker interactions.
- **Exact collapsed 13-rank Turn1:** on any flop, at most one suit per player
  has >= 4 cards, so all live non-flush suits of a given rank yield the exact
  same 6-card showdown score. Computing exact 45-card 1-ply turn equity takes
  only 13–22 `eval6` calls (`0` mismatches across 900,000 brute-force turn
  checks), giving tiny models a strong boost and cutting worst-case outliers.
- **Unseen-board generalization:** holding out 175 of the 1,755 canonical
  Hold'em flops (10%) completely from training produced `0.0854%` MAE on unseen
  flops vs `0.0758%` on seen flops (`+0.0096%` gap), confirming the network
  learns poker combinatorics rather than board memorization.

![Cartomancy stratified error breakdown and ablations](assets/cartomancy_diagnostics.svg)

For reference, one single runout out of 990 equals **`0.1010%`** (`1/990`). On
the same 1,000,000 test set, with-replacement Monte Carlo achieves `2.914%` MAE
at `K=100`, `1.303%` at `K=500`, `0.926%` at `K=990`, and `0.291%` at `K=10,000`.

**Goal 1 — Best accuracy (1,000,000 unseen canonical matchups):**

| model | features | params | fp16 size | test MAE | RMSE | P99 | Max | `<= 1` runout | MC equiv `K` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Cartomancy-ZeroPly** | `static` + cards (**0 turn evals**) | 9.87M | 19.2 MB | **0.0150%** | 0.0283% | **0.100%** | 2.97% | 99.03% | 3.76M |
| **Cartomancy-Augur** | `full` + 13-rank Turn1 | 9.89M | 19.2 MB | **0.0148%** | 0.0276% | 0.104% | 1.98% | 98.93% | 3.86M |
| **Cartomancy-Pythia** | `full` + Turn1 (`W=640, L=8`) | 20.22M | 39.4 MB | **0.0145%** | 0.0266% | **0.099%** | **1.88%** | 99.06% | 4.04M |
| **Cartomancy-Fates** (3-ens) | ZeroPly + Augur + Pythia | 39.98M | 77.7 MB | **0.0105%** | **0.0211%** | **0.078%** | 1.97% | **99.48%** | **7.64M** |

**Goal 2 — Smallest best-performing models (standalone C++17 NEON & Apple AMX, [`ml/flop_equity_eval.hpp`](ml/flop_equity_eval.hpp)):**

Benchmarked end-to-end on Apple M4 Pro on raw uncanonicalized deals (including
canonicalization and feature extraction) in the same process as exact 990-runout
CPU (`Palmistry` 8-wide NEON: **1,807–1,888 ns** 1-core, **6.18–6.41 M/s**
14-core):

| model | features | params | int8 / fp16 size | fp16 MAE | int8 QAT MAE | P99 | NEON 1c (14c) | AMX 1c (14c) | vs exact 1c |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Cartomancy-Pip** | `micro44_t1` | 1,153 | **1.5** / 2.5 KB | 0.628% | 0.657% | 3.34% | 424 ns (25.7 M/s) | 433 ns (22.0 M/s) | **4.3x** |
| **Cartomancy-Flick** | `compact` (0 turn) | 3,921 | **4.3** / 7.9 KB | 0.609% | 0.640% | 3.98% | **354 ns (30.8 M/s)** | **333 ns (28.0 M/s)** | **5.4x** |
| **Cartomancy-Peek** | `compact_t1` | 3,961 | **4.4** / 7.9 KB | **0.449%** | **0.464%** | 2.08% | 505 ns (21.8 M/s) | 445 ns (21.0 M/s) | **4.1x** |
| **Cartomancy-Blink** | `compact` (0 turn) | 14,753 | **15.6** / 29.2 KB | 0.339% | 0.358% | 1.79% | 642 ns (15.1 M/s) | **389 ns (20.7 M/s)** | **4.7x** |
| **Cartomancy-Glance** | `compact_t1` | 15,585 | **16.4** / 30.8 KB | **0.275%** | 0.306% | 1.33% | 810 ns (13.3 M/s) | 534 ns (16.1 M/s) | **3.4x** |
| **Cartomancy-Tabula** | `cards` (0 feat!) | 77,169 | 78.7 / 151.4 KB | **0.229%** | **0.232%** | 1.40% | 1,620 ns (6.5 M/s) | **400 ns (13.1 M/s)** | **4.5x** |
| **Cartomancy-Sleeve** | `full` (L1D fit!) | 62,273 | 63.2 / **122.3 KB** | **0.154%** | 0.207% | 0.83% | 2,208 ns (4.9 M/s) | **813 ns (5.3 M/s)** | **2.2x** |
| **Cartomancy-Sub1** | `full` | 135,041 | 135.6 / 264.7 KB | **0.099%** | 0.142% | 0.63% | 4,338 ns (2.5 M/s) | **1,048 ns (5.2 M/s)** | **1.7x** |
| **Cartomancy-Half** | `full` | 499,249 | 478.6 / 943.4 KB | **0.050%** | 0.088% | 0.32% | — | 1,784 ns (3.4 M/s) | 1.0x |

The systems tradeoff is clean and honest: on CPU, compact networks from 4 KB to
265 KB tap Apple Silicon's AMX matrix units (or panel-packed NEON) to beat exact
990-runout CPU evaluation by **1.7x–5.4x** at sub-runout to 0.6% MAE — and beat
`K=100` Monte Carlo at equal latency with 4.8x–12.7x lower error. On GPU, where
`palmistry`'s zero-table Metal kernel already hits 26.0M exact matchups/s, only
the smallest 1.5–4.4 KB models (`37–44M/s` in MPS fp16) run faster than exact
enumeration; larger models are mainly useful there as differentiable value
approximators or compact replacements for multi-gigabyte canonical tables. Nine
ready-to-run weights (`1.5 KB`–`265 KB`) are checked into [`ml/weights/`](ml/weights/)
with build targets `make ml-test-features`, `make ml-bench`, and `make ml-bench-amx`.

---

## Standalone CPU benchmarks

Apple M4 Pro, one core, evaluating prebuilt `Hand`s (`make bench`):

| | Mhand/s | ns/hand | workload |
|---|---|---|---|
| `evaluate`, one hand at a time | 382 | 2.62 | 2M random hands, best of 9 |
| `evaluate_batch`, eight at a time | **1553** | **0.64** | 2M random hands, best of 9 |
| Lexicographic C(52,7), scalar | 436 | 2.29 | all 133,784,560 hands, best of 3 |
| Lexicographic C(52,7), batch | **872** | **1.15** | all 133,784,560 hands, best of 3 |

> **Trust ratios over absolutes.** The same binary on the same idle machine
> drifts by around 6% between sittings due to thermals (compare 1553 here vs
> 1667 in the shootout sitting above). Every speedup claim in this repo comes
> from running variants alternately in one sitting, never from comparing numbers
> across sessions. Measured back-to-back against the single-pass NEON
> `evaluate_batch` it replaced (957 Mhand/s random, 733 Mhand/s enumeration):
> **1.62x** on random hands and **1.19x** on C(52,7) enumeration, with
> bit-identical checksums.

Quote one of the random-hands rows, and say which. Lexicographic C(52,7)
enumeration walks hands that differ by one card at a time and flatters branch
predictors; that is the number people usually publish and the number that means
least.

### Standalone thread scaling (`make bench-threads`)

Same machine (10 performance cores + 4 efficiency cores), streaming 16M hands
(128 MB, far larger than L2):

| threads | scalar | batch | scaling | cores |
|---:|---:|---:|---:|---|
| 1 | 379 | 1430 | 1.00x | |
| 4 | 1468 | 5465 | 3.82x | |
| 8 | 2590 | 9975 | 6.98x | performance cores |
| 14 | 3449 | **14307** | 10.00x | performance + efficiency |

Mhand/s (**1.63x** over the 8,801 Mhand/s measured on the previous single-pass
NEON batch in the same sitting). Work scheduling matters more than several
rounds of instruction tuning on heterogeneous cores:

| batch, 14 threads | Mhand/s |
|---|---:|
| even split across threads | 9811 |
| chunks from an atomic cursor | **14307** |

An even split hands an efficiency core the same share as a performance core and
waits for it, making 14 threads slower than 12. Dynamic chunks let each core
take what it can, and both schedulers are checked against each other's checksum.

---

## Correctness

`make test` checks `evaluator.hpp` across all 133,784,560 seven-card hands:

- exact category frequencies over all `C(52, 7)` hands
- exact number of distinct hand values (`4824`)
- targeted hand-versus-hand tie-breaking tests (wheel straight, three-pair
  kicker rule, etc.)
- every batch tail length from 0 to 40
- exact bit-for-bit equality between `evaluate_batch` and scalar `evaluate` on
  all 133,784,560 hands

The bitmask score encoding was additionally verified to be order-isomorphic to a
conventional rank-index score across all 133,784,560 hands. Likewise,
`make compact` verifies every compact evaluator bit-for-bit across all
133,784,560 hands, `make gpu` checks GPU streaming bit-for-bit against CPU on
1M random hands plus the exact `C(52, 7)` histogram and 100 exact 990-runout
flop rollouts, and `compare/run.sh` verifies ordering agreement across 4M random
pairs against every external evaluator and every L1/L2 table.

## Prior art

Nearly every technique here has been invented before, in several cases more than
once, and it would be wrong to present any of it as new. What follows is as
accurate as I have been able to establish.

**[ACE_eval](https://github.com/ashelly/ACE_eval) by ashelly, which its own
README traces back to a
[StackOverflow code-golf answer](https://stackoverflow.com/a/3392025) from August
2010, is the closest ancestor.** Its README describes a 32-bit score laid out as
`RRRR..AKQJT98765432akqjt98765432`, that is a 4-bit category followed by 13 value
bits and 13 kicker bits, "arranged so that if V(a) > V(b) then hand a beats hand
b". That is the same score encoding used here. It also already contains the
shared branchless kicker tail across trips, two pair, one pair and high card,
including the `pl = twos & (twos-1)` step, the three-pairs test, and the
conditional extra bit drop. If you find the ideas in this README interesting, ACE
is where they came from.

**[girving/poker](https://github.com/girving/poker) by Geoffrey Irving (2011)**
independently arrived at the four-suit-lane 64-bit representation, the same
`u & u>>2 & unique>>3` straight detection, bitmask score fields, and all four
suit popcounts in a single SWAR pass with a branchless "at least five" test. It
is branch-free by computing all categories and taking a maximum.

**girving also got to batching across hands first, and the batch path here is his
design, not a new one.** His evaluator is OpenCL and its working type is `ulong4`,
where each 64-bit lane holds one entire hand with the four suits at bit offsets
0/13/26/39 inside it. The two axes are orthogonal: bit offsets carry suits, vector
lanes carry hands. Verified from source at `06fa71d`, where the SWAR masks are
declared as the *scalar* `cards_t` and then combined with vector operands, which is
only coherent if every lane independently holds all four suits. So the combination
that matters, table-free plus data-parallel across hands plus a branchless select
chain in place of the cascade, is his, in 2011.

Two things differ, and only the second is a claim.

He needs no transpose at all, because he never spends lanes on suits. A hand is 52
bits and a lane is 64, so a whole hand fits in one lane and batching is just N
hands in N lanes, which an ordinary contiguous `vload4` already gives you. OpenCL C
has no de-interleaving load primitive, so he could not have used one. This
evaluator spends lanes on hands *per suit*, four `uint16x8_t` registers of eight
hands each, which does need a transpose and gets it from `vld4q_u16` for one
instruction. The payoff is density, eight hands per 128-bit register against two,
and no masking between suit fields, since separate registers cannot leak bits the
way adjacent 13-bit fields inside one lane can. Using a de-interleaving load for
array-of-structs to struct-of-arrays is a well-known general SIMD technique, written
up by Fabian Giesen in
[SIMD transposes 2](https://fgiesen.wordpress.com/2013/08/29/simd-transposes-2/)
(2013), and is not claimed here.

What he does *not* do is pull rare categories out of the main SIMD loop. There is no
`any(`/`all(` anywhere in his evaluator, every `max` is component-wise rather than
horizontal, and his own pre-branchless ancestor's `if (flushes) { ... }` was deleted
outright when it was vectorised, so the wasted work is never clawed back. Deferring
flushes, full houses, and quads into separate second-pass queues (replacing an
earlier `vmaxvq` flush guard) is the one part of the batch path for which no prior
art turned up.

**[wide-hand-eval](https://github.com/SavaGlavan/wide-hand-eval) by SavaGlavan
uses essentially the same kernel, and landed shortly before this batch path.** Its
commit is dated 2026-07-15, fifteen days before `palmistry`'s 8-wide NEON batch path
(2026-07-30), though our no-LUT scalar core dates from 2026-05-08. It is Rust on
AVX-512, batching sixteen hands, and matches in the parts that matter: verified from
source, it `transmute`s a `u64x16` of hands into a `u16x64`, which is the same
16-bit suit-lane layout; it detects flushes with `count_ones()`, `simd_ge(splat(5))`
and a `select`, which is the same per-lane popcount and threshold; it folds suits
with `x | x >> 32` then `| >> 16`; and it carries no tables. Landing on the same
structure in the same month is not especially surprising: it is a straightforward
layout for wide SIMD, and AI-assisted development tends to converge on the same
prior tricks anyway.

The instructive difference is the transpose. x86 has no four-way de-interleaving
load, so wide-hand-eval spells it out as `simd_swizzle!` over indices
`[0,4,8,...]`, `[1,5,9,...]` and so on: precisely what `LD4` does in hardware,
written by hand because the hardware will not. Giesen's article and
[this Stack Overflow answer](https://stackoverflow.com/questions/37106500) both
note the asymmetry directly, the latter advising that you should not pass on
de-interleaving loads where they exist.

That also explains why nobody had used `vld4q_u16` for this. It needs a 16-bit suit
stride *and* batching across hands *and* NEON, and those have not co-occurred.
[zig-poker-eval](https://github.com/lox/zig-poker-eval) (2025) batches on NEON but
lays suits out at a 13-bit stride (`[13 spades][13 hearts][13 diamonds][13 clubs]`,
verified from source), which forecloses a stride-4 load outright. OMPEval is the
sharpest case: its `Hand` comments "Bits 64-128: Bit mask for all cards (suits are
in 16-bit groups)" immediately above `__m128i mData`, so it has the 16-bit stride
and SIMD in the same struct, and still every intrinsic it uses works within a single
hand. The prerequisites existed and went unused.

Limits of that search: Two Plus Two's evaluator mega-thread, poker-ai.org,
r/simd and Stack Overflow were swept and are clean, but zekyll's own OMPEval
announcement thread is unreachable, and X, Discord, Usenet and non-English forums
were not searched. Steve Brecher's HandEval was never inspected. "No prior art
found" is all that is claimed.

Other independent arrivals at the bitmask-comparable score:
[MrKWatkins](https://www.mrkwatkins.co.uk/evaluating-poker-hands/) (2022), who
documents the identical "secondary rank mask, primary rank mask, hand type"
layout, and [ngoc](https://blog.ngoc.io/posts/stacking-chips) (2025).

Further credits:

- The four-suit-lane representation appears in Steve Brecher's HandEval and in
  Andrew Prock's [PokerStove](https://github.com/andrewprock/pokerstove), among
  others. Those two are worth keeping as separate credits, because PokerStove's
  stride is 13 bits, not 16. The 16-bit lane stride specifically is used by
  MrKWatkins, ngoc and OMPEval.
- Detecting a run by ANDing shifted copies of a bitboard predates poker work
  entirely. The canonical reference is John Tromp's
  [Fhourstones](https://en.wikipedia.org/wiki/Fhourstones) Connect-4 solver
  (1996).
- Computing "appears at least N times" by pure bitwise operations on suit lanes
  is standard. PokerStove uses direct symmetric-function formulas, girving uses
  an AND/OR tree, ACE uses a 2-bit SWAR add. This evaluator used to use a
  bit-slice counter, a textbook idiom outside poker (see
  [chessprogramming on SWAR](https://www.chessprogramming.org/SIMD_and_SWAR_Techniques)),
  and folding it into the pair tree above moved it onto the same ground as
  girving and PokerStove. The tree is theirs, not mine. What I have not found
  elsewhere is doing it without extracting the lanes at all, by pairing them with
  a shift by 16 and the pairs with a shift by 32 so the whole tree runs on the
  undivided 64-bit word.
- [Cactus Kev](http://suffe.cool/poker/evaluator.html) uses a 13-bit rank mask,
  but as a table index rather than as an ordered score, which is a different
  idea that is easy to confuse with this one.
- The compact additive Sidon-4 rank keys used in `compare/shootout.cpp`'s 14.9 MB
  L2 table are from [SKPokerEval](https://github.com/kennethshackleton/SKPokerEval)
  and [OMPEval](https://github.com/zekyll/OMPEval).

Two things I have looked for and **not** found prior art for, which is weaker
evidence than finding it:

1. Deriving the category arithmetically as `(twos != 0) + (pair_lo != 0)`, so
   that it is the popcount of the primary field rather than a separate decision.
   This claim used to be stronger: the term `2 * (threes != 0)` folded trips into
   the same straight-line block, and ACE by contrast reaches the same tail through
   an `else if` chain and handles trips separately. Trips is now resolved
   separately here too, for the branch-prediction reason given above, which moves
   this evaluator's *structure* closer to ACE's and leaves only the arithmetic
   category itself as the part I have not found elsewhere.
2. The NEON `cnt` + `uaddlp` lowering of the suit count. The SWAR equivalent is
   girving's, from 2011.

Descended from [palmistry2](https://github.com/felixubl/palmistry2), which
descends in turn from six earlier generations going back to September 2025.
[LINEAGE.md](LINEAGE.md) tells that story, and every generation is in this
repository under [`history/`](history).

## Licence

GPL-3.0, inherited from palmistry2. See [LICENSE](LICENSE).
