# palmistry

Disclaimer: After writing my own little hand evaluator I wanted to test what Claude can design. And well, it just took a few prompts and some slight corrections and one little thing I actually proposed (I was quite proud of that) and it wrote probably the fastest 7 Hand Poker Evaluator that does not use any look-up-tables there is... Later I handed it to Antigravity (Gemini), which pushed the batch path another 1.6x faster (essentially tying OMPEval on one core and passing it across multiple cores) and ran the lookup-table size study and comparisons below.

Zero-lookup-table 7-card Texas Hold'em poker hand evaluator in C++.

Most fast poker evaluators are fast because they precompute. They build a table,
sometimes a very large one, and turn evaluation into a handful of array reads.
This one has no table at all. Its entire data footprint is zero bytes. A hand
lives in a single 64-bit integer, and both its category and its kickers are
extracted by bit manipulation on that one word.

It evaluates about **380–420 million hands per second** one hand at a time on one core
of an Apple M4 Pro, about **1550–1590 million per second** when hands arrive in bulk
through a two-pass eight-wide NEON path that produces bit-identical scores,
**14.3–15.2 billion hands per second** across all fourteen CPU cores, and up to
**53 billion hands per second** on the same chip's Metal GPU (enumerating all
133,784,560 seven-card hands in **2.52 ms**). On one core the CPU batch path
virtually ties [OMPEval](https://github.com/zekyll/OMPEval)'s ~200 KB table; across
all cores it pulls ahead of both OMPEval and a custom 130 KB L1 table. As far as I
can measure that makes it the fastest table-free 7-card evaluator available.

The techniques it uses are mostly not mine. See [Prior art](#prior-art) at the
bottom, which is the most important section in this file.

## Benchmarks

Apple M4 Pro, one core, evaluating prebuilt `Hand`s (`make bench`):

| | Mhand/s | ns/hand | workload |
|---|---|---|---|
| `evaluate`, one hand at a time | 382 | 2.62 | 2M random hands, best of 9 |
| `evaluate_batch`, eight at a time | **1553** | **0.64** | 2M random hands, best of 9 |
| Lexicographic C(52,7), scalar | 436 | 2.29 | all 133,784,560 hands, best of 3 |
| Lexicographic C(52,7), batch | **872** | **1.15** | all 133,784,560 hands, best of 3 |

> **Trust ratios over absolutes.** The same binary on the same idle machine drifts
> by around 6% between sittings, presumably thermal: the immediately preceding
> version of this evaluator measured 285.6 Mhand/s early in one session and 268.3
> late in it, with identical code. So every speedup claim here comes from running
> the binaries alternately within one sitting, never from comparing numbers taken
> at different times. Measured back-to-back in the same sitting against the
> single-pass NEON `evaluate_batch` it replaced (957 Mhand/s random, 733 Mhand/s
> enumeration): **1.62x** on random hands and **1.19x** on C(52,7) enumeration,
> with bit-identical checksums.
>
> One older row, hand-building included (was 214), was dropped rather than carried
> forward, having not been re-measured.

Quote one of the first two rows, and say which. The enumeration figures walk hands
in lexicographic order, so consecutive hands differ by a single card and the branch
predictor gets an easy ride; that is the number everyone publishes and the number
that means least. Note the batch path gains *less* on the enumeration than on
random hands, which is the same effect seen from the other side: the scalar path
has branches to be flattered, and the batch path has fewer to flatter.

### Across cores

`make bench-threads`, same machine, 10 performance cores and 4 efficiency cores.
This is a deliberately harsher harness than the table above: 16M hands is 128 MB,
far too much for cache, so it measures a streaming workload rather than a warm one.
That is why one thread reads 1430 here against 1553 above, and it is the more honest
number for a simulation that will not fit in L2.

| threads | scalar | batch | | |
|---|---|---|---|---|
| 1 | 379 | 1430 | | |
| 4 | 1468 | 5465 | 3.82x | |
| 8 | 2590 | 9975 | 6.98x | performance cores |
| 14 | 3449 | **14307** | 10.00x | performance + efficiency |

Mhand/s. So about **14.3 billion hands a second** on one M4 Pro, 0.070 ns/hand
(**1.63x** over the 8801 Mhand/s measured on the previous single-pass NEON batch
in the same sitting).

Scaling depends heavily on how the work is handed out, and that choice is worth
more than several rounds of instruction tuning:

| batch, 14 threads | Mhand/s |
|---|---|
| even split across threads | 9811 |
| chunks from an atomic cursor | **14307** |

An even split gives an efficiency core the same share as a performance core and
then waits for it, so the whole run finishes at efficiency-core speed and adding
those four cores makes things **worse** than the 8005 an even split gets from 12.
Handing out chunks lets each core take what it can, and scaling becomes monotonic.
Both schedulers are checked against each other's checksum in the benchmark, because
a scheduler that quietly dropped work would simply look faster.

## Quick start

Requires arm64. The flush test and the batch path use NEON.

```
make            # builds eval, test, compact and both benches into build/
make run        # a handful of illustrative hands
make test       # exhaustive correctness, a few seconds
make bench      # both workloads, both entry points
make bench-threads   # thread scaling, both entry points, both schedulers
make compact    # exhaustive check and benchmark for compact/compact.hpp
make gpu        # Apple Metal GPU verifier and benchmark (macOS)
```

Pass seven cards as rank then suit, suits being `cdhs`:

```
$ ./build/eval Ah Kh Qh Jh Th 2c 3d
Ah Kh Qh Jh Th 2c 3d     -> straight flush A raw=0x22000000

$ ./build/eval 7c 7d 5c 5d 3h 3s Ac
7c 7d 5c 5d 3h 3s Ac     -> two pair 75 + A raw=0x8051000
```

As a library, include `evaluator.hpp` and hand it a `Hand`:

```cpp
using namespace pokereval;

Hand hand = 0;
add_card(hand, make_card(/*suit=*/2, /*rank=*/12));   // Ah
// ... six more

const Evaluator eval;
const Score score = eval.evaluate(hand);   // compare these with <, >, ==
```

Scores are directly comparable. A higher `Score` is a better hand, and equal
scores are genuine ties. There is nothing to unpack before comparing.

## How it works

### A hand is one 64-bit word

Four lanes of 16 bits, one per suit. Within a lane, bit *r* is set if you hold
that rank in that suit. Thirteen ranks need thirteen bits, so three bits per lane
go unused, and that slack is what makes the arithmetic below work.

```
 bits 63..48    bits 47..32    bits 31..16    bits 15..0
   spades         hearts        diamonds        clubs
 ...A K Q J .   ...A K Q J .   ...A K Q J .   ...A K Q J .
```

A `Card` is `suit * 16 + rank`, which is deliberately the card's own bit index in
that word. So adding a card is one shift and one OR, with no division and no
table:

```cpp
inline Hand card_bit(Card card) { return Hand(1) << card; }
```

### Counting rank multiplicities

You need to know which ranks appear twice, three times, four times. The obvious
way is to loop over seven cards and tally.

Think of it as four voters, one per suit, each voting for every rank it holds.
You are not interested in exact totals, only in four thresholds: seen at least
once, twice, three times, four times. Those four thresholds are the four
*symmetric* functions of four inputs, which means they form a sorting network,
and a network is a tree rather than a chain. So pair the voters up instead of
folding them in one at a time:

```cpp
a = s0 & s1;  b = s0 | s1;   // both of the first pair, either of the first pair
c = s2 & s3;  d = s2 | s3;

ones = b | d;                quads = a & c;
twos = (a | c) | (b & d);    threes = (a | c) & (b & d);
```

Read `a` as "at least two of {s0,s1}" and `b` as "at least one of {s0,s1}". Then
two copies overall means either one pair doubled up (`a | c`) or one from each
pair (`b & d`), and three copies means both of those at once. `twos` and `threes`
sharing their two operands is what makes this cheap: they are just `u | v` and
`u & v`.

The lanes never have to be pulled out separately either. Pairing (s0,s1) and
(s2,s3) is a shift by 16, and pairing the pairs is a shift by 32, so the whole
thing runs on the undivided 64-bit word:

```cpp
const Hand p = hand & (hand >> 16);   // lane 0 holds a, lane 2 holds c
const Hand q = hand | (hand >> 16);   // lane 0 holds b, lane 2 holds d
```

arm64 folds a shifted second operand into a logical op for free, so both of those
are one instruction. Thirteen ranks are resolved at once, in nine operations of
dependency depth four, and no card is ever looked at individually.

### Straights without a lookup

Write the ranks you hold as a strip of tape with a hole punched at each one. Lay
four more copies of the tape on top, each slid one position further along. Where
light passes through all five layers, five consecutive ranks are present.

The wheel (A-2-3-4-5) is the awkward case, because the ace sits at the top of the
strip rather than the bottom. Rather than give it its own test, punch a second
hole for the ace *below* the two, in a 14-bit frame where rank r sits at bit r+1
and the ace is repeated at bit 0. Now the wheel is an ordinary run like any other.

```cpp
const uint32_t m = uint32_t(mask) << 1 | uint32_t(mask >> 12);
const uint32_t a = m & (m >> 1);        // two in a row
const uint32_t b = a & (a >> 2);        // four in a row
const uint32_t tops = (m & (b << 4)) | 1u;
```

`tops` marks each run at its *highest* rank, which costs no more than marking the
lowest, and it pays for itself twice over. It leaves bit 0 free, because a run can
never be topped by the repeated ace, and a spare bit 0 is somewhere to put a
sentinel. With the `| 1` in place the highest set bit can be taken with `clz`,
which is two instructions and would otherwise need a guard for the no-straight
case, instead of a four-step shift-or smear.

### Flushes in a single pass

A flush needs five cards in one suit, so you need the population count of each of
the four lanes. Asking for four scalar popcounts is surprisingly expensive on
arm64: each `__builtin_popcount` compiles to an `fmov`/`cnt`/`uaddlv`/`fmov`
round trip through the vector unit, and the compiler chains all four behind
branches. Since 97% of hands are not flushes, almost every hand paid for all
four.

One NEON `cnt` plus `uaddlp` counts all four lanes at once. The "at least five"
test then stays in the vector unit as well, because the counts are already sitting
there and one `cmhs` against a splat of five is cheaper than moving them out:

```cpp
const uint16x4_t counts = vpaddl_u8(vcnt_u8(v));
const uint64_t hit = vget_lane_u64(
    vreinterpret_u64_u16(vcge_u16(counts, vdup_n_u16(5))), 0);
```

That is all the hot path does. *Which* suit flushed, what ranks it holds and how
many of them there are cost a `ctz` and two shifts that 96.9% of hands have no use
for, so they live inside the flush branch rather than in front of it. Left in
front, the compiler hoists them and every hand pays for six instructions that
almost no hand reads. A hit lane also comes back all-ones rather than as a single
bit part-way up the lane, which puts `ctz` exactly on the lane boundary and saves
realigning it.

### Bitmask score encoding

A score has to answer "which hand wins", so the natural encoding is a category
followed by the tie-breaking ranks in descending order. Store those ranks as
numbers and comparing two hands means walking the list until they differ.
Extracting them means five rounds of count-leading-zeros, each one waiting on the
last, which is slow.

Store the ranks as a **bitmask** instead and the comparison becomes free. Suppose
two hands come down to their top five cards:

```
        A  K  Q  J  T  9  8  7  6  5  4  3  2
A K 9 5 2:  1  1  0  0  0  1  0  0  0  1  0  0  1   = 6281
A K 9 6 4:  1  1  0  0  0  1  0  0  1  0  1  0  0   = 6292
```

6292 beats 6281 because the six beats the five. Comparing two binary numbers means
finding the highest bit where they differ, and comparing two poker hands means
finding the highest rank where they differ. As long as both masks hold the same
number of bits, integer order *is* poker order.

So a score packs a category and two rank masks:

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

Every field holds a fixed number of bits for its category, so the property holds
everywhere. And trimming a mask to its top few ranks stops being a loop and
becomes the oldest trick in the book, clearing the lowest set bit:

```cpp
inline uint16_t drop_low(uint16_t mask) { return mask & (mask - 1); }
```

### Shared tail for high card, one pair, and two pair

Two pair, one pair and high card are 84.7% of all hands. Written the obvious way
that is three branches and three different kicker routines. But once straight
flush, quads, full house, flush, straight and trips have been ruled out, those
three categories are the same shape: some ranks you hold multiples of, then
kickers, then nothing. Written in terms of the masks above they turn out to be the
same code.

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

The category falls out arithmetically, and it is not really an independent
quantity: it is the popcount of `primary`. One pair sets the first term, two pair
sets both, high card sets neither and lands on zero.

The only wrinkle is three pairs, which is possible with seven cards. You keep the
better two, and the third pair's rank stays in the running as an ordinary kicker,
so one fewer card gets dropped. That is what the `three_pairs` select and the
conditional subtrahend on the last drop are for. Spelling the second drop as
`trimmed - !three_pairs` rather than as a second ternary reads the flag once into
a 0/1 register instead of twice into two selects.

No data-dependent branch, and five sixths of all hands leave through it.

### Handling trips earlier

Trips used to come through that block too, which is what the old
`2 * (threes != 0)` term in the category was for. It no longer does, and the
reason is a branch that cannot be predicted.

Quads and a full house both need three of a rank, so one test gates the whole
multiples block, and 92.4% of hands skip it. But *inside* that block, "is this a
full house or only trips" splits about two to one, which is the one test in the
evaluator whose direction the predictor has no way to learn. So the block resolves
both with selects and returns unconditionally rather than dropping bare trips out
of the bottom. Bare trips means `twos` holds the trip rank alone, so `primary` is
the trip rank either way and only the category and the kickers differ.

That has a pleasant knock-on effect. Trips can no longer reach the common tail, so
the tail's category loses a term and its two remaining terms are exactly
`popcount(primary)`.

### Why the scalar path keeps its branches

The obvious next step is to go fully branchless: compute a candidate score for
all nine categories and take the maximum. I tried it *one hand at a time*. It runs
at **less than half the speed**. (That is not a criticism of the designs that do
this, such as girving's. They are vector designs, where it is the right answer, as
the next section works out.) The branches for the rare categories are predicted almost perfectly
because they are rare, so they cost close to nothing, while computing eight
scores you throw away costs a great deal. The cheap branches stay.

### Batching eight hands in NEON

`evaluate_batch` runs the same evaluator eight hands wide in NEON and is about 4x
faster per hand than the scalar path. Nothing about the poker logic changes: every
step is bitwise work on 13-bit rank masks, and an AND does not care whether the
register holds one hand or eight side by side. Three ideas make it fast.

**The transpose costs one instruction.** Vector code wants one register holding the
clubs of eight different hands, another the diamonds, and so on. That is the
transpose of what a `Hand` is, one word holding four suits, and a transpose normally
costs a fistful of shuffles, which is exactly the overhead that makes a lot of
plausible-looking vectorisation not worth doing. Here one instruction does it.
`vld4q_u16` is a four-way *de-interleaving* load: it reads 32 consecutive `uint16`
and deals every fourth one to the same register, like dealing cards. Eight
consecutive hands in memory *are* 32 consecutive `uint16`, and every fourth one is
the same suit. So the load already is the transpose.

That only falls out because a hand's four suit lanes are contiguous 16-bit words,
which was chosen so that a card's code is its own bit index. The batch path is
collecting a dividend on a decision made for an unrelated reason.

One instruction is not the same as free: feeding the same kernel four *already*
transposed suit-major arrays through four plain `vld1q_u16` measures about **10%
faster** (~1720 Mhand/s vs ~1560 Mhand/s). A caller that generates its own hands
(such as an equity simulator) can store them suit-major to claim that gain; the
public API takes ordinary `Hand`s so callers do not have to manage four arrays.

**Rare hands are pushed into a second pass.** In a single-pass eight-wide kernel,
branching around flushes still mispredicts on `1 - 0.9694^8 = 22%` of random
batches, because it only takes one flush in eight to trip the guard. Full houses
(2.60%) and quads (0.17%) have the opposite problem: running them inline wastes
about nineteen vector instructions on every batch for under 3% of hands.

Instead, `evaluate_batch` works through 1024-hand chunks (small enough to stay in
L1) in two passes. Pass 1 is completely branchless and scores everything except
flushes, full houses and quads (94.2% of hands) straight into the output array. At
the same time it appends any batch containing a flush or a full house/quads onto
two small stack queues without branching (`n += (mask != 0)`). Pass 2 then walks
each queue separately, gathers only the flagged hands, and runs them eight at a time
through dedicated NEON kernels (`evaluate8_known_flush` and `evaluate8_known_fhq`),
falling back to small scalar helpers for the last few hands. Keeping the two queues
separate matters: mixing flushes (3.06%) and full houses/quads (2.76%) in one queue
introduces a roughly 50/50 branch in Pass 2 and costs about 250 Mhand/s.

**Packing scores stays in 16-bit lanes.** Widening `category`, `primary` and
`secondary` into two 32-bit vectors takes eleven ops and two stores. `vstore_scores`
stays in 16-bit lanes instead, builds the low and high halfwords with two
shift-left-inserts (`vsliq_n_u16`), and interleaves them straight into memory with a
single `vst2q_u16`. Combined with a zero-shift straight extractor
(`0x4000 >> clz(tops)`), that shaves over fifteen instructions off every eight hands.

The two paths are one algorithm, so `make test` cross-checks every one of the
133,784,560 scores from the batch path against the scalar path, and only then
counts the histogram. They agree exactly, including the scalar fallback that
handles any remainder under eight.

## Comparison with other evaluators

![Throughput vs lookup table size and multi-core streaming crossover](assets/pareto_crossover.svg)

All five evaluators below were cloned, rebuilt and run in **one process, on the same
hands, alternating**, best of 5. Every evaluator gets its own preferred prebuilt
representation, built before the clock starts, in its own contiguous array. 128k
hands, so nothing is measuring memory bandwidth. Built with `-flto`, because ACE and
phevaluator live in separate translation units and would otherwise pay a real call
per hand while the header-inline evaluators do not.

Reproduce everything in this section and the next with `compare/run.sh`, which
clones the four external repositories, builds them and runs the harness. It is not a
`make` target because it needs the network.

| evaluator | Mhand/s | ns/hand | table |
|---|---:|---:|---:|
| [OMPEval](https://github.com/zekyll/OMPEval) | 1606 | 0.62 | ~200 KB |
| **palmistry, `evaluate_batch`** | **1587** | **0.63** | **0 B** |
| [SKPokerEval](https://github.com/kennethshackleton/SKPokerEval) | 615 | 1.63 | 172 KB |
| **palmistry, `evaluate`** | **421** | **2.38** | **0 B** |
| [ACE_eval](https://github.com/ashelly/ACE_eval) | 209 | 4.78 | 0 B |
| [phevaluator](https://github.com/HenryRLee/PokerHandEvaluator) | 97 | 10.28 | ~150 KB |

Agreement was checked directly: zero category disagreements against ACE over
131,072 hands, and zero *ordering* disagreements against every rival (and against
the 130 KB table below) over 4M random hand pairs. Ordering rather than equality is
the right test, since every evaluator encodes its scores differently and only the
induced order has to match.

Each rival gets its own best entry point. ACE ships six variants and its README
names `ace_eval_decompress.c` as the fastest; that is also the table-free one, and
it measured 3.4x its siblings here, so the choice is not close. SKPokerEval uses
`SevenEval::GetRank`, and phevaluator exposes one 7-card function.

**Against the other table-free evaluator, this one is 2.0x faster one hand at a
time and 7.6x faster in bulk.** ACE's own published figure is 72 Mhps, measured on
a 2012 mobile i5, so it needed re-running on the same hardware to mean anything.

**Against the fastest existing table-based evaluator, `evaluate_batch` is now
basically tied on one core (1587 vs 1606 Mhand/s) with zero bytes of tables.** The
earlier single-pass NEON version trailed OMPEval by 1.5x (1018 vs 1560). Moving the
rare hands into a second pass closed almost all of that gap on one core, and as the
next section shows, flips it once you run across multiple cores.

One caveat: `evaluate_batch` needs hands in blocks of eight, so a caller with
strictly one hand at a time still faces 3.8x against OMPEval (421 vs 1606). On the
other hand, OMPEval has no batch API and its dependent table reads do not vectorise
the way bit ops do.

**Having a table does not automatically make an evaluator faster.** SKPokerEval
(172 KB) and phevaluator (~150 KB) both carry sizable tables and are 2.6x and 16.4x
slower than `palmistry`'s batch path (even scalar `palmistry` is 4.3x faster than
phevaluator). Both take seven separate card ids per call and combine them on the
fly, so they pay per card where bitboard and additive-hand layouts pay per hand.

## How speed changes with table size (0 B to 268 MB)

Once a zero-table evaluator hits 1587 Mhand/s, it is worth asking what the whole
trade-off curve looks like, from 0 B all the way up to a flat dictionary of every
7-card hand (`C(52, 7) = 133,784,560`, or 268 MB at two bytes per hand).

You might expect a full dictionary to be the speed ceiling. On a real CPU with a
cache hierarchy it is nowhere close: throughput rises up to L1 size, then drops off
hard once the table spills into L2 and DRAM.

All rows below come from the same `compare/run.sh` run on random hands (128k warm
hands for the cache-sized evaluators; 1M distinct random hands for the 130 MB and
268 MB models so they actually miss L2):

| design | table size | sits in | Mhand/s (1 core) | ns/hand | vs `palmistry` 0 B |
|---|---:|---|---:|---:|---:|
| `palmistry, evaluate` (scalar) | 0 B | registers | 421 | 2.38 | 0.27x |
| **`palmistry, evaluate_batch` (NEON)** | **0 B** | **registers** | **1587** | **0.63** | **1.00x** |
| `palmistry` + `STRAIGHT[8192]` (scalar) | 8 KB | L1D | 552 | 1.81 | 0.35x |
| **Eq-Class row-displaced LUT (scalar)** | **130 KB** | **L1D (114 KB hot)** | **1572** | **0.64** | **0.99x** |
| **Eq-Class row-displaced LUT (batch4 SoA)** | **130 KB** | **L1D (114 KB hot)** | **2141** | **0.47** | **1.35x** |
| OMPEval | ~200 KB | L1D/L2 | 1606 | 0.62 | 1.01x |
| 1-load direct hash (ceiling) | 4 MB | L2 | 1677 | 0.60 | 1.06x |
| TwoPlusTwo-style 7-step chase | 130 MB | DRAM | 27.1 | 36.92 | 0.017x (59x slower) |
| Flat `C(52,7)` dictionary (1-load ceiling) | 268 MB | DRAM | 290.4 | 3.44 | 0.18x (5.5x slower) |

**A full dictionary is much slower than no table at all.** Even an idealized 268 MB
flat array (`dict[idx]`, one load per hand, pretending the combinadic index is free)
only reaches 290 Mhand/s on random hands with 4-way unrolling: 5.5x slower than
`palmistry` with zero bytes. The classic
[TwoPlusTwo evaluator](https://github.com/tangentforks/TwoPlusTwoHandEvaluator)
(130 MB, seven dependent loads per hand) drops to 27.1 Mhand/s here (19 Mhand/s on
OMPEval's published benchmark), 59x slower than `0 B` NEON. Those huge tables look
fast in lexicographic enumeration only because consecutive hands differ by one card
and keep hitting the same cache lines.

**Small tables (8 KB to 32 KB) help scalar code, not SIMD.** Replacing
`straight_bit()` with an 8 KB `STRAIGHT[8192]` array bumps scalar `palmistry` from
421 to 552 Mhand/s (+31%). Going to 16 KB or 32 KB for straight plus top-5 kickers
runs into the same scalar branch-mispredict wall and still sits well behind the
zero-table batch path. ARM64 NEON has no vector gather for 13-bit indices, so
turning eight vector lanes into eight scalar memory reads costs more than computing
straights in four vector instructions.

**The single-core sweet spot is right at the L1 edge (130 KB).** To beat `0 B` NEON
on one core, a table has to replace the whole non-flush evaluation with one or two
reads and still fit in L1D (128 KB). There are 49,205 distinct 7-card rank multisets
(indexed by additive rank keys, like OMPEval), but they only produce 3,537 distinct
non-flush hand scores, so on average about 14 different multisets share the exact
same answer. Packing the rows of the offset table while allowing two multisets to
land on the same slot whenever their scores match, and pre-subtracting the row base
into 16-bit offsets (`tab16[uint16_t(off16[r >> 12] + uint16_t(r))]`), fits all
49,205 non-flush hands into 114 KB (16 KB offsets + 98 KB values). Add a 16 KB
flush table (touched on 3.06% of hands) and the whole thing is 130 KB, verified
exact across all 133,784,560 hands. Batched four at a time with deferred flushes
(in `compare/shootout.cpp`), it hits **2141 Mhand/s** (0.47 ns/hand), beating even a
4 MB single-load L2 hash (1677 Mhand/s) because two L1 hits beat one L2 hit.

**Across multiple cores, zero tables wins back the lead.** That 130 KB table wins on
one warm core, so we also ran a streaming benchmark (16M hands, 128 MB, 8 passes,
dynamic chunks) from 1 to 14 threads in `compare/run.sh`:

| threads | `palmistry` (0 B) | OMPEval (~200 KB) | Eq-Class LUT (130 KB) | `0 B` vs OMPEval | `0 B` vs 130 KB |
|---:|---:|---:|---:|---:|---:|
| 1 | 1515 | 1545 | 1679 | 0.98x | 0.90x |
| 2 | 2920 | 2984 | 3227 | 0.98x | 0.90x |
| 4 | 5733 | 5779 | 6238 | 0.99x | 0.92x |
| 8 | **11149** | 10607 | 11355 | **1.05x** | 0.98x |
| 10 | **13699** | 12117 | 13260 | **1.13x** | **1.03x** |
| 12 | **14753** | 12685 | 13731 | **1.16x** | **1.07x** |
| 14 | **15170** | 12913 | 13761 | **1.17x** | **1.10x** |

Mhand/s. On a real streaming workload, `palmistry` passes OMPEval around five
threads and passes the 130 KB L1 table around nine threads, topping out at **15.17
billion hands a second** on 14 threads (10.0x scaling vs 8.4x for OMPEval and 8.2x
for the 130 KB table).

The reason is straightforward. When 14 cores are streaming 128 MB of hands through
memory, a table-based evaluator splits its caches and load ports between the hand
stream and random table lookups, whereas `0 B` NEON uses the whole cache for the
input stream. On top of that, a `palmistry` `Hand` is 8 bytes while additive-key
table layouts (both OMPEval and the 130 KB table) need 16 bytes per hand for the
rank key and suit masks, doubling input memory traffic. And the four efficiency
cores only have 64 KB of L1D each, so both the 130 KB and ~200 KB tables spill into
shared L2 there while register-only NEON does not care.

That is why `evaluator.hpp` stays strictly table-free, and the 130 KB table stays
in `compare/shootout.cpp` as a reference point.

### What about a small neural network?

People sometimes ask whether a tiny specialized ML model could beat hand-written
code here. For exact 7-card evaluation, no. `palmistry` takes about 0.63 ns per hand
(under three CPU cycles, roughly a dozen NEON bitwise ops amortized). Even a tiny
quantized MLP (say 52 -> 64 -> 32 -> 1) needs over 5,000 multiply-adds, and exact
poker hand strength jumps discontinuously across 4,824 classes where changing a
single card turns high card into a straight flush. Getting zero mistakes across all
133,784,560 hands with a neural network takes far more weights and compute than a
130 KB exact table, let alone zero bytes of bit tricks.

Where ML actually makes sense is one level up or offline: searching for shorter
branchless instruction sequences or tighter hash keys at compile time (like
AlphaDev), or approximating *pre-river* equity on the flop and turn, where exact
evaluation means rolling out `C(45, 2)` to `C(48, 4)` runouts and the expected win
rate is a smooth function that a small network can approximate in one pass.

Testing offline search on this evaluator turned up a small concrete win: a
simulated-annealing circuit search over ARM64's bitwise instructions found a 9-op
depth-3 network for `(ones, twos, threes, quads)` using three `BSL`/`BIF`
bitwise-select instructions instead of the 10-op AND/OR network in `evaluator.hpp`.
That shaves one vector op per eight hands (~0.5% faster in `evaluate_batch`, and
used directly in `compact/compact.hpp`). On the LUT side, equivalence-aware key
search trimmed the 130 KB table to 128 KB (`16 KB` offsets + `96 KB` XOR table +
`16 KB` flush), which sits close to the floor imposed by having 49,205 distinct
7-card rank multisets.

## Compact evaluators

If you want something tiny you can drop into another project rather than a
two-pass NEON kernel, [`compact/compact.hpp`](compact/compact.hpp) collects five
minimal zero-table evaluators using the exact same `Hand` and `Score` formats.
`make compact` verifies every one of them bit-for-bit against all 133,784,560
hands and benchmarks them together against `evaluator.hpp`.

![Code size vs throughput for compact zero-table evaluators](assets/compact_frontier.svg)

Measured on Apple M4 Pro (`make compact`, 128k random hands x 128 passes, medians
of 11 alternating rounds):

| evaluator | LOC | portability | `.text` | median Mhand/s | best Mhand/s | ns/hand |
|---|---:|---|---:|---:|---:|---:|
| `eval_micro14` | 14 | pure C++ (no SIMD, no popcount) | 472 B | 338 | 345 | 2.96 |
| `eval_fpu_portable` | 17 | pure C++20 (zero `__builtin_*`) | 544 B | 311 | 317 | 3.22 |
| `eval_compact_scalar` | 21 | arm64 NEON flush + scalar body | 448 B | 389 | 398 | 2.57 |
| **`eval_autovec`** | **28** | **pure standard C++20 (`<bit>`)** | — | **927** | **969** | **1.08** |
| `eval_tiny_neon_batch` | 38 | single-pass branchless NEON | — | 968 | 1009 | 1.03 |
| `palmistry`, `evaluate` | 110 | arm64 NEON flush + scalar | — | 426 | 433 | 2.35 |
| `palmistry`, `evaluate_batch` | 220 | two-pass deferred NEON | — | 1562 | 1664 | 0.64 |

Three small tricks make these shrink without losing much speed:

- **Borrow-guarded flush detection (`eval_micro14`).** Instead of popcounting four
  suits, setting bit 15 of every 16-bit lane blocks borrows across suit boundaries,
  so running `f &= (f | 0x8000800080008000ull) - 0x0001000100010001ull` four times
  strips the lowest four cards from every suit at once. Any suit with five or more
  cards stays non-zero, and its remaining bit count (1, 2 or 3) tells the flush
  trim loop how many low cards to drop. That gives a 14-line, 472-byte evaluator
  with no popcount and no SIMD that still runs faster than `ACE_eval` (209 Mhand/s)
  and `phevaluator` (97 Mhand/s).
- **Using the FPU normalizer as `clz` (`eval_fpu_portable`).** Converting a
  13-bit positive integer to an IEEE-754 `float` puts `127 + floor(log2(x))` into
  exponent bits 23..30, so `(std::bit_cast<uint32_t>(float(x)) >> 23) - 127` gives
  the highest set bit using the floating-point unit's own hardware normalizer.
  Paired with a three-ternary suit finder, that removes every `__builtin_*` call
  and still runs at 311 Mhand/s.
- **Auto-vectorizing pure C++20 (`eval_autovec`).** Reading the input hands as
  strided `uint16_t` lanes (`p[4*i + 0..3]`), keeping every intermediate in
  `uint16_t` with standard `<bit>` (`std::popcount`, `std::countl_zero`), using
  the 9-op bitwise-mux multiplicity network `(s & a) | (~s & b)`, and writing the
  packed score out as two `uint16_t` halfwords lets Clang vectorize the whole loop
  into `ld4.8h` + `cnt.16b` + `bif.16b` + `st2.8h` with zero intrinsics. At 28
  lines and 927 Mhand/s (969 peak), it is faster than `SKPokerEval` (615 Mhand/s,
  172 KB table) and works on x86 as well as arm64.

## On the GPU (Apple Metal)

Lookup tables do poorly on GPUs because random reads thrash small per-core caches
and stall warps. A zero-table, branchless bitmask evaluator has the opposite
profile: every thread runs in 16-bit registers with no shared lookup memory and no
branch divergence. The 64-bit `Hand` layout also maps straight onto a Metal
`ushort4` (`s.x`, `s.y`, `s.z`, `s.w` are the four suits), so loading a hand into
four suit registers needs no shifts or masks.

[`gpu/metal_bench.mm`](gpu/metal_bench.mm) (`make gpu`) runs the bit-identical
algorithm on Apple Silicon over zero-copy unified memory and measures four
workloads, from memory-bound streaming up to pure in-register compute:

![CPU to Apple Metal GPU throughput scaling](assets/gpu_scaling.svg)

Measured on Apple M4 Pro (`make gpu`, medians over 9–11 runs; every kernel
verified against the CPU evaluator with zero mismatches):

| workload | median Ghand/s | best Ghand/s | time | notes |
|---|---:|---:|---:|---|
| Stream 16M hands (128 MB in + 64 MB out) | 18.86 | 19.30 | 0.89 ms | 226 GB/s (DRAM-bound) |
| Stream 16M hands -> histogram (128 MB read) | 27.09 | 28.19 | 0.62 ms | 217 GB/s (DRAM-bound) |
| Exact flop equity rollouts (262k x 990 x 2) | **50.98** | **53.78** | **9.9–10.2 ms** | **25.7–26.5M matchups/s** |
| Exhaustive `C(52, 7)` (133,784,560 hands) | **53.17** | **53.31** | **2.52 ms** | exact 9-category histogram |

The split between the first two rows and the last two is the main takeaway:

- **Streaming prebuilt hands hits unified memory bandwidth.** At 12 bytes per hand
  (8 bytes in, 4 bytes out), the GPU saturates ~226 GB/s of the M4 Pro's memory
  bus at 18.9 Ghand/s, only about 1.25x faster than all 14 CPU cores (15.2 Ghand/s).
  Dropping the 4-byte score writeback and reducing straight into a histogram lifts
  that to 27.1 Ghand/s, still memory-bound at 217 GB/s.
- **Generating or combining hands in registers removes the memory wall.** When the
  GPU enumerates `C(52, 7)` or rolls out all 990 turn+river combinations of a flop
  matchup, per-hand DRAM traffic drops to zero and throughput jumps to **50–53
  billion hands a second**. Four details mattered for getting there: grouping the
  5-card `C(52, 7)` prefixes by their fifth card so all 32 threads in a simdgroup
  share identical loop bounds; packing the nine histogram counts into three 32-bit
  `uint`s (3 x 10 bits) instead of a spilled local array or emulated 64-bit shifts;
  keeping a precomputed 5- or 6-card `State5` so incremental updates add the final
  1–2 cards without rerunning `popcount` or the 4-suit sorting network (since at
  most one suit can hold >= 3 cards in a 5-card hand); and pruning impossible
  flushes (`max_suit <= 2`) and full houses/quads (five distinct ranks) uniformly
  from the 5-card base before entering the inner loop. For flop rollouts, one
  32-thread simdgroup cooperates on each matchup using 96 B of threadgroup SRAM per
  simdgroup for the 45 live cards, evaluating ~26 million complete 990-runout
  matchups per second.

## Correctness

There is no second implementation to differ against, so `make test` checks the
enumeration against facts about seven-card poker that hold regardless of how you
compute them:

- the exact category frequencies over all 133,784,560 hands
- the number of distinct hand values, 4824

Between them those pin down both the category cascade and the kicker packing.
Drop a kicker and the distinct count falls. Mis-rank a category and the histogram
moves. A table of hand-versus-hand comparisons then covers the tie-breaking rules
that neither number would notice, such as the wheel being the worst straight, and
the third pair's rank counting as a kicker in a three-pair hand.

The bitmask score encoding was additionally verified to be **order-isomorphic** to
a conventional rank-index score across all 133,784,560 hands, meaning every
pairwise comparison between any two hands gives an identical result.

There are two entry points and only one algorithm, so the enumeration is driven
through the eight-wide `evaluate_batch` and **every one of the 133,784,560 scores is
cross-checked against the scalar `evaluate`** before the histogram counts it. That
makes the histogram and the distinct count vouch for both paths at once, and it
means the two cannot quietly drift apart: the "batch vs scalar" line goes non-zero
first. Every remainder length from 0 to 40 is checked separately, since a batch
whose size is not a multiple of eight finishes on the scalar path.

The histogram and the distinct count are strong but not complete: a permutation of
scores *within* one category that preserved every field's popcount would move
neither number. So when the evaluator was last restructured, the new version was
also diffed hand for hand against the old one over all 133,784,560 hands and found
bit-identical. That check is not in `make test`, because it needs two evaluators in
the tree and there is only ever one, but it is the check worth reaching for after
any change large enough that the histogram alone would not reassure you.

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
arrived at essentially this kernel independently, and did so while this was being
written.** Its most recent commit is 2026-07-15. It is Rust on AVX-512, batching
sixteen hands, and it is the same design in the parts that matter: verified from
source, it `transmute`s a `u64x16` of hands into a `u16x64`, which is the same
16-bit suit-lane layout; it detects flushes with `count_ones()`, `simd_ge(splat(5))`
and a `select`, which is the same per-lane popcount and threshold; it folds suits
with `x | x >> 32` then `| >> 16`; and it carries no tables. Two people reaching the
same place from different instruction sets in the same month is the strongest
evidence available that the design is the natural one rather than a clever one.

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
