# palmistry

Disclaimer: After writing my own little hand evaluator I wanted to test what Claude can design. And well, it just took a few prompts and some slight corrections and one little thing I actually proposed (I was quite proud of that) and it wrote probably the fastest 7 Hand Poker Evaluator that does not use any look-up-tables there is...

Zero-lookup-table 7-card Texas Hold'em poker hand evaluator in C++.

Most fast poker evaluators are fast because they precompute. They build a table,
sometimes a very large one, and turn evaluation into a handful of array reads.
This one has no table at all. Its entire data footprint is zero bytes. A hand
lives in a single 64-bit integer, and both its category and its kickers are
extracted by bit manipulation on that one word.

It evaluates about **380–420 million hands per second** one hand at a time on one core
of an Apple M4 Pro, about **1550–1590 million per second** when hands arrive in bulk,
through a two-pass eight-wide NEON path that produces bit-identical scores (matching
[OMPEval](https://github.com/zekyll/OMPEval)'s ~200 KB table on a single core), and
**14.3–15.2 billion hands per second** across all fourteen cores — overtaking both
OMPEval (+17%) and a custom L1-resident 130 KB table (+10%) under multicore
streaming. As far as I can measure that makes it the fastest table-free 7-card
evaluator available.

The techniques it uses are mostly not mine. See [Prior art](#prior-art) at the
bottom, which is the most important section in this file.

## The numbers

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
make            # builds eval, test and both benches into build/
make run        # a handful of illustrative hands
make test       # exhaustive correctness, a few seconds
make bench      # both workloads, both entry points
make bench-threads   # thread scaling, both entry points, both schedulers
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

### Counting ranks without counting anything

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

### The score is a number that already sorts correctly

This is the idea the whole design rests on.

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

6292 beats 6281, and the six beating the five is exactly why. This is not a
coincidence. Comparing two binary numbers means finding the highest bit where
they differ, and comparing two poker hands means finding the highest rank where
they differ. They are the same operation. As long as both masks hold the same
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

### One block for five sixths of all hands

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

### Trips leave one step earlier, on purpose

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

### What is deliberately *not* branchless

The obvious next step is to go fully branchless: compute a candidate score for
all nine categories and take the maximum. I tried it *one hand at a time*. It runs
at **less than half the speed**. (That is not a criticism of the designs that do
this, such as girving's. They are vector designs, where it is the right answer, as
the next section works out.) The branches for the rare categories are predicted almost perfectly
because they are rare, so they cost close to nothing, while computing eight
scores you throw away costs a great deal. The cheap branches stay.

Hold onto that result, because the next section turns it upside down.

### Eight hands at once, where branchless + deferred rare wins

`evaluate_batch` runs the same evaluator eight hands wide in NEON and is about 4x
faster per hand than the scalar path. Nothing about the poker logic changes: every
step is bitwise work on 13-bit rank masks, and an AND does not care whether the
register holds one hand or eight side by side. Four ideas make it fly.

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

One instruction is not the same as free: feeding the same deferred-rare kernel four
*already* transposed suit-major arrays through four plain `vld1q_u16` measures
about **10% faster** (~1720 Mhand/s vs ~1560 Mhand/s). A caller that generates its
own hands (such as an equity simulator) can store them suit-major to claim that
gain; the public API takes ordinary `Hand`s so callers do not have to manage four
arrays.

**Two-pass branchless deferred-rare removes both wasted work and branch mispredicts.**
In a single-pass eight-wide kernel, guarding the flush block (`widest >= 5`) still
mispredicts on `1 - 0.9694^8 = 22%` of random batches, while full house (2.60%) and
quads (0.17%) execute ~19 NEON instructions on 100% of batches for only 2.76% of
hands. Instead, `evaluate_batch` walks L1-resident chunks of 1024 hands in two passes:

1. **Pass 1 (100% branchless):** scores High Card, One Pair, Two Pair, Trips and
   Straight (94.2% of hands) directly into `out`. Suit counts (each `0..7`) are
   packed two suits per register with `vpaddq_u8` and tested for `>= 5` on the
   integer ALU via `(cm64 + 0x0303...) & 0x0808...`; full house and quads are
   detected via `vqmovn_u16((threes & has_pair_lo) | quads)`. Flagged batch
   indices are appended branchlessly into two separate stack queues (`n += (mask != 0)`).
2. **Pass 2 (separate typed queues, compacted into NEON 8-wide):** keeping
   Flush/Straight Flush (3.06%) separate from Full House/Quads (2.76%) avoids a
   53/47 branch mispredict between them. Each queue gathers only its rare hands
   (still hot in L1) and scores them eight at a time with dedicated NEON kernels
   (`evaluate8_known_flush`, `evaluate8_known_fhq`), falling back to specialized
   scalar helpers for the `<8` remainder.

**Packing scores stays in 16-bit lanes.** Instead of widening `category`, `primary`,
and `secondary` to two `uint32x4_t` vectors (11 ops + 2 `st1`s), `vstore_scores`
builds the low and high halfwords with two shift-left-inserts (`vsliq_n_u16`) and
interleaves them directly to memory with `vst2q_u16` (3 ops + 1 `st2`). Together
with the NEON subtrahend trick for `secondary` (`trimmed & (trimmed + no_3p)`) and
zero-shift straight extraction (`0x4000 >> clz(tops)`), this cuts the hot loop by
over 15 instructions per 8 hands.

The two paths are one algorithm, so `make test` cross-checks every one of the
133,784,560 scores from the batch path against the scalar path, and only then
counts the histogram. They agree exactly, including the scalar fallback that
handles any remainder under eight.

## Performance, honestly

![Zero-LUT vs. Lookup Tables: The 0 B to 268 MB Pareto Frontier and Multicore Crossover](assets/pareto_crossover.svg)

All five evaluators below were cloned, rebuilt and run in **one process, on the same
hands, alternating**, best of 5. Every evaluator gets its own preferred prebuilt
representation, built before the clock starts, in its own contiguous array. 128k
hands, so nothing is measuring memory bandwidth. Built with `-flto`, because ACE and
phevaluator live in separate translation units and would otherwise pay a real call
per hand while the header-inline evaluators do not.

Reproduce everything in this section — all four external rivals, the LUT-size
spectrum, and the 1→14-core streaming crossover — with `compare/run.sh`, which clones
the four repositories, builds them and runs the harness. It is not a `make` target
because it needs the network.

| evaluator | Mhand/s | ns/hand | table |
|---|---:|---:|---:|
| [OMPEval](https://github.com/zekyll/OMPEval) | 1606 | 0.62 | ~200 KB |
| **palmistry, `evaluate_batch`** | **1587** | **0.63** | **0 B** |
| [SKPokerEval](https://github.com/kennethshackleton/SKPokerEval) | 615 | 1.63 | 172 KB |
| **palmistry, `evaluate`** | **421** | **2.38** | **0 B** |
| [ACE_eval](https://github.com/ashelly/ACE_eval) | 209 | 4.78 | 0 B |
| [phevaluator](https://github.com/HenryRLee/PokerHandEvaluator) | 97 | 10.28 | ~150 KB |

Agreement was checked, not assumed: zero category disagreements against ACE over
131,072 hands, and zero *ordering* disagreements against all rivals (and against our
custom 130 KB LUT below) over 4M random hand pairs. Ordering rather than equality is
the right test, since every evaluator encodes its scores differently and only the
induced order has to match. A fast wrong answer is not a result.

Each rival gets its own best entry point. ACE ships six variants and its README
names `ace_eval_decompress.c` as the fastest; that is also the table-free one, and
it measured 3.4x its siblings here, so the choice is not close. SKPokerEval uses
`SevenEval::GetRank`, and phevaluator exposes one 7-card function.

Four things worth taking from that table.

**Against the other table-free evaluator, this one is 2.0x faster one hand at a
time and 7.6x faster in bulk.** ACE's own published figure is 72 Mhps, measured on
a 2012 mobile i5, so it needed re-running on the same hardware to mean anything.

**Against the fastest existing table-based evaluator, `evaluate_batch` is now
virtually tied on one core (1587 vs 1606 Mhand/s, 98.8% of OMPEval's speed) with
zero bytes of tables.** The earlier single-pass NEON batch path trailed OMPEval by
1.5x (1018 vs 1560). Moving to the two-pass branchless deferred-rare kernel closed
that gap almost to zero on one core — and as the multicore crossover below shows,
reverses it completely past five threads.

One honest caveat: `evaluate_batch` needs hands in blocks of eight, so a caller
evaluating strictly one hand at a time faces 3.8x against OMPEval (421 vs 1606).
Conversely, OMPEval has no batch API and its dependent table lookups do not
vectorise the way pure bitwise arithmetic does.

**A table-based evaluator is not automatically the faster one.** Both SKPokerEval
(172 KB) and phevaluator (~150 KB) carry substantial tables and are **2.6x** and
**16.4x slower** than `palmistry`'s table-free batch path (even scalar `palmistry`
beats phevaluator by 4.3x). Both take seven separate card indices and hash/sum them
per call, paying per card where bitboard and additive-hand representations pay per
hand.

## The LUT-size Pareto frontier (0 B to 268 MB)

A natural follow-up question: if `0 B` of tables reaches `1587 Mhand/s`, what is the
actual trade-off curve between **table size** and **speed** all the way from `0 B` to
a complete dictionary of all `C(52, 7) = 133,784,560` seven-card hands (`268 MB` at
two bytes per hand)?

Intuition says a full dictionary should be the speed upper bound. On modern CPUs
with hierarchical caches, the opposite happens: throughput **peaks inside L1 cache**
and then collapses across two hardware cliffs (L1 → L2 and L2 → DRAM).

All entries below were measured in the same `compare/run.sh` sitting on random hands
(128k warm hands for cache-resident evaluators; 1M distinct random hands for the
130 MB and 268 MB DRAM-cliff models so they genuinely miss L2):

| design | table size | cache tier | Mhand/s (1 core) | ns/hand | vs `palmistry` 0 B |
|---|---:|---|---:|---:|---:|
| `palmistry, evaluate` (scalar) | 0 B | registers | 421 | 2.38 | 0.27x |
| **`palmistry, evaluate_batch` (NEON)** | **0 B** | **registers** | **1587** | **0.63** | **1.00x** |
| `palmistry` + `STRAIGHT[8192]` (scalar) | 8 KB | L1D | 552 | 1.81 | 0.35x |
| **Eq-Class Row-Displaced LUT (scalar)** | **130 KB** | **L1D (114 KB hot)** | **1572** | **0.64** | **0.99x** |
| **Eq-Class Row-Displaced LUT (batch4 SoA)** | **130 KB** | **L1D (114 KB hot)** | **2141** | **0.47** | **1.35x** |
| OMPEval | ~200 KB | L1D/L2 | 1606 | 0.62 | 1.01x |
| 1-load direct multiplicative hash (ceiling) | 4 MB | L2 | 1677 | 0.60 | 1.06x |
| TwoPlusTwo-style 7-step state machine | 130 MB | DRAM | 27.1 | 36.92 | **0.017x (59x slower)** |
| Flat `C(52,7)` dictionary (1-load ceiling) | 268 MB | DRAM | 290.4 | 3.44 | **0.18x (5.5x slower)** |

Four algorithmic lessons fall directly out of this curve:

1. **A full dictionary is much slower than zero-LUT bit-math.** Even an *idealized*
   `268 MB` flat table (`dict[idx]` with a single load and assuming the combinadic
   index `0..133,784,559` is already free) runs at only `290 Mhand/s` (`3.44 ns/hand`
   with 4-way memory-level parallelism) — **5.5x slower** than `0 B` NEON. The
   famous [TwoPlusTwo evaluator](https://github.com/tangentforks/TwoPlusTwoHandEvaluator)
   (`130 MB`, 7 dependent state-machine loads per hand) suffers the classic
   random-access DRAM collapse: `27.1 Mhand/s` here (`19 Mhand/s` on OMPEval's
   published cross-project benchmark) — **59x slower** than `0 B` NEON, despite
   looking fast on lexicographic enumeration where consecutive hands hit the same
   cache lines.

2. **Tiny tables (`8 KB–32 KB`) help scalar code but cannot beat `0 B` NEON.**
   Replacing `straight_bit()` with an `8 KB` `STRAIGHT[8192]` array speeds up scalar
   `palmistry` by **+31%** (`421 → 552 Mhand/s`). Larger `16 KB–32 KB` bitmask
   tables (precomputing both straight and top-5 kickers) hit the same scalar
   branch-mispredict wall and still trail `0 B` NEON by ~3x, because ARM64 NEON has
   no SIMD gather instruction: breaking an 8-wide vector into eight scalar table
   reads costs more than computing straights in four vector instructions.

3. **The single-core Pareto optimum sits right at the L1 boundary (`130 KB`) via
   Equivalence-Class Row-Displacement Packing.** To beat `0 B` NEON on one core, a
   table must replace the *entire* non-flush evaluation with 1–2 reads while keeping
   its hot working set inside L1D (`128 KB`). There are `49,205` distinct 7-card
   rank multisets (indexed by additive rank keys, as in OMPEval), yet they collapse
   into only **3,537 distinct non-flush hand strengths** (~13.9x equivalence
   sharing). Using row-displacement packing that **allows two distinct multisets to
   overlap the exact same slot whenever they share the same hand strength** — and
   pre-subtracting the row base into 16-bit offsets so lookup is simply
   `tab16[uint16_t(off16[r >> 12] + uint16_t(r))]` — packs all `49,205` non-flush
   hands into **`114 KB`** (`16 KB` offsets + `98 KB` table), plus `16 KB` for
   `LUT_FLUSH[8192]` (touched on only 3.06% of hands) = **`130 KB` total** (verified
   exact across all `133,784,560` hands). Batched 4-way with branchless deferred
   flushes (`compare/shootout.cpp`), it hits **2141 Mhand/s** (`0.47 ns/hand`),
   beating even a `4 MB` 1-load L2 hash (`1677 Mhand/s`) because two L1 hits beat
   one L2 hit.

4. **Multi-core streaming flips the winner back to `0 B`.** That `130 KB` LUT wins
   on one warm core, which is why we also benchmarked a realistic streaming workload
   (`16M` hands = `128 MB`, 8 passes, dynamic atomic-cursor chunks) from `1` to `14`
   threads (`compare/run.sh`):

| threads | `palmistry` (0 B) | OMPEval (~200 KB) | Eq-Class LUT (130 KB) | `0 B` vs OMPEval | `0 B` vs 130 KB |
|---:|---:|---:|---:|---:|---:|
| 1 | 1515 | 1545 | 1679 | 0.98x | 0.90x |
| 2 | 2920 | 2984 | 3227 | 0.98x | 0.90x |
| 4 | 5733 | 5779 | 6238 | 0.99x | 0.92x |
| 8 | **11149** | 10607 | 11355 | **1.05x** | 0.98x |
| 10 | **13699** | 12117 | 13260 | **1.13x** | **1.03x** |
| 12 | **14753** | 12685 | 13731 | **1.16x** | **1.07x** |
| 14 | **15170** | 12913 | 13761 | **1.17x** | **1.10x** |

Mhand/s. On a realistic multi-core stream, **`palmistry (0 B)` overtakes OMPEval
around 5 threads and overtakes even the custom 130 KB L1 LUT around 9 threads**,
reaching **15.17 billion hands/s** at 14 threads (`10.0x` scaling vs `8.4x` for
OMPEval and `8.2x` for the 130 KB LUT). Three structural factors drive the
crossover:

- **Zero cache pollution:** LUT evaluators share L1/L2 capacity and load ports between
  random table reads and the streaming hand buffer; `0 B` NEON dedicates 100% of
  cache and load bandwidth to the input stream.
- **Half the input bandwidth:** a `palmistry` `Hand` is **8 bytes** (`uint64_t`),
  whereas additive-key LUT hands (both OMPEval and our Eq-Class LUT) require
  **16 bytes/hand** (additive rank key + suit bitmasks), doubling streaming memory
  traffic across all cores.
- **Heterogeneous L1D sizes:** the four efficiency cores carry `64 KB` L1D each, so
  both `130 KB` and `~200 KB` tables spill into shared L2 on those cores, while
  `0 B` NEON stays purely in vector registers on every core.

This is why `evaluator.hpp` remains strictly zero-table, while the `130 KB` Eq-Class
LUT lives in `compare/shootout.cpp` as a reproducible benchmark reference.

### Side note: Could a specialized ML model be faster?

For **exact 7-card showdown evaluation**, deterministic bit-math will always win:

- **Cost floor:** `palmistry` evaluates a hand in ~0.63 ns (~2.8 CPU cycles, ~12–15
  amortized NEON bitwise ops/hand). Even a tiny quantized MLP (`52 → 64 → 32 → 1`)
  requires ~5,400 multiply-accumulates — orders of magnitude more arithmetic and
  weight traffic, even on matrix accelerators (AMX / GPU Tensor Cores), once batch
  dispatch and data movement are counted.
- **Discontinuity:** exact poker hand strength has `4,824` equivalence classes with
  razor-sharp boundaries (flipping a single bit turns High Card into a Straight
  Flush). Smooth function approximators struggle to guarantee 0/133,784,560 errors
  without becoming far larger than a 130 KB exact table.
- **Where ML *does* help:** (1) *offline* algorithm discovery — e.g., searching for
  even shorter branchless SIMD instruction schedules or tighter additive hash keys
  (in the spirit of AlphaDev) — and (2) **pre-river equity approximation** (flop or
  turn win probability against ranges), where exact evaluation requires `C(45,2)` to
  `C(48,4)` rollouts and a smooth expected-value surface is well suited to a neural
  network.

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

What he does *not* do is guard a rare block on a whole-batch test. There is no
`any(`/`all(` anywhere in his evaluator, every `max` is component-wise rather than
horizontal, and his own pre-branchless ancestor's `if (flushes) { ... }` was deleted
outright when it was vectorised rather than converted into a lane-population test,
so the wasted work is never clawed back. The `vmaxvq` guard over the flush block
here, and the finding that such a guard pays at 3% frequency and costs 27% at 7.6%,
is the one part of the batch path for which no prior art turned up.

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

Honest limits on that search: Two Plus Two's evaluator mega-thread, poker-ai.org,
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
