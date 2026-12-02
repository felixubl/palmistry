// Table-free 7-card Texas Hold'em evaluator.
//
// Descended from github.com/felixubl/palmistry2 (GPL-3.0). Zero lookup tables:
// the hand's category and its kickers both fall out of bit tricks on a single
// 64-bit word.
//
// Requires arm64 (NEON) for the flush test.

#pragma once

#include <arm_neon.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace pokereval {

// ---------------------------------------------------------------------------
// 1. Representation
// ---------------------------------------------------------------------------
//
// Hand : one uint64_t holding four 16-bit lanes, one per suit. Within a lane,
//        bit r is set if the hand holds that rank in that suit. Only 13 of each
//        16 bits are ever used.
//
// Card : suit * 16 + rank, i.e. the card's code IS its bit index in Hand, so
//        card_bit is a single shift and building a Hand needs no division.
//        rank 0 = Two ... 12 = Ace.
//
// Score: packed uint32_t, see section 5. Comparing two hands is one integer
//        compare.

using Card = uint8_t;
using Hand = uint64_t;
using Score = uint32_t;

constexpr uint32_t RankCount = 13;
constexpr uint32_t SuitCount = 4;
constexpr uint32_t SuitLaneBits = 16;
constexpr uint16_t RankMask = uint16_t((1u << RankCount) - 1u);

enum class Category : uint32_t {
    HighCard = 0,
    Pair = 1,
    TwoPair = 2,
    Trips = 3,
    Straight = 4,
    Flush = 5,
    FullHouse = 6,
    Quads = 7,
    StraightFlush = 8
};

inline constexpr Card make_card(uint32_t suit, uint32_t rank) noexcept {
    return Card(suit * SuitLaneBits + rank);
}

inline uint32_t card_rank(Card card) noexcept { return uint32_t(card) & 0xFu; }
inline uint32_t card_suit(Card card) noexcept { return uint32_t(card) >> 4; }
inline Hand card_bit(Card card) noexcept { return Hand(1) << card; }

inline void add_card(Hand& hand, Card card) noexcept { hand |= card_bit(card); }

inline Hand hand_from_cards(const std::array<Card, 7>& cards) noexcept {
    return card_bit(cards[0]) | card_bit(cards[1]) | card_bit(cards[2]) | card_bit(cards[3])
         | card_bit(cards[4]) | card_bit(cards[5]) | card_bit(cards[6]);
}

// ---------------------------------------------------------------------------
// 2. Bit primitives
// ---------------------------------------------------------------------------

// Clear the lowest set bit. Used to trim a rank mask down to its top k bits,
// which is the whole reason scores hold masks rather than rank indices.
inline uint16_t drop_low(uint16_t mask) noexcept {
    return uint16_t(mask & uint16_t(mask - 1));
}

// Isolate the highest set bit. Every caller has already branched on its argument
// being non-zero, so clz needs no guard and the four-step or-shift smear this
// replaced collapses to two instructions. Passing 0 is undefined.
inline uint16_t msb16(uint16_t x) noexcept {
    return uint16_t(0x80000000u >> __builtin_clz(uint32_t(x)));
}

// Bit of the best straight's top card, or 0.
//
// First widen to a 14-bit frame in which rank r sits at bit r+1 and the ace is
// repeated at bit 0. That makes the wheel an ordinary contiguous run, so no
// separate test and no max are needed. Then
//
//   a = m & m>>1     two in a row
//   b = a & a>>2     four in a row
//   m & b<<4         five in a row, marked at the run's TOP rank
//
// Marking the top rather than the bottom costs nothing, one shifted-operand AND
// either way, and it buys the sentinel: bit 0 of the widened frame is the
// repeated ace, which can never be a run's top, so `| 1` keeps clz defined when
// there is no straight and shifts back out to zero. Without it the highest set
// bit needs a four-step or-shift smear, five instructions of depth five on a
// chain that every non-flush hand runs and that the score select waits on.
inline uint16_t straight_bit(uint16_t mask) noexcept {
    const uint32_t m = uint32_t(mask) << 1 | uint32_t(mask >> 12);
    const uint32_t a = m & (m >> 1);
    const uint32_t b = a & (a >> 2);
    const uint32_t tops = (m & (b << 4)) | 1u;
    return uint16_t((0x80000000u >> __builtin_clz(tops)) >> 1);
}

// ---------------------------------------------------------------------------
// 3. Rank multiplicity
// ---------------------------------------------------------------------------
//
// The four answers wanted, "this rank has been seen at least once / twice /
// three times / four times", are the four threshold functions of the four suit
// lanes. That is a 4-input sorting network, and a network is a tree rather than
// the serial carry chain a running counter suggests, so pair the lanes first:
//
//   a = s0&s1   b = s0|s1   c = s2&s3   d = s2|s3
//
// Writing x for how many of {s0,s1} hold the rank and y for the same over
// {s2,s3}, that is a = x>=2, b = x>=1, c = y>=2, d = y>=1, and so
//
//   ones = b|d          quads = a&c
//   twos = (a|c)|(b&d)  threes = (a|c)&(b&d)
//
// twos and threes sharing both operands is what makes this cheap: with u = a|c
// and v = b&d they are just u|v and u&v. Nor do the lanes need extracting one by
// one, since pairing (s0,s1) and (s2,s3) is a shift by 16 and pairing the pairs
// is a shift by 32, and arm64 folds a shifted second operand into the logical op
// for free. Thirteen ranks are still resolved at a time, so nothing is ever
// counted card by card, but the depth is 4 rather than 7.

struct Multiplicity {
    uint16_t ones;    // rank appears at least once
    uint16_t twos;    // at least twice
    uint16_t threes;  // at least three times
    uint16_t quads;   // all four suits
};

inline Multiplicity multiplicity(Hand hand) noexcept {
    const Hand p = hand & (hand >> 16);
    const Hand q = hand | (hand >> 16);

    const uint32_t a = uint32_t(p) & RankMask, c = uint32_t(p >> 32) & RankMask;
    const uint32_t b = uint32_t(q) & RankMask, d = uint32_t(q >> 32) & RankMask;

    const uint32_t u = a | c;  // one of the two pairs is doubled up
    const uint32_t v = b & d;  // both pairs are represented

    return Multiplicity{uint16_t(b | d), uint16_t(u | v), uint16_t(u & v), uint16_t(a & c)};
}

// ---------------------------------------------------------------------------
// 4. Flush detection
// ---------------------------------------------------------------------------

struct FlushInfo {
    uint64_t counts;  // four 16-bit lanes, each the popcount of that suit
    uint64_t hit;     // the flushing suit's lane all-ones, or zero throughout
};

// All four lane popcounts in one NEON pass. Scalar __builtin_popcount on arm64
// compiles to an fmov/cnt/uaddlv/fmov round trip through the vector unit, and
// asking for it four times means four of those; cnt + uaddlp gets every lane at
// once. The >=5 test then stays in the vector unit too: the lanes are already
// there, so one cmhs against a splat of 5 costs less than moving them out and
// testing with a (count+3)&8 carry trick, and because a hit lane comes back
// all-ones rather than as a single bit part-way up, ctz lands exactly on the
// lane boundary and needs no realigning.
//
// Only the test happens here. Which suit won and what it holds costs a ctz and
// two shifts that 96.9% of hands never need, so it lives behind the caller's
// branch. Left here, clang hoists it above that branch and every hand pays.
inline FlushInfo flush_info(Hand hand) noexcept {
    const uint8x8_t v = vreinterpret_u8_u64(vcreate_u64(hand));
    const uint16x4_t counts = vpaddl_u8(vcnt_u8(v));
    const uint64_t hit =
        vget_lane_u64(vreinterpret_u64_u16(vcge_u16(counts, vdup_n_u16(5))), 0);
    return FlushInfo{vget_lane_u64(vreinterpret_u64_u16(counts), 0), hit};
}

// Bit offset of the flushing suit's lane, i.e. 16 per lane. Only valid when
// hit != 0, which is what makes the ctz guard unnecessary.
inline uint32_t flush_shift(uint64_t hit) noexcept {
    return uint32_t(__builtin_ctzll(hit));
}

// A flush mask holds 5, 6 or 7 ranks; keep the top 5.
inline uint16_t keep_top5(uint16_t mask, uint32_t count) noexcept {
    const uint16_t a = drop_low(mask);
    const uint16_t b = drop_low(a);
    return count >= 7 ? b : (count >= 6 ? a : mask);
}

// ---------------------------------------------------------------------------
// 5. Score
// ---------------------------------------------------------------------------
//
//   score = category << 26 | primary << 13 | secondary
//
// where primary and secondary are 13-bit RANK MASKS rather than lists of rank
// indices. Within a category both always hold a fixed number of bits, and for
// two masks of equal popcount, integer order is exactly lexicographic order of
// their descending rank lists. So ordering is preserved while the five serial
// clz steps that a nibble-packed score needs to extract kickers disappear:
// trimming a mask to its top k is `m &= m - 1`.
//
// Per category, primary / secondary hold:
//
//   straight flush  top card       -
//   quads           quad rank      kicker
//   full house      trip rank      pair rank
//   flush           top 5 ranks    -
//   straight        top card       -
//   trips           trip rank      2 kickers
//   two pair        2 pair ranks   1 kicker
//   one pair        pair rank      3 kickers
//   high card       -              top 5 ranks

inline Score pack_score(uint32_t category, uint32_t primary, uint32_t secondary) noexcept {
    return (secondary | (primary << 13)) | (category << 26);
}

inline uint32_t score_category(Score score) noexcept { return score >> 26; }
inline uint16_t score_primary(Score score) noexcept { return uint16_t((score >> 13) & RankMask); }
inline uint16_t score_secondary(Score score) noexcept { return uint16_t(score & RankMask); }

// ---------------------------------------------------------------------------
// 6. Eight-lane primitives
// ---------------------------------------------------------------------------
//
// The batch path below evaluates eight hands per iteration, so every primitive
// above needs a form that works on eight 16-bit lanes at once. They are the same
// expressions; only the spelling changes. Two differences are worth noting:
// NEON has no shifted-register operand, so tricks that lean on that in the
// scalar code buy nothing here, and NEON does have a lane-wise clz, which makes
// the highest-set-bit cheaper here than there.

inline uint16x8_t vdrop_low(uint16x8_t mask) noexcept {
    return vandq_u16(mask, vsubq_u16(mask, vdupq_n_u16(1)));
}

// Population count of each lane: one cnt over the bytes, one pairwise widening
// add to rejoin each lane's two halves.
inline uint16x8_t vpopcount16(uint16x8_t x) noexcept {
    return vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u16(x)));
}

// Isolate the highest set bit. Negative USHL shifts right; a zero lane gives
// clz 16, hence a shift of -16, hence 0x8000 >> 16 == 0, so unlike the scalar
// msb16 this one is defined at zero and needs no sentinel or `15` constant.
inline uint16x8_t vmsb(uint16x8_t x) noexcept {
    const int16x8_t neg_clz = vnegq_s16(vreinterpretq_s16_u16(vclzq_u16(x)));
    return vshlq_u16(vdupq_n_u16(0x8000u), neg_clz);
}

// Bit of each lane's best straight, or 0. Same widened 14-bit frame as
// straight_bit (built with shift-left-insert to avoid an extra OR), marking
// each run at its top rank in bits 4..13 so `0x4000 >> clz(tops)` lands
// directly on the rank bit in bits 3..12 — defined at zero and needing no
// final shift.
inline uint16x8_t vstraight_bit(uint16x8_t mask) noexcept {
    const uint16x8_t m = vsliq_n_u16(vshrq_n_u16(mask, 12), mask, 1);
    const uint16x8_t a = vandq_u16(m, vshrq_n_u16(m, 1));
    const uint16x8_t b = vandq_u16(a, vshrq_n_u16(a, 2));
    const uint16x8_t tops = vandq_u16(m, vshlq_n_u16(b, 4));
    const int16x8_t neg_clz = vnegq_s16(vreinterpretq_s16_u16(vclzq_u16(tops)));
    return vshlq_u16(vdupq_n_u16(0x4000u), neg_clz);
}

// Lane-wise "is this mask non-zero", as 0 or 0xFFFF.
inline uint16x8_t vany(uint16x8_t x) noexcept { return vtstq_u16(x, x); }

// Pack `category << 26 | primary << 13 | secondary` into eight little-endian
// uint32_t scores without widening to 32 bits: primary straddles bit 16 by
// three bits, so two shift-left-inserts build the low and high halfwords and
// ST2 interleaves them straight into memory.
[[gnu::always_inline]] inline void vstore_scores(
    Score* out, uint16x8_t category, uint16x8_t primary, uint16x8_t secondary
) noexcept {
    const uint16x8_t lo16 = vsliq_n_u16(secondary, primary, 13);
    const uint16x8_t hi16 = vsliq_n_u16(vshrq_n_u16(primary, 3), category, 10);
    uint16x8x2_t packed;
    packed.val[0] = lo16;
    packed.val[1] = hi16;
    vst2q_u16(reinterpret_cast<uint16_t*>(out), packed);
}

// ---------------------------------------------------------------------------
// 7. The evaluator
// ---------------------------------------------------------------------------

struct Evaluator {
    static constexpr size_t table_bytes = 0;
    static constexpr const char* name = "no-LUT mask-score";

    // always_inline because clang declines at -O3: the body is over its size
    // budget, so every call was paying a bl, a ret, a `this` it never reads and
    // a 64-bit literal that should have been hoisted out of the caller's loop.
    [[gnu::always_inline]] Score evaluate(Hand hand) const noexcept {
        const FlushInfo f = flush_info(hand);

        // Five cards in one suit leaves two cards outside it, and quads need
        // three of those while a full house needs three between its trip and
        // its pair. So a flush hand can be nothing better than a straight
        // flush, and one branch settles the whole suited half of the cascade:
        // the lane select, the rank mask and the count all sink in here, off
        // the 96.9% of hands that are not flushes.
        if (f.hit != 0) {
            const uint32_t shift = flush_shift(f.hit);
            const uint16_t mask = uint16_t((hand >> shift) & RankMask);
            const uint16_t sf = straight_bit(mask);
            if (sf != 0) return pack_score(uint32_t(Category::StraightFlush), sf, 0);
            const uint32_t count = uint32_t((f.counts >> shift) & 0xFu);
            return pack_score(uint32_t(Category::Flush), keep_top5(mask, count), 0);
        }

        const Multiplicity m = multiplicity(hand);
        const uint16_t straight = straight_bit(m.ones);

        // Quads imply three-of-a-kind, so one test gates both, and the 92.4% of
        // hands with no trips at all skip the whole block.
        if (m.threes != 0) {
            if (m.quads != 0) {
                return pack_score(uint32_t(Category::Quads), m.quads, msb16(uint16_t(m.ones ^ m.quads)));
            }
            // A second set of trips also has 2+ copies, so it falls out of
            // `twos` for free and no separate two-trips case is needed.
            const uint16_t trip = msb16(m.threes);
            const uint16_t pair = uint16_t(m.twos ^ trip);

            // The block returns unconditionally rather than dropping bare trips
            // into the tail below. Given that we are here at all the hand is a
            // full house two times in three, which is the one test in the
            // evaluator whose direction the predictor cannot learn, so it is
            // paid for with selects instead. Bare trips means `twos` is the
            // trip rank alone, so the primary is the trip rank either way and
            // only the category and the kickers differ. Only bare trips can be
            // beaten by a straight: a full house or quads leaves at most four
            // distinct ranks, too few for a run of five.
            const uint16_t kickers = drop_low(drop_low(uint16_t(m.ones ^ trip)));
            const uint32_t category =
                pair != 0 ? uint32_t(Category::FullHouse) : uint32_t(Category::Trips);
            const Score multiples = pack_score(category, trip, pair != 0 ? msb16(pair) : kickers);
            const bool run_wins = (pair == 0) & (straight != 0);
            return run_wins ? pack_score(uint32_t(Category::Straight), straight, 0) : multiples;
        }

        if (straight != 0) {
            return pack_score(uint32_t(Category::Straight), straight, 0);
        }

        // Everything left -- two pair, one pair, high card, 84.7% of all hands
        // -- is the same computation. Let P be the ranks held more than once and
        // K the kickers; then in each of those three cases K is "the other
        // ranks, minus the two lowest", the sole exception being three pairs,
        // where only one is dropped because the third pair's rank is itself a
        // legitimate kicker. That second drop is spelt as a subtrahend rather
        // than a select so the three-pairs flag is read once into a 0/1 register
        // instead of twice into two csels.
        const uint16_t pair_lo = drop_low(m.twos);
        const bool three_pairs = drop_low(pair_lo) != 0;
        const uint16_t primary = three_pairs ? pair_lo : m.twos;
        const uint16_t rest = uint16_t(m.ones ^ primary);
        const uint16_t trimmed = drop_low(rest);
        const uint16_t again = uint16_t(!three_pairs);
        const uint16_t secondary = uint16_t(trimmed & uint16_t(trimmed - again));
        // Trips leave through the block above, so only high card, one pair and
        // two pair reach here and the `threes` term of the category is gone.
        const uint32_t category = uint32_t(m.twos != 0) + uint32_t(pair_lo != 0);
        return pack_score(category, primary, secondary);
    }

    Score evaluate(const std::array<Card, 7>& cards) const noexcept {
        return evaluate(hand_from_cards(cards));
    }

    // -----------------------------------------------------------------------
    // Eight at a time, two-pass deferred rare.
    //
    // Same evaluator, eight hands wide. Three ideas make it substantially
    // faster than both the scalar path and a naive single-pass NEON cascade:
    //
    // 1. The transpose costs one instruction. Eight consecutive Hands are
    //    thirty-two consecutive uint16, every fourth of which is the same suit,
    //    so `vld4q_u16` de-interleaves suit s of hand h into val[s] lane h.
    //
    // 2. Branchless Pass 1 over L1-resident chunks (1024 hands). In a single-
    //    pass batch kernel, guarding flushes (`widest >= 5`) still mispredicts
    //    on 1 - 0.9694^8 = 22% of random batches, while full house (2.60%) and
    //    quads (0.17%) execute ~19 NEON ops on 100% of batches for 2.76% of
    //    hands. Instead, Pass 1 is completely branchless: it scores High Card,
    //    Pair, Two Pair, Trips and Straight (94.2% of hands) directly into
    //    `out`, packs all four suit counts into bytes via `vpaddq_u8` to flag
    //    flushes with an integer carry test `(cm + 0x03..) & 0x08..`, flags
    //    full house / quads with `vqmovn_u16`, and records flagged batch
    //    indices branchlessly into two separate stack queues.
    //
    // 3. Compacted NEON Pass 2. Keeping Flush/SF (3.06%) and Full House/Quads
    //    (2.76%) in separate queues avoids any category branch misprediction
    //    between them. Each queue gathers only its rare hands (still hot in L1)
    //    and scores them eight at a time with dedicated NEON kernels, falling
    //    back to specialized scalar helpers for the <8 remainder.
    [[gnu::always_inline]] static Score evaluate_known_flush(Hand hand) noexcept {
        const FlushInfo f = flush_info(hand);
        const uint32_t shift = flush_shift(f.hit);
        const uint16_t mask = uint16_t((hand >> shift) & RankMask);
        const uint16_t sf = straight_bit(mask);
        if (__builtin_expect(sf != 0, 0)) return pack_score(uint32_t(Category::StraightFlush), sf, 0);
        const uint32_t count = uint32_t((f.counts >> shift) & 0xFu);
        return pack_score(uint32_t(Category::Flush), keep_top5(mask, count), 0);
    }

    [[gnu::always_inline]] static Score evaluate_known_fhq(Hand hand) noexcept {
        const Multiplicity m = multiplicity(hand);
        if (__builtin_expect(m.quads != 0, 0)) {
            return pack_score(uint32_t(Category::Quads), m.quads, msb16(uint16_t(m.ones ^ m.quads)));
        }
        const uint16_t trip = msb16(m.threes);
        const uint16_t pair = uint16_t(m.twos ^ trip);
        return pack_score(uint32_t(Category::FullHouse), trip, msb16(pair));
    }

    [[gnu::always_inline]] static void evaluate8_known_flush(const Hand* in, Score* out) noexcept {
        const uint16x8x4_t t = vld4q_u16(reinterpret_cast<const uint16_t*>(in));
        const uint16x8_t s0 = t.val[0], s1 = t.val[1], s2 = t.val[2], s3 = t.val[3];
        const uint16x8_t c0 = vpopcount16(s0), c1 = vpopcount16(s1);
        const uint16x8_t c2 = vpopcount16(s2), c3 = vpopcount16(s3);
        const uint16x8_t five = vdupq_n_u16(5);
        const uint16x8_t m0 = vcgeq_u16(c0, five);
        const uint16x8_t m1 = vcgeq_u16(c1, five);
        const uint16x8_t m2 = vcgeq_u16(c2, five);
        const uint16x8_t fmask = vbslq_u16(m0, s0, vbslq_u16(m1, s1, vbslq_u16(m2, s2, s3)));
        const uint16x8_t fcount = vbslq_u16(m0, c0, vbslq_u16(m1, c1, vbslq_u16(m2, c2, c3)));
        const uint16x8_t drop1 = vdrop_low(fmask);
        const uint16x8_t top5 = vbslq_u16(vcgeq_u16(fcount, vdupq_n_u16(6)),
                                          vbslq_u16(vcgeq_u16(fcount, vdupq_n_u16(7)),
                                                    vdrop_low(drop1), drop1),
                                          fmask);
        const uint16x8_t sf = vstraight_bit(fmask);
        const uint16x8_t is_sf = vany(sf);
        vstore_scores(out, vbslq_u16(is_sf, vdupq_n_u16(8), five),
                      vbslq_u16(is_sf, sf, top5), vdupq_n_u16(0));
    }

    [[gnu::always_inline]] static void evaluate8_known_fhq(const Hand* in, Score* out) noexcept {
        const uint16x8x4_t t = vld4q_u16(reinterpret_cast<const uint16_t*>(in));
        const uint16x8_t s0 = t.val[0], s1 = t.val[1], s2 = t.val[2], s3 = t.val[3];
        const uint16x8_t pa = vandq_u16(s0, s1), pb = vorrq_u16(s0, s1);
        const uint16x8_t pc = vandq_u16(s2, s3), pd = vorrq_u16(s2, s3);
        const uint16x8_t u = vorrq_u16(pa, pc), v = vandq_u16(pb, pd);
        const uint16x8_t ones = vorrq_u16(pb, pd);
        const uint16x8_t twos = vorrq_u16(u, v);
        const uint16x8_t threes = vandq_u16(u, v);
        const uint16x8_t quads = vandq_u16(pa, pc);

        const uint16x8_t trip = vmsb(threes);
        const uint16x8_t under = veorq_u16(twos, trip);
        const uint16x8_t is_quads = vany(quads);
        const uint16x8_t category = vbslq_u16(is_quads, vdupq_n_u16(7), vdupq_n_u16(6));
        const uint16x8_t primary = vbslq_u16(is_quads, quads, trip);
        const uint16x8_t secondary = vmsb(vbslq_u16(is_quads, veorq_u16(ones, quads), under));
        vstore_scores(out, category, primary, secondary);
    }

    // Score n hands. Any remainder under eight falls back to the scalar path,
    // which produces bit-identical scores.
    void evaluate_batch(const Hand* in, Score* out, size_t n) const noexcept {
        if (n < 8) {
            for (size_t i = 0; i < n; ++i) out[i] = evaluate(in[i]);
            return;
        }

        constexpr size_t kChunk = 1024;
        uint64_t fl_mask[kChunk / 8 + 2];
        uint32_t fl_idx[kChunk / 8 + 2];
        uint64_t fhq_mask[kChunk / 8 + 2];
        uint32_t fhq_idx[kChunk / 8 + 2];
        Hand tmp_h[kChunk];
        uint32_t tmp_pos[kChunk];
        Score s8[8];

        const uint16x8_t zero16 = vdupq_n_u16(0);
        const uint16x8_t one16 = vdupq_n_u16(1);
        const uint16x8_t two16 = vdupq_n_u16(2);
        const uint16x8_t four16 = vdupq_n_u16(4);

        const size_t vec_n = n & ~size_t(7);
        for (size_t base = 0; base < vec_n; base += kChunk) {
            const size_t end = std::min(base + kChunk, vec_n);
            size_t n_fl = 0;
            size_t n_fhq = 0;

            // Pass 1: 100% branchless over 8-hand blocks.
            for (size_t i = base; i < end; i += 8) {
                const uint16x8x4_t t = vld4q_u16(reinterpret_cast<const uint16_t*>(in + i));
                const uint16x8_t s0 = t.val[0], s1 = t.val[1], s2 = t.val[2], s3 = t.val[3];

                // multiplicity()'s sorting network, eight hands wide.
                const uint16x8_t pa = vandq_u16(s0, s1), pb = vorrq_u16(s0, s1);
                const uint16x8_t pc = vandq_u16(s2, s3), pd = vorrq_u16(s2, s3);
                const uint16x8_t u = vorrq_u16(pa, pc), v = vandq_u16(pb, pd);
                const uint16x8_t ones = vorrq_u16(pb, pd);
                const uint16x8_t twos = vorrq_u16(u, v);
                const uint16x8_t threes = vandq_u16(u, v);
                const uint16x8_t quads = vandq_u16(pa, pc);

                // All four suit counts packed into bytes (each 0..7): four cnt +
                // two addp + two umax, then one integer carry test flags lanes >= 5.
                const uint8x16_t c01 = vpaddq_u8(vcntq_u8(vreinterpretq_u8_u16(s0)),
                                                 vcntq_u8(vreinterpretq_u8_u16(s1)));
                const uint8x16_t c23 = vpaddq_u8(vcntq_u8(vreinterpretq_u8_u16(s2)),
                                                 vcntq_u8(vreinterpretq_u8_u16(s3)));
                const uint8x16_t cmax16 = vmaxq_u8(c01, c23);
                const uint8x8_t cmax8 = vmax_u8(vget_low_u8(cmax16), vget_high_u8(cmax16));
                const uint64_t cm64 = vget_lane_u64(vreinterpret_u64_u8(cmax8), 0);
                const uint64_t fl_bits =
                    (cm64 + 0x0303030303030303ull) & 0x0808080808080808ull;
                fl_mask[n_fl] = fl_bits;
                fl_idx[n_fl] = uint32_t(i);
                n_fl += (fl_bits != 0);

                // Straight runs: test `tops` directly so category/secondary do
                // not wait on clz + neg + ushl.
                const uint16x8_t m = vsliq_n_u16(vshrq_n_u16(ones, 12), ones, 1);
                const uint16x8_t a = vandq_u16(m, vshrq_n_u16(m, 1));
                const uint16x8_t b = vandq_u16(a, vshrq_n_u16(a, 2));
                const uint16x8_t tops = vandq_u16(m, vshlq_n_u16(b, 4));
                const uint16x8_t st = vshlq_u16(
                    vdupq_n_u16(0x4000u), vnegq_s16(vreinterpretq_s16_u16(vclzq_u16(tops))));
                const uint16x8_t is_straight = vany(tops);

                // Common tail (high card, pair, two pair, bare trips). `no_3p`
                // is -1 when not three pairs and 0 when three pairs, so adding
                // it to `trimmed` drops the second lowest bit iff not three pairs.
                const uint16x8_t pair_lo = vandq_u16(twos, vsubq_u16(twos, one16));
                const uint16x8_t has_pair_lo = vany(pair_lo);
                const uint16x8_t tp3 = vandq_u16(pair_lo, vsubq_u16(pair_lo, one16));
                const uint16x8_t no_3p = vceqq_u16(tp3, zero16);

                uint16x8_t primary = vbslq_u16(no_3p, twos, pair_lo);
                const uint16x8_t rest = veorq_u16(ones, primary);
                const uint16x8_t trimmed = vandq_u16(rest, vsubq_u16(rest, one16));
                uint16x8_t secondary = vandq_u16(trimmed, vaddq_u16(trimmed, no_3p));

                const uint16x8_t any_threes = vany(threes);
                uint16x8_t category =
                    vsubq_u16(vsubq_u16(vandq_u16(any_threes, two16), vany(twos)), has_pair_lo);

                category = vbslq_u16(is_straight, four16, category);
                primary = vbslq_u16(is_straight, st, primary);
                secondary = vbicq_u16(secondary, is_straight);

                vstore_scores(out + i, category, primary, secondary);

                // Full house iff threes && >=2 ranks in twos (has_pair_lo);
                // saturating narrow preserves non-zero high rank bits in u8.
                const uint16x8_t fhq_raw = vorrq_u16(vandq_u16(threes, has_pair_lo), quads);
                const uint64_t fhq_bits =
                    vget_lane_u64(vreinterpret_u64_u8(vqmovn_u16(fhq_raw)), 0);
                fhq_mask[n_fhq] = fhq_bits;
                fhq_idx[n_fhq] = uint32_t(i);
                n_fhq += (fhq_bits != 0);
            }

            // Pass 2a: Full house & quads (~2.76% of hands), compacted into NEON.
            size_t cnt = 0;
            for (size_t k = 0; k < n_fhq; ++k) {
                const size_t idx = fhq_idx[k];
                uint64_t m = fhq_mask[k];
                const uint32_t l0 = uint32_t(__builtin_ctzll(m) >> 3);
                tmp_h[cnt] = in[idx + l0];
                tmp_pos[cnt] = uint32_t(idx) + l0;
                ++cnt;
                m &= ~(0xFFull << (l0 << 3));
                const uint32_t l1 = m ? uint32_t(__builtin_ctzll(m) >> 3) : 0u;
                tmp_h[cnt] = in[idx + l1];
                tmp_pos[cnt] = uint32_t(idx) + l1;
                cnt += (m != 0);
                m &= ~(0xFFull << (l1 << 3));
                if (__builtin_expect(m != 0, 0)) {
                    do {
                        const uint32_t lane = uint32_t(__builtin_ctzll(m) >> 3);
                        m &= ~(0xFFull << (lane << 3));
                        tmp_h[cnt] = in[idx + lane];
                        tmp_pos[cnt] = uint32_t(idx) + lane;
                        ++cnt;
                    } while (m != 0);
                }
            }
            size_t j = 0;
            for (; j + 8 <= cnt; j += 8) {
                evaluate8_known_fhq(tmp_h + j, s8);
                for (size_t u = 0; u < 8; ++u) out[tmp_pos[j + u]] = s8[u];
            }
            for (; j < cnt; ++j) out[tmp_pos[j]] = evaluate_known_fhq(tmp_h[j]);

            // Pass 2b: Flushes & straight flushes (~3.06% of hands), compacted into NEON.
            cnt = 0;
            for (size_t k = 0; k < n_fl; ++k) {
                const size_t idx = fl_idx[k];
                uint64_t m = fl_mask[k];
                const uint32_t l0 = uint32_t(__builtin_ctzll(m) >> 3);
                tmp_h[cnt] = in[idx + l0];
                tmp_pos[cnt] = uint32_t(idx) + l0;
                ++cnt;
                m &= m - 1;
                const uint32_t l1 = m ? uint32_t(__builtin_ctzll(m) >> 3) : 0u;
                tmp_h[cnt] = in[idx + l1];
                tmp_pos[cnt] = uint32_t(idx) + l1;
                cnt += (m != 0);
                m &= m - 1;
                if (__builtin_expect(m != 0, 0)) {
                    do {
                        const uint32_t lane = uint32_t(__builtin_ctzll(m) >> 3);
                        m &= m - 1;
                        tmp_h[cnt] = in[idx + lane];
                        tmp_pos[cnt] = uint32_t(idx) + lane;
                        ++cnt;
                    } while (m != 0);
                }
            }
            j = 0;
            for (; j + 8 <= cnt; j += 8) {
                evaluate8_known_flush(tmp_h + j, s8);
                for (size_t u = 0; u < 8; ++u) out[tmp_pos[j + u]] = s8[u];
            }
            for (; j < cnt; ++j) out[tmp_pos[j]] = evaluate_known_flush(tmp_h[j]);
        }

        for (size_t i = vec_n; i < n; ++i) out[i] = evaluate(in[i]);
    }
};

// ---------------------------------------------------------------------------
// 8. Debug printing
// ---------------------------------------------------------------------------

inline const char* category_name(uint32_t category) noexcept {
    static constexpr const char* names[] = {
        "high card", "one pair", "two pair", "trips", "straight",
        "flush", "full house", "quads", "straight flush"
    };
    return category < 9 ? names[category] : "unknown";
}

inline char rank_char(uint32_t rank) noexcept { return "23456789TJQKA"[rank]; }
inline char suit_char(uint32_t suit) noexcept { return "cdhs"[suit]; }

inline std::string card_to_string(Card card) {
    return std::string{rank_char(card_rank(card)), suit_char(card_suit(card))};
}

inline std::string cards_to_string(const std::array<Card, 7>& cards) {
    std::string text;
    for (size_t i = 0; i < cards.size(); ++i) {
        if (i != 0) text.push_back(' ');
        text += card_to_string(cards[i]);
    }
    return text;
}

// Ranks in a mask, highest first.
inline std::string ranks_to_string(uint16_t mask) {
    std::string text;
    for (int r = int(RankCount) - 1; r >= 0; --r) {
        if (mask & uint16_t(1u << r)) text.push_back(rank_char(uint32_t(r)));
    }
    return text;
}

inline std::string score_to_string(Score score) {
    std::string text = category_name(score_category(score));
    const std::string primary = ranks_to_string(score_primary(score));
    const std::string secondary = ranks_to_string(score_secondary(score));
    if (!primary.empty()) text += " " + primary;
    if (!secondary.empty()) text += (primary.empty() ? " " : " + ") + secondary;
    char raw[24];
    std::snprintf(raw, sizeof raw, " raw=0x%06x", score);
    return text + raw;
}

} // namespace pokereval
