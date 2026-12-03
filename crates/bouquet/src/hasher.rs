//! The two hashers the crate ships: [`DefaultHasher`], keyed SipHash-1-3,
//! and [`FastHasher`], a multiply-fold hash for callers who do not need
//! HashDoS resistance.
//!
//! `DefaultHasher` is a thin wrapper around SipHash-1-3 that holds a 128-bit
//! key. Two filters created with `DefaultHasher::new()` will *not* hash
//! identically — that is intentional, and is what makes the default
//! HashDoS-resistant. If you need bit-for-bit reproducibility (e.g. for
//! persistence), construct one explicitly with `DefaultHasher::with_seed`.

use core::hash::BuildHasher;
use siphasher::sip::SipHasher13;

/// Keyed SipHash-1-3 `BuildHasher`. The default, and the one to keep when
/// items come from outside your system; see [`FastHasher`] for the faster,
/// non-HashDoS-resistant alternative.
#[derive(Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DefaultHasher {
    key0: u64,
    key1: u64,
}

impl DefaultHasher {
    /// Construct a hasher with a fresh random key.
    ///
    /// Available only with the `std` feature; without `std` there is no
    /// portable source of randomness, and you must pick a seed yourself with
    /// [`Self::with_seed`].
    #[cfg(feature = "std")]
    pub fn new() -> Self {
        use std::collections::hash_map::RandomState;
        // RandomState seeds itself from the OS RNG. Hashing two distinct
        // sentinel values gives us 128 bits of entropy without pulling in
        // `getrandom` directly.
        let rs = RandomState::new();
        let key0 = rs.hash_one(0x0000_0b10_075eu64);
        let key1 = rs.hash_one(0xfee1_dead_beefu64);
        Self { key0, key1 }
    }

    /// Construct a hasher from an explicit 128-bit seed. Two hashers with the
    /// same seed will hash identically forever.
    pub const fn with_seed(seed: u128) -> Self {
        Self {
            key0: seed as u64,
            key1: (seed >> 64) as u64,
        }
    }

    /// The seed used by this hasher, as a single 128-bit value.
    pub const fn seed(&self) -> u128 {
        ((self.key1 as u128) << 64) | (self.key0 as u128)
    }
}

#[cfg(feature = "std")]
impl Default for DefaultHasher {
    fn default() -> Self {
        Self::new()
    }
}

/// Redacts the key. The key is what makes the default hasher HashDoS
/// resistant, and `Filter` and the builders embed the hasher in their own
/// `Debug` output, so a derived impl would leak it into any `{:?}` log line.
impl core::fmt::Debug for DefaultHasher {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DefaultHasher").finish_non_exhaustive()
    }
}

impl PartialEq for DefaultHasher {
    fn eq(&self, other: &Self) -> bool {
        self.key0 == other.key0 && self.key1 == other.key1
    }
}

impl Eq for DefaultHasher {}

impl BuildHasher for DefaultHasher {
    type Hasher = SipHasher13;

    fn build_hasher(&self) -> Self::Hasher {
        SipHasher13::new_with_keys(self.key0, self.key1)
    }
}

// ---------------------------------------------------------------------------
// FastHasher
// ---------------------------------------------------------------------------

/// 2^64 / φ, the usual odd constant for spreading a counter over 64 bits.
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
/// Multiplier for [`FastHash::finish`]; the first SplitMix64 constant.
const FINISH_MUL: u64 = 0xBF58_476D_1CE4_E5B9;
/// Multiplier that spreads a byte-string length before it is mixed in; the
/// second SplitMix64 constant.
const LEN_MUL: u64 = 0x94D0_49BB_1331_11EB;

/// SplitMix64 finalizer; turns a seed into well-mixed key material.
const fn mix64(z: u64) -> u64 {
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Multiply to 128 bits and XOR the halves together. Every output bit
/// depends on every bit of both inputs, for the price of one widening
/// multiply.
#[inline(always)]
const fn fold(a: u64, b: u64) -> u64 {
    let wide = (a as u128).wrapping_mul(b as u128);
    (wide as u64) ^ ((wide >> 64) as u64)
}

/// Fast seeded `BuildHasher`: two multiplies for an integer key, against
/// the dozens of operations SipHash spends.
///
/// Hashing is about half the cost of an insert or lookup on a filter that
/// fits in cache, so swapping this in for [`DefaultHasher`] roughly halves
/// those. Pass it to the builder:
///
/// ```
/// # #[cfg(all(feature = "std", feature = "classical"))] {
/// use bouquet::{ClassicalFilter, FastHasher};
///
/// let filter = ClassicalFilter::with_false_pos(0.01)
///     .hasher(FastHasher::with_seed(7))
///     .expected_items(1_000);
/// filter.insert("hello");
/// assert!(filter.contains("hello"));
/// # }
/// ```
///
/// # Not HashDoS resistant
///
/// This is the trade. Someone who can choose the items and knows or can
/// probe the seed can construct items that collide, filling a filter with
/// false positives. [`DefaultHasher`] (keyed SipHash-1-3) resists that;
/// `FastHasher` does not, seeded or not. Use it when the items come from
/// your own system, and keep the default for anything a client controls.
///
/// # Stable output
///
/// For a given seed, the hash of a given sequence of `Hasher` calls is
/// part of this crate's compatibility promise and is the same on every
/// platform: byte strings are read little-endian, and a `usize` hashes
/// like the `u64` of the same value. A serialized filter built with a
/// `FastHasher` therefore stays readable across releases and machines.
/// Known-answer tests pin the output. (What *is* outside the crate's
/// control is how a type's `Hash` impl drives the hasher; the standard
/// library's impls for integers, `str`, and byte slices have been stable
/// in practice.)
#[derive(Clone, Copy)]
pub struct FastHasher {
    seed: u64,
    /// Initial accumulator, derived from `seed`.
    init: u64,
    /// Per-seed odd multiplier, derived from `seed`.
    mul: u64,
}

impl FastHasher {
    /// Construct a hasher with a fresh random seed.
    ///
    /// Available only with the `std` feature; see [`DefaultHasher::new`].
    /// A random seed gives two filters independent false positives. It
    /// does not make this hasher HashDoS resistant.
    #[cfg(feature = "std")]
    pub fn new() -> Self {
        use std::collections::hash_map::RandomState;
        Self::with_seed(RandomState::new().hash_one(0x0000_0b10_075eu64))
    }

    /// Construct a hasher from an explicit seed. Two hashers with the same
    /// seed hash identically forever.
    pub const fn with_seed(seed: u64) -> Self {
        let init = mix64(seed.wrapping_add(GOLDEN));
        // Odd, so multiplying by it is a bijection on the low half; top bit
        // set, so the high half of the product always carries input bits.
        let mul = mix64(init.wrapping_add(GOLDEN)) | (1 << 63) | 1;
        Self { seed, init, mul }
    }

    /// The seed this hasher was built from.
    pub const fn seed(&self) -> u64 {
        self.seed
    }
}

#[cfg(feature = "std")]
impl Default for FastHasher {
    fn default() -> Self {
        Self::new()
    }
}

/// Shows the seed. Unlike [`DefaultHasher`]'s key it is not a secret worth
/// redacting: this hasher makes no HashDoS claim to protect.
impl core::fmt::Debug for FastHasher {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FastHasher")
            .field("seed", &self.seed)
            .finish()
    }
}

impl PartialEq for FastHasher {
    fn eq(&self, other: &Self) -> bool {
        // `init` and `mul` are functions of `seed`.
        self.seed == other.seed
    }
}

impl Eq for FastHasher {}

/// On the wire a `FastHasher` is its seed; the derived keys are rebuilt on
/// load, so a blob cannot carry keys that disagree with the seed.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "FastHasher")]
struct FastHasherRepr {
    seed: u64,
}

#[cfg(feature = "serde")]
impl serde::Serialize for FastHasher {
    fn serialize<Z: serde::Serializer>(&self, serializer: Z) -> Result<Z::Ok, Z::Error> {
        FastHasherRepr { seed: self.seed }.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for FastHasher {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        FastHasherRepr::deserialize(deserializer).map(|r| Self::with_seed(r.seed))
    }
}

impl BuildHasher for FastHasher {
    type Hasher = FastHash;

    #[inline]
    fn build_hasher(&self) -> FastHash {
        FastHash {
            acc: self.init,
            mul: self.mul,
        }
    }
}

/// The [`core::hash::Hasher`] a [`FastHasher`] builds.
#[derive(Clone, Debug)]
pub struct FastHash {
    acc: u64,
    mul: u64,
}

/// Little-endian `u64` from the first 8 bytes of `b`.
#[inline(always)]
fn read_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Little-endian `u32` from the first 4 bytes of `b`, widened.
#[inline(always)]
fn read_u32(b: &[u8]) -> u64 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64
}

impl FastHash {
    #[inline(always)]
    fn write_word(&mut self, x: u64) {
        self.acc = fold(self.acc ^ x, self.mul);
    }
}

impl core::hash::Hasher for FastHash {
    /// One more fold than the last write. A lone `fold(seed ^ x, mul)` of
    /// consecutive integers is a near-arithmetic progression (the high half
    /// of the product barely moves), which is evenly spread but far from
    /// random; the extra multiply removes that structure.
    #[inline]
    fn finish(&self) -> u64 {
        fold(self.acc, FINISH_MUL)
    }

    /// Byte strings: 16 bytes per multiply, the final 1 to 16 bytes read as
    /// two words that overlap when there are fewer than 16.
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let len = bytes.len();
        // The tail reads below zero-extend or overlap, so "a" and "a\0"
        // would present the same words. Mixing the length in tells them
        // apart. It goes in as `len + 1` so that an empty string still
        // perturbs the state, and does not hash like the integer 0.
        let mut acc = self.acc ^ (len as u64).wrapping_add(1).wrapping_mul(LEN_MUL);
        let (a, b) = if len > 16 {
            let mut rest = bytes;
            while rest.len() > 16 {
                acc = fold(read_u64(rest) ^ acc, read_u64(&rest[8..]) ^ self.mul);
                rest = &rest[16..];
            }
            // The last 16 bytes of the input, re-reading some already
            // consumed bytes when `rest` is shorter than that.
            let tail = &bytes[len - 16..];
            (read_u64(tail), read_u64(&tail[8..]))
        } else if len >= 8 {
            (read_u64(bytes), read_u64(&bytes[len - 8..]))
        } else if len >= 4 {
            (read_u32(bytes), read_u32(&bytes[len - 4..]))
        } else if len > 0 {
            // 1 to 3 bytes: first, middle, and last cover every byte.
            let packed = (bytes[0] as u64) | ((bytes[len / 2] as u64) << 8);
            (packed, bytes[len - 1] as u64)
        } else {
            (0, 0)
        };
        self.acc = fold(a ^ acc, b ^ self.mul);
    }

    #[inline]
    fn write_u8(&mut self, x: u8) {
        self.write_word(x as u64);
    }

    #[inline]
    fn write_u16(&mut self, x: u16) {
        self.write_word(x as u64);
    }

    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.write_word(x as u64);
    }

    #[inline]
    fn write_u64(&mut self, x: u64) {
        self.write_word(x);
    }

    #[inline]
    fn write_u128(&mut self, x: u128) {
        self.write_word(x as u64);
        self.write_word((x >> 64) as u64);
    }

    /// Hashes like the `u64` of the same value, so 32-bit and 64-bit
    /// targets agree.
    #[inline]
    fn write_usize(&mut self, x: usize) {
        self.write_word(x as u64);
    }

    /// Sign-extends to 64 bits first, for the same reason.
    #[inline]
    fn write_isize(&mut self, x: isize) {
        self.write_word(x as i64 as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::hash::Hasher;

    #[test]
    fn same_seed_hashes_identically() {
        let a = DefaultHasher::with_seed(0xdead_beef);
        let b = DefaultHasher::with_seed(0xdead_beef);

        let mut ha = a.build_hasher();
        let mut hb = b.build_hasher();
        ha.write(b"hello world");
        hb.write(b"hello world");
        assert_eq!(ha.finish(), hb.finish());
    }

    #[test]
    fn different_seed_diverges() {
        let a = DefaultHasher::with_seed(1);
        let b = DefaultHasher::with_seed(2);

        let mut ha = a.build_hasher();
        let mut hb = b.build_hasher();
        ha.write(b"same input");
        hb.write(b"same input");
        assert_ne!(ha.finish(), hb.finish());
    }

    #[cfg(feature = "std")]
    #[test]
    fn new_is_random() {
        // Vanishingly unlikely to collide.
        let a = DefaultHasher::new();
        let b = DefaultHasher::new();
        assert_ne!(a.seed(), b.seed());
    }

    #[test]
    fn debug_does_not_leak_key() {
        extern crate alloc;
        let h = DefaultHasher::with_seed(0xfeed_face_dead_beef_cafe_babe_1234_5678);
        assert_eq!(alloc::format!("{h:?}"), "DefaultHasher { .. }");
    }

    #[test]
    fn seed_round_trips() {
        let s = 0xfeed_face_dead_beef_cafe_babe_1234_5678u128;
        let h = DefaultHasher::with_seed(s);
        assert_eq!(h.seed(), s);
    }

    fn fast_bytes(h: &FastHasher, bytes: &[u8]) -> u64 {
        let mut state = h.build_hasher();
        state.write(bytes);
        state.finish()
    }

    /// Known answers. `FastHasher`'s output is a compatibility promise:
    /// persisted filters depend on it. If this test fails, the change that
    /// broke it would make every stored `FastHasher` filter return false
    /// negatives, so fix the change, not the table. The values were
    /// cross-checked against an independent implementation of the
    /// algorithm.
    #[test]
    fn fast_known_answers() {
        // (seed, 0u64, 1u64, u64::MAX, 0xdead_beef u32, a u128)
        let ints: [(u64, u64, u64, u64, u64, u64); 2] = [
            (
                0,
                0xee31_837d_b992_f6eb,
                0x78ce_bd4b_e681_799c,
                0x3131_16fb_17ea_b581,
                0xe34f_d951_1429_c4aa,
                0x4549_7486_1903_75aa,
            ),
            (
                7,
                0xd4b8_3eda_3006_6df0,
                0x4293_1e80_74ba_3239,
                0x676a_2374_be65_a49a,
                0x9db6_f620_e74a_05c4,
                0x3fa0_446d_f0b5_0764,
            ),
        ];
        for (seed, zero, one, max, small, wide) in ints {
            let h = FastHasher::with_seed(seed);
            assert_eq!(h.hash_one(0u64), zero, "seed {seed}");
            assert_eq!(h.hash_one(1u64), one, "seed {seed}");
            assert_eq!(h.hash_one(u64::MAX), max, "seed {seed}");
            assert_eq!(h.hash_one(0xdead_beefu32), small, "seed {seed}");
            let x = 0x0123_4567_89ab_cdef_0011_2233_4455_6677u128;
            assert_eq!(h.hash_one(x), wide, "seed {seed}");
        }

        // One input per branch of `write`: empty, 1-3, 4-7, exactly 8,
        // exactly 16, one past 16, and several 16-byte rounds.
        let bytes: [(u64, &str, u64); 16] = [
            (0, "", 0x58c5_bb9f_7423_8cd7),
            (0, "a", 0xec0c_95a6_be44_049b),
            (0, "abc", 0xaa94_2dc5_0143_fab4),
            (0, "abcdefg", 0xad70_2a0f_1899_ea40),
            (0, "abcdefgh", 0xe2b3_785b_cb44_3aaa),
            (0, "abcdefghijklmnop", 0x3212_08a7_8038_08e1),
            (0, "abcdefghijklmnopq", 0xf924_c0eb_6e0d_b540),
            (
                0,
                "the quick brown fox jumps over the lazy dog",
                0x25b9_855d_7b23_3b7f,
            ),
            (7, "", 0x4950_76d3_5703_b2d4),
            (7, "a", 0x18e1_1039_1eed_33e3),
            (7, "abc", 0x4784_24a0_e901_20d2),
            (7, "abcdefg", 0x147d_6b4e_b400_4d07),
            (7, "abcdefgh", 0x3d15_b92c_9175_bcf6),
            (7, "abcdefghijklmnop", 0x8499_d5ca_9799_deaa),
            (7, "abcdefghijklmnopq", 0x4f97_e649_9dc9_8d48),
            (
                7,
                "the quick brown fox jumps over the lazy dog",
                0xab06_b953_41e7_1504,
            ),
        ];
        for (seed, input, want) in bytes {
            let h = FastHasher::with_seed(seed);
            assert_eq!(fast_bytes(&h, input.as_bytes()), want, "{seed} {input:?}");
        }

        // Through `Hash for str`, which appends a 0xff byte.
        assert_eq!(
            FastHasher::with_seed(7).hash_one("hello"),
            0x0a48_0410_97e7_35e5
        );
    }

    /// 32-bit and 64-bit targets must agree, or a filter saved on one
    /// could not be read on the other.
    #[test]
    fn fast_pointer_sized_integers_hash_like_64_bit_ones() {
        let h = FastHasher::with_seed(3);
        assert_eq!(h.hash_one(12_345usize), h.hash_one(12_345u64));
        assert_eq!(h.hash_one(-5isize), h.hash_one(-5i64));
    }

    #[test]
    fn fast_seed_selects_the_function() {
        let (a, b) = (FastHasher::with_seed(1), FastHasher::with_seed(2));
        assert_eq!(a, FastHasher::with_seed(1));
        assert_ne!(a, b);
        assert_ne!(a.hash_one(42u64), b.hash_one(42u64));
        assert_eq!(a.seed(), 1);
    }

    #[cfg(feature = "std")]
    #[test]
    fn fast_new_is_random() {
        assert_ne!(FastHasher::new().seed(), FastHasher::new().seed());
    }

    /// Strings that differ only in length, or only in trailing zero bytes,
    /// read as the same padded words; the length mix must separate them.
    #[test]
    fn fast_length_is_part_of_the_hash() {
        extern crate alloc;
        let h = FastHasher::with_seed(9);
        let zeros = [0u8; 80];
        let mut seen = alloc::collections::BTreeSet::new();
        for len in 0..=zeros.len() {
            assert!(seen.insert(fast_bytes(&h, &zeros[..len])), "len {len}");
        }
        // And an all-zero string does not hash like the integer zero.
        assert!(!seen.contains(&h.hash_one(0u64)));
    }

    /// Every byte of the input must reach the output, at every length
    /// around the 16-byte round boundaries.
    #[test]
    fn fast_every_input_byte_matters() {
        let h = FastHasher::with_seed(11);
        let mut buf = [0u8; 70];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(1);
        }
        for len in 1..=buf.len() {
            let base = fast_bytes(&h, &buf[..len]);
            for i in 0..len {
                buf[i] ^= 0x80;
                assert_ne!(fast_bytes(&h, &buf[..len]), base, "len {len} byte {i}");
                buf[i] ^= 0x80;
            }
        }
    }

    /// Avalanche on consecutive integers, the commonest key and the one a
    /// multiply-only hash handles worst. Flipping any input bit should flip
    /// each output bit about half the time. With 2,000 samples the
    /// standard error of each of the 4,096 cells is 0.011, so the bounds
    /// below are over nine standard errors wide: a real bias fails them,
    /// sampling noise does not.
    #[test]
    fn fast_integers_avalanche() {
        let h = FastHasher::with_seed(7);
        let samples = 2_000u64;
        let mut flips = [[0u32; 64]; 64];
        for x in 0..samples {
            let base = h.hash_one(x);
            for (bit, row) in flips.iter_mut().enumerate() {
                let diff = base ^ h.hash_one(x ^ (1u64 << bit));
                for (out, count) in row.iter_mut().enumerate() {
                    *count += ((diff >> out) & 1) as u32;
                }
            }
        }
        for (bit, row) in flips.iter().enumerate() {
            for (out, &count) in row.iter().enumerate() {
                let p = count as f64 / samples as f64;
                assert!((0.4..=0.6).contains(&p), "in {bit} -> out {out}: {p}");
            }
        }
    }

    #[test]
    fn fast_debug_shows_the_seed() {
        extern crate alloc;
        let h = FastHasher::with_seed(5);
        assert_eq!(alloc::format!("{h:?}"), "FastHasher { seed: 5 }");
    }
}
