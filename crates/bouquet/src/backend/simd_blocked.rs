//! SIMD-accelerated blocked Bloom backend.
//!
//! Same layout and probe sequence as [`super::blocked::Blocked`] (512-bit
//! cache-line-sized blocks, independent in-block probes), so the two
//! produce bit-identical filters. Where a vector kernel pays for itself the
//! hot loop builds a single 512-bit "needs-set" mask and then does the
//! load–test–store as wide vector ops:
//!
//! - **x86_64 with `target-feature=+avx2`** (or `target-cpu=native` on any
//!   recent x86 chip): 2× 256-bit AVX2 registers per block.
//! - **everywhere else, aarch64 included**: the scalar
//!   [`super::blocked::Blocked`] probe loops, unchanged.
//!
//! The x86_64 path uses *compile-time* feature detection
//! (`cfg(target_feature = "avx2")`) rather than runtime detection — that
//! keeps `simd` usable from `no_std` and avoids the cost of a per-call
//! `cpuid` check. Users who want the AVX2 path should compile with
//! `RUSTFLAGS="-C target-cpu=native"` or an explicit
//! `RUSTFLAGS="-C target-feature=+avx2"`.
//!
//! ### Why aarch64 has no NEON kernel
//!
//! There was one, and it lost to the scalar loops at every size. Measured on
//! a Linux aarch64 (64-byte line) host with hashing taken out, lookups ran
//! 7.8 ns against 4.1 ns in cache and ~47 ns against ~27 ns on a 128 MiB
//! filter. Building the mask does a compare-and-select against each of the 8
//! words for every probe (56 at `k = 7`) where the scalar lookup issues 7
//! loads. The likely cost, not yet confirmed with counters, is that the
//! extra work fills the out-of-order window so fewer lookups overlap their
//! cache misses. A future vector kernel has to beat
//! the scalar [`super::blocked::Blocked`] lookup, not merely match it; see
//! the roadmap.
//!
//! AVX-512 is intentionally not implemented yet — the frequency
//! throttling story on Intel client CPUs is too messy for a library to
//! enable by default. A future revision can add it behind its own feature.
//!
//! ### Why mask-build-then-store, instead of "build mask in vectors"
//!
//! With `k ≤ 7` and 8-lane blocks, building the OR-mask probe-by-probe in
//! vector registers requires per-lane shifts that the SIMD ISAs of interest
//! don't have a clean form for. Building the mask scalar (a `[u64; 8]`) and
//! then doing one wide load + AND + compare + OR + store is simpler. Whether
//! it beats the scalar loops on x86_64 has not been re-measured since the
//! mask build moved into registers.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use super::blocked::{block_index, BlockProbes};
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
use super::blocked::{check_probes, set_probes};
use super::blocked::{effective_k, prefetch_block, BlockWords, BLOCK_BITS};
use super::{Backend, Layout};

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
const BLOCK_WORDS: usize = BLOCK_BITS / 64;

/// SIMD blocked Bloom backend. Same memory layout and results as
/// [`super::blocked::Blocked`]; uses an AVX2 kernel on x86_64 built with
/// AVX2 and the scalar loops everywhere else.
#[derive(Debug)]
pub struct SimdBlocked {
    bits: BlockWords,
    num_bits: usize,
}

impl Clone for SimdBlocked {
    fn clone(&self) -> Self {
        Self {
            bits: self.bits.clone(),
            num_bits: self.num_bits,
        }
    }
}

/// Union of the `k` probe bits for `hash`, as a 512-bit block-shaped mask.
///
/// Uses the same `BlockProbes` stream and the same `effective_k` clamp as
/// the scalar [`super::blocked::Blocked`] loops, which is what keeps the two
/// backends bit-for-bit identical.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn build_mask(hash: u64, k: u32) -> [u64; BLOCK_WORDS] {
    let mut probes = BlockProbes::new(hash);
    let k = effective_k(k);
    let mut mask = [0u64; BLOCK_WORDS];
    for _ in 0..k {
        let in_ix = probes.next_probe() as usize;
        let word = in_ix >> 6;
        let bit = 1u64 << (in_ix & 63);
        // Select the word with a compare instead of indexing by it. A
        // data-dependent `mask[word] |= bit` forces the array onto the
        // stack as a chain of 8-byte read-modify-writes, and the 16/32-byte
        // vector loads that follow cannot be store-forwarded from those —
        // they stall until the stores retire, which serialises consecutive
        // operations. With constant indices the mask lives in registers.
        for (j, m) in mask.iter_mut().enumerate() {
            *m |= if j == word { bit } else { 0 };
        }
    }
    mask
}

impl Backend for SimdBlocked {
    const LAYOUT: Layout = Layout::Blocked512;

    fn clamp_hashes(k: u32) -> u32 {
        effective_k(k)
    }

    fn with_capacity(num_bits: usize) -> Self {
        Self::try_with_capacity(num_bits).expect("SimdBlocked::with_capacity")
    }

    fn try_with_capacity(num_bits: usize) -> Result<Self, crate::Error> {
        // See `Blocked::try_with_capacity`: round up unconditionally so a
        // direct call with an arbitrary size cannot break the
        // `get_unchecked` invariant in the hot loops.
        let snapped = super::round_up_to(num_bits, BLOCK_BITS)?;
        let words = snapped / 64;
        let bits = BlockWords::try_zeroed(words, snapped)?;
        Ok(Self {
            bits,
            num_bits: snapped,
        })
    }

    #[inline]
    fn num_bits(&self) -> usize {
        self.num_bits
    }

    #[inline]
    fn set_item(&self, hash: u64, k: u32) -> bool {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            let word_offset = block_index(hash, self.bits.num_blocks()) * BLOCK_WORDS;
            let mask = build_mask(hash, k);
            debug_assert!(word_offset + BLOCK_WORDS <= self.bits.len());
            // SAFETY: Cell<u64> is repr(transparent) over u64, so the slice
            // is layout-compatible with [u64]. Interior mutability through
            // Cell makes it sound to mutate via raw pointer with &self.
            // `block < bits.num_blocks()`, so the block's 8 words are in bounds.
            unsafe {
                let block_ptr = (self.bits.as_ptr() as *mut u64).add(word_offset);
                avx2::set(block_ptr, &mask)
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            set_probes(&self.bits, hash, k)
        }
    }

    #[inline]
    fn check_item(&self, hash: u64, k: u32) -> bool {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            let word_offset = block_index(hash, self.bits.num_blocks()) * BLOCK_WORDS;
            let mask = build_mask(hash, k);
            debug_assert!(word_offset + BLOCK_WORDS <= self.bits.len());
            // SAFETY: as in `set_item`, minus the writes.
            unsafe {
                let block_ptr = (self.bits.as_ptr() as *const u64).add(word_offset);
                avx2::check(block_ptr, &mask)
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            check_probes(&self.bits, hash, k)
        }
    }

    #[inline]
    fn prefetch(&self, hash: u64, _k: u32) {
        prefetch_block(&self.bits, hash);
    }

    fn estimate_false_pos(&self, k: u32) -> f64 {
        super::blocked::estimate_false_pos(&self.bits, k)
    }

    fn count_ones(&self) -> usize {
        self.bits
            .iter()
            .map(|c| c.get().count_ones() as usize)
            .sum()
    }

    fn clear(&mut self) {
        for c in self.bits.iter() {
            c.set(0);
        }
    }

    fn union_with(&mut self, other: &Self) {
        assert_eq!(self.num_bits, other.num_bits, "union_with: size mismatch");
        for (dst, src) in self.bits.iter_mut().zip(other.bits.iter()) {
            *dst.get_mut() |= src.get();
        }
    }

    fn intersect_with(&mut self, other: &Self) {
        assert_eq!(
            self.num_bits, other.num_bits,
            "intersect_with: size mismatch"
        );
        for (dst, src) in self.bits.iter_mut().zip(other.bits.iter()) {
            *dst.get_mut() &= src.get();
        }
    }

    #[cfg(feature = "serde")]
    fn snapshot_words(&self) -> alloc::vec::Vec<u64> {
        self.bits.iter().map(|c| c.get()).collect()
    }

    #[cfg(feature = "serde")]
    fn from_words(words: alloc::vec::Vec<u64>) -> Option<Self> {
        let bits = BlockWords::from_words(&words)?;
        Some(Self {
            bits,
            num_bits: words.len() * 64,
        })
    }
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 kernel
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2 {
    use super::BLOCK_WORDS;
    use core::arch::x86_64::*;

    /// # Safety
    ///
    /// `block_ptr` must be valid for reads and writes of [`BLOCK_WORDS`]
    /// consecutive `u64`s and aligned for `u64`. The module is gated on
    /// `target_feature = "avx2"`, so AVX2 availability is a compile-time
    /// guarantee rather than a caller obligation.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn set(block_ptr: *mut u64, mask: &[u64; BLOCK_WORDS]) -> bool {
        // SAFETY: `mask` is a `[u64; 8]` = 2× `__m256i`; the caller
        // guarantees `block_ptr` covers 8 readable+writable `u64`s, also
        // 2× `__m256i`. All loads/stores here are the unaligned forms.
        unsafe {
            let mp = mask.as_ptr() as *const __m256i;
            let m0 = _mm256_loadu_si256(mp);
            let m1 = _mm256_loadu_si256(mp.add(1));

            let bp = block_ptr as *mut __m256i;
            let b0 = _mm256_loadu_si256(bp as *const __m256i);
            let b1 = _mm256_loadu_si256((bp as *const __m256i).add(1));

            let eq0 = _mm256_cmpeq_epi64(_mm256_and_si256(b0, m0), m0);
            let eq1 = _mm256_cmpeq_epi64(_mm256_and_si256(b1, m1), m1);

            let combined = _mm256_and_si256(eq0, eq1);
            let bits = _mm256_movemask_epi8(combined);
            let all_set = bits == -1i32;

            _mm256_storeu_si256(bp, _mm256_or_si256(b0, m0));
            _mm256_storeu_si256(bp.add(1), _mm256_or_si256(b1, m1));

            all_set
        }
    }

    /// # Safety
    ///
    /// `block_ptr` must be valid for reads of [`BLOCK_WORDS`] consecutive
    /// `u64`s and aligned for `u64`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn check(block_ptr: *const u64, mask: &[u64; BLOCK_WORDS]) -> bool {
        // SAFETY: as in `set`, minus the stores.
        unsafe {
            let mp = mask.as_ptr() as *const __m256i;
            let m0 = _mm256_loadu_si256(mp);
            let m1 = _mm256_loadu_si256(mp.add(1));

            let bp = block_ptr as *const __m256i;
            let b0 = _mm256_loadu_si256(bp);
            let b1 = _mm256_loadu_si256(bp.add(1));

            let eq0 = _mm256_cmpeq_epi64(_mm256_and_si256(b0, m0), m0);
            let eq1 = _mm256_cmpeq_epi64(_mm256_and_si256(b1, m1), m1);

            let combined = _mm256_and_si256(eq0, eq1);
            _mm256_movemask_epi8(combined) == -1i32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::blocked::Blocked;

    #[test]
    fn round_trip_single() {
        let b = SimdBlocked::with_capacity(64 * 1024);
        assert!(!b.check_item(0xdead_beef, 7));
        assert!(!b.set_item(0xdead_beef, 7));
        assert!(b.check_item(0xdead_beef, 7));
    }

    #[test]
    fn second_insert_reports_already_set() {
        let b = SimdBlocked::with_capacity(64 * 1024);
        b.set_item(0xdead_beef, 7);
        assert!(b.set_item(0xdead_beef, 7));
    }

    #[test]
    fn hash_zero_does_not_collapse() {
        let b = SimdBlocked::with_capacity(64 * 1024);
        b.set_item(0, 7);
        assert!(b.count_ones() >= 5);
    }

    #[test]
    fn clear_zeroes() {
        let mut b = SimdBlocked::with_capacity(64 * 1024);
        b.set_item(0xdead_beef, 7);
        b.clear();
        assert!(!b.check_item(0xdead_beef, 7));
    }

    /// SIMD output must match scalar Blocked output for the same sequence
    /// of inserts. This catches lane-ordering bugs and mis-built masks.
    #[test]
    fn matches_scalar_blocked() {
        let scalar = Blocked::with_capacity(64 * 1024);
        let simd = SimdBlocked::with_capacity(64 * 1024);

        for i in 0..1_000u64 {
            let h = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let s_ret = scalar.set_item(h, 7);
            let v_ret = simd.set_item(h, 7);
            assert_eq!(s_ret, v_ret, "set_item return diverged at i={i}");
        }

        // Total popcount must match.
        assert_eq!(scalar.count_ones(), simd.count_ones());

        // Membership must match for both inserted and not-inserted hashes.
        for i in 0..2_000u64 {
            let h = i.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            assert_eq!(
                scalar.check_item(h, 7),
                simd.check_item(h, 7),
                "check diverged at i={i} h={h:#x}"
            );
        }
    }

    /// Same agreement across `k` values that span the probe-word boundary
    /// (7 probes per mixed word), where the scalar lookup changes groups.
    #[test]
    fn matches_scalar_blocked_across_k() {
        for k in [1u32, 6, 7, 8, 14, 15, 20, 64] {
            let scalar = Blocked::with_capacity(16 * 1024);
            let simd = SimdBlocked::with_capacity(16 * 1024);
            for i in 0..300u64 {
                let h = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                assert_eq!(scalar.set_item(h, k), simd.set_item(h, k), "k={k} i={i}");
                assert!(scalar.check_item(h, k), "false negative k={k} i={i}");
            }
            assert_eq!(scalar.count_ones(), simd.count_ones(), "k={k}");
            for i in 0..2_000u64 {
                let h = i.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                assert_eq!(
                    scalar.check_item(h, k),
                    simd.check_item(h, k),
                    "check diverged k={k} i={i}"
                );
            }
        }
    }

    #[test]
    fn with_capacity_floors_at_one_block() {
        assert_eq!(SimdBlocked::with_capacity(0).num_bits(), BLOCK_BITS);
        assert_eq!(SimdBlocked::with_capacity(64).num_bits(), BLOCK_BITS);
    }

    #[test]
    fn simd_blocked_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<SimdBlocked>();
    }
}
