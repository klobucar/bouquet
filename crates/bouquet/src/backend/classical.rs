//! Classical backend: textbook bit array, single-threaded inserts.
//!
//! Storage is `Box<[Cell<u64>]>`. The `Cell` makes inserts work through
//! `&self` while keeping `Classical: !Sync`, so the borrow checker prevents
//! sharing the filter across threads — exactly the contract we want for a
//! single-threaded backend.

use alloc::{boxed::Box, vec};
use core::cell::Cell;

use super::{double_hash, nth_index, Backend, Layout};

/// Classical Bloom backend. Plain bit array, no synchronization.
#[derive(Debug)]
pub struct Classical {
    bits: Box<[Cell<u64>]>,
    num_bits: usize,
}

impl Clone for Classical {
    fn clone(&self) -> Self {
        let mut copy = vec![Cell::new(0u64); self.bits.len()].into_boxed_slice();
        for (dst, src) in copy.iter_mut().zip(self.bits.iter()) {
            dst.set(src.get());
        }
        Self {
            bits: copy,
            num_bits: self.num_bits,
        }
    }
}

impl Backend for Classical {
    const LAYOUT: Layout = Layout::Flat;

    fn with_capacity(num_bits: usize) -> Self {
        Self::try_with_capacity(num_bits).expect("Classical::with_capacity")
    }

    fn try_with_capacity(num_bits: usize) -> Result<Self, crate::Error> {
        // Round up to a whole number of words, floor at one word. The hot
        // loops index with `get_unchecked` on the strength of
        // `num_bits == bits.len() * 64`, so this must hold for *every*
        // construction path — `Backend::with_capacity` is publicly callable,
        // not just reachable through the Filter builder.
        let num_bits = super::round_up_to(num_bits, 64)?;
        let words = num_bits / 64;
        let bits = super::try_alloc_words(words, num_bits, || Cell::new(0u64))?;
        Ok(Self {
            bits: bits.into_boxed_slice(),
            num_bits,
        })
    }

    #[inline]
    fn num_bits(&self) -> usize {
        self.num_bits
    }

    #[inline]
    fn set_item(&self, hash: u64, k: u32) -> bool {
        let (h1, h2) = double_hash(hash);
        let len = self.bits.len();
        let mut all_set = true;
        for i in 0..k {
            let ix = nth_index(self.num_bits, h1, h2, i);
            let word = ix >> 6;
            let bit = ix & 63;
            // SAFETY: `nth_index` returns a value in `[0, num_bits)` and
            // `num_bits == self.bits.len() * 64`, so `word < self.bits.len()`.
            debug_assert!(word < len);
            let cell = unsafe { self.bits.get_unchecked(word) };
            let mask = 1u64 << bit;
            let w = cell.get();
            // Store unconditionally. Skipping the store when the bit is
            // already set is a branch on filter contents, which is a coin
            // flip while the filter fills and mispredicts accordingly.
            all_set &= w & mask != 0;
            cell.set(w | mask);
        }
        all_set
    }

    #[inline]
    fn check_item(&self, hash: u64, k: u32) -> bool {
        let (h1, h2) = double_hash(hash);
        let len = self.bits.len();
        // Branch-free head, early-exit tail; see `CHECK_GROUP`.
        let head = k.min(super::CHECK_GROUP);
        let mut acc = 1u64;
        for i in 0..head {
            let ix = nth_index(self.num_bits, h1, h2, i);
            let word = ix >> 6;
            let bit = ix & 63;
            debug_assert!(word < len);
            // SAFETY: see `set_item`.
            let w = unsafe { self.bits.get_unchecked(word) }.get();
            acc &= w >> bit;
        }
        if acc & 1 == 0 {
            return false;
        }
        for i in head..k {
            let ix = nth_index(self.num_bits, h1, h2, i);
            let word = ix >> 6;
            let bit = ix & 63;
            debug_assert!(word < len);
            // SAFETY: see `set_item`.
            let w = unsafe { self.bits.get_unchecked(word) }.get();
            if (w >> bit) & 1 == 0 {
                return false;
            }
        }
        true
    }

    #[inline]
    fn prefetch(&self, hash: u64, k: u32) {
        super::prefetch_flat(self.bits.as_ptr(), self.num_bits, hash, k);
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
        if words.is_empty() {
            return None;
        }
        let num_bits = words.len() * 64;
        let bits: alloc::vec::Vec<Cell<u64>> = words.into_iter().map(Cell::new).collect();
        Some(Self {
            bits: bits.into_boxed_slice(),
            num_bits,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_single() {
        let b = Classical::with_capacity(1024);
        assert!(!b.check_item(0xdead_beef, 7));
        let was_set = b.set_item(0xdead_beef, 7);
        assert!(!was_set);
        assert!(b.check_item(0xdead_beef, 7));
    }

    #[test]
    fn second_insert_reports_already_set() {
        let b = Classical::with_capacity(1024);
        b.set_item(0xdead_beef, 7);
        assert!(b.set_item(0xdead_beef, 7));
    }

    #[test]
    fn count_ones_matches_inserts() {
        let b = Classical::with_capacity(64 * 1024);
        for i in 0..100u64 {
            b.set_item(i.wrapping_mul(0x9e37_79b9_7f4a_7c15), 7);
        }
        let pop = b.count_ones();
        assert!(pop > 600 && pop <= 700, "popcount = {pop}");
    }

    #[test]
    fn clear_zeroes() {
        let mut b = Classical::with_capacity(1024);
        b.set_item(0xdead_beef, 7);
        assert!(b.check_item(0xdead_beef, 7));
        b.clear();
        assert!(!b.check_item(0xdead_beef, 7));
        assert_eq!(b.count_ones(), 0);
    }

    #[test]
    fn hash_zero_does_not_collapse() {
        let b = Classical::with_capacity(64 * 1024);
        b.set_item(0, 7);
        assert!(b.count_ones() >= 5);
    }

    /// Regression test: `with_capacity` must round odd sizes up and floor
    /// at one word. Before the fix, `with_capacity(65)` stored
    /// `num_bits = 65` over a 1-word allocation, and `set_item(u64::MAX, 1)`
    /// derived bit index 64 → word index 1, an out-of-bounds write through
    /// `get_unchecked` in release builds (reachable from safe code, since
    /// `Backend::with_capacity` is public).
    #[test]
    fn with_capacity_rounds_up_arbitrary_sizes() {
        let b = Classical::with_capacity(65);
        assert_eq!(b.num_bits(), 128);
        // The hash that previously indexed out of bounds.
        b.set_item(u64::MAX, 1);
        assert!(b.check_item(u64::MAX, 1));

        assert_eq!(Classical::with_capacity(0).num_bits(), 64);
        assert_eq!(Classical::with_capacity(1).num_bits(), 64);
    }

    /// Compile-time enforcement that `Classical` is `Send` (we want filters
    /// to be movable between threads) but *not* `Sync` (we don't want them
    /// shared by reference across threads — that would race on the
    /// underlying `Cell`s).
    ///
    /// The `!Sync` half is enforced by `Cell<u64>` itself, which is `!Sync`.
    /// The `Send` check is here.
    #[test]
    fn classical_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<Classical>();
    }
}
