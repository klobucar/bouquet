//! Atomic blocked backend: the [`Blocked`](super::blocked::Blocked) layout
//! with the [`Atomic`](super::atomic::Atomic) threading model.
//!
//! Each item's `k` probes land in one 512-bit, 64-byte-aligned block, and
//! each word of a block is an `AtomicU64` set with a `Relaxed` `fetch_or`.
//! So `&Filter<AtomicBlocked>` is shareable across threads like `Atomic`,
//! and an operation touches one cache line like `Blocked`.
//!
//! That combination matters under contention, not single threaded. A flat
//! atomic filter writes `k` scattered lines per insert, so each insert can
//! take `k` lines away from other cores; a blocked one takes one.
//!
//! Measured on Linux aarch64 at a 1% target (`cargo bench --bench atomic
//! --features atomic,blocked`):
//!
//! | | `Atomic` | `AtomicBlocked` |
//! |---|---|---|
//! | 4 threads inserting, 1.2 MiB filter | 14 to 20 ns | 5 to 7 ns |
//! | 4 threads inserting, 114 MiB filter | 23 to 25 ns | 15 to 16 ns |
//! | 1 thread, `insert`, in cache | 11.0 to 11.2 ns | 11.8 to 12.5 ns |
//! | 1 thread, `contains`, in cache | 11.6 ns | 9.7 ns |
//!
//! The multi-thread rows are wall-clock time per insert across all four
//! threads. Single-threaded inserts are a little slower than `Atomic`'s.
//! The likely reason, not confirmed with counters, is that seven atomic
//! updates to one line, some to the same word, wait on each other where
//! seven updates to scattered words do not.
//!
//! ## What is shared with the other backends
//!
//! - The probe derivation, block selection, and `k` clamp are
//!   [`blocked`](super::blocked)'s, unchanged. The backend therefore has
//!   the same [`Layout`] tag as `Blocked`, sets the same bits for the same
//!   inserts, and can load a serialized `Blocked` or `SimdBlocked` filter
//!   (and vice versa). It also has the same false-positive envelope: read
//!   the "FP envelope" section there before choosing it for a target below
//!   about 1e-4.
//! - The ordering argument is [`atomic`](super::atomic)'s: bits only go
//!   from 0 to 1 and a lookup may always answer "maybe", so no
//!   happens-before edge between threads is needed, only per-word
//!   atomicity. The concurrency caveat on
//!   [`Backend::set_item`]'s return value applies here too.
//!
//! Under the `loom` feature the atomics come from `loom`, as in `Atomic`.

use alloc::{boxed::Box, vec::Vec};

#[cfg(feature = "loom")]
use loom::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(feature = "loom"))]
use portable_atomic::{AtomicU64, Ordering};

use super::blocked::{
    block_index, effective_k, probe_word, BlockProbes, BLOCK_BITS, BLOCK_BIT_MASK, BLOCK_WORDS,
    PROBES_PER_WORD, PROBE_BITS,
};
use super::{Backend, Layout};

/// One 512-bit block of atomics, aligned so it occupies exactly one
/// 64-byte cache line (when `AtomicU64` is 8 bytes, which it is everywhere
/// except under `loom`).
///
/// Unlike [`Blocked`](super::blocked::Blocked)'s storage this is indexed
/// block-then-word and never viewed as a flat slice, so it needs no
/// `unsafe` and no layout assumption about `AtomicU64`.
#[repr(align(64))]
struct AtomicBlock([AtomicU64; BLOCK_WORDS]);

impl AtomicBlock {
    fn zeroed() -> Self {
        Self(core::array::from_fn(|_| AtomicU64::new(0)))
    }

    /// The word holding in-block bit `in_ix`.
    ///
    /// `in_ix < BLOCK_BITS`, so the index is below `BLOCK_WORDS`; masking
    /// states that in a form the compiler can see, and the bounds check
    /// disappears without `unsafe`.
    #[inline(always)]
    fn word(&self, in_ix: usize) -> &AtomicU64 {
        &self.0[(in_ix >> 6) & (BLOCK_WORDS - 1)]
    }
}

/// Atomic blocked Bloom backend. 512-bit blocks of `AtomicU64`, `Relaxed`
/// ordering, `Sync`.
pub struct AtomicBlocked {
    blocks: Box<[AtomicBlock]>,
    num_bits: usize,
}

impl AtomicBlocked {
    /// The block `hash` selects.
    #[inline(always)]
    fn block(&self, hash: u64) -> &AtomicBlock {
        let ix = block_index(hash, self.blocks.len());
        debug_assert!(ix < self.blocks.len());
        // SAFETY: `block_index` is a fastrange into `[0, len)`, and `len`
        // is never zero: both constructors produce at least one block.
        unsafe { self.blocks.get_unchecked(ix) }
    }

    fn words(&self) -> impl Iterator<Item = &AtomicU64> {
        self.blocks.iter().flat_map(|b| b.0.iter())
    }
}

impl core::fmt::Debug for AtomicBlocked {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // Words, not blocks, to match what the other backends print.
        f.debug_struct("AtomicBlocked")
            .field("bits", &DebugWords(self))
            .field("num_bits", &self.num_bits)
            .finish()
    }
}

struct DebugWords<'a>(&'a AtomicBlocked);

impl core::fmt::Debug for DebugWords<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list()
            .entries(self.0.words().map(|w| w.load(Ordering::Relaxed)))
            .finish()
    }
}

impl Clone for AtomicBlocked {
    fn clone(&self) -> Self {
        let blocks: Vec<AtomicBlock> = self
            .blocks
            .iter()
            .map(|b| {
                AtomicBlock(core::array::from_fn(|i| {
                    AtomicU64::new(b.0[i].load(Ordering::Relaxed))
                }))
            })
            .collect();
        Self {
            blocks: blocks.into_boxed_slice(),
            num_bits: self.num_bits,
        }
    }
}

impl Backend for AtomicBlocked {
    const LAYOUT: Layout = Layout::Blocked512;

    fn clamp_hashes(k: u32) -> u32 {
        effective_k(k)
    }

    fn with_capacity(num_bits: usize) -> Self {
        Self::try_with_capacity(num_bits).expect("AtomicBlocked::with_capacity")
    }

    fn try_with_capacity(num_bits: usize) -> Result<Self, crate::Error> {
        // Round up to whole blocks, floor at one: `block` relies on there
        // being at least one, for every construction path.
        let snapped = super::round_up_to(num_bits, BLOCK_BITS)?;
        let blocks = super::try_alloc_words(snapped / BLOCK_BITS, snapped, AtomicBlock::zeroed)?;
        Ok(Self {
            blocks: blocks.into_boxed_slice(),
            num_bits: snapped,
        })
    }

    #[inline]
    fn num_bits(&self) -> usize {
        self.num_bits
    }

    #[inline]
    fn set_item(&self, hash: u64, k: u32) -> bool {
        let block = self.block(hash);
        let mut probes = BlockProbes::new(hash);
        let mut all_set = true;
        // One `fetch_or` per probe, drawn from `BlockProbes`. A loop shaped
        // like `check_item`'s (one mixed word per group of probes) sets the
        // same bits but measured about 30% slower on a filter that fits in
        // cache.
        for _ in 0..effective_k(k) {
            let in_ix = probes.next_probe() as usize;
            let mask = 1u64 << (in_ix & 63);
            let prev = block.word(in_ix).fetch_or(mask, Ordering::Relaxed);
            all_set &= prev & mask != 0;
        }
        all_set
    }

    #[inline]
    fn check_item(&self, hash: u64, k: u32) -> bool {
        let block = self.block(hash);
        let mut remaining = effective_k(k);

        // Same grouping as `blocked::check_probes`: the probes drawn from
        // one mixed word are tested without branching, with the early exit
        // between groups. Every load is on the one line the block lives on.
        let mut round = 0u64;
        loop {
            let mut word = probe_word(hash, round);
            let n = remaining.min(PROBES_PER_WORD);
            let mut acc = 1u64;
            for _ in 0..n {
                let in_ix = (word & BLOCK_BIT_MASK) as usize;
                word >>= PROBE_BITS;
                let w = block.word(in_ix).load(Ordering::Relaxed);
                acc &= w >> (in_ix & 63);
            }
            if acc & 1 == 0 {
                return false;
            }
            remaining -= n;
            if remaining == 0 {
                return true;
            }
            round += 1;
        }
    }

    #[inline]
    fn prefetch(&self, hash: u64, _k: u32) {
        // Blocks are 64-byte aligned, so this is the one line every probe
        // for the item lands on.
        super::prefetch_line(self.block(hash));
    }

    /// Per block, as in [`super::blocked::estimate_false_pos`]: the flat
    /// formula underestimates a blocked layout.
    fn estimate_false_pos(&self, k: u32) -> f64 {
        let k = effective_k(k) as f64;
        let sum: f64 = self
            .blocks
            .iter()
            .map(|block| {
                let ones: u32 = block
                    .0
                    .iter()
                    .map(|w| w.load(Ordering::Relaxed).count_ones())
                    .sum();
                libm::pow(ones as f64 / BLOCK_BITS as f64, k)
            })
            .sum();
        sum / self.blocks.len() as f64
    }

    fn count_ones(&self) -> usize {
        self.words()
            .map(|w| w.load(Ordering::Relaxed).count_ones() as usize)
            .sum()
    }

    fn clear(&mut self) {
        // `&mut self` is unique access; a plain store is fine.
        for w in self.words() {
            w.store(0, Ordering::Relaxed);
        }
    }

    fn union_with(&mut self, other: &Self) {
        assert_eq!(self.num_bits, other.num_bits, "union_with: size mismatch");
        // `&mut self` is unique access, so load-then-store cannot lose a
        // concurrent insert into `self`. (`get_mut` would be tidier, but
        // loom's atomics do not offer it.)
        for (dst, src) in self.words().zip(other.words()) {
            let merged = dst.load(Ordering::Relaxed) | src.load(Ordering::Relaxed);
            dst.store(merged, Ordering::Relaxed);
        }
    }

    fn intersect_with(&mut self, other: &Self) {
        assert_eq!(
            self.num_bits, other.num_bits,
            "intersect_with: size mismatch"
        );
        for (dst, src) in self.words().zip(other.words()) {
            let merged = dst.load(Ordering::Relaxed) & src.load(Ordering::Relaxed);
            dst.store(merged, Ordering::Relaxed);
        }
    }

    #[cfg(feature = "serde")]
    fn snapshot_words(&self) -> Vec<u64> {
        self.words().map(|w| w.load(Ordering::Relaxed)).collect()
    }

    #[cfg(feature = "serde")]
    fn from_words(words: Vec<u64>) -> Option<Self> {
        // A whole, non-zero number of blocks, or `block` would index out
        // of bounds.
        if words.is_empty() || !words.len().is_multiple_of(BLOCK_WORDS) {
            return None;
        }
        let blocks: Vec<AtomicBlock> = words
            .as_chunks::<BLOCK_WORDS>()
            .0
            .iter()
            .map(|c| AtomicBlock(c.map(AtomicU64::new)))
            .collect();
        Some(Self {
            blocks: blocks.into_boxed_slice(),
            num_bits: words.len() * 64,
        })
    }
}

#[cfg(all(test, not(feature = "loom")))]
mod tests {
    use super::*;
    use crate::backend::blocked::Blocked;

    #[test]
    fn round_trip_single() {
        let b = AtomicBlocked::with_capacity(64 * 1024);
        assert!(!b.check_item(0xdead_beef, 7));
        assert!(!b.set_item(0xdead_beef, 7));
        assert!(b.check_item(0xdead_beef, 7));
    }

    #[test]
    fn second_insert_reports_already_set() {
        let b = AtomicBlocked::with_capacity(64 * 1024);
        b.set_item(0xdead_beef, 7);
        assert!(b.set_item(0xdead_beef, 7));
    }

    #[test]
    fn clear_zeroes() {
        let mut b = AtomicBlocked::with_capacity(64 * 1024);
        b.set_item(0xdead_beef, 7);
        b.clear();
        assert!(!b.check_item(0xdead_beef, 7));
        assert_eq!(b.count_ones(), 0);
    }

    #[test]
    fn num_bits_rounded_up_to_block() {
        // Zero blocks would make the unchecked block indexing read out of
        // bounds, so degenerate sizes must floor at one block.
        for requested in [0, 1, 64, 511, 512] {
            let b = AtomicBlocked::with_capacity(requested);
            assert_eq!(b.num_bits(), BLOCK_BITS, "requested {requested}");
            b.set_item(u64::MAX, 7);
            assert!(b.check_item(u64::MAX, 7));
        }
        assert_eq!(AtomicBlocked::with_capacity(513).num_bits(), 2 * BLOCK_BITS);
    }

    #[test]
    fn blocks_are_cache_line_aligned() {
        assert_eq!(core::mem::align_of::<AtomicBlock>(), 64);
        assert_eq!(core::mem::size_of::<AtomicBlock>(), 64);
        let b = AtomicBlocked::with_capacity(1 << 16);
        assert_eq!(b.blocks.as_ptr() as usize % 64, 0);
    }

    /// The defining property of this backend's layout: it is `Blocked`'s,
    /// bit for bit, for every `k` including the multi-round ones.
    #[test]
    fn sets_the_same_bits_as_blocked() {
        for k in [1u32, 6, 7, 8, 14, 15, 64, 200] {
            let atomic = AtomicBlocked::with_capacity(1 << 16);
            let plain = Blocked::with_capacity(1 << 16);
            for i in 0..500u64 {
                let h = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                assert_eq!(atomic.set_item(h, k), plain.set_item(h, k), "k {k} i {i}");
            }
            assert_eq!(atomic.count_ones(), plain.count_ones(), "k {k}");
            for i in 0..3_000u64 {
                let h = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                assert_eq!(
                    atomic.check_item(h, k),
                    plain.check_item(h, k),
                    "k {k} i {i}"
                );
            }
        }
    }

    #[test]
    fn atomic_blocked_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<AtomicBlocked>();
    }

    /// Smoke test, not a proof: the loom model in `tests/loom_atomic.rs`
    /// covers the interleavings.
    #[cfg(feature = "std")]
    #[test]
    fn concurrent_inserts_smoke() {
        use std::sync::Arc;
        use std::thread;

        // Small, so the four threads really do collide on blocks.
        let f = Arc::new(AtomicBlocked::with_capacity(64 * 1024));
        let hash = |t: u64, i: u64| (t * 1_000_000 + i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let handles: Vec<_> = (0..4u64)
            .map(|t| {
                let f = Arc::clone(&f);
                thread::spawn(move || {
                    for i in 0..1_000u64 {
                        f.set_item(hash(t, i), 7);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        for t in 0..4u64 {
            for i in 0..1_000u64 {
                assert!(f.check_item(hash(t, i), 7));
            }
        }
    }
}
