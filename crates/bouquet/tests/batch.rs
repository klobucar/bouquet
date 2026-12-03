//! `contains_many` and the batched `insert_all`, on every backend.
//!
//! Both are defined as "what the one-item call would do, in order", so
//! every test here compares against exactly that.

// Uses `Filter::with_false_pos`, which is `std`-only.
#![cfg(all(feature = "classical", feature = "std"))]

use bouquet::{Backend, Classical, Filter};

#[cfg(all(feature = "atomic", not(feature = "loom")))]
use bouquet::Atomic;
#[cfg(all(feature = "atomic", feature = "blocked", not(feature = "loom")))]
use bouquet::AtomicBlocked;
#[cfg(feature = "blocked")]
use bouquet::Blocked;
#[cfg(feature = "simd")]
use bouquet::SimdBlocked;

const SEED: u128 = 0xfeed_face_cafe_babe;

fn build<B: Backend>() -> Filter<B> {
    Filter::<B>::with_false_pos(0.01)
        .seed(SEED)
        .expected_items(4_000)
}

/// Lengths around the internal window size, where an off-by-one in the
/// refill logic would drop, repeat, or reorder answers.
const LENGTHS: &[u64] = &[0, 1, 2, 31, 32, 33, 63, 64, 65, 100, 1_000];

fn contains_many_matches_contains<B: Backend>() {
    let f = build::<B>();
    // Every third key present, so answers are a mix that an all-true or
    // all-false bug cannot fake.
    f.insert_all((0..2_000u64).filter(|i| i % 3 == 0));

    for &len in LENGTHS {
        let batched: Vec<bool> = f.contains_many(0..len).collect();
        let single: Vec<bool> = (0..len).map(|i| f.contains(&i)).collect();
        assert_eq!(batched, single, "len {len}");
    }
    // Borrowed items hash like owned ones.
    let keys: Vec<u64> = (0..100).collect();
    let by_ref: Vec<bool> = f.contains_many(&keys).collect();
    let by_val: Vec<bool> = f.contains_many(keys.iter().copied()).collect();
    assert_eq!(by_ref, by_val);
}

fn insert_all_matches_insert<B: Backend>() {
    for &len in LENGTHS {
        let (batched, single) = (build::<B>(), build::<B>());
        // Each key twice in a row, and the whole range twice: duplicates
        // both inside one window and across windows.
        let keys = || (0..len).chain(0..len).flat_map(|i| [i, i]);
        let dup_batched = batched.insert_all(keys());
        let dup_single = keys().filter(|k| single.insert(k)).count();
        assert_eq!(dup_batched, dup_single, "len {len}");
        assert!(dup_batched >= 3 * len as usize, "len {len}");
        assert_eq!(batched.estimate_count(), single.estimate_count());
        assert!(batched.contains_many(0..len).all(|hit| hit), "len {len}");
    }
}

fn contains_many_is_a_well_behaved_iterator<B: Backend>() {
    let f = build::<B>();
    f.insert_all(0..50u64);

    let mut it = f.contains_many(0..100u64);
    assert_eq!(it.size_hint(), (100, Some(100)));
    assert_eq!(it.next(), Some(true));
    // One answer consumed; the rest are split between the buffer and the
    // source, and the hint must count both.
    assert_eq!(it.size_hint(), (99, Some(99)));
    assert_eq!(it.by_ref().count(), 99);
    // Exhausted stays exhausted.
    assert_eq!(it.next(), None);
    assert_eq!(it.next(), None);
    assert_eq!(it.size_hint(), (0, Some(0)));

    // It reads ahead, but never more than it documents.
    let mut pulled = 0usize;
    {
        let mut it = f.contains_many((0..1_000u64).inspect(|_| pulled += 1));
        it.next();
    }
    assert!((1..=32).contains(&pulled), "pulled {pulled} items ahead");
}

/// The flat backends only prefetch above a size threshold; go over it so
/// that path runs. 2^26 bits is 8 MiB.
fn large_filter_takes_the_prefetch_path<B: Backend>() {
    let f = Filter::<B>::with_num_bits(1 << 26).seed(SEED).hashes(7);
    assert_eq!(f.insert_all(0..5_000u64), 0);
    assert!(f.contains_many(0..5_000u64).all(|hit| hit));
    let stray = f.contains_many(1_000_000..1_005_000u64).filter(|&h| h);
    assert_eq!(stray.count(), 0);
}

macro_rules! for_each_backend {
    ($($name:ident => $check:ident),* $(,)?) => {$(
        #[test]
        fn $name() {
            $check::<Classical>();
            #[cfg(all(feature = "atomic", not(feature = "loom")))]
            $check::<Atomic>();
            #[cfg(feature = "blocked")]
            $check::<Blocked>();
            #[cfg(feature = "simd")]
            $check::<SimdBlocked>();
            #[cfg(all(feature = "atomic", feature = "blocked", not(feature = "loom")))]
            $check::<AtomicBlocked>();
        }
    )*};
}

for_each_backend! {
    contains_many => contains_many_matches_contains,
    insert_all => insert_all_matches_insert,
    iterator_contract => contains_many_is_a_well_behaved_iterator,
    large_filter => large_filter_takes_the_prefetch_path,
}
