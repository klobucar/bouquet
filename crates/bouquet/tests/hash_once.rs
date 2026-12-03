//! `hash_of` / `insert_hash` / `contains_hash`, on every backend.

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

/// The hashed entry points must be the keyed ones with the hashing lifted
/// out: same bits set, same answers, same return values.
fn hashed_calls_match_keyed_calls<B: Backend>() {
    let (keyed, hashed) = (build::<B>(), build::<B>());
    for i in 0..1_000u64 {
        let h = hashed.hash_of(&i);
        assert_eq!(keyed.insert(&i), hashed.insert_hash(h), "insert {i}");
    }
    // Re-inserting reports "already present" through both paths.
    assert!(keyed.insert(&7u64));
    assert!(hashed.insert_hash(hashed.hash_of(&7u64)));

    assert_eq!(keyed.estimate_count(), hashed.estimate_count());
    for i in 0..3_000u64 {
        let h = keyed.hash_of(&i);
        assert_eq!(keyed.contains(&i), keyed.contains_hash(h), "contains {i}");
        // Either filter's hash works on the other: the hashers are equal.
        assert_eq!(keyed.contains(&i), hashed.contains_hash(h), "cross {i}");
    }
}

/// `hash_of` is a pure function of the hasher: it does not depend on the
/// filter's size or contents, and it does not modify the filter.
fn hash_of_depends_only_on_the_hasher<B: Backend>() {
    let small = build::<B>();
    let large = Filter::<B>::with_false_pos(0.001)
        .seed(SEED)
        .expected_items(50_000);
    let other_seed = Filter::<B>::with_false_pos(0.01)
        .seed(SEED + 1)
        .expected_items(4_000);

    assert_eq!(small.hash_of("item"), large.hash_of("item"));
    assert_ne!(small.hash_of("item"), other_seed.hash_of("item"));

    small.insert("something else");
    assert_eq!(small.hash_of("item"), large.hash_of("item"));
    assert!(!large.contains("item"));
    assert_eq!(large.estimate_count(), 0);
}

/// Hashes are plain data: a batch can be hashed up front and replayed.
fn hashes_can_be_stored_and_replayed<B: Backend>() {
    let f = build::<B>();
    let hashes: Vec<u64> = (0..500u64).map(|i| f.hash_of(&i)).collect();
    for &h in &hashes {
        f.insert_hash(h);
    }
    for i in 0..500u64 {
        assert!(f.contains(&i), "missing {i}");
    }
    assert!(hashes.iter().all(|&h| f.contains_hash(h)));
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
    hashed_matches_keyed => hashed_calls_match_keyed_calls,
    hash_of_is_pure => hash_of_depends_only_on_the_hasher,
    replay => hashes_can_be_stored_and_replayed,
}
