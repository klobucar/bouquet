//! `FastHasher` used as a filter's hasher.
//!
//! The hash function's own properties are unit-tested next to it. These
//! tests ask the question that matters to a user: does a filter built on
//! it hold its false-positive rate, on the key shapes real callers use?

// Uses `Filter::with_false_pos`, which is `std`-only.
#![cfg(all(feature = "classical", feature = "std"))]

use bouquet::math::expected_fp;
use bouquet::{Backend, Classical, FastHasher, Filter};

#[cfg(feature = "blocked")]
use bouquet::Blocked;

fn build<B: Backend>(fp: f64, items: usize) -> Filter<B, FastHasher> {
    Filter::<B>::with_false_pos(fp)
        .hasher(FastHasher::with_seed(0x5eed))
        .expected_items(items)
}

/// Insert `present`, query `absent`, return the fraction reported present.
fn measure<B, T>(f: &Filter<B, FastHasher>, present: &[T], absent: &[T]) -> f64
where
    B: Backend,
    T: core::hash::Hash,
{
    for item in present {
        f.insert(item);
    }
    for item in present {
        assert!(f.contains(item), "false negative");
    }
    let hits = absent.iter().filter(|item| f.contains(item)).count();
    hits as f64 / absent.len() as f64
}

/// Key shapes chosen to be hard for a multiply-based hash: all the
/// variation in the low bits, in the high bits, in one byte, or in a
/// common prefix.
fn integer_key_sets(n: u64, queries: u64) -> Vec<(&'static str, Vec<u64>, Vec<u64>)> {
    let split = |f: &dyn Fn(u64) -> u64| {
        (
            (0..n).map(f).collect::<Vec<_>>(),
            (n..n + queries).map(f).collect::<Vec<_>>(),
        )
    };
    let mut sets = Vec::new();
    let mut add = |name, f: &dyn Fn(u64) -> u64| {
        let (present, absent) = split(f);
        sets.push((name, present, absent));
    };
    add("sequential", &|i| i);
    add("multiples of 2^32", &|i| i << 32);
    // 2^40 leaves 24 bits of headroom, so the 210,000 keys stay distinct.
    add("multiples of 2^40", &|i| i << 40);
    add("multiples of 1000", &|i| i * 1_000);
    add("odd only", &|i| 2 * i + 1);
    add("descending from max", &|i| u64::MAX - i);
    sets
}

/// 200,000 absent queries at a 1% target is about 2,000 hits, a standard
/// error of 2.2%, so the 25% band around theory is noise-proof and still
/// far tighter than any real defect: a hash that loses entropy on one of
/// these key shapes misses by multiples, not percent.
fn rate_stays_near_theory<B: Backend>(allowed_multiple: f64) {
    let (n, queries, fp) = (10_000u64, 200_000u64, 0.01);
    for (name, present, absent) in integer_key_sets(n, queries) {
        let f = build::<B>(fp, n as usize);
        let theory = expected_fp(f.num_bits(), n as usize, f.num_hashes()).unwrap();
        let measured = measure(&f, &present, &absent);
        assert!(
            measured >= theory * 0.75 && measured <= theory * allowed_multiple,
            "{name}: measured {measured:.5}, theory {theory:.5}"
        );
    }
}

#[test]
fn classical_holds_its_rate_on_structured_integers() {
    rate_stays_near_theory::<Classical>(1.25);
}

/// Blocked filters run above the classical formula by design (about 1.2×
/// at this target with either hasher; see the backend docs), so the
/// ceiling is wider. The point is the same: no key shape may blow the rate
/// up.
#[cfg(feature = "blocked")]
#[test]
fn blocked_holds_its_rate_on_structured_integers() {
    rate_stays_near_theory::<Blocked>(1.5);
}

#[test]
fn holds_its_rate_on_strings_with_a_shared_prefix() {
    let (n, queries) = (10_000usize, 200_000usize);
    for prefix in [
        "",
        "user:",
        "https://example.com/a/rather/long/shared/path/",
    ] {
        let key = |i: usize| format!("{prefix}{i}");
        let present: Vec<String> = (0..n).map(key).collect();
        let absent: Vec<String> = (n..n + queries).map(key).collect();
        let f = build::<Classical>(0.01, n);
        let theory = expected_fp(f.num_bits(), n, f.num_hashes()).unwrap();
        let measured = measure(&f, &present, &absent);
        assert!(
            measured >= theory / 2.0 && measured <= theory * 2.0,
            "prefix {prefix:?}: measured {measured:.5}, theory {theory:.5}"
        );
    }
}

/// A tight target needs many more independent hash bits than a loose one;
/// a hash with too little entropy shows up here as a floor under the rate.
#[test]
fn reaches_a_tight_target() {
    let (n, queries) = (10_000u64, 2_000_000u64);
    let present: Vec<u64> = (0..n).collect();
    let absent: Vec<u64> = (n..n + queries).collect();
    let f = build::<Classical>(1e-4, n as usize);
    let measured = measure(&f, &present, &absent);
    // Theory is 1e-4, so about 200 hits are expected in 2M queries.
    assert!(
        (0.5e-4..=2e-4).contains(&measured),
        "measured {measured:.6}"
    );
}

#[test]
fn equal_seeds_make_compatible_filters() {
    let (mut a, b) = (
        build::<Classical>(0.01, 1_000),
        build::<Classical>(0.01, 1_000),
    );
    a.insert("left");
    b.insert("right");
    a.union_with(&b).unwrap();
    assert!(a.contains("left") && a.contains("right"));

    let other_seed = Filter::<Classical>::with_false_pos(0.01)
        .hasher(FastHasher::with_seed(1))
        .expected_items(1_000);
    assert!(!a.is_compatible(&other_seed));
    assert!(a.union_with(&other_seed).is_err());
}

#[cfg(feature = "serde")]
mod serde {
    use super::*;

    fn fixture() -> Filter<Classical, FastHasher> {
        let f = build::<Classical>(0.001, 5_000);
        for i in 0..1_000u32 {
            f.insert(&i);
        }
        f
    }

    fn check(g: &Filter<Classical, FastHasher>) {
        let f = fixture();
        assert_eq!(g.hasher(), f.hasher());
        for i in 0..1_000u32 {
            assert!(g.contains(&i), "missing {i}");
        }
        for i in 100_000u32..100_100 {
            assert_eq!(g.contains(&i), f.contains(&i), "diverged on {i}");
        }
    }

    #[test]
    fn json_round_trip() {
        let json = serde_json::to_string(&fixture()).unwrap();
        // The wire form is the seed alone; derived keys are rebuilt.
        assert!(json.contains(r#""hasher":{"seed":24301}"#), "{json}");
        check(&serde_json::from_str(&json).unwrap());
    }

    #[test]
    fn postcard_round_trip() {
        let bytes = postcard::to_allocvec(&fixture()).unwrap();
        check(&postcard::from_bytes(&bytes).unwrap());
    }

    /// A `DefaultHasher` blob must not load as a `FastHasher` filter: it
    /// would answer `false` for everything it holds.
    #[test]
    fn a_siphash_filter_does_not_load_as_a_fast_one() {
        let sip = Filter::<Classical>::with_false_pos(0.01)
            .seed(7)
            .expected_items(100);
        let json = serde_json::to_string(&sip).unwrap();
        assert!(serde_json::from_str::<Filter<Classical, FastHasher>>(&json).is_err());
    }
}
