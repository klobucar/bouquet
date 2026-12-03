//! `fill_ratio` and `estimate_false_pos`, checked against measurement.
//!
//! The estimate is only useful if it predicts what `contains` does, so
//! every test here builds a filter, measures its real false-positive rate
//! on absent keys, and compares.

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

const SEED: u128 = 0x0123_4567_89ab_cdef_0123_4567_89ab_cdef;

/// Fraction of `queries` absent keys reported present.
fn measured_fp<B: Backend>(f: &Filter<B>, queries: u64) -> f64 {
    let hits = (0..queries).filter(|i| f.contains(&("absent", i))).count();
    hits as f64 / queries as f64
}

/// Insert `items` keys into a filter sized for `sized_for` at `fp`, then
/// require the estimate to be within `tolerance` (relative) of the
/// measured rate.
fn estimate_tracks_measurement<B: Backend>(fp: f64, sized_for: usize, items: u64, tolerance: f64) {
    let f = Filter::<B>::with_false_pos(fp)
        .seed(SEED)
        .expected_items(sized_for);
    f.insert_all((0..items).map(|i| ("present", i)));

    let estimate = f.estimate_false_pos();
    // Enough queries for at least ~2,000 expected hits, so sampling error
    // (about 2%) is well inside every tolerance used below.
    let queries = ((2_000.0 / estimate) as u64).clamp(200_000, 40_000_000);
    let measured = measured_fp(&f, queries);
    let ratio = estimate / measured;
    assert!(
        (1.0 - tolerance..=1.0 + tolerance).contains(&ratio),
        "fp {fp}, {items} items in a filter for {sized_for}: \
         estimated {estimate:.3e}, measured {measured:.3e} (ratio {ratio:.3})"
    );
}

/// At the design load, half full, and three times over.
fn at_several_loads<B: Backend>() {
    for (items, sized_for) in [(10_000, 10_000), (5_000, 10_000), (30_000, 10_000)] {
        estimate_tracks_measurement::<B>(0.01, sized_for, items, 0.10);
    }
}

#[test]
fn classical_estimate_tracks_measurement() {
    at_several_loads::<Classical>();
    estimate_tracks_measurement::<Classical>(1e-3, 10_000, 10_000, 0.15);
}

#[cfg(all(feature = "atomic", not(feature = "loom")))]
#[test]
fn atomic_estimate_tracks_measurement() {
    at_several_loads::<Atomic>();
}

/// The case the per-block computation exists for. At a 1e-4 target a
/// blocked filter delivers about 3× the classical rate; an estimate from
/// the whole-filter fill ratio would report the classical rate and be
/// wrong by that factor. 15% is far inside it.
#[cfg(feature = "blocked")]
#[test]
fn blocked_estimate_tracks_measurement() {
    at_several_loads::<Blocked>();
    estimate_tracks_measurement::<Blocked>(1e-3, 10_000, 10_000, 0.15);
    estimate_tracks_measurement::<Blocked>(1e-4, 10_000, 10_000, 0.15);

    // And the flat formula really is that wrong here, so the test above
    // is not passing by accident.
    let f = Filter::<Blocked>::with_false_pos(1e-4)
        .seed(SEED)
        .expected_items(10_000);
    f.insert_all((0..10_000u64).map(|i| ("present", i)));
    let flat_formula = f.fill_ratio().powi(f.num_hashes() as i32);
    assert!(
        f.estimate_false_pos() > 2.0 * flat_formula,
        "blocked {:.3e} vs flat formula {:.3e}",
        f.estimate_false_pos(),
        flat_formula
    );
}

/// `AtomicBlocked` sets the same bits as `Blocked`, so it must report the
/// same estimate; the flat default would be low by the blocked multiple.
#[cfg(all(feature = "atomic", feature = "blocked", not(feature = "loom")))]
#[test]
fn atomic_blocked_estimate_equals_blocked() {
    for n in [0u64, 1, 10_000, 50_000] {
        let plain = Filter::<Blocked>::with_false_pos(1e-4)
            .seed(SEED)
            .expected_items(10_000);
        let atomic = Filter::<AtomicBlocked>::with_false_pos(1e-4)
            .seed(SEED)
            .expected_items(10_000);
        plain.insert_all(0..n);
        atomic.insert_all(0..n);
        assert_eq!(
            plain.estimate_false_pos(),
            atomic.estimate_false_pos(),
            "n {n}"
        );
    }
}

#[cfg(feature = "simd")]
#[test]
fn simd_blocked_estimate_equals_blocked() {
    let build = |n: u64| {
        let (a, b) = (
            Filter::<Blocked>::with_false_pos(1e-3)
                .seed(SEED)
                .expected_items(10_000),
            Filter::<SimdBlocked>::with_false_pos(1e-3)
                .seed(SEED)
                .expected_items(10_000),
        );
        a.insert_all(0..n);
        b.insert_all(0..n);
        (a, b)
    };
    for n in [0, 1, 10_000, 50_000] {
        let (a, b) = build(n);
        assert_eq!(a.estimate_false_pos(), b.estimate_false_pos(), "n {n}");
        assert_eq!(a.fill_ratio(), b.fill_ratio(), "n {n}");
    }
}

fn endpoints<B: Backend>() {
    let mut f = Filter::<B>::with_num_bits(1 << 12).seed(SEED).hashes(4);
    assert_eq!(f.fill_ratio(), 0.0);
    assert_eq!(f.estimate_false_pos(), 0.0);

    f.insert("one item");
    let ratio = f.fill_ratio();
    assert!(ratio > 0.0 && ratio <= 4.0 / 4096.0, "{ratio}");
    let fp = f.estimate_false_pos();
    assert!(fp > 0.0 && fp < 1e-6, "{fp}");

    // Saturate it: far more items than bits.
    f.insert_all(0..200_000u64);
    assert!(f.is_saturated());
    assert_eq!(f.fill_ratio(), 1.0);
    assert_eq!(f.estimate_false_pos(), 1.0);

    f.clear();
    assert_eq!(f.fill_ratio(), 0.0);
    assert_eq!(f.estimate_false_pos(), 0.0);
}

/// Both numbers only ever rise as items go in.
fn monotonic<B: Backend>() {
    let f = Filter::<B>::with_false_pos(0.01)
        .seed(SEED)
        .expected_items(2_000);
    let (mut last_ratio, mut last_fp) = (0.0, 0.0);
    for round in 0..20u64 {
        f.insert_all((0..500).map(|i| (round, i)));
        let (ratio, fp) = (f.fill_ratio(), f.estimate_false_pos());
        assert!(ratio >= last_ratio && fp >= last_fp, "round {round}");
        assert!((0.0..=1.0).contains(&ratio) && (0.0..=1.0).contains(&fp));
        (last_ratio, last_fp) = (ratio, fp);
    }
    assert!(last_fp > 0.5, "{last_fp}");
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
    empty_saturated_cleared => endpoints,
    rises_with_inserts => monotonic,
}
