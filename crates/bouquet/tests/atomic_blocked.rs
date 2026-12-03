//! `AtomicBlocked` through the `Filter` API: it must behave as `Blocked`
//! that happens to be `Sync`.

// Uses `Filter::with_false_pos`, which is `std`-only. Not built under
// `loom`, whose atomics panic outside a `loom::model`.
#![cfg(all(
    feature = "atomic",
    feature = "blocked",
    feature = "std",
    not(feature = "loom")
))]

use bouquet::{AtomicBlocked, AtomicBlockedFilter, Blocked, Filter};

const SEED: u128 = 0xabcd_ef01_2345_6789_abcd_ef01_2345_6789;

/// Same derivation, same seed, same size: the two backends must agree on
/// every answer, false positives included, not just statistically. This is
/// what carries `Blocked`'s measured false-positive envelope over.
#[test]
fn answers_exactly_like_blocked() {
    for fp in [1e-2, 1e-3, 1e-4] {
        let atomic = Filter::<AtomicBlocked>::with_false_pos(fp)
            .seed(SEED)
            .expected_items(10_000);
        let plain = Filter::<Blocked>::with_false_pos(fp)
            .seed(SEED)
            .expected_items(10_000);
        assert_eq!(atomic.num_bits(), plain.num_bits());
        assert_eq!(atomic.num_hashes(), plain.num_hashes());
        for i in 0..10_000u64 {
            assert_eq!(atomic.insert(&i), plain.insert(&i), "insert {i}");
        }
        assert_eq!(atomic.estimate_count(), plain.estimate_count());
        let mut false_positives = 0;
        for i in 10_000..210_000u64 {
            let hit = atomic.contains(&i);
            assert_eq!(hit, plain.contains(&i), "fp {fp} query {i}");
            false_positives += usize::from(hit);
        }
        // Guard against the comparison passing vacuously on all-false.
        if fp == 1e-2 {
            assert!(false_positives > 1_000, "{false_positives}");
        }
    }
}

/// `k` is clamped like the other blocked backends, and `num_hashes`
/// reports the clamped value.
#[test]
fn clamps_k_to_the_block_limit() {
    let f = Filter::<AtomicBlocked>::with_num_bits(1 << 16).hashes(500);
    assert_eq!(f.num_hashes(), bouquet::backend::blocked::MAX_BLOCK_HASHES);
    f.insert("x");
    assert!(f.contains("x"));
}

/// Many threads, few blocks: every block is written by every thread, so
/// lost updates would show up as missing items.
#[test]
fn concurrent_inserts_lose_nothing() {
    const THREADS: u64 = 8;
    const PER_THREAD: u64 = 5_000;

    // 16 blocks. Far too small for 40,000 items to be distinguishable,
    // but membership of what was inserted must still hold.
    let small = AtomicBlockedFilter::with_num_bits(16 * 512)
        .seed(SEED)
        .hashes(7);
    let sized = AtomicBlockedFilter::with_false_pos(0.01)
        .seed(SEED)
        .expected_items((THREADS * PER_THREAD) as usize);

    std::thread::scope(|s| {
        for t in 0..THREADS {
            let (small, sized) = (&small, &sized);
            s.spawn(move || {
                for i in 0..PER_THREAD {
                    let key = (t << 32) | i;
                    small.insert(&key);
                    sized.insert(&key);
                }
            });
        }
    });

    for t in 0..THREADS {
        for i in 0..PER_THREAD {
            let key = (t << 32) | i;
            assert!(
                small.contains(&key) && sized.contains(&key),
                "lost {key:#x}"
            );
        }
    }

    // The concurrently built filter holds exactly the bits a sequential
    // build produces: `fetch_or` loses nothing and invents nothing.
    let sequential = Filter::<Blocked>::with_false_pos(0.01)
        .seed(SEED)
        .expected_items((THREADS * PER_THREAD) as usize);
    for t in 0..THREADS {
        sequential.insert_all((0..PER_THREAD).map(|i| (t << 32) | i));
    }
    assert_eq!(sized.estimate_count(), sequential.estimate_count());
}

#[cfg(feature = "serde")]
mod serde {
    use super::*;
    use bouquet::Classical;

    fn filled<B: bouquet::Backend>() -> Filter<B> {
        let f = Filter::<B>::with_false_pos(0.001)
            .seed(SEED)
            .expected_items(2_000);
        f.insert_all(0..500u32);
        f
    }

    fn holds_the_fixture<B: bouquet::Backend>(f: &Filter<B>) {
        let reference = filled::<Blocked>();
        assert_eq!(f.num_bits(), reference.num_bits());
        assert_eq!(f.num_hashes(), reference.num_hashes());
        for i in 0..500u32 {
            assert!(f.contains(&i), "missing {i}");
        }
        for i in 100_000..100_500u32 {
            assert_eq!(f.contains(&i), reference.contains(&i), "diverged on {i}");
        }
    }

    #[test]
    fn round_trips_through_json_and_postcard() {
        let f = filled::<AtomicBlocked>();
        let json = serde_json::to_string(&f).unwrap();
        holds_the_fixture(&serde_json::from_str::<Filter<AtomicBlocked>>(&json).unwrap());
        let bytes = postcard::to_allocvec(&f).unwrap();
        holds_the_fixture(&postcard::from_bytes::<Filter<AtomicBlocked>>(&bytes).unwrap());
    }

    /// One layout, three backends: a filter built single-threaded can be
    /// loaded for concurrent use, and the reverse.
    #[test]
    fn interchanges_with_blocked() {
        let from_plain = serde_json::to_string(&filled::<Blocked>()).unwrap();
        holds_the_fixture(&serde_json::from_str::<Filter<AtomicBlocked>>(&from_plain).unwrap());

        let from_atomic = serde_json::to_string(&filled::<AtomicBlocked>()).unwrap();
        assert_eq!(from_atomic, from_plain, "same bits, same wire form");
        holds_the_fixture(&serde_json::from_str::<Filter<Blocked>>(&from_atomic).unwrap());
    }

    #[test]
    fn rejects_a_flat_filter() {
        let flat = serde_json::to_string(&filled::<Classical>()).unwrap();
        let err = serde_json::from_str::<Filter<AtomicBlocked>>(&flat).unwrap_err();
        assert!(err.to_string().contains("layout"), "{err}");
    }

    /// A word count that is not a whole number of blocks would make block
    /// indexing read out of bounds; it must be refused, not loaded.
    #[test]
    fn rejects_a_partial_block() {
        let mut v: serde_json::Value = serde_json::to_value(filled::<AtomicBlocked>()).unwrap();
        let bits = v["bits"].as_array_mut().unwrap();
        bits.truncate(bits.len() - 3);
        let words = bits.len();
        v["num_bits"] = (words * 64).into();
        let err = serde_json::from_value::<Filter<AtomicBlocked>>(v).unwrap_err();
        assert!(
            err.to_string().contains("not valid for this backend"),
            "{err}"
        );
    }
}
