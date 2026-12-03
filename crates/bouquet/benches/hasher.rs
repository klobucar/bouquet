//! What the hasher costs: `DefaultHasher` (SipHash-1-3) against
//! `FastHasher`, with `foldhash` as the outside reference for a fast
//! non-cryptographic hash.
//!
//! Two views. `hash` times the hash function alone. `filter` times whole
//! `insert` / `contains` calls on a filter that fits in L1, where hashing
//! is the largest single cost and so the choice of hasher shows most.

use core::hash::BuildHasher;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::hint::black_box;

use bouquet::{Classical, DefaultHasher, FastHasher, Filter};

const OPS_PER_ITER: u64 = 64;
const SEED: u64 = 0xfeed_face_cafe_babe;

fn bench_hash<S: BuildHasher>(c: &mut Criterion, name: &str, hasher: S) {
    let mut group = c.benchmark_group("hash");
    group.throughput(Throughput::Elements(OPS_PER_ITER));

    group.bench_function(BenchmarkId::new(name, "u64"), |b| {
        let mut counter = 0u64;
        b.iter(|| {
            let mut acc = 0u64;
            for _ in 0..OPS_PER_ITER {
                acc ^= hasher.hash_one(black_box(counter));
                counter = counter.wrapping_add(1);
            }
            acc
        });
    });

    for len in [8usize, 16, 64, 256] {
        // Distinct strings, so the hasher cannot be specialised to one.
        let keys: Vec<String> = (0..OPS_PER_ITER)
            .map(|i| format!("{i:0len$}", len = len))
            .collect();
        group.bench_function(BenchmarkId::new(name, format!("str{len}")), |b| {
            b.iter(|| {
                let mut acc = 0u64;
                for key in &keys {
                    acc ^= hasher.hash_one(black_box(key.as_str()));
                }
                acc
            });
        });
    }
    group.finish();
}

fn bench_filter<S: BuildHasher + Clone>(c: &mut Criterion, name: &str, hasher: S) {
    let n = 10_000usize;
    let make = || {
        Filter::<Classical>::with_false_pos(0.01)
            .hasher(hasher.clone())
            .expected_items(n)
    };

    let mut group = c.benchmark_group("filter");
    group.throughput(Throughput::Elements(OPS_PER_ITER));

    group.bench_function(BenchmarkId::new(name, "insert_u64"), |b| {
        let f = make();
        let mut counter = 0u64;
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                f.insert(black_box(&counter));
                counter = counter.wrapping_add(1);
            }
        });
    });

    group.bench_function(BenchmarkId::new(name, "contains_u64"), |b| {
        let f = make();
        for i in 0..n as u64 {
            f.insert(&i);
        }
        let mut counter = 0u64;
        b.iter(|| {
            let mut hits = 0u32;
            for _ in 0..OPS_PER_ITER {
                hits += u32::from(f.contains(black_box(&(counter % n as u64))));
                counter = counter.wrapping_add(1);
            }
            hits
        });
    });
    group.finish();
}

fn bench(c: &mut Criterion) {
    let fold = foldhash::fast::FixedState::with_seed(SEED);
    bench_hash(
        c,
        "default_siphash13",
        DefaultHasher::with_seed(SEED as u128),
    );
    bench_hash(c, "fast", FastHasher::with_seed(SEED));
    bench_hash(c, "foldhash", fold.clone());
    bench_filter(
        c,
        "default_siphash13",
        DefaultHasher::with_seed(SEED as u128),
    );
    bench_filter(c, "fast", FastHasher::with_seed(SEED));
    bench_filter(c, "foldhash", fold);
}

criterion_group!(benches, bench);
criterion_main!(benches);
