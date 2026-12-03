//! Batch entry points (`insert_all`, `contains_many`) against the same work
//! done one item at a time.
//!
//! The batch calls hash a window of items and prefetch for all of them
//! before probing any. That should be free on a filter that fits in cache
//! and a large win on one that does not, which is what the size sweep is
//! for: 10K items is ~12 KiB of filter, 100M is ~114 MiB.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::hint::black_box;

use bouquet::{Backend, Blocked, Classical, Filter};

const SIZES: &[(usize, &str)] = &[(10_000, "10K"), (1_000_000, "1M"), (100_000_000, "100M")];
const FP: f64 = 0.01;
const ITEMS_PER_ITER: u64 = 1024;

fn make<B: Backend>(n: usize) -> Filter<B> {
    Filter::<B>::with_false_pos(FP)
        .seed(0xfeed_face_cafe_babe)
        .expected_items(n)
}

/// Present keys in an order that does not walk the filter sequentially.
fn keys(start: u64, n: usize) -> impl Iterator<Item = u64> {
    (start..start + ITEMS_PER_ITER).map(move |i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) % n as u64)
}

fn bench_backend<B: Backend>(c: &mut Criterion, backend: &str) {
    for &(n, size) in SIZES {
        let f = make::<B>(n);
        f.insert_all(0..n as u64);

        let mut group = c.benchmark_group(format!("contains_present/{backend}"));
        group.throughput(Throughput::Elements(ITEMS_PER_ITER));
        group.bench_function(BenchmarkId::new("loop", size), |b| {
            let mut start = 0u64;
            b.iter(|| {
                start += ITEMS_PER_ITER;
                black_box(keys(start, n).filter(|k| f.contains(k)).count())
            });
        });
        group.bench_function(BenchmarkId::new("contains_many", size), |b| {
            let mut start = 0u64;
            b.iter(|| {
                start += ITEMS_PER_ITER;
                black_box(f.contains_many(keys(start, n)).filter(|&hit| hit).count())
            });
        });
        group.finish();

        let mut group = c.benchmark_group(format!("contains_absent/{backend}"));
        group.throughput(Throughput::Elements(ITEMS_PER_ITER));
        let absent = |start: u64| keys(start, n).map(|k| k | (1 << 62));
        group.bench_function(BenchmarkId::new("loop", size), |b| {
            let mut start = 0u64;
            b.iter(|| {
                start += ITEMS_PER_ITER;
                black_box(absent(start).filter(|k| f.contains(k)).count())
            });
        });
        group.bench_function(BenchmarkId::new("contains_many", size), |b| {
            let mut start = 0u64;
            b.iter(|| {
                start += ITEMS_PER_ITER;
                black_box(f.contains_many(absent(start)).filter(|&hit| hit).count())
            });
        });
        group.finish();

        // Inserts go into the already-full filter: `insert` stores
        // unconditionally, so the cost does not depend on its contents.
        let mut group = c.benchmark_group(format!("insert/{backend}"));
        group.throughput(Throughput::Elements(ITEMS_PER_ITER));
        group.bench_function(BenchmarkId::new("loop", size), |b| {
            let mut start = 0u64;
            b.iter(|| {
                start += ITEMS_PER_ITER;
                black_box(keys(start, n).filter(|k| f.insert(k)).count())
            });
        });
        group.bench_function(BenchmarkId::new("insert_all", size), |b| {
            let mut start = 0u64;
            b.iter(|| {
                start += ITEMS_PER_ITER;
                black_box(f.insert_all(keys(start, n)))
            });
        });
        group.finish();
    }
}

fn bench(c: &mut Criterion) {
    bench_backend::<Classical>(c, "classical");
    bench_backend::<Blocked>(c, "blocked");
}

criterion_group!(benches, bench);
criterion_main!(benches);
