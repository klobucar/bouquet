//! `bouquet::Atomic` insert / contains, single-threaded vs concurrent.
//!
//! Two questions this bench answers:
//!
//! 1. How much does the atomic backend cost on a single thread vs
//!    `Classical`? `fetch_or` should be only marginally slower than a plain
//!    OR, but the hot loop is the only thing that matters.
//! 2. Does concurrent insert scale? With four threads hammering the same
//!    filter, the locked-bus penalty should still beat a `Mutex<Classical>`.
//! 3. With the `blocked` feature: what does `AtomicBlocked` buy over
//!    `Atomic`, single-threaded and under four writers?

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::hint::black_box;

#[cfg(feature = "blocked")]
use bouquet::AtomicBlocked;
use bouquet::{Atomic, Backend, Classical, Filter};

const SIZES: &[(usize, &str)] = &[(10_000, "10K"), (100_000, "100K"), (1_000_000, "1M")];
const FP: f64 = 0.01;
const QUERIES_PER_ITER: u32 = 64;

fn make_atomic(n: usize) -> Filter<Atomic> {
    Filter::<Atomic>::with_false_pos(FP)
        .seed(0xfeed_face_cafe_babe)
        .expected_items(n)
}

#[cfg(feature = "blocked")]
fn make_atomic_blocked(n: usize) -> Filter<AtomicBlocked> {
    Filter::<AtomicBlocked>::with_false_pos(FP)
        .seed(0xfeed_face_cafe_babe)
        .expected_items(n)
}

fn make_classical(n: usize) -> Filter<Classical> {
    Filter::<Classical>::with_false_pos(FP)
        .seed(0xfeed_face_cafe_babe)
        .expected_items(n)
}

fn bench_single_threaded_insert(c: &mut Criterion) {
    let mut group = c.benchmark_group("st_insert");
    for &(n, name) in SIZES {
        group.throughput(Throughput::Elements(QUERIES_PER_ITER as u64));

        group.bench_with_input(BenchmarkId::new("atomic", name), &n, |b, &n| {
            let f = make_atomic(n);
            let mut counter: u64 = 0;
            b.iter(|| {
                for _ in 0..QUERIES_PER_ITER {
                    f.insert(black_box(&counter));
                    counter = counter.wrapping_add(1);
                }
            });
        });

        group.bench_with_input(BenchmarkId::new("classical", name), &n, |b, &n| {
            let f = make_classical(n);
            let mut counter: u64 = 0;
            b.iter(|| {
                for _ in 0..QUERIES_PER_ITER {
                    f.insert(black_box(&counter));
                    counter = counter.wrapping_add(1);
                }
            });
        });

        #[cfg(feature = "blocked")]
        group.bench_with_input(BenchmarkId::new("atomic_blocked", name), &n, |b, &n| {
            let f = make_atomic_blocked(n);
            let mut counter: u64 = 0;
            b.iter(|| {
                for _ in 0..QUERIES_PER_ITER {
                    f.insert(black_box(&counter));
                    counter = counter.wrapping_add(1);
                }
            });
        });
    }
    group.finish();
}

fn bench_single_threaded_contains(c: &mut Criterion) {
    let mut group = c.benchmark_group("st_contains");
    for &(n, name) in SIZES {
        group.throughput(Throughput::Elements(QUERIES_PER_ITER as u64));

        group.bench_with_input(BenchmarkId::new("atomic", name), &n, |b, &n| {
            let f = make_atomic(n);
            for i in 0..n as u64 {
                f.insert(&i);
            }
            let mut counter: u64 = 0;
            b.iter(|| {
                let mut hits = 0u32;
                for _ in 0..QUERIES_PER_ITER {
                    if f.contains(black_box(&(counter % n as u64))) {
                        hits += 1;
                    }
                    counter = counter.wrapping_add(1);
                }
                black_box(hits)
            });
        });

        group.bench_with_input(BenchmarkId::new("classical", name), &n, |b, &n| {
            let f = make_classical(n);
            for i in 0..n as u64 {
                f.insert(&i);
            }
            let mut counter: u64 = 0;
            b.iter(|| {
                let mut hits = 0u32;
                for _ in 0..QUERIES_PER_ITER {
                    if f.contains(black_box(&(counter % n as u64))) {
                        hits += 1;
                    }
                    counter = counter.wrapping_add(1);
                }
                black_box(hits)
            });
        });

        #[cfg(feature = "blocked")]
        group.bench_with_input(BenchmarkId::new("atomic_blocked", name), &n, |b, &n| {
            let f = make_atomic_blocked(n);
            for i in 0..n as u64 {
                f.insert(&i);
            }
            let mut counter: u64 = 0;
            b.iter(|| {
                let mut hits = 0u32;
                for _ in 0..QUERIES_PER_ITER {
                    if f.contains(black_box(&(counter % n as u64))) {
                        hits += 1;
                    }
                    counter = counter.wrapping_add(1);
                }
                black_box(hits)
            });
        });
    }
    group.finish();
}

/// Concurrent insert: four threads pushing into the same `&Filter`.
/// Bench measures wall-clock to insert a fixed number of items per thread.
///
/// Threads are spawned once per criterion sample, not once per iteration:
/// spawning and joining four threads costs a sizeable fraction of the
/// ~100 µs of insert work in one iteration, so timing it would mostly
/// measure `thread::spawn`. Each sample lines the workers up on a barrier,
/// starts the clock when they are released, and stops it when the last one
/// has run all `iters` rounds. Every round inserts fresh keys into the one
/// filter; the atomic backends store unconditionally, so the cost per
/// insert does not depend on how full the filter is.
///
/// Two sizes, because the two layouts differ most where it hurts: a 1M
/// filter (1.2 MiB) mostly fits in cache, a 100M one (114 MiB) does not,
/// and there a flat insert touches `k` lines where a blocked one touches
/// one.
fn bench_concurrent_insert(c: &mut Criterion) {
    const PER_THREAD: u64 = 10_000;
    const THREADS: u64 = 4;

    fn run<B: Backend + Sync>(f: &Filter<B>, iters: u64) -> std::time::Duration {
        use std::sync::Barrier;
        use std::thread;
        use std::time::Instant;

        // Workers plus this thread, which starts the clock.
        let start = Barrier::new(THREADS as usize + 1);
        // `scope` joins every worker before it returns, so `elapsed`
        // below covers the last insert.
        let t0 = thread::scope(|s| {
            for t in 0..THREADS {
                let start = &start;
                s.spawn(move || {
                    start.wait();
                    for round in 0..iters {
                        let base = (t << 40) + round * PER_THREAD;
                        for i in 0..PER_THREAD {
                            f.insert(&(base + i));
                        }
                    }
                });
            }
            start.wait();
            Instant::now()
        });
        t0.elapsed()
    }

    let mut group = c.benchmark_group("concurrent_insert_4t");
    group.throughput(Throughput::Elements(PER_THREAD * THREADS));

    for &(n, name) in &[(1_000_000usize, "1M"), (100_000_000, "100M")] {
        group.bench_with_input(BenchmarkId::new("atomic", name), &n, |b, &n| {
            let f = make_atomic(n);
            b.iter_custom(|iters| run(&f, iters));
        });

        #[cfg(feature = "blocked")]
        group.bench_with_input(BenchmarkId::new("atomic_blocked", name), &n, |b, &n| {
            let f = make_atomic_blocked(n);
            b.iter_custom(|iters| run(&f, iters));
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_single_threaded_insert,
    bench_single_threaded_contains,
    bench_concurrent_insert
);
criterion_main!(benches);
