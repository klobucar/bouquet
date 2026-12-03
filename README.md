<h1 align="center">
  <img src="https://raw.githubusercontent.com/klobucar/bouquet/main/assets/readme-banner.webp" alt="Bouquet — Bloom filters for Rust &amp; Python" width="900">
</h1>

<p align="center">
  <a href="https://crates.io/crates/bouquet"><img src="https://img.shields.io/crates/v/bouquet.svg?logo=rust" alt="crates.io"></a>
  <a href="https://pypi.org/project/bouquet-bloom/"><img src="https://img.shields.io/pypi/v/bouquet-bloom?logo=pypi" alt="PyPI version"></a>
  <a href="https://docs.rs/bouquet"><img src="https://img.shields.io/docsrs/bouquet?logo=docs.rs" alt="docs.rs"></a>
  <a href="https://github.com/klobucar/bouquet/actions/workflows/ci.yml"><img src="https://github.com/klobucar/bouquet/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/klobucar/bouquet/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT licensed"></a>
  <img src="https://img.shields.io/badge/MSRV-1.95-blue.svg" alt="MSRV 1.95">
</p>

Bouquet is a Bloom filter library for Rust and Python. Use the default flat
filter for general-purpose membership checks, an atomic filter for shared
access across threads, or a blocked layout for cache locality.

## Quickstart

### Rust

```sh
cargo add bouquet
```

```rust
use bouquet::ClassicalFilter;

let filter = ClassicalFilter::with_false_pos(0.001).expected_items(10_000);
filter.insert(&"hello");
assert!(filter.contains(&"hello"));
```

The builder takes a target false-positive rate and an expected item count.
To set the size and hash count directly, use
`ClassicalFilter::with_num_bits(1 << 20).hashes(7)`. You can also pass a
custom `BuildHasher` with `.hasher(...)`.

### Python

Install `bouquet-bloom` for CPython 3.12 or later and import it as `bouquet`.

```sh
python -m pip install bouquet-bloom
```

```python
from bouquet import ClassicalFilter

bloom = ClassicalFilter.from_false_pos(0.001, 10_000)
bloom.insert("hello")
assert "hello" in bloom
assert b"hello" in bloom
```

The bindings expose `ClassicalFilter`, `AtomicFilter`, and `BlockedFilter`.
Filters accept strings and bytes-like objects and encode strings as UTF-8.
Every class has `insert_many` and `contains_many` for batches,
`union_with` and `intersect_with` for combining filters built with the
same seed, and `to_bytes` / `from_bytes` for saving and loading.
`AtomicFilter` can be shared across Python threads and releases the GIL
during the batch calls.
See the [Python bindings guide](https://github.com/klobucar/bouquet/blob/main/bouquet-py/README.md) for API details
and source builds.

## When to use a Bloom filter

A Bloom filter uses hashes to map each item to positions in a fixed-size
bit array. An unset bit rules out membership. If all the bits are set,
the item may be present.

Use a filter to avoid an expensive lookup when the item is definitely
absent, such as skipping a disk read for a missing key or bypassing a
database lookup for a new event ID. If the filter reports a possible
duplicate, check the authoritative store before discarding the event.

Memory depends on the expected item count and target false-positive rate.
A flat filter sized for 10 million items at a 1% target uses about 12 MB,
regardless of the size of each item. Inserting more items than planned
increases the false-positive rate. Bloom filters suit insertion and
membership checks. Use an exact set when you need exact membership,
individual deletions, or iteration over items.

## Rust backends

Each backend implements the same [`Filter<B, S>`](https://docs.rs/bouquet/latest/bouquet/struct.Filter.html)
API. The backend is chosen at compile time through Cargo features, and
Rust specializes the probe loop for that backend.

| Filter | Cargo feature | Shared across threads | Layout |
|--------|---------------|-----------------------|--------|
| `ClassicalFilter` | `classical` (default) | No | Flat bit array with the lowest measured false-positive rates. |
| `AtomicFilter` | `atomic` | Yes | Flat bit array with atomic updates. |
| `BlockedFilter` | `blocked` | No | 512-bit blocks for cache locality. |
| `AtomicBlockedFilter` | `atomic` + `blocked` | Yes | The blocked layout with atomic updates: one cache line per operation, shared across threads. |
| `SimdBlockedFilter` | `simd` | No | The blocked layout with an AVX2 kernel on x86_64 when enabled; the same code as `Blocked` elsewhere. |

Every backend supports `insert(&self)`. `AtomicFilter` and
`AtomicBlockedFilter` also implement `Sync`, so threads can share a
reference to one filter.

Between the two concurrent backends, `AtomicBlockedFilter` is the faster
one when several threads insert at once, because each insert writes one
cache line instead of `k`. With four threads inserting (Linux aarch64, 1%
target) it took 5 to 7 ns per insert against 14 to 20 ns for
`AtomicFilter` on a 1.2 MiB filter, and 15 to 16 ns against 23 to 25 ns on
a 114 MiB one. On one thread its inserts are about 10% slower and its
lookups about 15% faster. It pays for the locality with the blocked
layout's higher false-positive rate, described next, and it reads and
writes the same serialized form as `BlockedFilter`.

### The blocked backends trade accuracy for locality

Each item probes a single 512-bit block. More heavily occupied blocks
produce more false positives, and the gap between the measured and target
rates grows as the target tightens.

| Target false-positive rate | `Classical` measured | `Blocked` measured | `Blocked` vs. target |
|----------------------------|----------------------|--------------------|----------------------|
| 1e-2      | 9.98e-3             | 1.16e-2            | 1.2×  |
| 1e-3      | 9.84e-4             | 1.56e-3            | 1.6×  |
| 1e-4      | 9.66e-5             | 2.92e-4            | 3.0×  |
| 1e-5      | 1.18e-5             | 6.64e-5            | 6.8×  |
| 1e-6      | 2.00e-6             | 1.40e-5            | 14.1× |

The measurements used 10,000 inserted items and 5 million absent queries
per configuration. For targets below roughly `1e-4`, prefer `Classical`
or size the blocked filter more conservatively and measure the resulting rate.

`Blocked` and `SimdBlocked` cap the number of probes per item at 64.
`Filter::num_hashes()` reports the actual number of probes.

`SimdBlocked` selects its SIMD path at compile time. On x86_64, build with
`RUSTFLAGS="-C target-cpu=native"` on an AVX2-capable machine, or use
`RUSTFLAGS="-C target-feature=+avx2"` to target AVX2 explicitly. Every other
build, aarch64 included, runs the same scalar loops as `Blocked`: a NEON
kernel was measured slower than those loops at every size, so there is no
reason to pick `SimdBlocked` over `Blocked` off x86_64.

On aarch64 Linux, `Atomic` inserts call an out-of-line helper for every
probe unless the build enables LSE atomics, because Rust's default target
does not assume them. Building with `RUSTFLAGS="-C target-feature=+lse"`
(or `-C target-cpu=native` on any ARMv8.1+ CPU) inlines them, which made
single-threaded `Atomic` inserts 4 to 6% faster in our measurements. Apple
silicon targets already enable LSE.

## Feature matrix

| Feature       | Default | Effect                                                              |
|---------------|---------|---------------------------------------------------------------------|
| `std`         | yes     | Enables builders that seed `DefaultHasher` from the OS RNG.          |
| `classical`   | yes     | Compiles in the `Classical` backend.                                |
| `atomic`      | no      | Compiles in the `Atomic` backend (pulls in `portable-atomic`).      |
| `blocked`     | no      | Compiles in the `Blocked` backend.                                  |
| `simd`        | no      | Compiles in `SimdBlocked` (implies `blocked`).                      |
| `serde`       | no      | Validating `Serialize`/`Deserialize` for `Filter`.                  |
| `loom`        | no      | Replaces `AtomicU64` with `loom::sync::atomic::AtomicU64`.          |

`AtomicBlocked` has no feature of its own: it is compiled in when both
`atomic` and `blocked` are enabled. `serde` and `loom` are mutually
exclusive.

## `no_std`

The crate can run in `no_std` environments with `alloc`. Supply an explicit
seed for `DefaultHasher` using `with_false_pos_seeded` or `with_num_bits_seeded`.

```toml
bouquet = { version = "0.2", default-features = false, features = ["classical"] }
```

```rust
use bouquet::ClassicalFilter;

// `no_std`: the seed is yours to supply.
let filter = ClassicalFilter::with_false_pos_seeded(0.001, 0x1234_5678).expected_items(10_000);
filter.insert(&"hello");
```

## Choosing a hasher

Filters hash with `DefaultHasher`, keyed SipHash-1-3, unless told
otherwise. It resists HashDoS: someone who controls the items cannot
construct ones that collide without knowing the key. That protection is
most of what an operation costs on a filter that fits in cache.

`FastHasher` is the alternative for items that come from your own system.
It is a seeded multiply-fold hash: two multiplies for an integer key.

```rust
use bouquet::{ClassicalFilter, FastHasher};

let filter = ClassicalFilter::with_false_pos(0.01)
    .hasher(FastHasher::with_seed(7))
    .expected_items(10_000);
filter.insert(&42u64);
```

| 10K items, `u64` keys, Linux aarch64 | `DefaultHasher` | `FastHasher` |
|---|---|---|
| hash alone | 3.7 ns | 0.7 ns |
| `insert` | 10.1 ns | 5.0 ns |
| `contains` | 10.7 ns | 5.4 ns |

It holds the same measured false-positive rate as SipHash on sequential,
sparse, and string keys (the test suite checks this), and its output for a
given seed is frozen, so serialized filters stay readable across releases
and platforms. It is **not** HashDoS resistant, with or without a random
seed: do not use it for items a client chooses. Any other `BuildHasher`
plugs in the same way through `.hasher(...)`. `cargo bench --bench hasher`
reproduces the table.

## Bulk inserts and combining filters

`insert_all` inserts every item of an iterator and returns how many were
probably already present. `Filter` also implements `Extend`.
`contains_many` is the lookup counterpart: it takes an iterator of items
and yields one `bool` per item, in order.

Both do more than save a loop. They hash 32 items at a time and ask the CPU
for each item's memory before probing any of them, so on a filter larger
than the cache the misses overlap instead of queueing. On a 114 MiB filter
(100M items at 1%, Linux aarch64) that took `Blocked` from about 40 to
about 15 ns per lookup and from 47 to 16 ns per insert, and `Classical`
from about 60 to about 45 ns per lookup. On filters that fit in cache the
batch calls are no slower than a loop. `cargo bench --bench batch
--features blocked` reproduces the comparison.

```rust
use bouquet::ClassicalFilter;

let build = || ClassicalFilter::with_false_pos(0.01).seed(7).expected_items(1_000);
let (mut left, right) = (build(), build());
left.insert_all(["a", "b"]);
right.insert_all(["b", "c"]);

left.union_with(&right).unwrap();
assert!(left.contains("a") && left.contains("c"));
```

`union_with` gives exactly the filter you would get by inserting both sets
into one filter. `intersect_with` keeps every item present in both, but
its false-positive rate is higher than a filter built from the common
items alone. Both require the two filters to share a size, hash count, and
hasher, and return `Error::Incompatible` otherwise. Filters built with the
default random key never match, so give both the same `.seed(...)`.

## Hashing an item once

`hash_of` returns the hash `insert` and `contains` compute internally, and
`insert_hash` / `contains_hash` take it back. Hashing is about half the
cost of an operation on a filter that fits in cache, so this pays when one
item meets a filter more than once, or meets several filters that share a
hasher.

```rust
use bouquet::ClassicalFilter;

let build = || ClassicalFilter::with_false_pos(0.01).seed(7).expected_items(1_000);
let (today, yesterday) = (build(), build());
yesterday.insert("alice");

let h = today.hash_of("alice");
let seen_before = today.contains_hash(h) || yesterday.contains_hash(h);
today.insert_hash(h);
assert!(seen_before);
```

The hash must come from a filter with an equal hasher. One from a different
seed is not detected: lookups with it miss items that are present.

## Checking how full a filter is

A filter that takes more items than it was sized for keeps answering, just
less accurately. Three methods report where it stands, each from the bits
currently set:

```rust
use bouquet::ClassicalFilter;

let filter = ClassicalFilter::with_false_pos(0.01).expected_items(1_000);
filter.insert_all(0..3_000u32); // three times what it was sized for

filter.fill_ratio();         // about 0.88: fraction of bits set
filter.estimate_false_pos(); // about 0.43: no longer a 1% filter
filter.estimate_count();     // about 3,000
```

`estimate_false_pos` is the one to alert on. It needs no item count, so it
stays correct for filters that were merged or loaded from disk, and it
accounts for the backend: on the blocked backends it is computed block by
block and reports the higher rate they really deliver. Against measured
rates it was within 3% across both layouts, targets from 1e-2 to 1e-4, and
loads from half to three times the design size. All three walk the whole
filter, so call them periodically, not per query.

## Validation and serialization

Invalid sizes, hash counts, and false-positive rates produce a typed error
or a panic, depending on the constructor. `Filter::is_compatible` compares
the backend configuration, sizing, hash count, and hasher when the hasher
implements `PartialEq`.

With `serde` enabled, deserialization validates filter metadata and checks
the saved layout. `BlockedFilter` and `SimdBlockedFilter` share a layout.
Supported formats include JSON, CBOR, and postcard.
The serialization includes the hasher state, including the default
hasher's SipHash key. Treat serialized filters as sensitive data because
anyone with the bytes can reconstruct the hash function and test
membership. Load filters only from trusted sources.

## Benchmarks

The tables compare `Classical`, `Blocked`, and `SimdBlocked` with
[`fastbloom`](https://crates.io/crates/fastbloom). The `Atomic` benchmark
lives in `benches/atomic.rs`. Run the benchmarks locally with Cargo.

```sh
cargo bench --features simd
```

<!-- BENCHMARKS -->

Median time **per operation** (criterion-reported time / 64 ops per
iteration, except `fill`). Lower is better. Run on Apple M3 Max (`aarch64-apple-darwin`),
`cargo bench --warm-up-time 2 --measurement-time 5`.

### `fill` (ns/op)

Inserting `Size` distinct items into an empty filter, start to finish
(criterion-reported time / `Size`). This is the cost of building a filter.
The `insert` table below keeps inserting into one filter for the whole
measurement, so it mostly times a filter that is already full.

| Size | Classical | Blocked  | SimdBlocked | fastbloom |
|------|-----------|----------|-------------|-----------|
| 10K  | 10.0      | 10.0     | **9.8**     | 10.3      |
| 100K | 10.0      | **9.8**  | 10.0        | 10.4      |
| 1M   | 10.8      | **10.5** | 11.0        | 10.9      |

### `insert` (ns/op)

| Size | Classical | Blocked  | SimdBlocked | fastbloom |
|------|-----------|----------|-------------|-----------|
| 10K  | 10.0      | **9.7**  | **9.7**     | 9.9       |
| 100K | 9.9       | 9.9      | **9.8**     | 9.9       |
| 1M   | 10.8      | 10.5     | 10.5        | **10.4**  |
| 10M  | **11.6**  | 16.7     | 14.2        | 12.0      |

### `contains_present` (ns/op)

| Size | Classical | Blocked  | SimdBlocked | fastbloom |
|------|-----------|----------|-------------|-----------|
| 10K  | 10.9      | 10.4     | **10.2**    | 11.5      |
| 100K | 10.4      | **10.2** | **10.2**    | 11.6      |
| 1M   | 11.3      | **10.8** | 10.9        | 12.1      |
| 10M  | 13.6      | **11.9** | 12.1        | 14.1      |

### `contains_absent` (ns/op)

| Size | Classical | Blocked  | SimdBlocked | fastbloom |
|------|-----------|----------|-------------|-----------|
| 10K  | **8.9**   | 9.0      | 9.0         | 18.6      |
| 100K | **8.8**   | 9.0      | 9.0         | 18.6      |
| 1M   | 10.0      | **9.7**  | 10.0        | 22.6      |
| 10M  | 11.0      | **10.5** | 11.3        | 26.5      |

On the M3 Max, `Blocked` and `SimdBlocked` were the fastest of the
bouquet backends on most present-lookups and fills. The largest gap is at
10M lookups, where `Blocked` takes about 12 ns against 13.6 ns for
`Classical`. `Classical` leads absent lookups at 10K and 100K. Insertion at
10M is the exception: `Blocked` takes 16.7 ns and is the slowest entry in
the table. Absent lookups take at most half as long as fastbloom's at every
size. `SimdBlocked` has no SIMD kernel on aarch64, so it runs the same
scalar loops as `Blocked` and its numbers track it closely. See the
[roadmap](https://github.com/klobucar/bouquet/blob/main/ROADMAP.md) for
backend work in progress.

## Rust version and license

The minimum supported Rust version is 1.95. Bouquet is [MIT licensed](https://github.com/klobucar/bouquet/blob/main/LICENSE).
