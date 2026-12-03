# Changelog

All notable changes to this project are documented here. This project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html); pre-1.0, minor
versions may break.

## [Unreleased]

### Added

- `Filter::hash_of`, `Filter::insert_hash`, and `Filter::contains_hash`.
  `hash_of` returns the hash `insert` and `contains` compute internally and
  the other two accept it, so an item can be hashed once and then checked,
  inserted, or tested against every filter that shares the hasher.

- `Filter::contains_many`, which tests every item of an iterator and yields
  one `bool` per item. It hashes 32 items at a time and prefetches for all
  of them before probing, so cache misses overlap. On a 114 MiB filter
  (Linux aarch64) `Blocked` lookups went from about 40 to about 15 ns per
  item and `Classical` from about 60 to about 45 ns.
- `Backend::prefetch`, a provided method that does nothing by default.
  Custom backends keep compiling and can implement it to benefit from the
  batch calls.
- A `batch` benchmark comparing the batch calls with one-item loops.
- `FastHasher`, a seeded multiply-fold `BuildHasher` for callers who do
  not need HashDoS resistance. On a 10K-item `Classical` filter with `u64`
  keys (Linux aarch64) it took `insert` from 10.1 to 5.0 ns and `contains`
  from 10.7 to 5.4 ns. It is opt-in through `.hasher(FastHasher::new())`;
  `DefaultHasher` (SipHash-1-3) remains the default. Its output for a given
  seed is frozen and platform-independent, so it is safe to persist, and it
  implements `PartialEq` and serde so set operations and serialization
  work. No new dependency.
- A `hasher` benchmark comparing `DefaultHasher`, `FastHasher`, and
  `foldhash`.
- Python: `union_with`, `intersect_with`, and `is_compatible` on every
  class, matching the Rust API added in 0.2.0. Both operations work in
  place and raise `ValueError`, leaving the filter untouched, unless the
  two filters share a size, hash count, and explicit `seed=`.
- `Filter::estimate_false_pos`, the false-positive rate a filter has right
  now, computed from the bits set. It needs no item count, so it holds for
  over-filled, merged, and deserialized filters. On the blocked backends it
  is computed per block and reports the rate they actually deliver. It was
  within 3% of measured rates across both layouts, targets from 1e-2 to
  1e-4, and loads from half to three times the design size.
- `Filter::fill_ratio`, the fraction of bits set.
- `Backend::estimate_false_pos`, a provided method with the flat-layout
  formula as its default. Custom backends keep compiling; one with a
  non-flat layout should override it.
- `AtomicBlocked` backend and `AtomicBlockedFilter` alias: the 512-bit
  blocked layout over atomic words, so a filter can be shared across
  threads and each operation still touches one cache line. Available when
  both the `atomic` and `blocked` features are enabled. With four threads
  inserting (Linux aarch64) it took 5 to 7 ns per insert against 14 to
  20 ns for `Atomic` on a 1.2 MiB filter, and 15 to 16 ns against 23 to
  25 ns on a 114 MiB one. It shares `Blocked`'s false-positive envelope and
  serialized layout, so the two load each other's filters. Model-checked
  under loom alongside `Atomic`.

### Changed

- Python: `bouquet-bloom` requires Python 3.12 or later (it was 3.11). One
  ABI3 wheel (`abi3-py312`) covers every CPython 3.12+. Python 3.11 users
  stay on 0.2.0.
- `Filter::insert_all` and `Extend` use the same windowed prefetch as
  `contains_many`. Results and return values are unchanged. On the 114 MiB
  filter `Blocked` inserts went from about 47 to about 16 ns per item and
  `Classical` from about 72 to about 48 ns; filters that fit in cache are
  no slower.
- Python: `contains_many` and `insert_many` go through the batch calls, so
  they get the same speedup on large filters.
- `Blocked` and `SimdBlocked` allocate their bits 64-byte aligned. The
  allocator only guaranteed 8-byte alignment (glibc returns 16 bytes past
  a 64-byte boundary), so every 512-bit block straddled two cache lines and
  each item touched two lines instead of the one the layout exists for.
  With hashing taken out, inserts and lookups on a 128 MiB filter ran 5 to
  7% faster on Linux aarch64; filters that fit in cache are unchanged. The
  serialized form is unchanged.
- `SimdBlocked` runs the scalar `Blocked` loops on every target except
  x86_64 with AVX2. Its NEON kernel lost to those loops at every size
  (with hashing taken out, lookups ran 7.8 ns against 4.1 ns in cache and
  47 ns against 27 ns on a 128 MiB filter), and
  non-AVX2 x86_64 built the same full-block mask before testing it word by
  word. Results are bit-identical to before.
- The `concurrent_insert_4t` bench also runs at 100M items, and covers
  `AtomicBlocked` when the `blocked` feature is on.
- The `concurrent_insert_4t` bench spawns its threads once per sample
  instead of once per iteration, so it no longer times `thread::spawn`.
  Results are not comparable with earlier runs.
- README: on aarch64 Linux, building with `-C target-feature=+lse` makes
  `Atomic` inserts 4 to 6% faster.
- Dropped the `bincode` dev-dependency and its round-trip test. The crate
  is unmaintained (its 3.0.0 release is a deliberate compile error), and
  the postcard test covers the same non-self-describing code path. The
  README no longer lists bincode as a tested format; nothing in the
  library changed.
- Building the tests or benches without the `classical` feature no longer
  trips unused-import lints or fails to compile a bench; CI now lints that
  combination. Each bench target lists `classical` in its
  `required-features`.
- Dependabot waits 7 days before proposing a new release, matching the
  Python lockfile's cooldown.

## [0.2.0] — 2026-11-22

### Added

- `Filter::union_with` and `Filter::intersect_with`, for filters that share
  a size, hash count, and hasher. Anything else returns the new
  `Error::Incompatible` and leaves the filter untouched.
- `Filter::insert_all`, which inserts every item of an iterator and returns
  the number that were probably already present, and an `Extend`
  implementation for `Filter`.
- Python: every class now has `from_num_bits`, `insert_many`,
  `contains_many`, `to_bytes`, and `from_bytes`. Previously `from_num_bits`
  was `ClassicalFilter`-only, `insert_many` was `AtomicFilter`-only, and
  there was no way to save a filter. The batch calls measured about 30%
  faster than a Python loop on 100,000 short strings; on `AtomicFilter`
  they release the GIL.
- A `fill` benchmark group that times building a filter from empty, and a
  matching README table.

### Changed

- **Breaking for custom backends:** the `Backend` trait has two new
  required methods, `union_with` and `intersect_with`. Code that only uses
  the built-in backends is unaffected.
- Insert and lookup hot paths no longer branch on filter contents. Filling
  an empty 1M-item `Classical` filter went from about 37 to about 11 ns per
  item, and absent lookups on `Classical`, `Atomic`, and `Blocked` from
  about 21 to about 10 ns (M3 Max). Re-inserting items already present
  into a filter much larger than the cache may be slightly slower, because
  the store is now unconditional.
- `SimdBlocked` builds its block mask in registers, removing a
  store-forwarding stall. It went from about 22 to about 12 ns per
  operation on aarch64 and now trails scalar `Blocked` by 1 to 3 ns rather
  than 2×. The 0.1.0 "known limitation" about it is out of date to that
  extent.
- Python: `str` arguments are dispatched before `bytes`, which took
  `insert(str)` from about 54 to about 40 ns, and `insert_many` borrows
  `str` and `bytes` items instead of copying them.
- The Python wheel now depends on `postcard` (already a dev-dependency of
  the core crate) for `to_bytes` / `from_bytes`.
- README links are absolute, so the banner and links render on crates.io.

## [0.1.1] — 2026-11-21

Test and benchmark maintenance. **No library code changed** since 0.1.0; the
code under `src/` is functionally identical, so there is nothing to upgrade
for.

- Tests that drive `Atomic` from plain threads
  (`atomic_filter_concurrent_insert`, `atomic_empirical_fp_matches_theory`)
  are no longer built under the `loom` feature, where loom's atomics panic
  outside a `loom::model`. A bare `cargo test --features loom,atomic` now
  passes; model-checked coverage stays in `tests/loom_atomic.rs`.
- Benchmarks use `std::hint::black_box` instead of the deprecated
  `criterion::black_box`.
- Dev-dependencies updated (criterion 0.8, fastbloom 0.17, rand 0.10,
  foldhash 0.2).
- **The Python package (`bouquet-bloom`) now shares the crate's version.**
  Both inherit one `[workspace.package] version`, so a wheel always carries
  the version of the core crate it was built from. Until now they were
  versioned independently, so `bouquet-bloom` 0.1.0 (tag `py-v0.1.0`) was
  published from the same commit as crate 0.1.1 (tag `v0.1.1`). The
  `bouquet-bloom` 0.1.1 wheel has the same bindings code, rebuilt with the
  fixes above.

## [0.1.0] — 2026-11-21

Initial release. Four Bloom filter backends behind one generic API:
`Classical` (flat), `Atomic` (concurrent, `Sync`), `Blocked` (512-bit
cache-line blocks), and `SimdBlocked` (`Blocked` with NEON / AVX2 hot loops).
Optional `serde`, `no_std` support with `alloc`, and Python bindings
(`bouquet-bloom`, imported as `bouquet`).

### Design decisions worth knowing about

These are the non-obvious ones — the places where the straightforward
implementation is wrong, or where the API deliberately refuses something.

- **Blocked backends trade accuracy for locality, and the trade is steep at
  low false-positive targets.** Confining an item's probes to one block makes
  block occupancy Poisson-distributed, so the measured rate is a multiple of
  the target: ~1.2× at 1e-2, rising to ~14× at 1e-6. Adding memory does not
  close the gap. The README status table carries measured numbers; prefer
  `Classical` below ~1e-4.

- **In-block probes are drawn from independent bit fields, not an arithmetic
  progression.** The textbook `(h1 + i·h2) mod 512` is wrong at this scale:
  taking the index mod 512 means only the low 9 bits of each of `h1`/`h2`
  reach the result, capping distinct probe patterns at ~2^16 regardless of `k`
  or filter size — a hard false-positive floor near 1e-3 that no amount of
  memory can lower. Probes instead consume 9 fresh bits each from a
  SplitMix64-mixed word, seven per mix.

- **`k` is clamped to 64 on blocked backends**
  (`backend::blocked::MAX_BLOCK_HASHES`). Every probe lands in one 512-bit
  block, so a large `k` saturates the block rather than sharpening the filter.
  `Filter::num_hashes()` reports the clamped value, not the request.

- **Serialized filters carry a `layout` tag.** A bare word array does not say
  which probe scheme wrote it, and a flat blob's word count satisfies the
  blocked backends' checks — so without a tag it would deserialize
  *successfully* into the wrong backend and then return false negatives for
  every item it contained. Mismatches are rejected with
  `Error::LayoutMismatch`. `Blocked` and `SimdBlocked` share a layout and are
  interchangeable.

- **Both fallible and infallible constructors.** `try_expected_items` /
  `try_hashes` / `Backend::try_with_capacity` reserve through
  `Vec::try_reserve_exact` and return `Error::AllocationFailed`. The
  infallible forms let the global allocator call `handle_alloc_error`, which
  aborts the process uncatchably — use the `try_*` forms for any size derived
  from untrusted input.

- **A serialized filter is not anonymous.** The hasher's SipHash key is part
  of the wire format, because queries need it. For blocked backends this is
  sharper than it sounds: the block is selected from the top
  `log2(num_blocks)` hash bits, so an attacker who knows the key needs only
  ~`num_blocks` trial hashes to steer items into a chosen block — and the
  resulting always-false-positive block is invisible to occupancy monitoring.

### Python bindings

- Every failure mode raises a normal Python exception. Oversized requests
  raise `ValueError`/`MemoryError` rather than aborting the interpreter, and
  out-of-range `hashes=` raises `ValueError` rather than
  `pyo3_runtime.PanicException` (which inherits `BaseException` and so escapes
  `except Exception:`).
- `str` and the equivalent `bytes` hash identically. A `str` holding a lone
  surrogate raises `UnicodeEncodeError`.
- `ClassicalFilter` and `BlockedFilter` are `unsendable`, matching the `!Sync`
  Rust types they wrap — sharing one across threads fails loudly.
  `AtomicFilter` is the shareable one, and its `insert_many` releases the GIL.
- Built against pyo3 0.29.

### Known limitations

- No `union` / `intersect` yet; `Filter::is_compatible` exists to guard them
  when they land.
- No deletion (this is a plain Bloom filter, not a counting one).
- `SimdBlocked` is slower than scalar `Blocked` on aarch64; the NEON path
  needs a redesign. See [`ROADMAP.md`](./ROADMAP.md).
- `Atomic` has a bench target but no published numbers — its cost is
  dominated by contention, which the single-threaded harness does not measure.
