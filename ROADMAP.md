# Roadmap

Everything below is *deliberately deferred* — these items shape what the
`Backend` trait has to accommodate, but they are not promises for any
particular timeline.

## Shipped

- `Classical` — flat `Box<[Cell<u64>]>`.
- `Atomic` — `Box<[AtomicU64]>`, concurrent insert via `&self`.
- `Blocked` — 512-bit cache-line-sized blocks. Aimed at the
  insert-at-large-size gap; on Apple silicon the measured win is within
  noise, and it costs 1.2–14× the false-positive rate depending on target.
- `SimdBlocked` — `Blocked` with an AVX2 hot loop on x86_64; the scalar
  `Blocked` loops elsewhere.

## Backends

### `AtomicBlocked` (next likely)

`Blocked` storage with `AtomicU64` cells, for concurrent inserts into a
blocked filter. Combines the cache-locality win of `Blocked` with the
threading model of `Atomic`. The hot path is a single `fetch_or` per word
across the 8 words of the block.

### A NEON kernel for `SimdBlocked` that wins

`SimdBlocked` had a NEON kernel until it was measured against the scalar
`Blocked` loops with hashing taken out (Linux aarch64, 64-byte lines):
lookups took 7.8 ns against 4.1 ns in cache and 47 ns against 27 ns on a
128 MiB filter. Building the 512-bit mask does a compare-and-select against
each of the 8 words for every probe (56 at `k = 7`) where a scalar lookup
issues 7 loads. The likely cost, not yet confirmed with counters, is that
fewer lookups fit in the out-of-order window to overlap their cache misses.
An earlier fix that moved the mask out of stack memory and into registers
narrowed the gap but did not close it. aarch64 now runs the scalar loops.

A replacement kernel has to beat those loops, not match them. Ideas:

- Expand block size from 512 → 1024 bits (full Apple silicon cache line)
  so the wide load amortizes better. Trades a small FP-rate hit for
  bigger blocks, and is a format change.
- Vectorize the probe-derivation step itself (compute `k` indices in
  parallel as a vector). Plausible with NEON's variable-shift ops.

The AVX2 path shares the mask build and has not been benchmarked since the
in-register fix; it may have the same problem.

### AVX-512 path for `SimdBlocked`

The current SIMD impl uses NEON on aarch64 and AVX2 on x86_64. AVX-512
would let one instruction set or test all 8 lanes of a 512-bit block, but
the frequency-throttling story on Intel client CPUs is messy. Probably
gated behind a separate `simd-avx512` feature so callers opt in.

### SVE path for `SimdBlocked`

Apple M4 and ARM server chips (Graviton 3+, Neoverse V1+) have SVE.
Variable-vector-width support means one binary can target multiple
hardware widths. Worth doing once SVE intrinsics stabilise on stable Rust.

## Filter Variants

Out of scope for any 0.x release; tracked here so they aren't reinvented:

- **Counting Bloom**: cells become small counters instead of bits; supports
  removal at the cost of ~4× memory.
- **Cuckoo filter**: different data structure entirely; better FP-per-byte at
  load factors below ~70%, supports deletion.
- **Quotient filter**: cache-friendly alternative with fingerprint storage.
- **Scalable / growable Bloom**: chain of filters that fills as the dataset
  grows. Useful when the item count is unknown up front.

## Operational

- **Compressed serialization**: the wire format is currently uncompressed.
  Sparse filters compress well; lz4 / zstd would be a 1-line addition behind
  a feature.
- **mmap persistence**: a `MmapBacked` backend that reads bits from a
  read-only mapping. Useful for large filters where the cost of loading from
  disk is amortized over many processes.
- ~~**`union` / `intersect`**~~: done. `Filter::union_with` and
  `Filter::intersect_with` combine filters that share
  `(num_bits, k, hasher)` and return `Error::Incompatible` otherwise. Not
  yet exposed in the Python bindings.
- ~~**Builder errors instead of panics**~~: done.
  `WithFalsePos::try_expected_items`, `WithNumBits::try_expected_items`, and
  `WithNumBits::try_hashes` return `Result` and report allocation failure
  instead of aborting. The infallible forms remain for literal sizes.
