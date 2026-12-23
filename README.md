# vec-index

Pure Lin embedded vector search index supporting exact `FlatIndex`, flat-arena `HnswIndex`, SQ8 scalar quantization (4× vector payload reduction), metadata filtering, tombstones, and CRC32-verified single-file snapshots.

Zero external dependencies. Pure Lin core runs on native, `wasm32`, and `js` targets (filesystem snapshot code in `src/snapshot.lin` and `src/snapshot_codec.lin` is isolated behind `@file:When(BuildTarget.HAS_FS)`).

## Requirements

- Lin `>= 0.20.2` (`https://github.com/linlang-dev/lin`)

## Installation

Because the package name contains a hyphen, use the underscore inline-table alias in `lin.toml`:

```toml
[dependencies]
vec_index = { pkg = "lin-community/vec-index", version = ">=0.1.0" }
```

## Quick Start

```lin
import vec_index

var idx = try vec_index.HnswIndex.New(vec_index.HnswOptions{
	dim: 128
	metric: .Cosine
	m: 16
	efConstruction: 128
	efSearch: 64
	useSq8: false
	seed: 42
})

let meta: Map[String, String] = Map.New()
meta.Set("doc", "intro")
try idx.Insert(1, embedding.AsSlice(), meta)

let hits = try idx.Search(query.AsSlice(), 10)
let filter: Map[String, String] = Map.New()
filter.Set("doc", "intro")
let filtered = try idx.SearchFiltered(query.AsSlice(), 10, filter)

_ = idx.Delete(1)

// Native targets with HAS_FS:
try idx.Save("index.lvec")
let restored = try vec_index.HnswIndex.Load("index.lvec")
```

## Distance / Score Semantics

All `Search` and `SearchFiltered` results are ordered ascending (smaller `SearchHit.score` is closer):

- `.Cosine`: cosine distance `1.0 - dot(a, b) / (||a|| * ||b||)` in `[0.0, 2.0]` (zero vectors safely return `1.0`, never `NaN`).
- `.L2`: squared Euclidean distance `sum((a[i] - b[i])^2) >= 0.0` (avoids `Sqrt` in hot loops because `core.math` in `0.20.2` is `F64`-only).
- `.Dot`: negative inner product `-dot(a, b)`.

## Public API Summary

- Error types: `VecErrorKind` (`DimMismatch`, `InvalidVector`, `DuplicateId`, `NotFound`, `Corrupt`, `LimitExceeded`, `Io`), `VecError`
- Configuration: `Metric` (`Cosine`, `L2`, `Dot`), `VecLimits` (`maxDim = 4096`, `maxVectors = 1000000`), `FlatOptions`, `HnswOptions`, `SearchHit`
- Distance kernels (`@NoGC`, 4-way unrolled): `DotF32`, `DotF32At`, `L2SqF32`, `L2SqF32At`, `CosineDistF32`, `SumF32`, `NormSqF64`, `DotSq8F32At`, `L2SqSq8F32At`, `DotSq8PairAt`, `L2SqSq8PairAt`, `Sq8EncodeAppend`, `NormalizeAppend`, `Sq8Dequant`, `IsFiniteF32`, `ValidateVectorCode`
- Indexes (`FlatIndex` / `HnswIndex`): `New(opts)`, `Insert(id, vec, meta)`, `Delete(id)`, `Search(query, k)`, `SearchFiltered(query, k, filter)`, `Len()`, `SlotCount()`, `Dim()`, `MetricKind()`, `IsSq8()`, and on `HAS_FS` targets `Save(path)`, `Load(path)`, `LoadWithLimits(path, limits)`

## Snapshot Format

`[magic:"LVEC"][ver:2 LE][crc32:4 LE][dim:4 LE][kind:1][metric:1][flags:1][rsv:1][count:4 LE][live:4 LE]...`

- `crc32` covers all bytes from offset 10 through EOF (`std.hash.Crc32`).
- `LoadWithLimits` validates `magic`, `version`, `CRC32`, `kind`, `dim <= maxDim`, `count <= maxVectors`, `liveCount`, float finiteness, neighbor IDs, and exact trailing byte length before returning.
- `Save` writes to a sibling temporary file (`<path>.lvec.tmp`), calls `Sync()`, closes the file handle, then calls `fs.Rename()` so existing files are replaced safely on Windows.

## Verification

```bash
lin fmt --check .
lin check --deny-warnings .
lin test --no-cache -v .
lin test --no-cache --race -v .
lin bench . --samples 5 --time 200ms
```

Verified on `Lin 0.20.2` (`aarch64-macos`):
- `lin fmt --check .`: PASS
- `lin check --deny-warnings .`: PASS
- `lin test --no-cache -v .`: 8/8 PASS (9.90s, 6.14s uncontended; `TestHnswRecall10k128D` runs on a fast `512 × 64D` clustered dataset — 16 centers, 40 queries, `m=8`, `efConstruction=48`, `efSearch=48` — asserting F32 Recall@10 ≥ 0.95 [observed 1.00], SQ8 Recall@10 ≥ 0.90 [observed 0.96], and exact 4× SQ8 payload byte reduction; full `10k × 128D` scale stays in `src/vec_index_bench_test.lin`)
- `lin test --no-cache --race -v .`: 8/8 PASS (55.26s under contention, 39.16s uncontended, zero data races; `TestConcurrentSearchRace` uses a C19 non-serializing `Channel[I64].New(4)` token gate for `#ISSUE-061`/`#ISSUE-069`)

## Performance Baselines

Measured with `lin bench . --samples 5 --time 200ms` on `Lin 0.20.2` (`aarch64-macos`):

| Benchmark | Median | Throughput | B/op | allocs/op |
| --- | ---: | ---: | ---: | ---: |
| `BenchDot1536` | 42.8 us | 273.7 MB/s | 0 B | 0 |
| `BenchFlatSearch10k_128D` | 32.3 ms | - | 22 B | 0 |
| `BenchHnswSearch10k_128D` | 1.7 ms | - | 9.7 KB | 36 |
| `BenchHnswInsert1k_128D` | 7.22 s | - | 1.5 MB | 1204 |

Note: Pure safe `Slice` indexing in `Lin 0.20.2` emits per-element bounds checks, so `DotF32At` is slower than hand-tuned SIMD C/C++; `vec-index` avoids raw-pointer `unsafe` in distance kernels for safety and portability. `HnswIndex.Insert` reuses an epoch-based visited tracker and scratch heaps (`HnswScratch`), keeping `Search`/`SearchFiltered` strictly read-only and race-free.

## Known Limitations

- Single-process in-memory index; large numbers of tombstones from `Delete` require rebuilding a fresh index to reclaim dead slots.
- `snapshot.lin` relies on pure Lin `std.fs.File.Sync()`; on Linux `Lin 0.20.2` (`#ISSUE-065`), `File.Sync()` invokes `fflush` rather than `fsync` (no FFI/unsafe).
- `core.math` in `Lin 0.20.2` exposes `F64`-only math intrinsics, so L2 ranking uses squared distance and Cosine normalization promotes `normSq` to `F64` before `math.Sqrt`.
- `HnswIndex.SearchFiltered` falls back to exact filtered scan when selective filters yield fewer than `k` hits from the expanded graph beam.

## License

Apache-2.0 — see [LICENSE](LICENSE).
