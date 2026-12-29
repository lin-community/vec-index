# vec-index

English | [简体中文](README.zh-CN.md)

Pure Lin embedded vector search index supporting exact `FlatIndex`, flat-arena `HnswIndex`, SIMD-accelerated distance kernels (`core.simd.{F32x4, F32x8}` gated by `core.cpu.Has(...)`, including `F32x4` `SearchLayer`/Flat fast paths, SQ8 SIMD kernels, and overflow-safe bounds checks), native IEEE-754 `F16` quantization (2× payload reduction) and SQ8 scalar quantization (4× payload reduction), metadata filtering, tombstones, and CRC32-verified single-file snapshots.

Zero external dependencies. Pure Lin core runs on native, `wasm32`, and `js` targets (filesystem snapshot code in `src/snapshot.lin` and `src/snapshot_codec.lin` is isolated behind `@file:When(BuildTarget.HAS_FS)`).

## Requirements

- Lin `>= 0.22.0` (`https://github.com/linlang-dev/lin`)

## Installation

Because the package name contains a hyphen, use the underscore inline-table alias in `lin.toml`:

```toml
[dependencies]
vec_index = { pkg = "lin-community/vec-index", version = "0.2.4" }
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
- `.L2`: squared Euclidean distance `sum((a[i] - b[i])^2) >= 0.0` (avoids `Sqrt` in hot loops since `core.math` exposes `F64`-only math intrinsics).
- `.Dot`: negative inner product `-dot(a, b)`.

## Public API Summary

- Error types: `VecErrorKind` (`DimMismatch`, `InvalidVector`, `DuplicateId`, `NotFound`, `Corrupt`, `LimitExceeded`, `Io`), `VecError`
- Configuration: `Metric` (`Cosine`, `L2`, `Dot`), `VecLimits` (`maxDim = 4096`, `maxVectors = 1000000`), `FlatOptions`, `HnswOptions`, `SearchHit`
- Distance kernels (`@NoGC`, `core.simd.{F32x4, F32x8}` gated by `core.cpu.Has(...)` with scalar fallback): `DotF32`, `DotF32At`, `L2SqF32`, `L2SqF32At`, `CosineDistF32`, `SumF32`, `NormSqF64`, `DotSq8F32At`, `L2SqSq8F32At`, `DotSq8PairAt`, `L2SqSq8PairAt`, `Sq8EncodeAppend`, `NormalizeAppend`, `Sq8Dequant`, `F16EncodeValue`, `F16EncodeAppend`, `F16Dequant`, `DotF16F32At`, `L2SqF16F32At`, `DotF16PairAt`, `L2SqF16PairAt`, `IsFiniteF32`, `ValidateVectorCode`
- Indexes (`FlatIndex` / `HnswIndex`): `New(opts)`, `Insert(id, vec, meta)`, `Delete(id)`, `Search(query, k)`, `SearchFiltered(query, k, filter)`, `Len()`, `SlotCount()`, `Dim()`, `MetricKind()`, `IsSq8()`, `IsF16()`, and on `HAS_FS` targets `Save(path)`, `Load(path)`, `LoadWithLimits(path, limits)`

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

Historical verification run on `aarch64-macos` (Lin 0.21.0); current package requires Lin `>= 0.22.0`:
- `lin fmt --check .`: PASS
- `lin check --deny-warnings .`: PASS
- `lin test --no-cache -v .`: 13/13 PASS (3.24s; includes 260+ SIMD vs naive scalar differential checks across `F32x4`, `F32x8`, and scalar paths, native `F16` quantization differential & recall tests, and `TestHnswRecall10k128D` on `512 × 64D` clustered data)
- `lin test --no-cache --race -v .`: 13/13 PASS (16.92s, zero data races; `TestConcurrentSearchRace` coordinates concurrent searchers with a non-serializing `Channel[I64].New(4)` token gate)

## Performance Baselines

Historical baseline measured with `lin bench . --samples 5 --time 200ms` on `aarch64-macos` (Lin 0.21.0, `core.simd.F32x4` NEON path, zero new `unsafe`):

| Benchmark | Median | Throughput | B/op | allocs/op |
| --- | ---: | ---: | ---: | ---: |
| `BenchDot1536` | 5.6 us | 2.05 GB/s | 0 B | 0 |
| `BenchFlatSearch10k_128D` | 6.3 ms | - | 2.2 KB | 21 |
| `BenchHnswSearch10k_128D` | 561.7 us | - | 9.5 KB | 35 |
| `BenchHnswInsert1k_128D` | 2.90 s | - | 1.5 MB | 1205 |

Note: Distance kernels use safe `core.simd.F32x4`/`F32x8` construction (`F32x4.New` / `F32x8.FromHalves`) with runtime `core.cpu.Has(...)` dispatch and zero `unsafe` in `src/distance.lin` and `src/distance_f16.lin`. `HnswIndex.Insert` reuses an epoch-based visited tracker and scratch heaps (`HnswScratch`), keeping `Search`/`SearchFiltered` strictly read-only and race-free.

## Known Limitations

- Single-process in-memory index; large numbers of tombstones from `Delete` require rebuilding a fresh index to reclaim dead slots.
- `snapshot.lin` relies on pure Lin `std.fs.File.Sync()`; on Linux, `File.Sync()` invokes `fflush` rather than `fsync` (no FFI/unsafe).
- `core.math` exposes `F64`-only math intrinsics, so L2 ranking uses squared distance and Cosine normalization promotes `normSq` to `F64` before `math.Sqrt`.
- `HnswIndex.SearchFiltered` falls back to exact filtered scan when selective filters yield fewer than `k` hits from the expanded graph beam.

## License

Apache-2.0 — see [LICENSE](LICENSE).
