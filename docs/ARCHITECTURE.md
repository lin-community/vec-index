# vec-index Architecture (`v0.3.2`)

## 1. Position in the Lin Ecosystem DAG

`vec-index` is a **Tier 2 Data / Compute** embedded vector search library with **zero external dependencies** (`[pure]`, `Lin >= 0.22.0`). It serves higher-level knowledge-base, RAG, and desktop AI stacks (such as `arbor`'s `kb` feature and `showcase/local-ai-desk`) while compiling across `native`, `x86_64-linux`, `x86_64-windows`, `wasm32-wasi`, and `js` targets.

```text
Application / RAG Layer (arbor kb, local-ai-desk)
  └── vec-index (0 external deps, pure Lin)
        ├── Layer 1 · Contracts & Errors: src/types.lin, src/errors.lin, src/heap.lin
        ├── Layer 2 · @NoGC SIMD Distance & Quantization Kernels:
        │     src/distance.lin, src/distance_cosine.lin, src/distance_batch.lin,
        │     src/distance_f16.lin, src/distance_sq8.lin
        ├── Layer 3 · Indexes & Reusable Scratch:
        │     src/search_into.lin, src/flat.lin, src/hnsw.lin,
        │     src/hnsw_build.lin, src/hnsw_search.lin
        └── Layer 4 · Filesystem Snapshots (@file:When(BuildTarget.HAS_FS)):
              src/snapshot.lin, src/snapshot_codec.lin, src/snapshot_hnsw.lin
```

## 2. Core Contracts & Data Layouts

- **Distance Ranking Semantics**: All queries return `List[SearchHit]` sorted ascending (smaller `score` is closer):
  - `.Cosine`: `1.0 - dot(a, b) / (||a|| * ||b||)` in `[0.0, 2.0]` (zero vectors deterministically return `1.0`, never `NaN`).
  - `.L2`: squared Euclidean distance `sum((a[i] - b[i])^2) >= 0.0`.
  - `.Dot`: negative inner product `-dot(a, b)`.
- **Flat Contiguous Arenas & Quantization**:
  - Vectors are stored in flat contiguous arenas (`F32`, IEEE-754 `F16` 2x reduction, or per-vector affine `SQ8` 4x reduction) rather than per-vector heap lists, eliminating GC pointer scanning.
  - SIMD kernels (`core.simd.{F32x4, F32x8, I32x4}` gated by `core.cpu.Has(...)`) execute 16-byte NEON SQ8 unpacks and 8-wide F16->F32 decodes with scalar fallbacks; all pointer kernels are `// SAFETY:`-audited and verified under `--ubsan`.
- **Zero-Allocation Concurrent Search (`SearchScratch`)**:
  - `SearchInto` and `SearchFilteredInto` accept a caller-owned `SearchScratch` with O(1) epoch-counter visited resets and a reusable output `List[SearchHit]`.
  - Because query paths do not mutate index state, concurrent worker threads holding distinct `SearchScratch` instances execute lock-free and `--race`-clean.
- **CRC32 Single-File Snapshots (`LVEC`)**:
  - Binary header: `[magic:"LVEC"][ver:2 LE][crc32:4 LE][dim:4 LE][kind:1][metric:1][flags:1][rsv:1][count:4 LE][live:4 LE]...`.
  - `Save` writes to `<path>.lvec.tmp`, invokes `Sync()`, closes the file, and atomically renames over the target. `LoadWithLimits` validates magic, version, CRC32, dimensions, vector counts, float finiteness, neighbor IDs, and exact EOF before returning.

## 3. Failure Modes & Degradation

| Failure Mode | Handling / Degradation |
| :--- | :--- |
| `NaN` / `Inf` coordinates or dimension mismatch | Rejected before mutation via `ValidateVectorCode` (`VecErrorKind.InvalidVector` / `DimMismatch`). |
| Selective metadata filter yields `< k` hits in HNSW beam | `HnswIndex.SearchFiltered` automatically falls back to exact filtered linear scan. |
| Corrupted / truncated / oversized `.lvec` snapshot | `LoadWithLimits` enforces `VecLimits` (`maxDim=4096`, `maxVectors=1_000_000`) and full-body CRC32; fails closed with `VecErrorKind.Corrupt` or `LimitExceeded`. |
| Non-FS targets (`wasm32`, `js`) | Snapshot modules are compile-gated via `@file:When(BuildTarget.HAS_FS)`; in-memory `FlatIndex` and `HnswIndex` compile unchanged. |

## 4. Explicit Non-Goals

- **No distributed sharding, Raft replication, or network RPC server**: `vec-index` is strictly an in-process embedded index.
- **No automatic online tombstone compaction**: Heavy `Delete` churn leaves tombstoned slots until the caller rebuilds a fresh index.
- **No C/C++ FFI or POSIX `fsync` syscalls**: Pure Lin `std.fs.File.Sync()` is used (which invokes `fflush` on Linux without FFI).
- **No IVF-PQ / DiskANN on-disk graph paging**: All indexed vectors stay resident in memory.
