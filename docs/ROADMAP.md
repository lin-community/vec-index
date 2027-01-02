# vec-index Roadmap

## Current Status (`v0.3.2` — Grade `A`)

- **Toolchain**: Verified on `Lin 0.22.0` (`aarch64-macos`), `17/17` tests passing across default, `--opt speed`, `--race`, and `--ubsan`.
- **Cross-Target**: `lin check --deny-warnings --include-tests` clean on `native`, `x86_64-linux`, `x86_64-windows`, and `wasm32-wasi`.
- **Benchmarks (`--opt speed`)**: `BenchDot1536` `113.8 ns` (`100.56 GB/s`, `0 B/0a`), `BenchFlatSearch10k_128D` `130.6 us`, `BenchHnswSearch10k_128D` `53.4 us`, `BenchHnswInsert1k_128D` `79.4 ms`.

## Evolution Stages & Dependency Prerequisites

| Stage | Target Scope | Dependency Prerequisites |
| :--- | :--- | :--- |
| **Stage 1 (Done · `0.3.x`)** | SIMD F32/F16/SQ8 kernels, flat-arena `HnswIndex`, `SearchScratch` `*Into` zero-alloc search, CRC32 `LVEC` snapshots, `<=600L` modular split | `Lin >= 0.22.0` (`core.simd`, `core.cpu.Has`, `--ubsan`) |
| **Stage 2 (Next · `0.4.0`)** | Explicit `Compact()` / rebuild helper for high-tombstone indexes; batch `InsertBatch` API; bit-level binary quantization (BQ) + rescore pipeline; streaming `SaveTo`/`LoadFrom` over `std.io` traits | Stable `std.io.Reader`/`Writer` contracts; `semver-check 0 breaking` on `0.3.x` public APIs |
| **Stage 3 (Pre-1.0 · `0.5.x`)** | Optional `storage.PageIo` mmap/paged backing integration for >1M-vector datasets; multi-vector hybrid BM25+dense fusion helper in upper RAG layer | `lin-community/storage >= 0.1.5` stable `PageIo`/`Segment` contracts |

## Quality Tier Exit Criteria (S / A / B / C)

- **Grade C (Prototype)**: Compiles and passes basic unit tests; may have >600L files, missing sanitizer checks, or unverified SIMD parity.
- **Grade B (Usable)**: `fmt`, `check --deny-warnings`, `test --race`, and basic benchmarks pass; minor hygiene or cross-target gaps remain.
- **Grade A (Current · `0.3.2`)**: All non-test `.lin <= 600L`, `100%` adjacent `// SAFETY:`, `0` FFI / `0 Channel[Bool](1)`, `def`/`--opt speed`/`--race`/`--ubsan` all pass, `semver-check 0 breaking`, `publish --dry-run` pass, 4-target compile clean, Tier 2 four-piece docs complete.
- **Grade S (Flagship Target)**: All Grade A criteria plus >=60s multi-worker concurrent insert/search/snapshot stress + corrupted-`.lvec` fault-injection soak with 0 errors/leaks and bounded peak RSS, plus recall/latency regression gate on 10k–100k benchmarks.
