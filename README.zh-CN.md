# vec-index

[English](README.md) | 简体中文

纯 Lin 嵌入式向量检索引擎，支持精确 `FlatIndex`、扁平 Arena `HnswIndex`、基于 `core.simd.{F32x4, F32x8}` 与 `core.cpu.Has(...)` 的 SIMD 距离核（含 `F32x4` `SearchLayer`/Flat 快路径、SQ8 SIMD 核与防溢出边界校验）、原生 IEEE-754 `F16` 量化（向量字节数降为 1/2）与 SQ8 标量量化（向量字节数降为 1/4）、元数据过滤、逻辑删除（Tombstone）与带 CRC32 校验的单文件快照持久化。

零外部依赖。纯 Lin 内存核心可直接编译至 native、`wasm32` 与 `js`（文件系统快照逻辑隔离在 `@file:When(BuildTarget.HAS_FS)` 的 `src/snapshot.lin` 与 `src/snapshot_codec.lin` 中）。

## 环境要求

- Lin `>= 0.22.0`（`https://github.com/linlang-dev/lin`）

## 安装

包名含连字符 `-`，在 `lin.toml` 中需使用下划线内联表别名：

```toml
[dependencies]
vec_index = { pkg = "lin-community/vec-index", version = "0.2.4" }
```

## 快速开始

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

// 具备 HAS_FS 的原生目标：
try idx.Save("index.lvec")
let restored = try vec_index.HnswIndex.Load("index.lvec")
```

## 距离与分数语义

所有 `Search` / `SearchFiltered` 返回结果均按距离升序排列（`SearchHit.score` 越小越相似）：

- `.Cosine`：余弦距离 `1.0 - dot(a, b) / (||a|| * ||b||)`，范围 `[0.0, 2.0]`（零向量安全返回 `1.0`，绝不产生 `NaN`）。
- `.L2`：平方欧氏距离 `sum((a[i] - b[i])^2) >= 0.0`（因 `core.math` 仅提供 `F64` 重载，热路径直接比较平方距离避免 `Sqrt`）。
- `.Dot`：负内积 `-dot(a, b)`。

## 公开 API 概览

- 错误类型：`VecErrorKind`（`DimMismatch`、`InvalidVector`、`DuplicateId`、`NotFound`、`Corrupt`、`LimitExceeded`、`Io`）、`VecError`
- 配置与结果：`Metric`（`Cosine`、`L2`、`Dot`）、`VecLimits`（`maxDim = 4096`、`maxVectors = 1000000`）、`FlatOptions`、`HnswOptions`、`SearchHit`
- 距离核（`@NoGC`，`core.simd.{F32x4, F32x8}` + `core.cpu.Has(...)` 运行时分派与标量回退）：`DotF32`、`DotF32At`、`L2SqF32`、`L2SqF32At`、`CosineDistF32`、`SumF32`、`NormSqF64`、`DotSq8F32At`、`L2SqSq8F32At`、`DotSq8PairAt`、`L2SqSq8PairAt`、`Sq8EncodeAppend`、`NormalizeAppend`、`Sq8Dequant`、`F16EncodeValue`、`F16EncodeAppend`、`F16Dequant`、`DotF16F32At`、`L2SqF16F32At`、`DotF16PairAt`、`L2SqF16PairAt`、`IsFiniteF32`、`ValidateVectorCode`
- 索引（`FlatIndex` / `HnswIndex`）：`New(opts)`、`Insert(id, vec, meta)`、`Delete(id)`、`Search(query, k)`、`SearchFiltered(query, k, filter)`、`Len()`、`SlotCount()`、`Dim()`、`MetricKind()`、`IsSq8()`、`IsF16()`，以及在 `HAS_FS` 目标下的 `Save(path)`、`Load(path)`、`LoadWithLimits(path, limits)`

## 快照格式

`[magic:"LVEC"][ver:2 LE][crc32:4 LE][dim:4 LE][kind:1][metric:1][flags:1][rsv:1][count:4 LE][live:4 LE]...`

- `crc32` 覆盖偏移 10 到文件末尾的全部载荷字节（复用 `std.hash.Crc32`）。
- `LoadWithLimits` 在返回前严格校验 `magic`、版本号、`CRC32`、索引类型、`dim <= maxDim`、`count <= maxVectors`、`liveCount`、浮点数有限性、邻接 ID 范围与无多余尾字节。
- `Save` 先写入同目录临时文件 `<path>.lvec.tmp`，调用 `Sync()`，显式 `Close()` 后再 `fs.Rename()`，兼容 Windows 替换覆盖。

## 验证命令

```bash
lin fmt --check .
lin check --deny-warnings .
lin test --no-cache -v .
lin test --no-cache --race -v .
lin bench . --samples 5 --time 200ms
```

以下为历史验证记录（`aarch64-macos`，Lin 0.21.0）；当前版本要求 Lin `>= 0.22.0`：
- `lin fmt --check .`：PASS
- `lin check --deny-warnings .`：PASS
- `lin test --no-cache -v .`：13/13 PASS（3.24s；含 260+ 组 `F32x4` / `F32x8` 与标量差分测试、原生 `F16` 量化差分与 Recall 测试，以及 `512 × 64D` 聚类数据集 `TestHnswRecall10k128D`）
- `lin test --no-cache --race -v .`：13/13 PASS（16.92s，零数据竞争；`TestConcurrentSearchRace` 使用非串行 `Channel[I64].New(4)` 令牌闸门协调并发检索）

## Performance Baselines

历史基线数据，于 `aarch64-macos`（Lin 0.21.0，`core.simd.F32x4` NEON 路径，零新增 `unsafe`）实测 `lin bench . --samples 5 --time 200ms`：

| Benchmark | Median | Throughput | B/op | allocs/op |
| --- | ---: | ---: | ---: | ---: |
| `BenchDot1536` | 5.6 us | 2.05 GB/s | 0 B | 0 |
| `BenchFlatSearch10k_128D` | 6.3 ms | - | 2.2 KB | 21 |
| `BenchHnswSearch10k_128D` | 561.7 us | - | 9.5 KB | 35 |
| `BenchHnswInsert1k_128D` | 2.90 s | - | 1.5 MB | 1205 |

说明：距离核采用安全 `core.simd.F32x4`/`F32x8` 构造（`F32x4.New` / `F32x8.FromHalves`）与运行时 `core.cpu.Has(...)` 分派，`src/distance.lin` 与 `src/distance_f16.lin` 保持零 `unsafe`。`HnswIndex.Insert` 通过 `HnswScratch`（epoch 访问表与堆复用）大幅降低插入分配，`Search`/`SearchFiltered` 保持严格只读以保证并发无数据竞争。

## Known Limitations

- 单进程内存索引；大量 `Delete` 产生的 Tombstone 槽位需通过重建索引回收。
- `snapshot.lin` 遵循纯 Lin `std.fs.File.Sync()` 路径；Linux 下 `File.Sync()` 调用 `fflush` 而非 `fsync`（不引入 FFI / `unsafe`）。
- `core.math` 仅提供 `F64` 函数，因此 L2 排序使用平方距离，Cosine 归一化将 `normSq` 提升至 `F64` 后再调用 `math.Sqrt`。
- `HnswIndex.SearchFiltered` 在高选择率过滤条件导致扩展束搜索不足 `k` 条时自动回退至精确过滤扫描。

## 许可证

Apache-2.0 — 详见 [LICENSE](LICENSE)。
