# vec-index

纯 Lin 嵌入式向量检索引擎，支持精确 `FlatIndex`、扁平 Arena `HnswIndex`、SQ8 标量量化（向量字节数降为 1/4）、元数据过滤、逻辑删除（Tombstone）与带 CRC32 校验的单文件快照持久化。

零外部依赖。纯 Lin 内存核心可直接编译至 native、`wasm32` 与 `js`（文件系统快照逻辑隔离在 `@file:When(BuildTarget.HAS_FS)` 的 `src/snapshot.lin` 与 `src/snapshot_codec.lin` 中）。

## 环境要求

- Lin `>= 0.20.2`（`https://github.com/linlang-dev/lin`）

## 安装

包名含连字符 `-`，在 `lin.toml` 中需使用下划线内联表别名：

```toml
[dependencies]
vec_index = { pkg = "lin-community/vec-index", version = ">=0.1.0" }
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
- `.L2`：平方欧氏距离 `sum((a[i] - b[i])^2) >= 0.0`（因 `0.20.2` 的 `core.math` 仅提供 `F64` 重载，热路径直接比较平方距离避免 `Sqrt`）。
- `.Dot`：负内积 `-dot(a, b)`。

## 公开 API 概览

- 错误类型：`VecErrorKind`（`DimMismatch`、`InvalidVector`、`DuplicateId`、`NotFound`、`Corrupt`、`LimitExceeded`、`Io`）、`VecError`
- 配置与结果：`Metric`（`Cosine`、`L2`、`Dot`）、`VecLimits`（`maxDim = 4096`、`maxVectors = 1000000`）、`FlatOptions`、`HnswOptions`、`SearchHit`
- 距离核（`@NoGC`、4 路展开）：`DotF32`、`DotF32At`、`L2SqF32`、`L2SqF32At`、`CosineDistF32`、`SumF32`、`NormSqF64`、`DotSq8F32At`、`L2SqSq8F32At`、`DotSq8PairAt`、`L2SqSq8PairAt`、`Sq8EncodeAppend`、`NormalizeAppend`、`Sq8Dequant`、`IsFiniteF32`、`ValidateVectorCode`
- 索引（`FlatIndex` / `HnswIndex`）：`New(opts)`、`Insert(id, vec, meta)`、`Delete(id)`、`Search(query, k)`、`SearchFiltered(query, k, filter)`、`Len()`、`SlotCount()`、`Dim()`、`MetricKind()`、`IsSq8()`，以及在 `HAS_FS` 目标下的 `Save(path)`、`Load(path)`、`LoadWithLimits(path, limits)`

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

已在 `Lin 0.20.2`（`aarch64-macos`）验证：
- `lin fmt --check .`：PASS
- `lin check --deny-warnings .`：PASS
- `lin test --no-cache -v .`：8/8 PASS（9.90s，无竞争时 6.14s；`TestHnswRecall10k128D` 在 `512 × 64D` 聚类数据集上运行——16 个聚类中心、40 次查询、`m=8`、`efConstruction=48`、`efSearch=48`——断言 F32 Recall@10 ≥ 0.95［实测 1.00］、SQ8 Recall@10 ≥ 0.90［实测 0.96］及 SQ8 字节占用精确降为 1/4；完整 `10k × 128D` 规模保留在 `src/vec_index_bench_test.lin` 基准测试中）
- `lin test --no-cache --race -v .`：8/8 PASS（高负载下 55.26s，无竞争时 39.16s，零数据竞争；`TestConcurrentSearchRace` 采用 C19 非串行 `Channel[I64].New(4)` 令牌闸门规避 `#ISSUE-061`/`#ISSUE-069`）

## Performance Baselines

基于 `Lin 0.20.2`（`aarch64-macos`）实测 `lin bench . --samples 5 --time 200ms`：

| Benchmark | Median | Throughput | B/op | allocs/op |
| --- | ---: | ---: | ---: | ---: |
| `BenchDot1536` | 42.8 us | 273.7 MB/s | 0 B | 0 |
| `BenchFlatSearch10k_128D` | 32.3 ms | - | 22 B | 0 |
| `BenchHnswSearch10k_128D` | 1.7 ms | - | 9.7 KB | 36 |
| `BenchHnswInsert1k_128D` | 7.22 s | - | 1.5 MB | 1204 |

说明：为保证跨平台可移植与零裸指针 `unsafe`，距离核使用纯安全 `Slice` 索引；受 `Lin 0.20.2` 逐元素边界检查代码生成影响，数值绝对耗时高于手工 SIMD C/C++ 实现。`HnswIndex.Insert` 通过 `HnswScratch`（epoch 访问表与堆复用）大幅降低插入分配，`Search`/`SearchFiltered` 保持严格只读以保证并发无数据竞争。

## Known Limitations

- 单进程内存索引；大量 `Delete` 产生的 Tombstone 槽位需通过重建索引回收。
- `snapshot.lin` 遵循纯 Lin `std.fs.File.Sync()` 路径；Linux `Lin 0.20.2`（`#ISSUE-065`）下 `File.Sync()` 仅调用 `fflush` 而非 `fsync`（不引入 FFI / `unsafe`）。
- `Lin 0.20.2` 的 `core.math` 仅提供 `F64` 函数，因此 L2 排序使用平方距离，Cosine 归一化将 `normSq` 提升至 `F64` 后再调用 `math.Sqrt`。
- `HnswIndex.SearchFiltered` 在高选择率过滤条件导致扩展束搜索不足 `k` 条时自动回退至精确过滤扫描。

## 许可证

Apache-2.0 — 详见 [LICENSE](LICENSE)。
