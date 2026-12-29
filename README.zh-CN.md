# vec-index

[English](README.md) | 简体中文

纯 Lin 嵌入式向量检索引擎，支持精确 `FlatIndex`、扁平 Arena `HnswIndex`、基于 `core.simd.{F32x4, F32x8, I32x4}` 与 `core.cpu.Has(...)` 的 SIMD 距离核（含 16 字节纯 NEON SQ8 解包核、8 路 SIMD `F16 -> F32` 解码核、`F32x4` `SearchLayer`/Flat 快路径与防溢出边界校验）、零分配 `SearchScratch` / `*Into` 检索接口、原生 IEEE-754 `F16` 量化（向量字节数降为 1/2）与 SQ8 标量量化（向量字节数降为 1/4）、元数据过滤、逻辑删除（Tombstone）与带 CRC32 校验的单文件快照持久化。

零外部依赖。纯 Lin 内存核心可直接编译至 native、`wasm32` 与 `js`（文件系统快照逻辑隔离在 `@file:When(BuildTarget.HAS_FS)` 的 `src/snapshot.lin` 与 `src/snapshot_codec.lin` 中）。

## 环境要求

- Lin `>= 0.22.0-rc.1`（`https://github.com/linlang-dev/lin`）

## 安装

包名含连字符 `-`，在 `lin.toml` 中需使用下划线内联表别名：

```toml
[dependencies]
vec_index = { pkg = "lin-community/vec-index", version = "0.3.0" }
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

// 零分配热路径检索：复用调用方持有的 SearchScratch 与输出缓冲
// （并发检索时每个 worker 持有独立 SearchScratch 即可保持完全无竞争）：
let scratch = vec_index.SearchScratch.New()
let out: List[vec_index.SearchHit] = []
try idx.SearchInto(query.AsSlice(), 10, scratch, out)
try idx.SearchFilteredInto(query.AsSlice(), 10, filter, scratch, out)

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
- 配置与缓冲：`Metric`（`Cosine`、`L2`、`Dot`）、`VecLimits`（`maxDim = 4096`、`maxVectors = 1000000`）、`FlatOptions`、`HnswOptions`、`SearchHit`、`SearchScratch`（`SearchScratch.New()`）
- 距离核（`@NoGC`，`core.simd.{F32x4, F32x8, I32x4}` + `core.cpu.Has(...)` 运行时分派与标量回退）：`DotF32`、`DotF32At`、`L2SqF32`、`L2SqF32At`、`CosineDistF32`、`SumF32`、`NormSqF64`、`DotSq8F32At`、`L2SqSq8F32At`、`DotSq8PairAt`、`L2SqSq8PairAt`、`Sq8EncodeAppend`、`NormalizeAppend`、`Sq8Dequant`、`F16EncodeValue`、`F16EncodeAppend`、`F16Dequant`、`DotF16F32At`、`L2SqF16F32At`、`DotF16PairAt`、`L2SqF16PairAt`、`IsFiniteF32`、`ValidateVectorCode`
- 索引（`FlatIndex` / `HnswIndex`）：`New(opts)`、`Insert(id, vec, meta)`、`Delete(id)`、`Search(query, k)`、`SearchFiltered(query, k, filter)`、`SearchInto(query, k, scratch, out)`、`SearchFilteredInto(query, k, filter, scratch, out)`、`Len()`、`SlotCount()`、`Dim()`、`MetricKind()`、`IsSq8()`、`IsF16()`，以及在 `HAS_FS` 目标下的 `Save(path)`、`Load(path)`、`LoadWithLimits(path, limits)`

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

已在 `aarch64-macos` 使用官方 `Lin 0.22.0-rc.1` 实测通过：
- `lin fmt --check .`：PASS
- `lin check --deny-warnings --include-tests`（`native`、`x86_64-linux`、`x86_64-windows`、`wasm32-wasi`）：4/4 PASS（`0` 警告）
- `lin test --no-cache -v .`：17/17 PASS（1.13s；含 F32/SQ8/F16 边界维度 SIMD 差分测试、`SearchInto` 一致性与错误处理测试，以及 `TestHnswRecall10k128D`）
- `lin test --no-cache --race -v .`：17/17 PASS（5.23s，零数据竞争；覆盖并发只读 `Search` 与每 worker 独立 `SearchScratch` 的 `SearchInto` 压力测试）

## 性能基准（Apple M6，`Lin 0.22.0-rc.1 --opt speed`）

于 Apple M6（`aarch64-macos`，`Lin 0.22.0-rc.1 --opt speed`）同机前后对比实测（C 参考为严格 `clang -O3 -mcpu=native`，未开 `-ffast-math`）：

| 测试项 | `v0.2.5`（优化前） | `v0.3.0`（`Search` / 核函数） | `v0.3.0`（`SearchInto`） | 加速比 | C `-O3` 参考 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `L2SqSq8Pair 1536D` | `4.816 us` | `0.259 us` | - | **18.6×** | `0.716 us` |
| `FlatSearch SQ8 10k × 128D` (k=10) | `1678.0 us` | `191.2 us` | `193.8 us` | **8.8×** | `259.3 us` (扫描) |
| `DotSq8F32 1536D` | `1.485 us` | `0.194 us` | - | **7.7×** | `0.681 us` |
| `L2SqSq8F32 1536D` | `1.493 us` | `0.229 us` | - | **6.5×** | - |
| `DotSq8Pair 1536D` | `2.028 us` | `0.350 us` | - | **5.8×** | - |
| `DotF16F32 1536D` | `7.174 us` | `1.294 us` | - | **5.5×** | - |
| `FlatSearch F16 10k × 128D` (k=10) | `6687.0 us` | `1225.3 us` | - | **5.5×** | - |
| `HnswSearch SQ8 2k × 128D` (k=10) | `133.9 us` | `57.6 us` | `44.8 us` | **3.0×** | - |
| `HnswInsert SQ8 2k × 128D` | `688.1 ms` | `316.6 ms` | - | **2.2×** | - |
| `HnswSearch F32 2k × 128D` (k=10) | `62.23 us` | `53.91 us` | `40.80 us` | **1.53×** | - |
| `HnswInsert F32 2k × 128D` | `212.1 ms` | `157.7 ms` | - | **1.35×** | - |
| `FlatSearch F32 10k × 128D` (k=10) | `128.1 us` | `109.9 us` | `107.3 us` | **1.19×** | `211.1 us` (扫描) |

说明：SQ8 核每轮通过 `I32x4` zip 转置与比特精确 IEEE-754 浮点解包（`0..255` + `F32x4.Fma`）并行处理 16 字节；F16 核每轮 SIMD 解码 8 个半精度浮点并精确处理零、非规格化数、Inf 与 NaN；`SearchInto`/`SearchFilteredInto` 复用调用方持有的 `SearchScratch`（O(1) epoch 访问标记重置），同时保持索引本体严格只读与并发无竞争。

## Known Limitations

- 单进程内存索引；大量 `Delete` 产生的 Tombstone 槽位需通过重建索引回收。
- `snapshot.lin` 遵循纯 Lin `std.fs.File.Sync()` 路径；Linux 下 `File.Sync()` 调用 `fflush` 而非 `fsync`（不引入 FFI / `unsafe`）。
- `core.math` 仅提供 `F64` 函数，因此 L2 排序使用平方距离，Cosine 归一化将 `normSq` 提升至 `F64` 后再调用 `math.Sqrt`。
- `HnswIndex.SearchFiltered` 在高选择率过滤条件导致扩展束搜索不足 `k` 条时自动回退至精确过滤扫描。

## 许可证

Apache-2.0 — 详见 [LICENSE](LICENSE)。
