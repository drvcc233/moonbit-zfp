# moonbit-zfp (`drvcc233/zfp`)

[![mooncakes.io](https://img.shields.io/badge/mooncakes.io-drvcc233%2Fzfp-blue)](https://mooncakes.io/docs/drvcc233/zfp) [![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE) [![CI](https://github.com/drvcc233/moonbit-zfp/actions/workflows/ci.yml/badge.svg)](https://github.com/drvcc233/moonbit-zfp/actions/workflows/ci.yml)

Pure-MoonBit implementation (zero C/FFI runtime dependency in the core library) of the **ZFP compressed array format & codec (v5)** and multi-dimensional scientific compression suite, ported from [LLNL/zfp](https://github.com/LLNL/zfp) (BSD-3-Clause). Supports **1D, 2D, 3D, and 4D** arrays of `Float64`, `Float32`, `Int32`, and `Int64`, partial boundary blocks (non-multiple-of-4 extents), all 5 ZFP compression modes (`Reversible`, `FixedRate`, `FixedPrecision`, `FixedAccuracy`, `Expert`), built-in NumPy `.npy` v1.0/v2.0 parsing/serialization, and a standalone CLI (`cmd/main`).

- **Install (`mooncakes.io`)**: `moon add drvcc233/zfp`
- **Package Docs**: <https://mooncakes.io/docs/drvcc233/zfp>

Compressed streams produced by `drvcc233/zfp` are **bit-for-bit byte-identical** and bidirectionally interoperable with official LLNL `zfpy 1.0.1` across all 1D–4D dimensions, scalar types, and compression modes.

---

## Verified Toolchain & Supported Targets

Verified with (`moonc >= 1.0.0-rc3`):

```text
moon 0.1.20261218 (6ec65ea 2026-12-18)
moonc v1.0.0-rc3+59b6157b9 (2026-12-22)
moonrun 0.1.20261218 (6ec65ea 2026-12-18)
```

Supported compilation targets (all verified under `--deny-warn` in both debug and `--release` modes):
- `wasm`
- `wasm-gc` (`--release` verified)
- `js` (`--release` verified)
- `native` (`--release` verified)

---

## Feature Matrix

| Capability | Functions / Modes | Verification |
| :--- | :--- | :--- |
| 1D–4D Lossless & Lossy Codec | `compress_f64`/`f32`/`i32`/`i64`, `decompress_*` (`Reversible`, `FixedRate`, `FixedPrecision`, `FixedAccuracy`, `Expert`) | Bit-exact with `zfpy 1.0.1` |
| Headerless Raw & O(1) Block Decode | `compress_*_raw`, `decompress_*_raw`, `decompress_block_at_*` | Matches `zfpy(..., write_header=False)` |
| Strided / ROI & Integer Promotion | `StridedLayout`, `compress_u8`/`i16`/`u16` | Zero-copy sub-volume parity |
| Cached Random-Access Arrays | `ZfpArray1D`..`ZfpArray4D`, `SubArrayView2D`/`3D` | Block cache dirty writeback |
| Spatial Diagnostics & Progressive | `analyze_f64`/`f32`, `FieldAnalysis::to_json`, `decompress_progressive_*` | Monotonic RMSE decay |
| `.zfpb` Archive & Slab Streaming | `pack_bundle`/`unpack_bundle` (CRC32), `SlabStreamWriter`/`Reader`, `compress_slab_chunks_*` | Bit-exact streaming parity |
| NumPy `.npy` I/O & CLI | `parse_npy`/`serialize_npy` (C/Fortran, `<f8`/`>f8`...), `cmd/main` | Pure MoonBit zero-FFI |

---

## Core & Scientific Suite Features

- **1D–4D Block Transform & Codec**: Exact orthogonal forward/inverse lifting transform (lossy) and Lorenzo/Pascal transform (reversible), negabinary encoding, `perm_1..perm_4` coefficient ordering, and edge-padded partial blocks (`gather_block_*` / `scatter_block_*`).
- **5 Compression Modes**:
  - `Reversible`: bit-exact lossless recovery for integers and floats (including block-floating-point + exact IEEE-754 reinterpret fallback).
  - `FixedAccuracy(tolerance)`: guarantees `|reconstructed - original| <= tolerance` across arbitrary scales.
  - `FixedPrecision(prec)`: preserves fixed transform bit-plane precision per block.
  - `FixedRate(rate)`: fixed bits-per-value (`minbits == maxbits`).
  - `Expert(minbits, maxbits, maxprec, minexp)`: custom 64-bit extended header parameters.
- **Official ZFP v5 Header**: 32-bit magic (`zfp\x05`), 52-bit field metadata (dtype + 1D–4D dimensions), 12-bit short & 64-bit extended mode header (`inspect_header`).
- **O(1) Random-Access Block Decode (`FixedRate`)**: Jump directly to any `(bx, by, bz, bw)` 4^d block via `decompress_block_at_f64` / `decompress_block_at_f32` without decoding preceding blocks.
- **Headerless Raw Codec (`--no-header` / `write_header=False`)**: `compress_{f64,f32,i32,i64}_raw` & `decompress_*_raw` produce headerless raw payloads compatible bit-for-bit with `zfpy.compress_numpy(..., write_header=False)`.
- **Strided / ROI Sub-Volume Views**: Zero-copy strided indexing (`StridedLayout`, `compress_strided_{f64,f32}`, `decompress_strided_{f64,f32}_into`) for AoS channels and 3D/4D sub-volume extraction while preserving untouched host buffer memory.
- **8-bit / 16-bit Medical & Sensor Promotion**: Lossless & bounded-loss `compress_u8`/`decompress_u8`, `compress_i16`/`decompress_i16`, and `compress_u16`/`decompress_u16` via ZFP 30-bit/16-bit integer promotion.
- **Cached Random-Access Compressed Containers (`carray.mbt`, `carray4d.mbt`)**:
  - `ZfpArray1D`, `ZfpArray2D`, `ZfpArray3D`, and `ZfpArray4D` fixed-rate compressed arrays with configurable direct-mapped block caches and dirty-block writeback (`get`, `set`, `flush`, `compressed_bytes`, `cache_stats`, `to_array`).
  - `SubArrayView2D` and `SubArrayView3D` ROI read/write proxies (`sub_view`, `get`, `set`, `flush`, `extract_dense`) operating directly over `ZfpArray2D` / `ZfpArray3D`.
- **Spatial Block Error & Rate Diagnostics (`analysis.mbt`)**:
  - `analyze_f64` / `analyze_f32` decompose original vs. reconstructed 1D–4D fields into 4^d ZFP blocks, computing per-block RMSE, max abs error, worst-block `(bx, by, bz, bw)` coordinates, `p50`/`p95`/`p99` block RMSE percentiles, log-scale error histogram buckets, and pure-MoonBit RFC 8259 JSON serialization (`FieldAnalysis::to_json` / `to_json`).
- **Progressive / Bit-Budgeted Truncation Decoding (`progressive.mbt`)**:
  - `decompress_progressive_f64` / `decompress_progressive_f32` and `progressive_rate_curve` safely decode partial byte prefixes or full streams under a per-block `budget_ratio` (`0.0 < r <= 1.0`) and/or `max_planes` cap without failing on truncated bit-budgets (`TruncatedStream` raised only on invalid/truncated headers), producing coarse-to-fine reconstructions with monotonically decreasing RMSE.
- **Multi-Field Scientific Archive Container `.zfpb` (`bundle.mbt`)**:
  - Pure-MoonBit binary container (`ZFPB\x01`) storing key-value `BundleMeta` tags and named ZFP payloads (`BundleEntry`), protected by per-entry and archive-wide IEEE 802.3 CRC32 checksums (`crc32_ieee`, `pack_bundle`, `unpack_bundle`, `list_bundle_entries`, `extract_bundle_entry`).
- **Out-of-Core Slab Streaming Codec (`streaming.mbt`)**:
  - `SlabStreamWriter` / `SlabStreamReader` and `compress_slab_chunks_f64` / `decompress_slab_chunks_f64` incrementally encode and decode 4-aligned Z/W slabs for large 3D/4D volumes with sliding-window compaction, producing compressed streams and reconstructions bit-identical to `compress_f64` / `decompress_f64`.
- **Pure-MoonBit NumPy `.npy` v1.0/v2.0 I/O**: Reads both **C-order and Fortran-order (`fortran_order=True`)** `<f8`/`>f8`/`<f4`/`>f4`/`<i4`/`>i4`/`<i8`/`>i8` arrays and writes standard 64-byte aligned `.npy` files (`parse_npy`, `serialize_npy`).

---

## Library Quickstart

```moonbit
let shape = @zfp.ZfpShape::Dim2(5, 9) // (nx=5, ny=9) -> NumPy shape (9, 5)
let data = Array::makei(45, fn(i) { i.to_double() * 0.25 - 4.0 })

// Lossless round-trip & spatial diagnostics
let rev_bytes = @zfp.compress_f64(data, shape, @zfp.ZfpMode::Reversible)
let (exact_out, _, _) = @zfp.decompress_f64(rev_bytes)
let report = @zfp.analyze_f64(data, exact_out, shape, rev_bytes.length())
let json_report = report.to_json()

// Progressive decoding across bit budgets on a single Reversible stream
let curve = @zfp.progressive_rate_curve(data, rev_bytes, [0.35, 0.65, 1.0])

// Cached FixedRate compressed random-access 4D array & 2D ROI view
let arr4 = @zfp.ZfpArray4D::new(8, 8, 8, 4, rate=16.0, cache_slots=8)
arr4.set(3, 5, 2, 1, 42.25)
arr4.flush()

let arr2 = @zfp.ZfpArray2D::from_array(Array::make(256, 1.5), 16, 16, rate=16.0, cache_slots=8)
let roi = arr2.sub_view(4, 4, 6, 6)
let dense_patch = roi.extract_dense()

// Multi-field .zfpb archive with CRC32 integrity verification
let archive = @zfp.pack_bundle([("field_a", rev_bytes)], meta=[{ key: "units", value: "K" }])
let entry = @zfp.extract_bundle_entry(archive, "field_a")

// Out-of-core 3D slab streaming (bit-identical to compress_f64/decompress_f64)
let vol_shape = @zfp.ZfpShape::Dim3(12, 12, 10)
let vol = Array::makei(vol_shape.element_count(), fn(i) { i.to_double() * 0.1 })
let chunks = @zfp.compress_slab_chunks_f64(vol, vol_shape, @zfp.ZfpMode::FixedPrecision(20))
let (vol_recon, _, _) = @zfp.decompress_slab_chunks_f64(chunks)
```

---

## CLI Usage

Build and run via `moon run cmd/main` or the compiled `native` binary:

```bash
# Compress NumPy .npy -> .zfp (reversible / error tolerance / precision / fixed rate / headerless raw)
moon run cmd/main -- compress field.npy field.zfp --reversible
moon run cmd/main -- compress field.npy field.zfp --tolerance 1e-4
moon run cmd/main -- compress field.npy field.zfp --precision 20
moon run cmd/main -- compress field.npy field.zfp --rate 8.0
moon run cmd/main -- compress field.npy field.raw.zfp --rate 8.0 --no-header

# Inspect compressed header metadata without full decode
moon run cmd/main -- inspect field.zfp

# Per-block spatial error diagnostics (human-readable or JSON report)
moon run cmd/main -- analyze field.npy field.zfp --json

# Progressive bit-budgeted decode from an existing .zfp stream
moon run cmd/main -- progressive field.zfp coarse.npy --ratio 0.5

# Multi-field .zfpb bundle archive management
moon run cmd/main -- bundle pack dataset.zfpb temp=temp.zfp vel=vel.zfp --meta solver=cfd
moon run cmd/main -- bundle list dataset.zfpb
moon run cmd/main -- bundle unpack dataset.zfpb temp temp_out.zfp

# Decode a single 4^d block in O(1) from a FixedRate stream
moon run cmd/main -- block field.zfp 1 2

# Decompress .zfp -> NumPy .npy & compare two .npy arrays
moon run cmd/main -- decompress field.zfp restored.npy
moon run cmd/main -- diff field.npy restored.npy

# Round-trip error & compression ratio verification
moon run cmd/main -- verify field.npy field.zfp

# Run built-in 1D-4D multi-mode benchmark suite
moon run cmd/main -- benchmark
```

---

## Oracle Verification (`LLNL/zfp` / `zfpy 1.0.1`)

Run the 35-case end-to-end bidirectional oracle suite (`python scripts/oracle_verify.py`) covering all 1D–4D shapes, `float64`/`float32`/`int32`/`int64`, large non-multiple-of-4 3D (`19x23x17`) & 4D (`7x5x6x5`) volumes, C-order and **Fortran-order** `.npy`, big-endian `.npy` (`>f8`), **headerless raw** streams (`write_header=False`), CLI `diff` / `block` / `analyze --json` / `progressive` on `zfpy` streams / `bundle pack|list|unpack`, all-zero blocks, subnormals, `±Inf`, and all compression modes:

| Case | NumPy Shape | Dtype | Mode | MoonBit `.zfp` | `zfpy 1.0.1` `.zfp` | Bit-Exact Match | Max Abs Error |
|---|---|---|---|---:|---:|:---:|---:|
| `1d_f64_rev` | `(37,)` | `float64` | Reversible | 296 B | 296 B | Yes | `0.000e+00` |
| `2d_f64_rev` | `(13, 19)` | `float64` | Reversible | 2056 B | 2056 B | Yes | `0.000e+00` |
| `3d_f64_rev` | `(5, 7, 9)` | `float64` | Reversible | 4392 B | 4392 B | Yes | `0.000e+00` |
| `4d_f64_rev` | `(3, 5, 4, 6)` | `float64` | Reversible | 7040 B | 7040 B | Yes | `0.000e+00` |
| `2d_f32_rev` | `(17, 11)` | `float32` | Reversible | 752 B | 752 B | Yes | `0.000e+00` |
| `4d_f32_rev` | `(2, 3, 5, 3)` | `float32` | Reversible | 1728 B | 1728 B | Yes | `0.000e+00` |
| `2d_i32_rev` | `(15, 13)` | `int32` | Reversible | 664 B | 664 B | Yes | `0.000e+00` |
| `3d_i32_rev` | `(5, 6, 7)` | `int32` | Reversible | 1256 B | 1256 B | Yes | `0.000e+00` |
| `2d_i64_rev` | `(9, 11)` | `int64` | Reversible | 408 B | 408 B | Yes | `0.000e+00` |
| `3d_i64_rev` | `(4, 5, 6)` | `int64` | Reversible | 664 B | 664 B | Yes | `0.000e+00` |
| `3d_f64_acc` | `(10, 12, 14)` | `float64` | `tolerance=1e-4` | 5952 B | 5952 B | Yes | `1.232e-05` |
| `2d_f32_acc` | `(21, 25)` | `float32` | `tolerance=1e-3` | 1288 B | 1288 B | Yes | `2.747e-04` |
| `3d_f64_prec` | `(8, 10, 12)` | `float64` | `precision=20` | 1952 B | 1952 B | Yes | `3.189e-03` |
| `2d_f64_rate` | `(16, 16)` | `float64` | `rate=8.0` | 272 B | 272 B | Yes | `2.604e-01` |
| `1d_f64_rate` | `(64,)` | `float64` | `rate=16.0` | 144 B | 144 B | Yes | `1.286e-02` |
| `2d_zero_rev` | `(8, 8)` | `float64` | Reversible | 16 B | 16 B | Yes | `0.000e+00` |
| `1d_ext64_rev` | `(8,)` (subnormals/±Inf) | `float64` | Reversible | 80 B | 80 B | Yes | `0.000e+00` |
| `2d_bigend_f64` | `(6, 9)` | `>f8` | Reversible | 584 B | 584 B | Yes | `0.000e+00` |
| `2d_fort_f64` | `(11, 17)` (Fortran) | `float64` | Reversible | 1624 B | 1624 B | Yes | `0.000e+00` |
| `3d_fort_f32` | `(5, 6, 7)` (Fortran) | `float32` | `tolerance=1e-3` | 1024 B | 1024 B | Yes | `1.893e-04` |
| `4d_fort_i32` | `(2, 3, 4, 5)` (Fortran) | `int32` | Reversible | 1424 B | 1424 B | Yes | `0.000e+00` |
| `3d_large_f64_acc` | `(19, 23, 17)` | `float64` | `tolerance=1e-4` | 23520 B | 23520 B | Yes | `1.381e-05` |
| `4d_large_f32_prec` | `(7, 5, 6, 5)` | `float32` | `precision=18` | 4336 B | 4336 B | Yes | `3.574e-02` |
| `3d_large_f64_rev` | `(17, 19, 13)` | `float64` | Reversible | 40432 B | 40432 B | Yes | `0.000e+00` |
| `raw_2d_f64` | `(12, 14)` | `float64` | `precision=20 (raw)` | 392 B | 392 B | Yes | `0.000e+00` |
| `raw_3d_f32` | `(8, 9, 10)` | `float32` | `rate=8.0 (raw)` | 1152 B | 1152 B | Yes | `0.000e+00` |
| `raw_1d_i32` | `(35,)` | `int32` | `reversible (raw)` | 112 B | 112 B | Yes | `0.000e+00` |
| `cli_diff_rev` | `(12, 12)` | `float64` | `diff (reversible)` | 1040 B | 1040 B | Yes | `0.000e+00` |
| `cli_block_o1` | `(4, 4)` block `(1,2)` | `float64` | `rate=16.0 (O(1))` | 304 B | 304 B | Yes | `0.000e+00` |
| `cli_analyze_3d_f64` | `(9, 11, 13)` | `float64` | `analyze --json` | 2320 B | 2320 B | Yes | `8.135e+00` |
| `cli_analyze_2d_f32` | `(13, 15)` | `float32` | `analyze --json` | 360 B | 360 B | Yes | `2.213e-01` |
| `cli_prog_zfpy_3d_rev` | `(9, 13, 11)` | `float64` | `prog (reversible)` | 14104 B | 14104 B | Yes | `0.000e+00` |
| `cli_prog_zfpy_2d_prec` | `(16, 20)` | `float32` | `prog (precision=24)` | 784 B | 784 B | Yes | `2.134e-05` |
| `cli_bundle_temp` | `(7, 9, 11)` | `float64` | `bundle (rev)` | 7784 B | 7784 B | Yes | `0.000e+00` |
| `cli_bundle_vel` | `(14, 18)` | `float32` | `bundle (acc=1e-3)` | 696 B | 696 B | Yes | `2.365e-04` |

Every case above is cross-decoded in both directions (`moonbit-zfp -> zfpy` and `zfpy -> moonbit-zfp`) with `All compressed streams bit-for-bit identical to zfpy: True`.

---

## Known Scope & Boundaries

- Supports contiguous and general strided (`StridedLayout`) 1D–4D arrays within ZFP codec v5 header dimension limits (`1D <= 2^48`, `2D <= 2^24`, `3D <= 65536`, `4D <= 4096`).
- `.npy` parser rejects unsupported scalar dtypes (`bool`, `float16`, `complex`) with explicit `ZfpError::UnsupportedFormat`, while supporting both C-order and Fortran-order (`fortran_order=True`) `.npy` inputs.
- `Reversible` mode restores exact bit patterns for finite values (`-0.0` normalizes numerically with `0.0` in metric comparisons).

---

## Verification & Packaging

```bash
python3 tools/check-moonc-version.py
moon fmt --check
moon info --target wasm-gc
moon check --target all --deny-warn
moon test --target all --deny-warn
moon test --target js --release --deny-warn
moon test --target wasm-gc --release --deny-warn
moon test --target native --release --deny-warn
moon build --target js --release --deny-warn
moon build --target wasm-gc --release --deny-warn
moon build --target native --release --deny-warn
moon package --list
(cd examples/public_consumer && moon run .)
```

---

## License & Upstream Attribution

- **Project License**: [Apache-2.0](./LICENSE) (see [NOTICE](./NOTICE) and [SOURCES.md](./SOURCES.md))
- **Upstream Reference**: [LLNL/zfp](https://github.com/LLNL/zfp) (Copyright (c) 2014-2026, Lawrence Livermore National Security, LLC and other zfp project contributors, **BSD-3-Clause** — see [NOTICE](./NOTICE)).
