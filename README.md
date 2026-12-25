# moonbit-zfp (`drvcc233/zfp`)

Pure-MoonBit implementation (zero C/FFI runtime dependency in the core library) of the **ZFP compressed array format & codec (v5)**, ported directly from [LLNL/zfp](https://github.com/LLNL/zfp) (BSD-3-Clause). Supports **1D, 2D, 3D, and 4D** arrays of `Float64`, `Float32`, `Int32`, and `Int64`, partial boundary blocks (non-multiple-of-4 extents), all 5 ZFP compression modes (`Reversible`, `FixedRate`, `FixedPrecision`, `FixedAccuracy`, `Expert`), built-in NumPy `.npy` v1.0/v2.0 parsing/serialization, and a standalone CLI (`cmd/main`).

Compressed streams produced by `drvcc233/zfp` are **bit-for-bit byte-identical** and bidirectionally interoperable with official LLNL `zfpy 1.0.1` across all 1D–4D dimensions, scalar types, and compression modes.

---

## Verified Toolchain & Supported Targets

Verified with:

```text
moon 0.1.20261207 (454d7df 2026-12-07)
moonc v1.0.0-rc2+ca74ebe6d (2026-12-04)
moonrun 0.1.20261207 (454d7df 2026-12-07)
```

Supported compilation targets (all verified under `--deny-warn`):
- `wasm`
- `wasm-gc`
- `js`
- `native`

---

## Core Features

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
- **8-bit / 16-bit Medical & Sensor Promotion**: Lossless & bounded-loss `compress_u8`/`decompress_u8`, `compress_i16`/`decompress_i16`, and `compress_u16`/`decompress_u16` via ZFP 30-bit/16-bit integer promotion (`ZFP_HEADER_*` & LLNL `promote` semantics).
- **Cached Random-Access Compressed Containers**: `ZfpArray1D`, `ZfpArray2D`, and `ZfpArray3D` fixed-rate compressed arrays with configurable direct-mapped block caches and dirty-block writeback (`hits`, `misses`, `flushes`).
- **Pure-MoonBit NumPy `.npy` v1.0/v2.0 I/O**: Reads both **C-order and Fortran-order (`fortran_order=True`)** `<f8`/`>f8`/`<f4`/`>f4`/`<i4`/`>i4`/`<i8`/`>i8` arrays and writes standard 64-byte aligned `.npy` files (`parse_npy`, `serialize_npy`).

---

## Library Quickstart

```moonbit
let shape = @zfp.ZfpShape::Dim2(5, 9) // (nx=5, ny=9) -> NumPy shape (9, 5)
let data = Array::makei(45, fn(i) { i.to_double() * 0.25 - 4.0 })

// Lossless round-trip
let rev_bytes = @zfp.compress_f64(data, shape, @zfp.ZfpMode::Reversible)
let (exact_out, _, _) = @zfp.decompress_f64(rev_bytes)

// Error-bounded compression (|err| <= 1e-4)
let acc_bytes = @zfp.compress_f64(data, shape, @zfp.ZfpMode::FixedAccuracy(1.0e-4))
let (approx_out, _, hdr) = @zfp.decompress_f64(acc_bytes)
let metrics = @zfp.compute_error_metrics_f64(data, approx_out, acc_bytes.length())

// O(1) random-access single block decode from FixedRate stream
let rate_bytes = @zfp.compress_f64(data, shape, @zfp.ZfpMode::FixedRate(8.0))
let block_0_1 = @zfp.decompress_block_at_f64(rate_bytes, 0, 1, 0, 0)

// Cached FixedRate compressed random-access 2D array
let arr2 = @zfp.ZfpArray2D::from_array(Array::make(256, 1.5), 16, 16, rate=16.0, cache_slots=8)
arr2.set(3, 5, 42.25)
arr2.flush()
let val = arr2.get(3, 5)

// 8-bit / 16-bit medical & sensor promotion
let u8_zfp = @zfp.compress_u8(Array::make(16, b'\x7f'), @zfp.ZfpShape::Dim2(4, 4), @zfp.ZfpMode::Reversible)
let (u8_out, _, _) = @zfp.decompress_u8(u8_zfp)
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

Run the 26-case end-to-end bidirectional oracle suite (`python scripts/oracle_verify.py`) covering all 1D–4D shapes, `float64`/`float32`/`int32`/`int64`, C-order and **Fortran-order** `.npy`, big-endian `.npy` (`>f8`), **headerless raw** streams (`write_header=False`), CLI `diff` & `block` O(1) decode, all-zero blocks, subnormals, `±Inf`, and all compression modes:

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
| `raw_2d_f64` | `(12, 14)` | `float64` | `precision=20 (raw)` | 392 B | 392 B | Yes | `0.000e+00` |
| `raw_3d_f32` | `(8, 9, 10)` | `float32` | `rate=8.0 (raw)` | 1152 B | 1152 B | Yes | `0.000e+00` |
| `raw_1d_i32` | `(35,)` | `int32` | `reversible (raw)` | 112 B | 112 B | Yes | `0.000e+00` |
| `cli_diff_rev` | `(12, 12)` | `float64` | `diff (reversible)` | 1040 B | 1040 B | Yes | `0.000e+00` |
| `cli_block_o1` | `(4, 4)` block `(1,2)` | `float64` | `rate=16.0 (O(1))` | 304 B | 304 B | Yes | `0.000e+00` |

Every case above is cross-decoded in both directions (`moonbit-zfp -> zfpy` and `zfpy -> moonbit-zfp`) with `All compressed streams bit-for-bit identical to zfpy: True`.

---

## Known Scope & Boundaries

- Supports contiguous and general strided (`StridedLayout`) 1D–4D arrays within ZFP codec v5 header dimension limits (`1D <= 2^48`, `2D <= 2^24`, `3D <= 65536`, `4D <= 4096`).
- `.npy` parser rejects unsupported scalar dtypes (`bool`, `float16`, `complex`) with explicit `ZfpError::UnsupportedFormat`, while supporting both C-order and Fortran-order (`fortran_order=True`) `.npy` inputs.
- `Reversible` mode restores exact bit patterns for finite values (`-0.0` normalizes numerically with `0.0` in metric comparisons).

---

## License & Upstream Attribution

- **Project License**: [Apache-2.0](./LICENSE)
- **Upstream Reference**: [LLNL/zfp](https://github.com/LLNL/zfp) (Copyright (c) 2014-2023, Lawrence Livermore National Security, LLC and other zfp project contributors, **BSD-3-Clause** — see [NOTICE](./NOTICE)).
