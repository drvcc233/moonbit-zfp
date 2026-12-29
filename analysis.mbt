///|
/// Per-block spatial error & rate diagnostics for 1D-4D ZFP reconstructions,
/// including worst-block localization, RMSE percentiles, error histograms, and pure-MoonBit JSON serialization.

///|
/// Error metrics for a single 4^d ZFP block at 0-based block coordinates `(bx, by, bz, bw)`.
#derive(Eq, @debug.Debug)
pub(all) struct BlockErrorStats {
  block_idx : Int32
  bx : Int32
  by : Int32
  bz : Int32
  bw : Int32
  element_count : Int32
  rmse : Double
  max_abs_error : Double
  mean_abs_error : Double
}

///|
/// Histogram bucket counting elements whose absolute reconstruction error falls into `[lower, upper]`.
#derive(Eq, @debug.Debug)
pub(all) struct ErrorBucket {
  label : String
  lower : Double
  upper : Double
  count : Int32
}

///|
/// Comprehensive spatial and rate diagnostics for a decompressed ZFP field.
#derive(Eq, @debug.Debug)
pub(all) struct FieldAnalysis {
  shape : ZfpShape
  scalar_type : ZfpType
  element_count : Int32
  compressed_bytes : Int32
  uncompressed_bytes : Int32
  compression_ratio : Double
  effective_bpp : Double
  global_rmse : Double
  global_max_abs_error : Double
  global_psnr_db : Double
  block_count : Int32
  exact_block_count : Int32
  worst_block : BlockErrorStats
  p50_block_rmse : Double
  p95_block_rmse : Double
  p99_block_rmse : Double
  max_block_rmse : Double
  histogram : Array[ErrorBucket]
  blocks : Array[BlockErrorStats]
}

///|
fn sort_doubles_inplace(arr : Array[Double]) -> Unit {
  let n = arr.length()
  if n <= 1 {
    return
  }
  let tmp = Array::make(n, 0.0)
  let mut width = 1
  while width < n {
    let mut left = 0
    while left < n {
      let mid = min_i(left + width, n)
      let right = min_i(left + 2 * width, n)
      let mut i = left
      let mut j = mid
      let mut k = left
      while i < mid && j < right {
        if arr[i] <= arr[j] {
          tmp[k] = arr[i]
          i += 1
        } else {
          tmp[k] = arr[j]
          j += 1
        }
        k += 1
      }
      while i < mid {
        tmp[k] = arr[i]
        i += 1
        k += 1
      }
      while j < right {
        tmp[k] = arr[j]
        j += 1
        k += 1
      }
      for p = left; p < right; p = p + 1 {
        arr[p] = tmp[p]
      }
      left += 2 * width
    }
    width *= 2
  }
}

///|
fn percentile_sorted(sorted : Array[Double], pct : Int32) -> Double {
  if sorted.is_empty() {
    return 0.0
  }
  let idx = (sorted.length() - 1) * pct / 100
  sorted[idx]
}

///|
fn analyze_double_buffers(
  orig : Array[Double],
  recon : Array[Double],
  shape : ZfpShape,
  scalar_type : ZfpType,
  compressed_bytes : Int32,
) -> FieldAnalysis raise ZfpError {
  validate_shape_and_len(orig.length(), shape)
  if orig.length() != recon.length() {
    raise ZfpError::InvalidInputLength(
      "Original length \{orig.length()} != reconstructed length \{recon.length()}",
    )
  }
  let (nx, ny, nz, nw) = shape.extents()
  let nbx = (nx + 3) / 4
  let nby = (ny + 3) / 4
  let nbz = (nz + 3) / 4
  let nbw = (nw + 3) / 4
  let stride_z = nx * ny
  let stride_w = stride_z * nz

  let total_elems = shape.element_count()
  let mut global_sq = 0.0
  let mut global_max_err = 0.0
  let mut min_v = orig[0]
  let mut max_v = orig[0]

  // 6 log-scale element absolute error buckets
  let bucket_counts = Array::make(6, 0)
  for i = 0; i < total_elems; i = i + 1 {
    let a = orig[i]
    let b = recon[i]
    if a < min_v {
      min_v = a
    }
    if a > max_v {
      max_v = a
    }
    let err = (a - b).abs()
    global_sq += err * err
    if err > global_max_err {
      global_max_err = err
    }
    if err == 0.0 {
      bucket_counts[0] += 1
    } else if err <= 1.0e-9 {
      bucket_counts[1] += 1
    } else if err <= 1.0e-6 {
      bucket_counts[2] += 1
    } else if err <= 1.0e-3 {
      bucket_counts[3] += 1
    } else if err <= 1.0 {
      bucket_counts[4] += 1
    } else {
      bucket_counts[5] += 1
    }
  }

  let global_rmse = (global_sq / total_elems.to_double()).sqrt()
  let range = max_v - min_v
  let global_psnr_db = if global_rmse == 0.0 || range == 0.0 {
    999.0
  } else {
    20.0 * @math.log10(range / global_rmse)
  }
  let uncompressed_bytes = total_elems * scalar_type.byte_size()
  let compression_ratio = if compressed_bytes > 0 {
    uncompressed_bytes.to_double() / compressed_bytes.to_double()
  } else {
    0.0
  }
  let effective_bpp = if total_elems > 0 {
    (compressed_bytes * 8).to_double() / total_elems.to_double()
  } else {
    0.0
  }

  let total_blocks = nbx * nby * nbz * nbw
  let blocks : Array[BlockErrorStats] = Array(capacity=total_blocks)
  let block_rmses = Array::make(total_blocks, 0.0)
  let mut exact_block_count = 0
  let mut worst_block : BlockErrorStats = {
    block_idx: 0,
    bx: 0,
    by: 0,
    bz: 0,
    bw: 0,
    element_count: 0,
    rmse: -1.0,
    max_abs_error: -1.0,
    mean_abs_error: -1.0,
  }

  let mut bidx = 0
  for bw = 0; bw < nbw; bw = bw + 1 {
    let w0 = bw * 4
    let mw = min_i(4, nw - w0)
    for bz = 0; bz < nbz; bz = bz + 1 {
      let z0 = bz * 4
      let mz = min_i(4, nz - z0)
      for by = 0; by < nby; by = by + 1 {
        let y0 = by * 4
        let my = min_i(4, ny - y0)
        for bx = 0; bx < nbx; bx = bx + 1 {
          let x0 = bx * 4
          let mx = min_i(4, nx - x0)
          let mut sq_sum = 0.0
          let mut abs_sum = 0.0
          let mut max_err = 0.0
          let mut count = 0
          for lw = 0; lw < mw; lw = lw + 1 {
            let w_off = (w0 + lw) * stride_w
            for lz = 0; lz < mz; lz = lz + 1 {
              let z_off = w_off + (z0 + lz) * stride_z
              for ly = 0; ly < my; ly = ly + 1 {
                let row_off = z_off + (y0 + ly) * nx + x0
                for lx = 0; lx < mx; lx = lx + 1 {
                  let idx = row_off + lx
                  let err = (orig[idx] - recon[idx]).abs()
                  sq_sum += err * err
                  abs_sum += err
                  if err > max_err {
                    max_err = err
                  }
                  count += 1
                }
              }
            }
          }
          let rmse = if count > 0 {
            (sq_sum / count.to_double()).sqrt()
          } else {
            0.0
          }
          let mean_abs = if count > 0 {
            abs_sum / count.to_double()
          } else {
            0.0
          }
          if max_err == 0.0 {
            exact_block_count += 1
          }
          let st : BlockErrorStats = {
            block_idx: bidx,
            bx,
            by,
            bz,
            bw,
            element_count: count,
            rmse,
            max_abs_error: max_err,
            mean_abs_error: mean_abs,
          }
          if rmse > worst_block.rmse ||
            (rmse == worst_block.rmse && max_err > worst_block.max_abs_error) {
            worst_block = st
          }
          blocks.push(st)
          block_rmses[bidx] = rmse
          bidx += 1
        }
      }
    }
  }

  sort_doubles_inplace(block_rmses)
  let p50 = percentile_sorted(block_rmses, 50)
  let p95 = percentile_sorted(block_rmses, 95)
  let p99 = percentile_sorted(block_rmses, 99)
  let max_b_rmse = if block_rmses.is_empty() {
    0.0
  } else {
    block_rmses[block_rmses.length() - 1]
  }

  let inf = 1.0 / 0.0
  let histogram : Array[ErrorBucket] = [
    { label: "0", lower: 0.0, upper: 0.0, count: bucket_counts[0], },
    { label: "(0, 1e-9]", lower: 0.0, upper: 1.0e-9, count: bucket_counts[1], },
    {
      label: "(1e-9, 1e-6]",
      lower: 1.0e-9,
      upper: 1.0e-6,
      count: bucket_counts[2],
    },
    {
      label: "(1e-6, 1e-3]",
      lower: 1.0e-6,
      upper: 1.0e-3,
      count: bucket_counts[3],
    },
    {
      label: "(1e-3, 1.0]",
      lower: 1.0e-3,
      upper: 1.0,
      count: bucket_counts[4],
    },
    { label: "(1.0, +inf)", lower: 1.0, upper: inf, count: bucket_counts[5], },
  ]

  {
    shape,
    scalar_type,
    element_count: total_elems,
    compressed_bytes,
    uncompressed_bytes,
    compression_ratio,
    effective_bpp,
    global_rmse,
    global_max_abs_error: global_max_err,
    global_psnr_db,
    block_count: total_blocks,
    exact_block_count,
    worst_block,
    p50_block_rmse: p50,
    p95_block_rmse: p95,
    p99_block_rmse: p99,
    max_block_rmse: max_b_rmse,
    histogram,
    blocks,
  }
}

///|
/// Computes per-block spatial error and rate diagnostics for a `Float64` reconstruction.
pub fn analyze_f64(
  orig : Array[Double],
  recon : Array[Double],
  shape : ZfpShape,
  compressed_bytes : Int32,
) -> FieldAnalysis raise ZfpError {
  analyze_double_buffers(orig, recon, shape, ZfpType::Float64, compressed_bytes)
}

///|
/// Computes per-block spatial error and rate diagnostics for a `Float32` reconstruction.
pub fn analyze_f32(
  orig : Array[Float],
  recon : Array[Float],
  shape : ZfpShape,
  compressed_bytes : Int32,
) -> FieldAnalysis raise ZfpError {
  if orig.length() != recon.length() {
    raise ZfpError::InvalidInputLength(
      "Original length \{orig.length()} != reconstructed length \{recon.length()}",
    )
  }
  let orig_d = Array::makei(orig.length(), fn(i) { orig[i].to_double() })
  let recon_d = Array::makei(recon.length(), fn(i) { recon[i].to_double() })
  analyze_double_buffers(
    orig_d,
    recon_d,
    shape,
    ZfpType::Float32,
    compressed_bytes,
  )
}

///|
fn json_num(v : Double) -> String {
  if v.is_nan() || v.is_inf() {
    "null"
  } else {
    v.to_string()
  }
}

///|
fn write_json_string(sb : StringBuilder, s : String) -> Unit {
  sb.write_char('"')
  for ch in s {
    if ch == '"' {
      sb.write_string("\\\"")
    } else if ch == '\\' {
      sb.write_string("\\\\")
    } else if ch == '\n' {
      sb.write_string("\\n")
    } else if ch == '\r' {
      sb.write_string("\\r")
    } else if ch == '\t' {
      sb.write_string("\\t")
    } else {
      sb.write_char(ch)
    }
  }
  sb.write_char('"')
}

///|
fn write_block_json(sb : StringBuilder, b : BlockErrorStats) -> Unit {
  sb.write_string("{\"block_idx\":")
  sb.write_string(b.block_idx.to_string())
  sb.write_string(",\"bx\":")
  sb.write_string(b.bx.to_string())
  sb.write_string(",\"by\":")
  sb.write_string(b.by.to_string())
  sb.write_string(",\"bz\":")
  sb.write_string(b.bz.to_string())
  sb.write_string(",\"bw\":")
  sb.write_string(b.bw.to_string())
  sb.write_string(",\"element_count\":")
  sb.write_string(b.element_count.to_string())
  sb.write_string(",\"rmse\":")
  sb.write_string(json_num(b.rmse))
  sb.write_string(",\"max_abs_error\":")
  sb.write_string(json_num(b.max_abs_error))
  sb.write_string(",\"mean_abs_error\":")
  sb.write_string(json_num(b.mean_abs_error))
  sb.write_char('}')
}

///|
fn dtype_label(t : ZfpType) -> String {
  match t {
    Int32 => "int32"
    Int64 => "int64"
    Float32 => "float32"
    Float64 => "float64"
  }
}

///|
fn shape_array_json(shape : ZfpShape, numpy_order : Bool) -> String {
  match shape {
    Dim1(nx) => "[\{nx}]"
    Dim2(nx, ny) => if numpy_order { "[\{ny},\{nx}]" } else { "[\{nx},\{ny}]" }
    Dim3(nx, ny, nz) =>
      if numpy_order {
        "[\{nz},\{ny},\{nx}]"
      } else {
        "[\{nx},\{ny},\{nz}]"
      }
    Dim4(nx, ny, nz, nw) =>
      if numpy_order {
        "[\{nw},\{nz},\{ny},\{nx}]"
      } else {
        "[\{nx},\{ny},\{nz},\{nw}]"
      }
  }
}

///|
/// Serializes a `FieldAnalysis` report to pure-MoonBit RFC 8259 JSON.
pub fn FieldAnalysis::to_json(
  self : FieldAnalysis,
  include_blocks~ : Bool = true,
) -> String {
  let sb = StringBuilder()
  sb.write_string("{\"dtype\":")
  write_json_string(sb, dtype_label(self.scalar_type))
  sb.write_string(",\"dims\":")
  sb.write_string(self.shape.dims().to_string())
  sb.write_string(",\"shape\":")
  sb.write_string(shape_array_json(self.shape, false))
  sb.write_string(",\"shape_numpy\":")
  sb.write_string(shape_array_json(self.shape, true))
  sb.write_string(",\"element_count\":")
  sb.write_string(self.element_count.to_string())
  sb.write_string(",\"uncompressed_bytes\":")
  sb.write_string(self.uncompressed_bytes.to_string())
  sb.write_string(",\"compressed_bytes\":")
  sb.write_string(self.compressed_bytes.to_string())
  sb.write_string(",\"compression_ratio\":")
  sb.write_string(json_num(self.compression_ratio))
  sb.write_string(",\"effective_bpp\":")
  sb.write_string(json_num(self.effective_bpp))
  sb.write_string(",\"global_rmse\":")
  sb.write_string(json_num(self.global_rmse))
  sb.write_string(",\"global_max_abs_error\":")
  sb.write_string(json_num(self.global_max_abs_error))
  sb.write_string(",\"global_psnr_db\":")
  sb.write_string(json_num(self.global_psnr_db))
  sb.write_string(",\"block_count\":")
  sb.write_string(self.block_count.to_string())
  sb.write_string(",\"exact_block_count\":")
  sb.write_string(self.exact_block_count.to_string())
  sb.write_string(",\"worst_block\":")
  write_block_json(sb, self.worst_block)
  sb.write_string(",\"percentiles\":{\"p50_block_rmse\":")
  sb.write_string(json_num(self.p50_block_rmse))
  sb.write_string(",\"p95_block_rmse\":")
  sb.write_string(json_num(self.p95_block_rmse))
  sb.write_string(",\"p99_block_rmse\":")
  sb.write_string(json_num(self.p99_block_rmse))
  sb.write_string(",\"max_block_rmse\":")
  sb.write_string(json_num(self.max_block_rmse))
  sb.write_string("},\"histogram\":[")
  for i = 0; i < self.histogram.length(); i = i + 1 {
    if i > 0 {
      sb.write_char(',')
    }
    let h = self.histogram[i]
    sb.write_string("{\"label\":")
    write_json_string(sb, h.label)
    sb.write_string(",\"lower\":")
    sb.write_string(json_num(h.lower))
    sb.write_string(",\"upper\":")
    sb.write_string(json_num(h.upper))
    sb.write_string(",\"count\":")
    sb.write_string(h.count.to_string())
    sb.write_char('}')
  }
  sb.write_char(']')
  if include_blocks {
    sb.write_string(",\"blocks\":[")
    for i = 0; i < self.blocks.length(); i = i + 1 {
      if i > 0 {
        sb.write_char(',')
      }
      write_block_json(sb, self.blocks[i])
    }
    sb.write_char(']')
  }
  sb.write_char('}')
  sb.to_string()
}

///|
/// Top-level convenience helper serializing `FieldAnalysis` to JSON.
pub fn to_json(
  analysis : FieldAnalysis,
  include_blocks~ : Bool = true,
) -> String {
  analysis.to_json(include_blocks~)
}
