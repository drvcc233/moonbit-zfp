///|
fn[T : Default] compress_blocks_loop(
  data : Array[T],
  shape : ZfpShape,
  encode_fn : (Array[T], Int32) -> Unit,
) -> Unit {
  let dims = shape.dims()
  match shape {
    Dim1(nx) => {
      let mut bx = 0
      while bx < nx {
        let blk = gather_block_1d(data, bx, nx)
        encode_fn(blk, dims)
        bx += 4
      }
    }
    Dim2(nx, ny) => {
      let mut by = 0
      while by < ny {
        let mut bx = 0
        while bx < nx {
          let blk = gather_block_2d(data, bx, by, nx, ny)
          encode_fn(blk, dims)
          bx += 4
        }
        by += 4
      }
    }
    Dim3(nx, ny, nz) => {
      let mut bz = 0
      while bz < nz {
        let mut by = 0
        while by < ny {
          let mut bx = 0
          while bx < nx {
            let blk = gather_block_3d(data, bx, by, bz, nx, ny, nz)
            encode_fn(blk, dims)
            bx += 4
          }
          by += 4
        }
        bz += 4
      }
    }
    Dim4(nx, ny, nz, nw) => {
      let mut bw = 0
      while bw < nw {
        let mut bz = 0
        while bz < nz {
          let mut by = 0
          while by < ny {
            let mut bx = 0
            while bx < nx {
              let blk = gather_block_4d(data, bx, by, bz, bw, nx, ny, nz, nw)
              encode_fn(blk, dims)
              bx += 4
            }
            by += 4
          }
          bz += 4
        }
        bw += 4
      }
    }
  }
}

///|
fn[T : Default] decompress_blocks_loop(
  out : Array[T],
  shape : ZfpShape,
  decode_fn : (Array[T], Int32) -> Unit,
) -> Unit {
  let dims = shape.dims()
  let size = 1 << (2 * dims)
  match shape {
    Dim1(nx) => {
      let mut bx = 0
      while bx < nx {
        let blk = Array::make(size, T::default())
        decode_fn(blk, dims)
        scatter_block_1d(blk, out, bx, nx)
        bx += 4
      }
    }
    Dim2(nx, ny) => {
      let mut by = 0
      while by < ny {
        let mut bx = 0
        while bx < nx {
          let blk = Array::make(size, T::default())
          decode_fn(blk, dims)
          scatter_block_2d(blk, out, bx, by, nx, ny)
          bx += 4
        }
        by += 4
      }
    }
    Dim3(nx, ny, nz) => {
      let mut bz = 0
      while bz < nz {
        let mut by = 0
        while by < ny {
          let mut bx = 0
          while bx < nx {
            let blk = Array::make(size, T::default())
            decode_fn(blk, dims)
            scatter_block_3d(blk, out, bx, by, bz, nx, ny, nz)
            bx += 4
          }
          by += 4
        }
        bz += 4
      }
    }
    Dim4(nx, ny, nz, nw) => {
      let mut bw = 0
      while bw < nw {
        let mut bz = 0
        while bz < nz {
          let mut by = 0
          while by < ny {
            let mut bx = 0
            while bx < nx {
              let blk = Array::make(size, T::default())
              decode_fn(blk, dims)
              scatter_block_4d(blk, out, bx, by, bz, bw, nx, ny, nz, nw)
              bx += 4
            }
            by += 4
          }
          bz += 4
        }
        bw += 4
      }
    }
  }
}

///|
fn validate_shape_and_len(len : Int32, shape : ZfpShape) -> Unit raise ZfpError {
  shape.validate()
  let expected = shape.element_count()
  if len != expected {
    raise ZfpError::InvalidInputLength(
      "Input array length \{len} does not match shape element count \{expected}",
    )
  }
}

///|
fn encode_int32_dispatch(
  w : BitWriter,
  params : ZfpParams,
  dims : Int32,
  blk : Array[Int32],
) -> Unit {
  if params.is_reversible() {
    ignore(
      rev_encode_int_block_32(
        w,
        params.minbits,
        params.maxbits,
        params.maxprec,
        dims,
        blk,
      ),
    )
  } else {
    ignore(
      encode_int_block_32(
        w,
        params.minbits,
        params.maxbits,
        params.maxprec,
        dims,
        blk,
      ),
    )
  }
}

///|
fn decode_int32_dispatch(
  r : BitReader,
  params : ZfpParams,
  dims : Int32,
  blk : Array[Int32],
) -> Unit {
  if params.is_reversible() {
    ignore(
      rev_decode_int_block_32(r, params.minbits, params.maxbits, dims, blk),
    )
  } else {
    ignore(
      decode_int_block_32(
        r,
        params.minbits,
        params.maxbits,
        params.maxprec,
        dims,
        blk,
      ),
    )
  }
}

///|
fn encode_int64_dispatch(
  w : BitWriter,
  params : ZfpParams,
  dims : Int32,
  blk : Array[Int64],
) -> Unit {
  if params.is_reversible() {
    ignore(
      rev_encode_int_block_64(
        w,
        params.minbits,
        params.maxbits,
        params.maxprec,
        dims,
        blk,
      ),
    )
  } else {
    ignore(
      encode_int_block_64(
        w,
        params.minbits,
        params.maxbits,
        params.maxprec,
        dims,
        blk,
      ),
    )
  }
}

///|
fn decode_int64_dispatch(
  r : BitReader,
  params : ZfpParams,
  dims : Int32,
  blk : Array[Int64],
) -> Unit {
  if params.is_reversible() {
    ignore(
      rev_decode_int_block_64(r, params.minbits, params.maxbits, dims, blk),
    )
  } else {
    ignore(
      decode_int_block_64(
        r,
        params.minbits,
        params.maxbits,
        params.maxprec,
        dims,
        blk,
      ),
    )
  }
}

///|
/// Returns the total number of 4^d ZFP blocks required for `shape`.
pub fn block_count(shape : ZfpShape) -> Int32 {
  let (nx, ny, nz, nw) = shape.extents()
  let nbx = (nx + 3) / 4
  let nby = (ny + 3) / 4
  let nbz = (nz + 3) / 4
  let nbw = (nw + 3) / 4
  nbx * nby * nbz * nbw
}

///|
fn compute_block_linear_index(
  shape : ZfpShape,
  bx : Int32,
  by : Int32,
  bz : Int32,
  bw : Int32,
) -> Int32 raise ZfpError {
  let (nx, ny, nz, nw) = shape.extents()
  let nbx = (nx + 3) / 4
  let nby = (ny + 3) / 4
  let nbz = (nz + 3) / 4
  let nbw = (nw + 3) / 4
  if bx < 0 ||
    bx >= nbx ||
    by < 0 ||
    by >= nby ||
    bz < 0 ||
    bz >= nbz ||
    bw < 0 ||
    bw >= nbw {
    raise ZfpError::InvalidDimensions(
      "Block coordinates (\{bx}, \{by}, \{bz}, \{bw}) out of bounds (\{nbx}, \{nby}, \{nbz}, \{nbw})",
    )
  }
  ((bw * nbz + bz) * nby + by) * nbx + bx
}

///|
fn check_stream_truncation(
  stream : Bytes,
  hdr : ZfpHeader,
) -> Unit raise ZfpError {
  let blocks = block_count(hdr.shape)
  let min_total_bits = hdr.header_bits + blocks * hdr.params.minbits
  let avail_bits = stream.length() * 8
  if avail_bits < min_total_bits {
    raise ZfpError::TruncatedStream(
      "ZFP stream truncated: need at least \{min_total_bits} bits for \{blocks} blocks, got \{avail_bits}",
    )
  }
}

///|
/// Decodes a single 4^d `Float64` block at 0-based block coordinates `(bx, by, bz, bw)` in O(1)
/// directly from a `FixedRate` ZFP stream without decoding preceding blocks.
pub fn decompress_block_at_f64(
  stream : Bytes,
  bx : Int32,
  by : Int32,
  bz : Int32,
  bw : Int32,
) -> Array[Double] raise ZfpError {
  let r = BitReader::new(stream)
  let hdr = read_full_header(r)
  if hdr.scalar_type != ZfpType::Float64 {
    raise ZfpError::UnsupportedFormat(
      "Expected Float64 ZFP stream, got \{hdr.scalar_type.code()}",
    )
  }
  if hdr.params.minbits != hdr.params.maxbits {
    raise ZfpError::UnsupportedFormat(
      "Random-access block decode requires FixedRate mode (minbits == maxbits)",
    )
  }
  let idx = compute_block_linear_index(hdr.shape, bx, by, bz, bw)
  let bits_per_block = hdr.params.minbits
  let target_end_bits = hdr.header_bits + (idx + 1) * bits_per_block
  if stream.length() * 8 < target_end_bits {
    raise ZfpError::TruncatedStream(
      "Truncated stream for block \{idx}: need \{target_end_bits} bits, got \{stream.length() * 8}",
    )
  }
  r.skip(idx * bits_per_block)
  let dims = hdr.shape.dims()
  let blk = Array::make(1 << (2 * dims), 0.0)
  ignore(decode_float_block_64(r, hdr.params, dims, blk))
  blk
}

///|
/// Decodes a single 4^d `Float32` block at 0-based block coordinates `(bx, by, bz, bw)` in O(1)
/// directly from a `FixedRate` ZFP stream without decoding preceding blocks.
pub fn decompress_block_at_f32(
  stream : Bytes,
  bx : Int32,
  by : Int32,
  bz : Int32,
  bw : Int32,
) -> Array[Float] raise ZfpError {
  let r = BitReader::new(stream)
  let hdr = read_full_header(r)
  if hdr.scalar_type != ZfpType::Float32 {
    raise ZfpError::UnsupportedFormat(
      "Expected Float32 ZFP stream, got \{hdr.scalar_type.code()}",
    )
  }
  if hdr.params.minbits != hdr.params.maxbits {
    raise ZfpError::UnsupportedFormat(
      "Random-access block decode requires FixedRate mode (minbits == maxbits)",
    )
  }
  let idx = compute_block_linear_index(hdr.shape, bx, by, bz, bw)
  let bits_per_block = hdr.params.minbits
  let target_end_bits = hdr.header_bits + (idx + 1) * bits_per_block
  if stream.length() * 8 < target_end_bits {
    raise ZfpError::TruncatedStream(
      "Truncated stream for block \{idx}: need \{target_end_bits} bits, got \{stream.length() * 8}",
    )
  }
  r.skip(idx * bits_per_block)
  let dims = hdr.shape.dims()
  let blk = Array::make(1 << (2 * dims), (0.0 : Float))
  ignore(decode_float_block_32(r, hdr.params, dims, blk))
  blk
}

///|
/// Compresses a 1D-4D `Double` array into a headerless raw ZFP payload (`write_header=False` in zfpy).
pub fn compress_f64_raw(
  data : Array[Double],
  shape : ZfpShape,
  mode : ZfpMode,
) -> Bytes raise ZfpError {
  validate_shape_and_len(data.length(), shape)
  let params = resolve_params(mode, ZfpType::Float64, shape.dims())
  let w = BitWriter::new()
  compress_blocks_loop(data, shape, fn(blk, dims) {
    ignore(encode_float_block_64(w, params, dims, blk))
  })
  w.to_bytes()
}

///|
/// Decompresses a headerless raw ZFP payload into a `Float64` array given explicit `shape` and `mode`.
pub fn decompress_f64_raw(
  stream : Bytes,
  shape : ZfpShape,
  mode : ZfpMode,
) -> Array[Double] raise ZfpError {
  shape.validate()
  let params = resolve_params(mode, ZfpType::Float64, shape.dims())
  let blocks = block_count(shape)
  let min_bits = blocks * params.minbits
  if stream.length() * 8 < min_bits {
    raise ZfpError::TruncatedStream(
      "Raw Float64 stream truncated: need \{min_bits} bits, got \{stream.length() * 8}",
    )
  }
  let r = BitReader::new(stream)
  let out = Array::make(shape.element_count(), 0.0)
  decompress_blocks_loop(out, shape, fn(blk, dims) {
    ignore(decode_float_block_64(r, params, dims, blk))
  })
  r.align()
  out
}

///|
/// Compresses a 1D-4D `Float` array into a headerless raw ZFP payload (`write_header=False` in zfpy).
pub fn compress_f32_raw(
  data : Array[Float],
  shape : ZfpShape,
  mode : ZfpMode,
) -> Bytes raise ZfpError {
  validate_shape_and_len(data.length(), shape)
  let params = resolve_params(mode, ZfpType::Float32, shape.dims())
  let w = BitWriter::new()
  compress_blocks_loop(data, shape, fn(blk, dims) {
    ignore(encode_float_block_32(w, params, dims, blk))
  })
  w.to_bytes()
}

///|
/// Decompresses a headerless raw ZFP payload into a `Float32` array given explicit `shape` and `mode`.
pub fn decompress_f32_raw(
  stream : Bytes,
  shape : ZfpShape,
  mode : ZfpMode,
) -> Array[Float] raise ZfpError {
  shape.validate()
  let params = resolve_params(mode, ZfpType::Float32, shape.dims())
  let blocks = block_count(shape)
  let min_bits = blocks * params.minbits
  if stream.length() * 8 < min_bits {
    raise ZfpError::TruncatedStream(
      "Raw Float32 stream truncated: need \{min_bits} bits, got \{stream.length() * 8}",
    )
  }
  let r = BitReader::new(stream)
  let out = Array::make(shape.element_count(), (0.0 : Float))
  decompress_blocks_loop(out, shape, fn(blk, dims) {
    ignore(decode_float_block_32(r, params, dims, blk))
  })
  r.align()
  out
}

///|
/// Compresses a 1D-4D `Int32` array into a headerless raw ZFP payload (`write_header=False` in zfpy).
pub fn compress_i32_raw(
  data : Array[Int32],
  shape : ZfpShape,
  mode : ZfpMode,
) -> Bytes raise ZfpError {
  validate_shape_and_len(data.length(), shape)
  let params = resolve_params(mode, ZfpType::Int32, shape.dims())
  let w = BitWriter::new()
  compress_blocks_loop(data, shape, fn(blk, dims) {
    encode_int32_dispatch(w, params, dims, blk)
  })
  w.to_bytes()
}

///|
/// Decompresses a headerless raw ZFP payload into an `Int32` array given explicit `shape` and `mode`.
pub fn decompress_i32_raw(
  stream : Bytes,
  shape : ZfpShape,
  mode : ZfpMode,
) -> Array[Int32] raise ZfpError {
  shape.validate()
  let params = resolve_params(mode, ZfpType::Int32, shape.dims())
  let blocks = block_count(shape)
  let min_bits = blocks * params.minbits
  if stream.length() * 8 < min_bits {
    raise ZfpError::TruncatedStream(
      "Raw Int32 stream truncated: need \{min_bits} bits, got \{stream.length() * 8}",
    )
  }
  let r = BitReader::new(stream)
  let out = Array::make(shape.element_count(), 0)
  decompress_blocks_loop(out, shape, fn(blk, dims) {
    decode_int32_dispatch(r, params, dims, blk)
  })
  r.align()
  out
}

///|
/// Compresses a 1D-4D `Int64` array into a headerless raw ZFP payload (`write_header=False` in zfpy).
pub fn compress_i64_raw(
  data : Array[Int64],
  shape : ZfpShape,
  mode : ZfpMode,
) -> Bytes raise ZfpError {
  validate_shape_and_len(data.length(), shape)
  let params = resolve_params(mode, ZfpType::Int64, shape.dims())
  let w = BitWriter::new()
  compress_blocks_loop(data, shape, fn(blk, dims) {
    encode_int64_dispatch(w, params, dims, blk)
  })
  w.to_bytes()
}

///|
/// Decompresses a headerless raw ZFP payload into an `Int64` array given explicit `shape` and `mode`.
pub fn decompress_i64_raw(
  stream : Bytes,
  shape : ZfpShape,
  mode : ZfpMode,
) -> Array[Int64] raise ZfpError {
  shape.validate()
  let params = resolve_params(mode, ZfpType::Int64, shape.dims())
  let blocks = block_count(shape)
  let min_bits = blocks * params.minbits
  if stream.length() * 8 < min_bits {
    raise ZfpError::TruncatedStream(
      "Raw Int64 stream truncated: need \{min_bits} bits, got \{stream.length() * 8}",
    )
  }
  let r = BitReader::new(stream)
  let out = Array::make(shape.element_count(), 0L)
  decompress_blocks_loop(out, shape, fn(blk, dims) {
    decode_int64_dispatch(r, params, dims, blk)
  })
  r.align()
  out
}

///|
/// Compresses a 1D-4D `Double` array into a self-describing ZFP codec v5 byte stream.
pub fn compress_f64(
  data : Array[Double],
  shape : ZfpShape,
  mode : ZfpMode,
) -> Bytes raise ZfpError {
  validate_shape_and_len(data.length(), shape)
  let params = resolve_params(mode, ZfpType::Float64, shape.dims())
  let w = BitWriter::new()
  ignore(write_full_header(w, ZfpType::Float64, shape, params))
  compress_blocks_loop(data, shape, fn(blk, dims) {
    ignore(encode_float_block_64(w, params, dims, blk))
  })
  w.to_bytes()
}

///|
/// Decompresses a self-describing ZFP stream containing `Float64` values.
pub fn decompress_f64(
  stream : Bytes,
) -> (Array[Double], ZfpShape, ZfpHeader) raise ZfpError {
  let r = BitReader::new(stream)
  let hdr = read_full_header(r)
  if hdr.scalar_type != ZfpType::Float64 {
    raise ZfpError::UnsupportedFormat(
      "Expected Float64 ZFP stream, got \{hdr.scalar_type.code()}",
    )
  }
  check_stream_truncation(stream, hdr)
  let out = Array::make(hdr.shape.element_count(), 0.0)
  decompress_blocks_loop(out, hdr.shape, fn(blk, dims) {
    ignore(decode_float_block_64(r, hdr.params, dims, blk))
  })
  r.align()
  (out, hdr.shape, hdr)
}

///|
/// Compresses a 1D-4D `Float` array into a self-describing ZFP codec v5 byte stream.
pub fn compress_f32(
  data : Array[Float],
  shape : ZfpShape,
  mode : ZfpMode,
) -> Bytes raise ZfpError {
  validate_shape_and_len(data.length(), shape)
  let params = resolve_params(mode, ZfpType::Float32, shape.dims())
  let w = BitWriter::new()
  ignore(write_full_header(w, ZfpType::Float32, shape, params))
  compress_blocks_loop(data, shape, fn(blk, dims) {
    ignore(encode_float_block_32(w, params, dims, blk))
  })
  w.to_bytes()
}

///|
/// Decompresses a self-describing ZFP stream containing `Float32` values.
pub fn decompress_f32(
  stream : Bytes,
) -> (Array[Float], ZfpShape, ZfpHeader) raise ZfpError {
  let r = BitReader::new(stream)
  let hdr = read_full_header(r)
  if hdr.scalar_type != ZfpType::Float32 {
    raise ZfpError::UnsupportedFormat(
      "Expected Float32 ZFP stream, got \{hdr.scalar_type.code()}",
    )
  }
  check_stream_truncation(stream, hdr)
  let out = Array::make(hdr.shape.element_count(), (0.0 : Float))
  decompress_blocks_loop(out, hdr.shape, fn(blk, dims) {
    ignore(decode_float_block_32(r, hdr.params, dims, blk))
  })
  r.align()
  (out, hdr.shape, hdr)
}

///|
/// Compresses a 1D-4D `Int` (`Int32`) array into a self-describing ZFP codec v5 byte stream.
pub fn compress_i32(
  data : Array[Int32],
  shape : ZfpShape,
  mode : ZfpMode,
) -> Bytes raise ZfpError {
  validate_shape_and_len(data.length(), shape)
  let params = resolve_params(mode, ZfpType::Int32, shape.dims())
  let w = BitWriter::new()
  ignore(write_full_header(w, ZfpType::Int32, shape, params))
  compress_blocks_loop(data, shape, fn(blk, dims) {
    encode_int32_dispatch(w, params, dims, blk)
  })
  w.to_bytes()
}

///|
/// Decompresses a self-describing ZFP stream containing `Int32` values.
pub fn decompress_i32(
  stream : Bytes,
) -> (Array[Int32], ZfpShape, ZfpHeader) raise ZfpError {
  let r = BitReader::new(stream)
  let hdr = read_full_header(r)
  if hdr.scalar_type != ZfpType::Int32 {
    raise ZfpError::UnsupportedFormat(
      "Expected Int32 ZFP stream, got \{hdr.scalar_type.code()}",
    )
  }
  check_stream_truncation(stream, hdr)
  let out = Array::make(hdr.shape.element_count(), 0)
  decompress_blocks_loop(out, hdr.shape, fn(blk, dims) {
    decode_int32_dispatch(r, hdr.params, dims, blk)
  })
  r.align()
  (out, hdr.shape, hdr)
}

///|
/// Compresses a 1D-4D `Int64` array into a self-describing ZFP codec v5 byte stream.
pub fn compress_i64(
  data : Array[Int64],
  shape : ZfpShape,
  mode : ZfpMode,
) -> Bytes raise ZfpError {
  validate_shape_and_len(data.length(), shape)
  let params = resolve_params(mode, ZfpType::Int64, shape.dims())
  let w = BitWriter::new()
  ignore(write_full_header(w, ZfpType::Int64, shape, params))
  compress_blocks_loop(data, shape, fn(blk, dims) {
    encode_int64_dispatch(w, params, dims, blk)
  })
  w.to_bytes()
}

///|
/// Decompresses a self-describing ZFP stream containing `Int64` values.
pub fn decompress_i64(
  stream : Bytes,
) -> (Array[Int64], ZfpShape, ZfpHeader) raise ZfpError {
  let r = BitReader::new(stream)
  let hdr = read_full_header(r)
  if hdr.scalar_type != ZfpType::Int64 {
    raise ZfpError::UnsupportedFormat(
      "Expected Int64 ZFP stream, got \{hdr.scalar_type.code()}",
    )
  }
  check_stream_truncation(stream, hdr)
  let out = Array::make(hdr.shape.element_count(), 0L)
  decompress_blocks_loop(out, hdr.shape, fn(blk, dims) {
    decode_int64_dispatch(r, hdr.params, dims, blk)
  })
  r.align()
  (out, hdr.shape, hdr)
}

///|
/// Computes compression ratio and reconstruction accuracy metrics for two `Double` arrays.
pub fn compute_error_metrics_f64(
  orig : Array[Double],
  recon : Array[Double],
  compressed_bytes : Int32,
) -> ZfpMetrics raise ZfpError {
  if orig.length() != recon.length() || orig.is_empty() {
    raise ZfpError::InvalidInputLength(
      "Metric arrays must be non-empty and equal length",
    )
  }
  let n = orig.length()
  let mut max_err = 0.0
  let mut sq_sum = 0.0
  let mut min_v = orig[0]
  let mut max_v = orig[0]
  let mut exact = true
  for i = 0; i < n; i = i + 1 {
    let a = orig[i]
    let b = recon[i]
    if a < min_v {
      min_v = a
    }
    if a > max_v {
      max_v = a
    }
    if a.reinterpret_as_uint64() != b.reinterpret_as_uint64() &&
      !(a == 0.0 && b == 0.0) {
      exact = false
    }
    let err = (a - b).abs()
    if err > max_err {
      max_err = err
    }
    sq_sum += err * err
  }
  let rmse = (sq_sum / n.to_double()).sqrt()
  let range = max_v - min_v
  let psnr_db = if rmse == 0.0 || range == 0.0 {
    999.0
  } else {
    20.0 * @math.log10(range / rmse)
  }
  let raw_bytes = n * 8
  let ratio = if compressed_bytes > 0 {
    raw_bytes.to_double() / compressed_bytes.to_double()
  } else {
    0.0
  }
  {
    element_count: n,
    uncompressed_bytes: raw_bytes,
    compressed_bytes,
    compression_ratio: ratio,
    max_abs_error: max_err,
    rmse,
    psnr_db,
    exact_match: exact,
  }
}

///|
/// Computes compression ratio and reconstruction accuracy metrics for two `Float` arrays.
pub fn compute_error_metrics_f32(
  orig : Array[Float],
  recon : Array[Float],
  compressed_bytes : Int32,
) -> ZfpMetrics raise ZfpError {
  if orig.length() != recon.length() || orig.is_empty() {
    raise ZfpError::InvalidInputLength(
      "Metric arrays must be non-empty and equal length",
    )
  }
  let n = orig.length()
  let mut max_err = 0.0
  let mut sq_sum = 0.0
  let mut min_v = orig[0].to_double()
  let mut max_v = orig[0].to_double()
  let mut exact = true
  for i = 0; i < n; i = i + 1 {
    let a = orig[i]
    let b = recon[i]
    let ad = a.to_double()
    let bd = b.to_double()
    if ad < min_v {
      min_v = ad
    }
    if ad > max_v {
      max_v = ad
    }
    if a.reinterpret_as_uint() != b.reinterpret_as_uint() &&
      !(ad == 0.0 && bd == 0.0) {
      exact = false
    }
    let err = (ad - bd).abs()
    if err > max_err {
      max_err = err
    }
    sq_sum += err * err
  }
  let rmse = (sq_sum / n.to_double()).sqrt()
  let range = max_v - min_v
  let psnr_db = if rmse == 0.0 || range == 0.0 {
    999.0
  } else {
    20.0 * @math.log10(range / rmse)
  }
  let raw_bytes = n * 4
  let ratio = if compressed_bytes > 0 {
    raw_bytes.to_double() / compressed_bytes.to_double()
  } else {
    0.0
  }
  {
    element_count: n,
    uncompressed_bytes: raw_bytes,
    compressed_bytes,
    compression_ratio: ratio,
    max_abs_error: max_err,
    rmse,
    psnr_db,
    exact_match: exact,
  }
}
