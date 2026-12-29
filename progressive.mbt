///|
/// Progressive / bit-budgeted truncation decoding for 1D-4D ZFP streams.
///
/// Safely decodes either:
/// 1. A physically truncated byte prefix of a ZFP stream without failing with `TruncatedStream`
///    (only corrupted/truncated headers raise errors), OR
/// 2. A full ZFP stream (`Reversible`, `FixedPrecision`, `FixedAccuracy`, `FixedRate`) under a
///    per-block `budget_ratio` (`0.0 < budget_ratio <= 1.0`) and/or `max_planes` bit-plane cap,
///    producing coarse-to-fine approximations with monotonically decreasing RMSE.

///|
/// Single point on a progressive rate-distortion curve.
#derive(Eq, @debug.Debug)
pub(all) struct ProgressivePoint {
  budget_ratio : Double
  target_bytes : Int32
  rmse : Double
  max_abs_error : Double
  psnr_db : Double
}

///|
fn reader_at_bit(stream : Bytes, bit_pos : Int32) -> BitReader {
  let r = BitReader::new(stream)
  r.skip(bit_pos)
  r
}

///|
fn validate_progressive_args(
  budget_ratio : Double,
  max_planes : Int32,
) -> Unit raise ZfpError {
  if budget_ratio <= 0.0 ||
    budget_ratio > 1.0 ||
    budget_ratio.is_nan() ||
    budget_ratio.is_inf() {
    raise ZfpError::InvalidParameters(
      "budget_ratio must be in (0.0, 1.0], got \{budget_ratio}",
    )
  }
  if max_planes <= 0 {
    raise ZfpError::InvalidParameters(
      "max_planes must be > 0, got \{max_planes}",
    )
  }
}

///|
fn compute_budget_bits(full_bits : Int32, budget_ratio : Double) -> Int32 {
  if full_bits <= 0 {
    return 0
  }
  if budget_ratio >= 1.0 {
    return full_bits
  }
  let scaled = @math.floor(full_bits.to_double() * budget_ratio + 0.5).to_int()
  if scaled < 1 {
    1
  } else if scaled > full_bits {
    full_bits
  } else {
    scaled
  }
}

///|
/// Decodes one `Float64` block progressively; returns `(next_bit_pos, hit_eof)`.
fn decode_progressive_block_64(
  stream : Bytes,
  avail_bits : Int32,
  bit_pos : Int32,
  params : ZfpParams,
  dims : Int32,
  budget_ratio : Double,
  max_planes : Int32,
  fblock : Array[Double],
) -> (Int32, Bool) {
  let size = 1 << (2 * dims)
  for i = 0; i < size; i = i + 1 {
    fblock[i] = 0.0
  }
  if bit_pos >= avail_bits {
    return (avail_bits, true)
  }

  // Fixed-rate streams have constant per-block bit stride, enabling exact per-block truncation.
  if params.minbits == params.maxbits {
    let block_bits = params.minbits
    let phys_avail = min_i(block_bits, avail_bits - bit_pos)
    let allowed = min_i(
      phys_avail,
      compute_budget_bits(block_bits, budget_ratio),
    )
    let next_pos = bit_pos + block_bits
    let hit_eof = next_pos > avail_bits
    if allowed <= 1 {
      return (min_i(next_pos, avail_bits), hit_eof)
    }
    let r = reader_at_bit(stream, bit_pos)
    if r.read_bit() == 0 {
      return (min_i(next_pos, avail_bits), hit_eof)
    }
    if allowed < 1 + 11 {
      return (min_i(next_pos, avail_bits), hit_eof)
    }
    let emax = r.read_bits(11).to_int() - 1023
    let maxprec = min_i(
      max_planes,
      precision_limit(emax, params.maxprec, params.minexp, dims),
    )
    let maxb = allowed - 12
    if maxb > 0 && maxprec > 0 {
      let iblock = Array::make(size, 0L)
      ignore(decode_int_block_64(r, 0, maxb, maxprec, dims, iblock))
      inv_cast_f64(iblock, fblock, size, emax)
    }
    return (min_i(next_pos, avail_bits), hit_eof)
  }

  // Reversible mode
  if params.is_reversible() {
    let r = reader_at_bit(stream, bit_pos)
    if r.read_bit() == 0 {
      return (bit_pos + 1, false)
    }
    if bit_pos + 2 > avail_bits {
      return (avail_bits, true)
    }
    if r.read_bit() != 0 {
      // IEEE-754 bit reinterpret block (mode 3)
      if bit_pos + 8 > avail_bits {
        return (avail_bits, true)
      }
      let r_probe = reader_at_bit(stream, bit_pos + 2)
      let iblock = Array::make(size, 0L)
      let minb = params.minbits - min_i(2, params.minbits)
      let maxb = params.maxbits - 2
      ignore(rev_decode_int_block_64(r_probe, minb, maxb, dims, iblock))
      let end_pos = r_probe.rtell()
      if end_pos > avail_bits {
        return (avail_bits, true)
      }
      // Reinterpret paths do not support partial bit-plane truncation safely without corrupting
      // IEEE exponent bits; emit full block only at full budget, otherwise keep zeroed.
      if budget_ratio >= 1.0 && max_planes >= 64 {
        rev_inv_reinterpret_f64(iblock, fblock, size)
      }
      return (end_pos, false)
    }
    // Normal block floating-point reversible path (mode 1): 2 + 11 + 6 = 19 header bits
    if bit_pos + 19 > avail_bits {
      return (avail_bits, true)
    }
    let emax = r.read_bits(11).to_int() - 1023
    let prec = r.read_bits(6).to_int() + 1
    let plane_start = bit_pos + 19
    let r_probe = reader_at_bit(stream, plane_start)
    let u_dummy = Array::make(size, 0UL)
    let maxb = params.maxbits - 19
    let full_plane_bits = decode_ints_64(r_probe, maxb, prec, u_dummy, size)
    let plane_end = plane_start + full_plane_bits
    let eff_prec = min_i(prec, max_planes)
    if plane_end <= avail_bits {
      let budget_bits = compute_budget_bits(full_plane_bits, budget_ratio)
      let r_dec = reader_at_bit(stream, plane_start)
      let ublock = Array::make(size, 0UL)
      ignore(decode_ints_64(r_dec, budget_bits, eff_prec, ublock, size))
      let perm = perm_for_dims(dims)
      let iblock = Array::make(size, 0L)
      for i = 0; i < size; i = i + 1 {
        iblock[perm[i]] = uint2int64(ublock[i])
      }
      rev_inv_xform_i64(iblock, dims)
      rev_inv_cast_f64(iblock, fblock, size, emax)
      return (plane_end, false)
    } else {
      let rem_bits = min_i(maxb, avail_bits - plane_start)
      if rem_bits > 0 && eff_prec > 0 {
        let r_dec = reader_at_bit(stream, plane_start)
        let ublock = Array::make(size, 0UL)
        ignore(decode_ints_64(r_dec, rem_bits, eff_prec, ublock, size))
        let perm = perm_for_dims(dims)
        let iblock = Array::make(size, 0L)
        for i = 0; i < size; i = i + 1 {
          iblock[perm[i]] = uint2int64(ublock[i])
        }
        rev_inv_xform_i64(iblock, dims)
        rev_inv_cast_f64(iblock, fblock, size, emax)
      }
      return (avail_bits, true)
    }
  }

  // Variable-length lossy modes (FixedPrecision, FixedAccuracy, Expert)
  let r = reader_at_bit(stream, bit_pos)
  if r.read_bit() == 0 {
    let end_pos = bit_pos + max_i(1, params.minbits)
    return (min_i(end_pos, avail_bits), end_pos > avail_bits)
  }
  if bit_pos + 12 > avail_bits {
    return (avail_bits, true)
  }
  let emax = r.read_bits(11).to_int() - 1023
  let block_maxprec = precision_limit(emax, params.maxprec, params.minexp, dims)
  let plane_start = bit_pos + 12
  let minb = params.minbits - min_i(12, params.minbits)
  let maxb = params.maxbits - 12
  let r_probe = reader_at_bit(stream, plane_start)
  let u_dummy = Array::make(size, 0UL)
  let mut full_plane_bits = decode_ints_64(
    r_probe, maxb, block_maxprec, u_dummy, size,
  )
  if full_plane_bits < minb {
    full_plane_bits = minb
  }
  let plane_end = plane_start + full_plane_bits
  let eff_prec = min_i(block_maxprec, max_planes)
  if plane_end <= avail_bits {
    let budget_bits = compute_budget_bits(full_plane_bits, budget_ratio)
    if budget_bits > 0 && eff_prec > 0 {
      let r_dec = reader_at_bit(stream, plane_start)
      let ublock = Array::make(size, 0UL)
      ignore(decode_ints_64(r_dec, budget_bits, eff_prec, ublock, size))
      let perm = perm_for_dims(dims)
      let iblock = Array::make(size, 0L)
      for i = 0; i < size; i = i + 1 {
        iblock[perm[i]] = uint2int64(ublock[i])
      }
      inv_xform_i64(iblock, dims)
      inv_cast_f64(iblock, fblock, size, emax)
    }
    (plane_end, false)
  } else {
    let rem_bits = min_i(maxb, avail_bits - plane_start)
    if rem_bits > 0 && eff_prec > 0 {
      let r_dec = reader_at_bit(stream, plane_start)
      let ublock = Array::make(size, 0UL)
      ignore(decode_ints_64(r_dec, rem_bits, eff_prec, ublock, size))
      let perm = perm_for_dims(dims)
      let iblock = Array::make(size, 0L)
      for i = 0; i < size; i = i + 1 {
        iblock[perm[i]] = uint2int64(ublock[i])
      }
      inv_xform_i64(iblock, dims)
      inv_cast_f64(iblock, fblock, size, emax)
    }
    (avail_bits, true)
  }
}

///|
/// Decodes one `Float32` block progressively; returns `(next_bit_pos, hit_eof)`.
fn decode_progressive_block_32(
  stream : Bytes,
  avail_bits : Int32,
  bit_pos : Int32,
  params : ZfpParams,
  dims : Int32,
  budget_ratio : Double,
  max_planes : Int32,
  fblock : Array[Float],
) -> (Int32, Bool) {
  let size = 1 << (2 * dims)
  for i = 0; i < size; i = i + 1 {
    fblock[i] = 0.0F
  }
  if bit_pos >= avail_bits {
    return (avail_bits, true)
  }

  if params.minbits == params.maxbits {
    let block_bits = params.minbits
    let phys_avail = min_i(block_bits, avail_bits - bit_pos)
    let allowed = min_i(
      phys_avail,
      compute_budget_bits(block_bits, budget_ratio),
    )
    let next_pos = bit_pos + block_bits
    let hit_eof = next_pos > avail_bits
    if allowed <= 1 {
      return (min_i(next_pos, avail_bits), hit_eof)
    }
    let r = reader_at_bit(stream, bit_pos)
    if r.read_bit() == 0 {
      return (min_i(next_pos, avail_bits), hit_eof)
    }
    if allowed < 9 {
      return (min_i(next_pos, avail_bits), hit_eof)
    }
    let emax = r.read_bits(8).to_int() - 127
    let maxprec = min_i(
      max_planes,
      precision_limit(emax, params.maxprec, params.minexp, dims),
    )
    let maxb = allowed - 9
    if maxb > 0 && maxprec > 0 {
      let iblock = Array::make(size, 0)
      ignore(decode_int_block_32(r, 0, maxb, maxprec, dims, iblock))
      inv_cast_f32(iblock, fblock, size, emax)
    }
    return (min_i(next_pos, avail_bits), hit_eof)
  }

  if params.is_reversible() {
    let r = reader_at_bit(stream, bit_pos)
    if r.read_bit() == 0 {
      return (bit_pos + 1, false)
    }
    if bit_pos + 2 > avail_bits {
      return (avail_bits, true)
    }
    if r.read_bit() != 0 {
      if bit_pos + 7 > avail_bits {
        return (avail_bits, true)
      }
      let r_probe = reader_at_bit(stream, bit_pos + 2)
      let iblock = Array::make(size, 0)
      let minb = params.minbits - min_i(2, params.minbits)
      let maxb = params.maxbits - 2
      ignore(rev_decode_int_block_32(r_probe, minb, maxb, dims, iblock))
      let end_pos = r_probe.rtell()
      if end_pos > avail_bits {
        return (avail_bits, true)
      }
      if budget_ratio >= 1.0 && max_planes >= 32 {
        rev_inv_reinterpret_f32(iblock, fblock, size)
      }
      return (end_pos, false)
    }
    // Mode 1: 2 + 8 + 5 = 15 header bits
    if bit_pos + 15 > avail_bits {
      return (avail_bits, true)
    }
    let emax = r.read_bits(8).to_int() - 127
    let prec = r.read_bits(5).to_int() + 1
    let plane_start = bit_pos + 15
    let r_probe = reader_at_bit(stream, plane_start)
    let u_dummy = Array::make(size, 0U)
    let maxb = params.maxbits - 15
    let full_plane_bits = decode_ints_32(r_probe, maxb, prec, u_dummy, size)
    let plane_end = plane_start + full_plane_bits
    let eff_prec = min_i(prec, max_planes)
    if plane_end <= avail_bits {
      let budget_bits = compute_budget_bits(full_plane_bits, budget_ratio)
      let r_dec = reader_at_bit(stream, plane_start)
      let ublock = Array::make(size, 0U)
      ignore(decode_ints_32(r_dec, budget_bits, eff_prec, ublock, size))
      let perm = perm_for_dims(dims)
      let iblock = Array::make(size, 0)
      for i = 0; i < size; i = i + 1 {
        iblock[perm[i]] = uint2int32(ublock[i])
      }
      rev_inv_xform_i32(iblock, dims)
      rev_inv_cast_f32(iblock, fblock, size, emax)
      return (plane_end, false)
    } else {
      let rem_bits = min_i(maxb, avail_bits - plane_start)
      if rem_bits > 0 && eff_prec > 0 {
        let r_dec = reader_at_bit(stream, plane_start)
        let ublock = Array::make(size, 0U)
        ignore(decode_ints_32(r_dec, rem_bits, eff_prec, ublock, size))
        let perm = perm_for_dims(dims)
        let iblock = Array::make(size, 0)
        for i = 0; i < size; i = i + 1 {
          iblock[perm[i]] = uint2int32(ublock[i])
        }
        rev_inv_xform_i32(iblock, dims)
        rev_inv_cast_f32(iblock, fblock, size, emax)
      }
      return (avail_bits, true)
    }
  }

  let r = reader_at_bit(stream, bit_pos)
  if r.read_bit() == 0 {
    let end_pos = bit_pos + max_i(1, params.minbits)
    return (min_i(end_pos, avail_bits), end_pos > avail_bits)
  }
  if bit_pos + 9 > avail_bits {
    return (avail_bits, true)
  }
  let emax = r.read_bits(8).to_int() - 127
  let block_maxprec = precision_limit(emax, params.maxprec, params.minexp, dims)
  let plane_start = bit_pos + 9
  let minb = params.minbits - min_i(9, params.minbits)
  let maxb = params.maxbits - 9
  let r_probe = reader_at_bit(stream, plane_start)
  let u_dummy = Array::make(size, 0U)
  let mut full_plane_bits = decode_ints_32(
    r_probe, maxb, block_maxprec, u_dummy, size,
  )
  if full_plane_bits < minb {
    full_plane_bits = minb
  }
  let plane_end = plane_start + full_plane_bits
  let eff_prec = min_i(block_maxprec, max_planes)
  if plane_end <= avail_bits {
    let budget_bits = compute_budget_bits(full_plane_bits, budget_ratio)
    if budget_bits > 0 && eff_prec > 0 {
      let r_dec = reader_at_bit(stream, plane_start)
      let ublock = Array::make(size, 0U)
      ignore(decode_ints_32(r_dec, budget_bits, eff_prec, ublock, size))
      let perm = perm_for_dims(dims)
      let iblock = Array::make(size, 0)
      for i = 0; i < size; i = i + 1 {
        iblock[perm[i]] = uint2int32(ublock[i])
      }
      inv_xform_i32(iblock, dims)
      inv_cast_f32(iblock, fblock, size, emax)
    }
    (plane_end, false)
  } else {
    let rem_bits = min_i(maxb, avail_bits - plane_start)
    if rem_bits > 0 && eff_prec > 0 {
      let r_dec = reader_at_bit(stream, plane_start)
      let ublock = Array::make(size, 0U)
      ignore(decode_ints_32(r_dec, rem_bits, eff_prec, ublock, size))
      let perm = perm_for_dims(dims)
      let iblock = Array::make(size, 0)
      for i = 0; i < size; i = i + 1 {
        iblock[perm[i]] = uint2int32(ublock[i])
      }
      inv_xform_i32(iblock, dims)
      inv_cast_f32(iblock, fblock, size, emax)
    }
    (avail_bits, true)
  }
}

///|
/// Progressively decodes a `Float64` ZFP stream under `budget_ratio` and/or `max_planes`.
/// Safely handles physically truncated stream prefixes (only invalid/truncated headers raise errors).
pub fn decompress_progressive_f64(
  stream : Bytes,
  budget_ratio~ : Double = 1.0,
  max_planes~ : Int32 = 64,
) -> (Array[Double], ZfpShape, ZfpHeader) raise ZfpError {
  validate_progressive_args(budget_ratio, max_planes)
  let r_hdr = BitReader::new(stream)
  let hdr = read_full_header(r_hdr)
  if hdr.scalar_type != ZfpType::Float64 {
    raise ZfpError::UnsupportedFormat(
      "Expected Float64 ZFP stream, got \{hdr.scalar_type.code()}",
    )
  }
  let avail_bits = stream.length() * 8
  let mut bit_pos = hdr.header_bits
  let mut hit_eof = false
  let out = Array::make(hdr.shape.element_count(), 0.0)
  decompress_blocks_loop(out, hdr.shape, fn(blk, dims) {
    if hit_eof {
      return
    }
    let (next_pos, eof) = decode_progressive_block_64(
      stream,
      avail_bits,
      bit_pos,
      hdr.params,
      dims,
      budget_ratio,
      max_planes,
      blk,
    )
    bit_pos = next_pos
    hit_eof = eof
  })
  (out, hdr.shape, hdr)
}

///|
/// Progressively decodes a `Float32` ZFP stream under `budget_ratio` and/or `max_planes`.
/// Safely handles physically truncated stream prefixes (only invalid/truncated headers raise errors).
pub fn decompress_progressive_f32(
  stream : Bytes,
  budget_ratio~ : Double = 1.0,
  max_planes~ : Int32 = 64,
) -> (Array[Float], ZfpShape, ZfpHeader) raise ZfpError {
  validate_progressive_args(budget_ratio, max_planes)
  let r_hdr = BitReader::new(stream)
  let hdr = read_full_header(r_hdr)
  if hdr.scalar_type != ZfpType::Float32 {
    raise ZfpError::UnsupportedFormat(
      "Expected Float32 ZFP stream, got \{hdr.scalar_type.code()}",
    )
  }
  let avail_bits = stream.length() * 8
  let mut bit_pos = hdr.header_bits
  let mut hit_eof = false
  let out = Array::make(hdr.shape.element_count(), 0.0F)
  decompress_blocks_loop(out, hdr.shape, fn(blk, dims) {
    if hit_eof {
      return
    }
    let (next_pos, eof) = decode_progressive_block_32(
      stream,
      avail_bits,
      bit_pos,
      hdr.params,
      dims,
      budget_ratio,
      max_planes,
      blk,
    )
    bit_pos = next_pos
    hit_eof = eof
  })
  (out, hdr.shape, hdr)
}

///|
/// Evaluates a rate-distortion curve over increasing `budget_ratio` checkpoints for a `Float64` stream.
pub fn progressive_rate_curve(
  orig : Array[Double],
  stream : Bytes,
  ratios : Array[Double],
) -> Array[ProgressivePoint] raise ZfpError {
  let pts : Array[ProgressivePoint] = Array(capacity=ratios.length())
  for ratio in ratios {
    let (recon, shape, _) = decompress_progressive_f64(
      stream,
      budget_ratio=ratio,
    )
    if orig.length() != shape.element_count() {
      raise ZfpError::InvalidInputLength(
        "Original array length \{orig.length()} != stream element count \{shape.element_count()}",
      )
    }
    let target_bytes = max_i(
      1,
      @math.ceil(stream.length().to_double() * ratio).to_int(),
    )
    let m = compute_error_metrics_f64(orig, recon, target_bytes)
    pts.push({
      budget_ratio: ratio,
      target_bytes,
      rmse: m.rmse,
      max_abs_error: m.max_abs_error,
      psnr_db: m.psnr_db,
    })
  }
  pts
}
