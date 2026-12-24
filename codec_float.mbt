///|
const EBITS_F32 : Int32 = 8

///|
const EBIAS_F32 : Int32 = 127

///|
const EBITS_F64 : Int32 = 11

///|
const EBIAS_F64 : Int32 = 1023

///|
const TCMASK_32 : UInt32 = 0x7FFFFFFFU

///|
const TCMASK_64 : UInt64 = 0x7FFFFFFFFFFFFFFFUL

///|
fn precision_limit(
  maxexp : Int32,
  maxprec : Int32,
  minexp : Int32,
  dims : Int32,
) -> Int32 {
  let raw = maxexp - minexp + 2 * dims + 2
  let bounded = if raw < 0 { 0 } else { raw }
  min_i(maxprec, bounded)
}

///|
fn exponent_f64(x : Double) -> Int32 {
  if x > 0.0 {
    let (_, e) = zfp_frexp(x)
    max_i(e, 1 - EBIAS_F64)
  } else {
    -EBIAS_F64
  }
}

///|
fn exponent_block_f64(p : Array[Double], n : Int32) -> Int32 {
  let mut max_val = 0.0
  for i = 0; i < n; i = i + 1 {
    let f = p[i].abs()
    if max_val < f {
      max_val = f
    }
  }
  exponent_f64(max_val)
}

///|
fn fwd_cast_f64(
  iblock : Array[Int64],
  fblock : Array[Double],
  n : Int32,
  emax : Int32,
) -> Unit {
  let s = zfp_ldexp(1.0, 62 - emax)
  for i = 0; i < n; i = i + 1 {
    iblock[i] = (s * fblock[i]).to_int64()
  }
}

///|
fn inv_cast_f64(
  iblock : Array[Int64],
  fblock : Array[Double],
  n : Int32,
  emax : Int32,
) -> Unit {
  let s = zfp_ldexp(1.0, emax - 62)
  for i = 0; i < n; i = i + 1 {
    fblock[i] = s * iblock[i].to_double()
  }
}

///|
fn rev_fwd_cast_f64(
  iblock : Array[Int64],
  fblock : Array[Double],
  n : Int32,
  emax : Int32,
) -> Unit {
  if emax != -EBIAS_F64 {
    fwd_cast_f64(iblock, fblock, n, emax)
  } else {
    for i = 0; i < n; i = i + 1 {
      iblock[i] = 0L
    }
  }
}

///|
fn rev_inv_cast_f64(
  iblock : Array[Int64],
  fblock : Array[Double],
  n : Int32,
  emax : Int32,
) -> Unit {
  if emax != -EBIAS_F64 {
    inv_cast_f64(iblock, fblock, n, emax)
  } else {
    for i = 0; i < n; i = i + 1 {
      fblock[i] = 0.0
    }
  }
}

///|
fn rev_fwd_reversible_f64(
  iblock : Array[Int64],
  fblock : Array[Double],
  n : Int32,
  emax : Int32,
) -> Bool {
  let gblock = Array::make(n, 0.0)
  rev_inv_cast_f64(iblock, gblock, n, emax)
  for i = 0; i < n; i = i + 1 {
    if fblock[i].reinterpret_as_uint64() != gblock[i].reinterpret_as_uint64() {
      return false
    }
  }
  true
}

///|
fn rev_fwd_reinterpret_f64(
  iblock : Array[Int64],
  fblock : Array[Double],
  n : Int32,
) -> Unit {
  for i = 0; i < n; i = i + 1 {
    let x = fblock[i].reinterpret_as_int64()
    iblock[i] = if x < 0L {
      (x.reinterpret_as_uint64() ^ TCMASK_64).reinterpret_as_int64()
    } else {
      x
    }
  }
}

///|
fn rev_inv_reinterpret_f64(
  iblock : Array[Int64],
  fblock : Array[Double],
  n : Int32,
) -> Unit {
  for i = 0; i < n; i = i + 1 {
    let x = iblock[i]
    let sm = if x < 0L {
      (x.reinterpret_as_uint64() ^ TCMASK_64).reinterpret_as_int64()
    } else {
      x
    }
    fblock[i] = sm.reinterpret_as_double()
  }
}

///|
pub fn encode_float_block_64(
  w : BitWriter,
  params : ZfpParams,
  dims : Int32,
  fblock : Array[Double],
) -> Int32 {
  let size = 1 << (2 * dims)
  if params.is_reversible() {
    let iblock = Array::make(size, 0L)
    let emax = exponent_block_f64(fblock, size)
    rev_fwd_cast_f64(iblock, fblock, size, emax)
    let mut bits = 0
    if rev_fwd_reversible_f64(iblock, fblock, size, emax) {
      let e = emax + EBIAS_F64
      if e != 0 {
        bits += 2 + EBITS_F64
        ignore(w.write_bits(1UL, 2))
        ignore(w.write_bits(e.to_uint64(), EBITS_F64))
      } else {
        w.write_bit(0)
        return 1
      }
    } else {
      rev_fwd_reinterpret_f64(iblock, fblock, size)
      bits += 2
      ignore(w.write_bits(3UL, 2))
    }
    let minb = params.minbits - min_i(bits, params.minbits)
    let maxb = params.maxbits - bits
    bits += rev_encode_int_block_64(w, minb, maxb, params.maxprec, dims, iblock)
    return bits
  }
  let mut bits = 1
  let emax = exponent_block_f64(fblock, size)
  let maxprec = precision_limit(emax, params.maxprec, params.minexp, dims)
  let e = if maxprec != 0 { emax + EBIAS_F64 } else { 0 }
  if e != 0 {
    bits += EBITS_F64
    ignore(w.write_bits((2 * e + 1).to_uint64(), bits))
    let iblock = Array::make(size, 0L)
    fwd_cast_f64(iblock, fblock, size, emax)
    let minb = params.minbits - min_i(bits, params.minbits)
    let maxb = params.maxbits - bits
    bits += encode_int_block_64(w, minb, maxb, maxprec, dims, iblock)
  } else {
    w.write_bit(0)
    if params.minbits > bits {
      w.pad(params.minbits - bits)
      bits = params.minbits
    }
  }
  bits
}

///|
pub fn decode_float_block_64(
  r : BitReader,
  params : ZfpParams,
  dims : Int32,
  fblock : Array[Double],
) -> Int32 {
  let size = 1 << (2 * dims)
  if params.is_reversible() {
    let iblock = Array::make(size, 0L)
    let mut bits = 1
    if r.read_bit() != 0 {
      bits += 1
      if r.read_bit() != 0 {
        let minb = params.minbits - min_i(bits, params.minbits)
        let maxb = params.maxbits - bits
        bits += rev_decode_int_block_64(r, minb, maxb, dims, iblock)
        rev_inv_reinterpret_f64(iblock, fblock, size)
      } else {
        bits += EBITS_F64
        let emax = r.read_bits(EBITS_F64).to_int() - EBIAS_F64
        let minb = params.minbits - min_i(bits, params.minbits)
        let maxb = params.maxbits - bits
        bits += rev_decode_int_block_64(r, minb, maxb, dims, iblock)
        rev_inv_cast_f64(iblock, fblock, size, emax)
      }
    } else {
      for i = 0; i < size; i = i + 1 {
        fblock[i] = 0.0
      }
      if params.minbits > bits {
        r.skip(params.minbits - bits)
        bits = params.minbits
      }
    }
    return bits
  }
  let mut bits = 1
  if r.read_bit() != 0 {
    bits += EBITS_F64
    let emax = r.read_bits(EBITS_F64).to_int() - EBIAS_F64
    let maxprec = precision_limit(emax, params.maxprec, params.minexp, dims)
    let iblock = Array::make(size, 0L)
    let minb = params.minbits - min_i(bits, params.minbits)
    let maxb = params.maxbits - bits
    bits += decode_int_block_64(r, minb, maxb, maxprec, dims, iblock)
    inv_cast_f64(iblock, fblock, size, emax)
  } else {
    for i = 0; i < size; i = i + 1 {
      fblock[i] = 0.0
    }
    if params.minbits > bits {
      r.skip(params.minbits - bits)
      bits = params.minbits
    }
  }
  bits
}

///|
fn exponent_f32(x : Float) -> Int32 {
  if x > 0.0F {
    let (_, e) = zfp_frexp(x.to_double())
    max_i(e, 1 - EBIAS_F32)
  } else {
    -EBIAS_F32
  }
}

///|
fn exponent_block_f32(p : Array[Float], n : Int32) -> Int32 {
  let mut max_val : Float = 0.0F
  for i = 0; i < n; i = i + 1 {
    let f = p[i].abs()
    if max_val < f {
      max_val = f
    }
  }
  exponent_f32(max_val)
}

///|
fn fwd_cast_f32(
  iblock : Array[Int32],
  fblock : Array[Float],
  n : Int32,
  emax : Int32,
) -> Unit {
  let s = Float::from_double(zfp_ldexp(1.0, 30 - emax))
  for i = 0; i < n; i = i + 1 {
    iblock[i] = (s * fblock[i]).to_int()
  }
}

///|
fn inv_cast_f32(
  iblock : Array[Int32],
  fblock : Array[Float],
  n : Int32,
  emax : Int32,
) -> Unit {
  let s = Float::from_double(zfp_ldexp(1.0, emax - 30))
  for i = 0; i < n; i = i + 1 {
    fblock[i] = Float::from_double(s.to_double() * iblock[i].to_double())
  }
}

///|
fn rev_fwd_cast_f32(
  iblock : Array[Int32],
  fblock : Array[Float],
  n : Int32,
  emax : Int32,
) -> Unit {
  if emax != -EBIAS_F32 {
    fwd_cast_f32(iblock, fblock, n, emax)
  } else {
    for i = 0; i < n; i = i + 1 {
      iblock[i] = 0
    }
  }
}

///|
fn rev_inv_cast_f32(
  iblock : Array[Int32],
  fblock : Array[Float],
  n : Int32,
  emax : Int32,
) -> Unit {
  if emax != -EBIAS_F32 {
    inv_cast_f32(iblock, fblock, n, emax)
  } else {
    for i = 0; i < n; i = i + 1 {
      fblock[i] = 0.0F
    }
  }
}

///|
fn rev_fwd_reversible_f32(
  iblock : Array[Int32],
  fblock : Array[Float],
  n : Int32,
  emax : Int32,
) -> Bool {
  let gblock = Array::make(n, (0.0 : Float))
  rev_inv_cast_f32(iblock, gblock, n, emax)
  for i = 0; i < n; i = i + 1 {
    if fblock[i].reinterpret_as_uint() != gblock[i].reinterpret_as_uint() {
      return false
    }
  }
  true
}

///|
fn rev_fwd_reinterpret_f32(
  iblock : Array[Int32],
  fblock : Array[Float],
  n : Int32,
) -> Unit {
  for i = 0; i < n; i = i + 1 {
    let x = fblock[i].reinterpret_as_int()
    iblock[i] = if x < 0 {
      (x.reinterpret_as_uint() ^ TCMASK_32).reinterpret_as_int()
    } else {
      x
    }
  }
}

///|
fn rev_inv_reinterpret_f32(
  iblock : Array[Int32],
  fblock : Array[Float],
  n : Int32,
) -> Unit {
  for i = 0; i < n; i = i + 1 {
    let x = iblock[i]
    let sm = if x < 0 {
      (x.reinterpret_as_uint() ^ TCMASK_32).reinterpret_as_int()
    } else {
      x
    }
    fblock[i] = Float::reinterpret_from_int(sm)
  }
}

///|
pub fn encode_float_block_32(
  w : BitWriter,
  params : ZfpParams,
  dims : Int32,
  fblock : Array[Float],
) -> Int32 {
  let size = 1 << (2 * dims)
  if params.is_reversible() {
    let iblock = Array::make(size, 0)
    let emax = exponent_block_f32(fblock, size)
    rev_fwd_cast_f32(iblock, fblock, size, emax)
    let mut bits = 0
    if rev_fwd_reversible_f32(iblock, fblock, size, emax) {
      let e = emax + EBIAS_F32
      if e != 0 {
        bits += 2 + EBITS_F32
        ignore(w.write_bits(1UL, 2))
        ignore(w.write_bits(e.to_uint64(), EBITS_F32))
      } else {
        w.write_bit(0)
        return 1
      }
    } else {
      rev_fwd_reinterpret_f32(iblock, fblock, size)
      bits += 2
      ignore(w.write_bits(3UL, 2))
    }
    let minb = params.minbits - min_i(bits, params.minbits)
    let maxb = params.maxbits - bits
    bits += rev_encode_int_block_32(w, minb, maxb, params.maxprec, dims, iblock)
    return bits
  }
  let mut bits = 1
  let emax = exponent_block_f32(fblock, size)
  let maxprec = precision_limit(emax, params.maxprec, params.minexp, dims)
  let e = if maxprec != 0 { emax + EBIAS_F32 } else { 0 }
  if e != 0 {
    bits += EBITS_F32
    ignore(w.write_bits((2 * e + 1).to_uint64(), bits))
    let iblock = Array::make(size, 0)
    fwd_cast_f32(iblock, fblock, size, emax)
    let minb = params.minbits - min_i(bits, params.minbits)
    let maxb = params.maxbits - bits
    bits += encode_int_block_32(w, minb, maxb, maxprec, dims, iblock)
  } else {
    w.write_bit(0)
    if params.minbits > bits {
      w.pad(params.minbits - bits)
      bits = params.minbits
    }
  }
  bits
}

///|
pub fn decode_float_block_32(
  r : BitReader,
  params : ZfpParams,
  dims : Int32,
  fblock : Array[Float],
) -> Int32 {
  let size = 1 << (2 * dims)
  if params.is_reversible() {
    let iblock = Array::make(size, 0)
    let mut bits = 1
    if r.read_bit() != 0 {
      bits += 1
      if r.read_bit() != 0 {
        let minb = params.minbits - min_i(bits, params.minbits)
        let maxb = params.maxbits - bits
        bits += rev_decode_int_block_32(r, minb, maxb, dims, iblock)
        rev_inv_reinterpret_f32(iblock, fblock, size)
      } else {
        bits += EBITS_F32
        let emax = r.read_bits(EBITS_F32).to_int() - EBIAS_F32
        let minb = params.minbits - min_i(bits, params.minbits)
        let maxb = params.maxbits - bits
        bits += rev_decode_int_block_32(r, minb, maxb, dims, iblock)
        rev_inv_cast_f32(iblock, fblock, size, emax)
      }
    } else {
      for i = 0; i < size; i = i + 1 {
        fblock[i] = 0.0F
      }
      if params.minbits > bits {
        r.skip(params.minbits - bits)
        bits = params.minbits
      }
    }
    return bits
  }
  let mut bits = 1
  if r.read_bit() != 0 {
    bits += EBITS_F32
    let emax = r.read_bits(EBITS_F32).to_int() - EBIAS_F32
    let maxprec = precision_limit(emax, params.maxprec, params.minexp, dims)
    let iblock = Array::make(size, 0)
    let minb = params.minbits - min_i(bits, params.minbits)
    let maxb = params.maxbits - bits
    bits += decode_int_block_32(r, minb, maxb, maxprec, dims, iblock)
    inv_cast_f32(iblock, fblock, size, emax)
  } else {
    for i = 0; i < size; i = i + 1 {
      fblock[i] = 0.0F
    }
    if params.minbits > bits {
      r.skip(params.minbits - bits)
      bits = params.minbits
    }
  }
  bits
}
