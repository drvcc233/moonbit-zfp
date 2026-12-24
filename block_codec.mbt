///|
fn min_i(a : Int32, b : Int32) -> Int32 {
  if a < b {
    a
  } else {
    b
  }
}

///|
fn max_i(a : Int32, b : Int32) -> Int32 {
  if a > b {
    a
  } else {
    b
  }
}

///|
fn with_maxbits(maxbits : Int32, maxprec : Int32, size : Int32) -> Bool {
  (maxprec + 1) * size - 1 > maxbits
}

///|
fn encode_few_ints_32(
  w : BitWriter,
  maxbits : Int32,
  maxprec : Int32,
  data : Array[UInt32],
  size : Int32,
) -> Int32 {
  let kmin = if 32 > maxprec { 32 - maxprec } else { 0 }
  let mut bits = maxbits
  let mut k = 32
  let mut n = 0
  while bits > 0 && k > kmin {
    k -= 1
    let mut x = 0UL
    for i = 0; i < size; i = i + 1 {
      x = x | (((data[i] >> k) & 1U).to_uint64() << i)
    }
    let m = min_i(n, bits)
    bits -= m
    x = w.write_bits(x, m)
    while bits > 0 && n < size {
      bits -= 1
      if x != 0UL {
        w.write_bit(1)
        let mut hit = false
        while bits > 0 && n < size - 1 {
          bits -= 1
          let b = (x & 1UL).to_int()
          w.write_bit(b)
          if b != 0 {
            hit = true
            break
          }
          x = x >> 1
          n += 1
        }
        ignore(hit)
      } else {
        w.write_bit(0)
        break
      }
      x = x >> 1
      n += 1
    }
  }
  maxbits - bits
}

///|
fn encode_many_ints_32(
  w : BitWriter,
  maxbits : Int32,
  maxprec : Int32,
  data : Array[UInt32],
  size : Int32,
) -> Int32 {
  let kmin = if 32 > maxprec { 32 - maxprec } else { 0 }
  let mut bits = maxbits
  let mut k = 32
  let mut n = 0
  while bits > 0 && k > kmin {
    k -= 1
    let m = min_i(n, bits)
    bits -= m
    for i = 0; i < m; i = i + 1 {
      w.write_bit(((data[i] >> k) & 1U).reinterpret_as_int())
    }
    let mut c = 0
    for i = m; i < size; i = i + 1 {
      c += ((data[i] >> k) & 1U).reinterpret_as_int()
    }
    while bits > 0 && n < size {
      bits -= 1
      if c != 0 {
        w.write_bit(1)
        c -= 1
        while bits > 0 && n < size - 1 {
          bits -= 1
          let b = ((data[n] >> k) & 1U).reinterpret_as_int()
          w.write_bit(b)
          if b != 0 {
            break
          }
          n += 1
        }
      } else {
        w.write_bit(0)
        break
      }
      n += 1
    }
  }
  maxbits - bits
}

///|
fn encode_few_ints_prec_32(
  w : BitWriter,
  maxprec : Int32,
  data : Array[UInt32],
  size : Int32,
) -> Int32 {
  let start = w.wtell()
  let kmin = if 32 > maxprec { 32 - maxprec } else { 0 }
  let mut k = 32
  let mut n = 0
  while k > kmin {
    k -= 1
    let mut x = 0UL
    for i = 0; i < size; i = i + 1 {
      x = x | (((data[i] >> k) & 1U).to_uint64() << i)
    }
    x = w.write_bits(x, n)
    while n < size && x != 0UL {
      w.write_bit(1)
      while n < size - 1 {
        let b = (x & 1UL).to_int()
        w.write_bit(b)
        if b != 0 {
          break
        }
        x = x >> 1
        n += 1
      }
      x = x >> 1
      n += 1
    }
    if n < size {
      w.write_bit(0)
    }
  }
  w.wtell() - start
}

///|
fn encode_many_ints_prec_32(
  w : BitWriter,
  maxprec : Int32,
  data : Array[UInt32],
  size : Int32,
) -> Int32 {
  let start = w.wtell()
  let kmin = if 32 > maxprec { 32 - maxprec } else { 0 }
  let mut k = 32
  let mut n = 0
  while k > kmin {
    k -= 1
    for i = 0; i < n; i = i + 1 {
      w.write_bit(((data[i] >> k) & 1U).reinterpret_as_int())
    }
    let mut c = 0
    for i = n; i < size; i = i + 1 {
      c += ((data[i] >> k) & 1U).reinterpret_as_int()
    }
    while n < size && c != 0 {
      w.write_bit(1)
      c -= 1
      while n < size - 1 {
        let b = ((data[n] >> k) & 1U).reinterpret_as_int()
        w.write_bit(b)
        if b != 0 {
          break
        }
        n += 1
      }
      n += 1
    }
    if n < size {
      w.write_bit(0)
    }
  }
  w.wtell() - start
}

///|
pub fn encode_ints_32(
  w : BitWriter,
  maxbits : Int32,
  maxprec : Int32,
  data : Array[UInt32],
  size : Int32,
) -> Int32 {
  if with_maxbits(maxbits, maxprec, size) {
    if size <= 64 {
      encode_few_ints_32(w, maxbits, maxprec, data, size)
    } else {
      encode_many_ints_32(w, maxbits, maxprec, data, size)
    }
  } else if size <= 64 {
    encode_few_ints_prec_32(w, maxprec, data, size)
  } else {
    encode_many_ints_prec_32(w, maxprec, data, size)
  }
}

///|
fn decode_few_ints_32(
  r : BitReader,
  maxbits : Int32,
  maxprec : Int32,
  data : Array[UInt32],
  size : Int32,
) -> Int32 {
  let kmin = if 32 > maxprec { 32 - maxprec } else { 0 }
  for i = 0; i < size; i = i + 1 {
    data[i] = 0U
  }
  let mut bits = maxbits
  let mut k = 32
  let mut n = 0
  while bits > 0 && k > kmin {
    k -= 1
    let m = min_i(n, bits)
    bits -= m
    let mut x = r.read_bits(m)
    while bits > 0 && n < size {
      bits -= 1
      if r.read_bit() != 0 {
        while bits > 0 && n < size - 1 {
          bits -= 1
          if r.read_bit() != 0 {
            break
          }
          n += 1
        }
        x = x + (1UL << n)
      } else {
        break
      }
      n += 1
    }
    let mut i = 0
    while x != 0UL {
      if (x & 1UL) != 0UL {
        data[i] = data[i] + (1U << k)
      }
      x = x >> 1
      i += 1
    }
  }
  maxbits - bits
}

///|
fn decode_many_ints_32(
  r : BitReader,
  maxbits : Int32,
  maxprec : Int32,
  data : Array[UInt32],
  size : Int32,
) -> Int32 {
  let kmin = if 32 > maxprec { 32 - maxprec } else { 0 }
  for i = 0; i < size; i = i + 1 {
    data[i] = 0U
  }
  let mut bits = maxbits
  let mut k = 32
  let mut n = 0
  while bits > 0 && k > kmin {
    k -= 1
    let m = min_i(n, bits)
    bits -= m
    for i = 0; i < m; i = i + 1 {
      if r.read_bit() != 0 {
        data[i] = data[i] + (1U << k)
      }
    }
    while bits > 0 && n < size {
      bits -= 1
      if r.read_bit() != 0 {
        while bits > 0 && n < size - 1 {
          bits -= 1
          if r.read_bit() != 0 {
            break
          }
          n += 1
        }
        data[n] = data[n] + (1U << k)
      } else {
        break
      }
      n += 1
    }
  }
  maxbits - bits
}

///|
fn decode_few_ints_prec_32(
  r : BitReader,
  maxprec : Int32,
  data : Array[UInt32],
  size : Int32,
) -> Int32 {
  let start = r.rtell()
  let kmin = if 32 > maxprec { 32 - maxprec } else { 0 }
  for i = 0; i < size; i = i + 1 {
    data[i] = 0U
  }
  let mut k = 32
  let mut n = 0
  while k > kmin {
    k -= 1
    let mut x = r.read_bits(n)
    while n < size && r.read_bit() != 0 {
      while n < size - 1 && r.read_bit() == 0 {
        n += 1
      }
      x = x + (1UL << n)
      n += 1
    }
    let mut i = 0
    while x != 0UL {
      if (x & 1UL) != 0UL {
        data[i] = data[i] + (1U << k)
      }
      x = x >> 1
      i += 1
    }
  }
  r.rtell() - start
}

///|
fn decode_many_ints_prec_32(
  r : BitReader,
  maxprec : Int32,
  data : Array[UInt32],
  size : Int32,
) -> Int32 {
  let start = r.rtell()
  let kmin = if 32 > maxprec { 32 - maxprec } else { 0 }
  for i = 0; i < size; i = i + 1 {
    data[i] = 0U
  }
  let mut k = 32
  let mut n = 0
  while k > kmin {
    k -= 1
    for i = 0; i < n; i = i + 1 {
      if r.read_bit() != 0 {
        data[i] = data[i] + (1U << k)
      }
    }
    while n < size && r.read_bit() != 0 {
      while n < size - 1 && r.read_bit() == 0 {
        n += 1
      }
      data[n] = data[n] + (1U << k)
      n += 1
    }
  }
  r.rtell() - start
}

///|
pub fn decode_ints_32(
  r : BitReader,
  maxbits : Int32,
  maxprec : Int32,
  data : Array[UInt32],
  size : Int32,
) -> Int32 {
  if with_maxbits(maxbits, maxprec, size) {
    if size <= 64 {
      decode_few_ints_32(r, maxbits, maxprec, data, size)
    } else {
      decode_many_ints_32(r, maxbits, maxprec, data, size)
    }
  } else if size <= 64 {
    decode_few_ints_prec_32(r, maxprec, data, size)
  } else {
    decode_many_ints_prec_32(r, maxprec, data, size)
  }
}

///|
fn encode_few_ints_64(
  w : BitWriter,
  maxbits : Int32,
  maxprec : Int32,
  data : Array[UInt64],
  size : Int32,
) -> Int32 {
  let kmin = if 64 > maxprec { 64 - maxprec } else { 0 }
  let mut bits = maxbits
  let mut k = 64
  let mut n = 0
  while bits > 0 && k > kmin {
    k -= 1
    let mut x = 0UL
    for i = 0; i < size; i = i + 1 {
      x = x | (((data[i] >> k) & 1UL) << i)
    }
    let m = min_i(n, bits)
    bits -= m
    x = w.write_bits(x, m)
    while bits > 0 && n < size {
      bits -= 1
      if x != 0UL {
        w.write_bit(1)
        while bits > 0 && n < size - 1 {
          bits -= 1
          let b = (x & 1UL).to_int()
          w.write_bit(b)
          if b != 0 {
            break
          }
          x = x >> 1
          n += 1
        }
      } else {
        w.write_bit(0)
        break
      }
      x = x >> 1
      n += 1
    }
  }
  maxbits - bits
}

///|
fn encode_many_ints_64(
  w : BitWriter,
  maxbits : Int32,
  maxprec : Int32,
  data : Array[UInt64],
  size : Int32,
) -> Int32 {
  let kmin = if 64 > maxprec { 64 - maxprec } else { 0 }
  let mut bits = maxbits
  let mut k = 64
  let mut n = 0
  while bits > 0 && k > kmin {
    k -= 1
    let m = min_i(n, bits)
    bits -= m
    for i = 0; i < m; i = i + 1 {
      w.write_bit(((data[i] >> k) & 1UL).to_int())
    }
    let mut c = 0
    for i = m; i < size; i = i + 1 {
      c += ((data[i] >> k) & 1UL).to_int()
    }
    while bits > 0 && n < size {
      bits -= 1
      if c != 0 {
        w.write_bit(1)
        c -= 1
        while bits > 0 && n < size - 1 {
          bits -= 1
          let b = ((data[n] >> k) & 1UL).to_int()
          w.write_bit(b)
          if b != 0 {
            break
          }
          n += 1
        }
      } else {
        w.write_bit(0)
        break
      }
      n += 1
    }
  }
  maxbits - bits
}

///|
fn encode_few_ints_prec_64(
  w : BitWriter,
  maxprec : Int32,
  data : Array[UInt64],
  size : Int32,
) -> Int32 {
  let start = w.wtell()
  let kmin = if 64 > maxprec { 64 - maxprec } else { 0 }
  let mut k = 64
  let mut n = 0
  while k > kmin {
    k -= 1
    let mut x = 0UL
    for i = 0; i < size; i = i + 1 {
      x = x | (((data[i] >> k) & 1UL) << i)
    }
    x = w.write_bits(x, n)
    while n < size && x != 0UL {
      w.write_bit(1)
      while n < size - 1 {
        let b = (x & 1UL).to_int()
        w.write_bit(b)
        if b != 0 {
          break
        }
        x = x >> 1
        n += 1
      }
      x = x >> 1
      n += 1
    }
    if n < size {
      w.write_bit(0)
    }
  }
  w.wtell() - start
}

///|
fn encode_many_ints_prec_64(
  w : BitWriter,
  maxprec : Int32,
  data : Array[UInt64],
  size : Int32,
) -> Int32 {
  let start = w.wtell()
  let kmin = if 64 > maxprec { 64 - maxprec } else { 0 }
  let mut k = 64
  let mut n = 0
  while k > kmin {
    k -= 1
    for i = 0; i < n; i = i + 1 {
      w.write_bit(((data[i] >> k) & 1UL).to_int())
    }
    let mut c = 0
    for i = n; i < size; i = i + 1 {
      c += ((data[i] >> k) & 1UL).to_int()
    }
    while n < size && c != 0 {
      w.write_bit(1)
      c -= 1
      while n < size - 1 {
        let b = ((data[n] >> k) & 1UL).to_int()
        w.write_bit(b)
        if b != 0 {
          break
        }
        n += 1
      }
      n += 1
    }
    if n < size {
      w.write_bit(0)
    }
  }
  w.wtell() - start
}

///|
pub fn encode_ints_64(
  w : BitWriter,
  maxbits : Int32,
  maxprec : Int32,
  data : Array[UInt64],
  size : Int32,
) -> Int32 {
  if with_maxbits(maxbits, maxprec, size) {
    if size <= 64 {
      encode_few_ints_64(w, maxbits, maxprec, data, size)
    } else {
      encode_many_ints_64(w, maxbits, maxprec, data, size)
    }
  } else if size <= 64 {
    encode_few_ints_prec_64(w, maxprec, data, size)
  } else {
    encode_many_ints_prec_64(w, maxprec, data, size)
  }
}

///|
fn decode_few_ints_64(
  r : BitReader,
  maxbits : Int32,
  maxprec : Int32,
  data : Array[UInt64],
  size : Int32,
) -> Int32 {
  let kmin = if 64 > maxprec { 64 - maxprec } else { 0 }
  for i = 0; i < size; i = i + 1 {
    data[i] = 0UL
  }
  let mut bits = maxbits
  let mut k = 64
  let mut n = 0
  while bits > 0 && k > kmin {
    k -= 1
    let m = min_i(n, bits)
    bits -= m
    let mut x = r.read_bits(m)
    while bits > 0 && n < size {
      bits -= 1
      if r.read_bit() != 0 {
        while bits > 0 && n < size - 1 {
          bits -= 1
          if r.read_bit() != 0 {
            break
          }
          n += 1
        }
        x = x + (1UL << n)
      } else {
        break
      }
      n += 1
    }
    let mut i = 0
    while x != 0UL {
      if (x & 1UL) != 0UL {
        data[i] = data[i] + (1UL << k)
      }
      x = x >> 1
      i += 1
    }
  }
  maxbits - bits
}

///|
fn decode_many_ints_64(
  r : BitReader,
  maxbits : Int32,
  maxprec : Int32,
  data : Array[UInt64],
  size : Int32,
) -> Int32 {
  let kmin = if 64 > maxprec { 64 - maxprec } else { 0 }
  for i = 0; i < size; i = i + 1 {
    data[i] = 0UL
  }
  let mut bits = maxbits
  let mut k = 64
  let mut n = 0
  while bits > 0 && k > kmin {
    k -= 1
    let m = min_i(n, bits)
    bits -= m
    for i = 0; i < m; i = i + 1 {
      if r.read_bit() != 0 {
        data[i] = data[i] + (1UL << k)
      }
    }
    while bits > 0 && n < size {
      bits -= 1
      if r.read_bit() != 0 {
        while bits > 0 && n < size - 1 {
          bits -= 1
          if r.read_bit() != 0 {
            break
          }
          n += 1
        }
        data[n] = data[n] + (1UL << k)
      } else {
        break
      }
      n += 1
    }
  }
  maxbits - bits
}

///|
fn decode_few_ints_prec_64(
  r : BitReader,
  maxprec : Int32,
  data : Array[UInt64],
  size : Int32,
) -> Int32 {
  let start = r.rtell()
  let kmin = if 64 > maxprec { 64 - maxprec } else { 0 }
  for i = 0; i < size; i = i + 1 {
    data[i] = 0UL
  }
  let mut k = 64
  let mut n = 0
  while k > kmin {
    k -= 1
    let mut x = r.read_bits(n)
    while n < size && r.read_bit() != 0 {
      while n < size - 1 && r.read_bit() == 0 {
        n += 1
      }
      x = x + (1UL << n)
      n += 1
    }
    let mut i = 0
    while x != 0UL {
      if (x & 1UL) != 0UL {
        data[i] = data[i] + (1UL << k)
      }
      x = x >> 1
      i += 1
    }
  }
  r.rtell() - start
}

///|
fn decode_many_ints_prec_64(
  r : BitReader,
  maxprec : Int32,
  data : Array[UInt64],
  size : Int32,
) -> Int32 {
  let start = r.rtell()
  let kmin = if 64 > maxprec { 64 - maxprec } else { 0 }
  for i = 0; i < size; i = i + 1 {
    data[i] = 0UL
  }
  let mut k = 64
  let mut n = 0
  while k > kmin {
    k -= 1
    for i = 0; i < n; i = i + 1 {
      if r.read_bit() != 0 {
        data[i] = data[i] + (1UL << k)
      }
    }
    while n < size && r.read_bit() != 0 {
      while n < size - 1 && r.read_bit() == 0 {
        n += 1
      }
      data[n] = data[n] + (1UL << k)
      n += 1
    }
  }
  r.rtell() - start
}

///|
pub fn decode_ints_64(
  r : BitReader,
  maxbits : Int32,
  maxprec : Int32,
  data : Array[UInt64],
  size : Int32,
) -> Int32 {
  if with_maxbits(maxbits, maxprec, size) {
    if size <= 64 {
      decode_few_ints_64(r, maxbits, maxprec, data, size)
    } else {
      decode_many_ints_64(r, maxbits, maxprec, data, size)
    }
  } else if size <= 64 {
    decode_few_ints_prec_64(r, maxprec, data, size)
  } else {
    decode_many_ints_prec_64(r, maxprec, data, size)
  }
}

///|
/// Precision required to encode 32-bit block reversibly (`rev_precision`).
pub fn rev_precision_32(block : Array[UInt32], size : Int32) -> Int32 {
  let mut m = 0U
  for i = 0; i < size; i = i + 1 {
    m = m | block[i]
  }
  let mut p = 0
  let mut s = 32
  while m != 0U {
    let shifted = m << (s - 1)
    if shifted != 0U {
      m = shifted << 1
      p += s
    }
    s /= 2
  }
  p
}

///|
/// Precision required to encode 64-bit block reversibly (`rev_precision`).
pub fn rev_precision_64(block : Array[UInt64], size : Int32) -> Int32 {
  let mut m = 0UL
  for i = 0; i < size; i = i + 1 {
    m = m | block[i]
  }
  let mut p = 0
  let mut s = 64
  while m != 0UL {
    let shifted = m << (s - 1)
    if shifted != 0UL {
      m = shifted << 1
      p += s
    }
    s /= 2
  }
  p
}

///|
pub fn encode_int_block_32(
  w : BitWriter,
  minbits : Int32,
  maxbits : Int32,
  maxprec : Int32,
  dims : Int32,
  iblock : Array[Int32],
) -> Int32 {
  let size = 1 << (2 * dims)
  let perm = perm_for_dims(dims)
  fwd_xform_i32(iblock, dims)
  let ublock : Array[UInt32] = Array::makei(size, fn(i) {
    int2uint32(iblock[perm[i]])
  })
  let mut bits = encode_ints_32(w, maxbits, maxprec, ublock, size)
  if bits < minbits {
    w.pad(minbits - bits)
    bits = minbits
  }
  bits
}

///|
pub fn decode_int_block_32(
  r : BitReader,
  minbits : Int32,
  maxbits : Int32,
  maxprec : Int32,
  dims : Int32,
  iblock : Array[Int32],
) -> Int32 {
  let size = 1 << (2 * dims)
  let perm = perm_for_dims(dims)
  let ublock : Array[UInt32] = Array::make(size, 0U)
  let mut bits = decode_ints_32(r, maxbits, maxprec, ublock, size)
  if bits < minbits {
    r.skip(minbits - bits)
    bits = minbits
  }
  for i = 0; i < size; i = i + 1 {
    iblock[perm[i]] = uint2int32(ublock[i])
  }
  inv_xform_i32(iblock, dims)
  bits
}

///|
pub fn rev_encode_int_block_32(
  w : BitWriter,
  minbits : Int32,
  maxbits : Int32,
  maxprec : Int32,
  dims : Int32,
  iblock : Array[Int32],
) -> Int32 {
  let size = 1 << (2 * dims)
  let perm = perm_for_dims(dims)
  rev_fwd_xform_i32(iblock, dims)
  let ublock : Array[UInt32] = Array::makei(size, fn(i) {
    int2uint32(iblock[perm[i]])
  })
  let prec = max_i(min_i(rev_precision_32(ublock, size), maxprec), 1)
  ignore(w.write_bits((prec - 1).to_uint64(), 5))
  let mut bits = 5 + encode_ints_32(w, maxbits - 5, prec, ublock, size)
  if bits < minbits {
    w.pad(minbits - bits)
    bits = minbits
  }
  bits
}

///|
pub fn rev_decode_int_block_32(
  r : BitReader,
  minbits : Int32,
  maxbits : Int32,
  dims : Int32,
  iblock : Array[Int32],
) -> Int32 {
  let size = 1 << (2 * dims)
  let perm = perm_for_dims(dims)
  let prec = r.read_bits(5).to_int() + 1
  let ublock : Array[UInt32] = Array::make(size, 0U)
  let mut bits = 5 + decode_ints_32(r, maxbits - 5, prec, ublock, size)
  if bits < minbits {
    r.skip(minbits - bits)
    bits = minbits
  }
  for i = 0; i < size; i = i + 1 {
    iblock[perm[i]] = uint2int32(ublock[i])
  }
  rev_inv_xform_i32(iblock, dims)
  bits
}

///|
pub fn encode_int_block_64(
  w : BitWriter,
  minbits : Int32,
  maxbits : Int32,
  maxprec : Int32,
  dims : Int32,
  iblock : Array[Int64],
) -> Int32 {
  let size = 1 << (2 * dims)
  let perm = perm_for_dims(dims)
  fwd_xform_i64(iblock, dims)
  let ublock : Array[UInt64] = Array::makei(size, fn(i) {
    int2uint64(iblock[perm[i]])
  })
  let mut bits = encode_ints_64(w, maxbits, maxprec, ublock, size)
  if bits < minbits {
    w.pad(minbits - bits)
    bits = minbits
  }
  bits
}

///|
pub fn decode_int_block_64(
  r : BitReader,
  minbits : Int32,
  maxbits : Int32,
  maxprec : Int32,
  dims : Int32,
  iblock : Array[Int64],
) -> Int32 {
  let size = 1 << (2 * dims)
  let perm = perm_for_dims(dims)
  let ublock : Array[UInt64] = Array::make(size, 0UL)
  let mut bits = decode_ints_64(r, maxbits, maxprec, ublock, size)
  if bits < minbits {
    r.skip(minbits - bits)
    bits = minbits
  }
  for i = 0; i < size; i = i + 1 {
    iblock[perm[i]] = uint2int64(ublock[i])
  }
  inv_xform_i64(iblock, dims)
  bits
}

///|
pub fn rev_encode_int_block_64(
  w : BitWriter,
  minbits : Int32,
  maxbits : Int32,
  maxprec : Int32,
  dims : Int32,
  iblock : Array[Int64],
) -> Int32 {
  let size = 1 << (2 * dims)
  let perm = perm_for_dims(dims)
  rev_fwd_xform_i64(iblock, dims)
  let ublock : Array[UInt64] = Array::makei(size, fn(i) {
    int2uint64(iblock[perm[i]])
  })
  let prec = max_i(min_i(rev_precision_64(ublock, size), maxprec), 1)
  ignore(w.write_bits((prec - 1).to_uint64(), 6))
  let mut bits = 6 + encode_ints_64(w, maxbits - 6, prec, ublock, size)
  if bits < minbits {
    w.pad(minbits - bits)
    bits = minbits
  }
  bits
}

///|
pub fn rev_decode_int_block_64(
  r : BitReader,
  minbits : Int32,
  maxbits : Int32,
  dims : Int32,
  iblock : Array[Int64],
) -> Int32 {
  let size = 1 << (2 * dims)
  let perm = perm_for_dims(dims)
  let prec = r.read_bits(6).to_int() + 1
  let ublock : Array[UInt64] = Array::make(size, 0UL)
  let mut bits = 6 + decode_ints_64(r, maxbits - 6, prec, ublock, size)
  if bits < minbits {
    r.skip(minbits - bits)
    bits = minbits
  }
  for i = 0; i < size; i = i + 1 {
    iblock[perm[i]] = uint2int64(ublock[i])
  }
  rev_inv_xform_i64(iblock, dims)
  bits
}

///|
/// Pads partial line of length `n` (`0 <= n <= 4`) along stride `s` matching LLNL/zfp `pad_block`.
pub fn[T : Default] pad_block_line(
  q : Array[T],
  offset : Int32,
  n : Int32,
  s : Int32,
) -> Unit {
  if n == 0 {
    q[offset] = T::default()
  }
  if n <= 1 {
    q[offset + s] = q[offset]
  }
  if n <= 2 {
    q[offset + 2 * s] = q[offset + s]
  }
  if n <= 3 {
    q[offset + 3 * s] = q[offset]
  }
}

///|
pub fn[T : Default] gather_block_1d(
  data : Array[T],
  bx : Int32,
  nx : Int32,
) -> Array[T] {
  let q = Array::make(4, T::default())
  let rem = min_i(nx - bx, 4)
  for x = 0; x < rem; x = x + 1 {
    q[x] = data[bx + x]
  }
  if rem < 4 {
    pad_block_line(q, 0, rem, 1)
  }
  q
}

///|
pub fn[T] scatter_block_1d(
  q : Array[T],
  data : Array[T],
  bx : Int32,
  nx : Int32,
) -> Unit {
  let rem = min_i(nx - bx, 4)
  for x = 0; x < rem; x = x + 1 {
    data[bx + x] = q[x]
  }
}

///|
pub fn[T : Default] gather_block_2d(
  data : Array[T],
  bx : Int32,
  by : Int32,
  nx : Int32,
  ny : Int32,
) -> Array[T] {
  let q = Array::make(16, T::default())
  let mx = min_i(nx - bx, 4)
  let my = min_i(ny - by, 4)
  for y = 0; y < my; y = y + 1 {
    let row_base = (by + y) * nx + bx
    for x = 0; x < mx; x = x + 1 {
      q[4 * y + x] = data[row_base + x]
    }
    if mx < 4 {
      pad_block_line(q, 4 * y, mx, 1)
    }
  }
  if my < 4 {
    for x = 0; x < 4; x = x + 1 {
      pad_block_line(q, x, my, 4)
    }
  }
  q
}

///|
pub fn[T] scatter_block_2d(
  q : Array[T],
  data : Array[T],
  bx : Int32,
  by : Int32,
  nx : Int32,
  ny : Int32,
) -> Unit {
  let mx = min_i(nx - bx, 4)
  let my = min_i(ny - by, 4)
  for y = 0; y < my; y = y + 1 {
    let row_base = (by + y) * nx + bx
    for x = 0; x < mx; x = x + 1 {
      data[row_base + x] = q[4 * y + x]
    }
  }
}

///|
pub fn[T : Default] gather_block_3d(
  data : Array[T],
  bx : Int32,
  by : Int32,
  bz : Int32,
  nx : Int32,
  ny : Int32,
  nz : Int32,
) -> Array[T] {
  let q = Array::make(64, T::default())
  let mx = min_i(nx - bx, 4)
  let my = min_i(ny - by, 4)
  let mz = min_i(nz - bz, 4)
  let stride_z = nx * ny
  for z = 0; z < mz; z = z + 1 {
    let z_base = (bz + z) * stride_z
    for y = 0; y < my; y = y + 1 {
      let row_base = z_base + (by + y) * nx + bx
      for x = 0; x < mx; x = x + 1 {
        q[16 * z + 4 * y + x] = data[row_base + x]
      }
      if mx < 4 {
        pad_block_line(q, 16 * z + 4 * y, mx, 1)
      }
    }
    if my < 4 {
      for x = 0; x < 4; x = x + 1 {
        pad_block_line(q, 16 * z + x, my, 4)
      }
    }
  }
  if mz < 4 {
    for y = 0; y < 4; y = y + 1 {
      for x = 0; x < 4; x = x + 1 {
        pad_block_line(q, 4 * y + x, mz, 16)
      }
    }
  }
  q
}

///|
pub fn[T] scatter_block_3d(
  q : Array[T],
  data : Array[T],
  bx : Int32,
  by : Int32,
  bz : Int32,
  nx : Int32,
  ny : Int32,
  nz : Int32,
) -> Unit {
  let mx = min_i(nx - bx, 4)
  let my = min_i(ny - by, 4)
  let mz = min_i(nz - bz, 4)
  let stride_z = nx * ny
  for z = 0; z < mz; z = z + 1 {
    let z_base = (bz + z) * stride_z
    for y = 0; y < my; y = y + 1 {
      let row_base = z_base + (by + y) * nx + bx
      for x = 0; x < mx; x = x + 1 {
        data[row_base + x] = q[16 * z + 4 * y + x]
      }
    }
  }
}

///|
pub fn[T : Default] gather_block_4d(
  data : Array[T],
  bx : Int32,
  by : Int32,
  bz : Int32,
  bw : Int32,
  nx : Int32,
  ny : Int32,
  nz : Int32,
  nw : Int32,
) -> Array[T] {
  let q = Array::make(256, T::default())
  let mx = min_i(nx - bx, 4)
  let my = min_i(ny - by, 4)
  let mz = min_i(nz - bz, 4)
  let mw = min_i(nw - bw, 4)
  let stride_z = nx * ny
  let stride_w = stride_z * nz
  for w = 0; w < mw; w = w + 1 {
    let w_base = (bw + w) * stride_w
    for z = 0; z < mz; z = z + 1 {
      let z_base = w_base + (bz + z) * stride_z
      for y = 0; y < my; y = y + 1 {
        let row_base = z_base + (by + y) * nx + bx
        for x = 0; x < mx; x = x + 1 {
          q[64 * w + 16 * z + 4 * y + x] = data[row_base + x]
        }
        if mx < 4 {
          pad_block_line(q, 64 * w + 16 * z + 4 * y, mx, 1)
        }
      }
      if my < 4 {
        for x = 0; x < 4; x = x + 1 {
          pad_block_line(q, 64 * w + 16 * z + x, my, 4)
        }
      }
    }
    if mz < 4 {
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          pad_block_line(q, 64 * w + 4 * y + x, mz, 16)
        }
      }
    }
  }
  if mw < 4 {
    for z = 0; z < 4; z = z + 1 {
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          pad_block_line(q, 16 * z + 4 * y + x, mw, 64)
        }
      }
    }
  }
  q
}

///|
pub fn[T] scatter_block_4d(
  q : Array[T],
  data : Array[T],
  bx : Int32,
  by : Int32,
  bz : Int32,
  bw : Int32,
  nx : Int32,
  ny : Int32,
  nz : Int32,
  nw : Int32,
) -> Unit {
  let mx = min_i(nx - bx, 4)
  let my = min_i(ny - by, 4)
  let mz = min_i(nz - bz, 4)
  let mw = min_i(nw - bw, 4)
  let stride_z = nx * ny
  let stride_w = stride_z * nz
  for w = 0; w < mw; w = w + 1 {
    let w_base = (bw + w) * stride_w
    for z = 0; z < mz; z = z + 1 {
      let z_base = w_base + (bz + z) * stride_z
      for y = 0; y < my; y = y + 1 {
        let row_base = z_base + (by + y) * nx + bx
        for x = 0; x < mx; x = x + 1 {
          data[row_base + x] = q[64 * w + 16 * z + 4 * y + x]
        }
      }
    }
  }
}
