///|
/// Little-endian 64-bit word-aligned bitstream writer matching LLNL/zfp `bitstream.inl`.
pub struct BitWriter {
  words : Array[UInt64]
  mut buffer : UInt64
  mut bits : Int32
}

///|
pub fn BitWriter::new() -> BitWriter {
  { words: [], buffer: 0UL, bits: 0, }
}

///|
pub fn BitWriter::wtell(self : BitWriter) -> Int32 {
  self.words.length() * 64 + self.bits
}

///|
pub fn BitWriter::write_bit(self : BitWriter, bit : Int32) -> Unit {
  if (bit & 1) != 0 {
    self.buffer = self.buffer | (1UL << self.bits)
  }
  self.bits += 1
  if self.bits == 64 {
    self.words.push(self.buffer)
    self.buffer = 0UL
    self.bits = 0
  }
}

///|
/// Writes the `n` least-significant bits of `value` (0 <= n <= 64) in LSB-first order
/// and returns the remaining right-shifted bits (`value >> n`, or `0` when `n == 64`).
pub fn BitWriter::write_bits(
  self : BitWriter,
  value : UInt64,
  n : Int32,
) -> UInt64 {
  if n <= 0 {
    return value
  }
  let masked = if n >= 64 { value } else { value & ((1UL << n) - 1UL) }
  self.buffer = self.buffer | (masked << self.bits)
  self.bits += n
  if self.bits >= 64 {
    let overflow = self.bits - 64
    self.words.push(self.buffer)
    self.buffer = if overflow == 0 { 0UL } else { masked >> (n - overflow) }
    self.bits = overflow
  }
  if n >= 64 {
    0UL
  } else {
    value >> n
  }
}

///|
pub fn BitWriter::pad(self : BitWriter, count : Int32) -> Unit {
  let mut rem = count
  if rem <= 0 {
    return
  }
  let mut total = self.bits + rem
  while total >= 64 {
    self.words.push(self.buffer)
    self.buffer = 0UL
    total -= 64
  }
  self.bits = total
  ignore(rem)
  rem = 0
}

///|
pub fn BitWriter::flush(self : BitWriter) -> Unit {
  if self.bits > 0 {
    self.words.push(self.buffer)
    self.buffer = 0UL
    self.bits = 0
  }
}

///|
pub fn BitWriter::to_bytes(self : BitWriter) -> Bytes {
  self.flush()
  let out : Array[Byte] = Array(capacity=self.words.length() * 8)
  for w in self.words {
    for i = 0; i < 8; i = i + 1 {
      let b = ((w >> (i * 8)) & 0xFFUL).to_int().to_byte()
      out.push(b)
    }
  }
  Bytes::from_array(out)
}

///|
/// Little-endian 64-bit word-aligned bitstream reader matching LLNL/zfp `bitstream.inl`.
pub struct BitReader {
  bytes : Bytes
  mut byte_pos : Int32
  mut buffer : UInt64
  mut bits : Int32
}

///|
pub fn BitReader::new(bytes : Bytes) -> BitReader {
  { bytes, byte_pos: 0, buffer: 0UL, bits: 0, }
}

///|
fn BitReader::read_word_padded(self : BitReader) -> UInt64 {
  let len = self.bytes.length()
  let mut w = 0UL
  let mut i = 0
  while i < 8 {
    let idx = self.byte_pos + i
    if idx < len {
      w = w | (self.bytes[idx].to_int().to_uint64() << (i * 8))
    }
    i += 1
  }
  self.byte_pos += 8
  w
}

///|
pub fn BitReader::rtell(self : BitReader) -> Int32 {
  self.byte_pos * 8 - self.bits
}

///|
pub fn BitReader::read_bit(self : BitReader) -> Int32 {
  if self.bits == 0 {
    self.buffer = self.read_word_padded()
    self.bits = 64
  }
  let bit = (self.buffer & 1UL).to_int()
  self.buffer = self.buffer >> 1
  self.bits -= 1
  bit
}

///|
pub fn BitReader::read_bits(self : BitReader, n : Int32) -> UInt64 {
  if n <= 0 {
    return 0UL
  }
  let mut value = self.buffer
  if self.bits < n {
    let next_word = self.read_word_padded()
    value = value | (next_word << self.bits)
    let avail = self.bits + 64
    let rem = avail - n
    self.bits = rem
    if rem == 0 {
      self.buffer = 0UL
    } else {
      self.buffer = next_word >> (64 - rem)
      if n < 64 {
        value = value & ((1UL << n) - 1UL)
      }
    }
  } else {
    self.bits -= n
    self.buffer = self.buffer >> n
    if n < 64 {
      value = value & ((1UL << n) - 1UL)
    }
  }
  value
}

///|
pub fn BitReader::skip(self : BitReader, n : Int32) -> Unit {
  if n <= 0 {
    return
  }
  let target = self.rtell() + n
  let word_idx = target / 64
  let bit_off = target % 64
  self.byte_pos = word_idx * 8
  if bit_off > 0 {
    self.buffer = self.read_word_padded() >> bit_off
    self.bits = 64 - bit_off
  } else {
    self.buffer = 0UL
    self.bits = 0
  }
}

///|
pub fn BitReader::align(self : BitReader) -> Unit {
  if self.bits > 0 {
    self.skip(self.bits)
  }
}
