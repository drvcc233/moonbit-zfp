///|
/// Ports `LLNL/zfp` `zfp_promote_{int8,uint8,int16,uint16}_to_int32` and
/// `zfp_demote_int32_to_{int8,uint8,int16,uint16}` (`LLNL/zfp/src/zfp.c`),
/// enabling lossy/reversible 1D-4D compression of 8-bit/16-bit medical/remote-sensing arrays.

///|
pub fn promote_u8_block(
  src : Array[Byte],
  offset : Int32,
  count : Int32,
) -> Array[Int32] {
  let out = Array::make(count, 0)
  for i = 0; i < count; i = i + 1 {
    out[i] = (src[offset + i].to_int() - 0x80) << 23
  }
  out
}

///|
pub fn demote_u8_block(src : Array[Int32], count : Int32) -> Array[Byte] {
  let out = Array::make(count, b'\x00')
  for i = 0; i < count; i = i + 1 {
    let v = (src[i] >> 23) + 0x80
    let clamped = if v < 0 { 0 } else if v > 0xFF { 0xFF } else { v }
    out[i] = clamped.to_byte()
  }
  out
}

///|
pub fn promote_i16_array(src : Array[Int32]) -> Array[Int32] raise ZfpError {
  let out = Array::make(src.length(), 0)
  for i = 0; i < src.length(); i = i + 1 {
    let v = src[i]
    if v < -0x8000 || v > 0x7FFF {
      raise ZfpError::InvalidParameters(
        "Int16 value \{v} out of range [-32768, 32767]",
      )
    }
    out[i] = v << 15
  }
  out
}

///|
pub fn demote_i16_array(src : Array[Int32]) -> Array[Int32] {
  let out = Array::make(src.length(), 0)
  for i = 0; i < src.length(); i = i + 1 {
    let v = src[i] >> 15
    out[i] = if v < -0x8000 { -0x8000 } else if v > 0x7FFF { 0x7FFF } else { v }
  }
  out
}

///|
pub fn promote_u16_array(src : Array[Int32]) -> Array[Int32] raise ZfpError {
  let out = Array::make(src.length(), 0)
  for i = 0; i < src.length(); i = i + 1 {
    let v = src[i]
    if v < 0 || v > 0xFFFF {
      raise ZfpError::InvalidParameters(
        "UInt16 value \{v} out of range [0, 65535]",
      )
    }
    out[i] = (v - 0x8000) << 15
  }
  out
}

///|
pub fn demote_u16_array(src : Array[Int32]) -> Array[Int32] {
  let out = Array::make(src.length(), 0)
  for i = 0; i < src.length(); i = i + 1 {
    let v = (src[i] >> 15) + 0x8000
    out[i] = if v < 0 { 0 } else if v > 0xFFFF { 0xFFFF } else { v }
  }
  out
}

///|
/// Compresses a 1D-4D `Byte` (`uint8`) image/volume array via ZFP `uint8 -> int32` promotion.
/// Note: emitted ZFP header stores promoted `Int32` (`ZfpType::Int32`) with shape preserved.
pub fn compress_u8(
  data : Array[Byte],
  shape : ZfpShape,
  mode : ZfpMode,
) -> Bytes raise ZfpError {
  validate_shape_and_len(data.length(), shape)
  let promoted = Array::make(data.length(), 0)
  for i = 0; i < data.length(); i = i + 1 {
    promoted[i] = (data[i].to_int() - 0x80) << 23
  }
  compress_i32(promoted, shape, mode)
}

///|
/// Decompresses an 8-bit promoted ZFP stream back into clamped `Byte` (`0..255`) values.
pub fn decompress_u8(
  stream : Bytes,
) -> (Array[Byte], ZfpShape, ZfpHeader) raise ZfpError {
  let (i32_vals, shp, hdr) = decompress_i32(stream)
  let out = demote_u8_block(i32_vals, i32_vals.length())
  (out, shp, hdr)
}

///|
/// Compresses a 1D-4D signed 16-bit integer array (`-32768..32767`) via `int16 -> int32` promotion.
pub fn compress_i16(
  data : Array[Int32],
  shape : ZfpShape,
  mode : ZfpMode,
) -> Bytes raise ZfpError {
  validate_shape_and_len(data.length(), shape)
  compress_i32(promote_i16_array(data), shape, mode)
}

///|
/// Decompresses a 16-bit signed promoted ZFP stream back into `-32768..32767`.
pub fn decompress_i16(
  stream : Bytes,
) -> (Array[Int32], ZfpShape, ZfpHeader) raise ZfpError {
  let (i32_vals, shp, hdr) = decompress_i32(stream)
  (demote_i16_array(i32_vals), shp, hdr)
}

///|
/// Compresses a 1D-4D unsigned 16-bit integer array (`0..65535`, e.g. CT/DICOM) via `uint16 -> int32` promotion.
pub fn compress_u16(
  data : Array[Int32],
  shape : ZfpShape,
  mode : ZfpMode,
) -> Bytes raise ZfpError {
  validate_shape_and_len(data.length(), shape)
  compress_i32(promote_u16_array(data), shape, mode)
}

///|
/// Decompresses an unsigned 16-bit promoted ZFP stream back into `0..65535`.
pub fn decompress_u16(
  stream : Bytes,
) -> (Array[Int32], ZfpShape, ZfpHeader) raise ZfpError {
  let (i32_vals, shp, hdr) = decompress_i32(stream)
  (demote_u16_array(i32_vals), shp, hdr)
}
