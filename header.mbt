///|
fn clamp_int(v : Int32, lo : Int32, hi : Int32) -> Int32 {
  if v < lo {
    lo
  } else if v > hi {
    hi
  } else {
    v
  }
}

///|
/// Encodes field metadata (type + dims + extents) into 52 bits matching `zfp_field_metadata`.
pub fn encode_field_metadata(
  scalar_type : ZfpType,
  shape : ZfpShape,
) -> UInt64 raise ZfpError {
  shape.validate()
  let mut meta = 0UL
  match shape {
    Dim1(nx) => meta = (nx - 1).to_uint64()
    Dim2(nx, ny) => {
      meta = (ny - 1).to_uint64()
      meta = (meta << 24) + (nx - 1).to_uint64()
    }
    Dim3(nx, ny, nz) => {
      meta = (nz - 1).to_uint64()
      meta = (meta << 16) + (ny - 1).to_uint64()
      meta = (meta << 16) + (nx - 1).to_uint64()
    }
    Dim4(nx, ny, nz, nw) => {
      meta = (nw - 1).to_uint64()
      meta = (meta << 12) + (nz - 1).to_uint64()
      meta = (meta << 12) + (ny - 1).to_uint64()
      meta = (meta << 12) + (nx - 1).to_uint64()
    }
  }
  meta = (meta << 2) + (shape.dims() - 1).to_uint64()
  meta = (meta << 2) + (scalar_type.code() - 1).to_uint64()
  meta
}

///|
/// Decodes 52-bit field metadata matching `zfp_field_set_metadata`.
pub fn decode_field_metadata(
  meta_in : UInt64,
) -> (ZfpType, ZfpShape) raise ZfpError {
  let mut meta = meta_in
  let type_code = (meta & 0x3UL).to_int() + 1
  meta = meta >> 2
  let dims = (meta & 0x3UL).to_int() + 1
  meta = meta >> 2
  let scalar_type = ZfpType::from_code(type_code)
  let shape = match dims {
    1 => {
      let nx = (meta & 0xFFFFFFFFFFFFUL).to_int() + 1
      meta = meta >> 48
      ZfpShape::Dim1(nx)
    }
    2 => {
      let nx = (meta & 0xFFFFFFUL).to_int() + 1
      meta = meta >> 24
      let ny = (meta & 0xFFFFFFUL).to_int() + 1
      meta = meta >> 24
      ZfpShape::Dim2(nx, ny)
    }
    3 => {
      let nx = (meta & 0xFFFFUL).to_int() + 1
      meta = meta >> 16
      let ny = (meta & 0xFFFFUL).to_int() + 1
      meta = meta >> 16
      let nz = (meta & 0xFFFFUL).to_int() + 1
      meta = meta >> 16
      ZfpShape::Dim3(nx, ny, nz)
    }
    4 => {
      let nx = (meta & 0xFFFUL).to_int() + 1
      meta = meta >> 12
      let ny = (meta & 0xFFFUL).to_int() + 1
      meta = meta >> 12
      let nz = (meta & 0xFFFUL).to_int() + 1
      meta = meta >> 12
      let nw = (meta & 0xFFFUL).to_int() + 1
      meta = meta >> 12
      ZfpShape::Dim4(nx, ny, nz, nw)
    }
    _ =>
      raise ZfpError::InvalidHeader(
        "Unsupported dimension count in ZFP header: \{dims}",
      )
  }
  if meta != 0UL {
    raise ZfpError::InvalidHeader(
      "Non-zero trailing bits in ZFP field metadata",
    )
  }
  shape.validate()
  (scalar_type, shape)
}

///|
/// Encodes ZFP compression mode parameters into either 12-bit short or 64-bit long form (`zfp_stream_mode`).
pub fn encode_stream_mode(params : ZfpParams) -> (UInt64, Int32) {
  let kind = params.mode_kind()
  if kind == "fixed_rate" && params.maxbits <= 2048 {
    return ((params.maxbits - 1).to_uint64(), 12)
  }
  if kind == "fixed_precision" && params.maxprec <= 128 {
    return ((params.maxprec - 1 + 2048).to_uint64(), 12)
  }
  if kind == "reversible" {
    return (2176UL, 12)
  }
  if kind == "fixed_accuracy" && params.minexp <= 843 {
    let v = (params.minexp - ZFP_MIN_EXP + 2048 + 128 + 1).to_uint64()
    return (v, 12)
  }
  let minbits = clamp_int(params.minbits, 1, 0x8000) - 1
  let maxbits = clamp_int(params.maxbits, 1, 0x8000) - 1
  let maxprec = clamp_int(params.maxprec, 1, 0x0080) - 1
  let minexp = clamp_int(params.minexp + 16495, 0, 0x7FFF)
  let mut mode = minexp.to_uint64()
  mode = (mode << 7) + maxprec.to_uint64()
  mode = (mode << 15) + maxbits.to_uint64()
  mode = (mode << 15) + minbits.to_uint64()
  mode = (mode << 12) + 0xFFFUL
  (mode, 64)
}

///|
/// Decodes 12-bit or 64-bit ZFP compression mode encoding (`zfp_stream_set_mode`).
pub fn decode_stream_mode(mode_in : UInt64) -> ZfpParams raise ZfpError {
  if mode_in <= ZFP_MODE_SHORT_MAX {
    let m = mode_in.to_int()
    if m < 2048 {
      let bits = m + 1
      return {
        minbits: bits,
        maxbits: bits,
        maxprec: ZFP_MAX_PREC,
        minexp: ZFP_MIN_EXP,
      }
    }
    if m < 2048 + 128 {
      let maxprec = m + 1 - 2048
      return {
        minbits: ZFP_MIN_BITS,
        maxbits: ZFP_MAX_BITS,
        maxprec,
        minexp: ZFP_MIN_EXP,
      }
    }
    if m == 2048 + 128 {
      return {
        minbits: ZFP_MIN_BITS,
        maxbits: ZFP_MAX_BITS,
        maxprec: ZFP_MAX_PREC,
        minexp: ZFP_MIN_EXP - 1,
      }
    }
    let minexp = m + ZFP_MIN_EXP - (2048 + 128 + 1)
    return {
      minbits: ZFP_MIN_BITS,
      maxbits: ZFP_MAX_BITS,
      maxprec: ZFP_MAX_PREC,
      minexp,
    }
  }
  let mut mode = mode_in >> 12
  let minbits = (mode & 0x7FFFUL).to_int() + 1
  mode = mode >> 15
  let maxbits = (mode & 0x7FFFUL).to_int() + 1
  mode = mode >> 15
  let maxprec = (mode & 0x007FUL).to_int() + 1
  mode = mode >> 7
  let minexp = (mode & 0x7FFFUL).to_int() - 16495
  if minbits > maxbits || maxprec <= 0 || maxprec > ZFP_MAX_PREC {
    raise ZfpError::InvalidHeader(
      "Invalid decoded stream params: minbits=\{minbits}, maxbits=\{maxbits}, maxprec=\{maxprec}",
    )
  }
  { minbits, maxbits, maxprec, minexp, }
}

///|
pub fn write_full_header(
  w : BitWriter,
  scalar_type : ZfpType,
  shape : ZfpShape,
  params : ZfpParams,
) -> Int32 raise ZfpError {
  let start = w.wtell()
  // 32-bit magic: 'z', 'f', 'p', codec version 5
  ignore(w.write_bits(0x7AUL, 8))
  ignore(w.write_bits(0x66UL, 8))
  ignore(w.write_bits(0x70UL, 8))
  ignore(w.write_bits(ZFP_CODEC_VERSION.to_uint64(), 8))
  // 52-bit field metadata
  let meta = encode_field_metadata(scalar_type, shape)
  ignore(w.write_bits(meta, 52))
  // 12-bit or 64-bit mode
  let (mode_val, mode_bits) = encode_stream_mode(params)
  ignore(w.write_bits(mode_val, mode_bits))
  w.wtell() - start
}

///|
pub fn read_full_header(r : BitReader) -> ZfpHeader raise ZfpError {
  if r.bytes.length() < 12 {
    raise ZfpError::TruncatedStream(
      "ZFP stream too short for full header: \{r.bytes.length()} bytes",
    )
  }
  let start = r.rtell()
  let b0 = r.read_bits(8).to_int()
  let b1 = r.read_bits(8).to_int()
  let b2 = r.read_bits(8).to_int()
  let ver = r.read_bits(8).to_int()
  if b0 != 0x7A || b1 != 0x66 || b2 != 0x70 {
    raise ZfpError::InvalidHeader(
      "Invalid ZFP magic bytes: expected 'zfp', got [\{b0}, \{b1}, \{b2}]",
    )
  }
  if ver != ZFP_CODEC_VERSION {
    raise ZfpError::InvalidHeader(
      "Unsupported ZFP codec version \{ver}, expected \{ZFP_CODEC_VERSION}",
    )
  }
  let meta = r.read_bits(52)
  let (scalar_type, shape) = decode_field_metadata(meta)
  let mut mode = r.read_bits(12)
  if mode > ZFP_MODE_SHORT_MAX {
    if r.bytes.length() * 8 - r.rtell() < 52 {
      raise ZfpError::TruncatedStream("Truncated extended 64-bit mode header")
    }
    let hi = r.read_bits(52)
    mode = mode + (hi << 12)
  }
  let params = decode_stream_mode(mode)
  {
    codec_version: ver,
    scalar_type,
    shape,
    params,
    header_bits: r.rtell() - start,
  }
}

///|
/// Reads and inspects the ZFP header from compressed bytes without decoding the blocks.
pub fn inspect_header(data : Bytes) -> ZfpHeader raise ZfpError {
  let r = BitReader::new(data)
  read_full_header(r)
}
