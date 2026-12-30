///|
pub const ZFP_CODEC_VERSION : Int32 = 5

///|
pub const ZFP_MIN_BITS : Int32 = 1

///|
pub const ZFP_MAX_BITS : Int32 = 16658

///|
pub const ZFP_MAX_PREC : Int32 = 64

///|
pub const ZFP_MIN_EXP : Int32 = -1074

///|
pub const ZFP_MODE_SHORT_MAX : UInt64 = 4094UL

///|
/// Header bitmask constants matching `ZFP_HEADER_*` in `LLNL/zfp/include/zfp.h`.
pub const ZFP_HEADER_NONE : Int32 = 0

///|
pub const ZFP_HEADER_MAGIC : Int32 = 1

///|
pub const ZFP_HEADER_META : Int32 = 2

///|
pub const ZFP_HEADER_MODE : Int32 = 4

///|
pub const ZFP_HEADER_FULL : Int32 = 7

///|
/// Scalar element type stored in a ZFP array (`zfp_type` in LLNL/zfp).
#derive(Eq, @debug.Debug)
pub(all) enum ZfpType {
  Int32
  Int64
  Float32
  Float64
}

///|
/// Compression mode and parameter specification (`zfp_config` / `zfp_mode` in LLNL/zfp).
#derive(Eq, @debug.Debug)
pub(all) enum ZfpMode {
  Reversible
  FixedRate(Double)
  FixedPrecision(Int32)
  FixedAccuracy(Double)
  Expert(Int32, Int32, Int32, Int32)
}

///|
/// Dimensionality and shape of a 1D-4D array.
#derive(Eq, @debug.Debug)
pub(all) enum ZfpShape {
  Dim1(Int32)
  Dim2(Int32, Int32)
  Dim3(Int32, Int32, Int32)
  Dim4(Int32, Int32, Int32, Int32)
}

///|
/// Errors returned by ZFP compression, decompression, and `.npy` parsing.
#derive(Eq, @debug.Debug)
pub(all) suberror ZfpError {
  InvalidDimensions(String)
  InvalidParameters(String)
  InvalidHeader(String)
  InvalidInputLength(String)
  TruncatedStream(String)
  UnsupportedFormat(String)
}

///|
/// Low-level ZFP stream encoding parameters matching `zfp_stream` in LLNL/zfp.
#derive(Eq, @debug.Debug)
pub(all) struct ZfpParams {
  minbits : Int32
  maxbits : Int32
  maxprec : Int32
  minexp : Int32
}

///|
/// Parsed ZFP codec v5 stream header metadata.
#derive(Eq, @debug.Debug)
pub(all) struct ZfpHeader {
  codec_version : Int32
  scalar_type : ZfpType
  shape : ZfpShape
  params : ZfpParams
  header_bits : Int32
}

///|
/// Reconstruction error and compression ratio metrics.
#derive(Eq, @debug.Debug)
pub(all) struct ZfpMetrics {
  element_count : Int32
  uncompressed_bytes : Int32
  compressed_bytes : Int32
  compression_ratio : Double
  max_abs_error : Double
  rmse : Double
  psnr_db : Double
  exact_match : Bool
}

///|
pub fn ZfpType::code(self : ZfpType) -> Int32 {
  match self {
    Int32 => 1
    Int64 => 2
    Float32 => 3
    Float64 => 4
  }
}

///|
pub fn ZfpType::from_code(code : Int32) -> ZfpType raise ZfpError {
  match code {
    1 => Int32
    2 => Int64
    3 => Float32
    4 => Float64
    _ => raise ZfpError::InvalidHeader("Unknown ZFP scalar type code: \{code}")
  }
}

///|
pub fn ZfpType::byte_size(self : ZfpType) -> Int32 {
  match self {
    Int32 => 4
    Int64 => 8
    Float32 => 4
    Float64 => 8
  }
}

///|
pub fn ZfpType::bit_precision(self : ZfpType) -> Int32 {
  match self {
    Int32 => 32
    Int64 => 64
    Float32 => 32
    Float64 => 64
  }
}

///|
pub fn ZfpShape::dims(self : ZfpShape) -> Int32 {
  match self {
    Dim1(_) => 1
    Dim2(_, _) => 2
    Dim3(_, _, _) => 3
    Dim4(_, _, _, _) => 4
  }
}

///|
pub fn ZfpShape::element_count(self : ZfpShape) -> Int32 {
  match self {
    Dim1(nx) => nx
    Dim2(nx, ny) => nx * ny
    Dim3(nx, ny, nz) => nx * ny * nz
    Dim4(nx, ny, nz, nw) => nx * ny * nz * nw
  }
}

///|
pub fn ZfpShape::extents(self : ZfpShape) -> (Int32, Int32, Int32, Int32) {
  match self {
    Dim1(nx) => (nx, 1, 1, 1)
    Dim2(nx, ny) => (nx, ny, 1, 1)
    Dim3(nx, ny, nz) => (nx, ny, nz, 1)
    Dim4(nx, ny, nz, nw) => (nx, ny, nz, nw)
  }
}

///|
pub fn ZfpShape::validate(self : ZfpShape) -> Unit raise ZfpError {
  match self {
    Dim1(nx) =>
      if nx <= 0 {
        raise ZfpError::InvalidDimensions(
          "1D dimension nx must be > 0, got \{nx}",
        )
      }
    Dim2(nx, ny) =>
      if nx <= 0 || ny <= 0 || nx > 0x1000000 || ny > 0x1000000 {
        raise ZfpError::InvalidDimensions(
          "2D dimensions (\{nx}, \{ny}) out of valid ZFP range [1, 2^24]",
        )
      }
    Dim3(nx, ny, nz) =>
      if nx <= 0 ||
        ny <= 0 ||
        nz <= 0 ||
        nx > 0x10000 ||
        ny > 0x10000 ||
        nz > 0x10000 {
        raise ZfpError::InvalidDimensions(
          "3D dimensions (\{nx}, \{ny}, \{nz}) out of valid ZFP range [1, 65536]",
        )
      }
    Dim4(nx, ny, nz, nw) =>
      if nx <= 0 ||
        ny <= 0 ||
        nz <= 0 ||
        nw <= 0 ||
        nx > 0x1000 ||
        ny > 0x1000 ||
        nz > 0x1000 ||
        nw > 0x1000 {
        raise ZfpError::InvalidDimensions(
          "4D dimensions (\{nx}, \{ny}, \{nz}, \{nw}) out of valid ZFP range [1, 4096]",
        )
      }
  }
}

///|
/// Computes base-2 frexp `(mantissa, exp)` with `x == mantissa * 2^exp` and `0.5 <= |mantissa| < 1.0`.
pub fn zfp_frexp(x : Double) -> (Double, Int32) {
  if x == 0.0 || x != x {
    return (0.0, 0)
  }
  let bits = x.reinterpret_as_uint64()
  let sign = if bits >> 63 != 0UL { -1.0 } else { 1.0 }
  let raw_exp = ((bits >> 52) & 0x7FFUL).to_int()
  let frac = bits & 0xFFFFFFFFFFFFFUL
  if raw_exp == 0x7FF {
    return (x, 0)
  }
  if raw_exp == 0 {
    // Subnormal: normalize by scaling up by 2^54
    let scaled = (x * 18014398509481984.0).abs()
    let sbits = scaled.reinterpret_as_uint64()
    let sexp = ((sbits >> 52) & 0x7FFUL).to_int() - 1022 - 54
    let mant_bits = (sbits & 0xFFFFFFFFFFFFFUL) | (1022UL << 52)
    return (sign * mant_bits.reinterpret_as_double(), sexp)
  }
  let e = raw_exp - 1022
  let mant_bits = frac | (1022UL << 52)
  (sign * mant_bits.reinterpret_as_double(), e)
}

///|
/// Computes `x * 2^exp` safely without overflowing intermediate bit manipulation.
pub fn zfp_ldexp(x : Double, exp : Int32) -> Double {
  if x == 0.0 || x != x {
    return x
  }
  let mut val = x
  let mut rem = exp
  while rem > 1023 {
    val = val * 8.9884656743115795e307 // 2^1023
    rem -= 1023
    if val == 0.0 || val.is_inf() {
      return val
    }
  }
  while rem < -1022 {
    val = val * 2.2250738585072014e-308 // 2^-1022
    rem += 1022
    if val == 0.0 {
      return val
    }
  }
  let scale_bits = (rem + 1023).to_uint64() << 52
  val * scale_bits.reinterpret_as_double()
}

///|
pub fn ZfpParams::is_reversible(self : ZfpParams) -> Bool {
  self.minexp < ZFP_MIN_EXP
}

///|
pub fn ZfpParams::mode_kind(self : ZfpParams) -> String {
  if self.minbits > self.maxbits || self.maxprec <= 0 || self.maxprec > 64 {
    return "null"
  }
  if self.minbits == ZFP_MIN_BITS &&
    self.maxbits == ZFP_MAX_BITS &&
    self.maxprec == ZFP_MAX_PREC &&
    self.minexp == ZFP_MIN_EXP {
    return "expert"
  }
  if self.minbits == self.maxbits &&
    self.maxbits >= 1 &&
    self.maxbits <= ZFP_MAX_BITS &&
    self.maxprec >= ZFP_MAX_PREC &&
    self.minexp == ZFP_MIN_EXP {
    return "fixed_rate"
  }
  if self.minbits <= ZFP_MIN_BITS &&
    self.maxbits >= ZFP_MAX_BITS &&
    self.maxprec >= 1 &&
    self.minexp == ZFP_MIN_EXP {
    return "fixed_precision"
  }
  if self.minbits <= ZFP_MIN_BITS &&
    self.maxbits >= ZFP_MAX_BITS &&
    self.maxprec >= ZFP_MAX_PREC &&
    self.minexp >= ZFP_MIN_EXP {
    return "fixed_accuracy"
  }
  if self.minbits <= ZFP_MIN_BITS &&
    self.maxbits >= ZFP_MAX_BITS &&
    self.maxprec >= ZFP_MAX_PREC &&
    self.minexp < ZFP_MIN_EXP {
    return "reversible"
  }
  "expert"
}

///|
/// Converts a high-level `ZfpMode` into concrete `ZfpParams` matching LLNL/zfp `zfp_stream_set_*`.
pub fn resolve_params(
  mode : ZfpMode,
  scalar_type : ZfpType,
  dims : Int32,
) -> ZfpParams raise ZfpError {
  if dims < 1 || dims > 4 {
    raise ZfpError::InvalidDimensions(
      "ZFP dimensionality must be 1..4, got \{dims}",
    )
  }
  match mode {
    Reversible =>
      {
        minbits: ZFP_MIN_BITS,
        maxbits: ZFP_MAX_BITS,
        maxprec: ZFP_MAX_PREC,
        minexp: ZFP_MIN_EXP - 1,
      }
    FixedRate(rate) => {
      if rate <= 0.0 || rate.is_nan() || rate.is_inf() {
        raise ZfpError::InvalidParameters(
          "FixedRate must be positive finite, got \{rate}",
        )
      }
      let n = (1 << (2 * dims)).to_double()
      let mut bits = @math.floor(n * rate + 0.5).to_int()
      match scalar_type {
        Float32 => if bits < 9 { bits = 9 }
        Float64 => if bits < 12 { bits = 12 }
        Int32 | Int64 => ()
      }
      if bits < 1 {
        bits = 1
      }
      if bits > ZFP_MAX_BITS {
        bits = ZFP_MAX_BITS
      }
      {
        minbits: bits,
        maxbits: bits,
        maxprec: ZFP_MAX_PREC,
        minexp: ZFP_MIN_EXP,
      }
    }
    FixedPrecision(prec) => {
      if prec < 0 {
        raise ZfpError::InvalidParameters(
          "FixedPrecision must be >= 0, got \{prec}",
        )
      }
      let p = if prec == 0 {
        ZFP_MAX_PREC
      } else if prec > ZFP_MAX_PREC {
        ZFP_MAX_PREC
      } else {
        prec
      }
      {
        minbits: ZFP_MIN_BITS,
        maxbits: ZFP_MAX_BITS,
        maxprec: p,
        minexp: ZFP_MIN_EXP,
      }
    }
    FixedAccuracy(tolerance) => {
      if tolerance < 0.0 || tolerance.is_nan() || tolerance.is_inf() {
        raise ZfpError::InvalidParameters(
          "FixedAccuracy tolerance must be finite and >= 0, got \{tolerance}",
        )
      }
      let emin = if tolerance > 0.0 {
        let (_, e) = zfp_frexp(tolerance)
        e - 1
      } else {
        ZFP_MIN_EXP
      }
      {
        minbits: ZFP_MIN_BITS,
        maxbits: ZFP_MAX_BITS,
        maxprec: ZFP_MAX_PREC,
        minexp: emin,
      }
    }
    Expert(minbits, maxbits, maxprec, minexp) => {
      if minbits < 0 ||
        minbits > maxbits ||
        maxprec <= 0 ||
        maxprec > ZFP_MAX_PREC {
        raise ZfpError::InvalidParameters(
          "Invalid expert params: minbits=\{minbits}, maxbits=\{maxbits}, maxprec=\{maxprec}",
        )
      }
      { minbits, maxbits, maxprec, minexp, }
    }
  }
}

///|
pub fn ZfpMode::to_params(
  self : ZfpMode,
  scalar_type : ZfpType,
  dims : Int32,
) -> ZfpParams raise ZfpError {
  resolve_params(self, scalar_type, dims)
}
