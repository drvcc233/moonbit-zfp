///|
/// Parsed NumPy `.npy` v1.0 / v2.0 container holding typed data and ZFP shape.
pub(all) enum NpyPayload {
  Int32Data(Array[Int32])
  Int64Data(Array[Int64])
  Float32Data(Array[Float])
  Float64Data(Array[Double])
}

///|
pub(all) struct NpyArray {
  scalar_type : ZfpType
  shape : ZfpShape
  payload : NpyPayload
}

///|
fn npy_shape_from_dims(dims : Array[Int32]) -> ZfpShape raise ZfpError {
  // NumPy C-order stores innermost axis last:
  // 1D: (nx,) -> Dim1(nx)
  // 2D: (ny, nx) -> Dim2(nx, ny)
  // 3D: (nz, ny, nx) -> Dim3(nx, ny, nz)
  // 4D: (nw, nz, ny, nx) -> Dim4(nx, ny, nz, nw)
  match dims.length() {
    1 => ZfpShape::Dim1(dims[0])
    2 => ZfpShape::Dim2(dims[1], dims[0])
    3 => ZfpShape::Dim3(dims[2], dims[1], dims[0])
    4 => ZfpShape::Dim4(dims[3], dims[2], dims[1], dims[0])
    n =>
      raise ZfpError::UnsupportedFormat(
        "ZFP supports 1D-4D arrays, got \{n}D .npy array",
      )
  }
}

///|
fn npy_shape_tuple_string(shape : ZfpShape) -> String {
  match shape {
    Dim1(nx) => "(\{nx},)"
    Dim2(nx, ny) => "(\{ny}, \{nx})"
    Dim3(nx, ny, nz) => "(\{nz}, \{ny}, \{nx})"
    Dim4(nx, ny, nz, nw) => "(\{nw}, \{nz}, \{ny}, \{nx})"
  }
}

///|
fn npy_descr_string(t : ZfpType) -> String {
  match t {
    Int32 => "<i4"
    Int64 => "<i8"
    Float32 => "<f4"
    Float64 => "<f8"
  }
}

///|
fn find_substring_after(s : String, pat : String, start : Int32) -> Int32 {
  let slen = s.length()
  let plen = pat.length()
  if plen == 0 || start < 0 || start + plen > slen {
    return -1
  }
  for i = start; i <= slen - plen; i = i + 1 {
    let mut ok = true
    for j = 0; j < plen; j = j + 1 {
      if s[i + j] != pat[j] {
        ok = false
        break
      }
    }
    if ok {
      return i
    }
  }
  -1
}

///|
fn parse_positive_int(tok : String) -> Int32 raise ZfpError {
  if tok.is_empty() {
    raise ZfpError::InvalidHeader("Empty dimension token in .npy shape")
  }
  let mut acc = 0
  for i = 0; i < tok.length(); i = i + 1 {
    let ch = tok[i].to_int()
    if ch < 48 || ch > 57 {
      raise ZfpError::InvalidHeader("Invalid dimension in .npy shape: \{tok}")
    }
    acc = acc * 10 + (ch - 48)
  }
  acc
}

///|
fn parse_npy_header_dict(
  header_text : String,
) -> (String, Bool, Array[Int32]) raise ZfpError {
  // Locate 'descr'
  let d_idx = find_substring_after(header_text, "'descr'", 0)
  if d_idx < 0 {
    raise ZfpError::InvalidHeader("Missing 'descr' in .npy header")
  }
  let q1 = find_substring_after(header_text, "'", d_idx + 7)
  if q1 < 0 {
    raise ZfpError::InvalidHeader("Malformed 'descr' quote in .npy header")
  }
  let q2 = find_substring_after(header_text, "'", q1 + 1)
  if q2 < 0 {
    raise ZfpError::InvalidHeader("Unterminated 'descr' value in .npy header")
  }
  let descr = header_text[q1 + 1:q2].to_owned()

  // Locate 'fortran_order' (supported cleanly by transposing column-major payloads on parse)
  let f_idx = find_substring_after(header_text, "'fortran_order'", 0)
  let fortran_order = if f_idx >= 0 {
    let true_idx = find_substring_after(header_text, "True", f_idx)
    let false_idx = find_substring_after(header_text, "False", f_idx)
    true_idx >= 0 && (false_idx < 0 || true_idx < false_idx)
  } else {
    false
  }

  // Locate 'shape'
  let s_idx = find_substring_after(header_text, "'shape'", 0)
  if s_idx < 0 {
    raise ZfpError::InvalidHeader("Missing 'shape' in .npy header")
  }
  let p1 = find_substring_after(header_text, "(", s_idx)
  let p2 = find_substring_after(header_text, ")", p1 + 1)
  if p1 < 0 || p2 < 0 {
    raise ZfpError::InvalidHeader("Malformed 'shape' tuple in .npy header")
  }
  let inner = header_text[p1 + 1:p2].to_owned()
  let dims : Array[Int32] = []
  let cur = StringBuilder()
  for i = 0; i < inner.length(); i = i + 1 {
    let ch = inner[i]
    if ch == ',' {
      let tok = cur.to_string().trim().to_owned()
      if !tok.is_empty() {
        dims.push(parse_positive_int(tok))
      }
      cur.reset()
    } else {
      cur.write_char(ch.to_int().unsafe_to_char())
    }
  }
  let tail = cur.to_string().trim().to_owned()
  if !tail.is_empty() {
    dims.push(parse_positive_int(tail))
  }
  if dims.is_empty() {
    raise ZfpError::UnsupportedFormat("Scalar 0D .npy arrays are not supported")
  }
  (descr, fortran_order, dims)
}

///|
fn read_u32_with_endian(
  bytes : Bytes,
  off : Int32,
  big_endian : Bool,
) -> UInt32 {
  if big_endian {
    (bytes[off].to_int().reinterpret_as_uint() << 24) |
    (bytes[off + 1].to_int().reinterpret_as_uint() << 16) |
    (bytes[off + 2].to_int().reinterpret_as_uint() << 8) |
    bytes[off + 3].to_int().reinterpret_as_uint()
  } else {
    bytes[off].to_int().reinterpret_as_uint() |
    (bytes[off + 1].to_int().reinterpret_as_uint() << 8) |
    (bytes[off + 2].to_int().reinterpret_as_uint() << 16) |
    (bytes[off + 3].to_int().reinterpret_as_uint() << 24)
  }
}

///|
fn read_u64_with_endian(
  bytes : Bytes,
  off : Int32,
  big_endian : Bool,
) -> UInt64 {
  if big_endian {
    (bytes[off].to_int().to_uint64() << 56) |
    (bytes[off + 1].to_int().to_uint64() << 48) |
    (bytes[off + 2].to_int().to_uint64() << 40) |
    (bytes[off + 3].to_int().to_uint64() << 32) |
    (bytes[off + 4].to_int().to_uint64() << 24) |
    (bytes[off + 5].to_int().to_uint64() << 16) |
    (bytes[off + 6].to_int().to_uint64() << 8) |
    bytes[off + 7].to_int().to_uint64()
  } else {
    bytes[off].to_int().to_uint64() |
    (bytes[off + 1].to_int().to_uint64() << 8) |
    (bytes[off + 2].to_int().to_uint64() << 16) |
    (bytes[off + 3].to_int().to_uint64() << 24) |
    (bytes[off + 4].to_int().to_uint64() << 32) |
    (bytes[off + 5].to_int().to_uint64() << 40) |
    (bytes[off + 6].to_int().to_uint64() << 48) |
    (bytes[off + 7].to_int().to_uint64() << 56)
  }
}

///|
fn push_u32_le(out : Array[Byte], v : UInt32) -> Unit {
  out.push((v & 0xFFU).reinterpret_as_int().to_byte())
  out.push(((v >> 8) & 0xFFU).reinterpret_as_int().to_byte())
  out.push(((v >> 16) & 0xFFU).reinterpret_as_int().to_byte())
  out.push(((v >> 24) & 0xFFU).reinterpret_as_int().to_byte())
}

///|
fn push_u64_le(out : Array[Byte], v : UInt64) -> Unit {
  for i = 0; i < 8; i = i + 1 {
    out.push(((v >> (i * 8)) & 0xFFUL).to_int().to_byte())
  }
}

///|
fn[T : Default] reorder_fortran(src : Array[T], shp : ZfpShape) -> Array[T] {
  let (nx, ny, nz, nw) = shp.extents()
  let dst = Array::make(src.length(), T::default())
  let mut k = 0
  match shp.dims() {
    2 =>
      for y = 0; y < ny; y = y + 1 {
        for x = 0; x < nx; x = x + 1 {
          dst[k] = src[x * ny + y]
          k += 1
        }
      }
    3 =>
      for z = 0; z < nz; z = z + 1 {
        for y = 0; y < ny; y = y + 1 {
          for x = 0; x < nx; x = x + 1 {
            dst[k] = src[(x * ny + y) * nz + z]
            k += 1
          }
        }
      }
    _ =>
      for w = 0; w < nw; w = w + 1 {
        for z = 0; z < nz; z = z + 1 {
          for y = 0; y < ny; y = y + 1 {
            for x = 0; x < nx; x = x + 1 {
              dst[k] = src[((x * ny + y) * nz + z) * nw + w]
              k += 1
            }
          }
        }
      }
  }
  dst
}

///|
/// Parses a NumPy `.npy` v1.0/v2.0 binary file supporting `<f8`, `>f8`, `<f4`, `>f4`, `<i4`, `>i4`, `<i8`, `>i8`, and both C-order and Fortran-order.
pub fn parse_npy(bytes : Bytes) -> NpyArray raise ZfpError {
  if bytes.length() < 10 {
    raise ZfpError::InvalidHeader("File too short to be a valid .npy file")
  }
  if bytes[0] != b'\x93' ||
    bytes[1] != b'N' ||
    bytes[2] != b'U' ||
    bytes[3] != b'M' ||
    bytes[4] != b'P' ||
    bytes[5] != b'Y' {
    raise ZfpError::InvalidHeader("Invalid .npy magic prefix")
  }
  let major = bytes[6].to_int()
  let minor = bytes[7].to_int()
  let (hdr_len, data_start) = match major {
    1 => {
      let l = bytes[8].to_int() + (bytes[9].to_int() << 8)
      (l, 10 + l)
    }
    2 => {
      if bytes.length() < 12 {
        raise ZfpError::InvalidHeader("Truncated .npy v2.0 header length")
      }
      let l = bytes[8].to_int() +
        (bytes[9].to_int() << 8) +
        (bytes[10].to_int() << 16) +
        (bytes[11].to_int() << 24)
      (l, 12 + l)
    }
    _ =>
      raise ZfpError::UnsupportedFormat(
        "Unsupported .npy version \{major}.\{minor}",
      )
  }
  if bytes.length() < data_start {
    raise ZfpError::TruncatedStream(".npy header extends beyond file length")
  }
  let hdr_start = data_start - hdr_len
  let sb = StringBuilder()
  for i = hdr_start; i < data_start; i = i + 1 {
    sb.write_char(bytes[i].to_int().unsafe_to_char())
  }
  let (descr, fortran_order, dims) = parse_npy_header_dict(sb.to_string())
  let shape = npy_shape_from_dims(dims)
  shape.validate()
  let (scalar_type, big_endian) = match descr {
    "<f8" | "=f8" => (ZfpType::Float64, false)
    ">f8" => (ZfpType::Float64, true)
    "<f4" | "=f4" => (ZfpType::Float32, false)
    ">f4" => (ZfpType::Float32, true)
    "<i4" | "=i4" => (ZfpType::Int32, false)
    ">i4" => (ZfpType::Int32, true)
    "<i8" | "=i8" => (ZfpType::Int64, false)
    ">i8" => (ZfpType::Int64, true)
    _ => raise ZfpError::UnsupportedFormat("Unsupported .npy dtype: \{descr}")
  }
  let count = shape.element_count()
  let need_bytes = count * scalar_type.byte_size()
  if bytes.length() - data_start < need_bytes {
    raise ZfpError::TruncatedStream(
      "Truncated .npy payload: expected \{need_bytes} bytes, got \{bytes.length() - data_start}",
    )
  }
  let payload = match scalar_type {
    Float64 => {
      let arr = Array::make(count, 0.0)
      for i = 0; i < count; i = i + 1 {
        let bits = read_u64_with_endian(bytes, data_start + i * 8, big_endian)
        arr[i] = bits.reinterpret_as_double()
      }
      NpyPayload::Float64Data(arr)
    }
    Float32 => {
      let arr = Array::make(count, (0.0 : Float))
      for i = 0; i < count; i = i + 1 {
        let bits = read_u32_with_endian(bytes, data_start + i * 4, big_endian)
        arr[i] = Float::reinterpret_from_int(bits.reinterpret_as_int())
      }
      NpyPayload::Float32Data(arr)
    }
    Int32 => {
      let arr = Array::make(count, 0)
      for i = 0; i < count; i = i + 1 {
        let bits = read_u32_with_endian(bytes, data_start + i * 4, big_endian)
        arr[i] = bits.reinterpret_as_int()
      }
      NpyPayload::Int32Data(arr)
    }
    Int64 => {
      let arr = Array::make(count, 0L)
      for i = 0; i < count; i = i + 1 {
        let bits = read_u64_with_endian(bytes, data_start + i * 8, big_endian)
        arr[i] = bits.reinterpret_as_int64()
      }
      NpyPayload::Int64Data(arr)
    }
  }
  if !fortran_order || shape.dims() == 1 {
    return { scalar_type, shape, payload, }
  }
  let c_payload = match payload {
    Float64Data(a) => NpyPayload::Float64Data(reorder_fortran(a, shape))
    Float32Data(a) => NpyPayload::Float32Data(reorder_fortran(a, shape))
    Int32Data(a) => NpyPayload::Int32Data(reorder_fortran(a, shape))
    Int64Data(a) => NpyPayload::Int64Data(reorder_fortran(a, shape))
  }
  { scalar_type, shape, payload: c_payload, }
}

///|
/// Serializes a `NpyArray` into standard NumPy `.npy` v1.0 format (64-byte aligned header).
pub fn serialize_npy(arr : NpyArray) -> Bytes raise ZfpError {
  arr.shape.validate()
  let count = arr.shape.element_count()
  let descr = npy_descr_string(arr.scalar_type)
  let shape_str = npy_shape_tuple_string(arr.shape)
  let dict = "{'descr': '\{descr}', 'fortran_order': False, 'shape': \{shape_str}, }"
  let prefix_len = 10
  let total_unpadded = prefix_len + dict.length() + 1
  let pad_len = (64 - total_unpadded % 64) % 64
  let hdr_len = dict.length() + pad_len + 1
  let data_bytes = count * arr.scalar_type.byte_size()
  let out : Array[Byte] = Array(capacity=prefix_len + hdr_len + data_bytes)
  // Magic
  out.push(b'\x93')
  out.push(b'N')
  out.push(b'U')
  out.push(b'M')
  out.push(b'P')
  out.push(b'Y')
  out.push(b'\x01')
  out.push(b'\x00')
  out.push((hdr_len & 0xFF).to_byte())
  out.push(((hdr_len >> 8) & 0xFF).to_byte())
  for i = 0; i < dict.length(); i = i + 1 {
    out.push((dict[i].to_int() & 0xFF).to_byte())
  }
  for _j = 0; _j < pad_len; _j = _j + 1 {
    out.push(b' ')
  }
  out.push(b'\n')
  match arr.payload {
    Float64Data(vals) => {
      if vals.length() != count {
        raise ZfpError::InvalidInputLength(
          "Float64 .npy payload length mismatch",
        )
      }
      for v in vals {
        push_u64_le(out, v.reinterpret_as_uint64())
      }
    }
    Float32Data(vals) => {
      if vals.length() != count {
        raise ZfpError::InvalidInputLength(
          "Float32 .npy payload length mismatch",
        )
      }
      for v in vals {
        push_u32_le(out, v.reinterpret_as_uint())
      }
    }
    Int32Data(vals) => {
      if vals.length() != count {
        raise ZfpError::InvalidInputLength("Int32 .npy payload length mismatch")
      }
      for v in vals {
        push_u32_le(out, v.reinterpret_as_uint())
      }
    }
    Int64Data(vals) => {
      if vals.length() != count {
        raise ZfpError::InvalidInputLength("Int64 .npy payload length mismatch")
      }
      for v in vals {
        push_u64_le(out, v.reinterpret_as_uint64())
      }
    }
  }
  Bytes::from_array(out)
}
