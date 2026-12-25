///|
/// Non-contiguous strided view descriptor matching `LLNL/zfp` `zfp_field_set_stride_*d`.
/// Enables zero-copy compression/decompression of AoS interleaved channels, ROI sub-volumes,
/// and Fortran-ordered arrays.
#derive(Eq, @debug.Debug)
pub(all) struct StridedLayout {
  offset : Int32
  shape : ZfpShape
  sx : Int32
  sy : Int32
  sz : Int32
  sw : Int32
}

///|
/// Constructs a standard C-order contiguous `StridedLayout` for `shape`.
pub fn strided_contiguous(
  shape : ZfpShape,
  offset~ : Int32 = 0,
) -> StridedLayout {
  let (nx, ny, nz, _) = shape.extents()
  { offset, shape, sx: 1, sy: nx, sz: nx * ny, sw: nx * ny * nz, }
}

///|
fn check_strided_bounds(
  len : Int32,
  layout : StridedLayout,
) -> Unit raise ZfpError {
  layout.shape.validate()
  let (nx, ny, nz, nw) = layout.shape.extents()
  let dx = layout.sx * (nx - 1)
  let dy = layout.sy * (ny - 1)
  let dz = layout.sz * (nz - 1)
  let dw = layout.sw * (nw - 1)
  let min_off = layout.offset +
    min_i(dx, 0) +
    min_i(dy, 0) +
    min_i(dz, 0) +
    min_i(dw, 0)
  let max_off = layout.offset +
    max_i(dx, 0) +
    max_i(dy, 0) +
    max_i(dz, 0) +
    max_i(dw, 0)
  if min_off < 0 || max_off >= len {
    raise ZfpError::InvalidInputLength(
      "Strided view indices [\{min_off}..\{max_off}] out of bounds [0..\{len - 1}]",
    )
  }
}

///|
fn[T : Default] gather_strided(
  data : Array[T],
  layout : StridedLayout,
) -> Array[T] {
  let (nx, ny, nz, nw) = layout.shape.extents()
  let total = layout.shape.element_count()
  let out = Array::make(total, T::default())
  let mut k = 0
  for w = 0; w < nw; w = w + 1 {
    let w_off = layout.offset + w * layout.sw
    for z = 0; z < nz; z = z + 1 {
      let z_off = w_off + z * layout.sz
      for y = 0; y < ny; y = y + 1 {
        let y_off = z_off + y * layout.sy
        for x = 0; x < nx; x = x + 1 {
          out[k] = data[y_off + x * layout.sx]
          k += 1
        }
      }
    }
  }
  out
}

///|
fn[T] scatter_strided(
  src : Array[T],
  dst : Array[T],
  layout : StridedLayout,
) -> Unit {
  let (nx, ny, nz, nw) = layout.shape.extents()
  let mut k = 0
  for w = 0; w < nw; w = w + 1 {
    let w_off = layout.offset + w * layout.sw
    for z = 0; z < nz; z = z + 1 {
      let z_off = w_off + z * layout.sz
      for y = 0; y < ny; y = y + 1 {
        let y_off = z_off + y * layout.sy
        for x = 0; x < nx; x = x + 1 {
          dst[y_off + x * layout.sx] = src[k]
          k += 1
        }
      }
    }
  }
}

///|
/// Compresses a strided / ROI / AoS `Double` view into a standard self-describing ZFP stream.
pub fn compress_strided_f64(
  data : Array[Double],
  layout : StridedLayout,
  mode : ZfpMode,
) -> Bytes raise ZfpError {
  check_strided_bounds(data.length(), layout)
  let flat = gather_strided(data, layout)
  compress_f64(flat, layout.shape, mode)
}

///|
/// Decompresses a ZFP stream directly into a strided `Double` destination array without
/// disturbing untouched elements outside the view (e.g. other AoS channels or outer halo).
pub fn decompress_strided_f64_into(
  stream : Bytes,
  dst : Array[Double],
  layout : StridedLayout,
) -> ZfpHeader raise ZfpError {
  check_strided_bounds(dst.length(), layout)
  let (vals, shp, hdr) = decompress_f64(stream)
  if shp != layout.shape {
    raise ZfpError::InvalidDimensions(
      "Stream shape does not match strided destination shape",
    )
  }
  scatter_strided(vals, dst, layout)
  hdr
}

///|
/// Compresses a strided / ROI / AoS `Float` view into a standard self-describing ZFP stream.
pub fn compress_strided_f32(
  data : Array[Float],
  layout : StridedLayout,
  mode : ZfpMode,
) -> Bytes raise ZfpError {
  check_strided_bounds(data.length(), layout)
  let flat = gather_strided(data, layout)
  compress_f32(flat, layout.shape, mode)
}

///|
/// Decompresses a ZFP stream directly into a strided `Float` destination array.
pub fn decompress_strided_f32_into(
  stream : Bytes,
  dst : Array[Float],
  layout : StridedLayout,
) -> ZfpHeader raise ZfpError {
  check_strided_bounds(dst.length(), layout)
  let (vals, shp, hdr) = decompress_f32(stream)
  if shp != layout.shape {
    raise ZfpError::InvalidDimensions(
      "Stream shape does not match strided destination shape",
    )
  }
  scatter_strided(vals, dst, layout)
  hdr
}
