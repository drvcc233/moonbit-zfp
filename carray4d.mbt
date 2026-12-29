///|
/// Cached random-access 4D fixed-rate compressed `Double` array (`ZfpArray4D`)
/// and zero-copy ROI sub-array view proxies (`SubArrayView2D`, `SubArrayView3D`).

///|
/// Cached random-access 4D compressed `Double` array (`zfp::array4<double>`).
pub struct ZfpArray4D {
  nx : Int32
  ny : Int32
  nz : Int32
  nw : Int32
  nbx : Int32
  nby : Int32
  nbz : Int32
  nbw : Int32
  priv store : CompressedBlockStore
}

///|
pub fn ZfpArray4D::new(
  nx : Int32,
  ny : Int32,
  nz : Int32,
  nw : Int32,
  rate~ : Double = 8.0,
  cache_slots~ : Int32 = 32,
) -> ZfpArray4D raise ZfpError {
  ZfpShape::Dim4(nx, ny, nz, nw).validate()
  let nbx = (nx + 3) / 4
  let nby = (ny + 3) / 4
  let nbz = (nz + 3) / 4
  let nbw = (nw + 3) / 4
  let total_blocks = nbx * nby * nbz * nbw
  let store = CompressedBlockStore::new(4, total_blocks, rate, cache_slots)
  { nx, ny, nz, nw, nbx, nby, nbz, nbw, store, }
}

///|
pub fn ZfpArray4D::from_array(
  data : Array[Double],
  nx : Int32,
  ny : Int32,
  nz : Int32,
  nw : Int32,
  rate~ : Double = 8.0,
  cache_slots~ : Int32 = 32,
) -> ZfpArray4D raise ZfpError {
  validate_shape_and_len(data.length(), ZfpShape::Dim4(nx, ny, nz, nw))
  let arr = ZfpArray4D::new(nx, ny, nz, nw, rate~, cache_slots~)
  let mut k = 0
  for w = 0; w < nw; w = w + 1 {
    for z = 0; z < nz; z = z + 1 {
      for y = 0; y < ny; y = y + 1 {
        for x = 0; x < nx; x = x + 1 {
          arr.set(x, y, z, w, data[k])
          k += 1
        }
      }
    }
  }
  arr.flush()
  arr
}

///|
fn ZfpArray4D::block_and_local(
  self : ZfpArray4D,
  x : Int32,
  y : Int32,
  z : Int32,
  w : Int32,
) -> (Int32, Int32) {
  let bx = x / 4
  let by = y / 4
  let bz = z / 4
  let bw = w / 4
  let lx = x % 4
  let ly = y % 4
  let lz = z % 4
  let lw = w % 4
  let bidx = ((bw * self.nbz + bz) * self.nby + by) * self.nbx + bx
  let lidx = 64 * lw + 16 * lz + 4 * ly + lx
  (bidx, lidx)
}

///|
pub fn ZfpArray4D::get(
  self : ZfpArray4D,
  x : Int32,
  y : Int32,
  z : Int32,
  w : Int32,
) -> Double {
  let (bidx, lidx) = self.block_and_local(x, y, z, w)
  let line = self.store.access_block(bidx)
  line.values[lidx]
}

///|
pub fn ZfpArray4D::set(
  self : ZfpArray4D,
  x : Int32,
  y : Int32,
  z : Int32,
  w : Int32,
  val : Double,
) -> Unit {
  let (bidx, lidx) = self.block_and_local(x, y, z, w)
  let line = self.store.access_block(bidx)
  line.values[lidx] = val
  line.dirty = true
}

///|
pub fn ZfpArray4D::flush(self : ZfpArray4D) -> Unit {
  self.store.flush_all()
}

///|
pub fn ZfpArray4D::compressed_bytes(self : ZfpArray4D) -> Int32 {
  self.store.storage.length()
}

///|
pub fn ZfpArray4D::cache_stats(self : ZfpArray4D) -> (Int32, Int32, Int32) {
  (self.store.hits, self.store.misses, self.store.flushes)
}

///|
pub fn ZfpArray4D::to_array(self : ZfpArray4D) -> Array[Double] {
  self.flush()
  let total = self.nx * self.ny * self.nz * self.nw
  let out = Array::make(total, 0.0)
  let mut k = 0
  for w = 0; w < self.nw; w = w + 1 {
    for z = 0; z < self.nz; z = z + 1 {
      for y = 0; y < self.ny; y = y + 1 {
        for x = 0; x < self.nx; x = x + 1 {
          out[k] = self.get(x, y, z, w)
          k += 1
        }
      }
    }
  }
  out
}

///|
/// ROI sub-array read/write view proxy over a `ZfpArray2D`.
pub struct SubArrayView2D {
  parent : ZfpArray2D
  x0 : Int32
  y0 : Int32
  nx : Int32
  ny : Int32
}

///|
pub fn ZfpArray2D::sub_view(
  self : ZfpArray2D,
  x0 : Int32,
  y0 : Int32,
  nx : Int32,
  ny : Int32,
) -> SubArrayView2D raise ZfpError {
  if nx <= 0 ||
    ny <= 0 ||
    x0 < 0 ||
    y0 < 0 ||
    x0 + nx > self.nx ||
    y0 + ny > self.ny {
    raise ZfpError::InvalidDimensions(
      "2D ROI (\{x0}..\{x0 + nx}, \{y0}..\{y0 + ny}) out of bounds (\{self.nx}, \{self.ny})",
    )
  }
  { parent: self, x0, y0, nx, ny, }
}

///|
pub fn SubArrayView2D::get(
  self : SubArrayView2D,
  x : Int32,
  y : Int32,
) -> Double {
  self.parent.get(self.x0 + x, self.y0 + y)
}

///|
pub fn SubArrayView2D::set(
  self : SubArrayView2D,
  x : Int32,
  y : Int32,
  val : Double,
) -> Unit {
  self.parent.set(self.x0 + x, self.y0 + y, val)
}

///|
pub fn SubArrayView2D::flush(self : SubArrayView2D) -> Unit {
  self.parent.flush()
}

///|
pub fn SubArrayView2D::extract_dense(self : SubArrayView2D) -> Array[Double] {
  let out = Array::make(self.nx * self.ny, 0.0)
  let mut k = 0
  for y = 0; y < self.ny; y = y + 1 {
    for x = 0; x < self.nx; x = x + 1 {
      out[k] = self.get(x, y)
      k += 1
    }
  }
  out
}

///|
/// ROI sub-volume read/write view proxy over a `ZfpArray3D`.
pub struct SubArrayView3D {
  parent : ZfpArray3D
  x0 : Int32
  y0 : Int32
  z0 : Int32
  nx : Int32
  ny : Int32
  nz : Int32
}

///|
pub fn ZfpArray3D::sub_view(
  self : ZfpArray3D,
  x0 : Int32,
  y0 : Int32,
  z0 : Int32,
  nx : Int32,
  ny : Int32,
  nz : Int32,
) -> SubArrayView3D raise ZfpError {
  if nx <= 0 ||
    ny <= 0 ||
    nz <= 0 ||
    x0 < 0 ||
    y0 < 0 ||
    z0 < 0 ||
    x0 + nx > self.nx ||
    y0 + ny > self.ny ||
    z0 + nz > self.nz {
    raise ZfpError::InvalidDimensions(
      "3D ROI (\{x0}..\{x0 + nx}, \{y0}..\{y0 + ny}, \{z0}..\{z0 + nz}) out of bounds (\{self.nx}, \{self.ny}, \{self.nz})",
    )
  }
  { parent: self, x0, y0, z0, nx, ny, nz, }
}

///|
pub fn SubArrayView3D::get(
  self : SubArrayView3D,
  x : Int32,
  y : Int32,
  z : Int32,
) -> Double {
  self.parent.get(self.x0 + x, self.y0 + y, self.z0 + z)
}

///|
pub fn SubArrayView3D::set(
  self : SubArrayView3D,
  x : Int32,
  y : Int32,
  z : Int32,
  val : Double,
) -> Unit {
  self.parent.set(self.x0 + x, self.y0 + y, self.z0 + z, val)
}

///|
pub fn SubArrayView3D::flush(self : SubArrayView3D) -> Unit {
  self.parent.flush()
}

///|
pub fn SubArrayView3D::extract_dense(self : SubArrayView3D) -> Array[Double] {
  let out = Array::make(self.nx * self.ny * self.nz, 0.0)
  let mut k = 0
  for z = 0; z < self.nz; z = z + 1 {
    for y = 0; y < self.ny; y = y + 1 {
      for x = 0; x < self.nx; x = x + 1 {
        out[k] = self.get(x, y, z)
        k += 1
      }
    }
  }
  out
}
