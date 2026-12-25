///|
/// In-memory fixed-rate compressed random-access array containers (`ZfpArray1D`, `ZfpArray2D`,
/// `ZfpArray3D`), ported from the architecture of `LLNL/zfp`'s `zfp::array1/2/3`.
///
/// Each 4^d block is stored compressed in a packed byte buffer (`bits_per_block` fixed rate)
/// while hot blocks reside uncompressed in a configurable direct-mapped block cache with dirty writeback.

///|
priv struct CacheLine {
  mut block_idx : Int32
  mut dirty : Bool
  values : Array[Double]
}

///|
priv struct CompressedBlockStore {
  dims : Int32
  params : ZfpParams
  bytes_per_block : Int32
  storage : Array[Byte]
  cache : Array[CacheLine]
  mut hits : Int32
  mut misses : Int32
  mut flushes : Int32
}

///|
fn CompressedBlockStore::new(
  dims : Int32,
  num_blocks : Int32,
  rate : Double,
  cache_slots : Int32,
) -> CompressedBlockStore raise ZfpError {
  let params = resolve_params(ZfpMode::FixedRate(rate), ZfpType::Float64, dims)
  let bytes_per_block = (params.minbits + 7) / 8
  let total_bytes = num_blocks * bytes_per_block
  let storage = Array::make(total_bytes, b'\x00')
  let block_size = 1 << (2 * dims)
  let slots = if cache_slots < 4 { 4 } else { cache_slots }
  let cache : Array[CacheLine] = Array::makei(slots, fn(_) {
    { block_idx: -1, dirty: false, values: Array::make(block_size, 0.0), }
  })
  {
    dims,
    params,
    bytes_per_block,
    storage,
    cache,
    hits: 0,
    misses: 0,
    flushes: 0,
  }
}

///|
fn CompressedBlockStore::encode_slot(
  self : CompressedBlockStore,
  block_idx : Int32,
  values : Array[Double],
) -> Unit {
  let w = BitWriter::new()
  let work = values.copy()
  ignore(encode_float_block_64(w, self.params, self.dims, work))
  let packed = w.to_bytes()
  let base = block_idx * self.bytes_per_block
  for i = 0; i < self.bytes_per_block; i = i + 1 {
    self.storage[base + i] = if i < packed.length() {
      packed[i]
    } else {
      b'\x00'
    }
  }
}

///|
fn CompressedBlockStore::decode_slot(
  self : CompressedBlockStore,
  block_idx : Int32,
  dst : Array[Double],
) -> Unit {
  let base = block_idx * self.bytes_per_block
  let slice : Array[Byte] = Array::makei(self.bytes_per_block, fn(i) {
    self.storage[base + i]
  })
  let r = BitReader::new(Bytes::from_array(slice))
  ignore(decode_float_block_64(r, self.params, self.dims, dst))
}

///|
fn CompressedBlockStore::access_block(
  self : CompressedBlockStore,
  block_idx : Int32,
) -> CacheLine {
  let slot_idx = block_idx % self.cache.length()
  let line = self.cache[slot_idx]
  if line.block_idx == block_idx {
    self.hits += 1
    return line
  }
  self.misses += 1
  if line.block_idx >= 0 && line.dirty {
    self.encode_slot(line.block_idx, line.values)
    self.flushes += 1
    line.dirty = false
  }
  self.decode_slot(block_idx, line.values)
  line.block_idx = block_idx
  line.dirty = false
  line
}

///|
fn CompressedBlockStore::flush_all(self : CompressedBlockStore) -> Unit {
  for line in self.cache {
    if line.block_idx >= 0 && line.dirty {
      self.encode_slot(line.block_idx, line.values)
      self.flushes += 1
      line.dirty = false
    }
  }
}

///|
/// Cached random-access 1D compressed `Double` array (`zfp::array1<double>`).
pub struct ZfpArray1D {
  nx : Int32
  nbx : Int32
  priv store : CompressedBlockStore
}

///|
pub fn ZfpArray1D::new(
  nx : Int32,
  rate~ : Double = 16.0,
  cache_slots~ : Int32 = 16,
) -> ZfpArray1D raise ZfpError {
  ZfpShape::Dim1(nx).validate()
  let nbx = (nx + 3) / 4
  let store = CompressedBlockStore::new(1, nbx, rate, cache_slots)
  { nx, nbx, store, }
}

///|
pub fn ZfpArray1D::from_array(
  data : Array[Double],
  rate~ : Double = 16.0,
  cache_slots~ : Int32 = 16,
) -> ZfpArray1D raise ZfpError {
  let arr = ZfpArray1D::new(data.length(), rate~, cache_slots~)
  for x = 0; x < data.length(); x = x + 1 {
    arr.set(x, data[x])
  }
  arr.flush()
  arr
}

///|
pub fn ZfpArray1D::get(self : ZfpArray1D, x : Int32) -> Double {
  let bx = x / 4
  let lx = x % 4
  let line = self.store.access_block(bx)
  line.values[lx]
}

///|
pub fn ZfpArray1D::set(self : ZfpArray1D, x : Int32, val : Double) -> Unit {
  let bx = x / 4
  let lx = x % 4
  let line = self.store.access_block(bx)
  line.values[lx] = val
  line.dirty = true
}

///|
pub fn ZfpArray1D::flush(self : ZfpArray1D) -> Unit {
  self.store.flush_all()
}

///|
pub fn ZfpArray1D::compressed_bytes(self : ZfpArray1D) -> Int32 {
  self.store.storage.length()
}

///|
pub fn ZfpArray1D::cache_stats(self : ZfpArray1D) -> (Int32, Int32, Int32) {
  (self.store.hits, self.store.misses, self.store.flushes)
}

///|
pub fn ZfpArray1D::to_array(self : ZfpArray1D) -> Array[Double] {
  self.flush()
  Array::makei(self.nx, fn(x) { self.get(x) })
}

///|
/// Cached random-access 2D compressed `Double` array (`zfp::array2<double>`).
pub struct ZfpArray2D {
  nx : Int32
  ny : Int32
  nbx : Int32
  nby : Int32
  priv store : CompressedBlockStore
}

///|
pub fn ZfpArray2D::new(
  nx : Int32,
  ny : Int32,
  rate~ : Double = 8.0,
  cache_slots~ : Int32 = 16,
) -> ZfpArray2D raise ZfpError {
  ZfpShape::Dim2(nx, ny).validate()
  let nbx = (nx + 3) / 4
  let nby = (ny + 3) / 4
  let store = CompressedBlockStore::new(2, nbx * nby, rate, cache_slots)
  { nx, ny, nbx, nby, store, }
}

///|
pub fn ZfpArray2D::from_array(
  data : Array[Double],
  nx : Int32,
  ny : Int32,
  rate~ : Double = 8.0,
  cache_slots~ : Int32 = 16,
) -> ZfpArray2D raise ZfpError {
  validate_shape_and_len(data.length(), ZfpShape::Dim2(nx, ny))
  let arr = ZfpArray2D::new(nx, ny, rate~, cache_slots~)
  for y = 0; y < ny; y = y + 1 {
    for x = 0; x < nx; x = x + 1 {
      arr.set(x, y, data[y * nx + x])
    }
  }
  arr.flush()
  arr
}

///|
pub fn ZfpArray2D::get(self : ZfpArray2D, x : Int32, y : Int32) -> Double {
  let bx = x / 4
  let by = y / 4
  let lx = x % 4
  let ly = y % 4
  let line = self.store.access_block(by * self.nbx + bx)
  line.values[4 * ly + lx]
}

///|
pub fn ZfpArray2D::set(
  self : ZfpArray2D,
  x : Int32,
  y : Int32,
  val : Double,
) -> Unit {
  let bx = x / 4
  let by = y / 4
  let lx = x % 4
  let ly = y % 4
  let line = self.store.access_block(by * self.nbx + bx)
  line.values[4 * ly + lx] = val
  line.dirty = true
}

///|
pub fn ZfpArray2D::flush(self : ZfpArray2D) -> Unit {
  self.store.flush_all()
}

///|
pub fn ZfpArray2D::compressed_bytes(self : ZfpArray2D) -> Int32 {
  self.store.storage.length()
}

///|
pub fn ZfpArray2D::cache_stats(self : ZfpArray2D) -> (Int32, Int32, Int32) {
  (self.store.hits, self.store.misses, self.store.flushes)
}

///|
pub fn ZfpArray2D::to_array(self : ZfpArray2D) -> Array[Double] {
  self.flush()
  Array::makei(self.nx * self.ny, fn(idx) {
    let x = idx % self.nx
    let y = idx / self.nx
    self.get(x, y)
  })
}

///|
/// Cached random-access 3D compressed `Double` array (`zfp::array3<double>`).
pub struct ZfpArray3D {
  nx : Int32
  ny : Int32
  nz : Int32
  nbx : Int32
  nby : Int32
  nbz : Int32
  priv store : CompressedBlockStore
}

///|
pub fn ZfpArray3D::new(
  nx : Int32,
  ny : Int32,
  nz : Int32,
  rate~ : Double = 8.0,
  cache_slots~ : Int32 = 32,
) -> ZfpArray3D raise ZfpError {
  ZfpShape::Dim3(nx, ny, nz).validate()
  let nbx = (nx + 3) / 4
  let nby = (ny + 3) / 4
  let nbz = (nz + 3) / 4
  let store = CompressedBlockStore::new(3, nbx * nby * nbz, rate, cache_slots)
  { nx, ny, nz, nbx, nby, nbz, store, }
}

///|
pub fn ZfpArray3D::get(
  self : ZfpArray3D,
  x : Int32,
  y : Int32,
  z : Int32,
) -> Double {
  let bx = x / 4
  let by = y / 4
  let bz = z / 4
  let lx = x % 4
  let ly = y % 4
  let lz = z % 4
  let bidx = (bz * self.nby + by) * self.nbx + bx
  let line = self.store.access_block(bidx)
  line.values[16 * lz + 4 * ly + lx]
}

///|
pub fn ZfpArray3D::set(
  self : ZfpArray3D,
  x : Int32,
  y : Int32,
  z : Int32,
  val : Double,
) -> Unit {
  let bx = x / 4
  let by = y / 4
  let bz = z / 4
  let lx = x % 4
  let ly = y % 4
  let lz = z % 4
  let bidx = (bz * self.nby + by) * self.nbx + bx
  let line = self.store.access_block(bidx)
  line.values[16 * lz + 4 * ly + lx] = val
  line.dirty = true
}

///|
pub fn ZfpArray3D::flush(self : ZfpArray3D) -> Unit {
  self.store.flush_all()
}

///|
pub fn ZfpArray3D::compressed_bytes(self : ZfpArray3D) -> Int32 {
  self.store.storage.length()
}

///|
pub fn ZfpArray3D::cache_stats(self : ZfpArray3D) -> (Int32, Int32, Int32) {
  (self.store.hits, self.store.misses, self.store.flushes)
}
