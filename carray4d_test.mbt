///|
test "carray4d: ZfpArray4D dirty-block eviction, writeback, and round-trip accuracy" {
  // Non-multiple-of-4 4D volume (5x5x5x5 = 625 elements, 2^4 = 16 blocks)
  let nx = 5
  let ny = 5
  let nz = 5
  let nw = 5
  let raw = Array::makei(nx * ny * nz * nw, fn(i) {
    @math.sin(i.to_double() * 0.04) * 12.0 + @math.cos(i.to_double() * 0.015)
  })
  // Tiny 4-slot cache on 16 blocks forces frequent dirty evictions & writebacks
  let arr4 = @zfp.ZfpArray4D::from_array(
    raw,
    nx,
    ny,
    nz,
    nw,
    rate=16.0,
    cache_slots=4,
  )
  // 16 blocks * (256 * 16 / 8 = 512 bytes) = 8192 bytes (vs 625*8 = 5000 raw, block padding included)
  assert_eq(arr4.compressed_bytes(), 16 * 512)
  let (hits, misses, flushes) = arr4.cache_stats()
  assert_true(hits > 0)
  assert_true(misses > 0)
  assert_true(flushes > 0)

  // Random-access mutation & re-read across eviction
  arr4.set(4, 4, 4, 4, 99.5)
  arr4.set(0, 0, 0, 0, -45.25)
  arr4.flush()
  assert_true((arr4.get(4, 4, 4, 4) - 99.5).abs() < 0.05)
  assert_true((arr4.get(0, 0, 0, 0) - -45.25).abs() < 0.05)

  // Check full to_array accuracy on interior untouched elements
  let recon = arr4.to_array()
  assert_eq(recon.length(), raw.length())
  for i = 1; i < raw.length() - 1; i = i + 1 {
    assert_true((recon[i] - raw[i]).abs() < 0.05)
  }
}

///|
test "carray4d: SubArrayView2D and SubArrayView3D ROI read/write proxies" {
  // 2D ROI proxy
  let arr2 = @zfp.ZfpArray2D::new(12, 10, rate=16.0, cache_slots=4)
  for y = 0; y < 10; y = y + 1 {
    for x = 0; x < 12; x = x + 1 {
      arr2.set(x, y, (y * 12 + x).to_double() * 0.5)
    }
  }
  arr2.flush()
  let roi2 = arr2.sub_view(3, 2, 5, 4)
  let dense2 = roi2.extract_dense()
  assert_eq(dense2.length(), 20)
  for y = 0; y < 4; y = y + 1 {
    for x = 0; x < 5; x = x + 1 {
      let expected = ((2 + y) * 12 + (3 + x)).to_double() * 0.5
      assert_true((dense2[y * 5 + x] - expected).abs() < 0.05)
    }
  }
  roi2.set(2, 1, -77.5)
  roi2.flush()
  assert_true((arr2.get(5, 3) - -77.5).abs() < 0.05)

  // Out-of-bounds ROI raises InvalidDimensions
  let oob2_raised = try {
    ignore(arr2.sub_view(10, 2, 5, 4))
    false
  } catch {
    @zfp.ZfpError::InvalidDimensions(_) => true
    _ => false
  }
  assert_true(oob2_raised)

  // 3D ROI proxy
  let arr3 = @zfp.ZfpArray3D::new(9, 8, 7, rate=16.0, cache_slots=4)
  for z = 0; z < 7; z = z + 1 {
    for y = 0; y < 8; y = y + 1 {
      for x = 0; x < 9; x = x + 1 {
        arr3.set(x, y, z, (x + y * 2 + z * 3).to_double())
      }
    }
  }
  arr3.flush()
  let roi3 = arr3.sub_view(2, 1, 2, 4, 3, 3)
  roi3.set(1, 1, 1, 123.25)
  roi3.flush()
  assert_true((arr3.get(3, 2, 3) - 123.25).abs() < 0.1)
  let dense3 = roi3.extract_dense()
  assert_eq(dense3.length(), 36)
  // (x=0, y=0, z=0) -> parent (2, 1, 2) -> 2 + 2 + 6 = 10
  assert_true((dense3[0] - 10.0).abs() < 0.1)
  // (x=1, y=1, z=1) -> index 1*12 + 1*4 + 1 = 17
  assert_true((dense3[17] - 123.25).abs() < 0.1)
}
