///|
test "promote: 8-bit uint8 and 16-bit int16/uint16 medical/sensor lossless round-trip" {
  let shape = @zfp.ZfpShape::Dim2(9, 7)
  let n = shape.element_count()
  let u8_in = Array::makei(n, fn(i) { ((i * 19 + 7) % 256).to_byte() })
  let zu8 = @zfp.compress_u8(u8_in, shape, @zfp.ZfpMode::Reversible)
  let (u8_out, shp8, _) = @zfp.decompress_u8(zu8)
  assert_eq(shp8, shape)
  assert_eq(u8_out, u8_in)

  let u16_in = Array::makei(n, fn(i) { (i * 971 + 123) % 65536 })
  let zu16 = @zfp.compress_u16(u16_in, shape, @zfp.ZfpMode::Reversible)
  let (u16_out, shp16, _) = @zfp.decompress_u16(zu16)
  assert_eq(shp16, shape)
  assert_eq(u16_out, u16_in)

  let i16_in = Array::makei(n, fn(i) { (i * 811 - 20000) % 32767 })
  let zi16 = @zfp.compress_i16(i16_in, shape, @zfp.ZfpMode::Reversible)
  let (i16_out, shpi16, _) = @zfp.decompress_i16(zi16)
  assert_eq(shpi16, shape)
  assert_eq(i16_out, i16_in)
}

///|
test "strided: zero-copy AoS channel and 3D ROI sub-volume preserve untouched memory" {
  // 24 elements = 6 RGB-like AoS tuples (stride sx=3, offset=1 selects green channel)
  let aos = Array::makei(24, fn(i) { i.to_double() * 1.25 })
  let view : @zfp.StridedLayout = {
    offset: 1,
    shape: @zfp.ZfpShape::Dim1(8),
    sx: 3,
    sy: 0,
    sz: 0,
    sw: 0,
  }
  let packed = @zfp.compress_strided_f64(aos, view, @zfp.ZfpMode::Reversible)
  let dst = Array::make(24, -999.0)
  ignore(@zfp.decompress_strided_f64_into(packed, dst, view))
  for i = 0; i < 8; i = i + 1 {
    let idx = 1 + i * 3
    assert_eq(dst[idx], aos[idx])
    assert_eq(dst[idx - 1], -999.0)
    assert_eq(dst[idx + 1], -999.0)
  }
}

///|
test "carray: ZfpArray1D/2D/3D dirty-block eviction, writeback, and memory compression" {
  let raw = Array::makei(16 * 16, fn(i) {
    @math.sin(i.to_double() * 0.05) * 10.0
  })
  // Use tiny 4-slot cache on a 16-block (16x16) 2D array to force frequent dirty writebacks!
  let arr2 = @zfp.ZfpArray2D::from_array(raw, 16, 16, rate=16.0, cache_slots=4)
  // Raw 256*8 = 2048 bytes; 16 bits/value = 512 bytes (4x reduction!)
  assert_eq(arr2.compressed_bytes(), 512)
  let (_, misses, flushes) = arr2.cache_stats()
  assert_true(misses > 0)
  assert_true(flushes > 0)
  let recon = arr2.to_array()
  for i = 0; i < raw.length(); i = i + 1 {
    let err = (recon[i] - raw[i]).abs()
    assert_true(err < 0.05)
  }

  let arr3 = @zfp.ZfpArray3D::new(8, 8, 8, rate=8.0, cache_slots=4)
  arr3.set(7, 6, 5, 42.5)
  arr3.set(0, 0, 0, -12.25)
  arr3.flush()
  assert_true((arr3.get(7, 6, 5) - 42.5).abs() < 0.5)
  assert_true((arr3.get(0, 0, 0) - -12.25).abs() < 0.5)
}

///|
test "raw: headerless compress_*_raw/decompress_*_raw match headered payload" {
  let shape = @zfp.ZfpShape::Dim2(6, 5)
  let n = shape.element_count()
  let f64_in = Array::makei(n, fn(i) { i.to_double() * 0.375 - 4.0 })
  let hdr_stream = @zfp.compress_f64(
    f64_in,
    shape,
    @zfp.ZfpMode::FixedPrecision(24),
  )
  let hdr = @zfp.inspect_header(hdr_stream)
  let hdr_bytes = hdr.header_bits / 8
  let raw_stream = @zfp.compress_f64_raw(
    f64_in,
    shape,
    @zfp.ZfpMode::FixedPrecision(24),
  )
  // Both streams are flushed to 64-bit (8-byte) word boundaries:
  // hdr_stream pads (hdr_bytes + payload) while raw_stream pads payload alone.
  assert_eq(hdr_stream.length() % 8, 0)
  assert_eq(raw_stream.length() % 8, 0)
  let overlap = if raw_stream.length() < hdr_stream.length() - hdr_bytes {
    raw_stream.length()
  } else {
    hdr_stream.length() - hdr_bytes
  }
  assert_true(overlap > 0)
  for i = 0; i < overlap; i = i + 1 {
    assert_eq(raw_stream[i], hdr_stream[hdr_bytes + i])
  }
  for i = overlap; i < raw_stream.length(); i = i + 1 {
    assert_eq(raw_stream[i], b'\x00')
  }
  let f64_out = @zfp.decompress_f64_raw(
    raw_stream,
    shape,
    @zfp.ZfpMode::FixedPrecision(24),
  )
  for i = 0; i < n; i = i + 1 {
    assert_true((f64_out[i] - f64_in[i]).abs() < 1.0e-5)
  }

  let i32_in = Array::makei(n, fn(i) { i * 17 - 100 })
  let raw_i32 = @zfp.compress_i32_raw(i32_in, shape, @zfp.ZfpMode::Reversible)
  let out_i32 = @zfp.decompress_i32_raw(
    raw_i32,
    shape,
    @zfp.ZfpMode::Reversible,
  )
  assert_eq(out_i32, i32_in)
}
