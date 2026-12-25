///|
test "zfp: IEEE-754 extreme values (subnormals, Inf, wide dynamic range, all-zero) reversible exactness" {
  // All-zero block (single 0-bit fast path)
  let zeros = Array::make(16, 0.0)
  let z_zeros = @zfp.compress_f64(
    zeros,
    @zfp.ZfpShape::Dim2(4, 4),
    @zfp.ZfpMode::Reversible,
  )
  let (d_zeros, _, _) = @zfp.decompress_f64(z_zeros)
  assert_eq(d_zeros, zeros)

  // Mixed subnormals, negative/positive, extreme dynamic range, and +/-Inf (exercises rev_fwd_reinterpret path)
  let pos_inf = 1.0 / 0.0
  let neg_inf = -1.0 / 0.0
  let ext64 = [
    0.0, -0.0, 1.0e-315, -1.0e-312, 1.0e-200, 1.0e200, pos_inf, neg_inf,
  ]
  let z64 = @zfp.compress_f64(
    ext64,
    @zfp.ZfpShape::Dim1(8),
    @zfp.ZfpMode::Reversible,
  )
  let (out64, _, _) = @zfp.decompress_f64(z64)
  for i = 0; i < ext64.length(); i = i + 1 {
    if ext64[i] == 0.0 {
      assert_eq(out64[i], 0.0)
    } else {
      assert_eq(
        out64[i].reinterpret_as_uint64(),
        ext64[i].reinterpret_as_uint64(),
      )
    }
  }

  let ext32 : Array[Float] = [
    0.0F,
    Float::from_double(1.0e-42),
    Float::from_double(-1.0e-40),
    Float::from_double(3.4e38),
    Float::from_double(-1.0 / 0.0),
    Float::from_double(1.0 / 0.0),
    Float::from_double(0.125),
    Float::from_double(-99.5),
  ]
  let z32 = @zfp.compress_f32(
    ext32,
    @zfp.ZfpShape::Dim2(4, 2),
    @zfp.ZfpMode::Reversible,
  )
  let (out32, _, _) = @zfp.decompress_f32(z32)
  for i = 0; i < ext32.length(); i = i + 1 {
    assert_eq(out32[i].reinterpret_as_uint(), ext32[i].reinterpret_as_uint())
  }
}

///|
test "zfp: O(1) fixed-rate random-access block decode matches full array decode" {
  let shape = @zfp.ZfpShape::Dim3(8, 8, 8)
  let data = Array::makei(shape.element_count(), fn(i) {
    @math.sin(i.to_double() * 0.07) * 20.0 + i.to_double() * 0.01
  })
  let stream = @zfp.compress_f64(data, shape, @zfp.ZfpMode::FixedRate(8.0))
  let (full, _, _) = @zfp.decompress_f64(stream)
  assert_eq(@zfp.block_count(shape), 8)
  // Decode block (bx=1, by=0, bz=1) directly without scanning preceding blocks
  let blk = @zfp.decompress_block_at_f64(stream, 1, 0, 1, 0)
  assert_eq(blk.length(), 64)
  for z = 0; z < 4; z = z + 1 {
    for y = 0; y < 4; y = y + 1 {
      for x = 0; x < 4; x = x + 1 {
        let full_idx = (4 + z) * 64 + y * 8 + (4 + x)
        let blk_idx = z * 16 + y * 4 + x
        assert_eq(
          blk[blk_idx].reinterpret_as_uint64(),
          full[full_idx].reinterpret_as_uint64(),
        )
      }
    }
  }

  // Float32 2D random access check
  let s2 = @zfp.ZfpShape::Dim2(8, 8)
  let d32 = Array::makei(64, fn(i) {
    Float::from_double(i.to_double() * 0.5 - 10.0)
  })
  let st32 = @zfp.compress_f32(d32, s2, @zfp.ZfpMode::FixedRate(8.0))
  let (f32_full, _, _) = @zfp.decompress_f32(st32)
  let b11 = @zfp.decompress_block_at_f32(st32, 1, 1, 0, 0)
  for y = 0; y < 4; y = y + 1 {
    for x = 0; x < 4; x = x + 1 {
      assert_eq(
        b11[y * 4 + x].reinterpret_as_uint(),
        f32_full[(4 + y) * 8 + (4 + x)].reinterpret_as_uint(),
      )
    }
  }
}
