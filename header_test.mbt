///|
test "header: matches zfpy golden 4x4 float64 reversible header prefix" {
  // Golden prefix observed directly from zfpy 1.0.1.post0 on np.linspace(0, 1, 16, dtype=float64).reshape(4, 4):
  // 7a 66 70 05 37 00 00 30 00 00 00 88 (first 12 bytes = 96 bits: 32 magic + 52 meta + 12 short mode)
  let w = @zfp.BitWriter::new()
  let params = @zfp.resolve_params(
    @zfp.ZfpMode::Reversible,
    @zfp.ZfpType::Float64,
    2,
  )
  let hbits = @zfp.write_full_header(
    w,
    @zfp.ZfpType::Float64,
    @zfp.ZfpShape::Dim2(4, 4),
    params,
  )
  assert_eq(hbits, 96)
  let bytes = w.to_bytes()
  let expected : Array[Byte] = [
    b'\x7a', b'\x66', b'\x70', b'\x05', b'\x37', b'\x00', b'\x00', b'\x30', b'\x00',
    b'\x00', b'\x00', b'\x88',
  ]
  for i = 0; i < 12; i = i + 1 {
    assert_eq(bytes[i], expected[i])
  }
  let hdr = @zfp.inspect_header(bytes)
  assert_eq(hdr.codec_version, 5)
  assert_eq(hdr.scalar_type, @zfp.ZfpType::Float64)
  assert_eq(hdr.shape, @zfp.ZfpShape::Dim2(4, 4))
  assert_eq(hdr.params.is_reversible(), true)
}

///|
test "header: short and expert extended mode round-trips" {
  let modes : Array[@zfp.ZfpMode] = [
    @zfp.ZfpMode::Reversible,
    @zfp.ZfpMode::FixedRate(8.0),
    @zfp.ZfpMode::FixedPrecision(20),
    @zfp.ZfpMode::FixedAccuracy(1.0e-5),
    @zfp.ZfpMode::Expert(16, 4096, 32, -20),
  ]
  let shapes : Array[@zfp.ZfpShape] = [
    @zfp.ZfpShape::Dim1(17),
    @zfp.ZfpShape::Dim2(9, 13),
    @zfp.ZfpShape::Dim3(5, 6, 7),
    @zfp.ZfpShape::Dim4(3, 5, 4, 2),
  ]
  for shape in shapes {
    for mode in modes {
      let params = @zfp.resolve_params(
        mode,
        @zfp.ZfpType::Float64,
        shape.dims(),
      )
      let w = @zfp.BitWriter::new()
      ignore(@zfp.write_full_header(w, @zfp.ZfpType::Float64, shape, params))
      let hdr = @zfp.inspect_header(w.to_bytes())
      assert_eq(hdr.shape, shape)
      assert_eq(hdr.params, params)
    }
  }
}

///|
test "math: zfp_frexp and zfp_ldexp exact round-trip" {
  let vals = [1.0, 0.5, 0.75, 1.0e-5, 1.0e-300, 1.0e300, -42.125]
  for v in vals {
    let (m, e) = @zfp.zfp_frexp(v)
    assert_true(m.abs() >= 0.5 && m.abs() < 1.0)
    let r = @zfp.zfp_ldexp(m, e)
    assert_eq(r, v)
  }
}
