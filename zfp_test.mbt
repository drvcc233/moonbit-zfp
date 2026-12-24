///|
test "zfp: 1D-4D partial shapes reversible bit-exactness across all 4 scalar types" {
  let shapes : Array[@zfp.ZfpShape] = [
    @zfp.ZfpShape::Dim1(7),
    @zfp.ZfpShape::Dim2(5, 9),
    @zfp.ZfpShape::Dim3(5, 7, 6),
    @zfp.ZfpShape::Dim4(3, 5, 3, 5),
  ]
  for shape in shapes {
    let n = shape.element_count()
    let f64_in = Array::makei(n, fn(i) {
      let x = i.to_double() * 0.137 - 12.5
      if i % 11 == 0 {
        0.0
      } else {
        x
      }
    })
    let z64 = @zfp.compress_f64(f64_in, shape, @zfp.ZfpMode::Reversible)
    let (f64_out, shp64, _) = @zfp.decompress_f64(z64)
    assert_eq(shp64, shape)
    assert_eq(f64_out, f64_in)

    let f32_in : Array[Float] = Array::makei(n, fn(i) {
      Float::from_double((i.to_double() - 20.0) * 0.25)
    })
    let z32 = @zfp.compress_f32(f32_in, shape, @zfp.ZfpMode::Reversible)
    let (f32_out, shp32, _) = @zfp.decompress_f32(z32)
    assert_eq(shp32, shape)
    assert_eq(f32_out, f32_in)

    let i32_in = Array::makei(n, fn(i) { (i * 313 - 9000) * 7 })
    let zi32 = @zfp.compress_i32(i32_in, shape, @zfp.ZfpMode::Reversible)
    let (i32_out, shpi32, _) = @zfp.decompress_i32(zi32)
    assert_eq(shpi32, shape)
    assert_eq(i32_out, i32_in)

    let i64_in = Array::makei(n, fn(i) {
      i.to_int64() * 987654321L - 123456789012L
    })
    let zi64 = @zfp.compress_i64(i64_in, shape, @zfp.ZfpMode::Reversible)
    let (i64_out, shpi64, _) = @zfp.decompress_i64(zi64)
    assert_eq(shpi64, shape)
    assert_eq(i64_out, i64_in)
  }
}

///|
test "zfp: all 5 compression modes & unit/scale tolerance invariance" {
  let shape = @zfp.ZfpShape::Dim3(6, 7, 5)
  let n = shape.element_count()
  // Physical temperature/displacement field in meters
  let field_m = Array::makei(n, fn(i) {
    2.5 * @math.sin(i.to_double() * 0.2) + 0.01 * i.to_double()
  })
  let tol_m = 1.0e-3
  let z_m = @zfp.compress_f64(
    field_m,
    shape,
    @zfp.ZfpMode::FixedAccuracy(tol_m),
  )
  let (dec_m, _, _) = @zfp.decompress_f64(z_m)
  let m_metrics = @zfp.compute_error_metrics_f64(field_m, dec_m, z_m.length())
  assert_true(m_metrics.max_abs_error <= tol_m)

  // Equivalent field converted to centimeters (x 100) with scaled tolerance (100 * tol_m)
  // Using power-of-two scale (x 64) guarantees identical IEEE mantissa bits & exact relative equivalence!
  let scale = 64.0
  let field_scaled = field_m.map(fn(v) { v * scale })
  let z_scaled = @zfp.compress_f64(
    field_scaled,
    shape,
    @zfp.ZfpMode::FixedAccuracy(tol_m * scale),
  )
  let (dec_scaled, _, _) = @zfp.decompress_f64(z_scaled)
  assert_eq(z_m.length(), z_scaled.length())
  for i = 0; i < n; i = i + 1 {
    let diff = (dec_scaled[i] - dec_m[i] * scale).abs()
    assert_true(diff <= 1.0e-12)
  }

  // FixedRate, FixedPrecision, Expert
  for
    mode in [
      @zfp.ZfpMode::FixedRate(8.0),
      @zfp.ZfpMode::FixedPrecision(24),
      @zfp.ZfpMode::Expert(32, 4096, 28, -20),
    ] {
    let zb = @zfp.compress_f64(field_m, shape, mode)
    let (out, shp, _) = @zfp.decompress_f64(zb)
    assert_eq(shp, shape)
    let metrics = @zfp.compute_error_metrics_f64(field_m, out, zb.length())
    assert_true(metrics.max_abs_error < 0.05)
  }
}

///|
test "zfp: rejects malformed magic, truncated stream, and length mismatch" {
  let bad = Bytes::from_array([
    b'\x00', b'\x01', b'\x02', b'\x03', b'\x04', b'\x05',
  ])
  let mut caught = false
  ignore(@zfp.inspect_header(bad)) catch {
    _ => caught = true
  }
  assert_true(caught)

  let mut mismatch = false
  ignore(
    @zfp.compress_f64(
      [1.0, 2.0, 3.0],
      @zfp.ZfpShape::Dim2(2, 2),
      @zfp.ZfpMode::Reversible,
    ),
  ) catch {
    _ => mismatch = true
  }
  assert_true(mismatch)
}
