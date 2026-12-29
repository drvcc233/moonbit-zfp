///|
test "progressive: monotonic RMSE improvement over budget_ratio and max_planes" {
  let shape = @zfp.ZfpShape::Dim3(9, 8, 7)
  let n = shape.element_count()
  let orig = Array::makei(n, fn(i) {
    let t = i.to_double() * 0.04
    15.0 * @math.sin(t) + 4.0 * @math.cos(t * 0.31) + 0.05 * i.to_double()
  })

  // 1. Reversible stream progressive rate curve
  let rev_stream = @zfp.compress_f64(orig, shape, @zfp.ZfpMode::Reversible)
  let ratios = [0.25, 0.5, 0.75, 1.0]
  let curve = @zfp.progressive_rate_curve(orig, rev_stream, ratios)
  assert_eq(curve.length(), 4)
  for i = 1; i < curve.length(); i = i + 1 {
    assert_true(curve[i].rmse <= curve[i - 1].rmse)
  }
  assert_true(curve[0].rmse > curve[3].rmse)
  assert_eq(curve[3].rmse, 0.0)

  // 2. FixedRate stream progressive rate curve + max_planes check
  let rate_stream = @zfp.compress_f64(
    orig,
    shape,
    @zfp.ZfpMode::FixedRate(16.0),
  )
  let (p_coarse, _, _) = @zfp.decompress_progressive_f64(
    rate_stream,
    max_planes=6,
  )
  let (p_fine, _, _) = @zfp.decompress_progressive_f64(
    rate_stream,
    max_planes=20,
  )
  let m_coarse = @zfp.compute_error_metrics_f64(
    orig,
    p_coarse,
    rate_stream.length(),
  )
  let m_fine = @zfp.compute_error_metrics_f64(
    orig,
    p_fine,
    rate_stream.length(),
  )
  assert_true(m_fine.rmse <= m_coarse.rmse)
  assert_true(m_fine.rmse < m_coarse.rmse)
}

///|
test "progressive: physical stream prefix truncation decodes safely without TruncatedStream" {
  let shape = @zfp.ZfpShape::Dim2(16, 16)
  let orig = Array::makei(shape.element_count(), fn(i) {
    Float::from_double(@math.sin(i.to_double() * 0.08) * 10.0 + 25.0)
  })
  let full_stream = @zfp.compress_f32(orig, shape, @zfp.ZfpMode::Reversible)
  // Slice physically at 40% and 70% of bytes
  let n40 = full_stream.length() * 40 / 100
  let n70 = full_stream.length() * 70 / 100
  let prefix40 = Bytes::from_array(Array::makei(n40, fn(i) { full_stream[i] }))
  let prefix70 = Bytes::from_array(Array::makei(n70, fn(i) { full_stream[i] }))

  let (out40, s40, _) = @zfp.decompress_progressive_f32(prefix40)
  let (out70, s70, _) = @zfp.decompress_progressive_f32(prefix70)
  let (out100, _, _) = @zfp.decompress_progressive_f32(full_stream)
  assert_eq(s40, shape)
  assert_eq(s70, shape)
  let m40 = @zfp.compute_error_metrics_f32(orig, out40, n40)
  let m70 = @zfp.compute_error_metrics_f32(orig, out70, n70)
  let m100 = @zfp.compute_error_metrics_f32(orig, out100, full_stream.length())
  assert_true(m40.rmse >= m70.rmse)
  assert_true(m70.rmse >= m100.rmse)
  assert_eq(m100.rmse, 0.0)

  // Corrupted/too-short header still raises TruncatedStream
  let tiny = Bytes::from_array([b'\x7a', b'\x66', b'\x70', b'\x05'])
  let bad_hdr_raised = try {
    ignore(@zfp.decompress_progressive_f32(tiny))
    false
  } catch {
    @zfp.ZfpError::TruncatedStream(_) => true
    _ => false
  }
  assert_true(bad_hdr_raised)
}
