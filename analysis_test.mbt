///|
test "analysis: 3D Float64 per-block spatial error, worst-block localization, percentiles, and JSON" {
  let shape = @zfp.ZfpShape::Dim3(9, 7, 5)
  let n = shape.element_count()
  // Smooth baseline + localized high-frequency spike inside block (bx=1, by=1, bz=1) -> (x=5, y=5, z=4)
  let orig = Array::makei(n, fn(i) { @math.sin(i.to_double() * 0.03) * 2.0 })
  let spike_idx = 4 * (9 * 7) + 5 * 9 + 5
  orig[spike_idx] = 2500.0

  let zfp = @zfp.compress_f64(orig, shape, @zfp.ZfpMode::FixedRate(8.0))
  let (recon, _, _) = @zfp.decompress_f64(zfp)
  let report = @zfp.analyze_f64(orig, recon, shape, zfp.length())

  // Block grid: nbx=(9+3)/4=3, nby=(7+3)/4=2, nbz=(5+3)/4=2 => 12 blocks
  assert_eq(report.block_count, 12)
  assert_eq(report.blocks.length(), 12)
  assert_eq(report.worst_block.bx, 1)
  assert_eq(report.worst_block.by, 1)
  assert_eq(report.worst_block.bz, 1)
  assert_eq(report.worst_block.bw, 0)
  // Block (1, 1, 1) has x in [4..7] (4), y in [4..6] (3), z in [4..4] (1) => 4*3*1 = 12 elements
  assert_eq(report.worst_block.element_count, 12)

  // Percentiles must be monotonic
  assert_true(report.p50_block_rmse <= report.p95_block_rmse)
  assert_true(report.p95_block_rmse <= report.p99_block_rmse)
  assert_true(report.p99_block_rmse <= report.max_block_rmse)
  assert_eq(report.max_block_rmse, report.worst_block.rmse)

  // Histogram counts must sum to total element count
  let mut hist_sum = 0
  for b in report.histogram {
    hist_sum += b.count
  }
  assert_eq(hist_sum, n)

  let json_full = @zfp.to_json(report)
  assert_true(json_full.contains("\"dtype\":\"float64\""))
  assert_true(json_full.contains("\"worst_block\":{"))
  assert_true(json_full.contains("\"blocks\":["))
  let json_summary = report.to_json(include_blocks=false)
  assert_true(!json_summary.contains("\"blocks\":["))
}

///|
test "analysis: Float32 reversible exact match produces zero RMSE and all-exact blocks" {
  let shape = @zfp.ZfpShape::Dim2(6, 5)
  let orig = Array::makei(shape.element_count(), fn(i) {
    Float::from_double(i.to_double() * 0.25 - 3.0)
  })
  let zfp = @zfp.compress_f32(orig, shape, @zfp.ZfpMode::Reversible)
  let (recon, _, _) = @zfp.decompress_f32(zfp)
  let report = @zfp.analyze_f32(orig, recon, shape, zfp.length())
  assert_eq(report.global_rmse, 0.0)
  assert_eq(report.global_max_abs_error, 0.0)
  assert_eq(report.exact_block_count, report.block_count)
  assert_eq(report.histogram[0].count, shape.element_count())
}
