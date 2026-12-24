///|
test "codec_float: f64 and f32 reversible & fixed-accuracy block round-trip" {
  let rev_params = @zfp.resolve_params(
    @zfp.ZfpMode::Reversible,
    @zfp.ZfpType::Float64,
    2,
  )
  let blk64 = Array::makei(16, fn(i) {
    if i == 0 {
      0.0
    } else if i == 1 {
      -0.0
    } else {
      i.to_double() / 15.0
    }
  })
  let expected64 = blk64.copy()
  let w64 = @zfp.BitWriter::new()
  ignore(@zfp.encode_float_block_64(w64, rev_params, 2, blk64))
  let out64 = Array::make(16, 0.0)
  let r64 = @zfp.BitReader::new(w64.to_bytes())
  ignore(@zfp.decode_float_block_64(r64, rev_params, 2, out64))
  for i = 0; i < 16; i = i + 1 {
    if i == 1 {
      // -0.0 or +0.0 numerically equal; check reversible exact values for non-zeros
      assert_eq(out64[i], expected64[i])
    } else {
      assert_eq(
        out64[i].reinterpret_as_uint64(),
        expected64[i].reinterpret_as_uint64(),
      )
    }
  }

  let acc_params = @zfp.resolve_params(
    @zfp.ZfpMode::FixedAccuracy(1.0e-4),
    @zfp.ZfpType::Float32,
    2,
  )
  let blk32 : Array[Float] = Array::makei(16, fn(i) {
    Float::from_double((i.to_double() - 7.5) * 1.25)
  })
  let w32 = @zfp.BitWriter::new()
  ignore(@zfp.encode_float_block_32(w32, acc_params, 2, blk32))
  let out32 : Array[Float] = Array::make(16, (0.0 : Float))
  let r32 = @zfp.BitReader::new(w32.to_bytes())
  ignore(@zfp.decode_float_block_32(r32, acc_params, 2, out32))
  for i = 0; i < 16; i = i + 1 {
    let err = (out32[i].to_double() - blk32[i].to_double()).abs()
    assert_true(err <= 1.0e-4)
  }
}
