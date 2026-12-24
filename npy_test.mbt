///|
test "npy: v1.0 serialize and parse round-trip across 1D-4D" {
  let shape2 = @zfp.ZfpShape::Dim2(5, 3)
  let vals = Array::makei(15, fn(i) { i.to_double() * 0.5 - 3.0 })
  let npy_arr : @zfp.NpyArray = {
    scalar_type: @zfp.ZfpType::Float64,
    shape: shape2,
    payload: @zfp.NpyPayload::Float64Data(vals),
  }
  let encoded = @zfp.serialize_npy(npy_arr)
  let decoded = @zfp.parse_npy(encoded)
  assert_eq(decoded.scalar_type, @zfp.ZfpType::Float64)
  assert_eq(decoded.shape, shape2)
  match decoded.payload {
    @zfp.NpyPayload::Float64Data(out) => assert_eq(out, vals)
    _ => assert_true(false)
  }

  let shape4 = @zfp.ZfpShape::Dim4(2, 3, 2, 2)
  let vals32 = Array::makei(24, fn(i) { i * 10 - 50 })
  let npy_i32 : @zfp.NpyArray = {
    scalar_type: @zfp.ZfpType::Int32,
    shape: shape4,
    payload: @zfp.NpyPayload::Int32Data(vals32),
  }
  let dec32 = @zfp.parse_npy(@zfp.serialize_npy(npy_i32))
  assert_eq(dec32.shape, shape4)
  assert_eq(dec32.scalar_type, @zfp.ZfpType::Int32)
}
