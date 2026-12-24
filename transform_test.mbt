///|
test "transform: negabinary 32-bit and 64-bit round-trip" {
  let samples32 = [0, 1, -1, 42, -42, 0x3FFFFFFF, -0x40000000, 0x7FFFFFFF, -0x80000000]
  for x in samples32 {
    assert_eq(@zfp.uint2int32(@zfp.int2uint32(x)), x)
  }
  let samples64 = [
    0L,
    1L,
    -1L,
    123456789012345L,
    -987654321098765L,
    0x3FFFFFFFFFFFFFFFL,
    -0x4000000000000000L,
    0x7FFFFFFFFFFFFFFFL,
    -0x8000000000000000L,
  ]
  for x in samples64 {
    assert_eq(@zfp.uint2int64(@zfp.int2uint64(x)), x)
  }
}

///|
test "transform: 1D-4D forward and inverse lifting + reversible Lorenzo round-trip" {
  for dims = 1; dims <= 4; dims = dims + 1 {
    let n = 1 << (2 * dims)
    let orig32 : Array[Int] = Array::makei(n, fn(i) { (i * 17 - 100) * 1024 })
    let work32 = orig32.copy()
    @zfp.fwd_xform_i32(work32, dims)
    @zfp.inv_xform_i32(work32, dims)
    for i = 0; i < n; i = i + 1 {
      let diff = (work32[i] - orig32[i]).abs()
      assert_true(diff <= 4 * dims)
    }

    let rev32 : Array[Int] = Array::makei(n, fn(i) {
      if i % 2 == 0 {
        i * 1000003 - 500
      } else {
        -i * 77777 + 123
      }
    })
    let rev32_work = rev32.copy()
    @zfp.rev_fwd_xform_i32(rev32_work, dims)
    @zfp.rev_inv_xform_i32(rev32_work, dims)
    assert_eq(rev32_work, rev32)

    let rev64 : Array[Int64] = Array::makei(n, fn(i) {
      i.to_int64() * 100000000003L - 999999999999L
    })
    let rev64_work = rev64.copy()
    @zfp.rev_fwd_xform_i64(rev64_work, dims)
    @zfp.rev_inv_xform_i64(rev64_work, dims)
    assert_eq(rev64_work, rev64)
  }
}
