///|
test "block_codec: reversible integer block coding across 1D-4D (both few and many paths)" {
  for dims = 1; dims <= 4; dims = dims + 1 {
    let size = 1 << (2 * dims)
    let block32 = Array::makei(size, fn(i) { (i * 97 - 500) * 16 })
    let expected32 = block32.copy()
    let w32 = @zfp.BitWriter::new()
    let enc_bits32 = @zfp.rev_encode_int_block_32(
      w32,
      1,
      16658,
      64,
      dims,
      block32,
    )
    let r32 = @zfp.BitReader::new(w32.to_bytes())
    let decoded32 = Array::make(size, 0)
    let dec_bits32 = @zfp.rev_decode_int_block_32(
      r32,
      1,
      16658,
      dims,
      decoded32,
    )
    assert_eq(enc_bits32, dec_bits32)
    assert_eq(decoded32, expected32)

    let block64 = Array::makei(size, fn(i) {
      i.to_int64() * 12345678901L - 5000000000L
    })
    let expected64 = block64.copy()
    let w64 = @zfp.BitWriter::new()
    let enc_bits64 = @zfp.rev_encode_int_block_64(
      w64,
      1,
      16658,
      64,
      dims,
      block64,
    )
    let r64 = @zfp.BitReader::new(w64.to_bytes())
    let decoded64 = Array::make(size, 0L)
    let dec_bits64 = @zfp.rev_decode_int_block_64(
      r64,
      1,
      16658,
      dims,
      decoded64,
    )
    assert_eq(enc_bits64, dec_bits64)
    assert_eq(decoded64, expected64)
  }
}

///|
test "block_codec: lossy fixed-rate path with minbits padding across 1D-4D" {
  for dims = 1; dims <= 4; dims = dims + 1 {
    let size = 1 << (2 * dims)
    let rate_bits = size * 4
    let block32 = Array::makei(size, fn(i) { (i * 11 - 40) * 100000 })
    let w = @zfp.BitWriter::new()
    let eb = @zfp.encode_int_block_32(w, rate_bits, rate_bits, 64, dims, block32)
    assert_eq(eb, rate_bits)
    let r = @zfp.BitReader::new(w.to_bytes())
    let out32 = Array::make(size, 0)
    let db = @zfp.decode_int_block_32(r, rate_bits, rate_bits, 64, dims, out32)
    assert_eq(db, rate_bits)
  }
}
