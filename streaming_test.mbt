///|
fn concat_byte_chunks(chunks : Array[Bytes]) -> Bytes {
  let out : Array[Byte] = []
  for c in chunks {
    for i = 0; i < c.length(); i = i + 1 {
      out.push(c[i])
    }
  }
  Bytes::from_array(out)
}

///|
test "streaming: 3D slab streaming produces bit-identical stream and reconstruction to compress_f64/decompress_f64" {
  // Non-multiple-of-4 3D volume (13 x 11 x 10 = 1430 elements, 3 Z-slabs: 4 + 4 + 2)
  let shape = @zfp.ZfpShape::Dim3(13, 11, 10)
  let data = Array::makei(shape.element_count(), fn(i) {
    @math.sin(i.to_double() * 0.045) * 35.0 + 0.02 * i.to_double()
  })

  let modes : Array[@zfp.ZfpMode] = [
    @zfp.ZfpMode::Reversible,
    @zfp.ZfpMode::FixedAccuracy(1.0e-4),
    @zfp.ZfpMode::FixedPrecision(20),
    @zfp.ZfpMode::FixedRate(8.0),
  ]
  for mode in modes {
    let chunks = @zfp.compress_slab_chunks_f64(
      data,
      shape,
      mode,
      slab_thickness=4,
    )
    let joined = concat_byte_chunks(chunks)
    let expected_stream = @zfp.compress_f64(data, shape, mode)
    assert_eq(joined, expected_stream)

    let (dec_stream, shp_stream, _) = @zfp.decompress_slab_chunks_f64(
      chunks,
      slab_thickness=4,
    )
    let (dec_ref, shp_ref, _) = @zfp.decompress_f64(expected_stream)
    assert_eq(shp_stream, shp_ref)
    assert_eq(dec_stream.length(), dec_ref.length())
    for i = 0; i < dec_ref.length(); i = i + 1 {
      assert_eq(
        dec_stream[i].reinterpret_as_uint64(),
        dec_ref[i].reinterpret_as_uint64(),
      )
    }
  }
}

///|
test "streaming: 4D slab streaming and arbitrary small-packet SlabStreamReader feeding" {
  let shape = @zfp.ZfpShape::Dim4(5, 6, 5, 7)
  let data = Array::makei(shape.element_count(), fn(i) {
    @math.cos(i.to_double() * 0.03) * 12.5
  })
  let chunks = @zfp.compress_slab_chunks_f64(
    data,
    shape,
    @zfp.ZfpMode::FixedPrecision(22),
    slab_thickness=4,
  )
  let joined = concat_byte_chunks(chunks)
  let ref_stream = @zfp.compress_f64(
    data,
    shape,
    @zfp.ZfpMode::FixedPrecision(22),
  )
  assert_eq(joined, ref_stream)

  // Re-split stream into arbitrary 23-byte network packets (unaligned with 8-byte words or slabs)
  let small_packets : Array[Bytes] = []
  let mut pos = 0
  while pos < joined.length() {
    let take = if pos + 23 <= joined.length() {
      23
    } else {
      joined.length() - pos
    }
    small_packets.push(
      Bytes::from_array(Array::makei(take, fn(k) { joined[pos + k] })),
    )
    pos += take
  }
  let (dec_pkt, dec_shape, _) = @zfp.decompress_slab_chunks_f64(
    small_packets,
    slab_thickness=4,
  )
  let (dec_ref, _, _) = @zfp.decompress_f64(ref_stream)
  assert_eq(dec_shape, shape)
  for i = 0; i < dec_ref.length(); i = i + 1 {
    assert_eq(
      dec_pkt[i].reinterpret_as_uint64(),
      dec_ref[i].reinterpret_as_uint64(),
    )
  }

  // Truncated packet stream with mark_eof() raises TruncatedStream
  let half = Bytes::from_array(
    Array::makei(joined.length() / 2, fn(i) { joined[i] }),
  )
  let trunc_raised = try {
    ignore(@zfp.decompress_slab_chunks_f64([half]))
    false
  } catch {
    @zfp.ZfpError::TruncatedStream(_) => true
    _ => false
  }
  assert_true(trunc_raised)
}
