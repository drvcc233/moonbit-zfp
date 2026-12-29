///|
test "bundle: CRC32 test vector and multi-field .zfpb pack/list/extract round-trip" {
  // IEEE 802.3 CRC32 standard check vector: "123456789" -> 0xCBF43926
  let vec = Bytes::from_array([
    b'\x31', b'\x32', b'\x33', b'\x34', b'\x35', b'\x36', b'\x37', b'\x38', b'\x39',
  ])
  assert_eq(@zfp.crc32_ieee(vec), 0xCBF43926U)

  let s_temp = @zfp.ZfpShape::Dim2(8, 6)
  let temp_data = Array::makei(s_temp.element_count(), fn(i) {
    290.0 + i.to_double() * 0.1
  })
  let temp_zfp = @zfp.compress_f64(temp_data, s_temp, @zfp.ZfpMode::Reversible)

  let s_vel = @zfp.ZfpShape::Dim3(4, 5, 6)
  let vel_data = Array::makei(s_vel.element_count(), fn(i) {
    Float::from_double(@math.sin(i.to_double() * 0.2) * 15.0)
  })
  let vel_zfp = @zfp.compress_f32(
    vel_data,
    s_vel,
    @zfp.ZfpMode::FixedPrecision(20),
  )

  let meta : Array[@zfp.BundleMeta] = [
    { key: "simulation", value: "cfd-cavity", },
    { key: "units", value: "K,m/s", },
  ]
  let archive = @zfp.pack_bundle(
    [("temperature", temp_zfp), ("velocity_x", vel_zfp)],
    meta~,
  )
  assert_eq(archive[0], b'\x5A')
  assert_eq(archive[1], b'\x46')
  assert_eq(archive[2], b'\x50')
  assert_eq(archive[3], b'\x42')
  assert_eq(archive[4], b'\x01')

  let bundle = @zfp.unpack_bundle(archive)
  assert_eq(bundle.meta, meta)
  assert_eq(bundle.entries.length(), 2)

  let listed = @zfp.list_bundle_entries(archive)
  assert_eq(listed.length(), 2)
  assert_eq(listed[0].name, "temperature")
  assert_eq(listed[0].payload_bytes, temp_zfp.length())
  assert_true(listed[0].header is Some(_))
  assert_eq(listed[1].name, "velocity_x")

  let ext_temp = @zfp.extract_bundle_entry(archive, "temperature")
  assert_eq(ext_temp.payload, temp_zfp)
  let (dec_temp, dec_shape, _) = @zfp.decompress_f64(ext_temp.payload)
  assert_eq(dec_shape, s_temp)
  assert_eq(dec_temp, temp_data)

  let ext_vel = @zfp.extract_bundle_entry(archive, "velocity_x")
  assert_eq(ext_vel.payload, vel_zfp)
}

///|
test "bundle: detects single-bit corruption anywhere in archive and missing entries" {
  let zfp = @zfp.compress_f64(
    Array::makei(16, fn(i) { i.to_double() }),
    @zfp.ZfpShape::Dim2(4, 4),
    @zfp.ZfpMode::Reversible,
  )
  let archive = @zfp.pack_bundle([("pressure", zfp)], meta=[
    { key: "step", value: "42", },
  ])

  // Flip 1 bit in the middle of the archive payload
  let mid = archive.length() / 2
  let corrupted = Bytes::from_array(
    Array::makei(archive.length(), fn(i) {
      if i == mid {
        (archive[i].to_int() ^ 0x01).to_byte()
      } else {
        archive[i]
      }
    }),
  )
  let crc_failed = try {
    ignore(@zfp.unpack_bundle(corrupted))
    false
  } catch {
    @zfp.ZfpError::InvalidHeader(_) => true
    @zfp.ZfpError::InvalidInputLength(_) => true
    _ => false
  }
  assert_true(crc_failed)

  // Truncated archive fails cleanly
  let truncated = Bytes::from_array(Array::makei(10, fn(i) { archive[i] }))
  let trunc_failed = try {
    ignore(@zfp.unpack_bundle(truncated))
    false
  } catch {
    @zfp.ZfpError::InvalidInputLength(_) => true
    _ => false
  }
  assert_true(trunc_failed)

  // Missing entry raises InvalidParameters
  let missing_failed = try {
    ignore(@zfp.extract_bundle_entry(archive, "nonexistent"))
    false
  } catch {
    @zfp.ZfpError::InvalidParameters(_) => true
    _ => false
  }
  assert_true(missing_failed)
}
