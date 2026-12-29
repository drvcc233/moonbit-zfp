///|
/// Multi-field scientific archive container `.zfpb` (`ZfpBundle`) with `ZFPB\x01` magic,
/// key-value metadata tags, per-entry IEEE 802.3 CRC32 checksums, and archive-wide CRC32 integrity verification.

///|
/// Key-value metadata tag attached to a `.zfpb` scientific bundle.
#derive(Eq, @debug.Debug)
pub(all) struct BundleMeta {
  key : String
  value : String
}

///|
/// Single named ZFP payload entry inside a `.zfpb` bundle.
#derive(Eq, @debug.Debug)
pub(all) struct BundleEntry {
  name : String
  payload : Bytes
  crc32 : UInt32
}

///|
/// Summary descriptor returned by `list_bundle_entries`.
#derive(Eq, @debug.Debug)
pub(all) struct BundleEntryInfo {
  name : String
  payload_bytes : Int32
  crc32 : UInt32
  header : ZfpHeader?
}

///|
/// Unpacked multi-field `.zfpb` scientific archive.
#derive(Eq, @debug.Debug)
pub(all) struct ZfpBundle {
  meta : Array[BundleMeta]
  entries : Array[BundleEntry]
}

///|
/// Computes the standard IEEE 802.3 CRC32 checksum (polynomial `0xEDB88320`) over a byte slice `[start, end)`.
fn crc32_ieee_range(data : Bytes, start : Int32, end : Int32) -> UInt32 {
  let mut crc = 0xFFFFFFFFU
  for i = start; i < end; i = i + 1 {
    let b = data[i].to_int().reinterpret_as_uint()
    crc = crc ^ b
    for _bit = 0; _bit < 8; _bit = _bit + 1 {
      let mask = if (crc & 1U) != 0U { 0xFFFFFFFFU } else { 0U }
      crc = (crc >> 1) ^ (0xEDB88320U & mask)
    }
  }
  crc ^ 0xFFFFFFFFU
}

///|
/// Computes the standard IEEE 802.3 CRC32 checksum over `data`.
pub fn crc32_ieee(data : Bytes) -> UInt32 {
  crc32_ieee_range(data, 0, data.length())
}

///|
fn read_u32_le_checked(
  data : Bytes,
  offset : Int32,
  limit : Int32,
) -> UInt32 raise ZfpError {
  if offset < 0 || offset + 4 > limit {
    raise ZfpError::InvalidInputLength(
      "Unexpected EOF reading uint32 at offset \{offset}",
    )
  }
  let b0 = data[offset].to_int().reinterpret_as_uint()
  let b1 = data[offset + 1].to_int().reinterpret_as_uint()
  let b2 = data[offset + 2].to_int().reinterpret_as_uint()
  let b3 = data[offset + 3].to_int().reinterpret_as_uint()
  b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

///|
fn push_utf8_string(buf : Array[Byte], s : String) -> Unit {
  let bytes : Array[Byte] = []
  for ch in s {
    let cp = ch.to_int()
    if cp <= 0x7F {
      bytes.push(cp.to_byte())
    } else if cp <= 0x7FF {
      bytes.push((0xC0 | (cp >> 6)).to_byte())
      bytes.push((0x80 | (cp & 0x3F)).to_byte())
    } else if cp <= 0xFFFF {
      bytes.push((0xE0 | (cp >> 12)).to_byte())
      bytes.push((0x80 | ((cp >> 6) & 0x3F)).to_byte())
      bytes.push((0x80 | (cp & 0x3F)).to_byte())
    } else {
      bytes.push((0xF0 | (cp >> 18)).to_byte())
      bytes.push((0x80 | ((cp >> 12) & 0x3F)).to_byte())
      bytes.push((0x80 | ((cp >> 6) & 0x3F)).to_byte())
      bytes.push((0x80 | (cp & 0x3F)).to_byte())
    }
  }
  push_u32_le(buf, bytes.length().reinterpret_as_uint())
  for b in bytes {
    buf.push(b)
  }
}

///|
fn decode_utf8_slice(
  data : Bytes,
  start : Int32,
  len : Int32,
) -> String raise ZfpError {
  let sb = StringBuilder()
  let end = start + len
  let mut i = start
  while i < end {
    let b0 = data[i].to_int()
    if b0 < 0x80 {
      sb.write_char(b0.unsafe_to_char())
      i += 1
    } else if (b0 & 0xE0) == 0xC0 {
      if i + 1 >= end {
        raise ZfpError::InvalidHeader("Truncated 2-byte UTF-8 sequence")
      }
      let b1 = data[i + 1].to_int()
      if (b1 & 0xC0) != 0x80 {
        raise ZfpError::InvalidHeader("Malformed UTF-8 continuation byte")
      }
      let cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F)
      sb.write_char(cp.unsafe_to_char())
      i += 2
    } else if (b0 & 0xF0) == 0xE0 {
      if i + 2 >= end {
        raise ZfpError::InvalidHeader("Truncated 3-byte UTF-8 sequence")
      }
      let b1 = data[i + 1].to_int()
      let b2 = data[i + 2].to_int()
      if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 {
        raise ZfpError::InvalidHeader("Malformed UTF-8 continuation byte")
      }
      let cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
      sb.write_char(cp.unsafe_to_char())
      i += 3
    } else if (b0 & 0xF8) == 0xF0 {
      if i + 3 >= end {
        raise ZfpError::InvalidHeader("Truncated 4-byte UTF-8 sequence")
      }
      let b1 = data[i + 1].to_int()
      let b2 = data[i + 2].to_int()
      let b3 = data[i + 3].to_int()
      if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80 {
        raise ZfpError::InvalidHeader("Malformed UTF-8 continuation byte")
      }
      let cp = ((b0 & 0x07) << 18) |
        ((b1 & 0x3F) << 12) |
        ((b2 & 0x3F) << 6) |
        (b3 & 0x3F)
      sb.write_char(cp.unsafe_to_char())
      i += 4
    } else {
      raise ZfpError::InvalidHeader("Invalid UTF-8 lead byte \{b0}")
    }
  }
  sb.to_string()
}

///|
fn read_utf8_field(
  data : Bytes,
  cursor : Int32,
  limit : Int32,
) -> (String, Int32) raise ZfpError {
  let len_u = read_u32_le_checked(data, cursor, limit)
  let len = len_u.reinterpret_as_int()
  let pos = cursor + 4
  if len < 0 || pos + len > limit {
    raise ZfpError::InvalidInputLength(
      "String length \{len} exceeds bundle bounds at offset \{cursor}",
    )
  }
  let s = decode_utf8_slice(data, pos, len)
  (s, pos + len)
}

///|
/// Packs named ZFP payloads and optional dataset metadata tags into a `.zfpb` archive.
pub fn pack_bundle(
  entries : Array[(String, Bytes)],
  meta~ : Array[BundleMeta] = [],
) -> Bytes raise ZfpError {
  let seen : Array[String] = []
  for item in entries {
    let (name, _) = item
    if name.is_empty() {
      raise ZfpError::InvalidParameters("Bundle entry name must not be empty")
    }
    for prev in seen {
      if prev == name {
        raise ZfpError::InvalidParameters(
          "Duplicate bundle entry name: \{name}",
        )
      }
    }
    seen.push(name)
  }

  let out : Array[Byte] = []
  // Magic: "ZFPB\x01"
  out.push(b'\x5A')
  out.push(b'\x46')
  out.push(b'\x50')
  out.push(b'\x42')
  out.push(b'\x01')

  // Metadata tags
  push_u32_le(out, meta.length().reinterpret_as_uint())
  for m in meta {
    push_utf8_string(out, m.key)
    push_utf8_string(out, m.value)
  }

  // Entries
  push_u32_le(out, entries.length().reinterpret_as_uint())
  for item in entries {
    let (name, payload) = item
    push_utf8_string(out, name)
    push_u32_le(out, payload.length().reinterpret_as_uint())
    for i = 0; i < payload.length(); i = i + 1 {
      out.push(payload[i])
    }
    let crc = crc32_ieee(payload)
    push_u32_le(out, crc)
  }

  let body_bytes = Bytes::from_array(out)
  let archive_crc = crc32_ieee(body_bytes)
  push_u32_le(out, archive_crc)
  Bytes::from_array(out)
}

///|
/// Unpacks and verifies a `.zfpb` archive, checking magic bytes, bounds, archive CRC32, and entry CRC32s.
pub fn unpack_bundle(archive : Bytes) -> ZfpBundle raise ZfpError {
  let total_len = archive.length()
  if total_len < 17 {
    raise ZfpError::InvalidInputLength(
      "Bundle too short: expected >= 17 bytes, got \{total_len}",
    )
  }
  if archive[0] != b'\x5A' ||
    archive[1] != b'\x46' ||
    archive[2] != b'\x50' ||
    archive[3] != b'\x42' ||
    archive[4] != b'\x01' {
    raise ZfpError::InvalidHeader("Invalid bundle magic: expected 'ZFPB\\x01'")
  }

  let body_limit = total_len - 4
  let stored_archive_crc = read_u32_le_checked(archive, body_limit, total_len)
  let computed_archive_crc = crc32_ieee_range(archive, 0, body_limit)
  if stored_archive_crc != computed_archive_crc {
    raise ZfpError::InvalidHeader(
      "Bundle archive CRC32 mismatch: expected \{stored_archive_crc}, computed \{computed_archive_crc}",
    )
  }

  let mut cursor = 5
  let meta_count = read_u32_le_checked(archive, cursor, body_limit).reinterpret_as_int()
  cursor += 4
  if meta_count < 0 {
    raise ZfpError::InvalidHeader("Invalid bundle metadata count")
  }
  let meta : Array[BundleMeta] = Array(capacity=meta_count)
  for _i = 0; _i < meta_count; _i = _i + 1 {
    let (key, next_k) = read_utf8_field(archive, cursor, body_limit)
    let (value, next_v) = read_utf8_field(archive, next_k, body_limit)
    meta.push({ key, value, })
    cursor = next_v
  }

  let entry_count = read_u32_le_checked(archive, cursor, body_limit).reinterpret_as_int()
  cursor += 4
  if entry_count < 0 {
    raise ZfpError::InvalidHeader("Invalid bundle entry count")
  }
  let entries : Array[BundleEntry] = Array(capacity=entry_count)
  for _i = 0; _i < entry_count; _i = _i + 1 {
    let (name, next_n) = read_utf8_field(archive, cursor, body_limit)
    let payload_len = read_u32_le_checked(archive, next_n, body_limit).reinterpret_as_int()
    let payload_start = next_n + 4
    if payload_len < 0 || payload_start + payload_len + 4 > body_limit {
      raise ZfpError::InvalidInputLength(
        "Bundle entry '\{name}' payload length \{payload_len} out of bounds",
      )
    }
    let payload = Bytes::from_array(
      Array::makei(payload_len, fn(k) { archive[payload_start + k] }),
    )
    let entry_crc = read_u32_le_checked(
      archive,
      payload_start + payload_len,
      body_limit,
    )
    let computed_entry_crc = crc32_ieee(payload)
    if entry_crc != computed_entry_crc {
      raise ZfpError::InvalidHeader(
        "Bundle entry '\{name}' CRC32 mismatch: expected \{entry_crc}, computed \{computed_entry_crc}",
      )
    }
    entries.push({ name, payload, crc32: entry_crc, })
    cursor = payload_start + payload_len + 4
  }

  if cursor != body_limit {
    raise ZfpError::InvalidInputLength(
      "Bundle trailing bytes detected: cursor=\{cursor}, expected=\{body_limit}",
    )
  }
  { meta, entries, }
}

///|
/// Lists all entry metadata and optional parsed ZFP stream headers from a `.zfpb` archive.
pub fn list_bundle_entries(
  archive : Bytes,
) -> Array[BundleEntryInfo] raise ZfpError {
  let b = unpack_bundle(archive)
  let infos : Array[BundleEntryInfo] = Array(capacity=b.entries.length())
  for e in b.entries {
    let hdr : ZfpHeader? = Some(inspect_header(e.payload)) catch { _ => None }
    infos.push({
      name: e.name,
      payload_bytes: e.payload.length(),
      crc32: e.crc32,
      header: hdr,
    })
  }
  infos
}

///|
/// Extracts and CRC32-verifies a single named entry from a `.zfpb` archive.
pub fn extract_bundle_entry(
  archive : Bytes,
  name : String,
) -> BundleEntry raise ZfpError {
  let b = unpack_bundle(archive)
  for e in b.entries {
    if e.name == name {
      return e
    }
  }
  raise ZfpError::InvalidParameters("Bundle entry '\{name}' not found")
}
