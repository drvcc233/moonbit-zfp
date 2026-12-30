///|
/// Out-of-core Z-aligned / W-aligned 4-slice slab streaming encoder & decoder for 3D/4D volumes.
///
/// `SlabStreamWriter` encodes slabs incrementally into a continuous ZFP v5 bitstream and emits
/// completed 64-bit (8-byte) words after each slab, producing a byte stream identical to `compress_f64`.
/// `SlabStreamReader` consumes arbitrary incoming byte chunks with sliding-window compaction and
/// yields decoded slabs matching `decompress_f64` bit-for-bit.

///|
fn shape_slice_info(shape : ZfpShape) -> (Int32, Int32) raise ZfpError {
  shape.validate()
  match shape {
    Dim3(nx, ny, nz) => (nx * ny, nz)
    Dim4(nx, ny, nz, nw) => (nx * ny * nz, nw)
    _ =>
      raise ZfpError::InvalidDimensions(
        "Slab streaming requires 3D or 4D ZfpShape, got \{shape.dims()}D",
      )
  }
}

///|
/// Incremental out-of-core slab-by-slab ZFP encoder for 3D and 4D volumes.
pub struct SlabStreamWriter {
  shape : ZfpShape
  scalar_type : ZfpType
  params : ZfpParams
  slice_elems : Int32
  total_outer : Int32
  priv writer : BitWriter
  priv mut emitted_words : Int32
  mut outer_cursor : Int32
  mut finished : Bool
}

///|
pub fn SlabStreamWriter::new(
  shape : ZfpShape,
  mode : ZfpMode,
  scalar_type~ : ZfpType = ZfpType::Float64,
) -> SlabStreamWriter raise ZfpError {
  let (slice_elems, total_outer) = shape_slice_info(shape)
  match scalar_type {
    Float64 | Float32 => ()
    _ =>
      raise ZfpError::UnsupportedFormat(
        "SlabStreamWriter supports Float64 and Float32",
      )
  }
  let params = resolve_params(mode, scalar_type, shape.dims())
  let writer = BitWriter::new()
  ignore(write_full_header(writer, scalar_type, shape, params))
  {
    shape,
    scalar_type,
    params,
    slice_elems,
    total_outer,
    writer,
    emitted_words: 0,
    outer_cursor: 0,
    finished: false,
  }
}

///|
fn SlabStreamWriter::emit_ready_words(self : SlabStreamWriter) -> Bytes {
  let total_words = self.writer.words.length()
  if total_words <= self.emitted_words {
    return Bytes::make(0, b'\x00')
  }
  let count = total_words - self.emitted_words
  let out : Array[Byte] = Array(capacity=count * 8)
  for idx = self.emitted_words; idx < total_words; idx = idx + 1 {
    let w = self.writer.words[idx]
    for b = 0; b < 8; b = b + 1 {
      out.push(((w >> (b * 8)) & 0xFFUL).to_int().to_byte())
    }
  }
  self.emitted_words = total_words
  Bytes::from_array(out)
}

///|
fn copy_sub_slab_f64(
  src : Array[Double],
  start_slice : Int32,
  slices : Int32,
  slice_elems : Int32,
) -> Array[Double] {
  let start = start_slice * slice_elems
  let len = slices * slice_elems
  Array::makei(len, fn(i) { src[start + i] })
}

///|
fn copy_sub_slab_f32(
  src : Array[Float],
  start_slice : Int32,
  slices : Int32,
  slice_elems : Int32,
) -> Array[Float] {
  let start = start_slice * slice_elems
  let len = slices * slice_elems
  Array::makei(len, fn(i) { src[start + i] })
}

///|
/// Encodes `slab_slices` outer slices (4-aligned except possibly the final tail slab)
/// and returns newly completed 8-byte-aligned output chunks.
pub fn SlabStreamWriter::write_slab_f64(
  self : SlabStreamWriter,
  slab_data : Array[Double],
  slab_slices : Int32,
) -> Bytes raise ZfpError {
  if self.finished {
    raise ZfpError::InvalidParameters("SlabStreamWriter is already finished")
  }
  if self.scalar_type != ZfpType::Float64 {
    raise ZfpError::UnsupportedFormat("SlabStreamWriter expected Float64")
  }
  if slab_slices <= 0 || self.outer_cursor + slab_slices > self.total_outer {
    raise ZfpError::InvalidDimensions(
      "Invalid slab_slices=\{slab_slices} at outer_cursor=\{self.outer_cursor}/\{self.total_outer}",
    )
  }
  let is_last = self.outer_cursor + slab_slices == self.total_outer
  if !is_last && slab_slices % 4 != 0 {
    raise ZfpError::InvalidDimensions(
      "Non-final slab thickness must be a multiple of 4, got \{slab_slices}",
    )
  }
  let expected_len = slab_slices * self.slice_elems
  if slab_data.length() != expected_len {
    raise ZfpError::InvalidInputLength(
      "Slab length \{slab_data.length()} != expected \{expected_len}",
    )
  }

  match self.shape {
    Dim3(nx, ny, _) => {
      let mut z_loc = 0
      while z_loc < slab_slices {
        let sub_nz = min_i(4, slab_slices - z_loc)
        let sub = if z_loc == 0 && slab_slices <= 4 {
          slab_data
        } else {
          copy_sub_slab_f64(slab_data, z_loc, sub_nz, self.slice_elems)
        }
        let mut by = 0
        while by < ny {
          let mut bx = 0
          while bx < nx {
            let blk = gather_block_3d(sub, bx, by, 0, nx, ny, sub_nz)
            ignore(encode_float_block_64(self.writer, self.params, 3, blk))
            bx += 4
          }
          by += 4
        }
        z_loc += 4
      }
    }
    Dim4(nx, ny, nz, _) => {
      let mut w_loc = 0
      while w_loc < slab_slices {
        let sub_nw = min_i(4, slab_slices - w_loc)
        let sub = if w_loc == 0 && slab_slices <= 4 {
          slab_data
        } else {
          copy_sub_slab_f64(slab_data, w_loc, sub_nw, self.slice_elems)
        }
        let mut bz = 0
        while bz < nz {
          let mut by = 0
          while by < ny {
            let mut bx = 0
            while bx < nx {
              let blk = gather_block_4d(sub, bx, by, bz, 0, nx, ny, nz, sub_nw)
              ignore(encode_float_block_64(self.writer, self.params, 4, blk))
              bx += 4
            }
            by += 4
          }
          bz += 4
        }
        w_loc += 4
      }
    }
    Dim1(_) | Dim2(_, _) => ()
  }

  self.outer_cursor += slab_slices
  self.emit_ready_words()
}

///|
/// Encodes `slab_slices` `Float32` outer slices and returns newly completed output bytes.
pub fn SlabStreamWriter::write_slab_f32(
  self : SlabStreamWriter,
  slab_data : Array[Float],
  slab_slices : Int32,
) -> Bytes raise ZfpError {
  if self.finished {
    raise ZfpError::InvalidParameters("SlabStreamWriter is already finished")
  }
  if self.scalar_type != ZfpType::Float32 {
    raise ZfpError::UnsupportedFormat("SlabStreamWriter expected Float32")
  }
  if slab_slices <= 0 || self.outer_cursor + slab_slices > self.total_outer {
    raise ZfpError::InvalidDimensions(
      "Invalid slab_slices=\{slab_slices} at outer_cursor=\{self.outer_cursor}/\{self.total_outer}",
    )
  }
  let is_last = self.outer_cursor + slab_slices == self.total_outer
  if !is_last && slab_slices % 4 != 0 {
    raise ZfpError::InvalidDimensions(
      "Non-final slab thickness must be a multiple of 4, got \{slab_slices}",
    )
  }
  let expected_len = slab_slices * self.slice_elems
  if slab_data.length() != expected_len {
    raise ZfpError::InvalidInputLength(
      "Slab length \{slab_data.length()} != expected \{expected_len}",
    )
  }

  match self.shape {
    Dim3(nx, ny, _) => {
      let mut z_loc = 0
      while z_loc < slab_slices {
        let sub_nz = min_i(4, slab_slices - z_loc)
        let sub = if z_loc == 0 && slab_slices <= 4 {
          slab_data
        } else {
          copy_sub_slab_f32(slab_data, z_loc, sub_nz, self.slice_elems)
        }
        let mut by = 0
        while by < ny {
          let mut bx = 0
          while bx < nx {
            let blk = gather_block_3d(sub, bx, by, 0, nx, ny, sub_nz)
            ignore(encode_float_block_32(self.writer, self.params, 3, blk))
            bx += 4
          }
          by += 4
        }
        z_loc += 4
      }
    }
    Dim4(nx, ny, nz, _) => {
      let mut w_loc = 0
      while w_loc < slab_slices {
        let sub_nw = min_i(4, slab_slices - w_loc)
        let sub = if w_loc == 0 && slab_slices <= 4 {
          slab_data
        } else {
          copy_sub_slab_f32(slab_data, w_loc, sub_nw, self.slice_elems)
        }
        let mut bz = 0
        while bz < nz {
          let mut by = 0
          while by < ny {
            let mut bx = 0
            while bx < nx {
              let blk = gather_block_4d(sub, bx, by, bz, 0, nx, ny, nz, sub_nw)
              ignore(encode_float_block_32(self.writer, self.params, 4, blk))
              bx += 4
            }
            by += 4
          }
          bz += 4
        }
        w_loc += 4
      }
    }
    Dim1(_) | Dim2(_, _) => ()
  }

  self.outer_cursor += slab_slices
  self.emit_ready_words()
}

///|
/// Flushes any trailing buffered bits into a final 8-byte-aligned word chunk.
pub fn SlabStreamWriter::finish(
  self : SlabStreamWriter,
) -> Bytes raise ZfpError {
  if self.finished {
    raise ZfpError::InvalidParameters("SlabStreamWriter already finished")
  }
  if self.outer_cursor != self.total_outer {
    raise ZfpError::InvalidInputLength(
      "Incomplete volume written: \{self.outer_cursor}/\{self.total_outer} slices",
    )
  }
  self.finished = true
  self.writer.flush()
  self.emit_ready_words()
}

///|
/// Incremental out-of-core slab-by-slab ZFP decoder for 3D and 4D streams.
pub struct SlabStreamReader {
  priv mut pending : Array[Byte]
  priv mut bit_pos : Int32
  priv mut hdr : ZfpHeader?
  priv mut slice_elems : Int32
  priv mut total_outer : Int32
  mut outer_cursor : Int32
  mut eof : Bool
}

///|
pub fn SlabStreamReader::new() -> SlabStreamReader {
  {
    pending: [],
    bit_pos: 0,
    hdr: None,
    slice_elems: 0,
    total_outer: 0,
    outer_cursor: 0,
    eof: false,
  }
}

///|
pub fn SlabStreamReader::feed_chunk(
  self : SlabStreamReader,
  chunk : Bytes,
) -> Unit {
  for i = 0; i < chunk.length(); i = i + 1 {
    self.pending.push(chunk[i])
  }
}

///|
pub fn SlabStreamReader::mark_eof(self : SlabStreamReader) -> Unit {
  self.eof = true
}

///|
fn SlabStreamReader::compact_pending(self : SlabStreamReader) -> Unit {
  let words_done = self.bit_pos / 64
  if words_done <= 0 {
    return
  }
  let drop_bytes = words_done * 8
  if drop_bytes <= 0 || drop_bytes > self.pending.length() {
    return
  }
  let rem = self.pending.length() - drop_bytes
  let next_buf = Array::makei(rem, fn(i) { self.pending[drop_bytes + i] })
  self.pending = next_buf
  self.bit_pos -= words_done * 64
}

///|
fn SlabStreamReader::ensure_header(
  self : SlabStreamReader,
) -> ZfpHeader? raise ZfpError {
  match self.hdr {
    Some(h) => return Some(h)
    None => ()
  }
  if self.pending.length() < 12 {
    if self.eof {
      raise ZfpError::TruncatedStream(
        "Truncated ZFP header in streaming input: \{self.pending.length()} bytes",
      )
    }
    return None
  }
  let snap = Bytes::from_array(self.pending)
  let r = BitReader::new(snap)
  // Peek whether extended 64-bit mode header needs 19 bytes before parsing
  if snap.length() < 19 {
    let r_peek = BitReader::new(snap)
    r_peek.skip(32 + 52)
    let short_mode = r_peek.read_bits(12)
    if short_mode > ZFP_MODE_SHORT_MAX {
      if self.eof {
        raise ZfpError::TruncatedStream(
          "Truncated extended 64-bit mode header in streaming input",
        )
      }
      return None
    }
  }
  let h = read_full_header(r)
  let (slice_elems, total_outer) = shape_slice_info(h.shape)
  self.hdr = Some(h)
  self.slice_elems = slice_elems
  self.total_outer = total_outer
  self.bit_pos = h.header_bits
  self.compact_pending()
  Some(h)
}

///|
/// Returns the parsed ZFP header once enough leading bytes have been fed.
pub fn SlabStreamReader::header(
  self : SlabStreamReader,
) -> ZfpHeader? raise ZfpError {
  self.ensure_header()
}

///|
/// Decodes the next slab of up to `slab_thickness` outer slices (`slab_thickness` must be a multiple of 4).
/// Returns `None` if either all slices are already decoded or more input bytes are needed via `feed_chunk`.
pub fn SlabStreamReader::read_next_slab_f64(
  self : SlabStreamReader,
  slab_thickness~ : Int32 = 4,
) -> (Array[Double], Int32)? raise ZfpError {
  if slab_thickness <= 0 || slab_thickness % 4 != 0 {
    raise ZfpError::InvalidParameters(
      "slab_thickness must be a positive multiple of 4, got \{slab_thickness}",
    )
  }
  let hdr = match self.ensure_header() {
    Some(h) => h
    None => return None
  }
  if hdr.scalar_type != ZfpType::Float64 {
    raise ZfpError::UnsupportedFormat(
      "Expected Float64 stream in read_next_slab_f64",
    )
  }
  if self.outer_cursor >= self.total_outer {
    return None
  }

  let sub_outer = min_i(slab_thickness, self.total_outer - self.outer_cursor)
  let avail_bits = self.pending.length() * 8
  let snap = Bytes::from_array(self.pending)
  let r = BitReader::new(snap)
  r.skip(self.bit_pos)

  let out = Array::make(sub_outer * self.slice_elems, 0.0)
  match hdr.shape {
    Dim3(nx, ny, _) => {
      let mut z_loc = 0
      while z_loc < sub_outer {
        let sub_nz = min_i(4, sub_outer - z_loc)
        let layer_off = z_loc * self.slice_elems
        let sub_buf = Array::make(sub_nz * self.slice_elems, 0.0)
        let mut by = 0
        while by < ny {
          let mut bx = 0
          while bx < nx {
            if r.rtell() >= avail_bits {
              if self.eof {
                raise ZfpError::TruncatedStream(
                  "Streaming ZFP truncated before block (\{bx}, \{by}, \{self.outer_cursor + z_loc})",
                )
              }
              return None
            }
            let blk = Array::make(64, 0.0)
            ignore(decode_float_block_64(r, hdr.params, 3, blk))
            if r.rtell() > avail_bits {
              if self.eof {
                raise ZfpError::TruncatedStream(
                  "Streaming ZFP truncated mid-block at bit \{r.rtell()} > \{avail_bits}",
                )
              }
              return None
            }
            scatter_block_3d(blk, sub_buf, bx, by, 0, nx, ny, sub_nz)
            bx += 4
          }
          by += 4
        }
        for i = 0; i < sub_buf.length(); i = i + 1 {
          out[layer_off + i] = sub_buf[i]
        }
        z_loc += 4
      }
    }
    Dim4(nx, ny, nz, _) => {
      let mut w_loc = 0
      while w_loc < sub_outer {
        let sub_nw = min_i(4, sub_outer - w_loc)
        let layer_off = w_loc * self.slice_elems
        let sub_buf = Array::make(sub_nw * self.slice_elems, 0.0)
        let mut bz = 0
        while bz < nz {
          let mut by = 0
          while by < ny {
            let mut bx = 0
            while bx < nx {
              if r.rtell() >= avail_bits {
                if self.eof {
                  raise ZfpError::TruncatedStream(
                    "Streaming ZFP truncated before 4D block",
                  )
                }
                return None
              }
              let blk = Array::make(256, 0.0)
              ignore(decode_float_block_64(r, hdr.params, 4, blk))
              if r.rtell() > avail_bits {
                if self.eof {
                  raise ZfpError::TruncatedStream(
                    "Streaming ZFP truncated mid-4D-block",
                  )
                }
                return None
              }
              scatter_block_4d(blk, sub_buf, bx, by, bz, 0, nx, ny, nz, sub_nw)
              bx += 4
            }
            by += 4
          }
          bz += 4
        }
        for i = 0; i < sub_buf.length(); i = i + 1 {
          out[layer_off + i] = sub_buf[i]
        }
        w_loc += 4
      }
    }
    Dim1(_) | Dim2(_, _) => ()
  }

  self.bit_pos = r.rtell()
  self.outer_cursor += sub_outer
  self.compact_pending()
  Some((out, sub_outer))
}

///|
/// Compresses a 3D or 4D `Double` array incrementally as slab-aligned byte chunks.
/// Concatenating the returned chunks produces a stream bit-identical to `compress_f64`.
pub fn compress_slab_chunks_f64(
  data : Array[Double],
  shape : ZfpShape,
  mode : ZfpMode,
  slab_thickness~ : Int32 = 4,
) -> Array[Bytes] raise ZfpError {
  if slab_thickness <= 0 || slab_thickness % 4 != 0 {
    raise ZfpError::InvalidParameters(
      "slab_thickness must be a positive multiple of 4, got \{slab_thickness}",
    )
  }
  validate_shape_and_len(data.length(), shape)
  let sw = SlabStreamWriter::new(shape, mode, scalar_type=ZfpType::Float64)
  let chunks : Array[Bytes] = []
  let mut cursor = 0
  while cursor < sw.total_outer {
    let slices = min_i(slab_thickness, sw.total_outer - cursor)
    let slab = copy_sub_slab_f64(data, cursor, slices, sw.slice_elems)
    let chunk = sw.write_slab_f64(slab, slices)
    if chunk.length() > 0 {
      chunks.push(chunk)
    }
    cursor += slices
  }
  let tail = sw.finish()
  if tail.length() > 0 {
    chunks.push(tail)
  }
  chunks
}

///|
/// Decompresses slab-streamed byte chunks back into a dense 3D or 4D `Double` array
/// bit-identical to `decompress_f64`.
pub fn decompress_slab_chunks_f64(
  chunks : Array[Bytes],
  slab_thickness~ : Int32 = 4,
) -> (Array[Double], ZfpShape, ZfpHeader) raise ZfpError {
  if chunks.is_empty() {
    raise ZfpError::TruncatedStream("Cannot decompress empty chunk list")
  }
  let sr = SlabStreamReader::new()
  let mut out : Array[Double] = []
  let mut out_offset = 0
  let mut parsed_hdr : ZfpHeader? = None

  for chunk in chunks {
    sr.feed_chunk(chunk)
    match parsed_hdr {
      None =>
        match sr.header() {
          Some(h) => {
            parsed_hdr = Some(h)
            out = Array::make(h.shape.element_count(), 0.0)
          }
          None => ()
        }
      Some(_) => ()
    }
    while true {
      match sr.read_next_slab_f64(slab_thickness~) {
        Some((slab, _)) =>
          for v in slab {
            out[out_offset] = v
            out_offset += 1
          }
        None => break
      }
    }
  }
  sr.mark_eof()
  match parsed_hdr {
    None => {
      let h = match sr.header() {
        Some(h) => h
        None => raise ZfpError::TruncatedStream("Missing ZFP header in chunks")
      }
      parsed_hdr = Some(h)
      out = Array::make(h.shape.element_count(), 0.0)
    }
    Some(_) => ()
  }
  while true {
    match sr.read_next_slab_f64(slab_thickness~) {
      Some((slab, _)) =>
        for v in slab {
          out[out_offset] = v
          out_offset += 1
        }
      None => break
    }
  }
  let hdr = match parsed_hdr {
    Some(h) => h
    None => raise ZfpError::TruncatedStream("Missing ZFP header")
  }
  if out_offset != hdr.shape.element_count() {
    raise ZfpError::TruncatedStream(
      "Decoded \{out_offset} elements, expected \{hdr.shape.element_count()}",
    )
  }
  (out, hdr.shape, hdr)
}
