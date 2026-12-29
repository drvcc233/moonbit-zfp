///|
fn print_usage() -> Unit {
  println("moonbit-zfp CLI (LLNL/zfp codec v5 pure-MoonBit port)")
  println("Usage:")
  println(
    "  zfp compress <input.npy> <output.zfp> [--reversible | --rate R | --precision P | --tolerance T] [--no-header]",
  )
  println("  zfp decompress <input.zfp> <output.npy>")
  println("  zfp inspect <input.zfp>")
  println("  zfp verify <input.npy> <output.zfp>")
  println("  zfp diff <a.npy> <b.npy>")
  println("  zfp block <input.zfp> <bx> [by] [bz] [bw]")
  println("  zfp analyze <orig.npy> <file.zfp> [--json]")
  println(
    "  zfp progressive <file.zfp> <out.npy> --ratio <0..1> [--max-planes P]",
  )
  println(
    "  zfp bundle pack <out.zfpb> <name1=file1.zfp> [name2=file2.zfp ...] [--meta key=val]",
  )
  println("  zfp bundle list <in.zfpb>")
  println("  zfp bundle unpack <in.zfpb> <entry_name> <out.zfp>")
  println("  zfp benchmark")
}

///|
fn run_benchmark() -> Unit raise {
  println("moonbit-zfp benchmark (pure MoonBit LLNL/zfp codec v5):")
  let cases : Array[(String, @zfp.ZfpShape)] = [
    ("1D-wave(256)", @zfp.ZfpShape::Dim1(256)),
    ("2D-field(32,32)", @zfp.ZfpShape::Dim2(32, 32)),
    ("3D-volume(12,12,12)", @zfp.ZfpShape::Dim3(12, 12, 12)),
    ("4D-tensor(6,6,6,4)", @zfp.ZfpShape::Dim4(6, 6, 6, 4)),
  ]
  for item in cases {
    let (label, shape) = item
    let n = shape.element_count()
    let data = Array::makei(n, fn(i) {
      let x = i.to_double() * 0.05
      10.0 * @math.sin(x) + 3.0 * @math.cos(x * 0.37) + 0.01 * i.to_double()
    })
    let modes : Array[(String, @zfp.ZfpMode)] = [
      ("reversible", @zfp.ZfpMode::Reversible),
      ("acc=1e-4", @zfp.ZfpMode::FixedAccuracy(1.0e-4)),
      ("prec=20", @zfp.ZfpMode::FixedPrecision(20)),
      ("rate=8.0", @zfp.ZfpMode::FixedRate(8.0)),
    ]
    for m_item in modes {
      let (m_name, mode) = m_item
      let packed = @zfp.compress_f64(data, shape, mode) catch {
        e => fail(format_zfp_error(e))
      }
      let (recon, _, _) = @zfp.decompress_f64(packed) catch {
        e => fail(format_zfp_error(e))
      }
      let st = @zfp.compute_error_metrics_f64(data, recon, packed.length()) catch {
        e => fail(format_zfp_error(e))
      }
      println(
        "  \{label} | \{m_name} | \{st.uncompressed_bytes}B -> \{st.compressed_bytes}B (ratio=\{st.compression_ratio}) | exact=\{st.exact_match} max_err=\{st.max_abs_error} rmse=\{st.rmse} psnr=\{st.psnr_db}dB",
      )
    }
  }
}

///|
fn format_shape(shape : @zfp.ZfpShape) -> String {
  match shape {
    Dim1(nx) => "(\{nx},)"
    Dim2(nx, ny) => "(\{ny}, \{nx})"
    Dim3(nx, ny, nz) => "(\{nz}, \{ny}, \{nx})"
    Dim4(nx, ny, nz, nw) => "(\{nw}, \{nz}, \{ny}, \{nx})"
  }
}

///|
fn format_type(t : @zfp.ZfpType) -> String {
  match t {
    Int32 => "int32"
    Int64 => "int64"
    Float32 => "float32"
    Float64 => "float64"
  }
}

///|
fn parse_compress_args(
  args : Array[String],
  start : Int32,
) -> (@zfp.ZfpMode, Bool) raise {
  let mut i = start
  let mut mode = @zfp.ZfpMode::Reversible
  let mut no_header = false
  while i < args.length() {
    let flag = args[i]
    if flag == "--reversible" || flag == "-R" {
      mode = @zfp.ZfpMode::Reversible
      i += 1
    } else if flag == "--no-header" {
      no_header = true
      i += 1
    } else if flag == "--rate" || flag == "-r" {
      if i + 1 >= args.length() {
        fail("Missing value after \{flag}")
      }
      let r = @string.parse_double(args[i + 1])
      mode = @zfp.ZfpMode::FixedRate(r)
      i += 2
    } else if flag == "--precision" || flag == "-p" {
      if i + 1 >= args.length() {
        fail("Missing value after \{flag}")
      }
      let p = @string.parse_int(args[i + 1])
      mode = @zfp.ZfpMode::FixedPrecision(p)
      i += 2
    } else if flag == "--tolerance" || flag == "-a" {
      if i + 1 >= args.length() {
        fail("Missing value after \{flag}")
      }
      let tol = @string.parse_double(args[i + 1])
      mode = @zfp.ZfpMode::FixedAccuracy(tol)
      i += 2
    } else {
      fail("Unknown flag: \{flag}")
    }
  }
  (mode, no_header)
}

///|
fn compress_npy_bytes(
  npy : @zfp.NpyArray,
  mode : @zfp.ZfpMode,
  no_header : Bool,
) -> Bytes raise @zfp.ZfpError {
  if no_header {
    match npy.payload {
      Float64Data(vals) => @zfp.compress_f64_raw(vals, npy.shape, mode)
      Float32Data(vals) => @zfp.compress_f32_raw(vals, npy.shape, mode)
      Int32Data(vals) => @zfp.compress_i32_raw(vals, npy.shape, mode)
      Int64Data(vals) => @zfp.compress_i64_raw(vals, npy.shape, mode)
    }
  } else {
    match npy.payload {
      Float64Data(vals) => @zfp.compress_f64(vals, npy.shape, mode)
      Float32Data(vals) => @zfp.compress_f32(vals, npy.shape, mode)
      Int32Data(vals) => @zfp.compress_i32(vals, npy.shape, mode)
      Int64Data(vals) => @zfp.compress_i64(vals, npy.shape, mode)
    }
  }
}

///|
fn decompress_to_npy(
  zfp_bytes : Bytes,
) -> (@zfp.NpyArray, @zfp.ZfpHeader) raise @zfp.ZfpError {
  let hdr = @zfp.inspect_header(zfp_bytes)
  let payload = match hdr.scalar_type {
    Float64 => {
      let (vals, _, _) = @zfp.decompress_f64(zfp_bytes)
      @zfp.NpyPayload::Float64Data(vals)
    }
    Float32 => {
      let (vals, _, _) = @zfp.decompress_f32(zfp_bytes)
      @zfp.NpyPayload::Float32Data(vals)
    }
    Int32 => {
      let (vals, _, _) = @zfp.decompress_i32(zfp_bytes)
      @zfp.NpyPayload::Int32Data(vals)
    }
    Int64 => {
      let (vals, _, _) = @zfp.decompress_i64(zfp_bytes)
      @zfp.NpyPayload::Int64Data(vals)
    }
  }
  ({ scalar_type: hdr.scalar_type, shape: hdr.shape, payload, }, hdr)
}

///|
fn split_first_eq(s : String) -> (String, String) raise {
  let lhs = StringBuilder()
  let rhs = StringBuilder()
  let mut found = false
  for ch in s {
    if !found && ch == '=' {
      found = true
    } else if !found {
      lhs.write_char(ch)
    } else {
      rhs.write_char(ch)
    }
  }
  let k = lhs.to_string()
  let v = rhs.to_string()
  if !found || k.is_empty() || v.is_empty() {
    fail("Expected key=value argument, got: \{s}")
  }
  (k, v)
}

///|
fn format_zfp_error(e : @zfp.ZfpError) -> String {
  match e {
    InvalidDimensions(msg) => "InvalidDimensions: \{msg}"
    InvalidParameters(msg) => "InvalidParameters: \{msg}"
    InvalidHeader(msg) => "InvalidHeader: \{msg}"
    InvalidInputLength(msg) => "InvalidInputLength: \{msg}"
    TruncatedStream(msg) => "TruncatedStream: \{msg}"
    UnsupportedFormat(msg) => "UnsupportedFormat: \{msg}"
  }
}

///|
fn run_cli(args : Array[String]) -> Unit raise {
  if args.length() < 2 {
    print_usage()
    return
  }
  let cmd = args[1]
  if cmd == "--help" || cmd == "-h" || cmd == "help" {
    print_usage()
    return
  }
  if cmd == "benchmark" {
    run_benchmark()
    return
  }
  if cmd == "compress" {
    if args.length() < 4 {
      fail("compress requires <input.npy> <output.zfp>")
    }
    let in_path = args[2]
    let out_path = args[3]
    let (mode, no_header) = parse_compress_args(args, 4)
    let raw = @fs.read_file_to_bytes(in_path)
    let npy = @zfp.parse_npy(raw) catch { e => fail(format_zfp_error(e)) }
    let compressed = compress_npy_bytes(npy, mode, no_header) catch {
      e => fail(format_zfp_error(e))
    }
    @fs.write_bytes_to_file(out_path, compressed)
    let raw_bytes = npy.shape.element_count() * npy.scalar_type.byte_size()
    let ratio = raw_bytes.to_double() / compressed.length().to_double()
    println(
      "compressed type=\{format_type(npy.scalar_type)} shape=\{format_shape(npy.shape)} header=\{!no_header} raw_bytes=\{raw_bytes} zfp_bytes=\{compressed.length()} ratio=\{ratio}",
    )
    return
  }
  if cmd == "decompress" {
    if args.length() < 4 {
      fail("decompress requires <input.zfp> <output.npy>")
    }
    let in_path = args[2]
    let out_path = args[3]
    let zfp_bytes = @fs.read_file_to_bytes(in_path)
    let (npy, hdr) = decompress_to_npy(zfp_bytes) catch {
      e => fail(format_zfp_error(e))
    }
    let out_bytes = @zfp.serialize_npy(npy) catch {
      e => fail(format_zfp_error(e))
    }
    @fs.write_bytes_to_file(out_path, out_bytes)
    println(
      "decompressed type=\{format_type(hdr.scalar_type)} shape=\{format_shape(hdr.shape)} mode=\{hdr.params.mode_kind()} out_bytes=\{out_bytes.length()}",
    )
    return
  }
  if cmd == "inspect" {
    if args.length() < 3 {
      fail("inspect requires <input.zfp>")
    }
    let zfp_bytes = @fs.read_file_to_bytes(args[2])
    let hdr = @zfp.inspect_header(zfp_bytes) catch {
      e => fail(format_zfp_error(e))
    }
    let raw_bytes = hdr.shape.element_count() * hdr.scalar_type.byte_size()
    println("codec_version: \{hdr.codec_version}")
    println("dtype: \{format_type(hdr.scalar_type)}")
    println("dims: \{hdr.shape.dims()}")
    println("shape_numpy: \{format_shape(hdr.shape)}")
    println("mode: \{hdr.params.mode_kind()}")
    println(
      "params: minbits=\{hdr.params.minbits} maxbits=\{hdr.params.maxbits} maxprec=\{hdr.params.maxprec} minexp=\{hdr.params.minexp}",
    )
    println("header_bits: \{hdr.header_bits}")
    println("raw_bytes: \{raw_bytes}")
    println("compressed_bytes: \{zfp_bytes.length()}")
    return
  }
  if cmd == "verify" || cmd == "diff" {
    if args.length() < 4 {
      fail("\{cmd} requires two file paths")
    }
    let orig_bytes = @fs.read_file_to_bytes(args[2])
    let orig = @zfp.parse_npy(orig_bytes) catch {
      e => fail(format_zfp_error(e))
    }
    let (dec, cmp_bytes) = if cmd == "verify" {
      let zfp_bytes = @fs.read_file_to_bytes(args[3])
      let (decoded, hdr) = decompress_to_npy(zfp_bytes) catch {
        e => fail(format_zfp_error(e))
      }
      if orig.shape != hdr.shape || orig.scalar_type != hdr.scalar_type {
        fail("Metadata mismatch between input .npy and compressed .zfp")
      }
      (decoded, zfp_bytes.length())
    } else {
      let b_bytes = @fs.read_file_to_bytes(args[3])
      let b_npy = @zfp.parse_npy(b_bytes) catch {
        e => fail(format_zfp_error(e))
      }
      if orig.shape != b_npy.shape || orig.scalar_type != b_npy.scalar_type {
        fail("Metadata mismatch between <a.npy> and <b.npy>")
      }
      (b_npy, orig.shape.element_count() * orig.scalar_type.byte_size())
    }
    let prefix = if cmd == "verify" { "verified" } else { "diff" }
    match (orig.payload, dec.payload) {
      (Float64Data(a), Float64Data(b)) => {
        let m = @zfp.compute_error_metrics_f64(a, b, cmp_bytes) catch {
          e => fail(format_zfp_error(e))
        }
        println(
          "\{prefix} dtype=float64 count=\{m.element_count} exact=\{m.exact_match} max_abs_err=\{m.max_abs_error} rmse=\{m.rmse} psnr_db=\{m.psnr_db} ratio=\{m.compression_ratio}",
        )
      }
      (Float32Data(a), Float32Data(b)) => {
        let m = @zfp.compute_error_metrics_f32(a, b, cmp_bytes) catch {
          e => fail(format_zfp_error(e))
        }
        println(
          "\{prefix} dtype=float32 count=\{m.element_count} exact=\{m.exact_match} max_abs_err=\{m.max_abs_error} rmse=\{m.rmse} psnr_db=\{m.psnr_db} ratio=\{m.compression_ratio}",
        )
      }
      (Int32Data(a), Int32Data(b)) => {
        let mut max_e = 0
        for i = 0; i < a.length(); i = i + 1 {
          let d = (a[i] - b[i]).abs()
          if d > max_e {
            max_e = d
          }
        }
        println(
          "\{prefix} dtype=int32 count=\{a.length()} exact=\{max_e == 0} max_abs_err=\{max_e}",
        )
      }
      (Int64Data(a), Int64Data(b)) => {
        let mut max_e = 0L
        for i = 0; i < a.length(); i = i + 1 {
          let d = (a[i] - b[i]).abs()
          if d > max_e {
            max_e = d
          }
        }
        println(
          "\{prefix} dtype=int64 count=\{a.length()} exact=\{max_e == 0L} max_abs_err=\{max_e}",
        )
      }
      _ => fail("Payload type mismatch")
    }
    return
  }
  if cmd == "block" {
    if args.length() < 4 {
      fail("block requires <input.zfp> <bx> [by] [bz] [bw]")
    }
    let zfp_bytes = @fs.read_file_to_bytes(args[2])
    let hdr = @zfp.inspect_header(zfp_bytes) catch {
      e => fail(format_zfp_error(e))
    }
    let bx = @string.parse_int(args[3])
    let by = if args.length() > 4 { @string.parse_int(args[4]) } else { 0 }
    let bz = if args.length() > 5 { @string.parse_int(args[5]) } else { 0 }
    let bw = if args.length() > 6 { @string.parse_int(args[6]) } else { 0 }
    let sb = StringBuilder()
    let count = match hdr.scalar_type {
      Float64 => {
        let vals = @zfp.decompress_block_at_f64(zfp_bytes, bx, by, bz, bw) catch {
          e => fail(format_zfp_error(e))
        }
        for i = 0; i < vals.length(); i = i + 1 {
          if i > 0 {
            sb.write_string(", ")
          }
          sb.write_string(vals[i].to_string())
        }
        vals.length()
      }
      Float32 => {
        let vals = @zfp.decompress_block_at_f32(zfp_bytes, bx, by, bz, bw) catch {
          e => fail(format_zfp_error(e))
        }
        for i = 0; i < vals.length(); i = i + 1 {
          if i > 0 {
            sb.write_string(", ")
          }
          sb.write_string(vals[i].to_string())
        }
        vals.length()
      }
      _ =>
        fail(
          "block subcommand supports FixedRate Float64/Float32 streams, got \{format_type(hdr.scalar_type)}",
        )
    }
    println(
      "block coords=(\{bx},\{by},\{bz},\{bw}) dtype=\{format_type(hdr.scalar_type)} count=\{count} values=[\{sb.to_string()}]",
    )
    return
  }
  if cmd == "analyze" {
    if args.length() < 4 {
      fail("analyze requires <orig.npy> <file.zfp> [--json]")
    }
    let orig_path = args[2]
    let zfp_path = args[3]
    let mut as_json = false
    for i = 4; i < args.length(); i = i + 1 {
      if args[i] == "--json" {
        as_json = true
      } else {
        fail("Unknown flag for analyze: \{args[i]}")
      }
    }
    let orig_bytes = @fs.read_file_to_bytes(orig_path)
    let orig = @zfp.parse_npy(orig_bytes) catch {
      e => fail(format_zfp_error(e))
    }
    let zfp_bytes = @fs.read_file_to_bytes(zfp_path)
    let (dec, hdr) = decompress_to_npy(zfp_bytes) catch {
      e => fail(format_zfp_error(e))
    }
    if orig.shape != hdr.shape || orig.scalar_type != hdr.scalar_type {
      fail("Metadata mismatch between <orig.npy> and <file.zfp>")
    }
    let report = match (orig.payload, dec.payload) {
      (Float64Data(a), Float64Data(b)) =>
        @zfp.analyze_f64(a, b, hdr.shape, zfp_bytes.length()) catch {
          e => fail(format_zfp_error(e))
        }
      (Float32Data(a), Float32Data(b)) =>
        @zfp.analyze_f32(a, b, hdr.shape, zfp_bytes.length()) catch {
          e => fail(format_zfp_error(e))
        }
      _ =>
        fail(
          "analyze supports Float64 and Float32 fields, got \{format_type(hdr.scalar_type)}",
        )
    }
    if as_json {
      println(report.to_json())
    } else {
      println(
        "analyze dtype=\{format_type(report.scalar_type)} shape=\{format_shape(report.shape)} blocks=\{report.block_count} exact_blocks=\{report.exact_block_count}",
      )
      println(
        "  ratio=\{report.compression_ratio} bpp=\{report.effective_bpp} global_rmse=\{report.global_rmse} max_abs_err=\{report.global_max_abs_error} psnr_db=\{report.global_psnr_db}",
      )
      println(
        "  worst_block=(\{report.worst_block.bx},\{report.worst_block.by},\{report.worst_block.bz},\{report.worst_block.bw}) rmse=\{report.worst_block.rmse} max_err=\{report.worst_block.max_abs_error}",
      )
      println(
        "  percentiles: p50=\{report.p50_block_rmse} p95=\{report.p95_block_rmse} p99=\{report.p99_block_rmse} max=\{report.max_block_rmse}",
      )
    }
    return
  }
  if cmd == "progressive" {
    if args.length() < 4 {
      fail(
        "progressive requires <file.zfp> <out.npy> --ratio <0..1> [--max-planes P]",
      )
    }
    let in_path = args[2]
    let out_path = args[3]
    let mut ratio = 1.0
    let mut max_planes = 64
    let mut i = 4
    while i < args.length() {
      let flag = args[i]
      if flag == "--ratio" || flag == "-r" {
        if i + 1 >= args.length() {
          fail("Missing value after \{flag}")
        }
        ratio = @string.parse_double(args[i + 1])
        i += 2
      } else if flag == "--max-planes" {
        if i + 1 >= args.length() {
          fail("Missing value after \{flag}")
        }
        max_planes = @string.parse_int(args[i + 1])
        i += 2
      } else {
        fail("Unknown flag for progressive: \{flag}")
      }
    }
    let zfp_bytes = @fs.read_file_to_bytes(in_path)
    let hdr = @zfp.inspect_header(zfp_bytes) catch {
      e => fail(format_zfp_error(e))
    }
    let payload = match hdr.scalar_type {
      Float64 => {
        let (vals, _, _) = @zfp.decompress_progressive_f64(
          zfp_bytes,
          budget_ratio=ratio,
          max_planes~,
        ) catch {
          e => fail(format_zfp_error(e))
        }
        @zfp.NpyPayload::Float64Data(vals)
      }
      Float32 => {
        let (vals, _, _) = @zfp.decompress_progressive_f32(
          zfp_bytes,
          budget_ratio=ratio,
          max_planes~,
        ) catch {
          e => fail(format_zfp_error(e))
        }
        @zfp.NpyPayload::Float32Data(vals)
      }
      _ =>
        fail(
          "progressive supports Float64 and Float32 streams, got \{format_type(hdr.scalar_type)}",
        )
    }
    let out_npy : @zfp.NpyArray = {
      scalar_type: hdr.scalar_type,
      shape: hdr.shape,
      payload,
    }
    let out_bytes = @zfp.serialize_npy(out_npy) catch {
      e => fail(format_zfp_error(e))
    }
    @fs.write_bytes_to_file(out_path, out_bytes)
    println(
      "progressive type=\{format_type(hdr.scalar_type)} shape=\{format_shape(hdr.shape)} ratio=\{ratio} max_planes=\{max_planes} out_bytes=\{out_bytes.length()}",
    )
    return
  }
  if cmd == "bundle" {
    if args.length() < 3 {
      fail("bundle requires subcommand: pack | list | unpack")
    }
    let sub = args[2]
    if sub == "pack" {
      if args.length() < 5 {
        fail(
          "bundle pack requires <out.zfpb> <name1=file1.zfp> [name2=file2.zfp ...]",
        )
      }
      let out_path = args[3]
      let entries : Array[(String, Bytes)] = []
      let meta : Array[@zfp.BundleMeta] = []
      let mut i = 4
      while i < args.length() {
        let tok = args[i]
        if tok == "--meta" {
          if i + 1 >= args.length() {
            fail("Missing key=value after --meta")
          }
          let (k, v) = split_first_eq(args[i + 1])
          meta.push({ key: k, value: v, })
          i += 2
        } else {
          let (name, file_path) = split_first_eq(tok)
          let payload = @fs.read_file_to_bytes(file_path)
          entries.push((name, payload))
          i += 1
        }
      }
      if entries.is_empty() {
        fail("bundle pack requires at least one <name=file.zfp> entry")
      }
      let archive = @zfp.pack_bundle(entries, meta~) catch {
        e => fail(format_zfp_error(e))
      }
      @fs.write_bytes_to_file(out_path, archive)
      println(
        "bundle_packed entries=\{entries.length()} meta=\{meta.length()} out_bytes=\{archive.length()}",
      )
      return
    }
    if sub == "list" {
      if args.length() < 4 {
        fail("bundle list requires <in.zfpb>")
      }
      let raw = @fs.read_file_to_bytes(args[3])
      let bundle = @zfp.unpack_bundle(raw) catch {
        e => fail(format_zfp_error(e))
      }
      let infos = @zfp.list_bundle_entries(raw) catch {
        e => fail(format_zfp_error(e))
      }
      println(
        "bundle entries=\{infos.length()} meta=\{bundle.meta.length()} total_bytes=\{raw.length()}",
      )
      for m in bundle.meta {
        println("  meta: \{m.key}=\{m.value}")
      }
      for info in infos {
        let hdr_desc = match info.header {
          Some(h) =>
            "dtype=\{format_type(h.scalar_type)} shape=\{format_shape(h.shape)} mode=\{h.params.mode_kind()}"
          None => "raw-payload"
        }
        println(
          "  entry: name=\{info.name} bytes=\{info.payload_bytes} crc32=\{info.crc32} \{hdr_desc}",
        )
      }
      return
    }
    if sub == "unpack" {
      if args.length() < 6 {
        fail("bundle unpack requires <in.zfpb> <entry_name> <out.zfp>")
      }
      let in_path = args[3]
      let entry_name = args[4]
      let out_path = args[5]
      let raw = @fs.read_file_to_bytes(in_path)
      let entry = @zfp.extract_bundle_entry(raw, entry_name) catch {
        e => fail(format_zfp_error(e))
      }
      @fs.write_bytes_to_file(out_path, entry.payload)
      println(
        "bundle_unpacked entry=\{entry.name} bytes=\{entry.payload.length()} crc32=\{entry.crc32}",
      )
      return
    }
    fail("Unknown bundle subcommand: \{sub}")
  }
  fail("Unknown command: \{cmd}")
}

///|
fn main {
  let args = @env.args()
  run_cli(args) catch {
    e => {
      println("ERROR: \{e}")
      @env.exit(1)
    }
  }
}
