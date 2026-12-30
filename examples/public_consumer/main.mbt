///|
fn main {
  try {
    let shape = @zfp.ZfpShape::Dim2(5, 9)
    let data = Array::makei(45, fn(i) { i.to_double() * 0.25 - 4.0 })
    let encoded = @zfp.compress_f64(data, shape, @zfp.ZfpMode::Reversible)
    let (decoded, _, _) = @zfp.decompress_f64(encoded)
    let mut max_err = 0.0
    for i = 0; i < data.length(); i = i + 1 {
      let err = (data[i] - decoded[i]).abs()
      if err > max_err {
        max_err = err
      }
    }
    if max_err != 0.0 {
      abort("Expected bit-exact Reversible roundtrip")
    }
    println(
      "ZFP_PUBLIC_CONSUMER_OK bytes=\{encoded.length()} elems=\{decoded.length()} max_err=\{max_err}",
    )
  } catch {
    _ => abort("ZFP consumer error")
  }
}
