///|
/// Coefficient ordering permutation tables matching `LLNL/zfp/src/template/codec1..4.c`.
pub let perm_1 : Array[Int32] = [0, 1, 2, 3]

///|
pub let perm_2 : Array[Int32] = [
  0, 1, 4, 5, 2, 8, 6, 9, 3, 12, 10, 7, 13, 11, 14, 15,
]

///|
pub let perm_3 : Array[Int32] = [
  0, 1, 4, 16, 20, 17, 5, 2, 8, 32, 21, 6, 18, 24, 9, 33, 36, 3, 12, 48, 22, 25,
  37, 40, 34, 10, 7, 19, 28, 13, 49, 52, 41, 38, 26, 23, 29, 53, 11, 35, 44, 14,
  50, 56, 42, 27, 39, 45, 30, 54, 57, 60, 51, 15, 43, 46, 58, 61, 55, 31, 62, 59,
  47, 63,
]

///|
pub let perm_4 : Array[Int32] = [
  0, 1, 4, 16, 64, 5, 80, 17, 68, 65, 20, 2, 8, 32, 128, 84, 81, 69, 21, 6, 18, 66,
  24, 72, 9, 96, 33, 36, 129, 132, 144, 3, 12, 48, 192, 85, 82, 70, 22, 73, 25, 88,
  37, 100, 97, 148, 145, 133, 10, 160, 34, 136, 130, 40, 7, 19, 67, 28, 76, 13, 112,
  49, 52, 193, 196, 208, 86, 89, 101, 149, 161, 137, 41, 134, 38, 164, 26, 152, 146,
  104, 98, 74, 83, 71, 23, 77, 29, 92, 53, 116, 113, 212, 209, 197, 11, 35, 131,
  44, 140, 14, 176, 50, 56, 194, 200, 224, 90, 165, 102, 153, 150, 105, 168, 162,
  138, 42, 87, 93, 117, 213, 27, 75, 99, 39, 135, 147, 108, 45, 141, 156, 30, 78,
  177, 180, 54, 114, 120, 57, 198, 210, 216, 201, 225, 228, 15, 240, 51, 204, 195,
  60, 169, 166, 154, 106, 91, 103, 151, 109, 157, 94, 181, 118, 121, 214, 217, 229,
  163, 139, 43, 142, 46, 172, 58, 184, 178, 232, 226, 202, 241, 205, 61, 199, 55,
  244, 31, 220, 211, 124, 115, 79, 170, 167, 155, 107, 158, 110, 173, 122, 185, 182,
  233, 230, 218, 95, 245, 119, 221, 215, 125, 242, 206, 62, 203, 59, 248, 47, 236,
  227, 188, 179, 143, 171, 174, 186, 234, 246, 222, 126, 219, 123, 249, 111, 237,
  231, 189, 183, 159, 252, 243, 207, 63, 175, 250, 187, 238, 235, 190, 253, 247,
  223, 127, 254, 251, 239, 191, 255,
]

///|
pub fn perm_for_dims(dims : Int32) -> Array[Int32] {
  match dims {
    1 => perm_1
    2 => perm_2
    3 => perm_3
    _ => perm_4
  }
}

///|
pub const NBMASK32 : UInt32 = 0xAAAAAAAAU

///|
pub const NBMASK64 : UInt64 = 0xAAAAAAAAAAAAAAAAUL

///|
/// Maps two's complement 32-bit signed integer to negabinary `UInt`.
pub fn int2uint32(x : Int32) -> UInt32 {
  (x.reinterpret_as_uint() + NBMASK32) ^ NBMASK32
}

///|
/// Maps negabinary `UInt` back to two's complement 32-bit signed integer.
pub fn uint2int32(x : UInt32) -> Int32 {
  ((x ^ NBMASK32) - NBMASK32).reinterpret_as_int()
}

///|
/// Maps two's complement 64-bit signed integer to negabinary `UInt64`.
pub fn int2uint64(x : Int64) -> UInt64 {
  (x.reinterpret_as_uint64() + NBMASK64) ^ NBMASK64
}

///|
/// Maps negabinary `UInt64` back to two's complement 64-bit signed integer.
pub fn uint2int64(x : UInt64) -> Int64 {
  ((x ^ NBMASK64) - NBMASK64).reinterpret_as_int64()
}

///|
/// Arithmetic right shift for signed 32-bit `Int` (`x >> n`).
fn ashr32(x : Int32, n : Int32) -> Int32 {
  x >> n
}

///|
/// Arithmetic right shift for signed 64-bit `Int64` (`x >> n`).
fn ashr64(x : Int64, n : Int32) -> Int64 {
  x >> n
}

///|
fn fwd_lift_i32(p : Array[Int32], offset : Int32, s : Int32) -> Unit {
  let mut x = p[offset]
  let mut y = p[offset + s]
  let mut z = p[offset + 2 * s]
  let mut w = p[offset + 3 * s]
  x += w
  x = ashr32(x, 1)
  w -= x
  z += y
  z = ashr32(z, 1)
  y -= z
  x += z
  x = ashr32(x, 1)
  z -= x
  w += y
  w = ashr32(w, 1)
  y -= w
  w += ashr32(y, 1)
  y -= ashr32(w, 1)
  p[offset] = x
  p[offset + s] = y
  p[offset + 2 * s] = z
  p[offset + 3 * s] = w
}

///|
fn inv_lift_i32(p : Array[Int32], offset : Int32, s : Int32) -> Unit {
  let mut x = p[offset].reinterpret_as_uint()
  let mut y = p[offset + s].reinterpret_as_uint()
  let mut z = p[offset + 2 * s].reinterpret_as_uint()
  let mut w = p[offset + 3 * s].reinterpret_as_uint()
  y = y + (w.reinterpret_as_int() >> 1).reinterpret_as_uint()
  w = w - (y.reinterpret_as_int() >> 1).reinterpret_as_uint()
  y += w
  w = w << 1
  w -= y
  z += x
  x = x << 1
  x -= z
  y += z
  z = z << 1
  z -= y
  w += x
  x = x << 1
  x -= w
  p[offset] = x.reinterpret_as_int()
  p[offset + s] = y.reinterpret_as_int()
  p[offset + 2 * s] = z.reinterpret_as_int()
  p[offset + 3 * s] = w.reinterpret_as_int()
}

///|
fn rev_fwd_lift_i32(p : Array[Int32], offset : Int32, s : Int32) -> Unit {
  let mut x = p[offset].reinterpret_as_uint()
  let mut y = p[offset + s].reinterpret_as_uint()
  let mut z = p[offset + 2 * s].reinterpret_as_uint()
  let mut w = p[offset + 3 * s].reinterpret_as_uint()
  w -= z
  z -= y
  y -= x
  w -= z
  z -= y
  w -= z
  p[offset] = x.reinterpret_as_int()
  p[offset + s] = y.reinterpret_as_int()
  p[offset + 2 * s] = z.reinterpret_as_int()
  p[offset + 3 * s] = w.reinterpret_as_int()
  ignore(x)
  x = 0U
}

///|
fn rev_inv_lift_i32(p : Array[Int32], offset : Int32, s : Int32) -> Unit {
  let x = p[offset].reinterpret_as_uint()
  let mut y = p[offset + s].reinterpret_as_uint()
  let mut z = p[offset + 2 * s].reinterpret_as_uint()
  let mut w = p[offset + 3 * s].reinterpret_as_uint()
  w += z
  z += y
  w += z
  y += x
  z += y
  w += z
  p[offset] = x.reinterpret_as_int()
  p[offset + s] = y.reinterpret_as_int()
  p[offset + 2 * s] = z.reinterpret_as_int()
  p[offset + 3 * s] = w.reinterpret_as_int()
}

///|
fn fwd_lift_i64(p : Array[Int64], offset : Int32, s : Int32) -> Unit {
  let mut x = p[offset]
  let mut y = p[offset + s]
  let mut z = p[offset + 2 * s]
  let mut w = p[offset + 3 * s]
  x += w
  x = ashr64(x, 1)
  w -= x
  z += y
  z = ashr64(z, 1)
  y -= z
  x += z
  x = ashr64(x, 1)
  z -= x
  w += y
  w = ashr64(w, 1)
  y -= w
  w += ashr64(y, 1)
  y -= ashr64(w, 1)
  p[offset] = x
  p[offset + s] = y
  p[offset + 2 * s] = z
  p[offset + 3 * s] = w
}

///|
fn inv_lift_i64(p : Array[Int64], offset : Int32, s : Int32) -> Unit {
  let mut x = p[offset].reinterpret_as_uint64()
  let mut y = p[offset + s].reinterpret_as_uint64()
  let mut z = p[offset + 2 * s].reinterpret_as_uint64()
  let mut w = p[offset + 3 * s].reinterpret_as_uint64()
  y = y + (w.reinterpret_as_int64() >> 1).reinterpret_as_uint64()
  w = w - (y.reinterpret_as_int64() >> 1).reinterpret_as_uint64()
  y += w
  w = w << 1
  w -= y
  z += x
  x = x << 1
  x -= z
  y += z
  z = z << 1
  z -= y
  w += x
  x = x << 1
  x -= w
  p[offset] = x.reinterpret_as_int64()
  p[offset + s] = y.reinterpret_as_int64()
  p[offset + 2 * s] = z.reinterpret_as_int64()
  p[offset + 3 * s] = w.reinterpret_as_int64()
}

///|
fn rev_fwd_lift_i64(p : Array[Int64], offset : Int32, s : Int32) -> Unit {
  let x = p[offset].reinterpret_as_uint64()
  let mut y = p[offset + s].reinterpret_as_uint64()
  let mut z = p[offset + 2 * s].reinterpret_as_uint64()
  let mut w = p[offset + 3 * s].reinterpret_as_uint64()
  w -= z
  z -= y
  y -= x
  w -= z
  z -= y
  w -= z
  p[offset] = x.reinterpret_as_int64()
  p[offset + s] = y.reinterpret_as_int64()
  p[offset + 2 * s] = z.reinterpret_as_int64()
  p[offset + 3 * s] = w.reinterpret_as_int64()
}

///|
fn rev_inv_lift_i64(p : Array[Int64], offset : Int32, s : Int32) -> Unit {
  let x = p[offset].reinterpret_as_uint64()
  let mut y = p[offset + s].reinterpret_as_uint64()
  let mut z = p[offset + 2 * s].reinterpret_as_uint64()
  let mut w = p[offset + 3 * s].reinterpret_as_uint64()
  w += z
  z += y
  w += z
  y += x
  z += y
  w += z
  p[offset] = x.reinterpret_as_int64()
  p[offset + s] = y.reinterpret_as_int64()
  p[offset + 2 * s] = z.reinterpret_as_int64()
  p[offset + 3 * s] = w.reinterpret_as_int64()
}

///|
pub fn fwd_xform_i32(p : Array[Int32], dims : Int32) -> Unit {
  match dims {
    1 => fwd_lift_i32(p, 0, 1)
    2 => {
      for y = 0; y < 4; y = y + 1 {
        fwd_lift_i32(p, 4 * y, 1)
      }
      for x = 0; x < 4; x = x + 1 {
        fwd_lift_i32(p, x, 4)
      }
    }
    3 => {
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          fwd_lift_i32(p, 4 * y + 16 * z, 1)
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for z = 0; z < 4; z = z + 1 {
          fwd_lift_i32(p, 16 * z + x, 4)
        }
      }
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          fwd_lift_i32(p, x + 4 * y, 16)
        }
      }
    }
    _ => {
      for w = 0; w < 4; w = w + 1 {
        for z = 0; z < 4; z = z + 1 {
          for y = 0; y < 4; y = y + 1 {
            fwd_lift_i32(p, 4 * y + 16 * z + 64 * w, 1)
          }
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for w = 0; w < 4; w = w + 1 {
          for z = 0; z < 4; z = z + 1 {
            fwd_lift_i32(p, 16 * z + 64 * w + x, 4)
          }
        }
      }
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          for w = 0; w < 4; w = w + 1 {
            fwd_lift_i32(p, 64 * w + x + 4 * y, 16)
          }
        }
      }
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          for x = 0; x < 4; x = x + 1 {
            fwd_lift_i32(p, x + 4 * y + 16 * z, 64)
          }
        }
      }
    }
  }
}

///|
pub fn inv_xform_i32(p : Array[Int32], dims : Int32) -> Unit {
  match dims {
    1 => inv_lift_i32(p, 0, 1)
    2 => {
      for x = 0; x < 4; x = x + 1 {
        inv_lift_i32(p, x, 4)
      }
      for y = 0; y < 4; y = y + 1 {
        inv_lift_i32(p, 4 * y, 1)
      }
    }
    3 => {
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          inv_lift_i32(p, x + 4 * y, 16)
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for z = 0; z < 4; z = z + 1 {
          inv_lift_i32(p, 16 * z + x, 4)
        }
      }
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          inv_lift_i32(p, 4 * y + 16 * z, 1)
        }
      }
    }
    _ => {
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          for x = 0; x < 4; x = x + 1 {
            inv_lift_i32(p, x + 4 * y + 16 * z, 64)
          }
        }
      }
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          for w = 0; w < 4; w = w + 1 {
            inv_lift_i32(p, 64 * w + x + 4 * y, 16)
          }
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for w = 0; w < 4; w = w + 1 {
          for z = 0; z < 4; z = z + 1 {
            inv_lift_i32(p, 16 * z + 64 * w + x, 4)
          }
        }
      }
      for w = 0; w < 4; w = w + 1 {
        for z = 0; z < 4; z = z + 1 {
          for y = 0; y < 4; y = y + 1 {
            inv_lift_i32(p, 4 * y + 16 * z + 64 * w, 1)
          }
        }
      }
    }
  }
}

///|
pub fn rev_fwd_xform_i32(p : Array[Int32], dims : Int32) -> Unit {
  match dims {
    1 => rev_fwd_lift_i32(p, 0, 1)
    2 => {
      for y = 0; y < 4; y = y + 1 {
        rev_fwd_lift_i32(p, 4 * y, 1)
      }
      for x = 0; x < 4; x = x + 1 {
        rev_fwd_lift_i32(p, x, 4)
      }
    }
    3 => {
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          rev_fwd_lift_i32(p, 4 * y + 16 * z, 1)
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for z = 0; z < 4; z = z + 1 {
          rev_fwd_lift_i32(p, 16 * z + x, 4)
        }
      }
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          rev_fwd_lift_i32(p, x + 4 * y, 16)
        }
      }
    }
    _ => {
      for w = 0; w < 4; w = w + 1 {
        for z = 0; z < 4; z = z + 1 {
          for y = 0; y < 4; y = y + 1 {
            rev_fwd_lift_i32(p, 4 * y + 16 * z + 64 * w, 1)
          }
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for w = 0; w < 4; w = w + 1 {
          for z = 0; z < 4; z = z + 1 {
            rev_fwd_lift_i32(p, 16 * z + 64 * w + x, 4)
          }
        }
      }
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          for w = 0; w < 4; w = w + 1 {
            rev_fwd_lift_i32(p, 64 * w + x + 4 * y, 16)
          }
        }
      }
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          for x = 0; x < 4; x = x + 1 {
            rev_fwd_lift_i32(p, x + 4 * y + 16 * z, 64)
          }
        }
      }
    }
  }
}

///|
pub fn rev_inv_xform_i32(p : Array[Int32], dims : Int32) -> Unit {
  match dims {
    1 => rev_inv_lift_i32(p, 0, 1)
    2 => {
      for x = 0; x < 4; x = x + 1 {
        rev_inv_lift_i32(p, x, 4)
      }
      for y = 0; y < 4; y = y + 1 {
        rev_inv_lift_i32(p, 4 * y, 1)
      }
    }
    3 => {
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          rev_inv_lift_i32(p, x + 4 * y, 16)
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for z = 0; z < 4; z = z + 1 {
          rev_inv_lift_i32(p, 16 * z + x, 4)
        }
      }
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          rev_inv_lift_i32(p, 4 * y + 16 * z, 1)
        }
      }
    }
    _ => {
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          for x = 0; x < 4; x = x + 1 {
            rev_inv_lift_i32(p, x + 4 * y + 16 * z, 64)
          }
        }
      }
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          for w = 0; w < 4; w = w + 1 {
            rev_inv_lift_i32(p, 64 * w + x + 4 * y, 16)
          }
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for w = 0; w < 4; w = w + 1 {
          for z = 0; z < 4; z = z + 1 {
            rev_inv_lift_i32(p, 16 * z + 64 * w + x, 4)
          }
        }
      }
      for w = 0; w < 4; w = w + 1 {
        for z = 0; z < 4; z = z + 1 {
          for y = 0; y < 4; y = y + 1 {
            rev_inv_lift_i32(p, 4 * y + 16 * z + 64 * w, 1)
          }
        }
      }
    }
  }
}

///|
pub fn fwd_xform_i64(p : Array[Int64], dims : Int32) -> Unit {
  match dims {
    1 => fwd_lift_i64(p, 0, 1)
    2 => {
      for y = 0; y < 4; y = y + 1 {
        fwd_lift_i64(p, 4 * y, 1)
      }
      for x = 0; x < 4; x = x + 1 {
        fwd_lift_i64(p, x, 4)
      }
    }
    3 => {
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          fwd_lift_i64(p, 4 * y + 16 * z, 1)
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for z = 0; z < 4; z = z + 1 {
          fwd_lift_i64(p, 16 * z + x, 4)
        }
      }
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          fwd_lift_i64(p, x + 4 * y, 16)
        }
      }
    }
    _ => {
      for w = 0; w < 4; w = w + 1 {
        for z = 0; z < 4; z = z + 1 {
          for y = 0; y < 4; y = y + 1 {
            fwd_lift_i64(p, 4 * y + 16 * z + 64 * w, 1)
          }
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for w = 0; w < 4; w = w + 1 {
          for z = 0; z < 4; z = z + 1 {
            fwd_lift_i64(p, 16 * z + 64 * w + x, 4)
          }
        }
      }
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          for w = 0; w < 4; w = w + 1 {
            fwd_lift_i64(p, 64 * w + x + 4 * y, 16)
          }
        }
      }
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          for x = 0; x < 4; x = x + 1 {
            fwd_lift_i64(p, x + 4 * y + 16 * z, 64)
          }
        }
      }
    }
  }
}

///|
pub fn inv_xform_i64(p : Array[Int64], dims : Int32) -> Unit {
  match dims {
    1 => inv_lift_i64(p, 0, 1)
    2 => {
      for x = 0; x < 4; x = x + 1 {
        inv_lift_i64(p, x, 4)
      }
      for y = 0; y < 4; y = y + 1 {
        inv_lift_i64(p, 4 * y, 1)
      }
    }
    3 => {
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          inv_lift_i64(p, x + 4 * y, 16)
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for z = 0; z < 4; z = z + 1 {
          inv_lift_i64(p, 16 * z + x, 4)
        }
      }
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          inv_lift_i64(p, 4 * y + 16 * z, 1)
        }
      }
    }
    _ => {
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          for x = 0; x < 4; x = x + 1 {
            inv_lift_i64(p, x + 4 * y + 16 * z, 64)
          }
        }
      }
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          for w = 0; w < 4; w = w + 1 {
            inv_lift_i64(p, 64 * w + x + 4 * y, 16)
          }
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for w = 0; w < 4; w = w + 1 {
          for z = 0; z < 4; z = z + 1 {
            inv_lift_i64(p, 16 * z + 64 * w + x, 4)
          }
        }
      }
      for w = 0; w < 4; w = w + 1 {
        for z = 0; z < 4; z = z + 1 {
          for y = 0; y < 4; y = y + 1 {
            inv_lift_i64(p, 4 * y + 16 * z + 64 * w, 1)
          }
        }
      }
    }
  }
}

///|
pub fn rev_fwd_xform_i64(p : Array[Int64], dims : Int32) -> Unit {
  match dims {
    1 => rev_fwd_lift_i64(p, 0, 1)
    2 => {
      for y = 0; y < 4; y = y + 1 {
        rev_fwd_lift_i64(p, 4 * y, 1)
      }
      for x = 0; x < 4; x = x + 1 {
        rev_fwd_lift_i64(p, x, 4)
      }
    }
    3 => {
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          rev_fwd_lift_i64(p, 4 * y + 16 * z, 1)
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for z = 0; z < 4; z = z + 1 {
          rev_fwd_lift_i64(p, 16 * z + x, 4)
        }
      }
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          rev_fwd_lift_i64(p, x + 4 * y, 16)
        }
      }
    }
    _ => {
      for w = 0; w < 4; w = w + 1 {
        for z = 0; z < 4; z = z + 1 {
          for y = 0; y < 4; y = y + 1 {
            rev_fwd_lift_i64(p, 4 * y + 16 * z + 64 * w, 1)
          }
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for w = 0; w < 4; w = w + 1 {
          for z = 0; z < 4; z = z + 1 {
            rev_fwd_lift_i64(p, 16 * z + 64 * w + x, 4)
          }
        }
      }
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          for w = 0; w < 4; w = w + 1 {
            rev_fwd_lift_i64(p, 64 * w + x + 4 * y, 16)
          }
        }
      }
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          for x = 0; x < 4; x = x + 1 {
            rev_fwd_lift_i64(p, x + 4 * y + 16 * z, 64)
          }
        }
      }
    }
  }
}

///|
pub fn rev_inv_xform_i64(p : Array[Int64], dims : Int32) -> Unit {
  match dims {
    1 => rev_inv_lift_i64(p, 0, 1)
    2 => {
      for x = 0; x < 4; x = x + 1 {
        rev_inv_lift_i64(p, x, 4)
      }
      for y = 0; y < 4; y = y + 1 {
        rev_inv_lift_i64(p, 4 * y, 1)
      }
    }
    3 => {
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          rev_inv_lift_i64(p, x + 4 * y, 16)
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for z = 0; z < 4; z = z + 1 {
          rev_inv_lift_i64(p, 16 * z + x, 4)
        }
      }
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          rev_inv_lift_i64(p, 4 * y + 16 * z, 1)
        }
      }
    }
    _ => {
      for z = 0; z < 4; z = z + 1 {
        for y = 0; y < 4; y = y + 1 {
          for x = 0; x < 4; x = x + 1 {
            rev_inv_lift_i64(p, x + 4 * y + 16 * z, 64)
          }
        }
      }
      for y = 0; y < 4; y = y + 1 {
        for x = 0; x < 4; x = x + 1 {
          for w = 0; w < 4; w = w + 1 {
            rev_inv_lift_i64(p, 64 * w + x + 4 * y, 16)
          }
        }
      }
      for x = 0; x < 4; x = x + 1 {
        for w = 0; w < 4; w = w + 1 {
          for z = 0; z < 4; z = z + 1 {
            rev_inv_lift_i64(p, 16 * z + 64 * w + x, 4)
          }
        }
      }
      for w = 0; w < 4; w = w + 1 {
        for z = 0; z < 4; z = z + 1 {
          for y = 0; y < 4; y = y + 1 {
            rev_inv_lift_i64(p, 4 * y + 16 * z + 64 * w, 1)
          }
        }
      }
    }
  }
}
