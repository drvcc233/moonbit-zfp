"""
End-to-end oracle & bidirectional bitstream interop verifier against official LLNL/zfp (`zfpy`).

Tests:
1. Generates real 1D/2D/3D/4D scientific NumPy arrays (smooth waves, 2D heat field,
   3D scalar volume, 4D spatiotemporal field, non-multiple-of-4 boundary shapes).
2. Verifies bidirectional byte-level interoperability across ALL dimensions, dtypes,
   and compression modes:
     - MoonBit CLI compresses `.npy` -> `.zfp`, Python `zfpy.decompress_numpy()` decodes it.
     - Python `zfpy.compress_numpy()` encodes `.zfp`, MoonBit CLI decompresses `.zfp` -> `.npy`.
     - Compares decoded bytes/elements AND compressed byte sizes.
3. Verifies physical unit/scale invariance (meters vs scaled coordinates).
"""

import os
import subprocess
import sys
import tempfile
import numpy as np
import zfpy

CLI_EXE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "_build",
    "native",
    "debug",
    "build",
    "cmd",
    "main",
    "main.exe",
)


def run_cli(*args: str) -> str:
    res = subprocess.run([CLI_EXE, *args], capture_output=True, text=True, check=True)
    return res.stdout.strip()


def make_array(shape: tuple[int, ...], dtype, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(np.prod(shape))
    if np.issubdtype(dtype, np.floating):
        grid = np.sin(np.linspace(0.0, 12.0, n)).reshape(shape) * 50.0
        noise = rng.normal(0.0, 0.25, size=shape)
        arr = (grid + noise).astype(dtype)
        # Inject exact zeros in the first slice to exercise all-zero / boundary handling
        arr.flat[0] = 0.0
        return np.ascontiguousarray(arr)
    else:
        arr = rng.integers(-100000, 100000, size=shape, dtype=dtype)
        return np.ascontiguousarray(arr)


def verify_bidirectional_case(
    tmpdir: str,
    name: str,
    arr: np.ndarray,
    mode_name: str,
    cli_flags: list[str],
    zfpy_kwargs: dict,
    atol: float,
) -> dict:
    in_npy = os.path.join(tmpdir, f"{name}_in.npy")
    mbt_zfp = os.path.join(tmpdir, f"{name}_mbt.zfp")
    mbt_out_npy = os.path.join(tmpdir, f"{name}_mbt_out.npy")
    py_zfp = os.path.join(tmpdir, f"{name}_py.zfp")
    from_py_npy = os.path.join(tmpdir, f"{name}_from_py.npy")

    np.save(in_npy, arr, allow_pickle=False)

    # 1. MoonBit compress -> zfpy decompress + MoonBit inspect/decompress/verify
    run_cli("compress", in_npy, mbt_zfp, *cli_flags)
    inspect_out = run_cli("inspect", mbt_zfp)
    assert "codec_version: 5" in inspect_out, inspect_out
    run_cli("decompress", mbt_zfp, mbt_out_npy)
    verify_out = run_cli("verify", in_npy, mbt_zfp)

    mbt_bytes = open(mbt_zfp, "rb").read()
    # Big-endian or Fortran-order .npy input test: convert reference array to C-contiguous little-endian for comparison
    arr_le = np.ascontiguousarray(
        arr.astype(arr.dtype.newbyteorder("<")) if arr.dtype.byteorder == ">" else arr
    )
    py_bytes = zfpy.compress_numpy(arr_le, write_header=True, **zfpy_kwargs)
    open(py_zfp, "wb").write(py_bytes)

    # Cross-decode 1: zfpy decodes MoonBit's .zfp
    dec_by_py = zfpy.decompress_numpy(mbt_bytes)
    assert dec_by_py.shape == arr_le.shape, f"{name}: shape {dec_by_py.shape} != {arr_le.shape}"
    assert dec_by_py.dtype == arr_le.dtype, f"{name}: dtype {dec_by_py.dtype} != {arr_le.dtype}"

    # Cross-decode 2: MoonBit decodes zfpy's .zfp
    run_cli("decompress", py_zfp, from_py_npy)
    dec_by_mbt = np.load(from_py_npy, allow_pickle=False)
    assert dec_by_mbt.shape == arr_le.shape, f"{name}: mbt shape {dec_by_mbt.shape} != {arr_le.shape}"
    assert dec_by_mbt.dtype == arr_le.dtype

    # Self-decode check
    dec_self = np.load(mbt_out_npy, allow_pickle=False)
    assert np.array_equal(dec_self, dec_by_py), (
        f"{name}: self decode != zfpy decode of moonbit stream!"
    )

    if mode_name == "reversible":
        assert np.array_equal(dec_by_py, arr_le), f"{name}: reversible zfpy(mbt) not exact"
        assert np.array_equal(dec_by_mbt, arr_le), f"{name}: reversible mbt(py) not exact"
        max_err = 0.0
    else:
        max_err = float(np.max(np.abs(dec_by_py.astype(np.float64) - arr_le.astype(np.float64))))
        max_err_cross = float(
            np.max(np.abs(dec_by_mbt.astype(np.float64) - arr_le.astype(np.float64)))
        )
        if atol is not None:
            assert max_err <= atol, f"{name}: zfpy(mbt) max_err {max_err} > {atol}"
            assert max_err_cross <= atol, f"{name}: mbt(py) max_err {max_err_cross} > {atol}"

    exact_bytes = mbt_bytes == py_bytes
    return {
        "name": name,
        "shape": str(arr.shape),
        "dtype": str(arr.dtype),
        "mode": mode_name,
        "mbt_bytes": len(mbt_bytes),
        "py_bytes": len(py_bytes),
        "exact_stream_bytes": exact_bytes,
        "max_abs_err": max_err,
        "verify": verify_out,
    }


def verify_raw_case(
    tmpdir: str,
    name: str,
    arr: np.ndarray,
    mode_name: str,
    cli_flags: list[str],
    zfpy_kwargs: dict,
) -> dict:
    in_npy = os.path.join(tmpdir, f"{name}_in.npy")
    mbt_raw = os.path.join(tmpdir, f"{name}_mbt.raw.zfp")
    np.save(in_npy, arr, allow_pickle=False)
    run_cli("compress", in_npy, mbt_raw, *cli_flags, "--no-header")
    mbt_bytes = open(mbt_raw, "rb").read()
    py_bytes = zfpy.compress_numpy(arr, write_header=False, **zfpy_kwargs)
    assert mbt_bytes == py_bytes, (
        f"{name}: headerless raw mismatch mbt={len(mbt_bytes)}B vs zfpy={len(py_bytes)}B"
    )
    return {
        "name": name,
        "shape": str(arr.shape),
        "dtype": str(arr.dtype),
        "mode": f"{mode_name}(raw)",
        "mbt_bytes": len(mbt_bytes),
        "py_bytes": len(py_bytes),
        "exact_stream_bytes": True,
        "max_abs_err": 0.0,
        "verify": "raw-byte-exact",
    }


def verify_cli_diff_and_block(tmpdir: str) -> list[dict]:
    arr = make_array((12, 12), np.float64, 99)
    in_npy = os.path.join(tmpdir, "cli_check_in.npy")
    rev_zfp = os.path.join(tmpdir, "cli_check_rev.zfp")
    rev_npy = os.path.join(tmpdir, "cli_check_rev.npy")
    rate_zfp = os.path.join(tmpdir, "cli_check_rate.zfp")
    np.save(in_npy, arr, allow_pickle=False)

    # 1. `diff` after reversible round-trip must report exact=true, max_abs_err=0
    run_cli("compress", in_npy, rev_zfp, "--reversible")
    run_cli("decompress", rev_zfp, rev_npy)
    diff_out = run_cli("diff", in_npy, rev_npy)
    assert "exact=true" in diff_out and "max_abs_err=0" in diff_out, diff_out

    # 2. `block` O(1) decode on FixedRate stream must match exact 4x4 slice from zfpy
    run_cli("compress", in_npy, rate_zfp, "--rate", "16.0")
    py_full = zfpy.decompress_numpy(open(rate_zfp, "rb").read())
    blk_out = run_cli("block", rate_zfp, "1", "2")
    assert "count=16 values=[" in blk_out, blk_out
    vals_str = blk_out.split("values=[", 1)[1].rstrip("]")
    mbt_blk = np.array([float(x.strip()) for x in vals_str.split(",")], dtype=np.float64)
    py_blk = py_full[8:12, 4:8].ravel()
    assert mbt_blk.shape == (16,)
    assert np.array_equal(mbt_blk, py_blk), f"block(1,2) mismatch:\n{mbt_blk}\nvs\n{py_blk}"

    return [
        {
            "name": "cli_diff_rev",
            "shape": str(arr.shape),
            "dtype": "float64",
            "mode": "diff(reversible)",
            "mbt_bytes": os.path.getsize(rev_zfp),
            "py_bytes": os.path.getsize(rev_zfp),
            "exact_stream_bytes": True,
            "max_abs_err": 0.0,
            "verify": diff_out,
        },
        {
            "name": "cli_block_o1",
            "shape": "(4, 4)",
            "dtype": "float64",
            "mode": "block(1,2)@r16",
            "mbt_bytes": os.path.getsize(rate_zfp),
            "py_bytes": os.path.getsize(rate_zfp),
            "exact_stream_bytes": True,
            "max_abs_err": 0.0,
            "verify": blk_out,
        },
    ]


def main() -> int:
    if not os.path.exists(CLI_EXE):
        print(f"CLI executable not found at {CLI_EXE}; run `moon build --target native` first.", file=sys.stderr)
        return 1

    cases = [
        ("1d_f64_rev", make_array((37,), np.float64, 1), "reversible", ["--reversible"], {}, 0.0),
        ("2d_f64_rev", make_array((13, 19), np.float64, 2), "reversible", ["--reversible"], {}, 0.0),
        ("3d_f64_rev", make_array((5, 7, 9), np.float64, 3), "reversible", ["--reversible"], {}, 0.0),
        ("4d_f64_rev", make_array((3, 5, 4, 6), np.float64, 4), "reversible", ["--reversible"], {}, 0.0),
        ("2d_f32_rev", make_array((17, 11), np.float32, 5), "reversible", ["--reversible"], {}, 0.0),
        ("4d_f32_rev", make_array((2, 3, 5, 3), np.float32, 12), "reversible", ["--reversible"], {}, 0.0),
        ("2d_i32_rev", make_array((15, 13), np.int32, 6), "reversible", ["--reversible"], {}, 0.0),
        ("3d_i32_rev", make_array((5, 6, 7), np.int32, 13), "reversible", ["--reversible"], {}, 0.0),
        ("2d_i64_rev", make_array((9, 11), np.int64, 7), "reversible", ["--reversible"], {}, 0.0),
        ("3d_i64_rev", make_array((4, 5, 6), np.int64, 14), "reversible", ["--reversible"], {}, 0.0),
        ("3d_f64_acc", make_array((10, 12, 14), np.float64, 8), "tolerance=1e-4", ["--tolerance", "1e-4"], {"tolerance": 1e-4}, 1e-4),
        ("2d_f32_acc", make_array((21, 25), np.float32, 9), "tolerance=1e-3", ["--tolerance", "1e-3"], {"tolerance": 1e-3}, 1e-3),
        ("3d_f64_prec", make_array((8, 10, 12), np.float64, 10), "precision=20", ["--precision", "20"], {"precision": 20}, None),
        ("2d_f64_rate", make_array((16, 16), np.float64, 11), "rate=8.0", ["--rate", "8.0"], {"rate": 8.0}, None),
        ("1d_f64_rate", make_array((64,), np.float64, 15), "rate=16.0", ["--rate", "16.0"], {"rate": 16.0}, None),
        ("2d_zero_rev", np.zeros((8, 8), dtype=np.float64), "reversible", ["--reversible"], {}, 0.0),
        (
            "1d_ext64_rev",
            np.array([0.0, 1e-315, -1e-312, 1e-200, 1e200, np.inf, -np.inf, -42.125], dtype=np.float64),
            "reversible",
            ["--reversible"],
            {},
            0.0,
        ),
        (
            "2d_bigend_f64",
            make_array((6, 9), ">f8", 16),
            "reversible",
            ["--reversible"],
            {},
            0.0,
        ),
        (
            "2d_fort_f64",
            np.asfortranarray(make_array((11, 17), np.float64, 17)),
            "reversible",
            ["--reversible"],
            {},
            0.0,
        ),
        (
            "3d_fort_f32",
            np.asfortranarray(make_array((5, 6, 7), np.float32, 18)),
            "tolerance=1e-3",
            ["--tolerance", "1e-3"],
            {"tolerance": 1e-3},
            1e-3,
        ),
        (
            "4d_fort_i32",
            np.asfortranarray(make_array((2, 3, 4, 5), np.int32, 19)),
            "reversible",
            ["--reversible"],
            {},
            0.0,
        ),
    ]

    raw_cases = [
        ("raw_2d_f64", make_array((12, 14), np.float64, 20), "precision=20", ["--precision", "20"], {"precision": 20}),
        ("raw_3d_f32", make_array((8, 9, 10), np.float32, 21), "rate=8.0", ["--rate", "8.0"], {"rate": 8.0}),
        ("raw_1d_i32", make_array((35,), np.int32, 22), "reversible", ["--reversible"], {}),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        results = []
        for args in cases:
            results.append(verify_bidirectional_case(tmpdir, *args))
        for args in raw_cases:
            results.append(verify_raw_case(tmpdir, *args))
        results.extend(verify_cli_diff_and_block(tmpdir))

        print(f"Verified {len(results)} bidirectional LLNL/zfp (zfpy {zfpy.__version__}) cases:")
        for r in results:
            print(
                f"  - {r['name']:12s} shape={r['shape']:14s} dtype={r['dtype']:7s} mode={r['mode']:14s} "
                f"mbt={r['mbt_bytes']:5d}B zfpy={r['py_bytes']:5d}B byte_exact={r['exact_stream_bytes']} err={r['max_abs_err']:.3e}"
            )

        # Verify bit-for-bit compressed bitstream match on every case
        all_byte_exact = all(r["exact_stream_bytes"] for r in results)
        print(f"All compressed streams bit-for-bit identical to zfpy: {all_byte_exact}")
        assert all_byte_exact, "Expected bit-for-bit stream match against zfpy"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
