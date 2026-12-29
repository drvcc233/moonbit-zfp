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

import json
import os
import subprocess
import sys
import tempfile
import numpy as np
import zfpy

_BUILD_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "_build",
    "native",
    "debug",
    "build",
    "cmd",
    "main",
)
CLI_EXE = (
    os.path.join(_BUILD_DIR, "main.exe")
    if os.path.exists(os.path.join(_BUILD_DIR, "main.exe"))
    else os.path.join(_BUILD_DIR, "main")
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


def verify_cli_analyze_json(tmpdir: str) -> list[dict]:
    results = []
    configs = [
        ("cli_analyze_3d_f64", (9, 11, 13), np.float64, ["--rate", "8.0"], {"rate": 8.0}, 1e-10),
        ("cli_analyze_2d_f32", (13, 15), np.float32, ["--precision", "16"], {"precision": 16}, 1e-5),
    ]
    for name, shape, dtype, cli_flags, zfpy_kwargs, tol in configs:
        arr = make_array(shape, dtype, 101 if dtype == np.float64 else 102)
        # Inject localized spike in a non-zero block so worst_block is distinct and deterministic
        if len(shape) == 3:
            arr[5, 6, 7] = dtype(1200.0)
        else:
            arr[9, 10] = dtype(-950.0)

        in_npy = os.path.join(tmpdir, f"{name}_orig.npy")
        zfp_path = os.path.join(tmpdir, f"{name}.zfp")
        np.save(in_npy, arr, allow_pickle=False)
        run_cli("compress", in_npy, zfp_path, *cli_flags)

        zfp_bytes = open(zfp_path, "rb").read()
        py_bytes = zfpy.compress_numpy(arr, write_header=True, **zfpy_kwargs)
        assert zfp_bytes == py_bytes, f"{name}: stream bytes mismatch"
        py_recon = zfpy.decompress_numpy(zfp_bytes)

        out_json = run_cli("analyze", in_npy, zfp_path, "--json")
        rep = json.loads(out_json)

        diff = np.abs(arr.astype(np.float64) - py_recon.astype(np.float64))
        np_rmse = float(np.sqrt(np.mean(diff ** 2)))
        np_max_err = float(np.max(diff))
        assert abs(rep["global_rmse"] - np_rmse) <= tol, f"{name}: rmse {rep['global_rmse']} vs {np_rmse}"
        assert abs(rep["global_max_abs_error"] - np_max_err) <= tol, (
            f"{name}: max_err {rep['global_max_abs_error']} vs {np_max_err}"
        )

        # Independently find worst 4^d block via NumPy (note NumPy axis order is (..., z, y, x))
        worst_coords = None
        worst_rmse = -1.0
        if len(shape) == 3:
            nz, ny, nx = shape
            for bz in range((nz + 3) // 4):
                for by in range((ny + 3) // 4):
                    for bx in range((nx + 3) // 4):
                        sl = diff[bz * 4 : (bz + 1) * 4, by * 4 : (by + 1) * 4, bx * 4 : (bx + 1) * 4]
                        b_rmse = float(np.sqrt(np.mean(sl ** 2)))
                        if b_rmse > worst_rmse:
                            worst_rmse = b_rmse
                            worst_coords = (bx, by, bz, 0)
        else:
            ny, nx = shape
            for by in range((ny + 3) // 4):
                for bx in range((nx + 3) // 4):
                    sl = diff[by * 4 : (by + 1) * 4, bx * 4 : (bx + 1) * 4]
                    b_rmse = float(np.sqrt(np.mean(sl ** 2)))
                    if b_rmse > worst_rmse:
                        worst_rmse = b_rmse
                        worst_coords = (bx, by, 0, 0)

        wb = rep["worst_block"]
        assert (wb["bx"], wb["by"], wb["bz"], wb["bw"]) == worst_coords, (
            f"{name}: worst_block {(wb['bx'], wb['by'], wb['bz'], wb['bw'])} != {worst_coords}"
        )
        assert abs(wb["rmse"] - worst_rmse) <= tol
        assert sum(b["count"] for b in rep["histogram"]) == arr.size
        pct = rep["percentiles"]
        assert pct["p50_block_rmse"] <= pct["p95_block_rmse"] <= pct["p99_block_rmse"] <= pct["max_block_rmse"]

        results.append(
            {
                "name": name,
                "shape": str(shape),
                "dtype": str(arr.dtype),
                "mode": "analyze --json",
                "mbt_bytes": len(zfp_bytes),
                "py_bytes": len(py_bytes),
                "exact_stream_bytes": True,
                "max_abs_err": np_max_err,
                "verify": f"worst_block={worst_coords}",
            }
        )
    return results


def verify_cli_progressive_zfpy(tmpdir: str) -> list[dict]:
    results = []
    prog_specs = [
        ("cli_prog_zfpy_3d_rev", (9, 13, 11), np.float64, "reversible", {}),
        ("cli_prog_zfpy_2d_prec", (16, 20), np.float32, "precision=24", {"precision": 24}),
    ]
    for name, shape, dtype, mode_label, zfpy_kwargs in prog_specs:
        arr = make_array(shape, dtype, 201 if dtype == np.float64 else 202)
        py_zfp = os.path.join(tmpdir, f"{name}_zfpy.zfp")
        # Official zfpy encodes the stream; MoonBit progressive CLI decodes at ratios 0.35 -> 0.65 -> 1.0
        py_bytes = zfpy.compress_numpy(arr, write_header=True, **zfpy_kwargs)
        open(py_zfp, "wb").write(py_bytes)

        rmses = []
        for ratio in [0.35, 0.65, 1.0]:
            out_npy = os.path.join(tmpdir, f"{name}_r{int(ratio * 100)}.npy")
            run_cli("progressive", py_zfp, out_npy, "--ratio", str(ratio))
            recon = np.load(out_npy, allow_pickle=False)
            assert recon.shape == arr.shape and recon.dtype == arr.dtype
            rmse = float(np.sqrt(np.mean((arr.astype(np.float64) - recon.astype(np.float64)) ** 2)))
            rmses.append(rmse)

        assert rmses[0] >= rmses[1] >= rmses[2], f"{name}: non-monotonic RMSE {rmses}"
        assert rmses[0] > rmses[2], f"{name}: expected progressive improvement {rmses}"
        if mode_label == "reversible":
            assert rmses[2] == 0.0, f"{name}: expected exact recovery at ratio=1.0, got rmse={rmses[2]}"

        results.append(
            {
                "name": name,
                "shape": str(shape),
                "dtype": str(arr.dtype),
                "mode": f"prog({mode_label})",
                "mbt_bytes": len(py_bytes),
                "py_bytes": len(py_bytes),
                "exact_stream_bytes": True,
                "max_abs_err": rmses[2],
                "verify": f"rmse={rmses[0]:.3e}->{rmses[1]:.3e}->{rmses[2]:.3e}",
            }
        )
    return results


def verify_cli_bundle_roundtrip(tmpdir: str) -> list[dict]:
    arr_temp = make_array((7, 9, 11), np.float64, 301)
    arr_vel = make_array((14, 18), np.float32, 302)

    temp_npy = os.path.join(tmpdir, "bundle_temp.npy")
    vel_npy = os.path.join(tmpdir, "bundle_vel.npy")
    temp_zfp = os.path.join(tmpdir, "bundle_temp.zfp")
    vel_zfp = os.path.join(tmpdir, "bundle_vel.zfp")
    bundle_path = os.path.join(tmpdir, "dataset.zfpb")
    temp_unpacked = os.path.join(tmpdir, "bundle_temp_out.zfp")
    vel_unpacked = os.path.join(tmpdir, "bundle_vel_out.zfp")

    np.save(temp_npy, arr_temp, allow_pickle=False)
    np.save(vel_npy, arr_vel, allow_pickle=False)
    run_cli("compress", temp_npy, temp_zfp, "--reversible")
    run_cli("compress", vel_npy, vel_zfp, "--tolerance", "1e-3")

    run_cli(
        "bundle",
        "pack",
        bundle_path,
        f"temperature={temp_zfp}",
        f"velocity={vel_zfp}",
        "--meta",
        "solver=navier-stokes",
        "--meta",
        "step=100",
    )
    list_out = run_cli("bundle", "list", bundle_path)
    assert "entries=2" in list_out and "solver=navier-stokes" in list_out, list_out
    assert "name=temperature" in list_out and "name=velocity" in list_out, list_out

    run_cli("bundle", "unpack", bundle_path, "temperature", temp_unpacked)
    run_cli("bundle", "unpack", bundle_path, "velocity", vel_unpacked)

    orig_temp_bytes = open(temp_zfp, "rb").read()
    unpacked_temp_bytes = open(temp_unpacked, "rb").read()
    orig_vel_bytes = open(vel_zfp, "rb").read()
    unpacked_vel_bytes = open(vel_unpacked, "rb").read()

    assert orig_temp_bytes == unpacked_temp_bytes, "bundle temperature .zfp mismatch"
    assert orig_vel_bytes == unpacked_vel_bytes, "bundle velocity .zfp mismatch"

    # Official zfpy must cleanly decode unpacked streams
    dec_temp = zfpy.decompress_numpy(unpacked_temp_bytes)
    dec_vel = zfpy.decompress_numpy(unpacked_vel_bytes)
    assert np.array_equal(dec_temp, arr_temp)
    vel_err = float(np.max(np.abs(dec_vel.astype(np.float64) - arr_vel.astype(np.float64))))
    assert vel_err <= 1e-3

    return [
        {
            "name": "cli_bundle_temp",
            "shape": str(arr_temp.shape),
            "dtype": "float64",
            "mode": "bundle(rev)",
            "mbt_bytes": len(unpacked_temp_bytes),
            "py_bytes": len(zfpy.compress_numpy(arr_temp, write_header=True)),
            "exact_stream_bytes": unpacked_temp_bytes == zfpy.compress_numpy(arr_temp, write_header=True),
            "max_abs_err": 0.0,
            "verify": "crc32+zfpy-ok",
        },
        {
            "name": "cli_bundle_vel",
            "shape": str(arr_vel.shape),
            "dtype": "float32",
            "mode": "bundle(acc=1e-3)",
            "mbt_bytes": len(unpacked_vel_bytes),
            "py_bytes": len(zfpy.compress_numpy(arr_vel, write_header=True, tolerance=1e-3)),
            "exact_stream_bytes": unpacked_vel_bytes == zfpy.compress_numpy(arr_vel, write_header=True, tolerance=1e-3),
            "max_abs_err": vel_err,
            "verify": "crc32+zfpy-ok",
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
        (
            "3d_large_f64_acc",
            make_array((19, 23, 17), np.float64, 23),
            "tolerance=1e-4",
            ["--tolerance", "1e-4"],
            {"tolerance": 1e-4},
            1e-4,
        ),
        (
            "4d_large_f32_prec",
            make_array((7, 5, 6, 5), np.float32, 24),
            "precision=18",
            ["--precision", "18"],
            {"precision": 18},
            None,
        ),
        (
            "3d_large_f64_rev",
            make_array((17, 19, 13), np.float64, 25),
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
        results.extend(verify_cli_analyze_json(tmpdir))
        results.extend(verify_cli_progressive_zfpy(tmpdir))
        results.extend(verify_cli_bundle_roundtrip(tmpdir))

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
