# Sources, Provenance, and Distribution Audit (`drvcc233/zfp`)

All MoonBit source files (`*.mbt`, `cmd/main/*.mbt`) and documentation in this package are original pure-MoonBit implementations licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

## 1. Algorithmic Upstream Reference

- **LLNL/zfp (`LLNL/zfp`, BSD-3-Clause)**: <https://github.com/LLNL/zfp> — reference specification for ZFP Codec v5 headers, orthogonal lifting/Lorenzo block transforms, negabinary mapping, and bit-plane group coding.

## 2. Test Fixtures & Verification Scope

| Artifact / Directory | Origin | Redistributed in `mooncakes.io` Package |
| :--- | :--- | :--- |
| `*.mbt`, `*_test.mbt`, `cmd/main/*` | Original pure-MoonBit code (`drvcc233`) | Yes (core package & CLI) |
| `LICENSE`, `NOTICE`, `README.md`, `SOURCES.md` | Verbatim OSI Apache-2.0 text & attribution docs | Yes (required compliance files) |
| `examples/public_consumer/*` | Original example consumer project (`Apache-2.0`) | No (excluded via `.moonignore`) |
| `scripts/oracle_verify.py`, `tools/check-moonc-version.py` | Original verification scripts synthesizing all 1D–4D `.npy`/`.zfp` arrays at runtime | No (excluded via `.moonignore`) |

No third-party copyrighted binary datasets or external benchmark files are stored or redistributed in this repository.
