#!/usr/bin/env bash
# Build dasrust's Linux wheels and its sdist into dist/ (or $1); nothing is
# uploaded or tagged. zig links them against glibc 2.28, so they install on
# manylinux_2_28 and later, and cross-compiles the aarch64 wheel:
#   - cp313-abi3, x86_64 and aarch64: one wheel for CPython 3.13 and later;
#   - cp314t, x86_64: the free-threaded build, which the stable ABI excludes.
# Needs the aarch64-unknown-linux-gnu Rust target, a free-threaded python3.14t
# (PYTHON_FT, else found with uv), and zig on PATH or `ziglang` importable by
# python3 (ZIG_PYTHON puts that interpreter first on PATH).
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-dist}
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
unset CONDA_PREFIX
if [ -n "${ZIG_PYTHON:-}" ]; then
    PATH="$(dirname "$ZIG_PYTHON"):$PATH"
fi
maturin=${MATURIN:-maturin}
common=(--release --zig --compatibility manylinux_2_28 --out "$out")
"$maturin" build "${common[@]}" --target x86_64-unknown-linux-gnu
"$maturin" build "${common[@]}" --target aarch64-unknown-linux-gnu
ft=${PYTHON_FT:-$(uv python find 3.14t)}
"$maturin" build "${common[@]}" --target x86_64-unknown-linux-gnu -i "$ft"
"$maturin" sdist --out "$out"
ls -l "$out"
