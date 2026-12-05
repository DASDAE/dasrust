#!/usr/bin/env bash
# Run every check: Rust format, lints and tests, the engine build, then Python
# lint and tests. Expects the venv from .agents/agents.md "Checks"; arguments
# go to pytest.
set -euo pipefail
cd "$(dirname "$0")/.."

export VIRTUAL_ENV="$PWD/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PYO3_PYTHON="$VIRTUAL_ENV/bin/python"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
unset CONDA_PREFIX

cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
# the declared minimum Rust, where that toolchain is installed
msrv=$(sed -n 's/^rust-version = "\(.*\)"/\1/p' Cargo.toml)
if rustup run "$msrv" rustc --version >/dev/null 2>&1; then
    cargo "+$msrv" check --workspace --all-targets
else
    echo "Rust $msrv is not installed; the minimum is not checked." >&2
fi
cargo test
maturin develop --release --skip-install
ruff check python tests bench scripts
ruff format --check python tests bench scripts
python_cap=1614
python_lines=$(python -c 'from pathlib import Path; print(sum(len(p.read_text().splitlines()) for p in Path("python/daso3").rglob("*.py")))')
echo "python/daso3: $python_lines/$python_cap lines"
if [ "$python_lines" -gt "$python_cap" ]; then
    echo "Python line cap exceeded." >&2
    exit 1
fi
pytest tests -n 3 -o tmp_path_retention_policy=failed "$@"
