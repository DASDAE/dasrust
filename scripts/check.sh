#!/usr/bin/env bash
# Run the checks inside the venv from .agents/agents.md "Checks". A stage runs
# alone, as CI does; with none, all four run in order, and any arguments go to
# pytest:
#   rust    Rust format, lints, the declared minimum Rust and tests
#   engine  rebuild daso3/_engine in place
#   lint    Python lint, format and line cap
#   tests   pytest, with the remaining arguments
set -euo pipefail
cd "$(dirname "$0")/.."

export VIRTUAL_ENV="$PWD/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PYO3_PYTHON="$VIRTUAL_ENV/bin/python"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
unset CONDA_PREFIX

rust() {
    cargo fmt --all --check
    cargo clippy --all-targets -- -D warnings
    # the declared minimum Rust, where that toolchain is installed
    local msrv
    msrv=$(sed -n 's/^rust-version = "\(.*\)"/\1/p' Cargo.toml)
    if rustup run "$msrv" rustc --version >/dev/null 2>&1; then
        cargo "+$msrv" check --workspace --all-targets
    else
        echo "Rust $msrv is not installed; the minimum is not checked." >&2
    fi
    cargo test
}

engine() {
    maturin develop --release --skip-install
}

lint() {
    ruff check python tests bench scripts
    ruff format --check python tests bench scripts
    local cap=1520 lines
    lines=$(python -c 'from pathlib import Path; print(sum(len(p.read_text().splitlines()) for p in Path("python/daso3").rglob("*.py")))')
    echo "python/daso3: $lines/$cap lines"
    if [ "$lines" -gt "$cap" ]; then
        echo "Python line cap exceeded." >&2
        return 1
    fi
}

tests() {
    pytest tests -n 3 -o tmp_path_retention_policy=failed "$@"
}

case "${1:-}" in
    rust | engine | lint | tests) stage=$1; shift; "$stage" "$@" ;;
    *) rust; engine; lint; tests "$@" ;;
esac
