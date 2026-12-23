#!/usr/bin/env bash
# Run the checks inside the venv from .agents/agents.md "Checks". A stage runs
# alone; with none, all four run in order, and any options go to pytest:
#   rust    Rust format, lints, the declared minimum Rust, tests, the
#           core's and the Rust API's features and their WebAssembly
#           builds, and a check of the fuzz targets
#   engine  rebuild dasrust/_engine in place
#   lint    Python lint, format and line cap
#   tests   pytest, with the remaining arguments
set -euo pipefail
cd "$(dirname "$0")/.."

export VIRTUAL_ENV="$PWD/.venv"
# a Windows venv keeps its programs in Scripts
bin="$VIRTUAL_ENV/bin"
[ -d "$bin" ] || bin="$VIRTUAL_ENV/Scripts"
export PATH="$bin:$PATH"
export PYO3_PYTHON="$bin/python"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
unset CONDA_PREFIX

rust() {
    cargo fmt --all --check
    cargo clippy --all-targets -- -D warnings
    # the core without its default features, and with each alone
    local core=(-p dasrust-core --no-default-features) feature
    for feature in "" spool index kernels readers hdf5 parallel; do
        cargo clippy "${core[@]}" ${feature:+--features "$feature"} --all-targets -- -D warnings
    done
    # the Rust API without its default features, and with each alone
    local api=(-p dasrust --no-default-features)
    for feature in "" spool index readers hdf5 parallel; do
        cargo clippy "${api[@]}" ${feature:+--features "$feature"} --all-targets -- -D warnings
    done
    # the declared minimum Rust, where that toolchain is installed
    local msrv
    msrv=$(sed -n 's/^rust-version = "\(.*\)"/\1/p' Cargo.toml)
    if rustup run "$msrv" rustc --version >/dev/null 2>&1; then
        cargo "+$msrv" check --workspace --all-targets
        cargo "+$msrv" check "${core[@]}" --all-targets
    else
        echo "Rust $msrv is not installed; the minimum is not checked." >&2
        [ -z "${CI:-}" ] || return 1
    fi
    # every crate, the Rust API with `index` as the bindings ask for it, so
    # its directory spools are tested here
    cargo test
    # the core's data model alone, and its spools and kernels on the
    # calling thread
    cargo test "${core[@]}"
    cargo test "${core[@]}" --features spool,readers
    # the Rust API without its features: patches, data and selection; and
    # its spools and reads on the calling thread; and directory spools
    # without HDF5
    cargo test "${api[@]}"
    cargo test "${api[@]}" --features spool,readers
    cargo test "${api[@]}" --features index,parallel
    # the core for WebAssembly, where that target is installed: alone, its
    # spools, and its readers (with the kernels and HDF5); and the Rust API
    # with all but the index and threads
    if rustup target list --installed | grep -x wasm32-unknown-unknown >/dev/null; then
        for feature in "" spool hdf5; do
            cargo check "${core[@]}" ${feature:+--features "$feature"} --target wasm32-unknown-unknown
        done
        cargo check "${api[@]}" --features spool,hdf5 --target wasm32-unknown-unknown
    else
        echo "The wasm32-unknown-unknown target is not installed; it is not checked." >&2
        [ -z "${CI:-}" ] || return 1
    fi
    # the fuzz targets, their own workspace, still compiling
    cargo check --manifest-path fuzz/Cargo.toml --bins --target-dir target --locked
}

engine() {
    maturin develop --release --skip-install
}

lint() {
    ruff check python tests bench scripts
    ruff format --check python tests bench scripts
    local cap=1520 lines
    lines=$(python -c 'from pathlib import Path; print(sum(len(p.read_text().splitlines()) for p in Path("python/dasrust").rglob("*.py")))')
    echo "python/dasrust: $lines/$cap lines"
    if [ "$lines" -gt "$cap" ]; then
        echo "Python line cap exceeded." >&2
        return 1
    fi
}

tests() {
    pytest -n 3 -o tmp_path_retention_policy=failed "$@"
}

case "${1:-}" in
    tests) shift; tests "$@" ;;
    rust | engine | lint) [ $# -eq 1 ] || { echo "$1 takes no arguments" >&2; exit 2; }; "$1" ;;
    "" | -*) rust; engine; lint; tests "$@" ;;
    *) echo "Unknown stage $1: use rust, engine, lint or tests" >&2; exit 2 ;;
esac
