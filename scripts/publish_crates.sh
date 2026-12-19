#!/usr/bin/env bash
# Publish the core, then the Rust API, at the workspace's version, to
# crates.io with cargo's token (CARGO_REGISTRY_TOKEN, or cargo login's).
# A crate whose version the index lists already is skipped, so a rerun
# finishes a release that stopped part way; the API waits until the index
# lists the core.
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml)

# Whether crates.io's index lists this version of the crate.
listed() {
    local index
    index=$(curl -fsS "https://index.crates.io/${1:0:2}/${1:2:2}/$1" 2>/dev/null) || return 1
    grep -qF "\"vers\":\"$version\"" <<<"$index"
}

for crate in dasrust-core dasrust; do
    if listed "$crate"; then
        echo "$crate $version is on crates.io already."
        continue
    fi
    cargo publish -p "$crate" --locked
    for _ in $(seq 60); do
        listed "$crate" && continue 2
        sleep 10
    done
    echo "$crate $version is not in crates.io's index after ten minutes." >&2
    exit 1
done
