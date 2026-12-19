#!/usr/bin/env bash
# Publish the core, then the Rust API, to crates.io at the workspace's
# version, from the commit checked out:
#   check    print the crates crates.io does not hold at the version
#   publish  publish those, with the token in CARGO_REGISTRY_TOKEN
# A version crates.io holds already must have been packaged from this
# commit, clean, and is skipped; any other stops the script, as the
# release then needs a new version. So a version published by hand from
# the release's commit counts as published, and a rerun finishes a release
# that stopped part way.
set -euo pipefail
cd "$(dirname "$0")/.."

version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml)
commit=$(git rev-parse HEAD)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fetch=(curl -sS --max-time 30 --retry 5 --retry-delay 5 --retry-all-errors)

# Whether crates.io's index lists the crate at the version. A crate the
# index does not hold (404) or a version it does not list is unlisted; any
# other answer, after the retries, stops the script.
listed() {
    local status
    status=$("${fetch[@]}" -o "$work/index" -w '%{http_code}' \
        "https://index.crates.io/${1:0:2}/${1:2:2}/$1") || {
        echo "crates.io's index did not answer for $1." >&2
        exit 1
    }
    case $status in
        200) grep -qF "\"vers\":\"$version\"" "$work/index" ;;
        404) return 1 ;;
        *)
            echo "crates.io's index answered $status for $1." >&2
            exit 1
            ;;
    esac
}

# Stops the script unless crates.io's package of the crate at the version
# was made from this commit with nothing changed, as cargo records in the
# package's .cargo_vcs_info.json.
from_here() {
    local info
    "${fetch[@]}" -f -L -o "$work/$1.crate" \
        "https://static.crates.io/crates/$1/$1-$version.crate" || {
        echo "crates.io did not give $1 $version's package." >&2
        exit 1
    }
    info=$(tar -xzOf "$work/$1.crate" "$1-$version/.cargo_vcs_info.json" 2>/dev/null) || info='{}'
    if [ "$(jq -r '.git.sha1 // ""' <<<"$info")" != "$commit" ] ||
        [ "$(jq -r '.git.dirty // false' <<<"$info")" != false ]; then
        echo "$1 $version on crates.io was not packaged from $commit, clean." >&2
        echo "The release needs a new version." >&2
        exit 1
    fi
    echo "$1 $version is on crates.io already, from this commit." >&2
}

# The crates to publish, in order, on one line.
unpublished() {
    local crate todo=()
    for crate in dasrust-core dasrust; do
        if listed "$crate"; then
            from_here "$crate"
        else
            todo+=("$crate")
        fi
    done
    echo "${todo[*]}"
}

case ${1:-} in
    check)
        unpublished
        ;;
    publish)
        crates=$(unpublished)
        for crate in $crates; do
            # The release's CI packaged and built each crate from this
            # commit, so cargo does not build it again here, where a
            # dependency's build script would run beside the token.
            cargo publish -p "$crate" --locked --no-verify
            for _ in $(seq 60); do
                listed "$crate" && continue 2
                sleep 10
            done
            echo "$crate $version is not in crates.io's index after ten minutes." >&2
            exit 1
        done
        ;;
    *)
        echo "usage: $0 check|publish" >&2
        exit 2
        ;;
esac
