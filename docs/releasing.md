# Releasing

DASRust releases three packages at one version: the crates `dasrust-core` and `dasrust` on crates.io, and the Python package `dasrust` on PyPI. The version is `[workspace.package].version` in the root `Cargo.toml`; every crate takes it, and maturin gives it to the Python package. Publishing a GitHub Release for the tag `vX.Y.Z` publishes all three, through `.github/workflows/release.yml`. Nothing else needs a person: the workflow's `release` environment has no protection rules, so no job waits on a reviewer.

## Versions

- Releases before 0.1 may change any API, and `CHANGELOG.md` lists each change.
- The Rust API requires the core by `version = "X.Y.Z"` beside its path (`crates/dasrust/Cargo.toml`), so the published API takes the published core. At 0.0.x a caret requirement is that one release, so the two move in lockstep, and a requirement left behind at a bump fails the build.
- **Revisit at 0.1.** From 0.1.0 a caret allows any later 0.1.x of the core under one release of the API. Decide then whether the API takes the core exactly (`=0.1.z`), so the core's API may change in any release, or by caret, which binds the core to semver.
- The bindings (`dasrust-py`) are never published as a crate: they are the Python package's extension.

## Making a release

1. **The version bump**, a pull request that:
   - sets the new version in the root `Cargo.toml` (`[workspace.package].version`) and in the API's requirement on the core (`crates/dasrust/Cargo.toml`);
   - updates both lock files: `cargo check --workspace`, then `cargo update --manifest-path fuzz/Cargo.toml -p dasrust-core`;
   - moves the changelog's `Unreleased` entries under a heading for the new version and the release date, and adds its compare link at the bottom.
2. **Merge it** once CI passes. CI packages both crates and builds each from its package, as crates.io will.
3. **Optionally, the dry run** (below) on `main`.
4. **Publish a GitHub Release** for the merged commit:
   - on GitHub: Releases → Draft a new release → choose a tag: type `vX.Y.Z` and create it on publish, target `main` → title `vX.Y.Z` → the changelog's section as the notes → Publish release;
   - or `gh release create vX.Y.Z --repo DASDAE/dasrust --target main --title vX.Y.Z --notes-file NOTES.md`.
5. **Watch the Release workflow** under Actions. When it finishes, the crates are on crates.io (docs.rs builds their docs from there), the wheels and the sdist are on PyPI, and both are attached to the GitHub Release.

## What the workflow does

On a published release:

1. **version:** checks that the tag is `v` and the workspace's version, and that its commit is on `main`, and stops the release where either is not.
2. **ci:** runs `ci.yml` in full, as on a pull request.
3. **wheels:** one stable-ABI wheel (`cp313-abi3`, CPython 3.13 and later) on each platform's own runner: Linux x86_64 and aarch64 (manylinux 2.28), macOS arm64 and x86_64, Windows x86_64. They build on the Rust `release.yml` names, raised by hand, with the extension stripped.
4. **sdist:** the sdist, and a wheel built from it and installed, running `scripts/smoke.py` as step 5 does, so the sdist holds everything a build reads and the wheel it gives reads as the others do.
5. **smoke:** each wheel installed from its artifact on its platform, its dependencies from PyPI, running `scripts/smoke.py`: the version, a native read of `tests/data/mseed_small.mseed`, and a selection from it.
6. **dist:** every wheel's and the sdist's metadata checked as PyPI reads it.
7. **crates:** `scripts/publish_crates.sh`, with trusted publishing: `dasrust-core`, then, once crates.io's index lists it, `dasrust`. A version crates.io holds already must have been packaged from the release's commit, clean, as its `.cargo_vcs_info.json` records; it is skipped, and any other stops the release. A token is asked for only when a crate is left to publish. The crates are published unbuilt, as step 2's `package` job built both from the same commit.
8. **pypi:** the wheels and the sdist, with trusted publishing.
9. **attach:** the wheels and the sdist attached to the GitHub Release.

Publishing waits on everything before it, so a failed check publishes nothing. A crate or file already published is skipped, so after a failure in steps 7–9, fix the cause and use "Re-run failed jobs" on the run. A published version can't be published again with other contents on either registry: a fix in the code is a new version.

## The dry run

Actions → Release → Run workflow, on any branch, or `gh workflow run release.yml --repo DASDAE/dasrust --ref BRANCH`. It runs steps 1–6, with no tag to check, and skips 7–9: nothing is published or attached from a manual run. GitHub runs a workflow by hand only once it is on `main`, so a pull request that changes `release.yml` or `scripts/smoke.py` runs the dry run too, CI aside, since the pull request runs that already.

## One-time setup

Before the first release, the maintainers set up trusted publishing on both registries for the workflow `release.yml` and its environment `release`, in `DASDAE/dasrust`. The repository holds no token.

- **PyPI** takes a pending publisher for `dasrust`, which the first upload makes the project.
- **crates.io** takes a trusted publisher only for a crate it holds. So a maintainer publishes 0.0.1 of both crates by hand, the core first, from a clean checkout of the release's commit once its dry run has passed, then adds the publisher to each crate. The GitHub Release for that commit comes last: its `crates` job finds both crates published from its commit and asks for no token.

After 0.0.1, the `semver` job in `ci.yml` is turned on.
