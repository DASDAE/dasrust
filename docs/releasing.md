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

1. **version:** checks that the tag is `v` and the workspace's version, and stops the release where it is not.
2. **ci:** runs `ci.yml` in full, as on a pull request.
3. **wheels:** one stable-ABI wheel (`cp313-abi3`, CPython 3.13 and later) on each platform's own runner: Linux x86_64 and aarch64 (manylinux 2.28), macOS arm64 and x86_64, Windows x86_64.
4. **sdist:** the sdist, and a wheel built from it, so it holds everything a build reads.
5. **smoke:** each wheel installed from its artifact on its platform, its dependencies from PyPI, running `scripts/smoke.py`: the version, a native read of `tests/data/mseed_small.mseed`, and a selection from it.
6. **dist:** every wheel's and the sdist's metadata checked as PyPI reads it.
7. **crates:** `scripts/publish_crates.sh`: `dasrust-core`, then, once crates.io's index lists it, `dasrust`.
8. **pypi:** the wheels and the sdist, with trusted publishing.
9. **attach:** the wheels and the sdist attached to the GitHub Release.

Publishing waits on everything before it, so a failed check publishes nothing. A crate or file already published is skipped, so after a failure in steps 7–9, fix the cause and use "Re-run failed jobs" on the run. A published version can't be published again with other contents on either registry: a fix in the code is a new version.

## The dry run

Actions → Release → Run workflow, on any branch, or `gh workflow run release.yml --repo DASDAE/dasrust --ref BRANCH`. It runs steps 1–6, with no tag to check, and skips 7–9: nothing is published or attached from a manual run. GitHub runs a workflow by hand only once it is on `main`, so a pull request that changes `release.yml` or `scripts/smoke.py` runs the dry run too, CI aside, since the pull request runs that already.

## One-time setup

These come once, before 0.0.1, in this order. None needs the `release` environment to exist: GitHub creates it the first time the workflow runs a job in it, and both registries match its name in the workflow's identity token.

### 1. PyPI: a pending publisher

PyPI can trust the workflow before the project exists, so the first upload needs no token.

1. Sign in at <https://pypi.org> (with two-factor authentication on).
2. Open <https://pypi.org/manage/account/publishing/> (account menu → Publishing).
3. Under "Add a new pending publisher", choose **GitHub** and fill in:

   | field | value |
   |---|---|
   | PyPI Project Name | `dasrust` |
   | Owner | `DASDAE` |
   | Repository name | `dasrust` |
   | Workflow name | `release.yml` |
   | Environment name | `release` |

4. Click "Add". The pending publisher reserves nothing: if someone else registers `dasrust` before the first upload, it is dropped. The first upload creates the project, owned by this account, with this publisher.

### 2. crates.io: a token for the first release

crates.io takes a trusted publisher only for a crate it already holds, so 0.0.1 is published with a token, through the workflow's `CARGO_REGISTRY_TOKEN` secret.

1. Sign in at <https://crates.io> with GitHub, and set and verify an email address (Account Settings → Profile); crates.io refuses a publish without one.
2. Account Settings → API Tokens → New Token:

   | field | value |
   |---|---|
   | Name | `dasrust 0.0.1` |
   | Expiration | a custom date a week away |
   | Scopes | `publish-new`, `publish-update` |
   | Crates | `dasrust`, `dasrust-core` |

3. Copy the token, and store it as a repository secret: `gh secret set CARGO_REGISTRY_TOKEN --repo DASDAE/dasrust` and paste it; or Settings → Secrets and variables → Actions → New repository secret, named `CARGO_REGISTRY_TOKEN`.
4. Publish the 0.0.1 release ("Making a release", step 4).

Instead of the secret, the crates can be published from a clean checkout of the release commit before the GitHub Release: `cargo login`, then `scripts/publish_crates.sh`. Do step 3 below before publishing the release then, since with no secret set the workflow asks crates.io for a trusted-publishing token even when both crates are there already.

### 3. crates.io: trusted publishers, once 0.0.1 is there

For `dasrust-core`, then `dasrust`:

1. Open <https://crates.io/crates/dasrust-core/settings> (then `.../crates/dasrust/settings`) → Trusted Publishing → Add → GitHub.
2. Fill in:

   | field | value |
   |---|---|
   | Repository owner | `DASDAE` |
   | Repository name | `dasrust` |
   | Workflow filename | `release.yml` |
   | Environment | `release` |

3. Save.

Then delete the secret (`gh secret delete CARGO_REGISTRY_TOKEN --repo DASDAE/dasrust`) and revoke the token (Account Settings → API Tokens → Revoke). Later releases use trusted publishing alone; the workflow uses it whenever the secret is not set.

### 4. Owners

Add the other maintainers, so a release never rests on one account:

- **crates.io**, for each crate: `cargo owner --add GITHUB_LOGIN dasrust-core` (each person accepts the invitation by email), or `cargo owner --add github:DASDAE:TEAM dasrust-core` for a GitHub team, whose members can publish but not change owners.
- **PyPI:** <https://pypi.org/manage/project/dasrust/collaboration/> → invite each by PyPI username, as Owner or Maintainer.

### 5. After 0.0.1

- Turn on the `semver` job in `.github/workflows/ci.yml` by deleting its `if: false`: it checks each pull request's Rust API against the last release on crates.io.
