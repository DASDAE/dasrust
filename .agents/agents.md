# DASRust agent guide

DASRust (`dasrust`) implements dascore's spool, catalog, coordinates and lazy arrays in Rust, behind thin Python wrappers. `import dasrust as dc` stands in for `import dascore as dc` on the API listed in `docs/mvp_api.md`. dascore is a runtime dependency: processing, readers without a Rust kernel, units, config and viz come from it.

## Rules

- **Copy nothing from dascore, code or tests.** Read dascore to learn its behaviour, build that behaviour here, and check it with boundary tests. Leave its internal structure behind.
- **Python boundary and orchestration.** Public coordinate and manager classes and conversions of Python values remain in `crates/dasrust-py`; Python subclasses the classes defined by dascore and forwards its namespace. Stage A1h also permits spool orchestration over dascore objects in `python/dasrust`, calling existing helpers instead of copying them. Each moved piece must keep every affected benchmark within 1.05x of its before build at default and one thread by the median of four interleaved blocks, with no block above 1.10x, and keep every prior win below 0.95x of dascore. Planning, selection rules, fills and the engine stay in Rust. Docstrings are dasrust's own and link to dascore's API. Ruff's C901 stays capped at max-complexity 5 on `python/dasrust`. The Python line cap is set and enforced in `scripts/check.sh`; a change that grows it says why.
- **dascore hooks.** Where dasrust needs dascore to call it instead of building its own objects (a construction seam, a coordinate factory, type checks), the hook is added in dascore on a local hooks branch (in the dascore worktree `worktrees/daso3-hooks`, based on dev), as a small commit with dascore's tests green, and dasrust pins that branch's commit through the local clone. Hooks reach dascore's dev as PRs when the maintainers decide; with none outstanding, dasrust pins a dascore release from PyPI (`hooks/README.md`).
- **Core and bindings stay apart.** `crates/dasrust-core` holds the logic, has no pyo3, and is tested with `cargo test`. `crates/dasrust-py` only translates types.
- **Data crosses the boundary as Arrow or numpy buffers.** Arrow goes through the PyCapsule interface. Copy only where a caller needs to own the data.
- **Behaviour matches dascore at the pinned release** (`pyproject.toml`), or at the commit that CI installs in its place (see "Checks"). Each deliberate difference goes in `docs/deviations.md` with the test that pins it.
- **Pin moves follow source files.** `docs/follows.toml` records the source files each module or area follows; `scripts/pin_changes.py OLD NEW` lists changes in those files and the modules in `python/dasrust/borrowed.toml`. The engine states the pin too (`PIN` in `crates/dasrust-py/src/io/eligible.rs`), and a test checks that it is `pyproject.toml`'s: a built-in reader is native only while installed dascore is that release, checked once at import. The pin moves on a cadence.
- **Docs cite dascore by qualified name** (`NumericCoord.update_limits`, `dascore.io.core.scan_to_df`), not by line number; the file-following record carries locations. A section still citing line numbers is converted when next touched.
- **Scale work waits for the scale pass**, unless a design choice would block scaling later.
- **Keep it pretty.**
  - Small modules with one job each, named in the domain's terms.
  - No dead code, and no shims kept just in case.
  - Comments explain intent only. The reasoning behind a change goes in the commit message.

## Layout

- `crates/dasrust-core/`: coordinates, patch metadata, the relation (Arrow), catalog and index, planning, lazy arrays and buffer filling, native readers.
- `crates/dasrust-py/`: pyo3 bindings, built as `dasrust._engine`.
- `python/dasrust/`: the wrappers and dascore's namespace with dasrust's pieces in place.
- `tests/`: pytest, mirroring `python/dasrust`; Rust unit tests sit next to the code.
- `bench/`: the ledger, with a dascore column for each row.
- `docs/`: the plan, the MVP API, deviations and design notes.

## Worktrees

Work in a git worktree under `worktrees/` in the main checkout, which git ignores. Never create one beside the repository or inside another worktree. The main checkout is the first entry of `git worktree list`; from there:

```bash
git fetch origin
git worktree add worktrees/NAME -b NAME --no-track origin/main
```

Each worktree has its own `.venv` (see "Checks") and its own `target/`, which can pass 10 GB. Once its branch is merged or dropped, run `git worktree remove worktrees/NAME` from the main checkout. That deletes ignored files too, so first move anything worth keeping out of `.scratch/`. If git refuses because of uncommitted changes, ask before forcing it.

## Checks

`scripts/check.sh` runs every check, in this order, inside `.venv`; `scripts/check.sh STAGE` runs one stage:

```bash
# rust
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
# the core without its default features (core=-p dasrust-core --no-default-features), and with each alone
cargo clippy $core [--features F] --all-targets -- -D warnings   # F: spool index kernels readers hdf5 parallel
cargo +1.89 check --workspace --all-targets   # the declared rust-version, where installed
cargo +1.89 check $core --all-targets
cargo test
cargo test $core
cargo test $core --features spool,readers   # spools and kernels on the calling thread
cargo check $core [--features F] --target wasm32-unknown-unknown   # F: none, spool, hdf5; where installed
cargo check --manifest-path fuzz/Cargo.toml --bins --target-dir target --locked   # the fuzz targets
# engine
maturin develop --release --skip-install   # rebuilds dasrust/_engine in place
# lint, then the python/dasrust line cap
ruff check python tests bench scripts
ruff format --check python tests bench scripts
# tests
pytest tests -n 3
```

It points `PYO3_PYTHON` at the venv's Python, so cargo and maturin share one build cache. Set the venv up once, and rerun the last line after changing `pyproject.toml`:

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python maturin
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release --uv -E test,dev
```

While `.github/workflows/ci.yml` names a commit of dascore (`DASCORE`), the tests compare with that commit, not with the pinned release. Install it after the lines above, under the version `ci.yml` gives it:

```bash
export $(sed -n 's/^  \([A-Z_]*DASCORE\): /\1=/p' .github/workflows/ci.yml)
uv pip install --python .venv/bin/python --no-deps "dascore @ git+https://github.com/DASDAE/dascore@$DASCORE"
```

CI (`.github/workflows/ci.yml`) runs on every pull request: the `rust`, `lint` and `tests` stages as jobs, the engine built once as a wheel, and the tests split across shards (`--shard K/N`), with Python 3.14 and the lowest numpy and pandas that `pyproject.toml` allows. On Windows and macOS it runs the Rust tests and the Python tests of what differs by platform: paths, files and directories.

Benchmarks run one at a time: `OMP_NUM_THREADS=1 .venv/bin/python bench/run.py LABEL` writes `bench/results/LABEL.json`, and `.venv/bin/python bench/summarize.py` prints the ledger. The results stay out of git; `bench/ledger.md` holds the last full ledger's table. `OMP_NUM_THREADS` does not reach the engine's pool, so every ledger row records the engine's thread count.

## Tests

- **Boundary tests.** Run the same public call through dascore and through dasrust, then compare the results with `tests/boundary.py`: data, coordinates, attrs, frames, errors and warnings. Generated cases are seeded.
  - The comparator has two tiers (`docs/design/coordinates.md` §6): the contract blocks, and incidental differences (accidental exception text, numpy RuntimeWarnings) are counted.
  - On the dasrust side, every coordinate, manager, patch and spool must be dasrust's class.
  - `boundary.both` gives each library its own copy of a directory. Coexistence tests build and read each library's own index in the same directory; neither library opens the other's index.
- **Behaviour, not internals.** Test public behaviour. Each Rust module tests its own invariants.
- **Organization.** Group tests in classes, and keep fixtures close to where they are used.

## Commits

- One logical change per commit, written as the repo owner: no AI or tool attribution, no Co-Authored-By trailers, and no other libraries named.
- Changes reach `main` through pull requests on `DASDAE/dasrust`, and CI must pass before a merge.
- Don't hard-wrap Markdown prose.
