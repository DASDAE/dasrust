# Plan

## Goal

Rust implementations of dascore's spool machinery (indexing, the catalog, planning, all of it), its coordinates (every coordinate type and the coordinate manager) and its lazy arrays, behind thin Python wrappers. They cover a minimal viable slice of dascore dev's public API (`docs/mvp_api.md`). `import dasrust as dc` replaces `import dascore as dc` for that slice.

## Decisions (Derrick, 2026-11-21)

- **Drop-in mechanism.** Start with `import dasrust as dc`. A hook through which dascore itself uses dasrust can come later.
- **Processing.** dascore's processing methods must work on dasrust patches with Rust coordinates. The gate is a core subset first (`docs/mvp_api.md`), then the rest, measured.
- **Nothing copied from dascore, code or tests.** Behaviour is checked at the public boundary: the same calls go through both, and the results must match.
- **Starting point.** A fresh repo. The earlier engine lives on dascore's `rust-engine` branch (7bdb4062, plus an uncommitted Terra15 kernel), with a copy in `.scratch/reference/engine`. Its modules move in as each piece is redesigned, not as a bulk import.
- **Local only** until Derrick says otherwise.
- **Own index.** PB1 decision 1 (2026-12-04) supersedes the shared-index decision: dasrust owns its filename, schema version, identity and external map. Both libraries coexist in an archive; first use through dasrust scans it again. See `docs/design/spool.md` §2.1.
- **Carried over from the rust-engine work:**
  - Arrow across the boundary, through the PyCapsule interface;
  - HDF5 through a lock-free, pure-Rust reader;
  - formats without a Rust kernel read through dascore's FiberIO;
  - `get_contents` returns a writable copy;
  - remote indexing dropped;
  - attrs are scalars, so the relation is typed Arrow columns end to end;
  - scale work deferred to a final pass.

## Design outline

- **Coordinates.** Coordinates are values in the core: ranges (including exact fractional steps), arrays, monotonic arrays, segmented runs, strings and labels, partial and summary forms. The coordinate manager and patch metadata are built on them.
- **One implementation of selection.** It serves patches and the catalog alike.
- **The relation.** A typed Arrow table that stays in the engine. It runs from the index through selection, planning (chunk, gaps, coverage, union, concatenate, derived catalogs) and output. pandas appears only where the public API returns a frame.
- **Lazy arrays.** A recipe over sources: slicing composes, and data fills buffers through the engine, with the GIL released. Patch data can be a lazy array.
- **Processing.** dascore's processors run unchanged. dasrust is an array backend for them: patch data is a dasrust array, and compute dispatches through dascore's kernel registry to Rust kernels, or to bridge kernels that run dascore's numpy kernel without a copy (`docs/design/processing-compat.md` §5).
- **Readers.** Native kernels for HDF5 formats. dascore's FiberIO serves every other format, and its outputs convert to dasrust objects at the edge.

## Phases

- **D0 Setup.**
  - Cargo workspace (`dasrust-core`, `dasrust-py`), maturin mixed layout and a uv venv.
  - dascore pinned (a dev commit then, the 1.0.0b1 release since 2026-12-18), with `tests/boundary.py`.
  - cargo and pytest checks, and a bench harness with a dascore column.
  - A survey of how dascore's processing touches coordinates and patches: constructors, `isinstance` checks, private attributes. It ends with the compatibility mechanism chosen.
- **D1 Coordinates.** Every coordinate type and the coordinate manager, in Rust with the dascore API (`docs/design/coordinates.md`). Gate: boundary tests over generated coordinates and operation chains.
- **D2 Patch and lazy arrays.** `dasrust.Patch`/`PatchMeta` subclass dascore's and override construction only (`docs/design/processing-compat.md`, mechanism (e)). Rust coordinates come in, while dascore's `PatchAttrs` stay until D3. Lazy arrays move to Rust, and the core processing subset runs from dascore.
- **D3 Spool and catalog.** The index, the relation, selection, planning and the MVP spool API.
- **D4 Readers.** Native DASDAE, PRODML, Febus and Terra15 kernels, then OptoDAS, Sintela and Silixa H5. Every other format goes through dascore's FiberIO.
- **B Benchmarks.** No benchmarks run until D3 and D4 work and are tested (Derrick, 2026-11-22). Then this pass runs the full ledger against dascore at the design sizes (20k and 30k indexes, a 200k walk, lazy fills, `spool[i]`), restores the rows the feature phases skipped, and fixes what loses.
  - **Goal** (Derrick, 2026-11-24): dasrust beats both dascore and xdas on every benchmark where dasrust's code is what is timed: the ledger, dascore's own suite with dasrust swapped in, the scaling runs and the lazy-array comparison. Rows that run dascore's own processing code on both sides wait for K. Stages: lazy loads (done), spool operations, lazy sources kept in the index or in columns, the remaining losses, then a full rerun of every comparison.
  - **Rules** (2026-11-24, after two blind reviews of the plan and results; Derrick: "keep going with the plan"):
    - A row is won when dasrust's median is under 0.95x the contender's in two interleaved runs.
    - Compare at each library's default thread count, and record dasrust at one thread beside every pooled row; at one thread dasrust must not lose to dascore.
    - Memory counts where a stage states it as a target.
    - Exempt, by name: rows that run dascore's processing code on both sides (until K), and rows dasrust reads through dascore's FiberIO (until D6), and `coord_map` access, about 14 ns slower an access because coordinates are also attributes (Derrick, 2026-11-25: "just leave it").
  - **Order, revised the same day:**
    1. Lazy loads (done).
    2. Spool operations, with positional reads answered from a kept order.
    3. Merged and chunked outputs built from index rows, not member patches (dascore's `_merge_from_index` route), plus the cheap certain fixes: defer a memory spool's frame, batch a fresh index's update, a sorted time array per index version for narrow selects, stepped reads in blocks, gzip reads cut on chunk boundaries, and the quadratic resource search in the fill.
    4. Lazy sources as shared column chunks (concatenation appends chunks, a split makes pieces on demand), with index-backed sources last and kept only if one-member reads stay within 1.2x.
    5. Benchmarks that look like the workload, added before the rerun: spool operations on 4 MB and gzip files, a cold-cache variant, a one-thread column everywhere, xdas end to end through `open_mfdataarray`, and results reported by group.
    6. The full rerun, with xdas, and the dashboard updated, moves to phase S (Derrick, 2026-11-24). Until then each stage proves its fixes on smaller benchmarks, and later phases check the ledger alone for regressions.
- **T Reflect and refactor.** After B (Derrick, 2026-11-22): combine abstractions and shrink the codebase. One typed request per engine call in place of hand-parsed bindings, logic out of `dasrust-py/spool` into the core, the dascore view and twins audited against what the hooks now cover, duplication removed from the coordinate core. Every boundary test stays green, and B's ledger shows no regression.
- **R Reviews.** After T (Derrick, 2026-11-22): two Fable reviewers, one for Rust style ("rustic") and one for abstraction layers and consolidation; their accepted findings applied; then two Astra reviewers on the same two lenses, and theirs applied.
- **O Oddities.** Which dascore behaviours dasrust should stop following, for faster code and for less code: a ranked list with the cost of each, for Derrick to decide (they are boundary changes).
- **D6 More readers.** Native kernels for more formats, and a SAC reader.
  - **Zarr** (Derrick, 2026-11-23). It reads through dascore's FiberIO today. First, boundary tests and ledger rows for that path. Then a native reader on the `zarrs` crate for v2 and v3 stores, local only like the rest; remote stores are a separate decision. Lazy loads read only the chunks a window or channel subset touches.
- **K Kernels.** After D6, as its own phase. Rust kernels for the gate subset, registered for the `dasrust` backend through dascore's `dascore.kernels` entry points. Each replaces a bridge kernel only when measured faster than dascore's numpy kernel.
- **T2 Second reflect pass.** After D6 and before K (Derrick, 2026-11-22): prefer well-established crates over hand-written code (arrow-rs compute for casts, arithmetic, comparison and temporal values; `num-rational`; `rust-numpy` for array interop; others the survey in `.scratch/V-values.md` finds), accepting reasonable behaviour changes that buy speed, correctness or fewer lines, each logged as a deviation.
- **G Planner rewrite.** After K: the planner and selection replay stop following dascore's pandas frame column by column (estimated 1,500–3,000 lines fewer), keeping results at the boundary. Parked (Derrick, 2026-11-27): keep today's planner unless the rewrite pays in speed or clearly in correctness; in the end dascore may take dasrust's code instead.
- **D5 Packaging.** Python 3.13 and later (Derrick, 2026-11-22; SPEC 0): one stable-ABI wheel (`abi3-py313`) per platform (Linux x86_64 and aarch64, macOS arm64 and x86_64, Windows x86_64), free-threaded wheels for 3.14t only, and a Pyodide wheel; an sdist carrying the dependency pin and file-following record; the full suite on Linux and a smoke test on every other wheel; PyPI trusted publishing. Not yet (Derrick, 2026-11-27). 0.0.1 (2026-12-19, `docs/releasing.md`): the stable-ABI wheels, the sdist and a smoke test of each wheel, published from GitHub Releases with trusted publishing; the free-threaded and Pyodide wheels wait.
- **R2 Area reviews.** After the MVP and S2c, before the MVP profiling pass S3 (Derrick, 2026-11-27): two to six Astra reviewers, one per area of the code, looking for bugs and code to clean up; each finding checked against the code, the accepted ones fixed with tests; then S3 profiles the result.
- **S Scale pass.** Runs at 1M and 10M patches, and fixes for what they show. It includes the full benchmark rerun from phase B: the ledger, dascore's suite, the scaling and realistic parts, and the lazy and directory comparisons with xdas, under phase B's rules, with the dashboard updated.
- **H Hardening** (Derrick, 2026-11-23: stored for later, not scheduled). After the measurements and before D5, in this order:
  1. dascore's own test suite run with `dc` swapped for dasrust.
  2. A real-data corpus compared reader by reader.
  3. `cargo-fuzz` on the native readers, plus an `unsafe` audit and Miri.
  4. Index concurrency and crash safety: two writers, `kill -9` mid-update, 3.14t threads.

  Once CI exists:
  - soak and leak runs;
  - `cargo llvm-cov` and `cargo-mutants`: `--in-diff` as a phase gate, whole modules overnight, survivors read as generator gaps;
  - old-index compatibility;
  - the boundary suite on each built wheel;
  - a nightly run against dascore dev;
  - automatic shrinking of failing chains.

## Measures

- Boundary tests pass for the MVP API.
- The ledger tracks dasrust against dascore dev, with no regressions.
- Lines of Python in `python/dasrust`.
- Memory per lazy member stays near today's: about 26 bytes for an array of many sources and 9 for an index-backed member, at 1e6 members (Derrick, 2026-11-25: "just don't let it balloon too much from here"); a stage that raises it by more than about 20% says why.
