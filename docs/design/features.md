# The core's Cargo features

`dasrust-core` builds whole by default, as the fuzz targets use it; the bindings name every feature, and `parallel` only off wasm, so their wasm build (Pyodide) builds no rayon. A crate that builds on the core for its coordinates or its kernels turns the default features off and names the parts it needs: each feature brings its modules and their dependencies, and nothing else changes. Without `parallel`, or on wasm, the pool is the calling thread, with the same results.

| feature | what it holds | implies | dependencies |
|---|---|---|---|
| `spool` | the relation (`relation`), in Arrow; the catalog and its selections (`catalog`); the planner (`plan`); assembly (`assemble`) | | `arrow-array`, `arrow-select`, `rustc-hash` |
| `index` | `index`, a directory's index in SQLite, holding the catalog's relation | `spool` | `rusqlite`, SQLite bundled (C), and `serde_json` |
| `kernels` | `kernels`, the compute kernels; the lazy fill that runs them (`lazy::fill`, `jobs`, `chain_jobs`, `output`) | | `ndarray`, `realfft`, `rustfft`, `arrow-buffer` |
| `readers` | `io`: detection, and the native kernels of the formats read as bytes (MiniSEED, SAC, SEG-Y, TDMS), and writing MiniSEED and SAC | `kernels` | `libmseed` |
| `hdf5` | `io::h5`, HDF5 read without the C library; the HDF5 formats' detectors and kernels (`io::detect::hdf5`, `io::kernels::hdf5`) | `readers` | `hdf5-reader` |
| `parallel` | the pool's threads, and the kernels' parallel paths | | `rayon`, off wasm (and ndarray's parallel iterators) |

The build without features holds the data model: coordinates, managers, values, array layouts (`layout`), the pool, and lazy recipes, which compose without reading. Spools are `spool`'s: a crate that reads and computes on patches leaves Arrow out. The index needs the catalog's relation and the recipes' rows and sources, not the fill, so it implies `spool` alone. No build reads a file outside the crate, so the core builds as crates.io packages it; the bindings read the dascore pin from the repository's `pyproject.toml` at build time, with the core's parser (`io/pin.rs`).

Globs (`values::glob`) are in every build, with the string coordinates' `glob` and the catalog's `AttrTest::Glob`: a matcher of SQLite's GLOB rules in Rust, so a build without SQLite matches labels and attrs as the index's SQL matches them, which keeps SQLite's own GLOB. `Glob::unix` reads `[!...]` as a set's complement, as `[^...]` is, where SQLite reads a set holding `!`: the Rust API's reading (dascore#1833), which `glob::sqlite` spells for SQLite's GLOB. Under `index` a seeded test holds both readings to agree with SQLite's, the Unix one through its spelling, over patterns and texts of `*?[]^!-`, non-ASCII, lone surrogates and NUL. No crate matches by these rules: `glob`, `globset`, `glob-match`, `fast-glob` and `wax` read paths, with `[!...]`, braces, escapes or separators; `wildmatch` has no sets; `wildcard` escapes with `\`.

A build with `readers` but not `hdf5` reads no file as HDF5: one starting with the signature is declined at open, as one libhdf5 would refuse is, so it is dascore's. Detection is unchanged otherwise, as every HDF5 format's detector says no to a file that is not HDF5.

The pool's threads are the build script's `threaded` cfg: `parallel` on, for a target that has threads. A kernel splits its lanes, rows or blocks across them past `PARALLEL` items, each written by one task as the calling thread writes it alone; its reductions over the parts are of booleans, or of extremes in a fixed order. Without the threads the pool is one thread, whatever size `set_threads` asks, and splits nothing, so a build without them gives the same results; `cargo test -p dasrust-core --no-default-features --features readers` checks the kernels on the calling thread.

`scripts/check.sh rust` lints the build without features and each feature alone over it (clippy checks as it lints), checks the build without features at the declared minimum Rust, tests it alone and with `spool,readers`, and checks it for `wasm32-unknown-unknown` alone, with `spool` and with `hdf5`. The wasm checks need no C compiler; `index` alone does not build for wasm, since it compiles SQLite's C.

## The Rust API's features

The Rust API (`crates/dasrust`) builds on the core's data model and `kernels`, which fill lazy data, and forwards the rest under the core's names: `spool` for memory spools, `index` for directory spools (P2b), which turns on `readers`, `readers` for `read`, `read_bytes`, `scan` and `get_format` and for writing miniSEED and SAC, `hdf5` for the HDF5 formats, `parallel` for the pool's threads. All but `index` are on by default: it builds the bundled SQLite, so a caller asks for directory spools by name (`features = ["index"]`). A WebAssembly build turns the defaults off and names what it needs short of `index` and `parallel`; the bindings name every feature, and `parallel` only off wasm, as they do the core's. Without `readers`, data is filled from memory and constants alone.

`scripts/check.sh rust` lints the Rust API without features and with each alone, tests it without features and with `spool,readers`, its spools and reads on the calling thread, and checks it for `wasm32-unknown-unknown` with `spool,hdf5`.
