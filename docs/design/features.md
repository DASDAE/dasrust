# The core's Cargo features

`dasrust-core` builds whole by default, as the bindings and the fuzz targets use it. A crate that builds on the core for its coordinates or its kernels turns the default features off and names the parts it needs: each feature brings its modules and their dependencies, and nothing else changes. Without `parallel`, or on wasm, the pool is the calling thread, with the same results.

| feature | what it holds | implies | dependencies |
|---|---|---|---|
| `index` | `index`, a directory's index in SQLite; `values::glob`, SQLite's GLOB, with the string coordinates' `glob` and the catalog's `AttrTest::Glob` | | `rusqlite`, SQLite bundled (C) |
| `kernels` | `kernels`, the compute kernels; the lazy fill that runs them (`lazy::fill`, `jobs`, `chain_jobs`) | | `ndarray`, `realfft`, `rustfft` |
| `readers` | `io`: the formats' detectors and native kernels, and HDF5 read without the C library | `kernels` | `libmseed`, `hdf5-reader`, `flate2` |
| `parallel` | the pool's threads, and the kernels' parallel paths | | `rayon` (and ndarray's parallel iterators) |

The build without features holds the data model: coordinates, managers, values, the relation, the catalog, the planner, assembly, the pool, and lazy recipes, which compose without reading. The index needs the recipes' rows and sources, not the fill, so it implies nothing.

The pool's threads are the build script's `threaded` cfg: `parallel` on, for a target that has threads. A kernel splits its lanes, rows or blocks across them past `PARALLEL` items, each written by one task as the calling thread writes it alone; its reductions over the parts are of booleans, or of extremes in a fixed order. So a build without the threads gives the same results, and `cargo test --no-default-features --features readers` checks the kernels on the calling thread.
