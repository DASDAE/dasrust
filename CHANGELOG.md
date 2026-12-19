# Changelog

Every notable change to DASRust: the Python package `dasrust` on PyPI, and the crates `dasrust` and `dasrust-core` on crates.io, released together at one version. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 0.1 any release may change any API; each change is listed here.

## [Unreleased]

### Python package

- Fixed: `Spool.io.to_xarray` refuses a directory's file of labels off the grid from the index, without reading it and giving its `SnapWarning` first, as dascore does (#20).
- Fixed: a process whose `scan` or `scan_to_df` raised while its progress bar was showing no longer hangs at exit (#19).

### Rust API

- `Patch::pass_filter`: dascore's Butterworth filter along a dimension, its limits plain numbers or numbers of units, its sections designed in Rust.
- `Patch::notch_filter`: dascore's notch at a frequency along one or more dimensions.
- `Patch::detrend`, `demean`, `standardize`, `normalize`, `taper`, `differentiate` and `integrate`: dascore's methods of those names, samples missing (NaN) included.
- `Patch::decimate`, `interpolate` and `resample`: dascore's methods of those names, `interpolate` linear only, and `resample` with no window.
- `Patch::hilbert`, `envelope`, `stalta`, `dft` and `idft`: dascore's methods of those names, `dft` with dascore's `output="FFT"` only.
- `Data` and `Patch` hold complex samples, viewed as `Complex<f32>` or `Complex<f64>`, which the crate re-exports.
- `Patch::stft` and `istft`: dascore's methods of those names, for real data along one dimension.
- `Patch::correlate`: dascore's method of that name, with sources among the patch's own traces.
- `Data` and `Patch` hold complex samples, viewed as `Complex<f32>` or `Complex<f64>`, which the crate re-exports. `Element` covers them, so it no longer implies `ArrowNativeType`: name that bound beside it where it is needed.

## [0.0.1] - 2026-12-19

The first release.

### Python package

`import dasrust as dc` stands in for `import dascore as dc` on dascore 1.0.0b1, the release it depends on and is tested against. Its API is the one listed in `docs/mvp_api.md`; the rest of dascore's namespace is dascore's own.

- Coordinates, coordinate managers, patches and spools are dasrust's classes, subclassing dascore's, with their selection, planning and lazy data in Rust.
- Spools of patches, files and directories, with dasrust's own index of a directory, kept beside dascore's; `select`, `chunk`, `chunk_plan`, `cut`, `get_contents`, `get_gaps` and the rest of the spool API.
- `read`, `scan`, `scan_to_df` and `get_format` for every format: natively where the engine has a kernel (miniSEED, SAC, SEG-Y, TDMS and the HDF5 DAS formats), through dascore's readers otherwise. A built-in reader is native only while the installed dascore is 1.0.0b1.
- Lazy arrays: a spool over files hands out patches whose data is read when first used, and dascore's processing chains on them in the engine, as the `dasrust` array backend.
- Unit strings read in Rust as dascore reads them, and patches printed as dascore prints them.
- xarray conversion of patches and spools.

### Rust API

The crate `dasrust` reads, selects and holds patches with no Python, giving dascore's answers. `dasrust-core` is its engine, internal, with no stable API of its own.

- `read`, `scan` and `get_format`: miniSEED, SAC and the other formats the engine reads natively, their data lazy.
- `Patch`: built from the caller's data, owned or read in place from the caller's memory; `select` and `iselect` by value and by sample, `transpose`, `update_attrs`, and views of the data.
- `Spool`: memory spools of patches, with `select` by attrs, coordinate ranges and text codes, `iselect`, and `merge` along a dimension, as `spool.chunk(time=None)` merges.
- Directory spools are not in the Rust API yet: its spools hold patches in memory.

[Unreleased]: https://github.com/DASDAE/dasrust/compare/v0.0.1...HEAD
[0.0.1]: https://github.com/DASDAE/dasrust/releases/tag/v0.0.1
