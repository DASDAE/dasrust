# Changelog

Every notable change to DASRust: the Python package `dasrust` on PyPI, and the crates `dasrust` and `dasrust-core` on crates.io, released together at one version. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 0.1 any release may change any API; each change is listed here.

## [Unreleased]

### Python package

- A spool's first read leaves a directory index that exists as it stands, whichever of the Python package and the Rust API built or added to it: under the decode the index records, it scans and writes nothing, and only `update()` does. A directory with no index still gets one on the first read.
- A directory index made by an earlier version is built again at its first use, in the user's cache where the directory cannot be written.
- Over an index the Rust API built, `update(paths=...)` reads those paths alone, with no warning, and an update of a read-only archive with nothing changed succeeds, writing nothing.
- An update of an index that cannot be written names it: `InvalidIndexError`, "Cannot write the index …/.dasrust_index.sqlite3: attempt to write a readonly database".
- Fixed: `Spool.io.to_xarray` refuses a directory's file of labels off the grid from the index, without reading it and giving its `SnapWarning` first, as dascore does (#20).
- Fixed: a process whose `scan` or `scan_to_df` raised while its progress bar was showing no longer hangs at exit (#19).
- Fixed: MiniSEED files of rates such as 1/60, 1/3 and 200/3 Hz are read and indexed, whatever their length (#30). The step is the fraction the file states, by factor and multiplier, as the rate or period in floating point stands for it, or as the decimal of a blockette 100's single precision, where it was the decimal of the double, which a grid has no room to count; one such channel made a whole file unreadable, as it does in dascore. A measured rate of many digits is stepped by to within a nanosecond over the trace.
- The traces of MiniSEED and SAC files are labelled by their SEED ids, as DASCore labels them after 1.0.0b1 (DASDAE/dascore#1867): the dimensions are `seed_id` and `time`, the labels `NET.STA.LOC.CHA`, so a merge keeps stations and components apart. `channel` is the channel code, which was `seed_channel`; it numbered the traces before. The `tag` is empty, and the attrs `mseed_encoding` and `mseed_record_length` are gone. Select a trace by its place with `select(seed_id=(0, 1), samples=True)`, and correlate every pair of three with `correlate(seed_id=[0, 1, 2], samples=True)`, as `correlate` takes no labels of text, nor `None` for all of them. `select(tag="*HHZ")` finds no trace any more, and a spool selects by no code or label: `select(channel="HHZ")`, `station` and `seed_id` raise there, as in DASCore. Select on each patch, `patch.select(channel="HHZ")` or `patch.select(seed_id="*HHZ")`, which is empty where the patch has no such trace, or the files of a directory by name, `select(source_path="*HHZ*")`. An index made before is built again.
- Fixed: in a directory of files with several stations each, stations could be missing from a merge without a message. It happened to a merge, a selection and a second merge of one directory spool (`chunk`, `select`, `chunk`), where files hold three or more labels along a dimension of text (DASDAE files along `station`, say): only the first and the last label were kept, and the samples of those between were left out. A channel whose label is NaN (a distance not known, say) was left out of such a merge in the same way. Every one is kept now. DASCore 1.0.0b1 leaves them out too.
- Fixed: a MiniSEED patch whose samples are not read yet is refused where records of another station were added to its file in the meantime, until the spool is updated (#103), and in the Rust API where another file of its size and time took its place. It gave that station's samples under its own label. The `source_patch_key` names its traces by a digest of their ids.
- Fixed: `select(time=...)` and then `concatenate` along a dimension of text gives the patch, where it raised `CoordError`, "String coordinates do not support range selection."
- A coordinate of text refuses a number, which equals none of its labels, and a range, with an error that says what selects there, and takes a range open at both ends for every label.
- Fixed: `get_contents` states the `data_id` that a patch under a hive folder (`station=ANMO/`) has once it is loaded, and `select(data_id=...)` finds the patch by it. Both had the file's, so a selection by the patch's own id found nothing, as in DASCore 1.0.0b1 (DASDAE/dascore#1839).
- Fixed: a MiniSEED file with records at 0 Hz, as a digitizer's log beside its waveforms, is read without them, with a warning that names their channels. The whole file was refused.
- A continuous recording in one MiniSEED file is read as one patch (#45). A record goes on the one before it that ends within half a sample of its start, where dascore starts a patch at a record a nanosecond or more off the grid, so that a version 2 file of 30 or 99.98 Hz was about a patch a record. The patch has the first record's start and the rate the file states; where its clock drifts from that rate by more than a fifth of a sample over the file, the step is taken from the first record's start to the last one's end, so that `chunk` joins the files of a recording as before, no sample lost. The components of one digitizer in a file are given one such step. The patches' `source_patch_key` and ids are no longer dascore's. An index made with dascore's MiniSEED reader is scanned again for the native one, and the reverse.
- Fixed: the channels of a MiniSEED patch share all that it states once. A channel a file holds twice over the same time, as one of overlapping windows of events does, is read as two patches, which `chunk` joins; it was two rows of one, as in dascore, which joined with no other patch of the channel. Stations of integers and of floats are in patches of their own, not in one of doubles, and one that keeps the rate it states is not given the step fitted to another's clock. The attr `mseed_publication_version` is there only where all the patch's records agree. `source_patch_key` names the sample type, and an index made before is built again.
- Fixed: a MiniSEED 2 file whose station or network code is blank, named `.mseed`, `.msd` or `.miniseed`, is read without being told its format (#29). Its codes are empty.
- Fixed: on Windows, a directory spool's patches and `get_contents` rows carry the `origin_id` and `data_id` that `read`, `scan` and dascore give the same file. The engine hashed each file's verbatim path (`\\?\C:\data\a.h5`) where dascore hashes the path Python resolves (`C:\data\a.h5`, and `\\server\share\a.h5` on a share or a network drive).
- Fixed: on Windows, paths are spelled as dascore spells them: the `get_contents` of spools added together states each file's path with `/` (`C:/data/a.h5`), and a warning about a file names it with `\`. A `file:///C:/...` source is checked against its file; its read was refused as changed. `update(paths=...)` takes a path under the spool's folder whatever its case.
- Fixed: spools added together list a spool of one file by the path it was given, as dascore does, and `select(source_path=...)` finds it by that. The file's folder was put before it (`sub/sub/a.h5` for `sub/a.h5`).
- Fixed: a MiniSEED channel code of one or two letters, or none, is read as the file holds it, `HZ`, `Z` or empty (#69). `source_id` is as before.
- Fixed: detecting the format of a damaged HDF5 file whose group holds a name with a slash in it no longer panics. Such a file is left to dascore; the Rust API gives an error.

### Rust API

- The names of the traces of miniSEED and SAC files are those of the Python package: `seed_id`, with `channel` the code (`seed_channel` before). `write_mseed` and `write_sac` take `(seed_id, time)`.
- `Patch::write_mseed` and `Spool::write_mseed`: miniSEED 2 or 3, read back as it was given. In version 2 the labels of a patch whose clock drifted can come back up to a fifth of a sample off; version 3 gives them back exactly.
- `Patch::write_sac` and `write_sac_files`: SAC 6 or 7, a file a channel.
- `Merge::length`, with `overlap` and `keep_partial`: `Spool::merge_with` cuts what it joins into windows, as `chunk(time=60, overlap=2)` does.
- `Merge::group` takes the name of a text coordinate too, as a miniSEED patch's `station`: members merge where they hold the same labels in the same order, so stations that start together merge in one call, no sample lost (#41). The Python package's `chunk(group=...)` takes attrs, as dascore's does.
- `Merge::max_drift`, off unless set: members join only where one even grid over the whole merged patch moves no label by more than that many steps, where dascore's rule judges each seam alone and joins steps up to 5 % apart, labels any distance off (#75). `Spool::label_shifts` gives how far a merge moved each patch's labels.
- `Merge::conflict`: `Conflict::Drop` and `Conflict::KeepFirst` merge members whose attrs or coordinates disagree, as dascore's policies do, where 0.0.1 refused them (`Error::NeedsDascore`). Data in several units are still declined.
- `Error::Unwritable`: samples, times and codes a format does not hold are refused, never dropped or rounded unless asked (`round_times`, `round_samples`), but for times within a hundredth of a step, or a microsecond where that is more. Other coordinates, units and attrs are not written.
- Directory spools, with the `index` feature (`features = ["index"]`, not a default): `Spool::open(dir)` and `open_with(dir, &Open)` open the index dasrust's Python keeps for the directory, in the same file, as it stands, or build one where there is none, and `Spool::update()` brings it up to date. An open writes nothing to an index that exists, whatever `Open` asks, save to bring one of an older version up to this one. An update is refused where another has scanned the index again under another decode since the open. They select, merge and load as memory spools do; `skipped()` lists the files that give no member, and why.
- A directory spool's patch is made from its row of the index: its file is opened when its samples are used, and before that only the first file of each distinct set of text labels (and a second of each kind, where files hold one patch each), also where the directory was moved since it was indexed. The windows cut from one file open it once. A file changed since it was indexed is refused when its samples are used, with an error that names `update()`.
- `Open`, `Decode`, `Skipped`, `Error::Decode`, `Kind::InvalidSpool` and `INDEX_VERSION`.
- The members of a directory spool that one file holds, as the windows `merge_with` cuts from it, share one scan of its headers: the 64 files read last are kept open, and one that changed is scanned again.
- `Open::index_path`: the file a directory's index is kept in, as `index=` of the Python package's `spool`, for a shared archive that cannot be written.
- `iter` and `load_all` skip a missing member (`Kind::MissingPatch`), as dascore's iteration skips a `MissingPatchError`, but with no warning where dascore warns "Skipping patch at index k (see #583): …": one a selection left with no sample, and one whose file, rewritten since the index was updated, no longer holds its patch. `get` gives `Kind::MissingPatch` for it. A file that is gone (`Error::Io`, naming it), is of another format now, or holds several patches where the index recorded one (`Error::Declined`, saying so) is an error they do not skip.
- `Query::Labels` selects the labels equal to one of an array, or those where a mask of bools is true, and `Samples::Positions` the samples at any of these positions, as dascore's `select` reads arrays. `Samples` is no longer `Copy`.
- `Patch::pass_filter`: dascore's Butterworth filter along a dimension, its limits plain numbers or numbers of units, its sections designed in Rust.
- `Patch::notch_filter`: dascore's notch at a frequency along one or more dimensions.
- `Patch::detrend`, `demean`, `standardize`, `normalize`, `taper`, `differentiate` and `integrate`: dascore's methods of those names, samples missing (NaN) included.
- `Patch::decimate`, `interpolate` and `resample`: dascore's methods of those names, `interpolate` linear only, and `resample` with no window. They keep what dascore rounds: the fractions of a nanosecond of a step, the period asked for on long records, times past float64's precision, and float32 samples in the recursive filter (`docs/deviations.md`).
- `Patch::hilbert`, `envelope`, `stalta`, `dft` and `idft`: dascore's methods of those names, `dft` with dascore's `output="FFT"` only.
- `Data` and `Patch` hold complex samples, viewed as `Complex<f32>` or `Complex<f64>`, which the crate re-exports. `Element` covers them, so it no longer implies `ArrowNativeType`: name that bound beside it where it is needed.
- `read`, `scan` and directory spools give a continuous recording in one miniSEED file as one patch, as the Python package does (#45). `Spool::write_mseed` refuses members of one source that touch to less than half a step but more than a hundredth, which would be read back as one patch off their times, unless `round_times` is set.
- Fixed: a miniSEED 2 file whose station or network code is blank reads, whatever its name; `read` said that no reader claims it (#29).
- Fixed: a miniSEED channel code of one or two letters, or none, is read as the file holds it, as in the Python package, and written.
- Fixed: `Error::Declined` reads as a sentence where a native reader declines a file over one of the engine's refusals (#31). The engine's message is filled, as for a miniSEED 3 file whose time grid passes the `datetime64[ns]` range; it showed the message's template and arguments. An AP Sensing file whose positions lie further apart than their integer type holds is declined for `positions whose span wraps`; it showed the refusal's Rust debug form.
- `Patch::stft` and `istft`: dascore's methods of those names, for real data along one dimension.
- `Patch::correlate`: dascore's method of that name, with sources among the patch's own traces.
- Fixed: a damaged record in a merged patch raises `Error::Declined`, naming the file and what is wrong in it. The error said that dascore reads a part of the array, where a later read of the same file had succeeded.
- Fixed: merging, loading and reading the merged patch of a recording of many pieces took time with the square of their number. 100,000 miniSEED records of one channel merge and load in seconds.
- Fixed: a `Spool` of patches read from files no longer keeps every member's samples once they are used. A spool keeps nothing that a member reads, joins or computes: the patch that `get` or `iter` hands out does. Keep the patch to use it twice, or make a spool of `load_all()`'s patches to keep them all. Members in memory are shared as before.
- `array`, `times` and `durations`: the coordinate of an array's labels, evenly spaced ones of one dimension held as their grid (#35).
- `same_coords`: whether two coordinate managers are equal, as dascore's `==` compares them (#35).
- `set_threads`: the size of the engine's pool, set before it starts (#35).
- `read_bytes(name, bytes)`: the patches of a file whose bytes are in memory, as in a web page, where there is no file to open. It reads every format `read` does, and its samples are loaded.
- Fixed: `read`, `scan` and directory spools take MiniSEED's exact rates, as the Python package does, and `write_mseed` writes them (#30).
- `Backend::Lazy`, by `Patch::set_backend` or `Spool::set_backend`: the methods of a patch check their arguments and state their result at the call, and compute when its samples are first used, whatever the dtype. `Backend::Memory`, as before, is the default. `Patch::is_pending` and `Data::is_pending` tell what waits, and `Error::Step` names the step that fails.
- `Patch::computed`: a processing step of a caller's own, computed when the patch's methods are.
- `Data::in_place` asks only that nothing writes the samples while they are read: during a call on what is made of them, or while a view lives. It asked that nothing write them for as long as any patch made of them lived, which no holder of another library's array can promise.
- `pass_filter`, `notch_filter`, `decimate`, `detrend` and `normalize(window=)` are faster and hold less memory beside their result, their samples the same bit for bit. The channels of a patch are spread over every thread, where each eight took one: a day of three channels at 100 Hz filters in 0.12 s where it took 0.37 s, on 8 cores. The Python package gains as much, but for `normalize(window=)`, which is dascore's own there.
- Fixed: on Windows, `read`, `scan` and directory spools give the ids dascore gives, hashed from the path Python resolves, not the verbatim one (`\\?\C:\data\a.h5`). Of an index 0.0.1 wrote, the rows `Spool::update` keeps show the ids they had until dasrust's Python updates it.
- `Patch::update_coords` adds coordinates, puts new ones in place of old and drops them, as dascore's method of that name does; `CoordChange` says which. A dimension's limits (`time_min`, `time_max`, `time_step`) are refused: give its labels.
- Fixed: `range` spells its units as `array` does, `"meter"` as `m`. An array of times in a patch's history is printed in its own unit, and one of float32 numbers with a float32's digits, as numpy prints them.
- `correlate` takes 14 % less time on average, in Python too: it transforms its traces at an even length of factors up to 5, where the one SciPy gives may be odd, which took up to 2.5 times as long. `dasrust_core::kernels::spectral::transform_length` gives such a length.
- `stalta` is faster and holds less memory, its ratios the same: a day at 100 Hz takes 0.08 s and 69 MB, its result, where it took 0.24 s and 345 MB. A window sum or mean at every sample takes a third of the memory. Transforms (`dft`, `envelope`, `whiten`, `correlate`, `stft`) along a few long channels that lie across memory no longer make room for 64. The Python package gains as much.
- `detrend` and `demean` in time of a patch laid out time by channel take less than half the time from 24 channels on, their samples the same bit for bit, and `detrend` holds no copy of its channels: 400,000 samples of 100 channels take 0.15 s, where they took 0.74 s. The Python package gains as much.
- `dasrust_core::kernels`, for Rust programs that hold a lane of samples: `detect::Stalta::of_squares` (STA/LTA of the squares, `of_squares_apart` with windows that end apart, as the delayed STA/LTA's), `filter::Sections::filter_lane` and `level::detrend` (both in place) take slices, with no array around them.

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
