# Changelog

Every notable change to DASRust: the Python package `dasrust` on PyPI, and the crates `dasrust` and `dasrust-core` on crates.io, released together at one version. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 0.1 any release may change any API; each change is listed here.

## [Unreleased]

dasrust reads, selects and joins recordings of fibre-optic cables and seismic stations. It is written in Rust and is used from Python in place of dascore, or from Rust programs without Python. In 0.0.2:

- **Seismic files are read as they come.** A continuous recording is one patch, whatever its sampling rate. Archives named by day (SDS), unusual station codes and older encodings work, and a trace keeps its station's name.
- **Live data:** `dc.stream` takes packets as they arrive, hands out windows and writes files.
- **The Rust API can process and write:** filters, spectra, correlation, resampling and more, as dascore computes them; miniSEED and SAC files; folders with an index.
- **Windows of large files** come many times faster.
- **Before you upgrade:** seismic traces lie along `seed_id`, no longer `channel`, and an index of a folder is built again at its first use.

### Python package

What you may have to change:

- The traces of miniSEED and SAC files lie along `seed_id`, with labels `NET.STA.LOC.CHA`, as in DASCore after 1.0.0b1 ([DASDAE/dascore#1867](https://github.com/DASDAE/dascore/pull/1867)). They lay along `channel` and were numbered. `channel` now holds the channel code, which was `seed_channel`.
- `chunk` keeps the traces of different stations apart. It could join them where they were numbered alike.
- `spool.select(tag="*HHZ")` finds no trace any more or raises an error, as such patches have no `tag`; the attrs `mseed_encoding` and `mseed_record_length` are gone too. A spool doesn't select by `channel`, `station` or `seed_id` either. Select on the patch, `patch.select(channel="HHZ")`, or the files by name, `spool.select(source_path="*HHZ*")`.
- `correlate` takes traces along `seed_id` by their places: `patch.correlate(seed_id=[0, 1], samples=True)`.
- The index of a folder is built again at its first use, in your cache where the folder can't be written. A program that still has 0.0.1 can't use it afterwards.
- An index is also built again, with a warning, when its spool is first read under `native_readers(False)`, back again, or with another dascore, as it is for another `snap`. `dc.spool(folder, index=...)` keeps a second one elsewhere.
- numpy 2.5, pandas 3.1 and pydantic 2.12 are the lowest versions.
- `integer_wrapping()` and `set_integer_wrapping()` are gone. Whole numbers too large for their type are an error, which says how to convert them.
- A coordinate of text refuses a number, which it ignored. The error says what selects there.
- A warning about a file points to your line that reads it. A filter by `module="dascore..."` no longer catches it: filter by `message` or `category`.
- The `source_patch_key`, `origin_id` and `data_id` of patches from miniSEED files change, and on Windows the ids of all files. Don't compare them with those stored under 0.0.1.
- On the lazy dasrust backend float32 samples below 1e-30 lose accuracy (below 1e-19 in `correlate`), and a result of zero can have either sign.

New:

- `dc.stream(source, keep=3600)` keeps the last hour of live data: `windows(time, overlap)` gives complete windows as they pass, `spool()` all that is kept, and `save(folder)` writes files that `dc.spool` reads. See [`docs/streaming.md`](https://github.com/DASDAE/dasrust/blob/main/docs/streaming.md).
- DASCore's Arrow files (`.arrow`, `.arrows`) are read without pyarrow.
- On the lazy backend, filters and other common steps on whole numbers wait until the data are used, as those on floats did ([#72]).

Repaired, in miniSEED files:

- A continuous recording is one patch at any rate ([#45]). One of 30 or 99.98 Hz came in many pieces. Where the clock drifted by more than a fifth of a sample, the step is fitted to the recording, and `sample_rate` keeps the stated rate.
- Rates such as 1/3, 1/60 and 200/3 Hz are read ([#30]).
- A folder's files are read whatever their names, as in SDS archives (`XX.ANMO.00.HHZ.D.2023.318`). They needed another package, or came in pieces.
- Files whose station or network codes are blank, in lower case or hold a hyphen, or whose first record holds no samples, are recognised without being told the format ([#29]). `update(retry_unreadable=True)` takes them into an old index.
- Channel codes of one or two letters are read as they are ([#69]).
- One channel in an unknown encoding no longer costs the whole file ([#63]). It is left out with a warning, as are a digitizer's log records at 0 Hz. Encodings 12, 13, 14, 16, 30 and 32 can be read.
- A channel that a file holds twice over the same time is two patches, which `chunk` joins. Stations of integers and of floats are in patches of their own.
- Files that had records added since the folder was indexed are refused until `update()`, and no longer give another station's samples ([#103]).

Repaired, elsewhere:

- Stations or channels could be missing after `chunk`, `select` and `chunk` again on files with three or more labels of text, or the merge failed. All are kept, also a channel whose distance is NaN.
- Where `chunk` joins single samples along a descending dimension, they match their labels ([#88]). They were in the opposite order.
- `select(time=...)` and then `concatenate` along a dimension of text works. It raised a `CoordError`.
- `get_contents` states the `data_id` that a patch in a folder such as `station=ANMO/` has, and `select(data_id=...)` finds it.
- A file's patch without samples can be read. `select` with an empty array of text on numbers gives nothing instead of an error ([#90]), and a spool holds a patch whose time is empty and has a step that is a fraction ([#61]).
- A program no longer hangs where `scan` fails under a progress bar ([#19]), or where a process is forked while the engine starts.
- Finding the format of a damaged HDF5 file no longer panics.
- `Spool.io.to_xarray` refuses unevenly spaced samples of a folder without reading the file first ([#20]).
- Spools added together list a file by the path you gave. On Windows, paths are spelled as dascore spells them.

Faster, with less memory:

- Windows of a miniSEED file that has not just been written: 0.8 ms in place of 15 for 10 minutes out of a day of three channels at 100 Hz ([#108]). On Windows as before.
- Loading samples of miniSEED takes little more memory than the samples, a peak of 33 MiB in place of 57 for a channel of that day ([#111]).

### Rust API

What you may have to change:

- `Error::Undecided` is gone. A file that the Rust API does not read gives `Error::Unsupported`, which names it, and `get_format` gives `None` for one of no known format.
- The names of seismic traces are those of the Python package: `seed_id`, and `channel` for the code.
- `Samples` is no longer `Copy`, as it can hold a list of positions. `Element` no longer implies `ArrowNativeType`, as samples can be complex.
- Along every dimension but time, a merge moves no label by more than a fifth of a step, unless told otherwise ([#75]). It joined channels 1 m and 1.04 m apart on one grid, 20 m off at the end of a kilometre. `Merge::max_drift(f64::INFINITY)` gives the old rule. To bridge a gap there by `tolerance`, set a `max_drift` too.
- A spool no longer keeps the samples that its patches have read: the patch does, as long as it lives. Keep the patch to use it twice. Patches in memory are shared as before.
- The messages of errors are other ones, in words of the Rust API: match on `Error` and `kind()`, not on their text. A list of labels for a spool's coordinate of numbers has the kind `InvalidSpoolQuery`, which was `Parameter`.
- `range` spells `meter` as `m`.

New:

- **Processing,** each method as dascore's of the same name:
  - filters and tapers: `pass_filter`, `notch_filter`, `taper`, `whiten`;
  - levels: `detrend`, `demean`, `standardize`, `normalize`;
  - sampling: `decimate`, `resample`, `interpolate` (linear);
  - calculus: `integrate`, `differentiate`;
  - spectra: `dft`, `idft`, `stft`, `istft`, `hilbert`, `envelope`;
  - detection and arrays: `stalta`, `correlate` (with `max_lag`), `dispersion_phase_shift`.
- **Writing:** `write_mseed` (versions 2 and 3) of patches and spools, `write_sac` and `write_sac_files`. Samples, times and codes that a format can't hold are refused, `Error::Unwritable`, unless you ask for rounding; other coordinates and attrs are left out.
- **Folders,** with the feature `index`: `Spool::open`, `open_with` and `update`; `skipped()` lists the files left out, and why. The index is apart from the Python package's, and each needs its own `update()`. `Open::index_path` keeps it elsewhere.
- **Live data:** `Stream`, with `windows` and `batches`.
- **Windows and merges:** `Merge::length`, `overlap` and `keep_partial` cut windows; `align` starts them at the same times in every record; `max_drift` limits how far labels move; `group` also takes a text coordinate such as `station` ([#41]); `Conflict::Drop` and `Conflict::KeepFirst` settle attrs and extra coordinates that disagree. `Spool::concatenate` puts many stations into one patch.
- **Reading:** `Spool::read(paths)`; `read_bytes` for files in memory, as in a web page; DASCore's Arrow files.
- **Lazy patches:** under `Backend::Lazy` steps are computed when their samples are used. `is_pending` and `pending_steps` tell what waits, `working_bytes` about how much memory it takes, and `Patch::computed` adds a step of your own.
- **Selections** by lists and masks: `Query::Labels`, `Samples::Positions`.
- **Building patches:** `array`, `times`, `durations`, `update_coords` and `same_coords` ([#35]); `set_threads`; complex samples. `Data::in_place` asks that nothing writes your samples only while they are read.

Repaired:

- The miniSEED repairs of the Python package. `Spool::skipped` names what is left out; `read` leaves it out without a word.
- Joining twice as many pieces of a recording could take four times as long. 100,000 records take seconds now.
- A miniSEED file overwritten before its samples were loaded could give the new samples under the old labels ([#124]).
- A damaged record in a merged patch, and a file that a reader declines, are named in the error ([#31]).
- Ids and paths on Windows are dascore's.
- A program without Python no longer piles up warnings that nobody reads ([#98]).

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
[#19]: https://github.com/DASDAE/dasrust/issues/19
[#20]: https://github.com/DASDAE/dasrust/issues/20
[#29]: https://github.com/DASDAE/dasrust/issues/29
[#30]: https://github.com/DASDAE/dasrust/issues/30
[#31]: https://github.com/DASDAE/dasrust/issues/31
[#35]: https://github.com/DASDAE/dasrust/issues/35
[#41]: https://github.com/DASDAE/dasrust/issues/41
[#45]: https://github.com/DASDAE/dasrust/issues/45
[#61]: https://github.com/DASDAE/dasrust/issues/61
[#63]: https://github.com/DASDAE/dasrust/issues/63
[#69]: https://github.com/DASDAE/dasrust/issues/69
[#72]: https://github.com/DASDAE/dasrust/issues/72
[#75]: https://github.com/DASDAE/dasrust/issues/75
[#88]: https://github.com/DASDAE/dasrust/issues/88
[#90]: https://github.com/DASDAE/dasrust/issues/90
[#98]: https://github.com/DASDAE/dasrust/issues/98
[#103]: https://github.com/DASDAE/dasrust/issues/103
[#108]: https://github.com/DASDAE/dasrust/issues/108
[#111]: https://github.com/DASDAE/dasrust/issues/111
[#124]: https://github.com/DASDAE/dasrust/issues/124
