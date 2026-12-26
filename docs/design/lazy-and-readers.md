# D2/D4 design: lazy arrays, the buffer-fill engine and readers

What this covers: dascore's lazy arrays and array sources at the pinned dev commit aa861252, rebuilt in Rust, and the native readers that fill them. Ground truth: `.scratch/dascore-aa861252/dascore/lazy/*` (3,587 lines), `core/source.py` (295), `io/core.py` (FiberIO, detection, scan, read; 2,749), `io/utils.py` (`stored_coord`, windows) and `utils/io.py` (resources). The earlier engine's `fill.rs`, `h5.rs`, `h5tree.rs`, `h5detect.rs`, `dasdae.rs`, the PRODML and Febus jobs, the uncommitted Terra15 kernel (`.scratch/history/terra15-wip.diff`), and the native-reader rules in `STATUS-p3b.md` and `STATUS-p6a.md` are the reference. Line numbers below are in dascore's files.

## 1. What dascore has

| piece | role | what it supports |
|---|---|---|
| `ArraySource` (source.py 36) | where one stored array is, or the constant that fills it | path, format, version, key; `windows` (half-open per axis), `shape`, `dtype`, `extent`; `filled` + `value` (constant; NaN allowed); `origin_id`; byte layout (`offsets`, `chunk_rows`, `mtime_ns`, `size_bytes`, excluded from equality); `[...]` composes step-1 slices; `data_id` (`H("window", [base, windows])`, a constant hashes its contents); `load`, `__array__`, `to_dict`/`from_dict` |
| `Recipe` (recipe.py 248) | an array made of members, each "this window of this source fills this box" | `from_source`, `from_sources(starts, axis, shape, dtype, cast_via)`; `[...]` (step-1 slices, clipped lazily through a view); `transpose`; `concat`, `stack`; `rechunk(bounds, axis)`; `validate` (boxes inside, no overlap, full cover, windows inside sources, canonical order); `load`; `data_id` invariant to how the array is cut (identity.py, at most 16 cut axes) |
| `RecipeTable` | the columnar storage many recipes share | members (source row, cast) and a flat ragged placement table (`out_start`, `out_stop`, `src_axis`, `src_start`, `src_extent`), dictionary-encoded sources |
| `Recipe.load` | the read | validate; coalesce abutting windows of one source (read.py 66, runs cut every 16 MB); constants first; then one resource at a time through `_open_array_reader`; each member cast once (`cast_via` when stated), placed with numpy assignment |
| `LazyArray` (array.py 54) | a recipe plus pending operations, under the `lazy` backend | shape, dtype, `data_id` of the last step; `load` and `__array__` (each call reads again); `__bool__` loads; no indexing or transpose of its own; `join` by recipes when nothing is pending and dtypes agree, otherwise the `numpy_fallback` setting decides |
| `chain`, `contract`, `kernels`, `execute` | lazy processing | per-op chunk contracts (`needs`, `apply`); `chunk_boxes` by `lazy_block_size`; `read_schedule`; `compute` checks each step's stated shape and dtype |
| `Patch` | holds data | a `Recipe` passed as data becomes `LazyArray(recipe)` (patch.py 192); `_source` records where the data came from; `set_backend("lazy")` builds a recipe from `_source`; `load()` returns the patch itself when its data are already in memory |

Patches read by `dc.read`, or taken from a spool, hold numpy arrays. Only `set_backend("lazy")` gives a `LazyArray`. Merged spool outputs are read as one `Recipe` when the index describes every member (patch_assembly.py 869), and otherwise streamed into a preallocated buffer.

## 2. The lazy array model in Rust (`dasrust-core/src/lazy/`)

### 2.1 Sources

```rust
enum Source {
    Stored { path, format, version, key, extent: Vec<u64>, dtype: DType, origin_id,
             layout: Option<Layout>, stat: Option<(i64 /*mtime_ns*/, u64 /*size*/)> },
    Constant { value: Num, dtype: DType },       // NaN kept; bool, uint, int, float ≤ 8 bytes only
    Memory { buffer: Borrowed, dtype: DType },   // a numpy array a live patch holds, borrowed with its strides
}
struct Layout { offsets: Vec<u64>, chunk_rows: u64 }   // contiguous rows by byte offset
```

`Memory` is new. A merge of live patches becomes a recipe like any other, and its members are copied with the GIL released; dascore instead streams loaded patches into a buffer. `dasrust-py` owns the borrowed buffer: it holds the Python object and its buffer view, strides included, for the recipe's lifetime, so a strided array is read in place. The array a patch holds is read-only, but its memory may also belong to a writable array elsewhere (a patch built from `base[:, ::2]` leaves `base` writable). The contract is numpy's own for kernels that release the GIL: a write to that memory during a fill gives unspecified values in the output. Nothing is snapshotted.

### 2.2 Recipes

A recipe is members in struct-of-arrays form, shared between views as dascore's `RecipeTable` is:

| member column | meaning |
|---|---|
| `source` | index into the source table (dictionary of distinct sources) |
| `out_start`, `out_stop` | the box in the output, per output axis |
| `src_axis` | the source axis each output axis reads, or −1 for an inserted axis of length 1 |
| `src_start` | the window's start on each source axis |
| `cast` | none, or a `cast_via` dtype the samples pass through |
| `scale` | none, or a factor applied in the output's float type (Febus, scaled integers) |

A recipe's base holds its members as a list of shared chunks (`lazy/members.rs`), each a run of members held as columns (`lazy/chunk.rs`, `lazy/columns.rs`): an integer column as runs of arithmetic sequences, so a run of equal-size members laid end to end is a start and a step and a column of one value is that value; what repeats (format, version, key, dtype, cast) as dictionary codes; texts (paths, ids) in one buffer under the root they share, and 32-character hex ids as their 16 bytes. A block of at most 16 sources keeps them whole. A chunk's output merged from one index's rows keeps, for each member, only its row of that index (`patch_row`, never handed to another patch: dascore's `patch_row_floor`), and a fill asks the index for the rows its window touches in one query (`lazy/rows.rs`, `index/rows.rs`); the array holds the index open, so it reads after its spool is gone. Whatever needs members (a fill, an id, a join that copies) makes the plain members of the window it needs, so validation, coalescing, identity and the fill read members as before.

| operation | rule (dascore's unless noted) | cost |
|---|---|---|
| `slice(box)` | step-1 slices per axis, trailing axes optional; members clipped, windows moved by what was clipped, missed members dropped; done lazily through a view, so chained slices compose to one clip | O(members touched), via binary search on the canonical order |
| `transpose(order)` | permutes the output axes; members untouched | O(1) |
| `squeeze(axis)`, `expand(axis)` | drop or insert a length-1 axis through `src_axis` (new: dascore's recipe has neither, so `Patch.squeeze` and `append_dims` stay lazy) | O(1) |
| `concat(recipes, axis)` | boxes offset along `axis`; output dtype the members' promotion (`np.result_type` order stated). Arrays whose members are whole slabs laid along `axis` share their chunks, each narrowed to the view, moved and clipped along `axis`; an array of fewer than 16 members is copied into a chunk with its neighbours | O(chunks) for slabs, else O(members) |
| merges from index rows | one member per row of an index, laid end to end, built from the rows' columns (`lazy/laid.rs`) | O(members), nothing made per member |
| `stack(recipes, axis)` | `expand` and then `concat` | O(members) |
| `rechunk(bounds, axis)` | cut at ascending bounds into a sequence of pieces (`LazyArray.rechunk`), each a slice made when asked for; overlapping or empty pieces refused (`NotImplementedError`), out-of-range bounds refused (`ParameterError`). dascore's cuts full-width slabs only; dasrust's any layout | O(1), and O(log members) a piece |
| `validate` | boxes inside the output, pairwise disjoint (the sweep in `fill.rs`), covering every sample, windows inside their sources, canonical order; first failure → `ParameterError` with dascore's text | O(m log m) |
| `coalesce` | abutting windows of one source with one cast and axis map merge into one member along one axis, up to 16 MB a run, only across "smooth" numeric casts (`can_cast(same_kind)`) | O(members) |
| `data_id` | ported byte for byte from `lazy/identity.py`: members grouped by what they read, each group's region reduced to its canonical form, digest under the `dascore-lazy-blocks` tag; refuses more than 16 cut axes | cached per recipe |

The output's dtype and shape are stored rather than derived, so a recipe that selects nothing still knows what it is. A hole is an explicit `Constant` member, never an uncovered region, so no fill reads uninitialized memory. P4b's cast warning came from exactly that.

### 2.3 Dtypes

- A member is cast once from its stored dtype to the output's, so joins do not round at each step. `cast_via` reproduces a buffer that did round.
- Native casts cover what numpy's `same_kind` allows between numeric kinds (int widening, int → float, float32 → float64), `scale` in the output float type as numpy's `astype(t) * scale`, and byte order swaps of big-endian stores. P6a declined big-endian reads; swapping is cheap and keeps them native.
- Any other cast (float → int, to bool, complex, string data) returns the member's block to Python, which applies numpy's `astype`, then copies it into place. numpy's own rounding and overflow rules stay numpy's.

## 3. The numpy protocol, and how a lazy array sits in a patch

### 3.1 `dasrust.LazyArray`

A frozen pyclass over one recipe, read-only and numpy-like:

| member | behaviour |
|---|---|
| `shape`, `dtype`, `ndim`, `size`, `nbytes`, `__len__` | from the recipe, no read; `len()` of a 0-d array raises `TypeError("len() of unsized object")` |
| `__getitem__` | unfilled, a tuple of step-1 slices and ellipsis gives another `LazyArray`; filled, a numpy view of the cached array; anything else (ints, steps, arrays, masks) loads and indexes the loaded array with numpy |
| `T`, `transpose(*axes)` | lazy until filled, then a numpy view of the cached array |
| `__array__(dtype=None, copy=None)` | loads once and caches the read-only ndarray; `dtype` casts the cached array; `copy=False` with a cast raises as numpy does |
| `__bool__` | loads (as dascore's does) |
| `data_id` | the recipe's id |
| `__repr__` | `LazyArray(shape=..., dtype=...)` |
| pickling | pickles the loaded array: a patch carries its data across processes, as dascore's do |

It has no `__array_namespace__`, so dascore's `backend_name` reads it as numpy (`dascore.utils.array_api.backend_name`: unknown array-likes fall back to numpy's namespace). The cache is a once-cell in `dasrust-py`, so concurrent `.data` calls fill once.

Once filled, an array answers from its cache: the recipe operations the patch methods use (`slice`, `transpose`, `squeeze`, `expand`, §2.2) give numpy views over the cached ndarray, with it as their base. Only an unfilled array composes on the recipe, so data a process already holds is never read from the file again.

A known limit: lazy arrays are untracked by the cycle collector, since a rechunk makes millions, so a cycle through one (an ndarray subclass it was made of that refers back to it) is never collected.

### 3.2 In a `dasrust.Patch`

The table describes the engine's `LazyArray`, used by opted-out spool reads and existing patches. The default `lazy[dasrust]` path holds an engine `Array` and chains steps as `processing-compat.md` §5 describes. Fresh file reads under `lazy` or `lazy[X]`, for X other than dasrust, instead retain the selected backend's `ArrayBackend.from_source` / `from_recipe` result: dascore's own `LazyArray` and `Recipe`. Their `data` stays lazy, metadata updates retain pending steps, and loading uses `dascore.lazy.execute.compute` and X's `run_chain`. Chunk and concatenate use dascore's lazy joins; fills use `dascore.utils.patch_assembly.fill_on_grid`, including its lazy fallback policy.

| touchpoint (dascore) | with a lazy array |
|---|---|
| `patch._data` | the `LazyArray` |
| `patch.data` (the property processing calls in `PatchProcessor._run`) | overridden by `dasrust.Patch` (`_engine.patch_data`): fills once, returns the cached read-only ndarray |
| `patch.dtype`, `shape`, `drop_data()`, `backend` | no read; `backend == "numpy"`, as dascore says of a read patch |
| `patch._source` | dascore's `ArraySource`, given at construction as dascore's readers give it; `select` narrows it as dascore's does |
| metadata-only operations (`update_attrs`, `rename_coords`, `set_units`, `drop_coords`, `update` without data, ...) | carry `_data` through `Patch._reattach`/`Patch._new_like` (from `PatchProcessor._run`), still lazy, on the patch's backend (dasrust's `_reattach` puts it back, as `drop_data` states the one a lazy backend computes on) |
| `select`, `unselect`, `order`, `isel`, `sel`, `transpose`, `squeeze`, `append_dims` | `dasrust.Patch` holds them as `_engine.Lazily(dascore's method)`: on unread data, dascore's own operation runs once with its kernel handed the unread `LazyArray`. The kernels' step-1 windows (and one index array of consecutive positions), `np.transpose`, `np.squeeze`, `np.reshape` adding trailing axes of length 1 and `np.broadcast_to` its own shape compose on the recipe, through `__getitem__`, the methods and `__array_function__`; any other index or shape reads once. Read: numpy views of the cached array (§3.1), so nothing is read again |
| `load()` | dascore's: `_is_lazy` asks `BaseLazyArray` (dascore's interface), so `load` reads and returns the patch in memory under the same id |
| `set_backend("numpy")` | `to_backend` sees a numpy array-like and hands the patch back, unread |
| `set_backend("lazy")` on an existing engine lazy array | keeps that array unread; it does not convert an existing engine recipe or chain into dascore's recipe |
| `equals`, `repr`, pickling | read the data, as dascore's do |
| an operation dascore's lazy backend defers by its chunk contract (`abs`, filters, ...) | on an existing engine `LazyArray`, reads once and runs the computing backend's kernel; fresh foreign-lazy reads and the default engine backend record steps through their respective lazy machinery |

For the engine `LazyArray`, a computing kernel receives `patch.data`, a plain read-only ndarray, and the gate subset runs unchanged. Windows, transposes, squeezes and metadata operations before the first `.data` read nothing, and the final read fills only the window. After the first `.data`, a `select` costs what it costs dascore: a view.

## 4. The buffer-fill engine (`lazy/fill.rs`, `lazy/jobs.rs`)

### 4.1 One fill

1. `dasrust-py` allocates the output with `numpy.empty(shape, dtype)`, takes a writable C-contiguous buffer view (abi3, no numpy crate needed), and hands the pointer, length and item size to core as `Dest`.
2. Core validates the recipe (§2.2). Every output sample then belongs to exactly one member, which is what makes parallel writes into one buffer sound.
3. Core coalesces, then turns members into jobs. The job unit is a run of stored chunks, not a file: a chunked dataset's members split into runs of chunks, and a contiguous dataset's at the 16 MB coalescing unit (§2.2). Constants and memory copies are jobs too. Each file is opened once per fill, and its jobs share the handle.
4. With the GIL released, the engine pool (below) runs the jobs. A job:
   - fills constants in Rust;
   - copies memory sources, following their strides;
   - for a stored source with a native kernel, asks the kernel to map `(key, windows, dtype)` onto stored blocks (dataset, windows, box, scale), then reads them:
     - straight into place with `pread` when the box is one stretch of the output and the dataset is unfiltered in whole-row chunks, or contiguous;
     - for gzip and shuffle, `pread` of each chunk's compressed bytes (address and size from the chunk index the kernel reads for `Layout`), inflated and unshuffled on the pool, straight into the output where the chunk maps to one box, else through a per-thread scratch buffer;
     - otherwise through the HDF5 crate's hyperslab read and a strided copy.
5. Members no native kernel reads (other formats, declined windows) queue to the calling thread. It reattaches, reads each resource group through `dascore.io.core._open_array_reader(source)`, casts with numpy where needed, and copies into the box. It serves that queue while the workers run, as `walk.rs` served format checks, so dascore's ContextVar config is visible to those reads.
6. The buffer is marked read-only and cached in the `LazyArray`.

**The engine pool.** The engine has one rayon pool, shared by fills, walks, scans, read-ahead and coordinate kernels. Its size comes from a dasrust setting or an environment variable, with a conservative default inside a worker process (`map` with a client), so N workers do not each start a full pool. Every ledger row records the thread count it ran with. On Pyodide the pool is the calling thread.

### 4.2 Failure and change

- A native job that meets something the kernel does not map (an unknown filter, a window past the stored extent, another dtype) declines that member alone, which is then read by dascore's reader inside the same fill.
- An I/O error raises `OSError` from the fill.
- Each stored source carries the `(mtime_ns, size)` its metadata were read under. The fill stats each distinct file once. If the stat changed (a miniSEED file under the kernel's keys may grow), a spool row's member falls back as dascore's `_sources_unchanged` does for index-fed merges. A patch whose own metadata came from that file raises `PatchError` saying the file changed after the patch was read from it and should be read again. This is a deviation (decisions).

### 4.3 Why it is fast

The earlier engine measured the native fill at 0.10 s of a 0.26 s 200-file merge, with the rest Python per member: coordinates rebuilt from rows, and attrs. Here output coordinates and attrs come from the plan (spool.md §4), and the fill is the only per-member work, so a merged read approaches the disk. The estimate is the 400-file merge at 504 → ~60 ms, to measure.

### 4.4 Read-ahead

`Spool.iterate(max_in_flight=n)` and `map` without a client start the next `n` rows' fills on the engine pool (§4.1) as each patch is handed out. `.data` on a patch whose fill is running waits for it. Memory is bounded by `n` patches in flight, per process; inside a worker the pool's conservative default keeps read-ahead from multiplying threads. This replaces dascore's prefetch thread for native sources; Python-read members of a prefetched patch are read when the calling thread next serves the queue.

## 5. Readers

### 5.1 The registry of native kernels

```rust
pub trait Kernel: Sync {
    fn stands_for(&self) -> &'static [(&'static str, &'static str)];  // dascore (format, version) pairs
    fn detect(&self, file: &H5File) -> Answer;                       // Claim(version) | No | Ask
    fn metadata(&self, file: &H5File, ctx: &ReadCtx) -> Result<Vec<PatchMeta>, Decline>;
    fn jobs(&self, file: &H5File, key: &str, windows: &[(u64, u64)], dtype: DType)
        -> Result<Vec<Job>, Decline>;
}
```

| kernel | stands for (dascore readers) | scan and read |
|---|---|---|
| `dasdae` | DASDAE 1, 2 | native for files the current writer makes; legacy PyTables groups decline |
| `prodml` | PRODML 2.0, 2.1 (Sintela ONYX is PRODML), PRODML_FLAT 1 | native |
| `febus` | febus 1, 2; febus_bsl_h5 1; febus_mtx_h5 1; febus_t1 1 | native |
| `terra15` | TERRA15 4, 5, 6 | native |
| `sac`, `tdms`, `segy` (D6b, on `io/bytes.rs`) | SAC 6, 7; TDMS 4713; segy 0.0, 0.100, 1.0, 2.0, 2.1 | native; layouts read by rules not reproduced decline |
| `arrow` (on `arrow-ipc`) | DASARROW 1 | native; the rare values of §5.5 decline |
| `mseed` (on `libmseed`) | MSEED 2, 3 | native; files dascore's reader refuses, identifiers past ASCII, and text grouped with numbers decline |
| detectors only | ai4eps, ap_sensing, asdf, dashdf5, dasvader, gdr, h5simple, neubrex_das, neubrex_rfs, nokia_h5, odh4, optodas 7–11, puniu, silixa_h5 1–3, uptech, xdas, netcdf_cf, netcdf_nocf (29 detectors in all) | dascore's FiberIO |

MiniSEED crates (surveyed December 2026): `mseed`, `libmseed-sys` and `miniseed` bind the C libmseed; `crust-mseed`, `miniseed-rs` and `mseedio` are pure-Rust codecs of their own. `libmseed` 0.1.4 is EarthScope's pure-Rust port of the C library that pymseed, dascore's reader, binds, so its record parsing, Steim decoding and source identifiers follow the reader's. It covers miniSEED 2 and 3, Steim-1 and Steim-2, int16, int32, float32, float64 and text payloads, and version 3 CRCs. The kernel splits identifiers into codes itself, byte by byte as the C library does.

DASCore's Arrow patches are read by offset: the schema's message or the footer, the head of each record batch, and the values of the batches a window reaches. Of `arrow-ipc` the kernel takes the types of Arrow's metadata; the crate's own readers load every batch whole. Compressed batches, which DASCore writes only when asked, are decoded by `lz4_flex` and `ruzstd`, both in Rust, so a build needs no C compiler and a browser reads the same files. Of 16 MiB of values, on one thread, they decode LZ4 at 1.7 to 10 GB/s and zstd at 0.2 GB/s, where the C libraries reach 3.4 to 13 and 1.2 to 1.5; batches are decoded in parallel.

OptoDAS, Sintela and Silixa H5 join later in D4, each with a full kernel. `docs/follows.toml` records the dascore source files each kernel follows. At a pin move, `scripts/pin_changes.py OLD NEW --repo /path/to/dascore` lists changes to those files and borrowed modules for inspection. The engine states the release it is written against (`PIN` in `crates/dasrust-py/src/io/eligible.rs`), and a test checks that `pyproject.toml` pins the same one; native readers require that release installed, its version equal to the pin as PEP 440 compares them (a local part aside). A kernel's `PatchMeta` holds:

- dims and coordinates, built with the D1 core, including the reader snap helper (`dascore.io.utils.stored_coord`, rule 3, `step_from_rate`, `step_from_interval`), which D1 must add as `coords/stored.rs`;
- an attrs payload: the attrs class's import path, which of its constructors the reader calls (`from_dict`, `model_validate` or the class itself), and typed field values;
- dtype, shape, key and byte layout;
- the warnings it would emit, held until the kernel succeeds.

### 5.2 Detection: parity with `get_format`

dascore decides the order, and the engine only answers steps of it.

1. The edge asks dascore for the readers in detection order: `FiberIO.manager.yield_fiberio(format, version, extension, fiber_io_hint, input_type)` (`dascore.io.core._FiberIOManager.yield_fiberio`). That covers format and version hints, the previous file's reader as a hint unless `after` or a `before` forbids it, extension preference, catch-alls last, newest version first, then name, then `before`/`after` moves and plugins.
2. Each reader becomes a step:
   - `Native(kernel)`: a built-in dascore class the registry stands for, the class dascore's module defines at its name, while the installed dascore is the pinned commit (checked once at import, from dascore's version; off the pin every format goes through FiberIO, with one warning at import). Methods replaced on a built-in are not followed (decided 2026-11-22; `docs/deviations.md`); a plugin or a subclass is `Python`.
   - `RuledOut`: a built-in reader whose check at offset 0 contradicts the HDF5 signature, and which has no detector here. These are FEBUS_G1_CSV, NETCDF3, NOKIAOFDR, PICKLE, RSF, SENTEK, SINTELA_BINARY, SINTELA_PROTOBUF, SR4731, WAV and WITSML; P6a checked them (with DASARROW, MSEED, SEGY and TDMS, which have detectors since) over 42 HDF5 files under 15 extensions, 13,230 calls, with no claim. None claims a file with a miniSEED header or an Arrow file either. On any other file a ruled-out step is dascore's.
   - `Python` otherwise.
3. The engine opens the file and walks the steps. A file is HDF5 where the signature is at offset 0, and not HDF5 where libhdf5 finds it nowhere (offset 0, then each power of two from 512); one holding it past a userblock goes to dascore from the start. A `Claim` answers. `No` moves on, as does `RuledOut` on an HDF5, a miniSEED or an Arrow file. `Ask`, a `Python` step, or a `RuledOut` step on any other file, before any claim makes the whole call dascore's `get_format`, so its errors and warnings are dascore's. On a file that is not HDF5 the HDF5 detectors say no (h5py cannot open it, which detection reads as no) and the byte detectors (SAC, TDMS, SEG-Y, MiniSEED, Arrow patches) read its bytes.
4. Step lists are cached per `(format, version, extension, hint, input_type)` within a call or scan.

Each detector reads only what its Python detector reads and answers as it would, including the cases where the Python detector raises (that is a `No`). It reproduces `str()` of numpy values, `unbyte`, one-element unpacking, and `float()` of plain decimal text. It answers `Ask` for:

- what it does not decide: netCDF and XDAS variable parsing, CF conventions, h5simple on netCDF;
- soft or external links and dense link storage on its path;
- string arrays where read, other float notations;
- Febus sources stating different versions, where Python's answer follows set order.

The names each detector checks are Rust constants, and a test asserts they equal the dascore readers' constants at the pin. P6a passed them in from Python at run time.

### 5.3 Scans and the index update

`dc.scan` and `dc.scan_to_df` are dascore's own functions, run with the engine answering for the built-in readers through dascore's `Readers` hook (§6): dascore walks, hints, summarizes and reports, and the engine detects each file's format and gives the metadata of each file a kernel reads (a `PatchMeta` each, its attrs validated by the reader's class), which dascore stamps (§5.4).

An index update is the engine's alone, file by file with no Python call per file:

1. **Walk.** `index/walk.rs`, with dascore's indexer rules.
2. **Detect, then read.** Each unit is detected natively in walk order, the previous file's reader hinted (§5.2); dascore's detection order is asked once per extension and hint. Kernels read the chosen units' metadata.
3. **Attrs.** The payloads of the whole update are gathered by attrs class and validated with one `TypeAdapter(list[cls])` call per class, which runs the class's validators on every item; a batch that fails is validated item by item, and a unit whose attrs do not validate is dascore's to scan and report. The validated dumps are typed by `_extract_attrs`' rules (`io/attrs.rs`).
4. **Ids.** `origin_id` and `data_id` are stamped in Rust by the rules of `_stamp_source_ids` (`values/ids/read.rs`, `io/stamp.rs`): the source identity (canonical path, size, mtime, ordinal or key, format, version), a stored origin id and the data id beside it where the validated attrs hold them, and the decode's operation id where they record what was snapped.
5. **Records.** Coordinates become definitions from the engine's own coordinates; no summary or `PatchMeta` object is made. Units no kernel reads go to dascore's scan, iterated as `_iter_scan_steps` (what `dascore.scan` iterates), so a scan that stops says the input it had reached, and to `summaries_to_records`.

### 5.4 Reads

`dc.read` is dascore's `read`, the format and version found natively first, run under the `Readers` hook: dascore selects, filters, checks and stamps, and the engine gives the metadata and fills each window `FiberIO.read` asks for.

A read's or a scan's stamp is dascore's `_stamp_source_ids`, on the metadata the engine prepared, from the stat dascore takes before the read: each patch's source names its dataset and, where the dataset is plainly laid out, its byte offsets with the stat the engine took opening the file, which dascore keeps where the two stats agree. The snap a read or scan takes by default is dascore's `_default_snap`, from the metadata method the reader's class holds, a replacement's included; the engine's update and spool rows take the same. The engine's own stamp (`io/stamp.rs`), by the same rules, serves the update (step 4 of §5.3) and the spool rows below.

A spool row of a file a kernel reads is read natively (`io/row.rs`) where no trim is passed down, or its key is positional (whose read is the whole source): as `FileResolver.resolve` reads it, the row's path against the root, under the recorded format, version and key and the directory's decode. The metadata are the update's (`meta::found`); every patch of the file validates by its class, as the metadata dascore is given do, and the key must pick exactly one. Its attrs are stamped as a read's are, so the class's validators run as often and see what they see in dascore. The read runs under the directory's `max_shift`, validators included. Its source is the stamped one, anchored, and its data a lazy array of that source. Hive path attrs then override. The Python left per row is those validations and the patch object (`ArraySource`, the `Patch` constructor in `operation_context`). Rows with trims, and files the kernel declines, go through dascore's `FileResolver` under the hook.

### 5.5 Declines

Declining is a normal, silent answer: the whole file goes to dascore's FiberIO, with no warning from the engine, and no second native attempt.

| level | declined |
|---|---|
| file | truncated, writer-open (superblock v2/v3), base address, changed while opened |
| layout | groups listed in creation order (when iterated); soft or external links in new-style groups; dense link storage |
| values | attr values h5py maps differently: compound, enum other than bool, reference, float16, Null dataspace, vlen sequences, empty arrays; datasets of compound, array, opaque, reference, bitfield or vlen types |
| DASDAE | legacy patch groups (no `__attrs_coords_separate__`: every PyTables-written file and pickled attr); missing version; a dataset among patch groups; a group named like a node; undeclared coordinate nodes; a dangling soft link in an old-style group (dascore crashes there, so the native kernel declines to match, unlike P3b) |
| PRODML | compound `GaugeLength` (both readers then fail alike) |
| Febus | a zone dataset that is not 3-D; any zone that may hold power spectral density (a dataset name holding PSD, or `DataDomain` [4, 3, 13]), which dascore skips with a warning, or refuses where no time series remain |
| MiniSEED | what dascore's reader refuses, but for what is left out with a warning (a last record cut short, a recording in an encoding not read beside others that are): a failed CRC, a rate below 0 or not finite (records at 0 Hz are left out), a version 2 record without blockette 1000, an encoding mapped to no dtype, a start the C library refuses (a year before 1678 as the header states it, or exactly 1902-001T00:00:00, version 2's on its BTIME before any correction), on a record of no samples too; and identifiers past ASCII |
| Arrow patch | what dascore's reader refuses; messages as Arrow wrote them before 0.15; labels of half floats, or of text wider than 1024 characters; a blank dimension stepped by a fraction; an attr that is an array or an object |
| per read | a window the kernel cannot place: that member is read by dascore inside the fill (§4.2) |

### 5.6 dascore objects into dasrust, without copying data

| dascore | dasrust | data | coordinates | attrs |
|---|---|---|---|---|
| `Patch` | `dasrust.Patch` | the ndarray by reference (dascore already marked it read-only) | D1's conversion from `runs` and `sources`; label stores borrow dascore's read-only arrays (a D1 `Store::Borrowed` variant), ids kept, nothing rehashed | the `PatchAttrs` instance by reference |
| `PatchMeta` | `dasrust.PatchMeta` | — | as above | as above |
| `PatchSummary` | `dasrust.PatchSummary` | — | `CoordSummary` fields read natively | by reference; typed values from a cached `model_dump()` |
| `Spool` (from `dascore.read`) | a memory spool of converted patches | | | |
| `ArraySource` | `Source::Stored` | | | |

## 6. The FiberIO bridge

dascore's `Readers` (`dascore.core.provider`, #1764) are where dascore asks another package before its own readers: `get_format(manager, format, version, hint)` for a resource's format, `prepare_read(fiber_io, manager, snap, keys)` for what `FiberIO._prepare_read` gives (the metadata and a loader of the arrays), and `reads(fiber_io, manager)`, whether `prepare_read` answers for a file, so a scan hands it over unopened; None (or False) leaves each to dascore, which resolves the snap and stamps the ids itself. `reading_with(readers)` makes them active for a block. `dasrust-py/src/io/provider.rs` gives the engine's answers for the built-ins it stands for, and `read`, `scan`, `scan_to_df` and the spool rows not read natively (§5.4) run dascore's functions under it. `write` converts the spool to dascore objects once and calls dascore's writer. Native readers can be switched off for a block with `dasrust.native_readers(False)`, a context manager over a ContextVar, for parity tests and as an escape hatch.

## 7. Module layout

```
dasrust-core/src/lazy/   source.rs, block.rs (members made plain), columns.rs, chunk.rs (members as columns), members.rs
                       (a recipe's chunks), laid.rs (members laid from index rows' columns), rows.rs (members as index rows),
                       recipe.rs (view, slice, transpose, squeeze/expand),
                       join.rs (concat; stack, rechunk to come), validate.rs, coalesce.rs, identity.rs, cast.rs,
                       jobs.rs, fill.rs, error.rs, prefetch.rs (to come)
dasrust-core/src/io/     file.rs (a file opened natively, HDF5 or bytes), bytes.rs (typed headers and sample blocks),
                       h5/ (open.rs, tree.rs, values.rs, layout.rs, read.rs), detect/ (steps.rs, ruled_out.rs, binary.rs, sac.rs,
                       hdf5/ with one file per HDF5 format), kernels/ (sac.rs, mseed/, tdms.rs, segy.rs, hdf5/ with dasdae.rs,
                       prodml.rs, febus.rs, terra15.rs, ...)
dasrust-py/src/          lazy/ (array.rs: LazyArray; memory.rs: borrowed sources; dascore.rs: dascore's recipes, sources and
                       lazy arrays read off their frames; host.rs: the fill's host), patch.rs (the data property, Lazily),
                       io.rs (Host bridge, payload validation cache)
python/dasrust/          io/core.py, core/patch.py (the data property and the Lazily methods as class attributes),
                       lazy/ (the namespace and array.py, forwarding the engine's LazyArray)
```

## 8. Migration map: the earlier kernels

| earlier (lines) | verdict | home | pyo3 to strip | tests rewritten as boundary tests |
|---|---|---|---|---|
| `fill.rs` (112) | keep `place` and the box sweep; `Dest` typed by `DType`; errors become core errors | `lazy/fill.rs` | `PyResult` in `check_boxes` | box checks (outside, overlap, 5,050 pairs) as Rust tests; `TestFillChecks` cases as fills through `LazyArray` |
| `h5.rs` (475) | keep the value mapping and decoders; Python conversions move to `dasrust-py` | `io/h5/values.rs` | `scalar_py`, `value_py`, `attrs_py` (20 refs) | every attribute of every registry HDF5 file against h5py's value (P3b's 2,059 attrs) |
| `h5tree.rs` (1,326) | split. Keep open checks, lazy tree, stored layout and reads. Drop the h5py facade (`H5Tree` pyclass, KeyError mimicry, `H5Declined` as a `BaseException`, Python attribute shims). Fill jobs move to `lazy/jobs.rs` | `io/h5/{open,tree,layout,read}.rs` | 56 refs, the whole Python section | the Terra15 WIP's `TestLayouts` (every numeric dataset's layout and chunks equal h5py's), now against h5py directly |
| `h5detect.rs` (817) | keep the 29 detectors; names become constants | `io/detect/hdf5/*.rs` | `H5Detectors` pyclass, Python-passed names (14 refs) | P6a's detection parity: 42 files × 37 readers (1,554 answers), five extensions, near misses (98 skeletons, 3,626 answers), markers merged in pairs (2,331), shapes, order cases |
| `dasdae.rs` (932) | redesign: the full mapping in Rust (attrs payloads, coordinates through D1, summaries); keep the parse and decline rules | `io/kernels/hdf5/dasdae.rs` | `DasdaeFile` pyclass, `parse_dasdae`/`fill_dasdae`, Python-built coordinates (53 refs) | P3b's parity: 6 registry files (declined) and 24 writer files × native and forced dascore |
| PRODML (`_native_jobs`, Python in dascore's branch) | redesign: metadata mapping and jobs in Rust | `io/kernels/hdf5/prodml.rs` | — | P6a's 39 cases: 6 registry files, writer files, edited layouts, window fills |
| Febus (jobs built from `_flatten_febus_info` in Python) | redesign: the (block, row, distance) cube jobs in Rust | `io/kernels/hdf5/febus.rs` | — | P6a's 20 cases, NaN-aware data comparison |
| Terra15 WIP (diff) | redesign: finish in Rust. Keep its two fixes: a v4 layout's chunk dims carry the element size as a last dim, and a string or compound dataset declines a plain layout | `io/kernels/hdf5/terra15.rs`, `io/h5/layout.rs` | — | `terra15-wip-test.py`'s cases (four registry files incl. an unfinished one, edited layouts) |
| `dascore/io/h5native.py` facade, `_native_parity.py` | drop the facade; the parity helper's comparisons become `tests/io/parity.py`, comparing against dascore itself rather than against forced-Python dascore | `tests/io/` | — | — |
| `fetch.rs` | not part of the lazy path: SQLite parameters and fetched columns (spool.md §6) | — | — | — |

## 9. Boundary test plan

Every case runs through `boundary.both` (dascore vs dasrust) and, for native formats, also as dasrust with `native_readers(False)`.

**Detection (`get_format`)**

- Every registry HDF5 file under the extensions "", .h5, .hdf5, .nc, .xyz: native answer equals dascore's, and every non-netCDF file is answered natively under some order.
- Near misses generated from the small files' skeletons: one checked name removed, version attrs of 11 types, format markers of 4 types, rank-checked datasets of other ranks, two formats' markers merged.
- Order: a plugin reader ahead (→ dascore), a class posing as a built-in (→ dascore), the previous file's hint, `before`/`after`.
- Ordered choice in scans: ambiguous consecutive files (two formats claiming one file, after a file of each), and the same transitions across a 64-file batch boundary.
- Eligibility: a built-in reader with replaced metadata and array methods still read natively; off the pin, every format through FiberIO.
- Files: not HDF5, userblock, truncated, wrong extension.

**Scans**

- Each registry file of each native format, writer-made DASDAE and PRODML files, and edited layouts. Compared: `dc.scan` summaries (every field of `flat_dump`), `scan_to_df` frames, warnings and on_error behaviour.
- A mixed directory of all formats plus junk files, scanned and indexed.
- The attrs cache: summaries' `.attrs` equal dascore's, `model_dump()` equal.

**Reads**

- `dc.read` patches (data bytes, coordinates, attrs, ids) for each file.
- Time-selected, distance-selected, `samples=True` and `relative=True` reads; `source_patch_key` and attr filters.
- Every patch's data through a directory spool; a merged `chunk(time=None)` over many files.

**Lazy data**

- Generated recipes over stored DASDAE datasets (contiguous, chunked, gzip+shuffle), constants (including NaN), memory arrays and Python-only formats mixed in one recipe.
- Seeded chains of slice, transpose, squeeze, expand, concat, stack and rechunk.
- Compared with numpy applying the same operations to the loaded array; `data_id` equal to dascore's `Recipe.data_id` for the same recipe built through dascore's public `Recipe`/`ArraySource` API.

**Fill invariants**

- Poisoned `numpy.empty` (signaling NaN, 0x5A, 0xA5): every output byte identical under each poison and no runtime warning, over contiguous, gap and overlap layouts of float32, float64 and int16 members (P4b's 111 cases, extended to recipes).
- Results byte-identical with 1 and N threads, and gzip and shuffle chunks inflated on the pool equal to the crate's read.
- Strided memory sources fill as numpy copies them.
- A Python thread makes progress during a 1 GB fill (GIL released).
- A file changed after metadata were read (stat check and fallback).
- A declined window read by dascore inside a native fill.

**Patch integration**

- `spool[i].data` equals dascore's, and `spool[i].select(...)` reads only the window (engine read counters).
- After `spool[i].data`, `select`, `transpose` and `squeeze` read nothing more (engine read counters).
- Metadata-only operations on a lazy patch read nothing.
- The processing gate subset run on lazy patches equals dascore's.
- `set_backend("lazy")` on a dasrust patch equals dascore's.

**Bench rows** (dascore column), one benchmark at a time:

- `get_format` per file for each native format;
- `dc.scan` and `dc.read` per file on 400 writer-made DASDAE files and on copies of each format's registry files;
- the 400-file merged read;
- dir 3k fresh scan and read all;
- a mixed-format directory's fresh index;
- `spool[i].select(...).data` against dascore;
- `spool[i].data` then 100 selects, against dascore.

Each row records the engine's thread count (§4.1).

## 10. Oddities (matched unless decided otherwise)

1. **`LazyArray.__array__` re-reads.** dascore's reads and computes again on every call; dasrust caches the first read. Timing only.
2. **`LazyArray.__bool__` loads** the array to answer.
3. **Step-1 slices only.** `ArraySource` raises `TypeError` for any other index and `Recipe` raises `ParameterError`.
4. **16 cut axes.** `Recipe.data_id` refuses a recipe cut on more than 16 distinct axes.
5. **Detector errors read as "not this format".** dascore's `get_format` swallows every exception but `PermissionError` from a detector, so a reader bug looks like an unknown format.
6. **Order-dependent detection.** The previous file's reader is tried first, so when two formats claim one file, the answer depends on the file before it in a scan.
7. **Legacy DASDAE everywhere.** Every DASDAE file in the test data is a legacy PyTables file, so the native DASDAE kernel only ever reads files the current writer makes.
8. **Writer-open files.** A file another process holds open: h5py's locking refuses it, and the engine can only detect the writer flag from superblock v2 on. A v0 file mid-write is read as it is on disk (a deviation).
9. **`None` windows.** `read_array` must accept `None` entries in `windows`, because the framework passes them.
10. **gzip speed.** On one thread, the HDF5 crate's pure-Rust deflate read a 69 MB gzip PRODML file in 328 ms against libhdf5's 303 ms (P6a). The fill inflates gzip chunks on the pool instead (§4.1).

## 11. Open decisions

1. **Patch data model.** `_data` holds the engine's `LazyArray`, and `.data` fills once and returns a read-only ndarray, so dascore's processing always sees numpy and `backend` stays `"numpy"`. Patch-core methods and metadata operations stay lazy.
2. **When spool patches read.** Spool rows stay lazy until `.data`, with a stat check that raises if the file changed after the patch was made, but for a miniSEED file that has only grown (a deviation), while `dc.read` fills at once. The alternative is filling at `spool[i]`, as dascore reads then, which gives up lazy `spool[i].select(...)`.
3. **Native kernels are complete Rust mappings** (detection, attrs payloads, coordinates, summaries, jobs), and the h5py facade that ran dascore's reader code goes. With the facade, DASDAE scans stayed at 0.31 ms/file (dascore 2.62) against an estimated ~0.1 ms fully native, and each patch would also have to be converted from dascore's objects.
4. **Attrs validation.** A kernel emits typed payloads, and Python validates each distinct payload once through the reader's own constructor. The alternative is re-implementing each vendor attrs class's validation in Rust.
5. **Legacy DASDAE stays declined**; unpickling needs Python anyway.
6. **`set_backend("lazy")`.** A file spool set to a foreign lazy backend before reading uses dascore's `LazyArray` and executor. Setting the backend of an existing engine array keeps the conversion behavior documented in `docs/deviations.md`.
7. **Native-reader switch** named `dasrust.native_readers(False)`, a context manager, since dascore's config cannot take new fields.
8. **HDF5 crate.** hdf5-reader 0.13 (P3b's pick: the only crate matching h5py on every DASDAE file, 2–5x faster than the next), with a faster deflate backend tried for gzip files.
9. **`dc.scan`'s walk** becomes a mode of the engine walk, with its own rules tested at the boundary.
10. **Big-endian stored data** is swapped natively rather than declined.
11. **D1 additions this design needs:** `coords/stored.rs` (the reader snap helper) and a borrowed label store, so converted dascore coordinates do not copy their labels.

## Decided (2026-11-21)

- Spool patches stay lazy until `.data`. If the source file has changed since its metadata were read, `.data` raises `PatchError`, but for a miniSEED file that has only grown. This is a deviation from dascore, logged with its test; the maintainers may still choose to fill at `spool[i]` instead.
- Vendor attrs are validated in Python through the reader's own attrs constructor, once per distinct payload.
- Legacy PyTables DASDAE stays with dascore's reader. Big-endian data is byte-swapped natively.
- The native switch is a dasrust config value, so a test can force dascore's readers.
- D1 gains borrowing label stores and the readers' stored-label helper.
- All the oddities in section 10 are matched.

### Revised after the design review (2026-11-21)

- Memory sources are borrowed with their strides; a write to aliased memory during a fill gives unspecified values, numpy's contract for kernels that release the GIL, and nothing is snapshotted (§2.1).
- A filled lazy array answers slices, transposes, squeezes and expands as numpy views of its cache; only an unfilled one composes on the recipe (§3.1, §3.2).
- Fill jobs are runs of stored chunks; gzip and shuffle chunks are read with `pread` and inflated on the pool (§4.1).
- One engine pool, sized by a dasrust setting or an environment variable, with a conservative default in worker processes; ledger rows record the thread count (§4.1, §4.4, §9).
- A built-in reader is native by its class and the pin, checked once at import; replaced methods are not followed (§5.1, §5.2).
- Scans compute detector answers in parallel, choose readers in walk order with the updated hint, then dispatch metadata work (§5.3).
