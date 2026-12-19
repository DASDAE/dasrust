# The Rust API (`crates/dasrust`)

`dasrust` is a library crate for Rust callers, seis first. It makes, selects and views patches with no Python and no dascore at run time, and gives dascore's answers. It is a thin facade on `dasrust-core`, the engine the Python bindings also use. The plan it builds on is in the lane's plans folder (`rust-patch-spool-v2.md`, approved 2026-12-19).

## 1. What it is, and what it is not

- **It is** the surface a Rust crate pins: four types (`Patch`, `Data`, `Attrs`, `Error`), constructors for the coordinates a caller states, selection by value and by sample, transposes and attrs updates. It has no pyo3 and depends on the core with its default features; it forwards the core's features once A2 lands them.
- **Its logic is the core's.** Python-free orchestration that the core lacks (select across a manager, reads, building spools) is written in the core, and the facade calls it. Until A2 merges, select's orchestration and the ids it stamps live in the facade (`select.rs`, `ids.rs`), marked to move to the core's `manager::query`. The label and manager builders moved into the core proper (`StringCoord::of_labels`, `manager::build::of_coords`), and the readers' builders call them.
- **It is not** a Python API, and it does not replace the bindings (section 4).
- **Not yet:** spools (P2), masks, value arrays and relative selects, DASDAE reads, writers, units (strings until L4), processing.

## 2. The types

| type | holds | why |
|---|---|---|
| `Patch` | an `Arc` of the coordinates (the core's `CoordManager`), `Attrs` and `Data`; immutable | cheap to clone, shared across threads (`Send + Sync`); every change gives a new patch, as in dascore |
| `Data` | a `lazy::Recipe`, and once in memory a `Dense` (an Arrow buffer, offset, shape and byte strides) cached in a `OnceLock` | the core's own data model: one recipe reads stored arrays, constants and caller memory alike, and slices without reading; a `Dense` is viewed in place |
| `Element` | `f32`, `f64`, `i8`–`i64`, `u8`–`u64` | the types `view::<T>()` gives an `ndarray::ArrayViewD` of, in native byte order |
| `Attrs`, `Value` | names in order to `Null`, `Bool`, `Int`, `Float`, `Str`, `Time` (ns), `Duration` (ns) or `List`; marked complete or raw | complete attrs equal dascore's validated ones, defaults and ids included (reads of formats whose attrs are `PatchAttrs`, section 2.4); raw ones hold only what was stated; any change makes them raw |
| `Query` | `Range`, `Equal` (a label), `In` (labels) or `Glob` (a pattern) | dascore's `select(name=(start, stop))`, `name="label"`, `name=["a", "b"]` and `name="a*"` |
| `Range`, `End` | a range of values: each end open, a time, a duration, an int or a float | both ends kept; a `Range` converts into a `Query` |
| `Samples` | `Range(start, stop)` of sample positions, or `At(index)` | dascore's `select(name=(start, stop), samples=True)` and `select(name=index, samples=True)` |
| `Indexer` | per axis, a span of samples or their positions | `select_indexers` and `iselect_indexers` give them so a caller can index its own array |
| `Error` | `Io`, `Unsupported`, `Declined`, `Undecided`, `Select`, `Shape`, `DType`, `Core`; non-exhaustive | `Core` carries the engine's error, whose message is dascore's; `Unsupported` and `Declined` say why; `Select { kind, message }` is a refusal of select or transpose, `kind` naming dascore's exception (`Coord`, `Parameter`) or Python's `TypeError` (`Type`) |

### 2.1 No copies

- **Caller memory:** `Data::in_place::<T>(region, offset, shape, strides)` takes a `Region`, the core's trait for memory a holder keeps alive. seis implements it on its numpy holder, as the bindings do. The recipe reads the region as a memory source, and the `Dense` is the same bytes through an Arrow buffer that holds the region, so `view` gives the caller's pointer (tested by pointer identity, `tests/caller_memory.rs`).
  - It is `unsafe`. Besides `Region`'s contract (the bytes stay allocated and in place), nothing may write them while a view lives: a view borrows them as a slice, which a fill never does.
  - Memory not aligned for `T`, or with strides that are not whole elements, is filled into a buffer of its own when first viewed.
- **A `Vec`:** `Data::from_vec` takes it into an Arrow buffer without copying.
- **Selection:** `Patch::select` slices the recipe (`Recipe::slice`) and views the `Dense` again over the same buffer. A selection of caller memory still points into it, and a lazy patch stays lazy. Positions in one run (a text match of neighbouring channels) are a slice too. Positions apart are gathered into a buffer of their own, C-ordered, reading only the span they lie in.
- **Transpose:** `Patch::transpose` transposes the recipe (`Recipe::transpose`) and views the `Dense` with its shape and strides permuted; the bytes are not moved, and a lazy patch stays lazy.
- **Lazy data** is filled once, on the first `view` or `load`, by the core's fill.
  - Numbers stored byte-swapped are filled in native order: the recipe's dtype is made native, and the fill swaps. `Data::dtype` of such data is native, where dascore's array keeps the file's byte order.
  - Every read's patches share one `Natives` for the process, the kernels' readers, which the fill reads stored members through. Data made otherwise has none, so a stored member there is refused.

### 2.2 Selection

`select_indexers(&CoordManager, &[(name, Query)])` follows `CoordManager.select_indexers`, and `iselect_indexers(&CoordManager, &[(name, Samples)])` the same with `samples=True`: each queried coordinate's own selection, the queries grouped so each dimension is asked once a round (`manager::select::groups`), each round applied to the coordinates riding the dimension (`manager::select::apply`), and the positions composed on the original grid. `Patch::select` and `Patch::iselect` run them and take the data; `iselect` is `select(..., samples=True)`, not dascore's `isel`. Their rules:

- A name no coordinate has is ignored by `select_indexers`, as dascore's manager ignores it, and refused by `Patch::select` with `UnknownCoordinateError`'s message (`Kind::Parameter`), as `Patch.select` checks names first. A name given twice takes its last query.
- A coordinate of other than one dimension is refused before it is read, with dascore's message (`Kind::Coord`).
- A range's end has the coordinate's kind: `Time` for datetimes, `Duration` for timedeltas, `Int` or `Float` for numbers (a Python int or float, so it takes the labels' dtype). Anything else is `Kind::Type`.
- Text coordinates take `Equal`, `In` and `Glob`. `In` keeps the coordinate's order, not the list's. `Glob` reads a pattern as SQLite's GLOB does (`docs/deviations.md`), with the core's `values::glob`; when A2 puts that behind its `index` feature, this crate turns the feature on. A range on text is refused as dascore refuses it (`Kind::Coord`), and text asked of numbers as dascore refuses a range that is not two values (`Kind::Parameter`), or two labels that do not compare (`Kind::Type`).
- Samples count as a Python slice: an open end, a negative end from the end, an end past the coordinate clipped; `At(-1)` is the last sample. Two coordinates of one dimension asked by samples are refused with dascore's message (`Kind::Coord`).
- A text match or an unsorted coordinate gives positions; `Patch::select` gathers them (2.1).
- Attrs are kept as they are, but the data id (2.3): dascore's attrs no longer hold coordinates.

`Patch::transpose(&[dims])` takes dascore's `transpose(*dims)`: none reverses, `"..."` stands for the dimensions not named, and a missing or unknown dimension is refused with dascore's message (`Kind::Parameter`). `Patch::update_attrs` sets attrs by name, as given.

### 2.3 Ids

dascore stamps a new `data_id` on the patch each of these makes, and keeps `origin_id` and `history`. The Rust API stamps the same ids (`ids.rs`, from the core's `values::ids`):

- **Select:** coordinates equal to the patch's (the core's `reshape::equals`, dascore's `coords == meta.coords`) give the patch itself. Otherwise each axis keeping a span, with no coordinate outside the dimensions changed, gives `window_data_id(base, windows, extent)`; anything else, positions in one run included, is derived from select's operation id. Its params are the queries as a Python caller spells them: a range a list, an open end None, a time `{"$datetime64": ns}`, a duration `{"$timedelta64": ns}`; with samples, a range a list, one sample an int, and `"samples": {"$bool": true}`.
- **A window of a window** is counted from the patch it was taken of, as dascore counts an in-memory window.
- **Transpose:** the same order gives the patch itself; another is derived from transpose's operation id, `...` spelled `{"$ellipsis": true}`.
- **update_attrs:** a change of any value but `origin_id`, `data_id` and `history` is derived from update_attrs's operation id over those values; a `data_id` given is taken as it is.
- **with_data:** nothing says other data are the ones the attrs' data id names, so `Patch::with_data` empties it and leaves the attrs raw, where dascore's `update(data=...)` gives a random one.
- **No data id:** attrs holding none are left without one, where dascore gives a random one.

Differences from dascore, which the parity tests leave out:

- `update_attrs` takes values unvalidated (an `acquisition_key` of the wrong shape is kept), and its id follows the values given rather than the validated ones. It does not warn of names that are coordinates'.
- A range end of another kind than the coordinate's is refused (2.2), where dascore converts some (a time on integers).
- A Python slice of samples, and `...` as an open end, give ids of their own in dascore; the Rust API spells them as a range and None.

### 2.4 Reads

`read(path)`, `scan(path)` and `get_format(path)` read a file as dascore 1.0.0b1 reads it, with no Python. The code is in the facade (`read/`), marked to move into the core's `io::native` after A2 merges.

- **Detection.** `READERS` lists dascore's 61 readers in the order it tries them for a file of no extension, with each one's preferred extensions and default snap. A file's extension, as spelled and as Python's `Path.suffix` finds it, puts the readers preferring it first, the order otherwise kept (`detection_order`). Each reader's native detector answers in turn, and a detector's `Ask` is `Error::Undecided`. A reader with no native detector here never claims an HDF5 file, so it is passed over for one. For any other file it is passed over only where a check of the file's first bytes or its name, the one its dascore detector starts with, rules it out; otherwise the file is `Undecided`, as it would be dascore's to judge (`read/ruled.rs`):

  | reader | passed over unless |
  |---|---|
  | DASARROW 1 | the file opens with `ARROW1` or `FF FF FF FF` |
  | febus_g1_csv 1 | its name's stem has three `_` parts and the file opens with `Param;` |
  | NETCDF3 1 | it opens with `CDF\x01` or `CDF\x02` |
  | NokiaOFDR 1 | it opens with `OFDR1MAGIC` |
  | PICKLE | its first 256 bytes hold `dascore.` |
  | rsf 1 | the text before `\x0c\x0c\x04` in its first 64 KiB holds no NUL |
  | sentek 5 | its path ends `.das`, and its first float32s state more than one channel and sample and a flag `int` makes 0 or 1 |
  | Sintela_Binary 3 | it opens with the sync word `0x11223344` and states version 3 |
  | Sintela_Protobuf 1 | it opens with `PBUF` |
  | SR4731 200 | it opens with `Map\0` |
  | WAV | never: it has no detector |
  | WITSML 1.4.0.0, 1.4.1.1 | it opens with a UTF-16 mark, or after a UTF-8 one and whitespace with `<` and a name, `?` or `!` |

  A file of no extension or an SDS name meets DASARROW and febus_g1_csv before MSEED 3, those to rsf before SAC 7, and all but WITSML 1.4.0.0 before MSEED 2 and SAC 6; the checks rule each of them out for every miniSEED and SAC file the tests write, so those still read under such names. A file no reader claims is `Unsupported`, and so is a file whose absolute path is not UTF-8, which a stored array could not name.
- **Reading.** The format's kernel finds the file's patches under the format's default snap, `max_shift` 0.2 and `MAX_INDEX_RUNS`. A kernel's decline is `Error::Declined`; a format with no kernel, and DASDAE, whose decoder is not run yet, are `Unsupported`. Units are the file's strings, trimmed, until L4, and warnings a kernel issues are dropped.
- **Ids** are stamped as dasrust's Python reads stamp them (`_stamp_source_ids`): from the canonical path, the file's size and mtime, each patch's named key and its position; an origin id the file stores (`_stored_origin_id`) and the data id beside it win, and the dims its labels were snapped on (`_snapped_dims`) derive the data id. Both names are then dropped. Where dascore mints the data id at random (a stored origin id beside neither id), it is left empty and the attrs raw.
- **Attrs.** The payload's fields over the shared ones, each named unit conversion run where the units already agree, then `PatchAttrs`' own fields in order (`base_attrs`, defaults where unstated), then the rest, then the ids. `dims` and the retired id names are taken off, as dascore's validation takes them. Attrs are complete where the payload's class is `PatchAttrs` and every value is one `PatchAttrs` keeps as stated: text, numbers, times, and an array of one element where it is unpacked, by the reader or, for a name not among `PatchAttrs`' own fields, as `PatchAttrs` unpacks one. A units string `PatchAttrs` would parse, a conversion, any other array, or another attrs class makes them raw.
- **Data** is lazy, read on the first `view` or `load` through the process's one `Natives`. It holds the 64 files read or loaded most recently open, each by at most two descriptors (the file parsed, and as bytes for reads by offset), so a process keeps at most 128 open however many patches it holds; `read` holds its file there, `scan` does not, and a load of a file let go opens it again, by its absolute path, so a patch read by a relative one loads wherever the working directory is then. A load a kernel cannot make is `Error::Io` where its file did not open and `Error::Declined` where the kernel declined it, with why. Numbers stored byte-swapped come out native (`docs/deviations.md`). Text samples (`|S<n>`) load under numpy's dtype for them, which no `Element` views.

### 2.5 Parity

`tests/rust_api/test_read.py` reads, through test hooks (`_engine._rust_api`), every registry file dasrust reads natively, the MiniSEED and SAC files `tests/io` writes and its edited H5Simple files, and checks them against dasrust's Python reads: data bitwise in native order, coordinates by values, step and units, complete attrs equal `model_dump()` in order, raw ones on every field but those the format's class converts. It checks the detection table and order against `yield_fiberio` per extension, and `get_format` against `dascore.get_format`: of the native registry files and the written MiniSEED and SAC files, renamed to no extension, upper case and an SDS name; of every other registry file, as named and so renamed, which is dascore's format, `Undecided` or `Unsupported`, never another; and of files a reader with no detector here claims before a native one, which are `Undecided`. Text samples, which the hooks do not return, are checked by their bytes in a unit test of `read/mod.rs`. `crates/dasrust/tests/read.rs` reads a MiniSEED file of the test data and a SAC file it writes, with no Python.

## 3. What seis can pin

seis pins a commit of this repository; nothing goes to crates.io this week.

- **Stable from P0** (changed only with notice):
  - `Patch`: `new`, `with_data`, `dims`, `shape`, `dtype`, `coords`, `attrs`, `data`, `view`, `load`, `is_loaded`, `select`;
  - `Data`: `from_vec`, `in_place`, `shape`, `dtype`, `view`, `load`, `is_loaded`;
  - `Attrs`, `Value`, `Element`;
  - `exact_time`, `range`, `labels`, `manager`, `MAX_INDEX_RUNS`;
  - `read`, `scan`, `get_format`;
  - `Range`, `End`, `Indexer`, `select_indexers`;
  - `Error`, to which variants may be added.
- **Stable from P1a:** `Patch::iselect`, `transpose` and `update_attrs`; `Query`, `Samples` and `iselect_indexers`. `select` takes a `Query`, which a `Range` converts into, and `Error::Select` carries a `kind`; both changed P0's signatures.
- **Changed by P1b:** `Error::Unsupported` carries a `why` beside its `path`, and `Patch::with_data` empties the data id (§2.3).
- **Re-exported from the core:** `Coord`, `CoordManager`, `CoordDType`, `DType`, `Region`. Their methods are the core's, which follows dascore's Python and may change; use them through this crate's functions.
- **Not stable:** `Data::lazy` and `Recipe`, which readers use; `READERS`, `Reader`, `Snapped`, `detection_order`, `base_attrs` and `MAX_SHIFT`, the tables reads follow, published for the parity tests.

## 4. Two implementations until the bindings move

The bindings (`dasrust-py`) orchestrate select, reads and spools over dascore's objects, calling dascore's helpers (`positional_indexer`, `compose_indexers`) and its pydantic models. The Rust API orchestrates the same steps in Rust, on the same core pieces. Until the bindings move onto the core's orchestration (P4), there are two implementations: the boundary suite keeps the Python one equal to dascore, and P1a's parity tests keep the Rust one equal to the Python one. They run through `_engine._rust_api` (`crates/dasrust-py/src/rust_api/`), hooks that take a Python patch's coordinates, data and attrs, build the Rust patch, run the operation and give back plain Python, compared in `tests/rust_api/` with the same operation on the Python patch, over the boundary suite's manager cases and a `(channel, time)` patch with miniSEED's text coordinates.

## 5. Phases

| phase | work | depends on |
|---|---|---|
| P0 | this crate's types, constructors and range select; the cost gate | — |
| P1a | select on text coordinates (equality, membership, glob), `iselect`, `transpose`, `update_attrs`; test hooks and parity with the boundary generators | P0 |
| P1b | `read`, `scan` and `get_format`: the detection table, default snaps, ids, lazy loads through `Natives`; miniSEED and SAC at full parity, other formats' coordinates and data | P0 |
| P3 | seis probe: a pyclass over `Patch`, zero-copy and flags checks, the cost table again | P1a, P1b |
| P2a | `Spool` on the catalog's `View`: a relation built from Rust patches, select, `get` and `iter`, member loads with trims | P1a |
| P2b | the index: a Rust `Host`, record-making, its own index file, update and query | P1b, P2a |
| P2c | `merge` through the planner, assembled in Rust, for equal channel coordinates | P2a |
| P4 | windowed chunk, other formats' validated attrs, units on L4, DASDAE, `sort`, `concatenate`, the bindings onto the core's orchestration | L4 |

## 6. Cost

seis's targets are 10 µs to create a patch and 40 µs to select from one. The table predates P1a, whose select also hashes a window id; it is to be measured again. `cargo run --release -p dasrust --example cost` measures an hour of 100 Hz float32 samples (360,000) over caller memory, selecting five minutes. The `(1, n)` patch has the coordinates the miniSEED reader gives a trace: `channel`, `time`, and the text coordinates `source_id`, `network`, `station`, `location` and `seed_channel` along `channel`. Each time is per call, the best and median of 41 batches of 500 calls (2026-12-19, 24-core machine shared with other builds):

| case | best µs | median µs | target µs |
|---|---:|---:|---:|
| (a) create, 1-D, 1 coordinate | 1.36 | 1.40 | 10 |
| (b) select 5 min, 1-D | 1.36 | 1.39 | 40 |
| (c) create, (1, n), 7 coordinates | 3.07 | 3.19 | 10 |
| (c1) the 7 coordinates | 1.11 | 1.13 | |
| (c2) the coordinates and their manager | 2.58 | 2.65 | |
| (c3) the data and the patch | 0.91 | 0.95 | |
| (d) select 5 min, (1, n) | 1.98 | 2.06 | 40 |

Both pass with room: the 7-coordinate patch costs about a third of the create target and a twentieth of the select target. Of its create, the manager's checks take about half, and the coordinates (five text stores among them) a third.
