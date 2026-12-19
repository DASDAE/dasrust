# The Rust API (`crates/dasrust`)

`dasrust` is a library crate for Rust callers, seis first. It makes, selects and views patches with no Python and no dascore at run time, and gives dascore's answers. It is a thin facade on `dasrust-core`, the engine the Python bindings also use. The plan it builds on is in the lane's plans folder (`rust-patch-spool-v2.md`, approved 2026-12-19).

## 1. What it is, and what it is not

- **It is** the surface a Rust crate pins: four types (`Patch`, `Data`, `Attrs`, `Error`), constructors for the coordinates a caller states, and selection by value. It has no pyo3 and depends on the core with its default features; it forwards the core's features once A2 lands them.
- **Its logic is the core's.** Python-free orchestration that the core lacks (select across a manager, reads, building spools) is written in the core, and the facade calls it. For P0, select's orchestration lives in the facade (`select.rs`), marked to move to the core's `manager::query` after A2 merges. The label and manager builders moved into the core proper (`StringCoord::of_labels`, `manager::build::of_coords`), and the readers' builders call them.
- **It is not** a Python API, and it does not replace the bindings (section 4).
- **Not yet:** spools (P2), select on text coordinates, `iselect` and `transpose` (P1a), DASDAE reads, writers, units (strings until L4), processing.

## 2. The types

| type | holds | why |
|---|---|---|
| `Patch` | an `Arc` of the coordinates (the core's `CoordManager`), `Attrs` and `Data`; immutable | cheap to clone, shared across threads (`Send + Sync`); every change gives a new patch, as in dascore |
| `Data` | a `lazy::Recipe`, and once in memory a `Dense` (an Arrow buffer, offset, shape and byte strides) cached in a `OnceLock` | the core's own data model: one recipe reads stored arrays, constants and caller memory alike, and slices without reading; a `Dense` is viewed in place |
| `Element` | `f32`, `f64`, `i8`–`i64`, `u8`–`u64` | the types `view::<T>()` gives an `ndarray::ArrayViewD` of, in native byte order |
| `Attrs`, `Value` | names in order to `Null`, `Bool`, `Int`, `Float`, `Str`, `Time` (ns), `Duration` (ns) or `List`; marked complete or raw | complete attrs equal dascore's validated ones, defaults and ids included (reads of formats whose attrs are `PatchAttrs`, section 2.3); raw ones hold what was stated; any change makes them raw |
| `Range`, `End` | a range of values: each end open, a time, a duration, an int or a float | dascore's `select(name=(start, stop))`, both ends kept |
| `Indexer` | per axis, a span of samples or their positions | `select_indexers` gives them so a caller can index its own array |
| `Error` | `Io`, `Unsupported`, `Declined`, `Undecided`, `Select`, `Shape`, `DType`, `Core`; non-exhaustive | `Core` carries the engine's error, whose message is dascore's; `Unsupported` and `Declined` say why |

### 2.1 No copies

- **Caller memory:** `Data::in_place::<T>(region, offset, shape, strides)` takes a `Region`, the core's trait for memory a holder keeps alive. seis implements it on its numpy holder, as the bindings do. The recipe reads the region as a memory source, and the `Dense` is the same bytes through an Arrow buffer that holds the region, so `view` gives the caller's pointer (tested by pointer identity, `tests/caller_memory.rs`).
  - It is `unsafe`. Besides `Region`'s contract (the bytes stay allocated and in place), nothing may write them while a view lives: a view borrows them as a slice, which a fill never does.
  - Memory not aligned for `T`, or with strides that are not whole elements, is filled into a buffer of its own when first viewed.
- **A `Vec`:** `Data::from_vec` takes it into an Arrow buffer without copying.
- **Selection:** `Patch::select` slices the recipe (`Recipe::slice`) and views the `Dense` again over the same buffer. A selection of caller memory still points into it, and a lazy patch stays lazy.
- **Lazy data** is filled once, on the first `view` or `load`, by the core's fill.
  - Numbers stored byte-swapped are filled in native order: the recipe's dtype is made native, and the fill swaps. `Data::dtype` of such data is native, where dascore's array keeps the file's byte order.
  - A read's patches share one `Natives`, the kernels' readers, which the fill reads stored members through. Data made otherwise has none, so a stored member there is refused.

### 2.2 Selection

`select_indexers(&CoordManager, &[(name, Range)])` follows `CoordManager.select_indexers`: each queried coordinate's own selection (`coords::select::select_range`), the queries grouped so each dimension is asked once a round (`manager::select::groups`), each round applied to the coordinates riding the dimension (`manager::select::apply`), and the positions composed on the original grid. Its rules:

- A name no coordinate has is ignored, as dascore ignores it; a name given twice takes its last range.
- An end's kind is the coordinate's: `Time` for datetimes, `Duration` for timedeltas, `Int` or `Float` for numbers (a Python int or float, so it takes the labels' dtype). Anything else is `Error::Select`.
- Text coordinates are refused until P1a, which adds equality, membership and glob.
- An unsorted coordinate gives positions. `select_indexers` returns them, and `Patch::select` refuses them until P1a takes them.
- Attrs are kept as they are: dascore's attrs no longer hold coordinates.

### 2.3 Reads

`read(path)`, `scan(path)` and `get_format(path)` read a file as dascore 1.0.0b1 reads it, with no Python. The code is in the facade (`read/`), marked to move into the core's `io::native` after A2 merges.

- **Detection.** `READERS` lists dascore's 61 readers in the order it tries them for a file of no extension, with each one's preferred extensions and default snap. A file's extension, as spelled and as Python's `Path.suffix` finds it, puts the readers preferring it first, the order otherwise kept (`detection_order`). Each reader's native detector answers in turn. A reader with no native detector is skipped, as there is nothing to hand it to: a file one of them would claim before any native reader answers is read as the next reader claims it, which renamed copies of every fixture check (section 2.4). A detector's `Ask` is `Error::Undecided`; a file no reader claims is `Unsupported`.
- **Reading.** The format's kernel finds the file's patches under the format's default snap, `max_shift` 0.2 and `MAX_INDEX_RUNS`. A kernel's decline is `Error::Declined`; a format with no kernel, and DASDAE, whose decoder is not run yet, are `Unsupported`. Units are the file's strings, trimmed, until L4, and warnings a kernel issues are dropped.
- **Ids** are stamped as dasrust's Python reads stamp them: from the canonical path, the file's size and mtime, each patch's named key and its position.
- **Attrs.** The payload's fields over the shared ones, each named unit conversion run where the units already agree, then `PatchAttrs`' own fields in order (`base_attrs`, defaults where unstated), then the rest, then the ids. `dims` and the retired id names are taken off, as dascore's validation takes them. Attrs are complete where the payload's class is `PatchAttrs` and every value is one `PatchAttrs` keeps as stated (text, numbers, times, a one-element array unpacked); a units string `PatchAttrs` would parse, a conversion, an array, or another attrs class makes them raw.
- **Data** is lazy, read on the first `view` or `load` through the shared `Natives`. `read` holds the file open for the patches' life; `scan` does not, and a scanned patch's load opens it again. Numbers stored byte-swapped come out native (`docs/deviations.md`). Text samples (`|S<n>`) load under numpy's dtype for them, which no `Element` views.

### 2.4 Parity

`tests/rust_api/test_read.py` reads, through test hooks (`_engine._rust_api`), every registry file dasrust reads natively, the MiniSEED and SAC files `tests/io` writes and its edited H5Simple files, and checks them against dasrust's Python reads: data bitwise in native order, coordinates by values, step and units, complete attrs equal `model_dump()` in order, raw ones on every field but those the format's class converts. It checks the detection table and order against `yield_fiberio` per extension, and `get_format` of copies renamed to no extension, upper case and an SDS name against `dascore.get_format`. `crates/dasrust/tests/read.rs` reads a MiniSEED file of the test data and a SAC file it writes, with no Python.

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
- **Re-exported from the core:** `Coord`, `CoordManager`, `CoordDType`, `DType`, `Region`. Their methods are the core's, which follows dascore's Python and may change; use them through this crate's functions.
- **Not stable:** `Data::lazy` and `Recipe`, which readers use; `READERS`, `Reader`, `Snapped`, `detection_order`, `base_attrs` and `MAX_SHIFT`, the tables reads follow, published for the parity tests; the query type of `select`, which P1a widens past ranges, a `Range` converting into it.

## 4. Two implementations until the bindings move

The bindings (`dasrust-py`) orchestrate select, reads and spools over dascore's objects, calling dascore's helpers (`positional_indexer`, `compose_indexers`) and its pydantic models. The Rust API orchestrates the same steps in Rust, on the same core pieces. Until the bindings move onto the core's orchestration (P4), there are two implementations: the boundary suite keeps the Python one equal to dascore, and P1a's parity tests, through test-only bindings, keep the Rust one equal to the Python one.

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

seis's targets are 10 µs to create a patch and 40 µs to select from one. `cargo run --release -p dasrust --example cost` measures an hour of 100 Hz float32 samples (360,000) over caller memory, selecting five minutes. The `(1, n)` patch has the coordinates the miniSEED reader gives a trace: `channel`, `time`, and the text coordinates `source_id`, `network`, `station`, `location` and `seed_channel` along `channel`. Each time is per call, the best and median of 41 batches of 500 calls (2026-12-19, 24-core machine shared with other builds):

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
