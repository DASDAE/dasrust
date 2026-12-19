# The Rust API (`crates/dasrust`)

`dasrust` is a library crate for Rust callers, seis first. It makes, selects and views patches with no Python and no dascore at run time, and gives dascore's answers. It is a thin facade on `dasrust-core`, the engine the Python bindings also use. The plan it builds on is in the lane's plans folder (`rust-patch-spool-v2.md`, approved 2026-12-19).

## 1. What it is, and what it is not

- **It is** the surface a Rust crate pins: five types (`Patch`, `Data`, `Attrs`, `Spool`, `Error`), constructors for the coordinates a caller states, selection by value and by sample, transposes and attrs updates, and memory spools. It has no pyo3; it builds on the core's data model and kernels and forwards the core's other features under their names (`docs/design/features.md`).
- **Its logic is the core's.** Python-free orchestration that the core lacks (select across a manager, reads, building spools) is written in the core, and the facade calls it. Until A2 merges, select's orchestration and the ids it stamps live in the facade (`select.rs`, `ids.rs`), marked to move to the core's `manager::query`. The label and manager builders moved into the core proper (`StringCoord::of_labels`, `manager::build::of_coords`), and the readers' builders call them.
- **It is not** a Python API, and it does not replace the bindings (section 4).
- **Not yet:** directory spools (P2b), masks, value arrays and relative selects, DASDAE reads, writers other than miniSEED's and SAC's, units beyond reading a `*_units` query and a processing method's amounts (patches' units are strings), and the processing methods not listed in 2.8.

## 2. The types

| type | holds | why |
|---|---|---|
| `Patch` | an `Arc` of the coordinates (the core's `CoordManager`), `Attrs` and `Data`; immutable | cheap to clone, shared across threads (`Send + Sync`); every change gives a new patch, as in dascore |
| `Data` | a `lazy::Recipe`, and once in memory a `Dense` (an Arrow buffer, offset, shape and byte strides, private to the constructors that check them) in a cache its clones share | the core's own data model: one recipe reads stored arrays, constants and caller memory alike, and slices without reading; a `Dense` is viewed in place |
| `Element` | `f32`, `f64`, `i8`–`i64`, `u8`–`u64` | the types `view::<T>()` gives an `ndarray::ArrayViewD` of, in native byte order |
| `Attrs`, `Value` | names in order to `Null`, `Bool`, `Int`, `Float`, `Str`, `Time` (ns), `Duration` (ns) or `List`; marked complete or raw | complete attrs equal dascore's validated ones, defaults and ids included (reads of formats whose attrs are `PatchAttrs`, section 2.4); raw ones hold only what was stated; any change makes them raw |
| `Query` | `Range`, `Equal` (a label), `In` (patterns, any matching), `Glob` (a pattern) or `Value` (a spool's attr's value) | dascore's `select(name=(start, stop))`, `name="label"`, `name=["a", "b"]`, `name="a*"` and, on a spool's attrs, `name=2.5` or `name=[1, "x"]`; a patch's coordinates refuse `Value` (`Kind::Parameter`) |
| `Range`, `End` | a range of values: each end open, a time, a duration, an int or a float | both ends kept; a `Range` converts into a `Query` |
| `Samples` | `Range(start, stop)` of sample positions, or `At(index)` | dascore's `select(name=(start, stop), samples=True)` and `select(name=index, samples=True)` |
| `Spool` | an `Arc` of the catalog's view of its patches' rows, the selections made, and what its rows stand for | dascore's memory spool (2.6): cheap to clone, `Send + Sync`; a selection gives a new spool |
| `Indexer` | per axis, a span of samples or their positions | `select_indexers` and `iselect_indexers` give them so a caller can index its own array |
| `Coordinate`, `LabelKind`, `Label`, `Labels` | one coordinate of a manager: its name, dimensions, shape, units, kind, first label, step and labels | plain Rust types for what a caller hands on: integers as `i64`, floats as `f64`, times and durations as ns, text as `String`; `Patch::coordinates` and `coordinate(name)` give them |
| `Error` | `Io`, `Unsupported`, `Declined`, `Undecided`, `Select`, `Shape`, `DType`, `Unmerged`, `Core`; non-exhaustive, as are its struct variants | `Core` carries an `EngineError`, opaque, with its `kind` and its message as dascore's reads (3); `Unsupported` and `Declined` say why; `Select { kind, message }` is a refusal of select or transpose, `kind` naming dascore's exception (`Coord`, `Parameter`) or Python's `TypeError` (`Type`); `Error::kind` gives either's; `Unmerged { why, output }` is a merge declined (2.7), `output` naming the output it is in |

### 2.1 No copies

- **Caller memory:** `Data::in_place::<T>(region, offset, shape, strides)` takes a `Region`, the core's trait for memory a holder keeps alive. seis implements it on its numpy holder, as the bindings do. The recipe reads the region as a memory source, and the `Dense` is the same bytes through an Arrow buffer that holds the region, so `view` gives the caller's pointer (tested by pointer identity, `tests/caller_memory.rs`).
  - It is `unsafe`. Besides `Region`'s contract (the bytes stay allocated and in place), no byte of the region may be written while any `Data` or `Patch` made from it lives: views, fills and gathers read it when they please, a view can outlive the call that made it, and threads read it at once. The region is let go when the last of them is dropped (`tests/caller_memory.rs`). The caller keeps it only by controlling every writable alias of the memory, and keeping writability from being restored, for the patch's life: in practice it owns the storage, or copies it into storage of its own (`from_vec`); read-only flags alone do not keep it (7.3).
  - Memory not aligned for `T`, or with strides that are not whole elements, is filled into a buffer of its own when first viewed.
  - A shape whose elements, times the item size, pass `isize::MAX` bytes is refused, by `in_place`, `from_vec` and every view, as is a layout reaching outside its buffer; the arithmetic is checked, and nothing panics.
- **A `Vec`:** `Data::from_vec` takes it into an Arrow buffer without copying.
- **Selection:** `Patch::select` slices the recipe (`Recipe::slice`) and views the `Dense` again over the same buffer. A selection of caller memory still points into it, and a lazy patch stays lazy. Positions in one run (a text match of neighbouring channels) are a slice too. Positions apart are gathered into a buffer of their own, C-ordered, reading only the span they lie in (2.2).
- **Transpose:** `Patch::transpose` transposes the recipe (`Recipe::transpose`) and views the `Dense` with its shape and strides permuted; the bytes are not moved, and a lazy patch stays lazy, still read through the process's `Natives`.
- **Lazy data** is filled once, on the first `view` or `load`, by the core's fill; threads viewing it at once wait for one fill. The cache is shared by the data's clones, and so by a patch's `update_attrs` and `Patch::new` over its data: loading one loads them all. A slice, a transpose or a gather has its own.
  - Numbers stored byte-swapped are filled in native order: the recipe's dtype is made native, and the fill swaps. `Data::dtype` of such data is native, where dascore's array keeps the file's byte order.
  - Every read's patches share one `Natives` for the process, the kernels' readers, which the fill reads stored members through. Data made otherwise has none, so a stored member there is refused.

### 2.2 Selection

`select_indexers(&CoordManager, &[(name, Query)])` follows `CoordManager.select_indexers`, and `iselect_indexers(&CoordManager, &[(name, Samples)])` the same with `samples=True`: each queried coordinate's own selection, the queries grouped so each dimension is asked once a round (`manager::select::groups`), each round applied to the coordinates riding the dimension (`manager::select::apply`), and the positions composed on the original grid. `Patch::select` and `Patch::iselect` run them and take the data; `iselect` is `select(..., samples=True)`, not dascore's `isel`. Their rules:

- A name no coordinate has is ignored by `select_indexers`, as dascore's manager ignores it, and refused by `Patch::select` with `UnknownCoordinateError`'s message (`Kind::Parameter`), as `Patch.select` checks names first. A name given twice takes its last query, in the id too, as a Python call's keywords hold one value a name.
- A coordinate of other than one dimension is refused before it is read, with dascore's message (`Kind::Coord`).
- A range's end has the coordinate's kind: `Time` for datetimes, `Duration` for timedeltas, `Int` or `Float` for numbers (a Python int or float, so it takes the labels' dtype). Anything else is `Kind::Type`.
- Text coordinates take `Equal`, `In` and `Glob`, one glob rule for all (DASDAE/dascore#1833, `docs/deviations.md`, "Text follows one glob rule"): `Equal` is its text, `Glob` a Unix-style pattern, and `In` matches where any item does, each a pattern where it holds `*`, `?` or `[` and its text otherwise. `In` keeps the coordinate's order, not the list's. A pattern matches as SQLite's GLOB does (`docs/deviations.md`), but `[!...]` is a set's complement as `[^...]` is (`Glob::unix` in the core's `values::glob`); when A2 puts that behind its `index` feature, this crate turns the feature on. A range on text is refused as dascore refuses it (`Kind::Coord`), and text asked of numbers as dascore refuses a range that is not two values (`Kind::Parameter`), or two labels that do not compare (`Kind::Type`).
- Samples count as a Python slice: an open end, a negative end from the end, an end past the coordinate clipped; `At(-1)` is the last sample. Two coordinates of one dimension asked by samples are refused with dascore's message (`Kind::Coord`).
- A text match or an unsorted coordinate gives positions; `Patch::select` gathers them (2.1). The core's `Recipe` holds slices and transposes, not gathers, so a gather of lazy data reads the span its positions lie in when the select runs, and the patch it gives is in memory; the patch selected from stays lazy. For a spool's lazy members, a channel select apart is I/O.
- Attrs are kept as they are, but the data id (2.3): dascore's attrs no longer hold coordinates.

`Patch::transpose(&[dims])` takes dascore's `transpose(*dims)`: none reverses, `"..."` stands for the dimensions not named, and a missing or unknown dimension is refused with dascore's message (`Kind::Parameter`). `Patch::update_attrs` sets attrs by name, as given but the data's units, spelled as dascore spells them (`docs/deviations.md`).

### 2.3 Ids

dascore stamps a new `data_id` on the patch each of these makes, and keeps `origin_id` and `history`. The Rust API stamps the same ids (`ids.rs`, from the core's `values::ids`):

- **Select:** coordinates equal to the patch's (the core's `reshape::equals`, dascore's `coords == meta.coords`) give the patch itself. Otherwise each axis keeping a span, with no coordinate outside the dimensions changed, gives `window_data_id(base, windows, extent)`; anything else, positions in one run included, is derived from select's operation id. Its params are the queries as a Python caller spells them: a range a list, an open end None, a time `{"$datetime64": ns}`, a duration `{"$timedelta64": ns}`, a label a str, but a label with `*`, `?` or `[`, which a str would make a glob, a list of it, and a list holding such a pattern its items under `{"$glob": [...]}`; with samples, a range a list, one sample an int, and `"samples": {"$bool": true}`.
- **A window of a window** of a read patch is counted from the stored array, as dascore counts a window of its `ArraySource`: a read's data remembers the window of the file's array it is (the array's id, the samples kept along each axis, its shape), a slice narrows it, and while the patch's `data_id` is that window's, a window of it is named from the array, so slicing twice and once agree. A transpose, a gather, or positions in one run forget it, and a window of data in memory, or of a patch whose id has changed, is counted from the patch it was taken of. `update_attrs` keeps it, as dascore keeps the source, and the id check decides.
- **Transpose:** the same order gives the patch itself; another is derived from transpose's operation id, `...` spelled `{"$ellipsis": true}`.
- **update_attrs:** a change of any value but `origin_id`, `data_id` and `history` is derived from update_attrs's operation id over those values; a `data_id` given is taken as it is. A value is changed as dascore's `values_equal` finds it: lists item by item, numbers as Python compares them (`1 == 1.0`, `True == 1`), any null (None, NaN, NaT) equal to any other, and the data's units by their spelling and, spelled alike, as quantities, through the units core.
- **with_data:** nothing says other data are the ones the attrs' data id names, so `Patch::with_data` empties it and leaves the attrs raw, where dascore's `update(data=...)` gives a random one. The new data is no window of a stored array, so a window of it is counted from the patch.
- **No data id:** attrs holding none are left without one, where dascore gives a random one.

Differences from dascore, each in `docs/deviations.md` ("The Rust API") with a test pinning it:

- `update_attrs` takes values unvalidated (`tag=5` stays an int), but for `data_units`, spelled through the units core where it reads them (`m/s` held as `m / s`). It does not warn of names that are coordinates'.
- A range end of another kind than the coordinate's is refused (2.2), where dascore converts some (a time on integers).
- `...` as an open end gives a derived id of its own in dascore; the Rust API has no `...`, and spells an open end None. A window's id does not spell its ends, and a Python slice of samples always gives a window, so neither differs there.
- A patch of no data id makes none, where dascore makes a random one.
- Text follows one glob rule (DASDAE/dascore#1833): a set selects a text coordinate's labels as a list does, a list's items are patterns, and `[!...]` is a set's complement, where dascore selects no label by a set, matches a list's items as text and reads `[!` as a set holding `!`.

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

### 2.6 Spools

`Spool::new(patches)` gathers patches in order, each instance once: a patch given again, or a clone of one, is the member it is, as dascore's spool holds an instance once. The spool is a view of the core's catalog (`catalog::view::View`) over a `Memory` base, whose relation `catalog::live::relation` builds from the patches with no Python: a row a patch, its coordinates' definitions and envelopes, and its attrs typed as dascore's index types them (text, numbers, flags, times, durations; nulls, NaN, NaT, lists and empty text left out, but an empty data id). A clone shares the view; a selection gives a new spool narrowing it and leaves the one selected from as it was.

- **Names.** `select(&[(name, Query)])` resolves each name as dascore resolves a bare one: an attr of some patch, or `source_path`, first, then a coordinate whose dtype an envelope states. Any other is refused with dascore's message, and its hint for `network`, `station` and `instrument_id`. A name given twice takes its last query.
- **Attrs** take `Equal`, `In`, `Glob`, `Value` (of any kind; a list is membership, a null selects every patch) and a `Range` of numbers, times or durations. Text follows the patch's glob rule: a string, or a list's, is a pattern where it holds `*`, `?` or `[`, and a list matches where any item does (the core's `AttrTest::Any`), its values as one membership test; a pattern is kept as SQLite spells it (`glob::sqlite`), so an index's SQL can match it alike. A value of a kind the attr holds none of matches nothing, as dascore's clause builder makes it. dascore's refusals are kept (`Kind::InvalidSpoolQuery`): a range of no bound, of two kinds or reversed, and a value the index cannot type (NaN, NaT, a null in a list). A `*_units` attr's text is read as units first, as dascore reads it: a unit string, or each in a list, selects its own text and dascore's spelling of it (`units::spelled`) exactly, so `m*s` is units, not a pattern; text with `?` or `[`, text that is no unit, and text the core leaves to pint select as given.
- **Coordinates** take a `Range`. Its predicate keeps the rows whose envelope overlaps it, and the selection enters the view's log, by which the replay trims each row's envelopes. A range open at both ends selects everything. Labels, or a list value, of other than two items are refused with dascore's `ParameterError` for a list, which it reads as a range's ends; two are refused as membership.
- **Text coordinates** also take `Equal`, `In` and `Glob`, read by the patch's glob rule (DASDAE/dascore#1833), where dascore refuses text on a spool's coordinates, so a spool of miniSEED traces selects them by their codes. A row is kept where its coordinate holds a label the text matches: judged by its envelope where that states one label (its least and greatest alike, as a one-channel trace's are), otherwise by its member's labels, so the length is exact. Where every kept row's labels all match, the view keeps those rows (`Spec::ids`), and members are made as before. Where some row's match in part, every kept member is made and trimmed to its labels by `Patch::select`, and the spool becomes a memory spool of those members, their rows' paths kept, which later selections narrow as any other. The texts of one call are judged together: a member they leave no sample of along a dimension, each matching some of its labels but none alike, is dropped with its path, so one call keeps what the same selections one after another keep. A row lacking the coordinate, or holding it in another family, is dropped. Values, and text on a coordinate no row holds as text, are refused as dascore refuses them. On 1,000 one-channel traces a glob select, counted, takes 52 µs. A number on a coordinate some row the spool still holds holds as times is refused as `Patch::select` refuses it (`Kind::Type`).
- **Samples.** `iselect(&[(name, Samples)])` is `select(samples=True)`: a `Range` of positions in each member, coordinates only. An index is refused, as are attrs.
- **Riders after a cut.** A cut of a dimension can leave a coordinate riding it of unknown range, where the replay cannot place the cut on its labels: an irregular rider, or one of an irregular dimension. Before a selection bounds such a rider, the spool reads its labels from the members and restates the rows as they are, as dascore's `_resolving` and `load_coords` do, with the core's `plan::derived::identity` the bindings use: the restated spool's members are the old one's, with no selection left to apply, and its rows' paths are `plan://` ones, whose other riders a later selection resolves alike. Only a selection leaves a rider unknown, so a spool never selected reads nothing.
- **Members.** `len`, `is_empty`, `get(i)`, `iter()` and `load_all()`. The rows are the view's realized ones, its log replayed, as a read of dascore's frame takes them. A member is its row's patch with each logged selection applied in turn by `Patch::select` or `iselect`, on the coordinates the patch holds, as dascore's `apply_exact_residuals` applies them; so it equals `spool.select(...)[i]` of dascore, data, coordinates and ids, a member a range holds whole being its patch. Members are made when asked for, lazy where their patches are; `load_all` loads them in order on the core's pool, a member a task, under `parallel`; members enough to keep every thread busy each fill on their thread alone, as the core's chain jobs do, so the pool holds a member's samples a thread. The runs a range clips to, for coordinates of more runs than `MAX_INDEX_RUNS`, are read from the patches once a view needs them.
- **A second base.** The spool holds what its rows stand for behind a private trait, a row's patch untrimmed. P2b's directory spool fits there, its view over the index's base, without changing `Spool`.
- **Two relation builders.** The bindings' memory spool builds its relation from dascore's patches (`crates/dasrust-py/src/spool/memory.rs`), with units, warning of names the index never holds; the core's `catalog::live::relation` builds the same columns from Rust patches, with no units (attrs carry none until L4), and leaves those names out silently. `dasrust::relation` gives the rows as dascore's contents frame holds them, an attr named as one of the frame's columns (a coordinate's units or envelope, or a base column) left out by the rule the bindings' frame applies, `catalog::frame::collisions` in the core, so a merge plans with what dascore's plans with; the spool's base keeps every attr, which a selection reads, as dascore's index does. A row of a read's patch, or of a patch made of one, states the key of the patch the read found (a miniSEED trace's `v2:...`), as the bindings' rows do, which index and merge rows read. They coexist until the bindings move (section 4); `tests/rust_api/test_spool.py::TestRelation` compares them column by column.
- **Not here:** sort, split, update, and chunk other than its merge (2.7); directory spools and the index (P2b); slicing and `unselect`; patterns, quantities, text ranges, relative ranges (the core replays them, but `Patch::select` has none yet) and dascore's `_attrs` and `_coords` namespaces.

Differences from dascore, each in `docs/deviations.md` ("The Rust API") with a test: text follows one glob rule, a list's items patterns and `[!...]` a set's complement, and selects a spool's text coordinates (DASDAE/dascore#1833); a number does not select a spool's times, nor text a time attr; a list of two items on a coordinate is refused, where dascore reads it as a range, and a set as a list; a `*_units` attr's query the units core leaves to pint compares as text; a row's `source_path` is `memorypatch://n`, `n` the patch's number among those the process has made, shared by its clones, where dascore names each by a random id; and a selector is judged at `select`, where dascore judges an attr's at the first read of the rows.

Parity: `tests/rust_api/test_spool.py` builds the Rust spool through the `spool` hook and compares its length and members, as the patch tests compare a patch, with `dasrust.spool` of the same patches: the seeded spool cases' selections of every attr form, time, distance and rider ranges and samples, chained (`tests/core/spool_cases.py`); the rider cases' chains of ranges and samples on dimensions and their riders (`tests/core/rider_cases.py`); chains of ranges and of every kind (`tests/core/test_spool_selection.py`); ranges cutting, dropping and keeping members; attrs of every kind; one-channel traces by their codes; and refusals, class and message. `crates/dasrust/tests/spool.rs` selects and loads a spool with no Python.

Cost (2026-12-19, release, best of 20): `Spool::new` of 1,000 one-channel traces with the five NSLC text coordinates and three attrs takes 1.4 ms on patches whose coordinates' ids are known, and 2.9 ms on patches just made, which hashes 1,000 time coordinates' ids and the text labels no earlier patch held; the first in a process takes about 6 ms. The relation takes 1.3 ms of the 1.4: each distinct definition, name and dimension list is built once, a text coordinate's labels seen before reusing its definition unhashed. A glob select on an attr, counted, members not made, takes 50 µs, where ObsPy's `Stream.select` of 1,000 traces takes 219 µs.

### 2.7 Merge

`Spool::merge_with(dim, &options)` merges a spool's members as `spool.chunk(dim=None, ...)` does with the options given, and `Spool::merge(dim)` with dascore's defaults (`Merge::default()`), in `merge/`, and gives the spool of the outputs: its rows the core derives from the plan (`plan::derived::outputs`), as the bindings' chunked spool's are, and each output is assembled when `get`, `iter` or `load_all` reaches it, on the pool under `load_all`. Planning refuses what dascore's planning refuses; an output whose members cannot merge is refused only where it is read, as in dascore. The core's chunk planner plans the merge in merge mode over the spool's own rows, as the bindings plan over theirs (`spool/planning.rs`): the rows the view presents, its log replayed, framed as dascore's contents frame holds them (`catalog::frame::framed`), the view's selections their residuals, and the rows a selection emptied left out (`assemble::over::unemptied`). A selection by samples resolves against each whole patch, so its rows are neither cut at their runs nor where planning joins them. A merged spool selected and merged again along its dimension plans over the first merge's members, as dascore re-plans a plan's members (`collapse_working_df`) and the bindings do through the core's `assemble::over::Collapsing`: each member cut to its window, the view's selections replayed onto it and its runs its output's, made by the first merge's parent and then taking the view's selections. A selection by samples, before either merge or between, or one on a coordinate riding the dimension keeps the plan over the outputs, as in dascore. By default it plans with no tolerance, `max_shift` 0.2, dascore's `patch_kind_attrs` and its sampling tolerance of 0.05, and conflicts raised (the options are below); its host reads units with the core's table (`units::simplest`, `units::factors`). Each output is then assembled as dasrust's Python assembles one, after `dascore.utils.patch_assembly`, from the members `iter` makes of its rows:

- **Members.** Each member is cut to its window where planning cut its row, and the members are put in the plan's order. One member is the output itself. Several are joined in the order of their first labels along `dim`, from the top where any run down; the planner puts members of other dimension orders in other outputs. Their data are joined lazily (the core's `lazy::join::concat`), so nothing is read until the output is viewed or loaded. A member whose samples a read already loaded is joined from the array they make, so no file is read again.
- **Coordinates.** As `dascore.utils.coordmanager.merge_coord_managers` merges them under `conflict="raise"`. A coordinate some member lacks, or holds on other dimensions, is left out. Every other one not along `dim` must be equal across the members, as `==` compares coordinates, or the merge is refused with dascore's `CoordMergeError` and message. `dim`'s coordinates are joined in the plan's order (`concat_coords`), and where they join as no coordinate (integer times beside float ones), as their labels, as dascore then joins them. A coordinate riding `dim`, as a MiniSEED trace's codes ride `channel`, is joined as its members' labels in the data's order (`np.concatenate`), numbers in the dtype they promote to and text as wide as the widest; members holding it in units that are not one quantity are refused with dascore's `CoordMergeError`, quantities compared as pint's `==` compares them, by the core's conversion factor between them, so `Hz` beside `1/s` joins and `m` beside `km` does not; units the core leaves to pint compare as text. The output keeps the first member's coordinate order, where dascore's follows a Python set.
- **Grid.** The output's `dim` is then labelled by its slice of its stretch's grid (`on_stretch_grid`); where its members lie apart in one dtype, the slice is made at once rather than from their coordinates joined. Whether it moves a label is decided as dascore decides it, against the members joined: exact labels join as each member's, so each member's are compared with the slice at its offset; float members that line up join as one range from the first one's start (`concat_coords`), whose labels lie a bit off each member's own, so the slice is compared with that range. Two single runs compare by their terms where those settle it: equal terms label alike, and a first or second label apart is a moved label. A time counted in a unit coarser than nanoseconds keeps that unit where every label is whole in it. Labels on no grid are joined into one list. A slice that is not the output's length leaves its labels as joined, as where planning numbered samples a member's cut envelope spans but its labels do not hold. Where that moves a label, the grid joins the data id (`_regridded`): its dtype, its units as the quantity dascore's spelling of them reads as (a stretch's grid is made from its row's text, so `m/m`, spelled `dimensionless`, is `[1, ""]`, `meter` is `[1, "m"]` and `2 m` `[2, "m"]`, through the core's `units::encoded`), and its labels, hashed a block of 2¹⁸ at a time as each is made, times as nanoseconds. The id is worked out when the output's attrs are first read (`attrs()`, a select, `iselect`, `transpose` or `update_attrs` of it, a merge of several outputs, `Spool::new` of them), never by `get`, `iter`, `view`, `load` or `load_all`, which read samples alone; its blocks are hashed on the pool, and the output keeps it, so every clone and every later assembly of it shares it. A time grid nanoseconds cannot hold is still refused as the output is assembled, from its ends.
- **Attrs.** As `dascore.utils.attrs.combine_patch_attrs` combines them under `conflict="raise"`. The planner has already refused members whose stated attrs differ, data units among them; an attr it does not compare (named like a coordinate's column, which `catalog::frame::collisions` leaves out of its rows) is compared here, an empty value (null, NaN, NaT, "") equal only to another. A conflict is refused with dascore's `AttributeMergeError` and message. The first member's `history` is carried. One member keeps its ids. For several, the data id is derived from each member's and the merge's layout (`dim` and each member's offset in the output), and the origin ids are folded, as `result_ids` makes them. The attrs are laid out as `PatchAttrs`', and are complete where every member's are.

The Rust API declines what this needs Python or L5 for, with `Error::Unmerged` saying why and naming the output by its first member's station codes (a MiniSEED trace's `network`, `station`, `location` and `seed_channel`) and data id, rather than give a patch dascore would not. Each case below where dascore merges is in `docs/deviations.md` ("The Rust API") with a test:

- an output a member of which states `dim` in other units than the output is planned in (L5), as feet beside metres, which dascore converts; it is declined when that output is read, and the other outputs merge. The planner reads units with the core's table, places a dimension's rows in the units of the member lowest along it and keeps units of other dimensionalities apart, as dascore's does; units read as one quantity (`m` beside `meter`, `Hz` beside `1/s`) merge, and a unit the core leaves to pint is declined when planning;
- members holding data of several dtypes, which dascore promotes;
- an output whose grid, in units whose magnitude the units make (`km/2`), moves a label of members that name their data: its id holds the units' quantity, which the core leaves to pint.

It also declines times finer than a nanosecond, which dasrust's Python fails on. It also differs where a member names no data: the output names none, where dascore makes a random id (2.3). It does not warn that the members' histories differ.

A MiniSEED trace names its station along `channel`, not in its tag, so traces of one channel code at several stations that touch in time conflict and are refused, as in dascore; with a `station` attr each, each station merges apart.

`tests/rust_api/test_merge.py` checks each output against dasrust's Python merge through the spool hook: data, every coordinate's values, dtype, units, step and id, and attrs in order, over contiguous members given out of order, a selection's members and their order, a patch given twice, gaps, overlaps, coarser time units, float and irregular times, grids a member starts off, coordinates riding the dimension, miniSEED-shaped traces over several stations, agreeing and conflicting attrs, ids, and each declined case; a refusal must be Python's, class and message. Seeded merge cases (`tests/rust_api/merge_cases.py`) join members touching, overlapping and a gap apart, in every time family and descending distance, a fraction of a sample off the grid, as traces, channels and both orders of `(distance, time)`, one transposed, at one or two stations, after a value selection, and in outputs of 16 members or more; the seeded spool cases run along time and distance too, unselected, past each member's first sample, and by value from a quarter of their labels up or to half of them. `crates/dasrust/tests/merge.rs` merges with no Python, windows of a MiniSEED file read among them, whose ids it checks against dascore's.

The options are `chunk`'s for a merge, a `#[non_exhaustive]` `Merge` built from `Default` by builder methods, so options can be added without breaking a caller; dascore refuses `overlap` and `keep_partial` for a merge, and ignores `snap_coords`, so it has neither. The planner takes those built as the bindings give them, and refuses what dascore refuses of them as dascore's planner reads them, with its class and message:

- `group` (`Merge::group`): the attrs whose values part members into outputs, in place of `patch_kind_attrs`; a name no member holds is refused.
- `on_missing_dim` (`Missing::Raise` or `Missing::Drop`): a member lacking `dim` refused, or left out.
- `max_shift`: how far a seam may be from one step and join, `0 <= max_shift < 0.5`.
- `tolerance` as a number of steps (`Tolerance::Steps`): seams up to that wide join, the stretch's grid refit across them, as `GapTolerance.from_user` reads a number. Where dascore warns that a seam past 1.5 steps was joined, the Rust API does not (`docs/deviations.md`).

What only dascore merges by is refused with `Error::NeedsDascore { why }`, naming the option, before anything is planned, for P2d's fallback to give dascore: `conflict` other than `Conflict::Raise` (`"drop"`, `"keep_first"`), and `tolerance` as a quantity (`Tolerance::Quantity`, text `dascore.get_quantity` reads, as `"20 ms"`). `tests/rust_api/test_merge.py::TestOptions` merges with each option built, through the spool hook's `("merge", dim, options)`, as dasrust's Python merges with it, and `crates/dasrust/tests/merge.rs` checks them and the refusals natively.

The merge needs only the `spool` feature. It plans with dascore's config defaults, `patch_kind_attrs`, `sampling_group_tolerance` and `max_shift` (the core's `values::tolerance::MAX_SHIFT`, which reads use too), pinned against `dascore.config` by `tests/rust_api/test_merge.py::TestConfig`.

Cost (2026-12-19, release, best of 25, a shared 24-core machine): a spool of seis's day, 24 hour-long 100 Hz float32 traces at each of 50 stations (1,200 members, each with the five NSLC text coordinates, over one shared array), merges into a spool of 50 outputs in 4 ms, `Spool::new` before it (1.5 ms) not counted: it plans over the rows the view already holds, and assembles nothing. Reading every output by `iter`, each assembled with its data unread, takes 2.3 ms more, and `load_all`, 1.7 GB, 111 ms. Where the odd hours start a tenth of a sample late, so the grid moves a label of every output, the merge takes as long, and reading the outputs costs what it does on the grid (3 runs each at a load of 8-10): `get` 52-60 µs, `iter` 2.6-3.1 ms, `load_all` 94-116 ms, where on the grid they took 56-83 µs, 2.9-3.7 ms and 99-246 ms. The regrid id, which hashes an output's 8.64 million labels, is worked out when its attrs are first read: 16-23 ms with its blocks on the pool, and 0.13 ms for that output read again.

### 2.8 Processing

`process/` holds dascore's processing methods, each a method of `Patch` under dascore's name. Each is a step over a kernel of the core, as dascore's processor is over its numpy kernel: it works out what the kernel takes of the coordinates, and what the result's coordinates are, refusing what dascore refuses with its class and message, and runs the kernel (`dasrust_core::kernels`). No arithmetic is written here.

- **Arguments.** What dascore requires is an argument: the dimension, then what is asked of it. What dascore has a default for is a field of an options struct named after dascore's processor, `#[non_exhaustive]` and built from `Default` by builder methods, as `Merge` is. An `Amount` is a number or a number of units (`2.5`, `(200.0, "ft")`), units read by the units core; one it leaves to pint is `Error::NeedsDascore`.
- **Data.** A method reads a lazy patch whole, and its result is in memory, where dascore's lazy backend plans some steps over the pieces of a read; a selection made first is all that is read. What it read is let go: the patch stays lazy, as dascore's does, so filtering a spool's members one by one holds one at a time. A patch several methods are called on is best loaded first. float32 data stay float32, and integers and bools are computed in float64. Where the bindings hand data a kernel declines to dascore's numpy kernel (NaN, mostly), the Rust API runs the kernel on them, as far as it gives numpy's answer there.
- **Attrs.** The call's line is added to `history`, as dascore spells it with `patch_history="standard"`, and the data id is derived from the operation's, its params the arguments not at their defaults, as dascore's processors give it (`process/call.rs`). An open end is spelled None (2.3).

| method | dascore's | kernel |
|---|---|---|
| `pass_filter(dim, band, &PassFilter)` | `pass_filter(dim=(low, high), corners=4, zerophase=True)` | `kernels::design` for the sections, `kernels::filter` to run them |
| `notch_filter(&[(dim, at), ...], q)` | `notch_filter(q, dim=at, ...)` | `kernels::design` for the section, `kernels::iir` to run it |

`Band` is the range of `pass_filter`: `(low, high).into()`, `Band::above(low)` or `Band::below(high)`.

`tests/rust_api/test_process.py` runs each method through the test hooks beside dasrust's Python patch: along each axis, for each dtype, option, unit and refusal, message included, and compares the design with scipy's sections over orders and corners.

### 2.9 Writes

`Patch::write_mseed(path, &Mseed)` and `Spool::write_mseed` write a miniSEED file, `Patch::write_sac(path, &Sac)` a SAC file of one channel, and `Patch::write_sac_files(dir, &Sac)` one a channel, named `NET.STA.LOC.CHA.sac`. Each of the first three has a form taking any `io::Write` (`write_mseed_to`, `write_sac_to`). They are the inverse of the readers: what `read` made of a file is written back as it was, and any other patch is written where the format holds it. What it does not hold is refused with `Error::Unwritable { format, why }`, never dropped or rounded: `why` names the channel, the first sample or time that does not fit, and the version or option that takes it.

The formats are the core's, beside their readers (`io::kernels::mseed::write`, `io::kernels::sac::write`), and each checks what it made with the reader's own code: the header of every miniSEED record, whether it continues the ones before, and at the end the patches the whole file would be read as; the times, the source id and the grid of a SAC header. The facade (`write/`) takes a patch apart into traces and puts the file in its place. A file is written whole under a name of its own in the same folder and then moved over the path, so a refusal or a failure leaves what was there. The file's permissions are kept, a read-only one is not replaced, and a symbolic link is followed. `write_mseed_to` and `write_sac_to` have written what came before a refusal. A spool's members are read one at a time, and a lazy patch stays unread.

**What is written of a patch.**

- **Dimensions** are `channel` and `time`, in either order, or `time` alone. Times are evenly spaced and run forward; SAC also takes times from a reference unknown (durations).
- **Codes** come from the text coordinates along `channel` that a read makes (`source_id`, `network`, `station`, `location`, `seed_channel`), or where there is none from the attr of the name. A source id need not be stated; stated, it must be the one the codes make, or in version 3 one they are read from. miniSEED needs a channel code. Version 2 holds 2, 5, 2 and 3 characters of them, version 3 source ids of 63; SAC holds 8 of each code, and may lack them all.
- **Samples.** miniSEED holds int32, float32 and float64. Narrower integers are written as int32, and wider ones where every value fits. SAC holds float32. Integers are written where float32 holds every one exactly, as it does up to 2^24; others, and float64, where `Sac::round_samples` is set.

**What is not read back.** The samples, times and codes are read as they were, but for these:

- channel numbers and their order: a read numbers a file's sources from 0 by station and source id;
- grouping: miniSEED is read into a patch for each network, location and channel code, with a row a station; a source's contiguous members are read as one stretch where they share a step, an encoding and a type; members that overlap are read in pieces, every sample there;
- integer types, read as int32 in miniSEED and as float32 in SAC;
- every other coordinate and attr, the units, history and ids among them, and the order of the dimensions;
- some labels, read a nanosecond off where the step is no whole number of nanoseconds or no decimal rate makes it: a file's start is a whole nanosecond, which a window of a 1024 Hz patch may not be on its grid, and miniSEED states the rate, which for one sample every 0.3 s is 3.3333333333333335 Hz.

**Times.** Version 2 of miniSEED states a record's start to the microsecond, and the rate as a ratio of integers up to 32,767, or in single precision where that is 0.0001 Hz or more off (the packer's choice, as the C library's: a single precision rate nearer a ratio than that, or past 32,767 Hz where the packer finds no ratio near it, is refused, though the format has room for it). Records are cut where the next starts a whole number of microseconds after the first, so a rate such as 1024 Hz needs no rounding. Version 6 of SAC states the step in single precision, and is read back exactly for a step of 0.01 s but not of 1/30 s. A start from a reference unknown is held in single precision too, and refused where that moves it by more than half a step, as it does a day after the reference at 1000 Hz. Version 3 and version 7 hold double precision. `round_times(true)` writes what the version does not hold rounded: in version 2 each record's start to the nearest microsecond, so a file may be read back in pieces, a record each, off by half a microsecond and by what the rate is rounded by over a record; in version 6 the step by up to 6 parts in 10^8. A sample that would come nearer its neighbour's time is refused still. No leap second is counted, as nothing in dascore counts one: a record that runs through one is written whole, as recorders write it, so it is read back as it was, and the C library, which counts them, ends it a second earlier than the patch does.

**Versions.** The defaults are the ones every program reads, version 2 and version 6. obspy 1.5.2 reads neither of the others: it finds no format in a miniSEED 3 file, fails on its first record when told `format="MSEED"`, and refuses a SAC 7 file for its size, with the footer. `tests/rust_api/test_write.py` holds this, so a later obspy that reads them shows there.

**Not read by `read` yet.** A version 2 file is recognised as miniSEED only where its first record has a network and a station code, and only capital letters and digits in them and in the channel's, by dascore's detection, which `read` follows (#29). Others are written, as other programs read them. A trace whose rate has so many digits that its grid cannot be counted is refused, as neither library reads one (#30); so is a spool whose members join into one.

`crates/dasrust/tests/write.rs` checks round trips, options, refusals and their messages, files, and seeded patches of any rate, start, length and size of sample, each of which is read back as it was or refused. `tests/rust_api/test_write.py` reads the files with dasrust, dascore, obspy and the C library, and writes again each file the readers' tests make.

## 3. What seis can pin

seis takes a release from crates.io from 0.0.1 on (`docs/releasing.md`), or pins a commit of this repository. Releases before 0.1 may change any of this; `CHANGELOG.md` lists each change.

- **Stable from P0** (changed only with notice):
  - `Patch`: `new`, `with_data`, `dims`, `shape`, `dtype`, `coords`, `attrs`, `data`, `view`, `load`, `is_loaded`, `select`;
  - `Data`: `from_vec`, `in_place`, `shape`, `dtype`, `view`, `load`, `is_loaded`;
  - `Attrs`, `Value`, `Element`;
  - `exact_time`, `range`, `labels`, `manager`, `MAX_INDEX_RUNS`, and `Ratio` (num-rational's, re-exported), the step `exact_time` takes;
  - `read`, `scan`, `get_format`;
  - `Range`, `End`, `Indexer`, `select_indexers`;
  - `Error`, to which variants may be added.
- **Stable from P1a:** `Patch::iselect`, `transpose` and `update_attrs`; `Query`, `Samples` and `iselect_indexers`. `select` takes a `Query`, which a `Range` converts into, and `Error::Select` carries a `kind`; both changed P0's signatures.
- **Changed by P1b:** `Error::Unsupported` carries a `why` beside its `path`, and `Patch::with_data` empties the data id (§2.3).
- **Stable from Milestone A's fixes:** `Coordinate`, `LabelKind`, `Label`, `Labels`, `coordinates`, `coordinate`, and `Patch::coordinates` and `coordinate`; `EngineError` with `kind` and `message`, and `Error::kind`; `Kind`, `Num` and `Ratio`, re-exported. These changed signatures seis may have written against:
  - `Error::Core` holds an `EngineError`, not the core's error; its `engine` accessor is hidden and not stable.
  - `End`, `Range`, `Query`, `Samples`, `Indexer`, `Value`, `LabelKind`, `Label`, `Labels`, and `Error`'s struct variants (`Unsupported`, `Declined`, `Undecided`, `Select`, `Shape`, `DType`) are `#[non_exhaustive]`: a match takes a `_` arm, or `..` in a variant, and a `Range` is built with `Range::new` or `Range::times`. Variants and fields may be added in a minor change.
  - `Kind` and `Num` are the core's enums, re-exported as they are: they too may gain variants, so a match on them takes a `_` arm.
- **Messages.** `EngineError::message`, and `Display` of any `Error`, fill the engine's message without Python (the core's `Error::message`): strings, numbers as numpy prints them, dtypes and sets as Python reprs them. A set lists its items sorted, or as given, where Python iterates them in hash order, an array is its items unpadded, and a coordinate or a caller's input is a placeholder; the bindings fill the same message with Python, and the parity tests compare theirs.
- **Re-exported from the core:** `Coord`, `CoordManager`, `CoordDType`, `DType`, `Region`. Their methods are the core's, which follows dascore's Python and may change; use them through this crate's functions, `Coordinate` for a coordinate's labels.
- **Stable from P2a:** `Spool` (`new`, `len`, `is_empty`, `get`, `iter`, `select`, `iselect`, `load_all`, `Clone`) and `Query::Value`.
- **Added by P2c, not yet stable:** `Spool::merge(dim)` and `merge_with(dim, &Merge)`; `Merge`, `#[non_exhaustive]`, built from `Default` by its builder methods, and `Tolerance`, `Conflict` and `Missing`, non-exhaustive; `Error::Unmerged { why, output }` and `Error::NeedsDascore { why }`, non-exhaustive.
- **Added by processing, not yet stable:** `Patch::pass_filter`, `Patch::notch_filter`, `PassFilter`, `Band` and `Amount`.
- **Added by writes, not yet stable:** `Patch::write_mseed`, `write_mseed_to`, `write_sac`, `write_sac_to` and `write_sac_files`; `Spool::write_mseed` and `write_mseed_to`; `Mseed` and `Sac`, `#[non_exhaustive]`, built from `Default` by their builder methods, and `MseedEncoding`, non-exhaustive; `Error::Unwritable { format, why }`, non-exhaustive.
- **Not stable:** `Data::lazy` and `Recipe`, which readers use; `relation`, hidden, the relation a memory spool of Rust patches reads, for the parity tests; `KINDS` and `SAMPLING_TOLERANCE`, hidden, the config a merge plans with, for its guard test; `READERS`, `Reader`, `Snapped`, `detection_order`, `base_attrs` and `MAX_SHIFT`, the tables reads follow, published for the parity tests.

## 4. Two implementations until the bindings move

The bindings (`dasrust-py`) orchestrate select, reads and spools over dascore's objects, calling dascore's helpers (`positional_indexer`, `compose_indexers`) and its pydantic models. The Rust API orchestrates the same steps in Rust, on the same core pieces. Until the bindings move onto the core's orchestration (P4), there are two implementations: the boundary suite keeps the Python one equal to dascore, and P1a's parity tests keep the Rust one equal to the Python one. They run through `_engine._rust_api` (`crates/dasrust-py/src/rust_api/`), hooks that take a Python patch's coordinates, data and attrs, build the Rust patch, run the operation and give back plain Python, compared in `tests/rust_api/` with the same operation on the Python patch, over the boundary suite's manager cases and a `(channel, time)` patch with miniSEED's text coordinates. The `chain` hook instead reads or scans a file natively and runs operations in turn, so windows of windows, transposes and attrs updates of read patches are compared with the same chain on dasrust's read, ids included, over MiniSEED, H5Simple and TDMS files.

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

seis's targets are 10 µs to create a patch and 40 µs to select from one. `cargo run --release -p dasrust --example cost` measures an hour of 100 Hz float32 samples (360,000) over caller memory, selecting five minutes. The `(1, n)` patch has the coordinates the miniSEED reader gives a trace: `channel`, `time`, and the text coordinates `source_id`, `network`, `station`, `location` and `seed_channel` along `channel`. Each time is per call, the best and median of 41 batches of 500 calls (2026-12-19, after P1a, 24-core machine shared with other builds, load about 6):

| case | best µs | median µs | target µs |
|---|---:|---:|---:|
| (a) create, 1-D, 1 coordinate | 1.30 | 1.32 | 10 |
| (b) select 5 min, 1-D | 1.24 | 1.35 | 40 |
| (c) create, (1, n), 7 coordinates | 2.90 | 3.00 | 10 |
| (c1) the 7 coordinates | 1.13 | 1.15 | |
| (c2) the coordinates and their manager | 2.27 | 2.34 | |
| (c3) the data and the patch | 0.86 | 0.89 | |
| (d) select 5 min, (1, n) | 2.70 | 2.79 | 40 |

Both pass with room: the 7-coordinate patch costs about a third of the create target and a fifteenth of the select target. Of its create, the manager's checks take about half, and the coordinates (five text stores among them) a third. Selecting from the `(1, n)` patch costs about 0.7 µs more than at P0, and from the 1-D one no more; these patches have no attrs, so no id is stamped (2.3). Section 7.5 gives the cost from Python.

## 7. Using the Rust API from a pyo3 extension

The P3 probe built seis's extension with this crate in it: a frozen pyclass over `Patch` with `read`, `scan`, `get_format`, `select` by time and channel codes, `data` and a constructor over the caller's numpy array, in a scratch clone of seis that is not pushed. The code below is the probe's.

### 7.1 The dependency

```toml
dasrust = { git = "https://github.com/DASDAE/dasrust", rev = "<a pushed commit>" }
```

A git dependency, not a path, so cargo builds what seis would. In seis's workspace (edition 2024, pyo3 0.30, numpy 0.30, thin LTO, one codegen unit):

- **Versions unify.** Arrow resolves to seis's 60.2 (this crate asks for 60.1), and ndarray 0.17, rayon 1.12 and num-rational are shared; `cargo tree -d` lists the same duplicates with and without dasrust (hashbrown, num-bigint, syn, none of them dasrust's). `Cargo.lock` gains 23 packages; none are pyo3's or numpy's, since the core has none.
- **Lints.** `cargo clippy -p seis-py --all-targets -- -D warnings` and `cargo fmt --check` pass; nothing at the boundary is flagged.
- **Build.** A clean `maturin build --release` (`CARGO_BUILD_JOBS=8`, load 5–14) took 213 s before and 205 s after: the wall time does not move, because seis-ml's model runtime already sets the longest chain of crates, and the core (100 s in one codegen unit, after the bundled SQLite's 29 s C build) compiles beside it. The CPU time grows from 541 s to 652 s, the crates compiled from 155 to 182, the extension from 47.3 to 51.0 MB, and the wheel from 16.6 to 18.1 MB.

### 7.2 Handing out the data

`Patch::view::<T>()` gives the samples in place, read first where they are lazy. The probe makes a numpy array over that memory with `PyArray_NewFromDescr`, flags 0, so it is read-only, and sets as its base a small pyclass holding a clone of the patch (an `Arc`), which keeps the buffer alive (abridged; the numpy calls are `unsafe`):

```rust
let view = patch.view::<T>().map_err(error)?;
let mut dims: Vec<isize> = view.shape().iter().map(|&n| n as isize).collect();
let mut strides: Vec<isize> = view.strides().iter().map(|&s| s * item).collect();
let owner = Bound::new(py, Held(patch.clone()))?;
let array = PY_ARRAY_API.PyArray_NewFromDescr(
    py, get_type_object(py, NpyTypes::PyArray_Type), numpy::dtype::<T>(py).into_dtype_ptr(),
    dims.len() as c_int, dims.as_mut_ptr(), strides.as_mut_ptr(),
    view.as_ptr() as *mut c_void, 0, std::ptr::null_mut(),
);
PY_ARRAY_API.PyArray_SetBaseObject(py, array.cast(), owner.into_ptr());
```

- numpy refuses `flags.writeable = True` on it, since its base exports no writable buffer; `owndata` is False and `base` is set, as seis's zero-copy tests ask.
- The pyclass caches the array in a `PyOnceLock`, so `p.data is p.data`. Its base is the small owner, not the pyclass, so caching makes no cycle. A view outlives its patch, and a selection its parent.
- A lazy patch loads with the GIL released (`py.detach(|| patch.load())`), then makes the array. Threads asking at once wait for one fill, and a patch from `update_attrs` shares its parent's (2.1).

### 7.3 The caller's memory

The probe's `Region` holds a reference to the numpy array, and the span of bytes its elements lie in, which it measures from the array's data pointer, shape and strides:

```rust
struct Borrowed {
    _array: Py<PyAny>,
    start: usize,
    size: usize,
}
```

`Data::in_place::<T>(Arc::new(region), offset, shape, strides)` then reads the array where it lies; a 1-D array becomes `(1, n)`. The array is never copied, frozen or changed: its flags are untouched, writable stays writable, and `np.shares_memory(x, p.data)` holds for contiguous, strided and reversed arrays (an RSS check over a 100 MB array sees no copy).

The probe refuses memory not aligned for `T`, or with strides that are not whole elements, with `ValueError` rather than filling it into a copy, so the patch always views the caller's bytes. Holding a reference keeps numpy from resizing the array; `ndarray.resize(refcheck=False)` can still free it, as it can under any numpy view.

The probe let Python write the array while the patch lived, holding the GIL around each Rust read. That is not enough under `in_place`'s contract (2.1): no byte may be written while any `Data` or `Patch` made from the memory lives, since the numpy array of 7.2 holds a view past the call that made it, and fills and gathers read without the GIL. The extension must control every writable alias of the memory and keep writability from being restored for that long. numpy's flags cannot show either: a view taken before an array is frozen stays writable (`alias = x.view()`, then `x.flags.writeable = False`), and an array owning its data can be made writable again. So a pyo3 extension keeps the contract one of two ways:

- **Own the storage.** Allocate it in Rust, or in a numpy array the extension makes and never hands out writable, and give Python only read-only views of it (7.2).
- **Copy it** into storage of its own, a `Vec` taken with `Data::from_vec`, which costs the copy and no contract. A caller's numpy array is copied so.

With the contract kept, a select need not hold the GIL for the caller's bytes: a select of a lazy patch releases it, since a gather may read the file, and one of memory may release it too.

### 7.4 Threads

`Patch` is `Send + Sync`, so the pyclass is `frozen` and needs no lock. Eight threads selecting and taking `data` from one patch get equal results, and eight first `data` calls on a fresh read patch return one array. `read`, `scan`, `get_format`, loads and lazy selects run with the GIL released. The core runs fills on its own rayon pool, not rayon's global one, so `py.detach` is right for them; with seis's own pool, the process has two pools until A4.

### 7.5 What it costs from Python

Per call, the best of 5 `timeit` repeats, two runs agreeing within about 10% (2026-12-19, 24-core machine shared with other agents, load 5–7, so rough). The probe, seis and ObsPy ran on Python 3.14; dasrust's and dascore's Python on 3.13 (ObsPy there ran within about 10% of its 3.14 times). Creates take a float32 array as a `(1, n)` patch with `channel`, `time` and four code coordinates, or a 1-D ObsPy trace with the same codes, times given as numpy `datetime64`; select keeps the middle half by time (`Trace.slice` for ObsPy, a view). The file is dascore's `etna_9n_3chan_10s.mseed` (three 1 kHz channels of 13,735 samples):

| µs per call | probe | dasrust Python `Patch` | dascore `Patch` | ObsPy `Trace` | seis `Trace` |
|---|---:|---:|---:|---:|---:|
| create, n = 1e4 | 5.3 | 56 | 148 | 9.6 | 34 |
| create, n = 1e6 | 5.3 | 54 | 145 | 10.9 | 16 |
| select a time window, n = 1e4 | 4.5 | 162 | 246 | 46 | 24 |
| select a time window, n = 1e6 | 4.6 | 168 | 252 | 47 | 25 |
| `data` after the first | 0.03 | 0.06 | 0.05 | 0.03 | 0.03 |
| read the file (all patches) | 37 | 936 | 1,873 | 599 | 622 |
| read it and take each patch's data | 174 | 922 | 1,883 | 575 | 623 |
| scan the file | 36 | 1,048 | 2,131 | 500 | 539 |

ObsPy's scan is `read(headonly=True)`. The probe's read is lazy; taking the data decodes the records.

- **pyo3's share is small.** With ns ints for the times, the probe creates in 3.1 µs and selects in 2.3 µs, against 2.9 and 2.7 µs in Rust for a patch with one more text coordinate: the crossing (argument parsing, the new pyclass) is under 0.5 µs. The rest is reading numpy `datetime64` arguments through two `astype` calls each, about 1.5 µs a value; an extension that reads the scalar's value and unit directly would save it.
- **Text selects are cheap.** On a `(1000, 1000)` patch with 1,000 station codes, an equality select takes 9 µs and a glob `S01*` 22 µs (ObsPy's `Stream.select` on 1,000 traces: 219 µs). Ten stations apart are gathered into a copy in 63 µs, element by element.
- **Coordinates are materialized** on each `coords` call: the labels of a 1e6-sample time coordinate are 8 MB, about 330 µs. Text comes back as numpy `<U` arrays, as dascore gives them, made from a list of `str`.

### 7.6 What A2's features would turn off

Native seis keeps every feature, the index included (decided 2026-12-19), and the build numbers give it no reason to drop any: its wall time does not move. The index is not among the API's defaults, as nothing in the API uses it before directory spools (P2b), so seis turns it on when they land. A lean or WebAssembly build of seis would turn off `index` (rusqlite and the bundled SQLite, the only C this crate brings, and its 29 s build before the core starts), `hdf5` (the HDF5 readers, `hdf5-reader` and its LRU cache) and, for WebAssembly, `parallel`, keeping `readers` for miniSEED and SAC.

### 7.7 What the probe leaves open

- **Labels.** The probe read core types this crate only re-exports to hand out coordinates (`CoordManager::entries`, `Coord::labels` and `to_bytes`, `Coord::partial`, `StringCoord::text`, `NumericCoord::num_dtype`). `Coordinate` now gives each coordinate's name, dimensions, kind, first label, step and labels as plain vectors (3), so an extension pins none of them; a numeric coordinate's labels are copied into the vector, as `to_bytes` copied them.
- **A select can read.** A select of a lazy patch whose positions are not one run fills that part at once (2.2), so for spools a channel select of lazy members is I/O.
- **Gathers copy element by element.** A row-wise copy where the last axis is contiguous would be faster, for the scale pass.
