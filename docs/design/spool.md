# D3 design: the spool, the relation and the index

What D3 builds: dascore's spool at the pinned dev commit aa861252, on an engine-held typed Arrow relation, with the index, selection, planning and patch assembly in `dasrust-core`. Ground truth: `.scratch/dascore-aa861252/dascore/core/spool.py` (4,090 lines), `io/index/*` (8,379), `utils/chunk_plan.py` (4,546), `utils/patch_assembly.py` (1,273), `utils/gaps.py` (401), `docs/notes/spool_chunking.qmd`, `spool_index.qmd` and `coordinates.qmd`. Line numbers below are in those files. Selection on coordinates is the coordinate core's (`docs/design/coordinates.md` §2.3, §2.8); this design only says where it is called.

## 0. Why the earlier engine stalled, and what changes

The earlier engine (`.scratch/reference/engine`, 21,480 Rust lines) moved SQL, ingest, walk and the planner's numeric core into Rust and measured large gains (get_contents 20k 501 → 41 ms, chunk-all 50k 860 → 397 ms, update noop 30k 654 → 23 ms). It stalled with 5,652 of 6,034 lines of `chunk_plan.py` and `planned.py` still in Python, for two reasons (PLAN.md "After P4b"):

1. The relation was a pandas frame of object columns, so every kernel needed Python glue to read columns into arrays (`_plan_columns`) and turn arrays back into frames (`_plan_frames`).
2. Coordinate selection on summaries was replayed through Python coordinate objects (`patch_local_adjusted_envelopes`, `_SampleTracker`).

dasrust removes both. The relation is a typed Arrow table that never leaves the engine except at the public frame edge, and selection on summaries calls the D1 coordinate core in Rust.

## 1. The relation

One row per patch, in presentation order, held as Arrow record batches in `dasrust-core`. Every spool kind produces the same schema; every operation reads and writes it. Two tables sit beside the rows: the defs table of coordinate definitions (§1.2) and the side table of load-only columns (§1.1).

### 1.1 Patch and source columns

| column | Arrow type | dascore frame column | notes |
|---|---|---|---|
| `_patch_row` | int64 | `_patch_row` | row id in its base (index row, registry id, plan output) |
| `_resolver` | uint8 (file, live, plan) | from the `source_path` scheme | how the row loads |
| `_ordinal` | int64 | hidden `s.ordinal` | source order key |
| `base_uri` | dict utf8 | joined into `source_path` | |
| `source_path` | utf8 | `source_path` | relative for a directory; absolute after a union; `memorypatch://<id>`; `plan://<token>/<n>` |
| `source_format`, `source_version` | dict utf8 | same | |
| `source_patch_key` | utf8 | same | empty for a one-patch source unless an HDF5 dataset path or a miniSEED key |
| `_mtime_ns`, `_size_bytes` | int64, nullable | `SOURCE_STAT_COLUMNS` | checked before an index-fed read |
| `dims` | dict utf8 | `dims` | comma joined |
| `_dtype` | dict utf8 | `_dtype` | data dtype |
| `_data_size` | uint64, nullable | `_data_size` | blanked on trimmed rows |
| `_modified` | bool | `_modified` | a selection or plan cut the row |
| `_attrs_complete` | bool | `_attrs_complete` | |

**The side table.** Columns only a load reads sit in a side table keyed by `_patch_row`, which `catalog/resolve.rs` reads for the rows it loads. Select, sort, chunk and slicing never copy it; a union concatenates its operands' side tables with their rows.

| column | Arrow type | dascore frame column | notes |
|---|---|---|---|
| `_path_attrs` | list<struct<key, value>> | `_path_attrs` (JSON) | hive pairs |
| `_attr_dtypes`, `_attr_defaults` | utf8 JSON, nullable | same | numeric attr dtypes; vendor model defaults |
| `_data_offsets`, `_data_chunk_rows` | list<uint64>, uint32 | same | byte layout for direct reads |

### 1.2 Coordinates: envelope columns per name and family, and one defs table

`c:<name>:<family>`, one struct column per coordinate name and value family, null where the row lacks that coordinate in that family. The families are int, float, datetime, timedelta, str and opaque (dascore's `value_kind` and `is_relative`). A name almost always holds one family, so it has one column. Mixed families under one name (datetime `time` in some rows, float `time` in others) are several columns, and the pandas edge builds dascore's object column only where they mix. Each column holds only its family's children, so kernels work per family over plain buffers and each child converts to numpy without a copy.

| child | type | dascore column | meaning |
|---|---|---|---|
| `dtype`, `units`, `dims` | dict utf8 | `_c_coord_dtype`, `_c_units`, `_c_dims` | as written; units never converted |
| `len` | uint64 | `length` | |
| `lo`, `hi`, `step` | int64 ticks (int, datetime, timedelta: ns, or the integer itself); float64 (float); utf8 `lo` and `hi` (str); none (opaque) | `c_min`, `c_max`, `c_step` | the row's envelope; float32 bounds are exact in float64, and `dtype` keeps the width |
| `complete` | bool | none | the row holds every label its definition has between `lo` and `hi`; false after a cut by samples that the row can't name, as by a second coordinate whose labels the index doesn't hold |
| `num`, `den`, `phase` | int64, tick families only | `_c_grid` | exact tick grid (coordinates.md §1.2) |
| `def` | uint32 | `_c_def_key`, through the defs table | the row's definition |

`step` is null unless the coordinate is one grid (rule 11). Integers are held exactly in ticks; dascore's index stores them as float64, so the edge presents float64 where dascore does.

**The defs table.** Run lists and full definitions sit in one table per relation, one row per distinct definition, referenced from each row by its `def` code, as the index's `coord_defs` and `patch_coords` share them. A million patches sharing a 100-run distance coordinate then hold one run list, not 10^8 run records.

| column | type | dascore | meaning |
|---|---|---|---|
| `def_key` | FixedSizeBinary(16), with a one-bit tag | `def_key` | the 16-byte hash; the tag says `fp:` (a `data_id`) or `sum:` (a summary hash) |
| untrimmed envelope | the family's `lo`, `hi`, `step`, `len`, `num`, `den`, `phase` | `_c_source_envelope` | the definition as its source states it |
| `run_count`, `runs` | uint32, list<struct<count, lo, hi, step>> | `coord_runs` | one entry per segment when 1 < n ≤ `max_index_runs` |

A trim overrides the row's envelope children and keeps its `def` code, so the untrimmed envelope that read hints and relative selection need is the definition's. A directory fills the table from `coord_defs` and `coord_runs` for the definitions its rows reference.

### 1.3 Attrs: one column per name and kind

`a:<name>:<kind>`, kind one of num (float64), str (dict utf8), bool, time (timestamp[ns]), dur (duration[ns]), matching the index's `<name>__<kind>` columns. An attr held under one kind presents as one typed column; under several, the edge coalesces them into an object column as dascore's `_flatten` does. Field metadata records each num attr's canonical units (`attr_meta.units`). `origin_id` and `data_id` are str attrs held as plain utf8, not dictionary-encoded, since each is unique per row. An attr named like a coordinate column is left out, its rows marked `_attrs_complete = false`, with one warning per name set (`_apply_attr_columns`).

### 1.4 Where rows come from

| base | built from | held | dascore today |
|---|---|---|---|
| memory | dasrust summaries of the patches (D2), one per distinct instance; the patch objects sit in a registry in `dasrust-py`, keyed by instance id | the relation itself | an in-memory SQLite index per spool |
| directory | SQL candidates over the on-disk index (§2), fetched into batches | a realization per view, filled batch by batch (§1.5) | SQLite → pandas |
| file | one scan of the file | as memory | an in-memory index |
| plan | a plan's output rows (§3.7), same schema | with the plan's members table | a fresh in-memory SQLite index per derived catalog |
| union | the operands' realized rows concatenated (§3.6) | as memory | a fresh in-memory index, rebuilt through pandas |

Only directory spools touch SQLite. Memory, file, plan and union relations skip ingest and SQL entirely, which removes the fixed cost that kept the earlier union at 80 ms (dascore 184 ms): about 35 ms per operand in pandas plus a memory index per operand.

What they state is still what dascore's index gives back. A float bound of -0.0 comes back from SQLite's REAL columns as 0.0 before SQLite 3.55.0, which stores an integral REAL as an integer, and as -0.0 from it on; dascore's index is the SQLite its Python links, so the bindings ask that SQLite as the engine loads (`note_negative_zero`), and the core's defs state float bounds and grid terms as it answers (`relation::defs::keep_negative_zero`). dascore's fix of DASDAE/dascore#1834 writes -0.0 as 0.0, so every SQLite gives 0.0 back; the Rust API states it so already (`docs/deviations.md`), and the probe goes once the pin includes the fix.

### 1.5 Views

A spool is a view over a base: `View { base, preds, log, order, ids, cache }`.

- `preds`: attr predicates and coordinate candidate predicates, in one Rust representation (`Pred`).
- `log`: coordinate selections in call order, each `(coords, samples, relative)`, as dascore's residuals. They adjust envelopes at realization and are applied again to each patch at load.
- `order`: a user sort spec; otherwise the base's default (directory spools present by time).
- `ids`: a fixed membership in presentation order (slices, arrays).

Realization: candidates (SQL for a directory, else the whole base) → exact predicate evaluation in Rust → order → membership → the patterns' matches → the log applied to each row. The presented frame's dtypes are decided on the candidates before the patterns, as dascore pivots its frame before applying a regex.

**Applying the log takes two passes** (`catalog/replay/`, dascore's `patch_local_adjusted_envelopes`). The first judges each selection on the envelope columns. A value range drops the rows it holds none of, and cuts those where one of its bounds lies inside the row's envelope; the envelope is the one the row had before any selection, since a bound of an earlier range can lie just past a label it keeps. A relative or sample selection may cut every row. A day of one-minute files over 100 stations gives 144,000 candidates, of which a range cuts at most 200. The second pass takes each cut row, and on it each dimension with every coordinate lying on it, and applies the row's cuts one after another as `Patch.select` does (`replay/kept.rs`):

- Where the row tells a coordinate's labels (`rebuild::known`: ticks on a grid; floats on the grid the index records, or on one needing no rounding), the coordinate core says which samples a selection of it keeps, and every other coordinate of the dimension whose labels are known takes its ends and its exact grid from those samples. Explicit windows take the samples of their pieces from the same labels where the row is `complete` and its ends are labels among them, and from the source otherwise (`plan/pieces.rs`).
- Of a coordinate known only by its ends, a value range narrows the ends. Which samples it cuts is unknown, so the dimension's own coordinate keeps its range, and every other coordinate on it is held with no range, step or identity.

A row cut by a value or relative range is marked modified. A row that positions alone leave empty stays, marked empty; any other row left empty drops. After the log, the rows a value range names are narrowed to the runs of their definition they still reach, on the runs' own labels where those are whole ticks, and a row reaching none drops (`clip_to_runs`).

**Batches.** A realization is a sequence of batches keyed by `(ordinal, patch_row)`, filled on demand and cached per base revision, as dascore's `_RevisionCache` does. A directory fetches them by keyset paging: each batch starts after the last key of the one before, never at an `OFFSET`. `spool[i]` fetches the batch holding `i`, iteration streams, and only whole-row operations (`chunk`, a non-default `sort`, `get_contents`) fill every batch. A `split` member realizes and pickles only its own rows.

**One evaluator decides.** Predicates are evaluated in Rust over Arrow for every base, and SQL narrows a directory's candidates. `index/query.rs` returns, for each predicate it lowers, whether its SQL is `exact` (the rows Rust accepts) or a `superset`; a predicate it does not lower (a regex) counts as a superset. A plan is exact when every predicate is exact and no selection in the log can drop rows (a `samples`, `relative` or unit-bearing selection, or a value range that may land in a hole between runs). Count, `LIMIT` and `OFFSET` go to SQL only for an exact plan. Otherwise dasrust counts the accepted rows, or streams ordered candidates until the requested window of accepted rows fills. This is the split dascore makes between `SQLiteIndexBackend.query_rows`/`count` and `PatchCatalog._requires_full_relation`. So there is one implementation of predicate semantics, and pushing more into SQL later (the scale pass) cannot change an answer.

### 1.6 The pandas edge

pandas appears only where the public API returns a frame (`get_contents`, `get_gaps`, `get_coverage`, `scan_to_df`). `dasrust-py` turns each presented column into a numpy array, numeric ones without a copy, and Python calls `pd.DataFrame(columns, copy=False)` and then copies once, since `get_contents` returns a writable copy. pyarrow is not needed; dascore does not depend on it at the pin. The relation also exports `__arrow_c_stream__` for callers who want Arrow.

| relation | presented as (dascore's dtypes) |
|---|---|
| one family int / float | float64 for both, since dascore's index stores numbers as floats (pinned by a literal test) |
| one family datetime / timedelta | datetime64[ns] / timedelta64[ns] |
| several families | object, values as dascore's `_pivot_coords` gives them |
| str | pandas 3 `str` |
| `_data_size` | Int64 (nullable) |

Presenters run as dascore's `PRESENTERS` (`utils/pd.py` 104): `_{c}_units` → `{c}_units`, `_dtype` → `dtype`, `_data_size` → `data_size`, every other `_` column dropped. Column order follows dascore's frame, which a boundary test pins.

## 2. The index on disk

### 2.1 Decision: own the index

dasrust owns `.dasrust_index.sqlite3`, identified by `dasrust_spool_index` in `meta_data`, at schema version 11: version 2 records the direction of coordinates stating no step (PB1 decision 1, 2026-12-04), and version 3 drops the Febus A1 rows of power spectral density earlier versions indexed as time series (dascore 1.0.0b1 skips those zones, #1814); version 4 adds what a host of native readers alone records, and version 5 drops the rows of MiniSEED files, a recording now one patch, since the kernel's keys are its own; version 6 drops them again, their patches and keys having changed before a release, and version 7 those of MiniSEED and SAC files, whose traces were numbered along `channel`, which now holds their codes; version 8 drops what version 4 added, and records whose readers scanned the files (`readers`); version 9 drops the rows of text labels held wider than their longest, whose ids are others, and the MiniSEED keys that count samples; version 10 replaces those of version 9 that dropped one of the two only; version 11 drops the rows of MiniSEED and ASDF files, which state a `sample_rate`. An older index is built again; a newer one is refused. Its schema and triggers live in `index/schema.rs` and no longer track dascore's statements or version. Python and the Rust API each keep an index of their own in the folder; the Rust API's is `.dasrust_index_rust.sqlite3`, of the same schema. Archives already indexed by dascore are scanned again on first use; each library leaves the other's index and legacy files alone. Hidden indexes are skipped by both walks.

The public `dascore.get_config().directory_index_map_dir` setting controls where external index locations are cached. dasrust uses its own hidden `.dasrust` child: `.dasrust_index_map.sqlite3` maps fsencoded root paths to explicit index paths, and `.dasrust_index_<BLAKE2b of fsencoded path>.sqlite3` holds indexes for read-only roots and directory formats. No dascore map helper is called. Dascore's non-hidden map artifacts are excluded from scans at the configured map location.

SQLite stays: one connection per index, owned by the engine, `BEGIN IMMEDIATE` writes, 30 s busy timeout, many readers and one writer. The earlier engine already has measured walk, diff, order and write paths for this schema, and SQLite updates in place, which Arrow or Parquet files would not without a compaction scheme.

### 2.2 Tables

The retained tables are: `meta_data`, `sources`, `patches`, `attrs`, `attr_meta`, `coord_defs`, `coord_runs`, `patch_coords`, `coord_variants`, `patch_row_floor`, the four count triggers and the two span triggers. Columns and encodings are owned here; `index/fetch.rs` decodes them into the relation's columns (§1), so numbers stored as float64 arrive as float64.

### 2.3 Writes and ordering

- Records (`records.rs`) are the transfer format: summaries → records (Rust) → one transaction per batch. No Python runs while the connection lock is held. Unit compatibility for attr columns comes in as a plan the edge made with pint, checked against `attr_meta` inside the transaction (P2's design).
- Ordering (`order.rs`, P3): directory sources are kept ordered by (has time, earliest patch time, path), with consecutive ordinals from a free base. Appends, oldest-first removals and in-place rescans rewrite no other row. Every write orders inside its own transaction.
- Memory spools present in construction order, `(ordinal, patch_row)`. A replaced source keeps its place.
- Time selections and time order read `idx_patches_time` (dascore's #1727): a selection with a lower bound `lo` also asks for `time_min >= lo - max_time_span`, which every overlapping patch meets, and the span is read in the same read transaction as the rows. Time order is `time_min NULLS LAST, ordinal, patch_row`. A spool's first read by position seeks the index: the row at that place in the index's own order (start, source, row), walked from the nearer end, then the rows sharing its start in presentation order; later reads keep the whole order.

### 2.4 Walk, update, moves, deletions, hive paths

Moved in from the earlier engine, reorganized, behaviour as P3 measured it against dev (900/900 and 1,200/1,200 differential steps identical):

| step | rule |
|---|---|
| walk (`walk.rs`) | readdir order, depth first; hidden names skipped (a hidden symlink still followed); `ext` filter; each directory offered once to the directory-format check (zarr, XMLBinary), served on the calling thread so dascore's ContextVar config is visible; rayon workers, sequential on wasm |
| problems | permission, symlink loop, non-UTF-8 name: reported through `on_error` (warn / raise `ScanError` / ignore) with dascore's wording, before the index changes |
| diff (`sync.rs`) | changed: stats differ (or no patches and `retry_unreadable`); stale: not walked; moved: a stale and a new source sharing a unique `(mtime_ns, size)` (a unit's manifest signature for directory formats), whose new path keeps every hive key of the old |
| moves | path and path attrs rewritten without opening the file; rescanned instead when the move drops a key or is ambiguous |
| scoped (`paths=`) | only the named files or folders; moves in caught by mtime; moved-out sources wait for a full update; a rebuilt or never-finished index ignores `paths` with a warning |
| hive (`hive.rs`) | `key=value` folder segments, `__` separated, file name never parsed, values stay strings, reserved and `_` keys skipped, path wins over file; percent-decoding in Rust; acquisition-key validation asks dascore's `validate_acquisition_key` once per distinct key |
| scan | native kernels on engine threads for formats they claim; every other file through dascore's FiberIO (lazy-and-readers.md §6); 500 sources at a time, each batch written in its own transaction as dascore's indexer writes them: those giving no patch wait until the scan meets one, and are written then though the scan stops in that batch: a patch of a unit walked before the one it stopped at, read natively or by dascore's scan of the rest (iterated as its scan steps, which say each input they reach); and the last waits for the scan's end, where a reader's missing dependency raises only if the update, or the batches an interrupted first update wrote, found no patch; with a client, each of its batches is written as it comes back |

P3's departures from dascore (symlink loops, non-UTF-8 names, vanished subdirectories, unsearchable folders reported instead of raising) go to `docs/deviations.md` with their tests. See decisions.

### 2.5 Version, decode and concurrency

Against dasrust's compiled `INDEX_VERSION` (§2.1): another identity → request a separate index path; incomplete → raise and say to delete it; older → rebuild; newer → error; read-only → raise on any mismatch. An index is built again, with a warning, when it is opened under other reading settings: the `snap`, the `max_shift` and whose readers read, dasrust's or dascore's alone (`native_readers(False)`), are recorded, and opening under others an index that finished its first update or holds sources (an interrupted first update's batches) rescans, where its rows are first read, with dascore's `UserWarning` ("The index of {path} was scanned with snap=...; rescanning its files with ..."), which says of the settings only what differs ("... scanned by dasrust's readers; rescanning its files by dascore's readers, as under native_readers(False)."). The page cache grows to 64 MB only inside write transactions (P3b). Multiple dasrust processes share one file, writing under `BEGIN IMMEDIATE` and waiting on the busy timeout.

## 3. Operations over the relation

Each operation keeps dascore's semantics, exception classes and messages. Messages are built in Rust; `dasrust-py` fills in `repr()` of the caller's original arguments where dascore's f-strings use `!r`, and emits warnings from the calling thread with dascore's categories. The edge converts quantities, percentages, datetime-likes and `GapTolerance` into the relation's units and ticks, once per distinct unit present.

### 3.1 `select`

| aspect | semantics (dascore) | engine |
|---|---|---|
| names | bare kwargs resolve attrs first, then coords; `_attrs`/`_coords` name the namespace; unknown or doubly given names raise `InvalidSpoolQueryError` | `catalog/names.rs` |
| attr scalar | typed equality within the selector's kind; a string becomes a time where the attr holds times; `""` is a str | `Pred::Eq` per `a:<name>:<kind>` |
| attr glob | a string with `*?[` matches as SQLite GLOB, str kind only | GLOB matcher in Rust (no regex crate needed) |
| attr collection | `IN` per kind; values of no held kind are dropped | `Pred::In` |
| attr range | inclusive; bounds of one kind; unit-bearing bounds converted to the column's canonical unit | `Pred::Range` |
| attr regex (`re.Pattern`) | `pattern.search` on str values, applied after the frame is pivoted | candidates: the rows holding text under the name (`IS NOT NULL` in SQL); the edge evaluates Python's `re` over the distinct texts, and the matches are kept after the frame's dtypes are decided on the candidates (§1.5) |
| `source_path` | selects like a str attr on the presented path | |
| coord range | a `(start, stop)` 2-sequence or slice, None/`...` open, both ends inclusive; the bounds' kind picks the family (a time range never matches float time); quantities convert per stored unit, NULL-unit rows stay candidates | candidates by envelope overlap; a row a bound cuts keeps the samples the coordinate core selects of the labels its definition rebuilds, or its ends inside the bounds where it rebuilds none (§1.5) |
| coord labels | on a coordinate of text: a string, which is a glob where it holds `*?[`, a list, a set or an array of strings, each a label and, where it holds `*?[`, a glob, or an `re.Pattern`; not with `samples=True` or `relative=True` | candidates: the rows whose ends leave room for one of the labels, judged in Rust on the index's definitions, of which there are few; a row of one label exactly. No label is read, but of a plan's outputs whose rows do not tell the ends of their text: a row of several is cut as its patch loads, to none at times, and until then states the range its dimension had, no step, and nothing of what else lies along it (`catalog/replay/labels.rs`). `load_coords` reads those rows and leaves out the empty ones; a later selection by samples or relative bounds along such a dimension is refused |
| result of a trim | trimmed envelopes, `_modified`, `_data_size` and `data_id` blanked (`origin_id` kept), rows a selection empties dropped; the other coordinates along the dim state the samples kept, or no range where nobody can tell which are; rows a range leaves in a hole between runs dropped | `catalog/replay/` |
| `relative=True` | candidates: coordinate exists, with unit compatibility; bounds resolved per row (`min + v`, or `max + v` for negative), a quantity in each row's units (seconds for times), and from the samples the selections before it left; crossed bounds select nothing, and a row an earlier sample range emptied drops | same replay |
| `samples=True` | coordinate-only; never excludes patches; applied at load; envelopes adjusted only where the row tells its labels; `data_size` blanked on every row | same replay |
| `(n, 2)` arrays | explicit windows: one piece per window per source, window order, duplicates kept | deferred with `cut` (decisions) |

Errors, as dascore: `"{name!r} is not an attribute of any patch in this spool."`, `"Cannot use {value!r} as a spool query value."`, `"Range {value!r} has no usable bounds."`, `"Range bounds {value!r} have mixed kinds ({kind}, {knd})."`, `"Range {value!r} has lo > hi after coercion."` (all `InvalidSpoolQueryError`); `"Coordinate range for {name!r} must be a length 2 sequence."` (`ParameterError`); the boolean-mask and scalar refusals (`InvalidSpoolQueryError`, `dascore.io._index.query.resolve_query`); `"samples=True selections are coordinate-only; got attrs {sorted(...)}."`; `UnitError` `"Cannot query unitless {name!r} with units {units!r}."` and `"Coordinate {name!r} has no units compatible with {first!r}."`.

### 3.2 `unselect`

The complement of an attr-only `select`, taken against `select` itself by row membership (spool.py 1182). Refusals: `samples`/`relative` (`ParameterError` "Spool.unselect does not support samples or relative selections."); patch coordinates (`InvalidSpoolQueryError`, the long message at 1243); nothing stated (`ParameterError` "unselect needs something to remove; ..."). The inventory branch is deferred.

### 3.3 `sort`

`sort(name)`: a coordinate sorts by its minimum, an attr by its value, and `{c}_min` means coordinate `c`. Anything else raises `IndexError("Invalid attribute. Please use a valid attribute such as: 'time'")`. Nulls sort last whatever the direction, and ties break by `(ordinal, patch_row)`. A coordinate under several kinds gets one key per kind in name order (num, str, time), so numbers, then text, then times; `time` itself sorts absolute times first, then every other kind on one key (oddity 2); an attr with several kinds sorts by its first kind's column only (query.py 696–754). All of this is done in Rust over the relation: SQLite's value ordering (null < numbers < text) reproduced, integers and reals compared exactly.

### 3.4 `chunk`

Planner semantics are `spool_chunking.qmd` and coordinate rules 5, 6, 8 and 9, unchanged:

| piece | rule |
|---|---|
| cells | kind (`group=`, default `patch_kind_attrs`; explicit names must exist somewhere); structure (dims, every other dim's coordinate identity, the chunked dim's units normalized per dimensionality, family; a coordinate that a selection cut goes by the labels left of it, or, where nothing at hand tells them, by its source's identity and what cut it, so that patches of equal coordinates join after equal selections, `assemble/cut_coords.rs`); sampling (steps within `sampling_group_tolerance` of the group's smallest, same direction; step-less rows by the direction their labels run, one running neither way taking its nearest directed neighbour's, `_split_directions`) |
| seams | furthest label so far; join within `max_shift` of one step on the earlier patch's step, at label precision; overlaps trimmed, earlier patch wins; `tolerance` as steps, a width (quantity, timedelta) or a `GapTolerance`; a seam wider than 1.5 steps joined by `tolerance` warns |
| rows | a row whose samples only its source tells (a selection cut it on a coordinate without a step, or its runs are past `max_index_runs`) is read first as it loads, once for rows of equal coordinates, with one warning that counts the files; a row that a selection leaves no sample of is left out; the others are cut at the runs their definitions list (`assemble/frames.rs`, `plan/unseen.rs`, `plan/emptied.rs`) |
| grid | one per stretch: the roundest stated step that keeps every patch's ends within `max_shift` of their numbered positions, else spread evenly; exact tick fractions; no grid for a stretch holding a stepless piece or needing a fractional step under 100 ticks |
| windows | half-open `[start, start + length)` from the stretch's first label, every `length − overlap`; a window holds the samples whose labels on the stretch's grid fall inside, and members map back onto each source's own lattice (source-lattice snapping), so no sample is lost or doubled at an edge; `get_intervals` uses numpy's `arange` arithmetic per kind |
| partials | complete when it ends ≤ one sample past the group's last; dropped unless `keep_partial` |
| sizes | a data size per partition: `n = floor(bytes / (itemsize · other dims' samples)) / packing`; packing is the highest local sample density; a one-sample output that exceeds the request warns |
| dtype | per output: the members' upcast |
| conflicts | other attrs equal within a partition (null and `""` are values); `raise`, `drop`, `keep_first`; history, SEG-Y text header and ids never policed; differing histories warn at load |
| re-chunk | the same dim collapses to the members, unless their rows do not say what they load: the plan is a fill or the pieces of windows, a concatenation that dropped or picked among conflicting attrs, or one of members without a step (but for a concatenation that no selection cuts); or a sample or relative selection, or one on a coordinate riding the dim, trims them (`assemble/over.rs`). Another dim plans over the outputs, and so does a chunk of a fill, over the rows that the fill read |

Kernels: the earlier `plan.rs` (seams, cells, grids, lattice labels) and `chunk.rs` (partitions, windows, members, pieces, carried grids, police), with their pyo3 glue removed and their inputs read straight from the relation's columns. The edge resolves only pint quantities, data sizes (`get_byte_count`), `GapTolerance` per distinct (dtype, units), and config values.

Errors, as dascore (chunk_plan.py line): `ParameterError` "Chunking only supported along one dimension. You passed kwargs: {kwargs}" (2919); the explicit-window refusal (2927); merge mode with `keep_partial`/`overlap` (2946); "Chunk value must be greater than 0." (2952); `max_shift` range (1590); `on_missing_dim` value (1424); `on_incomplete` and `fill_value` refusals (spool.py 2433, 2436). `ChunkError` "No patch in the spool has a {name!r} dimension to chunk." (2957); missing dim with its count and rows (1486); "Could not chunk. No segments with sufficient length found." plus its detail (3329, 3355); the three size errors (2266, 2274, 2281). `UnitError` for a dimensionless or unitless quantity (2372, 383). `InvalidSpoolQueryError` for unknown group names (306). `CoordMergeError` "Cannot merge on dim {name} because {col} holds conflicting values. ..." (2550). Warnings: `snap_coords` deprecated (spool.py 214); tolerance spread (4152); one-sample size (3321).

### 3.5 `get_gaps` and `get_coverage`

Same cells and seams as `chunk` (rules 1–4), over the rows the spool presents (a chunked spool reports its outputs; never collapsed), read and cut as those of `chunk` are. A dimension of text has no holes and is refused. `on_missing_dim` defaults to `"drop"`.

- Gap rows: `{d}_min` (the last sample before), `{d}_max` (the first after), `{d}_step`, `gap_size = max − min`, `missing` (samples missing on the earlier step, NaN without one), `group_id`, then the carried group attrs. Sorted by `(group_id, {d}_min)`.
- Coverage rows: min, max, step (`get_middle_value`), `span`, `gap_total`, `covered`, `coverage` (1.0 for a zero span), `missing` (summed, NaN if any is unknown), `group_id`, carried attrs.
- Empty results keep dascore's empty dtypes.
- Errors: `ParameterError` "Cannot report on {name!r}: no {missing} in the relation. Valid dimensions or columns are {dims}." and the group-column collision.

Built in Rust from the seam kernel's output (`plan/report.rs`).

### 3.6 Union (`+`) and `concatenate`

Union: the operands' realized relations are concatenated. Attr and coordinate columns are unified by name, kind and family (absent ones null), the defs tables merge by `def_key` with each operand's codes remapped, the side tables concatenate with their rows, relative paths are made absolute, and the same patch keeps one row, at its first position with its latest metadata. The rows of each operand keep the order it presents them in: they are numbered by it, and share one ordinal. Identity is (absolute path, key) for files, the instance for live patches, and (token, output) for plans. A view whose selections trim what loads contributes its realized rows through an identity plan that applies its log again at load (dascore's `_materialize_lossy`). No rows are rebuilt through pandas or a memory index. A trimmed view therefore no longer dedupes against its source. Inventories are deferred.

`concatenate(dim=count)`:

- Partitions as `chunk`, conflicts as `chunk`.
- Rows are ordered along the dim, or by spool order where nothing orders them, and bundled by `count` (None means the whole partition).
- A dim no patch has concatenates along a new axis.
- A row is one member, whatever holes it has, and an output lists the runs of its members.
- Assembly keeps every label, each member its own segment unless it continues the one before exactly; overlapping labels give an unordered coordinate and a warning.
- Errors (`dascore.utils._chunk_plan.build_concat_plan`): exactly one keyword; a whole number of at least 1; envelope attrs colliding with a new dim. Warnings: the all-missing new dim (`DASCoreWarning`), and the `check_behavior` deprecation.

### 3.7 Derived and planned catalogs

A plan is `Plan { token, mode: chunk | concat | identity, dim, members, outputs, merge }`.

- `members` is a table of `output_id`, parent row reference, per-dim trims, `_modified`, the stretch slice (`_c_stretch`) and the source range.
- `outputs` is a relation in §1's schema, with its own defs table and `_resolver = plan`, so select, sort, chunk, gaps and union on a chunked spool are the ordinary operations.
- The plan holds a reference to its parent base and the parent view's log. Nested plans are rows whose resolver is another plan.
- Collapse (re-chunking the same dim) reads `members` restricted to the presented outputs, in plan order, with `_modified` carried (dascore's #832 fix). A collapsed plan's members load from their sources without the selections made before the first plan, a file read with the row's ranges as hints (`PlanResolver._load_member`); a row whose source spells the dimension in other units takes the plan's (`assemble/collapse.rs`).
- Outputs state the coordinates they hold off their dimensions from their members (`plan/auxiliary.rs`, `_aux_coord_info`): envelopes joined, a rider's cut to each member's window by the rule of selections (`catalog/replay/`) and unknown where the row can't tell the samples, an identity only where the values survive assembly.

Planned catalogs, computed at first use, cover `fill_gaps` (`_PendingFill`). They are outside the MVP; the `Plan` type leaves room for one.

### 3.8 `get_contents`

The presented realization (§1.6), a caller-owned writable copy. One pass, no presenter frames.

### 3.9 Iteration and indexing

| call | semantics |
|---|---|
| `len` | the index's patch count for an unfiltered directory view; an SQL count for an exact plan (§1.5); else the count of accepted rows |
| `spool[i]` | the row at presentation position `i` (negatives count from the end, through `len`), from the batch holding `i` (§1.5). An exact plan finds the key at a position past the filled batches with one `LIMIT 1 OFFSET` query, and batches page on from that key; any other plan fills batches in order up to `i`. Batches never page by `OFFSET`, which cost the earlier engine 581 ms per seek at 1M sources and 5.4 s at 10M. `IndexError("index of [{item}] is out of bounds for spool.")`; `MissingPatchError` passes through |
| `spool[a:b:c]` | a membership view; for an exact plan, a forward contiguous slice pushes `LIMIT/OFFSET` into SQL |
| arrays, lists, Series | bool masks of exactly `len` (a Series must carry `get_contents`' index); int positions bounds-checked, duplicates collapsed (set semantics); dascore's selector errors (`Spool._as_selector_array`) |
| `iter` | streams the realization's batches, at the base revision iteration began on; rows that cannot resolve are skipped (#583), but a miniSEED file's that no longer holds the patch raise |
| `iterate(max_in_flight=n)` | as iteration, with the engine filling the next `n` patches' data on its pool (lazy-and-readers.md §4.4); `ParameterError` "max_in_flight must be a non-negative integer." |
| `split(size, count)` | membership windows over the ordered ids; needed by `map` with a client; each member realizes and pickles only its own rows, a key lookup; dascore's messages, including its `spool_count`/`spool_size` wording |
| pickling | the view's rows as Arrow IPC bytes, with the defs and side-table rows they reference, plus the live registry's patches, plans and index path |

### 3.10 `update`

As dascore (spool.py 3419): read-only raises; a view raises `InvalidSpoolError` with the "only allowed on a root spool" message; a directory re-indexes (§2.4) with `paths`, `retry_unreadable`, `on_error` and `client`; a file rescans and re-sniffs; a memory spool returns itself. With `client`, the changed files are scanned in its workers through dascore's batch scan, in the batches dascore's indexer hands it, each written as it comes back.

### 3.11 `map` and `get_patch_names`

These are bound from dascore unchanged (`dascore.utils.misc._spool_map`, `dascore.utils.patch.get_patch_names`). They use only the public spool surface: iteration, `split`, `get_contents` through `scan_to_df`. That works because `dasrust.Spool` subclasses dascore's spool interface, `BaseSpool` (P5, #1755), with dascore's namespace mixin and display, which dascore's checks of any spool ask: `dascore.io.core.scan_to_df`, `dascore.io.core.write`, `dc.spool`'s dispatch and the `patch_function` wrapper. `isinstance(x, dascore.Spool)` asks for dascore's own spool and is False for dasrust's (decided 2026-11-26). Nothing of dascore's `Spool` is inherited, so a verb dasrust does not define is missing rather than a stub, and a verb dascore adds later never runs dascore's catalog code on a spool that has none.

### 3.12 Construction and equality

- `spool(obj)` dispatches as dascore (spool.py 3917–4090): path (directory, file, remote single file through dascore), patch, sequence of patches or paths (one union), spool. dascore's messages are kept: "spool needs a data source, an index, or both.", "Could not get spool from: {obj}", "could not get spool from argument: ...".
- `==` compares semantic rows as dascore's `_eq_state`: identity, provenance, def keys, grids, sizes and stats are dropped, columns sorted, and trims folded in.

## 4. Patch assembly from plan rows

`assemble/` builds one output patch from its plan row and members, without loading member patches where the rows describe them (dascore's index-fed path, made the only path for file members).

| part | source |
|---|---|
| chunked dim coordinate | the output's slice of its stretch grid (`_c_stretch` → a D1 grid); a stretch with no grid joins the members' trimmed labels (`concat_coords`); concat mode joins members' coordinates as segments |
| other dims' coordinates | the coordinate the structure key guarantees members share, from the first member's envelope and definition when exact, else from its source's metadata (native kernel, or the dascore reader's metadata) |
| non-dim coords on other dims | `conflict`: `keep_first` keeps the first member's, `drop` drops; both warn naming it |
| associated coords along the dim | members' trims concatenated |
| attrs | the output row's carried attrs; plus what the index never holds (history, SEG-Y text header, attrs of an incomplete row) from the first member's metadata, read without data; a histories-differ warning compared across members |
| ids | `origin_id`/`data_id` derived from the members' `data_id`s in order, by the identity rules (D1 `values/ids/`), byte for byte |
| units | members converted to the plan's unit spelling (dascore's `_in_plan_units`), except in identity mode |
| data | a recipe (lazy-and-readers.md §2): each member is a window of its source (stored, live or another plan's output recipe) placed in its box along the dim and cast once to the output dtype |
| checks | each distinct member file's stat is compared with the row's; a changed source sends that output down the metadata-read path, as dascore's `_sources_unchanged` does |

Identity mode loads one member and applies the parent log by selecting on its coordinate, which slices its recipe. A `select` on a plan output slices the output recipe and keeps only the members it reaches.

## 5. Module layout

**`crates/dasrust-core/src/`** (beside D1's `values/` with its `ids/`, `coords/`, `manager/`)

```
relation/   schema.rs (columns, families, kinds), defs.rs (the defs table), side.rs (load-only columns), batch.rs (builders), unify.rs (union of schemas and defs), present.rs (edge column plan), ipc.rs
catalog/    view.rs (batches, keyset paging), names.rs, pred.rs (evaluation), replay/ (which rows a selection cuts, the samples each keeps, its runs, the hints a reader gets), order.rs (sort keys), resolve.rs (row and side table → load request)
index/      conn.rs, raw.rs, schema.rs (DDL and triggers), meta.rs, query.rs (candidate SQL, exact or superset per predicate), fetch.rs (rows → batches, defs, side table), records.rs, ingest.rs, write.rs, order.rs, walk.rs, sync.rs, hive.rs
coords/     intervals.rs (windows of a range, which resample uses too)
plan/       seams.rs, cells.rs, grids.rs, chunk.rs, concat.rs, pieces.rs (explicit windows), cut.rs, unseen.rs (which rows to read), emptied.rs, auxiliary.rs (riders), police.rs, report.rs, derived.rs
assemble/   mod.rs (the plan a spool keeps: members' windows, trims and order, its pickle), over.rs (the rows a plan is made over), frames.rs (those rows read and cut), cut_coords.rs (coordinates cut on other dimensions), collapse.rs (the members a re-plan plans over)
error.rs    kinds with message text; warnings collected per call
```

Host callbacks (directory-format checks, acquisition-key validation, Python-only scans, regex masks) go through a `Host` trait that `dasrust-py` implements. Core never names Python.

**`crates/dasrust-py/src/`**: `spool.rs` (the `View` pyclass), `relation.rs` (numpy columns for pandas, `__arrow_c_stream__`), `host.rs`, `errors.rs`.

**`python/dasrust/core/spool.py`**: `Spool(dascore.Spool)`, `spool()`, docstrings taken from dascore's at import; `_edge.py` additions (selector values, quantities per unit, `GapTolerance`, regex masks, frame building). Estimated under 600 Python lines for D3.

## 6. Migration map: the earlier engine's spool modules

| module (lines) | verdict | home | pyo3 to strip |
|---|---|---|---|
| `engine.rs` (1,027) | redesign: connection, transactions, page cache, commit timer; drop the transitional `execute`/`executemany`/`fetch_arrow` surface and sqlite3 exception mapping | `index/conn.rs` | `Connection` pyclass, error mapping (97 refs) |
| `raw.rs` (150) | keep | `index/raw.rs` | none |
| `meta.rs` (169) | keep | `index/meta.rs` | none |
| `fetch.rs` (195) | redesign: rows → typed Arrow builders for the envelope columns, defs and side table; Python parameter binding goes | `index/fetch.rs` | `param_from_py` (15 refs) |
| `query.rs` (612) | redesign: candidate SQL from `Pred`, each lowered predicate marked exact or superset | `index/query.rs` | `spec_from_py` (16 refs) |
| `relation.rs` (1,212) | drop: it reproduced pandas' inference and object columns; replaced by `relation/` and `index/fetch.rs` | — | — |
| `arrow.rs` (339) | drop the dense-union object columns; keep typed builders | `relation/batch.rs` | 2 refs |
| `records.rs` (1,087) | keep the structs, merge and with-paths; drop the dataclass views and pickling | `index/records.rs` | 141 refs |
| `ingest.rs` (1,473) | redesign: dasrust summaries → records natively; Python callbacks only at the FiberIO edge (dascore summaries) | `index/ingest.rs` | `Ctx` of Python callables (131 refs) |
| `write.rs` (1,426) | keep, with trigger muting and batched counts as dascore's `_counted_inserts` | `index/write.rs` | 8 refs |
| `sync.rs` (713) | keep | `index/sync.rs` | `SyncPlan` pyclass (7 refs) |
| `order.rs` (466) | keep as is | `index/order.rs` | none |
| `walk.rs` (816) | keep; format checks through `Host` | `index/walk.rs` | `Listing` pyclass, callbacks (42 refs) |
| `hive.rs` (240) | keep | `index/hive.rs` | wrappers, key callback (18 refs) |
| `idhash.rs` (103) | keep | D1 `values/ids/` | 1 ref |
| `plan.rs` (1,775) | keep the kernels; inputs from the relation | `plan/seams.rs`, `cells.rs`, `grids.rs` | `PyResult` returns in kernels, five pyfunctions (135 refs) |
| `chunk.rs` (2,747) | keep the planner (lines 1–2030); drop the 700 lines of dict-of-arrays glue | `plan/chunk.rs`, `coords/intervals.rs`, `police.rs` | 155 refs |
| `summary.rs` (3,192) | redesign as D1 `CoordSummary` and D2 `PatchSummary` over native runs; nothing Python-held | D1 `coords/summary.rs`, D2 | 394 refs |
| `lib.rs` (76) | drop | `dasrust-py` | — |

## 7. Boundary test plan

Generators live in `tests/core/spool_cases.py`. They are seeded; a case is a plain spec that builds through both libraries.

| axis | values |
|---|---|
| layout | 1–3 stations (`acquisition_key`), 1–8 patches each; dims from (time, distance, a third such as `channel`), 1–3 of them, any order |
| time family | datetime64[ns], datetime64[us], timedelta, float seconds, int; mixed families under `time` across stations |
| steps | 1 ms, 1/1024 s (exact fraction), 1/3 s, float 0.1, int 3, descending distance |
| seams | contiguous, jitter within and beyond `max_shift`, 1.3-step and k-step gaps, overlaps on grid and half a step off, half-step seams |
| coordinates | grids, irregular labels, multi-run coordinates (from `concatenate`), riders and non-dim coords, float32 grids, reversed |
| units | m vs ft vs none on distance; `10 m` |
| data | float32, float64, int16; data_size known and unknown |
| attrs | `data_type` conflicts, tags, missing values (null and `""`), one name holding int in some rows and str in others, ids |
| materialized as | a memory spool; DASDAE files written by dascore's writer into a temp directory, indexed (plain and hive folders, multi-patch files); a single-file spool; a union of one memory and one directory spool |

Operation sequences: seeded chains of 1–6 steps, weighted by use, run through `boundary.both`, which gives each library its own copy of a directory.

- `select`: every attr form, coord absolute, relative and samples, open bounds, quantity, percent, `source_path`.
- `unselect`, `sort`.
- `chunk`: lengths, None, overlap, `keep_partial`, every `tolerance` form, `max_shift`, `conflict`, `group`, `on_missing_dim`, byte sizes.
- `concatenate`: count, None, a new dim.
- Union with a second generated spool; indexing (int, negative, slice, mask, int array, Series); `len`; iteration.
- `update` after file edits: add, rewrite, touch, delete, rename, move a hive folder.
- Terminal: `get_contents`, `get_gaps`, `get_coverage`, `map(np.sum)`.

A chain stops when both raise; one raising alone is a failure.

Compared at every step, in the comparator's two tiers (coordinates.md §6):

- `get_contents()`: columns in order, dtypes, values exact, NaN/NaT aware; ids exact where they derive deterministically, up to consistent renaming only where they come from random roots;
- `len`, and the patches iteration yields, each through the D0 comparator (data bytes, coordinates, attrs, ids), which fails any spool, patch, manager or coordinate on the dasrust side whose class is not dasrust's;
- the gap and coverage frames;
- `==` against a second realization;
- errors and warnings.

Volume: 1,000 chains by default at `-n 3` and 2,000 under `--deep` (they are most of the suite's time), and every failing seed kept as a regression case. The earlier `compare_plan.py` reached 8,276 records over 220 seeds; the default run matches that.

Literal tests pin each oddity in §8 and every deviation in `docs/deviations.md`. A test asserts that `dasrust.Spool` inherits no public callable from `dascore.Spool` (§3.11). Rust-side invariants:

- order: consecutive ordinals after random edits (`stress_order.py`'s cases, as a Rust property test);
- planner: windows partition a stretch's samples, members cover outputs exactly;
- predicates: the SQL candidates are a superset of the Rust evaluation on generated rows in an in-memory SQLite, and equal to it wherever `query.rs` marks every predicate exact;
- selection: a row states the samples its selections leave (`catalog/replay/mod.rs`; against dascore, on generated spools, `tests/core/test_spool_selection.py::TestRiders`);
- the presentation dtype table.

Coexistence tests build and read each library's own index in the same directory in both orders, checking that the other file is unchanged. Native indexing tests compare public contents and read-ahead behavior.

Bench rows (dascore column): q20k get_contents, select station+hour, `spool[i]`, union; chunk50k chunk-all-10 min, `time=None`, gaps, coverage; memory 5k contents, select and chunk; update noop, small change and rename at 30k; walk 200k; dir 3k fresh scan.

## 8. Oddities (matched unless decided otherwise)

1. **Fill `x_max` one past what loads.** A `fill_gaps` over an int coordinate selected between samples states `x_max` 75 where the loaded patch ends at 74 (P4b). `fill_gaps` is outside the MVP; this is carried to when it lands.
2. **Multi-kind sorts.** Sorting by an attr held under several kinds orders by the first kind's column only; the other kinds' rows sort last in ordinal order. `time` alone sorts absolute times first and then compares durations (in ns) and float seconds on one number line, so a 1 s duration sorts after a 5.0 s float. Datetimes and durations under any other coordinate name share the `min_int` key and interleave the same way.
3. **`sort` error.** An unknown name raises `IndexError` suggesting `'time'`, whatever the spool holds.
4. **`split` wording.** Its error names `spool_count`/`spool_size`, though the parameters are `count`/`size`; a non-integral `size` is rounded up.
5. **Duplicates.** Duplicate int positions collapse (`spool[[0, 0]]` holds one patch), while explicit-window `select` keeps duplicates.
6. **`len` vs iteration.** `len` can exceed what iteration yields (#583 skip).
7. **Contents vs loaded patches.** An inexact coordinate selected twice keeps the first selection's envelope ("left to the patch"), so `get_contents` can state a wider range than the patches load.
8. **Equality ignores ids.** Spool `==` drops `origin_id`, `data_id` and def keys, so spools over different data with equal metadata compare equal. No longer followed for `data_id` (decided 2026-11-22; `docs/deviations.md`).
9. **`group=` vs config names.** Explicit `group=` names must exist, but config's `patch_kind_attrs` names are ignored where absent: the same name can raise or not depending on how it was given.
10. **float32 double selection.** A trim applied as a read hint and then again at load can drop a sample on float32 coordinates (seen on dev in September). To verify at the pin; dasrust applies each selection once, so a match needs a deliberate repeat.

## 9. Open decisions

1. **One predicate evaluator.** Rust over Arrow decides for every base; SQL only narrows a directory's candidates to a superset. Alternative: memory spools write an in-memory SQLite index as dascore does, so SQL is the one evaluator. That costs about 40 ms per 5k-patch spool and keeps the union fixed cost.
2. **The index file.** Owned by dasrust (PB1 decision 1; §2.1).
3. **Triggers.** Kept to maintain the index's counts and spans across writes.
4. **P3's walk departures.** Symlink loops, non-UTF-8 names, vanished folders and unsearchable folders are reported through `on_error` instead of raising as dascore does. Keep them, logged as deviations, or match dascore's raises.
5. **Verbs outside the MVP** (`fill_gaps`, `cut`, `snap_coords`, `stack`, `chunk_plan`, explicit-window `select`, inventory verbs, `set_backend`): raise `NotImplementedError` naming the verb. `split`, `iterate` and `load` are included because `map` and read-ahead need them and they are small.
6. **`dasrust.Spool` subclasses `dascore.Spool`**, inheriting no public method: dasrust defines its verbs, and every other public callable is a generated `NotImplementedError` stub (§3.11). dascore's `isinstance` checks, `get_patch_names` and `map` work unchanged.
7. **Spool repr.** Bind dascore's `_repr_node` over an edge frame holding the private columns it reads, or write it fresh. Recommendation: bind it.
8. **The oddities in §8**: match all of them by default.

## Decided (2026-11-21)

- One predicate evaluator: Rust over Arrow. SQL only narrows a directory's candidates to a superset.
- PB1 decision 1 supersedes the shared-index decision: dasrust owns its filename, identity, version and map (§2.1).
- The walk's departures (symlink loops, non-UTF-8 names, vanished or unsearchable folders reported through `on_error`) are kept and logged in `docs/deviations.md`.
- Verbs outside the MVP raise `NotImplementedError` naming the verb. `split`, `iterate` and `load` are in.
- `dasrust.Spool` subclasses `dascore.Spool` (dascore defines `BaseSpool = Spool`, and its `isinstance` checks name `Spool`), overriding every inherited method. The repr binds dascore's `_repr_node`.
- All the oddities in section 8 are matched.

### Revised after the design review (2026-11-21)

- dasrust opens its index files through the engine's SQLite; each library has its own file (§2.1).
- The schema is held in Rust and checked by core tests; the version is independent of the installed dependency (§2.1, §2.5).
- Coordinate envelopes are columns per name and family; run lists and full definitions sit in one defs table per relation; `def_key` is 16 bytes with a tag; `origin_id` and `data_id` are plain utf8 (§1.2, §1.3).
- Load-only columns sit in a side table keyed by `_patch_row` (§1.1).
- Selection classifies rows on the envelope columns first and cuts single exact grids arithmetically (§1.5, §3.1).
- A realization is batches filled on demand by keyset paging; count, `LIMIT` and `OFFSET` reach SQL only for an exact plan (§1.5, §3.9).
- Every public callable dasrust does not define is a generated stub (§3.11).
- Coexistence tests use both libraries in one directory; ordinary `boundary.both` tests give each its own copy (§7).

### Revised for P5 (2026-11-26)

- `dasrust.Spool` subclasses dascore's `BaseSpool` interface and namespace mixin, not `dascore.Spool`, borrowing dascore's display members; the generated stubs are gone (§3.11).
