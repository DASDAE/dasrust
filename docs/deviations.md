# Deviations from dascore

Each deliberate difference between daso3 and dascore at the pinned commit (2acc27c4, the `daso3-hooks-2` branch on dev 924c528b), with the test that pins it.

## Coordinates

### `empty()` of a 0-d coordinate is a blank

dascore builds `get_coord(data=np.empty((), dtype))`, which keeps the 0-d array's uninitialized value as one stored label, so its labels and id change from call to call. daso3 returns a 0-d blank of the dtype, with no units, as `empty()` gives for every other shape.

Test: `tests/core/test_deviations.py::TestEmpty::test_scalar_coord_empties_to_a_blank`.

### A length past a machine word is refused when built

dascore builds `get_coord(shape=(1 << 64,))` and raises Python's OverflowError ("cannot fit 'int' into an index-sized integer") only at `len()`. daso3 holds lengths in machine words and raises that error when the coordinate is built. A size past a word is still counted exactly, as dascore's `math.prod` counts it.

Test: `tests/core/test_review_r2.py::TestShapes::test_a_length_past_an_index`.

### A stride past an i64 is held at its limit

A stored window's stride is an i64. Stepping a one-sample window of stride `1 << 62` by four gives dascore's `Labels` a stride of `1 << 64`, a Python int; daso3 holds it at `2**63 - 1`. The window reads the same sample either way, but the run's `stride` and the coordinate's `data_id` differ.

Test: `tests/core/test_review_r2.py::TestWindows::test_a_stride_past_an_i64_is_held_at_its_limit`.

### A spool envelope of a lone surrogate replaces it

A string coordinate keeps a label holding a lone surrogate as Python holds it. A memory spool's envelope of it is UTF-8 text, so `get_contents` shows the surrogate as U+FFFD; dascore's memory spool writes the label to SQLite, which refuses it with UnicodeEncodeError.

Test: `tests/core/test_review_r2.py::TestLabels::test_a_spool_envelope_replaces_a_surrogate`.

### Globs read labels as SQLite's GLOB does

A glob selecting string labels (a string coordinate's `select`, a spool's string attrs) is matched by the bundled SQLite's own `sqlite3_strglob`, the matcher the index's SQL `GLOB` runs, so a spool in memory and one on an index file select alike. SQLite reads text as UTF-8 C strings: a label holding a NUL is matched up to the NUL, and a lone surrogate, which a string coordinate keeps as Python does, is matched as U+FFFD. dascore's regex translation (`glob_to_regex`) reads every code point, so `"a*b"` selects `"a\x00b"` there and not here, and `"\ufffd*"` selects `"\ud800"` here and not there.

Test: `tests/core/test_deviations.py::TestGlobs`.

## Coordinate managers

### A blank's `Fraction` step survives the manager

A manager reads each coordinate it is given again, and dascore does so for a blank through `model_dump`, which writes a `Fraction` step as text: `get_coord(step=Fraction(1, 1024), shape=(101,))` comes out of `get_coord_manager` with the step `'1/1024'`, a string, and an id hashed from it. daso3 keeps the `Fraction`.

Test: `tests/core/test_deviations.py::TestManager::test_blank_keeps_its_fraction_step`.

### An unknown private name says so

`cm._x` for a name the manager does not hold raises `AttributeError` with "dascore private `_x` is not provided by daso3" where dascore's names the coordinates it holds, so a dascore path reaching a private name daso3 lacks says which. A private coordinate the manager holds is returned, as in dascore.

Test: `tests/core/test_deviations.py::TestManager::test_unknown_private_says_so`.

## Errors and warnings

### Incidental exceptions match by class of failure

Where dascore fails through Python or numpy rather than on purpose, daso3 fails the same way but not in the same words. An `AssertionError`, `TypeError`, `OverflowError`, `ZeroDivisionError` or `MemoryError` (numpy's ufunc refusals are `TypeError`s, its refused allocations `MemoryError`s) is raised as that builtin class with daso3's own message. numpy's `RuntimeWarning`s (overflow in scalar arithmetic, all-NaN slices) are not issued. A pydantic `ValidationError` holds dascore's error under dascore's title but shows none of the constructor's input. The boundary comparator counts these differences in its ledger instead of failing on them; dascore's own exceptions and warnings still match exactly.

Test: `tests/core/test_deviations.py::TestIncidental`.

### Integer overflow raises

numpy wraps integer and time arithmetic past its type, silently on arrays and with a RuntimeWarning on scalars, and dascore computes on the wrapped values. daso3 raises OverflowError instead ("add overflows int8; daso3.set_integer_wrapping(True) wraps it as numpy does") wherever it computes on numbers as numpy would: a coordinate's start, stop and step, its labels shifted by `update`, relative selections and time arithmetic. `daso3.set_integer_wrapping(True)` restores numpy's wrapping for the process, which `daso3.set_integer_wrapping(False)` undoes. The spacings a coordinate infers its grid from (`np.diff` of its labels) still wrap, as numpy's do, since they only decide which coordinate the labels make. The boundary comparator runs a call daso3 refused this way again with wrapping set, and compares that with dascore's outcome, counting the refusal in its ledger.

Test: `tests/core/test_deviations.py::TestIntegerOverflow`.

## Spool selection

### A rider's ends are rounded only where its labels are floats

dascore moves the ends of every coordinate riding a selected dimension outward for float rounding when any row in the spool holds float labels for it, so an integer rider beside a float one presents `9.99997` for `10`. daso3 decides per row: integer and time labels are their own ends.

Test: `tests/core/test_deviations.py::TestSpoolSelection::test_rider_rounding_per_row`. dascore issue: DASDAE/dascore#1634.

### Envelopes present as float64 after a relative selection

Where every row holds a coordinate as float32, dascore's frame presents its `_min` and `_max` columns as float32 after a relative selection, its per-group float32 arithmetic concatenated back. daso3 resolves the window in float32 as dascore does and presents the values as float64, as after every other selection.

Test: `tests/core/test_deviations.py::TestSpoolSelection::test_float32_envelopes_present_as_float64`.

### A plan row's sample range at an integer dtype's edge restates

A sample range on a plan's rows is restated as values on the row's untrimmed coordinate. Where that coordinate's last label is its dtype's largest, dascore rebuilds it with a stop one step past, which wraps, and raises `CoordError` ("Sign of step must match sign of stop - start"); daso3 rebuilds it without the overflow and selects the samples.

Test: `tests/core/test_deviations.py::TestPlanSamples`.

### A non-integer sample range raises when a patch loads

`select(x=(0.5, 2), samples=True)` raises `ParameterError` when a patch loads, in both. Followed by a relative selection of the same coordinate, dascore raises it already at `len` and `get_contents`, where its replay reselects the coordinate; daso3 raises it at load.

Test: `tests/core/test_deviations.py::TestSpoolSelection::test_sample_selector_error_at_load`.

## Spools

### `get_contents` types a column by its kind

dascore's frame takes its dtypes from pandas' inference over the rows it fetched, so the same rows can come out in other dtypes: a units column is object `None`, float64 `NaN` or `str` depending on whether a quarter of the patches is selected, and an attr no selected row states is object. daso3 fixes these columns' dtypes by the kind of value they hold, whatever the selection:

- a `{name}_units` column holds objects: the unit text, `None` where none is stated;
- an attr is float64, `str`, `boolean`, datetime64[ns] or timedelta64[ns] by its kind whether or not a selected row states it, or objects where the spool holds it in several kinds.

Every other column keeps dascore's dtype: the envelopes of a coordinate are built from the families the presented rows hold it in, which gives the dtypes dascore infers. The boundary comparator compares the columns of contents and reports outside the base, size, time, distance and report columns by value, nulls alike, and counts a dtype difference.

Test: `tests/core/test_deviations.py::TestContents`. dascore issue: DASDAE/dascore#1641.

### A stepless number beside durations states no step after a selection

The contents type a coordinate held in several kinds as dascore's frame does: each column by the values its rows give it, and after a selection each kind's rows in their own dtype. Where durations with a step sit beside numbers without one, the step column holds durations and NaT, so dascore's per-kind replay turns the numbers' NaT into an integer: after a sample or relative selection, their `time_step` shows -9223372036854775808. daso3 shows NaN, the numbers' null; the patches agree.

Test: `tests/core/test_deviations.py::TestContents::test_stepless_numbers_beside_durations`.

### Planning reads each row in its own family

dascore plans `chunk`, `get_gaps` and `get_coverage` over its frame's columns: where absolute times sit beside float times, the float rows show no envelopes and "lack the chunk dimension" (`chunk` raises, the reports leave them out without a word); where durations sit beside numbers, the steps column holds both and the planners raise `TypeError: float() argument must be a string or a real number, not 'Timedelta'`. daso3 plans each family's rows as a spool of their own would plan them, rows lacking the dimension going with the first family's, and gives the outputs, gaps and coverage rows family by family, in order of each family's first row. `chunk` raises that nothing was fed only where no family feeds an output. Selection, materializing a view and `concatenate` still read the families dascore's frame shows. The spool chains leave planning on such spools out.

Test: `tests/core/test_deviations.py::TestPlanningFamilies`. dascore issue: DASDAE/dascore#1639.

### Re-planned members load as the plain path loads them

Five accidents of dascore's plans, which daso3 no longer follows:

- a member loaded under a sample or relative selection is cut to its row's range on every dimension, so a member the selection emptied raises `CoordError` where the patches the spool loads concatenate; daso3 cuts the plan's dimension only;
- a member window on a duration coordinate with units selects as a quantity in seconds, which shows in the ids of a re-plan along durations (a chunk of a concatenation); daso3 selects it as a duration;
- a re-plan of a plan's own dimension describes its outputs' riders from members merged with their source rows, both stating `_modified`, so the merged frame holds neither (pandas suffixes them) and a rider the windows cut keeps its source's identity and step; daso3 describes it as cut, stating no step;
- a concatenation along time held as absolute times beside durations, some of them in runs, raises `TypeError` (`float()` of None, in `_segment_runs`); daso3 concatenates each kind as a spool of it alone would.
- a sample selection of a plan's outputs where time holds irregular labels beside a grid in runs raises `AttributeError` when the rows are read (`_grid_terms` asks a `Labels` run for its canonical grid); daso3 selects each output's samples.

The spool chains leave the plan steps meeting these accidents out.

Test: `tests/core/test_deviations.py::TestPlanAccidents`. dascore issue: DASDAE/dascore#1640 (the first two).

### Equality compares the data ids rows state

dascore's `==` leaves out `data_id` with the provenance columns, so two spools over different data with equal metadata compare equal. daso3 compares what dascore compares, then each pair of rows that both state a data id by it. A row stating none (a plan output, a row a selection cut) compares as in dascore, so two trimmed views of one spool are still equal. A patch made in memory draws its data id afresh, so two spools of equal patches made separately in memory differ, where a spool of the same patch objects, or its pickle, is equal.

Test: `tests/core/test_deviations.py::TestSpoolEquality`. dascore issue: DASDAE/dascore#1642.

## Lazy arrays

### A file changed since its metadata were read refuses the read

A stored source states the `(mtime_ns, size_bytes)` its metadata were read under. When the file no longer has them, daso3's `LazyArray` raises `PatchError`, saying the file changed after the patch was read from it, where dascore's reads the file as it is now (falling back from stored offsets to the reader). The patch no longer describes the file, so reading it again is the caller's call. A spool's member falls back as dascore's does.

Test: `tests/lazy/test_deviations.py::TestChangedFile::test_refused_where_dascore_reads_it_again`.

### A spool's rows read their data when asked

A spool's row is a patch whose data are a lazy array, read when its data are asked for. dascore's spool reads each row's data as it hands the patch out, unless it reads lazily (`reading_lazily`), so a file whose stored data the coordinates do not shape (an H5Simple file whose `dims` attr names them the other way round) raises `InvalidFiberIOError` at `list(spool)` in dascore and at `patch.data` in daso3, with the message dascore gives when it reads lazily.

Test: `tests/lazy/test_deviations.py::TestRowsReadLazily`.

### A lazy array fills once and holds its array read-only

`np.asarray` of daso3's `LazyArray` reads the recipe once and returns the same read-only array every time after, where dascore's reads again on every call and returns a new writable array. A patch's data are read-only in dascore already.

Test: `tests/lazy/test_deviations.py::TestCache::test_filled_array_is_held_read_only`.

### A lazy array pickles as its array

dascore's `LazyArray` cannot be pickled (its recipe table holds a `mappingproxy`). daso3's reads its recipe once and pickles the array it holds, which unpickles as a filled `LazyArray`, so a patch carries its data across processes.

Test: `tests/lazy/test_deviations.py::TestPickling::test_pickles_where_dascore_refuses`.

## Spool index

### The walk reports what dascore's walk raises or stops on

An update walks the directory as dascore's indexer does, and skips what it cannot read with dascore's report: a warning, a `ScanError` (its cause the OS error) or nothing, as `on_error` says. Four things dascore raises or stops on are reported the same way instead, before the index changes, so one bad entry no longer stops the update of an archive:

- a symlink loop (a directory link to one of its own ancestors, or a link resolving to itself): "Symlink loop; skipping <path>", where dascore follows the loop 40 levels deep and raises `OSError` (`ELOOP`);
- a name that is not UTF-8, which an index cannot store: "Name is not valid UTF-8; skipping <path>", where dascore walks it and raises `UnicodeEncodeError` when writing the path;
- a file in a directory without search permission: "Permission denied; skipping <path>", where dascore raises `PermissionError` from its walk on Python 3.12 and 3.13;
- a link resolving through a file (`ENOTDIR`): skipped as a dangling link is, where dascore's walk stops at it and indexes nothing more of the folder holding it; and a subdirectory vanishing while the walk runs: skipped, as a vanishing file is, where dascore raises `FileNotFoundError`.

Test: `tests/core/test_deviations.py::TestWalk`.

## Readers

### A built-in reader's replaced methods are not followed

dascore reads with whatever methods a built-in reader holds, including ones a user replaced on its class or instance. daso3 reads natively wherever the reader's class is a dascore built-in (the class dascore's module defined at its name when daso3 first met it; rebinding the name later is not followed either) and the installed dascore is the pinned commit, checked once at import from dascore's version; a replaced detector, metadata or array method is not run. `daso3.native_readers(False)` reads through dascore's readers, replacements included. Off the pin, every format reads through dascore, with one `UserWarning` at import. A plugin's reader, or a subclass, is dascore's to run, as before.

Tests: `tests/core/test_deviations.py::TestReaders`, `tests/io/test_kernels.py::TestBuiltin::test_replaced_not_followed`.

### A DASHDF5 manager's dim map iterates as its coordinates do

dascore builds a DASHDF5 file's manager from a `coord_map` of channel, trace, time, x, y, z and a `dim_map` written time, trace, channel, x, y, z, and keeps the two orders apart until a change rebuilds it, so `list(patch.coords.dim_map)` of a read or spool row starts with time. daso3's manager holds one order for both, so its `dim_map` iterates channel first. The mappings are equal; only their iteration order differs.

Test: `tests/core/test_deviations.py::TestReaders::test_dashdf5_dim_map_order`.

### A file mid-write is read as it is on disk

h5py's file locking refuses a file another process holds open for writing; the engine sees a writer's mark only from superblock version 2 on, so a version 0 file being written is read as it stands. Not pinned by a test: it needs a second process holding the file open.
