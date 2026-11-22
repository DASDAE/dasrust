# Deviations from dascore

Each deliberate difference between daso3 and dascore at the pinned commit (fbaf8732, the `daso3-hooks` branch on dev aa861252), with the test that pins it.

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

## Spool selection

Where dascore's frame holds a coordinate's envelopes as one column of objects (the patches state it in several kinds), its selection replay reads the column as a whole; daso3 replays each row in its own kind, as dascore does for a spool of one kind. The spool chains leave these inputs out.

### A sample range counts each row in its own kind

A sample range over a coordinate that durations and numbers share raises `TypeError` in dascore when the rows are presented or iterated (`patch_local_adjusted_envelopes` casts the column of steps to floats). daso3 counts each row's samples in its own kind: each row is the one its patch gives in a spool of its own.

Test: `tests/core/test_deviations.py::TestSpoolSelection::test_samples_count_each_family`. dascore issue: DASDAE/dascore#1632.

### A relative offset resolves in each row's kind

On such a coordinate dascore adds a relative selection's number to each duration as it is, which fails, and leaves the row unresolved: its contents keep the whole envelope, wider than what loads, and an infinite offset blanks its size where a spool of one kind leaves it whole. daso3 resolves each row in its kind, a number as seconds on a time row and an infinite offset as no bound.

Test: `tests/core/test_deviations.py::TestSpoolSelection::test_relative_offsets_resolve_per_family`. dascore issue: DASDAE/dascore#1633.

### A rider's ends are rounded only where its labels are floats

dascore moves the ends of every coordinate riding a selected dimension outward for float rounding when any row in the spool holds float labels for it, so an integer rider beside a float one presents `9.99997` for `10`. daso3 decides per row: integer and time labels are their own ends.

Test: `tests/core/test_deviations.py::TestSpoolSelection::test_rider_rounding_per_row`. dascore issue: DASDAE/dascore#1634.

### Envelopes present as float64 after a relative selection

Where every row holds a coordinate as float32, dascore's frame presents its `_min` and `_max` columns as float32 after a relative selection, its per-group float32 arithmetic concatenated back. daso3 resolves the window in float32 as dascore does and presents the values as float64, as after every other selection.

Test: `tests/core/test_deviations.py::TestSpoolSelection::test_float32_envelopes_present_as_float64`.

### A non-integer sample range raises when a patch loads

`select(x=(0.5, 2), samples=True)` raises `ParameterError` when a patch loads, in both. Followed by a relative selection of the same coordinate, dascore raises it already at `len` and `get_contents`, where its replay reselects the coordinate; daso3 raises it at load.

Test: `tests/core/test_deviations.py::TestSpoolSelection::test_sample_selector_error_at_load`.

## Lazy arrays

### A file changed since its metadata were read refuses the read

A stored source states the `(mtime_ns, size_bytes)` its metadata were read under. When the file no longer has them, daso3's `LazyArray` raises `PatchError`, saying the file changed after the patch was read from it, where dascore's reads the file as it is now (falling back from stored offsets to the reader). The patch no longer describes the file, so reading it again is the caller's call. A spool's member falls back as dascore's does.

Test: `tests/lazy/test_deviations.py::TestChangedFile::test_refused_where_dascore_reads_it_again`.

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

### A changed built-in reader warns once

daso3 stands in for a built-in dascore reader only while every definition behind it (its class, detector, metadata and array methods and their helpers) is dascore's own at the pin, matched by source hash. One that is not (monkeypatched, wrapped, subclassed in place, or changed by a newer dascore) is read through dascore's FiberIO, as dascore reads it, with one `UserWarning` per format per process saying so; dascore gives no such warning.

Tests: `tests/io/test_detect.py::TestOrder::test_changed_detector`, `tests/io/test_dasdae.py::TestEligible::test_replaced`.

### A file mid-write is read as it is on disk

h5py's file locking refuses a file another process holds open for writing; the engine sees a writer's mark only from superblock version 2 on, so a version 0 file being written is read as it stands. Not pinned by a test: it needs a second process holding the file open.
