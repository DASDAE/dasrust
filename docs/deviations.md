# Deviations from dascore

Each deliberate difference between dasrust and dascore at the pinned release (1.0.0b1, from PyPI), with the test that pins it.

## Namespace

### Only dascore's public names are forwarded

dasrust's modules forward to dascore only names in dascore's frozen public list and its provisional extension tier (`tests/guards/dascore_public.txt`, `dascore_extensions.txt`), as PB2 decision 1 settled. Spellings dascore answers at the pin that raise `AttributeError` in dasrust:

- `dc.core.<name>` for dascore.core's submodules (`dc.core.inventory`, `dc.core._spool_inventory`, …) and the classes it holds besides dasrust's own (`dc.core.Inventory`; `dc.Inventory` stays);
- `dc.lazy.<module>` for `dascore._lazy`'s modules other than dasrust's `array`;
- `dc.io.<name>` for anything but `dascore.io`'s public names: its subpackages and modules (`dc.io.core`, `dc.io.dasdae`, …);
- any name `dc.core.coords`, `dc.xarray.index` and `dc.xarray.accessor` do not define themselves, since dascore publishes none from those modules;
- `dc.examples.<name>` for anything but the public examples: private helpers and constants, and the modules and functions dascore's module imports;
- `dc.backends`, `dc.cli`, `dc.compat` and `dc.version`.

dascore's suite run on dasrust still meets those it uses: the swap plugin lists them (`FORWARDED` in `tests/swap/dasrust_swap.py`) and answers them with dascore's objects.

Tests: `tests/test_init.py::TestForwarding::test_non_public_name_raises`; `tests/guards/test_forwarded.py::TestForwarded::test_only_public_names`.

## Coordinates

### A text stop on a time grid fails as numbers do

`get_coord(start=T0, stop="tomorrow", step=(1, 2))` raises dascore's CoordError ("not an integer or time"); dasrust raises the TypeError its shared number reader raises for text, since giving that reader dascore's class would change it for every caller (lead, H1c/H1d).

Test: `tests/core/test_deviations.py::TestLeftAsTheyAre::test_text_stop_on_a_time_grid`.

### `empty()` of a 0-d coordinate is a blank

dascore builds `get_coord(data=np.empty((), dtype))`, which keeps the 0-d array's uninitialized value as one stored label, so its labels and id change from call to call. dasrust returns a 0-d blank of the dtype, with no units, as `empty()` gives for every other shape.

Test: `tests/core/test_deviations.py::TestEmpty::test_scalar_coord_empties_to_a_blank`.

### A length past a machine word is refused when built

dascore builds `get_coord(shape=(1 << 64,))`, or `change_length(1 << 64)`, and raises Python's OverflowError ("cannot fit 'int' into an index-sized integer") only at `len()`. dasrust holds lengths in machine words and raises that error when the coordinate is built or its length changed. A size past a word is still counted exactly, as dascore's `math.prod` counts it.

Tests: `tests/core/test_label_and_glob_fixes.py::TestShapes::test_a_length_past_an_index`, `tests/core/test_coord_fixes.py::TestRefusedNotWrapped::test_change_length_past_an_index`.

### A stride past an i64 is held at its limit

A stored window's stride is an i64. Stepping a one-sample window of stride `1 << 62` by four gives dascore's `Labels` a stride of `1 << 64`, a Python int; dasrust holds it at `2**63 - 1`. The window reads the same sample either way, but the run's `stride` and the coordinate's `data_id` differ. A float grid's slice is held the same way: `get_coord(start=0.1, step=0.1, shape=(10,))[::1 << 62][::4]` holds one sample in both, whose `values` dasrust reads (`[0.1]`) where dascore's raise OverflowError. So is an exact grid's step past an i128: `get_coord(start=0, step=1, shape=(2,))[::1 << 62][::1 << 62][::16]` has the step `2**128` in dascore, whose `values` raise OverflowError, and `2**127 - 1` in dasrust, which reads its one label.

Tests: `tests/core/test_label_and_glob_fixes.py::TestWindows::test_a_stride_past_an_i64_is_held_at_its_limit`, `tests/core/test_coord_fixes.py::TestFloatSliceStride`, `::TestExactSliceStep`.

### A sample count past an i128 is refused

dascore counts `get_sample_count`'s samples with Python's unbounded integers, so a value of `2.0**133` samples on a grid of step one counts them all. dasrust counts in an i128 and raises OverflowError for a count an i128 cannot hold, on an integer grid and a float one, in place of the count or of the ParameterError `enforce_lt_coord=True` raises (R2b, for the lead to confirm).

Test: `tests/core/test_coord_fixes.py::TestRefusedNotWrapped::test_sample_count_past_an_i128`.

### A spool envelope of a lone surrogate replaces it

A string coordinate keeps a label holding a lone surrogate as Python holds it. A memory spool's envelope of it is UTF-8 text, so `get_contents` shows the surrogate as U+FFFD; dascore's memory spool writes the label to SQLite, which refuses it with UnicodeEncodeError.

Test: `tests/core/test_label_and_glob_fixes.py::TestLabels::test_a_spool_envelope_replaces_a_surrogate`.

### Globs read labels as SQLite's GLOB does

A glob selecting string labels (a string coordinate's `select`, a spool's string attrs) is matched by the bundled SQLite's own `sqlite3_strglob`, the matcher the index's SQL `GLOB` runs, so a spool in memory and one on an index file select alike. SQLite reads text as UTF-8 C strings: a label holding a NUL is matched up to the NUL, and a lone surrogate, which a string coordinate keeps as Python does, is matched as U+FFFD. dascore's regex translation (`glob_to_regex`) reads every code point, so `"a*b"` selects `"a\x00b"` there and not here, and `"\ufffd*"` selects `"\ud800"` here and not there.

Test: `tests/core/test_deviations.py::TestGlobs`.

### float16, float128, complex and void coordinates hold values only

A float16, float128, complex or void coordinate holds its values and id; selecting on one, or computing with it (`min`, `sort`, `snap`, its summary, so a spool's contents of a patch holding one), raises NotImplementedError ("dasrust coordinates of dtype complex128 support values, indexing, equality and ids only"), and a float128 number given to `get_coord` raises TypeError ("dasrust cannot compute with float128 scalars"). Its slices, and its takes and masks of two or more positions, none repeated, are dascore's; an integer index, a take or mask of one position, or a take repeating one (`coord[0]`, `coord[[0]]`, `coord[[0, 0]]`) raises NotImplementedError too, where dascore's gives the label or the coordinate. Equality is dascore's: float16, float128 and complex coordinates compare, and void ones raise TypeError in both. dascore builds a void coordinate of one label only (two or more are refused in both), so slices are the only indexing dasrust's takes; its `sort` and `select` work there and raise here, and a take repeating its label raises TypeError there. A float16 or float128 piece taken by position keeps its labels, where dascore's is a grid wherever the labels taken are evenly spaced: `get_coord(data=np.array([0, 1, 2, 4], dtype="float16"))[:3]` has the step `1` there and none here, so the pieces' ids differ. dascore computes with float16, float128 and complex labels (out of scope, decided 2026-11-26 for float16 and float128, 2026-11-29 for complex and void).

Tests: `tests/core/test_xarray_and_indexer.py::TestLogged::test_opaque_coordinates_hold_values_only` (`[float16]`, `[void]`), `::test_float128_scalars_refused`, `::test_complex_coordinates_hold_values_only`, `::test_evenly_spaced_pieces_keep_their_labels`.

### Labels of a structured dtype are refused

dascore holds labels of a structured dtype (`np.array([(3, 4.0), (1, 2.0)], dtype=[("a", "i4"), ("b", "f8")])`) in a coordinate, a manager and a patch: their values, slices, takes by position, equality, id, summary, repr and `sort`, a `select` of open bounds, and a selection along the dimension they ride; their `min`, `max` and `snap`, and a `select` of bounds, raise numpy's UFuncTypeError, and a spool's contents of such a patch raise TypeError ("data type ... not understood"). dasrust refuses them wherever they are given (`get_coord`, a manager, a patch) with TypeError ("dasrust coordinates do not hold record arrays.") (decided 2026-11-29).

Test: `tests/core/test_deviations.py::TestRecordLabels`.

### `datetime` ends make a datetime64 grid

`get_coord(start=datetime.datetime(...), stop=..., step=datetime.timedelta(...))` builds the `datetime64[ns]` grid numpy's nanosecond scalars of the same instants give, and `timedelta` ends a `timedelta64[ns]` one; dascore keeps a grid of the Python objects (object dtype), whose labels print as Python's (decided 2026-11-26).

Test: `tests/core/test_xarray_and_indexer.py::TestDatetimeEnds`.

### A grid's Python-int step past u64 is refused in other words

`get_coord(start=0, step=1 << 64, shape=(2,))` raises ValidationError in both, dascore's saying the grid "exceeds the object range" (numpy's dtype for an int past u64) where dasrust's says "the int64 range". A grid of one sample (`shape=(1,)`) builds in both; its `values`, `min` and `max` raise OverflowError in dascore ("Python int too large to convert to C long") and are its one label, `0`, in dasrust (R2b).

Tests: `tests/core/test_deviations.py::TestStepPastU64`.

### uint64 labels past an int64 are held as a grid

`get_coord(data=np.array([2**63 + 2, 2**63 + 4, 2**63 + 6], dtype="uint64"))` holds its labels in dascore, with no step (not `evenly_sampled`), and is an exact grid of step 2 in dasrust, whose `data_id` is the one dascore gives the grid of the same start, step and length (`get_coord(start=np.uint64(2**63 + 2), step=np.uint64(2), shape=(3,))`), not its labels' id. Their values, selections and `get_next_index` agree. One quirk of dascore's labels is not followed: descending labels at the top of uint64 (`[2**64 - 1, 2**64 - 2, 2**64 - 3]`) selected from `2**64` (`select((2**64, None))`) give all three in dascore and none in dasrust, as ascending ones give none in both (decided 2026-11-29).

Tests: `tests/core/test_deviations.py::TestUnsignedPastInt64`, `tests/core/test_coord_value_fixes.py::TestCoords::test_unsigned_labels_past_an_i64`.

### Cell edges and float bounds past the 64-bit integers

Cell edges moved with their labels past uint64 (`x = [0, 5]`, edges `x - 1` and `x + 20`, `update(x=np.array([2**64 - 10, 2**64 - 5], dtype=np.uint64))`) are an object array in dascore, which numpy makes of Python ints past both 64-bit types; dasrust holds no labels past uint64 and raises OverflowError ("Python int too large to convert to C long"). Edges moved wholly past int64 (`x = [2**63 - 100, 2**63 - 90, 2**63 - 80]`, edges `x - 1` and `x + 1`, moved by 200 as uint64) hold the same uint64 values in both, whose `min()` is numpy's `ulonglong` scalar in dascore and its `uint64` in dasrust, two names numpy keeps apart for the one 64-bit unsigned type. numpy casts a float of 2**64 or more, or +inf, to uint64 as 0 on x86, warning; dasrust casts it as 2**63 and compares bounds with labels exactly, so `get_coord(data=np.array([0, 1, 2], dtype=np.uint64)).select((2e19, None))` keeps all three labels in dascore and none in dasrust. A grid built back from its stop whose terms pass an i128 (`get_coord(stop=np.datetime64(0, "ns"), step=Fraction(2**120, 3), shape=(2,))`) is refused in both: by dascore's validator ("A grid of 2 samples ... exceeds the datetime64[ns] range."), and with OverflowError by dasrust, which counts its terms in an i128; a grid built from its start is refused in dascore's words.

Tests: `tests/core/test_deviations.py::TestPast64Bits`.

### Dates do not align with whole numbers or durations, nor durations with uint64

`align_to` between a coordinate of dates and one of integers, booleans or durations, or of durations and one of uint64, raises `TypeError` at any length. So does an operator on two patches with such dimensions, unless they are evenly sampled with the same terms (two dates from 0 ns, 1 ns apart, and the integers 0 and 1): those are nearly equal in both libraries, and are not aligned. dascore finds the shared labels with `np.isin`, which refuses these dtypes for long coordinates but compares them for short ones: 1,000 dates and 100 integers raise numpy's `TypeError`, two of each share no label, so an operator raises `PatchCoordinateError`.

Tests: `tests/core/test_matched_labels.py::TestAlign::test_dates_and_whole_numbers`, `::TestAlign::test_durations_and_uint64`, `::TestPatches::test_equal_grids`.

## Units

### A rounded exponent is spelled in the units' own order

Units whose exponent the six-digit format would round are spelled term by term, in the order the units hold their terms. dascore caches each spelling by unit, which ignores order, so the first order a session spells wins. dasrust spells a coordinate's units as it makes it, where dascore waits for `unit_str`. So after `get_factor_and_unit("s**(1/3)*m", simplify=True)`, a coordinate in `m*s**(1/3)` and its `simplify_units()` read `s ** 0.3333333333333333 * m ** 1` in dascore and `m ** 1 * s ** 0.3333333333333333` in dasrust.

Test: `tests/core/test_deviations.py::TestUnits::test_rounded_exponents_keep_their_order`.

### The units of a string are not hashed at each use

dascore hashes the quantity of a unit string at each use, for which pint converts it to base units. dasrust hashes it when the string is first read, and once more where coordinates are joined. So a warning of that conversion comes for the first coordinate, not for each: `10000 dB` warns of an overflow once. An error comes each time, as in dascore, but not for a string that was hashed before the default system of dascore's registry was changed (`m**200`, then `cgs`). Two coordinates of the same units without a value (`nan dB`) can be joined. dascore refuses most of them, as the hash of such units is another each time.

Test: `tests/core/test_deviations.py::TestUnits::test_a_string_is_hashed_once`.

## Coordinate managers

### A blank's `Fraction` step survives the manager

A manager reads each coordinate it is given again, and dascore does so for a blank through `model_dump`, which writes a `Fraction` step as text: `get_coord(step=Fraction(1, 1024), shape=(101,))` comes out of `get_coord_manager` with the step `'1/1024'`, a string, and an id hashed from it. dasrust keeps the `Fraction`.

Test: `tests/core/test_deviations.py::TestManager::test_blank_keeps_its_fraction_step`.

### An empty time with a `Fraction` step has a data id

`get_coord(start=np.datetime64("2024-01-01", "ns"), step=Fraction(1, 100), shape=0).data_id` raises ParameterError in dascore ("hash_array does not support object arrays"), whose spools never ask for it. dasrust's spools do, so it has one (#61): that of the same step as a duration where that is whole nanoseconds, else one of its numerator and denominator.

Test: `tests/core/test_deviations.py::TestManager::test_an_empty_time_keeps_a_fraction_step_with_an_id`.

### A blank's step of a pair of Fractions is held as their quotient

`get_coord(step=(Fraction(1, 2), Fraction(1, 4)), shape=(3,))` keeps the pair as its step in dascore, dumped as `('1/2', '1/4')`, with no id (`data_id` raises ParameterError, "hash_array does not support object arrays."), and a manager given it reads the dumped text back and raises TypeError ("both arguments should be Rational instances"). dasrust holds their quotient, `Fraction(2, 1)`, dumped as `'2'`, with the id dascore gives `get_coord(step=Fraction(2), shape=(3,))`. So it holds a pair of ints past an i128 (`(2**128, 2**128)` as `Fraction(1, 1)`), which dascore keeps, with no id. A pair of ints within an i128 (`(1, 2)`) is the pair in both, and a coordinate with values takes any pair's quotient in both (decided 2026-11-29).

Test: `tests/core/test_deviations.py::TestManager::test_blank_holds_a_pair_step_as_its_quotient`.

### An unknown private name says so

`cm._x` for a name the manager does not hold raises `AttributeError` with "dascore private `_x` is not provided by dasrust" where dascore's names the coordinates it holds, so a dascore path reaching a private name dasrust lacks says which. A private coordinate the manager holds is returned, as in dascore.

Test: `tests/core/test_deviations.py::TestManager::test_unknown_private_says_so`.

### `merge_coord_managers` merges into dascore's managers

dascore's `dascore.utils.coordmanager.merge_coord_managers` builds dascore's manager and coordinates from dasrust's; dasrust does not wrap it (decided 2026-11-26: out of scope).

Test: `tests/core/test_xarray_and_indexer.py::TestLogged::test_merge_coord_managers_is_dascores`.

## Patches

### A patch never equals another library's

A dasrust patch's `equals` given a dascore one is False whatever they hold, since dascore's `Patch.equals` asks the other to be of the patch's own class, and `==` either way asks the dasrust patch first, as a subclass's; only a dascore patch's `equals` given a dasrust one holding the same is True, since managers compare across libraries (#1755). A dascore reader's own output is dascore's patch, so dascore's tests comparing it with a dasrust patch fail under the swap (decided 2026-11-26: a swap artefact).

Test: `tests/core/test_xarray_and_indexer.py::TestLogged::test_equals_across_libraries`.

### A patch function hands dasrust's spool back as it is

A function made with `patch_function` (dascore's, which dasrust forwards) that returns a dasrust spool hands that spool back as it is, its members keeping the ids they were made with, where dascore stamps each member of a spool of its own with an id derived from the input's, the call's and its position. dascore keeps another package's spool as it is (#1755), and dasrust leaves the decorator dascore's (decided 2026-11-26).

Test: `tests/core/test_xarray_and_indexer.py::TestLogged::test_patch_function_hands_dasrusts_spool_back`.

## The Rust API

The `dasrust` crate (`docs/design/rust-api.md`) gives dascore's answers to a Rust caller; these are where it does not.

### Refusals name what the Rust API has

Where a message of dascore's names a Python function or argument, another library, or something inside dascore, the Rust API says the same in plain words, with what to do there, and shows a time as it reads, not as the call that makes it. dascore says of a short record that "The length of the input vector x must be greater than padlen, which is 27."; the Rust API says "time has 27 samples, and the filter needs at least 28. Use a longer record or fewer corners, or turn zerophase off." (#114). Of a source that is not there, `correlate` names the dimension and where it ends. The kind stays that of dascore's exception, but where `differentiate` has so few samples along uneven labels that dascore raises an `IndexError`: there it is `Kind::Value`, as along even labels. Of two faults in one call it may name the one that dascore does not. The Python package keeps dascore's words.

Tests: `tests/rust_api/test_process.py::TestAsDascore::test_alike`, by the parts of such messages beside parts of dascore's that `OWN_WORDS` in `tests/rust_api/test_patch.py` holds; `tests/rust_api/test_process.py::TestAsDascore::test_refusals_name_the_method`, `test_a_gap_is_not_crossed`, `test_a_window_of_too_few_samples` and `test_refusals_name_the_limits`; `tests/rust_api/test_process.py::TestCalculus::test_too_few_samples`.

### `update_attrs` takes values unvalidated

`Patch::update_attrs` keeps each value as given, where dascore validates the attrs: `tag=5` stays an int, which dascore refuses. It spells `data_units` through the units core, as dascore does (`m/s` is held as `m / s`, and its id encodes the quantity dascore reads), but keeps as given the units the core leaves to pint, such as `2 m`. Its id holds those as text. It finds the units changed as dascore does, where their spellings differ or, spelled alike, their quantities do (`nmile`, a nanomile, is spelled `nmi`, a nautical mile). Where the units given are the units held as a quantity but spelled otherwise (`Hz`, then `1/s`), dascore's `update_attrs` finds no change, and the patch it builds stamps the id dascore's `update` derives over the whole attrs; the Rust API stamps update_attrs's. Units the core leaves to pint compare as text: `degC` given where `°C` is held is a change here and none in dascore. It does not warn of names that are coordinates'. The Rust API has no attrs model.

Tests: `tests/rust_api/test_patch.py::TestDeviations::test_update_attrs_takes_values_unvalidated`, `test_units_spelled_otherwise_stamp_update_attrs` and `test_units_left_to_pint_change_as_text`.

### `update_coords` takes coordinates, and no limits

`Patch::update_coords` takes a coordinate where dascore takes one or what makes one, and its id names the coordinate, as dascore's does. The history shows an array of its labels, as dascore's does where it is given the array (`update_coords(distance='[0. 2. 4.]')`), not the coordinate's own text; a coordinate of text, of no labels, or of other than one axis it shows as `CoordString...` or `NumericCoord...`, as dascore shows an argument whose text is long. The names that move a limit of a dimension (`time_min`, `time_max`, `time_step`) are refused; dascore moves the labels by them. Any other name that ends in `_min`, `_max` or `_step`, or holds one, is a coordinate's like the rest: dascore takes `x_cal_min` for the limit of a dimension `x_cal` and fails for want of it.

Tests: `tests/rust_api/test_process.py::TestAsDascore::test_alike`; `crates/dasrust/src/process/coords.rs::tests::limits_of_a_dimension_are_refused_by_name`.

### Labels of another kind are refused

A range end whose kind is not the coordinate's (a time on numbers, a number on times), and an array of such labels, of text on either or of numbers or times on text, is refused as a `TypeError` (`Kind::Type`), where dascore converts some and selects, and takes others for labels the coordinate lacks. An `End` and `Labels` say their kind, so a caller states what it means. Times and durations are two kinds. An empty array selects nothing, whatever its kind, as in dascore.

Test: `tests/rust_api/test_patch.py::TestDeviations::test_labels_of_another_kind_are_refused`.

### An open end is spelled None

A selection that derives its id (positions, not a window) spells an open end None. A Python caller may pass `...` there, which dascore spells as an ellipsis and so gives another id; the Rust API has no `...`. A window's id does not spell the ends, so it is the same either way.

Test: `tests/rust_api/test_patch.py::TestDeviations::test_an_open_end_is_spelled_none`.

### A patch of no data id makes none

A patch whose attrs hold no `data_id` gives patches with none from select, transpose, `update_attrs` and the processing methods, where dascore gives each a random one: a random id names nothing a caller can find again.

Tests: `crates/dasrust/src/patch.rs::tests::a_patch_of_no_data_id_makes_none`; `crates/dasrust/src/process/filter.rs::tests::a_call_is_recorded_and_attrs_of_no_data_id_gain_none`.

### Numbers stored byte-swapped read in native order

A file storing its samples big-endian on a little-endian machine (a SAC file written big-endian, an HDF5 dataset of `>f4`) reads in dascore, and in dasrust's Python reads, as an array of the file's byte order. The Rust API's `read` gives the same values in native order: `Data::dtype` is native, and `view::<T>()` gives them as `T`. The bytes equal dascore's array cast to native order.

Test: `tests/rust_api/test_read.py::TestEdited::test_swapped_numbers_load_native`.

### A number does not select a spool's times

A spool's range of numbers on a coordinate some patch the spool still holds holds as times is refused as a `TypeError` (`Kind::Type`), as `Patch::select` refuses it, where dascore reads the numbers as seconds since 1970, or as seconds on durations. An `End::Time` or `End::Duration` states the times. Where a selection has left no patch holding the coordinate as times, the numbers select the others' numbers, as in dascore.

Tests: `tests/rust_api/test_spool.py::TestDeviations::test_numbers_do_not_select_times` and `test_numbers_select_times_no_member_left_holds`.

### Text does not select a spool's time attrs

A text query on an attr holding times compares as text, so no time matches it, where dascore reads the text as a time. The Rust API reads no text as a time; `Value::Time` and `End::Time` state one.

Test: `tests/rust_api/test_spool.py::TestDeviations::test_text_does_not_select_times`.

### A spool's unit attrs compare as text where the units core leaves them to pint

A query on a `*_units` attr is read as units, as dascore reads it: a unit string selects its own text and the spelling attrs store (`meter/second` selects `m / s`), through the units core (`docs/design/units.md`). A string the core leaves to pint compares as the text given, where dascore reads it through pint: `degC` does not select `°C`, nor `m,s` select `ms`. Those are the strings outside the core's subset, units that are not plain multiplicative, and magnitudes other than one.

Test: `tests/rust_api/test_spool.py::TestDeviations::test_units_left_to_pint_compare_as_text`.

### A memory spool's paths count the process's patches

A Rust memory spool names its rows' sources `memorypatch://n`, `n` the patch's number among the patches the process has made, which its clones share, where dascore names each by a random id. A patch's path is the same in every spool that holds it, and no other patch's, as dascore's are.

Test: `tests/rust_api/test_spool.py::TestDeviations::test_paths_count_the_process_patches`.

### A spool leaves out a reserved attr name without a warning

An attr named as a structural index column (`dtype`, `patch`, `source_path` and the rest of the index's reserved names) is left out of a Rust spool's rows, as dascore leaves it out, but with no warning, where dascore warns `Skipping reserved attr name ...` as the spool is built. The attr stays on the patch, and a query naming it is refused as an unknown name, as in dascore.

Test: `tests/rust_api/test_spool.py::TestDeviations::test_reserved_names_are_left_out_unwarned`.

### A merge across a gap does not warn

A merge by a `tolerance` in steps that joins a seam wider than 1.5 steps refits its stretch's grid across the gap, as dascore's does, but without a warning, where dascore warns `There is a gap in the patch along dimension ... lengthening their sampling step.` The outputs are dascore's.

Test: `tests/rust_api/test_merge.py::TestOptions::test_tolerance_in_steps`.

### A window of one sample larger than the size asked does not warn

Where a single sample along the dimension holds more data than the size asked of a window (`Merge::length((1, "byte"))`), each window is one sample, as dascore's is, but without dascore's warning that it exceeds the request.

Test: `tests/rust_api/test_merge.py::TestWindows::test_a_sample_larger_than_the_size_asked`.

### A merge's riders in units only pint reads compare as text

A coordinate riding the merged dimension joins where its members' units are one quantity, as dascore compares them with pint's `==`: the Rust API compares them by the units core's conversion factor, so `Hz` beside `1/s` joins, and `m` beside `km` is refused, as in dascore. Units the core leaves to pint compare as their text, so `km` beside `1000 m`, `2 m` beside `2 meter` and `degC` beside `celsius`, which dascore joins, are refused with dascore's `CoordMergeError` and message.

Test: `crates/dasrust/tests/merge.rs::riders_in_units_spelled_two_ways_join`.

### A float bound of -0.0 is 0.0

dasrust states a float bound or grid term of -0.0 as 0.0, as dascore's index does after 1.0.0b1 (DASDAE/dascore#1834), and as 1.0.0b1's does on SQLite before 3.55.0, which stores an integral REAL as an integer. On SQLite 3.55.0 or later, 1.0.0b1's index keeps the sign, so a descending float distance whose first label is -0.0 merges there from -0.0, under another id.

Tests: `crates/dasrust/tests/merge.rs::a_distance_down_from_negative_zero_merges_from_zero`, `tests/core/test_distance_envelopes.py::TestNegativeZero`.

### A spool's selectors are judged at select

`Spool::select` refuses a selector that dascore refuses, and does so when it selects; the kind is that of dascore's exception, but for a list (the next entry). dascore judges a coordinate's shape there too, but an attr's value, and a range's bounds, only when the rows are first read, so its `select` succeeds and the length raises.

Test: `tests/rust_api/test_spool.py::TestDeviations::test_values_are_judged_at_select`, and `crates/dasrust/tests/spool.rs::selectors_are_refused_at_select_as_dascore_refuses_them`.

### An empty spool selects as an empty spool

dascore judges the names of a selection by those that the spool's patches hold, so a spool of no patches refuses every name, with the message for a misspelt one (DASDAE/dascore#1862). A loop over days or stations then stops at the first one for which an earlier step left nothing. In the Rust API an empty spool gives an empty spool, whatever is asked of it, and so do a merge and a concatenation of an empty spool, whatever names they group by. A spool with patches refuses a name that none of them holds. The Python package does as dascore does.

Tests: `tests/rust_api/test_spool.py::TestDeviations::test_an_empty_spool_selects_as_an_empty_spool`, and `crates/dasrust/tests/spool.rs::an_empty_spool_selects_and_merges_as_an_empty_spool`.

### A spool takes no list on a coordinate of no text

dascore reads a list on a spool's coordinate as a range's ends: `[0, 1]` selects as `(0, 1)`, and a list of other than two items is a `ParameterError`. A Rust spool refuses every list there, as both refuse a set (`Kind::InvalidSpoolQuery`): a range is a `Range`.

Test: `tests/rust_api/test_spool.py::TestDeviations::test_items_on_a_coordinate_are_no_range`, and `crates/dasrust/tests/spool.rs::selectors_are_refused_at_select_as_dascore_refuses_them`.

### `[!...]` is one character outside a set

Where the Rust API matches text, a pattern is Unix-style: `[!...]` is one character outside the set, as `[^...]` is in both, where dascore and dasrust's Python read it as a set holding `!`, as SQLite does. `AB0[!1]` matches `AB01` there and `AB02` here. A selection by text that holds `[!` derives an id of its own, its text under a tag that dascore's ids do not hold (`{"$glob": ...}`). A selection by any other label, pattern or list of them derives the id of dascore's selection by the same label, pattern or list. An array (`Labels::Text`) derives the id of dascore's `Patch.select` by that array, on a spool too, where dascore's and the Python package's read it as a list.

Tests: `tests/rust_api/test_patch.py::TestDeviations::test_text_follows_one_glob_rule`, `tests/rust_api/test_spool.py::TestDeviations::test_attr_text_follows_one_glob_rule`, and `crates/dasrust/src/ids.rs::tests::text_is_spelled_as_dascore_reads_it_alike`.

### A member that holds none of the labels asked for is left out

Text on a spool's text coordinate keeps the members that hold a label it matches, each trimmed to those labels as `Patch::select` trims it, so a spool of miniSEED traces selects by `station="AB*"` (DASDAE/dascore#1833). The Rust API reads the labels of a member that holds several, and leaves it out where none matches. dascore, after 1.0.0b1 (DASDAE/dascore#1877), and dasrust's Python read nothing to select: a member stays where its first and last labels leave room for a match, and loads as a patch of no samples where it holds none, until `load_coords` leaves it out. Text on a coordinate that no row holds as text is refused in both.

Tests: `tests/rust_api/test_spool.py::TestDeviations::test_text_selects_a_spools_text_coordinates`, `tests/rust_api/test_spool.py::TestDeviations::test_rows_of_several_labels_are_trimmed`, `tests/rust_api/test_spool.py::TestDeviations::test_read_traces_select_by_their_codes`, and `crates/dasrust/tests/spool.rs::text_selects_text_coordinates_by_one_glob_rule`, `crates/dasrust/tests/spool.rs::rows_of_several_labels_are_trimmed_to_those_matching`.

### A directory format is walked into

dascore reads a Zarr store or an XMLBinary folder as one source. No native kernel reads a directory, so the Rust API's build or update of an index walks into one it finds no row of as any folder: a file in it a kernel reads is a member, and the others are listed in `skipped()`.

Test: `tests/rust_api/test_index.py::TestDeviations::test_a_directory_format_is_walked`.

### Files only dascore reads are skipped

A file dascore reads and no native kernel does (DASDAE, whose decoder is not run yet, a format with no kernel, a file a kernel declines or dascore alone decides) gives a directory spool no member; `skipped()` lists it, with why.

Test: `tests/rust_api/test_index.py::TestDeviations::test_files_only_dascore_reads_are_skipped`.

### Raw attrs select as read

dascore's spool selects every file's attrs as its reader validated them. The Rust API's index holds the attrs of a format whose read gives them raw (each but MiniSEED, SAC and the `PatchAttrs` formats) as read, so a select on them can keep other rows than dasrust's spool does (on the registry, `gauge_length=(0, 20)` keeps fewer).

Test: `tests/rust_api/test_index.py::TestDeviations::test_raw_attrs_select_as_read`.

### An open reads under the decode its index records

dascore's `spool(dir)` under a `max_shift` or snap other than the one its index was scanned with warns, clears the index and scans every file again. The Rust API's `Spool::open(dir)` reads under the decode the index records instead, and `update` too, so neither clears an index built under another `max_shift`: a file an update adds is read under that one. A decode given (`Open::decode`) that the index does not record is refused (`Error::Decode`), the index left as it is: an open writes nothing to an index that exists. An update is refused the same way, writing nothing, where another update scanned the index again under another decode since the spool was opened.

Tests: `crates/dasrust/tests/index.rs`'s `an_index_is_read_under_the_decode_it_records` and `an_update_keeps_the_decode_the_open_adopted`, `crates/dasrust/src/index/mod.rs`'s `an_open_of_an_index_that_exists_writes_nothing` and `an_update_after_another_changed_the_decode_is_refused`, and `crates/dasrust-core/src/index/update.rs`'s `an_update_overtaken_under_another_decode_writes_nothing`.

### A directory's warnings go unsaid

dascore warns of a folder its walk cannot list and of hive pairs it leaves out of the index. The Rust API has no warnings: the folders are listed in `skipped()`, with why, as is what a file was read without, and the pairs are left out silently.

Test: `tests/rust_api/test_index.py::TestSkipped::test_unreadable_folder`.

### A directory's changed file is refused until an update

A member of a Rust API directory spool is made from its index row, its file opened when its samples are used (as dasrust's spools make theirs, "A member made from its index row describes its file as indexed"), so a file changed since it was indexed is refused with an error that names `update()`, where dascore's spool reads it as it is now. So is a SAC file that another of the same size and time has taken the place of, told by its codes. A miniSEED file that has only grown is read, where it still holds the patch. The formats whose rows do not say all a read gives, and hive folders, are read as they are now, as dascore's.

Test: `tests/rust_api/test_index.py::TestMadeFromRows::test_a_file_changed_since`.

### A member left with no sample is skipped with no warning

dascore's iteration of a spool skips each member whose read raises `MissingPatchError`, warning "Skipping patch at index k (see #583): …": one a selection left with no sample, and one whose file, rewritten in its format since the index was updated, no longer holds the patch its row names, which dascore's `spool[k]` gives as "No patch remained after applying load filters. …" The Rust API's `iter` and `load_all` skip the first, with no warning; its `get` gives `Kind::MissingPatch` with dascore's message. The second is an error in all three, `Kind::MissingPatch` too, with the file and the patch it no longer holds, saying to update the spool. The Python package raises `PatchError` for one of a miniSEED file, and else does as dascore. A file of another format now, or one of several patches where the index recorded its one with no key, is missing in neither library: dascore raises, its reader of the recorded format refusing the file or "Patch could not be uniquely resolved after applying load filters.", and the Rust API gives `Error::Declined`, saying what the file holds and what its index recorded.

Tests: `tests/rust_api/test_index.py::TestSelect::test_a_member_a_selection_empties`, `::test_a_member_its_file_no_longer_holds`, `::test_a_member_of_a_rewritten_file` and `::test_a_member_whose_file_is_of_another_format`.

### A merge groups by a text coordinate too

dascore's `chunk(group=...)` takes attrs, and refuses another name no patch holds as one ("group attribute(s) ['station'] do not exist on any patch in the spool."). A miniSEED patch names its station along `seed_id` alone, so stations that share a numbered dimension in place of it merge there as pieces of one recording. The Rust API's `Merge::group` takes a text coordinate's name too, as `station`: members merge where they hold the same labels in the same order, all of a patch's as one. A name that is an attr of some members and a coordinate of others parts them by both. One along the merged dimension is refused (`Kind::InvalidSpoolQuery`). The Python package's `chunk` takes what dascore's does.

Tests: `crates/dasrust/tests/merge.rs::stations_merge_apart_by_their_labels`, `::patches_of_several_stations_merge_by_all_their_labels`, `::stations_merge_again_after_a_selection_by_samples` and `::labels_and_attrs_group_together`, `crates/dasrust/tests/index.rs::files_of_several_stations_merge_by_their_labels`.

### Each group merges as it does alone

The Rust API merges each group of a spool's patches as a spool of that group alone: those alike in the attrs that part them (or in what `Merge::group` names), in their dimensions, and in the labels of each dimension but the merged one. dascore plans over all patches at once, and a patch that can join none of a group's still decides how those merge (DASDAE/dascore#1870):

- One at 10.2 Hz keeps two others apart, at 10 and 9.6 Hz, which join without it: dascore counts as one rate those up to 5 % below the highest, here the other group's.
- One with a dimension `depth` keeps others apart that hold a coordinate `depth` along time.
- One whose coordinate `aux` is text, where others hold numbers, changes the order of the others' outputs, and can hide a conflict that they are refused for without it.
- One in kilometres is labelled in the metres of another group's.

What a spool's contents leave out is left out for every group: an attr named like a column of another patch's coordinate, `aux_min` beside a coordinate `aux`, keeps no patches apart.

Whole stretches come in the order of their first labels, then of their patches in the spool, each with all of its windows. dascore puts all outputs that hold a coordinate as numbers before or after those that hold it as text, also where all patches are of one group.

Tests: `tests/rust_api/test_merge.py::TestDeviations::test_a_group_merges_as_it_does_alone` and `::test_a_conflict_is_refused_beside_another_group`, `tests/rust_api/test_merge.py::TestSeeded::test_spool_cases`, `tests/rust_api/test_merge.py::TestWindows::test_seeded` and `::test_the_windows_of_a_stretch_stay_together`, `crates/dasrust/tests/merge_random.rs::each_group_merges_as_it_does_alone`.

### The step of one label parts no patches

A dimension of one label states a step where it was cut from a range, as one channel of several, and none where it was made alone. The two are equal, but dascore keeps patches apart that differ in this alone (DASDAE/dascore#1861): the files of one station stay in pieces where a selection cut other stations, numbered beside it, from some of them. The Rust API leaves that step out of what parts the members of a merge or a concatenation. The output holds its first member's coordinate. The Python package does as dascore does.

Tests: `tests/rust_api/test_merge.py::TestDeviations::test_the_step_of_one_label_parts_nothing`, `crates/dasrust/tests/merge.rs::a_step_of_one_label_keeps_no_patches_apart` and `::a_station_selected_merges_whatever_was_beside_it`.

### A merge bounds how far it moves labels, but along time

`chunk` joins members whose steps are within 5 % of each other where each starts within a fifth of a step of where the one before it ends, and lays their labels on one even grid, whatever that moves them by: 1,000 samples at 99 Hz after 1,000 at 100 Hz make one patch, labels up to 5 samples off (#75). The Rust API plans the same along `time` by default. Under `Merge::max_drift` it joins a member only where one step keeps every label of the whole stretch within that many steps of its own. A member that this alone keeps apart leaves out what it recorded twice, the labels a fifth of a step or less past the end before it.

Along every other dimension the bound is `max_shift` by default, a fifth of a step: a clock may drift, a cable does not. Of 1,000 channels 1 m apart and 1,000 that follow 1.04 m apart, dascore labels the one at 1,000 m 1,019.99 m; the Rust API gives two patches. So integers 25 and then 26 apart stay two patches, and a `tolerance` bridges a gap of a sample or more only with a `max_drift` that allows what this moves. `max_drift(f64::INFINITY)` is dascore's rule. The rule goes by the name `time`: dates along a dimension of another name have the bound.

As in dascore, with a bound and without:

- A joined member drops its first sample if that lies 0.2 to 0.28 steps past the end before it and its steps are some per cents smaller; under a wider `tolerance`, also if it lies further.
- A second merge can drop a sample where steps differ, in long records also by a few parts in a million, as it goes by the labels that the first one moved (#122). Merge all pieces in one call. Under a `max_drift` of 0.2 or less a second merge drops none if each patch starts a step after the end of the one before.

Tests: `crates/dasrust/tests/merge.rs::files_of_a_clock_that_drifts_join_within_a_max_drift`, `::a_max_drift_counts_over_the_whole_patch`, `::a_max_drift_holds_for_any_members`, `::sections_of_other_spacings_stay_apart`, `::merging_again_keeps_every_channel_once`, `::channels_held_twice_are_kept_once_where_spacings_differ`, `::a_bound_loses_no_sample` and `::a_tolerance_needs_a_max_drift_along_a_cable`; `crates/dasrust/tests/merge_random.rs`.

### A merge tells float32 labels in the millions apart

A float label is known to four units in its last place, for what rounding did to it. In the millions these are whole steps in float32: of northings 1 m apart at 5,000,000, `chunk` keeps the samples that two patches hold twice, and closes a gap of two samples, the labels past it moved by two steps (#120). In a merge of the Rust API a label is known to a tenth of a step at the least, so labels that float32 holds as they are merge as in float64. At 70 km and 0.25 m a channel four units are an eighth of a step, and the seams of such a cable join up to 0.3 steps off, where dascore allows 0.33. Labels that float32 rounds by more than that, as 0.3 m apart at 3,000,000, may stay in pieces. Where it holds several labels as one, as 0.25 m apart at 5,000,000, a sample that two patches hold may come out twice, though `chunk` keeps it once. The Python package does as dascore does.

Tests: `tests/rust_api/test_merge.py::TestDeviations::test_float32_labels_in_the_millions` and `crates/dasrust/tests/merge.rs::float32_labels_in_the_millions_merge_as_they_are`.

### Windows may start at whole multiples of their distance

`chunk` lays windows from the first sample of each stretch, so those of a record that starts late, or goes on after a gap, begin at other times than another record's. The Rust API plans the same by default. Under `Merge::align` each window starts at a whole multiple of the distance between two windows, counted from zero: along times from 1970-01-01T00:00:00 UTC, so windows of an hour, or of any length that divides a day, start alike on every day of every record. A window that begins before a stretch's first sample is left out, as one that ends after its last is, unless `keep_partial`. Along labels without a step no window can be judged incomplete, so each that holds a sample is kept, as dascore keeps them. It is refused without a length (`Kind::Parameter`), as dascore's own options of windows are.

Tests: `tests/rust_api/test_merge.py::TestAligned::test_seeded`; `tests/rust_api/test_merge.py::TestAligned::test_stations_share_their_windows`; `tests/rust_api/test_merge.py::TestAligned::test_refusals`.

### A concatenation declines what it would convert or stack

`Spool::concatenate` joins members as dascore's does, along a dimension they have, and promotes data of several dtypes as numpy does, but refuses complex data beside those of another dtype (`Kind::Type`). It refuses a dimension no member has (`Error::NeedsDascore`), along which dascore stacks them; and, as a merge does, data in several units (`Error::Unmerged`), which dascore converts under a policy other than "raise", and labels of the dimension in several units (`Error::Unmerged`), or of a coordinate along it (`Kind::CoordMerge`), which dascore converts too. It does not warn that histories differ or that labels join in no order.

Tests: `tests/rust_api/test_concatenate.py::TestDeviations`.

### A concatenation keeps what an inverse transform needs

`dft` pads the samples, and notes beside the spectrum which there were, for `idft` to take the padding off. dascore's `concatenate` drops all such notes, so the inverse of padded spectra joined along `distance` ends with samples that are padding. `Spool::concatenate` keeps those that every member holds alike, as `merge` does in both, and the inverse has the samples there were. Where the members' notes differ they are dropped, as in dascore, and so is every coordinate along `distance` whose name begins with `_`. dascore's history names `drop_private_coords()` where it drops one of the first member's; the Rust API's does not.

Tests: `tests/rust_api/test_process.py::TestAsDascore::test_padded_spectra_joined`; `tests/rust_api/test_process.py::TestAsDascore::test_spectra_of_other_padding_joined`; `tests/rust_api/test_concatenate.py::TestAsPython::test_private_labels_along_the_dimension`.

### A window of single samples runs down a descending dimension

A patch of one sample states no step, so where such patches join others down a descending dimension, the direction is the whole stretch's alone. dascore joins the samples of a window that holds only single ones from the lowest label up and puts the descending labels over them (DASDAE/dascore#1843): `distance` of `[4, 3]`, `[2]` and `[1]` in windows of 2 gives the second window the labels `[2, 1]` and the samples of `[1, 2]`, those of a coordinate along the dimension too. The Python package and the Rust API join them down as the grid runs, the first member's attrs and history that of the top label; such a window's data id is not dascore's. Where a member of the window states its step, or no length is given, all three give the same attrs.

Tests: `tests/core/test_deviations.py::TestSingleSamplesDown` and `crates/dasrust/tests/merge.rs::windows_of_single_samples_run_down_their_grid`.

### A merge declines an output whose members it would convert

dascore's planner places the rows of a dimension stated in units of one dimensionality in the units of the member lowest along it, keeping units of other dimensionalities in other outputs, and its assembly converts each member of an output to its output's units. The Rust API plans each group the same way, reading units with the core's table (`docs/design/units.md`), but converts no labels until L5: an output a member of which it would convert is refused as `Error::Unmerged` when that output is read, and the other outputs merge. Units spelled two ways that read as one quantity, as `m` beside `meter`, merge as dascore merges them. A unit string the core leaves to pint is declined when planning. Units whose magnitude the units themselves make (`km/2`, `m*2`), which the planner reads but the core leaves to pint otherwise, merge, but an output whose grid moves a label and whose members name their data is declined when read, since its id holds the units' quantity (`[0.5, "km"]` in dascore). A number before units (`2 m`) is read.

Tests: `tests/rust_api/test_merge.py::TestDeviations::test_units_needing_conversion_are_declined`, `tests/rust_api/test_merge.py::TestDeviations::test_units_the_core_leaves_to_pint_are_declined`, `tests/rust_api/test_merge.py::TestMerged::test_units_no_member_converts`, `crates/dasrust/tests/merge.rs::only_an_output_whose_members_would_be_converted_is_declined`, `crates/dasrust/tests/merge.rs::a_grid_in_units_only_pint_reads_is_declined_where_its_id_needs_them`.

### A merge declines data in several units

Under `conflict="drop"` and `"keep_first"` dascore converts the data of members stated in other units to the first one's. The Rust API converts no data until L5, so it declines the merge when planning. It also declines, when it is read, an output some of whose members state no data units, which dascore gives the first units stated, and one whose members' units a coordinate named `data` hides from the planner.

Test: `tests/rust_api/test_merge.py::TestConflict::test_units_of_the_data`.

### A merge declines members of several dtypes

Members holding data of several dtypes are refused as `Error::Unmerged`, where dascore promotes them to a common one (float32 beside float64 gives float64). The Rust API reads and joins data lazily in the members' own dtype.

Test: `tests/rust_api/test_merge.py::TestDeviations::test_members_of_several_dtypes_are_declined`.

### A merge's refusal of a coordinate in several units lists them as met

Where members hold a coordinate riding the merge dimension in several units, the merge is refused with dascore's `CoordMergeError` and message, except that the message lists the units in the order the members hold them, spelled as their unit strings, where dascore's lists a set of their quantities, in an order that changes with `PYTHONHASHSEED`.

Test: `tests/rust_api/test_merge.py::TestRiders::test_units_differing_are_refused`.

### A merge's refusals are said of its options

Where dascore's `chunk` refuses, its message may name an argument to set: `keep_partial=True`, `on_missing_dim='drop'`, the `conflict` argument. The Rust API says the same of the options of `Merge`, and of `Concatenate`. Where the patches hold data in several units, the `conflict` argument would have dascore convert the data of some. The Rust API converts no data, so it names the units there, and says to give the patches one unit or to group by them. Where patches disagree on anything else, it says to group by that or to set another policy. Names to group by replace the usual ones, so the message lists all of them. The kinds are those of dascore's exceptions. The Python package keeps dascore's words.

Tests: `tests/rust_api/test_merge.py::TestDeviations::test_a_refusal_names_the_options`; the comparisons of `tests/rust_api/test_merge.py` and `test_concatenate.py` find such messages by `OWN_WORDS` in `tests/rust_api/test_patch.py`.

### A merge keeps its first member's coordinate order

A merged patch holds its coordinates in its first member's order, where dascore's follow a Python set of their names, whose order changes with `PYTHONHASHSEED`.

Test: `tests/rust_api/test_merge.py::TestDeviations::test_coordinates_keep_the_first_members_order`.

### A merge of a member of no data id makes none

Where a member's attrs hold no `data_id`, the merged patch holds none, where dascore gives it a random one, as for select (above).

Test: `tests/rust_api/test_merge.py::TestDeviations::test_a_member_of_no_data_id_makes_none`.

### A merge leaves out a dropped attr of a format's own

Under `conflict="drop"` an attr the members disagree on is left out. Where it is a field of the members' own attrs class, as a format's reader gives them, dascore's merged attrs hold it at that class's default; a Rust patch holds attrs of no class, and its merge leaves the attr out. The fields of `PatchAttrs` are at their defaults in both.

Test: `tests/rust_api/test_merge.py::TestDeviations::test_a_dropped_attr_of_a_class_has_no_default`.

### A merge does not warn of the coordinates its policy settles

Under `conflict="drop"` and `"keep_first"` dascore warns which coordinates it left out or kept the first patch's of. The Rust API issues no warnings.

Test: `tests/rust_api/test_merge.py::TestDeviations::test_settled_coordinates_do_not_warn`.

### A merge of differing histories does not warn

Members whose histories differ merge with the first's history, as in dascore, which also warns that they differ. The Rust API issues no warnings.

Test: `tests/rust_api/test_merge.py::TestDeviations::test_differing_histories_merge_without_a_warning`.

### On the Rust API's lazy backend every method waits

dascore's lazy backends record the steps their engine can run and refuse the rest (`LazyOperationError`), or read the data for them under `numpy_fallback`; `lazy[dasrust]` records steps on float data, and on whole numbers those of `pass_filter`, `notch_filter`, `detrend`, `demean`, `standardize`, `normalize`, `taper`, `decimate`, `differentiate`, `velocity_to_strain_rate`, `integrate`, `envelope`, `mean` and `std` that it plans itself and that make float64 of them. dascore's numpy kernel runs the first of them when the data are asked for, and warns then; the engine runs the rest, but for a step it declines, as of data with NaN. Other steps on whole numbers are computed at the call. On the Rust API's `Backend::Lazy` every method waits, whatever the dtype. What only the samples tell a method to refuse is given when they are first used, as `Error::Step`, which names the method beside dascore's class and message.

`set_backend` follows from it. A patch in memory set to a lazy backend stays on numpy in dascore, and its methods compute at the call; here they wait, as those of any other patch do. A patch whose samples wait, set back to a backend in memory, is computed by dascore's `set_backend`; here they go on waiting, and only the methods called after it compute at the call. `load` computes in both.

Tests: `crates/dasrust/tests/lazy.rs`; `tests/rust_api/test_process.py::TestAsDascore::test_alike`, whose hooks make each call on both backends.

### Filters design their own sections

dascore filters with sections scipy designs. The Rust API designs the same Butterworth sections itself (`kernels::design`), so their coefficients differ from scipy's in the last bits: each by less than 1e-13 (2e-12 for a band that reaches close to both ends of the spectrum), the gain by 1e-11 of itself. Where a band lies evenly about the middle of the spectrum, the sections may also stand in another order, which scipy leaves to the last bits of its poles. The kernel then runs them as scipy does. A float64 sample then differs from dascore's, as a fraction of the data's largest, by at most 2e-13 where the corners lie between a hundredth and 99 hundredths of the Nyquist frequency (5e-12 at a thousandth, 3e-10 at a ten-thousandth, where the filter itself amplifies the rounding of its coefficients), over 728 filters of 1 to 10 corners; a band that reaches close to both ends, as from 0.0002 to 0.9998 of it, differs by up to 1e-9. There the difference is scipy's rounding: against 40-digit arithmetic the engine's denominators are within 6e-16 and scipy's within 6e-13. A float32 sample differs by at most 2e-7 of the data's largest, about one rounding of it to float32. Past the tested orders the recurrence itself amplifies rounding, in dascore as here: passing 1 to 10 Hz of 100 Hz data, the two agree to 3e-11 with 40 corners and 1e-5 with 80, and from about 100 neither answer holds. A band so narrow or so low that float64 does not hold its poles is refused, in other words than scipy's. `notch_filter` designs its section too, in scipy's order of operations, so it is scipy's bit for bit wherever the platform's `cos` and `tan` are those Python's `math` calls.

Tests: `tests/rust_api/test_process.py::TestDesign`; `tests/rust_api/test_process.py::TestAsDascore::test_alike`; `tests/rust_api/test_process.py::TestPassFilter::test_corners_near_zero`; `tests/rust_api/test_process.py::TestPassFilter::test_a_band_below_the_floats`; `tests/rust_api/test_process.py::TestNotchFilter::test_scipys_section`.

### Filters take integers as float64 throughout

dascore hands integers to scipy, which, in `pass_filter`, `notch_filter` and `decimate`'s recursive filter, extends each lane at its ends in their own dtype, where the extension wraps once the data use more than half of its range (#24). The Rust API converts integers to float64 first, so its result is that of the same samples as float64.

Tests: `tests/rust_api/test_process.py::TestPassFilter::test_integers_are_filtered_as_float64`; `tests/rust_api/test_process.py::TestAsDascore::test_alike`.

### `pass_filter` refuses an order float64 cannot hold

With several hundred corners, or fewer on a narrow band, the gain of the sections is below the least float64, and dascore gives NaN or zeros. The Rust API refuses the call (`Kind::Value`), and any order above 1,000.

Test: `tests/rust_api/test_process.py::TestPassFilter::test_past_what_is_designed`.

### A linear detrend fits its line in closed form in the Rust API

`Patch::detrend` takes the line the engine fits for the bindings (below, "A linear detrend fits its line in closed form"), for data holding NaN too, where dascore fits each lane's samples but NaN itself: within 16 epsilons of the dtype times the data's largest magnitude of dascore's. An array of no samples comes back as it is, where scipy's solver raises.

Test: `tests/rust_api/test_process.py::TestDetrend`.

### A taper's windows are the engine's

dascore tapers with scipy's windows. The Rust API computes them itself (`kernels::tapers`), each sample within 3e-15 of scipy's.

Tests: `tests/rust_api/test_process.py::TestTaper::test_windows_are_scipys`; `tests/rust_api/test_process.py::TestAsDascore::test_alike`.

### A derivative is of the second order, by labels that are numbers

`Patch::differentiate` gives dascore's `order=2`, numpy's gradient. Its other orders of accuracy, which the optional package findiff makes, are not offered. It and `integrate` refuse a dimension labelled by text (`Kind::Type`), which dascore reads as numbers where it can. Along no dimension (`()`) a `step` of two or more means nothing and the samples come back as they are, where dascore raises an `IndexError`.

Tests: `tests/rust_api/test_process.py::TestCalculus::test_text_labels`; `tests/rust_api/test_process.py::TestAsDascore::test_alike`.

### Uneven whole numbers are counted from the first

`Patch::differentiate` and `integrate` count uneven labels that are whole numbers from the first one, so what lies between them is exact while the labels span less than 2**53. dascore makes each label a float64 first, which past 2**53 rounds the distances between them, or makes them zero: ones at the labels 2**62 + 1, + 2 and + 4 integrate to 3 here, and to 0 in dascore (#121).

Test: `tests/rust_api/test_process.py::TestCalculus::test_uneven_whole_labels`.

### A definite integral's label is the mean of whole numbers and coarse times too

A definite integral of `Patch::integrate` leaves its dimension one label, the mean of those it had. Along a dimension of integers dascore casts the mean to their dtype, which cuts it to an integer towards zero: 0 to 3 give 1, not 1.5 (#34). The Rust API takes the mean exactly. A whole number stays of the dimension's dtype, as in dascore, and any other is a float64. A whole mean past 2**53 is exact too, where numpy's sum in float64 is rounded; any other is the float64 nearest to it. The labels before, in `pre_integrate_{dim}_min` and `_max`, are of the dimension's dtype in both.

Along times in a unit coarser than nanoseconds dascore cuts the mean to that unit: 0 to 3 s give 1 s. The Rust API gives it in nanoseconds (1.5 s) where it lies between two ticks and nanoseconds hold it, and in the times' own unit where it is a tick. The mean of times in nanoseconds is taken in float64 in both, so for dates of today it can be some 100 ns off.

Tests: `tests/rust_api/test_process.py::TestCalculus::test_the_mean_of_whole_labels`; `tests/rust_api/test_process.py::TestCalculus::test_the_mean_of_coarse_times`; `tests/rust_api/test_process.py::TestCalculus::test_the_mean_of_many_coarse_times`; `tests/rust_api/test_process.py::TestAsDascore::test_alike`.

### A taper of no length changes nothing

A length of 0 leaves its end of the dimension as it is in `Patch::taper` (#114). dascore refuses one at both ends or at the last, `Total taper lengths exceed total dim length`, and at the first alone it sets the first sample to zero.

Test: `tests/rust_api/test_process.py::TestTaper::test_a_length_of_zero`.

### A taper refuses labels in no order

dascore raises an `AttributeError` there. `Patch::taper` refuses the dimension as `Kind::Coord`.

Test: `tests/rust_api/test_process.py::TestTaper::test_shuffled_labels`.

### `decimate` designs its own filters

`Patch::decimate` filters with a Chebyshev low pass or windowed weights of its own design, within 1e-13 and 1e-15 of scipy's, the recursive filter's gain within 1e-11 of itself. A float64 sample is within 1e-10 of dascore's, as a fraction of the data's largest, for any factor tested (to 1,000), and within 1e-12 at a factor of 4. Float32 samples are filtered in float64, as in dascore, and are within a rounding to float32 of its own.

scipy pads the weights with zeros, so one sample of its result may read a sample by a weight of zero, and is NaN where that one is NaN or infinite. The Rust API sums only the weights there are, so such a sample is the sum of the others.

Tests: `tests/rust_api/test_process.py::TestDecimate::test_scipys_designs`; `tests/rust_api/test_process.py::TestAsDascore::test_alike`; `tests/rust_api/test_process.py::TestDecimate::test_single_samples_are_filtered_in_float64`; `tests/rust_api/test_process.py::TestDecimate::test_a_missing_sample_reaches_its_weights`.

### Interpolation is linear, between distinct labels

`Patch::interpolate` gives dascore's `kind="linear"`, and `Patch::resample` its `interp_kind="linear"` and `window=None`; the others are not offered. Where two labels of the dimension are one, or there is only one, scipy divides by zero and gives NaN or infinities; the Rust API refuses them, and positions that are not finite, as `Kind::Parameter`. It reckons with the labels and what rides them in float64, where numpy reckons in float32 with float32 labels: a float32 sample may differ there in its last bit, and a float32 coordinate riding such a dimension becomes float64.

Tests: `tests/rust_api/test_process.py::TestInterpolate::test_refusals`; `tests/rust_api/test_process.py::TestInterpolate::test_single_labels`.

### Numbers given for times have no units

`Patch::interpolate` takes numbers given for the labels of dates or durations as nanoseconds, as dascore does, and gives the new labels no units. dascore gives them the dimension's, which are seconds: an integral along them is then in `m s` and a thousand million times too large.

Test: `tests/rust_api/test_process.py::TestUnitsOfNewLabels::test_numbers_given_for_times`.

### `resample` keeps the fractions of a nanosecond

`Patch::resample` along times reckons with the exact step (976562.5 ns at 1024 Hz) and the exact period (1/30 s for 30 Hz), and its labels are the exact grid's, each cut down to its nanosecond as any exact time coordinate's is. dascore cuts the step and the new step to whole nanoseconds and multiplies the cut, so its labels drift off the samples under them:

| An hour at | To | dascore's last label is off by | Largest error of a 10 Hz sinusoid of amplitude 1 |
|---|---|---|---|
| 1024 Hz | 512 Hz, and a sample fewer | 1.95 ms, a sample | 0.12 |
| 1024 Hz | 100 Hz | 2.16 ms, 0.2 samples | 0.13 |
| 300 Hz | 100 Hz | 0.36 ms, 0.04 samples | 0.02 |
| 100 Hz | 200 Hz | 0 | 2e-11 |

The labels are in nanoseconds whatever the unit of the dimension's, where dascore cuts them to a coarser unit too: of times in whole seconds it leaves no sample at a period of 13 ms. The period of a plain float is the simplest fraction within two units in its last place.

Tests: `tests/rust_api/test_process.py::TestResample::test_long_records`; `tests/rust_api/test_process.py::TestResample::test_times`; `tests/rust_api/test_process.py::TestResample::test_coarse_times`.

### `resample` transforms float32 along any axis in float32

The bindings leave float32 data along any axis but the last to scipy (below, "Transforms are rustfft's, within a bound of scipy's"). The Rust API has no scipy to leave them to, and runs the engine's transform: a float32 sample is within 2e-6 of dascore's, as a fraction of the data's largest (measured at most 9e-7), and a float64 one within 1e-12. A lane holding NaN or an infinity comes out NaN throughout, where scipy makes some samples of an infinity infinite.

A dimension of one sample has no period, and is refused as `Kind::Index` in other words than dascore's.

Tests: `tests/rust_api/test_process.py::TestAsDascore::test_alike`; `tests/rust_api/test_process.py::TestResample::test_not_finite`.

### What rides a resampled dimension is dropped without a warning

dascore names the coordinates `resample` drops in a warning. The Rust API issues no warnings.

Test: `tests/rust_api/test_process.py::TestResample::test_coordinates`.

### A spectrum is transformed an axis at a time, and only as coefficients

`Patch::dft` gives dascore's `output="FFT"`; its amplitude, power and density outputs, and `db`, are not offered. The Rust API runs the engine's transforms along one axis after another, for float32 data and for samples not finite too, where dascore runs scipy's over all the axes at once: each sample is within 4 epsilons of the data's float, times log2 of the number of samples, times the largest magnitude of the result. `hilbert` and `envelope` agree as closely. A trace holding NaN or an infinity is NaN throughout, where scipy may give infinities.

Test: `tests/rust_api/test_process.py::TestAsDascore::test_alike`.

### A spectrum along falling labels has the sign of the integral

`Patch::dft` and `Patch::stft` scale by the size of the step, and their inverses with them. dascore scales by the step with its sign, so the spectrum of samples listed from the last to the first is the negative of that of the same samples at the same places listed the other way: a zero frequency of -51.65 for one of +51.65. A round trip is right in both. A spectrum dascore made along an odd number of falling dimensions comes back from `Patch::idft` or `Patch::istft` negated.

Tests: `tests/rust_api/test_process.py::TestAsDascore::test_a_spectrum_is_the_sum`; `tests/rust_api/test_process.py::TestAsDascore::test_windows_are_sums`; `tests/rust_api/test_process.py::TestAsDascore::test_alike`.

### The zero frequency is labelled zero

The frequencies of a two-sided spectrum, and the lags of `correlate`, are whole numbers of spacings from zero in the Rust API. dascore counts them up from the lowest, which leaves a rounding error at zero: 1.1e-13 Hz for 999 samples at 1024 Hz, and no label equal to zero in 727 of the 3000 padded spectra of 300 to 3299 samples at 300 Hz. Lags of times have their zero in both; those of 17 in 200 dimensions of numbers tried have none in dascore. The labels are within 3e-10 of a spacing of dascore's, and their ids are others. The lags of float32 labels are a float64 step apart, where dascore's step is in float32, which puts its labels off by up to 1e-6 of a step.

Tests: `tests/rust_api/test_process.py::TestAsDascore::test_zero_frequency`; `tests/rust_api/test_process.py::TestAsDascore::test_alike`.

### What rode a padded dimension is kept as it is

`Patch::dft` keeps what rides a dimension as it is. dascore pads it with the data, which makes whole numbers and durations floats to hold NaN: of 97 samples, padded to 98, the int64 1152921504606846977 comes back from `idft` as 1.152921504606847e18, and a `timedelta64[ms]` of 1 ms as 1.0. It also drops the edges of the dimension's cells there, `{dim}_start` and `{dim}_stop`, which the Rust API keeps as it does where nothing is padded. A spectrum dascore made is inverted too, its riders as dascore left them.

Tests: `tests/rust_api/test_process.py::TestAsDascore::test_riders_keep_their_types`; `tests/rust_api/test_process.py::TestAsDascore::test_alike`.

### A spectrum gets the data type of its samples back with the last inverse

`Patch::dft` notes the data type of the samples at the first transform, where no dimension is named `ft_...` yet, and `Patch::idft` gives it back once none is left (#49). dascore notes it at each transform and gives it back at each inverse: samples of `velocity` transformed along time, then along distance, and inverted come back as `fourier_transform`, and a spectrum along distance whose time is inverted is `velocity`. A data type given to a spectrum is lost with the inverse. A merge drops the note, as in dascore, so the inverse of merged spectra is a `fourier_transform`. Dimensions named `ft_...` by hand, or renamed from it, mislead the rule.

Tests: `tests/rust_api/test_process.py::TestAsDascore::test_the_data_type_comes_back`; `tests/rust_api/test_process.py::TestAsDascore::test_the_data_type_of_windows_comes_back`; `tests/rust_api/test_process.py::TestAsDascore::test_notes_are_of_the_samples_transformed`; `tests/rust_api/test_process.py::TestAsDascore::test_a_spectrum_transformed_again`; `tests/rust_api/test_process.py::TestAsDascore::test_no_inverse_is_wrong`; `tests/rust_api/test_process.py::TestAsDascore::test_alike`.

### A one-sided spectrum is inverted last, and told by its first frequency

`Patch::idft` refuses a one-sided dimension while another is transformed and not named in the call (`Kind::Parameter`), and so does `Patch::istft`: the samples along the first are complex then, and the negative frequencies that would give them are gone. dascore inverts what is there. Of the spectrum over both dimensions of the example patch, one-sided along time, `idft("time")` and then `idft("distance")` is off by up to 0.87 of samples up to 1.0 in dascore; distance first, or both at once, is right in both. The windows of a patch of noise of deviation 1, transformed along distance and then inverted along time first, are off by up to 2.0. The one-sided transform of the magnitudes of a spectrum is refused with it, though its samples were real: nothing in a patch tells the two apart. The other dimension is told by its name, `ft_` and the rest: one renamed, or cut to a single frequency and removed, is not seen, and the inverse is then wrong, as in dascore.

A spectrum is taken as one-sided where its first frequency is zero and it has more than one. dascore asks whether the least is zero, which is so of the two-sided spectrum of two samples along falling labels, whose `[1, 5]` comes back as `[1, -5]`, and of any of one sample, whose imaginary part is dropped (up to 0.88 of samples up to 1.29, for one channel of an analytic signal). It is not so of a one-sided spectrum along longer falling labels, whose inverse dascore refuses. A spectrum of one sample comes back complex.

The frequencies from zero up of the two-sided spectrum of an odd number of samples are those of a one-sided one. Of samples of a real dtype they hold all there is, and give them back in both. Of complex ones dascore gives the real transform's inverse, without the imaginary part and wrong in the real one too (#50): `Patch::idft` refuses half of the spectrum of complex samples (`Kind::CoordData`), as it does the half of an even number. `Patch::dft` notes at the first transform that they were complex, in an attr, `_dft_complex`, which goes with the last inverse; merged or concatenated spectra have it where one of them does. It goes by the dtype, so real samples held as complex numbers are refused too, and so are halves of what is made of such a spectrum, as its magnitudes transformed again. The whole spectrum is inverted in each case. dascore, and so the Python package, does not note it: half of its spectra is taken as before.

Tests: `tests/rust_api/test_process.py::TestAsDascore::test_one_sided_spectra_are_inverted_last`; `tests/rust_api/test_process.py::TestAsDascore::test_one_sided_windows_are_inverted_last`; `tests/rust_api/test_process.py::TestAsDascore::test_two_sided_from_zero`; `tests/rust_api/test_process.py::TestAsDascore::test_half_the_spectrum_of_complex_samples`; `tests/rust_api/test_process.py::TestAsDascore::test_half_the_spectrum_of_real_samples`; `tests/rust_api/test_process.py::TestAsDascore::test_half_a_spectrum_without_the_other_labels`; `tests/rust_api/test_process.py::TestAsDascore::test_no_inverse_is_wrong`; `tests/rust_api/test_process.py::TestAsDascore::test_half_a_merged_spectrum`; `tests/rust_api/test_process.py::TestAsDascore::test_a_note_refuses_no_real_samples`; `tests/rust_api/test_process.py::TestAsDascore::test_joined_spectra_of_other_orders`; `tests/rust_api/test_process.py::TestAsDascore::test_half_a_merged_spectrum_of_real_samples`; `tests/rust_api/test_process.py::TestAsDascore::test_a_spectrum_is_the_sum`.

### Steps and rates keep the fractions of a nanosecond

The Rust API's methods reckon with the exact step of a dimension of times, 976562.5 ns at 1024 Hz. dascore takes the step its coordinate shows, rounded to whole nanoseconds: a relative error of 5e-7 at 1024 Hz and 4e-5 at 204.8 kHz. `dft`'s frequencies are off by as much in dascore, the highest of an hour at 1024 Hz by one of its bins, and so are its scale, the derivatives and integrals of `differentiate` and `integrate`, and the corners of `pass_filter` and `notch_filter`. A filtered sample of noise differs by at most 3e-7 of the largest at 300 Hz, 1.4e-6 at 1024 Hz and 1e-4 at 204.8 kHz. `correlate` multiplies the cut step by a lag's number, so its lags are 1.8 ms off at the end of an hour at 1024 Hz; the Rust API's are the exact grid's. So are the edges of `stft`'s windows, and those that meet share theirs. Steps of whole nanoseconds give dascore's answers.

`idft` and `istft` invert a spectrum by the step its frequencies tell, so one dascore made along such times comes back as exactly as one of the Rust API's. dascore's inverses take the cut step for both: of samples of deviation 1 the Rust API's spectra come back from its `idft` off by up to 2.1e-6 at 1024 Hz and 1.5e-4 at 204.8 kHz, and its windows of 64 from `istft` by 1.2e-4 and 9.3e-3.

Tests: `tests/rust_api/test_process.py::TestAsDascore::test_rates_of_no_whole_nanosecond`; `tests/rust_api/test_process.py::TestAsDascore::test_spectra_of_no_whole_nanosecond`; `tests/rust_api/test_process.py::TestAsDascore::test_inverted_by_the_step_a_spectrum_tells`.

### `idft` says what is wrong with a spectrum it cannot invert

A spectrum whose number of frequencies is not that of its samples' transform is refused by its own message (`Kind::CoordData`): dascore transforms it and then refuses the result's shape or, where the labels left begin at zero, takes the frequencies missing at the end as zeros. A transform that would name a dimension as another is named is refused too, such as `dft` and `stft` along `time`, and `idft` along `ft_time`, of the patch with both that dascore's `stft` gives: dascore gives a patch with two dimensions of one name. So is a dimension named twice (`Kind::Parameter`), where dascore refuses the result's coordinates.

A spectrum reversed is refused (`Kind::CoordData`), the whole one, a one-sided one, or the half below zero, which then begins at zero: its frequencies run the other way than `dft` gives them. Of the whole spectrum of an odd number of samples dascore gives the samples in another order: 0, 6, 5, 4, 3, 2, 1 for those from 0 to 6.

Tests: `tests/rust_api/test_process.py::TestAsDascore::test_alike`; `tests/rust_api/test_process.py::TestAsDascore::test_a_dimension_named_twice`; `tests/rust_api/test_process.py::TestAsDascore::test_a_reversed_spectrum`.

### `stalta` sums its windows in float64

Both means are summed in float64 whatever the data's float, within the bounds of the engine's window sums, where dascore sums in the data's. So where the samples of a long window cancel to within those bounds of zero, the ratio is another large number than dascore's, or a number where dascore has an infinity, and a window whose float32 samples sum past float32 has its ratio. For the bindings the engine leaves such data to dascore. Samples that sum past float64 are refused (`Kind::Overflow`). A lone trace in three or more dimensions is rolled as any other, where dascore's pandas refuses it.

Test: `tests/rust_api/test_process.py::TestAsDascore::test_ratios_of_signed_samples`.

### `stft` and `correlate` take the plainest of dascore's calls

`Patch::stft` takes real data along one dimension, under one of dascore's named tapers, and has no `detrend`; `Patch::correlate` takes its sources from the patch's own traces, and neither an `other` patch nor one already transformed. `Patch::istft` refuses with `Error::NeedsDascore` a patch dascore's `stft` made in any other way. The spectra and the inverses are within the bounds of the engine's kernels ("Short-time transforms are within the FFT bound of each window", below), whatever the axis and the samples.

`istft` takes a patch some of whose windows or highest frequencies were left out, as dascore's does, but refuses (`Kind::CoordData`) one that holds a window twice, which dascore adds twice, or whose frequencies do not begin at the first, which dascore inverts as if they did. `correlate` makes no spectrum on the way whose coordinates could be wrong, so it also takes what dascore fails on there: a patch with a coordinate that has no place to wait in for the inverse, one whose lags run along falling labels or along one sample, and the magnitudes of `stft`'s windows along the windows. With `samples` it takes `Sources::All` for every trace, where dascore reads their labels as positions and fails (#52). The taper `stft` keeps for the inverse is the same on both halves, where scipy's halves differ in the last bit, so the id of its coordinate is not dascore's.

`istft` inverts real spectra, such as the magnitudes of `stft`'s, as complex ones with no imaginary part; dascore drops the imaginary part of their phases, which gives other samples unless a window's length is even and not padded (#55). It refuses (`Kind::Parameter`) windows whose taper has no weight to blend them by, as the two zeros of a Hann window of two samples, where dascore divides by zero and gives NaN. `correlate` leaves the step out of its products, where dascore multiplies it in and divides it out again, so lags of float32 samples past about 1e17 are infinite where dascore's may not be.

Tests: `tests/rust_api/test_process.py::TestAsDascore::test_alike`; `tests/rust_api/test_process.py::TestAsDascore::test_windows_not_as_cut`; `tests/rust_api/test_process.py::TestAsDascore::test_magnitudes_of_odd_windows`; `tests/rust_api/test_process.py::TestAsDascore::test_windows_of_no_weight`.

### `correlate` may keep the lags to a largest one

dascore's `correlate` gives every lag of the records, twice their length. The Rust API does too unless `Correlate::max_lag` is set: then the lags within it on both sides of zero alone are computed and held. They are dascore's cut to them within rounding, not bit for bit, as the transforms are shorter by the lags left out: each lag is within the bound of the full correlation's ("Spectral analyses are within the FFT bound carried through them", below). A largest lag past the record gives every lag.

Tests: `tests/rust_api/test_process.py::TestLargestLag::test_dascores_cut`; `tests/rust_api/test_process.py::TestLargestLag::test_the_sums`.

### A trace that cannot be whitened is NaN alone

`Patch::whiten` gives dascore's samples, within rounding, where every trace holds finite numbers and is not zero throughout. A trace with a sample that is not finite is NaN in both. A trace whose transform overflows, as one of float32 samples of 1e36, is NaN, where dascore's may stay finite. A trace of zeros is NaN too, where dascore's is a spike of its first sample without a `smooth_size`; with a water level it stays zero, as dascore's. Without a `smooth_size` a frequency whose amplitude is exactly zero, as the zero frequency of whole numbers that sum to none, is given an amplitude of one in both, with the sign the transform's own rounding leaves, which may be the other one. With one, a frequency stays zero where the trace has no amplitude in the whole window about it: dascore divides zero by zero there, and the trace is NaN, or raises to one what its transform's rounding leaves. A `smooth_size` too small to span a frequency is refused (`Kind::Parameter`), where dascore's filter fails. Traces along falling labels are whitened as along rising ones, where dascore fails on them. A spectrum, which dascore whitens in place, is refused (`Error::NeedsDascore`).

Tests: `tests/rust_api/test_process.py::TestWhiten`; `tests/rust_api/test_process.py::TestAsDascore::test_alike`.

### An image of dispersion states its line, and may be of waves the other way

`Patch::dispersion_phase_shift` gives dascore's image, coordinates, history and id. Each value is within 1e-13 of the image's largest (at most 5.5e-14 measured), and within 5e-7 for float32 data (1e-7 measured), which dascore transforms in float32 and the engine in float64. It has more than dascore's:

- The attrs `line_length`, from the first trace to the last, or from the nearest to the source to the farthest where one is given, and `line_spacing`, the median step from one trace to the next along the line, both in metres. The image has no distances left to tell them by, and they bound the wavelengths it can hold: twice the spacing, and about the length. An image of one trace has no `line_spacing`, not even one that the patch's own attrs state.
- The attr `coherence`, true under `normalize`: each value then is how well the traces agree, from zero to one. Without it an image of samples without units has the same `data_units` and values of any size.
- `PhaseShift::direction`: `Direction::Decreasing` images waves that travel towards smaller distances, as dascore does of the distances negated, and `Direction::Both` is the mean of the two images. Both cost what one does. The history and the id name a direction only where it is not dascore's.

Its values are others where dascore's are made of rounding:

- A frequency that a trace does not hold counts as zero under `normalize`: one of a size below 16 float64 roundings of the sum of the trace's absolute samples. dascore counts one as zero where its transform gives exactly that, as it does of a constant trace of 400 samples; in one of 722 or 1500 it divides the rounding by its own size and stacks it as if it were a wave.
- The places are taken from the first trace, so a line that starts at 500 km has the image of the same line from zero. dascore turns the spectra by the distances as they are, which are many cycles, and its values there are off by up to 1e-10 (measured from 100 m/s and up to 50 Hz).

A place that is missing (NaN) or infinite, and a line without a coordinate, are refused (`Kind::Coord`); dascore's image of them is NaN throughout. Times that are not evenly sampled are refused (`Kind::Coord`). dascore transforms them as if every step were the first, or, where the first runs backwards, says that the frequencies are no array. Times given as plain numbers, of which dascore's division fails, are refused in the engine's words, but for a `lag_time` in seconds or without units, as correlations read from a file may have it; so are fewer than two (`Kind::Parameter`; dascore raises `IndexError`).

Tests: `tests/rust_api/test_process.py::TestDispersion`; `tests/rust_api/test_process.py::TestAsDascore::test_alike`; `crates/dasrust-core/src/kernels/phase_shift.rs`.

### Processing leaves some data and units to dascore

`Data` of times and text is refused (`Kind::Type`), and so are complex samples but by `dft`, `idft` and `istft`: dascore filters complex data too. A limit in units the units core leaves to pint, those of an offset or a logarithm such as `°C` and `dB`, is refused as `Error::NeedsDascore`, and so are the methods that change the units of data in them, such as `integrate` and `dft`.

Tests: `crates/dasrust/src/process/filter.rs`, `what_is_not_filtered_is_refused`; `tests/rust_api/test_process.py::TestAsDascore::test_alike`.

## Errors and warnings

### Incidental exceptions match by class of failure

Where dascore fails through Python or numpy rather than on purpose, dasrust fails the same way but not in the same words. An `AssertionError`, `TypeError`, `OverflowError`, `ZeroDivisionError` or `MemoryError` (numpy's ufunc refusals are `TypeError`s, its refused allocations `MemoryError`s) is raised as that builtin class with dasrust's own message. numpy's `RuntimeWarning`s (overflow in scalar arithmetic, all-NaN slices) are not issued. A pydantic `ValidationError` holds dascore's error under dascore's title but shows none of the constructor's input. The boundary comparator counts these differences in its ledger instead of failing on them; dascore's own exceptions and warnings still match exactly.

Test: `tests/core/test_deviations.py::TestIncidental`.

### Integer overflow raises

numpy wraps integer arithmetic past its type, silently on arrays and with a RuntimeWarning on scalars, and dascore computes on the wrapped values. dasrust raises OverflowError instead ("add overflows int8; convert the coordinate, with its units, to int64 first"; `coord.update(data=coord.data.astype("int64"))` keeps the units, where an array given to `update_coords` has none) wherever it computes on numbers as numpy would: a coordinate's start, stop and step, the spacings it infers its grid from (`np.diff` of its labels), its labels shifted by `update`, relative selections, and durations scaled by floats past int64 (which numpy makes NaT). Times added, subtracted or multiplied by integers past int64 raise numpy's own OverflowError ("Overflow in datetime64 + timedelta64 addition") in both. The boundary comparator counts such a refusal in its ledger and does not compare it with dascore's wrapped result.

Test: `tests/core/test_deviations.py::TestIntegerOverflow`.

### A native read's warnings come from the caller's line, and repeat

A file a kernel reads gives the warnings dascore's reader would, with their class and text, at the first line outside dascore and dasrust. dascore gives some of them from a line of its own, as the one of a SEG-Y file with no valid date, so a filter on dascore's module catches them there and not here; one on the text catches both.

They are held under `catch_warnings` while the file is read and given afterwards, and each change to the filters makes Python forget what it has shown, so under the default filter a repeat that dascore would hold back is shown again: three rounds of a scan, a read and a spool load of one undated SEG-Y file give its warning 12 times, dascore 4 times. Catching them without changing the filters (at `warnings._showwarnmsg`) is not safe across threads or under a `catch_warnings` nested in the held call. Under "always", "error" and "ignore" they agree.

Tests: `tests/io/test_segy.py::TestWarnings` (`test_where`, `test_snap_where`, `test_repeats`).

### A read of a file failing in two patches names the first patch's error

dascore's read of a file decodes the patches it is asked for in one pass, in file order, and raises at the first record it cannot decode. dasrust's kernel reads them one patch at a time, and where a patch fails asks dascore's reader for that patch alone, which raises at that patch's record. Where two patches each hold a record that cannot be decoded, the read raises the same class and message in both, of a record of a different source: a MiniSEED file of two sources' records in turn, the second source's first record in the file undecodable and a later one of the first source, raises at the second source's record in dascore (`FDSN:XX_S1_00_H_S_F: Impossible Steim2 dnib=00 for nibble=10`) and at the first source's in dasrust (`XX_S0`). A file failing in one patch, and a spool's patch read alone, raise alike. Handing dascore every patch the read asked for, on a kernel's error, would raise where it does, for every kernel.

Test: `tests/io/test_mseed.py::TestErrors::test_named_record`.

### A call dascore fails inside numpy or Python is answered or refused dasrust's way

Some calls fail in dascore inside a Python or numpy operation on a value dascore does not check, with an error of another class than dasrust's; the comparator's incidental tier, which matches by class, does not cover them. dasrust answers them or refuses them with its own refusal:

- text labels with text cell edges, a limit cleared (`cm.update(x_min=None)`): TypeError subtracting numpy strings in dascore; dasrust returns the manager;
- a dimension given anew beside its limit (`get_coord_manager({"time": t}, dims=("time",)).update(time=("time", np.arange(3)), time_min=2)`): AttributeError ("'numpy.ndarray' object has no attribute 'update'") in dascore; dasrust returns the manager; and text edges given beside a limit: the same AttributeError there, CoordError ("String coordinates do not support limit updates.") here;
- the patches or contents of a spool whose `time` is durations, of which a range keeps none (`select(time=(a, b))` past them all, whose `len` is 0), and its `len` after a slice or a second range: TypeError ("float() argument must be a string or a real number, not 'datetime.timedelta'"), or TimeOverflowError for bounds of text, in dascore; dasrust lists none, as both libraries do for numbers and datetimes;
- explicit windows on a spool of which a range keeps no patch (`select(x=(50, 60)).select(x=[[1, 3]])`): KeyError ("'x_min'") in dascore as the pieces are counted; dasrust has no pieces;
- a spool of a text `distance` to xarray: ValueError ("could not convert string to float: 'c000'") in dascore; PatchConversionError here, its refusal of labels no row states a step for;
- a chunk by data size beside a text dimension (`chunk(time=1 * MB)`): TypeError ("operation 'sub' not supported for dtype 'str' with dtype 'str'") in dascore; ChunkError here ("the sample count of another dimension cannot be determined from its envelope");
- a cut of patches whose dimensions all hold text (`cut(channel=[[None, None]])`): ValueError ("min() iterable argument is empty") in dascore; ParameterError here, which says that a cut joins patches along dimensions of numbers or times;
- a lazy recipe of negative shapes: ValueError ("length should not be negative", from Python's `slice.indices` inside the recipe) in dascore; ParameterError ("A lazy array cannot have shape (-5, -4).") here, the words of dascore's own validation, which dasrust runs first.

Failing as dascore does would mean failing inside dasrust's own code where it has no such operation.

Tests: `tests/core/test_deviations.py::TestInternalRefusals`, `tests/core/test_spool_positions.py::TestEmptied::test_durations`, `tests/test_kernel_corners.py::TestLazyRefusals::test_negative_shapes`.

## Spool selection

### Times stay times beside numbers of the same name

Where some patches of a spool hold a coordinate as numbers and others hold it as times, and a pattern keeps only those of times (`select(tag=re.compile("b"))`), dascore's contents after a relative or sample selection give its ends as integers of nanoseconds (1704067201000000000). dasrust gives them as times, as both do before that selection.

Test: `tests/core/test_deviations.py::TestSpoolSelection::test_times_stay_times_beside_numbers`.

### A plan row's sample range at an integer dtype's edge restates

A sample range on a plan's rows is restated as values on the row's untrimmed coordinate. Where that coordinate's last label is its dtype's largest, dascore rebuilds it with a stop one step past, which wraps, and raises `CoordError` ("Sign of step must match sign of stop - start"); dasrust rebuilds it without the overflow and selects the samples.

Test: `tests/core/test_deviations.py::TestPlanSamples`.

### Positions are of the rows a selection keeps

A value range after a sample range, or one landing in a hole between a coordinate's runs, drops rows the candidates keep, and both libraries' `len` and iteration leave them out. So does a range in units over rows holding its coordinate without units, which dascore counts as the next entry says. dascore 1.0.0b1's slices, integer arrays, boolean masks and `split` still count the dropped rows, taking positions from its index's candidates (`PatchCatalog.ordered_rows`): of patches A, B and C with B dropped, `s[1:2]` and `s[[1]]` hold none, `split(size=1)` gives an empty spool between A and C, and a mask of two raises IndexError (DASDAE/dascore#1832). dasrust's positions are of the rows `len` counts (decided 2026-12-19), so `s[1:2]` and `s[[1]]` hold C.

A slice or `split` window also holds the dropped rows dascore's same window over its candidates holds, in the candidates' order. They replay to nothing, so where dascore's windows agree with its iteration, as `s[:]`, `split(count=1)`, `unselect` and windows of those do, dasrust's hold the same patches and the same contents. A window of no kept rows lists none where dascore's holds dropped rows and raises where dascore's holds none; one past the kept rows, where dascore's holds kept rows only, holds a dropped row and lists none, as its positions say.

Tests: `tests/core/test_deviations.py::TestSpoolSelection::test_positions_follow_the_selection`, `tests/core/test_spool_positions.py`.

### A range in units counts rows without units by their samples

A range in units keeps the candidates that hold its coordinate without units, and the replay compares their numbers with the range's. Where no row holds a coordinate in runs, dascore 1.0.0b1 counts those candidates until the spool is first read, as its count (`PatchCatalog.__len__`) replays only after a sample range, for runs, or for a range that may hold no sample; with runs anywhere in the base, it counts the kept rows from the start. Of patches A, B and C without units, `x` from 0, 20 and 25, `x=(20 * m, 29 * m)` drops A, and dascore counts 3, then 2; its suite pins that refinement (`tests/test_io/test_index/test_bounded.py::TestBoundedMetadata::test_unitless_quantity_filter`). dasrust replays to count, so `len` is 2 before and after reading (decided 2026-12-19).

Positions follow each count. dascore's `s[0:1]` holds none, `s[[1]]` holds B, `split(size=1)` gives an empty spool before B and C, a mask of two raises ParameterError and one of three holds B and C. dasrust's `s[0:1]` holds B, `s[[1]]` holds C, `split(size=1)` gives B and C, a mask of two holds them and one of three raises ParameterError.

Tests: `tests/core/test_deviations.py::TestSpoolSelection::test_a_range_in_units_drops_rows_without_units`.

## Spools

### A shared grid and an outer join are left to dascore

dascore after 1.0.0b1 puts patches on one grid with `Spool.snap_coords("time", shared=True)` (DASDAE/dascore#1880), and joins patches of different ranges, padded, with `Spool.concatenate(node=None, join="outer")` (DASDAE/dascore#1891). dasrust 0.0.2 has neither, and refuses both with a NotImplementedError that gives the way through dascore: `dasrust.spool(list(dascore.spool(list(spool)).snap_coords("time", shared=True)))`. The Rust API has neither.

Test: `tests/core/test_deviations.py::TestLeftToDascore::test_shared_grid_and_outer_join`.

### Re-planned members load as the plain path loads them

A member window on a duration coordinate with units selects as a quantity in seconds in dascore's plans, which shows in the ids of a re-plan along durations (a chunk of a concatenation); dasrust selects it as a duration, so the outputs' data ids differ while their contents and data agree. The spool chains leave out re-plans along durations of a plan stating its units, a concatenation or a chunk by a quantity (`_plan_accident`).

Test: `tests/core/test_deviations.py::TestPlanAccidents::test_duration_window_with_units`. dascore issue: DASDAE/dascore#1640 (the first).

### A fill of a fill loads

dascore's `Spool.fill_gaps` of a spool `fill_gaps` already made (`spool.fill_gaps(time=0.5).fill_gaps("time")`) plans the second fill over the first's outputs but loads them through the first fill's parent, which knows no `plan://` path, so every patch raises (`ValueError: Unsupported filesystem: 'plan'` in memory, `UnknownFiberFormatError` for a directory). dasrust's loads them through the first fill, so the second fill joins its outputs as it would join any patches. Following dascore would mean breaking a load that works.

Test: `tests/core/test_deviations.py::TestPlanAccidents::test_fill_of_a_fill`.

### A view of a fill over times of several kinds loads

A fill of a spool holding times of several kinds (a union of patches timed in numbers and in durations, say) plans each kind apart, in both. A view trimming one of its outputs (`select(time=...)`) loads, in dascore, only the members within half a step of the view, finding that step in a column of the fill's members that holds the other kind's durations too, which raises `TypeError: bad operand type for abs(): 'NaTType'`. dasrust reads each member's own step and loads the view. The spool chains leave out fills of such spools (`_fill_accident`).

Test: `tests/core/test_deviations.py::TestPlanAccidents::test_fill_over_kinds`.

### Positions counted on a filled spool cut it once

A selection by samples of a filled spool, and then windows, loses samples in dascore, which cuts by the positions twice: `fill_gaps(x=None, fill_value=-1).select(x=(1, -1), samples=True)` of a patch of eight samples holds six, and its `cut(x=[[0, 9]])` or `select(x=[[0, 9]])` four. dasrust's hold the six.

Test: `tests/core/test_deviations.py::TestPlanAccidents::test_windows_after_positions_of_a_fill`.

### Explicit windows' pieces are planned once

dascore's `select` with explicit windows plans its pieces whenever they are first asked for after the source catalog changed, and anew for each view of them (a selection, a sort, a position): a spool of a directory updated after the `select` shows pieces of the new files too, and each view's `source_path` names a plan of its own. dasrust plans the pieces as `select` is called, as it plans a fill, keeping any failure until they are first asked for: an update after the `select` is not seen, and views share the pieces' plan. Following dascore would mean a plan source that re-plans on every change of its parent, which dasrust's plans have nowhere else.

Test: `tests/core/test_deviations.py::TestPlanAccidents::test_pieces_planned_once`. The spool chains leave out views of pieces (`_windows_accident`).

### Plans over explicit windows' pieces use their rows' runs and sizes

dascore's pieces keep neither the runs nor the private data sizes of the rows they were cut from, so a plan (chunk, concatenate, fill) or a gap or coverage report over them works from what it reads anew: it reads the labels of a coordinate with holes or no step from the pieces' sources (warning, for files, that planning read them), numbers the windows falling in a hole before leaving them out, finds no sampling interval for a chunk by data size where a patch states no step (`ChunkError`, though a chunk of the patches themselves plans), and states no size for an output of one whole piece. dasrust plans over pieces as over any other plan's outputs, from the runs and sizes of the rows they were cut from. The spool chains leave out plans and reports over pieces, or over a plan of them, along a coordinate with holes, or with no step in a directory, and chunks by data size (`_windows_accident`); they compare the rest. `tests/core/test_explicit_windows.py` compares chunks over pieces of gridded patches. For the same reason dascore's contents of a range on another coordinate of the pieces, one of two runs, end at the range's end where dasrust's end at the last label in it.

Test: `tests/core/test_deviations.py::TestPlanAccidents::test_size_chunk_of_pieces`.

### Windows on a coordinate off the dimensions state its units and step

Windows on a rider (`select(lat=[[3, 5]])`, a coordinate riding `distance`) cut the dimension it rides, in both. dascore's contents of the pieces then leave out the rider's `_units` column, and its `_step` column where no piece states a step, and place its envelope after every other column; dasrust's state both, in the coordinate's place, as its other views do. Later views differ the same way: a selection cutting the dimension keeps the rider's envelope in dascore's contents, where dasrust states it unknown, and a chunk refusing to join pieces names the rider's `_min` where dasrust may name its `_step`. Where the dimension has no step, dasrust's contents give the ends the windows on the rider leave of it, and dascore's its ends before them. The pieces, their data and coordinates agree.

Test: `tests/core/test_deviations.py::TestPlanAccidents::test_windows_on_a_rider`.

### A split by a group named as cut's labels types it as cut does

`expand_by` of a label group named `window`, `annotation` or `feature_id` stamps its values under the names `cut` stamps, and dasrust types those as cut's labels when a patch loads and in the contents: a fractional value loads as a whole number, and a text or fractional value (an integer one for `feature_id`) fails building the contents, where dascore keeps each value as the group holds it. Telling the two apart needs each stamp's provenance carried through plans, loads and pickles, and a group so named is unlikely in an inventory.

Test: `tests/core/test_deviations.py::TestCutLabelNames`.

### A live plan whose index file is replaced refuses to list its patches

A plan of uncut members reads its merges' riders from the index when its patches are listed. If the index file is overwritten after the plan is made, dasrust raises `InvalidIndexError` there, where dascore loads from the rows it planned with. Keeping the planned rows' columns instead would grow each member's record, against the member-memory budget (`docs/plan.md` Measures), for a case dascore's suite doesn't reach: DAS files are written once, and an index replaced under a live plan is rarer still. Not pinned by a test.

### A re-chunked selection converts to xarray

`spool_to_xarray` of a chunk along its dimension made after a sample or relative selection, or of a sample selection of a chunk that snapped its members, builds the tree where dascore refuses with PatchConversionError: dascore re-plans the chunk from its source rows and would lose the selection, while dasrust's tree is made from the outputs its `chunk` merges. Each segment holds the values and coordinates loading the chunk gives, in both libraries (lead, H2; checked for memory and DASDAE spools, on and off the dimension, whole and windowed, relative, and snapped).

Swapped: `tests/test_xarray/test_xr_spool.py::TestTreeMatchesChunk::test_rechunked_sample_selection_refused`, `::test_rechunked_relative_selection_refused`, `::test_selection_of_a_snapped_chunk_refused`.

### A merged output of loaded members is one dask block

In `spool_to_xarray`, an output merged from members loaded as patches (a memory spool's) is one dask block, where dascore's is a block per member, and an output with a trimmed or unit-converted member states the data id its merge gives, where dascore's rows know none and state none. A selection still reads only what it names. To fix if a user meets it (lead, H2).

Tests: `tests/core/test_xarray_and_indexer.py::TestSpoolToXarray::test_memory` (strict xfail); swapped `TestToXarrayBlockSize::test_a_member_the_index_cannot_window_stays_whole`, `TestTreeMatchesChunk::test_trimmed_member_off_grid`.

### A chunk plan's outputs hold dascore's public columns

`Spool.chunk_plan(...).outputs` states the envelope and step along the dimension, the columns each output carries (as objects, a missing value null) and `output_id`, as dascore's do. dascore's also hold its relation's private columns (`_{dim}_def_key`, `_{dim}_grid`, `_{dim}_coord_dtype`, `_{dim}_units`, `_dtype`, `_{dim}_stretch`), its catalog's internals, which dasrust's relation does not hold in that form. The members hold dascore's columns but `_{dim}_source_envelope`, which dascore states for a member cut from its row's runs (CP1).

Test: `tests/core/test_chunk_plan.py::TestEdges::test_public_columns`.

### A rider a drop removed leaves nothing in the contents

Patches merged with `conflict="drop"` whose rider differs (two time halves of the example patch, `lat` on `distance` of other values in each) hold no `lat` in either. dascore's contents of them keep `lat_step`, the first patch's step, or, where the riders differ only between equal ends, `lat_min` and `lat_max`, as attributes: loading such a patch warns that they collide with the contents' columns. So the contents describe a coordinate no patch holds. dasrust's state no `lat` column.

Test: `tests/core/test_deviations.py::TestPlanContents::test_a_dropped_rider_leaves_nothing`.

### A cut that reaches a patch's first run leaves out its other runs

A cut (`Spool.cut`) parts patches where a dimension has a hole, as channels 0 to 2 and 10 to 12 with a step of 1 do. Where its windows reach only the first of two runs (`cut(channel=[[0, 2]])`), dascore's patches still hold all six channels, though the contents state 0 to 2, unless the cut joins its pieces along that dimension first, as it does where the patches start in more places there than along any other. dasrust's patches hold the three channels the window asks for.

Test: `tests/core/test_deviations.py::TestPlanAccidents::test_a_cut_of_a_first_run`.

### Every output of a chunk along float labels keeps its grid

A chunk along a dimension of evenly spaced floats states each output's own part of the grid, which tells labels that differ in their last digits. Where one output has no step, dascore's others lose theirs, and a later plan compares them by their ends and step alone. So whether it joins two patches may depend on a third one: with it `chunk(channel=None).chunk(time=None)` joins them in dascore, and without it not. dasrust's outputs keep their grids, and those two stay apart in both cases. The generated cases of `tests/core/cut_cases.py` make no second plan after such a chunk.

Test: `tests/core/test_deviations.py::TestPlanAccidents::test_a_chunk_beside_an_output_of_no_step`.

### A range of one sample of a selected stretch keeps it

A selection on a second coordinate can leave a stretch of a patch (`select(quality=(1, 1))`). Where the step is no whole number of nanoseconds, as at 300 Hz, dascore counts the stretch's labels from its own first one, but by the rounding of the patch's first, so that some lie a nanosecond off. A range of one sample of the merged stretch (`chunk(time=None).select(time=(t, t))`) is then taken for empty when it is planned again, by `chunk` or `cut`, at every third label. dasrust finds each.

Test: `tests/core/test_deviations.py::TestPlanAccidents::test_one_sample_of_what_a_flag_kept`.

### A cut of thinned samples ends at the samples it holds

A selection on a second coordinate can leave every third sample of a patch (`select(flag=(0, 0))`). Merged and then cut (`chunk(distance=None).cut(distance=[[5, 19]])`), such samples at 6, 9, … 18 m state the window's ends in dascore's contents, 5 to 19 m, though the patch holds no sample there. Where the cut joins patches, dascore spreads labels that are no whole numbers between those ends too: 5, 8.5, 12, 15.5, 19 m. dasrust's contents state the first and the last sample held, and its labels stay as they are.

Test: `tests/core/test_deviations.py::TestPlanContents::test_a_cut_of_thinned_samples`.

### A duration attr the merged patches keep is in their contents

Patches sharing an attr of a duration (`span=np.timedelta64(1, "s")`) merge with it in both, and a spool of them states it in its contents; dascore's contents of the chunked spool leave its column out, so a `select(span=...)` there is refused as naming no attribute. dasrust's contents state it, as they do before the chunk.

Test: `tests/core/test_deviations.py::TestPlanContents::test_a_shared_duration_attr_is_stated`.

### A member made from its index row does not repeat a dropped value's warning

A file's read warns each time it drops a value stated in units its reader cannot convert (`convert_attr_units`: PRODML's pulse width and rate, gauge length and laser wavelength, and the values GDR, Neubrex and Silixa convert). A spool's member of a native format is made from its index row once its run's first member was read from its file and matched (DASDAE, hive folders and rows the index states incompletely excepted), and a row cannot tell a value never stated from one dropped, so such a member says nothing where dascore's read of it warns again; the update said it once, when it indexed the file. A run whose first member's read warned reads every member from its file, warning each time (decided 2026-11-27).

Test: `tests/io/test_rows.py::TestDroppedValueSaidOnce`.

### A member made from its index row describes its file as indexed

A member made from its index row (as above) states what the index read from its file, where dascore's read opens the file each time. Only the stat tells a changed file, as for every lazy read (DAS files are written once; decided 2026-11-24): a file rewritten in place keeping its size, its mtime set back, hands out what its row states until an update reads it again. A same-size rewrite can leave the modification time unchanged. An index or a lazy patch may then describe the old file while reading the new samples. Load the patch before rewriting its file. A fresh `read` sees the rewrite; `update()` needs a change in size or modification time (#124, #38).

After a directory moves with its index, `get_contents()` still lists ids made from the old paths, also after `update()`; the patches have the new ones. Building the index again brings them together (#94).

Test: `tests/io/test_rows.py::TestRewrittenInPlace`.

### A stream of live data

dascore has no counterpart of `dasrust.stream` (`docs/streaming.md`). What it hands out is what `chunk(time=None)` and `chunk(time=..., overlap=...)` make of the packets, but for this: windows start at whole multiples of `time - overlap`, where `chunk` starts them at the first sample of each stretch; where a clock jitters, a window holds the samples whose own times lie in it, and `chunk` goes by the even grid that it puts them on; and attrs come out as the reader of the Arrow format gives them, a numpy number as a plain one and a quantity as its text, those of a subclass as `PatchAttrs`.

Test: `tests/test_stream.py`.

## Lazy arrays

### A file changed since its metadata were read refuses the read

A stored source states the `(mtime_ns, size_bytes)` its metadata were read under. When the file no longer has them, dasrust's `LazyArray` raises `PatchError`, saying the file changed after the patch was read from it, where dascore's reads the file as it is now (but a miniSEED file that has only grown is read, where it still holds the patch by the kernel's key; falling back from stored offsets to the reader). The patch no longer describes the file, so reading it again is the caller's call. A spool's member falls back as dascore's does. Building an xarray tree does not measure the files first, as dascore's `spool_to_xarray` does to refuse a changed one with PatchConversionError: DAS files are written once, and the read refuses one that changed (lead, H2; swapped `TestToXarrayReadArray::test_a_changed_local_file_is_refused` and its four siblings).

Tests: `tests/lazy/test_deviations.py::TestChangedFile::test_refused_where_dascore_reads_it_again`; a DASDAE row, now that dascore's reader states its offsets, `tests/lazy/test_fill.py::TestOffsets::test_rewritten_dasdae_file_is_refused`.

### A spool's rows read their data when asked

On the engine's read path, a spool's row is a patch whose data are a lazy array, read when its data are asked for. dascore's spool reads each row's data as it hands the patch out, unless it reads lazily (`set_backend("lazy")`), so a file whose stored data the coordinates do not shape (an H5Simple file whose `dims` attr names them the other way round) raises `InvalidFiberIOError` at `list(spool)` in dascore and at `patch.data` or printing the patch in dasrust, with the message dascore gives when it reads lazily. Fresh reads under a foreign lazy backend use dascore's lazy array and its read timing.

Test: `tests/lazy/test_deviations.py::TestRowsReadLazily`.

### An engine lazy array computes when an operation asks

A patch already holding the engine's lazy array keeps that array when `Patch.set_backend("lazy")` or `"lazy[X]"` selects a backend computing elsewhere. An operation that computes data (`abs`, `pass_filter`, `mean`) reads it and gives a patch in memory of the backend computed on, where dascore's own lazy array records the step or refuses an unsupported operation with `LazyOperationError` unless `numpy_fallback` allows the read. A spool of these existing patches also reads them for `stack` and a fill across a gap; windows stay lazy; a fill with no gap keeps the engine lazy-array object but reads its cache. Its `data` returns the values, read once, while the engine's lazy array stays in `_data`. This includes engine arrays made from memory. Printing a patch a spool of no backend hands out, or one taken from it, reads its array as `data` does, since dascore's patch of the same row holds the values it prints, and later operations find it read as after `data`. Fresh file reads from a spool set to `"lazy"` or `"lazy[X]"` for X other than dasrust instead hold dascore's own lazy array: processing records steps and loading hands each supported run to X's `run_chain`.

A patch already holding a `lazy[dasrust]` engine chain, set to a lazy backend computing elsewhere (`"lazy"`, `"lazy[jax]"`), runs its chain then and is a patch in memory of the backend computed on, where dascore's lazy patch keeps its pending steps: the engine's lazy-array conversion holds stored windows, not its chained steps. Setting a file spool's backend before reading its patches does not use this conversion.

Tests: existing engine arrays, `tests/lazy/test_deviations.py::TestLazyBackend`, `tests/lazy/test_patch.py::TestPatch::test_lazy_backend_keeps_it`; existing chains, `tests/test_default_backend.py::TestLazyDasrust::test_a_chain_set_to_another_lazy_backend_runs`; fresh file reads, `tests/lazy/test_run_chain.py`.

### A lazy array fills once and holds its array read-only

`np.asarray` of dasrust's `LazyArray` reads the recipe once and returns the same read-only array every time after, where dascore's reads again on every call and returns a new writable array. A patch's data are read-only in dascore already.

Test: `tests/lazy/test_deviations.py::TestCache::test_filled_array_is_held_read_only`.

### A text recipe of no width reads as numpy allocates it

A recipe of a zero-width text dtype (`U0`) loads as the `U1` array numpy allocates for it in dasrust, as it did in dascore before the registered backends. dascore's lazy load now checks the array its backend read against the recipe's dtype, and refuses its own NumPy read with `PatchError` ("read an array of ... dtype <U1 where the stored one has ... <U0").

Test: `tests/lazy/test_deviations.py::TestZeroWidthText`.

### A lazy array pickles as its array

dascore's `LazyArray` pickles, and is deep-copied, unread, and reads its file when the copy is asked for data. dasrust's reads its recipe once and pickles the array it holds, which unpickles as a filled `LazyArray`: the patches a dasrust spool hands out are unread where dascore's hold their data, so theirs too stand without the file. Such a patch then states the backend it computes on, `dasrust` for `lazy[dasrust]`. A spool set to `"lazy"` hands out dascore's array, which pickles as in dascore.

Test: `tests/lazy/test_deviations.py::TestPickling::test_pickles_what_dascore_leaves_in_the_file`.

### A spool written as pickle holds its patches

`write(spool, path, "pickle")` of a spool of files writes, in dascore, where the files are, so the pickle cannot be read once they are gone. dasrust writes the patches with their data. (`pickle.dumps(spool)` keeps the paths, as dascore's does.)

Test: `tests/core/test_pickled_spools.py`.

### dasrust's lazy array is described unread without its pending count

A patch holding dasrust's lazy array unread, where dascore's patch holds dascore's lazy array (built from a recipe or a source, or set to `lazy`), prints `not read yet` where dascore's prints `not read yet; N operations pending`. dascore states the count only for an array whose namespace names its lazy backend (`dascore.utils._display.lazy_to_text`, through `backend_name`). dasrust's array names numpy's namespace, because its kernels are looked up under that name, and it holds no chain: windows, transposes and squeezes compose on its recipe. So where dascore's states one operation pending after a `select`, dasrust's has none to state. The rest of the text is dascore's, and neither reads anything.

Tests: `tests/lazy/test_deviations.py::TestPendingCount`, `tests/lazy/test_patch.py::TestUnread::test_repr_reads_nothing`, `tests/test_default_backend.py::TestDisplay::test_built_lazily`.

### A merge whose index rows an update replaced refuses the read

A chunk's output merged from one index's rows holds, for each member, only its row of that index, and its fill reads the rows its window touches. A row an update took away since (its file removed, or changed and indexed again under a new row) makes the fill raise `PatchError`, saying the index no longer holds it, where dascore's merge, holding each member's path, reads the file as it is then (and fails as its reader fails on a file that is gone). A file rewritten without an update reads its new samples in both, by its row. A file an update recorded as moved keeps its row, so the member reads it where it now is, where dascore's reads whatever is at the old path.

Test: `tests/lazy/test_rows.py::TestRowsChanged`.

## Spool index

### `PatchCatalog` builds dascore's patches

dascore's `PatchCatalog` (`dascore.io._index.catalog`), which dasrust does not implement, hands out dascore's patches, read by dascore's readers, so `isinstance(patch, dasrust.Patch)` is false for them; dasrust's spool over the same files hands out dasrust's (decided 2026-11-26).

Test: `tests/core/test_xarray_and_indexer.py::TestLogged::test_patch_catalog_builds_dascores_patches`.

### The walk reports what dascore's walk raises or stops on

An update walks the directory as dascore's indexer does, and skips what it cannot read with dascore's report: a warning, a `ScanError` (its cause the OS error) or nothing, as `on_error` says. Four things that dascore raises or stops on, or passes over without a word, are reported the same way instead, before the index changes, so one bad entry no longer stops the update of an archive:

- a symlink loop (a directory link to one of its own ancestors, or a link resolving to itself): "Symlink loop; skipping <path>", where dascore follows the loop 40 levels deep and raises `OSError` (`ELOOP`);
- a name that is not UTF-8, which an index cannot store: "Name is not valid UTF-8; skipping <path>", where dascore walks it and raises `UnicodeEncodeError` when writing the path;
- a file in a directory without search permission: "Permission denied; skipping <path>", where dascore raises `PermissionError` from its walk on Python 3.13, and says nothing on 3.14;
- a link resolving through a file (`ENOTDIR`): skipped as a dangling link is, where dascore's walk stops at it and indexes nothing more of the folder holding it; and a subdirectory vanishing while the walk runs: skipped, as a vanishing file is, where dascore raises `FileNotFoundError`.

Test: `tests/core/test_deviations.py::TestWalk`.

### An update gives its native files' warnings first

In a directory update, the warnings of the files a kernel reads, which it holds, are given before those of the files dascore's scan reads in the same pass, where dascore gives each file's in walk order. Giving them in walk order would split dascore's one scan of those files into runs between the native ones, which changes how it counts missing optional dependencies and when it converts its summaries.

Test: `tests/io/test_segy.py::TestWarnings::test_update_order`.

### An update's native warnings come at the next engine call

The warnings dasrust's engine raises while it indexes a file natively, such as a coordinate of more segments than `dascore.config.max_index_runs`, are held by the engine and issued at the next call into it, not during the update as dascore issues them. The messages, their categories and their order are dascore's, at one thread or many; only a `catch_warnings` block around the update alone misses them.

Test: `tests/core/test_deviations.py::TestUpdateWarnings`.

### An update counts a missing dependency's files a batch at a time

An update scans and writes its changed sources 500 at a time, as dascore's does, but scans each batch's files that no kernel reads in a scan of their own, where dascore's one scan spans the update. The files a reader's missing optional dependency skips are therefore counted per batch: an update of 600 files needing it, and nothing else, raises `MissingOptionalDependencyError` counting "hf1_missing (500 files)", the first batch's, where dascore's counts 600; where the update finds a patch, it warns once for each batch holding such files, where dascore warns once: those 600 and a DASDAE file walked among the first batch's give "hf1_missing (499 files)" and "hf1_missing (101 files)", where dascore gives "hf1_missing (600 files)". Raised as an error, the warning stops the update at the first batch whose own scan by dascore met both a patch and such a file, keeping only the batches before it, where dascore raises once, at the end of the update's scan, after writing every batch but the last: a DASDAE file, then 600 files needing it, read through dascore (native readers off), keep 500 rows in dascore and none in dasrust, and the next update of the DASDAE file's folder walks the whole directory in dascore (601 rows, warning that it ignores the paths) and that folder alone in dasrust (1 row). Updates of 500 sources or fewer agree. Counting across batches would mean rebuilding dascore's message from the counts in each batch's.

Test: `tests/core/test_deviations.py::TestMissingDependencyCounts`.

### Native scan progress advances between batches

An update's scan bar counts every source, including native readers, across the whole update. Native scans report completion between pooled batches of at most 128 sources, where dascore advances its bar after each source. Creating and updating the Python display and dividing native work into batches add some cost: enabling standard progress added about 1–6 ms per update in local stand-ins of 400 DASDAE or 194 chunked PRODML files. `progress=None`, `progress=False` and debug mode retain bulk native scanning without that reporting work. A callback from each native worker into Python would add synchronization to every file; batching keeps that boundary outside the parallel scan.

Tests: `tests/core/test_scan_progress.py::TestScanProgress::test_custom_bar`, `::test_output`, `::test_large_update`.

### A scan that raises stops its bar

dascore 1.0.0b1's scan leaves its tracker suspended in the frame that raises, so the progress bar it drew runs on until the error's frames are collected, and where that is at the interpreter's exit, the exit can hang (DASDAE/dascore#1836). dasrust's `scan` and `scan_to_df`, which run dascore's, clear that frame before the error reaches the caller, which closes the tracker and stops the bar, a caller's own running one included; a debugger finds the frame without its locals. The error raised is dascore's; one of drawing the bar a last time, as where its output cannot encode it, is reported as ignored, as dascore's is when the bar is collected. `Spool.update` closes a bar of its own. The scans dasrust hands on unchanged, `scan_payloads` and those of `dasrust.io`, are dascore's, bar included. After 1.0.0b1 dascore's stops its bar too.

Test: `tests/core/test_scan_progress.py::TestScanRaises`.

### An index another version rebuilt while open is refused

Both rebuild an index of an older version in the same file, in one write transaction that checks the version again first, keeping the first patch row the old index never handed out, so a connection open on the file reads the rebuilt index. dasrust also checks the version inside each read and write transaction and refuses an index another version rebuilt since it opened it (`InvalidIndexError`: "The index ... was rebuilt as index version 3 by another version of dasrust while this one (index version 2) had it open; open the spool again."), so a row a view of the old index holds names no patch of the new one. dascore checks the version only when it opens the index, and goes on reading and writing the rebuilt one.

Tests: `tests/core/test_concurrency.py::TestOpenAfterUpgrade`.

### An older index that cannot be written is as none

An older index is built again; a newer one is refused, as in dascore (`InvalidIndexError`: "Spool index version 11 was written by a newer dasrust, which this version (index version 10) cannot read. Upgrade dasrust, or give this version its own index."). In a folder that cannot be written, where dascore raises `sqlite3.OperationalError`, an older one is as none: the index is kept where that of a folder without one is, in dascore's index map, until the folder holds one this version reads.

Tests: `tests/rust_api/test_index.py::TestSchema`, `tests/core/test_spool_corners.py::TestIndexRefusals`.

### Two Windows paths are taken otherwise

On Windows, dasrust gives a file the ids dascore gives it and takes the paths dascore takes, but for two:

- A file whose whole path passes 260 characters, reached by a shorter one (a junction, a `subst` drive) where Windows' long paths are off: Python's `Path.resolve()` leaves the prefix `\\?\` on that path and the engine takes it off, so its `origin_id` and `data_id` differ.
- `update(paths=["C:a.h5"])`, a path relative to a drive's current folder: dascore joins it to a spool's folder on that drive; dasrust refuses it as outside the folder (`ValueError`). `"a.h5"` names the file in both.

Test: `tests/core/test_update_batches.py::TestPaths::test_a_path_relative_to_its_drive`; none pins the first, which needs that setting.

### An update of an index it cannot write names the index

dascore's update of an index it cannot write, the file or its folder read-only, raises SQLite's own `sqlite3.OperationalError`, "attempt to write a readonly database". dasrust's Python and the Rust API raise `InvalidIndexError` (`Kind::InvalidIndex`), as they raise each failure of SQLite's, and name the index before SQLite's reason: "Cannot write the index /data/.dasrust_index.sqlite3: attempt to write a readonly database". SQLite's other refusals of a write (a file it cannot open for writing, a full disk, an I/O error, permission denied) name the index the same way. An update that finds no file changed writes nothing and succeeds on an index it cannot write. `update(retry_unreadable=True)` raises there, as in dascore, where files gave no patch, since it reads them again.

Tests: `tests/core/test_deviations.py::TestIndexWrites::test_an_index_that_cannot_be_written_is_named`, `tests/rust_api/test_index.py::TestOpen::test_a_read_only_archive` and `::test_a_read_only_archive_unchanged`, and `crates/dasrust/tests/index.rs::a_read_only_archive_opens_as_its_index_stands`.

### A file whose mtime passes 2262 is left out

A file whose mtime passes the last nanosecond an int64 counts (2262-04-11, `os.utime(path, ns=(2**63 + 3_600_000_000_000,) * 2)`) makes dascore's update raise OverflowError ("Python int too large to convert to SQLite INTEGER") partway, with what it wrote before kept. dasrust's walk leaves the file out, without a warning, and indexes the rest.

Test: `tests/core/test_deviations.py::TestIndexMtimes::test_skipped`.

## Readers

### Chunks of an implicit index are read through dascore's reader

A dataset stored in chunks placed when it was made (an implicit chunk index: fixed size, `ALLOC_TIME_EARLY`, the latest file format) reads the same values in both. dascore's scan states each chunk's byte offset (`data_offsets`); dasrust's states none, and its fills hand such a file's reads to dascore's reader, so they take dascore's slower path while the index keeps no offsets for the file. The engine's HDF5 reader finds no chunks in an implicit index.

Test: `tests/io/test_reader_corners.py::TestStorage::test_an_implicit_chunk_index`.

### An update validates a file's attrs once

dascore's scan validates a DASDAE payload's attrs at each step it takes (stamping, the summary, the record), up to three times for a file that states its ids. dasrust's update validates each native file's attrs once, in one batch per attrs class (`TypeAdapter(list[cls])`), and builds its records from that. The ids and records are equal; only a validator with side effects, such as one that warns, sees the difference.

Test: `tests/io/test_stamp.py::TestStamp::test_update_validates_once`.

### A built-in reader's replaced methods are not followed

dascore reads with whatever methods a built-in reader holds, including ones a user replaced on its class or instance. dasrust reads natively wherever the reader's class is a dascore built-in (the class dascore's module defined at its name when dasrust first met it; rebinding the name later is not followed either) and the installed dascore is the pinned release, checked once at import from dascore's version; a replaced detector, metadata or array method is not run. The snap a read takes by default is dascore's, from the metadata method the class holds, so a replacement stating another snap is read under it; where the kernel does not read under that snap (DASDAE's under `True` or names), the reader's methods run, replacements included, as in dascore. A single-file spool's row dasrust reads takes the default in force at its read, where dascore's takes the one in force when the spool was made. `dasrust.native_readers(False)` reads through dascore's readers, replacements included. Off the pin, every format reads through dascore, with one `UserWarning` at import. A plugin's reader, or a subclass, is dascore's to run, as before.

Tests: `tests/core/test_deviations.py::TestReaders`, `tests/io/test_kernels.py::TestBuiltin::test_replaced_not_followed`.

### A native reader needs no optional package

dascore reads MiniSEED through pymseed, SEG-Y through segyio and its Arrow patches through pyarrow, optional packages, and without them its read and scan of such a file raise `MissingOptionalDependencyError`, as does an update of a directory holding nothing else; where it holds a patch, dascore's update warns, counting the files skipped. dasrust's kernels read these formats without them, so its read, scan and update of the file find the patches dascore would with the package installed. Without pyarrow dascore also takes any Arrow file (Feather) for one of its patches; dasrust tells that it is none. A file a kernel declines falls back to dascore's reader, which still needs the package. Reading through dascore's readers (`dasrust.native_readers(False)`) needs it too.

Tests: `tests/core/test_deviations.py::TestReaders::test_no_optional_package`, `tests/io/test_arrow.py::TestWritten::test_needs_no_pyarrow` and `TestDetection::test_tables_need_no_pyarrow`.

### A window of a compressed Arrow patch decodes the batches it reaches

dascore decodes every record batch of a compressed Arrow patch for any window of it, so one damaged batch fails each read of the file. dasrust decodes the batches that hold the window, and fails where one of those is damaged.

Test: `tests/io/test_arrow.py::TestBatches::test_windows_decode_what_they_reach`.

### A warning of an Arrow patch's labels names its file

Where a snap is asked for and a dimension's labels lie on no grid, dascore keeps them and gives a `SnapWarning` that starts with the file's path, but for an Arrow patch with "a file". dasrust names the file for every format.

Test: `tests/io/test_arrow.py::TestWritten::test_snapped`.

### A DASHDF5 manager's dim map iterates as its coordinates do

dascore builds a DASHDF5 file's manager from a `coord_map` of channel, trace, time, x, y, z and a `dim_map` written time, trace, channel, x, y, z, and keeps the two orders apart until a change rebuilds it, so `list(patch.coords.dim_map)` of a read or spool row starts with time. dasrust's manager holds one order for both, so its `dim_map` iterates channel first. The mappings are equal; only their iteration order differs.

Test: `tests/core/test_deviations.py::TestReaders::test_dashdf5_dim_map_order`.

### The traces of MiniSEED and SAC files are named as by the dascore after 1.0.0b1

dasrust names them as dascore does since DASDAE/dascore#1867: the dimensions are `(seed_id, time)`, with each code of a trace along `seed_id`. The release it is pinned to does not yet: 1.0.0b1 has `(channel, time)`, where `channel` numbers the traces and `seed_channel` is the code. A file dasrust leaves to dascore's reader has the names of the dascore installed, so with 1.0.0b1 the old ones, and its patches do not merge with the kernel's. The next release of dascore has the new names. Until then the first commit with them is 05b03dba44263d689b3e6a358d889d580634bf4c on dascore's `dev`, on which the tests run: those that compare the traces of files with dascore's fail on 1.0.0b1.

### A MiniSEED step is the one its file states

After 1.0.0b1 dascore steps a MiniSEED trace by the simple fraction its rate, a double, is the nearest to (terms up to 100,000), as 1/60 Hz is, or by the decimal Python writes the rate as (DASDAE/dascore#1915). Such a decimal may have more digits than its grids have room for: with enough samples a read of the file raises ("A grid of 3600 samples with step … exceeds the datetime64[ns] range."), whatever else the file holds, and a spool of fewer raises as it is indexed ("Python int too large to convert to SQLite INTEGER"). dasrust steps by the rate as the record states it:

- the fraction a version 2 record's factor and multiplier make (-600 and -1000), where a blockette 100 does not state another to single precision;
- else that simple fraction, or the decimal, in single precision for a blockette 100 (99.967 Hz, not 99.96700286865234), as dascore's SAC reader takes a step;
- for a version 3 record below 1 Hz, which states its period, that of the period (100.003 s), where dascore takes the rate it makes.

Where that has too many digits for a grid, as 99.99923456789012 Hz has, it steps by a fraction near it, of a denominator up to 10^8 in nanoseconds where that will do, so that files of the rate can be joined. It is less than a nanosecond off by the last sample; a label, which is the whole nanosecond before its time, may then be the one beside. So these files are read and indexed.

Of a trace both read, `step_exact` is other than dascore's where the rate stated is not the decimal of its double, or has too many digits, and so are the time coordinate's id and the patch's. The labels are dascore's to a nanosecond, but where a blockette 100 states the rate in single precision: dascore counts by the double of it, up to 6 parts in 10^8 off (3 ms over a day at 99.98 Hz). The `sample_rate` attr is dascore's, the rate in floating point.

Test: `tests/io/test_mseed.py::TestRates`.

### A MiniSEED recording is one patch

dascore joins records into a trace where one starts within a nanosecond of where the trace's step puts it, or exactly there for a step of whole nanoseconds. Version 2 states a start to the microsecond, or to 100 without a blockette 1001, and a digitizer's clock drifts from the rate it states, so a continuous recording is often about a patch a record: a day at 99.98 Hz in records of 512 bytes is tens of thousands of patches, which `spool(path).chunk(time=None)` joins.

dasrust joins them as it reads: a record goes on the recording of its source, rate and sample type that ends within half a sample of its start, and otherwise, after a gap or an overlap of more, starts one of its own. The records must state one rate: a digitizer that writes the rate it measures into each record, changing in the fifth digit, still gives a patch a record, where ObsPy joins rates less than 1e-4 apart.

The patch has the first record's start, and one of two steps:

- The step the file states, where the last record ends within a fifth of a step (the default `max_shift`) of where that step puts it. An ordinary file keeps its exact rate, and a label is off its record's start by what the clock has drifted since the recording's start.
- Else the even step from the first record's start to the last record's end. A clock that drifts evenly by 5 samples in a file has its labels on its records' starts, where the stated step would leave the last ones 5 samples off, as ObsPy's are. A single jump in the records' starts is spread over the recording, its labels off by less than the jump. The attr `sample_rate` keeps the stated rate.

Of 87,000 recordings in files of seismic networks, 21 had the second kind. A recording that needs a fitted step takes that of an earlier one of the file with the same start, rate and number of samples, where it puts its last record's end within a fifth of a step: the channels of one digitizer, as the stations along a fibre and the components of a seismometer, have one step. dascore's patches keep each record's own start.

The rows of a patch share all it states once. Recordings of two steps or sample types are in patches of their own: a station that keeps the rate it states is not given a step fitted to another's clock, and one of integers stays so beside one of floats, where dascore makes doubles of both. The attr `mseed_publication_version` is there where every record agrees, where dascore has the first one's.

Nor does a patch have a channel twice. Where a file holds a channel twice over the same time, as one made of overlapping windows of events does, the second recording is in a patch of its own, and `chunk` joins the two as it joins any overlap, where their patches hold the same channels; in a file of several stations, select the station first. So does dascore after 1.0.0b1 (DASDAE/dascore#1885), whose keys end in `:1` and `:2` there.

Files are never joined by a read: that is `chunk`'s, within its tolerance. It joins the files of a drifting recording as it joins dascore's patches of them, with no sample lost, and labels within 0.4 of a sample where the files drift alike. Two files that drift in opposite directions by 0.6 of a sample each were the worst measured, 0.59 of a sample off at their seam.

The Rust API's `write_mseed` writes such a patch again by its records, at the rate the recorder stated, the patch's `sample_rate`, where the clock drifted from it by less than 200 parts in a million: each starts at its time, and is short enough that no sample in it is more than a fifth of a step off. Read back, its labels are where they were, to a microsecond or so, where the step is fitted again, and up to a fifth of a sample off where the first of the two rules keeps the rate stated.

Records are taken in the file's order: where two windows of one recording overlap, and their records could go on either, each goes on the one whose last record is the last before it in the file. Records in no order of time, which follow none before them, are joined by their times after.

A patch's `source_patch_key` is dascore's key without its count of samples, and with the sample type, the step in nanoseconds and a digest of its rows' source ids after it, each with which it is of its source's recordings that the file begins at one time (`v2:XX.00.HHZ:1700000000000000000:100:i@10000000/1:5b1c0e…`), so its `origin_id` and `data_id` are not dascore's either. dascore's reader joins fewer records, and could have other rows by the same key: it has none by this one, nor the kernel by dascore's. The digest tells the rows: where a station is added to a file, the patch of those that start with it is another one, and one not read yet is refused until the spool is updated, where its place in the group would give another station's samples (#103). It also tells two ids whose codes joined by dots are alike, which are one key in dascore, with the samples of the last for both. For the same reason a spool set to dascore's lazy backend holds a MiniSEED patch as dasrust's lazy array, as `Patch.set_backend` does.

Where the kernel leaves a file to dascore's reader, and in `dasrust.read_array`, which is dascore's, the patches and their keys are dascore's. An index records whose readers scanned its files (`meta_data.readers`): dasrust's, or dascore's alone, as where the installed dascore is not the release dasrust is pinned to, or under `native_readers(False)`. An index is built again, with a warning, when it is opened under other reading settings: these as another `snap` or `max_shift`. dascore empties and warns where such a spool is opened, dasrust where its rows are first read, so spools open on the index keep theirs until then. While another process scans it again, a spool open on it sees the rows written so far, none at first. One that other readers scanned in a folder that cannot be written is as none, and one is built in the index map, as for an index of an older version.

A load the kernel fails, as of a record that does not unpack, raises `InvalidFiberFileError` with the file, the record's start and place in it, and what the kernel found, where dascore raises pymseed's `MiniSEEDError`. Parts of the recording beside such a record load.

Tests: `tests/io/test_mseed.py::TestRecordings` (against ObsPy's traces, and against dascore's patches joined by `chunk`), `::TestDrift`, `::TestKeys` and `::TestRandom`. The other tests compare keys and ids with those of a dascore that writes its keys so (`tests/conftest.py`).

### Records added to a MiniSEED file change nothing listed of it

A network's file of today grows as it is read. dascore's key counts a patch's samples, so a piece that has grown is not found by it: dascore's iteration skips the member of a file of several ("No patch remained after applying load filters. …"), also a window of hours ago. dasrust's key has no count, and its index states it also for a file's one patch, which dascore's leaves out: what an index or a patch made before lists of a file is read from the file as it has grown, in Python and in the Rust API, to the last time listed and no further. A file dascore scans, as under another `snap` or for a client, keeps dascore's keys and is read as dascore reads it. The records added are there after `update()`. The patch's `origin_id` and `data_id` are then others than those listed, as they are made from the file as it is when it is read, by its time of change; so are dascore's.

Two programs may update one index at the same time. One that looked at a file earlier and writes later leaves what the other has listed of it, told by the file's own later time of change, or its size where the time is the same, never by the computers' clocks (one replaced in between by an older file is listed at the next update); dascore's writes its older rows over them, until the next update.

What the file no longer holds by its key is refused, saying that it changed and to update the spool, and is not skipped: a file written anew, a record before a piece's first, a station added to a patch of several, one of several stations that is ahead of the others while their records are written in turn, a clock whose fitted step changes as the piece grows. A file written anew with the same start, rate and stations can't always be told from one that has grown: its samples are those read. Nor can a record that comes late, to a file that holds another recording of the same time, and joins the first in its place.

Tests: `tests/io/test_mseed.py::TestKeys::test_a_file_that_grows` and `::test_a_file_written_anew`, `tests/rust_api/test_index.py::TestSelect::test_a_member_of_a_rewritten_file`, `crates/dasrust/tests/index.rs::a_file_that_grows_keeps_its_patches`, and for two updates `crates/dasrust-core/src/index/update.rs::a_file_another_update_listed_later_stays_so`.

### A MiniSEED 2 file may have blank codes or any printable ones, and a first record without samples

dascore takes a file for MiniSEED 2 where its first record has samples, a station and a network, and a channel or none, all of letters in upper case and digits. SEED pads a code that is absent with spaces, and files of synthetic data, of a temporary network or converted from another format often have no network, so dascore's `read` of one raises `UnknownFiberFormatError`, though its reader reads the file when told its format and version, and an index of a directory leaves the file out. dasrust's detector takes a blank station or network as dascore's takes a blank channel, the rest of the header judged as before, and the codes are read empty. It takes codes in lower case too, as temporary stations and synthetic data have them: `write_mseed` writes them, and they are read as the file holds them; and any other printable character, as in a station `B-12`. The first record may hold no samples, only blockettes, as records later in the file may; a file of nothing else has no patches. MiniSEED is told by its first 48 bytes, whatever the file is called: a reader of dascore's with no detector here is not asked of a file that has a MiniSEED header, which none of them claims. An index under a stated snap or with a client, and the functions of `dasrust.io`, are dascore's, and refuse the file as before. An index that left one out takes it at `update(retry_unreadable=True)`.

Tests: `tests/io/test_mseed.py::TestWritten::test_codes_of_no_detector`, `test_first_record_without_samples` and `test_no_other_reader_claims_one`, `tests/io/test_detect_bytes.py` (`test_registry_files_taken`: no other example file is taken for MiniSEED), `tests/rust_api/test_write.py::TestMseed::test_blank_codes` and `test_lower_case`.

### A MiniSEED channel in an encoding that is not read is left out

dascore reads the encodings 0, 1, 3, 4, 5, 10 and 11 (text, integers, floats, Steim-1 and Steim-2), and refuses a file that holds a record in any other ("data type '' not understood"), whatever else is in it. dasrust also reads the gain-ranged and 24-bit samples of older networks, as libmseed decodes them: 12, 13 and 14 (GEOSCOPE) as float32, 16 (CDSN), 30 (SRO) and 32 (DWWSSN) as int32. It leaves the records of another encoding out, as Steim-3's, and reads the rest of the file, with a `UserWarning` naming the file, the traces and their encodings; a file of nothing else is refused, by dascore's reader with its error, and in the Rust API with those names. The Rust API gives no warnings: `Spool::skipped` of the spool whose open or update scanned the file, or that `Spool::read` made of it, lists the file, marked `undecoded`. It lists a file with records at 0 Hz the same way, with their sources, marked `partly` where the rest gave patches; dascore and dasrust's Python package warn of them. An index that left such a file out takes it at `update(retry_unreadable=True)`.

Tests: `tests/io/test_mseed.py::TestWritten::test_gain_ranged`, `::TestWritten::test_encodings_not_read` and `::TestMutated::test_unread`, and `crates/dasrust/tests/index.rs::a_channel_in_an_encoding_not_read_is_listed`.

### A MiniSEED file whose last record is cut short is read without it

A network's file of today often ends in a part of a record, as writers flush blocks of bytes. dascore's reader raises on the whole file, so an update leaves the station out of the folder until the next one. dasrust reads the records before it, with a `UserWarning` naming the file and the bytes left out; in the Rust API, which has no warnings, `Spool::skipped` lists it, marked `partly` and `undecoded`. The part left out is no longer than the file's longest record: a longer end is a damaged file's, which is refused. The next update reads the file again, as its size has changed. A file of nothing but a part of a record is refused.

Tests: `tests/io/test_mseed.py::TestWritten::test_last_record_cut_short`, `crates/dasrust/tests/index.rs::a_file_being_written_is_read_without_its_last_record`.

### A file mid-write is read as it is on disk

h5py's file locking refuses a file another process holds open for writing; the engine sees a writer's mark only from superblock version 2 on, so a version 0 file being written is read as it stands. Not pinned by a test: it needs a second process holding the file open.

## The dasrust array backend

### A dasrust spool's patches are on `lazy[dasrust]`

A spool over files is on `lazy[dasrust]` until `set_backend` says otherwise (decided 2026-11-26), so `spool.backend` is that backend where dascore's is None, and each patch it hands out states it as `patch.backend` until it is loaded, then `dasrust`, and holds a `dasrust.Array` (read-only, numpy's dtype and layout, read by numpy in place) where dascore's holds a numpy array: `isinstance(patch.data, np.ndarray)` is false, and code that needs an exact `ndarray` (a C extension's typed argument) reads `np.asarray(patch.data)`, a view; dascore code that branches on it takes its other path (`Patch.rolling` slides NumPy over every window where it would reduce long ones through pandas, slower but equal within rounding). The data are read when they are first used, so an error reading them (a compression filter not installed, a file cut short) surfaces there, at `np.asarray(patch.data)`, a computation, `Spool.load` or printing the patch, with dascore's class and message, not at `spool[i]` or a selection's `[i]`, where dascore's reads and raises. `set_backend(None)` hands them out as dascore's are. A spool of patches hands each back as given, as dascore's does. Spool equality takes `lazy[dasrust]` and none as one, so a spool of files equals a spool of the patches written to them, as in dascore. `tests/boundary.py` pairs a dasrust patch of this default, loaded or not, with a dascore patch of no backend, and dascore's spool tests (`dascore.testing.BaseSpoolTests`) compare a dasrust spool of files with dascore's set to `lazy[dasrust]`.

Tests: `tests/test_default_backend.py` (`TestReadErrors` for the errors), `tests/test_interfaces.py::TestSpool::test_call`.

### A linear detrend fits its line in closed form

Under `set_backend("dasrust")`, `detrend` (linear) fits each lane's least-squares line in float64 about the lane's middle sample, where dascore's numpy kernel solves scipy's `lstsq`; the two agree within 16 epsilons of the dtype times the lane's largest magnitude (measured at most 5). Every other engine kernel matches dascore's numpy kernel bit for bit (`docs/design/kernels.md` §3).

Tests: `tests/test_kernels.py::TestDetrend`, and the bounded forms of `tests/proc/test_backend_gate.py`.

### Tiny samples lose accuracy in float32

Samples smaller than 1e-30 lose accuracy in float32, and in `correlate`, which multiplies them, those smaller than 1e-19. The engine computes them as any others; its last digits then differ from dascore's.

Test: `tests/test_kernel_edge_fixes.py::test_a_lane_of_tiny_samples_is_the_engines`.

### A broadcast of a writable array may sum differently in the last place

A dasrust array copies bytes another array can still write (a writable base) before the engine reads them, so a broadcast view of a writable array (`np.broadcast_to` of one) becomes a dense copy. numpy's reductions over the broadcast decide their order from the copies they make of the view; the engine sums the dense copy in its own order, so such a sum may differ from dascore's in the last place. Accepted by the lead (brief K2). Views whose samples share bytes and are not copied go to the bridge and match.

Test: `tests/test_backend_fixes.py::TestOrders::test_broadcast_view`.

### Windows: a detrend in each window, and the reductions of windows

Under `set_backend("dasrust")`, `patch.window(...).detrend(...)` detrends each window as the linear detrend above, so the blend is within 16 epsilons of the dtype times the data's largest magnitude of dascore's (measured at most 0.9); the other operations the engine blends (demean, normalize, standardize) match bit for bit. The reductions of windows (`mean` and `sum` a window at every sample, `max`, `min`) are summed in float64 from runs within blocks of the window's length (compensated for float64 data), where dascore sums each window in the data's dtype (numpy, pairwise) or keeps running sums (pandas): a window's mean agrees within log2 of its length plus three epsilons of the data's dtype times the data's largest magnitude, its sum within its length times that; extremes exactly. A result of zero may have either sign: the engine takes -0 and 0 as equal, in the extremes of windows and in the approximate `hampel_filter`. Along an axis whose lanes are strided (distance, in a patch laid out distance by time), windows shorter than 24 steps are read whole across rows instead (K9): each window's rows added in turn to zero in the data's dtype, a mean divided in float64 and rounded to the dtype, as numpy reduces a window across rows, so those sums and means are dascore's bit for bit (dascore takes pandas' running sums only for windows of 100 steps or more, which the runs take, within the bound above). Stepped sums and means along such an axis are the engine's only where read whole, so they are dascore's bits; in a layout the rows cannot take (the axis contiguous, or the output's rows lying otherwise than the data's), numpy reduces them.

Tests: `tests/proc/test_backend_windows.py::TestEngineWindows` and `::TestAcrossRows`, `tests/test_chains.py::TestWindows`, `tests/test_window_sum_fixes.py`, `tests/test_smoothing.py::TestHampel`.

### Transforms are rustfft's, within a bound of scipy's

Under `set_backend("dasrust")`, `dft` and `idft` of one axis, `hilbert` and `envelope` transform each lane through realfft and rustfft, where dascore's numpy kernels call scipy's pocketfft. The two split a transform into different butterflies, so each sample agrees within 4 epsilons of the dtype times log2 of the transform's length times the largest magnitude in its lane of dascore's result (measured at most 1.3); for an `idft` trimmed of `dft`'s padding, the lane's largest magnitude before the trim, since rounding follows the whole inverse. dascore's metadata, coordinates, padding (`Pad`) and trim are its own; dtypes and shapes match. Transforms along several axes, `dft`'s amplitude and density outputs, and spectra of float32 data one-sided or along any axis but the last run dascore's kernels. `resample` (K6, no window) is two such transforms, a lane's real FFT and its inverse to the new length, then dascore's linear interpolation where its new step is not exact: each sample within 4 epsilons of the data's float (float32's for float32 data, which stay float32 interpolated) times log2 of the longer of the two lengths (at least 1) times the larger of the lane's largest magnitudes in the data and in dascore's result (measured at most 1.46, a lane of three resampled to two and interpolated to one: the output can be far smaller than the input whose rounding it carries); float32 data along any axis but the last run scipy's. Tests: `tests/test_resampling.py::TestResample`, the resampling forms of `tests/proc/test_backend_gate.py`.

Tests: `tests/test_spectral.py`, `tests/test_chains.py::TestSpectralChains`, the transforms' forms of `tests/proc/test_backend_gate.py`.


### Short-time transforms are within the FFT bound of each window

Under the dasrust backend (K10), `stft` of real data along the last axis (not detrended) and `istft` of its spectra transform each window through realfft, where dascore's numpy kernels call scipy's and numpy's pocketfft. The windows' zeros, the taper's and the dual window's products and the order the windows are added in are dascore's; the transforms' rounding is not:

- `stft`: each bin within 4 epsilons of the data's float times log2 of the FFT's length times its window's largest magnitude of dascore's result (measured at most 0.35 of it; dascore's own float32 and float64 results lie within 0.12 of it of a long-double reference, `.scratch/timing-k10/bounds.txt` in the kernels worktree).
- `istft`: each sample within 4 epsilons of the data's float times log2 of the FFT's length times the largest sum of the dual window's magnitudes over the windows covering a sample, times the lane's largest magnitude of its windows' inverses (measured at most 0.13 of it; dascore's own within 0.05). Each bin is multiplied by the reciprocal of its factor where numpy divides by it.

A transposed patch (the windowed axis not the last), a detrended stft, complex data, several windowed axes, data holding NaN, and an `istft` of a stack missing windows or interpolated (which dascore places one window at a time) run dascore's kernels. A factor's reciprocal is scaled by its magnitude, so steps whose squares leave the floats (1e155, 1e-156) invert as numpy's do.

Tests: `tests/test_stft.py`, `tests/test_chains.py::TestK10Families`.

### Spectral analyses are within the FFT bound carried through them

Under the dasrust backend (K8), `whiten`, `correlate` (sources among the traces), `slope_filter` and `phase_weighted_stack` transform through realfft and rustfft where dascore's numpy kernels call scipy's pocketfft, so each carries the transforms' rounding (4 epsilons of the data's float times log2 of the length times a magnitude, as above) through what follows it:

- `whiten`: each bin is divided by its smoothed amplitude (its own magnitude with no smoothing), so a bin's error is the FFT's (4 epsilons of the data's float times log2 of the padded length times the lane's root sum of squares, in the spectrum's scale) over that amplitude, times one and the bin's whitened magnitude; each sample of a lane is within twice the mean of those over the bins, plus the bins' own rounding and the inverse's, over the step the inverse divides by (measured at most 0.008 of it). A bin whose amplitude is near the transform's rounding has a phase set by rounding alone, in dascore as here; the bound grows with the lane's dynamic range.
- `correlate`: each lag within 4 epsilons times log2 of the padded length times the root of the trace's and the source's energies (one for normalized traces; measured at most 0.32 of it).
- `slope_filter`: each sample within 4 epsilons of the data's float times log2 of the padded size times the input's largest magnitude (measured at most 0.06 of it). The engine works in float64 throughout and casts float32 data's result back, where dascore transforms, masks and transforms back float32 data in single precision.
- `phase_weighted_stack`: each sample's analytic signal over its magnitude (at least the float's epsilon) carries the FFT's error over that magnitude into the phasors' mean, its power and the product with the data's mean (measured at most 0.03 of it).

`fbe`'s rolling mean is the window reductions' (above): its energy is within the mean's bound through the root and the logarithm (measured at most 0.08 of it); its filter is `pass_filter`'s, bit for bit. So are `stalta`'s two: its ratio within their bounds carried through the quotient, `(b_short + |ratio| b_long) / |long-term mean|` (measured at most 0.37 of it); `kurtosis` is dascore's numba loops' bit for bit. The spectral entropy, kurtosis and flatness take logarithms, exponentials and powers, which numpy's vector loops round their own way: within 64 epsilons of the power's float times the result's magnitude, at least one (measured at most 0.02 of it); the centroid, the median and peak frequencies and the peak amplitude are numpy's bit for bit.

Where the engine's own rounding, or its leaving dascore's step out, would not follow dascore's past the floats, dascore's kernel runs (the counterpart review, K8): an unsmoothed whitening of a zero bin, a whitened lane whose spectrum times the step would be near the largest float, lags past the float, a float32 slope filter whose transform could overflow, descriptors of powers past the float, and a `stalta` long-term mean within its bound of zero.

Tests: `tests/test_spectral_analyses.py` (`TestReview` for those).


### `savgol_filter`'s refitted ends are within a bound

In its default mode (`"interp"`), dascore's `savgol_filter` fits a polynomial to the first and last windows of each lane (scipy's scaled least squares, `polyfit`) and evaluates it at the samples within half a window of each end. The engine (K7, float64 data, a polynomial of order three at most) applies the linear map that fit makes of a window instead, the fit of each unit sample worked out once by numpy's `polyfit` when the step is made, so each refitted sample agrees within 512 epsilons of float64 times the largest magnitude in its window (measured at most 111 over random, alternating and offset lanes of five to 101 samples; the error grows about fourfold an order with the fit's conditioning, and order four on seven samples was 651 epsilons off, so higher orders run scipy's). A window of samples past 1e150, where scipy's fit overflows, is fitted all the same. The samples away from the ends, and every other mode, are scipy's bit for bit. Float32 data in this mode run dascore's kernel, which widens them to float64 for scipy and casts the result back. Tests: `tests/test_smoothing.py::TestFitted`.

### Separate directory index and map

dasrust writes `.dasrust_index.sqlite3`, with identity `dasrust_spool_index` and its own schema version. Python and the Rust API each keep an index of their own in the folder, the Rust API's `.dasrust_index_rust.sqlite3`, and its map in `.dasrust_rust`. It neither opens nor upgrades dascore's index or legacy `.dascore_index.h5`. An archive already indexed by dascore is indexed again on first use through dasrust, costing one extra scan and index file. PB1 decision 1 separates the formats so dependency index changes no longer force dasrust schema updates.

The public `directory_index_map_dir` setting also controls dasrust's cache location, in a hidden `.dasrust` child. Its `.dasrust_index_map.sqlite3` map and `.dasrust_index_<digest>.sqlite3` fallback files are separate. No additional configuration option is needed. If that map directory sits inside an archive, dasrust excludes its non-hidden `<64 hex digits>.json` and `_dascore_index_*` artifacts, while dascore reports them as unread sources at the pin; ordinary files there remain visible. Missing or unreadable map caches are treated as misses, and explicit paths are recorded only after successful index validation. Tests: `tests/core/test_index_coexistence.py::TestIndependentIndexes`.

Swapped, failing by design because they open, edit or version dascore's index or map where dasrust keeps its own: `tests/test_io/test_index/test_read_only_index.py::TestIndexArgument::{test_index_alone_reads_its_directory,test_relocated_index,test_read_only_never_scans,test_relative_index,test_unfinished_index_raises,test_pickled_spool_stays_read_only,test_other_snap_raises,test_other_index_version_raises}`; `test_hive_attrs.py::TestEdgeCases::{test_old_index_version_rebuilds,test_rebuild_drops_source_name_attrs}`; `test_coord_catalog.py::TestOlderIndex::test_directory_spool_rebuilds`; `test_index_edge_cases.py::TestIndexerEdges::test_empty_index_file_updates_on_first_query`; and `tests/test_core/test_spool_chunk_seams.py::TestSteplessDirection::test_older_index_rebuilt`, which writes dascore's version 43 into dasrust's index, a version newer than dasrust's, which dasrust refuses rather than rebuilds.
